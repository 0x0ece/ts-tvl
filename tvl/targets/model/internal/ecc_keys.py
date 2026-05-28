from hashlib import sha512
import contextlib
from collections import defaultdict
from dataclasses import asdict, dataclass
from enum import IntEnum
from itertools import chain
from typing import (
    Any,
    ClassVar,
    DefaultDict,
    Dict,
    Mapping,
    Optional,
    Protocol,
    Tuple,
    Type,
    Union,
)

from pydantic import BaseModel
from typing_extensions import Self

from ....crypto.ecdsa import (
    ECDSA_G,
    ECDSA_KEY_SIZE,
    P256_PARAMETERS,
    SignatureError,
    ecdsa_key_setup,
    ecdsa_sign,
    is_private_key_valid,
)
from ....crypto.eddsa import EDDSA_B, EDDSA_KEY_SIZE, eddsa_key_setup, eddsa_sign
from ....typing_utils import FixedSizeBytes
from ....utils import iter_subclasses
from .generic_partition import GenericModel

KEY_SIZE = 32


class ECCKeyError(Exception):
    pass


class ECCKeySetupError(ECCKeyError):
    pass


class ECCKeySubClassNotFoundError(ECCKeyError):
    pass


class ECCKeyExistsInSlotError(ECCKeyError):
    pass


class ECCKeyDoesNotExistInSlotError(ECCKeyError):
    pass


class CurveMismatchError(ECCKeyError):
    pass


class MaskInvalidError(ECCKeyError):
    """The host-supplied mask violated the bit-zero constraints."""


class ScalarZeroError(ECCKeyError):
    """(priv XOR mask) reduces to the zero scalar — refusing to sign."""


class SignatureFailedError(ECCKeyError):
    pass


class CurveTypes(IntEnum):
    """
    Types of the curve
    Values must be the same as in the API.
    """

    P256 = 1
    """P256 Curve"""
    ED25519 = 2
    """Ed25519 Curve"""


class Origins(IntEnum):
    """
    Origin of the key: generated or stored.
    Values must be the same as in the API.
    """

    ECC_KEY_GENERATE = 1
    """Ecc Key randomly generated"""
    ECC_KEY_STORE = 2
    """Ecc Key imported from host"""


class _RandomSource(Protocol):
    def urandom(self, size: int, /, *, swap_endianness: bool = False) -> bytes:
        ...


ECCKeySubClass = Union["ECDSAKeyMemLayout", "EdDSAKeyMemLayout"]


@dataclass
class EccKey:
    CURVE: ClassVar[int]
    """Curve associated to the key"""
    a: bytes
    """Public Key"""
    origin: int
    """Origin of the key: 0x01 for generated keys, 0x02 for imported keys"""

    def __init_subclass__(cls, *, curve: int) -> None:
        cls.CURVE = curve

    def __post_init__(self) -> None:
        self.origin = Origins(self.origin).value

    @classmethod
    def find_subclass_from_curve(cls, curve: int) -> Type[ECCKeySubClass]:
        """Find a subclass with the associated type of curve."""
        for subclass in iter_subclasses(cls):
            if subclass.CURVE == curve:
                return subclass  # type: ignore
        raise ECCKeySubClassNotFoundError(f"No subclass with {curve=}.")

    def to_dict(self) -> Dict[str, Any]:
        """Dump the content of the key layout.

        Returns:
            the content of the key layout
        """
        return asdict(self)

    @classmethod
    def from_dict(cls, __mapping: Mapping[str, Any], /) -> ECCKeySubClass:
        """Create a key layout from a configuration.

        Args:
            __mapping (Mapping[str, Any]): Content of the layout

        Raises:
            ECCKeySubClassNotFoundError: no layout can load the data.

        Returns:
            a new key layout object
        """
        for subclass in chain([cls], iter_subclasses(cls)):
            with contextlib.suppress(TypeError):
                return subclass(**__mapping)  # type: ignore
        raise ECCKeySubClassNotFoundError("No subclass matches dict layout.")

    @classmethod
    def from_key(cls, key: bytes, origin: Origins) -> Self:
        raise NotImplementedError("TODO")

    @classmethod
    def from_random_source(cls, rng: _RandomSource, origin: Origins) -> Self:
        raise NotImplementedError("TODO")


@dataclass
class ECDSAKeyMemLayout(EccKey, curve=CurveTypes.P256):
    d: bytes
    """Private Key 1"""
    w: bytes
    """Private Key 2"""

    @classmethod
    def from_key(cls, key: bytes, origin: Origins) -> Self:
        if not is_private_key_valid(key):
            raise ECCKeySetupError("Private key is out of range")
        return cls(
            d=(tup := ecdsa_key_setup(key))[0],
            w=tup[1],
            a=tup[2],
            origin=origin,
        )

    @classmethod
    def from_random_source(cls, rng: _RandomSource, origin: Origins) -> Self:
        key = rng.urandom(ECDSA_KEY_SIZE, swap_endianness=True)
        return cls(
            d=(tup := ecdsa_key_setup(key))[0],
            w=tup[1],
            a=tup[2],
            origin=origin,
        )


@dataclass
class EdDSAKeyMemLayout(EccKey, curve=CurveTypes.ED25519):
    s: bytes
    """Scalar"""
    prefix: bytes
    """Prefix"""

    @classmethod
    def from_key(cls, key: bytes, origin: Origins) -> Self:
        return cls(
            s=(tup := eddsa_key_setup(key))[0],
            prefix=tup[1],
            a=tup[2],
            origin=origin,
        )

    @classmethod
    def from_random_source(cls, rng: _RandomSource, origin: Origins) -> Self:
        r0 = rng.urandom(EDDSA_KEY_SIZE, swap_endianness=True)
        r1 = rng.urandom(EDDSA_KEY_SIZE, swap_endianness=True)

        k_wide = sha512(r0 + r1).digest()
        k = bytes([a ^ b for a, b in zip(k_wide[:32], k_wide[32:])])[::-1]

        return cls.from_key(k, origin)

class EccKeys:
    def __init__(self) -> None:
        self.slots: DefaultDict[int, Optional[ECCKeySubClass]] = defaultdict(
            lambda: None
        )

    def _get_key(self, slot: int) -> EccKey:
        """Read the slot.

        Args:
            slot (int): the slot to read the slot

        Raises:
            ECCKeyDoesNotExistInSlotError: no valid key is in the slot

        Returns:
            the key contained in the slot
        """
        if (key := self.slots[slot]) is None:
            raise ECCKeyDoesNotExistInSlotError(
                "Requested slot does not contain an ECC key."
            )
        return key

    def generate(self, slot: int, curve: int, rng: _RandomSource) -> None:
        """Generate a new key from the given random source.

        Args:
            slot (int): the slot to save the key
            curve (int): the type of the curve to generate
            rng (bytes): the random source

        Raises:
            ECCKeyExistsInSlotError: a key already exists in the slot.
        """
        if self.slots[slot] is not None:
            raise ECCKeyExistsInSlotError(
                "Generate: an ECC key already exists in the requested slot."
            )
        self.slots[slot] = EccKey.find_subclass_from_curve(curve).from_random_source(
            rng, Origins.ECC_KEY_GENERATE
        )

    def store(self, slot: int, curve: int, k: bytes) -> None:
        """Generate a new key from the given private key.

        Args:
            slot (int): the slot to save the key
            curve (int): the type of the curve to generate
            k (bytes): the private key

        Raises:
            ECCKeyExistsInSlotError: a key already exists in the slot.
        """
        if self.slots[slot] is not None:
            raise ECCKeyExistsInSlotError(
                "Store: an ECC key already exists in the requested slot."
            )
        self.slots[slot] = EccKey.find_subclass_from_curve(curve).from_key(
            k, Origins.ECC_KEY_STORE
        )

    def read(self, slot: int) -> Tuple[int, bytes, int]:
        """Read the given slot.

        Args:
            slot (int): the slot to read the key

        Returns:
            the type of curve and the public key
        """
        return (key := self._get_key(slot)).CURVE, key.a, key.origin

    def erase(self, slot: int) -> None:
        """Erase the key in the slot

        Args:
            slot (int): the slot to erase the key
        """
        self.slots[slot] = None

    def to_dict(self) -> Dict[int, Any]:
        """dump a dict configuration of the Ecc object

        Returns:
            the content of the Ecc object as a dictionary
        """
        return {k: v.to_dict() for k, v in self.slots.items() if v is not None}

    @classmethod
    def from_dict(cls, __mapping: Mapping[int, Any], /) -> Self:
        """Create an Ecc object from a dict.

        Args:
            __mapping (Mapping[int, Any]): the configuration dict of the slots

        Returns:
            the Ecc object
        """
        instance = cls()
        for k, v in __mapping.items():
            instance.slots[k] = EccKey.from_dict(v)
        return instance

    def ecdsa_sign(
        self,
        slot: int,
        message_hash: bytes,
        handshake_hash: bytes,
        nonce: bytes,
    ) -> Tuple[bytes, bytes]:
        """Sign a message's hash with the ECDSA algorithm.

        Args:
            slot (int): slot where the ECDSA key is
            message_hash (bytes): the data to sign, 32 bytes
            handshake_hash (bytes): secure channel hash, 32 bytes
            nonce (bytes): secure channel nonce, 4 bytes

        Raises:
            CurveMismatchError: the key is incompatible with ECDSA signing
            SignatureFailedError: something went wrong, try again

        Returns:
            the signature (r, s)
        """
        if not isinstance(key := self._get_key(slot), ECDSAKeyMemLayout):
            raise CurveMismatchError("Key has wrong curve type for ECDSA signing.")
        try:
            return ecdsa_sign(key.d, key.w, message_hash, handshake_hash, nonce)
        except SignatureError as exc:
            raise SignatureFailedError(exc) from None

    def eddsa_sign(
        self, slot: int, message: bytes, handshake_hash: bytes, nonce: bytes
    ) -> Tuple[bytes, bytes]:
        """Sign a message with the EdDSA algorithm.

        Args:
            slot (int): slot where the EdDSA key is
            message (bytes): data to sign
            handshake_hash (bytes): secure channel handshake hash, 32 bytes
            nonce (bytes): secure channel nonce, 4 bytes

        Raises:
            CurveMismatchError: the key is incompatible with EdDSA signing

        Returns:
            the signature (r, s)
        """
        if not isinstance(key := self._get_key(slot), EdDSAKeyMemLayout):
            raise CurveMismatchError("Key has wrong curve type for EdDSA signing.")
        return eddsa_sign(key.s, key.prefix, key.a, message, handshake_hash, nonce)

    # ------------------------------------------------------------------
    #  Masked ECC operations (added 2026-05-28; hardened 2026-05-28)
    #
    #  Mask is a 32-byte little-endian integer. The chip silently zeros
    #  the bits that would break curve invariants before XOR'ing into the
    #  slot scalar — host may pass any 32-byte value:
    #
    #    ECDSA P-256:  mask[31] &= 0x7F            (bit 255 = 0)
    #    Ed25519:      mask[0]  &= 0xF8            (bits 0..2 = 0)
    #                  mask[31] &= 0x3F            (bits 254,255 = 0)
    #
    # ------------------------------------------------------------------

    @staticmethod
    def _clamp_mask_p256(mask: bytes) -> bytes:
        """Force ECDSA-safe bits: keep mask < 2^255 (so mask < q, and one
        conditional subtract after XOR brings d_eff into [0, q-1])."""
        if len(mask) != KEY_SIZE:
            raise MaskInvalidError(f"Mask must be {KEY_SIZE} bytes, got {len(mask)}.")
        clamped = bytearray(mask)
        clamped[31] &= 0x7F
        return bytes(clamped)

    @staticmethod
    def _clamp_mask_ed25519(mask: bytes) -> bytes:
        """Force Ed25519-clamping-preserving bits: zero integer bits
        0,1,2,254,255 so XOR with the post-clamp scalar `s` cannot disturb
        any of `s`'s four clamping invariants."""
        if len(mask) != KEY_SIZE:
            raise MaskInvalidError(f"Mask must be {KEY_SIZE} bytes, got {len(mask)}.")
        clamped = bytearray(mask)
        clamped[0] &= 0xF8
        clamped[31] &= 0x3F
        return bytes(clamped)

    @staticmethod
    def _ecdsa_d_xor_mask(d_be: bytes, mask_le: bytes) -> bytes:
        """Apply ECDSA-clamped mask to private scalar d. d is stored big-
        endian, mask is little-endian per the chip wire format. Returns
        d_eff big-endian, reduced mod q.
        """
        d_int = int.from_bytes(d_be, byteorder="big")
        mask_int = int.from_bytes(
            EccKeys._clamp_mask_p256(mask_le), byteorder="little"
        )
        d_eff = (d_int ^ mask_int) % P256_PARAMETERS.q
        if d_eff == 0:
            raise ScalarZeroError("(d XOR mask) reduces to zero; refusing to sign.")
        return d_eff.to_bytes(32, byteorder="big")

    @staticmethod
    def _eddsa_s_xor_mask(s_le: bytes, mask_le: bytes) -> bytes:
        """Apply Ed25519-clamped mask to scalar s. Both s and mask are
        little-endian. Returns s_eff little-endian; mod ℓ happens later
        inside the scalar mult.
        """
        s_int = int.from_bytes(s_le, byteorder="little")
        mask_int = int.from_bytes(
            EccKeys._clamp_mask_ed25519(mask_le), byteorder="little"
        )
        s_eff = s_int ^ mask_int
        # With Ed25519 clamping (bit 254 = 1) preserved, s_eff cannot be 0.
        # Keep the guard anyway in case of future format changes.
        if s_eff == 0:
            raise ScalarZeroError("(s XOR mask) is zero; refusing to sign.")
        return s_eff.to_bytes(32, byteorder="little")

    def ecc_key_mask_read(self, slot: int, mask: bytes) -> Tuple[int, bytes, int]:
        """Read the public key for (priv ⊕ clamped_mask) without modifying
        slot state. The clamp is selected from the slot's curve metadata.

        Returns:
            (curve, pubkey_bytes, origin)
        """
        if len(mask) != KEY_SIZE:
            raise MaskInvalidError(f"Mask must be {KEY_SIZE} bytes, got {len(mask)}.")
        key = self._get_key(slot)

        if isinstance(key, ECDSAKeyMemLayout):
            d_eff = self._ecdsa_d_xor_mask(key.d, mask)
            d_int = int.from_bytes(d_eff, byteorder="big")
            pub_pt = ECDSA_G * d_int
            pub = (int(pub_pt.x).to_bytes(32, "big")
                   + int(pub_pt.y).to_bytes(32, "big"))
            return key.CURVE, pub, key.origin

        if isinstance(key, EdDSAKeyMemLayout):
            s_eff = self._eddsa_s_xor_mask(key.s, mask)
            s_int = int.from_bytes(s_eff, byteorder="little")
            a_pt = EDDSA_B * s_int
            # Ed25519 pubkey encoding: little-endian y with sign bit of x in MSB
            a_enc = int(a_pt.y) | ((int(a_pt.x) & 1) << 255)
            return key.CURVE, a_enc.to_bytes(32, byteorder="little"), key.origin

        raise CurveMismatchError("Unknown key type for ECC_Key_Mask_Read.")

    def ecdsa_mask_sign(
        self,
        slot: int,
        message_hash: bytes,
        mask: bytes,
        handshake_hash: bytes,
        nonce: bytes,
    ) -> Tuple[bytes, bytes]:
        """ECDSA sign using (d ⊕ clamped_mask) mod q as the signing scalar.
        Mask bit 255 is silently zeroed. TMAC nonce-mask w stays as derived
        from the original d at key setup (not re-derived for d_eff).
        """
        if not isinstance(key := self._get_key(slot), ECDSAKeyMemLayout):
            raise CurveMismatchError("Key has wrong curve type for ECDSA signing.")
        d_eff = self._ecdsa_d_xor_mask(key.d, mask)
        try:
            return ecdsa_sign(d_eff, key.w, message_hash, handshake_hash, nonce)
        except SignatureError as exc:
            raise SignatureFailedError(exc) from None

    def eddsa_mask_sign(
        self,
        slot: int,
        message: bytes,
        mask: bytes,
        handshake_hash: bytes,
        nonce: bytes,
    ) -> Tuple[bytes, bytes]:
        """Ed25519 sign using (s ⊕ clamped_mask) as the scalar. Mask bits
        0,1,2,254,255 are silently zeroed so the post-XOR scalar preserves
        all four Ed25519 clamping invariants. Recomputes a_eff = s_eff·B
        because Ed25519 mixes the pubkey into the e-hash.
        """
        if not isinstance(key := self._get_key(slot), EdDSAKeyMemLayout):
            raise CurveMismatchError("Key has wrong curve type for EdDSA signing.")
        s_eff = self._eddsa_s_xor_mask(key.s, mask)
        s_int = int.from_bytes(s_eff, byteorder="little")
        a_pt = EDDSA_B * s_int
        a_enc = int(a_pt.y) | ((int(a_pt.x) & 1) << 255)
        a_eff = a_enc.to_bytes(32, byteorder="little")
        return eddsa_sign(s_eff, key.prefix, a_eff, message, handshake_hash, nonce)


class ECDSAKeyMemLayoutModel(BaseModel):
    d: FixedSizeBytes[KEY_SIZE]
    w: FixedSizeBytes[KEY_SIZE]
    a: FixedSizeBytes[ECDSA_KEY_SIZE]
    origin: Origins


class EdDSAKeyMemLayoutModel(BaseModel):
    s: FixedSizeBytes[KEY_SIZE]
    prefix: FixedSizeBytes[KEY_SIZE]
    a: FixedSizeBytes[EDDSA_KEY_SIZE]
    origin: Origins


class EccModel(GenericModel):
    __root__: Dict[int, Union[ECDSAKeyMemLayoutModel, EdDSAKeyMemLayoutModel]]
