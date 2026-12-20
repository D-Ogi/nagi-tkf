"""NAGI-TKF Opt-In Compact Transport Profile (NTKC v1).

Provides an explicit opt-in minimal-boot, maximum-compression transport envelope
for NAGI-TKF containers and quantized low-rank SVD tensor patches without
weakening the default zero-compression, zero-copy mmap security contract of
baseline NAGI-TKF v1-rc1 (.ntkf / .ntkp).

Security contract:
- Decoders FAIL CLOSED unless the caller explicitly passes allow_compressed=True.
- Every NTKC envelope enforces len(blob) <= MAX_FILE_BYTES, a pre-decode
  decoded_bytes upper bound (decompression bomb guard), and SHA-256 authentication
  over header[0..16] || micro_boot_section || decoded_payload.
- Order-0 12-bit rANS (RANS_O0) is 100% deterministic integer arithmetic with zero
  third-party dependencies and bit-exact cross-verification in the clean-room Rust
  verifier.
"""

from __future__ import annotations

import dataclasses
import hashlib
import json
import math
import re
import struct
import zlib
from typing import Dict, List, Optional, Tuple

from .core import MAX_FILE_BYTES, TKFSecurityError, decode_tkf

COMPACT_MAGIC = b"NTKC"
COMPACT_VERSION = 1
COMPACT_HEADER_SIZE = 48
_COMPACT_HDR = struct.Struct("<4sBBBBII32s")
assert _COMPACT_HDR.size == COMPACT_HEADER_SIZE

PAYLOAD_TKF_CONTAINER = 0
PAYLOAD_RANK_FACTOR_Q4 = 1
PAYLOAD_KIND_NAMES = {
    PAYLOAD_TKF_CONTAINER: "TKF_CONTAINER",
    PAYLOAD_RANK_FACTOR_Q4: "RANK_FACTOR_Q4",
}

CODEC_RAW = 0
CODEC_RANS_O0 = 1
CODEC_ZLIB_DEFLATE = 2
CODEC_NAMES = {
    CODEC_RAW: "RAW",
    CODEC_RANS_O0: "RANS_O0",
    CODEC_ZLIB_DEFLATE: "ZLIB_DEFLATE",
}

FLAG_HAS_MICRO_BOOT = 0x01
MAX_MICRO_BOOT_BYTES = 128
DEFAULT_MAX_DECODED_BYTES = MAX_FILE_BYTES
HARD_MAX_DECODED_BYTES = MAX_FILE_BYTES

# Deterministic 12-bit Order-0 rANS constants (shared bit-exact with verifier-rs).
RANS_M_BITS = 12
RANS_M = 1 << RANS_M_BITS
RANS_L = 1 << 23
RANS_MAX_STATE = RANS_L << 8  # canonical byte-renormalized upper bound (1 << 31)

# Quantized rank-factor bounds.
MAX_FACTOR_NAME_BYTES = 128
MAX_FACTOR_DIM = 65_536
MAX_FACTOR_RANK = 64
_SAFE_TENSOR_NAME_RE = re.compile(r"\A[A-Za-z0-9._:/-]+\Z")
_RF_FIXED_HDR = struct.Struct("<IIHBB")


@dataclasses.dataclass(frozen=True)
class RankFactorQ4:
    """Lossless quantized low-rank SVD tensor factor: W ~= sum_k sigma_k * (u_k * s_u_k) (x) (v_k * s_v_k)."""

    name: str
    rows: int
    cols: int
    rank: int
    qbits: int
    zero_point: int
    scales_raw: bytes  # exact 3 * rank IEEE-754 LE f32 values: [s_u..., s_v..., sigma...]
    u_packed: bytes    # (rows * rank) // 2 bytes, lo nibble first, hi nibble second
    v_packed: bytes    # (cols * rank) // 2 bytes, lo nibble first, hi nibble second

    @property
    def scales(self) -> Tuple[float, ...]:
        return struct.unpack(f"<{3 * self.rank}f", self.scales_raw)


@dataclasses.dataclass(frozen=True)
class CompactEnvelope:
    """Verified decoded NTKC compact transport envelope."""

    version: int
    payload_kind: int
    codec_id: int
    flags: int
    decoded_bytes: int
    encoded_bytes: int
    content_sha256: str
    micro_boot: bytes
    decoded_payload: bytes
    rank_factor: Optional[RankFactorQ4] = None


def _is_strict_int(val: object) -> bool:
    return isinstance(val, int) and not isinstance(val, bool)


def _validate_tensor_name(name: str) -> bytes:
    if not isinstance(name, str) or not (1 <= len(name) <= MAX_FACTOR_NAME_BYTES):
        raise TKFSecurityError(f"Invalid NTKC tensor name length: {name!r}")
    if not _SAFE_TENSOR_NAME_RE.fullmatch(name) or ".." in name or "::" in name or name.endswith(":"):
        raise TKFSecurityError(f"Unsafe NTKC tensor name: {name!r}")
    raw = name.encode("ascii")
    if len(raw) > MAX_FACTOR_NAME_BYTES:
        raise TKFSecurityError("NTKC tensor name exceeds MAX_FACTOR_NAME_BYTES")
    return raw


def _validate_micro_boot(micro_boot: bytes) -> bytes:
    if not isinstance(micro_boot, (bytes, bytearray)):
        raise TKFSecurityError("micro_boot must be bytes")
    mb = bytes(micro_boot)
    if len(mb) > MAX_MICRO_BOOT_BYTES:
        raise TKFSecurityError(f"micro_boot exceeds {MAX_MICRO_BOOT_BYTES} bytes")
    for b in mb:
        if not (0x20 <= b <= 0x7E):
            raise TKFSecurityError(f"Non-printable byte in micro_boot: 0x{b:02x}")
    return mb


def _validate_scales_raw(scales_raw: bytes, rank: int) -> None:
    expected = 12 * rank
    if len(scales_raw) != expected:
        raise TKFSecurityError(f"RANK_FACTOR_Q4 scales length {len(scales_raw)} != {expected}")
    vals = struct.unpack(f"<{3 * rank}f", scales_raw)
    for idx, v in enumerate(vals):
        if not math.isfinite(v) or v < 0.0:
            raise TKFSecurityError(f"Invalid RANK_FACTOR_Q4 scale[{idx}]: {v!r}")
        bits = struct.unpack_from("<I", scales_raw, idx * 4)[0]
        if bits == 0x80000000:
            raise TKFSecurityError(f"Non-canonical -0.0 scale at index {idx}")


def _expected_rf_decoded_bytes(name_len: int, rows: int, cols: int, rank: int) -> int:
    return 1 + name_len + _RF_FIXED_HDR.size + (12 * rank) + ((rows * rank) // 2) + ((cols * rank) // 2)


def _unpack_q4_nibbles(packed: bytes) -> List[int]:
    out = [0] * (len(packed) * 2)
    j = 0
    for b in packed:
        out[j] = b & 0x0F
        out[j + 1] = b >> 4
        j += 2
    return out


def _pack_q4_nibbles(syms: List[int]) -> bytes:
    if len(syms) % 2 != 0:
        raise TKFSecurityError("Q4 nibble stream length must be even")
    out = bytearray(len(syms) // 2)
    for i in range(0, len(syms), 2):
        lo = syms[i]
        hi = syms[i + 1]
        if not (0 <= lo < 16 and 0 <= hi < 16):
            raise TKFSecurityError("Q4 symbol out of range 0..15")
        out[i >> 1] = lo | (hi << 4)
    return bytes(out)


def _build_rans_freqs(syms: List[int], alphabet: int) -> List[int]:
    if not syms:
        raise TKFSecurityError("Cannot rANS-encode empty symbol stream")
    if alphabet not in (16, 256):
        raise TKFSecurityError(f"Unsupported rANS alphabet size: {alphabet}")
    counts = [0] * alphabet
    for s in syms:
        if not (0 <= s < alphabet):
            raise TKFSecurityError(f"rANS symbol {s} out of alphabet 0..{alphabet - 1}")
        counts[s] += 1
    total = len(syms)
    freqs = [0] * alphabet
    active_syms: List[int] = []
    for s in range(alphabet):
        if counts[s] > 0:
            active_syms.append(s)
            freqs[s] = max(1, (counts[s] * RANS_M) // total)
    diff = RANS_M - sum(freqs)
    if diff > 0:
        order = sorted(
            active_syms,
            key=lambda s: (-(counts[s] * RANS_M - freqs[s] * total), -counts[s], s),
        )
        i = 0
        while diff > 0:
            freqs[order[i % len(order)]] += 1
            diff -= 1
            i += 1
    elif diff < 0:
        while diff < 0:
            candidates = [s for s in active_syms if freqs[s] > 1]
            if not candidates:
                raise TKFSecurityError("Unable to normalize rANS frequencies")
            best = max(
                candidates,
                key=lambda s: (freqs[s] * total - counts[s] * RANS_M, freqs[s], -s),
            )
            freqs[best] -= 1
            diff += 1
    assert sum(freqs) == RANS_M
    return freqs


def rans_o0_encode(syms: List[int], alphabet: int) -> bytes:
    """Encode symbol list with canonical 12-bit Order-0 rANS."""
    freqs = _build_rans_freqs(syms, alphabet)
    cum = [0] * (alphabet + 1)
    for i in range(alphabet):
        cum[i + 1] = cum[i] + freqs[i]

    x = RANS_L
    out = bytearray()
    for s in reversed(syms):
        f = freqs[s]
        c = cum[s]
        x_max = ((RANS_L >> RANS_M_BITS) << 8) * f
        while x >= x_max:
            out.append(x & 0xFF)
            x >>= 8
        x = ((x // f) << RANS_M_BITS) + (x % f) + c
    out.extend(struct.pack("<I", x))

    mask_bytes = alphabet // 8
    mask_int = 0
    active_freqs: List[int] = []
    for s, f in enumerate(freqs):
        if f > 0:
            mask_int |= 1 << s
            active_freqs.append(f)
    mask_raw = mask_int.to_bytes(mask_bytes, "little")

    # Store first (k - 1) active frequencies as tightly packed 12-bit unsigned ints;
    # the last active frequency is implicitly RANS_M - sum(first k - 1).
    n_stored = len(active_freqs) - 1
    f_bits = 0
    for idx in range(n_stored):
        f_bits |= (active_freqs[idx] & 0xFFF) << (12 * idx)
    f_len = (12 * n_stored + 7) // 8 if n_stored > 0 else 0
    f_raw = f_bits.to_bytes(f_len, "little") if f_len > 0 else b""
    return mask_raw + f_raw + bytes(out)


def rans_o0_decode(blob: bytes, n_syms: int, alphabet: int) -> List[int]:
    """Decode and canonically verify a 12-bit Order-0 rANS stream."""
    if alphabet not in (16, 256):
        raise TKFSecurityError(f"Unsupported rANS alphabet size: {alphabet}")
    if not _is_strict_int(n_syms) or n_syms <= 0:
        raise TKFSecurityError("rANS decoded symbol count must be positive")
    mask_bytes = alphabet // 8
    if len(blob) < mask_bytes + 4:
        raise TKFSecurityError("Truncated rANS stream")

    mask_int = int.from_bytes(blob[:mask_bytes], "little")
    if mask_int == 0:
        raise TKFSecurityError("Empty rANS symbol bitmask")
    active_syms = [s for s in range(alphabet) if (mask_int >> s) & 1]
    n_stored = len(active_syms) - 1
    f_len = (12 * n_stored + 7) // 8 if n_stored > 0 else 0
    stream_off = mask_bytes + f_len
    if len(blob) < stream_off + 4:
        raise TKFSecurityError("Truncated rANS frequency table or state")

    freqs = [0] * alphabet
    if n_stored > 0:
        f_bits = int.from_bytes(blob[mask_bytes:stream_off], "little")
        used_bits = 12 * n_stored
        if (f_bits >> used_bits) != 0:
            raise TKFSecurityError("Non-zero trailing bits in rANS frequency table")
        acc = 0
        for idx in range(n_stored):
            f = (f_bits >> (12 * idx)) & 0xFFF
            if f == 0:
                raise TKFSecurityError("Zero frequency for active symbol in rANS table")
            freqs[active_syms[idx]] = f
            acc += f
        if acc >= RANS_M:
            raise TKFSecurityError("rANS frequency sum reaches or exceeds M before final symbol")
        freqs[active_syms[-1]] = RANS_M - acc
    else:
        freqs[active_syms[0]] = RANS_M

    cum = [0] * (alphabet + 1)
    for i in range(alphabet):
        cum[i + 1] = cum[i] + freqs[i]
    if cum[alphabet] != RANS_M:
        raise TKFSecurityError("rANS cumulative frequency sum mismatch")

    slot2sym = [0] * RANS_M
    for s in range(alphabet):
        if freqs[s]:
            c0 = cum[s]
            c1 = cum[s + 1]
            slot2sym[c0:c1] = [s] * (c1 - c0)

    stream = blob[stream_off:]
    x = struct.unpack_from("<I", stream, len(stream) - 4)[0]
    if not (RANS_L <= x < RANS_MAX_STATE):
        raise TKFSecurityError(f"Non-canonical initial rANS state: {x}")
    pos = len(stream) - 4
    out = [0] * n_syms
    seen_mask = 0
    mask_m = RANS_M - 1
    for i in range(n_syms):
        slot = x & mask_m
        s = slot2sym[slot]
        out[i] = s
        seen_mask |= 1 << s
        x = freqs[s] * (x >> RANS_M_BITS) + slot - cum[s]
        while x < RANS_L:
            if pos == 0:
                raise TKFSecurityError("Unexpected end of rANS bitstream")
            pos -= 1
            x = (x << 8) | stream[pos]
    if pos != 0 or x != RANS_L:
        raise TKFSecurityError(f"Non-canonical rANS termination (pos={pos}, state={x})")
    if seen_mask != mask_int:
        raise TKFSecurityError("Phantom unused active symbol in rANS bitmask")
    return out


def _canonical_rank_factor_bytes(rf: RankFactorQ4) -> bytes:
    name_raw = _validate_tensor_name(rf.name)
    if not (_is_strict_int(rf.rows) and _is_strict_int(rf.cols) and _is_strict_int(rf.rank)):
        raise TKFSecurityError("RANK_FACTOR_Q4 dimensions must be strict integers")
    if not (_is_strict_int(rf.qbits) and _is_strict_int(rf.zero_point)):
        raise TKFSecurityError("RANK_FACTOR_Q4 qbits/zero_point must be strict integers")
    if not (1 <= rf.rows <= MAX_FACTOR_DIM and 1 <= rf.cols <= MAX_FACTOR_DIM):
        raise TKFSecurityError("RANK_FACTOR_Q4 dimensions out of bounds")
    if not (1 <= rf.rank <= MAX_FACTOR_RANK):
        raise TKFSecurityError("RANK_FACTOR_Q4 rank out of bounds")
    if rf.qbits != 4 or not (0 <= rf.zero_point <= 15):
        raise TKFSecurityError("RANK_FACTOR_Q4 requires qbits==4 and 0 <= zero_point <= 15")
    if (rf.rows * rf.rank) % 2 != 0 or (rf.cols * rf.rank) % 2 != 0:
        raise TKFSecurityError("RANK_FACTOR_Q4 nibble counts must be even")
    _validate_scales_raw(rf.scales_raw, rf.rank)
    if len(rf.u_packed) != (rf.rows * rf.rank) // 2:
        raise TKFSecurityError("RANK_FACTOR_Q4 u_packed length mismatch")
    if len(rf.v_packed) != (rf.cols * rf.rank) // 2:
        raise TKFSecurityError("RANK_FACTOR_Q4 v_packed length mismatch")
    return (
        struct.pack("<B", len(name_raw))
        + name_raw
        + _RF_FIXED_HDR.pack(rf.rows, rf.cols, rf.rank, rf.qbits, rf.zero_point)
        + rf.scales_raw
        + rf.u_packed
        + rf.v_packed
    )


def _parse_canonical_rank_factor_bytes(decoded: bytes) -> RankFactorQ4:
    if len(decoded) < 1 + _RF_FIXED_HDR.size:
        raise TKFSecurityError("Truncated RANK_FACTOR_Q4 payload")
    name_len = decoded[0]
    if not (1 <= name_len <= MAX_FACTOR_NAME_BYTES):
        raise TKFSecurityError("Invalid RANK_FACTOR_Q4 name_len")
    pos = 1
    if len(decoded) < pos + name_len + _RF_FIXED_HDR.size:
        raise TKFSecurityError("Truncated RANK_FACTOR_Q4 header")
    try:
        name = decoded[pos : pos + name_len].decode("ascii")
    except UnicodeDecodeError as exc:
        raise TKFSecurityError("Non-ASCII RANK_FACTOR_Q4 name") from exc
    _validate_tensor_name(name)
    pos += name_len
    rows, cols, rank, qbits, zero_point = _RF_FIXED_HDR.unpack_from(decoded, pos)
    pos += _RF_FIXED_HDR.size
    if not (1 <= rows <= MAX_FACTOR_DIM and 1 <= cols <= MAX_FACTOR_DIM):
        raise TKFSecurityError("RANK_FACTOR_Q4 dimensions out of bounds")
    if not (1 <= rank <= MAX_FACTOR_RANK):
        raise TKFSecurityError("RANK_FACTOR_Q4 rank out of bounds")
    if qbits != 4 or not (0 <= zero_point <= 15):
        raise TKFSecurityError("RANK_FACTOR_Q4 requires qbits==4 and 0 <= zero_point <= 15")
    if (rows * rank) % 2 != 0 or (cols * rank) % 2 != 0:
        raise TKFSecurityError("RANK_FACTOR_Q4 nibble counts must be even")
    scales_len = 12 * rank
    u_len = (rows * rank) // 2
    v_len = (cols * rank) // 2
    if len(decoded) != pos + scales_len + u_len + v_len:
        raise TKFSecurityError("RANK_FACTOR_Q4 decoded byte length mismatch")
    scales_raw = decoded[pos : pos + scales_len]
    _validate_scales_raw(scales_raw, rank)
    pos += scales_len
    u_packed = decoded[pos : pos + u_len]
    v_packed = decoded[pos + u_len :]
    return RankFactorQ4(
        name=name,
        rows=rows,
        cols=cols,
        rank=rank,
        qbits=qbits,
        zero_point=zero_point,
        scales_raw=scales_raw,
        u_packed=u_packed,
        v_packed=v_packed,
    )


def _strict_json_object_pairs(pairs: List[Tuple[str, object]]) -> Dict[str, object]:
    out: Dict[str, object] = {}
    for k, v in pairs:
        if k in out:
            raise TKFSecurityError(f"Duplicate SafeTensors JSON key: {k!r}")
        out[k] = v
    return out


def _reject_json_constant(val: str) -> object:
    raise TKFSecurityError(f"Non-standard JSON constant rejected in SafeTensors header: {val!r}")


def import_rank_factor_safetensors(blob: bytes, *, zero_point: int = 8) -> RankFactorQ4:
    """Import a Q4 rank-r factorized SafeTensors payload (::<scales|u_q4|v_q4>).

    Note: raw SafeTensors payloads do not carry an explicit quantization zero-point;
    zero_point is supplied out-of-band (defaulting to 8 for symmetric offset-8 Q4).
    """
    if len(blob) > MAX_FILE_BYTES:
        raise TKFSecurityError(f"SafeTensors input exceeds MAX_FILE_BYTES ({MAX_FILE_BYTES})")
    if not _is_strict_int(zero_point) or not (0 <= zero_point <= 15):
        raise TKFSecurityError(f"Invalid zero_point: {zero_point!r}")
    if len(blob) < 8:
        raise TKFSecurityError("Truncated SafeTensors file")
    hlen = struct.unpack_from("<Q", blob, 0)[0]
    if hlen == 0 or hlen > 1_048_576 or 8 + hlen > len(blob):
        raise TKFSecurityError("Invalid SafeTensors header length")
    try:
        hdr = json.loads(
            blob[8 : 8 + hlen].decode("utf-8"),
            object_pairs_hook=_strict_json_object_pairs,
            parse_constant=_reject_json_constant,
        )
    except TKFSecurityError:
        raise
    except Exception as exc:
        raise TKFSecurityError("Invalid SafeTensors JSON header") from exc
    if not isinstance(hdr, dict):
        raise TKFSecurityError("SafeTensors header must be a JSON object")

    if "__metadata__" in hdr:
        meta = hdr["__metadata__"]
        if not isinstance(meta, dict) or not all(
            isinstance(mk, str) and isinstance(mv, str) for mk, mv in meta.items()
        ):
            raise TKFSecurityError("SafeTensors __metadata__ must be a dict[str, str]")

    body = blob[8 + hlen :]
    tensor_keys = [k for k in hdr if k != "__metadata__"]
    if len(tensor_keys) != 3:
        raise TKFSecurityError(f"Expected exactly 3 tensor entries (scales, u_q4, v_q4), got {len(tensor_keys)}")

    prefixes = set()
    for k in tensor_keys:
        if "::" not in k:
            raise TKFSecurityError(f"Expected '<name>::<scales|u_q4|v_q4>' key, got {k!r}")
        prefix, _suffix = k.rsplit("::", 1)
        prefixes.add(prefix)
    if len(prefixes) != 1:
        raise TKFSecurityError(f"Expected exactly 1 factorized tensor prefix, got {len(prefixes)}")
    name = next(iter(prefixes))
    _validate_tensor_name(name)

    req_keys = (f"{name}::scales", f"{name}::u_q4", f"{name}::v_q4")
    if set(tensor_keys) != set(req_keys):
        raise TKFSecurityError(f"Unexpected SafeTensors keys; expected {req_keys!r}")

    spans: List[Tuple[int, int]] = []

    def _slice(entry: object, want_dtype: str) -> Tuple[List[int], bytes]:
        if not isinstance(entry, dict):
            raise TKFSecurityError("SafeTensors tensor entry must be a JSON object")
        if entry.get("dtype") != want_dtype:
            raise TKFSecurityError(f"Unexpected dtype {entry.get('dtype')!r} != {want_dtype!r}")
        shape = entry.get("shape")
        offs = entry.get("data_offsets")
        if not (isinstance(shape, list) and len(shape) == 1 and _is_strict_int(shape[0])):
            raise TKFSecurityError(f"Expected 1D integer shape in SafeTensors entry: {shape!r}")
        if not (isinstance(offs, list) and len(offs) == 2 and all(_is_strict_int(x) for x in offs)):
            raise TKFSecurityError(f"Invalid integer data_offsets in SafeTensors entry: {offs!r}")
        s, e = offs
        if not (0 <= s <= e <= len(body)):
            raise TKFSecurityError("SafeTensors data_offsets out of bounds")
        spans.append((s, e))
        return shape, body[s:e]

    sc_shape, scales_raw = _slice(hdr[req_keys[0]], "F32")
    u_shape, u_packed = _slice(hdr[req_keys[1]], "U8")
    v_shape, v_packed = _slice(hdr[req_keys[2]], "U8")

    # Enforce zero-slack, zero-overlap contiguous partition of SafeTensors body [0, len(body)).
    spans.sort()
    cursor = 0
    for s, e in spans:
        if s != cursor:
            raise TKFSecurityError(f"SafeTensors data_offsets gap or overlap at {s} != {cursor}")
        cursor = e
    if cursor != len(body):
        raise TKFSecurityError(f"SafeTensors trailing slack bytes: {len(body) - cursor}")

    if sc_shape[0] <= 0 or sc_shape[0] % 3 != 0 or len(scales_raw) != 4 * sc_shape[0]:
        raise TKFSecurityError("Invalid scales shape/bytes in SafeTensors")
    rank = sc_shape[0] // 3
    if len(u_packed) != u_shape[0] or len(v_packed) != v_shape[0]:
        raise TKFSecurityError("u_q4/v_q4 byte length disagrees with shape")
    total_u_nibs = len(u_packed) * 2
    total_v_nibs = len(v_packed) * 2
    if total_u_nibs % rank != 0 or total_v_nibs % rank != 0:
        raise TKFSecurityError("u_q4/v_q4 nibble count not divisible by rank")
    rows = total_u_nibs // rank
    cols = total_v_nibs // rank
    rf = RankFactorQ4(
        name=name,
        rows=rows,
        cols=cols,
        rank=rank,
        qbits=4,
        zero_point=zero_point,
        scales_raw=scales_raw,
        u_packed=u_packed,
        v_packed=v_packed,
    )
    _canonical_rank_factor_bytes(rf)
    return rf


def export_rank_factor_safetensors(rf: RankFactorQ4) -> bytes:
    """Export RankFactorQ4 back to canonical 8-byte-padded SafeTensors (bit-exact round-trip).

    Note: SafeTensors carries scales, u_q4, and v_q4 directly without a separate zero_point
    tensor; callers using a non-default zero_point (!= 8) track it out-of-band on re-import.
    """
    _canonical_rank_factor_bytes(rf)
    sc_len = len(rf.scales_raw)
    u_len = len(rf.u_packed)
    v_len = len(rf.v_packed)
    hdr_obj = {
        f"{rf.name}::scales": {"dtype": "F32", "shape": [3 * rf.rank], "data_offsets": [0, sc_len]},
        f"{rf.name}::u_q4": {"dtype": "U8", "shape": [u_len], "data_offsets": [sc_len, sc_len + u_len]},
        f"{rf.name}::v_q4": {"dtype": "U8", "shape": [v_len], "data_offsets": [sc_len + u_len, sc_len + u_len + v_len]},
    }
    hdr_bytes = json.dumps(hdr_obj, separators=(",", ":"), ensure_ascii=True).encode("utf-8")
    pad = (-len(hdr_bytes)) % 8
    if pad:
        hdr_bytes += b" " * pad
    return struct.pack("<Q", len(hdr_bytes)) + hdr_bytes + rf.scales_raw + rf.u_packed + rf.v_packed


def encode_compact_rank_factor(
    rf: RankFactorQ4,
    *,
    codec_id: int = CODEC_RANS_O0,
    micro_boot: bytes = b"NTKC1:Q4SVD",
) -> bytes:
    """Encode a RankFactorQ4 patch into a minimal-boot, max-compression NTKC envelope."""
    mb = _validate_micro_boot(micro_boot)
    decoded_payload = _canonical_rank_factor_bytes(rf)
    name_raw = rf.name.encode("ascii")

    if codec_id == CODEC_RAW:
        encoded_body = decoded_payload
    elif codec_id == CODEC_RANS_O0:
        u_rans = rans_o0_encode(_unpack_q4_nibbles(rf.u_packed), 16)
        v_rans = rans_o0_encode(_unpack_q4_nibbles(rf.v_packed), 16)
        encoded_body = (
            struct.pack("<B", len(name_raw))
            + name_raw
            + _RF_FIXED_HDR.pack(rf.rows, rf.cols, rf.rank, rf.qbits, rf.zero_point)
            + rf.scales_raw
            + struct.pack("<I", len(u_rans))
            + u_rans
            + v_rans
        )
    else:
        raise TKFSecurityError(f"Unsupported codec_id for RANK_FACTOR_Q4: {codec_id}")

    flags = FLAG_HAS_MICRO_BOOT if mb else 0
    mb_section = (struct.pack("<B", len(mb)) + mb) if mb else b""
    prefix = struct.pack(
        "<4sBBBBII",
        COMPACT_MAGIC,
        COMPACT_VERSION,
        PAYLOAD_RANK_FACTOR_Q4,
        codec_id,
        flags,
        len(decoded_payload),
        len(encoded_body),
    )
    digest = hashlib.sha256(prefix + mb_section + decoded_payload).digest()
    out = prefix + digest + mb_section + encoded_body
    if len(out) > MAX_FILE_BYTES:
        raise TKFSecurityError(f"Encoded NTKC envelope exceeds MAX_FILE_BYTES ({MAX_FILE_BYTES})")
    return out


def encode_compact_tkf(
    tkf_bytes: bytes,
    *,
    codec_id: int = CODEC_RANS_O0,
    micro_boot: bytes = b"NTKC1:TKF",
) -> bytes:
    """Wrap a verified NAGI-TKF v1-rc1 (.ntkf) binary inside an opt-in NTKC compressed envelope.

    Defaults to CODEC_RANS_O0 for full cross-verification parity with the pure-std Rust verifier.
    """
    decode_tkf(tkf_bytes)
    mb = _validate_micro_boot(micro_boot)

    if codec_id == CODEC_RAW:
        encoded_body = bytes(tkf_bytes)
    elif codec_id == CODEC_RANS_O0:
        encoded_body = rans_o0_encode(list(tkf_bytes), 256)
    elif codec_id == CODEC_ZLIB_DEFLATE:
        encoded_body = zlib.compress(tkf_bytes, level=9)
    else:
        raise TKFSecurityError(f"Unsupported codec_id for TKF_CONTAINER: {codec_id}")

    flags = FLAG_HAS_MICRO_BOOT if mb else 0
    mb_section = (struct.pack("<B", len(mb)) + mb) if mb else b""
    prefix = struct.pack(
        "<4sBBBBII",
        COMPACT_MAGIC,
        COMPACT_VERSION,
        PAYLOAD_TKF_CONTAINER,
        codec_id,
        flags,
        len(tkf_bytes),
        len(encoded_body),
    )
    digest = hashlib.sha256(prefix + mb_section + tkf_bytes).digest()
    out = prefix + digest + mb_section + encoded_body
    if len(out) > MAX_FILE_BYTES:
        raise TKFSecurityError(f"Encoded NTKC envelope exceeds MAX_FILE_BYTES ({MAX_FILE_BYTES})")
    return out


def _bounded_zlib_decompress(encoded: bytes, expected_len: int) -> bytes:
    dobj = zlib.decompressobj()
    out = dobj.decompress(encoded, expected_len + 1)
    if len(out) > expected_len or dobj.unconsumed_tail:
        raise TKFSecurityError("zlib decompression exceeded declared decoded_bytes (bomb guard)")
    if not dobj.eof:
        raise TKFSecurityError("Truncated zlib stream in NTKC")
    if dobj.unused_data:
        raise TKFSecurityError("Trailing unused data in zlib stream")
    tail = dobj.flush()
    if tail:
        out += tail
    if len(out) != expected_len:
        raise TKFSecurityError(f"zlib decoded length {len(out)} != declared {expected_len}")
    return out


def decode_compact(
    blob: bytes,
    *,
    allow_compressed: bool = False,
    max_decoded_bytes: int = DEFAULT_MAX_DECODED_BYTES,
    verify_inner_tkf: bool = True,
) -> CompactEnvelope:
    """Verify and decode an opt-in NTKC compact transport envelope.

    Fails closed unless allow_compressed is strictly True.
    """
    if allow_compressed is not True:
        raise TKFSecurityError(
            "NTKC compact compressed profile is opt-in and refused by default; pass allow_compressed=True"
        )
    if not _is_strict_int(max_decoded_bytes) or not (1 <= max_decoded_bytes <= HARD_MAX_DECODED_BYTES):
        raise TKFSecurityError(f"Invalid max_decoded_bytes bound: {max_decoded_bytes}")
    if len(blob) > MAX_FILE_BYTES:
        raise TKFSecurityError(f"NTKC input exceeds MAX_FILE_BYTES ({MAX_FILE_BYTES})")
    if len(blob) < COMPACT_HEADER_SIZE:
        raise TKFSecurityError("Truncated NTKC header")

    magic, ver, kind, codec_id, flags, decoded_bytes, encoded_bytes, digest = _COMPACT_HDR.unpack_from(blob, 0)
    if magic != COMPACT_MAGIC:
        raise TKFSecurityError(f"Bad NTKC magic: {magic!r}")
    if ver != COMPACT_VERSION:
        raise TKFSecurityError(f"Unsupported NTKC version: {ver}")
    if kind not in PAYLOAD_KIND_NAMES:
        raise TKFSecurityError(f"Unknown NTKC payload_kind: {kind}")
    if codec_id not in CODEC_NAMES:
        raise TKFSecurityError(f"Unknown NTKC codec_id: {codec_id}")
    if (flags & ~FLAG_HAS_MICRO_BOOT) != 0:
        raise TKFSecurityError(f"Reserved NTKC flags set: 0x{flags:02x}")
    if not (1 <= decoded_bytes <= max_decoded_bytes):
        raise TKFSecurityError(
            f"NTKC decoded_bytes {decoded_bytes} outside allowed bound [1, {max_decoded_bytes}]"
        )
    if encoded_bytes == 0:
        raise TKFSecurityError("NTKC encoded_bytes cannot be zero")

    pos = COMPACT_HEADER_SIZE
    mb_section = b""
    micro_boot = b""
    if flags & FLAG_HAS_MICRO_BOOT:
        if pos >= len(blob):
            raise TKFSecurityError("Truncated NTKC micro_boot length")
        mb_len = blob[pos]
        if not (1 <= mb_len <= MAX_MICRO_BOOT_BYTES):
            raise TKFSecurityError(f"Invalid NTKC micro_boot length: {mb_len}")
        if pos + 1 + mb_len > len(blob):
            raise TKFSecurityError("Truncated NTKC micro_boot payload")
        micro_boot = _validate_micro_boot(blob[pos + 1 : pos + 1 + mb_len])
        mb_section = blob[pos : pos + 1 + mb_len]
        pos += 1 + mb_len

    if pos + encoded_bytes != len(blob):
        raise TKFSecurityError(
            f"NTKC size mismatch: header expects {pos + encoded_bytes} bytes, got {len(blob)}"
        )
    body = blob[pos:]

    rf: Optional[RankFactorQ4] = None
    if kind == PAYLOAD_TKF_CONTAINER:
        if codec_id == CODEC_RAW:
            if len(body) != decoded_bytes:
                raise TKFSecurityError("RAW TKF_CONTAINER length mismatch")
            decoded_payload = body
        elif codec_id == CODEC_RANS_O0:
            decoded_payload = bytes(rans_o0_decode(body, decoded_bytes, 256))
        elif codec_id == CODEC_ZLIB_DEFLATE:
            try:
                decoded_payload = _bounded_zlib_decompress(body, decoded_bytes)
            except zlib.error as exc:
                raise TKFSecurityError(f"Corrupt zlib stream in NTKC: {exc}") from exc
        else:
            raise TKFSecurityError(f"Unsupported codec_id {codec_id} for TKF_CONTAINER")
    elif kind == PAYLOAD_RANK_FACTOR_Q4:
        if codec_id == CODEC_RAW:
            if len(body) != decoded_bytes:
                raise TKFSecurityError("RAW RANK_FACTOR_Q4 length mismatch")
            decoded_payload = body
            rf = _parse_canonical_rank_factor_bytes(decoded_payload)
        elif codec_id == CODEC_RANS_O0:
            if len(body) < 1 + _RF_FIXED_HDR.size + 4:
                raise TKFSecurityError("Truncated RANS_O0 RANK_FACTOR_Q4 body")
            nlen = body[0]
            if not (1 <= nlen <= MAX_FACTOR_NAME_BYTES):
                raise TKFSecurityError("Invalid RANK_FACTOR_Q4 name length")
            bpos = 1
            if len(body) < bpos + nlen + _RF_FIXED_HDR.size:
                raise TKFSecurityError("Truncated RANK_FACTOR_Q4 header")
            try:
                name = body[bpos : bpos + nlen].decode("ascii")
            except UnicodeDecodeError as exc:
                raise TKFSecurityError("Non-ASCII RANK_FACTOR_Q4 name") from exc
            _validate_tensor_name(name)
            bpos += nlen
            rows, cols, rank, qbits, zero_point = _RF_FIXED_HDR.unpack_from(body, bpos)
            bpos += _RF_FIXED_HDR.size
            if not (1 <= rows <= MAX_FACTOR_DIM and 1 <= cols <= MAX_FACTOR_DIM):
                raise TKFSecurityError("RANK_FACTOR_Q4 dimensions out of bounds")
            if not (1 <= rank <= MAX_FACTOR_RANK):
                raise TKFSecurityError("RANK_FACTOR_Q4 rank out of bounds")
            if qbits != 4 or not (0 <= zero_point <= 15):
                raise TKFSecurityError("RANK_FACTOR_Q4 requires qbits==4 and 0 <= zero_point <= 15")
            if (rows * rank) % 2 != 0 or (cols * rank) % 2 != 0:
                raise TKFSecurityError("RANK_FACTOR_Q4 nibble counts must be even")
            # Pre-decode bomb guard: verify implied canonical decoded length equals header decoded_bytes
            # (already bounded by max_decoded_bytes) BEFORE invoking rANS decode!
            expected_decoded = _expected_rf_decoded_bytes(nlen, rows, cols, rank)
            if expected_decoded != decoded_bytes:
                raise TKFSecurityError(
                    f"RANK_FACTOR_Q4 implied decoded length {expected_decoded} != header {decoded_bytes}"
                )
            scales_len = 12 * rank
            if len(body) < bpos + scales_len + 4:
                raise TKFSecurityError("Truncated RANK_FACTOR_Q4 scales or u_rans_len")
            scales_raw = body[bpos : bpos + scales_len]
            _validate_scales_raw(scales_raw, rank)
            bpos += scales_len
            u_rans_len = struct.unpack_from("<I", body, bpos)[0]
            bpos += 4
            if u_rans_len == 0 or bpos + u_rans_len >= len(body):
                raise TKFSecurityError("Invalid u_rans_len in RANK_FACTOR_Q4")
            u_rans_blob = body[bpos : bpos + u_rans_len]
            v_rans_blob = body[bpos + u_rans_len :]
            u_syms = rans_o0_decode(u_rans_blob, rows * rank, 16)
            v_syms = rans_o0_decode(v_rans_blob, cols * rank, 16)
            rf = RankFactorQ4(
                name=name,
                rows=rows,
                cols=cols,
                rank=rank,
                qbits=qbits,
                zero_point=zero_point,
                scales_raw=scales_raw,
                u_packed=_pack_q4_nibbles(u_syms),
                v_packed=_pack_q4_nibbles(v_syms),
            )
            decoded_payload = _canonical_rank_factor_bytes(rf)
        else:
            raise TKFSecurityError(f"Unsupported codec_id {codec_id} for RANK_FACTOR_Q4")
    else:
        raise TKFSecurityError(f"Unsupported NTKC payload_kind {kind}")

    expected_digest = hashlib.sha256(blob[:16] + mb_section + decoded_payload).digest()
    if expected_digest != digest:
        raise TKFSecurityError("NTKC content_sha256 digest mismatch")

    if kind == PAYLOAD_TKF_CONTAINER and verify_inner_tkf:
        decode_tkf(decoded_payload)

    return CompactEnvelope(
        version=ver,
        payload_kind=kind,
        codec_id=codec_id,
        flags=flags,
        decoded_bytes=decoded_bytes,
        encoded_bytes=encoded_bytes,
        content_sha256=digest.hex(),
        micro_boot=micro_boot,
        decoded_payload=decoded_payload,
        rank_factor=rf,
    )
