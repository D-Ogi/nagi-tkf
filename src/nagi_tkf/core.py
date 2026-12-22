"""NAGI-TKF v1-rc1 - Nagi Tensor-Knowledge Format core binary encoder, verifier, and decoder.

Zero-trust, fail-closed, stdlib-only binary tensor-hypergraph and epistemic knowledge container.
- Zero compression (1.0x), 64-byte section & columnar SoA array alignment (zero-copy mmap/SIMD/GPU).
- 20 canonical sections (`BOOT..CERT`) with a 0-entropy pinned Page-0 `BOOT` descriptor (`section[0]`,
  offset 1216, `0 B` or exact `CANONICAL_BOOT_V1` `<= 2,880 B` fitting inside OS Page 0 `[0..4096)`).
- Dual profiles: SEMANTIC_TENSOR (default: 0-byte TOKS + RELT + INT8 FACT) and VERBATIM (k-bit TOKS).
- Exact dynamic k-bit fixed-width packing on TOKS, MAST, RELT (zero trailing padding bits, canonical k).
- Zero-decode on-wire lookup & bidirectional graph indexes: SYMT.offsets, LIDX, ECSR, RCSR.
- Native 64-byte aligned epistemic sections: EROL (L2 edge roles), KOBJ (knowledge objects & uses DAG),
  OPDF (declarative operator schemas/extensions), and CERT (independent step-by-step proof certificates).
- Zero eval/pickle, zero recursion, zero external references, zero gap/padding/trailing slack.
"""

from __future__ import annotations

import dataclasses
import hashlib
import json
import math
import os
import pathlib
import re
import stat
import struct
from typing import Any, Dict, Iterator, List, Optional, Sequence, Tuple

from . import epistemic_kernel as ek

# ---- Wire Constants ----
MAGIC = b"NAGITKF\x01"
MINOR_VERSION = 1  # v1-rc1
SECTION_ALIGN = 64

PROFILE_SEMANTIC_TENSOR = 0  # DEFAULT: 0-byte TOKS, compact SYMT + MAST + ECSR + RCSR + HYPE + RELT + FACT
PROFILE_VERBATIM = 1         # Full exact k-bit packed TOKS + SYMT + all semantic tensors
PROFILE_NAMES = {
    PROFILE_SEMANTIC_TENSOR: "SEMANTIC_TENSOR",
    PROFILE_VERBATIM: "VERBATIM",
}
PROFILE_BY_NAME = {
    "semantic": PROFILE_SEMANTIC_TENSOR,
    "semantic_tensor": PROFILE_SEMANTIC_TENSOR,
    "verbatim": PROFILE_VERBATIM,
}

HEADER_SIZE = 80
TOC_ENTRY_SIZE = 56
CANONICAL_TAGS: Tuple[bytes, ...] = (
    b"BOOT",
    b"ARTS",
    b"SYMT",
    b"LIDX",
    b"NODE",
    b"TOKS",
    b"MATH",
    b"MAST",
    b"ECSR",
    b"RCSR",
    b"HYPE",
    b"SMTX",
    b"RELT",
    b"FACT",
    b"FEAT",
    b"COVG",
    b"EROL",
    b"KOBJ",
    b"OPDF",
    b"CERT",
)
CANONICAL_BOOT_MAX_BYTES = 2880  # 1216 + 2880 == 4096 (OS Page 0 fit)
FEAT_DIMS = 12
NONE_U32 = 0xFFFFFFFF
NONE_U16 = 0xFFFF
TOKEN_MATH_BIT = 0x80000000

NODE_FLAG_HAS_LABEL = 0x01
NODE_FLAG_HAS_MATH_AST = 0x02
NODE_FLAG_PROVED = 0x08
NODE_FLAG_ALLOWED_MASK = NODE_FLAG_HAS_LABEL | NODE_FLAG_HAS_MATH_AST | NODE_FLAG_PROVED

# ---- Hard Pre-Allocation Security Limits ----
MAX_FILE_BYTES = 16 * 1024 * 1024        # 16 MiB per single .ntkf document
MAX_SECTIONS = 24
MAX_ARTIFACTS = 64
MAX_STRINGS = 262_144
MAX_STRING_BYTES = 131_072               # 128 KiB per single symbol
MAX_SYMT_POOL_BYTES = 8 * 1024 * 1024    # 8 MiB total symbol pool
MAX_NODES = 65_536
MAX_TOKENS = 1_048_576
MAX_MATH_EXPRS = 131_072
MAX_AST_NODES = 1_048_576
MAX_AST_DEPTH = 64
MAX_EDGES = 524_288
MAX_HYPEREDGES = 65_536
MAX_HYPEREDGE_MEMBERS = 524_288
MAX_SMTX_NNZ = 1_048_576
MAX_RELATIONS = 262_144
MAX_FACT_CONCEPTS = 4_096
MAX_FACT_RANK = 64
MAX_FACT_RESIDUAL = 131_072
MAX_KOBJS = ek.MAX_KB_OBJECTS
MAX_OPDFS = 128
MAX_CERTS = 4_096
MAX_EPISTEMIC_BLOB_BYTES = 4 * 1024 * 1024

# ---- Artifact Name Hygiene ----
_SAFE_ART_NAME_RE = re.compile(r"^[A-Za-z0-9._-]{1,128}\Z")

# Trojan Source / Bidi override control codepoints forbidden in SYMT
_FORBIDDEN_BIDI_CPS = frozenset({
    0x061C,  # ARABIC LETTER MARK
    0x200E,  # LEFT-TO-RIGHT MARK
    0x200F,  # RIGHT-TO-LEFT MARK
    0x202A, 0x202B, 0x202C, 0x202D, 0x202E,  # LRE..RLO
    0x2066, 0x2067, 0x2068, 0x2069,          # LRI..PDI
})

# ---- Enumerations ----
ART_ROLE_LEAN = 3
ART_FLAG_EXACT_TEXT = 0x01  # SPEC 4.4: the tokens carry the exact bytes; the BOOT descriptor lists no ARTS flags
ART_ROLE_NAMES = {
    0: "PRIMARY_TEX",
    1: "COMPANION_DOC",
    2: "PROVENANCE_BINARY",
    3: "LEAN_SCOPE_DOC",
}

NODE_KIND_NAMES = {
    0: "ROOT",
    1: "PART",
    2: "SECTION",
    3: "SUBSECTION",
    4: "PARAGRAPH",
    5: "ABSTRACT",
    6: "DEFINITION",
    7: "LEMMA",
    8: "PROPOSITION",
    9: "THEOREM",
    10: "COROLLARY",
    11: "PROOF",
    12: "EXAMPLE",
    13: "REMARK",
    14: "EQUATION",
    15: "FIGURE_GRAPH",
    16: "CITATION",
    17: "ARTIFACT_DOC",
    18: "PREAMBLE_MACRO",
    19: "PROSE_CLAIM",
}
NODE_KIND_BY_NAME = {v: k for k, v in NODE_KIND_NAMES.items()}

MATH_MODE_NAMES = {
    0: "INLINE",
    1: "DISPLAY",
    2: "EQUATION_ENV",
    3: "ALIGN_ENV",
    4: "TIKZ_GEOM",
}

MAST_OP_NAMES = {
    0: "SEQ",
    1: "IDENT",
    2: "NUMBER",
    3: "OP_BIN",
    4: "OP_UNARY",
    5: "REL",
    6: "SUP",
    7: "SUB",
    8: "FRAC",
    9: "BIG_OP",
    10: "FUNC_CALL",
    11: "DELIM_GROUP",
    12: "SET_TUPLE",
    13: "MATRIX_CASES",
    14: "QUANTIFIER",
    15: "ACCENT_DECOR",
    16: "TEXT_ANNOT",
    17: "CMD_SYM",
    18: "TIKZ_PRIM",
}
MAST_OP_BY_NAME = {v: k for k, v in MAST_OP_NAMES.items()}

EDGE_TYPE_NAMES = {
    0: "CONTAINS",
    1: "PROVES",
    2: "REF_DEP",
    3: "CITES",
    4: "DEFINES_SYM",
    5: "SEQ_NEXT",
    6: "COMPANION_DOC",
}
EDGE_TYPE_BY_NAME = {v: k for k, v in EDGE_TYPE_NAMES.items()}

HE_KIND_NAMES = {
    0: "PROOF_BUNDLE",
    1: "SECTION_CLUSTER",
    2: "CONCEPT_HUB",
}

HE_ROLE_NAMES = {
    0: "CLAIM",
    1: "PROOF",
    2: "DEPENDS_ON",
    3: "CITES",
    4: "MEMBER",
}

REL_TYPE_NAMES = {
    0: "PROVES",
    1: "DEFINES",
    2: "BOUNDS",
    3: "USES",
    4: "CITES",
    5: "CONTAINS_TERM",
    6: "EQUALS_EXPR",
    7: "RELATED_CONCEPT",
}
REL_TYPE_BY_NAME = {v: k for k, v in REL_TYPE_NAMES.items()}

FEAT_DIM_NAMES = (
    "kind_id",
    "tree_depth",
    "in_deg_ref",
    "out_deg_ref",
    "proof_cone_size",
    "expr_count",
    "ast_node_count",
    "max_ast_depth",
    "distinct_math_syms",
    "token_count",
    "pagerank_x1000",
    "byte_span_log2",
)

# L2 Edge Role enum (parallel to ECSR inside EROL)
EDGE_ROLE_ENUM: Dict[str, int] = {
    "CONTEXTUAL_REF": 0,
    "SUMMARY_MENTION": 1,
    "DEFINITION_USE": 2,
    "PREMISE_SETUP": 3,
    "LOGICAL_PREMISE": 4,
    "PROOF_STEP": 5,
    "PROOF_OF_TARGET": 6,
}
EDGE_ROLE_NAMES: Dict[int, str] = {v: k for k, v in EDGE_ROLE_ENUM.items()}

RECORD_KIND_LIST: Tuple[str, ...] = (
    "AXIOM",
    "DEFINITION",
    "OPERATOR_DEF",
    "LEMMA",
    "THEOREM",
    "SOLUTION",
    "MEASUREMENT_DESIGN",
    "IMPOSSIBILITY",
    "OBLIGATION",
)
RECORD_KIND_ENUM: Dict[str, int] = {k: i for i, k in enumerate(RECORD_KIND_LIST)}

OP_KIND_LIST: Tuple[str, ...] = ("MACRO_SCHEMA", "ALGEBRA_EXTENSION")
OP_KIND_ENUM: Dict[str, int] = {k: i for i, k in enumerate(OP_KIND_LIST)}

STEP_RULE_LIST: Tuple[str, ...] = (
    "POLY_EQ",
    "LIMIT_EVAL",
    "AFFINE_LAW_PROOF",
    "INDUCTION_POWER_PROOF",
    "APPLY_LEMMA",
    "LOCAL_EXTREMUM_CERT",
    "GLOBAL_SOS_CERT",
    "TWO_WORLDS_SPLIT",
    "MEASUREMENT_OPTIMALITY_CERT",
    "INEXPRESSIBILITY_CERT",
    "DUAL_EXTENSION_SOUNDNESS",
    "TENSOR_NON_DEGEN_BRIDGE",
    "FINITE_HITTING_SET_CERT",
)
STEP_RULE_ENUM: Dict[str, int] = {k: i for i, k in enumerate(STEP_RULE_LIST)}


def _build_canonical_boot_v1() -> bytes:
    """Build the frozen, 0-entropy, 100% passive Page-0 BOOT descriptor from single-source wire tables."""
    sec_specs = (
        "BOOT|pin",
        "ARTS|s:I:n;r:IBBHQ32sI:n",
        "SYMT|z:II:S,P;I:S+1;p;y:P",
        "LIDX|z:I:L;?L{I:L;p;I:L}",
        "NODE|s:I:N;r:BBHIIIIIII:N",
        "TOKS|s:IBBBB:T,k;k:T:k",
        "MATH|s:IIBBH:M,nl,rm;sw:rm{0:r:BHH:M|1:r:BII:M};r:II:nl",
        "MAST|s:IBBBB:A,ko,kp,ks;k:A:ko,kp,ks",
        "ECSR|z:II:N,E;I:N+1;p;?E{I:E;p;B:E;p;H:E}",
        "RCSR|=ECSR",
        "HYPE|s:II:H,B;B:H;I:H;I:H+1;I:B;B:B",
        "SMTX|z:IIIBB:N,S,Z,sw,fw;I:N+1;p;?Z{w:sw:Z;p;w:fw:Z}",
        "RELT|s:IBBBBBBBB:R,kh,kr,kt,ks,kw;k:R:kh,kr,kt,ks,kw",
        "FACT|z:IIIIfff:N,C,r,q,rs,ep,fe;?C{I:C;p};?r{f:r;p;f:r;p;f:r;p;b:N*r;p;b:C*r;p};?q{I:q;p;I:q;p;h:q}",
        "FEAT|z:II:N,D;f:N*D",
        "COVG|s:I:K;r:IIIIII:K",
        "EROL|z:II:E;B:E",
        "KOBJ|z:IIII:K,U,B;r:BBHI32s32sII:K;p;I:K+1;I:U;p;y:B",
        "OPDF|z:III:O,B;r:BBHI32sII:O;p;y:B",
        "CERT|=OPDF",
    )
    assert tuple(s.split("|", 1)[0].encode("ascii") for s in sec_specs) == CANONICAL_TAGS

    def _join_enum(table: Dict[int, str]) -> str:
        return " ".join(table[i] for i in range(len(table)))

    payload = {
        "v": "nagi-tkf-v1-rc1",
        "data_only": True,
        "hdr": "LE;64B;NAGITKF\\x01;m=1;80B=<8sHBBHHQII16s+32B;toc=20x56B=<4sIQQ32s(1200B,pad0);root=sha256(b[0:48]+b[80:1200])",
        "pack": "NAGITKP\\x01;m=1;4096B;hdr=<8sHHIQQQ8s+32B;cat=<QQQ32s8s;root=sha256(b[0:48]+cat)",
        "rules": "kbit:lsb,(n*k+7)//8,pad0,min_k,k0=>0B;cjson:ascii,sort,nows,nofloat,nodup,d<=48",
        "caps": "none32=0xFFFFFFFF;none16=0xFFFF;mbit=0x80000000;feat=12;maxf=16M;maxp=2G;md=64;ed=32",
        "dec": "NODE:art16=NONE16=>NONE32,offs=cumsum;TOKS:v&1?MBIT|(v>>1):v>>1,p0=>0;MAST:pr,sym=v?v-1:NONE32;RELT:n=v&1,id=v>>1,sc=v?v-1:NONE32",
        "epi": "kobj=assumptions,kind,metadata,record_id,statement,title,uses;rec=cjson(full);struct=cjson(assumptions,kind,statement:db,op_sha?);kb=cjson(kahn);mdl=2+|a|+|u|+|s|+op+expr(st)+expr(s)",
        "dsl": "s=struct;z=hdr64;r=rows;p=pad64;k=kbit;w=u16/32;y=raw;?=if;sw=case",
        "sec": list(sec_specs),
        "e": {
            "prof": _join_enum(PROFILE_NAMES),
            "art": _join_enum(ART_ROLE_NAMES),
            "nk": _join_enum(NODE_KIND_NAMES),
            "nf": f"{NODE_FLAG_HAS_LABEL}:HAS_LABEL {NODE_FLAG_HAS_MATH_AST}:HAS_MATH_AST {NODE_FLAG_PROVED}:PROVED",
            "mm": _join_enum(MATH_MODE_NAMES),
            "op": _join_enum(MAST_OP_NAMES),
            "et": _join_enum(EDGE_TYPE_NAMES),
            "hk": _join_enum(HE_KIND_NAMES),
            "hr": _join_enum(HE_ROLE_NAMES),
            "rt": _join_enum(REL_TYPE_NAMES),
            "er": _join_enum(EDGE_ROLE_NAMES),
            "rk": " ".join(RECORD_KIND_LIST),
            "ok": " ".join(OP_KIND_LIST),
            "sr": " ".join(STEP_RULE_LIST),
        },
    }
    raw = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=True, allow_nan=False).encode("ascii")
    assert len(raw) <= CANONICAL_BOOT_MAX_BYTES, f"CANONICAL_BOOT_V1 exceeds Page-0 cap: {len(raw)}"
    return raw


CANONICAL_BOOT_V1: bytes = _build_canonical_boot_v1()
_EMPTY_SHA256_BYTES: bytes = hashlib.sha256(b"").digest()
_CANONICAL_BOOT_SHA256_BYTES: bytes = hashlib.sha256(CANONICAL_BOOT_V1).digest()
CANONICAL_BOOT_SHA256_V1: str = _CANONICAL_BOOT_SHA256_BYTES.hex()
assert CANONICAL_BOOT_SHA256_V1 == "09618c102ecd61ac38f8093f43a4ff044ba35fd5c95de7e5fdfb55fec50dfccb"


class TKFSecurityError(ValueError):
    """Raised whenever a NAGI-TKF invariant or security boundary is violated."""


# ---- Wire Struct Formats (64B-Aligned SoA Headers for Hot Numeric/Graph Sections) ----
_HDR_PREFIX_STRUCT = struct.Struct("<8sHBBHHQII16s")  # 48 bytes
_TOC_STRUCT = struct.Struct("<4sIQQ32s")             # 56 bytes
_ART_STRUCT = struct.Struct("<IBBHQ32sI")            # 52 bytes
_NODE_WIRE_STRUCT = struct.Struct("<BBHIIIIIII")     # 32 bytes
_MATH_WIRE_NARROW = struct.Struct("<BHH")            # 5 bytes
_MATH_WIRE_WIDE = struct.Struct("<BII")              # 9 bytes
_MATH_LABEL_STRUCT = struct.Struct("<II")            # 8 bytes
_RELT_HDR_STRUCT = struct.Struct("<IBBBBBBBB")       # 12 bytes
_COVG_STRUCT = struct.Struct("<IIIIII")              # 24 bytes

# 64-byte aligned hot-section headers (so payload arrays start at offset 64 = cache-line/SIMD/GPU aligned!)
_SYMT_HDR64 = struct.Struct("<II56s")                # 64 bytes
_LIDX_HDR64 = struct.Struct("<I60s")                 # 64 bytes
_CSR_HDR64 = struct.Struct("<II56s")                 # 64 bytes (shared by ECSR & RCSR)
_SMTX_HDR64 = struct.Struct("<IIIBB50s")             # 64 bytes
_FACT_HDR64 = struct.Struct("<IIIIfff36s")           # 64 bytes
_FEAT_HDR64 = struct.Struct("<II56s")                # 64 bytes

# 64-byte aligned epistemic section headers & row tables (EROL / KOBJ / OPDF / CERT)
_EROL_HDR64 = struct.Struct("<II56s")                # 64 bytes: edge_count, reserved, pad
_KOBJ_HDR64 = struct.Struct("<IIII48s")              # 64 bytes: kobj_count, uses_edges, blob_bytes, reserved, pad
_KOBJ_ROW = struct.Struct("<BBHI32s32sII")           # 80 bytes: kind, has_opdef, step_count, mdl_cost, struct_sha, rec_sha, boff, blen
_OPDF_HDR64 = struct.Struct("<III52s")               # 64 bytes: opdf_count, blob_bytes, reserved, pad
_OPDF_ROW = struct.Struct("<BBHI32sII")              # 48 bytes: op_kind, arity, mdl_cost, owner_kobj, struct_sha, boff, blen
_CERT_HDR64 = struct.Struct("<III52s")               # 64 bytes: cert_count, blob_bytes, reserved, pad
_CERT_ROW = struct.Struct("<BBHI32sII")              # 48 bytes: rule_id, reserved, step_idx, owner_kobj, cert_sha, boff, blen

assert _HDR_PREFIX_STRUCT.size == 48
assert _TOC_STRUCT.size == TOC_ENTRY_SIZE
assert _ART_STRUCT.size == 52
assert _NODE_WIRE_STRUCT.size == 32
assert _MATH_WIRE_NARROW.size == 5
assert _MATH_WIRE_WIDE.size == 9
assert _RELT_HDR_STRUCT.size == 12
assert _COVG_STRUCT.size == 24
assert _SYMT_HDR64.size == 64
assert _LIDX_HDR64.size == 64
assert _CSR_HDR64.size == 64
assert _SMTX_HDR64.size == 64
assert _FACT_HDR64.size == 64
assert _FEAT_HDR64.size == 64
assert _EROL_HDR64.size == 64
assert _KOBJ_HDR64.size == 64
assert _KOBJ_ROW.size == 80
assert _OPDF_HDR64.size == 64
assert _OPDF_ROW.size == 48
assert _CERT_HDR64.size == 64
assert _CERT_ROW.size == 48


# ---- Alignment & Zero-Pad Helpers (Zero Slack Smuggling) ----

def align_up(n: int, align: int = SECTION_ALIGN) -> int:
    return (n + align - 1) & ~(align - 1)


def _pad_to(buf: bytearray, align: int = SECTION_ALIGN) -> None:
    rem = len(buf) & (align - 1)
    if rem:
        buf.extend(b"\x00" * (align - rem))


def verify_zero_bytes(mv: memoryview, start: int, end: int, ctx: str) -> None:
    if end < start or end > len(mv):
        raise TKFSecurityError(f"{ctx}: invalid padding range [{start}:{end}] (len={len(mv)})")
    if start == end:
        return
    # Fast C-level comparison against zero bytes
    n = end - start
    if mv[start:end] != b"\x00" * n:
        raise TKFSecurityError(f"{ctx}: non-zero padding bytes detected in [{start}:{end}]")


def _skip_pad64(mv: memoryview, pos: int, ctx: str) -> int:
    target = align_up(pos, SECTION_ALIGN)
    verify_zero_bytes(mv, pos, target, ctx)
    return target


# ---- Exact Dynamic k-Bit Fixed-Width Bit-Packer (TOKS / MAST / RELT) ----

def minimal_bit_width(values: Sequence[int]) -> int:
    """Return canonical minimal bit width k in [0, 32] for non-negative integers."""
    if not values:
        return 0
    mv = max(values)
    if not isinstance(mv, int) or isinstance(mv, bool) or mv < 0 or mv > 0xFFFFFFFF:
        raise TKFSecurityError(f"k-bit value out of u32 range: {mv!r}")
    return mv.bit_length()


def kbit_byte_len(count: int, k: int) -> int:
    if count < 0 or not (0 <= k <= 32):
        raise TKFSecurityError(f"Invalid k-bit geometry: count={count}, k={k}")
    return (count * k + 7) // 8


def pack_kbit(values: Sequence[int], k: int) -> bytes:
    """Pack non-negative integers at exact fixed width k bits (LSB-first, zero-padded tail)."""
    if not isinstance(k, int) or isinstance(k, bool) or not (0 <= k <= 32):
        raise TKFSecurityError(f"Invalid bit width k={k!r}")
    n = len(values)
    if n == 0:
        return b""
    if k == 0:
        for v in values:
            if v != 0:
                raise TKFSecurityError(f"Non-zero value {v} forbidden when k=0")
        return b""
    max_v = (1 << k) - 1
    out = bytearray((n * k + 7) // 8)
    pos = 0
    acc = 0
    nbits = 0
    for v in values:
        if not isinstance(v, int) or isinstance(v, bool) or v < 0 or v > max_v:
            raise TKFSecurityError(f"Value {v!r} out of {k}-bit unsigned range [0, {max_v}]")
        acc |= v << nbits
        nbits += k
        while nbits >= 8:
            out[pos] = acc & 0xFF
            pos += 1
            acc >>= 8
            nbits -= 8
    if nbits > 0:
        out[pos] = acc & 0xFF
    return bytes(out)


def unpack_kbit(
    buf: bytes | bytearray | memoryview,
    count: int,
    k: int,
    ctx: str = "kbit",
) -> Tuple[int, ...]:
    """Unpack count exact k-bit integers, failing closed on length or non-zero tail padding."""
    if not isinstance(k, int) or isinstance(k, bool) or not (0 <= k <= 32):
        raise TKFSecurityError(f"{ctx}: invalid bit width k={k!r}")
    if count < 0:
        raise TKFSecurityError(f"{ctx}: negative count {count}")
    exp_len = (count * k + 7) // 8
    if len(buf) != exp_len:
        raise TKFSecurityError(f"{ctx}: k-bit payload length {len(buf)} != expected {exp_len}")
    if count == 0:
        return ()
    if k == 0:
        return (0,) * count
    used_in_last = (count * k) & 7
    if used_in_last != 0 and (buf[-1] >> used_in_last) != 0:
        raise TKFSecurityError(f"{ctx}: non-zero trailing padding bits in k-bit payload")

    mask = (1 << k) - 1
    out = [0] * count
    acc = 0
    nbits = 0
    bpos = 0
    for i in range(count):
        while nbits < k:
            acc |= buf[bpos] << nbits
            bpos += 1
            nbits += 8
        out[i] = acc & mask
        acc >>= k
        nbits -= k
    return tuple(out)


def unpack_kbit_canonical(
    buf: bytes | bytearray | memoryview,
    count: int,
    k: int,
    ctx: str = "kbit",
) -> Tuple[int, ...]:
    """Unpack exact k-bit integers and enforce canonical minimal k fail-closed."""
    vals = unpack_kbit(buf, count, k, ctx=ctx)
    exp_k = minimal_bit_width(vals)
    if k != exp_k:
        raise TKFSecurityError(f"{ctx}: non-canonical bit width k={k} != minimal {exp_k}")
    return vals


# ---- Data Structures ----

@dataclasses.dataclass(frozen=True)
class ArtifactRec:
    art_id: int
    role: int
    flags: int
    byte_len: int
    sha256: bytes
    name_sym_id: int


@dataclasses.dataclass(frozen=True)
class NodeRec:
    node_id: int
    kind: int
    flags: int
    depth: int
    parent_id: int
    label_sym_id: int
    title_sym_id: int
    art_id: int
    src_byte_start: int
    src_byte_end: int
    tok_offset: int
    tok_len: int
    math_offset: int
    math_len: int


@dataclasses.dataclass(frozen=True)
class MathExprRec:
    expr_id: int
    owner_node_id: int
    mode: int
    flags: int
    max_depth: int
    ast_offset: int
    ast_len: int
    label_sym_id: int
    complexity: int


@dataclasses.dataclass(frozen=True)
class MastNodeRec:
    opcode: int
    arity: int
    depth: int
    parent_rel: int
    sym_id: int


@dataclasses.dataclass(frozen=True)
class EdgeCSR:
    num_nodes: int
    indptr: Tuple[int, ...]
    dst: Tuple[int, ...]
    etype: Tuple[int, ...]
    weight: Tuple[int, ...]


@dataclasses.dataclass(frozen=True)
class HypergraphRec:
    he_kind: Tuple[int, ...]
    he_head_node: Tuple[int, ...]
    he_indptr: Tuple[int, ...]
    he_members: Tuple[int, ...]
    he_roles: Tuple[int, ...]


@dataclasses.dataclass(frozen=True)
class SymMatrixCSR:
    num_nodes: int
    num_syms: int
    indptr: Tuple[int, ...]
    sym_id: Tuple[int, ...]
    freq: Tuple[int, ...]


@dataclasses.dataclass(frozen=True)
class RelationTensor:
    """Typed semantic proposition tensor (RELT), strictly sorted & deduplicated."""
    head_node: Tuple[int, ...] = ()
    rel_type: Tuple[int, ...] = ()
    tail_is_node: Tuple[bool, ...] = ()
    tail_id: Tuple[int, ...] = ()
    scope_node: Tuple[int, ...] = ()
    weight: Tuple[int, ...] = ()


@dataclasses.dataclass(frozen=True)
class FactorTensor:
    """64B-aligned NPT-CQA INT8 spectral manifold + exact sparse outlier residual (FACT)."""
    num_nodes: int = 0
    num_concepts: int = 0
    rank: int = 0
    concept_sym_ids: Tuple[int, ...] = ()
    sigma: Tuple[float, ...] = ()
    s_u: Tuple[float, ...] = ()
    s_v: Tuple[float, ...] = ()
    q_u: bytes = b""
    q_v: bytes = b""
    res_scale: float = 0.0
    res_node: Tuple[int, ...] = ()
    res_concept: Tuple[int, ...] = ()
    res_q16: Tuple[int, ...] = ()
    energy_retained_pct: float = 100.0
    frob_rel_err: float = 0.0


@dataclasses.dataclass(frozen=True)
class CoverageRec:
    art_id: int
    total_bytes: int
    covered_bytes: int
    nonws_bytes: int
    covered_nonws_bytes: int
    unresolved_refs: int


@dataclasses.dataclass
class TKFDocument:
    artifacts: List[ArtifactRec]
    symbols: List[str]
    nodes: List[NodeRec]
    tokens: List[int]
    math_exprs: List[MathExprRec]
    mast_nodes: List[MastNodeRec]
    edges: EdgeCSR
    hyperedges: HypergraphRec
    sym_matrix: SymMatrixCSR
    features: List[float]
    coverage: List[CoverageRec]
    profile: int = PROFILE_SEMANTIC_TENSOR
    relations: RelationTensor = dataclasses.field(default_factory=RelationTensor)
    factor: FactorTensor = dataclasses.field(default_factory=FactorTensor)
    edge_roles: Tuple[int, ...] = ()
    knowledge_records: Tuple[ek.KnowledgeRecord, ...] = ()
    verified_kb: Optional[ek.VerifiedKnowledgeBase] = None
    embed_boot: bool = False
    root_merkle_sha256: bytes = b""
    section_digests: Dict[str, str] = dataclasses.field(default_factory=dict)


def build_reverse_csr(edges: EdgeCSR) -> EdgeCSR:
    """Compute exact canonical transpose RCSR from forward ECSR (sorted by (src, etype) per dst)."""
    n = edges.num_nodes
    buckets: List[List[Tuple[int, int, int]]] = [[] for _ in range(n)]
    for src in range(n):
        for k in range(edges.indptr[src], edges.indptr[src + 1]):
            buckets[edges.dst[k]].append((src, edges.etype[k], edges.weight[k]))
    indptr = [0]
    srcs: List[int] = []
    etypes: List[int] = []
    weights: List[int] = []
    for d in range(n):
        b = buckets[d]
        b.sort()
        for s, et, w in b:
            srcs.append(s)
            etypes.append(et)
            weights.append(w)
        indptr.append(len(srcs))
    return EdgeCSR(n, tuple(indptr), tuple(srcs), tuple(etypes), tuple(weights))


def build_label_index(nodes: Sequence[NodeRec]) -> Tuple[Tuple[int, ...], Tuple[int, ...]]:
    """Compute exact canonical sorted LIDX ((label_sym_id, node_id)) from NODE."""
    pairs = sorted(
        (nd.label_sym_id, nd.node_id)
        for nd in nodes
        if nd.label_sym_id != NONE_U32
    )
    if not pairs:
        return (), ()
    return tuple(p[0] for p in pairs), tuple(p[1] for p in pairs)


def read_bounded_regular_file(path: os.PathLike[str] | str, max_bytes: int = MAX_FILE_BYTES) -> bytes:
    """Safely read a regular, non-symlink file with a hard pre-read and fd-read size cap."""
    p = pathlib.Path(path)
    try:
        lst = os.lstat(p)
    except OSError as exc:
        raise TKFSecurityError(f"Cannot lstat file {p}: {exc}") from exc

    if stat.S_ISLNK(lst.st_mode):
        raise TKFSecurityError(f"Symlink refused: {p}")
    if not stat.S_ISREG(lst.st_mode):
        raise TKFSecurityError(f"Non-regular file refused: {p}")
    if lst.st_size > max_bytes:
        raise TKFSecurityError(f"File exceeds hard limit ({lst.st_size} > {max_bytes}): {p}")

    flags = os.O_RDONLY | getattr(os, "O_BINARY", 0) | getattr(os, "O_NOFOLLOW", 0)
    try:
        fd = os.open(os.fspath(p), flags)
    except OSError as exc:
        raise TKFSecurityError(f"Cannot open file {p}: {exc}") from exc

    try:
        fst = os.fstat(fd)
        if not stat.S_ISREG(fst.st_mode):
            raise TKFSecurityError(f"Opened descriptor is not a regular file: {p}")
        if fst.st_size > max_bytes:
            raise TKFSecurityError(f"Opened file exceeds hard limit ({fst.st_size} > {max_bytes}): {p}")
        chunks: List[bytes] = []
        total = 0
        chunk_size = 65536
        while True:
            rem = (max_bytes + 1) - total
            if rem <= 0:
                break
            data = os.read(fd, min(chunk_size, rem))
            if not data:
                break
            chunks.append(data)
            total += len(data)
            if total > max_bytes:
                raise TKFSecurityError(f"File grew past hard limit during read (> {max_bytes}): {p}")
        return b"".join(chunks)
    finally:
        os.close(fd)


def validate_symbol_text(s: str) -> bytes:
    """Validate UTF-8, length, no C0/C1 control chars (incl. NUL/ESC), and no bidi overrides."""
    for ch in s:
        cp = ord(ch)
        if cp < 0x20 or (0x7F <= cp <= 0x9F):
            raise TKFSecurityError(f"Forbidden C0/C1 control character U+{cp:04X} in SYMT string")
        if cp in _FORBIDDEN_BIDI_CPS:
            raise TKFSecurityError(f"Forbidden bidi control U+{cp:04X} in SYMT string")
    raw = s.encode("utf-8", errors="strict")
    if len(raw) > MAX_STRING_BYTES:
        raise TKFSecurityError(f"SYMT string exceeds MAX_STRING_BYTES ({len(raw)} > {MAX_STRING_BYTES})")
    return raw


# Token text of an exact artifact (SPEC 4.4). SYMT forbids LF, TAB and CR, so a symbol holds an escape for them.
_EXACT_ESCAPES = {"\\": "\\\\", "\n": "\\n", "\t": "\\t", "\r": "\\r"}
_EXACT_TEXT_OF = {symbol: ch for ch, symbol in _EXACT_ESCAPES.items()}
_EXACT_ESCAPED_RE = re.compile(r"[\\\n\t\r]")
_EXACT_ESCAPE_RE = re.compile(r"\\.?", re.DOTALL)


def escape_exact_text(text: str) -> str:
    """The one symbol form of `text`. Refuses the other characters that SYMT forbids: exact text cannot hold them."""
    symbol = _EXACT_ESCAPED_RE.sub(lambda m: _EXACT_ESCAPES[m.group()], text)
    validate_symbol_text(symbol)
    return symbol


def unescape_exact_text(symbol: str) -> str:
    """Inverse of `escape_exact_text`. A backslash starts one of the four escapes or the symbol is refused."""

    def one(m: "re.Match[str]") -> str:
        ch = _EXACT_TEXT_OF.get(m.group())
        if ch is None:
            raise TKFSecurityError(f"Invalid escape in exact text symbol at character {m.start()}")
        return ch

    return _EXACT_ESCAPE_RE.sub(one, symbol)


def validate_artifact_name(name: str) -> None:
    if not _SAFE_ART_NAME_RE.match(name) or ".." in name:
        raise TKFSecurityError(f"Unsafe artifact name rejected: {name!r}")


def _check_u64(val: int, name: str) -> int:
    if not isinstance(val, int) or isinstance(val, bool) or not (0 <= val <= 0xFFFFFFFFFFFFFFFF):
        raise TKFSecurityError(f"{name} out of u64 range: {val!r}")
    return val


def _check_u32(val: int, name: str) -> int:
    if not isinstance(val, int) or isinstance(val, bool) or not (0 <= val <= 0xFFFFFFFF):
        raise TKFSecurityError(f"{name} out of u32 range: {val!r}")
    return val


def _check_u16(val: int, name: str) -> int:
    if not isinstance(val, int) or isinstance(val, bool) or not (0 <= val <= 0xFFFF):
        raise TKFSecurityError(f"{name} out of u16 range: {val!r}")
    return val


def _check_u8(val: int, name: str) -> int:
    if not isinstance(val, int) or isinstance(val, bool) or not (0 <= val <= 0xFF):
        raise TKFSecurityError(f"{name} out of u8 range: {val!r}")
    return val


def _check_finite(val: float, name: str) -> float:
    if not isinstance(val, (int, float)) or isinstance(val, bool) or not math.isfinite(val):
        raise TKFSecurityError(f"{name} non-finite float rejected: {val!r}")
    return float(val)


def _validate_document_and_kb(doc: TKFDocument) -> ek.VerifiedKnowledgeBase:
    """Strictly validate all structural, profile, bounds, acyclicity, partition, canonicality, and epistemic invariants."""
    _check_u8(doc.profile, "header.profile")
    if doc.profile not in PROFILE_NAMES:
        raise TKFSecurityError(f"Unknown header profile: {doc.profile}")
    if not isinstance(doc.embed_boot, bool):
        raise TKFSecurityError(f"embed_boot must be bool: {doc.embed_boot!r}")

    n_arts = len(doc.artifacts)
    n_syms = len(doc.symbols)
    n_nodes = len(doc.nodes)
    n_toks = len(doc.tokens)
    n_math = len(doc.math_exprs)
    n_mast = len(doc.mast_nodes)

    if n_arts > MAX_ARTIFACTS:
        raise TKFSecurityError(f"Artifact count exceeds limit: {n_arts}")
    if n_syms > MAX_STRINGS:
        raise TKFSecurityError(f"Symbol count exceeds limit: {n_syms}")
    if n_nodes > MAX_NODES:
        raise TKFSecurityError(f"Node count exceeds limit: {n_nodes}")
    if n_toks > MAX_TOKENS:
        raise TKFSecurityError(f"Token count exceeds limit: {n_toks}")
    if doc.profile == PROFILE_SEMANTIC_TENSOR and n_toks != 0:
        raise TKFSecurityError(f"SEMANTIC_TENSOR profile forbids non-empty TOKS (got {n_toks})")
    if n_math > MAX_MATH_EXPRS:
        raise TKFSecurityError(f"Math expr count exceeds limit: {n_math}")
    if n_mast > MAX_AST_NODES:
        raise TKFSecurityError(f"MAST node count exceeds limit: {n_mast}")

    # 1. SYMT
    prev_b: bytes | None = None
    pool_bytes = 0
    for s in doc.symbols:
        b = validate_symbol_text(s)
        if prev_b is not None and b <= prev_b:
            raise TKFSecurityError("SYMT is not strictly sorted in canonical UTF-8 byte order")
        prev_b = b
        pool_bytes += len(b)
    if pool_bytes > MAX_SYMT_POOL_BYTES:
        raise TKFSecurityError(f"SYMT pool exceeds limit: {pool_bytes}")

    # 2. ARTS
    for i, a in enumerate(doc.artifacts):
        _check_u32(a.art_id, "ARTS.art_id")
        _check_u8(a.role, "ARTS.role")
        _check_u8(a.flags, "ARTS.flags")
        _check_u64(a.byte_len, "ARTS.byte_len")
        _check_u32(a.name_sym_id, "ARTS.name_sym_id")
        if a.art_id != i:
            raise TKFSecurityError(f"ARTS non-canonical art_id {a.art_id} != {i}")
        if a.role not in ART_ROLE_NAMES:
            raise TKFSecurityError(f"ARTS unknown role {a.role}")
        if a.flags & ~ART_FLAG_EXACT_TEXT:
            raise TKFSecurityError(f"ARTS undefined flag bits 0x{a.flags:02X}")
        if a.flags and (a.role != ART_ROLE_LEAN or doc.profile != PROFILE_VERBATIM):
            raise TKFSecurityError(f"ARTS EXACT_TEXT flag needs the Lean role and the VERBATIM profile (artifact {i})")
        if a.flags and any(b.flags and b.name_sym_id == a.name_sym_id for b in doc.artifacts[:i]):
            raise TKFSecurityError(f"ARTS two exact artifacts have the same name (artifact {i})")
        if not isinstance(a.sha256, (bytes, bytearray)) or len(a.sha256) != 32:
            raise TKFSecurityError("ARTS sha256 must be 32 bytes")
        if not (0 <= a.name_sym_id < n_syms):
            raise TKFSecurityError(f"ARTS name_sym_id out of range: {a.name_sym_id}")
        validate_artifact_name(doc.symbols[a.name_sym_id])

    # 3. NODE
    expected_tok_cursor = 0
    expected_math_cursor = 0
    math_owner_expected = [-1] * n_math
    for i, nd in enumerate(doc.nodes):
        _check_u32(nd.node_id, "NODE.node_id")
        _check_u8(nd.kind, "NODE.kind")
        _check_u8(nd.flags, "NODE.flags")
        _check_u16(nd.depth, "NODE.depth")
        _check_u32(nd.parent_id, "NODE.parent_id")
        _check_u32(nd.label_sym_id, "NODE.label_sym_id")
        _check_u32(nd.title_sym_id, "NODE.title_sym_id")
        _check_u32(nd.art_id, "NODE.art_id")
        _check_u32(nd.src_byte_start, "NODE.src_byte_start")
        _check_u32(nd.src_byte_end, "NODE.src_byte_end")
        _check_u32(nd.tok_offset, "NODE.tok_offset")
        _check_u32(nd.tok_len, "NODE.tok_len")
        _check_u32(nd.math_offset, "NODE.math_offset")
        _check_u32(nd.math_len, "NODE.math_len")

        if nd.node_id != i:
            raise TKFSecurityError(f"NODE non-canonical node_id {nd.node_id} != {i}")
        if nd.kind not in NODE_KIND_NAMES:
            raise TKFSecurityError(f"NODE unknown kind {nd.kind}")
        if nd.flags & ~NODE_FLAG_ALLOWED_MASK:
            raise TKFSecurityError(f"NODE unknown/reserved flags 0x{nd.flags:02X} at {i}")
        if bool(nd.flags & NODE_FLAG_HAS_LABEL) != (nd.label_sym_id != NONE_U32):
            raise TKFSecurityError(f"NODE HAS_LABEL flag mismatch at {i}")
        if bool(nd.flags & NODE_FLAG_HAS_MATH_AST) != (nd.math_len > 0):
            raise TKFSecurityError(f"NODE HAS_MATH_AST flag mismatch at {i}")
        if nd.parent_id != NONE_U32 and not (0 <= nd.parent_id < n_nodes):
            raise TKFSecurityError(f"NODE parent_id out of range: {nd.parent_id}")
        if nd.parent_id == i:
            raise TKFSecurityError(f"NODE self-loop parent_id at {i}")
        if nd.label_sym_id != NONE_U32 and not (0 <= nd.label_sym_id < n_syms):
            raise TKFSecurityError(f"NODE label_sym_id out of range: {nd.label_sym_id}")
        if nd.title_sym_id != NONE_U32 and not (0 <= nd.title_sym_id < n_syms):
            raise TKFSecurityError(f"NODE title_sym_id out of range: {nd.title_sym_id}")
        if nd.art_id != NONE_U32:
            if not (0 <= nd.art_id < n_arts):
                raise TKFSecurityError(f"NODE art_id out of range: {nd.art_id}")
            if nd.src_byte_end > doc.artifacts[nd.art_id].byte_len:
                raise TKFSecurityError(
                    f"NODE src_byte_end {nd.src_byte_end} exceeds artifact {nd.art_id} byte_len "
                    f"{doc.artifacts[nd.art_id].byte_len} at {i}"
                )
        if nd.src_byte_end < nd.src_byte_start:
            raise TKFSecurityError(f"NODE invalid byte span at {i}")
        if doc.profile == PROFILE_SEMANTIC_TENSOR and (nd.tok_offset != 0 or nd.tok_len != 0):
            raise TKFSecurityError(f"SEMANTIC_TENSOR profile forbids NODE token slice at {i}")
        if nd.tok_offset != expected_tok_cursor or nd.tok_offset + nd.tok_len > n_toks:
            raise TKFSecurityError(f"NODE token slice non-contiguous or out of bounds at {i}")
        expected_tok_cursor += nd.tok_len

        if nd.math_offset != expected_math_cursor or nd.math_offset + nd.math_len > n_math:
            raise TKFSecurityError(f"NODE math slice non-contiguous or out of bounds at {i}")
        for eid in range(nd.math_offset, nd.math_offset + nd.math_len):
            math_owner_expected[eid] = i
        expected_math_cursor += nd.math_len

    if expected_tok_cursor != n_toks:
        raise TKFSecurityError(f"Orphan TOKS rows detected: {expected_tok_cursor} != {n_toks}")
    if expected_math_cursor != n_math:
        raise TKFSecurityError(f"Orphan MATH rows detected: {expected_math_cursor} != {n_math}")

    state = bytearray(n_nodes)
    computed_depth = [-1] * n_nodes
    for i in range(n_nodes):
        if state[i] == 2:
            continue
        chain: List[int] = []
        cur = i
        while cur != NONE_U32 and state[cur] == 0:
            state[cur] = 1
            chain.append(cur)
            cur = doc.nodes[cur].parent_id
        if cur != NONE_U32 and state[cur] == 1:
            raise TKFSecurityError(f"Cycle detected in NODE parent tree involving node {cur}")
        base_d = -1 if cur == NONE_U32 else computed_depth[cur]
        for x in reversed(chain):
            base_d += 1
            computed_depth[x] = base_d
            state[x] = 2
            if doc.nodes[x].depth != base_d:
                raise TKFSecurityError(f"NODE depth mismatch at {x}: stored={doc.nodes[x].depth}, true={base_d}")

    # 4. TOKS
    for t in doc.tokens:
        _check_u32(t, "TOKS.entry")
        if t & TOKEN_MATH_BIT:
            eid = t & ~TOKEN_MATH_BIT
            if not (0 <= eid < n_math):
                raise TKFSecurityError(f"TOKS math ref out of range: {eid}")
        else:
            if not (0 <= t < n_syms):
                raise TKFSecurityError(f"TOKS sym ref out of range: {t}")

    _validate_exact_artifacts(doc)

    # 5. MATH & MAST
    expected_mast_cursor = 0
    for i, m in enumerate(doc.math_exprs):
        _check_u32(m.expr_id, "MATH.expr_id")
        _check_u32(m.owner_node_id, "MATH.owner_node_id")
        _check_u8(m.mode, "MATH.mode")
        _check_u8(m.flags, "MATH.flags")
        _check_u16(m.max_depth, "MATH.max_depth")
        _check_u32(m.ast_offset, "MATH.ast_offset")
        _check_u32(m.ast_len, "MATH.ast_len")
        _check_u32(m.label_sym_id, "MATH.label_sym_id")
        _check_u32(m.complexity, "MATH.complexity")

        if m.expr_id != i:
            raise TKFSecurityError(f"MATH non-canonical expr_id {m.expr_id} != {i}")
        if not (0 <= m.owner_node_id < n_nodes) or m.owner_node_id != math_owner_expected[i]:
            raise TKFSecurityError(f"MATH owner_node_id mismatch at {i}")
        if m.mode not in MATH_MODE_NAMES:
            raise TKFSecurityError(f"MATH unknown mode {m.mode}")
        if m.flags != 0:
            raise TKFSecurityError(f"MATH non-zero flags 0x{m.flags:02X} at {i}")
        if m.max_depth > MAX_AST_DEPTH:
            raise TKFSecurityError(f"MATH max_depth {m.max_depth} > {MAX_AST_DEPTH}")
        if m.label_sym_id != NONE_U32 and not (0 <= m.label_sym_id < n_syms):
            raise TKFSecurityError(f"MATH label_sym_id out of range: {m.label_sym_id}")
        if m.ast_len < 1:
            raise TKFSecurityError(f"MATH empty AST forbidden at {i}")
        if m.ast_offset != expected_mast_cursor or m.ast_offset + m.ast_len > n_mast:
            raise TKFSecurityError(f"MATH AST slice non-contiguous or out of bounds at {i}")

        actual_children = [0] * m.ast_len
        actual_max_d = 0
        for local_idx in range(m.ast_len):
            an = doc.mast_nodes[m.ast_offset + local_idx]
            _check_u8(an.opcode, "MAST.opcode")
            _check_u8(an.arity, "MAST.arity")
            _check_u16(an.depth, "MAST.depth")
            _check_u32(an.parent_rel, "MAST.parent_rel")
            _check_u32(an.sym_id, "MAST.sym_id")

            if an.opcode not in MAST_OP_NAMES:
                raise TKFSecurityError(f"MAST unknown opcode {an.opcode}")
            if an.depth > MAX_AST_DEPTH:
                raise TKFSecurityError(f"MAST depth {an.depth} exceeds MAX_AST_DEPTH={MAX_AST_DEPTH}")
            if an.sym_id != NONE_U32 and not (0 <= an.sym_id < n_syms):
                raise TKFSecurityError(f"MAST sym_id out of range: {an.sym_id}")
            if local_idx == 0:
                if an.parent_rel != NONE_U32 or an.depth != 0:
                    raise TKFSecurityError("MAST root must have parent_rel == NONE_U32 and depth == 0")
            else:
                if an.parent_rel == NONE_U32 or an.parent_rel >= local_idx:
                    raise TKFSecurityError(f"MAST multi-root or cyclic parent_rel {an.parent_rel} at {local_idx}")
                exp_d = doc.mast_nodes[m.ast_offset + an.parent_rel].depth + 1
                if an.depth != exp_d or exp_d > MAX_AST_DEPTH:
                    raise TKFSecurityError(f"MAST depth mismatch at expr {i} idx {local_idx}")
                actual_children[an.parent_rel] += 1
            if an.depth > actual_max_d:
                actual_max_d = an.depth

        if m.max_depth != actual_max_d:
            raise TKFSecurityError(f"MATH max_depth mismatch at {i}")
        for local_idx in range(m.ast_len):
            if doc.mast_nodes[m.ast_offset + local_idx].arity != min(actual_children[local_idx], 255):
                raise TKFSecurityError(f"MAST arity mismatch at expr {i} idx {local_idx}")
        expected_mast_cursor += m.ast_len

    if expected_mast_cursor != n_mast:
        raise TKFSecurityError(f"Orphan MAST rows detected: {expected_mast_cursor} != {n_mast}")

    # 6. ECSR
    e = doc.edges
    if e.num_nodes != n_nodes or len(e.indptr) != n_nodes + 1:
        raise TKFSecurityError("ECSR indptr shape mismatch")
    nnz = len(e.dst)
    if nnz > MAX_EDGES or len(e.etype) != nnz or len(e.weight) != nnz:
        raise TKFSecurityError("ECSR array length mismatch or exceeds MAX_EDGES")
    if e.indptr[0] != 0 or e.indptr[-1] != nnz:
        raise TKFSecurityError("ECSR indptr endpoints invalid")
    for r in range(n_nodes):
        s0, s1 = _check_u32(e.indptr[r], "ECSR.indptr"), _check_u32(e.indptr[r + 1], "ECSR.indptr")
        if s1 < s0 or s1 > nnz:
            raise TKFSecurityError("ECSR indptr not monotonic")
        prev_key = (-1, -1)
        for k in range(s0, s1):
            d = _check_u32(e.dst[k], "ECSR.dst")
            et = _check_u8(e.etype[k], "ECSR.etype")
            w = _check_u16(e.weight[k], "ECSR.weight")
            if not (0 <= d < n_nodes):
                raise TKFSecurityError(f"ECSR dst out of range: {d}")
            if et not in EDGE_TYPE_NAMES:
                raise TKFSecurityError(f"ECSR unknown edge type: {et}")
            if w < 1:
                raise TKFSecurityError(f"ECSR zero-weight edge forbidden at row {r} idx {k}")
            key = (d, et)
            if key <= prev_key:
                raise TKFSecurityError(f"ECSR row {r} not strictly sorted/unique at {key}")
            prev_key = key

    # 7. HYPE
    h = doc.hyperedges
    n_he = len(h.he_kind)
    n_mem = len(h.he_members)
    if n_he > MAX_HYPEREDGES or n_mem > MAX_HYPEREDGE_MEMBERS:
        raise TKFSecurityError("HYPE exceeds hard bounds")
    if len(h.he_head_node) != n_he or len(h.he_indptr) != n_he + 1 or len(h.he_roles) != n_mem:
        raise TKFSecurityError("HYPE array length mismatch")
    if h.he_indptr[0] != 0 or h.he_indptr[-1] != n_mem:
        raise TKFSecurityError("HYPE indptr endpoints invalid")
    for i in range(n_he):
        hk = _check_u8(h.he_kind[i], "HYPE.kind")
        hh = _check_u32(h.he_head_node[i], "HYPE.head_node")
        if hk not in HE_KIND_NAMES or not (0 <= hh < n_nodes):
            raise TKFSecurityError(f"HYPE invalid kind/head at {i}")
        s0, s1 = _check_u32(h.he_indptr[i], "HYPE.indptr"), _check_u32(h.he_indptr[i + 1], "HYPE.indptr")
        if s1 < s0 or s1 > n_mem:
            raise TKFSecurityError("HYPE indptr not monotonic")
        seen_pairs = set()
        for k in range(s0, s1):
            mem = _check_u32(h.he_members[k], "HYPE.member")
            role = _check_u8(h.he_roles[k], "HYPE.role")
            if not (0 <= mem < n_nodes) or role not in HE_ROLE_NAMES:
                raise TKFSecurityError(f"HYPE invalid member/role at {i}")
            pair = (mem, role)
            if pair in seen_pairs:
                raise TKFSecurityError(f"HYPE duplicate (member, role) {pair} in hyperedge {i}")
            seen_pairs.add(pair)

    # 8. SMTX
    sm = doc.sym_matrix
    if sm.num_nodes != n_nodes or sm.num_syms != n_syms or len(sm.indptr) != n_nodes + 1:
        raise TKFSecurityError("SMTX shape mismatch")
    sm_nnz = len(sm.sym_id)
    if sm_nnz > MAX_SMTX_NNZ or len(sm.freq) != sm_nnz:
        raise TKFSecurityError("SMTX nnz mismatch or exceeds MAX_SMTX_NNZ")
    if sm.indptr[0] != 0 or sm.indptr[-1] != sm_nnz:
        raise TKFSecurityError("SMTX indptr endpoints invalid")
    for r in range(n_nodes):
        s0, s1 = _check_u32(sm.indptr[r], "SMTX.indptr"), _check_u32(sm.indptr[r + 1], "SMTX.indptr")
        if s1 < s0 or s1 > sm_nnz:
            raise TKFSecurityError("SMTX indptr not monotonic")
        prev_sym = -1
        for k in range(s0, s1):
            sid = _check_u32(sm.sym_id[k], "SMTX.sym_id")
            fr = _check_u32(sm.freq[k], "SMTX.freq")
            if not (0 <= sid < n_syms) or sid <= prev_sym or fr == 0:
                raise TKFSecurityError(f"SMTX invalid entry at row {r} idx {k}")
            prev_sym = sid

    # 9. RELT
    rel = doc.relations
    n_rels = len(rel.head_node)
    if n_rels > MAX_RELATIONS:
        raise TKFSecurityError(f"RELT exceeds MAX_RELATIONS: {n_rels}")
    if not (
        len(rel.rel_type) == n_rels
        and len(rel.tail_is_node) == n_rels
        and len(rel.tail_id) == n_rels
        and len(rel.scope_node) == n_rels
        and len(rel.weight) == n_rels
    ):
        raise TKFSecurityError("RELT column length mismatch")
    prev_rel_key: Tuple[int, int, int, int, int] | None = None
    for i in range(n_rels):
        hn = _check_u32(rel.head_node[i], "RELT.head_node")
        rt = _check_u8(rel.rel_type[i], "RELT.rel_type")
        tin = rel.tail_is_node[i]
        if not isinstance(tin, bool):
            raise TKFSecurityError("RELT.tail_is_node must be bool")
        tid = _check_u32(rel.tail_id[i], "RELT.tail_id")
        sc = _check_u32(rel.scope_node[i], "RELT.scope_node")
        wt = _check_u16(rel.weight[i], "RELT.weight")
        if not (0 <= hn < n_nodes) or rt not in REL_TYPE_NAMES:
            raise TKFSecurityError(f"RELT invalid head/type at {i}")
        if tin:
            if not (0 <= tid < n_nodes):
                raise TKFSecurityError(f"RELT tail node_id out of range: {tid}")
        else:
            if not (0 <= tid < n_syms):
                raise TKFSecurityError(f"RELT tail sym_id out of range: {tid}")
        if (sc != NONE_U32 and not (0 <= sc < n_nodes)) or wt < 1:
            raise TKFSecurityError(f"RELT invalid scope/weight at {i}")
        sc_sort = 0 if sc == NONE_U32 else sc + 1
        rkey = (hn, rt, int(tin), tid, sc_sort)
        if prev_rel_key is not None and rkey <= prev_rel_key:
            raise TKFSecurityError(f"RELT not strictly sorted/unique at {i}: {rkey}")
        prev_rel_key = rkey

    # 10. FACT
    ft = doc.factor
    if ft.num_nodes == 0 and n_nodes > 0 and ft.num_concepts == 0 and ft.rank == 0 and len(ft.res_node) == 0:
        pass
    elif ft.num_nodes != n_nodes:
        raise TKFSecurityError(f"FACT num_nodes {ft.num_nodes} != {n_nodes}")
    n_c = ft.num_concepts
    rk = ft.rank
    n_res = len(ft.res_node)
    if not (0 <= n_c <= MAX_FACT_CONCEPTS) or not (0 <= rk <= MAX_FACT_RANK):
        raise TKFSecurityError(f"FACT bounds invalid: C={n_c}, r={rk}")
    if rk > min(n_nodes, n_c):
        raise TKFSecurityError(f"FACT rank {rk} > min(N={n_nodes}, C={n_c})")
    if n_res > MAX_FACT_RESIDUAL:
        raise TKFSecurityError(f"FACT residual count exceeds MAX_FACT_RESIDUAL: {n_res}")
    if len(ft.concept_sym_ids) != n_c:
        raise TKFSecurityError("FACT concept_sym_ids length mismatch")
    prev_cs = -1
    for cs in ft.concept_sym_ids:
        _check_u32(cs, "FACT.concept_sym_id")
        if not (0 <= cs < n_syms) or cs <= prev_cs:
            raise TKFSecurityError(f"FACT concept_sym_ids invalid or unsorted: {cs}")
        prev_cs = cs
    if len(ft.sigma) != rk or len(ft.s_u) != rk or len(ft.s_v) != rk:
        raise TKFSecurityError("FACT sigma/s_u/s_v length mismatch with rank")
    prev_sig = math.inf
    for k in range(rk):
        sv = _check_finite(ft.sigma[k], "FACT.sigma")
        su = _check_finite(ft.s_u[k], "FACT.s_u")
        svs = _check_finite(ft.s_v[k], "FACT.s_v")
        if sv < 0.0 or su < 0.0 or svs < 0.0 or sv > prev_sig + 1e-6:
            raise TKFSecurityError(f"FACT invalid singular value or scale at {k}")
        prev_sig = sv
    if not isinstance(ft.q_u, (bytes, bytearray)) or len(ft.q_u) != n_nodes * rk:
        raise TKFSecurityError("FACT q_u byte length mismatch")
    if not isinstance(ft.q_v, (bytes, bytearray)) or len(ft.q_v) != n_c * rk:
        raise TKFSecurityError("FACT q_v byte length mismatch")
    rscale = _check_finite(ft.res_scale, "FACT.res_scale")
    eret = _check_finite(ft.energy_retained_pct, "FACT.energy_retained_pct")
    ferr = _check_finite(ft.frob_rel_err, "FACT.frob_rel_err")
    if rscale < 0.0 or not (0.0 <= eret <= 100.0) or ferr < 0.0:
        raise TKFSecurityError("FACT header scalar bounds violated")
    if (n_res == 0) != (rscale == 0.0):
        raise TKFSecurityError("FACT res_scale zero/non-zero mismatch with num_res")
    if len(ft.res_concept) != n_res or len(ft.res_q16) != n_res:
        raise TKFSecurityError("FACT residual column length mismatch")
    prev_rc_key = (-1, -1)
    for i in range(n_res):
        rn = _check_u32(ft.res_node[i], "FACT.res_node")
        rc = _check_u32(ft.res_concept[i], "FACT.res_concept")
        rq = ft.res_q16[i]
        if not isinstance(rq, int) or isinstance(rq, bool) or rq == 0 or not (-32767 <= rq <= 32767):
            raise TKFSecurityError(f"FACT invalid res_q16 at {i}: {rq!r}")
        if not (0 <= rn < n_nodes) or not (0 <= rc < n_c):
            raise TKFSecurityError(f"FACT residual index out of range at {i}")
        key = (rn, rc)
        if key <= prev_rc_key:
            raise TKFSecurityError(f"FACT residuals not strictly sorted/unique at {i}")
        prev_rc_key = key

    # 11. FEAT
    if len(doc.features) != n_nodes * FEAT_DIMS:
        raise TKFSecurityError("FEAT length mismatch")
    for v in doc.features:
        _check_finite(v, "FEAT")

    # 12. COVG
    if len(doc.coverage) > MAX_ARTIFACTS:
        raise TKFSecurityError("COVG exceeds MAX_ARTIFACTS")
    prev_aid = -1
    for c in doc.coverage:
        _check_u32(c.art_id, "COVG.art_id")
        _check_u32(c.total_bytes, "COVG.total_bytes")
        _check_u32(c.covered_bytes, "COVG.covered_bytes")
        _check_u32(c.nonws_bytes, "COVG.nonws_bytes")
        _check_u32(c.covered_nonws_bytes, "COVG.covered_nonws_bytes")
        _check_u32(c.unresolved_refs, "COVG.unresolved_refs")
        if not (0 <= c.art_id < n_arts) or c.art_id <= prev_aid:
            raise TKFSecurityError(f"COVG art_id invalid or unsorted: {c.art_id}")
        prev_aid = c.art_id
        art_blen = doc.artifacts[c.art_id].byte_len
        if art_blen <= 0xFFFFFFFF and c.total_bytes != art_blen:
            raise TKFSecurityError(f"COVG total_bytes mismatch for art {c.art_id}")
        if c.covered_bytes > c.total_bytes or c.nonws_bytes > c.total_bytes:
            raise TKFSecurityError("COVG covered or nonws bytes exceed total_bytes")
        if c.covered_nonws_bytes > c.nonws_bytes or c.covered_nonws_bytes > c.covered_bytes:
            raise TKFSecurityError("COVG covered_nonws_bytes exceeds bounds")
        exact = doc.artifacts[c.art_id].flags & ART_FLAG_EXACT_TEXT
        if exact and (c.covered_bytes != c.total_bytes or c.covered_nonws_bytes != c.nonws_bytes):
            raise TKFSecurityError(f"COVG does not cover the exact artifact {c.art_id}")

    # 13. EROL (L2 edge roles parallel to ECSR)
    if len(doc.edge_roles) != nnz:
        raise TKFSecurityError(f"EROL edge_roles length {len(doc.edge_roles)} != ECSR edge count {nnz}")
    for i, r in enumerate(doc.edge_roles):
        if type(r) is not int or not (0 <= r <= 6):
            raise TKFSecurityError(f"EROL invalid role enum {r!r} at {i}")
    _validate_no_lean_proof_claim(doc)

    # 14. KOBJ / OPDF / CERT (independent zero-trust epistemic proof verification)
    if not isinstance(doc.knowledge_records, (tuple, list)):
        raise TKFSecurityError("knowledge_records must be a sequence of KnowledgeRecord")
    if len(doc.knowledge_records) > MAX_KOBJS:
        raise TKFSecurityError(f"KOBJ count {len(doc.knowledge_records)} exceeds MAX_KOBJS={MAX_KOBJS}")
    try:
        verified_kb = ek.verify_knowledge_base(doc.knowledge_records)
    except ek.EpistemicSecurityError as exc:
        raise TKFSecurityError(f"Epistemic proof verification failed: {exc}") from exc
    return verified_kb


def exact_artifact_ids(doc: TKFDocument) -> List[int]:
    """Artifacts whose exact bytes a valid `doc` carries in its tokens (SPEC 4.4)."""
    return [a.art_id for a in doc.artifacts if a.flags & ART_FLAG_EXACT_TEXT]


def _exact_chunks(doc: TKFDocument, art_id: int) -> Iterator[bytes]:
    """The bytes of one exact artifact, token by token, with the tiling and digest checks of SPEC 4.4.

    The size check comes before each chunk is given, so a caller never gets more than `byte_len` bytes.
    """
    art = doc.artifacts[art_id]
    text_of: Dict[int, bytes] = {}
    digest = hashlib.sha256()
    cursor = 0
    for nd in doc.nodes:
        if nd.art_id != art_id or nd.tok_len == 0:
            continue
        if nd.src_byte_start != cursor:
            raise TKFSecurityError(
                f"Exact artifact {art_id}: NODE {nd.node_id} starts at {nd.src_byte_start}, the text is at {cursor}"
            )
        for t in doc.tokens[nd.tok_offset : nd.tok_offset + nd.tok_len]:
            if t & TOKEN_MATH_BIT:
                raise TKFSecurityError(f"Exact artifact {art_id}: math token in NODE {nd.node_id}")
            chunk = text_of.get(t)
            if chunk is None:
                chunk = text_of[t] = unescape_exact_text(doc.symbols[t]).encode("utf-8")
            if not chunk or cursor + len(chunk) > nd.src_byte_end:
                raise TKFSecurityError(f"Exact artifact {art_id}: tokens of NODE {nd.node_id} do not fit its span")
            cursor += len(chunk)
            digest.update(chunk)
            yield chunk
        if cursor != nd.src_byte_end:
            raise TKFSecurityError(f"Exact artifact {art_id}: tokens of NODE {nd.node_id} do not fill its span")
    if cursor != art.byte_len:
        raise TKFSecurityError(f"Exact artifact {art_id}: tokens give {cursor} bytes of {art.byte_len}")
    if digest.digest() != bytes(art.sha256):
        raise TKFSecurityError(f"Exact artifact {art_id}: the text does not have the SHA-256 of ARTS")


def exact_artifact_bytes(doc: TKFDocument, art_id: int) -> bytes:
    """The source bytes of an exact artifact, checked again against its SHA-256."""
    if art_id not in exact_artifact_ids(doc):
        raise TKFSecurityError(f"Artifact {art_id} has no exact text in this document")
    return b"".join(_exact_chunks(doc, art_id))


def _validate_exact_artifacts(doc: TKFDocument) -> None:
    exact = exact_artifact_ids(doc)
    if sum(doc.artifacts[a].byte_len for a in exact) > MAX_FILE_BYTES:
        raise TKFSecurityError("Exact artifacts exceed MAX_FILE_BYTES in total")
    for art_id in exact:
        for _ in _exact_chunks(doc, art_id):
            pass


def _validate_no_lean_proof_claim(doc: TKFDocument) -> None:
    """SPEC 4.5: the kernel does not read Lean, so no structure says that a Lean node proves or is proved."""
    lean = {
        nd.node_id for nd in doc.nodes
        if nd.art_id != NONE_U32 and doc.artifacts[nd.art_id].role == ART_ROLE_LEAN
    }
    if not lean:
        return
    if any(doc.nodes[n].flags & NODE_FLAG_PROVED for n in lean):
        raise TKFSecurityError("Proof claim on a Lean node: PROVED flag")
    e, r, h = doc.edges, doc.relations, doc.hyperedges
    proves, target = EDGE_TYPE_BY_NAME["PROVES"], EDGE_ROLE_ENUM["PROOF_OF_TARGET"]
    for src in range(e.num_nodes):
        for k in range(e.indptr[src], e.indptr[src + 1]):
            if (e.etype[k] == proves or doc.edge_roles[k] == target) and (src in lean or e.dst[k] in lean):
                raise TKFSecurityError("Proof claim on a Lean node: PROVES or PROOF_OF_TARGET edge")
    for head, kind, is_node, tail in zip(r.head_node, r.rel_type, r.tail_is_node, r.tail_id):
        if kind == REL_TYPE_BY_NAME["PROVES"] and (head in lean or (is_node and tail in lean)):
            raise TKFSecurityError("Proof claim on a Lean node: PROVES relation")
    if any(kind == 0 and head in lean for kind, head in zip(h.he_kind, h.he_head_node)) or any(
        role in (0, 1) and member in lean for member, role in zip(h.he_members, h.he_roles)
    ):
        raise TKFSecurityError("Proof claim on a Lean node: PROOF_BUNDLE head, CLAIM or PROOF in HYPE")


def validate_document(doc: TKFDocument) -> None:
    """Strictly validate all structural, profile, bounds, acyclicity, partition, canonicality, and epistemic invariants."""
    _validate_document_and_kb(doc)


def _canonical_json_encode(obj: Any) -> bytes:
    try:
        ek._assert_no_floats(obj, "epistemic_json")
    except ek.EpistemicSecurityError as exc:
        raise TKFSecurityError(str(exc)) from exc
    try:
        return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=True, allow_nan=False).encode("utf-8")
    except (TypeError, ValueError, RecursionError) as exc:
        raise TKFSecurityError(f"epistemic_json: canonical JSON encode failed: {exc}") from exc


def _canonical_json_decode(raw: bytes, ctx: str) -> Any:
    try:
        text = raw.decode("utf-8", errors="strict")
    except UnicodeDecodeError as exc:
        raise TKFSecurityError(f"{ctx}: invalid UTF-8") from exc

    def _reject_float(s: str) -> Any:
        raise TKFSecurityError(f"{ctx}: floating-point literal forbidden in epistemic section: {s!r}")

    def _parse_bounded_int(s: str) -> int:
        digits = s[1:] if s.startswith("-") else s
        if len(digits) > ek.MAX_JSON_INT_DIGITS:
            raise TKFSecurityError(f"{ctx}: JSON integer exceeds {ek.MAX_JSON_INT_DIGITS} digits")
        return int(s)

    def _reject_dup_keys(pairs: List[Tuple[str, Any]]) -> Dict[str, Any]:
        out: Dict[str, Any] = {}
        for k, v in pairs:
            if k in out:
                raise TKFSecurityError(f"{ctx}: duplicate JSON key forbidden: {k!r}")
            out[k] = v
        return out

    try:
        obj = json.loads(
            text,
            parse_int=_parse_bounded_int,
            parse_float=_reject_float,
            parse_constant=_reject_float,
            object_pairs_hook=_reject_dup_keys,
        )
    except TKFSecurityError:
        raise
    except (json.JSONDecodeError, ValueError, RecursionError) as exc:
        raise TKFSecurityError(f"{ctx}: malformed JSON: {exc}") from exc
    try:
        ek._assert_no_floats(obj, ctx)
    except ek.EpistemicSecurityError as exc:
        raise TKFSecurityError(f"{ctx}: {exc}") from exc
    if _canonical_json_encode(obj) != raw:
        raise TKFSecurityError(f"{ctx}: non-canonical JSON encoding rejected")
    return obj


def _encode_erol(edge_roles: Sequence[int]) -> bytes:
    n = len(edge_roles)
    if n > MAX_EDGES:
        raise TKFSecurityError(f"EROL edge count {n} exceeds MAX_EDGES")
    out = bytearray(_EROL_HDR64.pack(n, 0, b"\x00" * 56))
    for i, r in enumerate(edge_roles):
        if type(r) is not int or not (0 <= r <= 6):
            raise TKFSecurityError(f"EROL invalid role {r!r} at {i}")
        out.append(r)
    return bytes(out)


def _decode_erol(sec: memoryview, expected_edges: int) -> Tuple[int, ...]:
    if len(sec) < 64:
        raise TKFSecurityError("EROL truncated 64B header")
    n_edges, res0, zpad = _EROL_HDR64.unpack_from(sec, 0)
    if res0 != 0 or any(zpad):
        raise TKFSecurityError("EROL non-zero header padding")
    if n_edges != expected_edges or len(sec) != 64 + n_edges:
        raise TKFSecurityError(f"EROL length mismatch: n_edges={n_edges}, expected={expected_edges}, len={len(sec)}")
    roles = tuple(sec[64 : 64 + n_edges])
    for i, r in enumerate(roles):
        if r > 6:
            raise TKFSecurityError(f"EROL invalid role enum {r} at {i}")
    return roles


def _encode_epistemic_sections(verified_kb: ek.VerifiedKnowledgeBase) -> Tuple[bytes, bytes, bytes]:
    """Encode verified KnowledgeRecords strictly in topological order into 64B-aligned (KOBJ, OPDF, CERT)."""
    ordered_ids = verified_kb.topo_order
    n_kobj = len(ordered_ids)
    if n_kobj > MAX_KOBJS:
        raise TKFSecurityError(f"KOBJ count {n_kobj} exceeds {MAX_KOBJS}")
    idx_by_id = {rid: i for i, rid in enumerate(ordered_ids)}

    kobj_rows = bytearray()
    kobj_blobs = bytearray()
    uses_offsets: List[int] = [0]
    uses_targets: List[int] = []

    opdf_rows = bytearray()
    opdf_blobs = bytearray()
    opdf_count = 0

    cert_rows = bytearray()
    cert_blobs = bytearray()
    cert_count = 0

    for kidx, rid in enumerate(ordered_ids):
        rec = verified_kb.records[rid]
        for u in rec.uses:
            uses_targets.append(idx_by_id[u])
        uses_offsets.append(len(uses_targets))

        k_payload = {
            "record_id": rec.record_id,
            "kind": rec.kind,
            "title": rec.title,
            "assumptions": list(rec.assumptions),
            "uses": list(rec.uses),
            "statement": ek._deep_copy_json(rec.statement),
            "metadata": ek._deep_copy_json(rec.metadata),
        }
        k_bytes = _canonical_json_encode(k_payload)
        k_off = len(kobj_blobs)
        kobj_blobs.extend(k_bytes)
        if len(kobj_blobs) > MAX_EPISTEMIC_BLOB_BYTES:
            raise TKFSecurityError("KOBJ blob pool exceeds MAX_EPISTEMIC_BLOB_BYTES")

        has_op = 1 if rec.operator_def is not None else 0
        rec_mdl = rec.mdl_cost()
        if len(rec.steps) > 0xFFFF or rec_mdl > 0xFFFFFFFF:
            raise TKFSecurityError(f"KOBJ[{kidx}] step count or mdl_cost exceeds wire bounds")
        if k_off > 0xFFFFFFFF or len(k_bytes) > 0xFFFFFFFF:
            raise TKFSecurityError(f"KOBJ[{kidx}] blob offset/length exceeds u32")
        kobj_rows.extend(
            _KOBJ_ROW.pack(
                RECORD_KIND_ENUM[rec.kind],
                has_op,
                len(rec.steps),
                rec_mdl,
                bytes.fromhex(rec.structural_sha256()),
                bytes.fromhex(rec.record_sha256()),
                k_off,
                len(k_bytes),
            )
        )

        if rec.operator_def is not None:
            opd = rec.operator_def
            if opdf_count >= MAX_OPDFS:
                raise TKFSecurityError(f"OPDF count exceeds {MAX_OPDFS}")
            opd_mdl = opd.mdl_cost()
            if len(opd.params) > 0xFF or opd_mdl > 0xFFFF:
                raise TKFSecurityError(f"OPDF[{opdf_count}] arity or mdl_cost exceeds wire bounds")
            o_bytes = _canonical_json_encode(opd.to_dict())
            o_off = len(opdf_blobs)
            opdf_blobs.extend(o_bytes)
            if len(opdf_blobs) > MAX_EPISTEMIC_BLOB_BYTES or o_off > 0xFFFFFFFF or len(o_bytes) > 0xFFFFFFFF:
                raise TKFSecurityError("OPDF blob pool exceeds MAX_EPISTEMIC_BLOB_BYTES")
            opdf_rows.extend(
                _OPDF_ROW.pack(
                    OP_KIND_ENUM[opd.kind],
                    len(opd.params),
                    opd_mdl,
                    kidx,
                    bytes.fromhex(opd.structural_sha256()),
                    o_off,
                    len(o_bytes),
                )
            )
            opdf_count += 1

        for s_idx, step in enumerate(rec.steps):
            if cert_count >= MAX_CERTS or s_idx > 0xFFFF:
                raise TKFSecurityError("CERT count or step_index exceeds wire bounds")
            rule = str(step["rule"])
            c_bytes = _canonical_json_encode(ek._deep_copy_json(step))
            c_sha = hashlib.sha256(c_bytes).digest()
            c_off = len(cert_blobs)
            cert_blobs.extend(c_bytes)
            if len(cert_blobs) > MAX_EPISTEMIC_BLOB_BYTES or c_off > 0xFFFFFFFF or len(c_bytes) > 0xFFFFFFFF:
                raise TKFSecurityError("CERT blob pool exceeds MAX_EPISTEMIC_BLOB_BYTES")
            cert_rows.extend(
                _CERT_ROW.pack(
                    STEP_RULE_ENUM[rule],
                    0,
                    s_idx,
                    kidx,
                    c_sha,
                    c_off,
                    len(c_bytes),
                )
            )
            cert_count += 1

    kobj_sec = bytearray(_KOBJ_HDR64.pack(n_kobj, len(uses_targets), len(kobj_blobs), 0, b"\x00" * 48))
    kobj_sec.extend(kobj_rows)
    _pad_to(kobj_sec, SECTION_ALIGN)
    kobj_sec.extend(struct.pack(f"<{n_kobj + 1}I", *uses_offsets))
    if uses_targets:
        kobj_sec.extend(struct.pack(f"<{len(uses_targets)}I", *uses_targets))
    _pad_to(kobj_sec, SECTION_ALIGN)
    kobj_sec.extend(kobj_blobs)

    opdf_sec = bytearray(_OPDF_HDR64.pack(opdf_count, len(opdf_blobs), 0, b"\x00" * 52))
    opdf_sec.extend(opdf_rows)
    _pad_to(opdf_sec, SECTION_ALIGN)
    opdf_sec.extend(opdf_blobs)

    cert_sec = bytearray(_CERT_HDR64.pack(cert_count, len(cert_blobs), 0, b"\x00" * 52))
    cert_sec.extend(cert_rows)
    _pad_to(cert_sec, SECTION_ALIGN)
    cert_sec.extend(cert_blobs)

    return bytes(kobj_sec), bytes(opdf_sec), bytes(cert_sec)


def _decode_epistemic_sections(
    kobj_mv: memoryview,
    opdf_mv: memoryview,
    cert_mv: memoryview,
) -> Tuple[List[ek.KnowledgeRecord], ek.VerifiedKnowledgeBase]:
    # 1. Decode KOBJ
    if len(kobj_mv) < 64:
        raise TKFSecurityError("KOBJ truncated 64B header")
    n_kobj, n_uses, k_blob_len, res0, kzpad = _KOBJ_HDR64.unpack_from(kobj_mv, 0)
    if (
        res0 != 0
        or any(kzpad)
        or n_kobj > MAX_KOBJS
        or n_uses > n_kobj * n_kobj
        or k_blob_len > MAX_EPISTEMIC_BLOB_BYTES
    ):
        raise TKFSecurityError("KOBJ invalid header or bounds")
    pos = 64
    rows_end = pos + n_kobj * _KOBJ_ROW.size
    if rows_end > len(kobj_mv):
        raise TKFSecurityError("KOBJ truncated row table")
    k_entries: List[Tuple[int, int, int, int, bytes, bytes, int, int]] = []
    for i in range(n_kobj):
        row = _KOBJ_ROW.unpack_from(kobj_mv, pos + i * _KOBJ_ROW.size)
        if row[0] >= len(RECORD_KIND_LIST) or row[1] not in (0, 1):
            raise TKFSecurityError(f"KOBJ invalid kind/has_opdef at {i}")
        k_entries.append(row)
    pos = align_up(rows_end, SECTION_ALIGN)
    verify_zero_bytes(kobj_mv, rows_end, pos, "KOBJ.rows_pad")
    csr_bytes = (n_kobj + 1 + n_uses) * 4
    if pos + csr_bytes > len(kobj_mv):
        raise TKFSecurityError("KOBJ truncated uses CSR")
    uses_off = struct.unpack_from(f"<{n_kobj + 1}I", kobj_mv, pos)
    uses_tgt = struct.unpack_from(f"<{n_uses}I", kobj_mv, pos + (n_kobj + 1) * 4) if n_uses else ()
    if uses_off[0] != 0 or uses_off[-1] != n_uses:
        raise TKFSecurityError("KOBJ uses CSR endpoints invalid")
    csr_end = pos + csr_bytes
    blob_start = align_up(csr_end, SECTION_ALIGN)
    verify_zero_bytes(kobj_mv, csr_end, blob_start, "KOBJ.csr_pad")
    if blob_start + k_blob_len != len(kobj_mv):
        raise TKFSecurityError("KOBJ trailing or truncated blob bytes")
    k_blob_mv = kobj_mv[blob_start:]

    # 2. Decode OPDF
    if len(opdf_mv) < 64:
        raise TKFSecurityError("OPDF truncated 64B header")
    n_opdf, o_blob_len, ores0, ozpad = _OPDF_HDR64.unpack_from(opdf_mv, 0)
    if ores0 != 0 or any(ozpad) or n_opdf > MAX_OPDFS or o_blob_len > MAX_EPISTEMIC_BLOB_BYTES:
        raise TKFSecurityError("OPDF invalid header or bounds")
    o_rows_end = 64 + n_opdf * _OPDF_ROW.size
    if o_rows_end > len(opdf_mv):
        raise TKFSecurityError("OPDF truncated row table")
    o_blob_start = align_up(o_rows_end, SECTION_ALIGN)
    verify_zero_bytes(opdf_mv, o_rows_end, o_blob_start, "OPDF.rows_pad")
    if o_blob_start + o_blob_len != len(opdf_mv):
        raise TKFSecurityError("OPDF trailing or truncated blob bytes")
    o_blob_mv = opdf_mv[o_blob_start:]

    opdf_by_kobj: Dict[int, Dict[str, Any]] = {}
    o_cursor = 0
    prev_o_owner = -1
    for i in range(n_opdf):
        op_kind_id, arity, mdl_c, owner_kobj, struct_sha, boff, blen = _OPDF_ROW.unpack_from(
            opdf_mv, 64 + i * _OPDF_ROW.size
        )
        if op_kind_id >= len(OP_KIND_LIST) or owner_kobj >= n_kobj or owner_kobj <= prev_o_owner:
            raise TKFSecurityError(f"OPDF invalid or non-canonical owner order at row {i}")
        prev_o_owner = owner_kobj
        if boff != o_cursor or boff + blen > o_blob_len:
            raise TKFSecurityError(f"OPDF non-contiguous blob slice at {i}")
        o_cursor += blen
        raw_op = _canonical_json_decode(bytes(o_blob_mv[boff : boff + blen]), f"OPDF[{i}]")
        try:
            op_obj = ek.OperatorDef.from_dict(raw_op)
        except ek.EpistemicSecurityError as exc:
            raise TKFSecurityError(f"OPDF[{i}] invalid OperatorDef: {exc}") from exc
        if (
            OP_KIND_ENUM[op_obj.kind] != op_kind_id
            or len(op_obj.params) != arity
            or op_obj.mdl_cost() != mdl_c
            or bytes.fromhex(op_obj.structural_sha256()) != struct_sha
        ):
            raise TKFSecurityError(f"OPDF row {i} header/hash mismatch with decoded blob")
        opdf_by_kobj[owner_kobj] = raw_op
    if o_cursor != o_blob_len:
        raise TKFSecurityError("OPDF unreferenced blob bytes")

    # 3. Decode CERT
    if len(cert_mv) < 64:
        raise TKFSecurityError("CERT truncated 64B header")
    n_cert, c_blob_len, cres0, czpad = _CERT_HDR64.unpack_from(cert_mv, 0)
    if cres0 != 0 or any(czpad) or n_cert > MAX_CERTS or c_blob_len > MAX_EPISTEMIC_BLOB_BYTES:
        raise TKFSecurityError("CERT invalid header or bounds")
    c_rows_end = 64 + n_cert * _CERT_ROW.size
    if c_rows_end > len(cert_mv):
        raise TKFSecurityError("CERT truncated row table")
    c_blob_start = align_up(c_rows_end, SECTION_ALIGN)
    verify_zero_bytes(cert_mv, c_rows_end, c_blob_start, "CERT.rows_pad")
    if c_blob_start + c_blob_len != len(cert_mv):
        raise TKFSecurityError("CERT trailing or truncated blob bytes")
    c_blob_mv = cert_mv[c_blob_start:]

    certs_by_kobj: Dict[int, List[Dict[str, Any]]] = {i: [] for i in range(n_kobj)}
    c_cursor = 0
    prev_c_owner = -1
    for i in range(n_cert):
        rule_id, rres, step_idx, owner_kobj, c_sha, boff, blen = _CERT_ROW.unpack_from(
            cert_mv, 64 + i * _CERT_ROW.size
        )
        if rres != 0 or rule_id >= len(STEP_RULE_LIST) or owner_kobj >= n_kobj or owner_kobj < prev_c_owner:
            raise TKFSecurityError(f"CERT invalid or non-canonical row {i}")
        prev_c_owner = owner_kobj
        if boff != c_cursor or boff + blen > c_blob_len:
            raise TKFSecurityError(f"CERT non-contiguous blob slice at {i}")
        c_cursor += blen
        raw_bytes = bytes(c_blob_mv[boff : boff + blen])
        if hashlib.sha256(raw_bytes).digest() != c_sha:
            raise TKFSecurityError(f"CERT row {i} SHA-256 mismatch")
        step_obj = _canonical_json_decode(raw_bytes, f"CERT[{i}]")
        if type(step_obj) is not dict or step_obj.get("rule") != STEP_RULE_LIST[rule_id]:
            raise TKFSecurityError(f"CERT row {i} rule mismatch")
        if step_idx != len(certs_by_kobj[owner_kobj]):
            raise TKFSecurityError(f"CERT row {i} non-contiguous step_idx {step_idx}")
        certs_by_kobj[owner_kobj].append(step_obj)
    if c_cursor != c_blob_len:
        raise TKFSecurityError("CERT unreferenced blob bytes")

    # 4. Reassemble KnowledgeRecords & verify KOBJ rows, CSR uses, hashes, AND full proof replay!
    records: List[ek.KnowledgeRecord] = []
    id_by_idx: List[str] = []
    k_cursor = 0
    for i, (kind_id, has_op, step_cnt, mdl_c, struct_sha, rec_sha, boff, blen) in enumerate(k_entries):
        if boff != k_cursor or boff + blen > k_blob_len:
            raise TKFSecurityError(f"KOBJ non-contiguous blob slice at {i}")
        k_cursor += blen
        raw_k = _canonical_json_decode(bytes(k_blob_mv[boff : boff + blen]), f"KOBJ[{i}]")
        expected_k_keys = {"record_id", "kind", "title", "assumptions", "uses", "statement", "metadata"}
        if type(raw_k) is not dict or set(raw_k.keys()) != expected_k_keys:
            raise TKFSecurityError(f"KOBJ[{i}] payload must have exact keys {sorted(expected_k_keys)}")
        if bool(has_op) != (i in opdf_by_kobj):
            raise TKFSecurityError(f"KOBJ[{i}] has_opdef flag disagrees with OPDF table")
        if step_cnt != len(certs_by_kobj[i]):
            raise TKFSecurityError(f"KOBJ[{i}] step_count disagrees with CERT table")
        full_raw = dict(raw_k)
        full_raw["steps"] = certs_by_kobj[i]
        if has_op:
            full_raw["operator_def"] = opdf_by_kobj[i]
        try:
            rec = ek.KnowledgeRecord.from_dict(full_raw)
            rec_mdl = rec.mdl_cost()
            rec_struct_sha = bytes.fromhex(rec.structural_sha256())
            rec_full_sha = bytes.fromhex(rec.record_sha256())
        except ek.EpistemicSecurityError as exc:
            raise TKFSecurityError(f"KOBJ[{i}] invalid KnowledgeRecord: {exc}") from exc
        if (
            RECORD_KIND_ENUM[rec.kind] != kind_id
            or rec_mdl != mdl_c
            or rec_struct_sha != struct_sha
            or rec_full_sha != rec_sha
        ):
            raise TKFSecurityError(f"KOBJ[{i}] header/digest mismatch with reconstructed KnowledgeRecord")
        records.append(rec)
        id_by_idx.append(rec.record_id)
    if k_cursor != k_blob_len:
        raise TKFSecurityError("KOBJ unreferenced blob bytes")

    for i, rec in enumerate(records):
        s0, s1 = uses_off[i], uses_off[i + 1]
        if s1 < s0 or s1 > n_uses:
            raise TKFSecurityError(f"KOBJ[{i}] uses CSR monotonic violation")
        csr_uses = tuple(id_by_idx[t] for t in uses_tgt[s0:s1] if t < i)
        if len(csr_uses) != (s1 - s0) or csr_uses != rec.uses:
            raise TKFSecurityError(f"KOBJ[{i}] uses CSR disagrees with record.uses or violates topo order")

    try:
        verified_kb = ek.verify_knowledge_base(records)
    except ek.EpistemicSecurityError as exc:
        raise TKFSecurityError(f"Epistemic proof verification failed: {exc}") from exc
    return records, verified_kb


def _encode_csr64(csr: EdgeCSR) -> bytes:
    """Encode 64B-aligned columnar SoA CSR (shared by ECSR and RCSR)."""
    nnz = len(csr.dst)
    buf = bytearray(_CSR_HDR64.pack(csr.num_nodes, nnz, b"\x00" * 56))
    buf.extend(struct.pack(f"<{len(csr.indptr)}I", *csr.indptr))
    _pad_to(buf, SECTION_ALIGN)
    if nnz:
        buf.extend(struct.pack(f"<{nnz}I", *csr.dst))
        _pad_to(buf, SECTION_ALIGN)
        buf.extend(bytes(csr.etype))
        _pad_to(buf, SECTION_ALIGN)
        buf.extend(struct.pack(f"<{nnz}H", *csr.weight))
    return bytes(buf)


def _decode_csr64(p: memoryview, expected_nodes: int, ctx: str) -> EdgeCSR:
    if len(p) < 64:
        raise TKFSecurityError(f"{ctx}: truncated 64B header")
    c_nodes, c_nnz, zpad = _CSR_HDR64.unpack_from(p, 0)
    if any(zpad):
        raise TKFSecurityError(f"{ctx}: non-zero header padding")
    if c_nodes != expected_nodes or c_nnz > MAX_EDGES:
        raise TKFSecurityError(f"{ctx}: bounds invalid (nodes={c_nodes}, nnz={c_nnz})")
    pos = 64
    ind_bytes = (c_nodes + 1) * 4
    if pos + ind_bytes > len(p):
        raise TKFSecurityError(f"{ctx}: truncated indptr")
    indptr = struct.unpack_from(f"<{c_nodes + 1}I", p, pos)
    if indptr[0] != 0 or indptr[-1] != c_nnz:
        raise TKFSecurityError(f"{ctx}: indptr endpoints invalid ({indptr[0]}..{indptr[-1]} != 0..{c_nnz})")
    for i in range(c_nodes):
        if indptr[i] > indptr[i + 1]:
            raise TKFSecurityError(f"{ctx}: indptr not monotonic at row {i}")
    pos = _skip_pad64(p, pos + ind_bytes, f"{ctx}.indptr_pad")
    if c_nnz:
        dst_bytes = c_nnz * 4
        if pos + dst_bytes > len(p):
            raise TKFSecurityError(f"{ctx}: truncated dst/src")
        dst = struct.unpack_from(f"<{c_nnz}I", p, pos)
        for k, target in enumerate(dst):
            if target >= c_nodes:
                raise TKFSecurityError(f"{ctx}: target node out of range at edge {k}: {target} >= {c_nodes}")
        pos = _skip_pad64(p, pos + dst_bytes, f"{ctx}.dst_pad")
        if pos + c_nnz > len(p):
            raise TKFSecurityError(f"{ctx}: truncated etype")
        etype = tuple(p[pos : pos + c_nnz])
        pos = _skip_pad64(p, pos + c_nnz, f"{ctx}.etype_pad")
        wt_bytes = c_nnz * 2
        if pos + wt_bytes != len(p):
            raise TKFSecurityError(f"{ctx}: trailing or truncated weight bytes")
        weight = struct.unpack_from(f"<{c_nnz}H", p, pos)
    else:
        if pos != len(p):
            raise TKFSecurityError(f"{ctx}: trailing bytes on empty CSR")
        dst, etype, weight = (), (), ()
    return EdgeCSR(c_nodes, indptr, dst, etype, weight)


def encode_tkf(doc: TKFDocument) -> bytes:
    """Serialize a validated TKFDocument to 64B-aligned canonical 20-section NAGI-TKF v1-rc1 bytes."""
    verified_kb = _validate_document_and_kb(doc)

    n_syms = len(doc.symbols)
    n_nodes = len(doc.nodes)
    n_math = len(doc.math_exprs)
    sections: List[Tuple[bytes, bytes]] = []

    # 0. BOOT (0-entropy pinned Page-0 descriptor: empty or exact CANONICAL_BOOT_V1)
    sections.append((b"BOOT", CANONICAL_BOOT_V1 if doc.embed_boot else b""))

    # 1. ARTS
    buf = bytearray(struct.pack("<I", len(doc.artifacts)))
    for a in doc.artifacts:
        buf.extend(_ART_STRUCT.pack(a.art_id, a.role, a.flags, 0, a.byte_len, a.sha256, a.name_sym_id))
    sections.append((b"ARTS", bytes(buf)))

    # 2. SYMT (64B-aligned offsets: u32[S+1] for O(log S) mmap binary search + UTF-8 pool)
    encoded_syms = [s.encode("utf-8") for s in doc.symbols]
    offsets = [0] * (n_syms + 1)
    acc_off = 0
    for i, b in enumerate(encoded_syms):
        acc_off += len(b)
        offsets[i + 1] = acc_off
    pool = b"".join(encoded_syms)
    sym_buf = bytearray(_SYMT_HDR64.pack(n_syms, len(pool), b"\x00" * 56))
    sym_buf.extend(struct.pack(f"<{n_syms + 1}I", *offsets))
    _pad_to(sym_buf, SECTION_ALIGN)
    sym_buf.extend(pool)
    sections.append((b"SYMT", bytes(sym_buf)))

    # 3. LIDX (64B-aligned zero-decode sorted label index: label_sym_id: u32[L], node_id: u32[L])
    l_sids, l_nids = build_label_index(doc.nodes)
    n_lidx = len(l_sids)
    lidx_buf = bytearray(_LIDX_HDR64.pack(n_lidx, b"\x00" * 60))
    if n_lidx:
        lidx_buf.extend(struct.pack(f"<{n_lidx}I", *l_sids))
        _pad_to(lidx_buf, SECTION_ALIGN)
        lidx_buf.extend(struct.pack(f"<{n_lidx}I", *l_nids))
    sections.append((b"LIDX", bytes(lidx_buf)))

    # 4. NODE (32 B/row)
    buf = bytearray(struct.pack("<I", n_nodes))
    for nd in doc.nodes:
        art_u16 = NONE_U16 if nd.art_id == NONE_U32 else nd.art_id
        buf.extend(_NODE_WIRE_STRUCT.pack(
            nd.kind, nd.flags, art_u16,
            nd.parent_id, nd.label_sym_id, nd.title_sym_id,
            nd.src_byte_start, nd.src_byte_end,
            nd.tok_len, nd.math_len,
        ))
    sections.append((b"NODE", bytes(buf)))

    # 5. TOKS (exact dynamic k-bit packing; 0 bytes in SEMANTIC_TENSOR)
    if doc.tokens:
        enc_toks = [
            (((t & ~TOKEN_MATH_BIT) << 1) | 1) if (t & TOKEN_MATH_BIT) else (t << 1)
            for t in doc.tokens
        ]
        k_tok = minimal_bit_width(enc_toks)
        toks_body = pack_kbit(enc_toks, k_tok)
    else:
        k_tok = 0
        toks_body = b""
    sections.append((b"TOKS", struct.pack("<IBBBB", len(doc.tokens), k_tok, 0, 0, 0) + toks_body))

    # 6. MATH
    max_ast_len = max((m.ast_len for m in doc.math_exprs), default=0)
    max_comp = max((m.complexity for m in doc.math_exprs), default=0)
    math_row_mode = 0 if (max_ast_len <= 0xFFFF and max_comp <= 0xFFFF) else 1
    sparse_labels = [(m.expr_id, m.label_sym_id) for m in doc.math_exprs if m.label_sym_id != NONE_U32]
    buf = bytearray(struct.pack("<IIBBH", n_math, len(sparse_labels), math_row_mode, 0, 0))
    row_st = _MATH_WIRE_NARROW if math_row_mode == 0 else _MATH_WIRE_WIDE
    for m in doc.math_exprs:
        buf.extend(row_st.pack(m.mode, m.ast_len, m.complexity))
    for eid, lsid in sparse_labels:
        buf.extend(_MATH_LABEL_STRUCT.pack(eid, lsid))
    sections.append((b"MATH", bytes(buf)))

    # 7. MAST (exact dynamic k-bit packed columnar)
    n_mast = len(doc.mast_nodes)
    if n_mast:
        m_ops = [an.opcode for an in doc.mast_nodes]
        m_prs = [0 if an.parent_rel == NONE_U32 else (an.parent_rel + 1) for an in doc.mast_nodes]
        m_syms = [0 if an.sym_id == NONE_U32 else (an.sym_id + 1) for an in doc.mast_nodes]
        k_op = minimal_bit_width(m_ops)
        k_pr = minimal_bit_width(m_prs)
        k_sym = minimal_bit_width(m_syms)
        mast_body = pack_kbit(m_ops, k_op) + pack_kbit(m_prs, k_pr) + pack_kbit(m_syms, k_sym)
    else:
        k_op = k_pr = k_sym = 0
        mast_body = b""
    sections.append((b"MAST", struct.pack("<IBBBB", n_mast, k_op, k_pr, k_sym, 0) + mast_body))

    # 8. ECSR (64B-aligned SoA)
    sections.append((b"ECSR", _encode_csr64(doc.edges)))

    # 9. RCSR (64B-aligned SoA exact reverse transpose of ECSR)
    rcsr = build_reverse_csr(doc.edges)
    sections.append((b"RCSR", _encode_csr64(rcsr)))

    # 10. HYPE
    h = doc.hyperedges
    n_he = len(h.he_kind)
    n_mem = len(h.he_members)
    hype_bytes = (
        struct.pack("<II", n_he, n_mem)
        + (bytes(h.he_kind) if n_he else b"")
        + (struct.pack(f"<{n_he}I", *h.he_head_node) if n_he else b"")
        + struct.pack(f"<{len(h.he_indptr)}I", *h.he_indptr)
        + (struct.pack(f"<{n_mem}I", *h.he_members) if n_mem else b"")
        + (bytes(h.he_roles) if n_mem else b"")
    )
    sections.append((b"HYPE", hype_bytes))

    # 11. SMTX (64B-aligned SoA with canonical minimal native byte widths u16/u32 for zero-copy!)
    sm = doc.sym_matrix
    sm_nnz = len(sm.sym_id)
    sym_w = 2 if max(sm.sym_id, default=0) <= 0xFFFF else 4
    freq_w = 2 if max(sm.freq, default=0) <= 0xFFFF else 4
    sm_buf = bytearray(_SMTX_HDR64.pack(sm.num_nodes, sm.num_syms, sm_nnz, sym_w, freq_w, b"\x00" * 50))
    sm_buf.extend(struct.pack(f"<{len(sm.indptr)}I", *sm.indptr))
    _pad_to(sm_buf, SECTION_ALIGN)
    if sm_nnz:
        sfmt = "H" if sym_w == 2 else "I"
        ffmt = "H" if freq_w == 2 else "I"
        sm_buf.extend(struct.pack(f"<{sm_nnz}{sfmt}", *sm.sym_id))
        _pad_to(sm_buf, SECTION_ALIGN)
        sm_buf.extend(struct.pack(f"<{sm_nnz}{ffmt}", *sm.freq))
    sections.append((b"SMTX", bytes(sm_buf)))

    # 12. RELT (exact dynamic k-bit packed typed semantic propositions)
    rel = doc.relations
    n_rels = len(rel.head_node)
    if n_rels:
        r_tail_enc = [(tid << 1) | int(tin) for tid, tin in zip(rel.tail_id, rel.tail_is_node)]
        r_scope_enc = [0 if sc == NONE_U32 else (sc + 1) for sc in rel.scope_node]
        k_rh = minimal_bit_width(rel.head_node)
        k_rr = minimal_bit_width(rel.rel_type)
        k_rt = minimal_bit_width(r_tail_enc)
        k_rs = minimal_bit_width(r_scope_enc)
        k_rw = minimal_bit_width(rel.weight)
        relt_body = (
            pack_kbit(rel.head_node, k_rh)
            + pack_kbit(rel.rel_type, k_rr)
            + pack_kbit(r_tail_enc, k_rt)
            + pack_kbit(r_scope_enc, k_rs)
            + pack_kbit(rel.weight, k_rw)
        )
    else:
        k_rh = k_rr = k_rt = k_rs = k_rw = 0
        relt_body = b""
    sections.append((b"RELT", _RELT_HDR_STRUCT.pack(n_rels, k_rh, k_rr, k_rt, k_rs, k_rw, 0, 0, 0) + relt_body))

    # 13. FACT (64B-aligned SoA zero-copy INT8 low-rank manifold + exact sparse residual)
    ft = doc.factor
    n_c = ft.num_concepts
    rk = ft.rank
    n_res = len(ft.res_node)
    f_buf = bytearray(_FACT_HDR64.pack(
        n_nodes, n_c, rk, n_res,
        ft.res_scale, ft.energy_retained_pct, ft.frob_rel_err,
        b"\x00" * 36,
    ))
    if n_c:
        f_buf.extend(struct.pack(f"<{n_c}I", *ft.concept_sym_ids))
        _pad_to(f_buf, SECTION_ALIGN)
    if rk:
        f_buf.extend(struct.pack(f"<{rk}f", *ft.sigma))
        _pad_to(f_buf, SECTION_ALIGN)
        f_buf.extend(struct.pack(f"<{rk}f", *ft.s_u))
        _pad_to(f_buf, SECTION_ALIGN)
        f_buf.extend(struct.pack(f"<{rk}f", *ft.s_v))
        _pad_to(f_buf, SECTION_ALIGN)
        f_buf.extend(ft.q_u)
        _pad_to(f_buf, SECTION_ALIGN)
        f_buf.extend(ft.q_v)
        _pad_to(f_buf, SECTION_ALIGN)
    if n_res:
        f_buf.extend(struct.pack(f"<{n_res}I", *ft.res_node))
        _pad_to(f_buf, SECTION_ALIGN)
        f_buf.extend(struct.pack(f"<{n_res}I", *ft.res_concept))
        _pad_to(f_buf, SECTION_ALIGN)
        f_buf.extend(struct.pack(f"<{n_res}h", *ft.res_q16))
    sections.append((b"FACT", bytes(f_buf)))

    # 14. FEAT (64B-aligned zero-copy dense f32[N x 12])
    feat_buf = bytearray(_FEAT_HDR64.pack(n_nodes, FEAT_DIMS, b"\x00" * 56))
    if doc.features:
        feat_buf.extend(struct.pack(f"<{len(doc.features)}f", *doc.features))
    sections.append((b"FEAT", bytes(feat_buf)))

    # 15. COVG
    buf = bytearray(struct.pack("<I", len(doc.coverage)))
    for c in doc.coverage:
        buf.extend(_COVG_STRUCT.pack(
            c.art_id, c.total_bytes, c.covered_bytes,
            c.nonws_bytes, c.covered_nonws_bytes, c.unresolved_refs,
        ))
    sections.append((b"COVG", bytes(buf)))

    # 16. EROL (64B-aligned L2 edge role table parallel to ECSR)
    sections.append((b"EROL", _encode_erol(doc.edge_roles)))

    # 17-19. KOBJ / OPDF / CERT (64B-aligned epistemic knowledge objects, operator defs & proof certs)
    kobj_bytes, opdf_bytes, cert_bytes = _encode_epistemic_sections(verified_kb)
    sections.append((b"KOBJ", kobj_bytes))
    sections.append((b"OPDF", opdf_bytes))
    sections.append((b"CERT", cert_bytes))

    # Assemble 64B-Aligned TOC & Merkle-Authenticated Header (strictly 0x00 padding between sections!)
    sec_count = len(sections)
    if sec_count != len(CANONICAL_TAGS):
        raise TKFSecurityError(f"Internal section count mismatch: {sec_count}")
    hdr_toc_bytes = HEADER_SIZE + sec_count * TOC_ENTRY_SIZE
    cursor = hdr_toc_bytes
    toc_buf = bytearray()
    sec_offsets: List[int] = []
    for tag, payload in sections:
        cursor = align_up(cursor, SECTION_ALIGN)
        sec_offsets.append(cursor)
        digest = hashlib.sha256(payload).digest()
        toc_buf.extend(_TOC_STRUCT.pack(tag, 0, cursor, len(payload), digest))
        cursor += len(payload)

    total_bytes = cursor
    if total_bytes > MAX_FILE_BYTES:
        raise TKFSecurityError(f"Encoded file exceeds MAX_FILE_BYTES ({total_bytes} > {MAX_FILE_BYTES})")

    hdr_prefix = _HDR_PREFIX_STRUCT.pack(
        MAGIC, MINOR_VERSION, doc.profile, 0, sec_count, 0,
        total_bytes, hdr_toc_bytes, 0, b"\x00" * 16,
    )
    root_merkle = hashlib.sha256(hdr_prefix + bytes(toc_buf)).digest()

    out = bytearray(hdr_prefix)
    out.extend(root_merkle)
    out.extend(toc_buf)
    for off, (_, payload) in zip(sec_offsets, sections):
        pad_n = off - len(out)
        if pad_n > 0:
            out.extend(b"\x00" * pad_n)
        out.extend(payload)
    if len(out) != total_bytes:
        raise TKFSecurityError("Encoded byte length mismatch")
    return bytes(out)


def _read_exact(mv: memoryview, pos: int, n: int, ctx: str) -> Tuple[memoryview, int]:
    if n < 0 or pos + n > len(mv):
        raise TKFSecurityError(f"Truncated section {ctx}: need {n} bytes at {pos}, len={len(mv)}")
    return mv[pos : pos + n], pos + n


def parse_and_verify_header_toc(mv: memoryview) -> Tuple[int, bytes, Dict[bytes, Tuple[int, int, bytes]]]:
    """Verify ONLY header + TOC Merkle + 64B section alignment metadata (1 OS page!).

    Used by both full decode_tkf() and zero-copy lazy MmapTKF.
    Returns (profile, root_merkle_sha256, toc_map[tag] = (offset, length, sha256)).
    """
    actual_len = len(mv)
    if actual_len < HEADER_SIZE:
        raise TKFSecurityError(f"File too small for header: {actual_len} < {HEADER_SIZE}")
    if actual_len > MAX_FILE_BYTES:
        raise TKFSecurityError(f"File exceeds MAX_FILE_BYTES: {actual_len} > {MAX_FILE_BYTES}")

    magic, minor, profile, flags, sec_count, res0, total_bytes, hdr_toc_bytes, res1, res2 = (
        _HDR_PREFIX_STRUCT.unpack_from(mv, 0)
    )
    if magic != MAGIC:
        raise TKFSecurityError(f"Bad magic: {bytes(magic)!r}")
    if minor != MINOR_VERSION:
        raise TKFSecurityError(f"Unsupported minor version: {minor} (expected {MINOR_VERSION})")
    if profile not in PROFILE_NAMES:
        raise TKFSecurityError(f"Unknown header profile: {profile}")
    if flags != 0 or res0 != 0 or res1 != 0 or any(res2):
        raise TKFSecurityError("Non-zero flags or reserved header bytes rejected")
    if sec_count != len(CANONICAL_TAGS) or sec_count > MAX_SECTIONS:
        raise TKFSecurityError(f"Invalid section_count: {sec_count}")
    if total_bytes != actual_len:
        raise TKFSecurityError(f"Trailing/truncated bytes: header total={total_bytes}, actual={actual_len}")
    expected_hdr_toc = HEADER_SIZE + sec_count * TOC_ENTRY_SIZE
    if hdr_toc_bytes != expected_hdr_toc or hdr_toc_bytes > actual_len:
        raise TKFSecurityError(f"Invalid header_and_toc_bytes: {hdr_toc_bytes} != {expected_hdr_toc}")

    root_merkle = bytes(mv[48:80])
    toc_mv = mv[HEADER_SIZE:hdr_toc_bytes]
    calc_merkle = hashlib.sha256(bytes(mv[0:48]) + bytes(toc_mv)).digest()
    if calc_merkle != root_merkle:
        raise TKFSecurityError("Header/TOC root_merkle_sha256 mismatch (tampered header or TOC)")

    toc_map: Dict[bytes, Tuple[int, int, bytes]] = {}
    prev_end = hdr_toc_bytes
    for i in range(sec_count):
        tag, sflags, off, blen, expected_sha = _TOC_STRUCT.unpack_from(toc_mv, i * TOC_ENTRY_SIZE)
        if tag != CANONICAL_TAGS[i]:
            raise TKFSecurityError(f"Section {i} tag mismatch: {tag!r} != {CANONICAL_TAGS[i]!r}")
        if sflags != 0:
            raise TKFSecurityError(f"Section {tag!r} non-zero flags {sflags} rejected")
        expected_off = align_up(prev_end, SECTION_ALIGN)
        if off != expected_off or (off & (SECTION_ALIGN - 1)) != 0:
            raise TKFSecurityError(
                f"Section {tag!r} alignment/gap violation: offset={off} != expected 64B-aligned {expected_off}"
            )
        if blen > actual_len - off:
            raise TKFSecurityError(f"Section {tag!r} exceeds file bounds")
        if tag == b"BOOT":
            valid_empty = blen == 0 and expected_sha == _EMPTY_SHA256_BYTES
            valid_pinned = blen == len(CANONICAL_BOOT_V1) and expected_sha == _CANONICAL_BOOT_SHA256_BYTES
            if not (valid_empty or valid_pinned):
                raise TKFSecurityError(
                    f"BOOT TOC entry rejected: length={blen}, sha256={expected_sha.hex()} "
                    f"(must be empty 0 B or pinned CANONICAL_BOOT_V1 {len(CANONICAL_BOOT_V1)} B)"
                )
        toc_map[tag] = (off, blen, expected_sha)
        prev_end = off + blen

    if prev_end != actual_len:
        raise TKFSecurityError(f"Unreferenced trailing bytes: {prev_end} != {actual_len}")
    return profile, root_merkle, toc_map


def decode_tkf(raw: bytes | bytearray | memoryview) -> TKFDocument:
    """Zero-trust, fail-closed full decoder for 64B-aligned canonical NAGI-TKF v1-rc1 bytes."""
    mv = memoryview(raw)
    profile, root_merkle, toc_map = parse_and_verify_header_toc(mv)

    # Verify ALL inter-section zero-fill padding bytes AND every section SHA-256 BEFORE decoding!
    sec_slices: Dict[bytes, memoryview] = {}
    sec_digests: Dict[str, str] = {}
    prev_end = HEADER_SIZE + len(CANONICAL_TAGS) * TOC_ENTRY_SIZE
    for tag in CANONICAL_TAGS:
        off, blen, expected_sha = toc_map[tag]
        verify_zero_bytes(mv, prev_end, off, f"pre-{tag.decode('ascii')}-pad")
        payload = mv[off : off + blen]
        actual_sha = hashlib.sha256(payload).digest()
        if actual_sha != expected_sha:
            raise TKFSecurityError(f"Section {tag!r} SHA-256 mismatch (tampered payload)")
        sec_slices[tag] = payload
        sec_digests[tag.decode("ascii")] = actual_sha.hex()
        prev_end = off + blen

    # 0. BOOT (0-entropy pinned Page-0 descriptor check)
    boot_mv = sec_slices[b"BOOT"]
    if len(boot_mv) == 0:
        embed_boot = False
    elif len(boot_mv) == len(CANONICAL_BOOT_V1) and bytes(boot_mv) == CANONICAL_BOOT_V1:
        embed_boot = True
    else:
        raise TKFSecurityError(
            f"BOOT payload rejected: must be empty or exact CANONICAL_BOOT_V1 ({len(CANONICAL_BOOT_V1)} B)"
        )

    # 1. ARTS
    p = sec_slices[b"ARTS"]
    chunk, pos = _read_exact(p, 0, 4, "ARTS.count")
    (n_arts,) = struct.unpack("<I", chunk)
    if n_arts > MAX_ARTIFACTS or len(p) != 4 + n_arts * _ART_STRUCT.size:
        raise TKFSecurityError("ARTS section bounds or length mismatch")
    artifacts: List[ArtifactRec] = []
    for _ in range(n_arts):
        art_id, role, aflags, ares, blen, sha, name_sid = _ART_STRUCT.unpack_from(p, pos)
        pos += _ART_STRUCT.size
        if ares != 0:
            raise TKFSecurityError("ARTS non-zero reserved field")
        artifacts.append(ArtifactRec(art_id, role, aflags, blen, sha, name_sid))

    # 2. SYMT (64B-aligned offsets: u32[S+1] + UTF-8 pool)
    p = sec_slices[b"SYMT"]
    if len(p) < 64:
        raise TKFSecurityError("SYMT truncated 64B header")
    n_syms, pool_len, szpad = _SYMT_HDR64.unpack_from(p, 0)
    if any(szpad):
        raise TKFSecurityError("SYMT non-zero header padding")
    if n_syms > MAX_STRINGS or pool_len > MAX_SYMT_POOL_BYTES:
        raise TKFSecurityError(f"SYMT exceeds limits: n_syms={n_syms}, pool={pool_len}")
    off_bytes = (n_syms + 1) * 4
    if 64 + off_bytes > len(p):
        raise TKFSecurityError("SYMT truncated offsets")
    offsets = struct.unpack_from(f"<{n_syms + 1}I", p, 64)
    pool_start = _skip_pad64(p, 64 + off_bytes, "SYMT.offsets_pad")
    if pool_start + pool_len != len(p):
        raise TKFSecurityError("SYMT section byte length mismatch")
    if offsets[0] != 0 or offsets[-1] != pool_len:
        raise TKFSecurityError("SYMT offsets endpoints invalid")
    pool_mv = p[pool_start:]
    symbols: List[str] = []
    for i in range(n_syms):
        s0, s1 = offsets[i], offsets[i + 1]
        if s1 < s0 or s1 > pool_len or (s1 - s0) > MAX_STRING_BYTES:
            raise TKFSecurityError(f"SYMT offset invalid at {i}")
        try:
            s = bytes(pool_mv[s0:s1]).decode("utf-8", errors="strict")
        except UnicodeDecodeError as exc:
            raise TKFSecurityError(f"SYMT invalid UTF-8 at {i}") from exc
        symbols.append(s)

    # 3. LIDX (verify structure now, verify exact match with NODE after NODE decode!)
    p = sec_slices[b"LIDX"]
    if len(p) < 64:
        raise TKFSecurityError("LIDX truncated 64B header")
    n_lidx, lzpad = _LIDX_HDR64.unpack_from(p, 0)
    if any(lzpad) or n_lidx > MAX_NODES:
        raise TKFSecurityError("LIDX invalid header or bounds")
    if n_lidx:
        l_bytes = n_lidx * 4
        if 64 + l_bytes > len(p):
            raise TKFSecurityError("LIDX truncated label_sym_id")
        lidx_sids = struct.unpack_from(f"<{n_lidx}I", p, 64)
        l_pos = _skip_pad64(p, 64 + l_bytes, "LIDX.sids_pad")
        if l_pos + l_bytes != len(p):
            raise TKFSecurityError("LIDX section byte length mismatch")
        lidx_nids = struct.unpack_from(f"<{n_lidx}I", p, l_pos)
    else:
        if len(p) != 64:
            raise TKFSecurityError("LIDX trailing bytes on empty index")
        lidx_sids, lidx_nids = (), ()

    # 4. NODE
    p = sec_slices[b"NODE"]
    chunk, pos = _read_exact(p, 0, 4, "NODE.count")
    (n_nodes,) = struct.unpack("<I", chunk)
    if n_nodes > MAX_NODES or len(p) != 4 + n_nodes * _NODE_WIRE_STRUCT.size:
        raise TKFSecurityError("NODE bounds or length mismatch")
    raw_nodes = []
    tok_cur = 0
    math_cur = 0
    for i in range(n_nodes):
        kind, nflags, art_u16, parent_id, lbl_sid, ttl_sid, sb0, sb1, tlen, mlen = (
            _NODE_WIRE_STRUCT.unpack_from(p, pos)
        )
        pos += _NODE_WIRE_STRUCT.size
        art_id = NONE_U32 if art_u16 == NONE_U16 else art_u16
        raw_nodes.append((i, kind, nflags, parent_id, lbl_sid, ttl_sid, art_id, sb0, sb1, tok_cur, tlen, math_cur, mlen))
        tok_cur += tlen
        math_cur += mlen
        if tok_cur > MAX_TOKENS or math_cur > MAX_MATH_EXPRS:
            raise TKFSecurityError("NODE cumulative token/math offsets exceed limits")

    state = bytearray(n_nodes)
    node_depths = [0] * n_nodes
    for i in range(n_nodes):
        if state[i] == 2:
            continue
        chain: List[int] = []
        cur = i
        while cur != NONE_U32 and state[cur] == 0:
            if not (0 <= cur < n_nodes):
                raise TKFSecurityError(f"NODE parent_id out of range: {cur}")
            state[cur] = 1
            chain.append(cur)
            cur = raw_nodes[cur][3]
        if cur != NONE_U32 and state[cur] == 1:
            raise TKFSecurityError(f"Cycle detected in NODE parent tree involving node {cur}")
        base_d = -1 if cur == NONE_U32 else node_depths[cur]
        for x in reversed(chain):
            base_d += 1
            if base_d > 0xFFFF:
                raise TKFSecurityError("NODE tree depth exceeds u16")
            node_depths[x] = base_d
            state[x] = 2

    nodes: List[NodeRec] = []
    math_owner = [-1] * math_cur
    for row in raw_nodes:
        i, kind, nflags, parent_id, lbl_sid, ttl_sid, art_id, sb0, sb1, toff, tlen, moff, mlen = row
        nodes.append(NodeRec(i, kind, nflags, node_depths[i], parent_id, lbl_sid, ttl_sid, art_id, sb0, sb1, toff, tlen, moff, mlen))
        for eid in range(moff, moff + mlen):
            math_owner[eid] = i

    # Fail-closed LIDX consistency check against NODE!
    exp_lsids, exp_lnids = build_label_index(nodes)
    if lidx_sids != exp_lsids or lidx_nids != exp_lnids:
        raise TKFSecurityError("LIDX mismatch against NODE labels (tampered label index)")

    # 5. TOKS (exact dynamic k-bit)
    p = sec_slices[b"TOKS"]
    chunk, pos = _read_exact(p, 0, 8, "TOKS.hdr")
    n_toks, k_tok, r0, r1, r2 = struct.unpack("<IBBBB", chunk)
    if r0 != 0 or r1 != 0 or r2 != 0:
        raise TKFSecurityError("TOKS invalid reserved header bytes")
    if n_toks > MAX_TOKENS or n_toks != tok_cur:
        raise TKFSecurityError(f"TOKS count invalid: {n_toks} (expected {tok_cur})")
    if profile == PROFILE_SEMANTIC_TENSOR and (n_toks != 0 or k_tok != 0):
        raise TKFSecurityError(f"SEMANTIC_TENSOR profile forbids non-empty TOKS (n={n_toks}, k={k_tok})")
    enc_toks = unpack_kbit_canonical(p[8:], n_toks, k_tok, ctx="TOKS")
    tokens = [(TOKEN_MATH_BIT | (v >> 1)) if (v & 1) else (v >> 1) for v in enc_toks]

    # 6. MATH
    pm = sec_slices[b"MATH"]
    mchunk, mpos = _read_exact(pm, 0, 12, "MATH.hdr")
    n_math, n_labels, math_row_mode, mr0, mr1 = struct.unpack("<IIBBH", mchunk)
    if mr0 != 0 or mr1 != 0 or math_row_mode not in (0, 1):
        raise TKFSecurityError("MATH invalid header flags or row mode")
    if n_math > MAX_MATH_EXPRS or n_math != math_cur or n_labels > n_math:
        raise TKFSecurityError("MATH counts invalid")
    row_st = _MATH_WIRE_NARROW if math_row_mode == 0 else _MATH_WIRE_WIDE
    if len(pm) != 12 + n_math * row_st.size + n_labels * _MATH_LABEL_STRUCT.size:
        raise TKFSecurityError("MATH section byte length mismatch")
    raw_math = []
    ast_cur = 0
    max_ast_len = 0
    max_comp = 0
    for i in range(n_math):
        mode, alen, comp = row_st.unpack_from(pm, mpos)
        mpos += row_st.size
        if alen < 1 or ast_cur + alen > MAX_AST_NODES:
            raise TKFSecurityError(f"MATH invalid ast_len {alen} at {i}")
        raw_math.append((i, mode, ast_cur, alen, comp))
        ast_cur += alen
        if alen > max_ast_len:
            max_ast_len = alen
        if comp > max_comp:
            max_comp = comp
    exp_math_mode = 0 if (max_ast_len <= 0xFFFF and max_comp <= 0xFFFF) else 1
    if math_row_mode != exp_math_mode:
        raise TKFSecurityError(f"MATH non-canonical row_mode {math_row_mode} != {exp_math_mode}")
    math_labels = [NONE_U32] * n_math
    prev_leid = -1
    for _ in range(n_labels):
        leid, lsid = _MATH_LABEL_STRUCT.unpack_from(pm, mpos)
        mpos += _MATH_LABEL_STRUCT.size
        if not (0 <= leid < n_math) or leid <= prev_leid or not (0 <= lsid < n_syms):
            raise TKFSecurityError(f"MATH sparse label invalid at {leid}")
        math_labels[leid] = lsid
        prev_leid = leid

    # 7. MAST (exact dynamic k-bit columnar)
    pa = sec_slices[b"MAST"]
    achunk, apos = _read_exact(pa, 0, 8, "MAST.hdr")
    n_mast, k_op, k_pr, k_sym, ar0 = struct.unpack("<IBBBB", achunk)
    if ar0 != 0 or n_mast > MAX_AST_NODES or n_mast != ast_cur:
        raise TKFSecurityError("MAST header or count invalid")
    b_op = kbit_byte_len(n_mast, k_op)
    b_pr = kbit_byte_len(n_mast, k_pr)
    b_sym = kbit_byte_len(n_mast, k_sym)
    if len(pa) != 8 + b_op + b_pr + b_sym:
        raise TKFSecurityError("MAST section byte length mismatch")
    m_ops = unpack_kbit_canonical(pa[apos : apos + b_op], n_mast, k_op, ctx="MAST.op")
    apos += b_op
    m_prs = unpack_kbit_canonical(pa[apos : apos + b_pr], n_mast, k_pr, ctx="MAST.pr")
    apos += b_pr
    m_syms = unpack_kbit_canonical(pa[apos : apos + b_sym], n_mast, k_sym, ctx="MAST.sym")

    mast_nodes: List[MastNodeRec] = []
    math_exprs: List[MathExprRec] = []
    m_cursor = 0
    for i, mode, aoff, alen, comp in raw_math:
        ops = [0] * alen
        prs = [0] * alen
        sids = [0] * alen
        depths = [0] * alen
        children_cnt = [0] * alen
        expr_max_d = 0
        for local_idx in range(alen):
            op = m_ops[m_cursor]
            pr_enc = m_prs[m_cursor]
            sid_enc = m_syms[m_cursor]
            m_cursor += 1
            pr = NONE_U32 if pr_enc == 0 else (pr_enc - 1)
            sid = NONE_U32 if sid_enc == 0 else (sid_enc - 1)
            if local_idx == 0:
                if pr != NONE_U32:
                    raise TKFSecurityError("MAST root must have parent_rel == NONE")
                d = 0
            else:
                if pr == NONE_U32 or pr >= local_idx:
                    raise TKFSecurityError(f"MAST multi-root or cyclic parent_rel {pr} at {local_idx}")
                d = depths[pr] + 1
                if d > MAX_AST_DEPTH:
                    raise TKFSecurityError(f"MAST derived depth {d} exceeds MAX_AST_DEPTH={MAX_AST_DEPTH}")
                children_cnt[pr] += 1
            ops[local_idx] = op
            prs[local_idx] = pr
            sids[local_idx] = sid
            depths[local_idx] = d
            if d > expr_max_d:
                expr_max_d = d
        for local_idx in range(alen):
            mast_nodes.append(
                MastNodeRec(ops[local_idx], min(children_cnt[local_idx], 255), depths[local_idx], prs[local_idx], sids[local_idx])
            )
        math_exprs.append(MathExprRec(i, math_owner[i], mode, 0, expr_max_d, aoff, alen, math_labels[i], comp))

    # 8. ECSR & 9. RCSR (64B-aligned SoA + exact transpose verification!)
    edges = _decode_csr64(sec_slices[b"ECSR"], n_nodes, "ECSR")
    rcsr = _decode_csr64(sec_slices[b"RCSR"], n_nodes, "RCSR")
    if rcsr != build_reverse_csr(edges):
        raise TKFSecurityError("RCSR is not the exact transpose of ECSR (tampered reverse index)")

    # 10. HYPE
    p = sec_slices[b"HYPE"]
    chunk, pos = _read_exact(p, 0, 8, "HYPE.hdr")
    n_he, n_mem = struct.unpack("<II", chunk)
    if n_he > MAX_HYPEREDGES or n_mem > MAX_HYPEREDGE_MEMBERS:
        raise TKFSecurityError("HYPE bounds invalid")
    exp_len = 8 + n_he + n_he * 4 + (n_he + 1) * 4 + n_mem * 4 + n_mem
    if len(p) != exp_len:
        raise TKFSecurityError("HYPE section byte length mismatch")
    he_kind = tuple(p[pos : pos + n_he]) if n_he else ()
    pos += n_he
    he_head = struct.unpack_from(f"<{n_he}I", p, pos) if n_he else ()
    pos += n_he * 4
    he_indptr = struct.unpack_from(f"<{n_he + 1}I", p, pos)
    pos += (n_he + 1) * 4
    he_members = struct.unpack_from(f"<{n_mem}I", p, pos) if n_mem else ()
    pos += n_mem * 4
    he_roles = tuple(p[pos : pos + n_mem]) if n_mem else ()
    hyperedges = HypergraphRec(he_kind, he_head, he_indptr, he_members, he_roles)

    # 11. SMTX (64B-aligned SoA)
    p = sec_slices[b"SMTX"]
    if len(p) < 64:
        raise TKFSecurityError("SMTX truncated 64B header")
    sm_nodes, sm_syms, sm_nnz, sym_w, freq_w, smz = _SMTX_HDR64.unpack_from(p, 0)
    if any(smz) or sym_w not in (2, 4) or freq_w not in (2, 4):
        raise TKFSecurityError("SMTX invalid header padding or widths")
    if sm_nodes != n_nodes or sm_syms != n_syms or sm_nnz > MAX_SMTX_NNZ:
        raise TKFSecurityError("SMTX bounds invalid")
    pos = 64
    ind_b = (sm_nodes + 1) * 4
    if pos + ind_b > len(p):
        raise TKFSecurityError("SMTX truncated indptr")
    sm_indptr = struct.unpack_from(f"<{sm_nodes + 1}I", p, pos)
    pos = _skip_pad64(p, pos + ind_b, "SMTX.indptr_pad")
    if sm_nnz:
        sfmt = "H" if sym_w == 2 else "I"
        ffmt = "H" if freq_w == 2 else "I"
        sb = sm_nnz * sym_w
        if pos + sb > len(p):
            raise TKFSecurityError("SMTX truncated sym_id")
        sm_sym_id = struct.unpack_from(f"<{sm_nnz}{sfmt}", p, pos)
        pos = _skip_pad64(p, pos + sb, "SMTX.sym_pad")
        fb = sm_nnz * freq_w
        if pos + fb != len(p):
            raise TKFSecurityError("SMTX section byte length mismatch")
        sm_freq = struct.unpack_from(f"<{sm_nnz}{ffmt}", p, pos)
    else:
        if pos != len(p):
            raise TKFSecurityError("SMTX trailing bytes on empty matrix")
        sm_sym_id, sm_freq = (), ()
    exp_sw = 2 if max(sm_sym_id, default=0) <= 0xFFFF else 4
    exp_fw = 2 if max(sm_freq, default=0) <= 0xFFFF else 4
    if sym_w != exp_sw or freq_w != exp_fw:
        raise TKFSecurityError(f"SMTX non-canonical native widths ({sym_w},{freq_w}) != ({exp_sw},{exp_fw})")
    sym_matrix = SymMatrixCSR(sm_nodes, sm_syms, sm_indptr, sm_sym_id, sm_freq)

    # 12. RELT (exact dynamic k-bit)
    p = sec_slices[b"RELT"]
    chunk, pos = _read_exact(p, 0, _RELT_HDR_STRUCT.size, "RELT.hdr")
    n_rels, k_rh, k_rr, k_rt, k_rs, k_rw, rr0, rr1, rr2 = _RELT_HDR_STRUCT.unpack(chunk)
    if rr0 != 0 or rr1 != 0 or rr2 != 0 or n_rels > MAX_RELATIONS:
        raise TKFSecurityError("RELT header or bounds invalid")
    b_rh = kbit_byte_len(n_rels, k_rh)
    b_rr = kbit_byte_len(n_rels, k_rr)
    b_rt = kbit_byte_len(n_rels, k_rt)
    b_rs = kbit_byte_len(n_rels, k_rs)
    b_rw = kbit_byte_len(n_rels, k_rw)
    if len(p) != _RELT_HDR_STRUCT.size + b_rh + b_rr + b_rt + b_rs + b_rw:
        raise TKFSecurityError("RELT section byte length mismatch")
    r_head = unpack_kbit_canonical(p[pos : pos + b_rh], n_rels, k_rh, ctx="RELT.head")
    pos += b_rh
    r_type = unpack_kbit_canonical(p[pos : pos + b_rr], n_rels, k_rr, ctx="RELT.rel_type")
    pos += b_rr
    r_tail_enc = unpack_kbit_canonical(p[pos : pos + b_rt], n_rels, k_rt, ctx="RELT.tail")
    pos += b_rt
    r_scope_enc = unpack_kbit_canonical(p[pos : pos + b_rs], n_rels, k_rs, ctx="RELT.scope")
    pos += b_rs
    r_wt = unpack_kbit_canonical(p[pos : pos + b_rw], n_rels, k_rw, ctx="RELT.weight")
    relations = RelationTensor(
        head_node=r_head,
        rel_type=r_type,
        tail_is_node=tuple(bool(v & 1) for v in r_tail_enc),
        tail_id=tuple(v >> 1 for v in r_tail_enc),
        scope_node=tuple(NONE_U32 if v == 0 else (v - 1) for v in r_scope_enc),
        weight=r_wt,
    )

    # 13. FACT (64B-aligned SoA)
    p = sec_slices[b"FACT"]
    if len(p) < 64:
        raise TKFSecurityError("FACT truncated 64B header")
    ft_nodes, n_c, rk, n_res, res_scale, energy_pct, frob_err, fzpad = _FACT_HDR64.unpack_from(p, 0)
    if any(fzpad):
        raise TKFSecurityError("FACT non-zero header padding")
    if ft_nodes != n_nodes or n_c > MAX_FACT_CONCEPTS or rk > MAX_FACT_RANK or n_res > MAX_FACT_RESIDUAL:
        raise TKFSecurityError(f"FACT bounds invalid: N={ft_nodes}, C={n_c}, r={rk}, res={n_res}")
    pos = 64
    if n_c:
        cb = n_c * 4
        if pos + cb > len(p):
            raise TKFSecurityError("FACT truncated concept_sym_ids")
        concept_sym_ids = struct.unpack_from(f"<{n_c}I", p, pos)
        pos = _skip_pad64(p, pos + cb, "FACT.csym_pad")
    else:
        concept_sym_ids = ()
    if rk:
        rb = rk * 4
        if pos + rb > len(p):
            raise TKFSecurityError("FACT truncated sigma")
        sigma = struct.unpack_from(f"<{rk}f", p, pos)
        pos = _skip_pad64(p, pos + rb, "FACT.sigma_pad")
        if pos + rb > len(p):
            raise TKFSecurityError("FACT truncated s_u")
        s_u = struct.unpack_from(f"<{rk}f", p, pos)
        pos = _skip_pad64(p, pos + rb, "FACT.su_pad")
        if pos + rb > len(p):
            raise TKFSecurityError("FACT truncated s_v")
        s_v = struct.unpack_from(f"<{rk}f", p, pos)
        pos = _skip_pad64(p, pos + rb, "FACT.sv_pad")
        qu_b = ft_nodes * rk
        if pos + qu_b > len(p):
            raise TKFSecurityError("FACT truncated q_u")
        q_u = bytes(p[pos : pos + qu_b])
        pos = _skip_pad64(p, pos + qu_b, "FACT.qu_pad")
        qv_b = n_c * rk
        if pos + qv_b > len(p):
            raise TKFSecurityError("FACT truncated q_v")
        q_v = bytes(p[pos : pos + qv_b])
        pos = _skip_pad64(p, pos + qv_b, "FACT.qv_pad")
    else:
        sigma = s_u = s_v = ()
        q_u = q_v = b""
    if n_res:
        rnb = n_res * 4
        if pos + rnb > len(p):
            raise TKFSecurityError("FACT truncated res_node")
        res_node = struct.unpack_from(f"<{n_res}I", p, pos)
        pos = _skip_pad64(p, pos + rnb, "FACT.rnode_pad")
        if pos + rnb > len(p):
            raise TKFSecurityError("FACT truncated res_concept")
        res_concept = struct.unpack_from(f"<{n_res}I", p, pos)
        pos = _skip_pad64(p, pos + rnb, "FACT.rcon_pad")
        rqb = n_res * 2
        if pos + rqb != len(p):
            raise TKFSecurityError("FACT section byte length mismatch")
        res_q16 = struct.unpack_from(f"<{n_res}h", p, pos)
    else:
        if pos != len(p):
            raise TKFSecurityError("FACT trailing bytes after factors")
        res_node = res_concept = res_q16 = ()
    factor = FactorTensor(
        num_nodes=ft_nodes,
        num_concepts=n_c,
        rank=rk,
        concept_sym_ids=concept_sym_ids,
        sigma=sigma,
        s_u=s_u,
        s_v=s_v,
        q_u=q_u,
        q_v=q_v,
        res_scale=res_scale,
        res_node=res_node,
        res_concept=res_concept,
        res_q16=res_q16,
        energy_retained_pct=energy_pct,
        frob_rel_err=frob_err,
    )

    # 14. FEAT (64B-aligned)
    p = sec_slices[b"FEAT"]
    if len(p) < 64:
        raise TKFSecurityError("FEAT truncated 64B header")
    f_nodes, f_dims, fezpad = _FEAT_HDR64.unpack_from(p, 0)
    if any(fezpad) or f_nodes != n_nodes or f_dims != FEAT_DIMS:
        raise TKFSecurityError(f"FEAT header or shape mismatch: ({f_nodes}, {f_dims})")
    if len(p) != 64 + f_nodes * f_dims * 4:
        raise TKFSecurityError("FEAT section byte length mismatch")
    features = list(struct.unpack_from(f"<{f_nodes * f_dims}f", p, 64)) if f_nodes else []

    # 15. COVG
    p = sec_slices[b"COVG"]
    chunk, pos = _read_exact(p, 0, 4, "COVG.count")
    (n_cov,) = struct.unpack("<I", chunk)
    if n_cov > MAX_ARTIFACTS or len(p) != 4 + n_cov * _COVG_STRUCT.size:
        raise TKFSecurityError("COVG bounds or length mismatch")
    coverage: List[CoverageRec] = []
    for _ in range(n_cov):
        coverage.append(CoverageRec(*_COVG_STRUCT.unpack_from(p, pos)))
        pos += _COVG_STRUCT.size

    # 16. EROL (64B-aligned L2 edge role table parallel to ECSR)
    edge_roles = _decode_erol(sec_slices[b"EROL"], len(edges.dst))

    # 17-19. KOBJ / OPDF / CERT (independent zero-trust proof verification from scratch!)
    k_records, verified_kb = _decode_epistemic_sections(
        sec_slices[b"KOBJ"],
        sec_slices[b"OPDF"],
        sec_slices[b"CERT"],
    )

    doc = TKFDocument(
        artifacts=artifacts,
        symbols=symbols,
        nodes=nodes,
        tokens=tokens,
        math_exprs=math_exprs,
        mast_nodes=mast_nodes,
        edges=edges,
        hyperedges=hyperedges,
        sym_matrix=sym_matrix,
        features=features,
        coverage=coverage,
        profile=profile,
        relations=relations,
        factor=factor,
        edge_roles=edge_roles,
        knowledge_records=tuple(k_records),
        verified_kb=verified_kb,
        embed_boot=embed_boot,
        root_merkle_sha256=root_merkle,
        section_digests=sec_digests,
    )
    validate_document(doc)
    return doc


def with_epistemic_payload(
    base: TKFDocument | bytes | bytearray | memoryview,
    records: Sequence[ek.KnowledgeRecord],
    edge_roles: Optional[Sequence[int]] = None,
    *,
    embed_boot: Optional[bool] = None,
) -> bytes:
    """Attach verified epistemic KnowledgeRecords (and optional EROL) to a NAGI-TKF v1-rc1 container."""
    doc = base if isinstance(base, TKFDocument) else decode_tkf(base)
    roles = tuple(doc.edge_roles) if edge_roles is None else tuple(edge_roles)
    use_boot = doc.embed_boot if embed_boot is None else embed_boot
    if not isinstance(use_boot, bool):
        raise TKFSecurityError(f"embed_boot must be bool: {use_boot!r}")
    updated = dataclasses.replace(
        doc,
        edge_roles=roles,
        knowledge_records=tuple(records),
        verified_kb=None,
        embed_boot=use_boot,
        root_merkle_sha256=b"",
        section_digests={},
    )
    return encode_tkf(updated)
