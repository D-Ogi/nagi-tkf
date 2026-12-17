"""NAGI-TKF: Order-4 Reshaped Koszul Phase Transition (per_4 vs det_4, Theorem O),
Certified L2/L3 Tensor Knowledge Store (Theorem P), and Automated L4 Discovery Loop.

Pure Python stdlib, 100% exact fractions.Fraction arithmetic (zero floats in any
certificate or invariant). Connects all zero-solver tensor verifiers (Theorems A-T)
into a content-addressed, zero-trust certified knowledge store with constructive
certificate-producing algebraic inference rules:
  - COMPOSE_RESTRICTION:      (T_a >= T_b) & (T_b >= T_c) |- (T_a >= T_c)
  - TRANSFER_CP_UPPER:        (T_src >= T_dst) & (R_Q(T_src) <= r) |- (R_Q(T_dst) <= r)
  - TRANSFER_BORDER_CP_UPPER: (T_src >= T_dst) & (underline_R_Q(T_src) <= r) |- (underline_R_Q(T_dst) <= r)
  - DEDUCE_NON_DEGENERATION:  (underline_R_Q(T_src) <= r) & (underline_R_Q(T_dst) >= s) & (s > r) |- (T_src !|> T_dst)

Every derived fact constructs an explicit witness certificate and re-verifies it from
scratch through the corresponding zero-solver verifier.
"""

from __future__ import annotations

import dataclasses
import hashlib
import itertools
import json
import pathlib
import types
from fractions import Fraction
from typing import Any, Dict, List, Mapping, Optional, Sequence, Set, Tuple

from . import algebra as alg
from . import tensor_deformations as td
from . import tensor_geometry as tg
from . import tensor_higher as th
from . import tensor_tradeoffs as ttr
from . import tensor_triangle as tt
from . import tensor_universal as tu
from .mmap_engine import MmapTKF


# ---- Theorem O: Order-4 Mode-Merged Koszul Flattening (per_4 vs det_4, det = 16 = 2^4) ----

def reshape_order4_merge_middle(t4: tg.ExactTensor, name: str = "") -> tg.ExactTensor:
    """Merge modes (1, 2) of an order-4 ExactTensor (n0, n1, n2, n3) into order-3 (n0, n1*n2, n3).

    Every rank-1 order-4 tensor u (x) v (x) w (x) z maps to a rank-1 order-3 tensor
    u (x) (v (x) w) (x) z, so border_rank_K(T_4) >= border_rank_K(reshape(T_4)) over every field K!
    """
    if not isinstance(t4, tg.ExactTensor) or len(t4.shape) != 4:
        raise alg.AlgebraSecurityError("reshape_order4_merge_middle requires an order-4 ExactTensor")
    if not isinstance(name, str):
        raise alg.AlgebraSecurityError("reshape_order4_merge_middle name must be a str")
    n0, n1, n2, n3 = t4.shape
    mid = n1 * n2
    if mid > tg.MAX_TENSOR_DIM:
        raise alg.AlgebraSecurityError(f"Merged middle dimension {mid} exceeds MAX_TENSOR_DIM ({tg.MAX_TENSOR_DIM})")
    sparse: List[Tuple[Tuple[int, int, int], Fraction]] = []
    for i in range(n0):
        for j in range(n1):
            for k in range(n2):
                for l in range(n3):
                    val = t4.get(i, j, k, l)
                    if val != 0:
                        sparse.append(((i, j * n2 + k, l), val))
    return tg.ExactTensor.from_sparse((n0, mid, n3), sparse, name=name or f"{t4.name}_4to3")


def per4_glynn_cp8_cert() -> Dict[str, Any]:
    """Glynn's exact 8-term Z[1/8] CP decomposition of order-4 per_4 (slashing nnz=24 by 3x)."""
    terms: List[Dict[str, Any]] = []
    for s1, s2, s3 in itertools.product((1, -1), repeat=3):
        vec = [1, s1, s2, s3]
        sc = Fraction(s1 * s2 * s3, 8)
        terms.append({"scale": alg.fmt_rational(sc), "factors": [vec, vec, vec, vec]})
    return {"terms": terms}


def per4_universal_border_cp8_cert(mod_prime: Optional[int] = None) -> Dict[str, Any]:
    """Universal 8-term Z[eps] border-rank-8 certificate (error_degree=7) for per_4 (and det_4 mod 2).

    Exact denominator-free inclusion-exclusion identity over Z[eps] (valid over EVERY field K):
        sum_{S subseteq {1,2,3}} (-1)^{3 - |S|} (e_0 + sum_{k in S} eps^{2^{k-1}} e_k)^{(x)4}
        = eps^7 * per_4 + O(eps^8).
    """
    terms: List[Dict[str, Any]] = []
    for mask in range(8):
        bits = [(mask >> b) & 1 for b in range(3)]
        sign = 1 if ((3 - sum(bits)) % 2 == 0) else -1
        vec = [
            [1],
            [0, 1] if bits[0] else [0],
            [0, 0, 1] if bits[1] else [0],
            [0, 0, 0, 0, 1] if bits[2] else [0],
        ]
        terms.append({"scale_poly": [sign], "factors": [vec, vec, vec, vec]})
    cert: Dict[str, Any] = {"error_degree": 7, "terms": terms}
    if mod_prime is not None:
        cert["mod_prime"] = tg._check_prime(mod_prime, "per4_border.mod_prime")
    return cert


def verify_theorem_O_per4_vs_det4() -> Dict[str, Any]:
    """Certify Theorem O: order-4 reshaped Koszul K_1 (24x64, divisor 3) separates det_4 from per_4
    with exact bad-reduction locus B = {2} (24x24 minor det = +16 = 2^4), beating bipartite LB 6 -> 7,8.
    """
    per4 = th.make_per4()
    det4 = th.make_det4()
    p4_3 = reshape_order4_merge_middle(per4, name="per_4_4x16x4")
    d4_3 = reshape_order4_merge_middle(det4, name="det_4_4x16x4")

    p4_kos_cert = tg.build_koszul_minor_cert(p4_3, 0, 1, 1)
    p4_kos = tg.verify_koszul_minor_cert(p4_3, p4_kos_cert)

    d4_kos_cert = tg.build_koszul_minor_cert(d4_3, 0, 1, 1)
    d4_kos = tg.verify_koszul_minor_cert(d4_3, d4_kos_cert)
    Kd4 = tg.koszul_flattening(d4_3, 0, 1, 1)
    sub_d4 = [[Kd4[r][c] for c in d4_kos_cert["col_indices"]] for r in d4_kos_cert["row_indices"]]
    d4_minor_det = tg.exact_det(sub_d4)
    if abs(d4_minor_det) != Fraction(16):
        raise alg.AlgebraSecurityError(f"Expected det_4 24x24 Koszul minor |det|=16, got {d4_minor_det}")

    d4_rank_f2 = tg.exact_rank_mod_p(Kd4, 2)
    d4_rank_f3 = tg.exact_rank_mod_p(Kd4, 3)

    p4_cp8 = tg.verify_cp_cert(per4, per4_glynn_cp8_cert())
    p4_bcp8_q = td.verify_border_cp_cert(per4, per4_universal_border_cp8_cert())
    p4_bcp8_f2 = td.verify_border_cp_cert(per4, per4_universal_border_cp8_cert(mod_prime=2))
    d4_bcp8_f2 = td.verify_border_cp_cert(det4, per4_universal_border_cp8_cert(mod_prime=2))

    return {
        "verified": True,
        "per_4_reshaped_koszul_20x20": p4_kos,
        "det_4_reshaped_koszul_24x24": d4_kos,
        "det_4_24x24_minor_det": str(d4_minor_det),
        "det_4_bad_reduction_primes": [2],
        "det_4_K1_rank_F2": d4_rank_f2,
        "det_4_K1_rank_F3": d4_rank_f3,
        "per_4_glynn_cp8_Q": p4_cp8,
        "per_4_border_cp8_Q": p4_bcp8_q,
        "per_4_border_cp8_F2": p4_bcp8_f2,
        "det_4_border_cp8_F2": d4_bcp8_f2,
    }


# ---- Theorem P: Zero-Trust L2/L3 Certified Tensor Knowledge Store ----

VALID_TENSOR_FACT_KINDS = frozenset({
    "CP_RANK_UB",
    "BORDER_RANK_UB",
    "KOSZUL_BORDER_RANK_LB",
    "BIPARTITE_BORDER_RANK_LB",
    "BORDER_APOLARITY_LB",
    "PRIME_EDGE_DELETION",
    "CUMULANT_CANCELLATION",
    "BLOOM_DISAMBIGUATION",
    "PARTITION_PIGEONHOLE_LB",
    "TWO_SITE_SHARPNESS",
    "PAIRWISE_REFLECTION_OBSTRUCTION",
    "TRILATERATION_UB",
    "RESTRICTION",
    "NON_DEGENERATION",
    "HN_IQS_LOSS",
    "TRIANGLE_MATMUL_LOSS",
})

OPTIONAL_TENSOR_FACT_KINDS = frozenset({
    "CUMULANT_CANCELLATION",
    "BLOOM_DISAMBIGUATION",
    "PARTITION_PIGEONHOLE_LB",
    "PAIRWISE_REFLECTION_OBSTRUCTION",
    "TRILATERATION_UB",
})


@dataclasses.dataclass(frozen=True)
class TensorFact:
    """Content-addressed, zero-trust verified L2/L3 multilinear tensor knowledge fact."""
    fact_id: str
    kind: str
    tensor_sha256: Optional[str]
    dst_tensor_sha256: Optional[str]
    verified_summary: Mapping[str, Any]
    provenance: Mapping[str, Any]
    parent_fact_ids: Tuple[str, ...]
    fact_sha256: str


MAX_JSON_DEPTH = 32


def _sanitize_json_value(val: Any, ctx: str, depth: int = 0) -> Any:
    """Recursively copy and validate strict zero-float JSON-native values (no floats, no NaN/Inf, str keys)."""
    if depth > MAX_JSON_DEPTH:
        raise alg.AlgebraSecurityError(f"{ctx}: nesting depth exceeds cap {MAX_JSON_DEPTH}")
    if val is None or type(val) in (bool, int, str):
        return val
    if isinstance(val, float):
        raise alg.AlgebraSecurityError(f"{ctx}: floats are forbidden in exact tensor knowledge payloads")
    if isinstance(val, (list, tuple)):
        return [_sanitize_json_value(x, ctx, depth + 1) for x in val]
    if isinstance(val, Mapping):
        out: Dict[str, Any] = {}
        for k, v in val.items():
            if type(k) is not str:
                raise alg.AlgebraSecurityError(f"{ctx}: mapping keys must be exact str, got {type(k).__name__}")
            out[k] = _sanitize_json_value(v, f"{ctx}.{k}", depth + 1)
        return out
    raise alg.AlgebraSecurityError(f"{ctx}: non-JSON value of type {type(val).__name__}")


def _json_snapshot(raw: Mapping[str, Any], ctx: str) -> Dict[str, Any]:
    if not isinstance(raw, Mapping):
        raise alg.AlgebraSecurityError(f"{ctx} must be a mapping")
    cleaned = _sanitize_json_value(raw, ctx, 0)
    try:
        return json.loads(json.dumps(cleaned, allow_nan=False))
    except (TypeError, ValueError, OverflowError, RecursionError) as exc:
        raise alg.AlgebraSecurityError(f"{ctx}: JSON serialization failed: {exc}") from exc


def _freeze_value(val: Any) -> Any:
    if isinstance(val, Mapping):
        return types.MappingProxyType({k: _freeze_value(v) for k, v in val.items()})
    if isinstance(val, list):
        return tuple(_freeze_value(x) for x in val)
    return val


def _unfreeze_value(val: Any) -> Any:
    if isinstance(val, Mapping):
        return {k: _unfreeze_value(v) for k, v in val.items()}
    if isinstance(val, tuple):
        return [_unfreeze_value(x) for x in val]
    return val


def _canonical_fact_hash(
    kind: str,
    tensor_sha256: Optional[str],
    dst_tensor_sha256: Optional[str],
    verified_summary: Mapping[str, Any],
    provenance: Mapping[str, Any],
    parent_fact_ids: Sequence[str],
) -> str:
    payload = {
        "kind": kind,
        "tensor_sha256": tensor_sha256,
        "dst_tensor_sha256": dst_tensor_sha256,
        "verified_summary": _unfreeze_value(verified_summary),
        "provenance": _unfreeze_value(provenance),
        "parent_fact_ids": list(parent_fact_ids),
    }
    raw = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=True, allow_nan=False).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def _apply_linear_map_to_vec_q(mat: Sequence[Sequence[Fraction]], vec: Sequence[Fraction]) -> List[Fraction]:
    return [sum((row[c] * vec[c] for c in range(len(vec))), Fraction(0)) for row in mat]


def _apply_linear_map_to_poly_vec_q(
    mat: Sequence[Sequence[Fraction]],
    poly_vec: Sequence[Sequence[Fraction]],
    deg_cap: int,
) -> List[List[Fraction]]:
    rows = len(mat)
    cols = len(poly_vec)
    out: List[List[Fraction]] = []
    for r in range(rows):
        acc = [Fraction(0)] * (deg_cap + 1)
        for c in range(cols):
            coeff = mat[r][c]
            if coeff == 0:
                continue
            pv = poly_vec[c]
            for deg in range(min(len(pv), deg_cap + 1)):
                if pv[deg] != 0:
                    acc[deg] += coeff * pv[deg]
        # Trim trailing zeros while keeping at least length 1
        while len(acc) > 1 and acc[-1] == 0:
            acc.pop()
        out.append(acc)
    return out


class TensorKnowledgeStore:
    """Zero-trust L2/L3 certified knowledge store for multilinear tensor algebra & arithmetic geometry.

    Every fact admitted into the store MUST pass an independent zero-solver verifier from scratch.
    Every algebraic inference rule (COMPOSE_RESTRICTION, TRANSFER_CP_UPPER, TRANSFER_BORDER_CP_UPPER,
    DEDUCE_NON_DEGENERATION) constructs a concrete witness certificate for the derived conclusion and
    re-verifies it from scratch before admission.
    """

    def __init__(self) -> None:
        self._tensors: Dict[str, tg.ExactTensor] = {}
        self._order_n_tensors: Dict[str, tu.SparseOrderNTensor] = {}
        self._facts: Dict[str, TensorFact] = {}
        self._certs: Dict[str, Dict[str, Any]] = {}
        self._fact_order: List[str] = []

    def register_tensor(self, t: tg.ExactTensor) -> str:
        if not isinstance(t, tg.ExactTensor):
            raise alg.AlgebraSecurityError("register_tensor requires an ExactTensor")
        h = t.canonical_sha256()
        self._tensors[h] = t
        return h

    def register_order_n_tensor(self, t: tu.SparseOrderNTensor) -> str:
        if not isinstance(t, tu.SparseOrderNTensor):
            raise alg.AlgebraSecurityError("register_order_n_tensor requires a SparseOrderNTensor")
        h = t.canonical_sha256()
        self._order_n_tensors[h] = t
        return h

    def get_tensor(self, tensor_sha256: str) -> tg.ExactTensor:
        if not isinstance(tensor_sha256, str) or tensor_sha256 not in self._tensors:
            raise alg.AlgebraSecurityError(f"Unknown tensor_sha256: {tensor_sha256!r}")
        return self._tensors[tensor_sha256]

    def get_order_n_tensor(self, tensor_sha256: str) -> tu.SparseOrderNTensor:
        if isinstance(tensor_sha256, str) and tensor_sha256 in self._order_n_tensors:
            return self._order_n_tensors[tensor_sha256]
        if isinstance(tensor_sha256, str) and tensor_sha256 in self._tensors:
            t3 = self._tensors[tensor_sha256]
            # Convert dense ExactTensor to SparseOrderNTensor transparently
            strides: List[int] = []
            st = 1
            for d in reversed(t3.shape):
                strides.append(st)
                st *= d
            strides.reverse()
            sparse_entries: List[Tuple[Tuple[int, ...], Fraction]] = []
            for flat_idx, val in enumerate(t3.entries):
                if val != 0:
                    rem = flat_idx
                    coord = []
                    for s in strides:
                        coord.append(rem // s)
                        rem %= s
                    sparse_entries.append((tuple(coord), val))
            return tu.SparseOrderNTensor.from_sparse(t3.shape, sparse_entries, name=t3.name)
        raise alg.AlgebraSecurityError(f"Unknown order-n tensor_sha256: {tensor_sha256!r}")

    def list_facts(self) -> Tuple[TensorFact, ...]:
        return tuple(self._facts[fid] for fid in self._fact_order)

    def get_cert_snapshot(self, fact_id: str) -> Mapping[str, Any]:
        self.get_fact(fact_id)
        return _freeze_value(_json_snapshot(self._certs[fact_id], f"cert({fact_id})"))

    def get_fact(self, fact_id: str) -> TensorFact:
        if not isinstance(fact_id, str) or fact_id not in self._facts:
            raise alg.AlgebraSecurityError(f"Unknown fact_id: {fact_id!r}")
        return self._facts[fact_id]

    def admit_fact(
        self,
        fact_id: str,
        kind: str,
        tensor_sha256: Optional[str],
        cert: Mapping[str, Any],
        *,
        dst_tensor_sha256: Optional[str] = None,
        provenance: Optional[Mapping[str, Any]] = None,
        parent_fact_ids: Sequence[str] = (),
    ) -> TensorFact:
        if not isinstance(fact_id, str) or not fact_id or fact_id in self._facts:
            raise alg.AlgebraSecurityError(f"Invalid or duplicate fact_id: {fact_id!r}")
        if kind not in VALID_TENSOR_FACT_KINDS:
            raise alg.AlgebraSecurityError(f"Unknown tensor fact kind: {kind!r}")
        if not isinstance(cert, Mapping):
            raise alg.AlgebraSecurityError("Certificate payload must be a mapping")
        if provenance is not None and not isinstance(provenance, Mapping):
            raise alg.AlgebraSecurityError("Provenance must be a mapping")
        if not isinstance(parent_fact_ids, (list, tuple)):
            raise alg.AlgebraSecurityError("parent_fact_ids must be a list or tuple")
        for pid in parent_fact_ids:
            if not isinstance(pid, str) or pid not in self._facts:
                raise alg.AlgebraSecurityError(f"Unknown parent fact_id: {pid!r}")

        if kind not in OPTIONAL_TENSOR_FACT_KINDS and tensor_sha256 is None:
            raise alg.AlgebraSecurityError(f"{kind} requires tensor_sha256")
        if tensor_sha256 is not None and not isinstance(tensor_sha256, str):
            raise alg.AlgebraSecurityError("tensor_sha256 must be str or None")
        if tensor_sha256 is not None and tensor_sha256 not in self._tensors and tensor_sha256 not in self._order_n_tensors:
            raise alg.AlgebraSecurityError(f"Unknown tensor_sha256: {tensor_sha256!r}")

        cert_copy = _json_snapshot(cert, f"admit_fact({fact_id}).cert")

        if kind == "CP_RANK_UB":
            if dst_tensor_sha256 is not None:
                raise alg.AlgebraSecurityError("CP_RANK_UB does not accept dst_tensor_sha256")
            t_src = self.get_tensor(tensor_sha256)  # type: ignore[arg-type]
            summary = tg.verify_cp_cert(t_src, cert_copy)
        elif kind == "BORDER_RANK_UB":
            if dst_tensor_sha256 is not None:
                raise alg.AlgebraSecurityError("BORDER_RANK_UB does not accept dst_tensor_sha256")
            t_src = self.get_tensor(tensor_sha256)  # type: ignore[arg-type]
            summary = td.verify_border_cp_cert(t_src, cert_copy)
        elif kind == "KOSZUL_BORDER_RANK_LB":
            if dst_tensor_sha256 is not None:
                raise alg.AlgebraSecurityError("KOSZUL_BORDER_RANK_LB does not accept dst_tensor_sha256")
            t_src = self.get_tensor(tensor_sha256)  # type: ignore[arg-type]
            summary = tg.verify_koszul_minor_cert(t_src, cert_copy)
        elif kind == "BIPARTITE_BORDER_RANK_LB":
            if dst_tensor_sha256 is not None:
                raise alg.AlgebraSecurityError("BIPARTITE_BORDER_RANK_LB does not accept dst_tensor_sha256")
            t_src = self.get_tensor(tensor_sha256)  # type: ignore[arg-type]
            summary = th.verify_bipartite_minor_cert(t_src, cert_copy)
        elif kind == "BORDER_APOLARITY_LB":
            if dst_tensor_sha256 is not None:
                raise alg.AlgebraSecurityError("BORDER_APOLARITY_LB does not accept dst_tensor_sha256")
            t_n = self.get_order_n_tensor(tensor_sha256)  # type: ignore[arg-type]
            mod = cert_copy.get("mod", None)
            summary = tu.verify_111_border_apolarity_cert(t_n, mod=mod)
            if "claimed_border_rank_lb" in cert_copy:
                claimed = cert_copy["claimed_border_rank_lb"]
                if type(claimed) is not int or claimed < 1 or summary["certified_border_rank_lb"] < claimed:
                    raise alg.AlgebraSecurityError(
                        f"BORDER_APOLARITY_LB invalid or unmet claimed_border_rank_lb={claimed!r} "
                        f"(certified={summary['certified_border_rank_lb']})"
                    )
        elif kind == "PRIME_EDGE_DELETION":
            if dst_tensor_sha256 is not None:
                raise alg.AlgebraSecurityError("PRIME_EDGE_DELETION does not accept dst_tensor_sha256")
            n_val = cert_copy.get("n")
            compact = cert_copy.get("compact", True)
            expected_t = tu.make_universal_v(n_val) if compact else tu.make_universal_u(n_val)
            if expected_t.canonical_sha256() != tensor_sha256:
                raise alg.AlgebraSecurityError("PRIME_EDGE_DELETION tensor_sha256 does not match universal tensor")
            summary = tu.verify_prime_selective_edge_deletion(n_val, compact=compact)
        elif kind == "CUMULANT_CANCELLATION":
            if dst_tensor_sha256 is not None:
                raise alg.AlgebraSecurityError("CUMULANT_CANCELLATION does not accept dst_tensor_sha256")
            raw_ew = cert_copy.get("edge_weights")
            if not isinstance(raw_ew, list) or not raw_ew:
                raise alg.AlgebraSecurityError("CUMULANT_CANCELLATION requires non-empty edge_weights list")
            ew = [alg.parse_rational(x, "CUMULANT.edge_weights") for x in raw_ew]
            w_val = alg.parse_rational(cert_copy.get("width"), "CUMULANT.width")
            summary = tu.verify_un_cumulant_cancellation_cert(ew, w_val)
        elif kind == "BLOOM_DISAMBIGUATION":
            if dst_tensor_sha256 is not None:
                raise alg.AlgebraSecurityError("BLOOM_DISAMBIGUATION does not accept dst_tensor_sha256")
            summary = tu.verify_bloom_homometric_disambiguation_cert()
        elif kind == "PARTITION_PIGEONHOLE_LB":
            if dst_tensor_sha256 is not None:
                raise alg.AlgebraSecurityError("PARTITION_PIGEONHOLE_LB does not accept dst_tensor_sha256")
            raw_c = cert_copy.get("max_abs_coeff")
            if isinstance(raw_c, str):
                if len(raw_c) > 1300:
                    raise alg.AlgebraSecurityError("PARTITION_PIGEONHOLE_LB max_abs_coeff string exceeds length cap")
                try:
                    c_int = int(raw_c, 0)
                except ValueError as exc:
                    raise alg.AlgebraSecurityError(f"Invalid max_abs_coeff string: {exc}") from exc
            else:
                c_int = raw_c
            summary = ttr.verify_partition_pigeonhole_cert(
                cert_copy.get("n"), cert_copy.get("nnz_cap"), c_int
            )
        elif kind == "TWO_SITE_SHARPNESS":
            if dst_tensor_sha256 is not None:
                raise alg.AlgebraSecurityError("TWO_SITE_SHARPNESS does not accept dst_tensor_sha256")
            n_val = cert_copy.get("n")
            q_val = cert_copy.get("q")
            sharp_t, _, _ = ttr.make_two_site_sharpness_tensor(n_val, q_val)
            if sharp_t.canonical_sha256() != tensor_sha256:
                raise alg.AlgebraSecurityError("TWO_SITE_SHARPNESS tensor_sha256 mismatch")
            summary = ttr.verify_two_site_sharpness_cert(n_val, q_val)
        elif kind == "PAIRWISE_REFLECTION_OBSTRUCTION":
            if dst_tensor_sha256 is not None:
                raise alg.AlgebraSecurityError("PAIRWISE_REFLECTION_OBSTRUCTION does not accept dst_tensor_sha256")
            summary = ttr.verify_pairwise_reflection_obstruction(cert_copy.get("n"), cert_copy.get("edges"))
        elif kind == "TRILATERATION_UB":
            if dst_tensor_sha256 is not None:
                raise alg.AlgebraSecurityError("TRILATERATION_UB does not accept dst_tensor_sha256")
            raw_pts = cert_copy.get("points")
            if not isinstance(raw_pts, list):
                raise alg.AlgebraSecurityError("TRILATERATION_UB requires points list")
            pts = [
                [alg.parse_rational(c, "TRILATERATION.coord") for c in pt]
                if isinstance(pt, list)
                else pt
                for pt in raw_pts
            ]
            summary = ttr.verify_generic_trilateration_cert(pts)
        elif kind == "RESTRICTION":
            if dst_tensor_sha256 is None:
                raise alg.AlgebraSecurityError("RESTRICTION requires dst_tensor_sha256")
            t_src = self.get_tensor(tensor_sha256)  # type: ignore[arg-type]
            t_dst = self.get_tensor(dst_tensor_sha256)
            summary = tg.verify_restriction_cert(t_src, t_dst, cert_copy)
        elif kind == "NON_DEGENERATION":
            if dst_tensor_sha256 is None:
                raise alg.AlgebraSecurityError("NON_DEGENERATION requires dst_tensor_sha256")
            t_src = self.get_tensor(tensor_sha256)  # type: ignore[arg-type]
            if "dst_border_apolarity_cert" in cert_copy:
                t_dst_n = self.get_order_n_tensor(dst_tensor_sha256)
                if len(t_src.shape) != len(t_dst_n.shape):
                    raise alg.AlgebraSecurityError(
                        f"NON_DEGENERATION requires identical tensor order: "
                        f"src order {len(t_src.shape)} != dst order {len(t_dst_n.shape)}"
                    )
                ap_cert = cert_copy["dst_border_apolarity_cert"]
                if not isinstance(ap_cert, Mapping):
                    raise alg.AlgebraSecurityError("dst_border_apolarity_cert must be a mapping")
                mod_ap = ap_cert.get("mod", None)
                if "src_border_cp_cert" in cert_copy:
                    src_cert = cert_copy["src_border_cp_cert"]
                    if not isinstance(src_cert, Mapping) or src_cert.get("mod_prime") != mod_ap:
                        raise alg.AlgebraSecurityError(
                            "NON_DEGENERATION(apolarity): src_border_cp_cert mod_prime must match apolarity mod"
                        )
                    src_res = td.verify_border_cp_cert(t_src, src_cert)
                    src_ub = src_res["border_rank_upper_bound"]
                elif "src_cp_cert" in cert_copy:
                    src_cert = cert_copy["src_cp_cert"]
                    if not isinstance(src_cert, Mapping) or src_cert.get("mod_prime") != mod_ap:
                        raise alg.AlgebraSecurityError(
                            "NON_DEGENERATION(apolarity): src_cp_cert mod_prime must match apolarity mod"
                        )
                    src_res = tg.verify_cp_cert(t_src, src_cert)
                    src_ub = src_res["rank_upper_bound"]
                else:
                    raise alg.AlgebraSecurityError(
                        "NON_DEGENERATION(apolarity) requires src_border_cp_cert or src_cp_cert"
                    )
                dst_res = tu.verify_111_border_apolarity_cert(t_dst_n, mod=mod_ap)
                dst_lb = dst_res["certified_border_rank_lb"]
                if not (dst_lb > src_ub):
                    raise alg.AlgebraSecurityError(
                        f"NON_DEGENERATION(apolarity) failed: dst_lb={dst_lb} not > src_ub={src_ub}"
                    )
                summary = {
                    "verified": True,
                    "method": "BORDER_APOLARITY_OBSTRUCTION",
                    "field": dst_res["field"],
                    "src_border_rank_ub": src_ub,
                    "dst_border_rank_lb": dst_lb,
                    "non_degeneration_proved": True,
                }
            elif "src_border_cp_cert" in cert_copy:
                t_dst = self.get_tensor(dst_tensor_sha256)
                summary = td.verify_border_non_restriction_cert(t_src, t_dst, cert_copy)
            else:
                t_dst = self.get_tensor(dst_tensor_sha256)
                summary = tg.verify_non_restriction_cert(t_src, t_dst, cert_copy)
        elif kind == "HN_IQS_LOSS":
            if dst_tensor_sha256 is not None:
                raise alg.AlgebraSecurityError("HN_IQS_LOSS does not accept dst_tensor_sha256")
            t_src = self.get_tensor(tensor_sha256)  # type: ignore[arg-type]
            summary = td.verify_hn_iqs_block_cert(t_src, cert_copy)
        elif kind == "TRIANGLE_MATMUL_LOSS":
            if dst_tensor_sha256 is not None:
                raise alg.AlgebraSecurityError("TRIANGLE_MATMUL_LOSS does not accept dst_tensor_sha256")
            t_src = self.get_tensor(tensor_sha256)  # type: ignore[arg-type]
            summary = tt.verify_triangle_edge_matmul_cert(t_src, cert_copy)
        else:
            raise alg.AlgebraSecurityError(f"Unhandled kind: {kind!r}")

        prov_copy = _json_snapshot(provenance, f"admit_fact({fact_id}).provenance") if provenance is not None else {}
        summary_clean = _json_snapshot(summary, f"admit_fact({fact_id}).summary")
        parents_tup = tuple(parent_fact_ids)
        fhash = _canonical_fact_hash(kind, tensor_sha256, dst_tensor_sha256, summary_clean, prov_copy, parents_tup)
        fact = TensorFact(
            fact_id=fact_id,
            kind=kind,
            tensor_sha256=tensor_sha256,
            dst_tensor_sha256=dst_tensor_sha256,
            verified_summary=_freeze_value(summary_clean),
            provenance=_freeze_value(prov_copy),
            parent_fact_ids=parents_tup,
            fact_sha256=fhash,
        )
        self._facts[fact_id] = fact
        self._certs[fact_id] = cert_copy
        self._fact_order.append(fact_id)
        return fact

    def compose_restrictions(self, new_fact_id: str, fact_ab_id: str, fact_bc_id: str) -> TensorFact:
        """Algebraic COMPOSE: (T_a >= T_b) & (T_b >= T_c) |- (T_a >= T_c) with explicit composed maps."""
        f_ab = self.get_fact(fact_ab_id)
        f_bc = self.get_fact(fact_bc_id)
        if f_ab.kind != "RESTRICTION" or f_bc.kind != "RESTRICTION":
            raise alg.AlgebraSecurityError("compose_restrictions requires two RESTRICTION facts")
        if f_ab.dst_tensor_sha256 != f_bc.tensor_sha256:
            raise alg.AlgebraSecurityError("compose_restrictions middle tensor SHA-256 mismatch")
        assert f_ab.dst_tensor_sha256 is not None and f_bc.dst_tensor_sha256 is not None
        t_a = self.get_tensor(f_ab.tensor_sha256)
        t_b = self.get_tensor(f_ab.dst_tensor_sha256)
        t_c = self.get_tensor(f_bc.dst_tensor_sha256)
        cert_ac = td.compose_restriction_certs(t_a, t_b, t_c, self._certs[fact_ab_id], self._certs[fact_bc_id])
        return self.admit_fact(
            new_fact_id,
            "RESTRICTION",
            f_ab.tensor_sha256,
            cert_ac,
            dst_tensor_sha256=f_bc.dst_tensor_sha256,
            provenance={"rule": "COMPOSE_RESTRICTION"},
            parent_fact_ids=(fact_ab_id, fact_bc_id),
        )

    def transfer_cp_upper_bound(self, new_fact_id: str, restr_fact_id: str, cp_src_fact_id: str) -> TensorFact:
        """Algebraic TRANSFER: (T_src >= T_dst) & (R_Q(T_src) <= r) |- (R_Q(T_dst) <= r) constructively!"""
        f_r = self.get_fact(restr_fact_id)
        f_cp = self.get_fact(cp_src_fact_id)
        if f_r.kind != "RESTRICTION" or f_cp.kind != "CP_RANK_UB":
            raise alg.AlgebraSecurityError("transfer_cp_upper_bound requires RESTRICTION and CP_RANK_UB facts")
        if f_r.tensor_sha256 != f_cp.tensor_sha256 or f_r.dst_tensor_sha256 is None:
            raise alg.AlgebraSecurityError("transfer_cp_upper_bound source tensor SHA-256 mismatch")
        cp_cert = self._certs[cp_src_fact_id]
        if cp_cert.get("mod_prime") is not None:
            raise alg.AlgebraSecurityError("transfer_cp_upper_bound over Q requires non-modular CP_RANK_UB")

        maps = [
            [[alg.parse_rational(x, "transfer_cp.map") for x in row] for row in mat]
            for mat in self._certs[restr_fact_id]["maps"]
        ]
        new_terms: List[Dict[str, Any]] = []
        for term in cp_cert["terms"]:
            new_factors = []
            for m, fvec in enumerate(term["factors"]):
                qvec = [alg.parse_rational(x, "transfer_cp.vec") for x in fvec]
                mapped = _apply_linear_map_to_vec_q(maps[m], qvec)
                new_factors.append([alg.fmt_rational(x) for x in mapped])
            new_terms.append({"scale": term.get("scale", 1), "factors": new_factors})

        return self.admit_fact(
            new_fact_id,
            "CP_RANK_UB",
            f_r.dst_tensor_sha256,
            {"terms": new_terms},
            provenance={"rule": "TRANSFER_CP_UPPER"},
            parent_fact_ids=(restr_fact_id, cp_src_fact_id),
        )

    def transfer_border_cp_upper_bound(self, new_fact_id: str, restr_fact_id: str, bcp_src_fact_id: str) -> TensorFact:
        """Algebraic TRANSFER: (T_src >= T_dst) & (underline_R_Q(T_src) <= r) |- (underline_R_Q(T_dst) <= r)!"""
        f_r = self.get_fact(restr_fact_id)
        f_bcp = self.get_fact(bcp_src_fact_id)
        if f_r.kind != "RESTRICTION" or f_bcp.kind != "BORDER_RANK_UB":
            raise alg.AlgebraSecurityError("transfer_border_cp_upper_bound requires RESTRICTION and BORDER_RANK_UB")
        if f_r.tensor_sha256 != f_bcp.tensor_sha256 or f_r.dst_tensor_sha256 is None:
            raise alg.AlgebraSecurityError("transfer_border_cp_upper_bound source tensor SHA-256 mismatch")
        bcp_cert = self._certs[bcp_src_fact_id]
        if bcp_cert.get("mod_prime") is not None:
            raise alg.AlgebraSecurityError("transfer_border_cp_upper_bound over Q requires non-modular BORDER_RANK_UB")

        err_deg = bcp_cert["error_degree"]
        maps = [
            [[alg.parse_rational(x, "transfer_bcp.map") for x in row] for row in mat]
            for mat in self._certs[restr_fact_id]["maps"]
        ]
        new_terms: List[Dict[str, Any]] = []
        for term in bcp_cert["terms"]:
            new_factors = []
            for m, fvec in enumerate(term["factors"]):
                qpoly_vec = [
                    [alg.parse_rational(c, "transfer_bcp.poly") for c in poly]
                    for poly in fvec
                ]
                mapped_p = _apply_linear_map_to_poly_vec_q(maps[m], qpoly_vec, err_deg)
                new_factors.append([[alg.fmt_rational(c) for c in poly] for poly in mapped_p])
            new_terms.append({"scale_poly": term.get("scale_poly", [1]), "factors": new_factors})

        return self.admit_fact(
            new_fact_id,
            "BORDER_RANK_UB",
            f_r.dst_tensor_sha256,
            {"error_degree": err_deg, "terms": new_terms},
            provenance={"rule": "TRANSFER_BORDER_CP_UPPER"},
            parent_fact_ids=(restr_fact_id, bcp_src_fact_id),
        )

    def deduce_non_degeneration(self, new_fact_id: str, src_ub_fact_id: str, dst_lb_fact_id: str) -> TensorFact:
        """Algebraic DEDUCE: (underline_R(T_src) <= r) & (underline_R(T_dst) >= s) & (s > r) |- T_src !|> T_dst.

        Supports BOTH KOSZUL_BORDER_RANK_LB and BORDER_APOLARITY_LB as destination lower bounds.
        """
        f_ub = self.get_fact(src_ub_fact_id)
        f_lb = self.get_fact(dst_lb_fact_id)
        if f_ub.kind not in ("CP_RANK_UB", "BORDER_RANK_UB") or f_lb.kind not in (
            "KOSZUL_BORDER_RANK_LB",
            "BORDER_APOLARITY_LB",
        ):
            raise alg.AlgebraSecurityError(
                "deduce_non_degeneration requires CP_RANK_UB/BORDER_RANK_UB and KOSZUL_BORDER_RANK_LB/BORDER_APOLARITY_LB"
            )
        src_key = "src_border_cp_cert" if f_ub.kind == "BORDER_RANK_UB" else "src_cp_cert"
        dst_key = "dst_border_apolarity_cert" if f_lb.kind == "BORDER_APOLARITY_LB" else "dst_koszul_cert"
        cert = {
            src_key: self._certs[src_ub_fact_id],
            dst_key: self._certs[dst_lb_fact_id],
        }
        return self.admit_fact(
            new_fact_id,
            "NON_DEGENERATION",
            f_ub.tensor_sha256,
            cert,
            dst_tensor_sha256=f_lb.tensor_sha256,
            provenance={"rule": "DEDUCE_NON_DEGENERATION"},
            parent_fact_ids=(src_ub_fact_id, dst_lb_fact_id),
        )

    def export_snapshot(self) -> Dict[str, Any]:
        """Export a canonical zero-float snapshot of all registered tensors and verified facts."""
        exact_tensors = []
        for h in sorted(self._tensors.keys()):
            t = self._tensors[h]
            strides: List[int] = []
            st = 1
            for d in reversed(t.shape):
                strides.append(st)
                st *= d
            strides.reverse()
            sparse_entries = []
            for idx, val in enumerate(t.entries):
                if val != 0:
                    rem = idx
                    coord = []
                    for s in strides:
                        coord.append(rem // s)
                        rem %= s
                    sparse_entries.append([coord, alg.fmt_rational(val)])
            exact_tensors.append(
                {
                    "kind": "exact_tensor",
                    "sha256": h,
                    "name": t.name,
                    "shape": list(t.shape),
                    "entries": sparse_entries,
                }
            )
        order_n_tensors = []
        for h in sorted(self._order_n_tensors.keys()):
            d = self._order_n_tensors[h].to_canonical_dict()
            d["sha256"] = h
            order_n_tensors.append(d)

        facts_out = []
        for fid in self._fact_order:
            f = self._facts[fid]
            facts_out.append(
                {
                    "fact_id": f.fact_id,
                    "kind": f.kind,
                    "tensor_sha256": f.tensor_sha256,
                    "dst_tensor_sha256": f.dst_tensor_sha256,
                    "cert": _json_snapshot(self._certs[fid], f"export({fid}).cert"),
                    "provenance": _unfreeze_value(f.provenance),
                    "parent_fact_ids": list(f.parent_fact_ids),
                    "fact_sha256": f.fact_sha256,
                }
            )
        body = {
            "schema": "nagi-tkf-tensor-store/v1",
            "exact_tensors": exact_tensors,
            "order_n_tensors": order_n_tensors,
            "facts": facts_out,
        }
        raw = json.dumps(body, sort_keys=True, separators=(",", ":"), ensure_ascii=True, allow_nan=False).encode("utf-8")
        body["store_sha256"] = hashlib.sha256(raw).hexdigest()
        return body

    @classmethod
    def verify_snapshot(cls, snapshot: Mapping[str, Any]) -> "TensorKnowledgeStore":
        """Zero-trust replay: reconstruct and re-verify EVERY tensor and fact from scratch."""
        snap = _json_snapshot(snapshot, "verify_snapshot")
        expected_top_keys = {"schema", "exact_tensors", "order_n_tensors", "facts", "store_sha256"}
        if set(snap.keys()) != expected_top_keys:
            raise alg.AlgebraSecurityError(
                f"TensorKnowledgeStore snapshot top-level key mismatch: {sorted(snap.keys())}"
            )
        if snap.get("schema") != "nagi-tkf-tensor-store/v1":
            raise alg.AlgebraSecurityError(f"Unsupported store snapshot schema: {snap.get('schema')!r}")
        claimed_sha = snap.get("store_sha256")
        if type(claimed_sha) is not str or len(claimed_sha) != 64:
            raise alg.AlgebraSecurityError("Missing or invalid store_sha256")

        body_no_sha = {k: v for k, v in snap.items() if k != "store_sha256"}
        raw = json.dumps(body_no_sha, sort_keys=True, separators=(",", ":"), ensure_ascii=True, allow_nan=False).encode("utf-8")
        actual_sha = hashlib.sha256(raw).hexdigest()
        if actual_sha != claimed_sha:
            raise alg.AlgebraSecurityError("TensorKnowledgeStore snapshot store_sha256 mismatch (tampered)")

        store = cls()
        raw_exact = snap["exact_tensors"]
        raw_on = snap["order_n_tensors"]
        raw_facts = snap["facts"]
        if not isinstance(raw_exact, list) or not isinstance(raw_on, list) or not isinstance(raw_facts, list):
            raise alg.AlgebraSecurityError("Snapshot tensor/fact tables must be lists")

        seen_tensor_hashes = set()
        expected_tensor_keys = {"kind", "sha256", "name", "shape", "entries"}
        for item in raw_exact:
            if not isinstance(item, dict) or set(item.keys()) != expected_tensor_keys or item.get("kind") != "exact_tensor":
                raise alg.AlgebraSecurityError("Invalid exact_tensor entry in snapshot")
            t = tg.ExactTensor.from_sparse(item["shape"], item["entries"], name=item["name"])
            h = store.register_tensor(t)
            if h != item["sha256"]:
                raise alg.AlgebraSecurityError(f"exact_tensor sha256 mismatch for {t.name}")
            if h in seen_tensor_hashes:
                raise alg.AlgebraSecurityError(f"Duplicate tensor sha256 in snapshot: {h}")
            seen_tensor_hashes.add(h)

        for item in raw_on:
            if not isinstance(item, dict) or set(item.keys()) != expected_tensor_keys or item.get("kind") != "sparse_order_n":
                raise alg.AlgebraSecurityError("Invalid order_n_tensor entry in snapshot")
            item_no_sha = {k: v for k, v in item.items() if k != "sha256"}
            t_n = tu.SparseOrderNTensor.from_canonical_dict(item_no_sha)
            h_n = store.register_order_n_tensor(t_n)
            if h_n != item["sha256"]:
                raise alg.AlgebraSecurityError(f"order_n_tensor sha256 mismatch for {t_n.name}")
            if h_n in seen_tensor_hashes:
                raise alg.AlgebraSecurityError(f"Duplicate or colliding tensor sha256 in snapshot: {h_n}")
            seen_tensor_hashes.add(h_n)

        expected_fact_keys = {
            "fact_id",
            "kind",
            "tensor_sha256",
            "dst_tensor_sha256",
            "cert",
            "provenance",
            "parent_fact_ids",
            "fact_sha256",
        }
        for f_rec in raw_facts:
            if not isinstance(f_rec, dict) or set(f_rec.keys()) != expected_fact_keys:
                raise alg.AlgebraSecurityError("Invalid fact record in snapshot")
            admitted = store.admit_fact(
                f_rec["fact_id"],
                f_rec["kind"],
                f_rec["tensor_sha256"],
                f_rec["cert"],
                dst_tensor_sha256=f_rec["dst_tensor_sha256"],
                provenance=f_rec["provenance"],
                parent_fact_ids=f_rec["parent_fact_ids"],
            )
            if admitted.fact_sha256 != f_rec["fact_sha256"]:
                raise alg.AlgebraSecurityError(f"Fact {admitted.fact_id} fact_sha256 mismatch on replay")
        return store


MAX_L4_ROUNDS = 8
MAX_L4_ADMISSIONS = 128


def run_l4_discovery_loop(
    store: TensorKnowledgeStore,
    *,
    max_rounds: int = 3,
) -> Dict[str, Any]:
    """Automated zero-trust L4 discovery-and-verification loop on a TensorKnowledgeStore.

    Scans admitted facts to propose and scratch-verify:
      1. Transitive restriction compositions (A >= B & B >= C |- A >= C),
      2. Constructive CP and border-CP upper-bound transfers (A >= B & ub(A) |- ub(B)),
      3. Same-order non-degeneration deductions (ub(A) < lb(B) |- A !|> B) using BOTH
         KOSZUL_BORDER_RANK_LB and BORDER_APOLARITY_LB,
      4. Honest UNRESOLVED_OBLIGATION records whenever lb(B) <= ub(A).
    """
    if not isinstance(store, TensorKnowledgeStore):
        raise alg.AlgebraSecurityError("run_l4_discovery_loop requires a TensorKnowledgeStore")
    if type(max_rounds) is not int or not (1 <= max_rounds <= MAX_L4_ROUNDS):
        raise alg.AlgebraSecurityError(f"max_rounds must be int in [1, {MAX_L4_ROUNDS}]")

    admitted_ids: List[str] = []
    open_obligations: List[dict] = []
    seen_obligations: Set[Tuple[str, str, str]] = set()
    rounds_run = 0
    converged = False

    def _next_id(prefix: str) -> str:
        idx = 1
        while True:
            cand = f"l4_{prefix}_{idx}"
            try:
                store.get_fact(cand)
                idx += 1
            except alg.AlgebraSecurityError:
                return cand

    for _round in range(1, max_rounds + 1):
        rounds_run = _round
        added_this_round = 0
        facts = store.list_facts()

        existing_restr: Set[Tuple[str, str]] = {
            (f.tensor_sha256, f.dst_tensor_sha256)
            for f in facts
            if f.kind == "RESTRICTION" and f.tensor_sha256 is not None and f.dst_tensor_sha256 is not None
        }
        existing_nd: Set[Tuple[str, str, str]] = {
            (f.tensor_sha256, f.dst_tensor_sha256, str(f.verified_summary.get("field", "Q")))
            for f in facts
            if f.kind == "NON_DEGENERATION" and f.tensor_sha256 is not None and f.dst_tensor_sha256 is not None
        }
        best_cp_q: Dict[str, int] = {}
        best_bcp_q: Dict[str, int] = {}
        for f in facts:
            if f.tensor_sha256 is None:
                continue
            cert_snap = store.get_cert_snapshot(f.fact_id)
            if f.kind == "CP_RANK_UB" and cert_snap.get("mod_prime") is None:
                r = int(f.verified_summary["rank_upper_bound"])
                if f.tensor_sha256 not in best_cp_q or r < best_cp_q[f.tensor_sha256]:
                    best_cp_q[f.tensor_sha256] = r
            elif f.kind == "BORDER_RANK_UB" and cert_snap.get("mod_prime") is None:
                r = int(f.verified_summary["border_rank_upper_bound"])
                if f.tensor_sha256 not in best_bcp_q or r < best_bcp_q[f.tensor_sha256]:
                    best_bcp_q[f.tensor_sha256] = r

        restr_facts = [f for f in facts if f.kind == "RESTRICTION"]
        cp_q_facts = [
            f for f in facts if f.kind == "CP_RANK_UB" and store.get_cert_snapshot(f.fact_id).get("mod_prime") is None
        ]
        bcp_q_facts = [
            f
            for f in facts
            if f.kind == "BORDER_RANK_UB" and store.get_cert_snapshot(f.fact_id).get("mod_prime") is None
        ]
        lb_facts = [
            f
            for f in facts
            if f.kind in ("KOSZUL_BORDER_RANK_LB", "BORDER_APOLARITY_LB")
            and f.tensor_sha256 is not None
        ]

        # Rule 1: Transitive restriction composition (non-trivial A != C)
        for f_ab in restr_facts:
            for f_bc in restr_facts:
                if len(admitted_ids) >= MAX_L4_ADMISSIONS:
                    break
                if (
                    f_ab.tensor_sha256 is not None
                    and f_ab.dst_tensor_sha256 == f_bc.tensor_sha256
                    and f_bc.dst_tensor_sha256 is not None
                    and f_ab.tensor_sha256 != f_bc.dst_tensor_sha256
                    and (f_ab.tensor_sha256, f_bc.dst_tensor_sha256) not in existing_restr
                ):
                    new_f = store.compose_restrictions(_next_id("compose"), f_ab.fact_id, f_bc.fact_id)
                    existing_restr.add((f_ab.tensor_sha256, f_bc.dst_tensor_sha256))
                    admitted_ids.append(new_f.fact_id)
                    added_this_round += 1

        # Rule 2: Constructive CP & Border-CP upper-bound transfer
        for f_r in restr_facts:
            if f_r.dst_tensor_sha256 is None:
                continue
            dst_h = f_r.dst_tensor_sha256
            for f_cp in cp_q_facts:
                if len(admitted_ids) >= MAX_L4_ADMISSIONS:
                    break
                if f_cp.tensor_sha256 == f_r.tensor_sha256:
                    ub = int(f_cp.verified_summary["rank_upper_bound"])
                    if dst_h not in best_cp_q or ub < best_cp_q[dst_h]:
                        new_f = store.transfer_cp_upper_bound(_next_id("transfer_cp"), f_r.fact_id, f_cp.fact_id)
                        best_cp_q[dst_h] = ub
                        admitted_ids.append(new_f.fact_id)
                        added_this_round += 1
            for f_bcp in bcp_q_facts:
                if len(admitted_ids) >= MAX_L4_ADMISSIONS:
                    break
                if f_bcp.tensor_sha256 == f_r.tensor_sha256:
                    ub = int(f_bcp.verified_summary["border_rank_upper_bound"])
                    if dst_h not in best_bcp_q or ub < best_bcp_q[dst_h]:
                        new_f = store.transfer_border_cp_upper_bound(
                            _next_id("transfer_bcp"), f_r.fact_id, f_bcp.fact_id
                        )
                        best_bcp_q[dst_h] = ub
                        admitted_ids.append(new_f.fact_id)
                        added_this_round += 1

        # Rule 3: Same-order non-degeneration deduction (Koszul + Border Apolarity, equal order ONLY!)
        ub_candidates = bcp_q_facts + cp_q_facts
        for f_ub in ub_candidates:
            if f_ub.tensor_sha256 is None:
                continue
            src_h = f_ub.tensor_sha256
            src_order = len(store.get_tensor(src_h).shape)
            ub = (
                int(f_ub.verified_summary["border_rank_upper_bound"])
                if f_ub.kind == "BORDER_RANK_UB"
                else int(f_ub.verified_summary["rank_upper_bound"])
            )
            for f_lb in lb_facts:
                if len(admitted_ids) >= MAX_L4_ADMISSIONS:
                    break
                dst_h = f_lb.tensor_sha256
                assert dst_h is not None
                if dst_h == src_h:
                    continue
                dst_order = len(store.get_order_n_tensor(dst_h).shape)
                if src_order != dst_order:
                    continue
                if f_lb.kind == "BORDER_APOLARITY_LB":
                    if store.get_cert_snapshot(f_lb.fact_id).get("mod") is not None:
                        continue
                    lb = int(f_lb.verified_summary["certified_border_rank_lb"])
                    field_key = str(f_lb.verified_summary.get("field", "Q"))
                else:
                    lb = int(f_lb.verified_summary["border_rank_lb"])
                    field_key = "Q"
                if (src_h, dst_h, field_key) in existing_nd:
                    continue
                if lb > ub:
                    new_f = store.deduce_non_degeneration(_next_id("nd"), f_ub.fact_id, f_lb.fact_id)
                    existing_nd.add((src_h, dst_h, field_key))
                    admitted_ids.append(new_f.fact_id)
                    added_this_round += 1
                else:
                    ob_key = (src_h, dst_h, f_lb.kind)
                    if ob_key not in seen_obligations:
                        seen_obligations.add(ob_key)
                        open_obligations.append(
                            {
                                "status": "UNRESOLVED_OBLIGATION",
                                "src_fact_id": f_ub.fact_id,
                                "dst_fact_id": f_lb.fact_id,
                                "src_ub": ub,
                                "dst_lb": lb,
                                "lb_kind": f_lb.kind,
                                "reason": f"lower bound {lb} does not strictly exceed upper bound {ub}",
                            }
                        )

        if added_this_round == 0:
            converged = True
            break

    return {
        "rounds_run": rounds_run,
        "converged": converged,
        "discovered_fact_ids": admitted_ids,
        "discovered_count": len(admitted_ids),
        "open_obligations_count": len(open_obligations),
        "open_obligations": open_obligations,
    }


def build_unified_tensor_store(
    discoveries_ntkf: Optional[pathlib.Path] = None,
) -> Tuple[TensorKnowledgeStore, Dict[str, Any]]:
    """Build a unified TensorKnowledgeStore across Theorems A-T and run the L4 discovery loop."""
    prov_disc: Dict[str, Any] = {}
    if discoveries_ntkf is not None and pathlib.Path(discoveries_ntkf).exists():
        with MmapTKF(discoveries_ntkf) as mf:
            prov_disc = {
                "ntkf": pathlib.Path(discoveries_ntkf).name,
                "root_merkle_sha256": mf.root_merkle_sha256.hex(),
            }

    store = TensorKnowledgeStore()
    h_t6p = store.register_tensor(tg.make_t6_plus())
    h_per3 = store.register_tensor(td.make_per3())
    h_det3 = store.register_tensor(td.make_det3())
    h_cw1 = store.register_tensor(td.make_cw_q(1))
    h_cw4 = store.register_tensor(td.make_cw_q(4))
    h_v3 = store.register_order_n_tensor(tu.make_universal_v(3))
    h_v4 = store.register_order_n_tensor(tu.make_universal_v(4))
    h_e3 = store.register_order_n_tensor(tu.make_edge_sum_e3())
    h_sharp62 = store.register_order_n_tensor(ttr.make_two_site_sharpness_tensor(6, 2)[0])

    p0 = [[0, 0, 1], [0, 1, 0], [1, 0, 0]]
    i3 = [[1, 0, 0], [0, 1, 0], [0, 0, 1]]
    r_sw = [[0, 1, 0], [1, 0, 0], [0, 0, 1]]

    store.admit_fact("base_restr_t6p_per3", "RESTRICTION", h_t6p, {"maps": [p0, i3, r_sw]}, dst_tensor_sha256=h_per3, provenance=prov_disc)
    store.admit_fact("base_cp4_t6p", "CP_RANK_UB", h_t6p, tg.t6_plus_hadamard_cp_cert(), provenance=prov_disc)
    store.admit_fact("base_bcp3_cw1", "BORDER_RANK_UB", h_cw1, td.cw_q_universal_border_cp_cert(1), provenance=prov_disc)
    store.admit_fact("base_bcp6_cw4", "BORDER_RANK_UB", h_cw4, td.cw_q_universal_border_cp_cert(4), provenance=prov_disc)
    store.admit_fact("base_kos5_det3", "KOSZUL_BORDER_RANK_LB", h_det3, tg.build_koszul_minor_cert(td.make_det3()), provenance=prov_disc)
    store.admit_fact("base_apolar7_v3", "BORDER_APOLARITY_LB", h_v3, {"claimed_border_rank_lb": 7}, provenance=prov_disc)
    store.admit_fact("base_apolar11_v4", "BORDER_APOLARITY_LB", h_v4, {"claimed_border_rank_lb": 11}, provenance=prov_disc)
    store.admit_fact("base_apolar6_e3", "BORDER_APOLARITY_LB", h_e3, {"claimed_border_rank_lb": 6}, provenance=prov_disc)
    store.admit_fact("base_del_v3", "PRIME_EDGE_DELETION", h_v3, {"n": 3, "compact": True}, provenance=prov_disc)
    store.admit_fact("base_cumulant_u", "CUMULANT_CANCELLATION", None, {"edge_weights": ["5/4", "3/2", "7/4"], "width": "17/3"}, provenance=prov_disc)
    store.admit_fact("base_bloom_v6", "BLOOM_DISAMBIGUATION", None, {}, provenance=prov_disc)
    store.admit_fact("base_pigeon_128", "PARTITION_PIGEONHOLE_LB", None, {"n": 128, "nnz_cap": 128, "max_abs_coeff": "128"}, provenance=prov_disc)
    store.admit_fact("base_sharp_6_2", "TWO_SITE_SHARPNESS", h_sharp62, {"n": 6, "q": 2}, provenance=prov_disc)
    store.admit_fact("base_refl_g7", "PAIRWISE_REFLECTION_OBSTRUCTION", None, {"n": 7, "edges": [list(e) for e in ttr.make_trilateration_graph(7)]}, provenance=prov_disc)
    store.admit_fact("base_trilat_7", "TRILATERATION_UB", None, {"points": [["0", "0"], ["5", "0"], ["1", "4"], ["3", "2"], ["-2", "7"], ["6", "-3"], ["3/2", "7/4"]]}, provenance=prov_disc)

    l4_log = run_l4_discovery_loop(store, max_rounds=3)
    return store, l4_log


def run_knowledge_bridge_discoveries(
    openai_ntkf: pathlib.Path,
    npt_cqa_ntkf: pathlib.Path,
) -> Dict[str, Any]:
    """Run and independently verify Theorem O (per_4 vs det_4 reshaped Koszul)
    and Theorem P (end-to-end L2/L3 Certified Tensor Knowledge Store derivation chain).
    """
    with MmapTKF(openai_ntkf) as mf_oa:
        oa_prov = {
            "file": openai_ntkf.name,
            "root_merkle_sha256": mf_oa.root_merkle_sha256.hex(),
            "def_restriction_node": mf_oa.label_lookup("def:restriction"),
            "def_A_price_node": mf_oa.label_lookup("def:A-price"),
            "thm_A3_node": mf_oa.label_lookup("thm:A3"),
        }
    with MmapTKF(npt_cqa_ntkf) as mf_nc:
        nc_prov = {
            "file": npt_cqa_ntkf.name,
            "root_merkle_sha256": mf_nc.root_merkle_sha256.hex(),
            "thm_bilinear_node": mf_nc.label_lookup("thm:bilinear"),
        }

    # Theorem O: Order-4 per_4 vs det_4 reshaped Koszul (24 -> 20 drop at p=2, det=16=2^4)
    thm_o = verify_theorem_O_per4_vs_det4()

    # Theorem P: End-to-end zero-trust derivation inside TensorKnowledgeStore!
    store = TensorKnowledgeStore()
    t6p = tg.make_t6_plus()
    per3 = td.make_per3()
    det3 = td.make_det3()
    t15 = td.make_t15_star()
    cw1 = td.make_cw_q(1)

    h_t6p = store.register_tensor(t6p)
    h_per3 = store.register_tensor(per3)
    h_det3 = store.register_tensor(det3)
    h_t15 = store.register_tensor(t15)
    h_cw1 = store.register_tensor(cw1)

    p0 = [[0, 0, 1], [0, 1, 0], [1, 0, 0]]
    i3 = [[1, 0, 0], [0, 1, 0], [0, 0, 1]]
    r_sw = [[0, 1, 0], [1, 0, 0], [0, 0, 1]]

    # 1) Admit base facts anchored to .ntkf provenance
    f_r1 = store.admit_fact("restr_t6p_to_per3", "RESTRICTION", h_t6p, {"maps": [p0, i3, r_sw]}, dst_tensor_sha256=h_per3, provenance=oa_prov)
    f_r2 = store.admit_fact("restr_per3_to_t6p", "RESTRICTION", h_per3, {"maps": [p0, i3, r_sw]}, dst_tensor_sha256=h_t6p, provenance=oa_prov)
    f_cp_t6p = store.admit_fact("cp4_t6p", "CP_RANK_UB", h_t6p, tg.t6_plus_hadamard_cp_cert(), provenance=oa_prov)
    f_bcp_per3 = store.admit_fact("bcp4_per3", "BORDER_RANK_UB", h_per3, td.per3_universal_border_cp_cert(), provenance=oa_prov)
    f_bcp_cw1 = store.admit_fact("bcp3_cw1", "BORDER_RANK_UB", h_cw1, td.cw_q_universal_border_cp_cert(1), provenance=oa_prov)
    f_kos_per3 = store.admit_fact("kos4_per3", "KOSZUL_BORDER_RANK_LB", h_per3, tg.build_koszul_minor_cert(per3), provenance=oa_prov)
    f_kos_det3 = store.admit_fact("kos5_det3", "KOSZUL_BORDER_RANK_LB", h_det3, tg.build_koszul_minor_cert(det3), provenance=oa_prov)
    f_kos_t15 = store.admit_fact("kos9_t15", "KOSZUL_BORDER_RANK_LB", h_t15, tg.build_koszul_minor_cert(t15, 0, 1, 2), provenance=oa_prov)

    # 2) Run ALL FOUR constructive algebraic inference rules (each re-verifies from scratch!)
    f_comp = store.compose_restrictions("restr_t6p_id_composed", f_r1.fact_id, f_r2.fact_id)
    f_tr_cp = store.transfer_cp_upper_bound("cp4_per3_transferred", f_r1.fact_id, f_cp_t6p.fact_id)
    f_tr_bcp = store.transfer_border_cp_upper_bound("bcp4_t6p_transferred", f_r2.fact_id, f_bcp_per3.fact_id)
    f_nd_cw1_per3 = store.deduce_non_degeneration("nd_cw1_per3", f_bcp_cw1.fact_id, f_kos_per3.fact_id)
    f_nd_t6p_det3 = store.deduce_non_degeneration("nd_t6p_det3", f_tr_bcp.fact_id, f_kos_det3.fact_id)
    f_nd_t6p_t15 = store.deduce_non_degeneration("nd_t6p_t15", f_tr_bcp.fact_id, f_kos_t15.fact_id)

    return {
        "ntkf_provenance": {"openai_monograph": oa_prov, "npt_cqa_paper": nc_prov},
        "theorem_O_order4_reshaped_koszul_per4_vs_det4": thm_o,
        "theorem_P_certified_tensor_knowledge_store": {
            "registered_tensors": 5,
            "admitted_and_derived_facts": 14,
            "composed_restriction_verified": f_comp.verified_summary["verified"],
            "transferred_cp_per3_ub": f_tr_cp.verified_summary["rank_upper_bound"],
            "transferred_bcp_t6p_ub": f_tr_bcp.verified_summary["border_rank_upper_bound"],
            "deduced_non_degeneration_CW1_to_per3": _unfreeze_value(f_nd_cw1_per3.verified_summary),
            "deduced_non_degeneration_T6p_to_det3": _unfreeze_value(f_nd_t6p_det3.verified_summary),
            "deduced_non_degeneration_T6p_to_T15": _unfreeze_value(f_nd_t6p_t15.verified_summary),
            "derived_fact_hashes": {
                f_comp.fact_id: f_comp.fact_sha256[:16],
                f_tr_cp.fact_id: f_tr_cp.fact_sha256[:16],
                f_tr_bcp.fact_id: f_tr_bcp.fact_sha256[:16],
                f_nd_t6p_t15.fact_id: f_nd_t6p_t15.fact_sha256[:16],
            },
        },
    }
