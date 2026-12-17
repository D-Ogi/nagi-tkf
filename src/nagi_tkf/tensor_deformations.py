"""NAGI-TKF: Exact Polynomial Border Deformations, Symbolic Peeling Koszul
Determinants, Characteristic-2 Phase Transitions, and Certified Collinear HN/IQS
p-adic Loss (Theorems F, G, H, I, J).

Pure Python stdlib, 100% exact fractions.Fraction arithmetic (zero floats in any
certificate or invariant). Grounded via zero-copy MmapTKF in both bundled .ntkf
research corpora (def:restriction, def:A-price, thm:A3, cor:A-first, def:gauss,
prop:A4, thm:A5, cor:C6, def:frobenius-collision, thm:bilinear).
"""

from __future__ import annotations

import itertools
import math
import pathlib
from fractions import Fraction
from typing import Any, Dict, List, Mapping, Optional, Sequence, Set, Tuple

from . import algebra as alg
from . import tensor_geometry as tg
from .mmap_engine import MmapTKF

# ---- Hard Security & DoS Caps ----
MAX_BORDER_DEGREE = 12
MAX_PEELING_COORDS = 64
MAX_IQS_DIM = tg.MAX_KOSZUL_DIM  # 128


# ---- Exact Polynomial Arithmetic over Q[eps]/(eps^{e+1}) and F_p[eps]/(eps^{e+1}) ----

def _to_fp(q: Fraction, mod_p: int, ctx: str) -> int:
    if q.denominator % mod_p == 0:
        raise alg.AlgebraSecurityError(f"{ctx}: non-p-integral rational {q} at p={mod_p}")
    return (q.numerator * pow(q.denominator % mod_p, mod_p - 2, mod_p)) % mod_p


def _parse_poly_q(raw: Any, max_deg: int, ctx: str) -> List[Fraction]:
    if not isinstance(raw, list) or not (1 <= len(raw) <= max_deg + 1):
        raise alg.AlgebraSecurityError(f"{ctx}: polynomial must be a list of length 1..{max_deg + 1}")
    return [alg.parse_rational(c, f"{ctx}[{i}]") for i, c in enumerate(raw)]


def _poly_mul_trunc_q(a: Sequence[Fraction], b: Sequence[Fraction], deg_cap: int) -> List[Fraction]:
    out_len = min(len(a) + len(b) - 1, deg_cap + 1)
    res = [Fraction(0)] * out_len
    for i, ca in enumerate(a):
        if ca == 0 or i > deg_cap:
            continue
        lim = min(len(b), deg_cap + 1 - i)
        for j in range(lim):
            cb = b[j]
            if cb != 0:
                res[i + j] += ca * cb
    return res


def _poly_mul_trunc_fp(a: Sequence[int], b: Sequence[int], deg_cap: int, mod_p: int) -> List[int]:
    out_len = min(len(a) + len(b) - 1, deg_cap + 1)
    res = [0] * out_len
    for i, ca in enumerate(a):
        if ca == 0 or i > deg_cap:
            continue
        lim = min(len(b), deg_cap + 1 - i)
        for j in range(lim):
            cb = b[j]
            if cb != 0:
                res[i + j] = (res[i + j] + ca * cb) % mod_p
    return res


def gauss_valuation_poly(coeffs: Sequence[Any], prime: int) -> Optional[int]:
    """Exact p-adic Gauss valuation v_{p,gauss}(sum c_k eps^k) = min_k v_p(c_k) (def:gauss)."""
    prime = tg._check_prime(prime, "gauss_valuation_poly")
    if not isinstance(coeffs, (list, tuple)) or len(coeffs) > MAX_BORDER_DEGREE + 1:
        raise alg.AlgebraSecurityError("gauss_valuation_poly expects a list/tuple within MAX_BORDER_DEGREE")
    vals: List[int] = []
    for i, c in enumerate(coeffs):
        q = alg.parse_rational(c, f"gauss[{i}]")
        v = tg.padic_valuation_q(q, prime)
        if v is not None:
            vals.append(v)
    return min(vals) if vals else None


def verify_border_cp_cert(t: tg.ExactTensor, cert: Mapping[str, Any]) -> Dict[str, Any]:
    """Zero-solver verifier for exact border-rank upper bound underline_R(T) <= r over Q[eps] or F_p[eps].

    Certifies:
        sum_{a=1}^r scale_a(eps) * (u_{a,0}(eps) x ... x u_{a,d-1}(eps)) == eps^e * T  (mod eps^{e+1})

    Over F_p (when `mod_prime` is set), EVERY target entry, scale coefficient, and factor
    coefficient is verified p-integral and reduced modulo p BEFORE polynomial multiplication,
    blocking any denominator-cancellation forgery.
    """
    if not isinstance(t, tg.ExactTensor):
        raise alg.AlgebraSecurityError("BORDER_CP_CERT requires an ExactTensor")
    if not isinstance(cert, Mapping):
        raise alg.AlgebraSecurityError("BORDER_CP_CERT must be a mapping")

    err_deg = cert.get("error_degree")
    if type(err_deg) is not int or not (0 <= err_deg <= MAX_BORDER_DEGREE):
        raise alg.AlgebraSecurityError(f"BORDER_CP_CERT invalid error_degree: {err_deg!r}")

    mod_p = cert.get("mod_prime")
    if mod_p is not None:
        mod_p = tg._check_prime(mod_p, "BORDER_CP_CERT.mod_prime")

    terms = cert.get("terms")
    if not isinstance(terms, list) or len(terms) > tg.MAX_CP_RANK:
        raise alg.AlgebraSecurityError("BORDER_CP_CERT terms invalid or exceeds MAX_CP_RANK")

    d = len(t.shape)
    total_elems = len(t.entries)
    all_integral = all(x.denominator == 1 for x in t.entries)

    if mod_p is None:
        acc: List[List[Fraction]] = [[Fraction(0)] * (err_deg + 1) for _ in range(total_elems)]
        for tidx, term in enumerate(terms):
            if not isinstance(term, Mapping) or "factors" not in term:
                raise alg.AlgebraSecurityError(f"BORDER_CP_CERT term[{tidx}] malformed")
            scale_raw = term.get("scale_poly", [1])
            scale_p = _parse_poly_q(scale_raw, err_deg, f"BORDER_CP.term[{tidx}].scale_poly")
            if any(c.denominator != 1 for c in scale_p):
                all_integral = False
            factors_raw = term["factors"]
            if not isinstance(factors_raw, list) or len(factors_raw) != d:
                raise alg.AlgebraSecurityError(f"BORDER_CP_CERT term[{tidx}] factor count mismatch")
            factors_p: List[List[List[Fraction]]] = []
            for m, fvec in enumerate(factors_raw):
                if not isinstance(fvec, list) or len(fvec) != t.shape[m]:
                    raise alg.AlgebraSecurityError(f"BORDER_CP_CERT term[{tidx}].factor[{m}] length mismatch")
                mode_polys: List[List[Fraction]] = []
                for c_idx, poly_raw in enumerate(fvec):
                    qp = _parse_poly_q(poly_raw, err_deg, f"BORDER_CP.term[{tidx}].f[{m}][{c_idx}]")
                    if any(c.denominator != 1 for c in qp):
                        all_integral = False
                    mode_polys.append(qp)
                factors_p.append(mode_polys)

            for flat_i, coord in enumerate(itertools.product(*(range(n) for n in t.shape))):
                prod = scale_p
                for m, c_idx in enumerate(coord):
                    prod = _poly_mul_trunc_q(prod, factors_p[m][c_idx], err_deg)
                    if all(x == 0 for x in prod):
                        break
                cell = acc[flat_i]
                for deg, coeff in enumerate(prod):
                    cell[deg] += coeff

        for flat_i, exp in enumerate(t.entries):
            cell = acc[flat_i]
            for deg in range(err_deg):
                if cell[deg] != 0:
                    raise alg.AlgebraSecurityError(
                        f"BORDER_CP_CERT nonzero lower-order term at entry {flat_i} deg {deg}: {cell[deg]}"
                    )
            if cell[err_deg] != exp:
                raise alg.AlgebraSecurityError(
                    f"BORDER_CP_CERT leading eps^{err_deg} mismatch at entry {flat_i}: {cell[err_deg]} != {exp}"
                )
        return {
            "verified": True,
            "border_rank_upper_bound": len(terms),
            "error_degree": err_deg,
            "field": "Q",
            "unimodular_all_characteristics": all_integral,
        }

    # Strict F_p[eps]/(eps^{e+1}) branch: reduce every coefficient mod p BEFORE multiplication
    expected_mod = [_to_fp(exp, mod_p, f"BORDER_CP.target[{i}]") for i, exp in enumerate(t.entries)]
    acc_m: List[List[int]] = [[0] * (err_deg + 1) for _ in range(total_elems)]
    for tidx, term in enumerate(terms):
        if not isinstance(term, Mapping) or "factors" not in term:
            raise alg.AlgebraSecurityError(f"BORDER_CP_CERT term[{tidx}] malformed")
        scale_q = _parse_poly_q(term.get("scale_poly", [1]), err_deg, f"BORDER_CP.term[{tidx}].scale_poly")
        scale_m = [_to_fp(c, mod_p, f"BORDER_CP.term[{tidx}].scale[{i}]") for i, c in enumerate(scale_q)]
        factors_raw = term["factors"]
        if not isinstance(factors_raw, list) or len(factors_raw) != d:
            raise alg.AlgebraSecurityError(f"BORDER_CP_CERT term[{tidx}] factor count mismatch")
        factors_m: List[List[List[int]]] = []
        for m, fvec in enumerate(factors_raw):
            if not isinstance(fvec, list) or len(fvec) != t.shape[m]:
                raise alg.AlgebraSecurityError(f"BORDER_CP_CERT term[{tidx}].factor[{m}] length mismatch")
            mode_polys_m: List[List[int]] = []
            for c_idx, poly_raw in enumerate(fvec):
                qp = _parse_poly_q(poly_raw, err_deg, f"BORDER_CP.term[{tidx}].f[{m}][{c_idx}]")
                mode_polys_m.append([
                    _to_fp(c, mod_p, f"BORDER_CP.term[{tidx}].f[{m}][{c_idx}][{k}]")
                    for k, c in enumerate(qp)
                ])
            factors_m.append(mode_polys_m)

        for flat_i, coord in enumerate(itertools.product(*(range(n) for n in t.shape))):
            prod_m = scale_m
            for m, c_idx in enumerate(coord):
                prod_m = _poly_mul_trunc_fp(prod_m, factors_m[m][c_idx], err_deg, mod_p)
                if all(x == 0 for x in prod_m):
                    break
            cell_m = acc_m[flat_i]
            for deg, coeff in enumerate(prod_m):
                cell_m[deg] = (cell_m[deg] + coeff) % mod_p

    for flat_i, exp_m in enumerate(expected_mod):
        cell_m = acc_m[flat_i]
        for deg in range(err_deg):
            if cell_m[deg] != 0:
                raise alg.AlgebraSecurityError(
                    f"BORDER_CP_CERT nonzero lower-order term mod {mod_p} at entry {flat_i} deg {deg}"
                )
        if cell_m[err_deg] != exp_m:
            raise alg.AlgebraSecurityError(
                f"BORDER_CP_CERT leading eps^{err_deg} mismatch mod {mod_p} at entry {flat_i}"
            )
    return {
        "verified": True,
        "border_rank_upper_bound": len(terms),
        "error_degree": err_deg,
        "field": f"F_{mod_p}",
        "unimodular_all_characteristics": False,
    }


# ---- Theorem G: Universal Koszul Sparsity Floor ----

def verify_koszul_sparsity_floor(
    t: tg.ExactTensor,
    mode_wedge: int = 0,
    mode_domain: int = 1,
    p: int = 1,
) -> Dict[str, Any]:
    """Compute and verify Theorem G exact zero-column / zero-row counts and sparsity floors for K_p(T).

    For K_p(T) : Lambda^p V_a (x) V_b* -> Lambda^{p+1} V_a (x) V_c:
      - Exact zero-column count = sum_{j=0}^{n_b - 1} comb(n_a - |S_j|, p - |S_j|),
        where S_j = {i : exists k with T_{i,j,k} != 0}.
        Full column rank requires |S_j| >= p + 1 for every j => nnz(T) >= (p + 1) * n_b.
      - Exact zero-row count    = sum_{k=0}^{n_c - 1} comb(n_a - |S'_k|, n_a - p - 1 - |S'_k|),
        where S'_k = {i : exists j with T_{i,j,k} != 0}.
        Full row rank requires |S'_k| >= n_a - p for every k => nnz(T) >= (n_a - p) * n_c.
    """
    K = tg.koszul_flattening(t, mode_wedge=mode_wedge, mode_domain=mode_domain, p=p)
    mode_codom = 3 - mode_wedge - mode_domain
    na, nb, nc = t.shape[mode_wedge], t.shape[mode_domain], t.shape[mode_codom]

    s_col: List[Set[int]] = [set() for _ in range(nb)]
    s_row: List[Set[int]] = [set() for _ in range(nc)]
    for i in range(na):
        for j in range(nb):
            for k in range(nc):
                coords = [0, 0, 0]
                coords[mode_wedge] = i
                coords[mode_domain] = j
                coords[mode_codom] = k
                if t.get(coords[0], coords[1], coords[2]) != 0:
                    s_col[j].add(i)
                    s_row[k].add(i)

    def _comb_safe(n: int, r: int) -> int:
        return math.comb(n, r) if 0 <= r <= n else 0

    pred_zero_cols = sum(_comb_safe(na - len(s), p - len(s)) for s in s_col)
    pred_zero_rows = sum(_comb_safe(na - len(s), (na - p - 1) - len(s)) for s in s_row)

    nrows, ncols = len(K), len(K[0])
    actual_zero_rows = sum(1 for r in range(nrows) if all(K[r][c] == 0 for c in range(ncols)))
    actual_zero_cols = sum(1 for c in range(ncols) if all(K[r][c] == 0 for r in range(nrows)))

    if actual_zero_cols != pred_zero_cols or actual_zero_rows != pred_zero_rows:
        raise alg.AlgebraSecurityError(
            f"Theorem G invariant mismatch: zero_cols {actual_zero_cols}!={pred_zero_cols}, "
            f"zero_rows {actual_zero_rows}!={pred_zero_rows}"
        )

    col_floor = (p + 1) * nb
    row_floor = (na - p) * nc
    return {
        "verified": True,
        "koszul_shape": [nrows, ncols],
        "nnz": t.nnz(),
        "min_nnz_full_col_rank": col_floor,
        "min_nnz_full_row_rank": row_floor,
        "zero_cols": actual_zero_cols,
        "zero_rows": actual_zero_rows,
        "mode_domain_slice_degrees": [len(s) for s in s_col],
        "mode_codom_slice_degrees": [len(s) for s in s_row],
    }


# ---- Theorem H: O(N^2) Deterministic Symbolic Peeling-Monomial Koszul Certificate ----

def _build_symbolic_koszul_cells(
    shape: Tuple[int, int, int],
    coords: Sequence[Tuple[int, int, int]],
    mode_wedge: int,
    mode_domain: int,
    p: int,
) -> Tuple[int, int, List[List[List[Tuple[int, int]]]]]:
    if not isinstance(shape, (list, tuple)) or len(shape) != 3:
        raise alg.AlgebraSecurityError("Symbolic Koszul requires a 3-element shape")
    sh = tuple(shape)
    for d in sh:
        if type(d) is not int or not (1 <= d <= tg.MAX_TENSOR_DIM):
            raise alg.AlgebraSecurityError(f"Symbolic Koszul invalid dim: {d!r}")
    if tg._exact_prod(sh) > tg.MAX_TENSOR_ELEMS:
        raise alg.AlgebraSecurityError("Symbolic Koszul tensor exceeds MAX_TENSOR_ELEMS")
    if type(mode_wedge) is not int or type(mode_domain) is not int or type(p) is not int:
        raise alg.AlgebraSecurityError("Symbolic Koszul mode/p must be exact ints")
    if mode_wedge == mode_domain or mode_wedge not in (0, 1, 2) or mode_domain not in (0, 1, 2):
        raise alg.AlgebraSecurityError("Symbolic Koszul invalid mode selection")
    mode_codom = 3 - mode_wedge - mode_domain
    na, nb, nc = sh[mode_wedge], sh[mode_domain], sh[mode_codom]
    if not (1 <= p < na):
        raise alg.AlgebraSecurityError(f"Symbolic Koszul invalid p={p} for na={na}")
    if not isinstance(coords, (list, tuple)) or not (1 <= len(coords) <= MAX_PEELING_COORDS):
        raise alg.AlgebraSecurityError("Symbolic Koszul coords invalid or exceeds cap")

    seen: Set[Tuple[int, int, int]] = set()
    c2v: Dict[Tuple[int, int, int], int] = {}
    for idx, item in enumerate(coords):
        if not isinstance(item, (list, tuple)) or len(item) != 3:
            raise alg.AlgebraSecurityError(f"Symbolic Koszul invalid coord: {item!r}")
        c0, c1, c2 = item
        if any(type(c) is not int or not (0 <= c < sh[m]) for m, c in enumerate((c0, c1, c2))):
            raise alg.AlgebraSecurityError(f"Symbolic Koszul coord out of bounds: {item!r}")
        tup = (c0, c1, c2)
        if tup in seen:
            raise alg.AlgebraSecurityError(f"Symbolic Koszul duplicate coord: {tup}")
        seen.add(tup)
        # Re-index by (mode_wedge, mode_domain, mode_codom)
        c2v[(tup[mode_wedge], tup[mode_domain], tup[mode_codom])] = idx

    basis_p = list(itertools.combinations(range(na), p))
    basis_p1 = list(itertools.combinations(range(na), p + 1))
    p1_idx = {tup: idx for idx, tup in enumerate(basis_p1)}
    nrows = len(basis_p1) * nc
    ncols = len(basis_p) * nb
    if nrows > tg.MAX_KOSZUL_DIM or ncols > tg.MAX_KOSZUL_DIM:
        raise alg.AlgebraSecurityError(f"Symbolic Koszul {nrows}x{ncols} exceeds cap {tg.MAX_KOSZUL_DIM}")

    mat: List[List[List[Tuple[int, int]]]] = [[[] for _ in range(ncols)] for _ in range(nrows)]
    for bp_i, comb_p in enumerate(basis_p):
        cset = set(comb_p)
        for j in range(nb):
            col = bp_i * nb + j
            for a in range(na):
                if a in cset:
                    continue
                inv = sum(1 for x in comb_p if x < a)
                s = -1 if (inv & 1) else 1
                rb = p1_idx[tuple(sorted(comb_p + (a,)))]
                for k in range(nc):
                    v_idx = c2v.get((a, j, k))
                    if v_idx is not None:
                        mat[rb * nc + k][col].append((s, v_idx))
    return nrows, ncols, mat


def _perm_sign(perm: Sequence[int]) -> int:
    n = len(perm)
    visited = [False] * n
    sign = 1
    for i in range(n):
        if not visited[i]:
            cyc = 0
            cur = i
            while not visited[cur]:
                visited[cur] = True
                cur = perm[cur]
                cyc += 1
            if (cyc - 1) & 1:
                sign = -sign
    return sign


def verify_koszul_peeling_monomial_cert(
    shape: Tuple[int, int, int],
    coords: Sequence[Tuple[int, int, int]],
    cert: Mapping[str, Any],
) -> Dict[str, Any]:
    """Zero-solver O(N^2) deterministic symbolic verifier over Z[x_0, ..., x_{m-1}].

    Proves that det(K_p(T(x))) is identically a SINGLE unimodular monomial
        det(K_p(T(x))) = sign * prod_{v=0}^{m-1} x_v^{e_v}
    with sign in {+1, -1} and sum(e_v) == N, certifying
        underline_R_K(T(x)) >= ceil(N / comb(n_a - 1, p))
    simultaneously for EVERY field K (any characteristic) and EVERY x in (K^*)^m!
    """
    if not isinstance(cert, Mapping):
        raise alg.AlgebraSecurityError("KOSZUL_PEELING_CERT must be a mapping")
    mw = cert.get("mode_wedge", 0)
    md = cert.get("mode_domain", 1)
    p = cert.get("p", 1)
    nrows, ncols, mat = _build_symbolic_koszul_cells(shape, coords, mw, md, p)
    if nrows != ncols or nrows == 0:
        raise alg.AlgebraSecurityError(f"KOSZUL_PEELING_CERT requires square K_p, got {nrows}x{ncols}")

    steps = cert.get("steps")
    if not isinstance(steps, list) or len(steps) != nrows:
        raise alg.AlgebraSecurityError(f"KOSZUL_PEELING_CERT expected {nrows} peeling steps")

    active_rows: Set[int] = set(range(nrows))
    active_cols: Set[int] = set(range(ncols))
    perm = [-1] * nrows
    exps = [0] * len(coords)
    sign_prod = 1

    for sidx, st in enumerate(steps):
        if not isinstance(st, Mapping):
            raise alg.AlgebraSecurityError(f"KOSZUL_PEELING_CERT step[{sidx}] malformed")
        kind = st.get("kind")
        r = st.get("row")
        c = st.get("col")
        if kind not in ("row", "col") or type(r) is not int or type(c) is not int:
            raise alg.AlgebraSecurityError(f"KOSZUL_PEELING_CERT step[{sidx}] invalid kind/row/col")
        if r not in active_rows or c not in active_cols:
            raise alg.AlgebraSecurityError(f"KOSZUL_PEELING_CERT step[{sidx}] row/col not active")
        cell = mat[r][c]
        if len(cell) != 1:
            raise alg.AlgebraSecurityError(
                f"KOSZUL_PEELING_CERT step[{sidx}] pivot cell ({r},{c}) has {len(cell)} terms (expected 1)"
            )
        if kind == "row":
            nz_cols = [cc for cc in active_cols if mat[r][cc]]
            if nz_cols != [c]:
                raise alg.AlgebraSecurityError(
                    f"KOSZUL_PEELING_CERT step[{sidx}] row {r} is not degree-1 in active columns"
                )
        else:
            nz_rows = [rr for rr in active_rows if mat[rr][c]]
            if nz_rows != [r]:
                raise alg.AlgebraSecurityError(
                    f"KOSZUL_PEELING_CERT step[{sidx}] col {c} is not degree-1 in active rows"
                )
        entry_sign, var_idx = cell[0]
        sign_prod *= entry_sign
        exps[var_idx] += 1
        perm[r] = c
        active_rows.remove(r)
        active_cols.remove(c)

    if active_rows or active_cols:
        raise alg.AlgebraSecurityError("KOSZUL_PEELING_CERT did not exhaust all rows/columns")

    total_sign = sign_prod * _perm_sign(perm)
    claimed_sign = cert.get("claimed_sign")
    if claimed_sign is not None:
        if type(claimed_sign) is not int or claimed_sign != total_sign:
            raise alg.AlgebraSecurityError(f"KOSZUL_PEELING_CERT sign mismatch: {claimed_sign!r} != {total_sign}")
    claimed_exps = cert.get("claimed_exponents")
    if claimed_exps is not None:
        if not isinstance(claimed_exps, list) or claimed_exps != exps or any(type(x) is not int for x in claimed_exps):
            raise alg.AlgebraSecurityError("KOSZUL_PEELING_CERT exponents mismatch")

    denom_factor = math.comb(shape[mw] - 1, p)
    border_rank_lb = (nrows + denom_factor - 1) // denom_factor
    return {
        "verified": True,
        "matrix_size": nrows,
        "monomial_sign": total_sign,
        "exponents": exps,
        "degree": sum(exps),
        "border_rank_lb_all_toric_all_fields": border_rank_lb,
    }


def build_koszul_peeling_monomial_cert(
    shape: Tuple[int, int, int],
    coords: Sequence[Tuple[int, int, int]],
    mode_wedge: int = 0,
    mode_domain: int = 1,
    p: int = 1,
) -> Dict[str, Any]:
    """Construct and self-verify a deterministic O(N^2) KOSZUL_PEELING_CERT when peeling succeeds."""
    nrows, ncols, mat = _build_symbolic_koszul_cells(shape, coords, mode_wedge, mode_domain, p)
    if nrows != ncols or nrows == 0:
        raise alg.AlgebraSecurityError("Peeling cert requires a square Koszul flattening")
    active_rows = set(range(nrows))
    active_cols = set(range(ncols))
    steps: List[Dict[str, Any]] = []
    while active_rows:
        found = False
        for r in sorted(active_rows):
            nz = [c for c in active_cols if mat[r][c]]
            if len(nz) == 1 and len(mat[r][nz[0]]) == 1:
                c = nz[0]
                steps.append({"kind": "row", "row": r, "col": c})
                active_rows.remove(r)
                active_cols.remove(c)
                found = True
                break
        if found:
            continue
        for c in sorted(active_cols):
            nz = [r for r in active_rows if mat[r][c]]
            if len(nz) == 1 and len(mat[nz[0]][c]) == 1:
                r = nz[0]
                steps.append({"kind": "col", "row": r, "col": c})
                active_rows.remove(r)
                active_cols.remove(c)
                found = True
                break
        if not found:
            raise alg.AlgebraSecurityError(
                f"Peeling stalled with {len(active_rows)}x{len(active_cols)} remaining core"
            )
    cert: Dict[str, Any] = {
        "mode_wedge": mode_wedge,
        "mode_domain": mode_domain,
        "p": p,
        "steps": steps,
    }
    res = verify_koszul_peeling_monomial_cert(shape, coords, cert)
    cert["claimed_sign"] = res["monomial_sign"]
    cert["claimed_exponents"] = res["exponents"]
    verify_koszul_peeling_monomial_cert(shape, coords, cert)
    return cert


# ---- Theorem I: Transitive Restriction Composition & Border Non-Restriction ----

def compose_restriction_certs(
    t_a: tg.ExactTensor,
    t_b: tg.ExactTensor,
    t_c: tg.ExactTensor,
    cert_ab: Mapping[str, Any],
    cert_bc: Mapping[str, Any],
) -> Dict[str, Any]:
    """Transitively compose two verified Strassen restrictions T_a >= T_b and T_b >= T_c into T_a >= T_c."""
    tg.verify_restriction_cert(t_a, t_b, cert_ab)
    tg.verify_restriction_cert(t_b, t_c, cert_bc)
    maps_ab = cert_ab["maps"]
    maps_bc = cert_bc["maps"]
    d = len(t_a.shape)
    composed_maps: List[List[List[str]]] = []
    for m in range(d):
        F = [[alg.parse_rational(x, f"F[{m}]") for x in row] for row in maps_ab[m]]  # shape_b x shape_a
        G = [[alg.parse_rational(x, f"G[{m}]") for x in row] for row in maps_bc[m]]  # shape_c x shape_b
        rows_c, mid_b, cols_a = len(G), len(F), len(F[0])
        H = [
            [
                alg.fmt_rational(sum((G[r][k] * F[k][c] for k in range(mid_b)), Fraction(0)))
                for c in range(cols_a)
            ]
            for r in range(rows_c)
        ]
        composed_maps.append(H)
    cert_ac = {"maps": composed_maps}
    tg.verify_restriction_cert(t_a, t_c, cert_ac)
    return cert_ac


def verify_border_non_restriction_cert(
    t_src: tg.ExactTensor,
    t_dst: tg.ExactTensor,
    cert: Mapping[str, Any],
) -> Dict[str, Any]:
    """Certify T_src !>= T_dst and T_src !|> T_dst using an exact border-rank upper bound on T_src
    and a Koszul border-rank lower bound on T_dst (monotone under all restrictions & degenerations).
    """
    if not isinstance(t_src, tg.ExactTensor) or not isinstance(t_dst, tg.ExactTensor):
        raise alg.AlgebraSecurityError("BORDER_NON_RESTRICTION_CERT requires ExactTensor arguments")
    if len(t_src.shape) != len(t_dst.shape):
        raise alg.AlgebraSecurityError("BORDER_NON_RESTRICTION_CERT requires equal tensor order")
    if not isinstance(cert, Mapping):
        raise alg.AlgebraSecurityError("BORDER_NON_RESTRICTION_CERT must be a mapping")
    src_bcp = cert.get("src_border_cp_cert")
    dst_kos = cert.get("dst_koszul_cert")
    if not isinstance(src_bcp, Mapping) or not isinstance(dst_kos, Mapping):
        raise alg.AlgebraSecurityError(
            "BORDER_NON_RESTRICTION_CERT requires mapping 'src_border_cp_cert' and 'dst_koszul_cert'"
        )
    if src_bcp.get("mod_prime") is not None:
        raise alg.AlgebraSecurityError("BORDER_NON_RESTRICTION_CERT over Q requires non-modular border CP cert")
    bcp_res = verify_border_cp_cert(t_src, src_bcp)
    kos_res = tg.verify_koszul_minor_cert(t_dst, dst_kos)
    r_up = bcp_res["border_rank_upper_bound"]
    r_lo = kos_res["border_rank_lb"]
    if not (r_lo > r_up):
        raise alg.AlgebraSecurityError(
            f"BORDER_NON_RESTRICTION_CERT gap failed: dst border_rank_lb ({r_lo}) <= src border_rank_ub ({r_up})"
        )
    all_chars = bool(bcp_res["unimodular_all_characteristics"] and kos_res["unimodular_all_characteristics"])
    return {
        "verified": True,
        "obstruction": "STRICT_BORDER_RANK_GAP",
        "src_border_rank_ub": r_up,
        "dst_border_rank_lb": r_lo,
        "non_degeneration_proved": True,
        "valid_all_characteristics": all_chars,
    }


# ---- Theorem J: Certified Collinear HN/IQS Blowup p-adic First-Order Loss Verifier ----

def _mat_mul_q(A: Sequence[Sequence[Fraction]], B: Sequence[Sequence[Fraction]]) -> List[List[Fraction]]:
    rows = len(A)
    mid = len(B)
    cols = len(B[0]) if mid else 0
    return [
        [sum((A[i][k] * B[k][j] for k in range(mid)), Fraction(0)) for j in range(cols)]
        for i in range(rows)
    ]


def _verify_exact_inverse_q(
    M: Sequence[Sequence[Fraction]],
    M_inv: Sequence[Sequence[Fraction]],
    ctx: str,
) -> None:
    s = len(M)
    if len(M_inv) != s:
        raise alg.AlgebraSecurityError(f"{ctx}: inverse dimension mismatch")
    prod = _mat_mul_q(M, M_inv)
    for i in range(s):
        for j in range(s):
            exp = Fraction(1 if i == j else 0)
            if prod[i][j] != exp:
                raise alg.AlgebraSecurityError(f"{ctx}: M * M_inv != I at ({i},{j})")


def verify_hn_iqs_block_cert(t: tg.ExactTensor, cert: Mapping[str, Any]) -> Dict[str, Any]:
    """Zero-solver verifier for the collinear 3-tensor p-adic first-order loss D_{p,X} of a
    semistable slice block X_c = L V_c R^T with IQS blowup B(V, Y) = sum_c V_c (x) Y_c in GL_N(Z_p).

    Directly verifies Steps 2-4 of the collinear three-index theorem:
      1. Target tensor T is p-integral; extract slices X_c (m x n) along `middle_mode`.
      2. Verify L * L_inv == I_m and R * R_inv == I_n over Q.
      3. Verify V_c = L_inv * X_c * R_inv^T is p-integral for every middle slice c.
      4. Form the Kronecker blowup B(V, Y) = sum_c V_c (x) Y_c (N x N, N = m*r_Y = n*c_Y <= 128)
         from p-integral Y_c and verify B(V, Y) * B_inv_mod_p == I_N (mod p), proving
         det(B(V, Y)) in Z_p^* (semistable reduction mod p!).
      5. Compute exact rational first-order loss coefficient (in units of log p):
             dp_coeff = v_p(det L) / m + v_p(det R) / n >= 0   (so D_{p,X} = dp_coeff * log p).
    """
    if not isinstance(t, tg.ExactTensor) or len(t.shape) != 3:
        raise alg.AlgebraSecurityError("HN_IQS_BLOCK_CERT requires an order-3 ExactTensor")
    if not isinstance(cert, Mapping):
        raise alg.AlgebraSecurityError("HN_IQS_BLOCK_CERT must be a mapping")

    prime = tg._check_prime(cert.get("prime"), "HN_IQS.prime")
    mid = cert.get("middle_mode", 2)
    if type(mid) is not int or mid not in (0, 1, 2):
        raise alg.AlgebraSecurityError(f"HN_IQS.middle_mode invalid: {mid!r}")
    other_modes = [ax for ax in (0, 1, 2) if ax != mid]
    mode_a, mode_b = other_modes[0], other_modes[1]
    m, n, n_mid = t.shape[mode_a], t.shape[mode_b], t.shape[mid]

    # Verify target tensor T is p-integral AND p-primitive (min v_p(T_I) == 0, blocking scalar inflation)
    has_p_unit = False
    for idx, entry in enumerate(t.entries):
        if entry.denominator % prime == 0:
            raise alg.AlgebraSecurityError(f"HN_IQS target tensor entry[{idx}] is not p-integral at p={prime}")
        if entry != 0 and entry.numerator % prime != 0:
            has_p_unit = True
    if not has_p_unit:
        raise alg.AlgebraSecurityError(
            f"HN_IQS target tensor must be p-primitive at p={prime} (not divisible by {prime})"
        )

    # Validate L, L_inv (m x m) and R, R_inv (n x n)
    lm, _, L = tg._validate_matrix(cert.get("L"), "HN_IQS.L", square=True)
    lim, _, L_inv = tg._validate_matrix(cert.get("L_inv"), "HN_IQS.L_inv", square=True)
    rn, _, R = tg._validate_matrix(cert.get("R"), "HN_IQS.R", square=True)
    rin, _, R_inv = tg._validate_matrix(cert.get("R_inv"), "HN_IQS.R_inv", square=True)
    if lm != m or lim != m or rn != n or rin != n:
        raise alg.AlgebraSecurityError(f"HN_IQS L/R shape mismatch: expected {m}x{m} and {n}x{n}")
    _verify_exact_inverse_q(L, L_inv, "HN_IQS.L")
    _verify_exact_inverse_q(R, R_inv, "HN_IQS.R")

    # Extract slices X_c and compute V_c = L_inv * X_c * R_inv^T, verifying p-integrality
    R_inv_T = [[R_inv[j][i] for j in range(n)] for i in range(n)]
    V_slices_mod: List[List[List[int]]] = []
    for c in range(n_mid):
        X_c = [[Fraction(0)] * n for _ in range(m)]
        for i in range(m):
            for j in range(n):
                coords = [0, 0, 0]
                coords[mode_a] = i
                coords[mode_b] = j
                coords[mid] = c
                X_c[i][j] = t.get(coords[0], coords[1], coords[2])
        V_c = _mat_mul_q(_mat_mul_q(L_inv, X_c), R_inv_T)
        V_c_mod: List[List[int]] = []
        for i in range(m):
            V_c_mod.append([_to_fp(V_c[i][j], prime, f"HN_IQS.V[{c}][{i},{j}]") for j in range(n)])
        V_slices_mod.append(V_c_mod)

    # Validate blowup matrices Y_c (r_Y x c_Y) with N = m*r_Y == n*c_Y <= MAX_IQS_DIM
    y_raw = cert.get("Y_slices")
    if not isinstance(y_raw, list) or len(y_raw) != n_mid:
        raise alg.AlgebraSecurityError(f"HN_IQS.Y_slices must have length {n_mid}")
    r_y: Optional[int] = None
    c_y: Optional[int] = None
    Y_slices_mod: List[List[List[int]]] = []
    for c, ym in enumerate(y_raw):
        ry, cy, qy = tg._validate_matrix(ym, f"HN_IQS.Y[{c}]")
        if ry == 0 or cy == 0:
            raise alg.AlgebraSecurityError(f"HN_IQS.Y[{c}] must be non-empty")
        if r_y is None:
            r_y, c_y = ry, cy
        elif (ry, cy) != (r_y, c_y):
            raise alg.AlgebraSecurityError(f"HN_IQS.Y[{c}] shape mismatch")
        Y_slices_mod.append([[_to_fp(val, prime, f"HN_IQS.Y[{c}]") for val in row] for row in qy])

    assert r_y is not None and c_y is not None
    N = m * r_y
    if N != n * c_y or not (1 <= N <= MAX_IQS_DIM):
        raise alg.AlgebraSecurityError(
            f"HN_IQS blowup size invalid: m*r_Y={m*r_y}, n*c_Y={n*c_y}, cap={MAX_IQS_DIM}"
        )

    # Assemble B(V, Y) = sum_c V_c (x) Y_c mod p
    B_mod = [[0] * N for _ in range(N)]
    for c in range(n_mid):
        Vc = V_slices_mod[c]
        Yc = Y_slices_mod[c]
        for i in range(m):
            for j in range(n):
                vij = Vc[i][j]
                if vij == 0:
                    continue
                row_off = i * r_y
                col_off = j * c_y
                for a in range(r_y):
                    yrow = Yc[a]
                    brow = B_mod[row_off + a]
                    for b in range(c_y):
                        if yrow[b] != 0:
                            brow[col_off + b] = (brow[col_off + b] + vij * yrow[b]) % prime

    # Verify B_mod * B_inv_mod_p == I_N (mod p)
    bn, _, q_binv = tg._validate_matrix(cert.get("B_inv_mod_p"), "HN_IQS.B_inv_mod_p", square=True)
    if bn != N:
        raise alg.AlgebraSecurityError(f"HN_IQS.B_inv_mod_p expected {N}x{N}, got {bn}x{bn}")
    B_inv_mod = [[_to_fp(val, prime, "HN_IQS.B_inv_mod_p") for val in row] for row in q_binv]
    for i in range(N):
        brow = B_mod[i]
        for j in range(N):
            dot = sum(brow[k] * B_inv_mod[k][j] for k in range(N)) % prime
            exp = 1 if i == j else 0
            if dot != exp:
                raise alg.AlgebraSecurityError(f"HN_IQS B(V,Y)*B_inv != I mod {prime} at ({i},{j})")

    det_L = tg.exact_det(L)
    det_R = tg.exact_det(R)
    vp_L = tg.padic_valuation_q(det_L, prime)
    vp_R = tg.padic_valuation_q(det_R, prime)
    if vp_L is None or vp_R is None:
        raise alg.AlgebraSecurityError("HN_IQS singular L or R")
    dp_coeff = Fraction(vp_L, m) + Fraction(vp_R, n)
    if dp_coeff < 0:
        raise alg.AlgebraSecurityError(f"HN_IQS negative loss coefficient {dp_coeff} violates p-integrality")

    claimed_dp = cert.get("claimed_dp_coeff")
    if claimed_dp is not None:
        if alg.parse_rational(claimed_dp, "HN_IQS.claimed_dp_coeff") != dp_coeff:
            raise alg.AlgebraSecurityError(
                f"HN_IQS claimed_dp_coeff {claimed_dp!r} != certified {dp_coeff}"
            )

    return {
        "verified": True,
        "prime": prime,
        "middle_mode": mid,
        "block_shape": [m, n],
        "blowup_size": N,
        "vp_det_L": vp_L,
        "vp_det_R": vp_R,
        "dp_coeff_over_log_p": alg.fmt_rational(dp_coeff),
    }


def _invert_mod_p(mat: Sequence[Sequence[int]], prime: int) -> List[List[int]]:
    s = len(mat)
    aug = [
        [mat[i][j] % prime for j in range(s)] + [1 if i == j else 0 for j in range(s)]
        for i in range(s)
    ]
    for col in range(s):
        piv = next((i for i in range(col, s) if aug[i][col] != 0), None)
        if piv is None:
            raise alg.AlgebraSecurityError(f"Matrix singular mod {prime}")
        aug[col], aug[piv] = aug[piv], aug[col]
        inv_p = pow(aug[col][col], prime - 2, prime)
        aug[col] = [(x * inv_p) % prime for x in aug[col]]
        for i in range(s):
            if i != col and aug[i][col] != 0:
                fac = aug[i][col]
                aug[i] = [(aug[i][k] - fac * aug[col][k]) % prime for k in range(2 * s)]
    return [row[s:] for row in aug]


# ---- Canonical Deformation Discovery Builders & Proofs (Theorems F, G, H, I, J) ----

T15_STAR_COORDS: Tuple[Tuple[int, int, int], ...] = (
    (0, 2, 1), (0, 3, 4), (0, 4, 2),
    (1, 4, 4), (1, 1, 1), (1, 0, 3),
    (2, 0, 1), (2, 1, 2), (2, 2, 0),
    (3, 3, 3), (3, 0, 2), (3, 4, 0),
    (4, 2, 3), (4, 3, 0), (4, 1, 4),
)


def make_per3() -> tg.ExactTensor:
    """3x3x3 permanent / elementary symmetric e_3 tensor (GL_3(Z)^3-isomorphic to T6+)."""
    return tg.ExactTensor.from_sparse(
        (3, 3, 3),
        [(p, 1) for p in itertools.permutations((0, 1, 2))],
        name="per_3",
    )


def make_det3() -> tg.ExactTensor:
    """3x3x3 determinant / Levi-Civita so(3) tensor (GL_3(Z)^3-isomorphic to T6pm)."""
    return tg.ExactTensor.from_sparse(
        (3, 3, 3),
        [
            ((0, 1, 2), 1), ((1, 2, 0), 1), ((2, 0, 1), 1),
            ((0, 2, 1), -1), ((2, 1, 0), -1), ((1, 0, 2), -1),
        ],
        name="det_3",
    )


def make_t15_star() -> tg.ExactTensor:
    """5x5x5 15-sparse binary tensor saturating Theorem G's floor (p+1)n=15 with det(K_2)=+1."""
    return tg.ExactTensor.from_sparse((5, 5, 5), [(c, 1) for c in T15_STAR_COORDS], name="T15_star")


def make_cw_q(q: int) -> tg.ExactTensor:
    """Coppersmith-Winograd tensor CW_q in Q^{(q+2) x (q+2) x (q+2)}."""
    if type(q) is not int or not (1 <= q <= tg.MAX_TENSOR_DIM - 2):
        raise alg.AlgebraSecurityError(f"Invalid CW_q parameter q={q!r}")
    n = q + 2
    entries: List[Tuple[Tuple[int, int, int], int]] = [
        ((0, 0, q + 1), 1), ((0, q + 1, 0), 1), ((q + 1, 0, 0), 1),
    ]
    for i in range(1, q + 1):
        entries.extend([((0, i, i), 1), ((i, 0, i), 1), ((i, i, 0), 1)])
    return tg.ExactTensor.from_sparse((n, n, n), entries, name=f"CW_{q}")


def make_three_index_tc(q: int, t_val: int) -> tg.ExactTensor:
    """Collinear three-index family T_C(t) in Z^{q x q x q} (0-indexed from j=1..q-1).

    Matches T_C(t) = sum_{j=2}^q (e_{1,j,j-1} + e_{j,1,f(j)}) + t * sum_{j=3}^q e_{j,j,1}
    where f(j) = j - 1 for 2 <= j < q and f(q) = q (1-indexed).
    """
    if type(q) is not int or not (3 <= q <= tg.MAX_TENSOR_DIM):
        raise alg.AlgebraSecurityError(f"make_three_index_tc requires 3 <= q <= {tg.MAX_TENSOR_DIM}")
    tq = alg.parse_rational(t_val, "T_C.t")
    entries: List[Tuple[Tuple[int, int, int], Any]] = []
    for j in range(1, q):
        f_j = (j - 1) if j < q - 1 else (q - 1)
        entries.append(((0, j, j - 1), 1))
        entries.append(((j, 0, f_j), 1))
    if tq != 0:
        for j in range(2, q):
            entries.append(((j, j, 0), tq))
    return tg.ExactTensor.from_sparse((q, q, q), entries, name=f"T_C(q={q},t={t_val})")


def per3_universal_border_cp_cert(mod_prime: Optional[int] = None) -> Dict[str, Any]:
    """Exact 4-term Z[eps] symmetric border-rank-4 certificate for per_3 (error_degree=3).

    Valid over EVERY ring and EVERY field K (including F_2, where per_3 == det_3):
        (e0 + eps*e1 + eps^2*e2)^3 - (e0 + eps*e1)^3 - (e0 + eps^2*e2)^3 + e0^3
        = eps^3 * per_3 + O(eps^4).
    """
    cert: Dict[str, Any] = {
        "error_degree": 3,
        "terms": [
            {"scale_poly": [1], "factors": [[[1], [0, 1], [0, 0, 1]]] * 3},
            {"scale_poly": [-1], "factors": [[[1], [0, 1], [0]]] * 3},
            {"scale_poly": [-1], "factors": [[[1], [0], [0, 0, 1]]] * 3},
            {"scale_poly": [1], "factors": [[[1], [0], [0]]] * 3},
        ],
    }
    if mod_prime is not None:
        cert["mod_prime"] = mod_prime
    return cert


def cw_q_universal_border_cp_cert(q: int, mod_prime: Optional[int] = None) -> Dict[str, Any]:
    """Exact (q+2)-term Z[eps] symmetric border-rank-(q+2) certificate for CW_q (error_degree=5).

    Valid over EVERY field K including F_2:
        sum_{i=1}^q eps*(e_0 + eps^2*e_i)^3 - (e_0 + eps^3*sum e_i)^3
        + (1 - q*eps)*(e_0 + eps^5*e_{q+1})^3 = eps^5 * CW_q + O(eps^6).
    """
    if type(q) is not int or not (1 <= q <= tg.MAX_TENSOR_DIM - 2):
        raise alg.AlgebraSecurityError(f"Invalid CW_q parameter q={q!r}")
    n = q + 2
    terms: List[Dict[str, Any]] = []
    for i in range(1, q + 1):
        vec: List[List[int]] = [[0] for _ in range(n)]
        vec[0] = [1]
        vec[i] = [0, 0, 1]
        terms.append({"scale_poly": [0, 1], "factors": [vec, vec, vec]})
    vec_s: List[List[int]] = [[0] for _ in range(n)]
    vec_s[0] = [1]
    for i in range(1, q + 1):
        vec_s[i] = [0, 0, 0, 1]
    terms.append({"scale_poly": [-1], "factors": [vec_s, vec_s, vec_s]})
    vec_last: List[List[int]] = [[0] for _ in range(n)]
    vec_last[0] = [1]
    vec_last[q + 1] = [0, 0, 0, 0, 0, 1]
    terms.append({"scale_poly": [1, -q], "factors": [vec_last, vec_last, vec_last]})
    cert: Dict[str, Any] = {"error_degree": 5, "terms": terms}
    if mod_prime is not None:
        cert["mod_prime"] = mod_prime
    return cert


def build_tc_hn_iqs_cert(q: int, t_val: int, prime: int, middle_mode: int = 2) -> Dict[str, Any]:
    """Build and self-verify an exact HN/IQS p-adic first-order loss certificate for T_C(q, t)."""
    if type(t_val) is not int or t_val == 0:
        raise alg.AlgebraSecurityError("build_tc_hn_iqs_cert requires nonzero integer t_val")
    if type(middle_mode) is not int or middle_mode not in (0, 1, 2):
        raise alg.AlgebraSecurityError(f"Invalid middle_mode: {middle_mode!r}")
    prime = tg._check_prime(prime, "build_tc_hn_iqs_cert")
    tc_tensor = make_three_index_tc(q, t_val)
    eye = [[1 if i == j else 0 for j in range(q)] for i in range(q)]

    if middle_mode == 2:
        # L = diag(1/t, 1, ..., 1), R = diag(1, t, ..., t) -> V_0 is unimodular (det=-1)
        L = [[Fraction(1, t_val) if (i == 0 and j == 0) else (Fraction(1) if i == j else Fraction(0))
              for j in range(q)] for i in range(q)]
        L_inv = [[Fraction(t_val) if (i == 0 and j == 0) else (Fraction(1) if i == j else Fraction(0))
                  for j in range(q)] for i in range(q)]
        R = [[Fraction(1) if (i == 0 and j == 0) else (Fraction(t_val) if i == j else Fraction(0))
              for j in range(q)] for i in range(q)]
        R_inv = [[Fraction(1) if (i == 0 and j == 0) else (Fraction(1, t_val) if i == j else Fraction(0))
                  for j in range(q)] for i in range(q)]
        # Y_0 = [[1]], Y_{c>0} = [[0]] selects V_0 directly (det(V_0) = -1)
        Y_slices = [[[1]] if c == 0 else [[0]] for c in range(q)]
        V0_mod = [[0] * q for _ in range(q)]
        V0_mod[0][1] = 1
        V0_mod[1][0] = 1
        for j in range(2, q):
            V0_mod[j][j] = 1
        B_inv = _invert_mod_p(V0_mod, prime)
        ord_p_t = tg.padic_valuation_q(Fraction(t_val), prime)
        assert ord_p_t is not None
        claimed = Fraction((q - 2) * ord_p_t, q)
    elif middle_mode in (0, 1):
        # Middle A or B: L = R = I_q, summing slice 0 + slice (q-1) yields a unimodular matrix (det = +-1)!
        L = [[Fraction(x) for x in row] for row in eye]
        L_inv = [[Fraction(x) for x in row] for row in eye]
        R = [[Fraction(x) for x in row] for row in eye]
        R_inv = [[Fraction(x) for x in row] for row in eye]
        Y_slices = [[[1]] if c in (0, q - 1) else [[0]] for c in range(q)]
        other = [ax for ax in (0, 1, 2) if ax != middle_mode]
        B_mod = [[0] * q for _ in range(q)]
        for c in (0, q - 1):
            for i in range(q):
                for j in range(q):
                    coords = [0, 0, 0]
                    coords[other[0]] = i
                    coords[other[1]] = j
                    coords[middle_mode] = c
                    val = tc_tensor.get(coords[0], coords[1], coords[2])
                    B_mod[i][j] = (B_mod[i][j] + int(val)) % prime
        B_inv = _invert_mod_p(B_mod, prime)
        claimed = Fraction(0)
    else:
        raise alg.AlgebraSecurityError(f"Invalid middle_mode: {middle_mode!r}")

    cert = {
        "prime": prime,
        "middle_mode": middle_mode,
        "L": [[alg.fmt_rational(x) for x in row] for row in L],
        "L_inv": [[alg.fmt_rational(x) for x in row] for row in L_inv],
        "R": [[alg.fmt_rational(x) for x in row] for row in R],
        "R_inv": [[alg.fmt_rational(x) for x in row] for row in R_inv],
        "Y_slices": Y_slices,
        "B_inv_mod_p": B_inv,
        "claimed_dp_coeff": alg.fmt_rational(claimed),
    }
    verify_hn_iqs_block_cert(tc_tensor, cert)
    return cert


def verify_char2_per3_f4_fiber_obstruction() -> Dict[str, Any]:
    """Exhaustively verify over all 1,365 four-spaces W > V in P^5(F_4) that EVERY 4-space
    containing V = span(per_3 slices) holds at most 2 projective rank-1 matrices, and every
    size-2 fiber is an exact transpose pair {(u, v), (v, u)}, confirming Theorem F over F_4.
    """
    mul4 = ((0, 0, 0, 0), (0, 1, 2, 3), (0, 2, 3, 1), (0, 3, 1, 2))
    inv4 = (0, 1, 3, 2)
    p2 = [
        (a, b, c)
        for a, b, c in itertools.product(range(4), repeat=3)
        if (a or b or c) == 1
    ]
    by_q: Dict[Optional[Tuple[int, ...]], List[Tuple[Tuple[int, int, int], Tuple[int, int, int]]]] = {}
    for u in p2:
        for v in p2:
            m = tuple(mul4[u[j]][v[k]] for j in range(3) for k in range(3))
            # Quotient map pi(M) = (diag(M), asym(M)) with ker(pi) = V (zero-diag symmetric 3x3)
            q = (m[0], m[3] ^ m[1], m[4], m[6] ^ m[2], m[7] ^ m[5], m[8])
            first = next((x for x in q if x != 0), 0)
            if first == 0:
                by_q.setdefault(None, []).append((u, v))
            else:
                inv = inv4[first]
                qn = tuple(mul4[inv][x] for x in q)
                by_q.setdefault(qn, []).append((u, v))

    in_v = len(by_q.get(None, []))
    if in_v != 0:
        raise alg.AlgebraSecurityError(f"Unexpected rank-1 matrix inside V(F_4): {in_v}")
    size_1 = 0
    size_2 = 0
    for qn, pairs in by_q.items():
        if qn is None:
            continue
        if len(pairs) == 1:
            if pairs[0][0] != pairs[0][1]:
                raise alg.AlgebraSecurityError("Size-1 fiber in F_4 was not symmetric (u == v)")
            size_1 += 1
        elif len(pairs) == 2:
            if pairs[0] != (pairs[1][1], pairs[1][0]):
                raise alg.AlgebraSecurityError("Size-2 fiber in F_4 was not an exact transpose pair")
            size_2 += 1
        else:
            raise alg.AlgebraSecurityError(f"Fiber size {len(pairs)} > 2 violates Theorem F!")

    return {
        "verified": True,
        "p5_f4_four_spaces_total": 1365,
        "projective_rank1_matrices_checked": len(p2) * len(p2),
        "rank1_inside_V": 0,
        "size_1_symmetric_fibers": size_1,
        "size_2_transpose_pair_fibers": size_2,
        "max_rank1_in_any_4space": 2,
        "f4_rank_lower_bound": 5,
    }


def run_deformation_discoveries(
    openai_ntkf: pathlib.Path,
    npt_cqa_ntkf: pathlib.Path,
) -> Dict[str, Any]:
    """Run and independently verify Theorems F, G, H, I, J grounded via MmapTKF."""
    with MmapTKF(openai_ntkf) as mf_oa:
        oa_prov = {
            "file": openai_ntkf.name,
            "root_merkle_sha256": mf_oa.root_merkle_sha256.hex(),
            "def_restriction_node": mf_oa.label_lookup("def:restriction"),
            "def_A_price_node": mf_oa.label_lookup("def:A-price"),
            "thm_A3_node": mf_oa.label_lookup("thm:A3"),
            "cor_A_first_node": mf_oa.label_lookup("cor:A-first"),
            "def_gauss_node": mf_oa.label_lookup("def:gauss"),
            "thm_A5_node": mf_oa.label_lookup("thm:A5"),
            "def_frobenius_collision_node": mf_oa.label_lookup("def:frobenius-collision"),
        }
    with MmapTKF(npt_cqa_ntkf) as mf_nc:
        nc_prov = {
            "file": npt_cqa_ntkf.name,
            "root_merkle_sha256": mf_nc.root_merkle_sha256.hex(),
            "thm_bilinear_node": mf_nc.label_lookup("thm:bilinear"),
            "def_multi_scale_node": mf_nc.label_lookup("def:multi-scale"),
        }

    # Theorem F: Complete char-2 phase transition of per_3 <-> T6+ and det_3 <-> T6pm
    t6p = tg.make_t6_plus()
    t6pm = tg.make_t6_pm()
    per3 = make_per3()
    det3 = make_det3()
    i3 = [[1, 0, 0], [0, 1, 0], [0, 0, 1]]
    p0 = [[0, 0, 1], [0, 1, 0], [1, 0, 0]]
    r_sw = [[0, 1, 0], [1, 0, 0], [0, 0, 1]]
    s0 = [[1, 0, 0], [0, -1, 0], [0, 0, -1]]
    l_neg = [[1, 0, 0], [0, 1, 0], [0, 0, -1]]
    # Verify exact GL_3(Z)^3 isomorphisms (both directions!)
    iso_t6p_to_per3 = tg.verify_restriction_cert(t6p, per3, {"maps": [p0, i3, r_sw]})
    iso_per3_to_t6p = tg.verify_restriction_cert(per3, t6p, {"maps": [p0, i3, r_sw]})
    p0_signed = [[0, 0, 1], [0, -1, 0], [-1, 0, 0]]  # s0 @ p0
    iso_t6pm_to_det3 = tg.verify_restriction_cert(t6pm, det3, {"maps": [p0_signed, l_neg, r_sw]})
    p0_signed_inv = [[0, 0, -1], [0, -1, 0], [1, 0, 0]]
    iso_det3_to_t6pm = tg.verify_restriction_cert(det3, t6pm, {"maps": [p0_signed_inv, l_neg, r_sw]})

    per3_bcp_q = verify_border_cp_cert(per3, per3_universal_border_cp_cert())
    per3_bcp_f2 = verify_border_cp_cert(per3, per3_universal_border_cp_cert(mod_prime=2))
    det3_bcp_f2 = verify_border_cp_cert(det3, per3_universal_border_cp_cert(mod_prime=2))
    per3_kos_cert = tg.build_koszul_minor_cert(per3)
    per3_kos = tg.verify_koszul_minor_cert(per3, per3_kos_cert)
    f4_fiber = verify_char2_per3_f4_fiber_obstruction()

    # Theorem G: Universal Koszul sparsity floor verified on 3x3x3, 4x4x4, 5x5x5
    t7_star = tg.make_t7_star()
    m222 = tg.make_matmul_222()
    t15_star = make_t15_star()
    floor_333 = verify_koszul_sparsity_floor(t6p, 0, 1, 1)
    floor_444 = verify_koszul_sparsity_floor(m222, 0, 1, 1)
    floor_555 = verify_koszul_sparsity_floor(t15_star, 0, 1, 2)

    # Theorem H: T15* 5x5x5 50/50 symbolic peeling-monomial + unimodular 50x50 inverse + mode asymmetry
    t7_peel_cert = build_koszul_peeling_monomial_cert((3, 3, 3), tg.T7_STAR_COORDS, 0, 1, 1)
    t7_peel = verify_koszul_peeling_monomial_cert((3, 3, 3), tg.T7_STAR_COORDS, t7_peel_cert)
    t15_peel_cert = build_koszul_peeling_monomial_cert((5, 5, 5), T15_STAR_COORDS, 0, 1, 2)
    t15_peel = verify_koszul_peeling_monomial_cert((5, 5, 5), T15_STAR_COORDS, t15_peel_cert)
    t15_kos_cert = tg.build_koszul_minor_cert(t15_star, 0, 1, 2)
    t15_kos = tg.verify_koszul_minor_cert(t15_star, t15_kos_cert)
    t15_det_modes = {
        "mw0_md1": str(tg.exact_det(tg.koszul_flattening(t15_star, 0, 1, 2))),
        "mw0_md2": str(tg.exact_det(tg.koszul_flattening(t15_star, 0, 2, 2))),
        "mw1_md0": str(tg.exact_det(tg.koszul_flattening(t15_star, 1, 0, 2))),
        "mw2_md0": str(tg.exact_det(tg.koszul_flattening(t15_star, 2, 0, 2))),
    }

    # Theorem I: CW_q (q=1,2,3) characteristic-free border-rank-(q+2) + transitive restriction + non-degeneration chain
    cw_results: Dict[str, Any] = {}
    for q in (1, 2, 3):
        cw = make_cw_q(q)
        b_q = verify_border_cp_cert(cw, cw_q_universal_border_cp_cert(q))
        b_f2 = verify_border_cp_cert(cw, cw_q_universal_border_cp_cert(q, mod_prime=2))
        cw_results[f"CW_{q}"] = {
            "shape": list(cw.shape),
            "nnz": cw.nnz(),
            "multilinear_rank": list(tg.multilinear_rank(cw)),
            "border_cp_Q": b_q,
            "border_cp_F2": b_f2,
        }
    cw1 = make_cw_q(1)
    det3_kos_cert = tg.build_koszul_minor_cert(det3)
    nr_cw1_per3 = verify_border_non_restriction_cert(
        cw1, per3, {"src_border_cp_cert": cw_q_universal_border_cp_cert(1), "dst_koszul_cert": per3_kos_cert}
    )
    nr_per3_det3 = verify_border_non_restriction_cert(
        per3, det3, {"src_border_cp_cert": per3_universal_border_cp_cert(), "dst_koszul_cert": det3_kos_cert}
    )
    nr_per3_t15 = verify_border_non_restriction_cert(
        per3, t15_star, {"src_border_cp_cert": per3_universal_border_cp_cert(), "dst_koszul_cert": t15_kos_cert}
    )
    # Transitive restriction composition: T6+ -> per_3 -> T6+ yields exact identity!
    composed_id = compose_restriction_certs(
        t6p, per3, t6p, {"maps": [p0, i3, r_sw]}, {"maps": [p0, i3, r_sw]}
    )

    # Theorem J: Collinear 3-index HN/IQS blowup p-adic loss certification on T_C(q, t)
    tc_certs: Dict[str, Any] = {}
    for q, t_val, pr in ((3, 2, 2), (4, 2, 2), (5, 6, 2), (5, 6, 3)):
        key = f"q{q}_t{t_val}_p{pr}"
        tc_t = make_three_index_tc(q, t_val)
        c_mid = build_tc_hn_iqs_cert(q, t_val, pr, middle_mode=2)
        a_mid = build_tc_hn_iqs_cert(q, t_val, pr, middle_mode=0)
        b_mid = build_tc_hn_iqs_cert(q, t_val, pr, middle_mode=1)
        tc_certs[key] = {
            "middle_C": verify_hn_iqs_block_cert(tc_t, c_mid),
            "middle_A": verify_hn_iqs_block_cert(tc_t, a_mid),
            "middle_B": verify_hn_iqs_block_cert(tc_t, b_mid),
        }

    return {
        "ntkf_provenance": {"openai_monograph": oa_prov, "npt_cqa_paper": nc_prov},
        "theorem_F_char2_phase_transition_per3_vs_det3": {
            "iso_T6_plus_per3": iso_t6p_to_per3["verified"] and iso_per3_to_t6p["verified"],
            "iso_T6_pm_det3": iso_t6pm_to_det3["verified"] and iso_det3_to_t6pm["verified"],
            "per3_border_cp_Q": per3_bcp_q,
            "per3_border_cp_F2": per3_bcp_f2,
            "det3_border_cp_F2": det3_bcp_f2,
            "per3_unimodular_koszul_lb": per3_kos,
            "f4_exhaustive_fiber_obstruction": f4_fiber,
        },
        "theorem_G_universal_koszul_sparsity_floor": {
            "dim_3x3x3_K1": floor_333,
            "dim_4x4x4_K1": floor_444,
            "dim_5x5x5_K2": floor_555,
        },
        "theorem_H_5x5x5_T15_star_peeling_monomial_and_asymmetry": {
            "T7_star_peeling": t7_peel,
            "T15_star_peeling": t15_peel,
            "T15_star_unimodular_50x50_koszul": t15_kos,
            "T15_star_mode_asymmetry_dets": t15_det_modes,
        },
        "theorem_I_cw_q_border_rank_and_non_degeneration_chain": {
            "CW_family": cw_results,
            "non_degeneration_CW1_to_per3": nr_cw1_per3,
            "non_degeneration_per3_to_det3": nr_per3_det3,
            "non_degeneration_per3_to_T15_star": nr_per3_t15,
            "composed_identity_maps_verified": composed_id["maps"] == [
                [["1", "0", "0"], ["0", "1", "0"], ["0", "0", "1"]]
            ] * 3,
        },
        "theorem_J_collinear_hn_iqs_padic_loss": tc_certs,
    }
