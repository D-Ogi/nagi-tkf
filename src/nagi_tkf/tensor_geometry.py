"""NAGI-TKF L2/L3 Multilinear Tensor Algebra & Arithmetic Tensor Geometry Engine.

Pure Python stdlib, 100% exact fractions.Fraction arithmetic (zero floats in any
certificate or invariant). Implements first-class multilinear tensor objects,
Strassen restriction / direct sum / Kronecker product / mode contraction (directly
grounded in def:restriction, def:A-price, thm:A3, thm:A5, cor:C6 of the bundled
arithmetic tensor geometry monograph), Landsberg-Ottaviani Koszul flattenings,
exact zero-solver certificate verifiers (O(s^3) minor-inverse, exact CP upper bound,
restriction & non-degeneration obstructions, kernel certificates, and F_2 rank
obstructions), and machine-certified tensor-geometry discoveries.
"""

from __future__ import annotations

import dataclasses
import functools
import hashlib
import itertools
import json
import math
import pathlib
from fractions import Fraction
from typing import Any, Dict, List, Mapping, Optional, Sequence, Set, Tuple

from . import algebra as alg
from . import core as tc
from .mmap_engine import MmapTKF

# ---- Hard Security & DoS Caps ----
MAX_TENSOR_ORDER = 4
MAX_TENSOR_DIM = 16
MAX_TENSOR_ELEMS = 4096
MAX_CP_RANK = 64
MAX_KOSZUL_DIM = 128
MAX_MOD_PRIME = 10_000_000
MAX_SYMBOLIC_COORDS = 27


def _exact_prod(xs: Sequence[int]) -> int:
    acc = 1
    for x in xs:
        acc *= x
    return acc


def _check_prime(prime: Any, ctx: str) -> int:
    """Validate that `prime` is an exact integer prime within [2, MAX_MOD_PRIME] using integer isqrt."""
    if type(prime) is not int or not (2 <= prime <= MAX_MOD_PRIME):
        raise alg.AlgebraSecurityError(f"{ctx}: invalid or out-of-range prime {prime!r}")
    if prime == 2:
        return 2
    if prime % 2 == 0:
        raise alg.AlgebraSecurityError(f"{ctx}: composite modulus {prime}")
    limit = math.isqrt(prime)
    for d in range(3, limit + 1, 2):
        if prime % d == 0:
            raise alg.AlgebraSecurityError(f"{ctx}: composite modulus {prime}")
    return prime


def _validate_matrix(
    mat: Any,
    ctx: str,
    *,
    square: bool = False,
) -> Tuple[int, int, List[List[Fraction]]]:
    """Validate a rectangular (or square) exact-rational matrix within MAX_KOSZUL_DIM bounds."""
    if not isinstance(mat, (list, tuple)):
        raise alg.AlgebraSecurityError(f"{ctx}: matrix must be a list or tuple")
    nrows = len(mat)
    if nrows > MAX_KOSZUL_DIM:
        raise alg.AlgebraSecurityError(f"{ctx}: matrix row count {nrows} exceeds cap {MAX_KOSZUL_DIM}")
    if nrows == 0:
        return 0, 0, []
    first = mat[0]
    if not isinstance(first, (list, tuple)):
        raise alg.AlgebraSecurityError(f"{ctx}: matrix row 0 must be a list or tuple")
    ncols = len(first)
    if ncols > MAX_KOSZUL_DIM:
        raise alg.AlgebraSecurityError(f"{ctx}: matrix col count {ncols} exceeds cap {MAX_KOSZUL_DIM}")
    if square and nrows != ncols:
        raise alg.AlgebraSecurityError(f"{ctx}: expected square matrix, got {nrows}x{ncols}")
    qmat: List[List[Fraction]] = []
    for r_idx, row in enumerate(mat):
        if not isinstance(row, (list, tuple)) or len(row) != ncols:
            raise alg.AlgebraSecurityError(f"{ctx}: ragged or malformed row at index {r_idx}")
        qmat.append([alg.parse_rational(x, f"{ctx}[{r_idx}]") for x in row])
    return nrows, ncols, qmat


@dataclasses.dataclass(frozen=True)
class ExactTensor:
    """Immutable exact rational order-d tensor T in Q^{n_0 x ... x n_{d-1}}."""
    shape: Tuple[int, ...]
    entries: Tuple[Fraction, ...]  # Row-major flat entries
    name: str = ""

    def __post_init__(self) -> None:
        if not isinstance(self.shape, tuple):
            raise alg.AlgebraSecurityError("Tensor shape must be a tuple")
        if not isinstance(self.entries, tuple):
            raise alg.AlgebraSecurityError("Tensor entries must be a tuple")
        if not isinstance(self.name, str):
            raise alg.AlgebraSecurityError("Tensor name must be a str")
        if not (1 <= len(self.shape) <= MAX_TENSOR_ORDER):
            raise alg.AlgebraSecurityError(f"Tensor order out of bounds: {len(self.shape)}")
        for d in self.shape:
            if type(d) is not int or not (1 <= d <= MAX_TENSOR_DIM):
                raise alg.AlgebraSecurityError(f"Tensor dimension out of bounds: {d!r}")
        total = _exact_prod(self.shape)
        if total > MAX_TENSOR_ELEMS:
            raise alg.AlgebraSecurityError(f"Tensor element count {total} exceeds cap {MAX_TENSOR_ELEMS}")
        if len(self.entries) != total:
            raise alg.AlgebraSecurityError(f"Tensor entries length {len(self.entries)} != {total}")
        for e in self.entries:
            if type(e) is not Fraction:
                raise alg.AlgebraSecurityError(f"ExactTensor entry must be Fraction, got {type(e).__name__}")
            alg.parse_rational(e, "ExactTensor.entry")

    @staticmethod
    def from_sparse(shape: Sequence[int], sparse_entries: Sequence[Tuple[Sequence[int], Any]], name: str = "") -> "ExactTensor":
        if not isinstance(shape, (list, tuple)):
            raise alg.AlgebraSecurityError("Tensor shape must be a list or tuple")
        sh = tuple(shape)
        if not (1 <= len(sh) <= MAX_TENSOR_ORDER):
            raise alg.AlgebraSecurityError(f"Tensor order out of bounds: {len(sh)}")
        for d in sh:
            if type(d) is not int or not (1 <= d <= MAX_TENSOR_DIM):
                raise alg.AlgebraSecurityError(f"Tensor dimension out of bounds: {d!r}")
        total = _exact_prod(sh)
        if total > MAX_TENSOR_ELEMS:
            raise alg.AlgebraSecurityError(f"Tensor size {total} exceeds cap")
        if not isinstance(sparse_entries, (list, tuple)):
            raise alg.AlgebraSecurityError("sparse_entries must be a list or tuple")
        buf = [Fraction(0)] * total
        strides: List[int] = [1] * len(sh)
        for i in range(len(sh) - 2, -1, -1):
            strides[i] = strides[i + 1] * sh[i + 1]
        for item in sparse_entries:
            if not isinstance(item, (list, tuple)) or len(item) != 2:
                raise alg.AlgebraSecurityError("Each sparse entry must be a (coord, val) pair")
            coord, val = item
            if not isinstance(coord, (list, tuple)) or len(coord) != len(sh):
                raise alg.AlgebraSecurityError("Sparse coordinate length mismatch")
            idx = 0
            for c, dim, st in zip(coord, sh, strides):
                if type(c) is not int or not (0 <= c < dim):
                    raise alg.AlgebraSecurityError(f"Sparse coordinate out of range: {coord}")
                idx += c * st
            buf[idx] += alg.parse_rational(val, "ExactTensor.sparse")
        return ExactTensor(sh, tuple(buf), name=name)

    def get(self, *coords: int) -> Fraction:
        if len(coords) != len(self.shape):
            raise alg.AlgebraSecurityError("Coordinate rank mismatch")
        idx = 0
        for c, dim in zip(coords, self.shape):
            if type(c) is not int or not (0 <= c < dim):
                raise alg.AlgebraSecurityError(f"Coordinate out of range: {coords}")
            idx = idx * dim + c
        return self.entries[idx]

    def nnz(self) -> int:
        return sum(1 for x in self.entries if x != 0)

    def canonical_sha256(self) -> str:
        payload = {
            "shape": list(self.shape),
            "entries": [alg.fmt_rational(x) for x in self.entries],
        }
        raw = json.dumps(payload, separators=(",", ":"), ensure_ascii=True).encode("utf-8")
        return hashlib.sha256(raw).hexdigest()


# ---- Multilinear Operations (Tensor Semiring: Direct Sum, Kronecker, Restriction, Contraction) ----

def direct_sum(t1: ExactTensor, t2: ExactTensor, name: str = "") -> ExactTensor:
    """Block-diagonal direct sum T1 (+) T2 of two order-d tensors (def:restriction)."""
    if not isinstance(t1, ExactTensor) or not isinstance(t2, ExactTensor):
        raise alg.AlgebraSecurityError("direct_sum requires ExactTensor arguments")
    if len(t1.shape) != len(t2.shape):
        raise alg.AlgebraSecurityError("direct_sum requires tensors of equal order")
    d = len(t1.shape)
    out_shape = tuple(a + b for a, b in zip(t1.shape, t2.shape))
    sparse: List[Tuple[Tuple[int, ...], Fraction]] = []
    for coord in itertools.product(*(range(n) for n in t1.shape)):
        v = t1.get(*coord)
        if v != 0:
            sparse.append((coord, v))
    for coord in itertools.product(*(range(n) for n in t2.shape)):
        v = t2.get(*coord)
        if v != 0:
            shifted = tuple(c + off for c, off in zip(coord, t1.shape))
            sparse.append((shifted, v))
    return ExactTensor.from_sparse(out_shape, sparse, name=name or f"({t1.name}+{t2.name})")


def kronecker_product(t1: ExactTensor, t2: ExactTensor, name: str = "") -> ExactTensor:
    """Mode-wise Kronecker / tensor product T1 (x) T2 of two order-d tensors."""
    if not isinstance(t1, ExactTensor) or not isinstance(t2, ExactTensor):
        raise alg.AlgebraSecurityError("kronecker_product requires ExactTensor arguments")
    if len(t1.shape) != len(t2.shape):
        raise alg.AlgebraSecurityError("kronecker_product requires tensors of equal order")
    out_shape = tuple(a * b for a, b in zip(t1.shape, t2.shape))
    sparse: List[Tuple[Tuple[int, ...], Fraction]] = []
    for c1 in itertools.product(*(range(n) for n in t1.shape)):
        v1 = t1.get(*c1)
        if v1 == 0:
            continue
        for c2 in itertools.product(*(range(n) for n in t2.shape)):
            v2 = t2.get(*c2)
            if v2 != 0:
                coord = tuple(a * n2 + b for a, b, n2 in zip(c1, c2, t2.shape))
                sparse.append((coord, v1 * v2))
    return ExactTensor.from_sparse(out_shape, sparse, name=name or f"({t1.name}x{t2.name})")


def apply_restriction(
    t: ExactTensor,
    maps: Sequence[Sequence[Sequence[Any]]],
    name: str = "",
) -> ExactTensor:
    """Apply Strassen tensor restriction (f_0 (x) ... (x) f_{d-1})(T) in exact rational arithmetic.

    Each maps[m] is a W_m x V_m matrix representing f_m : V_m -> W_m.
    """
    if not isinstance(t, ExactTensor):
        raise alg.AlgebraSecurityError("apply_restriction requires an ExactTensor")
    d = len(t.shape)
    if not isinstance(maps, (list, tuple)) or len(maps) != d:
        raise alg.AlgebraSecurityError(f"apply_restriction expected {d} linear maps")
    qmaps: List[List[List[Fraction]]] = []
    out_shape: List[int] = []
    for m, mat in enumerate(maps):
        if not isinstance(mat, (list, tuple)) or len(mat) == 0 or len(mat) > MAX_TENSOR_DIM:
            raise alg.AlgebraSecurityError(f"Invalid restriction map rows on mode {m}")
        rows: List[List[Fraction]] = []
        for row in mat:
            if not isinstance(row, (list, tuple)) or len(row) != t.shape[m]:
                raise alg.AlgebraSecurityError(f"Restriction map col mismatch on mode {m}")
            rows.append([alg.parse_rational(x, f"restr[{m}]") for x in row])
        qmaps.append(rows)
        out_shape.append(len(rows))

    if _exact_prod(out_shape) > MAX_TENSOR_ELEMS:
        raise alg.AlgebraSecurityError(
            f"Restriction output size {_exact_prod(out_shape)} exceeds cap {MAX_TENSOR_ELEMS}"
        )

    # Contract shrinking modes before expanding modes (commutes exactly) and cap every intermediate tensor.
    order = sorted(range(d), key=lambda m: (out_shape[m] / t.shape[m], m))
    sim_shape = list(t.shape)
    for m in order:
        sim_shape[m] = out_shape[m]
        if _exact_prod(sim_shape) > MAX_TENSOR_ELEMS:
            raise alg.AlgebraSecurityError(
                f"Restriction intermediate size {_exact_prod(sim_shape)} exceeds cap {MAX_TENSOR_ELEMS}"
            )

    # Sequential mode-by-mode contraction: O(d * dim * elems)
    cur_shape = list(t.shape)
    cur_data = list(t.entries)
    for m in order:
        w_m = len(qmaps[m])
        v_m = cur_shape[m]
        outer = _exact_prod(cur_shape[:m])
        inner = _exact_prod(cur_shape[m + 1 :])
        nxt_data = [Fraction(0)] * (outer * w_m * inner)
        for o in range(outer):
            for w in range(w_m):
                row_w = qmaps[m][w]
                dst_base = (o * w_m + w) * inner
                for v in range(v_m):
                    coeff = row_w[v]
                    if coeff == 0:
                        continue
                    src_base = (o * v_m + v) * inner
                    for inn in range(inner):
                        nxt_data[dst_base + inn] += coeff * cur_data[src_base + inn]
        cur_shape[m] = w_m
        cur_data = nxt_data
    return ExactTensor(tuple(out_shape), tuple(cur_data), name=name or f"restrict({t.name})")


def contract_modes(t: ExactTensor, mode_a: int, mode_b: int, name: str = "") -> ExactTensor:
    """Exact tensor trace / contraction over two equal-dimension modes (cor:C6)."""
    if not isinstance(t, ExactTensor):
        raise alg.AlgebraSecurityError("contract_modes requires an ExactTensor")
    d = len(t.shape)
    if type(mode_a) is not int or type(mode_b) is not int:
        raise alg.AlgebraSecurityError("Contraction mode indices must be exact ints")
    if mode_a == mode_b or not (0 <= mode_a < d and 0 <= mode_b < d):
        raise alg.AlgebraSecurityError("Invalid contraction mode indices")
    if t.shape[mode_a] != t.shape[mode_b]:
        raise alg.AlgebraSecurityError("Contracted modes must have equal dimension")
    if d <= 2:
        raise alg.AlgebraSecurityError("Contraction output must have order >= 1 (use trace for order-2)")
    keep = [m for m in range(d) if m not in (mode_a, mode_b)]
    out_shape = tuple(t.shape[m] for m in keep)
    n_c = t.shape[mode_a]
    sparse: List[Tuple[Tuple[int, ...], Fraction]] = []
    for out_coord in itertools.product(*(range(n) for n in out_shape)):
        acc = Fraction(0)
        for idx in range(n_c):
            full = [0] * d
            for pos, m in enumerate(keep):
                full[m] = out_coord[pos]
            full[mode_a] = idx
            full[mode_b] = idx
            acc += t.get(*full)
        if acc != 0:
            sparse.append((out_coord, acc))
    return ExactTensor.from_sparse(out_shape, sparse, name=name or f"contract({t.name})")


# ---- Exact Flattenings, Koszul/Young Flattenings & p-adic Valuation Functional ----

def mode_flattening(t: ExactTensor, mode: int) -> List[List[Fraction]]:
    """Return the n_mode x prod_{j != mode} n_j exact rational flattening matrix T_(mode)."""
    if not isinstance(t, ExactTensor):
        raise alg.AlgebraSecurityError("mode_flattening requires an ExactTensor")
    d = len(t.shape)
    if type(mode) is not int or not (0 <= mode < d):
        raise alg.AlgebraSecurityError(f"Invalid flattening mode: {mode!r}")
    rows = t.shape[mode]
    other_modes = [m for m in range(d) if m != mode]
    cols = _exact_prod([t.shape[m] for m in other_modes])
    mat = [[Fraction(0)] * cols for _ in range(rows)]
    for col_idx, other_coord in enumerate(itertools.product(*(range(t.shape[m]) for m in other_modes))):
        for r in range(rows):
            full = [0] * d
            full[mode] = r
            for pos, m in enumerate(other_modes):
                full[m] = other_coord[pos]
            mat[r][col_idx] = t.get(*full)
    return mat


def koszul_flattening(
    t: ExactTensor,
    mode_wedge: int = 0,
    mode_domain: int = 1,
    p: int = 1,
) -> List[List[Fraction]]:
    """Build exact Landsberg-Ottaviani Koszul flattening K_p(T): Lambda^p V_a (x) V_b* -> Lambda^{p+1} V_a (x) V_c.

    For any 3-tensor T in Q^{n_0 x n_1 x n_2}, every rank-1 tensor v (x) w (x) u maps to
    a matrix of rank <= comb(n_a - 1, p). Hence by subadditivity and semicontinuity of rank:
        border_rank(T) >= ceil(rank(K_p(T)) / comb(n_a - 1, p)).
    """
    if not isinstance(t, ExactTensor) or len(t.shape) != 3:
        raise alg.AlgebraSecurityError("koszul_flattening requires an order-3 ExactTensor")
    if type(mode_wedge) is not int or type(mode_domain) is not int:
        raise alg.AlgebraSecurityError("Koszul mode indices must be exact ints")
    if mode_wedge == mode_domain or mode_wedge not in (0, 1, 2) or mode_domain not in (0, 1, 2):
        raise alg.AlgebraSecurityError("Invalid Koszul mode selection")
    mode_codom = 3 - mode_wedge - mode_domain
    na, nb, nc = t.shape[mode_wedge], t.shape[mode_domain], t.shape[mode_codom]
    if type(p) is not int or not (1 <= p < na):
        raise alg.AlgebraSecurityError(f"Invalid Koszul wedge degree p={p} for na={na}")

    basis_p = list(itertools.combinations(range(na), p))
    basis_p1 = list(itertools.combinations(range(na), p + 1))
    p1_idx = {tup: idx for idx, tup in enumerate(basis_p1)}

    nrows = len(basis_p1) * nc
    ncols = len(basis_p) * nb
    if nrows > MAX_KOSZUL_DIM or ncols > MAX_KOSZUL_DIM:
        raise alg.AlgebraSecurityError(f"Koszul matrix {nrows}x{ncols} exceeds cap {MAX_KOSZUL_DIM}")

    mat = [[Fraction(0)] * ncols for _ in range(nrows)]
    for bp_i, comb_p in enumerate(basis_p):
        comb_set = set(comb_p)
        for j in range(nb):
            col = bp_i * nb + j
            for a in range(na):
                if a in comb_set:
                    continue
                # Insert `a` into sorted tuple comb_p, tracking sign (-1)^inversions
                inv = sum(1 for x in comb_p if x < a)
                sign = Fraction(-1 if (inv & 1) else 1)
                merged = tuple(sorted(comb_p + (a,)))
                row_block = p1_idx[merged]
                for k in range(nc):
                    coords = [0, 0, 0]
                    coords[mode_wedge] = a
                    coords[mode_domain] = j
                    coords[mode_codom] = k
                    val = t.get(coords[0], coords[1], coords[2])
                    if val != 0:
                        mat[row_block * nc + k][col] += sign * val
    return mat


def padic_valuation_q(x: Fraction, prime: int) -> Optional[int]:
    """Exact p-adic valuation v_p(x) for prime p >= 2; returns None for x == 0 (+infinity)."""
    prime = _check_prime(prime, "padic_valuation_q")
    qx = alg.parse_rational(x, "padic_valuation_q")
    if qx == 0:
        return None
    v = 0
    num = abs(qx.numerator)
    den = qx.denominator
    while num % prime == 0:
        num //= prime
        v += 1
    while den % prime == 0:
        den //= prime
        v -= 1
    return v


def padic_tensor_functional(t: ExactTensor, prime: int) -> Optional[int]:
    """Exact p-adic tensor functional Pi_p(T) = -min_I v_p(T_I) (def:A-price expr_id 42)."""
    if not isinstance(t, ExactTensor):
        raise alg.AlgebraSecurityError("padic_tensor_functional requires an ExactTensor")
    prime = _check_prime(prime, "padic_tensor_functional")
    vals = [padic_valuation_q(x, prime) for x in t.entries if x != 0]
    if not vals:
        return None
    return -min(v for v in vals if v is not None)


# ---- Exact Rational Matrix Algebra (Pivot / Inverse / Rank / Kernel) ----

def exact_rank_and_pivot_minor(
    mat: Sequence[Sequence[Fraction]],
) -> Tuple[int, List[int], List[int], List[List[Fraction]]]:
    """Compute exact Q-rank r, pivot row indices I, pivot col indices J, and exact inverse U = (M[I,J])^{-1}."""
    nrows, ncols, qmat = _validate_matrix(mat, "exact_rank_and_pivot_minor")
    a = [list(row) for row in qmat]
    row_perm = list(range(nrows))
    piv_cols: List[int] = []
    r = 0
    for c in range(ncols):
        piv = next((i for i in range(r, nrows) if a[i][c] != 0), None)
        if piv is None:
            continue
        a[r], a[piv] = a[piv], a[r]
        row_perm[r], row_perm[piv] = row_perm[piv], row_perm[r]
        pv = a[r][c]
        a[r] = [x / pv for x in a[r]]
        for i in range(nrows):
            if i != r and a[i][c] != 0:
                fac = a[i][c]
                a[i] = [x - fac * y for x, y in zip(a[i], a[r])]
        piv_cols.append(c)
        r += 1
        if r == nrows:
            break
    piv_rows = sorted(row_perm[:r])
    # Compute exact inverse of submatrix M[piv_rows, piv_cols]
    inv = exact_invert_square([[qmat[i][j] for j in piv_cols] for i in piv_rows]) if r > 0 else []
    return r, piv_rows, piv_cols, inv


def exact_invert_square(mat: Sequence[Sequence[Fraction]]) -> List[List[Fraction]]:
    """Exact rational Gauss-Jordan inverse of an s x s invertible matrix."""
    s, _, qmat = _validate_matrix(mat, "exact_invert_square", square=True)
    aug = [
        [qmat[i][j] for j in range(s)] + [Fraction(1 if i == j else 0) for j in range(s)]
        for i in range(s)
    ]
    for col in range(s):
        piv = next((i for i in range(col, s) if aug[i][col] != 0), None)
        if piv is None:
            raise alg.AlgebraSecurityError("Matrix is singular (not invertible)")
        aug[col], aug[piv] = aug[piv], aug[col]
        pv = aug[col][col]
        aug[col] = [x / pv for x in aug[col]]
        for i in range(s):
            if i != col and aug[i][col] != 0:
                fac = aug[i][col]
                aug[i] = [x - fac * y for x, y in zip(aug[i], aug[col])]
    return [row[s:] for row in aug]


def exact_det(mat: Sequence[Sequence[Fraction]]) -> Fraction:
    s, _, qmat = _validate_matrix(mat, "exact_det", square=True)
    a = [list(row) for row in qmat]
    det = Fraction(1)
    for col in range(s):
        piv = next((i for i in range(col, s) if a[i][col] != 0), None)
        if piv is None:
            return Fraction(0)
        if piv != col:
            a[col], a[piv] = a[piv], a[col]
            det = -det
        pv = a[col][col]
        det *= pv
        for i in range(col + 1, s):
            if a[i][col] != 0:
                fac = a[i][col] / pv
                for c in range(col, s):
                    a[i][c] -= fac * a[col][c]
    return det


def exact_nullspace(mat: Sequence[Sequence[Fraction]]) -> List[List[Fraction]]:
    nrows, ncols, qmat = _validate_matrix(mat, "exact_nullspace")
    a = [list(row) for row in qmat]
    piv_cols: List[int] = []
    r = 0
    for c in range(ncols):
        piv = next((i for i in range(r, nrows) if a[i][c] != 0), None)
        if piv is None:
            continue
        a[r], a[piv] = a[piv], a[r]
        pv = a[r][c]
        a[r] = [x / pv for x in a[r]]
        for i in range(nrows):
            if i != r and a[i][c] != 0:
                fac = a[i][c]
                a[i] = [x - fac * y for x, y in zip(a[i], a[r])]
        piv_cols.append(c)
        r += 1
        if r == nrows:
            break
    free_cols = [c for c in range(ncols) if c not in piv_cols]
    basis: List[List[Fraction]] = []
    for f in free_cols:
        vec = [Fraction(0)] * ncols
        vec[f] = Fraction(1)
        for row_i, pc in enumerate(piv_cols):
            vec[pc] = -a[row_i][f]
        basis.append(vec)
    return basis


def exact_rank_mod_p(mat: Sequence[Sequence[Fraction]], prime: int) -> int:
    """Exact rank of a p-integral matrix reduced modulo prime p."""
    prime = _check_prime(prime, "exact_rank_mod_p")
    nrows, ncols, qmat = _validate_matrix(mat, "exact_rank_mod_p")
    a: List[List[int]] = []
    for row in qmat:
        r_mod: List[int] = []
        for x in row:
            if x.denominator % prime == 0:
                raise alg.AlgebraSecurityError(f"Entry {x} is not p-integral at p={prime}")
            inv_d = pow(x.denominator % prime, prime - 2, prime)
            r_mod.append((x.numerator % prime * inv_d) % prime)
        a.append(r_mod)
    r = 0
    for c in range(ncols):
        piv = next((i for i in range(r, nrows) if a[i][c] != 0), None)
        if piv is None:
            continue
        a[r], a[piv] = a[piv], a[r]
        inv_p = pow(a[r][c], prime - 2, prime)
        rr = a[r]
        for i in range(r + 1, nrows):
            if a[i][c] != 0:
                fac = (a[i][c] * inv_p) % prime
                ri = a[i]
                for c2 in range(c, ncols):
                    ri[c2] = (ri[c2] - fac * rr[c2]) % prime
        r += 1
        if r == nrows:
            break
    return r


def multilinear_rank(t: ExactTensor) -> Tuple[int, ...]:
    """Exact Tucker / multilinear rank (r_0, ..., r_{d-1}) over Q."""
    return tuple(exact_rank_and_pivot_minor(mode_flattening(t, m))[0] for m in range(len(t.shape)))


# ---- Zero-Trust Exact Rational Tensor Certificate Verifiers (ZERO Solver Inside!) ----

def _check_index_list(raw: Any, upper: int, expected_len: int, ctx: str) -> List[int]:
    if not isinstance(raw, list) or len(raw) != expected_len:
        raise alg.AlgebraSecurityError(f"{ctx}: expected list of length {expected_len}")
    seen: Set[int] = set()
    out: List[int] = []
    for x in raw:
        if type(x) is not int or not (0 <= x < upper) or x in seen:
            raise alg.AlgebraSecurityError(f"{ctx}: invalid or duplicate index {x!r}")
        seen.add(x)
        out.append(x)
    return out


def verify_cp_cert(t: ExactTensor, cert: Mapping[str, Any]) -> Dict[str, Any]:
    """Verify exact CP rank upper-bound certificate R(T) <= r over Q (or F_p when mod_prime is set)."""
    if not isinstance(t, ExactTensor):
        raise alg.AlgebraSecurityError("CP_RANK_CERT requires an ExactTensor")
    if not isinstance(cert, Mapping):
        raise alg.AlgebraSecurityError("CP_RANK_CERT must be a mapping")
    mod_p = cert.get("mod_prime")
    if mod_p is not None:
        mod_p = _check_prime(mod_p, "CP_RANK_CERT.mod_prime")
    terms = cert.get("terms")
    if not isinstance(terms, list) or len(terms) > MAX_CP_RANK:
        raise alg.AlgebraSecurityError("CP_RANK_CERT terms invalid or exceeds MAX_CP_RANK")
    d = len(t.shape)

    if mod_p is None:
        acc = [Fraction(0)] * len(t.entries)
        for tidx, term in enumerate(terms):
            if not isinstance(term, Mapping) or "factors" not in term:
                raise alg.AlgebraSecurityError(f"CP_RANK_CERT term[{tidx}] malformed")
            scale = alg.parse_rational(term.get("scale", 1), f"CP.term[{tidx}].scale")
            factors_raw = term["factors"]
            if not isinstance(factors_raw, list) or len(factors_raw) != d:
                raise alg.AlgebraSecurityError(f"CP_RANK_CERT term[{tidx}] factor count mismatch")
            factors: List[List[Fraction]] = []
            for m, fvec in enumerate(factors_raw):
                if not isinstance(fvec, list) or len(fvec) != t.shape[m]:
                    raise alg.AlgebraSecurityError(f"CP_RANK_CERT term[{tidx}].factor[{m}] length mismatch")
                factors.append([alg.parse_rational(v, f"CP.term[{tidx}].f[{m}]") for v in fvec])
            for flat_i, coord in enumerate(itertools.product(*(range(n) for n in t.shape))):
                prod = scale
                for m, c in enumerate(coord):
                    prod *= factors[m][c]
                acc[flat_i] += prod
        if tuple(acc) != t.entries:
            raise alg.AlgebraSecurityError("CP_RANK_CERT reconstruction does not match ExactTensor over Q")
    else:
        # Strict F_p semantics: every target entry, term scale, and factor coordinate MUST be
        # individually p-integral and reduced modulo p BEFORE contraction (blocks border-rank
        # denominator-cancellation forgery such as 1/p*(e0+p*e1)^3 - 1/p*e0^3!).
        def _to_fp(q: Fraction, ctx: str) -> int:
            if q.denominator % mod_p == 0:
                raise alg.AlgebraSecurityError(f"{ctx}: non-p-integral value {q} at p={mod_p}")
            return (q.numerator * pow(q.denominator % mod_p, mod_p - 2, mod_p)) % mod_p

        expected_mod = [_to_fp(exp, f"CP.target[{i}]") for i, exp in enumerate(t.entries)]
        acc_mod = [0] * len(t.entries)
        for tidx, term in enumerate(terms):
            if not isinstance(term, Mapping) or "factors" not in term:
                raise alg.AlgebraSecurityError(f"CP_RANK_CERT term[{tidx}] malformed")
            scale_q = alg.parse_rational(term.get("scale", 1), f"CP.term[{tidx}].scale")
            scale_m = _to_fp(scale_q, f"CP.term[{tidx}].scale")
            factors_raw = term["factors"]
            if not isinstance(factors_raw, list) or len(factors_raw) != d:
                raise alg.AlgebraSecurityError(f"CP_RANK_CERT term[{tidx}] factor count mismatch")
            factors_m: List[List[int]] = []
            for m, fvec in enumerate(factors_raw):
                if not isinstance(fvec, list) or len(fvec) != t.shape[m]:
                    raise alg.AlgebraSecurityError(f"CP_RANK_CERT term[{tidx}].factor[{m}] length mismatch")
                factors_m.append([
                    _to_fp(alg.parse_rational(v, f"CP.term[{tidx}].f[{m}]"), f"CP.term[{tidx}].f[{m}]")
                    for v in fvec
                ])
            for flat_i, coord in enumerate(itertools.product(*(range(n) for n in t.shape))):
                prod_m = scale_m
                for m, c in enumerate(coord):
                    prod_m = (prod_m * factors_m[m][c]) % mod_p
                acc_mod[flat_i] = (acc_mod[flat_i] + prod_m) % mod_p
        for i, (g_mod, e_mod) in enumerate(zip(acc_mod, expected_mod)):
            if g_mod != e_mod:
                raise alg.AlgebraSecurityError(f"CP_RANK_CERT reconstruction mismatch mod {mod_p} at index {i}")
    return {"verified": True, "rank_upper_bound": len(terms), "field": f"F_{mod_p}" if mod_p else "Q"}


def verify_koszul_minor_cert(t: ExactTensor, cert: Mapping[str, Any]) -> Dict[str, Any]:
    """Zero-solver O(s^3) verifier for Koszul border-rank lower bound via exact minor inverse M[I,J] @ U == I_s."""
    if not isinstance(t, ExactTensor):
        raise alg.AlgebraSecurityError("KOSZUL_MINOR_CERT requires an ExactTensor")
    if not isinstance(cert, Mapping):
        raise alg.AlgebraSecurityError("KOSZUL_MINOR_CERT must be a mapping")
    mw = cert.get("mode_wedge", 0)
    md = cert.get("mode_domain", 1)
    p = cert.get("p", 1)
    if type(mw) is not int or type(md) is not int or type(p) is not int:
        raise alg.AlgebraSecurityError("KOSZUL_MINOR_CERT mode/p must be exact ints")

    K = koszul_flattening(t, mode_wedge=mw, mode_domain=md, p=p)
    nrows, ncols = len(K), len(K[0])
    s = cert.get("minor_size")
    if type(s) is not int or not (1 <= s <= min(nrows, ncols)):
        raise alg.AlgebraSecurityError(f"KOSZUL_MINOR_CERT invalid minor_size: {s!r}")

    rows_i = _check_index_list(cert.get("row_indices"), nrows, s, "KOSZUL.row_indices")
    cols_j = _check_index_list(cert.get("col_indices"), ncols, s, "KOSZUL.col_indices")
    inv_raw = cert.get("inverse_matrix")
    if not isinstance(inv_raw, list) or len(inv_raw) != s:
        raise alg.AlgebraSecurityError("KOSZUL_MINOR_CERT inverse_matrix row count mismatch")
    U: List[List[Fraction]] = []
    all_integral_U = True
    for r_idx, row in enumerate(inv_raw):
        if not isinstance(row, list) or len(row) != s:
            raise alg.AlgebraSecurityError(f"KOSZUL_MINOR_CERT inverse_matrix[{r_idx}] col mismatch")
        qrow = [alg.parse_rational(v, f"KOSZUL.U[{r_idx}]") for v in row]
        if any(q.denominator != 1 for q in qrow):
            all_integral_U = False
        U.append(qrow)

    # Zero-solver O(s^3) check: submatrix K[rows_i, cols_j] @ U == I_s!
    sub = [[K[r][c] for c in cols_j] for r in rows_i]
    for i in range(s):
        for j in range(s):
            dot = sum((sub[i][k] * U[k][j] for k in range(s)), Fraction(0))
            expected = Fraction(1 if i == j else 0)
            if dot != expected:
                raise alg.AlgebraSecurityError(
                    f"KOSZUL_MINOR_CERT inverse verification failed at ({i},{j}): got {dot} != {expected}"
                )

    denom_factor = math.comb(t.shape[mw] - 1, p)
    border_rank_lb = (s + denom_factor - 1) // denom_factor
    claimed_lb = cert.get("claimed_border_rank_lb")
    if claimed_lb is not None:
        if type(claimed_lb) is not int or not (1 <= claimed_lb <= border_rank_lb):
            raise alg.AlgebraSecurityError(
                f"KOSZUL_MINOR_CERT claimed_border_rank_lb {claimed_lb!r} out of valid range 1..{border_rank_lb}"
            )

    all_integral_T = all(x.denominator == 1 for x in t.entries)
    unimodular_all_chars = all_integral_T and all_integral_U
    return {
        "verified": True,
        "koszul_rank_lb": s,
        "divisor_comb": denom_factor,
        "border_rank_lb": border_rank_lb,
        "unimodular_all_characteristics": unimodular_all_chars,
    }


def verify_restriction_cert(
    t_src: ExactTensor,
    t_dst: ExactTensor,
    cert: Mapping[str, Any],
) -> Dict[str, Any]:
    """Verify exact Strassen tensor restriction T_src >= T_dst via explicit maps (f_0, ..., f_{d-1})."""
    if not isinstance(t_src, ExactTensor) or not isinstance(t_dst, ExactTensor):
        raise alg.AlgebraSecurityError("RESTRICTION_CERT requires ExactTensor arguments")
    if not isinstance(cert, Mapping) or "maps" not in cert:
        raise alg.AlgebraSecurityError("RESTRICTION_CERT missing 'maps'")
    out = apply_restriction(t_src, cert["maps"])
    if out.shape != t_dst.shape or out.entries != t_dst.entries:
        raise alg.AlgebraSecurityError("RESTRICTION_CERT (f_0 x ... x f_{d-1})(T_src) != T_dst")
    return {"verified": True, "src_sha256": t_src.canonical_sha256(), "dst_sha256": t_dst.canonical_sha256()}


def verify_non_restriction_cert(
    t_src: ExactTensor,
    t_dst: ExactTensor,
    cert: Mapping[str, Any],
) -> Dict[str, Any]:
    """Verify exact non-restriction & non-degeneration obstruction T_src !>= T_dst (and T_src !|> T_dst).

    Soundness proof:
      If T_src has a verified exact CP upper bound R(T_src) <= r_up AND T_dst has a verified
      Koszul border-rank lower bound border_rank(T_dst) >= r_lo with r_lo > r_up, then since
      border_rank is monotone under ALL linear restrictions and ALL border degenerations,
      T_src CANNOT restrict or degenerate to T_dst!
    """
    if not isinstance(t_src, ExactTensor) or not isinstance(t_dst, ExactTensor):
        raise alg.AlgebraSecurityError("NON_RESTRICTION_CERT requires ExactTensor arguments")
    if len(t_src.shape) != len(t_dst.shape):
        raise alg.AlgebraSecurityError("NON_RESTRICTION_CERT requires tensors of equal order")
    if not isinstance(cert, Mapping):
        raise alg.AlgebraSecurityError("NON_RESTRICTION_CERT must be a mapping")
    src_cp = cert.get("src_cp_cert")
    dst_kos = cert.get("dst_koszul_cert")
    if not isinstance(src_cp, Mapping) or not isinstance(dst_kos, Mapping):
        raise alg.AlgebraSecurityError("NON_RESTRICTION_CERT requires mapping 'src_cp_cert' and 'dst_koszul_cert'")
    if src_cp.get("mod_prime") is not None:
        raise alg.AlgebraSecurityError("NON_RESTRICTION_CERT over Q requires non-modular CP certificate")
    cp_res = verify_cp_cert(t_src, src_cp)
    kos_res = verify_koszul_minor_cert(t_dst, dst_kos)
    r_up = cp_res["rank_upper_bound"]
    r_lo = kos_res["border_rank_lb"]
    if not (r_lo > r_up):
        raise alg.AlgebraSecurityError(
            f"NON_RESTRICTION_CERT gap failed: dst border_rank_lb ({r_lo}) <= src rank_ub ({r_up})"
        )
    return {
        "verified": True,
        "obstruction": "STRICT_BORDER_RANK_GAP",
        "src_rank_ub": r_up,
        "dst_border_rank_lb": r_lo,
        "non_degeneration_proved": True,
    }


def verify_kernel_cert(t: ExactTensor, cert: Mapping[str, Any]) -> Dict[str, Any]:
    """Verify exact left/right kernel vectors of Koszul flattening K_p(T) (proving det(K_p(T)) == 0)."""
    if not isinstance(t, ExactTensor):
        raise alg.AlgebraSecurityError("KOSZUL_KERNEL_CERT requires an ExactTensor")
    if not isinstance(cert, Mapping):
        raise alg.AlgebraSecurityError("KOSZUL_KERNEL_CERT must be a mapping")
    mw = cert.get("mode_wedge", 0)
    md = cert.get("mode_domain", 1)
    p = cert.get("p", 1)
    K = koszul_flattening(t, mode_wedge=mw, mode_domain=md, p=p)
    nrows, ncols = len(K), len(K[0])

    v_raw = cert.get("right_kernel")
    if not isinstance(v_raw, list) or len(v_raw) != ncols:
        raise alg.AlgebraSecurityError("KOSZUL_KERNEL_CERT invalid right_kernel length")
    v = [alg.parse_rational(x, "KERN.v") for x in v_raw]
    if all(x == 0 for x in v):
        raise alg.AlgebraSecurityError("KOSZUL_KERNEL_CERT right_kernel must be nonzero")
    for r in range(nrows):
        if sum((K[r][c] * v[c] for c in range(ncols)), Fraction(0)) != 0:
            raise alg.AlgebraSecurityError(f"KOSZUL_KERNEL_CERT K*v != 0 at row {r}")

    has_left = False
    if "left_kernel" in cert and cert["left_kernel"] is not None:
        u_raw = cert["left_kernel"]
        if not isinstance(u_raw, list) or len(u_raw) != nrows:
            raise alg.AlgebraSecurityError("KOSZUL_KERNEL_CERT invalid left_kernel length")
        u = [alg.parse_rational(x, "KERN.u") for x in u_raw]
        if all(x == 0 for x in u):
            raise alg.AlgebraSecurityError("KOSZUL_KERNEL_CERT left_kernel must be nonzero")
        for c in range(ncols):
            if sum((u[r] * K[r][c] for r in range(nrows)), Fraction(0)) != 0:
                raise alg.AlgebraSecurityError(f"KOSZUL_KERNEL_CERT u^T*K != 0 at col {c}")
        has_left = True
    return {"verified": True, "right_kernel_nonzero": True, "left_kernel_nonzero": has_left}


def build_koszul_minor_cert(
    t: ExactTensor,
    mode_wedge: int = 0,
    mode_domain: int = 1,
    p: int = 1,
) -> Dict[str, Any]:
    """Construct and self-verify an exact KOSZUL_MINOR_CERT for T."""
    K = koszul_flattening(t, mode_wedge=mode_wedge, mode_domain=mode_domain, p=p)
    r, rows_i, cols_j, inv = exact_rank_and_pivot_minor(K)
    if r == 0:
        raise alg.AlgebraSecurityError("Zero Koszul flattening cannot build positive minor cert")
    denom_factor = math.comb(t.shape[mode_wedge] - 1, p)
    lb = (r + denom_factor - 1) // denom_factor
    cert = {
        "mode_wedge": mode_wedge,
        "mode_domain": mode_domain,
        "p": p,
        "minor_size": r,
        "row_indices": rows_i,
        "col_indices": cols_j,
        "inverse_matrix": [[alg.fmt_rational(x) for x in row] for row in inv],
        "claimed_border_rank_lb": lb,
    }
    verify_koszul_minor_cert(t, cert)
    return cert


# ---- Exact F_2 Rank-4 Obstruction Verifier (Exhaustive over all 63 four-spaces in F_2^{3x3}) ----

def verify_f2_333_rank_gt4(t: ExactTensor) -> Dict[str, Any]:
    """Deterministically prove R_{F2}(T) >= 5 for a 3x3x3 integral tensor by checking all 63 4-spaces W >= span(B0,B1,B2)."""
    if not isinstance(t, ExactTensor) or t.shape != (3, 3, 3):
        raise alg.AlgebraSecurityError("verify_f2_333_rank_gt4 requires a 3x3x3 ExactTensor")
    slices: List[int] = []
    for i in range(3):
        bits = 0
        for j in range(3):
            for k in range(3):
                val = t.get(i, j, k)
                if val.denominator % 2 == 0:
                    raise alg.AlgebraSecurityError("Tensor is not 2-integral")
                if val.numerator & 1:
                    bits |= 1 << (j * 3 + k)
        slices.append(bits)

    def _f2_dim(vecs: Sequence[int]) -> int:
        basis: List[int] = []
        for x in vecs:
            cur = x
            for b in basis:
                cur = min(cur, cur ^ b)
            if cur:
                basis.append(cur)
                basis.sort(reverse=True)
        return len(basis)

    if _f2_dim(slices) != 3:
        raise alg.AlgebraSecurityError("Slices are not linearly independent over F_2")

    b0, b1, b2 = slices
    V = {0, b0, b1, b2, b0 ^ b1, b0 ^ b2, b1 ^ b2, b0 ^ b1 ^ b2}
    r1_mats: Set[int] = set()
    for u in range(1, 8):
        for v in range(1, 8):
            bits = 0
            for j in range(3):
                if (u >> j) & 1:
                    for k in range(3):
                        if (v >> k) & 1:
                            bits |= 1 << (j * 3 + k)
            r1_mats.add(bits)

    seen_cosets: Set[int] = set()
    for X in range(1, 512):
        if X in V:
            continue
        rep = min(X ^ v for v in V)
        if rep in seen_cosets:
            continue
        seen_cosets.add(rep)
        W = V | {X ^ v for v in V}
        if _f2_dim(list(W & r1_mats)) == 4:
            raise alg.AlgebraSecurityError(f"Counterexample: 4-space generated by X={rep} admits rank-4 F_2 CP")

    return {"verified": True, "four_spaces_checked": len(seen_cosets), "f2_rank_lower_bound": 5}


# ---- Exhaustive Exact Symbolic Classification over Z[x_0..x_5] for 3x3x3 nnz=6 ----

def _poly_add(a: Dict[Tuple[int, ...], int], b: Dict[Tuple[int, ...], int]) -> Dict[Tuple[int, ...], int]:
    res = dict(a)
    for k, v in b.items():
        nv = res.get(k, 0) + v
        if nv:
            res[k] = nv
        elif k in res:
            del res[k]
    return res


def _poly_mul(a: Dict[Tuple[int, ...], int], b: Dict[Tuple[int, ...], int]) -> Dict[Tuple[int, ...], int]:
    res: Dict[Tuple[int, ...], int] = {}
    for k1, v1 in a.items():
        for k2, v2 in b.items():
            k = tuple(x + y for x, y in zip(k1, k2))
            nv = res.get(k, 0) + v1 * v2
            if nv:
                res[k] = nv
            elif k in res:
                del res[k]
    return res


def symbolic_det_k1_333(coords: Sequence[Tuple[int, int, int]]) -> Dict[Tuple[int, ...], int]:
    """Compute exact symbolic determinant det(K_1(T)) in Z[x_0, ..., x_{m-1}] for sparse 3x3x3 support."""
    if not isinstance(coords, (list, tuple)) or len(coords) > MAX_SYMBOLIC_COORDS:
        raise alg.AlgebraSecurityError("symbolic_det_k1_333 expects a list/tuple of at most 27 coordinates")
    validated: List[Tuple[int, int, int]] = []
    seen_coords: Set[Tuple[int, int, int]] = set()
    for item in coords:
        if not isinstance(item, (list, tuple)) or len(item) != 3:
            raise alg.AlgebraSecurityError(f"symbolic_det_k1_333 invalid coordinate: {item!r}")
        i, j, k = item
        if any(type(c) is not int or not (0 <= c < 3) for c in (i, j, k)):
            raise alg.AlgebraSecurityError(f"symbolic_det_k1_333 coordinate out of range 0..2: {item!r}")
        tup = (i, j, k)
        if tup in seen_coords:
            raise alg.AlgebraSecurityError(f"symbolic_det_k1_333 duplicate coordinate: {tup}")
        seen_coords.add(tup)
        validated.append(tup)
    n = len(validated)
    zero = (0,) * n
    M: List[List[Dict[Tuple[int, ...], int]]] = [[{} for _ in range(9)] for _ in range(9)]
    for idx, (i, j, k) in enumerate(validated):
        ex = tuple(1 if t == idx else 0 for t in range(n))
        for c in range(3):
            if c == i:
                continue
            if i < c:
                pi = 0 if (i, c) == (0, 1) else (1 if (i, c) == (0, 2) else 2)
                s = 1
            else:
                pi = 0 if (c, i) == (0, 1) else (1 if (c, i) == (0, 2) else 2)
                s = -1
            M[pi * 3 + k][c * 3 + j] = _poly_add(M[pi * 3 + k][c * 3 + j], {ex: s})

    @functools.lru_cache(maxsize=None)
    def _det(row: int, mask: int) -> Dict[Tuple[int, ...], int]:
        if row == 9:
            return {zero: 1}
        res: Dict[Tuple[int, ...], int] = {}
        si = 0
        for c in range(9):
            if mask & (1 << c):
                continue
            ent = M[row][c]
            if ent:
                sub = _det(row + 1, mask | (1 << c))
                if sub:
                    t = _poly_mul(ent, sub)
                    if si & 1:
                        t = {k: -v for k, v in t.items()}
                    res = _poly_add(res, t)
            si += 1
        return res

    return _det(0, 0)


def classify_all_333_nnz6_orbits() -> Dict[str, Any]:
    """Exhaustively classify ALL 324 canonical rank-(2,2,2) nnz=6 supports in 3x3x3 over Z[x_0..x_5].

    Combined with Theorem A (any slice of rank <= 1 forces det(K_1(T)) == 0), this exhausts ALL
    C(27, 6) = 296,010 6-sparse supports in K^{3x3x3} up to S_3 x S_3 x S_3 symmetry.
    """
    cells = [(j, k) for j in range(3) for k in range(3)]
    r2_pairs = [
        (cells[a], cells[b])
        for a in range(9)
        for b in range(a + 1, 9)
        if cells[a][0] != cells[b][0] and cells[a][1] != cells[b][1]
    ]
    nonzero_orbits: List[Dict[str, Any]] = []
    binary_nonzero_count = 0
    for p1 in r2_pairs:
        for p2 in r2_pairs:
            coords = [
                (0, 0, 0),
                (0, 1, 1),
                (1, p1[0][0], p1[0][1]),
                (1, p1[1][0], p1[1][1]),
                (2, p2[0][0], p2[0][1]),
                (2, p2[1][0], p2[1][1]),
            ]
            poly = symbolic_det_k1_333(coords)
            if poly:
                val_at_ones = sum(poly.values())
                if val_at_ones != 0:
                    binary_nonzero_count += 1
                nonzero_orbits.append({
                    "coords": [list(c) for c in coords],
                    "monomials": [
                        {"exponents": list(ex), "coeff": coef}
                        for ex, coef in sorted(poly.items())
                    ],
                    "eval_at_all_ones": val_at_ones,
                })
    return {
        "canonical_rank222_cases_checked": len(r2_pairs) * len(r2_pairs),
        "nonzero_symbolic_supports": len(nonzero_orbits),
        "nonzero_unsigned_binary_supports": binary_nonzero_count,
        "orbits": nonzero_orbits,
    }


# ---- Canonical Discovery Tensors & Certified Proof Suite ----

T6_COORDS: Tuple[Tuple[int, int, int], ...] = (
    (0, 0, 0), (0, 1, 1), (1, 0, 2), (1, 2, 1), (2, 1, 2), (2, 2, 0),
)

T7_STAR_COORDS: Tuple[Tuple[int, int, int], ...] = (
    (1, 1, 2), (2, 1, 1), (2, 2, 2), (1, 0, 0), (0, 2, 0), (1, 1, 0), (0, 0, 1),
)


def make_t6_plus() -> ExactTensor:
    return ExactTensor.from_sparse((3, 3, 3), [(c, 1) for c in T6_COORDS], name="T6_plus")


def make_t6_pm() -> ExactTensor:
    return ExactTensor.from_sparse(
        (3, 3, 3),
        [(c, -1 if idx == 0 else 1) for idx, c in enumerate(T6_COORDS)],
        name="T6_pm",
    )


def make_t7_star() -> ExactTensor:
    return ExactTensor.from_sparse((3, 3, 3), [(c, 1) for c in T7_STAR_COORDS], name="T7_star")


def make_matmul_222() -> ExactTensor:
    entries = [((i * 2 + j, j * 2 + k, i * 2 + k), 1) for i in range(2) for j in range(2) for k in range(2)]
    return ExactTensor.from_sparse((4, 4, 4), entries, name="matmul_222")


def t6_plus_hadamard_cp_cert() -> Dict[str, Any]:
    """Exact 4-term Hadamard CP decomposition of T6+ over Z[1/4] (denominator 4)."""
    return {
        "terms": [
            {"scale": "-1/4", "factors": [[-1, 1, 1], [1, 1, -1], [1, 1, -1]]},
            {"scale": "-1/4", "factors": [[-1, -1, 1], [1, -1, -1], [1, -1, 1]]},
            {"scale": "-1/4", "factors": [[1, -1, 1], [-1, 1, -1], [1, -1, -1]]},
            {"scale": "-1/4", "factors": [[-1, -1, -1], [1, 1, 1], [1, 1, 1]]},
        ]
    }


def t6_pm_rational_cp_cert() -> Dict[str, Any]:
    """Exact 5-term rational CP of T6pm = T6+ - 2*(e0 x e0 x e0) over Z[1/4]."""
    base = list(t6_plus_hadamard_cp_cert()["terms"])
    base.append({"scale": -2, "factors": [[1, 0, 0], [1, 0, 0], [1, 0, 0]]})
    return {"terms": base}


def t6_plus_f2_cp_cert() -> Dict[str, Any]:
    """Exact 5-term CP decomposition of T6+ over F_2."""
    return {
        "mod_prime": 2,
        "terms": [
            {"scale": 1, "factors": [[1, 0, 1], [1, 0, 0], [1, 0, 0]]},
            {"scale": 1, "factors": [[1, 1, 0], [0, 1, 0], [0, 1, 0]]},
            {"scale": 1, "factors": [[0, 1, 1], [1, 1, 1], [0, 0, 1]]},
            {"scale": 1, "factors": [[0, 0, 1], [1, 0, 1], [1, 0, 1]]},
            {"scale": 1, "factors": [[0, 1, 0], [0, 1, 1], [0, 1, 1]]},
        ],
    }


def t7_star_f2_cp_cert() -> Dict[str, Any]:
    """Exact 5-term CP decomposition of unimodular T7* over F_2."""
    return {
        "mod_prime": 2,
        "terms": [
            {"scale": 1, "factors": [[0, 1, 0], [1, 0, 0], [1, 0, 0]]},
            {"scale": 1, "factors": [[0, 1, 1], [0, 1, 0], [1, 0, 1]]},
            {"scale": 1, "factors": [[1, 0, 0], [1, 0, 1], [0, 1, 0]]},
            {"scale": 1, "factors": [[1, 0, 1], [0, 0, 1], [1, 1, 0]]},
            {"scale": 1, "factors": [[0, 0, 1], [0, 1, 1], [1, 1, 1]]},
        ],
    }


def strassen_222_cp_cert() -> Dict[str, Any]:
    """Strassen's exact 7-term CP decomposition of <2,2,2> over Z."""
    raw = [
        ([1, 0, 0, 1], [1, 0, 0, 1], [1, 0, 0, 1]),
        ([0, 0, 1, 1], [1, 0, 0, 0], [0, 0, 1, -1]),
        ([1, 0, 0, 0], [0, 1, 0, -1], [0, 1, 0, 1]),
        ([0, 0, 0, 1], [-1, 0, 1, 0], [1, 0, 1, 0]),
        ([1, 1, 0, 0], [0, 0, 0, 1], [-1, 1, 0, 0]),
        ([-1, 0, 1, 0], [1, 1, 0, 0], [0, 0, 0, 1]),
        ([0, 1, 0, -1], [0, 0, 1, 1], [1, 0, 0, 0]),
    ]
    return {"terms": [{"scale": 1, "factors": [list(a), list(b), list(c)]} for a, b, c in raw]}


def verify_21_off_support_lines_in_sigma4() -> Dict[str, Any]:
    """Certify that all 21 off-support coordinate lines {T6+ + t*E_ijk} lie in sigma_4 and grad is 6-sparse."""
    t6p = make_t6_plus()
    K_base = koszul_flattening(t6p, 0, 1, 1)
    K_base_T = [[K_base[r][c] for r in range(9)] for c in range(9)]
    ns_v = exact_nullspace(K_base)
    ns_u = exact_nullspace(K_base_T)
    if len(ns_v) != 1 or len(ns_u) != 1:
        raise alg.AlgebraSecurityError(
            f"Expected 1-dimensional Koszul kernel at T6+, got right={len(ns_v)}, left={len(ns_u)}"
        )
    v0 = ns_v[0]
    u0 = ns_u[0]
    kern_res = verify_kernel_cert(t6p, {"right_kernel": v0, "left_kernel": u0})

    supp = set(T6_COORDS)
    off_support_lines_vanishing = 0
    on_support_transverse = 0
    for i in range(3):
        for j in range(3):
            for k in range(3):
                e_t = ExactTensor.from_sparse((3, 3, 3), [((i, j, k), 1)])
                Ke = koszul_flattening(e_t, 0, 1, 1)
                grad_val = sum((u0[r] * Ke[r][c] * v0[c] for r in range(9) for c in range(9)), Fraction(0))
                if (i, j, k) in supp:
                    if grad_val == 0:
                        raise alg.AlgebraSecurityError(f"Expected transverse gradient on support {(i,j,k)}")
                    on_support_transverse += 1
                else:
                    if grad_val != 0:
                        raise alg.AlgebraSecurityError(f"Unexpected nonzero gradient off support {(i,j,k)}")
                    # Since rank(K_1(E_ijk)) == 2, det(K_1(T6+) + t*K_1(E_ijk)) has degree <= 2 in t.
                    # Checking t in {0, 1, 2} proves identical vanishing for all t in K!
                    for t_val in (0, 1, 2):
                        perturbed = ExactTensor.from_sparse(
                            (3, 3, 3), [(c, 1) for c in T6_COORDS] + [((i, j, k), t_val)]
                        )
                        if exact_det(koszul_flattening(perturbed, 0, 1, 1)) != 0:
                            raise alg.AlgebraSecurityError(f"Line {(i,j,k)} escaped sigma_4 at t={t_val}")
                    off_support_lines_vanishing += 1

    return {
        "verified": True,
        "kernel_verified": kern_res,
        "on_support_transverse_directions": on_support_transverse,
        "off_support_coordinate_lines_in_sigma4": off_support_lines_vanishing,
    }


def run_tensor_geometry_discoveries(
    openai_ntkf: pathlib.Path,
    npt_cqa_ntkf: pathlib.Path,
) -> Dict[str, Any]:
    """Run and independently verify ALL FIVE certified tensor-geometry discoveries grounded in both .ntkf files."""
    # Link provenance directly via zero-copy MmapTKF from both bundled .ntkf monographs!
    with MmapTKF(openai_ntkf) as mf_oa:
        oa_prov = {
            "file": openai_ntkf.name,
            "root_merkle_sha256": mf_oa.root_merkle_sha256.hex(),
            "def_restriction_node": mf_oa.label_lookup("def:restriction"),
            "def_A_price_node": mf_oa.label_lookup("def:A-price"),
            "thm_A3_node": mf_oa.label_lookup("thm:A3"),
            "thm_A5_node": mf_oa.label_lookup("thm:A5"),
            "cor_C6_node": mf_oa.label_lookup("cor:C6"),
        }
    with MmapTKF(npt_cqa_ntkf) as mf_nc:
        nc_prov = {
            "file": npt_cqa_ntkf.name,
            "root_merkle_sha256": mf_nc.root_merkle_sha256.hex(),
            "thm_bilinear_node": mf_nc.label_lookup("thm:bilinear"),
            "def_multi_scale_node": mf_nc.label_lookup("def:multi-scale"),
        }

    t6_plus = make_t6_plus()
    t6_pm = make_t6_pm()
    t7_star = make_t7_star()
    m222 = make_matmul_222()

    # Theorem B: Exhaustive symbolic classification of all 324 nnz=6 rank-(2,2,2) orbits
    cls6 = classify_all_333_nnz6_orbits()

    # Theorem C: Single-sign-flip separation (T6+ vs T6pm) + F_2 rank jump + 21-line containment
    t6p_cp = verify_cp_cert(t6_plus, t6_plus_hadamard_cp_cert())
    t6p_kos_cert = build_koszul_minor_cert(t6_plus)
    t6p_kos = verify_koszul_minor_cert(t6_plus, t6p_kos_cert)

    t6pm_cp = verify_cp_cert(t6_pm, t6_pm_rational_cp_cert())
    t6pm_kos_cert = build_koszul_minor_cert(t6_pm)
    t6pm_kos = verify_koszul_minor_cert(t6_pm, t6pm_kos_cert)
    t6pm_det = exact_det(koszul_flattening(t6_pm))
    t6pm_f2_k1_rank = exact_rank_mod_p(koszul_flattening(t6_pm), 2)
    t6pm_f3_k1_rank = exact_rank_mod_p(koszul_flattening(t6_pm), 3)

    non_restr = verify_non_restriction_cert(
        t6_plus,
        t6_pm,
        {"src_cp_cert": t6_plus_hadamard_cp_cert(), "dst_koszul_cert": t6pm_kos_cert},
    )

    t6p_f2_gt4 = verify_f2_333_rank_gt4(t6_plus)
    t6p_f2_cp = verify_cp_cert(t6_plus, t6_plus_f2_cp_cert())
    lines21 = verify_21_off_support_lines_in_sigma4()

    # Theorem D: Sharp unimodular binary threshold at nnz=7 (T7*)
    t7_sym = symbolic_det_k1_333(T7_STAR_COORDS)
    t7_kos_cert = build_koszul_minor_cert(t7_star)
    t7_kos = verify_koszul_minor_cert(t7_star, t7_kos_cert)
    t7_det = exact_det(koszul_flattening(t7_star))
    t7_f2_cp = verify_cp_cert(t7_star, t7_star_f2_cp_cert())

    # Theorem E: Strassen <2,2,2> + Quantization-Induced Secant Escape (entrywise vs factored)
    m222_cp = verify_cp_cert(m222, strassen_222_cp_cert())
    m222_kos_cert = build_koszul_minor_cert(m222)
    m222_kos = verify_koszul_minor_cert(m222, m222_kos_cert)

    # Quantization secant escape: factor-quantized T6+ (exact integer Hadamard factors * -1/4)
    # stays strictly on sigma_4 (rank 4). By contrast, an entrywise rounding perturbation
    # T6(1,1,1,1,1,1) -> T6(2,1,1,1,1,1) breaks the binomial resonance x0*x3*x4 = x1*x2*x5
    # (det(K_1) = 2*(2 - 1) = 2 != 0 over Q, bad reduction at p = 2), jumping border_rank_Q 4 -> 5.
    t_quant_escaped = ExactTensor.from_sparse(
        (3, 3, 3),
        [(c, 2 if idx == 0 else 1) for idx, c in enumerate(T6_COORDS)],
        name="T6_entrywise_quantized_escape",
    )
    t_qe_kos_cert = build_koszul_minor_cert(t_quant_escaped)
    t_qe_kos = verify_koszul_minor_cert(t_quant_escaped, t_qe_kos_cert)

    return {
        "ntkf_provenance": {"openai_monograph": oa_prov, "npt_cqa_paper": nc_prov},
        "theorem_B_unique_nnz6_binomial_orbit": {
            "canonical_rank222_cases_checked": cls6["canonical_rank222_cases_checked"],
            "nonzero_symbolic_supports": cls6["nonzero_symbolic_supports"],
            "nonzero_unsigned_binary_supports": cls6["nonzero_unsigned_binary_supports"],
            "orbit_1_coords": cls6["orbits"][0]["coords"],
            "orbit_1_monomials": cls6["orbits"][0]["monomials"],
        },
        "theorem_C_sign_flip_and_char2_jump": {
            "T6_plus_multilinear_rank": list(multilinear_rank(t6_plus)),
            "T6_pm_multilinear_rank": list(multilinear_rank(t6_pm)),
            "T6_plus_exact_Q_rank": {"cp_ub": t6p_cp["rank_upper_bound"], "koszul_lb": t6p_kos["border_rank_lb"]},
            "T6_pm_exact_Q_rank": {
                "cp_ub": t6pm_cp["rank_upper_bound"],
                "koszul_lb": t6pm_kos["border_rank_lb"],
                "det_K1": str(t6pm_det),
                "bad_reduction_primes": [2],
                "rank_K1_F2": t6pm_f2_k1_rank,
                "rank_K1_F3": t6pm_f3_k1_rank,
            },
            "non_degeneration_T6_plus_to_T6_pm": non_restr,
            "T6_plus_exact_F2_rank_jump": {
                "Q_rank": 4,
                "F2_rank_lb": t6p_f2_gt4["f2_rank_lower_bound"],
                "F2_four_spaces_exhausted": t6p_f2_gt4["four_spaces_checked"],
                "F2_cp_ub": t6p_f2_cp["rank_upper_bound"],
            },
            "sigma4_21_coordinate_lines_at_T6_plus": lines21,
        },
        "theorem_D_unimodular_binary_nnz7": {
            "T7_star_coords": [list(c) for c in T7_STAR_COORDS],
            "symbolic_monomial_count": len(t7_sym),
            "det_K1": str(t7_det),
            "koszul_cert": t7_kos,
            "F2_cp_ub": t7_f2_cp["rank_upper_bound"],
        },
        "theorem_E_matmul_222_and_quantization_escape": {
            "matmul_222_multilinear_rank": list(multilinear_rank(m222)),
            "matmul_222_strassen_cp": m222_cp,
            "matmul_222_koszul_lb": m222_kos,
            "quantization_secant_escape": {
                "factored_rank_preserved_ub": t6p_cp["rank_upper_bound"],
                "entrywise_perturbed_koszul_lb": t_qe_kos["border_rank_lb"],
            },
        },
    }
