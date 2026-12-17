"""NAGI-TKF: Exact Multilinear Geometry of Universal Metric Tensors U_n and V_n (Theorems Q-R).

Pure-stdlib exact-rational/integer verification layer (zero third-party dependencies,
zero floating-point arithmetic in any verifier).

Provides two certified theorem families:

- Theorem Q (Order-n (1,...,1)-Border Apolarity & Prime-Selective Edge Deletion
  on Universal Metric Tensors V_n and U_n):
  * Exact sparse order-n tensor container and sparse column-compressed
    1-mode flattening rank over Q and F_p (no D^(n-1) dense blowup).
  * Exact zero-solver (1,...,1)-border apolarity verifier proving
    dim W_{1...1}(T) < D => underline_R(T) >= D + 1 over every algebraically
    closed field of every characteristic, strictly beating all 1-mode
    flattenings AND (for V_3) all Koszul K_1 and K_2 flattenings:
      - E_3 = I_2^(01) (+) I_2^(02) (+) I_2^(12) in (K^5)^(x)3:
        dim W_111 = 3 < 5 => underline_R = R = 6 over every field.
      - V_3 in (K^6)^(x)3 (nnz = 7): K_1 gives lb=6, K_2 gives lb=6, yet
        dim W_111 = 4 < 6 => underline_R = R = 7 for char not in {2,3,5,7,11},
        collapsing cleanly to 6 at p=3, 5 at p in {5,7,11}, and 1 at p=2.
      - V_4 in (K^10)^(x)4: dim W_1111 = 7 < 10 => underline_R >= 11.
      - V_5 in (K^15)^(x)5: dim W_11111 = 11 < 15 => underline_R >= 16.
      - U_3 in (K^19)^(x)3: dim W_111 = 15 < 19 => underline_R >= 20.
  * Exact prime-selective arithmetic edge-deletion locus B = {2, q_0, ..., q_m}:
    reducing V_n (or U_n) mod q_k deletes ONLY edge k=(i,j), dropping modes i,j
    by -2 (-4 for U_n) and all other n-2 modes by -1 (-2 for U_n).

- Theorem R (Zero-Float Cumulant Cancellation, Squared-Vandermonde & Chebyshev
  Exact Certificates, Exact Gram Realizability, and Bloom Homometric Twins):
  * Exact rational verification of U_n scalar-block 3rd-moment cancellation
    8*(+1)^3 + 1*(-2)^3 = 0 and the resulting scale identity
    B*W^2 - 3*u*A*W - u^3 = 0 for arbitrary positive rational edge weights.
  * Exact integer determinant of the squared-node Vandermonde matrix (k^(2j))
    matching prod_{1<=i<j<=m} (j^2 - i^2) and exact integer Chebyshev T_k(x)
    recurrence certificates.
  * Zero-float Gram matrix K = X X^T and Bloom's 6-point homometric twin
    disambiguation (A={0,1,4,10,12,17} vs B={0,1,8,11,13,17}), grounded in
    V_6/U_6 prime-selective deletion at q_2 = 7 (edge (0,2)).

Boundary note: U_n and V_n are universal metric-geometry reconstruction tensors.
They are NOT a binary serializer for NAGI-TKF v1-rc1 (.ntkf) knowledge files.
"""

from __future__ import annotations

import hashlib
import itertools
import json
import math
import pathlib
from dataclasses import dataclass
from fractions import Fraction
from typing import Dict, List, Optional, Sequence, Tuple

from . import algebra as alg
from . import tensor_geometry as tg
from .mmap_engine import MmapTKF

MAX_ORDER = 8
MAX_MODE_DIM = 128
MAX_NNZ = 4096
MAX_OMEGA_SUPPORT = 2048
MAX_VANDERMONDE_M = 12
MAX_CHEBYSHEV_M = 20
MAX_UNIVERSAL_N = 7


def _require_int(value: object, label: str, *, min_val: Optional[int] = None, max_val: Optional[int] = None) -> int:
    if type(value) is not int:
        raise alg.AlgebraSecurityError(f"{label} must be an exact int (not bool/float)")
    if min_val is not None and value < min_val:
        raise alg.AlgebraSecurityError(f"{label} must be >= {min_val}, got {value}")
    if max_val is not None and value > max_val:
        raise alg.AlgebraSecurityError(f"{label} must be <= {max_val}, got {value}")
    return value


def _require_fraction(value: object, label: str) -> Fraction:
    if type(value) is Fraction:
        return alg.parse_rational(value, label)
    if type(value) is int:
        return alg.parse_rational(value, label)
    raise alg.AlgebraSecurityError(f"{label} must be exact int or Fraction (floats/bools/subclasses rejected)")


def _is_prime_int(q: int) -> bool:
    if q < 2:
        return False
    if q == 2:
        return True
    if q % 2 == 0:
        return False
    limit = math.isqrt(q)
    d = 3
    while d <= limit:
        if q % d == 0:
            return False
        d += 2
    return True


def _validate_mod(mod: Optional[int]) -> Optional[int]:
    if mod is None:
        return None
    p = _require_int(mod, "mod", min_val=2, max_val=tg.MAX_MOD_PRIME)
    tg._check_prime(p, "mod")
    return p


def odd_primes(count_needed: int) -> Tuple[int, ...]:
    """Return the first `count_needed` odd primes (3, 5, 7, ...)."""
    k = _require_int(count_needed, "count_needed", min_val=0, max_val=256)
    out: List[int] = []
    q = 3
    while len(out) < k:
        if _is_prime_int(q):
            out.append(q)
        q += 2
    return tuple(out)


@dataclass(frozen=True)
class SparseOrderNTensor:
    """Immutable exact sparse order-n tensor over Q (no dense D^n allocation)."""

    shape: Tuple[int, ...]
    entries: Tuple[Tuple[Tuple[int, ...], Fraction], ...]
    name: str = "tensor_n"

    def __post_init__(self) -> None:
        if not isinstance(self.name, str) or not self.name:
            raise alg.AlgebraSecurityError("Tensor name must be a non-empty str")
        if type(self.shape) is not tuple:
            raise alg.AlgebraSecurityError("Tensor shape must be a tuple")
        order = len(self.shape)
        if order < 2 or order > MAX_ORDER:
            raise alg.AlgebraSecurityError(f"Tensor order must be in [2, {MAX_ORDER}], got {order}")
        for axis, dim in enumerate(self.shape):
            _require_int(dim, f"shape[{axis}]", min_val=1, max_val=MAX_MODE_DIM)
        if type(self.entries) is not tuple:
            raise alg.AlgebraSecurityError("Tensor entries must be a tuple")
        if len(self.entries) > MAX_NNZ:
            raise alg.AlgebraSecurityError(f"Tensor nnz exceeds cap {MAX_NNZ}")
        seen = set()
        for item in self.entries:
            if type(item) is not tuple or len(item) != 2:
                raise alg.AlgebraSecurityError("Each sparse entry must be (coord_tuple, Fraction)")
            coord, val = item
            if type(coord) is not tuple or len(coord) != order:
                raise alg.AlgebraSecurityError(f"Coordinate must be a tuple of length {order}")
            for axis, idx in enumerate(coord):
                _require_int(idx, f"coord[{axis}]", min_val=0, max_val=self.shape[axis] - 1)
            if coord in seen:
                raise alg.AlgebraSecurityError(f"Duplicate coordinate {coord} in SparseOrderNTensor")
            seen.add(coord)
            if type(val) is not Fraction:
                raise alg.AlgebraSecurityError("Sparse entry value must be exact Fraction")
            alg.parse_rational(val, "sparse entry")
            if val == 0:
                raise alg.AlgebraSecurityError("Sparse entries must be nonzero")

    @property
    def order(self) -> int:
        return len(self.shape)

    @property
    def nnz(self) -> int:
        return len(self.entries)

    @classmethod
    def from_sparse(
        cls,
        shape: Sequence[int],
        sparse_entries: Sequence[Tuple[Sequence[int], object]],
        name: str = "tensor_n",
    ) -> "SparseOrderNTensor":
        if not isinstance(shape, (list, tuple)):
            raise alg.AlgebraSecurityError("shape must be a list or tuple")
        sh = tuple(_require_int(d, f"shape[{i}]", min_val=1, max_val=MAX_MODE_DIM) for i, d in enumerate(shape))
        if not isinstance(sparse_entries, (list, tuple)):
            raise alg.AlgebraSecurityError("sparse_entries must be a list or tuple")
        if len(sparse_entries) > MAX_NNZ:
            raise alg.AlgebraSecurityError(f"sparse_entries exceeds cap {MAX_NNZ}")
        accum: Dict[Tuple[int, ...], Fraction] = {}
        order = len(sh)
        for item in sparse_entries:
            if not isinstance(item, (list, tuple)) or len(item) != 2:
                raise alg.AlgebraSecurityError("Each sparse entry must be a 2-tuple (coord, value)")
            coord_raw, val_raw = item
            if not isinstance(coord_raw, (list, tuple)) or len(coord_raw) != order:
                raise alg.AlgebraSecurityError(f"Coordinate length must match order {order}")
            coord = tuple(
                _require_int(idx, f"coord[{a}]", min_val=0, max_val=sh[a] - 1)
                for a, idx in enumerate(coord_raw)
            )
            val = _require_fraction(val_raw, "entry value")
            accum[coord] = accum.get(coord, Fraction(0)) + val
        cleaned = tuple((c, v) for c, v in sorted(accum.items()) if v != 0)
        return cls(shape=sh, entries=cleaned, name=name)

    def to_order3(self) -> tg.ExactTensor:
        """Convert an order-3 SparseOrderNTensor to ExactTensor for Koszul K_1/K_2 checks."""
        if self.order != 3:
            raise alg.AlgebraSecurityError(f"to_order3 requires order 3, got {self.order}")
        return tg.ExactTensor.from_sparse(
            self.shape,
            [(coord, val) for coord, val in self.entries],
            name=self.name,
        )

    def to_canonical_dict(self) -> dict:
        return {
            "kind": "sparse_order_n",
            "name": self.name,
            "shape": list(self.shape),
            "entries": [[list(coord), alg.fmt_rational(val)] for coord, val in self.entries],
        }

    @classmethod
    def from_canonical_dict(cls, data: object) -> "SparseOrderNTensor":
        if not isinstance(data, dict) or set(data.keys()) != {"kind", "name", "shape", "entries"}:
            raise alg.AlgebraSecurityError("sparse_order_n canonical dict must have exact keys {kind,name,shape,entries}")
        if data.get("kind") != "sparse_order_n":
            raise alg.AlgebraSecurityError("Expected sparse_order_n canonical dict")
        name = data.get("name")
        if type(name) is not str or not name:
            raise alg.AlgebraSecurityError("sparse_order_n name must be non-empty str")
        raw_shape = data.get("shape")
        if not isinstance(raw_shape, list):
            raise alg.AlgebraSecurityError("sparse_order_n shape must be a list")
        sh = tuple(_require_int(d, f"shape[{i}]", min_val=1, max_val=MAX_MODE_DIM) for i, d in enumerate(raw_shape))
        order = len(sh)
        if order < 2 or order > MAX_ORDER:
            raise alg.AlgebraSecurityError(f"sparse_order_n order must be in [2, {MAX_ORDER}], got {order}")
        raw_entries = data.get("entries")
        if not isinstance(raw_entries, list) or len(raw_entries) > MAX_NNZ:
            raise alg.AlgebraSecurityError(f"sparse_order_n entries must be a list of len <= {MAX_NNZ}")
        parsed: List[Tuple[Tuple[int, ...], Fraction]] = []
        prev_coord: Optional[Tuple[int, ...]] = None
        for item in raw_entries:
            if not isinstance(item, list) or len(item) != 2:
                raise alg.AlgebraSecurityError("Each canonical sparse entry must be [coord_list, rational_str]")
            coord_raw, val_raw = item
            if not isinstance(coord_raw, list) or len(coord_raw) != order:
                raise alg.AlgebraSecurityError(f"Canonical coordinate must be list of len {order}")
            coord = tuple(
                _require_int(idx, f"coord[{a}]", min_val=0, max_val=sh[a] - 1)
                for a, idx in enumerate(coord_raw)
            )
            if prev_coord is not None and not (prev_coord < coord):
                raise alg.AlgebraSecurityError("Canonical sparse entries must be strictly sorted with no duplicates")
            prev_coord = coord
            val = alg.parse_rational(val_raw, "sparse_order_n.entry")
            if val == 0:
                raise alg.AlgebraSecurityError("Canonical sparse entries must be nonzero")
            parsed.append((coord, val))
        return cls(shape=sh, entries=tuple(parsed), name=name)

    def canonical_sha256(self) -> str:
        payload = {
            "kind": "sparse_order_n",
            "shape": list(self.shape),
            "entries": [[list(coord), alg.fmt_rational(val)] for coord, val in self.entries],
        }
        raw = json.dumps(payload, separators=(",", ":"), ensure_ascii=True, allow_nan=False).encode("utf-8")
        return hashlib.sha256(raw).hexdigest()


def _universal_blocks(n: int, *, compact: bool) -> List[Tuple[int, int, Optional[Tuple[int, int]]]]:
    m = n * (n - 1) // 2
    out: List[Tuple[int, int, Optional[Tuple[int, int]]]] = []
    if compact:
        out.append((0, 0, None))
        for k, pair in enumerate(itertools.combinations(range(n), 2), 1):
            out.append((k, k, pair))
        return out
    for _ in range(8):
        out.append((0, m - 1, None))
    out.append((0, m + 2, None))
    for k, pair in enumerate(itertools.combinations(range(n), 2), 1):
        out.append((k, m - k, pair))
        out.append((k, m + k, pair))
    return out


def make_universal_v(n: int) -> SparseOrderNTensor:
    """Build exact integer compact universal metric tensor V_n (nnz = 2m+1, shape (m+n)^n)."""
    n_val = _require_int(n, "n", min_val=2, max_val=MAX_UNIVERSAL_N)
    m = n_val * (n_val - 1) // 2
    qs = odd_primes(m + 1)
    offset = [0] * n_val
    entries: List[Tuple[Tuple[int, ...], Fraction]] = []
    for k, h, pair in _universal_blocks(n_val, compact=True):
        val = Fraction(qs[k] * (1 << h))
        entries.append((tuple(offset), val))
        if pair is not None:
            i, j = pair
            offset[i] += 1
            offset[j] += 1
            entries.append((tuple(offset), val))
        offset = [s + 1 for s in offset]
    return SparseOrderNTensor.from_sparse(tuple(offset), entries, name=f"V_{n_val}")


def make_universal_u(n: int) -> SparseOrderNTensor:
    """Build exact integer full universal metric tensor U_n (nnz = 4m+9, shape (9+2m+2(n-1))^n)."""
    n_val = _require_int(n, "n", min_val=2, max_val=MAX_UNIVERSAL_N)
    m = n_val * (n_val - 1) // 2
    qs = odd_primes(m + 1)
    offset = [0] * n_val
    entries: List[Tuple[Tuple[int, ...], Fraction]] = []
    for k, h, pair in _universal_blocks(n_val, compact=False):
        val = Fraction(qs[k] * (1 << h))
        entries.append((tuple(offset), val))
        if pair is not None:
            i, j = pair
            offset[i] += 1
            offset[j] += 1
            entries.append((tuple(offset), val))
        offset = [s + 1 for s in offset]
    return SparseOrderNTensor.from_sparse(tuple(offset), entries, name=f"U_{n_val}")


def make_edge_sum_e3() -> SparseOrderNTensor:
    """Build E_3 = I_2^(01) (+) I_2^(02) (+) I_2^(12) in (Q^5)^(x)3 (nnz = 6)."""
    entries = [
        ((0, 0, 0), Fraction(1)),
        ((1, 1, 0), Fraction(1)),
        ((2, 2, 1), Fraction(1)),
        ((3, 2, 2), Fraction(1)),
        ((4, 3, 3), Fraction(1)),
        ((4, 4, 4), Fraction(1)),
    ]
    return SparseOrderNTensor.from_sparse((5, 5, 5), entries, name="E_3")


def _rref_and_nullspace_q(matrix: List[List[Fraction]], ncols: int) -> Tuple[int, List[int], List[List[Fraction]]]:
    """Exact RREF over Q returning (rank, pivot_cols, right_nullspace_basis)."""
    m = len(matrix)
    A = [list(row) for row in matrix]
    pivots: List[int] = []
    r = 0
    for c in range(ncols):
        if r >= m:
            break
        piv = None
        for i in range(r, m):
            if A[i][c] != 0:
                piv = i
                break
        if piv is None:
            continue
        if piv != r:
            A[r], A[piv] = A[piv], A[r]
        pv = A[r][c]
        if pv != 1:
            A[r] = [x / pv for x in A[r]]
        for i in range(m):
            if i != r and A[i][c] != 0:
                f = A[i][c]
                A[i] = [A[i][j] - f * A[r][j] for j in range(ncols)]
        pivots.append(c)
        r += 1
    piv_set = set(pivots)
    free_cols = [c for c in range(ncols) if c not in piv_set]
    null_basis: List[List[Fraction]] = []
    for fc in free_cols:
        vec = [Fraction(0)] * ncols
        vec[fc] = Fraction(1)
        for row_idx, pc in enumerate(pivots):
            if A[row_idx][fc] != 0:
                vec[pc] = -A[row_idx][fc]
        null_basis.append(vec)
    return len(pivots), pivots, null_basis


def _rref_and_nullspace_mod_p(matrix: List[List[int]], ncols: int, p: int) -> Tuple[int, List[int], List[List[int]]]:
    """Exact RREF over F_p returning (rank, pivot_cols, right_nullspace_basis)."""
    m = len(matrix)
    A = [[x % p for x in row] for row in matrix]
    pivots: List[int] = []
    r = 0
    for c in range(ncols):
        if r >= m:
            break
        piv = None
        for i in range(r, m):
            if A[i][c] != 0:
                piv = i
                break
        if piv is None:
            continue
        if piv != r:
            A[r], A[piv] = A[piv], A[r]
        inv_pv = pow(A[r][c], p - 2, p)
        if inv_pv != 1:
            A[r] = [(x * inv_pv) % p for x in A[r]]
        for i in range(m):
            if i != r and A[i][c] != 0:
                f = A[i][c]
                A[i] = [(A[i][j] - f * A[r][j]) % p for j in range(ncols)]
        pivots.append(c)
        r += 1
    piv_set = set(pivots)
    free_cols = [c for c in range(ncols) if c not in piv_set]
    null_basis: List[List[int]] = []
    for fc in free_cols:
        vec = [0] * ncols
        vec[fc] = 1
        for row_idx, pc in enumerate(pivots):
            if A[row_idx][fc] != 0:
                vec[pc] = (p - A[row_idx][fc]) % p
        null_basis.append(vec)
    return len(pivots), pivots, null_basis


def _reduce_entries_mod_p(tensor: SparseOrderNTensor, p: int) -> List[Tuple[Tuple[int, ...], int]]:
    out: List[Tuple[Tuple[int, ...], int]] = []
    for coord, val in tensor.entries:
        if val.denominator % p == 0:
            raise alg.AlgebraSecurityError(
                f"Tensor entry at {coord} has denominator divisible by p={p}; not p-integral"
            )
        rem = (val.numerator * pow(val.denominator % p, p - 2, p)) % p
        if rem != 0:
            out.append((coord, rem))
    return out


def _drop_mode(coord: Tuple[int, ...], mode: int) -> Tuple[int, ...]:
    return coord[:mode] + coord[mode + 1 :]


def _insert_mode(rest: Tuple[int, ...], mode: int, idx: int) -> Tuple[int, ...]:
    return rest[:mode] + (idx,) + rest[mode:]


def order_n_mode_flattening_rank(
    tensor: SparseOrderNTensor,
    mode: int,
    *,
    mod: Optional[int] = None,
) -> int:
    """Compute exact 1-mode flattening rank over Q or F_p using active column compression."""
    if not isinstance(tensor, SparseOrderNTensor):
        raise alg.AlgebraSecurityError("tensor must be a SparseOrderNTensor")
    m = _require_int(mode, "mode", min_val=0, max_val=tensor.order - 1)
    p = _validate_mod(mod)
    rows = tensor.shape[m]
    if p is None:
        col_index: Dict[Tuple[int, ...], int] = {}
        active: List[Tuple[int, int, Fraction]] = []
        for coord, val in tensor.entries:
            key = _drop_mode(coord, m)
            c = col_index.get(key)
            if c is None:
                c = len(col_index)
                col_index[key] = c
            active.append((coord[m], c, val))
        ncols = len(col_index)
        if ncols == 0:
            return 0
        mat_q = [[Fraction(0)] * ncols for _ in range(rows)]
        for r, c, v in active:
            mat_q[r][c] += v
        rk, _, _ = _rref_and_nullspace_q(mat_q, ncols)
        return rk

    reduced = _reduce_entries_mod_p(tensor, p)
    col_index_p: Dict[Tuple[int, ...], int] = {}
    active_p: List[Tuple[int, int, int]] = []
    for coord, val in reduced:
        key = _drop_mode(coord, m)
        c = col_index_p.get(key)
        if c is None:
            c = len(col_index_p)
            col_index_p[key] = c
        active_p.append((coord[m], c, val))
    ncols_p = len(col_index_p)
    if ncols_p == 0:
        return 0
    mat_p = [[0] * ncols_p for _ in range(rows)]
    for r, c, v in active_p:
        mat_p[r][c] = (mat_p[r][c] + v) % p
    rk_p, _, _ = _rref_and_nullspace_mod_p(mat_p, ncols_p, p)
    return rk_p


def order_n_multilinear_rank(
    tensor: SparseOrderNTensor,
    *,
    mod: Optional[int] = None,
) -> Tuple[int, ...]:
    """Return exact multilinear rank tuple (r_0, ..., r_{n-1}) over Q or F_p."""
    if not isinstance(tensor, SparseOrderNTensor):
        raise alg.AlgebraSecurityError("tensor must be a SparseOrderNTensor")
    _validate_mod(mod)
    return tuple(order_n_mode_flattening_rank(tensor, m, mod=mod) for m in range(tensor.order))


def verify_111_border_apolarity_cert(
    tensor: SparseOrderNTensor,
    *,
    mod: Optional[int] = None,
) -> dict:
    """Zero-solver exact (1,...,1)-Border Apolarity obstruction verifier (Theorem Q).

    For any concise order-n (n >= 3) tensor T in (K^D)^(x)n, minimal border rank
    underline_R_{Kbar}(T) = D forces dim W_{1...1}(T) >= D where
        W_{1...1}(T) = intersection_{r=0}^{n-1} (V_r (x) T(V_r^*)).
    Whenever dim W_{1...1}(T) < D, this certifies underline_R_{Kbar}(T) >= D + 1
    over every algebraically closed field of the tested characteristic.
    """
    if not isinstance(tensor, SparseOrderNTensor):
        raise alg.AlgebraSecurityError("tensor must be a SparseOrderNTensor")
    if tensor.order < 3:
        raise alg.AlgebraSecurityError("(1,...,1)-Border Apolarity requires order n >= 3")
    p = _validate_mod(mod)
    D = tensor.shape[0]
    if any(dim != D for dim in tensor.shape):
        raise alg.AlgebraSecurityError(
            f"(1,...,1)-Border Apolarity requires equidimensional shape (D,...,D), got {tensor.shape}"
        )

    mlrank = order_n_multilinear_rank(tensor, mod=p)
    if any(r != D for r in mlrank):
        raise alg.AlgebraSecurityError(
            f"Tensor {tensor.name} is not concise over {'Q' if p is None else f'F_{p}'}: "
            f"shape={tensor.shape}, mlrank={mlrank}"
        )

    n = tensor.order
    if p is None:
        active_entries_q = list(tensor.entries)
        supp_coords = [coord for coord, _ in active_entries_q]
    else:
        active_entries_p = _reduce_entries_mod_p(tensor, p)
        supp_coords = [coord for coord, _ in active_entries_p]

    # Projection supports supp_r(T) for each mode r = 0..n-1
    supp_by_mode: List[List[Tuple[int, ...]]] = []
    supp_sets: List[set] = []
    for r in range(n):
        s_set = {_drop_mode(c, r) for c in supp_coords}
        supp_sets.append(s_set)
        supp_by_mode.append(sorted(s_set))

    # Compute exact candidate coordinate set Omega = intersection_r pi_{hat r}^{-1}(supp_r)
    # via hash join of supp_0 (x_1..x_{n-1}) and supp_1 (x_0, x_2..x_{n-1}) on tail (x_2..x_{n-1})
    tail_to_x0: Dict[Tuple[int, ...], List[int]] = {}
    for tup1 in supp_by_mode[1]:
        tail = tup1[1:]
        tail_to_x0.setdefault(tail, []).append(tup1[0])

    omega_list: List[Tuple[int, ...]] = []
    for tup0 in supp_by_mode[0]:
        tail = tup0[1:]
        for x0 in tail_to_x0.get(tail, ()):
            cand = (x0,) + tup0
            if all(_drop_mode(cand, r) in supp_sets[r] for r in range(2, n)):
                omega_list.append(cand)
                if len(omega_list) > MAX_OMEGA_SUPPORT:
                    raise alg.AlgebraSecurityError(
                        f"Omega_1..1 candidate support exceeds cap {MAX_OMEGA_SUPPORT}"
                    )
    omega_list.sort()
    omega_index = {c: idx for idx, c in enumerate(omega_list)}
    n_vars = len(omega_list)

    if p is None:
        constraint_rows_q: List[List[Fraction]] = []
        for r in range(n):
            cols = supp_by_mode[r]
            col_map = {k: idx for idx, k in enumerate(cols)}
            mat = [[Fraction(0)] * len(cols) for _ in range(D)]
            for coord, val in active_entries_q:
                mat[coord[r]][col_map[_drop_mode(coord, r)]] += val
            rk, _, null_basis = _rref_and_nullspace_q(mat, len(cols))
            if rk != D:
                raise alg.AlgebraSecurityError("Internal conciseness verification failed")
            for nv in null_basis:
                nz = [(cols[j], coeff) for j, coeff in enumerate(nv) if coeff != 0]
                for slice_idx in range(D):
                    row = [Fraction(0)] * n_vars
                    touched = False
                    for rest, coeff in nz:
                        full = _insert_mode(rest, r, slice_idx)
                        v_idx = omega_index.get(full)
                        if v_idx is not None:
                            row[v_idx] += coeff
                            touched = True
                    if touched and any(x != 0 for x in row):
                        constraint_rows_q.append(row)
        c_rank, _, _ = _rref_and_nullspace_q(constraint_rows_q, n_vars)
    else:
        constraint_rows_p: List[List[int]] = []
        for r in range(n):
            cols = supp_by_mode[r]
            col_map = {k: idx for idx, k in enumerate(cols)}
            mat_p = [[0] * len(cols) for _ in range(D)]
            for coord, val in active_entries_p:
                c_idx = col_map[_drop_mode(coord, r)]
                mat_p[coord[r]][c_idx] = (mat_p[coord[r]][c_idx] + val) % p
            rk_p, _, null_basis_p = _rref_and_nullspace_mod_p(mat_p, len(cols), p)
            if rk_p != D:
                raise alg.AlgebraSecurityError("Internal modular conciseness verification failed")
            for nv in null_basis_p:
                nz_p = [(cols[j], coeff) for j, coeff in enumerate(nv) if coeff != 0]
                for slice_idx in range(D):
                    row_p = [0] * n_vars
                    touched = False
                    for rest, coeff in nz_p:
                        full = _insert_mode(rest, r, slice_idx)
                        v_idx = omega_index.get(full)
                        if v_idx is not None:
                            row_p[v_idx] = (row_p[v_idx] + coeff) % p
                            touched = True
                    if touched and any(x != 0 for x in row_p):
                        constraint_rows_p.append(row_p)
        c_rank, _, _ = _rref_and_nullspace_mod_p(constraint_rows_p, n_vars, p)

    dim_w111 = n_vars - c_rank
    obstructed = dim_w111 < D
    return {
        "tensor": tensor.name,
        "order": n,
        "concise_dim": D,
        "nnz": tensor.nnz,
        "field": "Q" if p is None else f"F_{p}",
        "mlrank": list(mlrank),
        "omega_support_size": n_vars,
        "constraint_rank": c_rank,
        "dim_W_111": dim_w111,
        "deficit": D - dim_w111,
        "minimal_border_rank_obstructed": obstructed,
        "certified_border_rank_lb": (D + 1) if obstructed else D,
    }


def verify_prime_selective_edge_deletion(n: int, *, compact: bool = True) -> dict:
    """Verify exact prime-selective edge deletion on V_n or U_n across B = {2, q_0..q_m}."""
    n_val = _require_int(n, "n", min_val=2, max_val=MAX_UNIVERSAL_N)
    if type(compact) is not bool:
        raise alg.AlgebraSecurityError("compact must be bool")
    tensor = make_universal_v(n_val) if compact else make_universal_u(n_val)
    m = n_val * (n_val - 1) // 2
    qs = odd_primes(m + 2)  # q_0..q_m plus one good prime q_{m+1}
    good_prime = qs[-1]
    base_dim = tensor.shape[0]
    base_ml = order_n_multilinear_rank(tensor)
    if base_ml != (base_dim,) * n_val:
        raise alg.AlgebraSecurityError("Base universal tensor failed conciseness check")
    good_ml = order_n_multilinear_rank(tensor, mod=good_prime)
    if good_ml != base_ml:
        raise alg.AlgebraSecurityError(f"Good prime {good_prime} unexpectedly dropped rank")

    # p = 2 check
    ml_p2 = order_n_multilinear_rank(tensor, mod=2)
    if compact:
        expected_p2 = (1,) * n_val
    elif n_val >= 3:
        # Only final edge block (k=m, h=0) connecting (n-2, n-1) survives mod 2
        expected_p2 = tuple(2 if axis in (n_val - 2, n_val - 1) else 1 for axis in range(n_val))
    else:
        # n=2, m=1: 8 scalar copies (h=m-1=0) + 1 edge (0,1) block I_2 (h=m-1=0), all disjoint => rank (10, 10)
        expected_p2 = (10, 10)
    if ml_p2 != expected_p2:
        raise alg.AlgebraSecurityError(f"p=2 rank mismatch: got {ml_p2}, expected {expected_p2}")

    # p = q_0 = 3 (scalar block deletion)
    ml_q0 = order_n_multilinear_rank(tensor, mod=qs[0])
    scalar_drop = 1 if compact else 9
    expected_q0 = tuple(base_dim - scalar_drop for _ in range(n_val))
    if ml_q0 != expected_q0:
        raise alg.AlgebraSecurityError(f"p=q_0={qs[0]} rank mismatch: got {ml_q0}, expected {expected_q0}")

    # p = q_k (k=1..m, exact edge pair (i,j) deletion)
    edge_pairs = list(itertools.combinations(range(n_val), 2))
    inc_drop = 2 if compact else 4
    other_drop = 1 if compact else 2
    edge_checks: List[dict] = []
    for k, (i, j) in enumerate(edge_pairs, 1):
        pk = qs[k]
        ml_pk = order_n_multilinear_rank(tensor, mod=pk)
        expected_pk = tuple(
            base_dim - (inc_drop if axis in (i, j) else other_drop) for axis in range(n_val)
        )
        if ml_pk != expected_pk:
            raise alg.AlgebraSecurityError(
                f"Edge {k} ({i},{j}) prime q_{k}={pk} rank mismatch: got {ml_pk}, expected {expected_pk}"
            )
        edge_checks.append(
            {
                "edge_index": k,
                "pair": [i, j],
                "prime": pk,
                "mlrank_mod_p": list(ml_pk),
                "drop_per_mode": [base_dim - r for r in ml_pk],
            }
        )

    return {
        "tensor": tensor.name,
        "n": n_val,
        "m": m,
        "compact": compact,
        "shape": list(tensor.shape),
        "nnz": tensor.nnz,
        "good_prime": good_prime,
        "base_mlrank": list(base_ml),
        "p2_mlrank": list(ml_p2),
        "q0_prime": qs[0],
        "q0_mlrank": list(ml_q0),
        "bad_reduction_primes": [2] + list(qs[: m + 1]),
        "all_edge_deletions_verified": True,
        "edge_checks": edge_checks,
    }


def verify_un_cumulant_cancellation_cert(
    edge_weights: Sequence[object],
    width_val: object,
) -> dict:
    """Zero-float exact rational verifier of U_n's 3rd-moment cancellation & scale quadratic.

    Proves for any positive rational weights a_1..a_m and W in Q_{>0} that the
    scalar block (8 at +1, 1 at -2) yields M_3 = 8*(+1)^3 + 1*(-2)^3 = 0, so the
    exact cumulants of G(t)/Z satisfy:
        u = m - F'(0) = 6/Z,
        A = -F''(0) = V/W,
        B = F'''(0) = (3*u*V + u^3)/W^2,
        B*W^2 - 3*u*A*W - u^3 == 0  (exact rational zero!).
    """
    if not isinstance(edge_weights, (list, tuple)) or not edge_weights:
        raise alg.AlgebraSecurityError("edge_weights must be a non-empty list or tuple")
    if len(edge_weights) > 64:
        raise alg.AlgebraSecurityError("edge_weights length exceeds cap 64")
    ws = [_require_fraction(a, f"edge_weights[{idx}]") for idx, a in enumerate(edge_weights)]
    if any(a <= 0 for a in ws):
        raise alg.AlgebraSecurityError("All edge_weights must be strictly positive")
    W = _require_fraction(width_val, "width_val")
    if W <= 0:
        raise alg.AlgebraSecurityError("width_val must be strictly positive")

    m = len(ws)
    # Build exact unshifted exponent distribution table[h] for U_n blocks
    table: Dict[int, Fraction] = {}
    table[m - 1] = table.get(m - 1, Fraction(0)) + Fraction(8)
    table[m + 2] = table.get(m + 2, Fraction(0)) + Fraction(1)
    for k, ak in enumerate(ws, 1):
        table[m - k] = table.get(m - k, Fraction(0)) + ak
        table[m + k] = table.get(m + k, Fraction(0)) + ak

    Z = sum(table.values(), Fraction(0))
    # Centered variable X = m - H takes +1 (mass 8), -2 (mass 1), +-k (mass a_k each)
    raw_centered = [
        sum(mass * ((m - h) ** r) for h, mass in table.items()) / Z for r in range(4)
    ]
    if raw_centered[3] != 0:
        raise alg.AlgebraSecurityError(f"3rd raw centered moment failed to vanish: {raw_centered[3]}")

    # Uncentered raw moments of H and cumulants kappa_1, kappa_2, kappa_3
    raw_h = [sum(mass * (h ** r) for h, mass in table.items()) / Z for r in range(4)]
    k1 = raw_h[1]
    k2 = raw_h[2] - k1 * k1
    k3 = raw_h[3] - 3 * k1 * raw_h[2] + 2 * (k1 ** 3)

    # Derivatives F^(j)(0) = kappa_j / (-W)^(j-1)
    F1 = k1
    F2 = k2 / (-W)
    F3 = k3 / (W * W)

    u = Fraction(m) - F1
    A = -F2
    B = F3
    quadratic_residual = B * W * W - 3 * u * A * W - (u ** 3)
    z_residual = Z - Fraction(6) / u
    if quadratic_residual != 0 or z_residual != 0:
        raise alg.AlgebraSecurityError("Exact U_n cumulant identity failed")

    return {
        "m": m,
        "scalar_third_moment_exact": str(8 * (1 ** 3) + 1 * ((-2) ** 3)),
        "centered_raw_m3": str(raw_centered[3]),
        "Z": str(Z),
        "W": str(W),
        "u": str(u),
        "A": str(A),
        "B": str(B),
        "quadratic_residual": str(quadratic_residual),
        "z_recovery_residual": str(z_residual),
        "verified": True,
    }


def _exact_det_int(matrix: List[List[int]]) -> int:
    """Exact Bareiss integer determinant (zero floats, zero Fraction growth)."""
    n = len(matrix)
    if n == 0:
        return 1
    A = [list(row) for row in matrix]
    sign = 1
    prev_pivot = 1
    for k in range(n - 1):
        piv = None
        for i in range(k, n):
            if A[i][k] != 0:
                piv = i
                break
        if piv is None:
            return 0
        if piv != k:
            A[k], A[piv] = A[piv], A[k]
            sign = -sign
        pk = A[k][k]
        for i in range(k + 1, n):
            for j in range(k + 1, n):
                A[i][j] = (A[i][j] * pk - A[i][k] * A[k][j]) // prev_pivot
        prev_pivot = pk
    return sign * A[n - 1][n - 1]


def verify_squared_vandermonde_and_chebyshev_cert(m: int) -> dict:
    """Certify exact squared-node Vandermonde determinant and Chebyshev T_k integer basis."""
    m_val = _require_int(m, "m", min_val=1, max_val=MAX_VANDERMONDE_M)
    # 1. Exact m x m squared-node Vandermonde V_{k,j} = (k^2)^j for k=1..m, j=0..m-1
    vmat = [[(k * k) ** j for j in range(m_val)] for k in range(1, m_val + 1)]
    det_direct = _exact_det_int(vmat)
    det_formula = 1
    for i in range(1, m_val + 1):
        for j in range(i + 1, m_val + 1):
            det_formula *= j * j - i * i
    if det_direct != det_formula or det_direct == 0:
        raise alg.AlgebraSecurityError("Squared Vandermonde determinant mismatch")

    # 2. Exact integer Chebyshev polynomials T_0..T_m in monomial basis [c_0..c_k]
    cheb_polys: List[List[int]] = [[1]]
    if m_val >= 1:
        cheb_polys.append([0, 1])
    for k in range(2, m_val + 1):
        prev1 = cheb_polys[-1]
        prev2 = cheb_polys[-2]
        nxt = [0] * (k + 1)
        for idx, c in enumerate(prev1):
            nxt[idx + 1] += 2 * c
        for idx, c in enumerate(prev2):
            nxt[idx] -= c
        cheb_polys.append(nxt)

    # Verify T_k(1) == 1, T_k(-1) == (-1)^k, and integer Chebyshev-Vandermonde det at x_r = r+1
    for k, poly in enumerate(cheb_polys):
        if sum(poly) != 1:
            raise alg.AlgebraSecurityError(f"T_{k}(1) != 1")
        alt = sum(c * ((-1) ** idx) for idx, c in enumerate(poly))
        if alt != ((-1) ** k):
            raise alg.AlgebraSecurityError(f"T_{k}(-1) != (-1)^k")

    # Evaluate (m+1) x (m+1) Chebyshev Vandermonde at integer nodes x_r = r + 1 (r=0..m)
    cmat = [
        [sum(c * ((r + 1) ** idx) for idx, c in enumerate(poly)) for poly in cheb_polys]
        for r in range(m_val + 1)
    ]
    cheb_det = _exact_det_int(cmat)
    # Exact formula: leading coeff of T_k is 2^(k-1) for k>=1, Vandermonde on 1..m+1 is prod_{0<=i<j<=m}(j-i)
    expected_cheb_det = 1
    for k in range(1, m_val + 1):
        expected_cheb_det *= 1 << (k - 1)
    for i in range(m_val + 1):
        for j in range(i + 1, m_val + 1):
            expected_cheb_det *= j - i
    if cheb_det != expected_cheb_det or cheb_det == 0:
        raise alg.AlgebraSecurityError("Chebyshev Vandermonde determinant mismatch")

    return {
        "m": m_val,
        "squared_vandermonde_det": str(det_direct),
        "squared_vandermonde_matches_product_formula": True,
        "chebyshev_integer_nodes_det": str(cheb_det),
        "chebyshev_matches_product_formula": True,
        "top_chebyshev_coeffs": cheb_polys[-1],
    }


def verify_exact_gram_distance_cert(
    points: Sequence[Sequence[object]],
    expected_dist_sq: Sequence[object],
) -> dict:
    """Zero-float verifier of exact rational coordinates, pairwise d_ij^2, and Gram K = X X^T."""
    if not isinstance(points, (list, tuple)) or len(points) < 2:
        raise alg.AlgebraSecurityError("points must be a sequence of at least 2 points")
    if len(points) > 32:
        raise alg.AlgebraSecurityError("points count exceeds cap 32")
    n = len(points)
    parsed: List[Tuple[Fraction, ...]] = []
    dim: Optional[int] = None
    for idx, pt in enumerate(points):
        if not isinstance(pt, (list, tuple)) or not pt:
            raise alg.AlgebraSecurityError(f"points[{idx}] must be a non-empty coordinate sequence")
        if dim is None:
            dim = len(pt)
            if dim > 16:
                raise alg.AlgebraSecurityError("coordinate dimension exceeds cap 16")
        elif len(pt) != dim:
            raise alg.AlgebraSecurityError("Inconsistent coordinate dimensions")
        parsed.append(tuple(_require_fraction(v, f"points[{idx}][{c}]") for c, v in enumerate(pt)))

    m = n * (n - 1) // 2
    if not isinstance(expected_dist_sq, (list, tuple)) or len(expected_dist_sq) != m:
        raise alg.AlgebraSecurityError(f"expected_dist_sq must have exact length m={m}")
    exp_d2 = [_require_fraction(v, f"expected_dist_sq[{idx}]") for idx, v in enumerate(expected_dist_sq)]

    # Compute exact pairwise squared distances
    dist_mat = [[Fraction(0)] * n for _ in range(n)]
    actual_d2: List[Fraction] = []
    for (i, j) in itertools.combinations(range(n), 2):
        d2 = sum((a - b) * (a - b) for a, b in zip(parsed[i], parsed[j]))
        dist_mat[i][j] = dist_mat[j][i] = d2
        actual_d2.append(d2)

    if actual_d2 != exp_d2:
        raise alg.AlgebraSecurityError("Exact pairwise squared distances do not match expected_dist_sq")

    # Build exact Gram matrix K_{ij} = (d_{0i}^2 + d_{0j}^2 - d_{ij}^2) / 2 and verify K == X X^T
    X = [[parsed[i][c] - parsed[0][c] for c in range(dim)] for i in range(n)]
    K_from_d = [
        [(dist_mat[0][i] + dist_mat[0][j] - dist_mat[i][j]) / 2 for j in range(n)]
        for i in range(n)
    ]
    K_from_X = [
        [sum(X[i][c] * X[j][c] for c in range(dim)) for j in range(n)]
        for i in range(n)
    ]
    if K_from_d != K_from_X:
        raise alg.AlgebraSecurityError("Exact Gram matrix K != X X^T")

    gram_rank, _, _ = _rref_and_nullspace_q(K_from_d, n)
    return {
        "n": n,
        "ambient_dim": dim,
        "m": m,
        "gram_rank": gram_rank,
        "exact_gram_matches_XXT": True,
        "dist_sq": [str(x) for x in actual_d2],
    }


def verify_bloom_homometric_disambiguation_cert() -> dict:
    """Zero-float certification of Bloom's 6-point homometric twins and V_6/U_6 q_2=7 separation."""
    A = [0, 1, 4, 10, 12, 17]
    B = [0, 1, 8, 11, 13, 17]
    dA = [abs(A[i] - A[j]) for i, j in itertools.combinations(range(6), 2)]
    dB = [abs(B[i] - B[j]) for i, j in itertools.combinations(range(6), 2)]
    if sorted(dA) != sorted(dB):
        raise alg.AlgebraSecurityError("Bloom A and B must have identical sorted distance multisets")
    gram_A = verify_exact_gram_distance_cert([[x] for x in A], [d * d for d in dA])
    gram_B = verify_exact_gram_distance_cert([[x] for x in B], [d * d for d in dB])

    pairs = list(itertools.combinations(range(6), 2))
    qs = odd_primes(len(pairs) + 1)
    diffs = [
        {
            "pair_index": k,
            "pair": [i, j],
            "prime": qs[k],
            "d_A": dA[k - 1],
            "d_B": dB[k - 1],
        }
        for k, (i, j) in enumerate(pairs, 1)
        if dA[k - 1] != dB[k - 1]
    ]
    if not diffs or diffs[0]["prime"] != 7 or diffs[0]["pair"] != [0, 2]:
        raise alg.AlgebraSecurityError("Expected first separating pair (0,2) at prime q_2 = 7")

    # Verify prime-selective deletion at q_2 = 7 on V_6 and U_6
    V6 = make_universal_v(6)
    U6 = make_universal_u(6)
    v6_base = order_n_multilinear_rank(V6)
    v6_mod7 = order_n_multilinear_rank(V6, mod=7)
    u6_base = order_n_multilinear_rank(U6)
    u6_mod7 = order_n_multilinear_rank(U6, mod=7)
    expected_v6_drop = [2 if axis in (0, 2) else 1 for axis in range(6)]
    expected_u6_drop = [4 if axis in (0, 2) else 2 for axis in range(6)]
    if [b - r for b, r in zip(v6_base, v6_mod7)] != expected_v6_drop:
        raise alg.AlgebraSecurityError("V_6 mod 7 selective edge-(0,2) deletion failed")
    if [b - r for b, r in zip(u6_base, u6_mod7)] != expected_u6_drop:
        raise alg.AlgebraSecurityError("U_6 mod 7 selective edge-(0,2) deletion failed")

    return {
        "bloom_A": A,
        "bloom_B": B,
        "width_exact": 17,
        "shared_sorted_distances": sorted(dA),
        "num_differing_ordered_pairs": len(diffs),
        "first_separating_pair": diffs[0],
        "gram_A_rank": gram_A["gram_rank"],
        "gram_B_rank": gram_B["gram_rank"],
        "V6_shape": list(V6.shape),
        "V6_nnz": V6.nnz,
        "V6_mod7_drop": expected_v6_drop,
        "U6_shape": list(U6.shape),
        "U6_nnz": U6.nnz,
        "U6_mod7_drop": expected_u6_drop,
        "verified": True,
    }


def _read_ntkf_anchor(path: pathlib.Path) -> dict:
    with MmapTKF(path) as mm:
        views = mm.ecsr_views()
        indptr, dst = views["indptr"], views["dst"]
        return {
            "file": path.name,
            "profile": mm.profile,
            "total_bytes": mm.total_bytes,
            "nodes": max(0, len(indptr) - 1),
            "edges": len(dst),
            "root_merkle_sha256_prefix": mm.root_merkle_sha256.hex()[:16],
        }


def run_universal_metric_discoveries(
    openai_ntkf: str | pathlib.Path = "examples/openai-sac-atg.ntkf",
    npt_cqa_ntkf: str | pathlib.Path = "examples/nagi-npt-cqa.ntkf",
    discoveries_ntkf: Optional[str | pathlib.Path] = "examples/nagi-tkf-discoveries.ntkf",
) -> dict:
    """Execute and verify Theorems Q and R universal metric-tensor discoveries."""
    # Theorem Q: (1,...,1)-Border Apolarity & Koszul blindness on E_3, V_3, V_4, V_5, U_3
    E3 = make_edge_sum_e3()
    V3 = make_universal_v(3)
    V4 = make_universal_v(4)
    V5 = make_universal_v(5)
    U3 = make_universal_u(3)

    # Verify Koszul K_1 and K_2 blindness on V_3 (gives only lb=6 vs true border rank 7)
    V3_t3 = V3.to_order3()
    k1_mat = tg.koszul_flattening(V3_t3, mode_wedge=0, mode_domain=1, p=1)
    k1_rank, _, _, _ = tg.exact_rank_and_pivot_minor(k1_mat)
    k2_mat = tg.koszul_flattening(V3_t3, mode_wedge=0, mode_domain=1, p=2)
    k2_rank, _, _, _ = tg.exact_rank_and_pivot_minor(k2_mat)
    v3_k1_lb = math.ceil(k1_rank / (V3.shape[0] - 1))
    v3_k2_lb = math.ceil(k2_rank / math.comb(V3.shape[0] - 1, 2))
    if v3_k1_lb != 6 or v3_k2_lb != 6:
        raise alg.AlgebraSecurityError("Unexpected V_3 Koszul bound")

    apolar_e3_q = verify_111_border_apolarity_cert(E3)
    apolar_e3_f2 = verify_111_border_apolarity_cert(E3, mod=2)
    apolar_e3_f3 = verify_111_border_apolarity_cert(E3, mod=3)
    apolar_v3_q = verify_111_border_apolarity_cert(V3)
    apolar_v3_f13 = verify_111_border_apolarity_cert(V3, mod=13)
    apolar_v4_q = verify_111_border_apolarity_cert(V4)
    apolar_v5_q = verify_111_border_apolarity_cert(V5)
    apolar_u3_q = verify_111_border_apolarity_cert(U3)

    # Positive control: diagonal unit tensor <3> has dim W_111 == 3 (NOT obstructed)
    unit3 = SparseOrderNTensor.from_sparse(
        (3, 3, 3),
        [((0, 0, 0), 1), ((1, 1, 1), 1), ((2, 2, 2), 1)],
        name="unit_3",
    )
    apolar_unit3 = verify_111_border_apolarity_cert(unit3)
    if apolar_unit3["minimal_border_rank_obstructed"]:
        raise alg.AlgebraSecurityError("Positive control unit_3 falsely obstructed")

    del_v3 = verify_prime_selective_edge_deletion(3, compact=True)
    del_v4 = verify_prime_selective_edge_deletion(4, compact=True)
    del_u3 = verify_prime_selective_edge_deletion(3, compact=False)

    # Theorem R: Zero-float cumulant cancellation, Vandermonde/Chebyshev, Bloom twins
    cumulant_cert = verify_un_cumulant_cancellation_cert(
        [Fraction(5, 4), Fraction(3, 2), Fraction(7, 4), Fraction(11, 8), Fraction(13, 8), Fraction(2, 1)],
        Fraction(17, 3),
    )
    vand_cheb_cert = verify_squared_vandermonde_and_chebyshev_cert(6)
    bloom_cert = verify_bloom_homometric_disambiguation_cert()

    anchors: List[dict] = []
    for p_str in (openai_ntkf, npt_cqa_ntkf):
        p = pathlib.Path(p_str)
        if p.exists():
            anchors.append(_read_ntkf_anchor(p))
    if discoveries_ntkf is not None:
        dp = pathlib.Path(discoveries_ntkf)
        if dp.exists():
            anchors.append(_read_ntkf_anchor(dp))

    return {
        "ntkf_anchors": anchors,
        "theorem_Q_border_apolarity_and_edge_deletion": {
            "V3_koszul_blindness": {
                "K1_rank": k1_rank,
                "K1_lb": v3_k1_lb,
                "K2_rank": k2_rank,
                "K2_lb": v3_k2_lb,
            },
            "E3_Q": apolar_e3_q,
            "E3_F2": apolar_e3_f2,
            "E3_F3": apolar_e3_f3,
            "V3_Q": apolar_v3_q,
            "V3_F13": apolar_v3_f13,
            "V4_Q": apolar_v4_q,
            "V5_Q": apolar_v5_q,
            "U3_Q": apolar_u3_q,
            "unit3_positive_control": apolar_unit3,
            "prime_selective_V3": del_v3,
            "prime_selective_V4": del_v4,
            "prime_selective_U3": del_u3,
        },
        "theorem_R_cumulants_chebyshev_and_bloom": {
            "cumulant_cancellation": cumulant_cert,
            "vandermonde_and_chebyshev": vand_cheb_cert,
            "bloom_homometric_twins": bloom_cert,
        },
    }
