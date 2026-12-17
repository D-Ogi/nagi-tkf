"""NAGI-TKF: Universal Smith-Partition Complexity Frontier & Pairwise Dichotomy (Theorems S-T).

Pure-stdlib exact-integer/rational verification layer (zero third-party dependencies,
zero floating-point arithmetic in any verifier).

Provides two complementary certified theorem families:

- Theorem S (Universal Smith-Partition Complexity Frontier & (n+1)-Entry Sharpness):
  * Exact zero-float integer DP for the cumulative partition count N(B) = sum_{k=0}^B p(k)
    and exact pigeonhole collision lower bound ceil((2^(n-1) - 1) / N(B_cap)), certifying
    N(1024) = 1,593,246,994,423,919,853,229,575,685,224,004 and >= 106,789 colliding
    labeled distance matrices sharing one identical L_2(lambda) profile at n=128, s<=128, C<=128.
  * Self-certifying pure-stdlib exact integer Smith Normal Form (exact_snf_int) verifying
    U * A * V == diag(d_1, ..., d_r), |det(U)| = |det(V)| = 1, and d_1 | d_2 | ... | d_r,
    plus exact multiplicative Hadamard-Smith budget check 2^r * prod(d_j) <= prod_{x!=0}(2|x|).
  * Sharpness construction (make_two_site_sharpness_tensor) with exact n + 1 entries
    achieving 100% SNF separation of all 2^(n-1) - 1 non-empty two-site partitions across
    q primes for 1 <= q <= n - 1, matching B = O(n^2 ln(q+1) / q) on two sites.

- Theorem T (Sharp Pairwise-Edge Dichotomy: Generic 3n-6 Trilateration vs Pairwise Reflection):
  * Positive generic side: K_3 union K_{3, n-3} has 3n - 6 edges (nnz = 6n - 11 = O(n) for V_G)
    and uniquely reconstructs all n(n-1)/2 pairwise squared distances in exact rational arithmetic
    whenever the 3 anchor points are non-collinear (exact nonzero 2x2 area determinant).
  * Negative degenerate side: for EVERY simple graph G with minimum degree delta(G) <= n - 3
    (hence every graph with |E| < n(n-2)/2, including every O(n)-edge graph for large n),
    an explicit exact-integer asymmetric reflection construction yields two configurations P_1, P_2
    with ALL n points pairwise distinct (min d(P_1) >= 2, min d(P_2) = 1), identical convex hull
    and half-perimeter W, identical exact squared distances on EVERY edge e in E(G), yet strictly
    distinct UNLABELED distance multisets (blocking reconstruction even with unbounded weights C
    and all primes q = infinity).
"""

from __future__ import annotations

import itertools
import math
import pathlib
from fractions import Fraction
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

from . import algebra as alg
from . import tensor_geometry as tg
from . import tensor_universal as tu

MAX_PARTITION_B = 4096
MAX_SNF_DIM = 32
MAX_SHARPNESS_N = 8
MAX_GRAPH_N = 32
MAX_WEIGHTED_W_N = 7
MAX_WIDTH_M = 6
MAX_WIDTH_PROOF_NODES = 10_000
MAX_CAR_Q = 6
MAX_SUPPORT_DIRS = 256
MAX_SNF_INTERMEDIATE_BITS = 65_536


MAX_DECIMAL_FORMAT_BITS = 14000


def _format_int_safe(val: int) -> str:
    """Lossless integer serialization immune to Python int_max_str_digits (4300-digit) ValueError."""
    if val.bit_length() <= MAX_DECIMAL_FORMAT_BITS:
        return str(val)
    return hex(val)


def _format_fraction_safe(val: Fraction) -> str:
    """Lossless rational serialization immune to Python int_max_str_digits ValueError."""
    num_s = _format_int_safe(val.numerator)
    if val.denominator == 1:
        return num_s
    return f"{num_s}/{_format_int_safe(val.denominator)}"


def _require_int(
    value: object,
    label: str,
    *,
    min_val: Optional[int] = None,
    max_val: Optional[int] = None,
    max_bits: Optional[int] = alg.MAX_RATIONAL_BITS,
) -> int:
    if type(value) is not int:
        raise alg.AlgebraSecurityError(f"{label} must be an exact int (not bool/float)")
    if max_bits is not None and value.bit_length() > max_bits:
        raise alg.AlgebraSecurityError(f"{label} bit-length exceeds {max_bits}")
    if min_val is not None and value < min_val:
        raise alg.AlgebraSecurityError(f"{label} must be >= {min_val}, got {value}")
    if max_val is not None and value > max_val:
        raise alg.AlgebraSecurityError(f"{label} must be <= {max_val}, got {value}")
    return value


def _require_fraction(value: object, label: str) -> Fraction:
    if type(value) is Fraction or type(value) is int:
        return alg.parse_rational(value, label)
    raise alg.AlgebraSecurityError(f"{label} must be exact int or Fraction (floats/bools/subclasses rejected)")


def exact_first_primes(count_needed: int) -> Tuple[int, ...]:
    """Return the first `count_needed` primes starting at 2 (2, 3, 5, 7, ...)."""
    k = _require_int(count_needed, "count_needed", min_val=0, max_val=256)
    if k == 0:
        return ()
    return (2,) + tu.odd_primes(k - 1)


def exact_partition_cumulative_count(max_sum: int) -> int:
    """Compute exact N(B) = sum_{k=0}^B p(k) (with p(0)=1) in exact integer arithmetic."""
    B = _require_int(max_sum, "max_sum", min_val=0, max_val=MAX_PARTITION_B)
    p = [1] + [0] * B
    for j in range(1, B + 1):
        for k in range(j, B + 1):
            p[k] += p[k - j]
    return sum(p)


def ceil_log2_2c(max_abs_coeff: int) -> int:
    """Exact integer ceil(log_2(2 * C)) = 1 + (C - 1).bit_length() for integer C >= 1."""
    C = _require_int(max_abs_coeff, "max_abs_coeff", min_val=1)
    if C.bit_length() > alg.MAX_RATIONAL_BITS:
        raise alg.AlgebraSecurityError(f"max_abs_coeff bit length exceeds {alg.MAX_RATIONAL_BITS}")
    return 1 + (C - 1).bit_length()


def verify_partition_pigeonhole_cert(n: int, nnz_cap: int, max_abs_coeff: int) -> dict:
    """Zero-float pigeonhole collision certifier for single-prime (p=2) two-site reconstruction.

    Proves for any arbitrary order-n integer tensor with <= nnz_cap nonzero entries of
    magnitude <= max_abs_coeff that B = sum log_2(2|x|) <= B_cap = nnz_cap * ceil(log_2(2C)),
    hence at most N(B_cap) distinct L_2(lambda) profiles can arise across the 2^(n-1) - 1
    non-empty two-site placements.
    """
    n_val = _require_int(n, "n", min_val=2, max_val=512)
    s_val = _require_int(nnz_cap, "nnz_cap", min_val=1, max_val=MAX_PARTITION_B)
    c_bits = ceil_log2_2c(max_abs_coeff)
    b_cap = s_val * c_bits
    if b_cap > MAX_PARTITION_B:
        raise alg.AlgebraSecurityError(f"Budget B_cap={b_cap} exceeds exact DP cap {MAX_PARTITION_B}")

    total_placements = (1 << (n_val - 1)) - 1
    n_profiles_ub = exact_partition_cumulative_count(b_cap)
    # Exact integer ceil(total_placements / n_profiles_ub)
    min_colliding_matrices = (total_placements + n_profiles_ub - 1) // n_profiles_ub
    impossible = total_placements > n_profiles_ub

    return {
        "n": n_val,
        "nnz_cap": s_val,
        "max_abs_coeff": _format_int_safe(max_abs_coeff),
        "ceil_log2_2C": c_bits,
        "B_cap": b_cap,
        "distinct_two_site_matrices": _format_int_safe(total_placements),
        "N_B_upper_bound": _format_int_safe(n_profiles_ub),
        "min_colliding_matrices_sharing_L2": _format_int_safe(min_colliding_matrices),
        "single_prime_reconstruction_impossible": impossible,
    }


def _mat_mul_int(A: List[List[int]], B: List[List[int]]) -> List[List[int]]:
    m = len(A)
    k = len(B)
    n = len(B[0]) if k > 0 else 0
    return [
        [sum(A[i][t] * B[t][j] for t in range(k)) for j in range(n)]
        for i in range(m)
    ]


def _identity_int(n: int) -> List[List[int]]:
    return [[1 if i == j else 0 for j in range(n)] for i in range(n)]


def exact_snf_int(matrix: Sequence[Sequence[object]]) -> Tuple[Tuple[int, ...], List[List[int]], List[List[int]]]:
    """Self-certifying exact integer Smith Normal Form (pure stdlib, zero floats).

    Returns (invariant_factors, U, V) where:
      - U in GL_m(Z) (|det(U)| == 1), V in GL_n(Z) (|det(V)| == 1),
      - U * A * V == diag(d_1, ..., d_r, 0, ..., 0),
      - d_i > 0 and d_{i+1} % d_i == 0 for all 0 <= i < r - 1.
    """
    if not isinstance(matrix, (list, tuple)) or not matrix:
        raise alg.AlgebraSecurityError("matrix must be a non-empty 2D sequence of ints")
    m = len(matrix)
    if m > MAX_SNF_DIM:
        raise alg.AlgebraSecurityError(f"SNF row count {m} exceeds cap {MAX_SNF_DIM}")
    if not isinstance(matrix[0], (list, tuple)) or not matrix[0]:
        raise alg.AlgebraSecurityError("matrix rows must be non-empty sequences")
    n = len(matrix[0])
    if n > MAX_SNF_DIM:
        raise alg.AlgebraSecurityError(f"SNF col count {n} exceeds cap {MAX_SNF_DIM}")

    A0: List[List[int]] = []
    for r_idx, row in enumerate(matrix):
        if not isinstance(row, (list, tuple)) or len(row) != n:
            raise alg.AlgebraSecurityError(f"Row {r_idx} has inconsistent length")
        parsed_row: List[int] = []
        for c_idx, val in enumerate(row):
            iv = _require_int(val, f"matrix[{r_idx}][{c_idx}]")
            if iv.bit_length() > alg.MAX_RATIONAL_BITS:
                raise alg.AlgebraSecurityError("SNF input integer exceeds bit-length cap")
            parsed_row.append(iv)
        A0.append(parsed_row)

    A = [list(r) for r in A0]
    U = _identity_int(m)
    V = _identity_int(n)

    def swap_rows(i: int, j: int) -> None:
        if i != j:
            A[i], A[j] = A[j], A[i]
            U[i], U[j] = U[j], U[i]

    def swap_cols(i: int, j: int) -> None:
        if i != j:
            for row in A:
                row[i], row[j] = row[j], row[i]
            for row in V:
                row[i], row[j] = row[j], row[i]

    def neg_row(i: int) -> None:
        A[i] = [-x for x in A[i]]
        U[i] = [-x for x in U[i]]

    def add_row_mul(dst: int, src: int, q: int) -> None:
        if q == 0:
            return
        new_a = [A[dst][j] + q * A[src][j] for j in range(n)]
        new_u = [U[dst][j] + q * U[src][j] for j in range(m)]
        if any(x.bit_length() > MAX_SNF_INTERMEDIATE_BITS for x in new_a) or any(
            x.bit_length() > MAX_SNF_INTERMEDIATE_BITS for x in new_u
        ):
            raise alg.AlgebraSecurityError(f"SNF intermediate row bit-length exceeds {MAX_SNF_INTERMEDIATE_BITS}")
        A[dst] = new_a
        U[dst] = new_u

    def add_col_mul(dst: int, src: int, q: int) -> None:
        if q == 0:
            return
        for i in range(m):
            nv = A[i][dst] + q * A[i][src]
            if nv.bit_length() > MAX_SNF_INTERMEDIATE_BITS:
                raise alg.AlgebraSecurityError(f"SNF intermediate col bit-length exceeds {MAX_SNF_INTERMEDIATE_BITS}")
            A[i][dst] = nv
        for i in range(n):
            nv = V[i][dst] + q * V[i][src]
            if nv.bit_length() > MAX_SNF_INTERMEDIATE_BITS:
                raise alg.AlgebraSecurityError(f"SNF intermediate V bit-length exceeds {MAX_SNF_INTERMEDIATE_BITS}")
            V[i][dst] = nv

    limit = min(m, n)
    rank = 0
    for k in range(limit):
        while True:
            # 1. Pick nonzero entry of smallest absolute value in submatrix A[k:, k:]
            best_pos: Optional[Tuple[int, int]] = None
            best_abs = 0
            for i in range(k, m):
                for j in range(k, n):
                    v = abs(A[i][j])
                    if v > 0 and (best_pos is None or v < best_abs):
                        best_pos = (i, j)
                        best_abs = v
            if best_pos is None:
                break
            swap_rows(k, best_pos[0])
            swap_cols(k, best_pos[1])
            if A[k][k] < 0:
                neg_row(k)

            # 2. Reduce row k and col k using pivot A[k][k]
            piv = A[k][k]
            changed = False
            for i in range(k + 1, m):
                if A[i][k] != 0:
                    q = A[i][k] // piv
                    add_row_mul(i, k, -q)
                    if A[i][k] != 0:
                        changed = True
            if changed:
                continue

            for j in range(k + 1, n):
                if A[k][j] != 0:
                    q = A[k][j] // piv
                    add_col_mul(j, k, -q)
                    if A[k][j] != 0:
                        changed = True
            if changed:
                continue

            # 3. Ensure pivot divides every entry in trailing submatrix A[k+1:, k+1:]
            bad_cell: Optional[Tuple[int, int]] = None
            for i in range(k + 1, m):
                for j in range(k + 1, n):
                    if A[i][j] % piv != 0:
                        bad_cell = (i, j)
                        break
                if bad_cell is not None:
                    break
            if bad_cell is not None:
                add_row_mul(k, bad_cell[0], 1)
                continue
            break

        if A[k][k] == 0:
            break
        if A[k][k] < 0:
            neg_row(k)
        rank = k + 1

    diag = tuple(A[i][i] for i in range(rank))

    # Self-certification (zero trust): verify unimodularity, U*A0*V == diag, and divisibility chain
    if abs(tu._exact_det_int(U)) != 1 or abs(tu._exact_det_int(V)) != 1:
        raise alg.AlgebraSecurityError("SNF internal unimodularity verification failed")
    prod = _mat_mul_int(_mat_mul_int(U, A0), V)
    for i in range(m):
        for j in range(n):
            expected = diag[i] if (i == j and i < rank) else 0
            if prod[i][j] != expected:
                raise alg.AlgebraSecurityError("SNF internal U*A*V == D verification failed")
    for idx in range(len(diag) - 1):
        if diag[idx] <= 0 or diag[idx + 1] % diag[idx] != 0:
            raise alg.AlgebraSecurityError("SNF divisibility chain verification failed")
    if diag and diag[-1] <= 0:
        raise alg.AlgebraSecurityError("SNF invariant factors must be positive")

    return diag, U, V


def _vp(val: int, p: int) -> int:
    k = 0
    x = abs(val)
    while x > 0 and x % p == 0:
        x //= p
        k += 1
    return k


def verify_hadamard_smith_budget_cert(matrix: Sequence[Sequence[object]]) -> dict:
    """Certify exact integer Hadamard-Smith divisibility budget 2^r * prod(d_j) <= prod_{x!=0}(2|x|)."""
    diag, _, _ = exact_snf_int(matrix)
    r = len(diag)
    lhs = (1 << r) * math.prod(diag) if r > 0 else 1
    rhs = 1
    nnz = 0
    for row in matrix:
        for val in row:
            iv = int(val)
            if iv != 0:
                nnz += 1
                rhs *= 2 * abs(iv)
    if lhs > rhs:
        raise alg.AlgebraSecurityError("Hadamard-Smith multiplicative budget violated")
    return {
        "rank": r,
        "nnz": nnz,
        "invariant_factors": [_format_int_safe(d) for d in diag],
        "lhs_2r_prod_d": _format_int_safe(lhs),
        "rhs_prod_2abs_x": _format_int_safe(rhs),
        "hadamard_smith_holds": True,
    }


def make_two_site_sharpness_tensor(n: int, q: int) -> Tuple[tu.SparseOrderNTensor, Tuple[int, ...], Dict[int, Tuple[int, int]]]:
    """Build the (n+1)-entry two-site sharpness tensor for (n, q) (1 <= q <= n - 1).

    Axis 0 (label 1) has dimension n + 1; axes 1..n-1 (labels 2..n) have dimension 3.
    Labels 2..n are partitioned into q balanced groups assigned the first q primes
    p_1=2, p_2=3, ..., p_q with weights 4 * p_g^h.
    Returns (tensor, primes_used, label_to_group_and_h).
    """
    n_val = _require_int(n, "n", min_val=2, max_val=MAX_SHARPNESS_N)
    q_val = _require_int(q, "q", min_val=1, max_val=n_val - 1)
    ps = exact_first_primes(q_val)

    # Balanced contiguous partition of labels 2..n into q groups
    num_labels = n_val - 1
    base_sz = num_labels // q_val
    rem = num_labels % q_val
    label_meta: Dict[int, Tuple[int, int]] = {}
    cur_label = 2
    for g_idx in range(q_val):
        sz = base_sz + (1 if g_idx < rem else 0)
        for h in range(1, sz + 1):
            label_meta[cur_label] = (g_idx, h)
            cur_label += 1

    shape = (n_val + 1,) + (3,) * (n_val - 1)
    entries: List[Tuple[Tuple[int, ...], Fraction]] = [
        ((0,) + (0,) * (n_val - 1), Fraction(1)),
        ((1,) + (2,) * (n_val - 1), Fraction(2)),
    ]
    for label in range(2, n_val + 1):
        g_idx, h = label_meta[label]
        w = 4 * (ps[g_idx] ** h)
        coord = tuple([label] + [1 if ax == label else 0 for ax in range(2, n_val + 1)])
        entries.append((coord, Fraction(w)))

    tensor = tu.SparseOrderNTensor.from_sparse(shape, entries, name=f"Sharp_{n_val}_q{q_val}")
    return tensor, ps, label_meta


def verify_two_site_sharpness_cert(n: int, q: int) -> dict:
    """Exhaustively certify the (n+1)-entry sharpness tensor across all 2^(n-1) - 1 two-site placements.

    For every non-empty subset J subseteq {2, ..., n} placed at site 1 (and {1} union (complement) at site 0):
      1. Groups the tensor into exact integer matrix M_J (same nonzero multiset),
      2. Computes self-certified integer SNF (U * M_J * V == diag(d_1..d_r)),
      3. Verifies the multiplicative Hadamard-Smith budget 2^r * prod(d_j) <= prod_{x!=0}(2|x|),
      4. Decodes J back purely from the q prime valuation multisets at p_1..p_q and confirms
         all 2^(n-1) - 1 SNF profiles are pairwise distinct.
    """
    tensor, ps, label_meta = make_two_site_sharpness_tensor(n, q)
    # Inverse lookup from (prime_index, valuation_exponent) -> label
    inv_lookup: Dict[Tuple[int, int], int] = {}
    for label, (g_idx, h) in label_meta.items():
        if g_idx == 0:
            # p_1 = 2: weight is 4 * 2^h = 2^(h+2)
            inv_lookup[(0, h + 2)] = label
        else:
            # odd p_g: valuation at p_g is exact h
            inv_lookup[(g_idx, h)] = label

    int_entries = [(coord, int(val)) for coord, val in tensor.entries]
    seen_profiles: Dict[tuple, Tuple[int, ...]] = {}
    max_coeff = max(abs(v) for _, v in int_entries)
    total_subsets = (1 << (n - 1)) - 1

    for sz in range(1, n):
        for J in itertools.combinations(range(2, n + 1), sz):
            J_set = set(J)
            row_axes = [ax for ax in range(1, n + 1) if ax not in J_set]
            col_axes = list(J)
            row_map: Dict[Tuple[int, ...], int] = {}
            col_map: Dict[Tuple[int, ...], int] = {}
            cells: List[Tuple[int, int, int]] = []
            for coord, val in int_entries:
                rk = tuple(coord[ax - 1] for ax in row_axes)
                ck = tuple(coord[ax - 1] for ax in col_axes)
                r_i = row_map.setdefault(rk, len(row_map))
                c_i = col_map.setdefault(ck, len(col_map))
                cells.append((r_i, c_i, val))
            M = [[0] * len(col_map) for _ in range(len(row_map))]
            for r_i, c_i, val in cells:
                M[r_i][c_i] += val

            budget = verify_hadamard_smith_budget_cert(M)
            diag = [int(d, 0) for d in budget["invariant_factors"]]
            # Collect exact p-adic valuation multisets for p_1..p_q
            val_tuples = tuple(tuple(sorted(_vp(d, p) for d in diag)) for p in ps)
            sig = (len(diag), val_tuples)
            if sig in seen_profiles:
                raise alg.AlgebraSecurityError(f"SNF profile collision between {seen_profiles[sig]} and {J}")
            seen_profiles[sig] = J

            # Verify constructive decoding of J purely from the q valuation multisets
            decoded: List[int] = []
            for v2 in val_tuples[0]:
                if v2 >= 3:
                    decoded.append(inv_lookup[(0, v2)])
            for g_idx in range(1, len(ps)):
                for vg in val_tuples[g_idx]:
                    if vg >= 1:
                        decoded.append(inv_lookup[(g_idx, vg)])
            if tuple(sorted(decoded)) != J:
                raise alg.AlgebraSecurityError(f"Decoded subset {decoded} != ground truth {J}")

    if len(seen_profiles) != total_subsets:
        raise alg.AlgebraSecurityError("Incomplete subset coverage")

    return {
        "tensor": tensor.name,
        "n": n,
        "q": q,
        "primes": list(ps),
        "nnz": tensor.nnz,
        "max_abs_coeff": _format_int_safe(max_coeff),
        "ceil_budget_B": sum(ceil_log2_2c(abs(v)) for _, v in int_entries),
        "subsets_tested": total_subsets,
        "unique_snf_profiles": len(seen_profiles),
        "all_subsets_decoded_and_budget_verified": True,
    }


def _validate_simple_graph(n: int, edges: Sequence[Sequence[object]]) -> Tuple[Tuple[int, int], ...]:
    n_val = _require_int(n, "n", min_val=3, max_val=MAX_GRAPH_N)
    if not isinstance(edges, (list, tuple)):
        raise alg.AlgebraSecurityError("edges must be a list or tuple of 2-element pairs")
    seen = set()
    canon: List[Tuple[int, int]] = []
    for idx, e in enumerate(edges):
        if not isinstance(e, (list, tuple)) or len(e) != 2:
            raise alg.AlgebraSecurityError(f"edges[{idx}] must be a 2-tuple (u, v)")
        u = _require_int(e[0], f"edges[{idx}][0]", min_val=0, max_val=n_val - 1)
        v = _require_int(e[1], f"edges[{idx}][1]", min_val=0, max_val=n_val - 1)
        if u == v:
            raise alg.AlgebraSecurityError("Self-loops are not allowed in simple graph")
        pair = (u, v) if u < v else (v, u)
        if pair in seen:
            raise alg.AlgebraSecurityError(f"Duplicate edge {pair}")
        seen.add(pair)
        canon.append(pair)
    canon.sort()
    return tuple(canon)


def _exact_convex_hull_vertices(points: Sequence[Tuple[int, int]]) -> Tuple[Tuple[int, int], ...]:
    """Exact integer Andrew monotone chain returning extreme hull vertices in CCW order."""
    pts = sorted(set(points))
    if len(pts) <= 1:
        return tuple(pts)

    def cross(o: Tuple[int, int], a: Tuple[int, int], b: Tuple[int, int]) -> int:
        return (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])

    lower: List[Tuple[int, int]] = []
    for p in pts:
        while len(lower) >= 2 and cross(lower[-2], lower[-1], p) <= 0:
            lower.pop()
        lower.append(p)
    upper: List[Tuple[int, int]] = []
    for p in reversed(pts):
        while len(upper) >= 2 and cross(upper[-2], upper[-1], p) <= 0:
            upper.pop()
        upper.append(p)
    return tuple(lower[:-1] + upper[:-1])


def verify_pairwise_reflection_obstruction(n: int, edges: Sequence[Sequence[object]]) -> dict:
    """Zero-float verifier of the asymmetric pairwise-edge reflection obstruction (Theorem T).

    For ANY simple graph G = ([n], E) with n >= 4 and minimum degree delta(G) <= n - 3,
    constructs two explicit exact-integer planar configurations P_1, P_2 such that:
      1. All n points are strictly pairwise distinct in both P_1 and P_2,
      2. conv(P_1) == conv(P_2) (identical extreme hull vertices => identical half-perimeter W),
      3. Every edge e in E(G) has the exact same squared length in P_1 and P_2
         (hence identical adelic loss spectrum L_p(lambda) for ALL primes p and ALL lambda > 0),
      4. P_1 and P_2 have strictly different UNLABELED distance multisets
         (min d^2(P_1) >= 4 while min d^2(P_2) == 1), proving non-isometry even unlabeled.
    """
    n_val = _require_int(n, "n", min_val=4, max_val=MAX_GRAPH_N)
    canon_edges = _validate_simple_graph(n_val, edges)
    adj: List[set] = [set() for _ in range(n_val)]
    for u, v in canon_edges:
        adj[u].add(v)
        adj[v].add(u)

    min_deg_u = min(range(n_val), key=lambda v: (len(adj[v]), v))
    deg_u = len(adj[min_deg_u])
    if deg_u > n_val - 3:
        raise alg.AlgebraSecurityError(
            f"Graph has minimum degree delta(G)={deg_u} > n-3={n_val - 3}; reflection obstruction requires delta(G) <= n-3"
        )

    non_neighbors = [x for x in range(n_val) if x != min_deg_u and x not in adj[min_deg_u]]
    v_node, w_node = non_neighbors[0], non_neighbors[1]
    others = [x for x in range(n_val) if x not in (min_deg_u, v_node, w_node)]

    # Place v=(0, +3), w=(0, -2), others at (2*t, 0) for t=1..n-3, u=(0, +1) vs u'=(0, -1)
    P1: List[Tuple[int, int]] = [(0, 0)] * n_val
    P2: List[Tuple[int, int]] = [(0, 0)] * n_val
    P1[v_node] = P2[v_node] = (0, 3)
    P1[w_node] = P2[w_node] = (0, -2)
    for t, z in enumerate(others, 1):
        P1[z] = P2[z] = (2 * t, 0)
    P1[min_deg_u] = (0, 1)
    P2[min_deg_u] = (0, -1)

    def dist_sq(pts: Sequence[Tuple[int, int]], i: int, j: int) -> int:
        dx = pts[i][0] - pts[j][0]
        dy = pts[i][1] - pts[j][1]
        return dx * dx + dy * dy

    # 1. Verify strict pairwise distinctness
    all_d1 = sorted(dist_sq(P1, i, j) for i, j in itertools.combinations(range(n_val), 2))
    all_d2 = sorted(dist_sq(P2, i, j) for i, j in itertools.combinations(range(n_val), 2))
    if all_d1[0] < 4 or all_d2[0] != 1:
        raise alg.AlgebraSecurityError("Unexpected minimum squared distance in reflection construction")
    if all_d1 == all_d2:
        raise alg.AlgebraSecurityError("Unlabeled distance multisets failed to separate")

    # 2. Verify identical extreme convex hull vertices (hence identical perimeter and W)
    hull1 = _exact_convex_hull_vertices(P1)
    hull2 = _exact_convex_hull_vertices(P2)
    if hull1 != hull2:
        raise alg.AlgebraSecurityError("Convex hulls of P_1 and P_2 differ")

    # 3. Verify EVERY edge in E(G) has identical exact squared distance
    for a, b in canon_edges:
        if dist_sq(P1, a, b) != dist_sq(P2, a, b):
            raise alg.AlgebraSecurityError(f"Edge ({a},{b}) changed length under reflection")

    return {
        "n": n_val,
        "num_edges": len(canon_edges),
        "reflected_vertex": min_deg_u,
        "degree": deg_u,
        "non_neighbors_vw": [v_node, w_node],
        "convex_hull_vertices": [list(pt) for pt in hull1],
        "all_edge_lengths_identical": True,
        "min_dist_sq_P1": all_d1[0],
        "min_dist_sq_P2": all_d2[0],
        "unlabeled_multisets_distinct": True,
        "d_sq_uv_P1": dist_sq(P1, min_deg_u, v_node),
        "d_sq_uv_P2": dist_sq(P2, min_deg_u, v_node),
        "d_sq_uw_P1": dist_sq(P1, min_deg_u, w_node),
        "d_sq_uw_P2": dist_sq(P2, min_deg_u, w_node),
        "verified": True,
    }


def make_trilateration_graph(n: int) -> Tuple[Tuple[int, int], ...]:
    """Return canonical 3-anchor trilateration graph K_3 union K_{3, n-3} with 3n - 6 edges."""
    n_val = _require_int(n, "n", min_val=3, max_val=MAX_GRAPH_N)
    edges: List[Tuple[int, int]] = [(0, 1), (0, 2), (1, 2)]
    for i in range(3, n_val):
        edges.append((0, i))
        edges.append((1, i))
        edges.append((2, i))
    edges.sort()
    return tuple(edges)


def verify_generic_trilateration_cert(points: Sequence[Sequence[object]]) -> dict:
    """Exact rational trilateration from the 3n - 6 edges of K_3 union K_{3, n-3} (Theorem T).

    Requires non-collinear anchors (P_0, P_1, P_2) (exact nonzero 2x2 area determinant),
    recovers every remaining vertex P_k (k >= 3) uniquely in exact Fraction arithmetic from
    only its 3 anchor distances, and certifies exact equality of all n(n-1)/2 squared distances.
    """
    if not isinstance(points, (list, tuple)) or len(points) < 3 or len(points) > MAX_GRAPH_N:
        raise alg.AlgebraSecurityError(f"points must contain between 3 and {MAX_GRAPH_N} 2D points")
    n = len(points)
    pts: List[Tuple[Fraction, Fraction]] = []
    for idx, pt in enumerate(points):
        if not isinstance(pt, (list, tuple)) or len(pt) != 2:
            raise alg.AlgebraSecurityError(f"points[{idx}] must be a 2D coordinate pair")
        pts.append((_require_fraction(pt[0], f"points[{idx}][0]"), _require_fraction(pt[1], f"points[{idx}][1]")))

    # Shift origin to anchor P_0
    p0 = pts[0]
    a1 = (pts[1][0] - p0[0], pts[1][1] - p0[1])
    a2 = (pts[2][0] - p0[0], pts[2][1] - p0[1])
    area_det = a1[0] * a2[1] - a1[1] * a2[0]
    if area_det == 0:
        raise alg.AlgebraSecurityError("Anchor points (P_0, P_1, P_2) are collinear; generic trilateration fails")

    def d2(u: Tuple[Fraction, Fraction], v: Tuple[Fraction, Fraction]) -> Fraction:
        dx = u[0] - v[0]
        dy = u[1] - v[1]
        return dx * dx + dy * dy

    edges = make_trilateration_graph(n)
    d10 = d2(pts[1], p0)
    d20 = d2(pts[2], p0)

    # Reconstruct every shifted vector v_k = P_k - P_0 (k >= 3) solely from 3 anchor squared distances
    reconstructed: List[Tuple[Fraction, Fraction]] = [(Fraction(0), Fraction(0)), a1, a2]
    for k in range(3, n):
        dk0 = d2(pts[k], p0)
        dk1 = d2(pts[k], pts[1])
        dk2 = d2(pts[k], pts[2])
        # Exact linear system: a1 . v_k = (dk0 + d10 - dk1)/2, a2 . v_k = (dk0 + d20 - dk2)/2
        r1 = (dk0 + d10 - dk1) / 2
        r2 = (dk0 + d20 - dk2) / 2
        vx = (r1 * a2[1] - r2 * a1[1]) / area_det
        vy = (a1[0] * r2 - a2[0] * r1) / area_det
        reconstructed.append((vx, vy))

    # Verify exact equality across ALL n(n-1)/2 pairs (including all non-anchor edges!)
    for i, j in itertools.combinations(range(n), 2):
        if d2(reconstructed[i], reconstructed[j]) != d2(pts[i], pts[j]):
            raise alg.AlgebraSecurityError(f"Trilaterated distance mismatch on pair ({i},{j})")

    return {
        "n": n,
        "edges_used": len(edges),
        "V_G_nnz": 2 * len(edges) + 1,
        "total_pairs_recovered": n * (n - 1) // 2,
        "anchor_area_det": _format_fraction_safe(area_det),
        "all_pairs_exact_match": True,
    }


def _v2_int(x: int) -> int:
    """Exact 2-adic valuation v_2(x) for nonzero integer x."""
    ax = abs(x)
    return (ax & -ax).bit_length() - 1


def verify_weighted_w_vertex_snf(weights: Sequence[object]) -> dict:
    """Certify identical 2-adic SNF (a, b) across all 2^(n-2) hypercube vertices of weighted W_n (Theorem S).

    Given n >= 3 nonzero integer weights c_0, ..., c_{n-1} on the weighted W-state tensor
    sum_i c_i e_{0,...,1_i,...,0}, places the two minimum-v_2 axes at 0 and 1 and checks every
    vertex of {0, 1}^{n-2} via self-certifying `exact_snf_int`, proving every cut has rank 2
    with invariant-factor 2-adic valuations strictly equal to (a, b).
    """
    if not isinstance(weights, (list, tuple)) or not (3 <= len(weights) <= MAX_WEIGHTED_W_N):
        raise alg.AlgebraSecurityError(f"weights must be a sequence of length 3..{MAX_WEIGHTED_W_N}")
    n = len(weights)
    ws = [_require_int(w, f"weights[{i}]") for i, w in enumerate(weights)]
    if any(w == 0 for w in ws):
        raise alg.AlgebraSecurityError("weighted W_n weights must all be nonzero")
    if any(w.bit_length() > alg.MAX_RATIONAL_BITS for w in ws):
        raise alg.AlgebraSecurityError("weighted W_n weight exceeds bit-length cap")

    order_by_v2 = sorted(range(n), key=lambda i: (_v2_int(ws[i]), i))
    ax0, ax1 = order_by_v2[0], order_by_v2[1]
    free_axes = order_by_v2[2:]
    exp_v2 = (_v2_int(ws[ax0]), _v2_int(ws[ax1]))

    vertices_checked = 0
    for mask in range(1 << (n - 2)):
        s0 = [ax0] + [free_axes[k] for k in range(n - 2) if not ((mask >> k) & 1)]
        s1 = [ax1] + [free_axes[k] for k in range(n - 2) if ((mask >> k) & 1)]
        # Cut flattening matrix between side S_0 and side S_1:
        # row 0 = e_{0..0} on S_0 paired with e_{1_j} on S_1; col 0 = e_{0..0} on S_1 paired with e_{1_i} on S_0.
        mat = [[0] * (len(s1) + 1) for _ in range(len(s0) + 1)]
        for i, idx0 in enumerate(s0, 1):
            mat[i][0] = ws[idx0]
        for j, idx1 in enumerate(s1, 1):
            mat[0][j] = ws[idx1]
        diag, _, _ = exact_snf_int(mat)
        if len(diag) != 2:
            raise alg.AlgebraSecurityError(f"Unexpected rank {len(diag)} != 2 at vertex mask {mask}")
        got_v2 = (_v2_int(diag[0]), _v2_int(diag[1]))
        if got_v2 != exp_v2:
            raise alg.AlgebraSecurityError(f"2-adic SNF mismatch at vertex {mask}: {got_v2} != {exp_v2}")
        vertices_checked += 1

    return {
        "n": n,
        "anchor_axes": [ax0, ax1],
        "expected_v2_pair": list(exp_v2),
        "vertices_checked": vertices_checked,
        "all_vertices_identical_v2_snf": True,
    }


def _exact_hull_edge_sq_multiset(points: Sequence[Tuple[int, int]]) -> Tuple[int, ...]:
    """Exact sorted multiset of squared boundary edge lengths of conv(points).

    Identical multisets rigorously imply identical exact Euclidean perimeter 2*w(points)
    for arbitrary integer planar placements (zero cross-only shortcuts).
    """
    hull = _exact_convex_hull_vertices(points)
    k = len(hull)
    if k <= 1:
        return ()
    edges_sq: List[int] = []
    for i in range(k):
        a = hull[i]
        b = hull[(i + 1) % k]
        dx = a[0] - b[0]
        dy = a[1] - b[1]
        edges_sq.append(dx * dx + dy * dy)
    edges_sq.sort()
    return tuple(edges_sq)


def _iter_set_bits(mask: int) -> List[int]:
    out: List[int] = []
    while mask:
        lsb = mask & -mask
        out.append(lsb.bit_length() - 1)
        mask ^= lsb
    return out


def verify_width_minimax_cert(cert: Mapping[str, Any], *, verify_min_tree: bool = True) -> dict:
    """Hardened, strictly iterative, zero-solver verifier for distinct-point subset-width minimax (Theorem T).

    Validates:
      1. Upper bound: every non-trivial 4-color pattern on m free points (2 <= m <= 6) is
         separated by at least one subset in `rows`.
      2. Lower bound (when `verify_min_tree=True`, capped at MAX_WIDTH_PROOF_NODES = 10_000):
         each integer witness code builds two strictly distinct planar integer placements with
         distinct labeled distance matrices (non-congruent labeled placements) sharing all
         anchor-to-free distances; separating subsets are determined rigorously via
         `_exact_hull_edge_sq_multiset` (replacing cross-only height shortcuts);
         preorder refutation tree (using exact S_m first-pair symmetry reduction; see
         `FINITE_HITTING_SET_CERT` in `epistemic_kernel.py` for the symmetry-free kernel rule)
         is checked iteratively with an explicit stack (zero recursion).
    """
    if not isinstance(cert, Mapping):
        raise alg.AlgebraSecurityError("width_minimax_cert must be a mapping")
    allowed_keys = {"schema", "m", "rows", "proof"}
    if set(cert.keys()) != allowed_keys:
        raise alg.AlgebraSecurityError(f"width_minimax_cert invalid keys: {sorted(cert.keys())}")
    if cert["schema"] != "ntkf-width-proof-1":
        raise alg.AlgebraSecurityError(f"Unsupported width cert schema: {cert['schema']!r}")

    m = _require_int(cert["m"], "m", min_val=2, max_val=MAX_WIDTH_M)
    raw_rows = cert["rows"]
    raw_proof = cert["proof"]
    if type(raw_rows) is not list or type(raw_proof) is not list:
        raise alg.AlgebraSecurityError("rows and proof must be lists")

    universe = [s for s in range(1, 1 << m) if s.bit_count() >= 2]
    u_index = {s: idx for idx, s in enumerate(universe)}
    if not raw_rows or len(raw_rows) > len(universe):
        raise alg.AlgebraSecurityError("rows must be a non-empty bounded subset of U")
    seen_rows = set()
    rows: List[int] = []
    for idx, r in enumerate(raw_rows):
        rv = _require_int(r, f"rows[{idx}]", min_val=1, max_val=(1 << m) - 1)
        if rv not in u_index or rv in seen_rows:
            raise alg.AlgebraSecurityError(f"rows[{idx}]={rv} invalid or duplicate subset mask")
        seen_rows.add(rv)
        rows.append(rv)

    # 1. Iterative four-color upper-bound verification across all 5^m patterns
    decoded_rows = [tuple(_iter_set_bits(r)) for r in rows]
    patterns_checked = 0
    for pattern in itertools.product(range(5), repeat=m):
        p_set = set(pattern)
        if not (p_set & {1, 2}) or not (p_set & {3, 4}):
            continue
        patterns_checked += 1
        hit = False
        for subset_bits in decoded_rows:
            colors = {pattern[i] for i in subset_bits}
            if len(colors & {1, 2}) == 1 and len(colors & {3, 4}) == 1:
                hit = True
                break
        if not hit:
            raise alg.AlgebraSecurityError(f"rows failed to separate four-color pattern {pattern}")

    pair_isolated_count = sum(1 for r in rows if r.bit_count() == 2)
    if not verify_min_tree:
        if len(raw_proof) != 0:
            raise alg.AlgebraSecurityError("proof must be empty when verify_min_tree=False")
        return {
            "m": m,
            "n": m + 2,
            "widths_count": len(rows),
            "pair_isolated_count": pair_isolated_count,
            "patterns_checked": patterns_checked,
            "min_tree_verified": False,
            "proof_nodes": 0,
            "counterexamples_checked": 0,
            "verified": True,
        }

    if not raw_proof or len(raw_proof) > MAX_WIDTH_PROOF_NODES:
        raise alg.AlgebraSecurityError(
            f"proof length {len(raw_proof)} outside 1..{MAX_WIDTH_PROOF_NODES}"
        )

    mask_m = (1 << m) - 1
    max_code = (1 << (3 * m)) - 1
    sep_cache: Dict[int, int] = {}

    def _dist_sq(p: Tuple[int, int], q: Tuple[int, int]) -> int:
        dx = p[0] - q[0]
        dy = p[1] - q[1]
        return dx * dx + dy * dy

    def _separating_clause(code: int) -> int:
        cached = sep_cache.get(code)
        if cached is not None:
            return cached
        f = code & mask_m
        x = (code >> m) & mask_m
        y = code >> (2 * m)
        if not (1 <= f.bit_count() <= 2) or (x | y) == 0 or (f & x) or (f & y) or (x & y):
            raise alg.AlgebraSecurityError(f"Invalid witness color masks in code {code}")
        z = [0] * m
        for pos, j in enumerate(_iter_set_bits(f)):
            z[j] = 1 if (pos % 2 == 0) else -1
        for j in _iter_set_bits(x):
            z[j] = j + 2
        for j in _iter_set_bits(y):
            z[j] = -(j + 2)

        pts_a: Tuple[Tuple[int, int], ...] = ((-m - 1, 0), (m + 1, 0)) + tuple(
            (0, h) if h else (j + 1, 0) for j, h in enumerate(z)
        )
        pts_b: Tuple[Tuple[int, int], ...] = ((-m - 1, 0), (m + 1, 0)) + tuple(
            (0, -h if ((f >> j) & 1) else h) if h else (j + 1, 0) for j, h in enumerate(z)
        )
        if len(set(pts_a)) != m + 2 or len(set(pts_b)) != m + 2:
            raise alg.AlgebraSecurityError("Witness points are not pairwise distinct")
        key_a = tuple(_dist_sq(pts_a[i], pts_a[j]) for i in range(m + 2) for j in range(i + 1, m + 2))
        key_b = tuple(_dist_sq(pts_b[i], pts_b[j]) for i in range(m + 2) for j in range(i + 1, m + 2))
        if key_a == key_b:
            raise alg.AlgebraSecurityError("Witness configurations have identical labeled distance matrices")
        for anc in (0, 1):
            for j in range(2, m + 2):
                if _dist_sq(pts_a[anc], pts_a[j]) != _dist_sq(pts_b[anc], pts_b[j]):
                    raise alg.AlgebraSecurityError("Witness altered anchor-to-free baseline distance")

        # Exact integer convex-hull edge-length-squared multiset comparison (arbitrary integer geometry)
        clause = 0
        for u_idx, s_mask in enumerate(universe):
            sub_a = [pts_a[0], pts_a[1]] + [pts_a[j + 2] for j in _iter_set_bits(s_mask)]
            sub_b = [pts_b[0], pts_b[1]] + [pts_b[j + 2] for j in _iter_set_bits(s_mask)]
            if _exact_hull_edge_sq_multiset(sub_a) != _exact_hull_edge_sq_multiset(sub_b):
                clause |= 1 << u_idx
        sep_cache[code] = clause
        return clause

    # 2. Strictly iterative explicit-stack refutation-tree verifier (zero recursion!)
    budget = len(rows) - 1
    full_avail = (1 << len(universe)) - 1
    init_tasks: List[Tuple[int, int, int]] = []
    if budget < 2:
        init_tasks.append((0, full_avail, budget))
    else:
        pair_types = sorted(
            {
                (a.bit_count(), b.bit_count(), (a & b).bit_count())
                for a in universe
                for b in universe
                if a != b and a.bit_count() <= b.bit_count()
            }
        )
        for p_sz, q_sz, r_sz in pair_types:
            a_mask = (1 << p_sz) - 1
            b_mask = ((1 << r_sz) - 1) | (((1 << (q_sz - r_sz)) - 1) << p_sz)
            chosen_init = (1 << u_index[a_mask]) | (1 << u_index[b_mask])
            avail_init = sum(1 << j for j, s in enumerate(universe) if s.bit_count() >= q_sz)
            init_tasks.append((chosen_init, avail_init & ~chosen_init, budget - 2))

    cursor = 0
    n_proof = len(raw_proof)
    stack: List[Tuple[int, int, int]] = list(reversed(init_tasks))
    while stack:
        chosen, avail, slots = stack.pop()
        if cursor >= n_proof:
            raise alg.AlgebraSecurityError("Width refutation proof truncated before exhausting branches")
        code = _require_int(raw_proof[cursor], f"proof[{cursor}]", min_val=0, max_val=max_code)
        cursor += 1
        clause = _separating_clause(code)
        if chosen & clause:
            raise alg.AlgebraSecurityError(f"proof[{cursor - 1}]: chosen subsets already separate witness")
        if slots > 0:
            choices = clause & avail
            children: List[Tuple[int, int, int]] = []
            cur_avail = avail
            while choices:
                bit = choices & -choices
                choices -= bit
                cur_avail &= ~bit
                children.append((chosen | bit, cur_avail, slots - 1))
            for ch in reversed(children):
                stack.append(ch)

    if cursor != n_proof:
        raise alg.AlgebraSecurityError(f"Width refutation proof has {n_proof - cursor} trailing unused nodes")

    return {
        "m": m,
        "n": m + 2,
        "minimum_widths": len(rows),
        "pair_isolated_count": pair_isolated_count,
        "patterns_checked": patterns_checked,
        "min_tree_verified": True,
        "proof_nodes": cursor,
        "counterexamples_checked": len(sep_cache),
        "verified": True,
    }


# ---- Theorem A3 Algebraic Core Verification (def:A-price, thm:A3, lem:A-convex, cor:A-first) ----

def verify_a3_car_exterior_identity(q_dim: int, l_deg: int) -> dict:
    """Zero-float exact verification of the exterior CAR identity D_v L_u + L_u D_v = delta_{uv} Id
    on Lambda^l(Z^Q) used in the proof of joint convexity (lem:A-convex, main.tex:893-918).

    Verifies that every matrix entry of L_u and D_v lies in {-1, 0, +1} (Z-integral at all primes)
    and that D_v L_u + L_u D_v == delta_{uv} I_{comb(Q, l)} holds identically for all Q^2 pairs (u, v).
    """
    Q = _require_int(q_dim, "q_dim", min_val=2, max_val=MAX_CAR_Q)
    l = _require_int(l_deg, "l_deg", min_val=1, max_val=Q - 1)

    basis_l = list(itertools.combinations(range(Q), l))
    basis_lp1 = list(itertools.combinations(range(Q), l + 1))
    basis_lm1 = list(itertools.combinations(range(Q), l - 1))
    idx_l = {t: i for i, t in enumerate(basis_l)}
    idx_lp1 = {t: i for i, t in enumerate(basis_lp1)}
    idx_lm1 = {t: i for i, t in enumerate(basis_lm1)}
    dim_l = len(basis_l)

    def _build_L(src_basis: List[Tuple[int, ...]], dst_idx: Dict[Tuple[int, ...], int], u: int) -> List[List[int]]:
        mat = [[0] * len(src_basis) for _ in range(len(dst_idx))]
        for col, tup in enumerate(src_basis):
            if u in tup:
                continue
            inv = sum(1 for x in tup if x < u)
            sign = -1 if (inv & 1) else 1
            merged = tuple(sorted(tup + (u,)))
            mat[dst_idx[merged]][col] = sign
        return mat

    def _build_D(src_basis: List[Tuple[int, ...]], dst_idx: Dict[Tuple[int, ...], int], v: int) -> List[List[int]]:
        mat = [[0] * len(src_basis) for _ in range(len(dst_idx))]
        for col, tup in enumerate(src_basis):
            if v not in tup:
                continue
            pos = tup.index(v)
            sign = -1 if (pos & 1) else 1
            reduced = tup[:pos] + tup[pos + 1 :]
            mat[dst_idx[reduced]][col] = sign
        return mat

    L_up = [_build_L(basis_l, idx_lp1, u) for u in range(Q)]      # Lambda^l -> Lambda^{l+1}
    D_down = [_build_D(basis_lp1, idx_l, v) for v in range(Q)]    # Lambda^{l+1} -> Lambda^l
    D_prev = [_build_D(basis_l, idx_lm1, v) for v in range(Q)]    # Lambda^l -> Lambda^{l-1}
    L_prev = [_build_L(basis_lm1, idx_l, u) for u in range(Q)]    # Lambda^{l-1} -> Lambda^l

    for mats in (L_up, D_down, D_prev, L_prev):
        for M in mats:
            for row in M:
                for val in row:
                    if val not in (-1, 0, 1):
                        raise alg.AlgebraSecurityError("Exterior operator entry outside {-1, 0, +1}")

    for u in range(Q):
        for v in range(Q):
            t1 = _mat_mul_int(D_down[v], L_up[u])
            t2 = _mat_mul_int(L_prev[u], D_prev[v])
            for i in range(dim_l):
                for j in range(dim_l):
                    expected = 1 if (u == v and i == j) else 0
                    if t1[i][j] + t2[i][j] != expected:
                        raise alg.AlgebraSecurityError(
                            f"CAR exterior identity failed at (u={u}, v={v}, i={i}, j={j})"
                        )

    return {
        "Q": Q,
        "l": l,
        "dim_l": dim_l,
        "dim_l_plus_1": len(basis_lp1),
        "dim_l_minus_1": len(basis_lm1),
        "pairs_verified": Q * Q,
        "entries_strictly_in_pm1_0": True,
        "verified": True,
    }


def _factor_small_primes(n: int) -> Dict[int, int]:
    out: Dict[int, int] = {}
    rem = n
    d = 2
    while d * d <= rem:
        while rem % d == 0:
            out[d] = out.get(d, 0) + 1
            rem //= d
        d = 3 if d == 2 else d + 2
    if rem > 1:
        out[rem] = out.get(rem, 0) + 1
    return out


def verify_a3_matrix_adelic_height(matrix: Sequence[Sequence[object]]) -> dict:
    """Zero-float exact proof of thm:A3 and cor:A-first on any nonzero integer matrix T in Z^{m x n}.

    Certifies:
      1. Self-certifying unimodular SNF U * T * V == diag(d_1, ..., d_q, 0, ...) with |det U|=|det V|=1
         (integral at every prime => def:A-price(ii) forces Pi(T) == Pi(diag(d_1,...,d_q)) and R = e^H = q).
      2. Exact integer Hadamard-AM-GM Frobenius height inequality:
             q^q * (prod_{j=1}^q d_j)^2 <= (||T||_F^2)^q,
         which proves sum_p (q - rank(T mod p)) log p <= sum_p (sum_j ord_p(d_j)) log p <= q log ||T||_F
         across all primes simultaneously without floats or Prokhorov limits.
      3. When d_q <= 10^6, verifies exact prime-by-prime rank drop q - rank_{F_p}(T mod p) == #{j : p | d_j}
         <= sum_j ord_p(d_j) across every prime dividing d_q.
    """
    diag, _, _ = exact_snf_int(matrix)
    q = len(diag)
    if q == 0:
        raise alg.AlgebraSecurityError("verify_a3_matrix_adelic_height requires a nonzero matrix (rank >= 1)")

    frob_sq = 0
    int_mat: List[List[int]] = []
    for row in matrix:
        irow = [_require_int(x, "matrix.entry") for x in row]
        int_mat.append(irow)
        for v in irow:
            frob_sq += v * v

    prod_d = 1
    for d in diag:
        prod_d *= d
    lhs = (q ** q) * (prod_d * prod_d)
    rhs = frob_sq ** q
    if lhs > rhs:
        raise alg.AlgebraSecurityError("Exact Hadamard-AM-GM Frobenius height bound violated")

    prime_checks: List[dict] = []
    if diag[-1] <= 1_000_000:
        primes = sorted(_factor_small_primes(diag[-1]).keys())
        q_mat = [[Fraction(x, 1) for x in r] for r in int_mat]
        for p in primes:
            rk_p = tg.exact_rank_mod_p(q_mat, p)
            rank_drop = q - rk_p
            div_count = sum(1 for d in diag if d % p == 0)
            ord_sum = 0
            for d in diag:
                rem = d
                while rem % p == 0:
                    ord_sum += 1
                    rem //= p
            if rank_drop != div_count or rank_drop > ord_sum:
                raise alg.AlgebraSecurityError(f"Prime p={p} rank-drop mismatch vs SNF invariant factors")
            prime_checks.append(
                {
                    "prime": p,
                    "rank_mod_p": rk_p,
                    "rank_drop": rank_drop,
                    "snf_ord_p_sum": ord_sum,
                }
            )

    return {
        "rank_q": q,
        "snf_invariant_factors": [_format_int_safe(d) for d in diag],
        "frob_norm_sq": _format_int_safe(frob_sq),
        "prod_d": _format_int_safe(prod_d),
        "lhs_q_pow_q_prod_d_sq": _format_int_safe(lhs),
        "rhs_frob_sq_pow_q": _format_int_safe(rhs),
        "adelic_height_bound_holds": True,
        "prime_rank_drop_checks": prime_checks,
        "verified": True,
    }


def verify_a3_padic_restriction_monotonicity(
    tensor: tg.ExactTensor,
    maps: Sequence[Sequence[Sequence[object]]],
    prime: int,
) -> dict:
    """Zero-float verification of def:A-price(ii): Z_(p)-integral restriction cannot increase Pi_p(T)."""
    if not isinstance(tensor, tg.ExactTensor):
        raise alg.AlgebraSecurityError("tensor must be an ExactTensor")
    p = tg._check_prime(prime, "verify_a3_padic_restriction_monotonicity.prime")
    if not isinstance(maps, (list, tuple)) or len(maps) != len(tensor.shape):
        raise alg.AlgebraSecurityError("maps length must match tensor order")
    for m, mat in enumerate(maps):
        if not isinstance(mat, (list, tuple)) or not (1 <= len(mat) <= tg.MAX_TENSOR_DIM):
            raise alg.AlgebraSecurityError(f"maps[{m}] must be a 2D matrix with 1..{tg.MAX_TENSOR_DIM} rows")
        for r_idx, row in enumerate(mat):
            if not isinstance(row, (list, tuple)) or len(row) != tensor.shape[m]:
                raise alg.AlgebraSecurityError(
                    f"maps[{m}][{r_idx}] must be a sequence of length {tensor.shape[m]}"
                )
            for c_idx, entry in enumerate(row):
                q_val = _require_fraction(entry, f"maps[{m}][{r_idx}][{c_idx}]")
                v_p = tg.padic_valuation_q(q_val, p)
                if v_p is not None and v_p < 0:
                    raise alg.AlgebraSecurityError(
                        f"Non-p-integral restriction entry {q_val} at mode {m} ({r_idx},{c_idx}) for p={p}"
                    )

    pi_before = tg.padic_tensor_functional(tensor, p)
    restricted = tg.apply_restriction(tensor, maps)
    pi_after = tg.padic_tensor_functional(restricted, p)
    if pi_after is not None:
        if pi_before is None or pi_after > pi_before:
            raise alg.AlgebraSecurityError(
                f"p-adic restriction monotonicity violated: Pi_{p}(out)={pi_after} > Pi_{p}(in)={pi_before}"
            )
    return {
        "prime": p,
        "pi_before": pi_before,
        "pi_after": pi_after,
        "monotonicity_holds": True,
        "verified": True,
    }


def verify_a3_support_width_convexity(
    pts_a: Sequence[Sequence[object]],
    pts_b: Sequence[Sequence[object]],
    directions: Sequence[Sequence[object]],
) -> dict:
    """Zero-float exact verification of support-function midpoint subadditivity h_{A+B}(d) <= h_A(d) + h_B(d),
    which implies exact midpoint convexity W((A + B)/2) <= (W(A) + W(B))/2 of the Crofton width functional.
    """
    if not isinstance(pts_a, (list, tuple)) or not isinstance(pts_b, (list, tuple)):
        raise alg.AlgebraSecurityError("pts_a and pts_b must be sequences of 2D integer points")
    if len(pts_a) != len(pts_b) or not (2 <= len(pts_a) <= MAX_GRAPH_N):
        raise alg.AlgebraSecurityError(f"pts_a and pts_b must have equal length in 2..{MAX_GRAPH_N}")
    if not isinstance(directions, (list, tuple)) or not (1 <= len(directions) <= MAX_SUPPORT_DIRS):
        raise alg.AlgebraSecurityError(f"directions must have length 1..{MAX_SUPPORT_DIRS}")

    a_pts: List[Tuple[int, int]] = []
    for idx, p in enumerate(pts_a):
        if not isinstance(p, (list, tuple)) or len(p) != 2:
            raise alg.AlgebraSecurityError(f"pts_a[{idx}] must be a 2D integer point")
        a_pts.append((_require_int(p[0], f"pts_a[{idx}].x"), _require_int(p[1], f"pts_a[{idx}].y")))
    b_pts: List[Tuple[int, int]] = []
    for idx, p in enumerate(pts_b):
        if not isinstance(p, (list, tuple)) or len(p) != 2:
            raise alg.AlgebraSecurityError(f"pts_b[{idx}] must be a 2D integer point")
        b_pts.append((_require_int(p[0], f"pts_b[{idx}].x"), _require_int(p[1], f"pts_b[{idx}].y")))
    mid2_pts = [(ax + bx, ay + by) for (ax, ay), (bx, by) in zip(a_pts, b_pts)]

    strict_gap_count = 0
    for idx, d in enumerate(directions):
        if not isinstance(d, (list, tuple)) or len(d) != 2:
            raise alg.AlgebraSecurityError(f"directions[{idx}] must be a 2D integer vector")
        dx = _require_int(d[0], f"dir[{idx}].x")
        dy = _require_int(d[1], f"dir[{idx}].y")
        if dx == 0 and dy == 0:
            raise alg.AlgebraSecurityError(f"directions[{idx}] must be nonzero")
        ha = max(dx * x + dy * y for x, y in a_pts)
        hb = max(dx * x + dy * y for x, y in b_pts)
        hm2 = max(dx * x + dy * y for x, y in mid2_pts)
        if hm2 > ha + hb:
            raise alg.AlgebraSecurityError(f"Support-function midpoint convexity violated at dir {d}: {hm2} > {ha + hb}")
        if hm2 < ha + hb:
            strict_gap_count += 1

    return {
        "n_points": len(a_pts),
        "directions_checked": len(directions),
        "strict_gap_directions": strict_gap_count,
        "support_subadditivity_holds": True,
        "verified": True,
    }


def verify_a3_axioms_suite() -> dict:
    """Run all zero-float algebraic verifications of the Theorem A3 axiom stack."""
    car_checks = [
        verify_a3_car_exterior_identity(3, 1),
        verify_a3_car_exterior_identity(4, 2),
        verify_a3_car_exterior_identity(5, 2),
    ]
    mat_checks = [
        verify_a3_matrix_adelic_height([[1, 0], [0, 8]]),
        verify_a3_matrix_adelic_height([[2, 4, 4], [-6, 6, 12], [10, -4, -16]]),
        verify_a3_matrix_adelic_height([[3, 6, 0, 9], [0, 15, 30, 45], [6, 12, 0, 18], [9, 3, 15, 27]]),
    ]
    # Exact p-adic restriction monotonicity on per_3 under Z_(2)-integral maps
    per3 = tg.ExactTensor.from_sparse(
        (3, 3, 3),
        [
            ((0, 1, 2), 1), ((0, 2, 1), 1), ((1, 0, 2), 1),
            ((1, 2, 0), 1), ((2, 0, 1), 1), ((2, 1, 0), 1),
        ],
        name="per_3",
    )
    z2_maps = [
        [[Fraction(1), Fraction(2), Fraction(0)], [Fraction(0), Fraction(1, 3), Fraction(4)], [Fraction(2), Fraction(0), Fraction(1)]],
        [[Fraction(1), Fraction(0), Fraction(2)], [Fraction(0), Fraction(1), Fraction(0)], [Fraction(0), Fraction(2, 5), Fraction(1)]],
        [[Fraction(1), Fraction(0), Fraction(0)], [Fraction(0), Fraction(1), Fraction(2)], [Fraction(0), Fraction(0), Fraction(1)]],
    ]
    mono_check = verify_a3_padic_restriction_monotonicity(per3, z2_maps, prime=2)
    dirs = [(1, 0), (0, 1), (-1, 0), (0, -1), (1, 1), (-1, 1), (1, -1), (-1, -1), (2, 1), (-1, 2), (3, -2), (-2, -3)]
    width_check = verify_a3_support_width_convexity([(0, 0), (4, 0), (1, 3), (0, 2)], [(0, 2), (2, 0), (3, 1), (4, 4)], dirs)
    return {
        "car_exterior_identities": car_checks,
        "matrix_adelic_height_proofs": mat_checks,
        "padic_restriction_monotonicity": mono_check,
        "crofton_support_convexity": width_check,
        "all_algebraic_a3_checks_verified": True,
    }


def run_complexity_tradeoff_discoveries(
    openai_ntkf: str | pathlib.Path = "examples/openai-sac-atg.ntkf",
    npt_cqa_ntkf: str | pathlib.Path = "examples/nagi-npt-cqa.ntkf",
    discoveries_ntkf: Optional[str | pathlib.Path] = "examples/nagi-tkf-discoveries.ntkf",
) -> dict:
    """Run and independently verify Theorems S and T complexity frontier results."""
    # Theorem S: exact partition pigeonhole + (n+1)-entry two-site sharpness
    pigeon_128 = verify_partition_pigeonhole_cert(n=128, nnz_cap=128, max_abs_coeff=128)
    pigeon_64 = verify_partition_pigeonhole_cert(n=64, nnz_cap=64, max_abs_coeff=64)
    sharp_6_q1 = verify_two_site_sharpness_cert(n=6, q=1)
    sharp_6_q2 = verify_two_site_sharpness_cert(n=6, q=2)
    sharp_6_q5 = verify_two_site_sharpness_cert(n=6, q=5)

    # Theorem T: exact 3n-6 generic trilateration vs asymmetric pairwise reflection obstruction
    g7 = make_trilateration_graph(7)
    g10 = make_trilateration_graph(10)
    trilat_7 = verify_generic_trilateration_cert(
        [[0, 0], [5, 0], [1, 4], [3, 2], [-2, 7], [6, -3], [Fraction(3, 2), Fraction(7, 4)]]
    )
    refl_g7 = verify_pairwise_reflection_obstruction(7, g7)
    refl_g10 = verify_pairwise_reflection_obstruction(10, g10)
    # Minimal edge-deletion example at n=4 (K_4 minus 2 incident edges => delta=1 <= 4-3)
    refl_k4_minus_2 = verify_pairwise_reflection_obstruction(4, [(0, 1), (1, 2), (1, 3), (2, 3)])

    # Distinct-point width minimax (m=2..4 exact + m=6 2-(6,3,2) design) & weighted W_n SNF
    w_vertex_snf = [
        verify_weighted_w_vertex_snf([1, 2, 4]),
        verify_weighted_w_vertex_snf([1, 2, 4, 8, 16]),
        verify_weighted_w_vertex_snf([1, 2, 4, 8, 16, 32]),
    ]
    width_m4 = verify_width_minimax_cert(
        {
            "schema": "ntkf-width-proof-1",
            "m": 4,
            "rows": [3, 12, 5, 11, 14],
            "proof": [
                260, 264, 516, 516, 516, 524, 532, 264, 520, 264, 268, 516, 516,
                268, 524, 532, 264, 516, 520, 520, 524, 524, 536, 516, 516, 1034,
                1048, 516, 524, 536, 1034, 524, 540, 540, 268, 540, 262,
            ],
        },
        verify_min_tree=True,
    )
    width_m6_upper = verify_width_minimax_cert(
        {
            "schema": "ntkf-width-proof-1",
            "m": 6,
            "rows": [7, 11, 21, 26, 28, 38, 41, 44, 49, 50],
            "proof": [],
        },
        verify_min_tree=False,
    )
    a3_suite = verify_a3_axioms_suite()

    anchors: List[dict] = []
    for p_str in (openai_ntkf, npt_cqa_ntkf):
        p = pathlib.Path(p_str)
        if p.exists():
            anchors.append(tu._read_ntkf_anchor(p))
    if discoveries_ntkf is not None:
        dp = pathlib.Path(discoveries_ntkf)
        if dp.exists():
            anchors.append(tu._read_ntkf_anchor(dp))

    return {
        "ntkf_anchors": anchors,
        "theorem_S_smith_partition_frontier": {
            "pigeonhole_n128_s128_C128": pigeon_128,
            "pigeonhole_n64_s64_C64": pigeon_64,
            "sharpness_n6_q1": sharp_6_q1,
            "sharpness_n6_q2": sharp_6_q2,
            "sharpness_n6_q5": sharp_6_q5,
        },
        "theorem_T_pairwise_dichotomy": {
            "generic_trilateration_n7": trilat_7,
            "reflection_obstruction_G7_3n_minus_6": refl_g7,
            "reflection_obstruction_G10_3n_minus_6": refl_g10,
            "reflection_obstruction_n4_delta1": refl_k4_minus_2,
        },
        "theorem_Y_width_minimax_and_w_snf": {
            "weighted_w_vertex_snf": w_vertex_snf,
            "width_minimax_m4_exact": width_m4,
            "width_minimax_m6_design_upper": width_m6_upper,
        },
        "theorem_Z_a3_axioms_algebraic_core": a3_suite,
    }
