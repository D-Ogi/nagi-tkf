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
from typing import Dict, List, Optional, Sequence, Tuple

from . import algebra as alg
from . import tensor_universal as tu

MAX_PARTITION_B = 4096
MAX_SNF_DIM = 32
MAX_SHARPNESS_N = 8
MAX_GRAPH_N = 32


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
) -> int:
    if type(value) is not int:
        raise alg.AlgebraSecurityError(f"{label} must be an exact int (not bool/float)")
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
        A[dst] = [A[dst][j] + q * A[src][j] for j in range(n)]
        U[dst] = [U[dst][j] + q * U[src][j] for j in range(m)]

    def add_col_mul(dst: int, src: int, q: int) -> None:
        if q == 0:
            return
        for i in range(m):
            A[i][dst] += q * A[i][src]
        for i in range(n):
            V[i][dst] += q * V[i][src]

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
    }
