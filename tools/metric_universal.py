#!/usr/bin/env python3
"""Optional standalone universal metric-reconstruction tool for U_n and V_n (requires mpmath >= 1.2).

  python3 tools/metric_universal.py test
  python3 tools/metric_universal.py tensor 6 > U6.json
  python3 tools/metric_universal.py tensor 6 --compact > V6.json
  python3 tools/metric_universal.py encode points.json > measure.json
  python3 tools/metric_universal.py encode points.json --mode jet > derivs.json
  python3 tools/metric_universal.py encode points.json --mode chebyshev > cheb.json
  python3 tools/metric_universal.py encode points.json --compact --mode samples > samples_V.json
  python3 tools/metric_universal.py decode measure.json
  python3 tools/metric_universal.py demo

Optional companion script outside the zero-dependency `src/nagi_tkf/` stdlib core.
Implements all five mathematically proven reconstruction channels for universal
metric tensors U_n and V_n (plus planar projection layers and diameter model):
  1. U_n + odd primes at lambda=1          (--mode primes)
  2. U_n + p=2 derivatives at s=0          (--mode jet, factorial-scaled precision)
  3. U_n + p=2 3-derivs + m Chebyshev pts  (--mode chebyshev, avoids high derivatives)
  4. V_n + odd primes at lambda=1          (--compact --mode primes)
  5. V_n + p=2 finite samples only         (--compact --mode samples, 0 derivs, 0 odd primes)

Note: This tool encodes/decodes Euclidean point configurations through universal
tensors U_n and V_n. It is NOT a binary NAGI-TKF v1-rc1 (.ntkf) knowledge file
serializer.
"""
import argparse
import itertools as it
import json
import math
import random
import sys
from math import isqrt
from mpmath import mp


def _check_positive_int(value, label="n"):
    if not isinstance(value, int) or isinstance(value, bool) or value < 1:
        raise ValueError(f"{label} must be a positive integer")
    return value


def _check_bool_flag(value, label):
    if not isinstance(value, bool):
        raise ValueError(f"{label} must be a boolean")
    return value


def count(n):
    _check_positive_int(n, "n")
    return n * (n - 1) // 2


def primes(m):
    """First m+1 odd primes (3, 5, 7, ...)."""
    if not isinstance(m, int) or isinstance(m, bool) or m < 0:
        raise ValueError("m must be a non-negative integer")
    out, q = [], 3
    while len(out) < m + 1:
        if all(q % p for p in it.takewhile(lambda p: p <= isqrt(q), out)):
            out.append(q)
        q += 2
    return out


def blocks(n, compact=False):
    """Yield (pair_block_index, power_of_two, (i, j) or None)."""
    _check_bool_flag(compact, "compact")
    m = count(n)
    if n == 1:
        yield (0, 0, None)
        return
    if compact:
        yield (0, 0, None)
        for k, pair in enumerate(it.combinations(range(n), 2), 1):
            yield (k, k, pair)
        return
    for _ in range(8):
        yield (0, m - 1, None)
    yield (0, m + 2, None)
    for k, pair in enumerate(it.combinations(range(n), 2), 1):
        yield (k, m - k, pair)
        yield (k, m + k, pair)


def sparse_tensor(n, compact=False):
    """Lossless 0-based COO representation of U_n (default) or V_n (compact)."""
    m = count(n)
    q = primes(m)
    offset = [0] * n
    data = []
    for k, h, pair in blocks(n, compact):
        odd = q[k] if n > 1 else 1
        val = {"odd": odd, "power_of_two": h}
        data.append([offset.copy(), val])
        if pair is not None:
            i, j = pair
            offset[i] += 1
            offset[j] += 1
            data.append([offset.copy(), val])
        offset = [s + 1 for s in offset]
    return {
        "n": n,
        "shape": offset,
        "nnz": len(data),
        "index_base": 0,
        "coefficient": "odd * 2^power_of_two",
        "entries": data,
    }


def norm(v):
    return mp.sqrt(mp.fsum(t * t for t in v))


def distance(a, b):
    return norm([x - y for x, y in zip(a, b)])


def width(P):
    S = sorted(set(tuple(p) for p in P))
    if len(S) <= 1:
        return mp.zero

    def chain(pts):
        H = []
        for x, y in pts:
            while len(H) > 1:
                a, b = H[-2:]
                if (b[0] - a[0]) * (y - a[1]) - (b[1] - a[1]) * (x - a[0]) > 0:
                    break
                H.pop()
            H.append((x, y))
        return H[:-1]

    hull = chain(S) + chain(reversed(S))
    return mp.fsum(distance(a, b) for a, b in zip(hull, hull[1:] + hull[:1])) / 2


def positions(points, diameter=False):
    _check_bool_flag(diameter, "diameter")
    if not isinstance(points, list) or not points:
        raise ValueError("Provide a non-empty list of points")
    P = []
    for p in points:
        if not isinstance(p, (list, tuple)) or not p:
            raise ValueError("Each point must be a non-empty coordinate sequence")
        coords = []
        for v in p:
            if isinstance(v, bool) or not isinstance(v, (int, float, str, mp.mpf)):
                raise ValueError("Invalid coordinate type")
            val = mp.mpf(str(v))
            if not mp.isfinite(val):
                raise ValueError("Coordinates must be finite")
            coords.append(val)
        P.append(tuple(coords))
    dim = len(P[0])
    if not all(len(p) == dim for p in P):
        raise ValueError("Inconsistent coordinate dimensions")
    if not diameter and dim != 2:
        raise ValueError("Planar mode requires 2 finite coordinates per point")
    return P


def geometry(P, diameter=False):
    ds = [distance(a, b) for a, b in it.combinations(P, 2)]
    return (max(ds, default=mp.zero) if diameter else width(P)), ds


def losses(n, w, ds, compact=False):
    """Losses at odd primes q_0..q_m with scale lambda = 1."""
    m = count(n)
    if not w:
        return [mp.zero] * (m + 1)
    a, b = (1, 1) if compact else (9, 2)
    weights = [mp.mpf(a)] + [b * mp.power(2, d / w) for d in ds]
    z = mp.fsum(weights)
    return [
        -w * mp.log1p(wt / z * mp.expm1(-mp.log(q) / w))
        for wt, q in zip(weights, primes(m))
    ]


def profile(n, w, ds, s, compact=False):
    """Loss at p=2 and scaled point s = lambda * log(2), directly from blocks."""
    if not w:
        return mp.zero
    dist = [mp.zero] + ds
    vals = [(mp.power(2, dist[k] / w), h) for k, h, _ in blocks(n, compact)]
    return w * mp.log(
        mp.fsum(a for a, h in vals) / mp.fsum(a * mp.exp(-h * s / w) for a, h in vals)
    )


def jet(n, w, ds, kmax=None):
    """Exact cumulant-based derivatives of F(s) = L_2(s/log 2) at s=0."""
    m = count(n)
    if kmax is None:
        kmax = max(3, 2 * m - 2)
    if not w:
        return [mp.zero] * kmax
    table = [mp.zero] * (max(2 * m, m + 2) + 1)
    dist = [mp.zero] + ds
    for k, h, _ in blocks(n, compact=False):
        table[h] += mp.power(2, dist[k] / w)
    z = mp.fsum(table)
    raw = [mp.one]
    cumul = [mp.zero]
    for j in range(1, kmax + 1):
        raw.append(mp.fsum(t * (h ** j) for h, t in enumerate(table)) / z)
        comb = 1
        parts = []
        for r in range(1, j):
            parts.append(comb * cumul[r] * raw[j - r])
            comb = comb * (j - r) // r
        cumul.append(raw[j] - mp.fsum(parts))
    return [cumul[j] / ((-w) ** (j - 1)) for j in range(1, kmax + 1)]


def _dyadic_scale(w):
    """Coarse power-of-2 range selector (avoids embedding exact W in scales)."""
    if not w or w <= 0:
        return mp.one
    exp2 = int(mp.floor(mp.log(w, 2)))
    return mp.power(2, exp2)


def chebyshev_scales(n, w):
    """Generate m well-conditioned positive scales s_1..s_m for U_n Chebyshev decoding."""
    m = count(n)
    if m == 0:
        return []
    coarse = _dyadic_scale(w)
    # Place x_r = cosh(t_r) on Chebyshev-Lobatto nodes in (1, 2]
    out = []
    for r in range(1, m + 1):
        xr = mp.one + (mp.one - mp.cos(mp.pi * r / m)) / 2
        tr = mp.acosh(xr)
        out.append(coarse * tr)
    return out


def v_sample_scales(n, w, num_samples=None):
    """Generate K >= m+2 distinct positive scales s_1..s_K for V_n p=2 decoding."""
    m = count(n)
    if m == 0:
        return []
    if num_samples is None:
        # m+6 gives m+1 polynomial parameters + 1 scale W + 4 independent consistency checks
        num_samples = max(m + 6, 8)
    _check_positive_int(num_samples, "num_samples")
    if num_samples < m + 2:
        raise ValueError("V_n sample decoding requires at least m + 2 positive scales")
    coarse = _dyadic_scale(w)
    # Map z_r = exp(-s_r / coarse) across Chebyshev-type nodes in [0.15, 0.96]
    # so x_r = exp(-s_r / W) stays well-spread inside (0, 1) for every W in [coarse, 2*coarse).
    z_lo = mp.mpf("0.15")
    z_hi = mp.mpf("0.96")
    out = []
    for r in range(1, num_samples + 1):
        # Strictly decreasing z_r -> strictly increasing s_r > 0
        u = (mp.one - mp.cos(mp.pi * (r - mp.mpf("0.5")) / num_samples)) / 2
        zr = z_hi - (z_hi - z_lo) * u
        sr = -coarse * mp.log(zr)
        out.append(sr)
    return out


def inverse_primes(n, obs, compact=False):
    q = primes(count(n))
    if len(obs) != len(q):
        raise ValueError("Invalid number of prime measurements")
    if all(x == 0 for x in obs):
        return mp.zero, [mp.zero] * (len(obs) - 1)
    logs = [mp.log(p) for p in q]
    if n == 1 or not all(0 < x < l for x, l in zip(obs, logs)):
        raise ValueError("Losses out of valid range")

    def weights(t):
        return [mp.expm1(-x * t) / mp.expm1(-b * t) for x, b in zip(obs, logs)]

    if mp.fsum(x / b for x, b in zip(obs, logs)) >= 1:
        raise ValueError("Insufficient precision or inconsistent measurements")
    lo, hi = mp.zero, mp.one
    for _ in range(8192):
        if mp.fsum(weights(hi)) >= 1:
            break
        hi *= 2
    else:
        raise ValueError("Failed to bracket inverse scale")
    for _ in range(8192):
        if mp.fsum(weights(hi / 2)) < 1:
            lo = hi / 2
            break
        hi /= 2
    else:
        raise ValueError("Scale too large for measurements")
    for _ in range(min(180, mp.prec - 10)):
        mid = (lo + hi) / 2
        if mp.fsum(weights(mid)) > 1:
            hi = mid
        else:
            lo = mid
    t = (lo + hi) / 2
    a = weights(t)
    f = mp.one if compact else mp.mpf("4.5")
    return 1 / t, [mp.log(f * y / a[0], 2) / t for y in a[1:]]


def interpolate(kmom):
    """Lagrange interpolation on nodes k^2 (k=1..m) in O(m^2) operations."""
    nodes = [k * k for k in range(1, len(kmom) + 1)]
    poly = [1]
    for x in nodes:
        poly = (
            [-x * poly[0]]
            + [poly[j - 1] - x * poly[j] for j in range(1, len(poly))]
            + [poly[-1]]
        )
    out = []
    for x in nodes:
        tmp = [1]
        for c in poly[-2:0:-1]:
            tmp.append(c + x * tmp[-1])
        tmp.reverse()
        den = 1
        for y in nodes:
            if y != x:
                den *= x - y
        out.append(mp.fsum(v * c for v, c in zip(kmom, tmp)) / den)
    return out


def _recover_w_z_from_3_derivs(m, derivs3):
    """Recover exact (W, Z) for U_n from the first 3 derivatives at s=0."""
    if len(derivs3) < 3:
        raise ValueError("At least 3 derivatives at s=0 are required")
    u, A, B = m - derivs3[0], -derivs3[1], derivs3[2]
    if min(u, A, B) <= 0 or not m:
        raise ValueError("Derivatives out of valid range")
    w = (3 * u * A + mp.sqrt(9 * u * u * A * A + 4 * B * (u ** 3))) / (2 * B)
    z = 6 / u
    return w, z


def inverse_jet(n, obs):
    m = count(n)
    if len(obs) != max(3, 2 * m - 2):
        raise ValueError("Invalid length of derivative list")
    if all(x == 0 for x in obs):
        return mp.zero, [mp.zero] * m
    w, z = _recover_w_z_from_3_derivs(m, obs[:3])
    fac = [mp.one]
    for j in range(1, len(obs) + 1):
        fac.append(fac[-1] * j)
    logcoef = [mp.zero] + [-obs[j - 1] * (w ** (j - 1)) / fac[j] for j in range(1, len(obs) + 1)]
    logcoef[1] += m
    ecoef = [mp.one]
    for k in range(1, 2 * m - 1):
        ecoef.append(mp.fsum(j * logcoef[j] * ecoef[k - j] for j in range(1, k + 1)) / k)
    moments = [(z * fac[2 * j] * ecoef[2 * j] - 8 - (4 ** j)) / 2 for j in range(m)]
    weights = interpolate(moments)
    if any(v <= 0 for v in weights):
        raise ValueError("Insufficient derivative precision")
    return w, [w * mp.log(v, 2) for v in weights]


def _chebyshev_eval_row(x, m):
    """Return [T_0(x), T_1(x), ..., T_m(x)] via three-term recurrence."""
    row = [mp.one]
    if m >= 1:
        row.append(x)
    for _ in range(2, m + 1):
        row.append(2 * x * row[-1] - row[-2])
    return row


def inverse_chebyshev(n, derivs3, scales, samples):
    """Chebyshev p=2 decoder for U_n (Page 4 bottom): 3 derivs + m positive scales."""
    m = count(n)
    if len(derivs3) != 3:
        raise ValueError("Chebyshev mode requires exactly 3 derivatives [F'(0), F''(0), F'''(0)]")
    if len(scales) != m or len(samples) != m:
        raise ValueError(f"Chebyshev mode requires exactly m={m} positive scales and samples")
    if m == 0:
        if all(x == 0 for x in derivs3):
            return mp.zero, []
        raise ValueError("n=1 must have zero derivatives")
    if all(x == 0 for x in derivs3) and all(y == 0 for y in samples):
        return mp.zero, [mp.zero] * m
    if any(s <= 0 for s in scales):
        raise ValueError("All sample scales must be strictly positive")
    if len(set(scales)) != m:
        raise ValueError("All sample scales must be distinct")

    w, z = _recover_w_z_from_3_derivs(m, derivs3)
    # Build (m+1) x (m+1) Chebyshev system at x_0 = 1 and x_r = cosh(s_r / w)
    xs = [mp.one] + [mp.cosh(s / w) for s in scales]
    if len(set(xs)) != m + 1:
        raise ValueError("Distinct scales collapsed at current precision")
    rhs = [(z - 9) / 2]
    for s, y in zip(scales, samples):
        t = s / w
        gt = z * mp.exp(m * t - y / w)
        ht = (gt - 8 * mp.exp(t) - mp.exp(-2 * t)) / 2
        rhs.append(ht)

    mat = mp.matrix([_chebyshev_eval_row(x, m) for x in xs])
    vec = mp.matrix(rhs)
    try:
        coeffs = list(mp.lu_solve(mat, vec))
    except ZeroDivisionError as err:
        raise ValueError("Chebyshev interpolation matrix is numerically singular") from err
    c0 = coeffs[0]
    weights = coeffs[1:]
    # Consistency check: exact model has c_0 == 0 and a_k in [1, 2]
    tol_c0 = mp.mpf("1e-12") * max(mp.one, z)
    if abs(c0) > tol_c0:
        raise ValueError("Chebyshev constant-term consistency check failed (c_0 != 0)")
    tol_a = mp.mpf("1e-12")
    if any(v < mp.one - tol_a or v > 2 + tol_a for v in weights):
        raise ValueError("Reconstructed Chebyshev weights out of valid [1, 2] range; check precision or data")
    return w, [w * mp.log(max(mp.one, v), 2) for v in weights]


def _poly_coeffs_from_nodes(xs, ys):
    """Interpolate degree <= m polynomial through (xs, ys) and return monomial coeffs [c_0..c_m]."""
    k = len(xs)
    # Newton divided differences
    dd = list(ys)
    for j in range(1, k):
        for i in range(k - 1, j - 1, -1):
            dd[i] = (dd[i] - dd[i - 1]) / (xs[i] - xs[i - j])
    # Convert Newton form to monomial basis in O(k^2)
    coeffs = [dd[k - 1]]
    for i in range(k - 2, -1, -1):
        # Multiply coeffs by (x - xs[i]) and add dd[i]
        new_c = [-xs[i] * coeffs[0] + dd[i]]
        for j in range(1, len(coeffs)):
            new_c.append(coeffs[j - 1] - xs[i] * coeffs[j])
        new_c.append(coeffs[-1])
        coeffs = new_c
    return coeffs


def _eval_poly(coeffs, x):
    acc = mp.zero
    for c in reversed(coeffs):
        acc = acc * x + c
    return acc


def inverse_v_samples(n, scales, samples):
    """Numerical p=2-only finite-sample decoder for compact V_n (Page 5 bottom).

    Recovers W > 0 and all m pairwise distances purely from K >= m + 2 samples
    (s_r, F(s_r)) at p=2 (zero derivatives, zero odd primes).
    """
    m = count(n)
    if len(scales) != len(samples):
        raise ValueError("scales and samples must have equal length")
    if m == 0:
        if all(y == 0 for y in samples):
            return mp.zero, []
        raise ValueError("n=1 must have zero losses")
    if len(scales) < m + 2:
        raise ValueError(f"V_n sample decoder requires at least m+2={m + 2} positive scales")
    if all(y == 0 for y in samples):
        return mp.zero, [mp.zero] * m
    if any(s <= 0 for s in scales) or any(y <= 0 for y in samples):
        raise ValueError("All sample scales and non-trivial losses must be strictly positive")

    # Sort pairs strictly by ascending scale
    pairs = sorted(zip(scales, samples), key=lambda kv: kv[0])
    for idx in range(len(pairs) - 1):
        if pairs[idx][0] == pairs[idx + 1][0]:
            raise ValueError("All sample scales must be distinct")
        if pairs[idx][1] >= pairs[idx + 1][1]:
            raise ValueError("V_n loss profile must be strictly increasing for W > 0")

    s_list = [p[0] for p in pairs]
    y_list = [p[1] for p in pairs]
    K = len(s_list)

    # Rigorous analytic bracket [tau_min, tau_max] for tau = 1/W:
    # 1. Upper bound: F(s) < W * log(P(1)) <= W * log(2m + 1) => tau < log(2m + 1) / y_max
    tau_max = mp.log(2 * m + 1) / y_list[-1]
    # 2. Lower bound from Popoviciu variance bound:
    #    F(s_a)/s_a - F(s_b)/s_b <= m^2 * (s_b - s_a) / (8 W)
    #    => tau >= 8 * (F(s_a)/s_a - F(s_b)/s_b) / (m^2 * (s_b - s_a))
    tau_min = mp.zero
    for a_idx, b_idx in ((0, K - 1), (0, K // 2), (K // 2, K - 1)):
        if b_idx > a_idx:
            slope_diff = y_list[a_idx] / s_list[a_idx] - y_list[b_idx] / s_list[b_idx]
            if slope_diff > 0:
                cand = 8 * slope_diff / (mp.mpf(m * m) * (s_list[b_idx] - s_list[a_idx]))
                if cand > tau_min:
                    tau_min = cand
    if tau_min <= 0 or tau_min >= tau_max:
        # Fallback defensive bracket if extreme scale makes slope_diff tiny
        tau_min = tau_max * mp.mpf("1e-12")
    # Small safety margin on bracket endpoints
    tau_lo_bound = tau_min * mp.mpf("0.5")
    tau_hi_bound = tau_max * mp.mpf("1.0001")

    # Select m+1 well-spaced anchor indices (including s_0=0) + 1 primary test index
    # Anchor indices in s_list: spread across [0, K-1]
    if K == m + 2:
        anchor_idxs = list(range(m))
        test_idx = m
        extra_idxs = [m, m + 1]
    else:
        # Choose m evenly spaced indices from 0..K-2, keep K-1 and remaining as checks
        anchor_idxs = sorted({round(r * (K - 2) / (m - 1)) for r in range(m)}) if m > 1 else [0]
        # Guarantee exact length m
        cur = 0
        while len(anchor_idxs) < m:
            if cur not in anchor_idxs:
                anchor_idxs.append(cur)
            cur += 1
        anchor_idxs.sort()
        anchor_set = set(anchor_idxs)
        extra_idxs = [idx for idx in range(K) if idx not in anchor_set]
        test_idx = extra_idxs[0]

    def phi(tau):
        # O(1)-normalized interpolation residual at test_idx (avoids (1/dx)^m divided-diff blowup)
        xs = [mp.one] + [mp.exp(-tau * s_list[i]) for i in anchor_idxs]
        ys = [mp.one] + [mp.exp(-tau * y_list[i]) for i in anchor_idxs]
        coeffs = _poly_coeffs_from_nodes(xs, ys)
        x_test = mp.exp(-tau * s_list[test_idx])
        y_test = mp.exp(-tau * y_list[test_idx])
        return _eval_poly(coeffs, x_test) - y_test

    def evaluate_candidate(tau):
        xs = [mp.one] + [mp.exp(-tau * s_list[i]) for i in anchor_idxs]
        ys = [mp.one] + [mp.exp(-tau * y_list[i]) for i in anchor_idxs]
        coeffs = _poly_coeffs_from_nodes(xs, ys)
        c0 = coeffs[0]
        if c0 <= 0:
            return None
        ak = [c / c0 for c in coeffs[1:]]
        # Verify residual across ALL extra samples
        max_res = mp.zero
        for idx in extra_idxs:
            xr = mp.exp(-tau * s_list[idx])
            yr = mp.exp(-tau * y_list[idx])
            res = abs(_eval_poly(coeffs, xr) - yr)
            if res > max_res:
                max_res = res
        return coeffs, ak, max_res

    def refine_bracket(a, b, fa, fb):
        # Hybrid bisection + secant to full relative mpmath precision (scale-invariant for W=1e140+)
        tol_tau = mp.power(10, -(mp.dps - 20))
        for it_num in range(min(400, mp.prec)):
            if abs(b - a) <= tol_tau * abs(b):
                break
            mid = (a + b) / 2
            if it_num % 2 == 1 and fb != fa:
                sec = b - fb * (b - a) / (fb - fa)
                if a < sec < b:
                    mid = sec
            fm = phi(mid)
            if fm == 0:
                return mid
            if (fa < 0 and fm < 0) or (fa > 0 and fm > 0):
                a, fa = mid, fm
            else:
                b, fb = mid, fm
        return (a + b) / 2

    # Log-space scan over [tau_lo_bound, tau_hi_bound] scaled with m
    n_grid = max(96, 8 * m)
    log_lo = mp.log(tau_lo_bound)
    log_hi = mp.log(tau_hi_bound)
    grid = [mp.exp(log_lo + (log_hi - log_lo) * i / n_grid) for i in range(n_grid + 1)]
    vals = [phi(t) for t in grid]

    roots = []
    for i in range(n_grid):
        f0, f1 = vals[i], vals[i + 1]
        if f0 == 0:
            roots.append(grid[i])
        elif (f0 < 0 < f1) or (f1 < 0 < f0):
            roots.append(refine_bracket(grid[i], grid[i + 1], f0, f1))

    # Fallback: refine around ALL local minima of |phi| in case two roots lie inside one grid cell
    if not roots:
        abs_vals = [abs(v) for v in vals]
        local_mins = [
            i for i in range(1, n_grid) if abs_vals[i] <= abs_vals[i - 1] and abs_vals[i] <= abs_vals[i + 1]
        ]
        if not local_mins:
            local_mins = [min(range(len(vals)), key=lambda idx: abs_vals[idx])]
        for center in local_mins:
            lo_idx = max(0, center - 1)
            hi_idx = min(n_grid, center + 1)
            sub_n = 32
            t_a, t_b = grid[lo_idx], grid[hi_idx]
            sub_g = [t_a + (t_b - t_a) * j / sub_n for j in range(sub_n + 1)]
            sub_v = [phi(t) for t in sub_g]
            for j in range(sub_n):
                f0, f1 = sub_v[j], sub_v[j + 1]
                if f0 == 0:
                    roots.append(sub_g[j])
                elif (f0 < 0 < f1) or (f1 < 0 < f0):
                    roots.append(refine_bracket(sub_g[j], sub_g[j + 1], f0, f1))

    best = None
    tol_a = mp.mpf("1e-12")
    tol_res = mp.mpf("1e-15")
    for tau in roots:
        cand = evaluate_candidate(tau)
        if cand is None:
            continue
        coeffs, ak, max_res = cand
        if max_res <= tol_res and all(mp.one - tol_a <= a <= 2 + tol_a for a in ak):
            if best is None or max_res < best[2]:
                best = (tau, ak, max_res)

    if best is None:
        raise ValueError("Failed to find consistent positive W and weights for V_n samples")

    tau_star, ak_star, _ = best
    w = mp.one / tau_star
    # Clamp tiny numerical overshoot on a_k in [1-tol, 1) -> 1 before log2
    ds = [w * mp.log(max(mp.one, a), 2) for a in ak_star]
    return w, ds


def coordinates(n, w, ds, tol):
    """Point 0 at origin, x-axis through farthest point from point 0."""
    if not w:
        return [(mp.zero, mp.zero)] * n
    if w < 0 or any(d < -tol * w or d > w * (1 + tol) for d in ds):
        raise ValueError("Distances out of range; check precision")
    D = [[mp.zero] * n for _ in range(n)]
    for (i, j), d in zip(it.combinations(range(n), 2), ds):
        D[i][j] = D[j][i] = max(mp.zero, d)
    gram = [[(D[0][i] ** 2 + D[0][j] ** 2 - D[i][j] ** 2) / 2 for j in range(n)] for i in range(n)]
    basis = []
    unused = set(range(1, n))
    while unused:
        pivot = max(unused, key=lambda i: gram[i][i])
        if gram[pivot][pivot] <= (tol ** 2) * (w ** 2):
            break
        scale = mp.sqrt(gram[pivot][pivot])
        v = [gram[i][pivot] / scale for i in range(n)]
        basis.append(v)
        unused.remove(pivot)
        for i in range(n):
            for j in range(n):
                gram[i][j] -= v[i] * v[j]
    while len(basis) < 2:
        basis.append([mp.zero] * n)
    P = list(zip(*basis))
    ds2 = [distance(a, b) for a, b in it.combinations(P, 2)]
    err = max([mp.zero] + [abs(d - a) for d, a in zip(ds2, ds)])
    if err > tol * w * 100:
        raise ValueError("No consistent Euclidean reconstruction; check data accuracy")
    return P


def precision(n, mode):
    """Adaptive decimal precision accounting for Vandermonde/Chebyshev conditioning."""
    m = count(n)
    if mode == "primes":
        return 80
    if mode == "chebyshev":
        return max(90, 90 + 4 * m)
    if mode == "samples":
        return max(100, 100 + 5 * m)
    if mode == "jet":
        # Vandermonde on {1^2, ..., m^2} + (2m)! factorial scaling in exponential series
        log10_2m = int(math.ceil(math.lgamma(2 * m + 1) / math.log(10.0)))
        log10_m2 = int(math.ceil(2.0 * math.lgamma(m + 1) / math.log(10.0)))
        return max(80, 80 + log10_2m + log10_m2 + 2 * m)
    raise ValueError(f"Unknown mode: {mode}")


def encode(points, mode="primes", diameter=False, project=False, compact=False, num_samples=None):
    _check_bool_flag(diameter, "diameter")
    _check_bool_flag(project, "project")
    _check_bool_flag(compact, "compact")
    if mode not in ("primes", "jet", "chebyshev", "samples"):
        raise ValueError("Known modes are: primes, jet, chebyshev, samples")
    if compact and mode not in ("primes", "samples"):
        raise ValueError("Compact V_n supports modes: primes, samples")
    if not compact and mode == "samples":
        raise ValueError("Mode samples is defined for compact V_n (pass --compact)")
    if project and diameter:
        raise ValueError("Choose either --project or --diameter, not both")

    layers = 1
    if project:
        positions(points, True)
        layers = (len(points[0]) + 1) // 2
        points = [(list(p) + [0])[2 * j : 2 * j + 2] for j in range(layers) for p in points]
    n = len(points)
    count(n)
    prec = precision(n, mode)
    with mp.workdps(prec + 25):
        pts = positions(points, diameter)
        if project:
            size = n // layers
            pts = [tuple(x - y for x, y in zip(p, pts[(i // size) * size])) for i, p in enumerate(pts)]
        w, d = geometry(pts, diameter)
        record = {"n": n, "mode": mode}
        if mode == "primes":
            obs = losses(n, w, d, compact)
            record["values"] = [mp.nstr(x, prec) for x in obs]
        elif mode == "jet":
            obs = jet(n, w, d)
            record["values"] = [mp.nstr(x, prec) for x in obs]
        elif mode == "chebyshev":
            d3 = jet(n, w, d, kmax=3)
            sc = chebyshev_scales(n, w)
            sm = [profile(n, w, d, s, compact=False) for s in sc]
            record["derivs"] = [mp.nstr(x, prec) for x in d3]
            record["scales"] = [mp.nstr(s, prec) for s in sc]
            record["values"] = [mp.nstr(y, prec) for y in sm]
        elif mode == "samples":
            sc = v_sample_scales(n, w, num_samples=num_samples)
            sm = [profile(n, w, d, s, compact=True) for s in sc]
            record["scales"] = [mp.nstr(s, prec) for s in sc]
            record["values"] = [mp.nstr(y, prec) for y in sm]
        if project:
            record["layers"] = layers
        if compact:
            record["compact"] = True
        return record


def _parse_finite_list(raw_list, label):
    if not isinstance(raw_list, list):
        raise ValueError(f"{label} must be a list")
    out = []
    for v in raw_list:
        if isinstance(v, bool) or not isinstance(v, (int, float, str, mp.mpf)):
            raise ValueError(f"Invalid numeric entry in {label}")
        x = mp.mpf(str(v))
        if not mp.isfinite(x):
            raise ValueError(f"Non-finite entry in {label}")
        out.append(x)
    return out


def decode(record):
    if not isinstance(record, dict):
        raise ValueError("Measurement record must be a JSON object")
    if "n" not in record or "mode" not in record:
        raise ValueError("Measurement record must contain 'n' and 'mode'")
    n = record["n"]
    mode = record["mode"]
    count(n)
    if mode not in ("jet", "primes", "chebyshev", "samples"):
        raise ValueError("Known modes are: primes, jet, chebyshev, samples")
    compact = record.get("compact", False)
    _check_bool_flag(compact, "compact")
    if compact and mode not in ("primes", "samples"):
        raise ValueError("Unsupported mode for compact V_n")
    if not compact and mode == "samples":
        raise ValueError("Mode samples requires compact=true (V_n)")

    layers = record.get("layers", 1)
    if not isinstance(layers, int) or isinstance(layers, bool) or layers < 1 or n % layers:
        raise ValueError("Invalid layers count")

    # Dynamically boost working precision if caller supplied extra-precision strings
    extra_dps = 0
    for field in ("values", "derivs", "scales"):
        raw = record.get(field)
        if isinstance(raw, list):
            for v in raw:
                extra_dps = max(extra_dps, len(str(v)))
    work_dps = max(precision(n, mode), extra_dps) + 30

    with mp.workdps(work_dps):
        if mode == "primes":
            obs = _parse_finite_list(record.get("values"), "values")
            w, ds = inverse_primes(n, obs, compact)
        elif mode == "jet":
            obs = _parse_finite_list(record.get("values"), "values")
            w, ds = inverse_jet(n, obs)
        elif mode == "chebyshev":
            d3 = _parse_finite_list(record.get("derivs"), "derivs")
            sc = _parse_finite_list(record.get("scales"), "scales")
            sm = _parse_finite_list(record.get("values"), "values")
            w, ds = inverse_chebyshev(n, d3, sc, sm)
        else:
            sc = _parse_finite_list(record.get("scales"), "scales")
            sm = _parse_finite_list(record.get("values"), "values")
            w, ds = inverse_v_samples(n, sc, sm)

        scale = w
        if layers > 1:
            size = n // layers

            def entry(i, j):
                return ds[i * (2 * n - i - 1) // 2 + (j - i - 1)]

            ds = [
                norm([entry(i + l * size, j + l * size) for l in range(layers)])
                for i, j in it.combinations(range(size), 2)
            ]
            n = size
            scale = max(ds, default=mp.zero)

        P = coordinates(n, scale, ds, mp.mpf("1e-17"))

        def num(t):
            return mp.nstr(t if abs(t) > mp.mpf("1e-30") * scale else mp.zero, 30)

        return {
            "width": num(w),
            "points": [[num(x) for x in pt] for pt in P],
            "distances": [num(d) for d in ds],
        }


def examples():
    yield [[0, 0], [1, 0], [1, 1], [0, 1], [0, 0]]
    yield [[0, 0], [3, 0], [0, 4]]
    yield [[1, 2]]
    yield [[0, 0], [1, 0]]
    yield [[6, 3]] * 4
    for row in ([0, 1, 4, 10, 12, 17], [0, 1, 8, 11, 13, 17]):
        yield [[x, 0] for x in row]


def test():
    rng = random.Random(3017)
    cases = list(examples()) + [
        [[rng.randrange(-9, 10), rng.randrange(-9, 10)] for _ in range(n)]
        for n in range(2, 9)
        for _ in range(5)
    ]
    cases += [[[0, 0], [2, 2], [4, 4], [12, 12], [2, 2]], [[0, 0], [1, 0], [2, "0.000001"]]]

    with mp.workdps(75):
        for n in range(2, 10):
            U = sparse_tensor(n)
            m = count(n)
            V = sparse_tensor(n, True)
            assert V["nnz"] == 2 * m + 1 and V["shape"] == [m + n] * n
            assert U["nnz"] == 4 * m + 9 and U["shape"] == [9 + 2 * m + 2 * (n - 1)] * n
            assert len(set(tuple(x) for x, _ in U["entries"])) == U["nnz"]
            assert all(all(0 <= i < U["shape"][0] for i in x) for x, _ in U["entries"])

        # 1. All 3 U_n channels (primes, jet, chebyshev) on all 44 planar configs
        for mode in ("primes", "jet", "chebyshev"):
            err = mp.zero
            for pts in cases:
                w, d = geometry(positions(pts))
                data = json.loads(json.dumps(encode(pts, mode)))
                res = decode(data)
                w2, d2 = geometry(positions(res["points"]))
                err = max(err, abs(w - w2), *[abs(x - y) for x, y in zip(d, d2)])
            print(f"U_n {mode:9s}: {len(cases)} planar configs, max err = {mp.nstr(err, 6)}")
            assert err < mp.mpf("1e-15")

        # 2. Both V_n channels (primes, p=2-only samples) on all 44 planar configs
        for mode in ("primes", "samples"):
            err = mp.zero
            for pts in cases:
                w, d = geometry(positions(pts))
                data = json.loads(json.dumps(encode(pts, mode, compact=True)))
                res = decode(data)
                w2, d2 = geometry(positions(res["points"]))
                err = max(err, abs(w - w2), *[abs(x - y) for x, y in zip(d, d2)])
            print(f"V_n {mode:9s}: {len(cases)} planar configs, max err = {mp.nstr(err, 6)}")
            assert err < mp.mpf("1e-15")

        # 3. High-n jet stress test (n=15, m=105) verifying factorial precision fix
        pts15 = [[rng.randrange(-20, 21), rng.randrange(-20, 21)] for _ in range(15)]
        w15, d15 = geometry(positions(pts15))
        for mode, comp in (("jet", False), ("chebyshev", False), ("primes", True)):
            res15 = decode(encode(pts15, mode, compact=comp))
            w15_2, d15_2 = geometry(positions(res15["points"]))
            err15 = max([abs(w15 - w15_2)] + [abs(a - b) for a, b in zip(d15, d15_2)])
            print(f"n=15 (m=105) {mode:9s} compact={comp}: max err = {mp.nstr(err15, 6)}")
            assert err15 < mp.mpf("1e-15")

        # 4. Multi-dimensional --project and --diameter across all 5 channels
        for dim in (1, 3, 4, 5):
            pts = [[rng.randrange(-5, 6) for _ in range(dim)] for _ in range(4)]
            for mode, comp in (
                ("primes", False),
                ("jet", False),
                ("chebyshev", False),
                ("primes", True),
                ("samples", True),
            ):
                res = decode(encode(pts, mode, project=True, compact=comp))
                da = geometry(positions(pts, True), True)[1]
                db = geometry(positions(res["points"], True), True)[1]
                assert len(db) == len(da) and max(abs(u - v) for u, v in zip(da, db)) < mp.mpf("1e-15")
        print("Verified --project layers in dims 1, 3, 4, 5 across all 5 U_n/V_n channels.")

        # 5. V_n samples stress tests: random n=10 (m=45) and extreme large scale W=1e140
        rng42 = random.Random(42)
        pts10 = [[rng42.randrange(-20, 21), rng42.randrange(-20, 21)] for _ in range(10)]
        w10, d10 = geometry(positions(pts10))
        res10 = decode(encode(pts10, "samples", compact=True))
        w10_2, d10_2 = geometry(positions(res10["points"]))
        err10 = max([abs(w10 - w10_2)] + [abs(a - b) for a, b in zip(d10, d10_2)])
        print(f"V_10 (m=45) samples: max err = {mp.nstr(err10, 6)}")
        assert err10 < mp.mpf("1e-15")

        pts_big = [["0", "0"], ["3e140", "0"], ["0", "4e140"]]
        w_big, d_big = geometry(positions(pts_big))
        res_big = decode(encode(pts_big, "samples", compact=True))
        w_big2, d_big2 = geometry(positions(res_big["points"]))
        rel_big = max([abs(w_big - w_big2) / w_big] + [abs(a - b) / w_big for a, b in zip(d_big, d_big2)])
        print(f"V_3 extreme scale W=1e140 samples: rel err = {mp.nstr(rel_big, 6)}")
        assert rel_big < mp.mpf("1e-15")

        # 6. Negative tests: bool/type/missing-key/singular-scale/out-of-range-weight guards
        rec_cheb = encode([[0, 0], [3, 0], [0, 4]], "chebyshev")
        for bad in (
            {"n": 2, "mode": "primes", "values": ["0", "0"], "layers": True},
            {"n": 2, "mode": "primes", "values": ["0", "0"], "compact": 1},
            {"n": True, "mode": "primes", "values": ["0"]},
            {"n": 2, "mode": "primes", "values": 123},
            {"n": 2, "mode": "primes", "values": None},
            {"mode": "primes", "values": ["0"]},
            {"n": 3, "mode": "chebyshev", "scales": ["1", "2", "3"], "values": ["0.1"] * 3},
            dict(rec_cheb, scales=["1e10", "2", "3"]),
            {"n": 3, "mode": "samples", "scales": ["1", "2", "3", "4", "5"], "values": ["0.1"] * 5},
        ):
            try:
                decode(bad)
                raise AssertionError(f"Malformed record should have failed: {bad}")
            except ValueError:
                pass

        # Out-of-range Chebyshev weight (a_0 = 3.0 > 2) must be rejected
        with mp.workdps(120):
            bad_w, bad_ak = mp.mpf("1.0"), [mp.mpf("3.0"), mp.mpf("1.5"), mp.mpf("1.2")]
            bad_d = [bad_w * mp.log(a, 2) for a in bad_ak]
            bad_d3 = jet(3, bad_w, bad_d, kmax=3)
            bad_sc = chebyshev_scales(3, bad_w)
            bad_sm = [profile(3, bad_w, bad_d, s, compact=False) for s in bad_sc]
            try:
                inverse_chebyshev(3, bad_d3, bad_sc, bad_sm)
                raise AssertionError("Out-of-range Chebyshev weight a_0=3.0 should have failed")
            except ValueError:
                pass
        print("Verified strict bool/type/missing-key/singular/weight validation guards.")


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    subs = parser.add_subparsers(dest="task", required=True)
    t = subs.add_parser("tensor")
    t.add_argument("n", type=int)
    t.add_argument("--compact", action="store_true", help="Compact variant V_n")
    for name in ("encode", "decode"):
        item = subs.add_parser(name)
        item.add_argument("file", help="JSON file or - for stdin")
        if name == "encode":
            item.add_argument("--project", action="store_true", help="Planar projection layers")
            item.add_argument("--compact", action="store_true", help="Compact variant V_n")
            item.add_argument("--diameter", action="store_true", help="Algebraic diameter model")
            item.add_argument(
                "--mode",
                choices=("primes", "jet", "chebyshev", "samples"),
                default="primes",
            )
            item.add_argument("--num-samples", type=int, default=None)
    subs.add_parser("test")
    subs.add_parser("demo")
    args = parser.parse_args()
    if args.task == "test":
        return test()
    if args.task == "tensor":
        result = sparse_tensor(args.n, args.compact)
    elif args.task == "demo":
        result = []
        for pts in examples():
            result.append(
                {
                    "input": pts,
                    "primes": decode(encode(pts, "primes"))["points"],
                    "jet": decode(encode(pts, "jet"))["points"],
                    "chebyshev": decode(encode(pts, "chebyshev"))["points"],
                    "v_samples": decode(encode(pts, "samples", compact=True))["points"],
                }
            )
    else:
        if args.file == "-":
            data = json.load(sys.stdin, parse_float=str)
        else:
            with open(args.file, encoding="utf-8") as inp:
                data = json.load(inp, parse_float=str)
        if args.task == "encode":
            result = encode(
                data,
                args.mode,
                args.diameter,
                args.project,
                args.compact,
                args.num_samples,
            )
        else:
            result = decode(data)
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    try:
        main()
    except (ValueError, TypeError, KeyError, OverflowError, ZeroDivisionError) as err:
        raise SystemExit(f"Data or precision error: {err}")
