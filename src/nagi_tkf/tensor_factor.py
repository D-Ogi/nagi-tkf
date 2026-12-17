"""Pure-stdlib NPT-CQA Low-Rank Spectral Tensor Factorization & Query Engine.

Implements deterministic truncated SVD via subspace iteration + Jacobi eigen-solver,
NPT-CQA Theorem 5 symmetric INT8 quantization with per-component FP32 scales,
and exact sparse outlier residual extraction:

    X_hat = (Q_U * diag(s_U)) * diag(sigma) * (Q_V * diag(s_V))^T + S_sparse

Zero third-party dependencies (no numpy/scipy), strictly iterative, deterministic.
"""

from __future__ import annotations

import math
import struct
from typing import Dict, List, Sequence, Tuple

from . import core as tc


def _f32(x: float) -> float:
    """Round Python float64 to exact IEEE binary32 for deterministic round-trip."""
    return struct.unpack("<f", struct.pack("<f", float(x)))[0]


def _splitmix64(x: int) -> int:
    x = (x + 0x9E3779B97F4A7C15) & 0xFFFFFFFFFFFFFFFF
    x = ((x ^ (x >> 30)) * 0xBF58476D1CE4E5B9) & 0xFFFFFFFFFFFFFFFF
    x = ((x ^ (x >> 27)) * 0x94D049BB133111EB) & 0xFFFFFFFFFFFFFFFF
    return (x ^ (x >> 31)) & 0xFFFFFFFFFFFFFFFF


def _det_unit_gauss_like(seed: int) -> float:
    """Deterministic bounded pseudo-random scalar in [-1.0, 1.0]."""
    h = _splitmix64(seed)
    return ((h & 0xFFFFFF) / 8388608.0) - 1.0


def _mgs_orthonormalize(cols: List[List[float]]) -> List[List[float]]:
    """Modified Gram-Schmidt orthonormalization on a list of column vectors."""
    out: List[List[float]] = []
    for col in cols:
        v = list(col)
        for q in out:
            dot = sum(a * b for a, b in zip(v, q))
            if dot != 0.0:
                for i in range(len(v)):
                    v[i] -= dot * q[i]
        nrm = math.sqrt(sum(a * a for a in v))
        if nrm > 1e-12:
            inv = 1.0 / nrm
            out.append([a * inv for a in v])
    return out


def _jacobi_symmetric_eigen(mat: List[List[float]], max_sweeps: int = 24) -> Tuple[List[float], List[List[float]]]:
    """Deterministic cyclic Jacobi eigendecomposition of a small r x r symmetric matrix."""
    n = len(mat)
    if n == 0:
        return [], []
    a = [list(row) for row in mat]
    evecs = [[1.0 if i == j else 0.0 for j in range(n)] for i in range(n)]
    for _ in range(max_sweeps):
        max_off = 0.0
        for p in range(n):
            for q in range(p + 1, n):
                apq = a[p][q]
                if abs(apq) > max_off:
                    max_off = abs(apq)
                if abs(apq) < 1e-13:
                    continue
                app = a[p][p]
                aqq = a[q][q]
                tau = (aqq - app) / (2.0 * apq)
                t = (1.0 / (tau + math.sqrt(1.0 + tau * tau))) if tau >= 0.0 else (
                    -1.0 / (-tau + math.sqrt(1.0 + tau * tau))
                )
                c = 1.0 / math.sqrt(1.0 + t * t)
                s = t * c
                a[p][p] = app - t * apq
                a[q][q] = aqq + t * apq
                a[p][q] = 0.0
                a[q][p] = 0.0
                for k in range(n):
                    if k != p and k != q:
                        akp = a[k][p]
                        akq = a[k][q]
                        a[k][p] = c * akp - s * akq
                        a[p][k] = a[k][p]
                        a[k][q] = s * akp + c * akq
                        a[q][k] = a[k][q]
                for k in range(n):
                    ekp = evecs[k][p]
                    ekq = evecs[k][q]
                    evecs[k][p] = c * ekp - s * ekq
                    evecs[k][q] = s * ekp + c * ekq
        if max_off < 1e-12:
            break
    evals = [a[i][i] for i in range(n)]
    order = sorted(range(n), key=lambda idx: evals[idx], reverse=True)
    evals_s = [evals[i] for i in order]
    evecs_s = [[evecs[r][i] for i in order] for r in range(n)]
    return evals_s, evecs_s


def build_factor_tensor(
    num_nodes: int,
    node_term_weights: Sequence[Dict[int, float]],
    concept_sym_ids: Sequence[int],
    rank: int = 24,
    max_residuals: int = 65536,
    residual_threshold: float = 0.12,
    subspace_iters: int = 4,
) -> tc.FactorTensor:
    """Factorize sparse TF-IDF Node x Concept matrix into INT8 low-rank + sparse outlier residual.

    Args:
        num_nodes: Total nodes N in the document.
        node_term_weights: List of length N mapping sym_id -> raw term weight (count or tf-idf).
        concept_sym_ids: Strictly ascending unique sym_ids of length C (<= MAX_FACT_CONCEPTS).
        rank: Target spectral rank r (capped at min(rank, MAX_FACT_RANK, N, C)).
        max_residuals: Cap on exact sparse residual entries (<= MAX_FACT_RESIDUAL).
        residual_threshold: Minimum |X_ij - X_hat_ij| to retain in sparse residual.
        subspace_iters: Number of deterministic subspace power iterations.
    """
    n_c = len(concept_sym_ids)
    if num_nodes == 0 or n_c == 0 or rank <= 0:
        return tc.FactorTensor(
            num_nodes=num_nodes,
            num_concepts=n_c,
            rank=0,
            concept_sym_ids=tuple(concept_sym_ids),
            sigma=(),
            s_u=(),
            s_v=(),
            q_u=b"",
            q_v=b"",
            res_scale=0.0,
            res_node=(),
            res_concept=(),
            res_q16=(),
            energy_retained_pct=100.0 if (num_nodes == 0 or n_c == 0) else 0.0,
            frob_rel_err=0.0,
        )

    c_to_col = {sid: j for j, sid in enumerate(concept_sym_ids)}

    # 1. Compute document frequency & L2-normalized sparse TF-IDF rows
    df = [0] * n_c
    raw_rows: List[List[Tuple[int, float]]] = []
    for i in range(num_nodes):
        row_items: List[Tuple[int, float]] = []
        tw = node_term_weights[i] if i < len(node_term_weights) else {}
        for sid, val in tw.items():
            col = c_to_col.get(sid)
            if col is not None and val > 0.0:
                row_items.append((col, float(val)))
                df[col] += 1
        row_items.sort()
        raw_rows.append(row_items)

    idf = [math.log((num_nodes + 1.0) / (df[j] + 1.0)) + 1.0 for j in range(n_c)]
    rows: List[List[Tuple[int, float]]] = []
    nonempty_rows: List[int] = []
    x_norm_sq = 0.0
    for i, ritems in enumerate(raw_rows):
        if not ritems:
            rows.append([])
            continue
        weighted = [(col, (1.0 + math.log(val)) * idf[col]) for col, val in ritems]
        rnrm = math.sqrt(sum(w * w for _, w in weighted))
        if rnrm > 1e-12:
            inv = 1.0 / rnrm
            normed = [(col, w * inv) for col, w in weighted]
            rows.append(normed)
            nonempty_rows.append(i)
            x_norm_sq += 1.0  # unit row norm
        else:
            rows.append([])

    if x_norm_sq <= 1e-12:
        return tc.FactorTensor(
            num_nodes=num_nodes,
            num_concepts=n_c,
            rank=0,
            concept_sym_ids=tuple(concept_sym_ids),
            sigma=(),
            s_u=(),
            s_v=(),
            q_u=b"",
            q_v=b"",
            res_scale=0.0,
            res_node=(),
            res_concept=(),
            res_q16=(),
            energy_retained_pct=100.0,
            frob_rel_err=0.0,
        )

    eff_r = min(rank, tc.MAX_FACT_RANK, len(nonempty_rows), n_c)
    oversample = min(eff_r + 6, n_c, len(nonempty_rows))

    # 2. Deterministic randomized subspace iteration on X (sparse N x C)
    # Build initial right test basis Q_v0 (C x oversample)
    v_cols: List[List[float]] = []
    for k in range(oversample):
        v_cols.append([_det_unit_gauss_like((k + 1) * 0x1000003 + j * 0x9E37) for j in range(n_c)])
    v_cols = _mgs_orthonormalize(v_cols)
    p_dim = len(v_cols)

    # Sparse multiply helpers: Y = X * V (N x p), Z = X^T * U (C x p)
    def mul_x_v(v_basis: List[List[float]]) -> List[List[float]]:
        k_cnt = len(v_basis)
        u_out = [[0.0] * num_nodes for _ in range(k_cnt)]
        for i in nonempty_rows:
            row = rows[i]
            for k in range(k_cnt):
                vk = v_basis[k]
                acc = 0.0
                for col, w in row:
                    acc += w * vk[col]
                u_out[k][i] = acc
        return u_out

    def mul_xt_u(u_basis: List[List[float]]) -> List[List[float]]:
        k_cnt = len(u_basis)
        v_out = [[0.0] * n_c for _ in range(k_cnt)]
        for i in nonempty_rows:
            row = rows[i]
            for k in range(k_cnt):
                uk_i = u_basis[k][i]
                if uk_i == 0.0:
                    continue
                vk = v_out[k]
                for col, w in row:
                    vk[col] += uk_i * w
        return v_out

    u_cols: List[List[float]] = []
    for _ in range(subspace_iters):
        u_cols = _mgs_orthonormalize(mul_x_v(v_cols))
        if not u_cols:
            break
        v_cols = _mgs_orthonormalize(mul_xt_u(u_cols))
        if not v_cols:
            break

    # Final exact Rayleigh-Ritz SVD on small projected matrix B = U^T X (p x C)
    u_cols = _mgs_orthonormalize(mul_x_v(v_cols))
    p_dim = len(u_cols)
    if p_dim == 0:
        eff_r = 0
    else:
        b_rows = mul_xt_u(u_cols)  # b_rows[k][j] = (U^T X)[k, j]
        # Small Gram matrix G = B B^T (p x p)
        gram = [[0.0] * p_dim for _ in range(p_dim)]
        for a in range(p_dim):
            ba = b_rows[a]
            for b in range(a, p_dim):
                bb = b_rows[b]
                val = sum(x * y for x, y in zip(ba, bb))
                gram[a][b] = val
                gram[b][a] = val
        evals, evecs = _jacobi_symmetric_eigen(gram)
        eff_r = min(eff_r, sum(1 for ev in evals if ev > 1e-10))

    if eff_r == 0:
        return tc.FactorTensor(
            num_nodes=num_nodes,
            num_concepts=n_c,
            rank=0,
            concept_sym_ids=tuple(concept_sym_ids),
            sigma=(),
            s_u=(),
            s_v=(),
            q_u=b"",
            q_v=b"",
            res_scale=0.0,
            res_node=(),
            res_concept=(),
            res_q16=(),
            energy_retained_pct=0.0,
            frob_rel_err=1.0,
        )

    # Reconstruct true top-r singular triplets (U_r, sigma_r, V_r)
    sigma_list: List[float] = []
    u_final: List[List[float]] = []  # eff_r x N
    v_final: List[List[float]] = []  # eff_r x C
    for k in range(eff_r):
        sig = math.sqrt(max(evals[k], 0.0))
        if sig <= 1e-10:
            break
        # u_k = sum_m evecs[m][k] * u_cols[m]
        uk = [0.0] * num_nodes
        vk = [0.0] * n_c
        inv_sig = 1.0 / sig
        for m in range(p_dim):
            w = evecs[m][k]
            if w == 0.0:
                continue
            um = u_cols[m]
            bm = b_rows[m]
            for i in nonempty_rows:
                uk[i] += w * um[i]
            ws = w * inv_sig
            for j in range(n_c):
                vk[j] += ws * bm[j]
        # Canonical sign fixing (largest-magnitude entry of uk positive) for 100% determinism
        max_idx = 0
        max_abs = 0.0
        for i in nonempty_rows:
            av = abs(uk[i])
            if av > max_abs:
                max_abs = av
                max_idx = i
        if uk[max_idx] < 0.0:
            for i in nonempty_rows:
                uk[i] = -uk[i]
            for j in range(n_c):
                vk[j] = -vk[j]
        sigma_list.append(_f32(sig))
        u_final.append(uk)
        v_final.append(vk)

    eff_r = len(sigma_list)
    # 3. NPT-CQA Theorem 5 per-component symmetric INT8 quantization
    s_u_list: List[float] = []
    s_v_list: List[float] = []
    q_u_cols: List[List[int]] = []
    q_v_cols: List[List[int]] = []

    for k in range(eff_r):
        uk = u_final[k]
        vk = v_final[k]
        umax = max((abs(uk[i]) for i in nonempty_rows), default=0.0)
        vmax = max((abs(x) for x in vk), default=0.0)
        su = _f32(umax / 127.0) if umax > 0.0 else 0.0
        sv = _f32(vmax / 127.0) if vmax > 0.0 else 0.0
        s_u_list.append(su)
        s_v_list.append(sv)
        if su > 0.0:
            inv_su = 1.0 / su
            qu = [max(-127, min(127, int(round(uk[i] * inv_su)))) for i in range(num_nodes)]
        else:
            qu = [0] * num_nodes
        if sv > 0.0:
            inv_sv = 1.0 / sv
            qv = [max(-127, min(127, int(round(vk[j] * inv_sv)))) for j in range(n_c)]
        else:
            qv = [0] * n_c
        q_u_cols.append(qu)
        q_v_cols.append(qv)

    # Pack row-major int8 bytes [N x r] and [C x r]
    q_u_bytes = bytearray(num_nodes * eff_r)
    for i in range(num_nodes):
        base = i * eff_r
        for k in range(eff_r):
            q_u_bytes[base + k] = q_u_cols[k][i] & 0xFF
    q_v_bytes = bytearray(n_c * eff_r)
    for j in range(n_c):
        base = j * eff_r
        for k in range(eff_r):
            q_v_bytes[base + k] = q_v_cols[k][j] & 0xFF

    # Effective per-component weights w_k = s_u[k] * sigma[k] * s_v[k]
    comp_w = [s_u_list[k] * sigma_list[k] * s_v_list[k] for k in range(eff_r)]

    # 4. Sparse outlier residual extraction on observed non-zero entries
    cand_res: List[Tuple[float, int, int, float]] = []  # (|err|, node_i, col_j, err)
    x_dot_m = 0.0
    for i in nonempty_rows:
        row = rows[i]
        u_i = [q_u_cols[k][i] * comp_w[k] for k in range(eff_r)]
        for col, x_val in row:
            m_ij = 0.0
            for k in range(eff_r):
                m_ij += u_i[k] * q_v_cols[k][col]
            x_dot_m += x_val * m_ij
            err = x_val - m_ij
            aerr = abs(err)
            if aerr > residual_threshold:
                cand_res.append((aerr, i, col, err))

    cap_res = min(max_residuals, tc.MAX_FACT_RESIDUAL)
    if len(cand_res) > cap_res:
        cand_res.sort(key=lambda t: (-t[0], t[1], t[2]))
        cand_res = cand_res[:cap_res]

    # Sort selected residuals canonically by (node_i, col_j)
    cand_res.sort(key=lambda t: (t[1], t[2]))
    max_r_abs = max((t[0] for t in cand_res), default=0.0)
    res_scale = _f32(max_r_abs / 32767.0) if max_r_abs > 0.0 else 0.0

    res_nodes: List[int] = []
    res_cols: List[int] = []
    res_q16: List[int] = []
    s_norm_sq = 0.0
    x_dot_s = 0.0
    m_dot_s = 0.0

    if res_scale > 0.0:
        inv_rs = 1.0 / res_scale
        # Quick lookup for x_val on residual coordinates
        for _, i, col, err in cand_res:
            q16 = max(-32767, min(32767, int(round(err * inv_rs))))
            if q16 == 0:
                continue
            res_nodes.append(i)
            res_cols.append(col)
            res_q16.append(q16)
            s_val = q16 * res_scale
            # Recompute exact m_ij for inner-product identity
            m_ij = 0.0
            for k in range(eff_r):
                m_ij += (q_u_cols[k][i] * comp_w[k]) * q_v_cols[k][col]
            x_val = m_ij + err
            s_norm_sq += s_val * s_val
            x_dot_s += x_val * s_val
            m_dot_s += m_ij * s_val

    if not res_nodes:
        res_scale = 0.0

    # 5. Exact O((N+C)*r^2 + nnz*r) Frobenius error of M + S against X (zero dense N x C!)
    # ||M||_F^2 = sum_{a,b} (U_q^T U_q)[a,b] * comp_w[a] * comp_w[b] * (V_q^T V_q)[a,b]
    gu = [[0.0] * eff_r for _ in range(eff_r)]
    gv = [[0.0] * eff_r for _ in range(eff_r)]
    for a in range(eff_r):
        qua = q_u_cols[a]
        qva = q_v_cols[a]
        for b in range(a, eff_r):
            qub = q_u_cols[b]
            qvb = q_v_cols[b]
            du = float(sum(qua[i] * qub[i] for i in nonempty_rows))
            dv = float(sum(qva[j] * qvb[j] for j in range(n_c)))
            gu[a][b] = du
            gu[b][a] = du
            gv[a][b] = dv
            gv[b][a] = dv

    m_norm_sq = 0.0
    for a in range(eff_r):
        for b in range(eff_r):
            m_norm_sq += gu[a][b] * gv[a][b] * comp_w[a] * comp_w[b]

    err_sq = max(0.0, x_norm_sq + m_norm_sq + s_norm_sq - 2.0 * x_dot_m - 2.0 * x_dot_s + 2.0 * m_dot_s)
    frob_rel = math.sqrt(err_sq / x_norm_sq) if x_norm_sq > 0.0 else 0.0
    energy_pct = max(0.0, min(100.0, 100.0 * (1.0 - err_sq / x_norm_sq))) if x_norm_sq > 0.0 else 100.0

    # Sort singular triplets check: sigma is already non-increasing
    return tc.FactorTensor(
        num_nodes=num_nodes,
        num_concepts=n_c,
        rank=eff_r,
        concept_sym_ids=tuple(concept_sym_ids),
        sigma=tuple(sigma_list),
        s_u=tuple(s_u_list),
        s_v=tuple(s_v_list),
        q_u=bytes(q_u_bytes),
        q_v=bytes(q_v_bytes),
        res_scale=res_scale,
        res_node=tuple(res_nodes),
        res_concept=tuple(res_cols),
        res_q16=tuple(res_q16),
        energy_retained_pct=_f32(energy_pct),
        frob_rel_err=_f32(frob_rel),
    )


def _signed_i8(b: int) -> int:
    return b - 256 if b >= 128 else b


def _node_latent_vec(ft: tc.FactorTensor, nid: int) -> List[float]:
    """Return weighted latent vector (Q_U[nid] * s_U * sigma) of length r."""
    r = ft.rank
    if r == 0:
        return []
    base = nid * r
    return [_signed_i8(ft.q_u[base + k]) * ft.s_u[k] * ft.sigma[k] for k in range(r)]


def _concept_latent_vec(ft: tc.FactorTensor, cid: int) -> List[float]:
    """Return weighted latent vector (Q_V[cid] * s_V * sigma) of length r."""
    r = ft.rank
    if r == 0:
        return []
    base = cid * r
    return [_signed_i8(ft.q_v[base + k]) * ft.s_v[k] * ft.sigma[k] for k in range(r)]


def _cosine(a: Sequence[float], b: Sequence[float]) -> float:
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(y * y for y in b))
    if na <= 1e-12 or nb <= 1e-12:
        return 0.0
    return sum(x * y for x, y in zip(a, b)) / (na * nb)


def semantic_query(doc: tc.TKFDocument, query: str, top: int = 10) -> dict:
    """Direct algebraic contraction over FACT = (Q_U * s_U) diag(sigma) (Q_V * s_V)^T + S_sparse.

    Supports querying by:
      - node id (integer string) or exact node label -> finds semantically closest nodes & top concepts
      - concept/term string (exact or case-insensitive substring match against FACT concepts) ->
        contracts query vector through FACT + S_sparse to rank all N nodes & related concepts!
    """
    ft = doc.factor
    if ft.rank == 0 or ft.num_concepts == 0:
        return {"query": query, "mode": "empty_factor", "top_nodes": [], "related_concepts": []}

    r = ft.rank
    n_nodes = ft.num_nodes
    n_c = ft.num_concepts
    concept_names = [doc.symbols[sid] for sid in ft.concept_sym_ids]

    # Check if query targets a node id or exact label
    target_nid: int | None = None
    if query.isdigit() and 0 <= int(query) < n_nodes:
        target_nid = int(query)
    else:
        for nd in doc.nodes:
            if nd.label_sym_id != tc.NONE_U32 and doc.symbols[nd.label_sym_id] == query:
                target_nid = nd.node_id
                break

    if target_nid is not None:
        q_vec = _node_latent_vec(ft, target_nid)
        node_scores = []
        for i in range(n_nodes):
            if i == target_nid:
                continue
            sc = _cosine(q_vec, _node_latent_vec(ft, i))
            if sc > 0.0:
                node_scores.append((sc, i))
        node_scores.sort(reverse=True)

        # Contract target_nid row against all concepts: M[target_nid, j] + S[target_nid, j]
        u_base = target_nid * r
        u_w = [_signed_i8(ft.q_u[u_base + k]) * ft.s_u[k] * ft.sigma[k] for k in range(r)]
        c_scores = [0.0] * n_c
        for j in range(n_c):
            v_base = j * r
            acc = 0.0
            for k in range(r):
                acc += u_w[k] * (_signed_i8(ft.q_v[v_base + k]) * ft.s_v[k])
            c_scores[j] = acc
        if ft.res_scale > 0.0:
            for rn, rc, rq in zip(ft.res_node, ft.res_concept, ft.res_q16):
                if rn == target_nid:
                    c_scores[rc] += rq * ft.res_scale
        top_c = sorted(((c_scores[j], j) for j in range(n_c) if c_scores[j] > 0.0), reverse=True)[:top]
        return {
            "query": query,
            "mode": "node_manifold",
            "query_node_id": target_nid,
            "top_nodes": [(round(sc, 6), i) for sc, i in node_scores[:top]],
            "related_concepts": [(round(sc, 6), concept_names[j], ft.concept_sym_ids[j]) for sc, j in top_c],
        }

    # Term/concept query: match exact, case-insensitive, or multi-token query words
    q_low = query.lower().strip()
    q_parts = [p for p in q_low.split() if p]
    matched_cols: List[Tuple[int, float]] = []
    for j, cname in enumerate(concept_names):
        cl = cname.lower()
        if cl == q_low:
            matched_cols.append((j, 3.0))
        elif any(cl == p for p in q_parts):
            matched_cols.append((j, 2.0))
        elif q_low in cl or any(p in cl for p in q_parts if len(p) >= 3):
            matched_cols.append((j, 1.0))

    if not matched_cols:
        return {"query": query, "mode": "term_no_match", "matched_concepts": [], "top_nodes": [], "related_concepts": []}

    # Exact contraction: score[i] = sum_{(j, w)} w * (M[i, j] + S[i, j])
    # First fold matched concepts into latent query vector q_lat[k] = sum_{(j, w)} w * sigma[k] * s_v[k] * Q_V[j, k]
    q_lat = [0.0] * r
    for j, w in matched_cols:
        v_base = j * r
        for k in range(r):
            q_lat[k] += w * ft.sigma[k] * ft.s_v[k] * _signed_i8(ft.q_v[v_base + k])

    scores = [0.0] * n_nodes
    for i in range(n_nodes):
        u_base = i * r
        acc = 0.0
        for k in range(r):
            acc += (_signed_i8(ft.q_u[u_base + k]) * ft.s_u[k]) * q_lat[k]
        scores[i] = acc

    if ft.res_scale > 0.0:
        w_map = {j: w for j, w in matched_cols}
        for rn, rc, rq in zip(ft.res_node, ft.res_concept, ft.res_q16):
            w = w_map.get(rc)
            if w is not None:
                scores[rn] += w * (rq * ft.res_scale)

    top_nodes = sorted(((scores[i], i) for i in range(n_nodes) if scores[i] > 0.0), reverse=True)[:top]

    # Related concepts by cosine similarity in latent V-space
    q_v_vec = [0.0] * r
    for j, w in matched_cols:
        cv = _concept_latent_vec(ft, j)
        for k in range(r):
            q_v_vec[k] += w * cv[k]
    matched_set = {j for j, _ in matched_cols}
    rel_c = []
    for j in range(n_c):
        if j in matched_set:
            continue
        sc = _cosine(q_v_vec, _concept_latent_vec(ft, j))
        if sc > 0.0:
            rel_c.append((sc, j))
    rel_c.sort(reverse=True)
    return {
        "query": query,
        "mode": "concept_contraction",
        "matched_concepts": [concept_names[j] for j, _ in matched_cols[:10]],
        "top_nodes": [(round(sc, 6), i) for sc, i in top_nodes],
        "related_concepts": [(round(sc, 6), concept_names[j], ft.concept_sym_ids[j]) for sc, j in rel_c[:top]],
    }


def latent_analogy(doc: tc.TKFDocument, pos1: str, neg1: str, pos2: str, top: int = 8) -> dict:
    """Tensor-space vector analogy v(pos1) - v(neg1) + v(pos2) in FACT latent concept space."""
    ft = doc.factor
    if ft.rank == 0 or ft.num_concepts == 0:
        return {"error": "empty_factor", "results": []}
    concept_names = [doc.symbols[sid] for sid in ft.concept_sym_ids]

    def resolve(term: str) -> Tuple[int, str]:
        tl = term.lower().strip()
        for j, name in enumerate(concept_names):
            if name.lower() == tl:
                return j, name
        for j, name in enumerate(concept_names):
            if tl in name.lower():
                return j, name
        raise ValueError(f"Concept not found in FACT: {term!r}")

    i_p1, n_p1 = resolve(pos1)
    i_n1, n_n1 = resolve(neg1)
    i_p2, n_p2 = resolve(pos2)

    def unit(vec: List[float]) -> List[float]:
        nrm = math.sqrt(sum(x * x for x in vec))
        return [x / nrm for x in vec] if nrm > 1e-12 else vec

    vp1 = unit(_concept_latent_vec(ft, i_p1))
    vn1 = unit(_concept_latent_vec(ft, i_n1))
    vp2 = unit(_concept_latent_vec(ft, i_p2))
    target = [vp1[k] - vn1[k] + vp2[k] for k in range(ft.rank)]

    exclude = {i_p1, i_n1, i_p2}
    scored = []
    for j in range(ft.num_concepts):
        if j in exclude:
            continue
        sc = _cosine(target, _concept_latent_vec(ft, j))
        scored.append((sc, j))
    scored.sort(reverse=True)
    return {
        "analogy": f"{n_p1} - {n_n1} + {n_p2}",
        "results": [
            {"concept": concept_names[j], "sym_id": ft.concept_sym_ids[j], "cosine": round(sc, 6)}
            for sc, j in scored[:top]
        ],
    }
