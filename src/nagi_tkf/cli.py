"""tkf.py - AI-native algebraic query & verification CLI for NAGI-TKF/v1 (.ntkf)."""

from __future__ import annotations

import argparse
import collections
import hashlib
import json
import pathlib
import sys
from typing import Dict, List, Optional, Set, Tuple

from . import core as tc
from . import latex_compiler as compiler
from . import quantities as qmod
from . import tensor_factor as tf


def _load(path: pathlib.Path) -> tc.TKFDocument:
    return tc.decode_tkf(tc.read_bounded_regular_file(path, tc.MAX_FILE_BYTES))


def _proves_target(doc: tc.TKFDocument, nid: int) -> Optional[dict]:
    if doc.nodes[nid].kind != tc.NODE_KIND_BY_NAME["PROOF"]:
        return None
    e = doc.edges
    for k in range(e.indptr[nid], e.indptr[nid + 1]):
        if e.etype[k] == tc.EDGE_TYPE_BY_NAME["PROVES"]:
            dst = e.dst[k]
            dn = doc.nodes[dst]
            return {
                "id": dst,
                "kind": tc.NODE_KIND_NAMES[dn.kind],
                "label": doc.symbols[dn.label_sym_id] if dn.label_sym_id != tc.NONE_U32 else None,
            }
    return None


def _node_summary(doc: tc.TKFDocument, nid: int) -> dict:
    nd = doc.nodes[nid]
    f0 = nid * tc.FEAT_DIMS
    out: dict = {
        "id": nid,
        "kind": tc.NODE_KIND_NAMES[nd.kind],
        "label": doc.symbols[nd.label_sym_id] if nd.label_sym_id != tc.NONE_U32 else None,
        "title": doc.symbols[nd.title_sym_id] if nd.title_sym_id != tc.NONE_U32 else None,
        "parent": nd.parent_id if nd.parent_id != tc.NONE_U32 else None,
        "depth": nd.depth,
        "proved": bool(nd.flags & tc.NODE_FLAG_PROVED),
        "math_exprs": nd.math_len,
        "tokens": nd.tok_len,
        "in_deg_ref": int(doc.features[f0 + 2]),
        "out_deg_ref": int(doc.features[f0 + 3]),
        "cone_size": int(doc.features[f0 + 4]),
        "pagerank_x1000": round(doc.features[f0 + 10], 4),
    }
    pt = _proves_target(doc, nid)
    if pt is not None:
        out["proves"] = pt
    return out


def _find_node(doc: tc.TKFDocument, key: str) -> int:
    if key.isdigit():
        nid = int(key)
        if 0 <= nid < len(doc.nodes):
            return nid
    for nd in doc.nodes:
        if nd.label_sym_id != tc.NONE_U32 and doc.symbols[nd.label_sym_id] == key:
            return nd.node_id
    raise SystemExit(f"Node not found: {key}")


def _ast_to_sexpr_iterative(doc: tc.TKFDocument, expr_id: int) -> str:
    """Iterative (zero-recursion) S-expression rendering of a compiled MAST opcode tensor."""
    m = doc.math_exprs[expr_id]
    n = m.ast_len
    if n == 0:
        return "()"
    children: List[List[int]] = [[] for _ in range(n)]
    for i in range(1, n):
        pr = doc.mast_nodes[m.ast_offset + i].parent_rel
        if pr != tc.NONE_U32 and pr < n:
            children[pr].append(i)

    rendered = [""] * n
    for i in range(n - 1, -1, -1):
        an = doc.mast_nodes[m.ast_offset + i]
        op = tc.MAST_OP_NAMES[an.opcode]
        sym = doc.symbols[an.sym_id] if an.sym_id != tc.NONE_U32 else ""
        head = f"{op}:{sym}" if sym else op
        if not children[i]:
            rendered[i] = head
        else:
            rendered[i] = "(" + head + " " + " ".join(rendered[c] for c in children[i]) + ")"
    return rendered[0]


def _render_token_stream(doc: tc.TKFDocument, nid: int, max_tokens: int) -> Tuple[List[str], bool]:
    nd = doc.nodes[nid]
    out: List[str] = []
    limit = nd.tok_len if max_tokens <= 0 else min(nd.tok_len, max_tokens)
    for idx in range(limit):
        t = doc.tokens[nd.tok_offset + idx]
        if t & tc.TOKEN_MATH_BIT:
            eid = t & ~tc.TOKEN_MATH_BIT
            out.append(f"<MATH#{eid}:{_ast_to_sexpr_iterative(doc, eid)}>")
        else:
            out.append(doc.symbols[t])
    return out, limit < nd.tok_len


def _render_compact_text(doc: tc.TKFDocument, nid: int, max_tokens: int) -> Tuple[str, bool]:
    """Compact detokenized view with `<MATH#id>` placeholders (cuts JSON array overhead ~4x).

    A node of an exact artifact gives its exact text. The caller prints JSON, which escapes line ends and tabs.
    """
    nd = doc.nodes[nid]
    if nd.art_id in tc.exact_artifact_ids(doc):
        shown = nd.tok_len if max_tokens <= 0 else min(nd.tok_len, max_tokens)
        ids = doc.tokens[nd.tok_offset : nd.tok_offset + shown]
        return "".join(tc.unescape_exact_text(doc.symbols[t]) for t in ids), shown < nd.tok_len
    parts: List[str] = []
    limit = nd.tok_len if max_tokens <= 0 else min(nd.tok_len, max_tokens)
    for idx in range(limit):
        t = doc.tokens[nd.tok_offset + idx]
        if t & tc.TOKEN_MATH_BIT:
            eid = t & ~tc.TOKEN_MATH_BIT
            parts.append(f"<MATH#{eid}>")
        else:
            parts.append(doc.symbols[t])
    return " ".join(parts), limit < nd.tok_len


def cmd_compile(args: argparse.Namespace) -> None:
    ref_dir = pathlib.Path(args.ref_dir)
    out_path = pathlib.Path(args.out)
    prof = tc.PROFILE_BY_NAME[args.profile.lower()]
    kwargs = {
        "main_name": args.main,
        "readme_name": args.readme,
        "lean_name": None if args.no_lean else args.lean,
        "pdf_name": None if args.no_pdf else args.pdf,
        "embed_boot": bool(args.embed_boot),
        "lean_root": args.lean_root,
        "lean_sources": args.lean_source,
    }
    if args.readme_title is not None:
        kwargs["readme_title"] = args.readme_title
    doc, raw = compiler.compile_openai_paper(ref_dir, profile=prof, rank=args.rank, **kwargs)
    out_path.write_bytes(raw)
    re_raw = tc.encode_tkf(doc)
    if re_raw != raw:
        raise tc.TKFSecurityError("Non-deterministic round-trip encoding!")
    print(json.dumps({
        "status": "OK",
        "version": f"1.{tc.MINOR_VERSION} (v1-rc1)",
        "profile": tc.PROFILE_NAMES[doc.profile],
        "embed_boot": doc.embed_boot,
        "boot_bytes": len(tc.CANONICAL_BOOT_V1) if doc.embed_boot else 0,
        "output": str(out_path),
        "bytes": len(raw),
        "file_sha256": hashlib.sha256(raw).hexdigest(),
        "root_merkle_sha256": doc.root_merkle_sha256.hex(),
        "deterministic_roundtrip": True,
        "nodes": len(doc.nodes),
        "symbols": len(doc.symbols),
        "tokens": len(doc.tokens),
        "math_exprs": len(doc.math_exprs),
        "mast_nodes": len(doc.mast_nodes),
        "edges_nnz": len(doc.edges.dst),
        "hyperedges": len(doc.hyperedges.he_kind),
        "smtx_nnz": len(doc.sym_matrix.sym_id),
        "relations": len(doc.relations.head_node),
        "fact_concepts": doc.factor.num_concepts,
        "fact_rank": doc.factor.rank,
        "fact_residuals": len(doc.factor.res_node),
        "fact_energy_pct": round(doc.factor.energy_retained_pct, 2),
        "fact_frob_rel_err": round(doc.factor.frob_rel_err, 5),
    }, indent=2))


def _exact_artifact_names(doc: tc.TKFDocument) -> List[str]:
    return [doc.symbols[doc.artifacts[a].name_sym_id] for a in tc.exact_artifact_ids(doc)]


def cmd_export_exact(args: argparse.Namespace) -> None:
    """Write the exact artifacts of a container as files into a directory that this command makes.

    A new directory holds no file to overwrite and no link that could lead a write to another place.
    """
    doc = _load(pathlib.Path(args.file))
    out_dir = pathlib.Path(args.out)
    names = _exact_artifact_names(doc)
    if not names:
        raise SystemExit("The container carries no exact artifact (compile Lean files with --lean-source and --profile verbatim)")
    seen: Dict[str, str] = {}
    for name in names:  # Windows ignores case and drops dots at the end of a file name
        other = seen.setdefault(name.casefold().rstrip("."), name)
        if other != name:
            raise tc.TKFSecurityError(f"Artifacts {other!r} and {name!r} can be the same file on some systems")
    contents = [tc.exact_artifact_bytes(doc, art_id) for art_id in tc.exact_artifact_ids(doc)]
    try:
        out_dir.mkdir(parents=True)
    except FileExistsError:
        raise SystemExit(f"Output directory exists: {out_dir} (export-exact makes a new one)") from None
    rows = []
    for name, data in zip(names, contents):
        path = out_dir / name
        with open(path, "xb") as fh:
            fh.write(data)
        if tc.read_bounded_regular_file(path, tc.MAX_FILE_BYTES) != data:  # for example a Windows device name
            raise tc.TKFSecurityError(f"File does not hold the bytes that were written: {name!r}")
        rows.append({"file": name, "bytes": len(data), "sha256": hashlib.sha256(data).hexdigest()})
    print(json.dumps({"status": "OK", "out": str(out_dir), "exact_artifacts": rows}, indent=2))


def cmd_verify(args: argparse.Namespace) -> None:
    p = pathlib.Path(args.file)
    raw = tc.read_bounded_regular_file(p, tc.MAX_FILE_BYTES)
    doc = tc.decode_tkf(raw)
    re_raw = tc.encode_tkf(doc)
    assert doc.verified_kb is not None
    print(json.dumps({
        "status": "VERIFIED",
        "version": f"1.{tc.MINOR_VERSION} (v1-rc1)",
        "profile": tc.PROFILE_NAMES[doc.profile],
        "embed_boot": doc.embed_boot,
        "boot_bytes": len(tc.CANONICAL_BOOT_V1) if doc.embed_boot else 0,
        "boot_sha256": doc.section_digests["BOOT"],
        "file": str(p),
        "bytes": len(raw),
        "file_sha256": hashlib.sha256(raw).hexdigest(),
        "root_merkle_sha256": doc.root_merkle_sha256.hex(),
        "canonical_roundtrip_bit_exact": (re_raw == raw),
        "exact_artifacts": _exact_artifact_names(doc),
        "nodes": len(doc.nodes),
        "edges": len(doc.edges.dst),
        "erol_edges": len(doc.edge_roles),
        "kobj_count": len(doc.knowledge_records),
        "opdf_count": len(doc.verified_kb.op_defs),
        "cert_count": sum(len(r.steps) for r in doc.knowledge_records),
        "kb_sha256": doc.verified_kb.kb_sha256,
        "total_mdl_cost": doc.verified_kb.total_mdl_cost,
        "section_digests": doc.section_digests,
    }, indent=2))


def cmd_stats(args: argparse.Namespace) -> None:
    doc = _load(pathlib.Path(args.file))
    kind_counts = collections.Counter(tc.NODE_KIND_NAMES[nd.kind] for nd in doc.nodes)
    edge_counts = collections.Counter(tc.EDGE_TYPE_NAMES[et] for et in doc.edges.etype)
    he_counts = collections.Counter(tc.HE_KIND_NAMES[hk] for hk in doc.hyperedges.he_kind)
    op_counts = collections.Counter(tc.MAST_OP_NAMES[an.opcode] for an in doc.mast_nodes)
    rel_counts = collections.Counter(tc.REL_TYPE_NAMES[rt] for rt in doc.relations.rel_type)
    erol_counts = collections.Counter(tc.EDGE_ROLE_NAMES[r] for r in doc.edge_roles)
    cov = [
        {
            "artifact": doc.symbols[doc.artifacts[c.art_id].name_sym_id],
            "role": tc.ART_ROLE_NAMES[doc.artifacts[c.art_id].role],
            "sha256": doc.artifacts[c.art_id].sha256.hex(),
            "total_bytes": c.total_bytes,
            "covered_bytes": c.covered_bytes,
            "nonws_coverage_pct": round(100.0 * c.covered_nonws_bytes / max(c.nonws_bytes, 1), 4),
            "unresolved_refs": c.unresolved_refs,
        }
        for c in doc.coverage
    ]
    ft = doc.factor
    print(json.dumps({
        "version": f"1.{tc.MINOR_VERSION} (v1-rc1)",
        "profile": tc.PROFILE_NAMES[doc.profile],
        "embed_boot": doc.embed_boot,
        "nodes_total": len(doc.nodes),
        "node_kinds": dict(sorted(kind_counts.items())),
        "symbols_unique": len(doc.symbols),
        "tokens_total": len(doc.tokens),
        "math_exprs": len(doc.math_exprs),
        "mast_nodes": len(doc.mast_nodes),
        "mast_max_depth": max((m.max_depth for m in doc.math_exprs), default=0),
        "mast_opcodes": dict(sorted(op_counts.items())),
        "edges_nnz": len(doc.edges.dst),
        "edge_types": dict(sorted(edge_counts.items())),
        "hyperedges": dict(sorted(he_counts.items())),
        "smtx_nnz": len(doc.sym_matrix.sym_id),
        "relations_total": len(doc.relations.head_node),
        "relation_types": dict(sorted(rel_counts.items())),
        "factor": {
            "num_nodes": ft.num_nodes,
            "num_concepts": ft.num_concepts,
            "rank": ft.rank,
            "residuals": len(ft.res_node),
            "energy_retained_pct": round(ft.energy_retained_pct, 2),
            "frob_rel_err": round(ft.frob_rel_err, 5),
        },
        "feat_shape": [len(doc.nodes), tc.FEAT_DIMS],
        "erol_roles": dict(sorted(erol_counts.items())),
        "kobj_count": len(doc.knowledge_records),
        "opdf_count": len(doc.verified_kb.op_defs) if doc.verified_kb is not None else 0,
        "cert_count": sum(len(r.steps) for r in doc.knowledge_records),
        "coverage": cov,
    }, indent=2))


def cmd_list(args: argparse.Namespace) -> None:
    doc = _load(pathlib.Path(args.file))
    want = args.kind.upper() if args.kind else None
    rows = []
    for nd in doc.nodes:
        if want and tc.NODE_KIND_NAMES[nd.kind] != want:
            continue
        rows.append(_node_summary(doc, nd.node_id))
    shown = rows[: args.limit]
    print(json.dumps({
        "total": len(rows),
        "shown": len(shown),
        "truncated": len(shown) < len(rows),
        "nodes": shown,
    }, indent=2))


def _inspect_single_node(doc: tc.TKFDocument, nid: int, args: argparse.Namespace) -> dict:
    e = doc.edges
    out_edges = []
    for k in range(e.indptr[nid], e.indptr[nid + 1]):
        dst = e.dst[k]
        out_edges.append({
            "type": tc.EDGE_TYPE_NAMES[e.etype[k]],
            "weight": e.weight[k],
            "dst_id": dst,
            "dst_kind": tc.NODE_KIND_NAMES[doc.nodes[dst].kind],
            "dst_label": doc.symbols[doc.nodes[dst].label_sym_id] if doc.nodes[dst].label_sym_id != tc.NONE_U32 else None,
        })
    in_edges = []
    for src in range(e.num_nodes):
        for k in range(e.indptr[src], e.indptr[src + 1]):
            if e.dst[k] == nid:
                in_edges.append({
                    "type": tc.EDGE_TYPE_NAMES[e.etype[k]],
                    "weight": e.weight[k],
                    "src_id": src,
                    "src_kind": tc.NODE_KIND_NAMES[doc.nodes[src].kind],
                    "src_label": doc.symbols[doc.nodes[src].label_sym_id] if doc.nodes[src].label_sym_id != tc.NONE_U32 else None,
                })
    sm = doc.sym_matrix
    top_syms = sorted(
        ((sm.freq[k], doc.symbols[sm.sym_id[k]]) for k in range(sm.indptr[nid], sm.indptr[nid + 1])),
        reverse=True,
    )[:20]
    rel = doc.relations
    node_rels = []
    for i in range(len(rel.head_node)):
        if rel.head_node[i] == nid:
            t_is_n = rel.tail_is_node[i]
            tid = rel.tail_id[i]
            tail_repr = (
                doc.symbols[doc.nodes[tid].label_sym_id]
                if (t_is_n and doc.nodes[tid].label_sym_id != tc.NONE_U32)
                else (f"node:{tid}" if t_is_n else doc.symbols[tid])
            )
            node_rels.append({
                "rel": tc.REL_TYPE_NAMES[rel.rel_type[i]],
                "tail_kind": "node" if t_is_n else "sym",
                "tail": tail_repr,
                "weight": rel.weight[i],
            })
    res: dict = {
        "node": _node_summary(doc, nid),
        "out_edges": out_edges,
        "in_edges": in_edges,
        "top_math_symbols": [{"symbol": s, "freq": f} for f, s in top_syms],
        "semantic_relations": node_rels[:30],
    }
    if args.tokens:
        toks, trunc = _render_token_stream(doc, nid, args.max_tokens)
        res["token_stream"] = toks
        res["tokens_shown"] = len(toks)
        res["tokens_total"] = doc.nodes[nid].tok_len
        res["truncated"] = trunc
    if args.text:
        txt, trunc = _render_compact_text(doc, nid, args.max_tokens)
        res["compact_text"] = txt
        res["tokens_total"] = doc.nodes[nid].tok_len
        res["truncated"] = trunc
    return res


def cmd_node(args: argparse.Namespace) -> None:
    doc = _load(pathlib.Path(args.file))
    results = [_inspect_single_node(doc, _find_node(doc, t), args) for t in args.targets]
    print(json.dumps(results[0] if len(results) == 1 else {"nodes": results}, indent=2))


def cmd_rdeps(args: argparse.Namespace) -> None:
    doc = _load(pathlib.Path(args.file))
    target = _find_node(doc, args.target)
    e = doc.edges
    users = []
    for src in range(e.num_nodes):
        for k in range(e.indptr[src], e.indptr[src + 1]):
            if e.dst[k] == target and e.etype[k] in (
                tc.EDGE_TYPE_BY_NAME["REF_DEP"],
                tc.EDGE_TYPE_BY_NAME["PROVES"],
                tc.EDGE_TYPE_BY_NAME["CITES"],
            ):
                users.append({
                    "edge": tc.EDGE_TYPE_NAMES[e.etype[k]],
                    "weight": e.weight[k],
                    **_node_summary(doc, src),
                })
    shown = users[: args.limit]
    print(json.dumps({
        "target": _node_summary(doc, target),
        "total": len(users),
        "shown": len(shown),
        "truncated": len(shown) < len(users),
        "rdeps": shown,
    }, indent=2))


def cmd_hyperedges(args: argparse.Namespace) -> None:
    doc = _load(pathlib.Path(args.file))
    h = doc.hyperedges
    want_head = _find_node(doc, args.head) if args.head else None
    want_kind = args.kind.upper() if args.kind else None
    out = []
    for i in range(len(h.he_kind)):
        hk_name = tc.HE_KIND_NAMES[h.he_kind[i]]
        if want_kind and hk_name != want_kind:
            continue
        if want_head is not None and h.he_head_node[i] != want_head:
            continue
        members = []
        for k in range(h.he_indptr[i], h.he_indptr[i + 1]):
            mid = h.he_members[k]
            members.append({
                "role": tc.HE_ROLE_NAMES[h.he_roles[k]],
                "id": mid,
                "kind": tc.NODE_KIND_NAMES[doc.nodes[mid].kind],
                "label": doc.symbols[doc.nodes[mid].label_sym_id] if doc.nodes[mid].label_sym_id != tc.NONE_U32 else None,
            })
        out.append({
            "he_id": i,
            "kind": hk_name,
            "head": _node_summary(doc, h.he_head_node[i]),
            "member_count": len(members),
            "members": members,
        })
    if args.sort_by == "member_count":
        out.sort(key=lambda x: (-x["member_count"], x["he_id"]))
    shown = out[: args.limit]
    print(json.dumps({
        "total": len(out),
        "shown": len(shown),
        "truncated": len(shown) < len(out),
        "hyperedges": shown,
    }, indent=2))


def cmd_top_central(args: argparse.Namespace) -> None:
    doc = _load(pathlib.Path(args.file))
    scored = []
    for nd in doc.nodes:
        if args.kind and tc.NODE_KIND_NAMES[nd.kind] != args.kind.upper():
            continue
        f0 = nd.node_id * tc.FEAT_DIMS
        scored.append((doc.features[f0 + 10], doc.features[f0 + 2], nd.node_id))
    scored.sort(reverse=True)
    out = [_node_summary(doc, nid) for _, _, nid in scored[: args.top]]
    print(json.dumps(out, indent=2))


def cmd_cone(args: argparse.Namespace) -> None:
    doc = _load(pathlib.Path(args.file))
    start = _find_node(doc, args.target)
    claim_to_proof: Dict[int, int] = {}
    for src in range(len(doc.nodes)):
        for k in range(doc.edges.indptr[src], doc.edges.indptr[src + 1]):
            if doc.edges.etype[k] == tc.EDGE_TYPE_BY_NAME["PROVES"]:
                claim_to_proof[doc.edges.dst[k]] = src

    seen: Set[int] = {start}
    order: List[Tuple[int, int]] = [(start, 0)]
    q = collections.deque([(start, 0)])
    while q:
        cur, dist = q.popleft()
        if dist >= args.max_depth:
            continue
        if cur in claim_to_proof and claim_to_proof[cur] not in seen:
            pn = claim_to_proof[cur]
            seen.add(pn)
            order.append((pn, dist))
            q.append((pn, dist))
        for k in range(doc.edges.indptr[cur], doc.edges.indptr[cur + 1]):
            if doc.edges.etype[k] in (tc.EDGE_TYPE_BY_NAME["REF_DEP"], tc.EDGE_TYPE_BY_NAME["CITES"]):
                dst = doc.edges.dst[k]
                if dst not in seen:
                    seen.add(dst)
                    order.append((dst, dist + 1))
                    q.append((dst, dist + 1))

    by_kind = collections.Counter(tc.NODE_KIND_NAMES[doc.nodes[n].kind] for n, _ in order)
    shown = [{"hop": h, **_node_summary(doc, n)} for n, h in order[: args.limit]]
    print(json.dumps({
        "root": _node_summary(doc, start),
        "cone_total_nodes": len(order),
        "shown": len(shown),
        "truncated": len(shown) < len(order),
        "cone_by_kind": dict(sorted(by_kind.items())),
        "nodes": shown,
    }, indent=2))


def cmd_symbol_slice(args: argparse.Namespace) -> None:
    doc = _load(pathlib.Path(args.file))
    lo, hi = 0, len(doc.symbols) - 1
    found = -1
    target_b = args.symbol.encode("utf-8")
    while lo <= hi:
        mid = (lo + hi) // 2
        mb = doc.symbols[mid].encode("utf-8")
        if mb == target_b:
            found = mid
            break
        if mb < target_b:
            lo = mid + 1
        else:
            hi = mid - 1
    if found == -1:
        raise SystemExit(f"Symbol not in SYMT: {args.symbol!r}")
    hits = []
    sm = doc.sym_matrix
    for nid in range(sm.num_nodes):
        for k in range(sm.indptr[nid], sm.indptr[nid + 1]):
            if sm.sym_id[k] == found:
                hits.append((sm.freq[k], nid))
    hits.sort(reverse=True)
    shown = [{"freq": f, **_node_summary(doc, nid)} for f, nid in hits[: args.top]]
    print(json.dumps({
        "symbol": args.symbol,
        "sym_id": found,
        "nodes_matching": len(hits),
        "shown": len(shown),
        "truncated": len(shown) < len(hits),
        "total_occurrences": sum(f for f, _ in hits),
        "top_nodes": shown,
    }, indent=2))


def cmd_ast(args: argparse.Namespace) -> None:
    doc = _load(pathlib.Path(args.file))
    nid = _find_node(doc, args.target)
    nd = doc.nodes[nid]
    exprs = []
    for eid in range(nd.math_offset, nd.math_offset + nd.math_len):
        m = doc.math_exprs[eid]
        exprs.append({
            "expr_id": eid,
            "mode": tc.MATH_MODE_NAMES[m.mode],
            "label": doc.symbols[m.label_sym_id] if m.label_sym_id != tc.NONE_U32 else None,
            "ast_len": m.ast_len,
            "max_depth": m.max_depth,
            "complexity": m.complexity,
            "sexpr": _ast_to_sexpr_iterative(doc, eid),
        })
    shown = exprs if args.limit <= 0 else exprs[: args.limit]
    print(json.dumps({
        "node": _node_summary(doc, nid),
        "total": len(exprs),
        "shown": len(shown),
        "truncated": len(shown) < len(exprs),
        "math_asts": shown,
    }, indent=2))


def cmd_semantic_query(args: argparse.Namespace) -> None:
    doc = _load(pathlib.Path(args.file))
    res = tf.semantic_query(doc, args.query, top=args.top)
    enriched_nodes = [
        {"score": sc, **_node_summary(doc, nid)} for sc, nid in res.get("top_nodes", [])
    ]
    out = {
        "profile": tc.PROFILE_NAMES[doc.profile],
        "query": res["query"],
        "mode": res["mode"],
        "matched_concepts": res.get("matched_concepts", []),
        "top_nodes": enriched_nodes,
        "related_concepts": [
            {"score": sc, "concept": cname, "sym_id": sid}
            for sc, cname, sid in res.get("related_concepts", [])
        ],
    }
    print(json.dumps(out, indent=2))


def cmd_analogy(args: argparse.Namespace) -> None:
    doc = _load(pathlib.Path(args.file))
    try:
        res = tf.latent_analogy(doc, args.pos1, args.neg1, args.pos2, top=args.top)
    except ValueError as exc:
        raise SystemExit(str(exc)) from exc
    print(json.dumps(res, indent=2))


def cmd_recon_error(args: argparse.Namespace) -> None:
    p = pathlib.Path(args.file)
    raw = tc.read_bounded_regular_file(p, tc.MAX_FILE_BYTES)
    doc = tc.decode_tkf(raw)
    _, _, toc = tc.parse_and_verify_header_toc(memoryview(raw))
    ft = doc.factor
    src_bytes = sum(a.byte_len for a in doc.artifacts if a.role != 2)
    fact_section_bytes = toc[b"FACT"][1]
    print(json.dumps({
        "file": str(p),
        "profile": tc.PROFILE_NAMES[doc.profile],
        "total_ntkf_bytes": len(raw),
        "source_text_bytes": src_bytes,
        "size_ratio_vs_source": round(len(raw) / max(src_bytes, 1), 4),
        "tokens_stored": len(doc.tokens),
        "symbols_stored": len(doc.symbols),
        "relations_stored": len(doc.relations.head_node),
        "factor": {
            "quantization": "INT8_SYMMETRIC_PER_COMPONENT_NPT_CQA_T5 + I16_SPARSE_RESIDUAL (64B_ALIGNED)",
            "shape": [ft.num_nodes, ft.num_concepts],
            "rank": ft.rank,
            "sparse_residuals": len(ft.res_node),
            "fact_section_bytes": fact_section_bytes,
            "energy_retained_pct": round(ft.energy_retained_pct, 2),
            "frob_rel_err": round(ft.frob_rel_err, 5),
            "top_singular_values": [round(x, 4) for x in ft.sigma[:8]],
        },
    }, indent=2))


def cmd_mmap_cone(args: argparse.Namespace) -> None:
    from .mmap_engine import MmapTKF

    with MmapTKF(pathlib.Path(args.file)) as mf:
        res = mf.cone_zero_copy(args.target, max_depth=args.max_depth)
    print(json.dumps(res, indent=2))


def cmd_algebra_edges(args: argparse.Namespace) -> None:
    from . import algebra_bridge as ab

    doc = _load(pathlib.Path(args.file))
    edges = ab.classify_l2_edges(doc, target_label=args.target)
    print(json.dumps({"target": args.target, "count": len(edges), "edges": edges[: args.limit]}, indent=2))


def cmd_algebra_candidates(args: argparse.Namespace) -> None:
    from . import algebra_bridge as ab

    cands = ab.discover_composable_candidates(pathlib.Path(args.file), top_k=args.top)
    print(json.dumps({"file": args.file, "candidates": cands}, indent=2))


def cmd_algebra_demo(args: argparse.Namespace) -> None:
    from . import algebra_bridge as ab

    res = ab.run_real_corpora_algebra_demo(pathlib.Path(args.openai), pathlib.Path(args.npt_cqa))
    print(json.dumps(res, indent=2))


def cmd_tensor_geometry(args: argparse.Namespace) -> None:
    from . import tensor_geometry as tg

    res = tg.run_tensor_geometry_discoveries(pathlib.Path(args.openai), pathlib.Path(args.npt_cqa))
    print(json.dumps(res, indent=2))


def cmd_tensor_deformations(args: argparse.Namespace) -> None:
    from . import tensor_deformations as td

    res = td.run_deformation_discoveries(pathlib.Path(args.openai), pathlib.Path(args.npt_cqa))
    print(json.dumps(res, indent=2))


def cmd_tensor_triangle(args: argparse.Namespace) -> None:
    from . import tensor_triangle as tt

    res = tt.run_triangle_discoveries(pathlib.Path(args.openai), pathlib.Path(args.npt_cqa))
    print(json.dumps(res, indent=2))


def cmd_tensor_higher(args: argparse.Namespace) -> None:
    from . import tensor_higher as th

    res = th.run_higher_order_discoveries(pathlib.Path(args.openai), pathlib.Path(args.npt_cqa))
    print(json.dumps(res, indent=2))


def cmd_tensor_bridge(args: argparse.Namespace) -> None:
    from . import tensor_knowledge_bridge as tkb

    res = tkb.run_knowledge_bridge_discoveries(pathlib.Path(args.openai), pathlib.Path(args.npt_cqa))
    print(json.dumps(res, indent=2))


def cmd_tensor_universal(args: argparse.Namespace) -> None:
    from . import tensor_universal as tu

    res = tu.run_universal_metric_discoveries(
        pathlib.Path(args.openai),
        pathlib.Path(args.npt_cqa),
        pathlib.Path(args.discoveries) if args.discoveries else None,
    )
    print(json.dumps(res, indent=2))


def cmd_tensor_tradeoffs(args: argparse.Namespace) -> None:
    from . import tensor_tradeoffs as tt

    res = tt.run_complexity_tradeoff_discoveries(
        pathlib.Path(args.openai),
        pathlib.Path(args.npt_cqa),
        pathlib.Path(args.discoveries) if args.discoveries else None,
    )
    print(json.dumps(res, indent=2))


def cmd_l4_discover(args: argparse.Namespace) -> None:
    from . import tensor_knowledge_bridge as tkb

    disc_p = pathlib.Path(args.discoveries) if args.discoveries else None
    store, l4_log = tkb.build_unified_tensor_store(disc_p)
    snap = store.export_snapshot()
    print(json.dumps({
        "store_sha256": snap["store_sha256"],
        "verified_facts": len(store.list_facts()),
        "l4_discovery": l4_log,
    }, indent=2))


def cmd_epistemic_experiment(args: argparse.Namespace) -> None:
    from . import crucial_experiment as ce

    out_path = pathlib.Path(args.out) if args.out else None
    res = ce.run_full_epistemic_suite(
        pathlib.Path(args.base),
        out_path=out_path,
    )
    print(json.dumps(res, indent=2))


def cmd_quantities(args: argparse.Namespace) -> None:
    doc = _load(pathlib.Path(args.file))
    conds: Dict[str, str] = {}
    for item in args.cond:
        if "=" not in item:
            raise ValueError(f"--cond must be in k=v form, got {item!r}")
        k, v = item.split("=", 1)
        k = k.strip()
        if not k:
            raise ValueError(f"--cond key must be non-empty, got {item!r}")
        if k in conds:
            raise ValueError(f"duplicate --cond key: {k!r}")
        conds[k] = v.strip()
    res = qmod.query_quantities(
        doc,
        subject=args.subject,
        metric=args.metric,
        unit=args.unit,
        status=args.status,
        node_label=args.node,
        min_value=args.min_value,
        max_value=args.max_value,
        conditions=conds or None,
        sort_by=args.sort,
        descending=not args.asc,
        limit=args.limit,
    )
    print(json.dumps(res, indent=2))


def main(argv: Optional[List[str]] = None) -> None:
    ap = argparse.ArgumentParser(description="NAGI-TKF v1-rc1 AI-native tensor-knowledge CLI")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("compile")
    p.add_argument("--ref-dir", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--profile", choices=("semantic", "verbatim"), default="semantic")
    p.add_argument("--rank", type=int, default=24)
    p.add_argument("--main", default="main.tex")
    p.add_argument("--readme", default="README.md")
    p.add_argument("--readme-title", default=None)
    p.add_argument("--lean", default="lean-385.md")
    p.add_argument("--no-lean", action="store_true")
    p.add_argument("--lean-source", action="append", default=[], metavar="PATH",
                   help="Lean file relative to --lean-root (repeatable); VERBATIM keeps its exact bytes")
    p.add_argument("--lean-root", default=".", help="Lean source root, relative to --ref-dir (default: --ref-dir)")
    p.add_argument("--pdf", default="paper.pdf")
    p.add_argument("--no-pdf", action="store_true")
    p.add_argument("--embed-boot", action="store_true", help="Embed pinned Page-0 CANONICAL_BOOT_V1 descriptor")
    p.set_defaults(func=cmd_compile)

    p = sub.add_parser("export-exact", help="Write the byte-exact artifacts of a VERBATIM container into a new directory")
    p.add_argument("file")
    p.add_argument("--out", required=True, metavar="DIR")
    p.set_defaults(func=cmd_export_exact)

    p = sub.add_parser("verify")
    p.add_argument("file")
    p.set_defaults(func=cmd_verify)

    p = sub.add_parser("stats")
    p.add_argument("file")
    p.set_defaults(func=cmd_stats)

    p = sub.add_parser("list")
    p.add_argument("file")
    p.add_argument("--kind", default=None)
    p.add_argument("--limit", type=int, default=100)
    p.set_defaults(func=cmd_list)

    p = sub.add_parser("node")
    p.add_argument("file")
    p.add_argument("targets", nargs="+")
    p.add_argument("--tokens", action="store_true")
    p.add_argument("--text", action="store_true")
    p.add_argument("--max-tokens", type=int, default=200)
    p.set_defaults(func=cmd_node)

    p = sub.add_parser("rdeps")
    p.add_argument("file")
    p.add_argument("target")
    p.add_argument("--limit", type=int, default=50)
    p.set_defaults(func=cmd_rdeps)

    p = sub.add_parser("hyperedges")
    p.add_argument("file")
    p.add_argument("--head", default=None)
    p.add_argument("--kind", default=None)
    p.add_argument("--sort-by", choices=("id", "member_count"), default="id")
    p.add_argument("--limit", type=int, default=30)
    p.set_defaults(func=cmd_hyperedges)

    p = sub.add_parser("top-central")
    p.add_argument("file")
    p.add_argument("--kind", default=None)
    p.add_argument("--top", type=int, default=15)
    p.set_defaults(func=cmd_top_central)

    p = sub.add_parser("cone")
    p.add_argument("file")
    p.add_argument("target")
    p.add_argument("--max-depth", type=int, default=6)
    p.add_argument("--limit", type=int, default=40)
    p.set_defaults(func=cmd_cone)

    p = sub.add_parser("symbol-slice")
    p.add_argument("file")
    p.add_argument("symbol")
    p.add_argument("--top", type=int, default=15)
    p.set_defaults(func=cmd_symbol_slice)

    p = sub.add_parser("ast")
    p.add_argument("file")
    p.add_argument("target")
    p.add_argument("--limit", type=int, default=10)
    p.set_defaults(func=cmd_ast)

    p = sub.add_parser("semantic-query")
    p.add_argument("file")
    p.add_argument("query")
    p.add_argument("--top", type=int, default=10)
    p.set_defaults(func=cmd_semantic_query)

    p = sub.add_parser("analogy")
    p.add_argument("file")
    p.add_argument("pos1")
    p.add_argument("neg1")
    p.add_argument("pos2")
    p.add_argument("--top", type=int, default=8)
    p.set_defaults(func=cmd_analogy)

    p = sub.add_parser("recon-error")
    p.add_argument("file")
    p.set_defaults(func=cmd_recon_error)

    p = sub.add_parser("mmap-cone")
    p.add_argument("file")
    p.add_argument("target")
    p.add_argument("--max-depth", type=int, default=6)
    p.set_defaults(func=cmd_mmap_cone)

    p = sub.add_parser("algebra-edges")
    p.add_argument("file")
    p.add_argument("--target", default=None)
    p.add_argument("--limit", type=int, default=50)
    p.set_defaults(func=cmd_algebra_edges)

    p = sub.add_parser("algebra-candidates")
    p.add_argument("file")
    p.add_argument("--top", type=int, default=5)
    p.set_defaults(func=cmd_algebra_candidates)

    p = sub.add_parser("algebra-demo")
    p.add_argument("--openai", default="examples/openai-sac-atg.ntkf")
    p.add_argument("--npt-cqa", default="examples/nagi-npt-cqa.ntkf")
    p.set_defaults(func=cmd_algebra_demo)

    p = sub.add_parser("tensor-geometry")
    p.add_argument("--openai", default="examples/openai-sac-atg.ntkf")
    p.add_argument("--npt-cqa", default="examples/nagi-npt-cqa.ntkf")
    p.set_defaults(func=cmd_tensor_geometry)

    p = sub.add_parser("tensor-deformations")
    p.add_argument("--openai", default="examples/openai-sac-atg.ntkf")
    p.add_argument("--npt-cqa", default="examples/nagi-npt-cqa.ntkf")
    p.set_defaults(func=cmd_tensor_deformations)

    p = sub.add_parser("tensor-triangle")
    p.add_argument("--openai", default="examples/openai-sac-atg.ntkf")
    p.add_argument("--npt-cqa", default="examples/nagi-npt-cqa.ntkf")
    p.set_defaults(func=cmd_tensor_triangle)

    p = sub.add_parser("tensor-higher")
    p.add_argument("--openai", default="examples/openai-sac-atg.ntkf")
    p.add_argument("--npt-cqa", default="examples/nagi-npt-cqa.ntkf")
    p.set_defaults(func=cmd_tensor_higher)

    p = sub.add_parser("tensor-bridge")
    p.add_argument("--openai", default="examples/openai-sac-atg.ntkf")
    p.add_argument("--npt-cqa", default="examples/nagi-npt-cqa.ntkf")
    p.set_defaults(func=cmd_tensor_bridge)

    p = sub.add_parser("tensor-universal")
    p.add_argument("--openai", default="examples/openai-sac-atg.ntkf")
    p.add_argument("--npt-cqa", default="examples/nagi-npt-cqa.ntkf")
    p.add_argument("--discoveries", default="examples/nagi-tkf-discoveries.ntkf")
    p.set_defaults(func=cmd_tensor_universal)

    p = sub.add_parser("tensor-tradeoffs")
    p.add_argument("--openai", default="examples/openai-sac-atg.ntkf")
    p.add_argument("--npt-cqa", default="examples/nagi-npt-cqa.ntkf")
    p.add_argument("--discoveries", default="examples/nagi-tkf-discoveries.ntkf")
    p.set_defaults(func=cmd_tensor_tradeoffs)

    p = sub.add_parser("l4-discover")
    p.add_argument("--discoveries", default="examples/nagi-tkf-discoveries.ntkf")
    p.set_defaults(func=cmd_l4_discover)

    p = sub.add_parser("epistemic-experiment")
    p.add_argument("--base", default="examples/nagi-tkf-discoveries.ntkf")
    p.add_argument("--out", default=None)
    p.set_defaults(func=cmd_epistemic_experiment)

    p = sub.add_parser("quantities")
    p.add_argument("file")
    p.add_argument("--metric", default=None)
    p.add_argument("--subject", default=None)
    p.add_argument("--unit", default=None)
    p.add_argument("--status", default=None)
    p.add_argument("--node", default=None)
    p.add_argument("--min", dest="min_value", default=None)
    p.add_argument("--max", dest="max_value", default=None)
    p.add_argument("--cond", action="append", default=[], help="Condition filter k=v (repeatable)")
    p.add_argument("--sort", choices=("value", "date", "id"), default="value")
    p.add_argument("--asc", action="store_true")
    p.add_argument("--limit", type=int, default=50, help="Max records to display (0 = unlimited, default: 50)")
    p.set_defaults(func=cmd_quantities)

    from . import compact_cli, expl_cli, gain_cli

    gain_cli.add_commands(sub)
    expl_cli.add_commands(sub)
    compact_cli.add_commands(sub)

    ns = ap.parse_args(argv)
    try:
        ns.func(ns)
    except (ValueError, OSError, tc.TKFSecurityError) as exc:
        ap.error(str(exc))


if __name__ == "__main__":
    main()
