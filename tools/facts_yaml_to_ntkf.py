#!/usr/bin/env python3
"""Compile a structured hardware/driver facts YAML graph (docs/facts/data/*.yaml)
into a self-verifying, zero-copy NAGI-TKF v1-rc1 (.ntkf) epistemic memory container.

Pure Python standard library only. Deterministic output (bit-identical across runs).
"""

from __future__ import annotations

import argparse
import collections
import hashlib
import json
import math
import pathlib
import re
import sys
from typing import Any, Dict, List, Sequence, Set, Tuple

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from nagi_tkf import algebra_bridge as ab  # noqa: E402
from nagi_tkf import core as tc  # noqa: E402
from nagi_tkf import epistemic_kernel as ek  # noqa: E402
from nagi_tkf import quantities as qmod  # noqa: E402
from nagi_tkf import tensor_factor as tf  # noqa: E402

_WORD_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]{1,47}")
_PURE_NUM_OR_DATE_RE = re.compile(r"^(?:\d+(?:[._-]\d+)*)$")
_FACT_FIELD_ORDER: Tuple[str, ...] = (
    "id",
    "status",
    "date",
    "date_from",
    "source",
    "claim",
    "status_text",
    "detail",
    "why",
    "evidence",
)
_STOPWORDS = frozenset({
    "to", "of", "in", "on", "at", "by", "is", "as", "be", "an", "or", "if",
    "it", "no", "up", "do", "so", "we", "us", "he", "my", "holds", "hold",
    "the", "and", "for", "with", "that", "from", "this", "are", "was", "were",
    "not", "but", "into", "over", "under", "when", "then", "only", "also", "all",
    "each", "same", "more", "less", "than", "after", "before", "both", "one",
    "two", "three", "none", "true", "false", "its", "has", "have", "had", "can",
    "may", "does", "did", "without", "while", "where", "which", "used", "using",
    "uses", "run", "runs", "set", "sets", "new", "old", "per", "via", "see",
    "non", "still", "first", "last", "other", "unit", "path", "file", "files",
    "line", "lines", "test", "tests", "pass", "passed", "fail", "failed", "zero",
    "high", "low", "full", "size", "byte", "bytes", "data", "own", "exactly",
    "above", "below", "between", "through", "about", "there", "their", "them",
    "they", "been", "being", "will", "would", "could", "should", "must", "never",
    "always", "every", "any", "some", "such", "most", "much", "very", "just",
    "even", "well", "back", "next", "here", "now", "how", "why", "what", "who",
})

_SUBSYSTEM_HUBS = (
    "gfx1013",
    "oberon",
    "dpm",
    "vram",
    "dcn",
    "radv",
    "vkd3d",
    "dxvk",
    "hlk",
    "smu",
    "psp",
    "sdma",
    "vidmm",
    "d3d12",
    "d3d11",
    "vulkan",
    "wddm",
    "hdr10",
    "vrr",
    "dsc",
)

_EDGE_MAP_TABLE: Dict[str, Tuple[str, str, int]] = {
    "uses": ("REF_DEP", "USES", 3),
    "supports": ("PROVES", "PROVES", 4),
    "supersedes": ("SEQ_NEXT", "BOUNDS", 4),
    "refutes": ("CITES", "CITES", 5),
}


_REL_OP_SYMBOL: Dict[str, str] = {
    "eq": "=",
    "ge": ">=",
    "le": "<=",
    "gt": ">",
    "lt": "<",
    "approx": "~",
}


def _strict_json_loads(raw: str, where: str) -> Any:
    def _no_const(c: str) -> Any:
        raise ValueError(f"{where}: non-standard JSON constant {c!r} forbidden")

    def _no_dups(pairs: List[Tuple[str, Any]]) -> Dict[str, Any]:
        out: Dict[str, Any] = {}
        for k, v in pairs:
            if k in out:
                raise ValueError(f"{where}: duplicate JSON key {k!r}")
            out[k] = v
        return out

    return json.loads(raw, parse_constant=_no_const, object_pairs_hook=_no_dups)


def _strip_forbidden(text: str) -> str:
    """Remove forbidden bidi overrides and C0/C1/DEL control chars, normalizing ASCII whitespace."""
    cleaned = "".join(
        ch for ch in text
        if ord(ch) not in tc._FORBIDDEN_BIDI_CPS
        and not (0x7F <= ord(ch) <= 0x9F)
        and (ord(ch) >= 32 or ch in "\t\n\r")
    )
    return " ".join(cleaned.split())


def _format_scalar(val: Any) -> str:
    """Format a parsed YAML scalar canonically (lowercase YAML booleans)."""
    if isinstance(val, bool):
        return "true" if val else "false"
    return str(val)


def _scalar(text: str, where: str) -> Any:
    text = text.strip()
    if text.startswith('"'):
        try:
            val = json.loads(text)
        except json.JSONDecodeError as exc:
            raise ValueError(f"{where}: invalid quoted scalar ({exc})") from exc
        if not isinstance(val, str):
            raise ValueError(f"{where}: quoted scalar must decode to string")
        try:
            val.encode("utf-8", errors="strict")
        except UnicodeEncodeError as exc:
            raise ValueError(f"{where}: quoted scalar contains invalid Unicode surrogate") from exc
        return val
    if re.fullmatch(r"-?\d+", text):
        return int(text)
    if text in ("true", "false"):
        return text == "true"
    if re.fullmatch(r"\d{4}-\d{2}-\d{2}", text):
        return text
    if re.fullmatch(r"[A-Za-z][A-Za-z0-9_-]*", text):
        return text
    raise ValueError(f"{where}: unsupported YAML scalar: {text[:40]!r}")


def _validate_edge_obj(edge: Any, where: str) -> Dict[str, Any]:
    if not isinstance(edge, dict):
        raise ValueError(f"{where}: edge must be a JSON object")
    etype = edge.get("type")
    to_id = edge.get("to")
    if not isinstance(etype, str) or not etype.strip():
        raise ValueError(f"{where}: edge missing non-empty string 'type'")
    if etype not in _EDGE_MAP_TABLE:
        raise ValueError(f"{where}: unknown edge type {etype!r}")
    if not isinstance(to_id, str) or not to_id.strip():
        raise ValueError(f"{where}: edge missing non-empty string 'to'")
    return edge


def parse_facts_yaml_with_meta(path: pathlib.Path) -> Tuple[bytes, Dict[str, Any], List[Dict[str, Any]]]:
    """Parse one strict-subset facts YAML file safely, recording top-level metadata and exact byte spans."""
    raw = tc.read_bounded_regular_file(path, tc.MAX_FILE_BYTES)
    try:
        text = raw.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise ValueError(f"{path.name}: file is not valid UTF-8 ({exc})") from exc

    lines = text.splitlines(keepends=True)
    meta: Dict[str, Any] = {}
    facts: List[Dict[str, Any]] = []
    cur: Dict[str, Any] | None = None
    open_list_key: str | None = None
    seen_edges_key = False
    seen_meas_key = False
    facts_state: str | None = None
    offset = 0

    for lineno, raw_line in enumerate(lines, 1):
        line_bytes = len(raw_line.encode("utf-8"))
        line = raw_line.rstrip("\r\n")
        where = f"{path.name}:{lineno}"
        stripped = line.strip()
        if not stripped or line.startswith("#"):
            offset += line_bytes
            continue
        if line == "facts:" or line == "facts: []":
            if facts_state is not None or cur is not None:
                raise ValueError(f"{where}: duplicate or misplaced {line!r} declaration")
            facts_state = "empty" if line == "facts: []" else "open"
            offset += line_bytes
            continue
        if facts_state is None and cur is None and re.match(r"^(area|order|title|description):", line):
            m_key, rest_top = line.split(":", 1)
            if m_key in meta:
                raise ValueError(f"{where}: duplicate top-level key {m_key!r}")
            meta[m_key] = _scalar(rest_top, where)
            offset += line_bytes
            continue
        if line.startswith("  - id: "):
            if facts_state != "open":
                raise ValueError(f"{where}: fact entry not allowed (facts_state={facts_state!r})")
            if cur is not None:
                cur["_byte_end"] = offset
            raw_fid = _scalar(line[8:], where)
            fid = _format_scalar(raw_fid)
            clean_fid = _strip_forbidden(fid)
            if not clean_fid or clean_fid != fid or any(ch.isspace() for ch in clean_fid):
                raise ValueError(f"{where}: invalid or non-canonical fact id {fid!r}")
            cur = {
                "id": clean_fid,
                "edges": [],
                "measurements": [],
                "_byte_start": offset,
                "_byte_end": offset + line_bytes,
            }
            facts.append(cur)
            open_list_key = None
            seen_edges_key = False
            seen_meas_key = False
        elif line.startswith("      - "):
            if cur is None or open_list_key not in ("edges", "measurements"):
                raise ValueError(f"{where}: list item outside an open edges or measurements list")
            try:
                obj = _strict_json_loads(line[8:], where)
            except json.JSONDecodeError as exc:
                raise ValueError(f"{where}: {open_list_key[:-1]} is not valid JSON ({exc})") from exc
            if open_list_key == "edges":
                cur["edges"].append(_validate_edge_obj(obj, where))
            else:
                if not isinstance(obj, dict):
                    raise ValueError(f"{where}: measurement must be a JSON object")
                cur["measurements"].append(obj)
            cur["_byte_end"] = offset + line_bytes
        else:
            m = re.match(r"^    ([a-z][a-z0-9_]*):(.*)$", line)
            if not m or cur is None:
                raise ValueError(f"{where}: unrecognized or misindented YAML line: {line[:60]!r}")
            key, rest = m.group(1), m.group(2)
            if key == "id":
                raise ValueError(f"{where}: cannot redefine fact 'id'")
            if key in ("edges", "measurements"):
                if key == "edges":
                    if seen_edges_key:
                        raise ValueError(f"{where}: duplicate key 'edges'")
                    seen_edges_key = True
                else:
                    if seen_meas_key:
                        raise ValueError(f"{where}: duplicate key 'measurements'")
                    seen_meas_key = True
                rest_s = rest.strip()
                if rest_s == "":
                    cur[key] = []
                    open_list_key = key
                elif rest_s == "[]":
                    cur[key] = []
                    open_list_key = None
                elif rest_s.startswith("["):
                    try:
                        inline = _strict_json_loads(rest_s, where)
                    except json.JSONDecodeError as exc:
                        raise ValueError(f"{where}: inline {key} is not valid JSON ({exc})") from exc
                    if not isinstance(inline, list):
                        raise ValueError(f"{where}: inline {key} must be a JSON list")
                    if key == "edges":
                        cur[key] = [_validate_edge_obj(e, where) for e in inline]
                    else:
                        for item in inline:
                            if not isinstance(item, dict):
                                raise ValueError(f"{where}: inline measurement must be a JSON object")
                        cur[key] = inline
                    open_list_key = None
                else:
                    raise ValueError(f"{where}: invalid {key} value: {rest_s[:40]!r}")
            else:
                if key in cur:
                    raise ValueError(f"{where}: duplicate key {key!r}")
                cur[key] = _scalar(rest, where)
                open_list_key = None
            cur["_byte_end"] = offset + line_bytes
        offset += line_bytes

    if cur is not None:
        cur["_byte_end"] = len(raw)
    return raw, meta, facts


def parse_facts_yaml(path: pathlib.Path) -> Tuple[bytes, List[Dict[str, Any]]]:
    """Parse one strict-subset facts YAML file safely, recording exact byte spans per fact."""
    raw, _, facts = parse_facts_yaml_with_meta(path)
    return raw, facts


def _norm_status(fact: Dict[str, Any]) -> str:
    return _strip_forbidden(_format_scalar(fact.get("status", "HYPOTHESIS"))) or "HYPOTHESIS"


def _fact_token_stream(fact: Dict[str, Any]) -> List[str]:
    """Build a deterministic, lossless token stream preserving every non-empty scalar field of a fact."""
    toks: List[str] = []
    ordered_keys = list(_FACT_FIELD_ORDER) + sorted(
        k for k in fact
        if not k.startswith("_") and k not in ("edges", "measurements") and k not in _FACT_FIELD_ORDER
    )
    for key in ordered_keys:
        val = fact.get(key)
        if val is None:
            continue
        norm = _norm_status(fact) if key == "status" else _strip_forbidden(_format_scalar(val))
        if not norm:
            continue
        toks.append(f"[{key}]")
        toks.extend(norm.split())
    return toks


def extract_node_text(doc: tc.TKFDocument, label: str) -> str:
    """Return detokenized lossless TOKS text for a labeled node (or its full untruncated title if TOKS is empty)."""
    for nd in doc.nodes:
        if nd.label_sym_id != tc.NONE_U32 and doc.symbols[nd.label_sym_id] == label:
            if nd.tok_len > 0:
                parts: List[str] = []
                for i in range(nd.tok_len):
                    t = doc.tokens[nd.tok_offset + i]
                    if t & tc.TOKEN_MATH_BIT:
                        parts.append(f"<MATH#{t & ~tc.TOKEN_MATH_BIT}>")
                    else:
                        parts.append(doc.symbols[t])
                return " ".join(parts)
            return doc.symbols[nd.title_sym_id] if nd.title_sym_id != tc.NONE_U32 else ""
    raise KeyError(f"Node label not found: {label!r}")


def _extract_terms(fact: Dict[str, Any], area_name: str) -> collections.Counter[str]:
    counts: collections.Counter[str] = collections.Counter()
    counts[area_name.lower()] += 3
    status = _norm_status(fact).lower()
    if status:
        counts[f"status:{status}"] += 2
    for field, wt in (("claim", 3), ("status_text", 2), ("detail", 1), ("why", 1)):
        val = fact.get(field)
        if not isinstance(val, str):
            continue
        for tok in _WORD_RE.findall(val):
            low = tok.strip(".-_").lower()
            if len(low) < 2 or len(low) > 40 or low in _STOPWORDS:
                continue
            if _PURE_NUM_OR_DATE_RE.fullmatch(low):
                continue
            counts[low] += wt
    return counts


def compile_facts_dir_to_ntkf(
    facts_dir: pathlib.Path,
    *,
    rank: int = 24,
    max_concepts: int = 384,
    profile: int = tc.PROFILE_SEMANTIC_TENSOR,
) -> Tuple[tc.TKFDocument, bytes]:
    """Compile all *.yaml files in facts_dir into a 20-section NAGI-TKF v1-rc1 container."""
    if isinstance(rank, bool) or not isinstance(rank, int) or not (1 <= rank <= tc.MAX_FACT_RANK):
        raise ValueError(f"rank must be an integer in 1..{tc.MAX_FACT_RANK}, got {rank!r}")
    if isinstance(max_concepts, bool) or not isinstance(max_concepts, int) or not (1 <= max_concepts <= tc.MAX_FACT_CONCEPTS):
        raise ValueError(f"max_concepts must be an integer in 1..{tc.MAX_FACT_CONCEPTS}, got {max_concepts!r}")
    if isinstance(profile, bool) or profile not in tc.PROFILE_NAMES:
        raise ValueError(f"profile must be one of {sorted(tc.PROFILE_NAMES)}, got {profile!r}")
    if facts_dir.is_symlink() or not facts_dir.is_dir():
        raise ValueError(f"facts_dir must be a regular non-symlink directory: {facts_dir}")

    yaml_files = sorted(facts_dir.glob("*.yaml"))
    if not yaml_files:
        raise ValueError(f"No *.yaml files found in {facts_dir}")
    if len(yaml_files) > tc.MAX_ARTIFACTS:
        raise ValueError(f"Too many YAML files ({len(yaml_files)} > MAX_ARTIFACTS={tc.MAX_ARTIFACTS})")

    # Deterministic symbol collection, finalized in canonical UTF-8 byte order
    sym_set: Set[str] = set()

    def intern(s: str) -> None:
        sym_set.add(_strip_forbidden(s))

    art_records_raw: List[Tuple[int, str, bytes]] = []
    area_entries: List[Tuple[int, str, bytes, Dict[str, Any], List[Dict[str, Any]]]] = []
    for aid, path in enumerate(yaml_files):
        if path.is_symlink():
            raise ValueError(f"Refusing symlink input file: {path.name}")
        tc.validate_artifact_name(path.name)
        raw_bytes, area_meta, facts = parse_facts_yaml_with_meta(path)
        area_name = path.stem
        intern(path.name)
        art_records_raw.append((aid, path.name, raw_bytes))
        area_entries.append((aid, area_name, raw_bytes, area_meta, facts))

    # Build nodes: 0 = ROOT, 1..A = area SECTIONs, A+1.. = fact nodes
    draft_nodes: List[Dict[str, Any]] = []
    draft_tokens: List[str] = []
    fact_id_to_node: Dict[str, int] = {}
    fact_meta_by_node: Dict[int, Tuple[int, str, Dict[str, Any]]] = {}

    def append_node_tokens(toks: Sequence[str]) -> Tuple[int, int]:
        if profile != tc.PROFILE_VERBATIM:
            return 0, 0
        start = len(draft_tokens)
        for tok in toks:
            clean_tok = _strip_forbidden(tok)
            if clean_tok:
                draft_tokens.append(clean_tok)
        return start, len(draft_tokens) - start

    root_label = "doc:amdgpu-wddm-facts"
    root_title = "Nagi (amdgpu-wddm) Verified Hardware and Driver Facts Graph"
    root_tok_off, root_tok_len = append_node_tokens(root_title.split())
    draft_nodes.append({
        "node_id": 0,
        "kind": tc.NODE_KIND_BY_NAME["ROOT"],
        "flags": tc.NODE_FLAG_HAS_LABEL,
        "depth": 0,
        "parent_id": tc.NONE_U32,
        "label": root_label,
        "title": root_title,
        "art_id": tc.NONE_U32,
        "src_start": 0,
        "src_end": 0,
        "tok_offset": root_tok_off,
        "tok_len": root_tok_len,
    })

    area_node_ids: Dict[str, int] = {}
    area_fact_nodes: Dict[str, List[int]] = {}
    for aid, area_name, raw_bytes, area_meta, _ in area_entries:
        nid = len(draft_nodes)
        area_node_ids[area_name] = nid
        area_fact_nodes[area_name] = []
        area_title_raw = _format_scalar(area_meta["title"]).strip() if "title" in area_meta else ""
        area_title = _strip_forbidden(area_title_raw) or f"Facts area: {area_name}"
        area_toks: List[str] = ["[area]", area_name]
        if "order" in area_meta:
            area_order = _strip_forbidden(_format_scalar(area_meta["order"]))
            if area_order:
                area_toks.extend(["[order]", area_order])
        if area_title:
            area_toks.append("[title]")
            area_toks.extend(area_title.split())
        area_desc_raw = _format_scalar(area_meta["description"]).strip() if "description" in area_meta else ""
        if area_desc_raw:
            area_desc = _strip_forbidden(area_desc_raw)
            if area_desc:
                area_toks.append("[description]")
                area_toks.extend(area_desc.split())
        a_tok_off, a_tok_len = append_node_tokens(area_toks)
        draft_nodes.append({
            "node_id": nid,
            "kind": tc.NODE_KIND_BY_NAME["SECTION"],
            "flags": tc.NODE_FLAG_HAS_LABEL,
            "depth": 1,
            "parent_id": 0,
            "label": f"area:{area_name}",
            "title": area_title,
            "art_id": aid,
            "src_start": 0,
            "src_end": len(raw_bytes),
            "tok_offset": a_tok_off,
            "tok_len": a_tok_len,
        })

    status_counts: collections.Counter[str] = collections.Counter()
    edge_type_counts: collections.Counter[str] = collections.Counter()

    for aid, area_name, _, _, facts in area_entries:
        parent_nid = area_node_ids[area_name]
        for fact in facts:
            fid = str(fact["id"])
            if fid in fact_id_to_node:
                raise ValueError(f"Duplicate fact id: {fid!r}")
            status = _norm_status(fact)
            status_counts[status] += 1
            claim = _strip_forbidden(_format_scalar(fact.get("claim", "")))
            if status == "CONFIRMED":
                kind = tc.NODE_KIND_BY_NAME["THEOREM"]
                flags = tc.NODE_FLAG_HAS_LABEL | tc.NODE_FLAG_PROVED
            elif status == "MEASURED":
                kind = tc.NODE_KIND_BY_NAME["PROPOSITION"]
                flags = tc.NODE_FLAG_HAS_LABEL | tc.NODE_FLAG_PROVED
            elif status == "REFUTED":
                kind = tc.NODE_KIND_BY_NAME["EXAMPLE"]
                flags = tc.NODE_FLAG_HAS_LABEL
            else:
                kind = tc.NODE_KIND_BY_NAME["REMARK"]
                flags = tc.NODE_FLAG_HAS_LABEL

            nid = len(draft_nodes)
            fact_id_to_node[fid] = nid
            fact_meta_by_node[nid] = (aid, area_name, fact)
            area_fact_nodes[area_name].append(nid)
            f_tok_off, f_tok_len = append_node_tokens(_fact_token_stream(fact))
            draft_nodes.append({
                "node_id": nid,
                "kind": kind,
                "flags": flags,
                "depth": 2,
                "parent_id": parent_nid,
                "label": f"fact:{fid}",
                "title": f"[{status}] {claim}",
                "art_id": aid,
                "src_start": int(fact["_byte_start"]),
                "src_end": int(fact["_byte_end"]),
                "tok_offset": f_tok_off,
                "tok_len": f_tok_len,
            })

    n_nodes = len(draft_nodes)

    # Directed edges (deduplicated & canonically sorted per src by (dst, etype))
    edge_map: Dict[Tuple[int, int, int], int] = {}

    def add_edge(src: int, dst: int, etype_name: str, weight: int = 1) -> None:
        if src == dst:
            return
        et = tc.EDGE_TYPE_BY_NAME[etype_name]
        key = (src, dst, et)
        edge_map[key] = max(edge_map.get(key, 0), min(weight, 0xFFFF))

    for nd in draft_nodes:
        if nd["parent_id"] != tc.NONE_U32:
            add_edge(nd["parent_id"], nd["node_id"], "CONTAINS", 1)

    raw_rels: Dict[Tuple[int, int, bool, Any, int], int] = {}

    def add_rel(head: int, rtype_name: str, tail_is_node: bool, tail_obj: Any, scope: int, wt: int = 1) -> None:
        rt = tc.REL_TYPE_BY_NAME[rtype_name]
        norm_tail = int(tail_obj) if tail_is_node else _strip_forbidden(str(tail_obj))
        key = (head, rt, tail_is_node, norm_tail, scope)
        raw_rels[key] = max(raw_rels.get(key, 0), min(wt, 0xFFFF))

    unresolved_by_art = [0] * len(art_records_raw)
    ref_in_deg = [0] * n_nodes
    ref_out_deg = [0] * n_nodes
    ref_adj_out: List[List[int]] = [[] for _ in range(n_nodes)]
    seen_fact_edges: Set[Tuple[int, int, str]] = set()
    quantities_by_area: Dict[str, List[qmod.QuantityRecord]] = collections.defaultdict(list)
    seen_quantity_ids: Set[str] = set()
    total_quantities = 0

    for nid, (aid, area_name, fact) in fact_meta_by_node.items():
        scope_nid = area_node_ids[area_name]
        status = _norm_status(fact)
        add_rel(nid, "RELATED_CONCEPT", False, f"status:{status}", scope_nid, 2)
        add_rel(nid, "RELATED_CONCEPT", False, f"area:{area_name}", scope_nid, 2)
        for meta_key in ("date", "date_from", "source"):
            raw_val = fact.get(meta_key)
            if raw_val is not None:
                norm_val = _strip_forbidden(_format_scalar(raw_val))
                if norm_val:
                    add_rel(nid, "RELATED_CONCEPT", False, f"{meta_key}:{norm_val}", scope_nid, 1)
        ev_val = fact.get("evidence")
        norm_ev = _strip_forbidden(_format_scalar(ev_val)) if ev_val is not None else None
        if norm_ev:
            add_rel(nid, "CITES", False, norm_ev, scope_nid, 2)
        date_str = _strip_forbidden(_format_scalar(fact["date"])) if fact.get("date") is not None else None
        for idx, raw_m in enumerate(fact.get("measurements", [])):
            expected_node = f"fact:{fact['id']}"
            qrec = qmod.QuantityRecord.from_raw(
                raw_m,
                default_id=f"{fact['id']}#{idx}",
                default_node=expected_node,
                default_status=status,
                default_date=date_str or None,
                default_evidence=norm_ev or None,
            )
            if qrec.node_label != expected_node:
                raise ValueError(
                    f"measurement {qrec.record_id!r} inside fact {fact['id']!r} cannot target {qrec.node_label!r}"
                )
            if qrec.record_id in seen_quantity_ids:
                raise ValueError(f"duplicate quantity record id across facts: {qrec.record_id!r}")
            seen_quantity_ids.add(qrec.record_id)
            quantities_by_area[area_name].append(qrec)
            total_quantities += 1
            add_rel(nid, "RELATED_CONCEPT", False, f"subject:{qrec.subject}", scope_nid, 2)
            add_rel(nid, "RELATED_CONCEPT", False, f"metric:{qrec.metric}", scope_nid, 2)
            add_rel(nid, "RELATED_CONCEPT", False, f"unit:{qrec.unit}", scope_nid, 1)
            rel_op = _REL_OP_SYMBOL[qrec.relation]
            q_expr = f"{qrec.metric}{rel_op}{qmod.format_exact_quantity(qrec.value)} {qrec.unit} [{qrec.subject}]"
            add_rel(nid, "EQUALS_EXPR", False, q_expr, scope_nid, 3)
        for edge in fact.get("edges", []):
            etype = str(edge["type"])
            to_id = str(edge["to"])
            if to_id not in fact_id_to_node:
                unresolved_by_art[aid] += 1
                continue
            dst_nid = fact_id_to_node[to_id]
            if dst_nid == nid:
                raise ValueError(f"Self-edge on fact {fact['id']!r} (type={etype!r})")
            edge_key = (nid, dst_nid, etype)
            if edge_key in seen_fact_edges:
                continue
            seen_fact_edges.add(edge_key)
            edge_type_counts[etype] += 1
            e_name, r_name, wt = _EDGE_MAP_TABLE[etype]
            add_edge(nid, dst_nid, e_name, wt)
            add_rel(nid, r_name, True, dst_nid, scope_nid, wt)

    # Finalize forward ECSR
    buckets: List[List[Tuple[int, int, int]]] = [[] for _ in range(n_nodes)]
    for (src, dst, et), wt in edge_map.items():
        buckets[src].append((dst, et, wt))
    e_indptr = [0]
    e_dst: List[int] = []
    e_etype: List[int] = []
    e_weight: List[int] = []
    for src in range(n_nodes):
        b = buckets[src]
        b.sort()
        for dst, et, wt in b:
            e_dst.append(dst)
            e_etype.append(et)
            e_weight.append(wt)
            if et != tc.EDGE_TYPE_BY_NAME["CONTAINS"]:
                ref_out_deg[src] += 1
                ref_in_deg[dst] += 1
                ref_adj_out[src].append(dst)
        e_indptr.append(len(e_dst))
    edges = tc.EdgeCSR(n_nodes, tuple(e_indptr), tuple(e_dst), tuple(e_etype), tuple(e_weight))

    # Extract node terms and build top concepts for SMTX + FACT
    node_terms: List[collections.Counter[str]] = [collections.Counter() for _ in range(n_nodes)]
    doc_freq: collections.Counter[str] = collections.Counter()
    total_term_weight: collections.Counter[str] = collections.Counter()

    for nid, (_, area_name, fact) in fact_meta_by_node.items():
        terms = _extract_terms(fact, area_name)
        node_terms[nid] = terms
        for term, cnt in terms.items():
            doc_freq[term] += 1
            total_term_weight[term] += cnt

    for area_name, nid in area_node_ids.items():
        node_terms[nid][area_name.lower()] = 5
    node_terms[0]["amdgpu-wddm"] = 5

    # Select up to max_concepts informative terms (guaranteed subsystem hubs first, then top df >= 2)
    guaranteed = [h for h in _SUBSYSTEM_HUBS if doc_freq.get(h, 0) >= 1]
    guaranteed_set = set(guaranteed)
    candidates = [
        (term, total_term_weight[term], doc_freq[term])
        for term in doc_freq
        if term not in guaranteed_set and doc_freq[term] >= 2
    ]
    candidates.sort(key=lambda item: (-item[1], -item[2], item[0]))
    selected_concepts = (guaranteed + [t for t, _, _ in candidates])[:max_concepts]
    selected_concepts_set: Set[str] = set(selected_concepts)

    for nid, (_, area_name, _) in fact_meta_by_node.items():
        scope_nid = area_node_ids[area_name]
        top_local = sorted(
            ((cnt, term) for term, cnt in node_terms[nid].items() if term in selected_concepts_set and not term.startswith("status:")),
            reverse=True,
        )[:6]
        for cnt, term in top_local:
            add_rel(nid, "CONTAINS_TERM", False, term, scope_nid, cnt)

    # Intern all node labels/titles, lossless TOKS tokens, concept symbols, and RELT string tails
    for nd in draft_nodes:
        intern(nd["label"])
        intern(nd["title"])
    for tok in draft_tokens:
        intern(tok)
    for term in sorted(selected_concepts_set):
        intern(term)
    for (_, _, tin, tobj, _) in raw_rels:
        if not tin:
            intern(str(tobj))

    # Finalize canonical UTF-8-sorted symbol table
    sym_list = sorted(sym_set, key=lambda s: s.encode("utf-8"))
    sym_map = {s: i for i, s in enumerate(sym_list)}
    n_syms = len(sym_list)
    final_tokens = [sym_map[tok] for tok in draft_tokens]

    artifacts = [
        tc.ArtifactRec(
            art_id=aid,
            role=1,  # COMPANION_DOC
            flags=0,
            byte_len=len(ab_bytes),
            sha256=hashlib.sha256(ab_bytes).digest(),
            name_sym_id=sym_map[aname],
        )
        for aid, aname, ab_bytes in art_records_raw
    ]

    final_nodes = [
        tc.NodeRec(
            node_id=nd["node_id"],
            kind=nd["kind"],
            flags=nd["flags"],
            depth=nd["depth"],
            parent_id=nd["parent_id"],
            label_sym_id=sym_map[_strip_forbidden(nd["label"])],
            title_sym_id=sym_map[_strip_forbidden(nd["title"])],
            art_id=nd["art_id"],
            src_byte_start=nd["src_start"],
            src_byte_end=nd["src_end"],
            tok_offset=nd["tok_offset"],
            tok_len=nd["tok_len"],
            math_offset=0,
            math_len=0,
        )
        for nd in draft_nodes
    ]

    # Build SMTX over selected concepts per node
    sm_indptr = [0]
    sm_sym_id: List[int] = []
    sm_freq: List[int] = []
    for nid in range(n_nodes):
        items = sorted(
            (sym_map[_strip_forbidden(t)], min(cnt, 0xFFFF))
            for t, cnt in node_terms[nid].items()
            if t in selected_concepts_set
        )
        for sid, cnt in items:
            sm_sym_id.append(sid)
            sm_freq.append(cnt)
        sm_indptr.append(len(sm_sym_id))
    sym_matrix = tc.SymMatrixCSR(n_nodes, n_syms, tuple(sm_indptr), tuple(sm_sym_id), tuple(sm_freq))

    # Build RELT (strictly sorted & deduplicated)
    resolved_rels: List[Tuple[int, int, int, int, int, int]] = []
    for (hn, rt, tin, tobj, sc), wt in raw_rels.items():
        tid = int(tobj) if tin else sym_map[str(tobj)]
        sc_sort = 0 if sc == tc.NONE_U32 else sc + 1
        resolved_rels.append((hn, rt, int(tin), tid, sc_sort, wt))
    resolved_rels.sort()
    relations = tc.RelationTensor(
        head_node=tuple(r[0] for r in resolved_rels),
        rel_type=tuple(r[1] for r in resolved_rels),
        tail_is_node=tuple(bool(r[2]) for r in resolved_rels),
        tail_id=tuple(r[3] for r in resolved_rels),
        scope_node=tuple(tc.NONE_U32 if r[4] == 0 else (r[4] - 1) for r in resolved_rels),
        weight=tuple(r[5] for r in resolved_rels),
    )

    # Build NPT-CQA INT8 spectral concept manifold (FACT)
    concept_sym_ids = sorted({sym_map[_strip_forbidden(c)] for c in selected_concepts_set})
    node_term_weights_ids: List[Dict[int, float]] = [
        {
            sym_map[_strip_forbidden(c)]: float(cnt)
            for c, cnt in node_terms[nid].items()
            if c in selected_concepts_set
        }
        for nid in range(n_nodes)
    ]
    if concept_sym_ids:
        factor = tf.build_factor_tensor(
            num_nodes=n_nodes,
            node_term_weights=node_term_weights_ids,
            concept_sym_ids=concept_sym_ids,
            rank=min(rank, len(concept_sym_ids)),
            max_residuals=min(32768, tc.MAX_FACT_RESIDUAL),
            residual_threshold=0.14,
        )
    else:
        factor = tc.FactorTensor(num_nodes=n_nodes)

    # Build HYPE: SECTION_CLUSTER per area + subsystem CONCEPT_HUB hyperedges
    he_kind: List[int] = []
    he_head: List[int] = []
    he_indptr = [0]
    he_members: List[int] = []
    he_roles: List[int] = []
    for _, area_name, _, _, _ in area_entries:
        aid_node = area_node_ids[area_name]
        members = sorted(area_fact_nodes[area_name])
        if not members:
            continue
        he_kind.append(1)  # SECTION_CLUSTER
        he_head.append(aid_node)
        for m in members:
            he_members.append(m)
            he_roles.append(4)  # MEMBER
        he_indptr.append(len(he_members))
    for hub in _SUBSYSTEM_HUBS:
        hub_members = sorted(nid for nid in fact_meta_by_node if hub in node_terms[nid])
        if len(hub_members) < 2:
            continue
        he_kind.append(2)  # CONCEPT_HUB
        he_head.append(0)
        for m in hub_members:
            he_members.append(m)
            he_roles.append(4)  # MEMBER
        he_indptr.append(len(he_members))
    hyperedges = tc.HypergraphRec(
        tuple(he_kind), tuple(he_head), tuple(he_indptr), tuple(he_members), tuple(he_roles)
    )

    # Build FEAT (PageRank + dependency cone size + degrees + byte span)
    ref_in_list: List[List[int]] = [[] for _ in range(n_nodes)]
    for src in range(n_nodes):
        for dst in ref_adj_out[src]:
            ref_in_list[dst].append(src)
    pr = [1.0 / max(n_nodes, 1)] * n_nodes
    damping = 0.85
    base_pr = (1.0 - damping) / max(n_nodes, 1)
    for _ in range(25):
        nxt = [base_pr] * n_nodes
        for dst in range(n_nodes):
            s = 0.0
            for src in ref_in_list[dst]:
                if ref_out_deg[src] > 0:
                    s += pr[src] / ref_out_deg[src]
            nxt[dst] += damping * s
        pr = nxt

    cone_sizes = [0] * n_nodes
    for nid in range(n_nodes):
        seen: Set[int] = {nid}
        q = collections.deque([nid])
        while q:
            cur = q.popleft()
            for dst in ref_adj_out[cur]:
                if dst not in seen:
                    seen.add(dst)
                    q.append(dst)
        cone_sizes[nid] = len(seen) - 1

    features: List[float] = []
    for nid, nd in enumerate(draft_nodes):
        dist_syms = sm_indptr[nid + 1] - sm_indptr[nid]
        span = max(0, nd["src_end"] - nd["src_start"])
        features.extend([
            float(nd["kind"]),
            float(nd["depth"]),
            float(ref_in_deg[nid]),
            float(ref_out_deg[nid]),
            float(cone_sizes[nid]),
            0.0,
            0.0,
            0.0,
            float(dist_syms),
            float(nd["tok_len"]),
            float(pr[nid] * 1000.0),
            float(math.log2(span + 1.0)),
        ])

    # Build COVG per source YAML artifact (with per-artifact unresolved_refs)
    coverage: List[tc.CoverageRec] = []
    ws_bytes = {9, 10, 13, 32}
    for aid, _, raw_bytes in art_records_raw:
        total = len(raw_bytes)
        mask = bytearray(total)
        for nd in draft_nodes:
            if nd["art_id"] == aid and nd["kind"] != tc.NODE_KIND_BY_NAME["ROOT"]:
                s0 = max(0, min(nd["src_start"], total))
                s1 = max(s0, min(nd["src_end"], total))
                mask[s0:s1] = b"\x01" * (s1 - s0)
        cov_b = sum(mask)
        nonws = 0
        cov_nonws = 0
        for idx, bval in enumerate(raw_bytes):
            if bval not in ws_bytes:
                nonws += 1
                if mask[idx]:
                    cov_nonws += 1
        coverage.append(tc.CoverageRec(aid, total, cov_b, nonws, cov_nonws, unresolved_by_art[aid]))

    # Build zero-float epistemic KOBJ summary record verified by epistemic_kernel & Rust verifier
    total_facts = len(fact_id_to_node)
    kobj_graph = ek.KnowledgeRecord.from_dict({
        "record_id": "ax:amdgpu_wddm_facts_graph",
        "kind": "AXIOM",
        "title": "amdgpu-wddm verified hardware and driver facts graph",
        "assumptions": [],
        "uses": [],
        "statement": {
            "domain": "amdgpu_wddm_facts",
            "areas": len(area_entries),
            "facts": total_facts,
            "measured": status_counts.get("MEASURED", 0),
            "confirmed": status_counts.get("CONFIRMED", 0),
            "hypothesis": status_counts.get("HYPOTHESIS", 0),
            "refuted": status_counts.get("REFUTED", 0),
            "typed_edges": sum(edge_type_counts.values()),
        },
        "steps": [],
        "metadata": {
            "profile": tc.PROFILE_NAMES[profile],
            "tokens_total": len(final_tokens),
            "truncated_claims": 0,
            "quantities_total": total_quantities,
            "uses_edges": edge_type_counts.get("uses", 0),
            "supports_edges": edge_type_counts.get("supports", 0),
            "supersedes_edges": edge_type_counts.get("supersedes", 0),
            "refutes_edges": edge_type_counts.get("refutes", 0),
        },
    })

    kobj_list: List[ek.KnowledgeRecord] = [kobj_graph]
    for area_name in sorted(quantities_by_area):
        recs = quantities_by_area[area_name]
        if recs:
            kobj_list.append(
                qmod.build_quantity_kobj(
                    area_name,
                    f"Structured exact-rational quantities for area: {area_name}",
                    recs,
                )
            )

    doc = tc.TKFDocument(
        artifacts=artifacts,
        symbols=sym_list,
        nodes=final_nodes,
        tokens=final_tokens,
        math_exprs=[],
        mast_nodes=[],
        edges=edges,
        hyperedges=hyperedges,
        sym_matrix=sym_matrix,
        features=features,
        coverage=coverage,
        profile=profile,
        relations=relations,
        factor=factor,
        edge_roles=(),
        knowledge_records=tuple(kobj_list),
        embed_boot=True,
    )
    doc.edge_roles = ab.compute_canonical_l2_edge_roles(doc)
    encoded = tc.encode_tkf(doc)
    verified = tc.decode_tkf(encoded)
    qmod.extract_quantities(verified)
    return verified, encoded


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--facts-dir", required=True, help="Directory containing docs/facts/data/*.yaml")
    parser.add_argument("--out", required=True, help="Output .ntkf path")
    parser.add_argument("--rank", type=int, default=24, help="NPT-CQA spectral manifold rank (default: 24)")
    parser.add_argument("--max-concepts", type=int, default=384, help="Maximum concept columns (default: 384)")
    parser.add_argument(
        "--profile",
        choices=("semantic", "verbatim"),
        default="semantic",
        help="NAGI-TKF profile: semantic (default, 0-token TOKS + structured KOBJ/RELT/FACT) or verbatim (opt-in packed TOKS)",
    )
    args = parser.parse_args(argv)

    out_path = pathlib.Path(args.out)
    if out_path.is_symlink():
        raise ValueError(f"Refusing symlink output path: {out_path}")

    verified, encoded = compile_facts_dir_to_ntkf(
        pathlib.Path(args.facts_dir),
        rank=args.rank,
        max_concepts=args.max_concepts,
        profile=tc.PROFILE_BY_NAME[args.profile],
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    if out_path.is_symlink():
        raise ValueError(f"Refusing symlink output path: {out_path}")
    out_path.write_bytes(encoded)
    summary = {
        "status": "COMPILED_AND_VERIFIED",
        "profile": tc.PROFILE_NAMES[verified.profile],
        "out": str(out_path),
        "bytes": len(encoded),
        "sha256": hashlib.sha256(encoded).hexdigest(),
        "root_merkle_sha256": verified.root_merkle_sha256.hex(),
        "artifacts": len(verified.artifacts),
        "nodes": len(verified.nodes),
        "symbols": len(verified.symbols),
        "tokens": len(verified.tokens),
        "edges": len(verified.edges.dst),
        "relations": len(verified.relations.head_node),
        "fact_concepts": verified.factor.num_concepts,
        "fact_rank": verified.factor.rank,
        "kobj_count": len(verified.knowledge_records),
        "quantities_total": len(qmod.extract_quantities(verified)),
    }
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
