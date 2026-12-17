"""Demand-aware KOBJ projection, dual Claim/Proof identity, and publication diff gate.

Operates orthogonally on native 20-section NAGI-TKF v1-rc1 (.ntkf) containers without
altering the frozen wire format, preserving 0-entropy pinned BOOT and full compatibility
with core.decode_tkf, MmapTKF, .ntkp packs, and the clean-room Rust verifier.
"""

from __future__ import annotations

import collections
import dataclasses
import hashlib
import json
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

from . import core
from .epistemic_kernel import KnowledgeRecord

PROVEN = frozenset({"LEMMA", "THEOREM", "SOLUTION", "MEASUREMENT_DESIGN", "IMPOSSIBILITY"})
MAX_META = 2048
MAX_GOALS = 128
MAX_REVIEW_LIMIT = 128
MAX_RECEIPT_BYTES = 262_144
MAX_JSON_DEPTH = 48
FORMAT = "NTKF-GAIN/1"
RECEIPT_SCHEMA = "NTKF-GAIN-receipt/1"


def canonical(value: Any) -> bytes:
    """Serialize value as strict SPEC-NAGI-TKF-v1 Section 5 canonical float-free ASCII JSON."""
    return core._canonical_json_encode(value)


def parse_canonical_json(raw: bytes, ctx: str = "JSON") -> Any:
    """Decode strict canonical float-free ASCII JSON (no dup keys, no floats, depth <= 48)."""
    return core._canonical_json_decode(raw, ctx)


def parse_strict_json(raw: bytes, ctx: str = "JSON") -> Any:
    """Decode non-canonical user JSON strictly: UTF-8, no floats, no dup keys, depth <= 48."""
    try:
        text = raw.decode("utf-8", errors="strict")
    except UnicodeDecodeError as exc:
        raise ValueError(f"{ctx}: invalid UTF-8") from exc

    def _reject_float(token: str) -> Any:
        raise ValueError(f"{ctx}: floating-point literal forbidden: {token!r}")

    def _reject_const(token: str) -> Any:
        raise ValueError(f"{ctx}: non-JSON constant forbidden: {token!r}")

    def _reject_int(token: str) -> int:
        digits = token[1:] if token.startswith("-") else token
        if len(digits) > core.ek.MAX_JSON_INT_DIGITS:
            raise ValueError(f"{ctx}: integer exceeds {core.ek.MAX_JSON_INT_DIGITS} digits")
        return int(token)

    def _no_dup_pairs(pairs: List[Tuple[str, Any]]) -> Dict[str, Any]:
        out: Dict[str, Any] = {}
        for k, v in pairs:
            if k in out:
                raise ValueError(f"{ctx}: duplicate JSON key {k!r}")
            out[k] = v
        return out

    try:
        obj = json.loads(
            text,
            parse_float=_reject_float,
            parse_constant=_reject_const,
            parse_int=_reject_int,
            object_pairs_hook=_no_dup_pairs,
        )
    except (ValueError, RecursionError, OverflowError) as exc:
        raise ValueError(f"{ctx}: invalid JSON: {exc}") from exc

    try:
        core.ek._assert_no_floats(obj, ctx)
    except core.ek.EpistemicSecurityError as exc:
        raise ValueError(f"{ctx}: {exc}") from exc
    return obj


def sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def key(value: Any) -> str:
    return sha(canonical(value))


def _is_lower_sha256(val: Any) -> bool:
    return type(val) is str and len(val) == 64 and all(c in "0123456789abcdef" for c in val)


@dataclasses.dataclass(frozen=True)
class Policy:
    max_records: int = 128
    max_steps: int = 512
    context_bytes: int = 262_144
    metadata_bytes: int = MAX_META
    file_bytes: int = core.MAX_FILE_BYTES
    review_limit: int = 32
    goals: Tuple[str, ...] = ()

    def __post_init__(self) -> None:
        limits = {
            "max_records": core.MAX_KOBJS,
            "max_steps": core.MAX_CERTS,
            "context_bytes": core.MAX_FILE_BYTES,
            "metadata_bytes": MAX_META,
            "file_bytes": core.MAX_FILE_BYTES,
            "review_limit": MAX_REVIEW_LIMIT,
        }
        for name, upper in limits.items():
            n = getattr(self, name)
            if type(n) is not int or not (0 <= n <= upper):
                raise ValueError(f"{name} must be an integer in [0, {upper}]")
        if not isinstance(self.goals, (tuple, list)):
            raise ValueError("goals must be a sequence of SHA-256 claim IDs")
        if len(self.goals) > MAX_GOALS or any(not _is_lower_sha256(g) for g in self.goals):
            raise ValueError(f"Expected at most {MAX_GOALS} lower-case SHA-256 claim IDs")
        object.__setattr__(self, "goals", tuple(sorted(set(self.goals))))


def _closed_number(expr: Any) -> bool:
    """Recognize ground constant arithmetic expressions in {const, add, sub, mul, div, pow}."""
    todo = [expr]
    while todo:
        node = todo.pop()
        if type(node) is not dict:
            return False
        keys = set(node)
        if keys == {"op", "val"} and node["op"] == "const":
            continue
        if (
            keys == {"op", "args"}
            and node["op"] in ("add", "sub", "mul", "div")
            and type(node["args"]) is list
            and len(node["args"]) == 2
        ):
            todo.extend(node["args"])
        elif keys == {"op", "base", "exp"} and node["op"] == "pow" and type(node["exp"]) is int:
            todo.append(node["base"])
        else:
            return False
    return True


def _reason(r: KnowledgeRecord, statement: Dict[str, Any]) -> str:
    if r.kind == "OBLIGATION":
        return "open_obligation"
    if r.kind == "OPERATOR_DEF" and r.steps:
        # Retain supported standalone algebra extensions without counting them as theorems.
        return ""
    if r.kind not in PROVEN:
        return "support_only"
    if (
        r.kind in {"LEMMA", "THEOREM", "SOLUTION"}
        and not r.uses
        and not r.assumptions
        and set(statement) == {"lhs", "rhs"}
    ):
        a, b = statement["lhs"], statement["rhs"]
        if canonical(a) == canonical(b):
            return "reflexive"
        if _closed_number(a) and _closed_number(b):
            return "closed_instance"
    return ""


@dataclasses.dataclass(frozen=True)
class Entry:
    record: KnowledgeRecord
    claim: str
    proof: str
    closure: frozenset[str]
    size: int
    meta: int
    reason: str


def index(doc: core.TKFDocument) -> Dict[str, Entry]:
    """Compute dual Claim/Proof topological identities for every KOBJ record in a verified doc.

    - Claim ID binds kind, formal statement, assumptions, metadata, operator_def, and premise
      claim IDs (ignoring record_id/title on proved records; retaining title on primitive
      premises such as AXIOM/DEFINITION/OBLIGATION/OPERATOR_DEF).
    - Proof ID binds Claim ID, exact steps, and premise proof IDs.
    """
    if doc.verified_kb is None:
        raise ValueError("An independently decoded TKFDocument with verified_kb is required")
    result: Dict[str, Entry] = {}
    for rid in doc.verified_kb.topo_order:
        r = doc.verified_kb.records[rid]
        data = r.to_dict()
        closure = {rid}
        for u in r.uses:
            closure.update(result[u].closure)
        semantic = {
            field: data[field]
            for field in ("kind", "statement", "assumptions", "metadata", "operator_def")
            if field in data
        }
        if r.kind not in PROVEN:
            semantic["title"] = r.title
        claim = key(["NTKF-claim/1", semantic, [result[u].claim for u in r.uses]])
        proof = key(["NTKF-proof/1", claim, data["steps"], [result[u].proof for u in r.uses]])
        meta = len(canonical(data["metadata"])) if r.metadata else 0
        result[rid] = Entry(
            record=r,
            claim=claim,
            proof=proof,
            closure=frozenset(closure),
            size=len(canonical(data)) + 1,
            meta=meta,
            reason=_reason(r, data["statement"]),
        )
    return result


def _cost(entries: Dict[str, Entry], ids: Iterable[str]) -> Tuple[int, int, int]:
    id_list = list(ids)
    return (
        len(id_list),
        sum(len(entries[i].record.steps) for i in id_list),
        sum(entries[i].size for i in id_list),
    )


def _variant_cost(entries: Dict[str, Entry], e: Entry) -> Tuple[int, int, int]:
    count, steps, size = _cost(entries, e.closure)
    return steps, size, count


def _eligible(entries: Dict[str, Entry], item: Entry, policy: Policy) -> str:
    if item.reason and not (item.reason == "closed_instance" and item.claim in policy.goals):
        return item.reason
    if any(entries[i].reason == "open_obligation" for i in item.closure):
        return "open_dependency"
    if any(entries[i].meta > policy.metadata_bytes for i in item.closure):
        return "metadata_budget"
    if policy.goals and item.claim not in policy.goals:
        return "outside_goals"
    return ""


def select(
    entries: Dict[str, Entry],
    policy: Policy,
) -> Tuple[List[KnowledgeRecord], Dict[str, str], Dict[str, str]]:
    """Select cheapest unique proofs in topological/source order within Policy budgets."""
    groups: Dict[str, List[Entry]] = collections.defaultdict(list)
    reasons: Dict[str, str] = {}
    representatives: Dict[str, str] = {}
    for rid, item in entries.items():
        reason = _eligible(entries, item, policy)
        if reason:
            reasons[rid] = reason
            continue
        if item.proof in representatives:
            reasons[rid] = "duplicate"
        else:
            representatives[item.proof] = rid
            groups[item.claim].append(item)

    kept: set[str] = set()
    winners: Dict[str, str] = {}
    for claim, variants in groups.items():
        variants.sort(key=lambda e: _variant_cost(entries, e))
        for candidate in variants:
            rid = candidate.record.record_id
            if claim in winners:
                reasons[rid] = "alternate_proof"
                continue
            proposed = kept | candidate.closure
            count, steps, size = _cost(entries, proposed)
            if count > policy.max_records:
                reasons[rid] = "record_budget"
            elif steps > policy.max_steps:
                reasons[rid] = "step_budget"
            elif size > policy.context_bytes:
                reasons[rid] = "context_budget"
            else:
                winners[claim] = rid
                kept = proposed
                reasons[rid] = "selected"

    missing = set(policy.goals) - winners.keys()
    if missing:
        raise ValueError("Required claims unavailable under this policy: " + ", ".join(sorted(missing)))
    for rid in kept:
        if reasons[rid] != "selected":
            reasons[rid] = "dependency"
    return [e.record for rid, e in entries.items() if rid in kept], reasons, winners


def label_test(doc: core.TKFDocument) -> Dict[str, int]:
    """Deterministic LIDX binary-search vs NODE linear-scan probe benchmark (duplicate-label safe)."""
    lsids, lnids = core.build_label_index(doc.nodes)
    n = len(lsids)
    total = 0
    peak = 0
    for idx in range(n):
        target_sid = lsids[idx]
        low, high, probes = 0, n - 1, 0
        while low <= high:
            mid = (low + high) // 2
            probes += 1
            if lsids[mid] == target_sid:
                break
            if lsids[mid] < target_sid:
                low = mid + 1
            else:
                high = mid - 1
        else:
            raise core.TKFSecurityError("Missing label in LIDX")
        total += probes
        if probes > peak:
            peak = probes
    # Linear scan stops at the first NODE matching each target label_sym_id
    first_node_by_sid: Dict[int, int] = {}
    for nd in doc.nodes:
        if nd.label_sym_id != core.NONE_U32 and nd.label_sym_id not in first_node_by_sid:
            first_node_by_sid[nd.label_sym_id] = nd.node_id
    scan_probes = sum(first_node_by_sid[sid] + 1 for sid in lsids)
    return {
        "labels": n,
        "index_probes": total,
        "index_max": peak,
        "scan_probes": scan_probes,
    }


def manifest(doc: core.TKFDocument, *, strict_active: bool = True) -> Dict[str, Any]:
    """Recompute intrinsic KOBJ projection metrics directly from a verified TKFDocument."""
    entries = index(doc)
    used = {u for e in entries.values() for u in e.record.uses}
    roots = [e for rid, e in entries.items() if rid not in used]
    if strict_active:
        if any(e.reason in {"reflexive", "support_only"} for e in roots):
            raise core.TKFSecurityError("An active root must carry a non-reflexive proof")
        if len({e.claim for e in roots}) != len(roots):
            raise core.TKFSecurityError("Repetition among independent active roots")
        if any(e.meta > MAX_META or e.reason == "open_obligation" for e in entries.values()):
            raise core.TKFSecurityError("Unresolved obligation or metadata over the active profile limit")
    claims = {e.claim for e in entries.values() if e.record.kind in PROVEN}
    count, steps, size = _cost(entries, entries)
    assert doc.verified_kb is not None
    return {
        "schema": FORMAT,
        "kb_sha256": doc.verified_kb.kb_sha256,
        "distinct_proved_claims": len(claims),
        "claims_sha256": key(sorted(claims)),
        "different_proofs": len({e.proof for e in entries.values() if e.record.kind in PROVEN}),
        "records": count,
        "root_records": len(roots),
        "proof_steps": steps,
        "context_jsonl_bytes": size,
        "max_metadata_per_record": MAX_META,
        "metadata_bytes": sum(e.meta for e in entries.values()),
        "mdl": doc.verified_kb.total_mdl_cost,
        "kinds": dict(sorted(collections.Counter(e.record.kind for e in entries.values()).items())),
        "scope": "Formal KOBJ projection on native 20-section v1-rc1. Counts include dependencies.",
    }


def publish(
    raw: bytes,
    policy: Policy = Policy(),
    *,
    baseline: Optional[bytes] = None,
    want: Sequence[str] = (),
) -> Tuple[bytes, Dict[str, Any]]:
    """Build a native 20-section v1-rc1 projected container and deterministic detached receipt."""
    src = core.decode_tkf(raw)
    entries = index(src)
    records, reasons, winners = select(entries, policy)
    out = core.with_epistemic_payload(src, records)
    if len(out) > policy.file_bytes:
        raise ValueError(f"Output needs {len(out)} bytes, file budget is {policy.file_bytes}")
    checked = core.decode_tkf(out)
    assert checked.verified_kb is not None
    expected = {r.record_id: r.record_sha256() for r in records}
    if expected != dict(checked.verified_kb.record_digests):
        raise core.TKFSecurityError("Selected record digest changed during re-encoding")
    growth = manifest(checked, strict_active=True)

    review = [
        {"id": rid, "reason": reasons[rid], "claim": entry.claim}
        for rid, entry in entries.items()
        if reasons[rid] not in {"selected", "dependency", "duplicate"}
    ]
    ledger = [[rid, e.claim, e.proof, reasons[rid]] for rid, e in entries.items()]
    receipt: Dict[str, Any] = {
        "schema": RECEIPT_SCHEMA,
        "policy": dataclasses.asdict(policy),
        "source_sha256": sha(raw),
        "output_sha256": sha(out),
        "decisions_sha256": key(ledger),
        "source_bytes": len(raw),
        "output_bytes": len(out),
        "file_bytes_saved": len(raw) - len(out),
        "source_records": len(entries),
        "source_context_bytes": sum(e.size for e in entries.values()),
        "source_steps": sum(len(e.record.steps) for e in entries.values()),
        "decisions": dict(sorted(collections.Counter(reasons.values()).items())),
        "selected_claims": len(winners),
        "required_goals_met": len(policy.goals),
        "active": growth,
        "review": review[: policy.review_limit],
        "review_omitted": max(0, len(review) - policy.review_limit),
    }
    if baseline is not None:
        change = compare(baseline, out, want)
        if change["decision"] not in {"LOWER_COST", "NEW_GOAL_MET"}:
            raise ValueError(f"No publication: {change['decision']}. Inspect with gain compare.")
        receipt["change"] = change
    elif want:
        raise ValueError("--want requires --baseline")
    return out, receipt


def replay(
    raw: bytes,
    output: bytes,
    receipt: bytes,
    policy: Policy = Policy(),
    *,
    baseline: Optional[bytes] = None,
    want: Sequence[str] = (),
) -> Dict[str, Any]:
    """Independently replay a projection from source + receiver-supplied Policy and compare exact bytes."""
    expected, details = publish(raw, policy, baseline=baseline, want=want)
    if output != expected or receipt != canonical(details) + b"\n":
        raise ValueError("Receipt, policy, source, or derived bytes differ")
    return {
        "status": "REPLAYED",
        "source_sha256": sha(raw),
        "output_sha256": sha(output),
        "decisions_sha256": details["decisions_sha256"],
    }


def context(raw: bytes, policy: Policy = Policy()) -> bytes:
    """Emit verified selected KOBJ records as bounded canonical ASCII JSONL."""
    doc = core.decode_tkf(raw)
    entries = index(doc)
    records, _, _ = select(entries, policy)
    body = b"".join(canonical(r.to_dict()) + b"\n" for r in records)
    if len(body) > policy.context_bytes:
        raise ValueError("Context byte budget violated")
    return body


def rows(
    raw: bytes,
    include_review: bool = False,
    *,
    policy: Optional[Policy] = None,
) -> Iterable[Dict[str, Any]]:
    """Yield scoped claim/proof/document rows for gain_catalog.group()."""
    doc = core.decode_tkf(raw)
    entries = index(doc)
    document = sha(raw)
    eff_policy = (
        Policy(
            max_records=core.MAX_KOBJS,
            max_steps=core.MAX_CERTS,
            context_bytes=core.MAX_FILE_BYTES,
        )
        if policy is None
        else policy
    )
    _, _, winners = select(entries, eff_policy)
    for rid, item in entries.items():
        if item.record.kind not in PROVEN:
            continue
        if not include_review and item.claim not in winners:
            continue
        _, steps, size = _cost(entries, item.closure)
        yield {
            "claim": item.claim,
            "proof": item.proof,
            "document": document,
            "record": rid,
            "cost_bytes": size,
            "steps": steps,
        }


def compare(old: bytes, new: bytes, goals: Sequence[str] = ()) -> Dict[str, Any]:
    """Conservative publication diff gate between two native 20-section v1-rc1 containers."""
    required = set(Policy(goals=tuple(goals)).goals)

    def _state(raw: bytes) -> Tuple[core.TKFDocument, set[str], Tuple[int, bool, Dict[str, str]], Tuple[int, int, int]]:
        doc = core.decode_tkf(raw)
        entries = index(doc)
        claims = {
            e.claim
            for e in entries.values()
            if e.record.kind in PROVEN or e.record.kind == "OPERATOR_DEF"
        }
        non_epistemic = {
            tag: h for tag, h in doc.section_digests.items() if tag not in {"KOBJ", "CERT", "OPDF"}
        }
        _, steps, ctx_bytes = _cost(entries, entries)
        return doc, claims, (doc.profile, doc.embed_boot, non_epistemic), (len(raw), steps, ctx_bytes)

    _, before, base_old, a = _state(old)
    new_doc, after, base_new, b = _state(new)
    new_active_ok = True
    try:
        manifest(new_doc, strict_active=True)
    except core.TKFSecurityError:
        new_active_ok = False

    lost = before - after
    added = after - before
    useful = added & required
    names = ("file_bytes", "steps", "context_bytes")
    delta = {name: v - u for name, u, v in zip(names, a, b)}

    if old == new:
        if not new_active_ok:
            status = "REVIEW_ACTIVE_PROFILE"
        else:
            status = "NO_CHANGE" if required <= after else "MISSING_GOAL"
    elif base_old != base_new:
        status = "REVIEW_SOURCE"
    elif not new_active_ok:
        status = "REVIEW_ACTIVE_PROFILE"
    elif lost:
        status = "REVIEW_LOSS"
    elif required - after:
        status = "MISSING_GOAL"
    elif added - required:
        status = "REVIEW_UNREQUESTED"
    elif useful:
        status = "NEW_GOAL_MET"
    elif all(x <= 0 for x in delta.values()) and any(x < 0 for x in delta.values()):
        status = "LOWER_COST"
    else:
        status = "NO_CLEAR_GAIN"

    return {
        "decision": status,
        "old_sha256": sha(old),
        "new_sha256": sha(new),
        "retained": len(before & after),
        "new_claims": len(added),
        "new_goals_met": len(useful),
        "missing_goals": sorted(required - after),
        "lost_claims": sorted(lost),
        "new_unrequested": sorted(added - required),
        "cost_delta": delta,
    }
