"""Bounded reversible exploration trials on native 20-section NAGI-TKF v1-rc1 containers.

Keeps ONE unified 20-section NAGI-TKF v1-rc1 binary container (verifiable by core.decode_tkf,
MmapTKF, .ntkp packs, and the clean-room Rust verifier) for the active knowledge state, paired
with a deterministic, replay-verified canonical ASCII JSON trial ledger (NTKF-TRIAL-LEDGER/1)
recording EXPL parameters, HYP conditional evidence, and a hash-chained HIST event log.
"""

from __future__ import annotations

import dataclasses
from typing import Any, Dict, List, Optional, Sequence, Tuple

from . import core
from . import epistemic_kernel as ek
from . import expl_agent as agent
from . import expl_algebra as alg
from . import gain
from . import hypothesis
from .gain import canonical, key, sha

TRIAL_LEDGER_SCHEMA = "NTKF-TRIAL-LEDGER/1"
MAX_LEDGER_BYTES = 524_288
MAX_PARENT_RECORDS = 128
RESERVED_PREFIXES = ("sol:pilot_", "sol:trial_", "opdef:expl_")

DEFAULT_HYPOTHESES: List[Dict[str, Any]] = [
    {"id": "payoff_" + f, "assumptions": [["last", "==", 1]], "claim": ["net_" + f, ">", 0]}
    for f in agent.ACTIONS
] + [
    {"id": "one_hit", "assumptions": [["hits", "==", 1]], "claim": ["net", ">", 0]},
    {"id": "two_hits", "assumptions": [["hits", ">=", 2]], "claim": ["net", ">", 0]},
]
_PARAM_KEYS = frozenset({"past", "future", "salt", "budget", "margin", "grace", "policy", "guards"})
_OBS_FIELDS = (
    "step",
    "last",
    "family",
    "net",
    "hits",
    "spent",
    "baseline",
    "margin",
    "hits_D",
    "hits_M",
    "net_D",
    "net_M",
)


def _lines(records: Sequence[ek.KnowledgeRecord]) -> bytes:
    return b"".join(agent.line(r) for r in records)


def _parent_bytes(active_doc: core.TKFDocument, ids: Any) -> bytes:
    if (
        type(ids) is not list
        or len(ids) > MAX_PARENT_RECORDS
        or any(type(rid) is not str for rid in ids)
        or len(set(ids)) != len(ids)
    ):
        raise ValueError("Invalid parent record ID list")
    assert active_doc.verified_kb is not None
    records = active_doc.verified_kb.records
    if not set(ids) <= records.keys():
        raise ValueError("Parent record IDs missing from active container")
    return core.with_epistemic_payload(active_doc, tuple(records[r] for r in ids))


def _validate_guards(guards: Any) -> List[Dict[str, Any]]:
    if type(guards) is not list:
        raise ValueError("guards must be a list of conditional hypotheses")
    tests = DEFAULT_HYPOTHESES + guards
    hypothesis.evaluate(tests, [dict.fromkeys(_OBS_FIELDS, 0)])
    return tests


@dataclasses.dataclass(frozen=True)
class Trial:
    active_ntkf: bytes
    ledger_bytes: bytes
    doc: core.TKFDocument
    origin: bytes
    common: Tuple[ek.KnowledgeRecord, ...]
    inline: Tuple[ek.KnowledgeRecord, ...]
    sent: Tuple[ek.KnowledgeRecord, ...]
    expl: Dict[str, Any]
    hyp: Dict[str, Any]
    hist: Dict[str, Any]
    gain_manifest: Dict[str, Any]

    def summary(self) -> Dict[str, Any]:
        return {
            "status": "VERIFIED",
            "schema": TRIAL_LEDGER_SCHEMA,
            "version": f"1.{core.MINOR_VERSION} (v1-rc1)",
            "active_bytes": len(self.active_ntkf),
            "active_sha256": sha(self.active_ntkf),
            "active_root_merkle_sha256": self.doc.root_merkle_sha256.hex(),
            "ledger_bytes": len(self.ledger_bytes),
            "ledger_sha256": sha(self.ledger_bytes),
            "origin_sha256": sha(self.origin),
            "embed_boot": self.doc.embed_boot,
            "canonical_roundtrip_bit_exact": True,
            "tip": self.hist["tip"],
            "decision_sha256": self.expl["decision_sha256"],
            "policy": self.expl["plan"]["policy"],
            "choice": self.expl["plan"]["choice"],
            "outcome": self.expl["outcome"],
            "gain": self.gain_manifest,
            "hypotheses": {h["id"]: h["status"] for h in self.hyp["tests"]},
        }

    def streams(self) -> Tuple[bytes, bytes, bytes]:
        return (_lines(self.common), _lines(self.inline), _lines(self.sent))

    def fallback(self, step: Optional[int] = None) -> bytes:
        """Rebuild a native 20-section v1-rc1 checkpoint with observations, without the trial operator."""
        eff_step = len(self.inline) if step is None else step
        agent.check_int(eff_step, 0, len(self.inline), "step")
        return core.with_epistemic_payload(self.doc, (*self.common, *self.inline[:eff_step]))


def precommit(
    origin: bytes,
    *,
    past: str,
    horizon: int,
    salt: int = 0,
    budget: int = 1024,
    margin: int = 128,
    grace: Optional[int] = None,
    policy: str = "patient",
    guards: Optional[List[Dict[str, Any]]] = None,
) -> Dict[str, Any]:
    """Compute a pinnable decision_sha256 strictly before any future stream is observed."""
    tests = _validate_guards([] if guards is None else guards)
    plan_obj = agent.plan(
        past,
        horizon,
        salt=salt,
        budget=budget,
        margin=margin,
        grace=grace,
        policy=policy,
    )
    parent = core.decode_tkf(origin)
    ids = [r.record_id for r in parent.knowledge_records]
    if len(ids) > MAX_PARENT_RECORDS:
        raise ValueError(f"Parent has {len(ids)} records, exceeding limit {MAX_PARENT_RECORDS}")
    if any(r.startswith(RESERVED_PREFIXES) for r in ids):
        raise ValueError("Parent already uses reserved trial IDs; restore the original parent first")
    if _parent_bytes(parent, ids) != origin:
        raise ValueError("Only canonical reversible 20-section v1-rc1 parents are accepted")
    gain.manifest(parent, strict_active=True)

    # Fail closed before committing decision_sha256 if parent root claims collide with calibration pilots
    pilot_recs = alg.pilots()
    if any(r.record_id in set(ids) for r in pilot_recs):
        raise ValueError("Parent record IDs collide with calibration pilots")
    parent_with_pilots = core.decode_tkf(core.with_epistemic_payload(parent, (*parent.knowledge_records, *pilot_recs)))
    gain.manifest(parent_with_pilots, strict_active=True)

    parent_info = {
        "version": f"1.{core.MINOR_VERSION}",
        "embed_boot": parent.embed_boot,
        "ids": ids,
        "sha256": sha(origin),
    }
    return {
        "plan": plan_obj,
        "parent": parent_info,
        "decision_sha256": key({"parent": parent_info, "plan": plan_obj, "tests": tests}),
    }


def run(
    origin: bytes,
    *,
    past: str,
    future: str,
    salt: int = 0,
    budget: int = 1024,
    margin: int = 128,
    grace: Optional[int] = None,
    policy: str = "patient",
    guards: Optional[List[Dict[str, Any]]] = None,
) -> Trial:
    """Execute a bounded reversible trial on a native 20-section v1-rc1 container."""
    agent.check_stream(future, agent.MAX_HORIZON)
    eff_guards = [] if guards is None else guards
    tests = _validate_guards(eff_guards)
    pin = precommit(
        origin,
        past=past,
        horizon=len(future),
        salt=salt,
        budget=budget,
        margin=margin,
        grace=grace,
        policy=policy,
        guards=eff_guards,
    )
    plan_obj = pin["plan"]
    parent_info = pin["parent"]
    eff_grace = plan_obj["grace"]
    ids = parent_info["ids"]
    parent = core.decode_tkf(origin)
    params = {
        "past": past,
        "future": future,
        "salt": salt,
        "budget": budget,
        "margin": margin,
        "grace": eff_grace,
        "policy": policy,
        "guards": eff_guards,
    }
    decision_hash = pin["decision_sha256"]
    common = (
        *parent.knowledge_records,
        *alg.pilots(),
        *(alg.task(f, i, salt) for i, f in enumerate(past)),
    )
    ek.verify_knowledge_base(common)
    ops = {f: alg.learn(f) for f in agent.ACTIONS}
    choice = plan_obj["choice"]
    selected = ops.get(choice)
    sent: List[ek.KnowledgeRecord] = [] if selected is None else [selected]
    fee = len(_lines(sent))
    state = "OPEN" if selected is not None else "INLINE"
    events: List[Dict[str, Any]] = []
    tip = decision_hash

    def _log(kind: str, step: int, **data: Any) -> None:
        nonlocal tip
        event = {"parent": tip, "seq": len(events), "kind": kind, "step": step, **data}
        tip = key(event)
        events.append(event)

    _log(
        "INVEST" if selected is not None else "SKIP",
        0,
        action=choice,
        cost=fee,
        net=-fee,
        common_sha256=sha(_lines(common)),
    )

    inline: List[ek.KnowledgeRecord] = []
    rows: List[Dict[str, int]] = []
    net_cf = {f: -len(agent.line(op)) for f, op in ops.items()}
    hits_cf = {f: 0 for f in ops}
    alternatives: Dict[str, List[ek.KnowledgeRecord]] = {f: [op] for f, op in ops.items()}
    paid = fee
    reference = 0
    hits = 0
    net = -fee
    first_positive: Optional[int] = None
    exit_step: Optional[int] = None
    reason = "no_investment" if selected is None else "pending"

    for step, family in enumerate(future, 1):
        i = len(past) + step - 1
        plain = alg.task(family, i, salt)
        size = len(agent.line(plain))
        inline.append(plain)
        reference += size
        actual = plain
        for f, op in ops.items():
            alt = plain
            if family == f:
                alt = alg.task(f, i, salt, op)
                if alt.statement["rhs"] != plain.statement["rhs"] or alt.record_id != plain.record_id:
                    raise ValueError("Macro-compressed task result disagreed with inline task")
                hits_cf[f] += 1
                net_cf[f] += size - len(agent.line(alt))
                if choice == f and state == "OPEN" and len(agent.line(alt)) < size:
                    actual = alt
                    hits += 1
            alternatives[f].append(alt)
        sent.append(actual)
        charge = len(agent.line(actual))
        paid += charge
        net = reference - paid
        if net < -budget:
            raise ValueError("Trial exceeded risk budget")
        if net > 0 and first_positive is None:
            first_positive = step
        row = {
            "step": step,
            "last": int(step == len(future)),
            "family": "PDM".index(family),
            "net": net,
            "hits": hits,
            "spent": paid,
            "baseline": reference,
            "margin": margin,
            "hits_D": hits_cf["D"],
            "hits_M": hits_cf["M"],
            "net_D": net_cf["D"],
            "net_M": net_cf["M"],
        }
        rows.append(row)
        _log(
            "TASK",
            step,
            family=family,
            cost=charge,
            inline=size,
            net=net,
            used_macro=(actual is not plain),
            record_sha256=actual.record_sha256(),
            answer_sha256=key(plain.statement["rhs"]),
        )
        if state == "OPEN":
            state = agent.stop(step, hits, net, len(future), margin, eff_grace)
            if state == "COMMIT":
                evidence = hypothesis.evaluate(tests, rows)
                if any(h["status"] != "SUPPORTED" for h in evidence[len(DEFAULT_HYPOTHESES) :]):
                    state = "ROLLBACK"
                    reason = "guard_failed_or_untested"
                else:
                    reason = "verified_payoff"
            elif state == "ROLLBACK":
                reason = "no_hits" if hits == 0 else "insufficient_payoff"
            if state != "OPEN":
                exit_step = step
                _log(state, step, reason=reason, hits=hits, net=net)

    # Verify EVERY counterfactual branch mathematically, even rolled-back or unselected ones
    for branch in (inline, sent, *alternatives.values()):
        ek.verify_knowledge_base((*common, *branch))
    if reference != len(_lines(inline)) or paid != len(_lines(sent)):
        raise ValueError("Transmission byte ledger mismatch")

    active_records = sent if state == "COMMIT" else inline
    active_ntkf = core.with_epistemic_payload(parent, (*common, *active_records))
    doc = core.decode_tkf(active_ntkf)
    if _parent_bytes(doc, ids) != origin:
        raise ValueError("Parent container was not preserved reversibly")
    growth = gain.manifest(doc, strict_active=True)
    if growth["context_jsonl_bytes"] != len(_lines(common)) + len(_lines(active_records)):
        raise ValueError("Active projection context size mismatch")

    outcome = {
        "decision": state,
        "reason": reason,
        "exit_step": exit_step,
        "fee": fee,
        "first_positive": first_positive,
        "hits": hits,
        "task_count": len(future),
        "common_bytes": len(_lines(common)),
        "inline_bytes": reference,
        "sent_bytes": paid,
        "net": net,
        "retained_net": reference - len(_lines(active_records)),
        "answers_sha256": key([r.statement["rhs"] for r in inline]),
    }
    expl_obj = {
        "schema": "NTKF-EXPL/1",
        "parent": parent_info,
        "params": params,
        "plan": plan_obj,
        "decision_sha256": decision_hash,
        "outcome": outcome,
    }
    hyp_obj = {
        "schema": "NTKF-HYP/1",
        "observations": rows,
        "tests": hypothesis.evaluate(tests, rows),
        "candidates": {f: op.operator_def.to_dict() for f, op in ops.items() if op.operator_def is not None},
    }
    _log(
        "CLOSE",
        len(future),
        active_ntkf_sha256=sha(active_ntkf),
        active_root_merkle_sha256=doc.root_merkle_sha256.hex(),
        evidence_sha256=key(hyp_obj),
        outcome_sha256=key(outcome),
    )
    hist_obj = {"schema": "NTKF-HIST/1", "anchor": decision_hash, "events": events, "tip": tip}
    ledger_obj = {
        "schema": TRIAL_LEDGER_SCHEMA,
        "active_ntkf_sha256": sha(active_ntkf),
        "active_root_merkle_sha256": doc.root_merkle_sha256.hex(),
        "gain": growth,
        "expl": expl_obj,
        "hyp": hyp_obj,
        "hist": hist_obj,
    }
    ledger_bytes = canonical(ledger_obj) + b"\n"
    if len(ledger_bytes) > MAX_LEDGER_BYTES:
        raise ValueError(f"Trial ledger exceeds MAX_LEDGER_BYTES ({len(ledger_bytes)} > {MAX_LEDGER_BYTES})")
    return Trial(
        active_ntkf=active_ntkf,
        ledger_bytes=ledger_bytes,
        doc=doc,
        origin=origin,
        common=tuple(common),
        inline=tuple(inline),
        sent=tuple(sent),
        expl=expl_obj,
        hyp=hyp_obj,
        hist=hist_obj,
        gain_manifest=growth,
    )


def replay(
    active_ntkf: bytes,
    ledger_bytes: bytes,
    *,
    expect_tip: Optional[str] = None,
    expect_decision: Optional[str] = None,
) -> Trial:
    """Re-verify active_ntkf and replay the entire trial ledger from scratch, checking every byte."""
    if not ledger_bytes.endswith(b"\n") or len(ledger_bytes) > MAX_LEDGER_BYTES:
        raise ValueError("Trial ledger must be newline-terminated and within MAX_LEDGER_BYTES")
    obj = gain.parse_canonical_json(ledger_bytes[:-1], "NTKF-TRIAL-LEDGER/1")
    if type(obj) is not dict or obj.get("schema") != TRIAL_LEDGER_SCHEMA:
        raise ValueError("Invalid trial ledger schema")
    expl_obj = obj.get("expl")
    if type(expl_obj) is not dict or expl_obj.get("schema") != "NTKF-EXPL/1":
        raise ValueError("Invalid EXPL object inside trial ledger")
    parent_info = expl_obj.get("parent")
    params = expl_obj.get("params")
    if type(parent_info) is not dict or type(params) is not dict or set(params.keys()) != _PARAM_KEYS:
        raise ValueError("Malformed parent or params inside trial ledger")

    active_doc = core.decode_tkf(active_ntkf)
    origin = _parent_bytes(active_doc, parent_info.get("ids"))
    if sha(origin) != parent_info.get("sha256"):
        raise ValueError("Reconstructed parent digest disagrees with trial ledger")
    trial = run(origin, **params)
    if trial.active_ntkf != active_ntkf or trial.ledger_bytes != ledger_bytes:
        raise core.TKFSecurityError("Trial container or ledger differs from deterministic semantic replay")
    if expect_tip is not None and expect_tip != trial.hist["tip"]:
        raise ValueError("History tip differs from pinned --expect-tip")
    if expect_decision is not None and expect_decision != trial.expl["decision_sha256"]:
        raise ValueError("Decision digest differs from pinned --expect-decision")
    return trial


def _normalize_lhs_for_stream_check(expr: ek.Expr, op_defs: Dict[str, ek.OperatorDef]) -> ek.Expr:
    """Iteratively expand MACRO_SCHEMA calls and subst nodes (fuel-bounded) for problem-equivalence checks."""
    ek.validate_expr(expr, allow_holes=False)
    fuel = [ek.MAX_OP_EXPAND_FUEL]

    def _step(node: ek.Expr) -> ek.Expr:
        stack: List[Tuple[str, Any]] = [("visit", node)]
        results: List[ek.Expr] = []
        while stack:
            tag, payload = stack.pop()
            if tag == "visit":
                op = payload["op"]
                if op in ("const", "var"):
                    results.append(payload)
                elif op in ("add", "sub", "mul", "div"):
                    stack.append(("build_bin", op))
                    stack.append(("visit", payload["args"][1]))
                    stack.append(("visit", payload["args"][0]))
                elif op == "pow":
                    stack.append(("build_pow", payload["exp"]))
                    stack.append(("visit", payload["base"]))
                elif op == "lim":
                    stack.append(("build_lim", payload["var"]))
                    stack.append(("visit", payload["body"]))
                    stack.append(("visit", payload["target"]))
                elif op == "subst":
                    if fuel[0] <= 0:
                        raise ValueError("Stream LHS expansion exceeded MAX_OP_EXPAND_FUEL")
                    fuel[0] -= 1
                    reduced = ek.subst_expr(payload["body"], payload["var"], payload["repl"])
                    ek.validate_expr(reduced, allow_holes=False)
                    stack.append(("visit", reduced))
                elif op == "call":
                    op_id = payload["name"]
                    opd = op_defs.get(op_id)
                    if opd is None or opd.kind != "MACRO_SCHEMA" or opd.body is None:
                        raise ValueError(f"Unsupported non-macro call in stream LHS: {op_id!r}")
                    if len(payload["args"]) != len(opd.params):
                        raise ValueError(f"Arity mismatch expanding {op_id!r} in stream LHS")
                    if fuel[0] <= 0:
                        raise ValueError("Stream LHS expansion exceeded MAX_OP_EXPAND_FUEL")
                    fuel[0] -= 1
                    expanded = ek.instantiate_holes(opd.body, payload["args"])
                    ek.validate_expr(expanded, allow_holes=False)
                    stack.append(("visit", expanded))
                else:
                    raise ValueError(f"Unsupported Expr op in stream LHS: {op!r}")
            elif tag == "build_bin":
                rhs = results.pop()
                lhs = results.pop()
                results.append({"op": payload, "args": [lhs, rhs]})
            elif tag == "build_pow":
                base = results.pop()
                results.append({"op": "pow", "base": base, "exp": payload})
            elif tag == "build_lim":
                body = results.pop()
                target = results.pop()
                results.append({"op": "lim", "var": payload, "target": target, "body": body})
        assert len(results) == 1
        ek.validate_expr(results[0], allow_holes=False)
        return results[0]

    return ek.debruijn_canonical(_step(expr))


def verify_streams(common_raw: bytes, inline_raw: bytes, sent_raw: bytes) -> Dict[str, Any]:
    """Independently verify exported (common, inline, sent) canonical JSONL streams using only epistemic_kernel."""
    def _parse_jsonl(raw: bytes, label: str) -> List[ek.KnowledgeRecord]:
        if raw and not raw.endswith(b"\n"):
            raise ValueError(f"{label}: JSONL stream must end with LF")
        if b"\r" in raw:
            raise ValueError(f"{label}: CRLF rejected in canonical JSONL")
        recs: List[ek.KnowledgeRecord] = []
        for idx, line_bytes in enumerate(raw.splitlines()):
            obj = gain.parse_canonical_json(line_bytes, f"{label}[{idx}]")
            if type(obj) is not dict:
                raise ValueError(f"{label}[{idx}]: expected JSON object")
            recs.append(ek.KnowledgeRecord.from_dict(obj))
        return recs

    common = _parse_jsonl(common_raw, "common")
    inline = _parse_jsonl(inline_raw, "inline")
    sent = _parse_jsonl(sent_raw, "sent")
    if not all(r.kind == "SOLUTION" for r in inline):
        raise ValueError("Inline stream must contain only SOLUTION records")
    seen_solution = False
    for r in sent:
        if r.kind == "OPERATOR_DEF":
            if seen_solution:
                raise ValueError("Sent stream OPERATOR_DEF records must precede SOLUTION records")
        elif r.kind == "SOLUTION":
            seen_solution = True
        else:
            raise ValueError(f"Sent stream forbids record kind {r.kind!r}")

    vkb_inline = ek.verify_knowledge_base((*common, *inline))
    vkb_sent = ek.verify_knowledge_base((*common, *sent))

    sent_solutions = [r for r in sent if r.kind == "SOLUTION"]
    if len(sent_solutions) != len(inline):
        raise ValueError("Inline and sent streams have different solution counts")

    fee = sum(len(canonical(r.to_dict())) + 1 for r in sent if r.kind == "OPERATOR_DEF")
    running_inline = 0
    running_sent = fee
    first_positive: Optional[int] = None
    for idx, (ref, act) in enumerate(zip(inline, sent_solutions), 1):
        ref_st = ref.to_dict()["statement"]
        act_st = act.to_dict()["statement"]
        if ref.record_id != act.record_id:
            raise ValueError(f"Stream record_id mismatch at solution {idx}: {ref.record_id!r} != {act.record_id!r}")
        if ref.assumptions != act.assumptions:
            raise ValueError(f"Stream assumptions mismatch at solution {idx}: {ref.record_id!r}")
        if "lhs" not in ref_st or "rhs" not in ref_st:
            raise ValueError(f"Inline solution {ref.record_id!r} missing lhs/rhs")
        if "lhs" not in act_st or "rhs" not in act_st:
            raise ValueError(f"Sent solution {act.record_id!r} missing lhs/rhs")
        if ref_st.get("family") != act_st.get("family"):
            raise ValueError(f"Stream family mismatch at solution {idx}: {ref.record_id!r}")
        if canonical(ref_st["rhs"]) != canonical(act_st["rhs"]):
            raise ValueError(f"Stream rhs mismatch at solution {idx}: {ref.record_id!r}")
        ref_lhs_db = _normalize_lhs_for_stream_check(ref_st["lhs"], vkb_inline.op_defs)
        act_lhs_db = _normalize_lhs_for_stream_check(act_st["lhs"], vkb_sent.op_defs)
        if canonical(act_lhs_db) != canonical(ref_lhs_db):
            raise ValueError(f"Stream lhs problem equivalence mismatch at solution {idx}: {ref.record_id!r}")

        running_inline += len(canonical(ref.to_dict())) + 1
        running_sent += len(canonical(act.to_dict())) + 1
        if running_inline - running_sent > 0 and first_positive is None:
            first_positive = idx

    if running_inline != len(inline_raw) or running_sent != len(sent_raw):
        raise ValueError("Stream byte accounting mismatch against raw JSONL lengths")

    return {
        "status": "VERIFIED",
        "common_bytes": len(common_raw),
        "inline_bytes": len(inline_raw),
        "sent_bytes": len(sent_raw),
        "saved_bytes": len(inline_raw) - len(sent_raw),
        "solutions": len(inline),
        "first_positive": first_positive,
    }
