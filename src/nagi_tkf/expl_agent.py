"""Pre-stream decision planner, horizon stopping rule, and sunk-cost idle review.

This module has zero access to future task streams. Decisions are committed solely
from observed past tasks, calibration pilots, budget, margin, grace, and policy.
"""

from __future__ import annotations

from typing import Any, Dict, Optional

from . import expl_algebra as alg
from .gain import canonical, key

ACTIONS = ("D", "M")
POLICIES = ("patient", "greedy", "inline", *ACTIONS)
MAX_PAST = 16
MAX_HORIZON = 32


def line(record: Any) -> bytes:
    """Return canonical ASCII JSONL byte line (including trailing LF) for one KnowledgeRecord."""
    return canonical(record.to_dict()) + b"\n"


def check_int(n: Any, lo: int, hi: int, name: str = "value") -> int:
    if type(n) is not int or not (lo <= n <= hi):
        raise ValueError(f"{name} must be an integer in [{lo}, {hi}]")
    return n


def check_stream(stream: Any, limit: int) -> str:
    if type(stream) is not str or not (1 <= len(stream) <= limit) or (set(stream) - set("DMP")):
        raise ValueError(f"Expected 1..{limit} letters from {{D, M, P}}")
    return stream


def plan(
    past: str,
    horizon: int,
    *,
    salt: int = 0,
    budget: int = 1024,
    margin: int = 128,
    grace: Optional[int] = None,
    policy: str = "patient",
) -> Dict[str, Any]:
    """Estimate single-step (greedy) or full-horizon (patient) byte savings from past frequencies."""
    check_stream(past, MAX_PAST)
    check_int(horizon, 1, MAX_HORIZON, "horizon")
    check_int(salt, 0, 65_535, "salt")
    check_int(budget, 0, 65_535, "budget")
    check_int(margin, 0, 65_535, "margin")
    # Initial setup fee is sunk; with a persistent receiver there is no carrying cost,
    # so waiting until horizon is the default unless the caller explicitly sets grace.
    eff_grace = horizon if grace is None else grace
    check_int(eff_grace, 1, horizon, "grace")
    if type(policy) is not str or policy not in POLICIES:
        raise ValueError(f"Invalid policy: {policy!r}")

    table: Dict[str, Dict[str, Any]] = {}
    for family in ACTIONS:
        op = alg.learn(family)
        fee = len(line(op))
        examples = [i for i, t in enumerate(past) if t == family]
        gains = [
            len(line(alg.task(family, i, salt))) - len(line(alg.task(family, i, salt, op)))
            for i in examples
        ]
        table[family] = {
            "fee": fee,
            "affordable": fee <= budget,
            "hits": len(gains),
            "past_savings": gains,
            "next_net": sum(gains) // len(past) - fee,
            "horizon_net": sum(gains) * horizon // len(past) - fee,
            "definition_sha256": key(op.to_dict()),
        }

    if policy in ACTIONS:
        if not table[policy]["affordable"]:
            raise ValueError("Requested action exceeds investment budget")
        choice = policy
    elif policy == "inline":
        choice = "inline"
    else:
        metric = "next_net" if policy == "greedy" else "horizon_net"
        eligible = [
            f for f in ACTIONS if table[f]["affordable"] and table[f][metric] > margin and horizon >= 2
        ]
        choice = max(eligible, key=lambda f: table[f][metric], default="inline")

    return {
        "past": past,
        "horizon": horizon,
        "salt": salt,
        "budget": budget,
        "margin": margin,
        "grace": eff_grace,
        "policy": policy,
        "candidates": table,
        "choice": choice,
    }


def stop(step: int, hits: int, net: int, horizon: int, margin: int, grace: int) -> str:
    """Evaluate trial stopping state strictly from the observed prefix."""
    if step == horizon:
        return "COMMIT" if (hits >= 2 and net > margin) else "ROLLBACK"
    if step >= grace and hits == 0:
        return "ROLLBACK"
    return "OPEN"


def review(decision: Dict[str, Any], prefix: str, delivery: str = "shared") -> Dict[str, Any]:
    """Evaluate keep-vs-drop at an idle checkpoint after zero hits (sunk-cost analysis)."""
    check_stream(prefix, MAX_HORIZON)
    if delivery not in ("shared", "fresh"):
        raise ValueError("delivery must be 'shared' or 'fresh'")
    if type(decision) is not dict:
        raise ValueError("decision must be a plan dict")
    choice = decision.get("choice")
    horizon = decision.get("horizon")
    grace = decision.get("grace")
    candidates = decision.get("candidates")
    if (
        type(choice) is not str
        or type(horizon) is not int
        or type(grace) is not int
        or type(candidates) is not dict
    ):
        raise ValueError("Malformed decision object for idle review")
    remaining = horizon - len(prefix)
    if choice not in ACTIONS or choice in prefix or remaining <= 0 or len(prefix) > grace:
        raise ValueError("Review requires an open, unused investment with remaining horizon")
    data = candidates.get(choice)
    if (
        type(data) is not dict
        or type(data.get("fee")) is not int
        or type(data.get("past_savings")) is not list
        or any(type(g) is not int for g in data["past_savings"])
    ):
        raise ValueError("Malformed candidate entry in decision object")
    extra_fee = 0 if delivery == "shared" else data["fee"]
    gains = data["past_savings"]
    marginal = sum(gains) - extra_fee * len(gains)
    return {
        "action": "KEEP" if (delivery == "shared" or marginal > 0) else "DROP",
        "delivery": delivery,
        "family": choice,
        "prefix": prefix,
        "remaining": remaining,
        "sunk": data["fee"],
        "extra_per_match": extra_fee,
        "sample_matches": len(gains),
        "marginal_on_sample": marginal,
        "original_plan_sha256": key(decision),
    }
