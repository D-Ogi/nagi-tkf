"""Finite conditional hypothesis engine (NTKF-HYP/1) with strict epistemic quarantine.

Each hypothesis is evaluated strictly on integer observations matching its own scope.
SUPPORTED means every applicable observation matched the claim; this module NEVER
produces a mathematical proof or promotes an empirical hypothesis into an axiom.
"""

from __future__ import annotations

import hashlib
import operator
import re
from typing import Any, Callable, Dict, List, Set, Tuple

from . import gain

MAX_INTEGER = (1 << 53) - 1
MAX_HYPOTHESES = 16
MAX_ASSUMPTIONS = 6
MAX_FIELDS = 16
MAX_OBSERVATIONS = 128

_ID_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_.:-]{0,31}")
_FIELD_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_]{0,31}")
_OPS: Dict[str, Callable[[int, int], bool]] = {
    ">": operator.gt,
    ">=": operator.ge,
    "<": operator.lt,
    "<=": operator.le,
    "==": operator.eq,
    "!=": operator.ne,
}
_KEYS = frozenset({"id", "assumptions", "claim"})


def _check_integer(value: Any) -> int:
    if type(value) is not int or not (-MAX_INTEGER <= value <= MAX_INTEGER):
        raise ValueError("HYP requires a signed integer with magnitude < 2**53")
    return value


def _check_field(name: Any) -> str:
    if type(name) is not str or _FIELD_RE.fullmatch(name) is None:
        raise ValueError("Invalid HYP field name")
    return name


def _check_predicate(raw: Any) -> List[Any]:
    if type(raw) is not list or len(raw) != 3:
        raise ValueError("Expected HYP predicate [field, operator, integer]")
    field, op, value = raw
    _check_field(field)
    if type(op) is not str or len(op) > 2 or op not in _OPS:
        raise ValueError("Unknown HYP comparison operator")
    _check_integer(value)
    return [field, op, value]


def _scope_sha256(assumptions: List[List[Any]]) -> str:
    """Canonicalize integer constraints (intervals + excluded holes) without domain enumeration."""
    intervals: Dict[str, Tuple[int, int, Set[int]]] = {}
    for field, op, n in assumptions:
        lo, hi, excluded = intervals.get(field, (-MAX_INTEGER, MAX_INTEGER, set()))
        if op in (">", ">=", "=="):
            lo = max(lo, n + int(op == ">"))
        if op in ("<", "<=", "=="):
            hi = min(hi, n - int(op == "<"))
        if op == "!=":
            excluded.add(n)
        intervals[field] = (lo, hi, excluded)

    normalized: List[List[Any]] = []
    for field, (lo, hi, excluded) in sorted(intervals.items()):
        while lo in excluded:
            lo += 1
        while hi in excluded:
            hi -= 1
        if lo > hi:
            raise ValueError(f"Contradictory HYP assumptions on field {field!r}")
        holes = sorted(v for v in excluded if lo < v < hi)
        if lo != -MAX_INTEGER or hi != MAX_INTEGER or holes:
            normalized.append([field, lo, hi, holes])

    encoded = gain.canonical(["NTKF-HYP-scope/1", normalized])
    return hashlib.sha256(encoded).hexdigest()


def _holds(predicate: List[Any], row: Dict[str, int]) -> bool:
    field, op, n = predicate
    return _OPS[op](row[field], n)


def evaluate(hypotheses: List[Dict[str, Any]], observations: List[Dict[str, int]]) -> List[Dict[str, Any]]:
    """Evaluate validated conditional hypotheses in input order without sharing assumptions."""
    if type(hypotheses) is not list or len(hypotheses) > MAX_HYPOTHESES:
        raise ValueError("Invalid HYP list or too many hypotheses")
    if type(observations) is not list or len(observations) > MAX_OBSERVATIONS:
        raise ValueError("Invalid HYP observation list or too many observations")

    fields: Set[str] | None = None
    for row in observations:
        if type(row) is not dict or not (1 <= len(row) <= MAX_FIELDS):
            raise ValueError("Invalid HYP observation row")
        for field, value in row.items():
            _check_field(field)
            _check_integer(value)
        if fields is None:
            fields = set(row)
        elif fields != row.keys():
            raise ValueError("Inconsistent HYP observation fields across rows")

    names: Set[str] = set()
    referenced: Set[str] = set()
    results: List[Dict[str, Any]] = []
    for raw in hypotheses:
        if type(raw) is not dict or len(raw) != 3 or raw.keys() != _KEYS:
            raise ValueError("Expected HYP object with exact keys {id, assumptions, claim}")
        hid = raw["id"]
        conditions = raw["assumptions"]
        if type(hid) is not str or _ID_RE.fullmatch(hid) is None or hid in names:
            raise ValueError("Invalid or duplicate HYP id")
        names.add(hid)
        if type(conditions) is not list or len(conditions) > MAX_ASSUMPTIONS:
            raise ValueError("Invalid HYP assumptions list")
        assumptions = [_check_predicate(p) for p in conditions]
        claim = _check_predicate(raw["claim"])
        referenced.update(p[0] for p in [*assumptions, claim])
        if len(referenced) > MAX_FIELDS or (fields is not None and not referenced <= fields):
            raise ValueError("HYP refers to unknown or excessive fields")
        scope = _scope_sha256(assumptions)

        support = 0
        failures = 0
        first: int | None = None
        for i, row in enumerate(observations):
            if all(_holds(p, row) for p in assumptions):
                if _holds(claim, row):
                    support += 1
                else:
                    failures += 1
                    if first is None:
                        first = i
        status = "REFUTED" if failures else ("SUPPORTED" if support else "UNTESTED")
        results.append(
            {
                "id": hid,
                "assumptions": assumptions,
                "claim": claim,
                "scope_sha256": scope,
                "status": status,
                "support": support,
                "counterexamples": failures,
                "applicable": support + failures,
                "first_counterexample": first,
            }
        )
    return results
