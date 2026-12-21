"""Domain-agnostic exact-rational structured quantities for NAGI-TKF v1-rc1.

Stores structured numerical observations and comparisons inside native KOBJ (AXIOM)
records using strictly reduced exact rationals {"num": int, "den": int} with ZERO
IEEE-754 floating-point values, preserving 100% bit-exact verification across both
Python core.py and the independent clean-room Rust verifier (verifier-rs).
"""

from __future__ import annotations

import dataclasses
import datetime
import re
from fractions import Fraction
from types import MappingProxyType
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple, Union

from . import core as tc
from . import epistemic_kernel as ek

SCHEMA_VERSION = "nagi-tkf/quantities/1"
ALLOWED_RELATIONS = frozenset({"eq", "ge", "le", "gt", "lt", "approx"})
MAX_QUANTITIES_PER_GROUP = 4096
MAX_CONDITIONS_PER_RECORD = 32
MAX_LABEL_LEN = 256
MAX_DECIMAL_PLACES = 64
MAX_DECIMAL_STR_BITS = 1024
MAX_BASE10_INT_BITS = 14000

_DEC_RE = re.compile(r"^([+-]?)([0-9]+)(?:\.([0-9]+))?\Z")
_FRAC_RE = re.compile(r"^([+-]?[0-9]+)/([1-9][0-9]*)\Z")
_KEY_RE = re.compile(r"^[A-Za-z][A-Za-z0-9_.:-]{0,63}\Z")
_DATE_RE = re.compile(r"^[0-9]{4}-[0-9]{2}-[0-9]{2}\Z")


def _clean_text(val: Any, field_name: str, *, allow_empty: bool = False, max_len: int = MAX_LABEL_LEN) -> str:
    if not isinstance(val, str):
        raise ValueError(f"{field_name} must be a string, got {type(val).__name__}")
    s = " ".join(val.split())
    if not allow_empty and not s:
        raise ValueError(f"{field_name} must be a non-empty string")
    if len(s) > max_len:
        raise ValueError(f"{field_name} exceeds max length {max_len}")
    tc.validate_symbol_text(s)
    return s


def _check_rational_bits(f: Fraction, field_name: str) -> Fraction:
    if f.numerator.bit_length() > ek.MAX_RATIONAL_BITS or f.denominator.bit_length() > ek.MAX_RATIONAL_BITS:
        raise ValueError(f"{field_name} exceeds MAX_RATIONAL_BITS ({ek.MAX_RATIONAL_BITS})")
    return f


def parse_exact_rational(raw: Any, field_name: str = "value") -> Fraction:
    """Parse an exact rational strictly without IEEE-754 floats or booleans.

    Accepts:
      - int (excluding bool)
      - decimal string: "74.52", "-12.5", "388"
      - fraction string: "7452/100", "-3/4"
      - canonical object: {"num": int, "den": int} with den > 0
    """
    if isinstance(raw, bool) or isinstance(raw, float):
        raise ValueError(f"{field_name} forbids float/bool (use exact int, decimal/fraction string, or {{num, den}})")
    if isinstance(raw, Fraction):
        return _check_rational_bits(raw, field_name)
    if isinstance(raw, int):
        if raw.bit_length() > ek.MAX_RATIONAL_BITS:
            raise ValueError(f"{field_name} exceeds MAX_RATIONAL_BITS ({ek.MAX_RATIONAL_BITS})")
        return Fraction(raw, 1)
    if isinstance(raw, str):
        if not raw or len(raw) > ek.MAX_RATIONAL_STR_LEN:
            raise ValueError(f"{field_name} string empty or exceeds {ek.MAX_RATIONAL_STR_LEN} chars")
        if raw != raw.strip():
            raise ValueError(f"{field_name} must not have leading or trailing whitespace")
        m_frac = _FRAC_RE.match(raw)
        if m_frac:
            num_i = int(m_frac.group(1))
            den_i = int(m_frac.group(2))
            if num_i.bit_length() > ek.MAX_RATIONAL_BITS or den_i.bit_length() > ek.MAX_RATIONAL_BITS:
                raise ValueError(f"{field_name} exceeds MAX_RATIONAL_BITS ({ek.MAX_RATIONAL_BITS})")
            return _check_rational_bits(Fraction(num_i, den_i), field_name)
        m_dec = _DEC_RE.match(raw)
        if m_dec:
            sign = -1 if m_dec.group(1) == "-" else 1
            whole = m_dec.group(2)
            frac = m_dec.group(3) or ""
            den_i = 10 ** len(frac)
            num_i = sign * int(whole + frac)
            if num_i.bit_length() > ek.MAX_RATIONAL_BITS or den_i.bit_length() > ek.MAX_RATIONAL_BITS:
                raise ValueError(f"{field_name} exceeds MAX_RATIONAL_BITS ({ek.MAX_RATIONAL_BITS})")
            return _check_rational_bits(Fraction(num_i, den_i), field_name)
        raise ValueError(f"{field_name} is not a valid exact decimal or fraction string: {raw!r}")
    if isinstance(raw, Mapping):
        if set(raw.keys()) != {"num", "den"}:
            raise ValueError(f"{field_name} object must have exact keys {{'num', 'den'}}, got {sorted(raw.keys())}")
        num = raw["num"]
        den = raw["den"]
        if isinstance(num, bool) or not isinstance(num, int):
            raise ValueError(f"{field_name}.num must be an integer")
        if isinstance(den, bool) or not isinstance(den, int) or den <= 0:
            raise ValueError(f"{field_name}.den must be a positive integer")
        if num.bit_length() > ek.MAX_RATIONAL_BITS or den.bit_length() > ek.MAX_RATIONAL_BITS:
            raise ValueError(f"{field_name} exceeds MAX_RATIONAL_BITS ({ek.MAX_RATIONAL_BITS})")
        return _check_rational_bits(Fraction(num, den), field_name)
    raise ValueError(f"{field_name} unsupported type: {type(raw).__name__}")


def _fits_wire_rational(f: Fraction) -> bool:
    return f.numerator.bit_length() <= ek.MAX_RATIONAL_BITS and f.denominator.bit_length() <= ek.MAX_RATIONAL_BITS


def _format_int_safe(n: int) -> str:
    if n.bit_length() <= MAX_BASE10_INT_BITS:
        return str(n)
    return hex(n)


def rational_to_wire(f: Fraction) -> Dict[str, int]:
    """Serialize a reduced Fraction as canonical zero-float JSON {'num': int, 'den': int}."""
    _check_rational_bits(f, "rational")
    return {"num": int(f.numerator), "den": int(f.denominator)}


def format_exact_quantity(f: Fraction) -> str:
    """Format a Fraction as an exact terminating decimal within bounded precision, else exact 'num/den'."""
    if f.denominator == 1:
        return _format_int_safe(f.numerator)
    if f.numerator.bit_length() > MAX_DECIMAL_STR_BITS or f.denominator.bit_length() > MAX_DECIMAL_STR_BITS:
        return f"{_format_int_safe(f.numerator)}/{_format_int_safe(f.denominator)}"
    d = f.denominator
    n2 = 0
    while d % 2 == 0:
        d //= 2
        n2 += 1
    n5 = 0
    while d % 5 == 0:
        d //= 5
        n5 += 1
    places = max(n2, n5)
    if d != 1 or places > MAX_DECIMAL_PLACES:
        return f"{_format_int_safe(f.numerator)}/{_format_int_safe(f.denominator)}"
    scale_num = abs(f.numerator) * (5 ** (places - n5)) * (2 ** (places - n2))
    digits = str(scale_num).rjust(places + 1, "0")
    sign = "-" if f.numerator < 0 else ""
    whole = digits[:-places]
    frac = digits[-places:]
    return f"{sign}{whole}.{frac}"


def _parse_conditions(raw: Any) -> Mapping[str, Union[str, int, bool]]:
    if raw is None:
        return MappingProxyType({})
    if not isinstance(raw, Mapping):
        raise ValueError("conditions must be a JSON object")
    if len(raw) > MAX_CONDITIONS_PER_RECORD:
        raise ValueError(f"conditions exceeds MAX_CONDITIONS_PER_RECORD ({MAX_CONDITIONS_PER_RECORD})")
    out: Dict[str, Union[str, int, bool]] = {}
    for k in sorted(raw.keys()):
        if not isinstance(k, str) or not _KEY_RE.match(k):
            raise ValueError(f"invalid condition key: {k!r}")
        if k == "op":
            raise ValueError("condition key 'op' is reserved by NAGI-TKF Expr AST")
        v = raw[k]
        if isinstance(v, float):
            raise ValueError(f"condition {k!r} forbids float values")
        if isinstance(v, bool):
            out[k] = v
        elif isinstance(v, int):
            if v.bit_length() > ek.MAX_RATIONAL_BITS:
                raise ValueError(f"condition {k!r} integer exceeds MAX_RATIONAL_BITS ({ek.MAX_RATIONAL_BITS})")
            out[k] = v
        elif isinstance(v, str):
            out[k] = _clean_text(v, f"conditions[{k!r}]")
        else:
            raise ValueError(f"condition {k!r} value must be str, int, or bool")
    return MappingProxyType(out)


@dataclasses.dataclass(frozen=True)
class QuantityRecord:
    """One domain-agnostic, zero-float structured numerical observation."""

    record_id: str
    node_label: str
    subject: str
    metric: str
    value: Fraction
    unit: str
    relation: str = "eq"
    conditions: Mapping[str, Union[str, int, bool]] = dataclasses.field(default_factory=lambda: MappingProxyType({}))
    uncertainty: Optional[Fraction] = None
    baseline_subject: Optional[str] = None
    baseline_value: Optional[Fraction] = None
    status: str = "MEASURED"
    date: Optional[str] = None
    evidence: Optional[str] = None

    def to_wire_dict(self) -> Dict[str, Any]:
        d: Dict[str, Any] = {
            "id": self.record_id,
            "node": self.node_label,
            "subject": self.subject,
            "metric": self.metric,
            "value": rational_to_wire(self.value),
            "unit": self.unit,
            "relation": self.relation,
            "status": self.status,
        }
        if self.conditions:
            d["conditions"] = {k: self.conditions[k] for k in sorted(self.conditions)}
        if self.uncertainty is not None:
            d["uncertainty"] = rational_to_wire(self.uncertainty)
        if self.baseline_subject is not None and self.baseline_value is not None:
            d["baseline"] = {
                "subject": self.baseline_subject,
                "value": rational_to_wire(self.baseline_value),
            }
        if self.date is not None:
            d["date"] = self.date
        if self.evidence is not None:
            d["evidence"] = self.evidence
        return d

    def to_query_dict(self) -> Dict[str, Any]:
        d: Dict[str, Any] = {
            "id": self.record_id,
            "node": self.node_label,
            "subject": self.subject,
            "metric": self.metric,
            "value": format_exact_quantity(self.value),
            "value_rational": rational_to_wire(self.value),
            "unit": self.unit,
            "relation": self.relation,
            "status": self.status,
            "conditions": dict(self.conditions),
        }
        if self.uncertainty is not None:
            d["uncertainty"] = format_exact_quantity(self.uncertainty)
        if self.baseline_subject is not None and self.baseline_value is not None:
            delta = self.value - self.baseline_value
            entry: Dict[str, Any] = {
                "subject": self.baseline_subject,
                "value": format_exact_quantity(self.baseline_value),
                "delta": format_exact_quantity(delta),
            }
            if _fits_wire_rational(delta):
                entry["delta_rational"] = rational_to_wire(delta)
            if self.baseline_value != 0:
                ratio = self.value / self.baseline_value
                if _fits_wire_rational(ratio):
                    entry["ratio_rational"] = rational_to_wire(ratio)
                pct = (delta * Fraction(100, 1)) / self.baseline_value
                entry["delta_pct"] = format_exact_quantity(round(pct, 2))
            d["baseline"] = entry
        if self.date is not None:
            d["date"] = self.date
        if self.evidence is not None:
            d["evidence"] = self.evidence
        return d

    @classmethod
    def from_raw(
        cls,
        raw: Mapping[str, Any],
        *,
        default_id: Optional[str] = None,
        default_node: Optional[str] = None,
        default_status: str = "MEASURED",
        default_date: Optional[str] = None,
        default_evidence: Optional[str] = None,
    ) -> "QuantityRecord":
        if not isinstance(raw, Mapping):
            raise ValueError("measurement record must be a JSON object")
        allowed_keys = {
            "id", "node", "subject", "metric", "value", "unit", "relation",
            "conditions", "uncertainty", "baseline", "status", "date", "evidence",
        }
        unknown = set(raw.keys()) - allowed_keys
        if unknown:
            raise ValueError(f"measurement record has unknown keys: {sorted(unknown)}")

        rec_id = _clean_text(raw.get("id", default_id), "id")
        node_lbl = _clean_text(raw.get("node", default_node), "node")
        subject = _clean_text(raw.get("subject"), "subject")
        metric = _clean_text(raw.get("metric"), "metric")
        value = parse_exact_rational(raw.get("value"), "value")
        unit = _clean_text(raw.get("unit"), "unit")
        relation = _clean_text(raw.get("relation", "eq"), "relation")
        if relation not in ALLOWED_RELATIONS:
            raise ValueError(f"relation must be one of {sorted(ALLOWED_RELATIONS)}, got {relation!r}")
        conditions = _parse_conditions(raw.get("conditions"))
        uncertainty: Optional[Fraction] = None
        if raw.get("uncertainty") is not None:
            uncertainty = parse_exact_rational(raw["uncertainty"], "uncertainty")
            if uncertainty < 0:
                raise ValueError("uncertainty must be non-negative")

        baseline_subject: Optional[str] = None
        baseline_value: Optional[Fraction] = None
        if raw.get("baseline") is not None:
            base = raw["baseline"]
            if not isinstance(base, Mapping) or set(base.keys()) != {"subject", "value"}:
                raise ValueError("baseline must be an object with exact keys {'subject', 'value'}")
            baseline_subject = _clean_text(base["subject"], "baseline.subject")
            baseline_value = parse_exact_rational(base["value"], "baseline.value")

        status = _clean_text(raw.get("status", default_status), "status")
        date_raw = raw.get("date", default_date)
        date_val: Optional[str] = None
        if date_raw is not None:
            date_val = _clean_text(date_raw, "date")
            if not _DATE_RE.match(date_val):
                raise ValueError(f"date must be YYYY-MM-DD, got {date_val!r}")
            try:
                datetime.date.fromisoformat(date_val)
            except ValueError as exc:
                raise ValueError(f"date is not a valid calendar date: {date_val!r}") from exc
        ev_raw = raw.get("evidence", default_evidence)
        ev_val = _clean_text(ev_raw, "evidence", max_len=512) if ev_raw is not None else None

        return cls(
            record_id=rec_id,
            node_label=node_lbl,
            subject=subject,
            metric=metric,
            value=value,
            unit=unit,
            relation=relation,
            conditions=conditions,
            uncertainty=uncertainty,
            baseline_subject=baseline_subject,
            baseline_value=baseline_value,
            status=status,
            date=date_val,
            evidence=ev_val,
        )


def build_quantity_kobj(
    group_id: str,
    title: str,
    records: Sequence[QuantityRecord],
) -> ek.KnowledgeRecord:
    """Package validated QuantityRecords into a deterministic zero-float KOBJ AXIOM record."""
    if not isinstance(group_id, str) or not _KEY_RE.match(group_id):
        raise ValueError(f"group_id must match {_KEY_RE.pattern}, got {group_id!r}")
    if len(records) > MAX_QUANTITIES_PER_GROUP:
        raise ValueError(f"too many quantities in group {group_id!r} ({len(records)} > {MAX_QUANTITIES_PER_GROUP})")
    sorted_recs = sorted(records, key=lambda r: (r.record_id, r.node_label, r.metric, r.subject))
    seen_ids: set[str] = set()
    wire_recs: List[Dict[str, Any]] = []
    metrics_set: set[str] = set()
    units_set: set[str] = set()
    for r in sorted_recs:
        if r.record_id in seen_ids:
            raise ValueError(f"duplicate quantity record id: {r.record_id!r}")
        seen_ids.add(r.record_id)
        metrics_set.add(r.metric)
        units_set.add(r.unit)
        wire_recs.append(r.to_wire_dict())
    return ek.KnowledgeRecord.from_dict({
        "record_id": f"ax:quantities:{group_id}",
        "kind": "AXIOM",
        "title": title,
        "assumptions": [],
        "uses": [],
        "statement": {
            "schema": SCHEMA_VERSION,
            "group": group_id,
            "records": wire_recs,
        },
        "steps": [],
        "metadata": {
            "record_count": len(wire_recs),
            "distinct_metrics": len(metrics_set),
            "distinct_units": len(units_set),
        },
    })


def extract_quantities(doc: tc.TKFDocument) -> List[QuantityRecord]:
    """Decode and validate all nagi-tkf/quantities/1 records stored in a verified TKFDocument."""
    out: List[QuantityRecord] = []
    seen_ids: set[str] = set()
    for rec in doc.knowledge_records:
        if rec.statement.get("schema") != SCHEMA_VERSION:
            continue
        raw_list = rec.statement.get("records")
        if not isinstance(raw_list, (list, tuple)):
            raise ValueError(f"KOBJ {rec.record_id!r} has non-sequence 'records'")
        if len(raw_list) > MAX_QUANTITIES_PER_GROUP:
            raise ValueError(
                f"KOBJ {rec.record_id!r} exceeds MAX_QUANTITIES_PER_GROUP ({len(raw_list)} > {MAX_QUANTITIES_PER_GROUP})"
            )
        for item in raw_list:
            q = QuantityRecord.from_raw(item)
            if q.record_id in seen_ids:
                raise ValueError(f"duplicate quantity record id across KOBJ groups: {q.record_id!r}")
            seen_ids.add(q.record_id)
            out.append(q)
    return out


def query_quantities(
    doc: tc.TKFDocument,
    *,
    subject: Optional[str] = None,
    metric: Optional[str] = None,
    unit: Optional[str] = None,
    status: Optional[str] = None,
    node_label: Optional[str] = None,
    min_value: Optional[Any] = None,
    max_value: Optional[Any] = None,
    conditions: Optional[Mapping[str, str]] = None,
    sort_by: str = "value",
    descending: bool = True,
    limit: int = 50,
) -> Dict[str, Any]:
    """Filter, rank, and summarize structured exact-rational quantities in a TKFDocument."""
    if sort_by not in ("value", "date", "id"):
        raise ValueError(f"sort_by must be 'value', 'date', or 'id', got {sort_by!r}")
    if isinstance(limit, bool) or not isinstance(limit, int) or limit < 0:
        raise ValueError(f"limit must be a non-negative integer, got {limit!r}")
    lo = parse_exact_rational(min_value, "min_value") if min_value is not None else None
    hi = parse_exact_rational(max_value, "max_value") if max_value is not None else None
    subj_q = subject.lower() if subject else None
    metric_q = metric.lower() if metric else None
    status_q = status.upper() if status else None

    all_recs = extract_quantities(doc)
    matched: List[QuantityRecord] = []
    for r in all_recs:
        if subj_q and subj_q not in r.subject.lower():
            continue
        if metric_q and r.metric.lower() != metric_q:
            continue
        if unit is not None and r.unit != unit:
            continue
        if status_q and r.status.upper() != status_q:
            continue
        if node_label and r.node_label != node_label:
            continue
        if lo is not None and r.value < lo:
            continue
        if hi is not None and r.value > hi:
            continue
        if conditions:
            ok = True
            for ck, cv in conditions.items():
                if ck not in r.conditions:
                    ok = False
                    break
                actual = r.conditions[ck]
                actual_s = ("true" if actual else "false") if isinstance(actual, bool) else str(actual)
                if actual_s.lower() != str(cv).lower():
                    ok = False
                    break
            if not ok:
                continue
        matched.append(r)

    if sort_by == "value":
        matched.sort(key=lambda r: (r.value, r.record_id), reverse=descending)
    elif sort_by == "date":
        matched.sort(key=lambda r: (r.date or "", r.record_id), reverse=descending)
    else:
        matched.sort(key=lambda r: r.record_id, reverse=descending)

    shown = matched[:limit] if limit > 0 else matched
    summary: Dict[str, Any] = {
        "total_in_document": len(all_recs),
        "matched": len(matched),
        "shown": len(shown),
        "truncated": len(shown) < len(matched),
        "records": [r.to_query_dict() for r in shown],
    }
    if matched and len({r.unit for r in matched}) == 1:
        vals = [r.value for r in matched]
        vmin, vmax = min(vals), max(vals)
        spread = vmax - vmin
        summary["unit_summary"] = {
            "unit": matched[0].unit,
            "min": format_exact_quantity(vmin),
            "max": format_exact_quantity(vmax),
            "spread": format_exact_quantity(spread),
            "min_rational": rational_to_wire(vmin),
            "max_rational": rational_to_wire(vmax),
        }
    return summary
