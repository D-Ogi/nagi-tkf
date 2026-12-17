"""Bounded in-memory cross-document claim catalog for GAIN projections.

No trust score is inferred from frequency. A document hash identifies bytes,
not a witness, author, or independent observation. Local record_id collisions
across distinct scoped claims are tracked explicitly and kept separate.
"""

from __future__ import annotations

import collections
import re
from typing import Any, Dict, Iterable, List, Set, Tuple

from . import gain

MAX_ROWS = 32_768
MAX_DOCUMENTS = 64
_FIELDS = frozenset({"claim", "proof", "document", "record", "cost_bytes", "steps"})
_SHA256 = re.compile(r"[0-9a-f]{64}")
_ID = re.compile(r"[A-Za-z_][A-Za-z0-9_.:-]{0,95}")


def _size(obj: Any) -> int:
    return len(gain.canonical(obj))


def _validate(row: Any) -> None:
    if type(row) is not dict or len(row) != len(_FIELDS) or row.keys() != _FIELDS:
        raise ValueError("Invalid GAIN catalog fields")
    for field in ("document", "claim", "proof", "record"):
        pattern = _ID if field == "record" else _SHA256
        if type(row[field]) is not str or pattern.fullmatch(row[field]) is None:
            raise ValueError(f"Invalid GAIN catalog {field}")
    for field in ("cost_bytes", "steps"):
        if type(row[field]) is not int or not (0 <= row[field] < (1 << 63)):
            raise ValueError(f"Invalid GAIN catalog {field}")


def _rank(row: Dict[str, Any]) -> Tuple[int, int, str, str, str]:
    return (row["cost_bytes"], row["steps"], row["proof"], row["document"], row["record"])


def group(
    rows: Iterable[Dict[str, Any]],
    limit: int = 128,
    sources: int = 4,
    max_bytes: int = 65_536,
) -> Dict[str, Any]:
    """Group verified claim rows into one cheapest representative per scoped claim within max_bytes."""
    for name, value in (("limit", limit), ("sources", sources), ("max_bytes", max_bytes)):
        if type(value) is not int or value < 0:
            raise ValueError(f"{name} must be a nonnegative integer")

    seen: Dict[Tuple[str, str], Dict[str, Any]] = {}
    claims: Dict[str, List[Dict[str, Any]]] = collections.defaultdict(list)
    by_id: Dict[str, Set[str]] = collections.defaultdict(set)
    documents: Set[str] = set()
    count = 0
    for count, row in enumerate(rows, start=1):
        if count > MAX_ROWS:
            raise ValueError(f"More than {MAX_ROWS} GAIN catalog rows")
        _validate(row)
        k = (row["document"], row["record"])
        if k in seen:
            if row != seen[k]:
                raise ValueError("Inconsistent records for the same document and record ID")
            continue
        copied = row.copy()
        seen[k] = copied
        documents.add(copied["document"])
        if len(documents) > MAX_DOCUMENTS:
            raise ValueError(f"More than {MAX_DOCUMENTS} GAIN catalog documents")
        claims[copied["claim"]].append(copied)
        by_id[copied["record"]].add(copied["claim"])

    conflicts = {rid for rid, hashes in by_id.items() if len(hashes) > 1}
    pair_count = sum(len({r["document"] for r in grp}) for grp in claims.values())
    results: List[Dict[str, Any]] = []
    summary: Dict[str, Any] = {
        "input_rows": count,
        "unique_records": len(seen),
        "documents": len(documents),
        "claims": len(claims),
        "conflict_ids": len(conflicts),
        "omitted_claims": len(claims),
        "omitted_sources": pair_count,
        "results": results,
    }
    used = _size(summary)
    if used > max_bytes:
        raise ValueError(f"Catalog summary requires at least {used} bytes")

    queues: collections.deque[Tuple[List[str], collections.deque[str]]] = collections.deque()
    for claim in sorted(claims):
        if len(results) >= limit:
            break
        members = claims[claim]
        chosen = min(members, key=_rank)
        docs = {r["document"] for r in members}
        collisions = {r["record"] for r in members} & conflicts
        item: Dict[str, Any] = {
            **chosen,
            "variants": len({r["proof"] for r in members}),
            "documents": len(docs),
            "sources": [],
            "conflict_record": min(collisions, default=None),
        }
        n = summary["omitted_claims"]
        delta = _size(item) + int(bool(results)) + len(str(n - 1)) - len(str(n))
        if used + delta > max_bytes:
            continue
        used += delta
        results.append(item)
        summary["omitted_claims"] -= 1
        if sources:
            docs.remove(chosen["document"])
            ordered = [chosen["document"], *sorted(docs)]
            queues.append((item["sources"], collections.deque(ordered[:sources])))

    while queues:
        sample, docs_q = queues.popleft()
        doc_hash = docs_q.popleft()
        n = summary["omitted_sources"]
        delta = _size(doc_hash) + int(bool(sample)) + len(str(n - 1)) - len(str(n))
        if used + delta > max_bytes:
            continue
        sample.append(doc_hash)
        used += delta
        summary["omitted_sources"] -= 1
        if docs_q:
            queues.append((sample, docs_q))

    if _size(summary) != used or used > max_bytes:
        raise ValueError("Inconsistent GAIN catalog byte budget")
    return summary
