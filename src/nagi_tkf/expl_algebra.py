"""Deterministic algebraic task families (D, M, P) for bounded exploration trials.

Completely orthogonal to the binary NAGI-TKF v1-rc1 container specification: produces
standard KnowledgeRecords verified by epistemic_kernel without altering wire sections.
"""

from __future__ import annotations

from typing import Optional, Tuple

from . import discovery_engine as de
from . import epistemic_kernel as ek


def _inline(family: str, f: ek.Expr, var: str) -> ek.Expr:
    x = ek.e_var(var)
    if family == "D":
        h = ek.e_var("h")
        shifted = ek.subst_expr(f, var, ek.e_add(x, h))
        return ek.e_lim("h", ek.e_const(0), ek.e_div(ek.e_sub(shifted, f), h))
    if family == "M":
        plus = ek.subst_expr(f, var, ek.e_add(x, ek.e_const(1)))
        minus = ek.subst_expr(f, var, ek.e_sub(x, ek.e_const(1)))
        return ek.e_div(ek.e_add(plus, minus), ek.e_const(2))
    if family == "P":
        return ek.e_mul(f, ek.e_add(x, ek.e_const(1)))
    raise ValueError(f"Unknown task family: {family!r}")


def _solution(
    rid: str,
    title: str,
    family: str,
    f: ek.Expr,
    var: str,
    op: Optional[ek.KnowledgeRecord] = None,
) -> ek.KnowledgeRecord:
    lhs = _inline(family, f, var)
    reference = ek.eval_expr_exact(lhs)
    if op is not None:
        schema = op.operator_def
        if (
            family == "P"
            or op.kind != "OPERATOR_DEF"
            or schema is None
            or schema.kind != "MACRO_SCHEMA"
            or op.statement.get("family") != family
        ):
            raise ValueError("Operator does not match task family")
        lhs = ek.e_call(schema.op_id, [f, ek.e_var(var)])
        if not ek.eval_expr_exact(lhs, {schema.op_id: schema}).equals(reference):
            raise ValueError("Operator disagrees with inline expression")
    rhs = ek.ratfunc_to_expr(reference)
    rule = "LIMIT_EVAL" if family == "D" else "POLY_EQ"
    return ek.KnowledgeRecord(
        record_id=rid,
        kind="SOLUTION",
        title=title,
        assumptions=(),
        uses=() if op is None else (op.record_id,),
        statement={"family": family, "lhs": lhs, "rhs": rhs},
        steps=({"rule": rule, "lhs": lhs, "rhs": rhs},),
    )


def _pair(family: str) -> Tuple[ek.KnowledgeRecord, ...]:
    u, t = ek.e_var("u"), ek.e_var("t")
    examples = ((ek.e_pow(u, 2), "u"), (ek.e_add(ek.e_pow(t, 3), t), "t"))
    return tuple(
        _solution(f"sol:pilot_{family}_{i}", f"Pilot {family}{i}", family, f, var)
        for i, (f, var) in enumerate(examples)
    )


def pilots() -> Tuple[ek.KnowledgeRecord, ...]:
    """Return the four uncompressed calibration solutions available before task 0."""
    return _pair("D") + _pair("M")


def learn(family: str) -> ek.KnowledgeRecord:
    """Infer a two-argument macro schema from the two calibration solutions of D or M."""
    if family not in ("D", "M"):
        raise ValueError("Only families D and M have calibration pilots")
    pair = _pair(family)
    schema, _ = de.extract_higher_order_operator(
        [r.statement["lhs"] for r in pair],
        op_prefix="op:expl",
    )
    return ek.KnowledgeRecord(
        record_id=f"opdef:expl_{family}",
        kind="OPERATOR_DEF",
        title=f"EXPL {family} inferred from two pilot solutions",
        assumptions=(),
        uses=tuple(r.record_id for r in pair),
        statement={
            "op_id": schema.op_id,
            "family": family,
            "structural_sha256": schema.structural_sha256(),
        },
        steps=(),
        operator_def=schema,
    )


def _polynomial(family: str, i: int, salt: int) -> ek.Expr:
    block = ("D", "M", "P").index(family)
    a, n = divmod((37 * i + salt + 17 * block) % 96, 3)
    b = 1 + 8 * block + (salt // 96 + i) % 8
    x = ek.e_var("x")
    lead = ek.e_mul(ek.e_const(a + 2), ek.e_pow(x, n + 2))
    tail: ek.Expr = ek.e_const(b)
    toggle = (salt // (96 * 8) >> (i % 7)) & 1
    if (i % 2) ^ toggle:
        tail = ek.e_mul(tail, x)
    return ek.e_add(lead, tail)


def task(
    family: str,
    i: int,
    salt: int,
    op: Optional[ek.KnowledgeRecord] = None,
) -> ek.KnowledgeRecord:
    """Generate one verified algebraic trial task, optionally invoking a learned macro."""
    if type(i) is not int or not (0 <= i < 96):
        raise ValueError("i must be an integer in [0, 95]")
    if type(salt) is not int or not (0 <= salt <= 65_535):
        raise ValueError("salt must be an integer in [0, 65535]")
    f = _polynomial(family, i, salt)
    return _solution(f"sol:trial_{i:03d}", f"Trial {i:03d} {family}", family, f, "x", op)
