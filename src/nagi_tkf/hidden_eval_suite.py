"""Strictly Isolated Hidden Evaluation Suite for Milestone 3 & the Crucial Experiment.

SECURITY / ANTI-CHEATING BOUNDARY:
- `discovery_engine.py` NEVER imports this module (verified statically by AST test).
- Phase-1 concept discovery freezes its `FrozenConceptPackage` (and SHA-256 digest)
  BEFORE any function in this module is ever invoked.
- Both Baseline (no discovered concept) and Treatment (frozen discovered concept)
  run under the EXACT SAME deterministic `ComputeBudget` primitive-operation counter,
  and EVERY candidate solution is independently verified by the zero-calculus
  `LOCAL_EXTREMUM_CERT` verifier in `epistemic_kernel.py`.
"""

from __future__ import annotations

import dataclasses
import math
from fractions import Fraction
from typing import Any, Dict, List, Mapping, Optional, Sequence, Set, Tuple

from . import discovery_engine as de
from . import epistemic_kernel as ek


@dataclasses.dataclass(frozen=True)
class HiddenOptimizationTask:
    task_id: str
    tier: str  # "easy" | "medium" | "hard" | "composite"
    description: str
    objective: ek.Expr
    var_name: str
    opt_kind: str  # "min" | "max"
    domain_constraints: Tuple[Mapping[str, str], ...] = ()


def build_hidden_optimization_suite() -> List[HiddenOptimizationTask]:
    """16 diverse hidden optimization tasks spanning easy, medium, hard, and composite tiers."""
    x = ek.e_var("x")
    c = ek.e_const
    add, sub, mul, div, pw = ek.e_add, ek.e_sub, ek.e_mul, ek.e_div, ek.e_pow

    return [
        # ---- TIER 1: EASY (Baseline should solve these cleanly!) ----
        HiddenOptimizationTask(
            task_id="opt:01_quad_min",
            tier="easy",
            description="Minimize quadratic x^2 - 6x + 11",
            objective=add(sub(pw(x, 2), mul(c(6), x)), c(11)),
            var_name="x",
            opt_kind="min",
        ),
        HiddenOptimizationTask(
            task_id="opt:02_fence_area",
            tier="easy",
            description="Maximize rectangular pen area x*(20 - 2x) for 0 < x < 10",
            objective=mul(x, sub(c(20), mul(c(2), x))),
            var_name="x",
            opt_kind="max",
            domain_constraints=({"rel": "gt", "bound": "0"}, {"rel": "lt", "bound": "10"}),
        ),
        HiddenOptimizationTask(
            task_id="opt:03_cubic_local_min",
            tier="easy",
            description="Minimize cubic x^3 - 3x^2 - 9x + 15 on x > 0",
            objective=add(sub(sub(pw(x, 3), mul(c(3), pw(x, 2))), mul(c(9), x)), c(15)),
            var_name="x",
            opt_kind="min",
            domain_constraints=({"rel": "gt", "bound": "0"},),
        ),
        HiddenOptimizationTask(
            task_id="opt:04_open_box_vol",
            tier="easy",
            description="Maximize open-top box volume x*(12 - 2x)^2 on 0 < x < 6",
            objective=mul(x, pw(sub(c(12), mul(c(2), x)), 2)),
            var_name="x",
            opt_kind="max",
            domain_constraints=({"rel": "gt", "bound": "0"}, {"rel": "lt", "bound": "6"}),
        ),
        # ---- TIER 2: MEDIUM ----
        HiddenOptimizationTask(
            task_id="opt:05_amgm_rational",
            tier="medium",
            description="Minimize x + 16/x on x > 0",
            objective=add(x, div(c(16), x)),
            var_name="x",
            opt_kind="min",
            domain_constraints=({"rel": "gt", "bound": "0"},),
        ),
        HiddenOptimizationTask(
            task_id="opt:06_cylinder_cost",
            tier="medium",
            description="Minimize cylindrical container cost x^2 + 16/x on x > 0",
            objective=add(pw(x, 2), div(c(16), x)),
            var_name="x",
            opt_kind="min",
            domain_constraints=({"rel": "gt", "bound": "0"},),
        ),
        HiddenOptimizationTask(
            task_id="opt:07_rational_bell",
            tier="medium",
            description="Maximize signal ratio x / (x^2 + 4) on x > 0",
            objective=div(x, add(pw(x, 2), c(4))),
            var_name="x",
            opt_kind="max",
            domain_constraints=({"rel": "gt", "bound": "0"},),
        ),
        HiddenOptimizationTask(
            task_id="opt:08_shifted_quartic",
            tier="medium",
            description="Minimize shifted quartic (x - 3)^4 + 2*(x - 3)^2 + 5",
            objective=add(add(pw(sub(x, c(3)), 4), mul(c(2), pw(sub(x, c(3)), 2))), c(5)),
            var_name="x",
            opt_kind="min",
        ),
        # ---- TIER 3: HARD (Factored high-degree & nested compositions) ----
        HiddenOptimizationTask(
            task_id="opt:09_factored_deg5",
            tier="hard",
            description="Maximize (x - 1)^3 * (6 - x)^2 on 1 < x < 6",
            objective=mul(pw(sub(x, c(1)), 3), pw(sub(c(6), x), 2)),
            var_name="x",
            opt_kind="max",
            domain_constraints=({"rel": "gt", "bound": "1"}, {"rel": "lt", "bound": "6"}),
        ),
        HiddenOptimizationTask(
            task_id="opt:10_factored_deg6_nonint",
            tier="hard",
            description="Maximize (x - 1)^4 * (x - 6)^2 on 1 < x < 6 (rational opt 13/3)",
            objective=mul(pw(sub(x, c(1)), 4), pw(sub(x, c(6)), 2)),
            var_name="x",
            opt_kind="max",
            domain_constraints=({"rel": "gt", "bound": "1"}, {"rel": "lt", "bound": "6"}),
        ),
        HiddenOptimizationTask(
            task_id="opt:11_nested_comp_deg6",
            tier="hard",
            description="Minimize (x^2 - 4x + 5)^3 + 3*(x - 2)^2",
            objective=add(
                pw(add(sub(pw(x, 2), mul(c(4), x)), c(5)), 3),
                mul(c(3), pw(sub(x, c(2)), 2)),
            ),
            var_name="x",
            opt_kind="min",
        ),
        HiddenOptimizationTask(
            task_id="opt:12_rational_power_deg4",
            tier="hard",
            description="Minimize (x^2 + 3)^2 / x on x > 0",
            objective=div(pw(add(pw(x, 2), c(3)), 2), x),
            var_name="x",
            opt_kind="min",
            domain_constraints=({"rel": "gt", "bound": "0"},),
        ),
        # ---- TIER 4: COMPOSITE (High-degree products, quotients, nested chains) ----
        HiddenOptimizationTask(
            task_id="opt:13_factored_deg7",
            tier="composite",
            description="Maximize (x + 2)^4 * (5 - x)^3 on -2 < x < 5",
            objective=mul(pw(add(x, c(2)), 4), pw(sub(c(5), x), 3)),
            var_name="x",
            opt_kind="max",
            domain_constraints=({"rel": "gt", "bound": "-2"}, {"rel": "lt", "bound": "5"}),
        ),
        HiddenOptimizationTask(
            task_id="opt:14_factored_deg9",
            tier="composite",
            description="Maximize (2x - 1)^5 * (5 - x)^4 on 1/2 < x < 5",
            objective=mul(pw(sub(mul(c(2), x), c(1)), 5), pw(sub(c(5), x), 4)),
            var_name="x",
            opt_kind="max",
            domain_constraints=({"rel": "gt", "bound": "1/2"}, {"rel": "lt", "bound": "5"}),
        ),
        HiddenOptimizationTask(
            task_id="opt:15_rational_factored_deg5",
            tier="composite",
            description="Maximize (x - 1)^3 / (x + 2)^5 on x > 1 (rational opt 11/2)",
            objective=div(pw(sub(x, c(1)), 3), pw(add(x, c(2)), 5)),
            var_name="x",
            opt_kind="max",
            domain_constraints=({"rel": "gt", "bound": "1"},),
        ),
        HiddenOptimizationTask(
            task_id="opt:16_nested_comp_deg8",
            tier="composite",
            description="Minimize (x^2 - 6x + 11)^4 + (x^2 - 6x + 11)^2",
            objective=add(
                pw(add(sub(pw(x, 2), mul(c(6), x)), c(11)), 4),
                pw(add(sub(pw(x, 2), mul(c(6), x)), c(11)), 2),
            ),
            var_name="x",
            opt_kind="min",
        ),
    ]


# ---- Exact Rational Root Finder (Budget-Metered, Shared by Both Arms) ----

def _positive_divisors(n: int, budget: ek.ComputeBudget) -> List[int]:
    n = abs(n)
    if n == 0:
        return [1]
    small: List[int] = []
    large: List[int] = []
    limit = math.isqrt(n)
    # Charge per trial divisor step (capped by budget!)
    for d in range(1, limit + 1):
        budget.charge(1)
        if n % d == 0:
            small.append(d)
            if d * d != n:
                large.append(n // d)
    return small + large[::-1]


def _find_rational_roots_of_poly(
    poly: ek.Poly,
    var: str,
    budget: ek.ComputeBudget,
) -> List[Fraction]:
    """Find all rational roots of univariate polynomial `poly(var)` via Rational Root Theorem."""
    if poly.is_zero():
        return []
    coeffs = poly.univariate_coeffs(var)
    # Clear denominators to Z[var]
    lcm_den = 1
    for c in coeffs:
        lcm_den = math.lcm(lcm_den, c.denominator)
    int_c = [int(c * lcm_den) for c in coeffs]
    roots: List[Fraction] = []
    # Factor out zero roots immediately
    k0 = 0
    while k0 < len(int_c) and int_c[k0] == 0:
        k0 += 1
    if k0 > 0:
        roots.append(Fraction(0))
        int_c = int_c[k0:]
    if len(int_c) <= 1:
        return roots
    # Linear fast path: c0 + c1*x = 0 -> x = -c0 / c1
    if len(int_c) == 2:
        budget.charge(1)
        roots.append(Fraction(-int_c[0], int_c[1]))
        return sorted(set(roots))
    # Quadratic fast path: exact integer discriminant
    if len(int_c) == 3:
        budget.charge(3)
        c0, c1, c2 = int_c
        disc = c1 * c1 - 4 * c2 * c0
        if disc >= 0:
            s = math.isqrt(disc)
            if s * s == disc:
                roots.append(Fraction(-c1 - s, 2 * c2))
                roots.append(Fraction(-c1 + s, 2 * c2))
        return sorted(set(roots))

    # General degree >= 3: Rational Root Theorem (meter every divisor & Horner evaluation!)
    p_divs = _positive_divisors(abs(int_c[0]), budget)
    q_divs = _positive_divisors(abs(int_c[-1]), budget)
    seen: Set[Fraction] = set()
    for p in p_divs:
        for q in q_divs:
            if math.gcd(p, q) != 1:
                continue
            for sign in (1, -1):
                cand = Fraction(sign * p, q)
                if cand in seen:
                    continue
                seen.add(cand)
                # Horner evaluation
                budget.charge(len(int_c))
                acc = Fraction(0)
                for coeff in reversed(int_c):
                    acc = acc * cand + coeff
                if acc == 0:
                    roots.append(cand)
    return sorted(set(roots))


# ---- Structural Rule Engine Driven Strictly by Proven Law ASTs (100% Budget-Metered) ----

def extract_proven_law_map(records: Sequence[ek.KnowledgeRecord]) -> Dict[str, Any]:
    """Extract verified law RHS ASTs (and verified pow formula) strictly from proven LEMMA records."""
    law_map: Dict[str, Any] = {}
    for rec in records:
        if rec.kind != "LEMMA" or "law_kind" not in rec.statement:
            continue
        lk = str(rec.statement["law_kind"])
        if lk == "pow":
            if rec.statement.get("formula") == "n * A^(n-1) * op(A)":
                law_map["pow"] = "n * A^(n-1) * op(A)"
        elif "rhs" in rec.statement:
            law_map[lk] = ek._deep_copy_json(rec.statement["rhs"])
    return law_map


def _subst_multi(template: ek.Expr, mapping: Mapping[str, ek.Expr], budget: ek.ComputeBudget) -> ek.Expr:
    """Simultaneous substitution over an Expr AST, charging `budget` per visited node."""
    budget.charge(1)
    op = template["op"]
    if op == "const":
        return dict(template)
    if op == "var":
        v = template["name"]
        return ek._deep_copy_json(mapping[v]) if v in mapping else dict(template)
    if op in ("add", "sub", "mul", "div"):
        return {
            "op": op,
            "args": [
                _subst_multi(template["args"][0], mapping, budget),
                _subst_multi(template["args"][1], mapping, budget),
            ],
        }
    if op == "pow":
        return {"op": "pow", "base": _subst_multi(template["base"], mapping, budget), "exp": template["exp"]}
    raise ek.EpistemicSecurityError(f"unsupported op in _subst_multi: {op!r}")


def _ast_simplify_zero_one(expr: ek.Expr, budget: ek.ComputeBudget) -> ek.Expr:
    """Metered elementary algebraic constant/zero/one folding on Expr AST."""
    budget.charge(1)
    op = expr["op"]
    if op in ("const", "var"):
        return expr
    if op == "add":
        a = _ast_simplify_zero_one(expr["args"][0], budget)
        b = _ast_simplify_zero_one(expr["args"][1], budget)
        if a["op"] == "const" and ek.parse_exact_rational(a["val"]) == 0:
            return b
        if b["op"] == "const" and ek.parse_exact_rational(b["val"]) == 0:
            return a
        return ek.e_add(a, b)
    if op == "sub":
        a = _ast_simplify_zero_one(expr["args"][0], budget)
        b = _ast_simplify_zero_one(expr["args"][1], budget)
        if b["op"] == "const" and ek.parse_exact_rational(b["val"]) == 0:
            return a
        return ek.e_sub(a, b)
    if op == "mul":
        a = _ast_simplify_zero_one(expr["args"][0], budget)
        b = _ast_simplify_zero_one(expr["args"][1], budget)
        if (a["op"] == "const" and ek.parse_exact_rational(a["val"]) == 0) or (
            b["op"] == "const" and ek.parse_exact_rational(b["val"]) == 0
        ):
            return ek.e_const(0)
        if a["op"] == "const" and ek.parse_exact_rational(a["val"]) == 1:
            return b
        if b["op"] == "const" and ek.parse_exact_rational(b["val"]) == 1:
            return a
        return ek.e_mul(a, b)
    if op == "pow":
        base = _ast_simplify_zero_one(expr["base"], budget)
        exp = expr["exp"]
        if exp == 0:
            return ek.e_const(1)
        if exp == 1:
            return base
        if base["op"] == "pow":
            return ek.e_pow(base["base"], base["exp"] * exp)
        return ek.e_pow(base, exp)
    if op == "div":
        a = _ast_simplify_zero_one(expr["args"][0], budget)
        b = _ast_simplify_zero_one(expr["args"][1], budget)
        if a["op"] == "const" and ek.parse_exact_rational(a["val"]) == 0:
            return ek.e_const(0)
        return ek.e_div(a, b)
    return expr


def _collect_mul_powers(expr: ek.Expr, budget: ek.ComputeBudget) -> Dict[str, Tuple[ek.Expr, int]]:
    """Collect multiplicative base^exp counts from a product AST (elementary ring algebra, metered)."""
    budget.charge(1)
    op = expr["op"]
    if op == "mul":
        left = _collect_mul_powers(expr["args"][0], budget)
        right = _collect_mul_powers(expr["args"][1], budget)
        out = dict(left)
        for h, (b_e, e_cnt) in right.items():
            if h in out:
                out[h] = (out[h][0], out[h][1] + e_cnt)
            else:
                out[h] = (b_e, e_cnt)
        return out
    if op == "pow" and expr["exp"] >= 1:
        inner = _collect_mul_powers(expr["base"], budget)
        return {h: (b_e, e_cnt * expr["exp"]) for h, (b_e, e_cnt) in inner.items()}
    key = ek.sha256_canonical(expr)
    return {key: (expr, 1)}


def _build_mul_from_powers(powers: Mapping[str, Tuple[ek.Expr, int]], budget: ek.ComputeBudget) -> ek.Expr:
    factors: List[ek.Expr] = []
    for _, (b_e, e_cnt) in powers.items():
        if e_cnt <= 0:
            continue
        budget.charge(1)
        factors.append(b_e if e_cnt == 1 else ek.e_pow(b_e, e_cnt))
    if not factors:
        return ek.e_const(1)
    acc = factors[0]
    for f in factors[1:]:
        budget.charge(1)
        acc = ek.e_mul(acc, f)
    return acc


def _factor_common_powers(expr: ek.Expr, budget: ek.ComputeBudget) -> ek.Expr:
    """Pure elementary ring distributivity: pull shared multiplicative factors out of add/sub and cancel div."""
    budget.charge(1)
    op = expr["op"]
    if op in ("add", "sub"):
        p_left = _collect_mul_powers(expr["args"][0], budget)
        p_right = _collect_mul_powers(expr["args"][1], budget)
        common: Dict[str, Tuple[ek.Expr, int]] = {}
        rem_left: Dict[str, Tuple[ek.Expr, int]] = {}
        rem_right: Dict[str, Tuple[ek.Expr, int]] = {}
        for h, (b_e, el) in p_left.items():
            if h in p_right and b_e["op"] != "const":
                er = p_right[h][1]
                cm = min(el, er)
                common[h] = (b_e, cm)
                if el > cm:
                    rem_left[h] = (b_e, el - cm)
            else:
                rem_left[h] = (b_e, el)
        for h, (b_e, er) in p_right.items():
            if h in common:
                cm = common[h][1]
                if er > cm:
                    rem_right[h] = (b_e, er - cm)
            else:
                rem_right[h] = (b_e, er)
        if not common:
            return expr
        c_prod = _build_mul_from_powers(common, budget)
        l_rem = _build_mul_from_powers(rem_left, budget)
        r_rem = _build_mul_from_powers(rem_right, budget)
        comb = ek.e_add(l_rem, r_rem) if op == "add" else ek.e_sub(l_rem, r_rem)
        return _ast_simplify_zero_one(ek.e_mul(c_prod, comb), budget)
    if op == "div":
        num = _factor_common_powers(expr["args"][0], budget)
        den = expr["args"][1]
        p_num = _collect_mul_powers(num, budget)
        p_den = _collect_mul_powers(den, budget)
        cancelled = False
        new_num: Dict[str, Tuple[ek.Expr, int]] = {}
        new_den: Dict[str, Tuple[ek.Expr, int]] = dict(p_den)
        for h, (b_e, en) in p_num.items():
            if h in new_den and b_e["op"] != "const":
                ed = new_den[h][1]
                cm = min(en, ed)
                cancelled = True
                if en > cm:
                    new_num[h] = (b_e, en - cm)
                if ed > cm:
                    new_den[h] = (b_e, ed - cm)
                else:
                    del new_den[h]
            else:
                new_num[h] = (b_e, en)
        if not cancelled:
            return ek.e_div(num, den)
        n_expr = _build_mul_from_powers(new_num, budget)
        d_expr = _build_mul_from_powers(new_den, budget)
        return _ast_simplify_zero_one(ek.e_div(n_expr, d_expr), budget)
    return expr


def _apply_proven_concept_laws(
    expr: ek.Expr,
    var: str,
    law_map: Mapping[str, Any],
    budget: ek.ComputeBudget,
    used_laws: Optional[Set[str]] = None,
) -> ek.Expr:
    """Apply ONLY the verified law RHS ASTs from `law_map` structurally (zero hardcoded calculus formulas)."""
    budget.charge(1)
    op = expr["op"]
    if op == "const":
        if "const" not in law_map:
            raise ek.EpistemicSecurityError("const law not proved")
        if used_laws is not None:
            used_laws.add("const")
        return _ast_simplify_zero_one(_subst_multi(law_map["const"], {"C0": expr, "x0": ek.e_var(var)}, budget), budget)
    if op == "var":
        if expr["name"] == var:
            if "id" not in law_map:
                raise ek.EpistemicSecurityError("id law not proved")
            if used_laws is not None:
                used_laws.add("id")
            return _ast_simplify_zero_one(_subst_multi(law_map["id"], {"x0": ek.e_var(var)}, budget), budget)
        if "const" not in law_map:
            raise ek.EpistemicSecurityError("const law not proved")
        if used_laws is not None:
            used_laws.add("const")
        return _ast_simplify_zero_one(_subst_multi(law_map["const"], {"C0": expr, "x0": ek.e_var(var)}, budget), budget)
    if op in ("add", "sub"):
        if op not in law_map:
            raise ek.EpistemicSecurityError(f"{op} law not proved")
        if used_laws is not None:
            used_laws.add(op)
        a, b = expr["args"]
        da = _apply_proven_concept_laws(a, var, law_map, budget, used_laws)
        db = _apply_proven_concept_laws(b, var, law_map, budget, used_laws)
        raw = _subst_multi(law_map[op], {"A0": a, "B0": b, "LA": da, "LB": db}, budget)
        return _factor_common_powers(_ast_simplify_zero_one(raw, budget), budget)
    if op == "mul":
        a, b = expr["args"]
        if a["op"] == "const" and "scale" in law_map:
            if used_laws is not None:
                used_laws.add("scale")
            db = _apply_proven_concept_laws(b, var, law_map, budget, used_laws)
            raw = _subst_multi(law_map["scale"], {"C0": a, "A0": b, "LA": db}, budget)
            return _ast_simplify_zero_one(raw, budget)
        if b["op"] == "const" and "scale" in law_map:
            if used_laws is not None:
                used_laws.add("scale")
            da = _apply_proven_concept_laws(a, var, law_map, budget, used_laws)
            raw = _subst_multi(law_map["scale"], {"C0": b, "A0": a, "LA": da}, budget)
            return _ast_simplify_zero_one(raw, budget)
        if "mul" not in law_map:
            raise ek.EpistemicSecurityError("mul law not proved")
        if used_laws is not None:
            used_laws.add("mul")
        da = _apply_proven_concept_laws(a, var, law_map, budget, used_laws)
        db = _apply_proven_concept_laws(b, var, law_map, budget, used_laws)
        raw = _subst_multi(law_map["mul"], {"A0": a, "B0": b, "LA": da, "LB": db}, budget)
        return _factor_common_powers(_ast_simplify_zero_one(raw, budget), budget)
    if op == "div":
        if "div" not in law_map:
            raise ek.EpistemicSecurityError("div law not proved")
        if used_laws is not None:
            used_laws.add("div")
        a, b = expr["args"]
        da = _apply_proven_concept_laws(a, var, law_map, budget, used_laws)
        db = _apply_proven_concept_laws(b, var, law_map, budget, used_laws)
        raw = _subst_multi(law_map["div"], {"A0": a, "B0": b, "LA": da, "LB": db}, budget)
        return _factor_common_powers(_ast_simplify_zero_one(raw, budget), budget)
    if op == "pow":
        if law_map.get("pow") != "n * A^(n-1) * op(A)" or "chain" not in law_map:
            raise ek.EpistemicSecurityError("pow/chain law not proved")
        if used_laws is not None:
            used_laws.update(("pow", "chain"))
        k = expr["exp"]
        base = expr["base"]
        if k == 0:
            if "const" not in law_map:
                raise ek.EpistemicSecurityError("const law not proved")
            return _ast_simplify_zero_one(
                _subst_multi(law_map["const"], {"C0": ek.e_const(1), "x0": ek.e_var(var)}, budget), budget
            )
        db = _apply_proven_concept_laws(base, var, law_map, budget, used_laws)
        outer_lf = ek.e_mul(ek.e_const(k), ek.e_pow(base, k - 1))
        raw = _subst_multi(law_map["chain"], {"LF": outer_lf, "LG": db, "F0": expr}, budget)
        return _ast_simplify_zero_one(raw, budget)
    raise ek.EpistemicSecurityError(f"unsupported op in _apply_proven_concept_laws: {op!r}")


def _extract_numerator_factors(expr: ek.Expr, budget: ek.ComputeBudget) -> List[ek.Expr]:
    """Collect multiplicative factors from an unexpanded factored Expr numerator (metered)."""
    budget.charge(1)
    op = expr["op"]
    if op == "div":
        return _extract_numerator_factors(expr["args"][0], budget)
    if op == "mul":
        return _extract_numerator_factors(expr["args"][0], budget) + _extract_numerator_factors(expr["args"][1], budget)
    if op == "pow" and expr["exp"] >= 1:
        return _extract_numerator_factors(expr["base"], budget)
    if op == "add":
        f_left = _extract_numerator_factors(expr["args"][0], budget)
        f_right = _extract_numerator_factors(expr["args"][1], budget)
        h_right = {ek.sha256_canonical(f): f for f in f_right if f["op"] != "const"}
        common = [f for f in f_left if f["op"] != "const" and ek.sha256_canonical(f) in h_right]
        if common:
            return common + [expr]
    return [expr]


# ---- Candidate Certification & Identical-Budget Solver ----

def _satisfies_domain(x_val: Fraction, constraints: Sequence[Mapping[str, str]]) -> bool:
    try:
        ek._verify_domain_constraints(x_val, constraints)
        return True
    except ek.EpistemicSecurityError:
        return False


def _certify_candidate_extremum(
    task: HiddenOptimizationTask,
    x_star: Fraction,
    budget: ek.ComputeBudget,
    *,
    extra_steps: Sequence[Dict[str, Any]] = (),
    uses: Tuple[str, ...] = (),
) -> Optional[ek.KnowledgeRecord]:
    """Attempt to build a zero-calculus LOCAL_EXTREMUM_CERT at x_star within `budget`."""
    if not _satisfies_domain(x_star, task.domain_constraints):
        return None
    # Substitute x -> x_star + h directly in the AST BEFORE expanding (univariate in h!)
    h_expr = ek.e_var("h")
    shifted_ast = ek.subst_expr(task.objective, task.var_name, ek.e_add(ek.e_const(x_star), h_expr))
    try:
        shifted_rf = ek.eval_expr_exact(shifted_ast, budget=budget)
        # Value at x_star is shifted_rf(0)
        den0 = shifted_rf.den.eval_var("h", Fraction(0), budget=budget)
        if den0.is_zero():
            return None
        opt_val = shifted_rf.num.eval_var("h", Fraction(0), budget=budget).const_value() / den0.const_value()
        diff_rf = shifted_rf.sub(ek.RatFunc.const(opt_val), budget=budget)
        if diff_rf.num.is_zero():
            return None
        val_h = diff_rf.num.valuation_at_zero("h")
        if val_h < 2 or val_h % 2 != 0:
            return None
        k = val_h // 2
        sign = 1 if task.opt_kind == "min" else -1
        q_num = diff_rf.num.div_by_var_power("h", val_h).mul(ek.Poly.const(sign), budget=budget)
        q_rf = ek.RatFunc(q_num, diff_rf.den)
        q0 = q_rf.num.eval_var("h", Fraction(0), budget=budget).const_value() / q_rf.den.eval_var(
            "h", Fraction(0), budget=budget
        ).const_value()
        if q0 <= 0:
            return None
        q_expr = ek.ratfunc_to_expr(q_rf)
    except ek.EpistemicSecurityError:
        return None

    step: Dict[str, Any] = {
        "rule": "LOCAL_EXTREMUM_CERT",
        "objective": task.objective,
        "var": task.var_name,
        "x_star": ek.format_exact_rational(x_star),
        "opt_kind": task.opt_kind,
        "opt_value": ek.format_exact_rational(opt_val),
        "even_order_k": k,
        "q_witness": q_expr,
    }
    if task.domain_constraints:
        step["domain_constraints"] = [dict(dc) for dc in task.domain_constraints]

    steps: List[Dict[str, Any]] = list(extra_steps)
    steps.append(step)

    stmt_dict: Dict[str, Any] = {
        "task_id": task.task_id,
        "objective": task.objective,
        "opt_kind": task.opt_kind,
        "x_star": ek.format_exact_rational(x_star),
        "opt_value": ek.format_exact_rational(opt_val),
    }
    if task.domain_constraints:
        stmt_dict["domain_constraints"] = [dict(dc) for dc in task.domain_constraints]

    rec = ek.KnowledgeRecord(
        record_id=f"sol:{task.task_id.replace(':', '_')}",
        kind="SOLUTION",
        title=f"Certified {task.opt_kind} of {task.task_id} at x = {ek.format_exact_rational(x_star)}",
        assumptions=(f"Hidden task: {task.description}",),
        uses=uses,
        statement=stmt_dict,
        steps=tuple(steps),
    )
    return rec


@dataclasses.dataclass(frozen=True)
class TaskRunOutcome:
    task_id: str
    tier: str
    solved: bool
    verified: bool
    budget_used: int
    budget_exhausted: bool
    x_star: Optional[str]
    opt_value: Optional[str]
    proof_mdl_cost: int
    record: Optional[ek.KnowledgeRecord]


def solve_hidden_task(
    task: HiddenOptimizationTask,
    budget_limit: int,
    *,
    frozen_pkg: Optional[de.FrozenConceptPackage] = None,
) -> TaskRunOutcome:
    """Solve one hidden optimization task under strict deterministic `budget_limit`.

    - If `frozen_pkg is None`: Baseline arm (algebra + geometry + limits ONLY).
      Computes raw bivariate shift `lim_{h->0} (f(x+h) - f(x))/h` in Q(x, h) and
      solves for rational roots of its numerator via Rational Root Theorem.
    - If `frozen_pkg is not None`: Treatment arm (identical solver + frozen Phase-1
      concept & its proved compositional laws). Applies ONLY the proved laws of
      `frozen_pkg` structurally to keep factors intact, finds rational roots of
      each small factor, and certifies the optimum via the exact same independent
      zero-calculus verifier!
    """
    budget = ek.ComputeBudget(limit=budget_limit)
    v = task.var_name
    candidates: List[Fraction] = []
    used_law_ids: Tuple[str, ...] = ()
    rate_expr_for_cert: Optional[ek.Expr] = None

    def _build_treatment_extra_steps(x_val: Fraction) -> List[Dict[str, Any]]:
        if frozen_pkg is None or rate_expr_for_cert is None:
            return []
        return [
            {
                "rule": "POLY_EQ",
                "lhs": ek.e_call(frozen_pkg.op_def.op_id, [task.objective, ek.e_var(v)]),
                "rhs": rate_expr_for_cert,
            },
            {
                "rule": "POLY_EQ",
                "lhs": ek.subst_expr(rate_expr_for_cert, v, ek.e_const(x_val)),
                "rhs": ek.e_const(0),
            },
        ]

    try:
        if frozen_pkg is None:
            # BASELINE: raw bivariate shift + exact algebraic limit cancellation!
            h = ek.e_var("_b_h")
            f_shifted = ek.subst_expr(task.objective, v, ek.e_add(ek.e_var(v), h))
            quot_ast = ek.e_lim("_b_h", ek.e_const(0), ek.e_div(ek.e_sub(f_shifted, task.objective), h))
            rate_rf = ek.eval_expr_exact(quot_ast, budget=budget)
            candidates = _find_rational_roots_of_poly(rate_rf.num, v, budget)
        else:
            # TREATMENT: execute ONLY the verified law RHS ASTs from frozen_pkg (100% metered)!
            law_map = extract_proven_law_map(frozen_pkg.records)
            used_law_kinds: Set[str] = set()
            factored_rate = _apply_proven_concept_laws(task.objective, v, law_map, budget, used_law_kinds)
            rate_expr_for_cert = factored_rate
            law_id_by_kind = {
                str(r.statement.get("law_kind")): r.record_id
                for r in frozen_pkg.records
                if r.kind == "LEMMA" and "law_kind" in r.statement
            }
            used_law_ids = tuple(
                [frozen_pkg.op_record_id]
                + [law_id_by_kind[k] for k in sorted(used_law_kinds) if k in law_id_by_kind]
            )
            factors = _extract_numerator_factors(factored_rate, budget)
            seen_cands: Set[Fraction] = set()
            for fac in factors:
                if fac["op"] == "const":
                    continue
                fac_rf = ek.eval_expr_exact(fac, budget=budget)
                for r in _find_rational_roots_of_poly(fac_rf.num, v, budget):
                    if r not in seen_cands:
                        seen_cands.add(r)
                        candidates.append(r)
                        rec = _certify_candidate_extremum(
                            task,
                            r,
                            budget,
                            extra_steps=_build_treatment_extra_steps(r),
                            uses=used_law_ids,
                        )
                        if rec is not None:
                            verify_records = list(frozen_pkg.records) + [rec]
                            ek.verify_knowledge_base(verify_records)
                            return TaskRunOutcome(
                                task_id=task.task_id,
                                tier=task.tier,
                                solved=True,
                                verified=True,
                                budget_used=budget.used,
                                budget_exhausted=False,
                                x_star=str(rec.statement["x_star"]),
                                opt_value=str(rec.statement["opt_value"]),
                                proof_mdl_cost=rec.mdl_cost(),
                                record=rec,
                            )

        # Evaluate remaining candidates
        for r in candidates:
            rec = _certify_candidate_extremum(
                task,
                r,
                budget,
                extra_steps=_build_treatment_extra_steps(r),
                uses=used_law_ids if frozen_pkg is not None else (),
            )
            if rec is not None:
                verify_records = (list(frozen_pkg.records) if frozen_pkg is not None else []) + [rec]
                ek.verify_knowledge_base(verify_records)
                return TaskRunOutcome(
                    task_id=task.task_id,
                    tier=task.tier,
                    solved=True,
                    verified=True,
                    budget_used=budget.used,
                    budget_exhausted=False,
                    x_star=str(rec.statement["x_star"]),
                    opt_value=str(rec.statement["opt_value"]),
                    proof_mdl_cost=rec.mdl_cost(),
                    record=rec,
                )
    except ek.BudgetExhaustedError:
        return TaskRunOutcome(
            task_id=task.task_id,
            tier=task.tier,
            solved=False,
            verified=False,
            budget_used=budget.used,
            budget_exhausted=True,
            x_star=None,
            opt_value=None,
            proof_mdl_cost=0,
            record=None,
        )

    return TaskRunOutcome(
        task_id=task.task_id,
        tier=task.tier,
        solved=False,
        verified=False,
        budget_used=budget.used,
        budget_exhausted=False,
        x_star=None,
        opt_value=None,
        proof_mdl_cost=0,
        record=None,
    )


# ---- Milestone 3: Hidden Proof-Compression Benchmark (Including Full Definition & Lemma Cost!) ----

def run_hidden_mdl_compression_benchmark(
    frozen_pkg: de.FrozenConceptPackage,
) -> Dict[str, Any]:
    """Measure exact MDL proof-length compression on an unseen suite of 12 rate/slope/stationarity tasks.

    Compares:
      - Baseline: raw primitive limit proofs `lim(h->0, (f(x+h)-f(x))/h) == result`
        for every hidden task (ZERO concept definition cost), vs
      - NTKF + Frozen Concept: short `op:c*(f(x), x) == result` proofs PLUS 100% of
        the upfront MDL cost of the invented OPDEF AND all its proven algebraic laws!

    Verifies BOTH proof sets independently via `ek.verify_knowledge_base`.
    """
    x = ek.e_var("x")
    c = ek.e_const
    add, sub, mul, div, pw = ek.e_add, ek.e_sub, ek.e_mul, ek.e_div, ek.e_pow

    # 12 strictly unseen functions (never in visible training tasks!)
    unseen_funcs: List[Tuple[str, ek.Expr]] = [
        ("hid:01", add(sub(pw(x, 4), mul(c(3), pw(x, 2))), c(7))),
        ("hid:02", mul(pw(sub(x, c(1)), 3), pw(add(x, c(2)), 2))),
        ("hid:03", mul(pw(add(x, c(3)), 2), pw(sub(x, c(4)), 3))),
        ("hid:04", add(pw(sub(mul(c(2), x), c(1)), 3), mul(c(5), pw(x, 2)))),
        ("hid:05", div(add(pw(x, 2), c(3)), add(x, c(1)))),
        ("hid:06", div(pw(sub(x, c(2)), 3), add(pw(x, 2), c(1)))),
        ("hid:07", mul(add(pw(x, 2), mul(c(2), x)), sub(pw(x, 3), c(5)))),
        ("hid:08", pw(add(sub(pw(x, 2), mul(c(4), x)), c(5)), 3)),
        ("hid:09", add(mul(c(4), pw(x, 4)), sub(mul(c(2), pw(x, 3)), add(mul(c(7), x), c(9))))),
        ("hid:10", div(mul(x, add(pw(x, 2), c(4))), sub(pw(x, 2), c(9)))),
        ("hid:11", mul(pw(sub(x, c(1)), 4), pw(sub(x, c(6)), 2))),
        ("hid:12", add(pw(sub(x, c(3)), 4), mul(c(2), pw(sub(x, c(3)), 2)))),
    ]

    baseline_records: List[ek.KnowledgeRecord] = []
    concept_records: List[ek.KnowledgeRecord] = []
    op_map = {frozen_pkg.op_def.op_id: frozen_pkg.op_def}

    for tid, f_expr in unseen_funcs:
        # Compute exact mathematical RHS (same truth value in both arms!)
        call_expr = ek.e_call(frozen_pkg.op_def.op_id, [f_expr, x])
        rhs_expr = ek.ratfunc_to_expr(ek.eval_expr_exact(call_expr, op_map))

        # Baseline proof MUST write out the raw shifted limit definition from scratch
        h = ek.e_var("h")
        raw_lim = ek.e_lim(
            "h",
            ek.e_const(0),
            ek.e_div(ek.e_sub(ek.subst_expr(f_expr, "x", ek.e_add(x, h)), f_expr), h),
        )
        baseline_records.append(
            ek.KnowledgeRecord(
                record_id=f"base:{tid.replace(':', '_')}",
                kind="SOLUTION",
                title=f"Baseline primitive limit proof for {tid}",
                assumptions=("Primitive algebra + limit only",),
                uses=(),
                statement={"task_id": tid, "lhs": raw_lim, "rhs": rhs_expr},
                steps=({"rule": "LIMIT_EVAL", "lhs": raw_lim, "rhs": rhs_expr},),
            )
        )

        # Concept proof invokes the frozen OPDEF directly!
        concept_records.append(
            ek.KnowledgeRecord(
                record_id=f"conc:{tid.replace(':', '_')}",
                kind="SOLUTION",
                title=f"Concept-compressed proof for {tid} via {frozen_pkg.op_def.op_id}",
                assumptions=(f"Uses frozen {frozen_pkg.op_def.op_id}",),
                uses=(frozen_pkg.op_record_id,),
                statement={"task_id": tid, "lhs": call_expr, "rhs": rhs_expr},
                steps=({"rule": "LIMIT_EVAL", "lhs": call_expr, "rhs": rhs_expr},),
            )
        )

    # Independently verify BOTH suites!
    ek.verify_knowledge_base(baseline_records)
    ek.verify_knowledge_base(list(frozen_pkg.records) + concept_records)

    baseline_mdl = sum(r.mdl_cost() for r in baseline_records)
    concept_proofs_mdl = sum(r.mdl_cost() for r in concept_records)
    upfront_def_and_lemmas_mdl = frozen_pkg.concept_and_lemmas_mdl_cost
    concept_total_with_overhead = concept_proofs_mdl + upfront_def_and_lemmas_mdl
    net_savings = baseline_mdl - concept_total_with_overhead

    return {
        "hidden_task_count": len(unseen_funcs),
        "baseline_total_mdl": baseline_mdl,
        "concept_proofs_only_mdl": concept_proofs_mdl,
        "upfront_definition_and_lemmas_mdl": upfront_def_and_lemmas_mdl,
        "concept_total_mdl_including_overhead": concept_total_with_overhead,
        "net_mdl_savings": net_savings,
        "strict_compression_achieved": net_savings > 0,
        "baseline_verified": True,
        "concept_verified": True,
        "concept_records": concept_records,
    }
