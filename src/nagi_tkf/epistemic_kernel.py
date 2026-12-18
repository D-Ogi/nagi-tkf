"""NAGI-TKF Epistemic Proof Kernel: Exact Algebra, Declarative OPDEFs, and Independent Verifier.

Domain-agnostic, pure-stdlib, zero-float, zero-solver verification kernel for
proof-carrying knowledge objects in NAGI-TKF v1-rc1:

- Exact multivariate sparse polynomials Q[x_1, ..., x_k] and rational functions
  Q(x_1, ..., x_k) backed strictly by fractions.Fraction (no IEEE-754 floats).
- Canonical Expr AST with de Bruijn alpha-invariant structural hashing.
- Exact algebraic limit evaluator lim_{v -> t} N/D via shifted-variable
  valuation and exact factor cancellation of (v - t)^k (zero calculus rules).
- Declarative operator definitions (OPDEF) stored as verifiable data:
  macro schemas (bounded-fuel capture-avoiding expansion) and sound algebraic
  extensions (such as dual-number ring homomorphisms Q[eps]/(eps^2)).
- Zero-trust independent verifier checking assumptions, acyclic `uses` DAGs,
  step-by-step proofs, exact local/global extremum witnesses, two-world splits,
  symbolic adversary measurement-optimality lower bounds, inexpressibility
  invariance proofs, and deterministic MDL proof-cost accounting.
"""

from __future__ import annotations

import dataclasses
import hashlib
import itertools
import json
import math
import re
from fractions import Fraction
from types import MappingProxyType
from typing import Any, Callable, Dict, FrozenSet, Iterable, List, Mapping, Optional, Sequence, Set, Tuple

# ---- Hard Security & Anti-DoS Limits ----
MAX_AST_DEPTH = 32
MAX_AST_NODES = 2048
MAX_POLY_VARS = 16
MAX_POLY_DEGREE = 32
MAX_POLY_TERMS = 1024
MAX_RATIONAL_BITS = 4096
MAX_RATIONAL_STR_LEN = 256
MAX_PROOF_STEPS = 256
MAX_OP_EXPAND_FUEL = 64
MAX_EVAL_NODES = 16_384
MAX_JSON_INT_DIGITS = 4300
_MAX_JSON_INT_BOUND = 10 ** MAX_JSON_INT_DIGITS
MAX_DOMAIN_CONSTRAINTS = 32
MAX_SOS_TERMS = 64
MAX_WORLD_KEYS = 32
MAX_CATALOG_PROBES = 64
MAX_KB_OBJECTS = 512
MAX_NAME_LEN = 96
MAX_STENCIL_POINTS = 16
MAX_TEXT_LEN = 4096
MAX_CERT_PRIME = 10_000_000
MAX_CONJUNCTION_CLAUSES = 16
MAX_LINEAR_DIM = 8
MAX_KERNEL_TENSOR_ORDER = 6
MAX_KERNEL_TENSOR_DIM = 16
MAX_KERNEL_TENSOR_ELEMS = 512
MAX_KERNEL_TENSOR_NNZ = 256
MAX_KERNEL_BORDER_DEGREE = 6
MAX_KERNEL_BORDER_RANK = 32
MAX_KERNEL_KOSZUL_DIM = 128
MAX_KERNEL_OMEGA_SUPPORT = 512
MAX_BORDER_APOLARITY_ROWS = 2048
MAX_HITTING_SET_UNIVERSE = 64
MAX_HITTING_SET_CLAUSES = 4096
MAX_REFUTATION_NODES = 16_384
MAX_2JET_SITES = 10

_IDENT_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_.:-]{0,95}\Z")
_VAR_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]{0,47}\Z")
_RATIONAL_RE = re.compile(r"^[+-]?[0-9]+(/[0-9]+)?\Z")
_PARAM_VAR_RE = re.compile(r"^__param_([0-9]+)\Z")

ALLOWED_EXPR_OPS = frozenset({
    "const",
    "var",
    "add",
    "sub",
    "mul",
    "div",
    "pow",
    "subst",
    "lim",
    "call",
    "hole",
})

ALLOWED_RECORD_KINDS = frozenset({
    "AXIOM",
    "DEFINITION",
    "OPERATOR_DEF",
    "LEMMA",
    "THEOREM",
    "SOLUTION",
    "MEASUREMENT_DESIGN",
    "IMPOSSIBILITY",
    "OBLIGATION",
})

ALLOWED_STEP_KINDS = frozenset({
    "POLY_EQ",
    "LIMIT_EVAL",
    "AFFINE_LAW_PROOF",
    "INDUCTION_POWER_PROOF",
    "APPLY_LEMMA",
    "LOCAL_EXTREMUM_CERT",
    "GLOBAL_SOS_CERT",
    "TWO_WORLDS_SPLIT",
    "MEASUREMENT_OPTIMALITY_CERT",
    "INEXPRESSIBILITY_CERT",
    "DUAL_EXTENSION_SOUNDNESS",
    "TENSOR_NON_DEGEN_BRIDGE",
    "FINITE_HITTING_SET_CERT",
})


class EpistemicSecurityError(ValueError):
    """Raised fail-closed whenever an epistemic invariant, bound, or proof check fails."""


# ---- Deterministic Budget Counter (For Fair Compute-Budget Comparisons) ----

@dataclasses.dataclass
class ComputeBudget:
    """Deterministic primitive-operation counter for fair solver comparisons."""

    limit: int
    used: int = 0

    def charge(self, ops: int = 1) -> None:
        if type(ops) is not int or ops < 0:
            raise EpistemicSecurityError(f"invalid budget charge: {ops!r}")
        self.used += ops
        if self.used > self.limit:
            raise BudgetExhaustedError(f"compute budget exhausted ({self.used} > {self.limit})")

    @property
    def remaining(self) -> int:
        return max(0, self.limit - self.used)


class BudgetExhaustedError(RuntimeError):
    """Raised when a search/solver exceeds its allotted deterministic operation budget."""


# ---- Exact Rational Helpers (Zero Floats, Strict Types) ----

def parse_exact_rational(value: Any, ctx: str = "rational") -> Fraction:
    """Parse an exact rational strictly from int, exact Fraction, or canonical 'p/q' str."""
    if type(value) is bool:
        raise EpistemicSecurityError(f"{ctx}: bool is not a rational")
    if type(value) is Fraction:
        q = value
    elif type(value) is int:
        q = Fraction(value, 1)
    elif type(value) is str:
        s = value.strip()
        if not s or len(s) > MAX_RATIONAL_STR_LEN:
            raise EpistemicSecurityError(f"{ctx}: invalid rational string length")
        if "." in s or "e" in s.lower():
            raise EpistemicSecurityError(f"{ctx}: floating-point decimal/exponent refused: {s!r}")
        if not _RATIONAL_RE.match(s):
            raise EpistemicSecurityError(f"{ctx}: malformed rational string {s!r}")
        try:
            q = Fraction(s)
        except (ValueError, ZeroDivisionError) as exc:
            raise EpistemicSecurityError(f"{ctx}: malformed rational {s!r}: {exc}") from exc
    else:
        raise EpistemicSecurityError(f"{ctx}: unsupported type {type(value).__name__} (floats forbidden)")
    if q.numerator.bit_length() > MAX_RATIONAL_BITS or q.denominator.bit_length() > MAX_RATIONAL_BITS:
        raise EpistemicSecurityError(f"{ctx}: rational bit-length exceeds {MAX_RATIONAL_BITS}")
    return q


def format_exact_rational(q: Fraction) -> str:
    """Format an exact Fraction canonically as 'p' or 'p/q'."""
    q = parse_exact_rational(q, "format_exact_rational")
    if q.denominator == 1:
        return str(q.numerator)
    return f"{q.numerator}/{q.denominator}"


def _check_ident(name: Any, ctx: str = "ident") -> str:
    if type(name) is not str or not _IDENT_RE.match(name):
        raise EpistemicSecurityError(f"{ctx}: invalid identifier {name!r}")
    return name


def _check_var(name: Any, ctx: str = "var") -> str:
    if type(name) is not str or not _VAR_RE.match(name):
        raise EpistemicSecurityError(f"{ctx}: invalid variable name {name!r}")
    return name


def _canonical_json_bytes(obj: Any) -> bytes:
    """Serialize strictly float-free canonical UTF-8 JSON bytes."""
    _assert_no_floats(obj, "canonical_json")
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=True, allow_nan=False).encode("utf-8")


def _assert_no_floats(obj: Any, ctx: str, depth: int = 0) -> None:
    """Strictly iterative validator forbidding floats, non-str keys, and nesting > 48."""
    stack: List[Tuple[Any, int]] = [(obj, depth)]
    while stack:
        cur, d = stack.pop()
        if d > 48:
            raise EpistemicSecurityError(f"{ctx}: JSON nesting depth exceeded")
        t = type(cur)
        if t is float:
            raise EpistemicSecurityError(f"{ctx}: floating-point value forbidden")
        if t is int:
            bl = cur.bit_length()
            if bl >= 14285 and abs(cur) >= _MAX_JSON_INT_BOUND:
                raise EpistemicSecurityError(f"{ctx}: JSON integer exceeds {MAX_JSON_INT_DIGITS} digits")
            continue
        if t in (type(None), bool, str):
            continue
        if t in (list, tuple):
            for item in cur:
                stack.append((item, d + 1))
            continue
        if t in (dict, MappingProxyType):
            for k, v in cur.items():
                if type(k) is not str:
                    raise EpistemicSecurityError(f"{ctx}: non-string dict key {k!r}")
                stack.append((v, d + 1))
            continue
        raise EpistemicSecurityError(f"{ctx}: unsupported JSON type {t.__name__}")


def sha256_canonical(obj: Any) -> str:
    return hashlib.sha256(_canonical_json_bytes(obj)).hexdigest()


def _json_strict_eq(a: Any, b: Any) -> bool:
    """Strictly type-safe JSON equality (forbids bool == int confusion such as True == 1)."""
    stack: List[Tuple[Any, Any]] = [(a, b)]
    while stack:
        x, y = stack.pop()
        if isinstance(x, MappingProxyType):
            x = dict(x)
        if isinstance(y, MappingProxyType):
            y = dict(y)
        if type(x) is tuple:
            x = list(x)
        if type(y) is tuple:
            y = list(y)
        if type(x) is not type(y):
            return False
        if type(x) is list:
            if len(x) != len(y):
                return False
            for xi, yi in zip(x, y):
                stack.append((xi, yi))
        elif type(x) is dict:
            if x.keys() != y.keys():
                return False
            for k in x:
                stack.append((x[k], y[k]))
        else:
            if x != y:
                return False
    return True


# ---- Exact Multivariate Sparse Polynomials Q[x_1, ..., x_k] ----

Monomial = Tuple[Tuple[str, int], ...]


def _canonical_monomial(pairs: Iterable[Tuple[str, int]]) -> Monomial:
    acc: Dict[str, int] = {}
    total_deg = 0
    for var, exp in pairs:
        if exp == 0:
            continue
        if type(exp) is not int or exp < 0:
            raise EpistemicSecurityError(f"negative/invalid monomial exponent: {exp!r}")
        acc[var] = acc.get(var, 0) + exp
        total_deg += exp
    if total_deg > MAX_POLY_DEGREE:
        raise EpistemicSecurityError(f"polynomial degree {total_deg} exceeds cap {MAX_POLY_DEGREE}")
    return tuple(sorted((v, e) for v, e in acc.items() if e > 0))


def _mul_monomials(m1: Monomial, m2: Monomial) -> Monomial:
    if not m1:
        return m2
    if not m2:
        return m1
    acc: Dict[str, int] = dict(m1)
    for v, e in m2:
        acc[v] = acc.get(v, 0) + e
    total = sum(acc.values())
    if total > MAX_POLY_DEGREE:
        raise EpistemicSecurityError(f"polynomial degree {total} exceeds cap {MAX_POLY_DEGREE}")
    return tuple(sorted(acc.items()))


class Poly:
    """Immutable exact multivariate sparse polynomial over Q."""

    __slots__ = ("_terms", "_vars")

    def __init__(self, terms: Mapping[Monomial, Fraction]) -> None:
        clean: Dict[Monomial, Fraction] = {}
        var_set: Set[str] = set()
        for mon, coeff in terms.items():
            q = parse_exact_rational(coeff, "Poly.coeff")
            if q == 0:
                continue
            cmon = _canonical_monomial(mon)
            for v, _ in cmon:
                var_set.add(v)
            prev = clean.get(cmon)
            new_q = q if prev is None else prev + q
            if new_q == 0:
                clean.pop(cmon, None)
            else:
                if (
                    new_q.numerator.bit_length() > MAX_RATIONAL_BITS
                    or new_q.denominator.bit_length() > MAX_RATIONAL_BITS
                ):
                    raise EpistemicSecurityError("polynomial coefficient bit-length cap exceeded")
                clean[cmon] = new_q
        if len(clean) > MAX_POLY_TERMS:
            raise EpistemicSecurityError(f"polynomial term count {len(clean)} exceeds cap {MAX_POLY_TERMS}")
        if len(var_set) > MAX_POLY_VARS:
            raise EpistemicSecurityError(f"polynomial variable count {len(var_set)} exceeds cap {MAX_POLY_VARS}")
        self._terms: Mapping[Monomial, Fraction] = MappingProxyType(clean)
        self._vars: FrozenSet[str] = frozenset(var_set)

    @classmethod
    def zero(cls) -> "Poly":
        return cls({})

    @classmethod
    def const(cls, value: Any) -> "Poly":
        q = parse_exact_rational(value, "Poly.const")
        return cls({(): q}) if q != 0 else cls({})

    @classmethod
    def var(cls, name: str) -> "Poly":
        _check_var(name, "Poly.var")
        return cls({((name, 1),): Fraction(1)})

    @property
    def terms(self) -> Mapping[Monomial, Fraction]:
        return self._terms

    @property
    def variables(self) -> FrozenSet[str]:
        return self._vars

    def is_zero(self) -> bool:
        return len(self._terms) == 0

    def is_const(self) -> bool:
        if not self._terms:
            return True
        return len(self._terms) == 1 and () in self._terms

    def const_value(self) -> Fraction:
        if not self.is_const():
            raise EpistemicSecurityError("polynomial is not constant")
        return self._terms.get((), Fraction(0))

    def degree(self, var: Optional[str] = None) -> int:
        if not self._terms:
            return -1
        if var is None:
            return max(sum(e for _, e in m) for m in self._terms)
        best = 0
        for m in self._terms:
            for v, e in m:
                if v == var and e > best:
                    best = e
        return best

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, Poly):
            return False
        return dict(self._terms) == dict(other._terms)

    def __neg__(self) -> "Poly":
        return Poly({m: -c for m, c in self._terms.items()})

    def add(self, other: "Poly", budget: Optional[ComputeBudget] = None) -> "Poly":
        if budget is not None:
            budget.charge(max(1, len(self._terms) + len(other._terms)))
        out = dict(self._terms)
        for m, c in other._terms.items():
            nv = out.get(m, Fraction(0)) + c
            if nv == 0:
                out.pop(m, None)
            else:
                out[m] = nv
        return Poly(out)

    def sub(self, other: "Poly", budget: Optional[ComputeBudget] = None) -> "Poly":
        return self.add(-other, budget=budget)

    def mul(self, other: "Poly", budget: Optional[ComputeBudget] = None) -> "Poly":
        if self.is_zero() or other.is_zero():
            if budget is not None:
                budget.charge(1)
            return Poly.zero()
        if budget is not None:
            budget.charge(max(1, len(self._terms) * len(other._terms)))
        out: Dict[Monomial, Fraction] = {}
        for m1, c1 in self._terms.items():
            for m2, c2 in other._terms.items():
                mm = _mul_monomials(m1, m2)
                nv = out.get(mm, Fraction(0)) + c1 * c2
                if nv == 0:
                    out.pop(mm, None)
                else:
                    out[mm] = nv
            if len(out) > MAX_POLY_TERMS:
                raise EpistemicSecurityError("intermediate polynomial term cap exceeded")
        return Poly(out)

    def pow(self, exp: int, budget: Optional[ComputeBudget] = None) -> "Poly":
        if type(exp) is not int or exp < 0 or exp > MAX_POLY_DEGREE:
            raise EpistemicSecurityError(f"invalid polynomial exponent: {exp!r}")
        if exp == 0:
            if budget is not None:
                budget.charge(1)
            return Poly.const(1)
        if self.is_zero():
            if budget is not None:
                budget.charge(1)
            return Poly.zero()
        res = Poly.const(1)
        base = self
        e = exp
        while e > 0:
            if e & 1:
                res = res.mul(base, budget=budget)
            e >>= 1
            if e:
                base = base.mul(base, budget=budget)
        return res

    def eval_var(self, var: str, val: Fraction, budget: Optional[ComputeBudget] = None) -> "Poly":
        q = parse_exact_rational(val, "Poly.eval_var")
        if budget is not None:
            budget.charge(max(1, len(self._terms)))
        out: Dict[Monomial, Fraction] = {}
        for m, c in self._terms.items():
            factor = Fraction(1)
            rem: List[Tuple[str, int]] = []
            for v, e in m:
                if v == var:
                    factor *= q ** e
                else:
                    rem.append((v, e))
            if factor == 0:
                continue
            rm = tuple(rem)
            nv = out.get(rm, Fraction(0)) + c * factor
            if nv == 0:
                out.pop(rm, None)
            else:
                out[rm] = nv
        return Poly(out)

    def eval_all(self, env: Mapping[str, Fraction], budget: Optional[ComputeBudget] = None) -> Fraction:
        cur = self
        for v in sorted(self._vars):
            if v not in env:
                raise EpistemicSecurityError(f"Poly.eval_all: missing variable {v!r}")
            cur = cur.eval_var(v, env[v], budget=budget)
        return cur.const_value()

    def subst_poly(self, var: str, repl: "Poly", budget: Optional[ComputeBudget] = None) -> "Poly":
        if var not in self._vars:
            if budget is not None:
                budget.charge(1)
            return self
        max_e = self.degree(var)
        pows: List[Poly] = [Poly.const(1)]
        for _ in range(max_e):
            pows.append(pows[-1].mul(repl, budget=budget))
        acc = Poly.zero()
        for m, c in self._terms.items():
            e_var = 0
            rem: List[Tuple[str, int]] = []
            for v, e in m:
                if v == var:
                    e_var = e
                else:
                    rem.append((v, e))
            term_poly = Poly({tuple(rem): c})
            acc = acc.add(term_poly.mul(pows[e_var], budget=budget), budget=budget)
        return acc

    def valuation_at_zero(self, var: str) -> int:
        """Largest k >= 0 such that var^k divides self, or -1 if self == 0."""
        if self.is_zero():
            return -1
        best: Optional[int] = None
        for m in self._terms:
            e_var = 0
            for v, e in m:
                if v == var:
                    e_var = e
                    break
            if best is None or e_var < best:
                best = e_var
        return 0 if best is None else best

    def div_by_var_power(self, var: str, k: int) -> "Poly":
        if k == 0:
            return self
        if type(k) is not int or k < 0:
            raise EpistemicSecurityError(f"invalid power k={k!r}")
        out: Dict[Monomial, Fraction] = {}
        for m, c in self._terms.items():
            found = 0
            rem: List[Tuple[str, int]] = []
            for v, e in m:
                if v == var:
                    found = e
                    if e > k:
                        rem.append((v, e - k))
                else:
                    rem.append((v, e))
            if found < k:
                raise EpistemicSecurityError(f"polynomial not divisible by {var}^{k}")
            out[tuple(rem)] = c
        return Poly(out)

    def coeff_of_var_power(self, var: str, k: int) -> "Poly":
        """Exact coefficient polynomial of var^k."""
        out: Dict[Monomial, Fraction] = {}
        for m, c in self._terms.items():
            e_var = 0
            rem: List[Tuple[str, int]] = []
            for v, e in m:
                if v == var:
                    e_var = e
                else:
                    rem.append((v, e))
            if e_var == k:
                out[tuple(rem)] = c
        return Poly(out)

    def univariate_coeffs(self, var: str) -> List[Fraction]:
        """Return [c_0, c_1, ..., c_d] for a univariate polynomial in `var`."""
        if self._vars - {var}:
            raise EpistemicSecurityError(f"polynomial has extra variables: {sorted(self._vars - {var})}")
        if self.is_zero():
            return []
        d = self.degree(var)
        coeffs = [Fraction(0)] * (d + 1)
        for m, c in self._terms.items():
            e = m[0][1] if m else 0
            coeffs[e] = c
        return coeffs

    def __repr__(self) -> str:
        if not self._terms:
            return "0"
        parts = []
        for m in sorted(self._terms.keys(), key=lambda x: (-sum(e for _, e in x), x)):
            c = self._terms[m]
            m_str = "*".join(v if e == 1 else f"{v}^{e}" for v, e in m)
            parts.append(f"{format_exact_rational(c)}*{m_str}" if m_str else format_exact_rational(c))
        return " + ".join(parts)


@dataclasses.dataclass(frozen=True)
class RatFunc:
    """Exact rational function num / den over Q[x_1, ..., x_k] with den != 0."""

    num: Poly
    den: Poly

    def __post_init__(self) -> None:
        if self.den.is_zero():
            raise EpistemicSecurityError("division by zero polynomial in RatFunc")
        # Normalize constant denominator or zero numerator cleanly
        if self.num.is_zero():
            object.__setattr__(self, "den", Poly.const(1))
        elif self.den.is_const():
            inv = Fraction(1) / self.den.const_value()
            object.__setattr__(self, "num", self.num.mul(Poly.const(inv)))
            object.__setattr__(self, "den", Poly.const(1))
        else:
            # Make leading denominator coefficient 1 for canonical scaling
            lead_m = min(self.den.terms.keys(), key=lambda m: (-sum(e for _, e in m), m))
            lead_c = self.den.terms[lead_m]
            if lead_c != 1:
                inv = Fraction(1) / lead_c
                object.__setattr__(self, "num", self.num.mul(Poly.const(inv)))
                object.__setattr__(self, "den", self.den.mul(Poly.const(inv)))

    @classmethod
    def from_poly(cls, p: Poly) -> "RatFunc":
        return cls(p, Poly.const(1))

    @classmethod
    def const(cls, q: Any) -> "RatFunc":
        return cls(Poly.const(q), Poly.const(1))

    @classmethod
    def var(cls, name: str) -> "RatFunc":
        return cls(Poly.var(name), Poly.const(1))

    def is_zero(self) -> bool:
        return self.num.is_zero()

    def is_const(self) -> bool:
        if self.num.is_zero():
            return True
        # Check if num = c * den
        if self.den.is_const():
            return self.num.is_const()
        lead_m = min(self.den.terms.keys(), key=lambda m: (-sum(e for _, e in m), m))
        if lead_m not in self.num.terms:
            return False
        c = self.num.terms[lead_m] / self.den.terms[lead_m]
        return self.num == self.den.mul(Poly.const(c))

    def const_value(self) -> Fraction:
        if self.num.is_zero():
            return Fraction(0)
        if self.den.is_const() and self.num.is_const():
            return self.num.const_value() / self.den.const_value()
        lead_m = min(self.den.terms.keys(), key=lambda m: (-sum(e for _, e in m), m))
        if lead_m in self.num.terms:
            c = self.num.terms[lead_m] / self.den.terms[lead_m]
            if self.num == self.den.mul(Poly.const(c)):
                return c
        raise EpistemicSecurityError("RatFunc is not constant")

    def equals(self, other: "RatFunc", budget: Optional[ComputeBudget] = None) -> bool:
        lhs = self.num.mul(other.den, budget=budget)
        rhs = other.num.mul(self.den, budget=budget)
        return lhs == rhs

    def add(self, other: "RatFunc", budget: Optional[ComputeBudget] = None) -> "RatFunc":
        if self.den == other.den:
            return RatFunc(self.num.add(other.num, budget=budget), self.den)
        n = self.num.mul(other.den, budget=budget).add(other.num.mul(self.den, budget=budget), budget=budget)
        d = self.den.mul(other.den, budget=budget)
        return RatFunc(n, d)

    def sub(self, other: "RatFunc", budget: Optional[ComputeBudget] = None) -> "RatFunc":
        if self.den == other.den:
            return RatFunc(self.num.sub(other.num, budget=budget), self.den)
        n = self.num.mul(other.den, budget=budget).sub(other.num.mul(self.den, budget=budget), budget=budget)
        d = self.den.mul(other.den, budget=budget)
        return RatFunc(n, d)

    def mul(self, other: "RatFunc", budget: Optional[ComputeBudget] = None) -> "RatFunc":
        return RatFunc(
            self.num.mul(other.num, budget=budget),
            self.den.mul(other.den, budget=budget),
        )

    def div(self, other: "RatFunc", budget: Optional[ComputeBudget] = None) -> "RatFunc":
        if other.num.is_zero():
            raise EpistemicSecurityError("division by zero RatFunc")
        return RatFunc(
            self.num.mul(other.den, budget=budget),
            self.den.mul(other.num, budget=budget),
        )

    def pow(self, exp: int, budget: Optional[ComputeBudget] = None) -> "RatFunc":
        if type(exp) is not int or abs(exp) > MAX_POLY_DEGREE:
            raise EpistemicSecurityError(f"invalid RatFunc exponent {exp!r}")
        if exp == 0:
            if budget is not None:
                budget.charge(1)
            return RatFunc.const(1)
        if exp > 0:
            return RatFunc(self.num.pow(exp, budget=budget), self.den.pow(exp, budget=budget))
        if self.num.is_zero():
            raise EpistemicSecurityError("negative power of zero RatFunc")
        return RatFunc(self.den.pow(-exp, budget=budget), self.num.pow(-exp, budget=budget))

    def subst_rat(self, var: str, repl: "RatFunc", budget: Optional[ComputeBudget] = None) -> "RatFunc":
        if var not in self.num.variables and var not in self.den.variables:
            if budget is not None:
                budget.charge(1)
            return self
        if repl.den.is_const():
            rp = repl.num.mul(Poly.const(Fraction(1) / repl.den.const_value()), budget=budget)
            return RatFunc(self.num.subst_poly(var, rp, budget=budget), self.den.subst_poly(var, rp, budget=budget))
        # Homogenize substitution P(N/D) = sum c * N^e * D^(M-e)
        d_num = self.num.degree(var)
        d_den = self.den.degree(var)
        m_deg = max(d_num, d_den, 0)
        num_pows = [Poly.const(1)]
        den_pows = [Poly.const(1)]
        for _ in range(m_deg):
            num_pows.append(num_pows[-1].mul(repl.num, budget=budget))
            den_pows.append(den_pows[-1].mul(repl.den, budget=budget))

        def _homog(p: Poly) -> Poly:
            acc = Poly.zero()
            for mon, c in p.terms.items():
                e_var = 0
                rem: List[Tuple[str, int]] = []
                for v, e in mon:
                    if v == var:
                        e_var = e
                    else:
                        rem.append((v, e))
                term = Poly({tuple(rem): c}).mul(num_pows[e_var], budget=budget).mul(
                    den_pows[m_deg - e_var], budget=budget
                )
                acc = acc.add(term, budget=budget)
            return acc

        return RatFunc(_homog(self.num), _homog(self.den))

    def eval_limit(self, var: str, target: "RatFunc", budget: Optional[ComputeBudget] = None) -> "RatFunc":
        """Exact algebraic limit lim_{var -> target} self via valuation cancellation.

        Zero calculus rules, zero floats: shifts var = target + u, computes exact
        valuations a = val_u(num), b = val_u(den), cancels u^a when a == b, and
        evaluates strictly at u = 0.
        """
        if var in target.num.variables or var in target.den.variables:
            raise EpistemicSecurityError("limit target must not depend on bound limit variable")
        shift_var = "__lim_u"
        used_vars = self.num.variables | self.den.variables | target.num.variables | target.den.variables
        idx = 0
        while shift_var in used_vars:
            idx += 1
            shift_var = f"__lim_u{idx}"
        shifted = self.subst_rat(var, target.add(RatFunc.var(shift_var), budget=budget), budget=budget)
        if shifted.num.is_zero():
            return RatFunc.const(0)
        a = shifted.num.valuation_at_zero(shift_var)
        b = shifted.den.valuation_at_zero(shift_var)
        if a < b:
            raise EpistemicSecurityError(f"limit diverges as {var} -> target (pole order {b - a})")
        if a > b:
            return RatFunc.const(0)
        n_cancel = shifted.num.div_by_var_power(shift_var, a)
        d_cancel = shifted.den.div_by_var_power(shift_var, b)
        n0 = n_cancel.eval_var(shift_var, Fraction(0), budget=budget)
        d0 = d_cancel.eval_var(shift_var, Fraction(0), budget=budget)
        if d0.is_zero():
            raise EpistemicSecurityError("limit denominator vanished after cancellation")
        return RatFunc(n0, d0)


# ---- Exact Expr AST Constructors & Validation ----

Expr = Dict[str, Any]


def e_const(val: Any) -> Expr:
    return {"op": "const", "val": format_exact_rational(parse_exact_rational(val, "e_const"))}


def e_var(name: str) -> Expr:
    return {"op": "var", "name": _check_var(name, "e_var")}


def e_bin(op: str, left: Expr, right: Expr) -> Expr:
    if op not in ("add", "sub", "mul", "div"):
        raise EpistemicSecurityError(f"invalid binary op: {op!r}")
    return {"op": op, "args": [left, right]}


def e_add(a: Expr, b: Expr) -> Expr:
    return e_bin("add", a, b)


def e_sub(a: Expr, b: Expr) -> Expr:
    return e_bin("sub", a, b)


def e_mul(a: Expr, b: Expr) -> Expr:
    return e_bin("mul", a, b)


def e_div(a: Expr, b: Expr) -> Expr:
    return e_bin("div", a, b)


def e_pow(base: Expr, exp: int) -> Expr:
    if type(exp) is not int or abs(exp) > MAX_POLY_DEGREE:
        raise EpistemicSecurityError(f"invalid e_pow exponent: {exp!r}")
    return {"op": "pow", "base": base, "exp": exp}


def e_subst(body: Expr, var: str, repl: Expr) -> Expr:
    return {"op": "subst", "body": body, "var": _check_var(var, "e_subst"), "repl": repl}


def e_lim(var: str, target: Expr, body: Expr) -> Expr:
    return {"op": "lim", "var": _check_var(var, "e_lim"), "target": target, "body": body}


def e_call(name: str, args: Sequence[Expr]) -> Expr:
    return {"op": "call", "name": _check_ident(name, "e_call"), "args": list(args)}


def e_hole(idx: int) -> Expr:
    if type(idx) is not int or idx < 0 or idx >= 64:
        raise EpistemicSecurityError(f"invalid hole index: {idx!r}")
    return {"op": "hole", "idx": idx}


def validate_expr(expr: Any, *, allow_holes: bool = False) -> Tuple[int, int]:
    """Strictly iterative fail-closed Expr AST validator; return (node_count, max_depth)."""
    nodes = 0
    max_d = 0
    stack: List[Tuple[Any, int]] = [(expr, 1)]
    while stack:
        node, depth = stack.pop()
        if depth > MAX_AST_DEPTH:
            raise EpistemicSecurityError(f"AST depth exceeds cap ({MAX_AST_DEPTH})")
        if type(node) is not dict:
            raise EpistemicSecurityError(f"Expr node must be dict, got {type(node).__name__}")
        op = node.get("op")
        if type(op) is not str or op not in ALLOWED_EXPR_OPS:
            raise EpistemicSecurityError(f"unknown Expr op: {op!r}")
        nodes += 1
        if nodes > MAX_AST_NODES:
            raise EpistemicSecurityError(f"AST node count exceeds cap ({MAX_AST_NODES})")
        if depth > max_d:
            max_d = depth

        if op == "const":
            if set(node.keys()) != {"op", "val"}:
                raise EpistemicSecurityError("const node has unexpected keys")
            parse_exact_rational(node["val"], "Expr.const")
        elif op == "var":
            if set(node.keys()) != {"op", "name"}:
                raise EpistemicSecurityError("var node has unexpected keys")
            _check_var(node["name"], "Expr.var")
        elif op in ("add", "sub", "mul", "div"):
            if set(node.keys()) != {"op", "args"}:
                raise EpistemicSecurityError(f"{op} node has unexpected keys")
            args = node["args"]
            if type(args) is not list or len(args) != 2:
                raise EpistemicSecurityError(f"{op} node must have exactly 2 args")
            stack.append((args[1], depth + 1))
            stack.append((args[0], depth + 1))
        elif op == "pow":
            if set(node.keys()) != {"op", "base", "exp"}:
                raise EpistemicSecurityError("pow node has unexpected keys")
            exp = node["exp"]
            if type(exp) is not int or abs(exp) > MAX_POLY_DEGREE:
                raise EpistemicSecurityError(f"pow exponent out of bounds: {exp!r}")
            stack.append((node["base"], depth + 1))
        elif op == "subst":
            if set(node.keys()) != {"op", "body", "var", "repl"}:
                raise EpistemicSecurityError("subst node has unexpected keys")
            vname = _check_var(node["var"], "Expr.subst.var")
            if not allow_holes and vname.startswith("__param_"):
                raise EpistemicSecurityError("macro parameter placeholder forbidden in closed expression")
            stack.append((node["repl"], depth + 1))
            stack.append((node["body"], depth + 1))
        elif op == "lim":
            if set(node.keys()) != {"op", "var", "target", "body"}:
                raise EpistemicSecurityError("lim node has unexpected keys")
            _check_var(node["var"], "Expr.lim.var")
            stack.append((node["body"], depth + 1))
            stack.append((node["target"], depth + 1))
        elif op == "call":
            if set(node.keys()) != {"op", "name", "args"}:
                raise EpistemicSecurityError("call node has unexpected keys")
            _check_ident(node["name"], "Expr.call.name")
            args = node["args"]
            if type(args) is not list or not (1 <= len(args) <= 8):
                raise EpistemicSecurityError("call node must have 1..8 args")
            for a in reversed(args):
                stack.append((a, depth + 1))
        elif op == "hole":
            if not allow_holes:
                raise EpistemicSecurityError("hole node forbidden in ground/closed expression")
            if set(node.keys()) != {"op", "idx"}:
                raise EpistemicSecurityError("hole node has unexpected keys")
            idx = node["idx"]
            if type(idx) is not int or not (0 <= idx < 64):
                raise EpistemicSecurityError(f"invalid hole index: {idx!r}")
    return nodes, max_d


def expr_size(expr: Expr) -> int:
    nodes, _ = validate_expr(expr, allow_holes=True)
    return nodes


def free_vars(expr: Expr) -> Set[str]:
    """Return free variable names of an Expr AST."""
    op = expr["op"]
    if op == "const" or op == "hole":
        return set()
    if op == "var":
        return {expr["name"]}
    if op in ("add", "sub", "mul", "div"):
        return free_vars(expr["args"][0]) | free_vars(expr["args"][1])
    if op == "pow":
        return free_vars(expr["base"])
    if op == "subst":
        return (free_vars(expr["body"]) - {expr["var"]}) | free_vars(expr["repl"])
    if op == "lim":
        return free_vars(expr["target"]) | (free_vars(expr["body"]) - {expr["var"]})
    if op == "call":
        out: Set[str] = set()
        for a in expr["args"]:
            out |= free_vars(a)
        return out
    raise EpistemicSecurityError(f"unknown op in free_vars: {op!r}")


def _fresh_var(avoid: Set[str], prefix: str = "_v") -> str:
    i = 0
    while True:
        cand = f"{prefix}{i}"
        if cand not in avoid:
            return cand
        i += 1


def subst_expr(expr: Expr, var: str, repl: Expr) -> Expr:
    """Capture-avoiding syntactic substitution expr[var := repl] with incremental AST size/depth caps."""
    repl_nodes, repl_depth = validate_expr(repl, allow_holes=True)
    repl_fvs = free_vars(repl)
    rem_nodes = [MAX_AST_NODES]

    def _charge(n: int, depth: int) -> None:
        if depth > MAX_AST_DEPTH:
            raise EpistemicSecurityError(f"subst_expr depth exceeds {MAX_AST_DEPTH}")
        rem_nodes[0] -= n
        if rem_nodes[0] < 0:
            raise EpistemicSecurityError(f"subst_expr node count exceeds {MAX_AST_NODES}")

    def _sub(node: Expr, target_var: str, replacement: Expr, r_nodes: int, r_depth: int, r_fvs: Set[str], depth: int) -> Expr:
        if depth > MAX_AST_DEPTH:
            raise EpistemicSecurityError(f"subst_expr depth exceeds {MAX_AST_DEPTH}")
        op = node["op"]
        if op == "const" or op == "hole":
            _charge(1, depth)
            return dict(node)
        if op == "var":
            if node["name"] == target_var:
                _charge(r_nodes, depth + r_depth - 1)
                return _deep_copy_json(replacement)
            _charge(1, depth)
            return dict(node)
        if op in ("add", "sub", "mul", "div"):
            _charge(1, depth)
            return {
                "op": op,
                "args": [
                    _sub(node["args"][0], target_var, replacement, r_nodes, r_depth, r_fvs, depth + 1),
                    _sub(node["args"][1], target_var, replacement, r_nodes, r_depth, r_fvs, depth + 1),
                ],
            }
        if op == "pow":
            _charge(1, depth)
            return {
                "op": "pow",
                "base": _sub(node["base"], target_var, replacement, r_nodes, r_depth, r_fvs, depth + 1),
                "exp": node["exp"],
            }
        if op == "subst":
            _charge(1, depth)
            bvar = node["var"]
            new_repl = _sub(node["repl"], target_var, replacement, r_nodes, r_depth, r_fvs, depth + 1)
            if bvar == target_var:
                bn, bd = validate_expr(node["body"], allow_holes=True)
                _charge(bn, depth + bd)
                return {"op": "subst", "body": _deep_copy_json(node["body"]), "var": bvar, "repl": new_repl}
            body = node["body"]
            if bvar in r_fvs:
                fresh = _fresh_var(r_fvs | free_vars(body) | {target_var, bvar})
                body = subst_expr(body, bvar, e_var(fresh))
                bvar = fresh
            return {
                "op": "subst",
                "body": _sub(body, target_var, replacement, r_nodes, r_depth, r_fvs, depth + 1),
                "var": bvar,
                "repl": new_repl,
            }
        if op == "lim":
            _charge(1, depth)
            bvar = node["var"]
            new_target = _sub(node["target"], target_var, replacement, r_nodes, r_depth, r_fvs, depth + 1)
            if bvar == target_var:
                bn, bd = validate_expr(node["body"], allow_holes=True)
                _charge(bn, depth + bd)
                return {"op": "lim", "var": bvar, "target": new_target, "body": _deep_copy_json(node["body"])}
            body = node["body"]
            if bvar in r_fvs:
                fresh = _fresh_var(r_fvs | free_vars(body) | {target_var, bvar})
                body = subst_expr(body, bvar, e_var(fresh))
                bvar = fresh
            return {
                "op": "lim",
                "var": bvar,
                "target": new_target,
                "body": _sub(body, target_var, replacement, r_nodes, r_depth, r_fvs, depth + 1),
            }
        if op == "call":
            _charge(1, depth)
            return {
                "op": "call",
                "name": node["name"],
                "args": [_sub(a, target_var, replacement, r_nodes, r_depth, r_fvs, depth + 1) for a in node["args"]],
            }
        raise EpistemicSecurityError(f"unknown op in subst_expr: {op!r}")

    return _sub(expr, var, repl, repl_nodes, repl_depth, repl_fvs, 1)


def instantiate_holes(template: Expr, bindings: Sequence[Expr]) -> Expr:
    """Capture-avoiding replacement of hole(i) nodes with bindings[i] with incremental AST size/depth caps."""
    b_metrics: List[Tuple[int, int]] = []
    binding_fvs: Set[str] = set()
    for b in bindings:
        b_metrics.append(validate_expr(b, allow_holes=True))
        binding_fvs |= free_vars(b)
    rem_nodes = [MAX_AST_NODES]

    def _charge(n: int, depth: int) -> None:
        if depth > MAX_AST_DEPTH:
            raise EpistemicSecurityError(f"instantiate_holes depth exceeds {MAX_AST_DEPTH}")
        rem_nodes[0] -= n
        if rem_nodes[0] < 0:
            raise EpistemicSecurityError(f"instantiate_holes node count exceeds {MAX_AST_NODES}")

    def _inst(node: Expr, depth: int) -> Expr:
        if depth > MAX_AST_DEPTH:
            raise EpistemicSecurityError(f"instantiate_holes depth exceeds {MAX_AST_DEPTH}")
        op = node["op"]
        if op == "const" or op == "var":
            _charge(1, depth)
            return dict(node)
        if op == "hole":
            idx = node["idx"]
            if idx >= len(bindings):
                raise EpistemicSecurityError(f"hole index {idx} out of range (len={len(bindings)})")
            bn, bd = b_metrics[idx]
            _charge(bn, depth + bd - 1)
            return _deep_copy_json(bindings[idx])
        if op in ("add", "sub", "mul", "div"):
            _charge(1, depth)
            return {"op": op, "args": [_inst(node["args"][0], depth + 1), _inst(node["args"][1], depth + 1)]}
        if op == "pow":
            _charge(1, depth)
            return {"op": "pow", "base": _inst(node["base"], depth + 1), "exp": node["exp"]}
        if op == "subst":
            _charge(1, depth)
            vname = node["var"]
            body = node["body"]
            if vname.startswith("__param_"):
                m = _PARAM_VAR_RE.match(vname)
                if not m:
                    raise EpistemicSecurityError(f"malformed subst parameter variable: {vname!r}")
                pidx = int(m.group(1))
                if pidx >= len(bindings) or bindings[pidx].get("op") != "var":
                    raise EpistemicSecurityError(f"subst variable parameter {vname} must bind to a var")
                vname = bindings[pidx]["name"]
            elif vname in binding_fvs:
                fresh = _fresh_var(binding_fvs | free_vars(body) | {vname}, prefix="_sb")
                body = subst_expr(body, vname, e_var(fresh))
                vname = fresh
            return {"op": "subst", "body": _inst(body, depth + 1), "var": vname, "repl": _inst(node["repl"], depth + 1)}
        if op == "lim":
            _charge(1, depth)
            bvar = node["var"]
            body = node["body"]
            if bvar in binding_fvs:
                fresh = _fresh_var(binding_fvs | free_vars(body) | {bvar}, prefix="_lm")
                body = subst_expr(body, bvar, e_var(fresh))
                bvar = fresh
            return {"op": "lim", "var": bvar, "target": _inst(node["target"], depth + 1), "body": _inst(body, depth + 1)}
        if op == "call":
            _charge(1, depth)
            return {"op": "call", "name": node["name"], "args": [_inst(a, depth + 1) for a in node["args"]]}
        raise EpistemicSecurityError(f"unknown op in instantiate_holes: {op!r}")

    return _inst(template, 1)


def debruijn_canonical(expr: Expr, *, normalize_free_vars: bool = False) -> Dict[str, Any]:
    """Produce a de Bruijn alpha-invariant canonical AST representation."""
    free_map: Dict[str, str] = {}

    def _norm(node: Expr, env: List[str]) -> Dict[str, Any]:
        op = node["op"]
        if op == "const":
            return {"op": "const", "val": format_exact_rational(parse_exact_rational(node["val"]))}
        if op == "hole":
            return {"op": "hole", "idx": node["idx"]}
        if op == "var":
            v = node["name"]
            for i in range(len(env) - 1, -1, -1):
                if env[i] == v:
                    return {"op": "bvar", "idx": len(env) - 1 - i}
            if normalize_free_vars:
                if v not in free_map:
                    free_map[v] = f"f{len(free_map)}"
                return {"op": "var", "name": free_map[v]}
            return {"op": "var", "name": v}
        if op in ("add", "sub", "mul", "div"):
            return {"op": op, "args": [_norm(node["args"][0], env), _norm(node["args"][1], env)]}
        if op == "pow":
            return {"op": "pow", "base": _norm(node["base"], env), "exp": node["exp"]}
        if op == "subst":
            repl_n = _norm(node["repl"], env)
            body_n = _norm(node["body"], env + [node["var"]])
            return {"op": "subst", "body": body_n, "repl": repl_n}
        if op == "lim":
            target_n = _norm(node["target"], env)
            body_n = _norm(node["body"], env + [node["var"]])
            return {"op": "lim", "target": target_n, "body": body_n}
        if op == "call":
            return {"op": "call", "name": node["name"], "args": [_norm(a, env) for a in node["args"]]}
        raise EpistemicSecurityError(f"unknown op in debruijn_canonical: {op!r}")

    return _norm(expr, [])


def expr_structural_sha256(expr: Expr, *, normalize_free_vars: bool = False) -> str:
    validate_expr(expr, allow_holes=True)
    return sha256_canonical(debruijn_canonical(expr, normalize_free_vars=normalize_free_vars))


# ---- Declarative Operator Definitions (OPDEF) ----

@dataclasses.dataclass(frozen=True)
class OperatorDef:
    """Declarative user/model-defined operator stored as data in NAGI-TKF OPDF."""

    op_id: str
    kind: str  # "MACRO_SCHEMA" or "ALGEBRA_EXTENSION"
    params: Tuple[str, ...]
    body: Optional[Expr] = None  # Required for MACRO_SCHEMA
    extension_spec: Optional[Mapping[str, Any]] = None  # Required for ALGEBRA_EXTENSION

    def to_dict(self) -> Dict[str, Any]:
        out: Dict[str, Any] = {
            "op_id": self.op_id,
            "kind": self.kind,
            "params": list(self.params),
        }
        if self.body is not None:
            out["body"] = self.body
        if self.extension_spec is not None:
            out["extension_spec"] = dict(self.extension_spec)
        return out

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any]) -> "OperatorDef":
        if type(raw) is not dict:
            raise EpistemicSecurityError("OperatorDef must be dict")
        allowed = {"op_id", "kind", "params", "body", "extension_spec"}
        if not set(raw.keys()).issubset(allowed):
            raise EpistemicSecurityError(f"OperatorDef has unknown keys: {sorted(set(raw.keys()) - allowed)}")
        op_id = _check_ident(raw.get("op_id"), "OperatorDef.op_id")
        kind = raw.get("kind")
        if kind not in ("MACRO_SCHEMA", "ALGEBRA_EXTENSION"):
            raise EpistemicSecurityError(f"unsupported OperatorDef kind: {kind!r}")
        params = raw.get("params")
        if type(params) is not list or not (1 <= len(params) <= 8):
            raise EpistemicSecurityError("OperatorDef.params must be a non-empty list of 1..8 names")
        clean_params = tuple(_check_var(p, "OperatorDef.param") for p in params)
        if len(set(clean_params)) != len(clean_params):
            raise EpistemicSecurityError("OperatorDef.params must be distinct")
        if kind == "MACRO_SCHEMA":
            if "body" not in raw or "extension_spec" in raw:
                raise EpistemicSecurityError("MACRO_SCHEMA requires 'body' and forbids 'extension_spec'")
            body = raw["body"]
            validate_expr(body, allow_holes=True)
            if free_vars(body):
                raise EpistemicSecurityError(
                    f"MACRO_SCHEMA body must be closed (no free variables): {sorted(free_vars(body))}"
                )
            return cls(op_id=op_id, kind=kind, params=clean_params, body=body)
        if "extension_spec" not in raw or "body" in raw:
            raise EpistemicSecurityError("ALGEBRA_EXTENSION requires 'extension_spec' and forbids 'body'")
        spec = raw["extension_spec"]
        if type(spec) is not dict:
            raise EpistemicSecurityError("extension_spec must be dict")
        _assert_no_floats(spec, "extension_spec")
        ext_kind = spec.get("extension_kind")
        if ext_kind not in ("DUAL_RING_Q_EPS2", "TENSOR_BORDER_APOLARITY"):
            raise EpistemicSecurityError(f"unsupported extension_kind: {ext_kind!r}")
        if ext_kind == "DUAL_RING_Q_EPS2" and len(clean_params) != 2:
            raise EpistemicSecurityError("DUAL_RING_Q_EPS2 requires exactly 2 params")
        return cls(op_id=op_id, kind=kind, params=clean_params, extension_spec=MappingProxyType(dict(spec)))

    def structural_sha256(self) -> str:
        if self.kind == "MACRO_SCHEMA":
            assert self.body is not None
            payload = {
                "kind": self.kind,
                "arity": len(self.params),
                "body_db": debruijn_canonical(self.body, normalize_free_vars=False),
            }
        else:
            payload = {
                "kind": self.kind,
                "arity": len(self.params),
                "extension_spec": dict(self.extension_spec or {}),
            }
        return sha256_canonical(payload)

    def mdl_cost(self) -> int:
        if self.kind == "MACRO_SCHEMA" and self.body is not None:
            return 2 + len(self.params) + expr_size(self.body)
        return 4 + len(self.params) + len(dict(self.extension_spec or {}))


# ---- Shared Evaluation Budget & Dual-Number Ring Q(x)[eps]/(eps^2) Evaluator ----

@dataclasses.dataclass
class _EvalBudget:
    """Shared mutable total-expansion and total-visited-node budget across one eval_expr_exact call."""

    rem_expansions: int = MAX_OP_EXPAND_FUEL
    rem_nodes: int = MAX_EVAL_NODES

    def charge_node(self) -> None:
        self.rem_nodes -= 1
        if self.rem_nodes < 0:
            raise EpistemicSecurityError(f"expression evaluation node budget exceeded ({MAX_EVAL_NODES})")

    def charge_expansion(self) -> None:
        self.rem_expansions -= 1
        if self.rem_expansions < 0:
            raise EpistemicSecurityError("expression evaluation expansion fuel exhausted")


def _eval_dual_ring_expr(
    expr: Expr,
    wrt_var: str,
    op_defs: Mapping[str, OperatorDef],
    budget: Optional[ComputeBudget] = None,
    eb: Optional[_EvalBudget] = None,
) -> Tuple[RatFunc, RatFunc]:
    """Strictly iterative evaluator for (val, eps_coeff) in Q(vars)[eps]/(eps^2)."""
    eval_b = eb if eb is not None else _EvalBudget()
    tasks: List[Tuple[str, Any]] = [("EVAL", expr)]
    vals: List[Tuple[RatFunc, RatFunc]] = []
    while tasks:
        kind, payload = tasks.pop()
        if kind == "EVAL":
            node: Expr = payload
            eval_b.charge_node()
            op = node["op"]
            if op == "const":
                if budget is not None:
                    budget.charge(1)
                vals.append((RatFunc.const(parse_exact_rational(node["val"])), RatFunc.const(0)))
            elif op == "var":
                if budget is not None:
                    budget.charge(1)
                v = node["name"]
                vals.append((RatFunc.var(v), RatFunc.const(1 if v == wrt_var else 0)))
            elif op in ("add", "sub", "mul", "div"):
                tasks.append(("BIN", op))
                tasks.append(("EVAL", node["args"][1]))
                tasks.append(("EVAL", node["args"][0]))
            elif op == "pow":
                tasks.append(("POW", node["exp"]))
                tasks.append(("EVAL", node["base"]))
            elif op == "subst":
                eval_b.charge_expansion()
                reduced = subst_expr(node["body"], node["var"], node["repl"])
                validate_expr(reduced, allow_holes=False)
                tasks.append(("EVAL", reduced))
            elif op == "call":
                eval_b.charge_expansion()
                expanded = expand_one_op_call(node, op_defs)
                tasks.append(("EVAL", expanded))
            else:
                raise EpistemicSecurityError(f"dual ring evaluator does not accept op {op!r}")
        elif kind == "BIN":
            v2, d2 = vals.pop()
            v1, d1 = vals.pop()
            if payload == "add":
                vals.append((v1.add(v2, budget=budget), d1.add(d2, budget=budget)))
            elif payload == "sub":
                vals.append((v1.sub(v2, budget=budget), d1.sub(d2, budget=budget)))
            elif payload == "mul":
                val = v1.mul(v2, budget=budget)
                dval = d1.mul(v2, budget=budget).add(v1.mul(d2, budget=budget), budget=budget)
                vals.append((val, dval))
            elif payload == "div":
                val = v1.div(v2, budget=budget)
                num = d1.mul(v2, budget=budget).sub(v1.mul(d2, budget=budget), budget=budget)
                den = v2.mul(v2, budget=budget)
                vals.append((val, num.div(den, budget=budget)))
        elif kind == "POW":
            vb, db = vals.pop()
            k: int = payload
            if k == 0:
                vals.append((RatFunc.const(1), RatFunc.const(0)))
            else:
                val = vb.pow(k, budget=budget)
                dval = RatFunc.const(k).mul(vb.pow(k - 1, budget=budget), budget=budget).mul(db, budget=budget)
                vals.append((val, dval))
    if len(vals) != 1:
        raise EpistemicSecurityError("dual ring evaluator stack invariant violated")
    return vals[0]


def expand_one_op_call(expr: Expr, op_defs: Mapping[str, OperatorDef]) -> Expr:
    """Expand a single MACRO_SCHEMA OPDEF call deterministically."""
    if expr.get("op") != "call":
        raise EpistemicSecurityError("expand_one_op_call requires a call expr")
    name = expr["name"]
    if name not in op_defs:
        raise EpistemicSecurityError(f"undeclared operator {name!r}")
    op_def = op_defs[name]
    args = expr["args"]
    if len(args) != len(op_def.params):
        raise EpistemicSecurityError(
            f"operator {name!r} expects {len(op_def.params)} args, got {len(args)}"
        )
    if op_def.kind != "MACRO_SCHEMA" or op_def.body is None:
        raise EpistemicSecurityError(f"operator {name!r} is not a MACRO_SCHEMA")
    expanded = instantiate_holes(op_def.body, args)
    validate_expr(expanded, allow_holes=False)
    return expanded


def eval_expr_exact(
    expr: Expr,
    op_defs: Optional[Mapping[str, OperatorDef]] = None,
    budget: Optional[ComputeBudget] = None,
    fuel: int = MAX_OP_EXPAND_FUEL,
) -> RatFunc:
    """Strictly iterative evaluator for any ground/symbolic Expr AST to an exact RatFunc over Q(vars).

    Uses ZERO floats, ZERO native recursion, and ZERO built-in calculus rules: limits are evaluated
    purely by exact shifted-polynomial valuation cancellation; OPDEF calls are expanded purely from
    the caller's verified op_defs table under a shared mutable expansion and node budget.
    """
    validate_expr(expr, allow_holes=False)
    ops = op_defs or {}
    eval_b = _EvalBudget(rem_expansions=fuel, rem_nodes=MAX_EVAL_NODES)
    tasks: List[Tuple[str, Any]] = [("EVAL", expr)]
    vals: List[RatFunc] = []

    while tasks:
        kind, payload = tasks.pop()
        if kind == "EVAL":
            node: Expr = payload
            eval_b.charge_node()
            op = node["op"]
            if op == "const":
                if budget is not None:
                    budget.charge(1)
                vals.append(RatFunc.const(parse_exact_rational(node["val"])))
            elif op == "var":
                if budget is not None:
                    budget.charge(1)
                vals.append(RatFunc.var(node["name"]))
            elif op in ("add", "sub", "mul", "div"):
                tasks.append(("BIN", op))
                tasks.append(("EVAL", node["args"][1]))
                tasks.append(("EVAL", node["args"][0]))
            elif op == "pow":
                tasks.append(("POW", node["exp"]))
                tasks.append(("EVAL", node["base"]))
            elif op == "subst":
                eval_b.charge_expansion()
                reduced = subst_expr(node["body"], node["var"], node["repl"])
                validate_expr(reduced, allow_holes=False)
                tasks.append(("EVAL", reduced))
            elif op == "lim":
                tasks.append(("LIM", node["var"]))
                tasks.append(("EVAL", node["body"]))
                tasks.append(("EVAL", node["target"]))
            elif op == "call":
                name = node["name"]
                if name not in ops:
                    raise EpistemicSecurityError(f"undeclared operator in eval_expr_exact: {name!r}")
                op_def = ops[name]
                if op_def.kind == "MACRO_SCHEMA":
                    eval_b.charge_expansion()
                    expanded = expand_one_op_call(node, ops)
                    tasks.append(("EVAL", expanded))
                elif op_def.kind == "ALGEBRA_EXTENSION":
                    spec = op_def.extension_spec or {}
                    if spec.get("extension_kind") == "DUAL_RING_Q_EPS2":
                        args = node["args"]
                        if len(args) != 2 or args[1].get("op") != "var":
                            raise EpistemicSecurityError("DUAL_RING_Q_EPS2 expects (expr, var)")
                        eval_b.charge_expansion()
                        _, dval = _eval_dual_ring_expr(args[0], args[1]["name"], ops, budget, eval_b)
                        vals.append(dval)
                    else:
                        raise EpistemicSecurityError(
                            f"extension {spec.get('extension_kind')!r} is not scalar-evaluable"
                        )
                else:
                    raise EpistemicSecurityError(f"unsupported operator kind {op_def.kind!r}")
            else:
                raise EpistemicSecurityError(f"cannot evaluate op {op!r}")
        elif kind == "BIN":
            rhs_rf = vals.pop()
            lhs_rf = vals.pop()
            if payload == "add":
                vals.append(lhs_rf.add(rhs_rf, budget=budget))
            elif payload == "sub":
                vals.append(lhs_rf.sub(rhs_rf, budget=budget))
            elif payload == "mul":
                vals.append(lhs_rf.mul(rhs_rf, budget=budget))
            elif payload == "div":
                vals.append(lhs_rf.div(rhs_rf, budget=budget))
        elif kind == "POW":
            base_rf = vals.pop()
            vals.append(base_rf.pow(payload, budget=budget))
        elif kind == "LIM":
            b_rf = vals.pop()
            t_rf = vals.pop()
            vals.append(b_rf.eval_limit(payload, t_rf, budget=budget))

    if len(vals) != 1:
        raise EpistemicSecurityError("expression evaluator stack invariant violated")
    return vals[0]


# ---- Knowledge Records & Proof Objects ----

@dataclasses.dataclass(frozen=True)
class KnowledgeRecord:
    """Self-contained proof-carrying knowledge object for NAGI-TKF v1-rc1."""

    record_id: str
    kind: str  # One of ALLOWED_RECORD_KINDS
    title: str
    assumptions: Tuple[str, ...]
    uses: Tuple[str, ...]
    statement: Mapping[str, Any]
    steps: Tuple[Mapping[str, Any], ...]
    operator_def: Optional[OperatorDef] = None
    metadata: Mapping[str, Any] = dataclasses.field(default_factory=lambda: MappingProxyType({}))

    def to_dict(self) -> Dict[str, Any]:
        out: Dict[str, Any] = {
            "record_id": self.record_id,
            "kind": self.kind,
            "title": self.title,
            "assumptions": list(self.assumptions),
            "uses": list(self.uses),
            "statement": _deep_copy_json(self.statement),
            "steps": [_deep_copy_json(s) for s in self.steps],
            "metadata": _deep_copy_json(self.metadata),
        }
        if self.operator_def is not None:
            out["operator_def"] = self.operator_def.to_dict()
        return out

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any]) -> "KnowledgeRecord":
        if type(raw) is not dict:
            raise EpistemicSecurityError("KnowledgeRecord must be dict")
        required = {"record_id", "kind", "title", "assumptions", "uses", "statement", "steps", "metadata"}
        optional = {"operator_def"}
        keys = set(raw.keys())
        if not required.issubset(keys) or not keys.issubset(required | optional):
            raise EpistemicSecurityError(f"KnowledgeRecord invalid keys: {sorted(keys)}")
        _assert_no_floats(raw, "KnowledgeRecord")
        rid = _check_ident(raw["record_id"], "record_id")
        kind = raw["kind"]
        if type(kind) is not str or kind not in ALLOWED_RECORD_KINDS:
            raise EpistemicSecurityError(f"invalid record kind: {kind!r}")
        title = raw["title"]
        if type(title) is not str or not title or len(title) > 256:
            raise EpistemicSecurityError("invalid title")
        assumptions = raw["assumptions"]
        if type(assumptions) is not list or not all(type(a) is str and len(a) <= MAX_TEXT_LEN for a in assumptions):
            raise EpistemicSecurityError("assumptions must be list[str]")
        uses = raw["uses"]
        if type(uses) is not list or not all(type(u) is str for u in uses):
            raise EpistemicSecurityError("uses must be list[str]")
        clean_uses = tuple(_check_ident(u, "uses") for u in uses)
        if len(set(clean_uses)) != len(clean_uses):
            raise EpistemicSecurityError(f"duplicate uses in {rid!r}")
        if rid in clean_uses:
            raise EpistemicSecurityError(f"self-cycle in uses of {rid!r}")
        stmt = raw["statement"]
        if type(stmt) is not dict:
            raise EpistemicSecurityError("statement must be dict")
        steps = raw["steps"]
        if type(steps) is not list or len(steps) > MAX_PROOF_STEPS:
            raise EpistemicSecurityError("steps must be bounded list")
        for s in steps:
            if type(s) is not dict:
                raise EpistemicSecurityError("each step must be dict")
        meta = raw["metadata"]
        if type(meta) is not dict:
            raise EpistemicSecurityError("metadata must be dict")
        op_def: Optional[OperatorDef] = None
        if "operator_def" in raw:
            op_def = OperatorDef.from_dict(raw["operator_def"])
        return cls(
            record_id=rid,
            kind=kind,
            title=title,
            assumptions=tuple(assumptions),
            uses=clean_uses,
            statement=_freeze_json(stmt),
            steps=tuple(_freeze_json(s) for s in steps),
            operator_def=op_def,
            metadata=_freeze_json(meta),
        )

    def record_sha256(self) -> str:
        return sha256_canonical(self.to_dict())

    def structural_sha256(self) -> str:
        """Alpha-invariant structural hash of statement + operator_def (excluding title/metadata)."""
        norm_stmt = _normalize_exprs_in_obj(_deep_copy_json(self.statement))
        payload: Dict[str, Any] = {
            "kind": self.kind,
            "assumptions": list(self.assumptions),
            "statement": norm_stmt,
        }
        if self.operator_def is not None:
            payload["operator_def_sha256"] = self.operator_def.structural_sha256()
        return sha256_canonical(payload)

    def mdl_cost(self) -> int:
        """Deterministic proof & definition complexity cost (AST nodes + proof steps + metadata)."""
        cost = 2 + len(self.assumptions) + len(self.uses) + len(self.steps)
        if self.operator_def is not None:
            cost += self.operator_def.mdl_cost()
        cost += _count_expr_nodes_in_obj(self.statement)
        for st in self.steps:
            cost += _count_expr_nodes_in_obj(st)
        return cost


def _freeze_json(obj: Any) -> Any:
    if isinstance(obj, dict):
        return MappingProxyType({k: _freeze_json(v) for k, v in obj.items()})
    if isinstance(obj, (list, tuple)):
        return tuple(_freeze_json(v) for v in obj)
    return obj


def _deep_copy_json(obj: Any) -> Any:
    if isinstance(obj, (dict, MappingProxyType)):
        return {k: _deep_copy_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_deep_copy_json(v) for v in obj]
    return obj


def _is_expr_dict(obj: Any) -> bool:
    return isinstance(obj, (dict, MappingProxyType)) and isinstance(obj.get("op"), str) and obj["op"] in ALLOWED_EXPR_OPS


def _normalize_exprs_in_obj(obj: Any) -> Any:
    if _is_expr_dict(obj):
        copied = _deep_copy_json(obj)
        validate_expr(copied, allow_holes=True)
        return debruijn_canonical(copied, normalize_free_vars=False)
    if isinstance(obj, (dict, MappingProxyType)):
        return {k: _normalize_exprs_in_obj(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_normalize_exprs_in_obj(v) for v in obj]
    return obj


def _count_expr_nodes_in_obj(obj: Any) -> int:
    if _is_expr_dict(obj):
        return expr_size(_deep_copy_json(obj))
    if isinstance(obj, (dict, MappingProxyType)):
        total = 0
        for v in obj.values():
            total += _count_expr_nodes_in_obj(v)
        return total
    if isinstance(obj, (list, tuple)):
        return sum(_count_expr_nodes_in_obj(v) for v in obj)
    return 0


# ---- Independent Step-by-Step Zero-Trust Verifier ----

def _verify_domain_constraints(x_star: Fraction, constraints: Any) -> None:
    if type(constraints) not in (list, tuple):
        raise EpistemicSecurityError("domain_constraints must be list")
    if len(constraints) > MAX_DOMAIN_CONSTRAINTS:
        raise EpistemicSecurityError(f"domain_constraints exceeds cap {MAX_DOMAIN_CONSTRAINTS}")
    for c in constraints:
        if type(c) is not dict or set(c.keys()) != {"rel", "bound"}:
            raise EpistemicSecurityError("domain constraint must be dict with {'rel', 'bound'}")
        rel = c.get("rel")
        bound = parse_exact_rational(c.get("bound"), "domain_constraint.bound")
        if rel == "gt":
            if not (x_star > bound):
                raise EpistemicSecurityError(f"domain constraint failed: {x_star} not > {bound}")
        elif rel == "ge":
            if not (x_star >= bound):
                raise EpistemicSecurityError(f"domain constraint failed: {x_star} not >= {bound}")
        elif rel == "lt":
            if not (x_star < bound):
                raise EpistemicSecurityError(f"domain constraint failed: {x_star} not < {bound}")
        elif rel == "le":
            if not (x_star <= bound):
                raise EpistemicSecurityError(f"domain constraint failed: {x_star} not <= {bound}")
        elif rel == "ne":
            if not (x_star != bound):
                raise EpistemicSecurityError(f"domain constraint failed: {x_star} == {bound}")
        else:
            raise EpistemicSecurityError(f"unknown domain constraint relation: {rel!r}")


def _verify_poly_eq_step(step: Mapping[str, Any], op_defs: Mapping[str, OperatorDef]) -> Dict[str, Any]:
    if set(step.keys()) != {"rule", "lhs", "rhs"}:
        raise EpistemicSecurityError("POLY_EQ requires exact keys {'rule', 'lhs', 'rhs'}")
    lhs_rf = eval_expr_exact(_deep_copy_json(step["lhs"]), op_defs)
    rhs_rf = eval_expr_exact(_deep_copy_json(step["rhs"]), op_defs)
    if not lhs_rf.equals(rhs_rf):
        raise EpistemicSecurityError(f"POLY_EQ mismatch: {lhs_rf} != {rhs_rf}")
    return {"verified_rule": "POLY_EQ"}


def _verify_limit_eval_step(step: Mapping[str, Any], op_defs: Mapping[str, OperatorDef]) -> Dict[str, Any]:
    if set(step.keys()) != {"rule", "lhs", "rhs"}:
        raise EpistemicSecurityError("LIMIT_EVAL requires exact keys {'rule', 'lhs', 'rhs'}")
    lhs = _deep_copy_json(step["lhs"])
    rhs = _deep_copy_json(step["rhs"])
    lhs_rf = eval_expr_exact(lhs, op_defs)
    rhs_rf = eval_expr_exact(rhs, op_defs)
    if not lhs_rf.equals(rhs_rf):
        raise EpistemicSecurityError(f"LIMIT_EVAL mismatch: {lhs_rf} != {rhs_rf}")
    return {"verified_rule": "LIMIT_EVAL"}


@dataclasses.dataclass(frozen=True)
class _Formal2JetResult:
    phi: RatFunc
    v_x0: str
    v_f0: str
    v_lf: str
    v_rf: str


def _collect_all_ast_vars_and_calls(
    exprs: Sequence[Expr],
) -> Tuple[Set[str], Set[str]]:
    """Iteratively collect every var name (free or bound) and call target across Expr ASTs."""
    vars_found: Set[str] = set()
    calls_found: Set[str] = set()
    stack: List[Expr] = list(exprs)
    while stack:
        node = stack.pop()
        op = node["op"]
        if op == "var":
            vars_found.add(node["name"])
        elif op in ("add", "sub", "mul", "div"):
            stack.append(node["args"][1])
            stack.append(node["args"][0])
        elif op == "pow":
            stack.append(node["base"])
        elif op == "subst":
            vars_found.add(node["var"])
            stack.append(node["body"])
            stack.append(node["repl"])
        elif op == "lim":
            vars_found.add(node["var"])
            stack.append(node["body"])
            stack.append(node["target"])
        elif op == "call":
            calls_found.add(node["name"])
            for a in reversed(node["args"]):
                stack.append(a)
    return vars_found, calls_found


def _limit_lead_poly_2jet(g: Poly, var: str, target: RatFunc, lim_prefix: str) -> Poly:
    """Compute the nonzero leading coefficient polynomial of g(var := target + u) as u -> 0."""
    if var not in g.variables:
        return g
    used_vars = g.variables | target.num.variables | target.den.variables
    shift_var = f"{lim_prefix}u"
    idx = 0
    while shift_var in used_vars:
        idx += 1
        shift_var = f"{lim_prefix}u{idx}"
    g_rf = RatFunc.from_poly(g).subst_rat(var, target.add(RatFunc.var(shift_var)))
    if g_rf.num.is_zero():
        raise EpistemicSecurityError("2-jet guarded denominator vanishes identically at limit target")
    v_ord = g_rf.num.valuation_at_zero(shift_var)
    g_lead = g_rf.num.div_by_var_power(shift_var, v_ord).eval_var(shift_var, Fraction(0))
    if g_lead.is_zero():
        raise EpistemicSecurityError("2-jet guarded denominator leading term vanished")
    return g_lead


def _eval_limit_2jet(
    rf: RatFunc,
    var: str,
    target: RatFunc,
    is_jet_var: Callable[[str], bool],
    lim_prefix: str,
) -> RatFunc:
    """Exact algebraic limit for formal 2-jet evaluation with strict jet-free denominator guard."""
    if var in target.num.variables or var in target.den.variables:
        raise EpistemicSecurityError("2-jet limit target must not depend on bound limit variable")
    if any(is_jet_var(v) for v in (target.num.variables | target.den.variables)):
        raise EpistemicSecurityError("2-jet limit target must not depend on function jet or remainder")
    used_vars = rf.num.variables | rf.den.variables | target.num.variables | target.den.variables
    shift_var = f"{lim_prefix}u"
    idx = 0
    while shift_var in used_vars:
        idx += 1
        shift_var = f"{lim_prefix}u{idx}"
    # Guard pre-substitution denominator even if numerator collapses to 0
    den_lead_pre = _limit_lead_poly_2jet(rf.den, var, target, lim_prefix)
    if any(is_jet_var(v) for v in den_lead_pre.variables):
        raise EpistemicSecurityError("2-jet limit denominator depends on function jet or remainder")
    shifted = rf.subst_rat(var, target.add(RatFunc.var(shift_var)))
    if shifted.num.is_zero():
        return RatFunc.const(0)
    a = shifted.num.valuation_at_zero(shift_var)
    b = shifted.den.valuation_at_zero(shift_var)
    if a < b:
        raise EpistemicSecurityError(f"2-jet limit diverges as {var} -> target (pole order {b - a})")
    d_cancel = shifted.den.div_by_var_power(shift_var, b)
    d0 = d_cancel.eval_var(shift_var, Fraction(0))
    if d0.is_zero():
        raise EpistemicSecurityError("2-jet limit denominator vanished after cancellation")
    if any(is_jet_var(v) for v in d0.variables):
        raise EpistemicSecurityError("2-jet limit denominator depends on function jet or remainder")
    if a > b:
        return RatFunc.const(0)
    n_cancel = shifted.num.div_by_var_power(shift_var, a)
    n0 = n_cancel.eval_var(shift_var, Fraction(0))
    return RatFunc(n0, d0)


def _eval_formal_2jet_operator(
    op_def: OperatorDef,
    op_defs: Mapping[str, OperatorDef],
) -> _Formal2JetResult:
    """Certify universal 2-jet locality of a 2-param MACRO_SCHEMA over ALL regular Q(x).

    Evaluates `op_def(F, x)` at `x = v_x0` on an uninterpreted function regular at `v_x0`:
      F(v_x0 + delta) = v_f0 + v_lf*delta + v_rf*delta^2 + delta^3 * rem_k
    allocating a fresh independent `rem_k` at every nonzero evaluation site, enforcing:
      1. Every site shift `delta` limits to 0 under all enclosing `lim` binders (no non-local shifts),
      2. Every division, negative power, and limit denominator is strictly free of jet/remainder vars,
      3. No nested `F(F(...))` or `F(...)` inside any `lim` target,
      4. Final value `Phi_T(v_x0, v_f0, v_lf, v_rf)` is strictly free of all `rem_k` variables.
    """
    if op_def.kind != "MACRO_SCHEMA" or op_def.body is None or len(op_def.params) != 2:
        raise EpistemicSecurityError("formal 2-jet check requires a 2-parameter MACRO_SCHEMA OPDEF")

    # Pick a single deterministic collision-free prefix `__j{k}_` absent from all AST vars and call names
    bodies: List[Expr] = [op_def.body]
    for other in op_defs.values():
        if other.kind == "MACRO_SCHEMA" and other.body is not None:
            bodies.append(other.body)
    all_vars, all_calls = _collect_all_ast_vars_and_calls(bodies)
    all_calls |= set(op_defs.keys())

    k_pfx = 0
    while True:
        pfx = f"__j{k_pfx}_"
        if not any(v.startswith(pfx) for v in all_vars) and f"{pfx}F" not in all_calls:
            break
        k_pfx += 1

    x_sym = f"{pfx}x"
    f_sym = f"{pfx}F"
    v_x0 = f"{pfx}x0"
    v_f0 = f"{pfx}F0"
    v_lf = f"{pfx}LF"
    v_rf = f"{pfx}RF"
    rem_prefix = f"{pfx}rem_"
    lim_prefix = f"{pfx}lim_"
    jet_base_vars = frozenset({v_f0, v_lf, v_rf})
    jet_output_vars = frozenset({v_x0, v_f0, v_lf, v_rf})

    def _is_jet(v: str) -> bool:
        return v in jet_base_vars or v.startswith(rem_prefix)

    def _has_jet(vs: Iterable[str]) -> bool:
        return any(_is_jet(v) for v in vs)

    root_expr = instantiate_holes(op_def.body, [e_call(f_sym, [e_var(x_sym)]), e_var(x_sym)])
    validate_expr(root_expr, allow_holes=False)

    eval_b = _EvalBudget(rem_expansions=MAX_OP_EXPAND_FUEL, rem_nodes=MAX_EVAL_NODES)
    tasks: List[Tuple[str, Any]] = [("EVAL", root_expr)]
    vals: List[RatFunc] = []
    delta_scopes: List[List[RatFunc]] = [[]]
    denom_guards: List[List[Poly]] = [[]]
    forbid_formal_f = 0
    rem_counter = 0

    while tasks:
        kind, payload = tasks.pop()
        if kind == "EVAL":
            node: Expr = payload
            eval_b.charge_node()
            op = node["op"]
            if op == "const":
                vals.append(RatFunc.const(parse_exact_rational(node["val"])))
            elif op == "var":
                vname = node["name"]
                vals.append(RatFunc.var(v_x0) if vname == x_sym else RatFunc.var(vname))
            elif op in ("add", "sub", "mul", "div"):
                tasks.append(("BIN", op))
                tasks.append(("EVAL", node["args"][1]))
                tasks.append(("EVAL", node["args"][0]))
            elif op == "pow":
                tasks.append(("POW", node["exp"]))
                tasks.append(("EVAL", node["base"]))
            elif op == "subst":
                eval_b.charge_expansion()
                reduced = subst_expr(node["body"], node["var"], node["repl"])
                validate_expr(reduced, allow_holes=False)
                tasks.append(("EVAL", reduced))
            elif op == "lim":
                tasks.append(("LIM_END", node["var"]))
                tasks.append(("EVAL", node["body"]))
                tasks.append(("LIM_PUSH_SCOPE", node["var"]))
                tasks.append(("EVAL", node["target"]))
                forbid_formal_f += 1
            elif op == "call":
                cname = node["name"]
                if cname == f_sym:
                    if forbid_formal_f > 0:
                        raise EpistemicSecurityError(
                            "formal function call forbidden inside limit target or nested function argument"
                        )
                    args = node["args"]
                    if len(args) != 1:
                        raise EpistemicSecurityError("formal function sentinel expects exactly 1 arg")
                    forbid_formal_f += 1
                    tasks.append(("FORMAL_F_END", None))
                    tasks.append(("EVAL", args[0]))
                else:
                    if cname not in op_defs:
                        raise EpistemicSecurityError(f"undeclared operator in 2-jet evaluator: {cname!r}")
                    sub_op = op_defs[cname]
                    if sub_op.kind != "MACRO_SCHEMA":
                        raise EpistemicSecurityError(
                            f"2-jet evaluator forbids ALGEBRA_EXTENSION call {cname!r}"
                        )
                    eval_b.charge_expansion()
                    expanded = expand_one_op_call(node, op_defs)
                    tasks.append(("EVAL", expanded))
            else:
                raise EpistemicSecurityError(f"cannot evaluate op {op!r} in 2-jet evaluator")
        elif kind == "BIN":
            rhs_rf = vals.pop()
            lhs_rf = vals.pop()
            if payload == "add":
                vals.append(lhs_rf.add(rhs_rf))
            elif payload == "sub":
                vals.append(lhs_rf.sub(rhs_rf))
            elif payload == "mul":
                vals.append(lhs_rf.mul(rhs_rf))
            elif payload == "div":
                if rhs_rf.num.is_zero():
                    raise EpistemicSecurityError("division by zero RatFunc in 2-jet evaluator")
                if not rhs_rf.num.is_const():
                    denom_guards[-1].append(rhs_rf.num)
                vals.append(lhs_rf.div(rhs_rf))
        elif kind == "POW":
            base_rf = vals.pop()
            exp = payload
            if exp < 0:
                if base_rf.num.is_zero():
                    raise EpistemicSecurityError("negative power of zero RatFunc in 2-jet evaluator")
                if not base_rf.num.is_const():
                    denom_guards[-1].append(base_rf.num)
            vals.append(base_rf.pow(exp))
        elif kind == "FORMAL_F_END":
            forbid_formal_f -= 1
            arg_rf = vals.pop()
            if _has_jet(arg_rf.num.variables | arg_rf.den.variables):
                raise EpistemicSecurityError("formal function argument must not depend on function jet")
            delta_rf = arg_rf.sub(RatFunc.var(v_x0))
            delta_scopes[-1].append(delta_rf)
            if delta_rf.is_zero():
                vals.append(RatFunc.var(v_f0))
            else:
                if rem_counter >= MAX_2JET_SITES:
                    raise EpistemicSecurityError(
                        f"2-jet evaluation site count exceeds cap ({MAX_2JET_SITES})"
                    )
                rem_var = f"{rem_prefix}{rem_counter}"
                rem_counter += 1
                d2 = delta_rf.mul(delta_rf)
                d3 = d2.mul(delta_rf)
                jet_val = (
                    RatFunc.var(v_f0)
                    .add(RatFunc.var(v_lf).mul(delta_rf))
                    .add(RatFunc.var(v_rf).mul(d2))
                    .add(RatFunc.var(rem_var).mul(d3))
                )
                vals.append(jet_val)
        elif kind == "LIM_PUSH_SCOPE":
            forbid_formal_f -= 1
            target_rf = vals[-1]
            if _has_jet(target_rf.num.variables | target_rf.den.variables):
                raise EpistemicSecurityError("2-jet limit target must not depend on function jet")
            delta_scopes.append([])
            denom_guards.append([])
        elif kind == "LIM_END":
            bvar: str = payload
            body_rf = vals.pop()
            target_rf = vals.pop()
            inner_deltas = delta_scopes.pop()
            inner_guards = denom_guards.pop()
            lim_rf = _eval_limit_2jet(body_rf, bvar, target_rf, _is_jet, lim_prefix)
            for d_rf in inner_deltas:
                delta_scopes[-1].append(_eval_limit_2jet(d_rf, bvar, target_rf, _is_jet, lim_prefix))
            for g_poly in inner_guards:
                g_lead = _limit_lead_poly_2jet(g_poly, bvar, target_rf, lim_prefix)
                if not g_lead.is_const():
                    denom_guards[-1].append(g_lead)
            vals.append(lim_rf)

    if len(vals) != 1 or len(delta_scopes) != 1 or len(denom_guards) != 1 or forbid_formal_f != 0:
        raise EpistemicSecurityError("2-jet evaluator stack invariant violated")

    phi = vals[0]
    for d_rf in delta_scopes[0]:
        if not d_rf.is_zero():
            raise EpistemicSecurityError(
                f"operator is not infinitesimally local at x0 (non-vanishing shift {d_rf})"
            )
    for g_poly in denom_guards[0]:
        if _has_jet(g_poly.variables):
            raise EpistemicSecurityError(
                "operator denominator depends on function jet or remainder"
            )
    phi_vars = phi.num.variables | phi.den.variables
    if any(v.startswith(rem_prefix) for v in phi_vars):
        raise EpistemicSecurityError("operator depends on uninterpreted remainder beyond 2-jet")
    extra_vars = phi_vars - jet_output_vars
    if extra_vars:
        raise EpistemicSecurityError(f"2-jet operator result has unexpected variables: {sorted(extra_vars)}")
    if _has_jet(phi.den.variables):
        raise EpistemicSecurityError("2-jet operator output denominator depends on function jet")
    return _Formal2JetResult(phi=phi, v_x0=v_x0, v_f0=v_f0, v_lf=v_lf, v_rf=v_rf)


def _subst_2jet_phi(
    res: _Formal2JetResult,
    f0_rf: RatFunc,
    lf_rf: RatFunc,
    rf_rf: RatFunc,
) -> RatFunc:
    """Simultaneously substitute (v_x0, v_f0, v_lf, v_rf) in a certified 2-jet operator formula."""
    return (
        res.phi.subst_rat(res.v_x0, RatFunc.var("x0"))
        .subst_rat(res.v_f0, f0_rf)
        .subst_rat(res.v_lf, lf_rf)
        .subst_rat(res.v_rf, rf_rf)
    )


def _verify_affine_law_proof_step(step: Mapping[str, Any], op_defs: Mapping[str, OperatorDef]) -> Dict[str, Any]:
    """Verify an algebraic law universally over regular rational functions via formal 2-jet locality.

    For `const` and `id`, evaluates `op_def` directly on the exact concrete polynomials `C0` and `x`.
    For all universal function-space laws (`local_linear_approx`, `add`, `sub`, `scale`, `mul`,
    `div`, `chain`), certifies universal 2-jet locality via `_eval_formal_2jet_operator` (with fresh
    independent remainder indeterminates at every nonzero evaluation site, vanishing-shift locality,
    and jet-free denominators), then applies the exact compound 2-jet substitution.
    """
    required = {"rule", "op_id", "law_kind", "claimed_rhs"}
    if set(step.keys()) != required:
        raise EpistemicSecurityError(f"AFFINE_LAW_PROOF invalid keys: {sorted(step.keys())}")
    op_id = _check_ident(step["op_id"], "AFFINE_LAW_PROOF.op_id")
    if op_id not in op_defs:
        raise EpistemicSecurityError(f"undeclared op_id {op_id!r}")
    op_def = op_defs[op_id]
    if op_def.kind != "MACRO_SCHEMA" or op_def.body is None or len(op_def.params) != 2:
        raise EpistemicSecurityError("AFFINE_LAW_PROOF requires a 2-parameter MACRO_SCHEMA OPDEF")
    law_kind = step["law_kind"]
    claimed = _deep_copy_json(step["claimed_rhs"])

    if law_kind == "const":
        lhs_at_x0 = eval_expr_exact(e_call(op_id, [e_var("C0"), e_var("x")]), op_defs).subst_rat("x", RatFunc.var("x0"))
    elif law_kind == "id":
        lhs_at_x0 = eval_expr_exact(e_call(op_id, [e_var("x"), e_var("x")]), op_defs).subst_rat("x", RatFunc.var("x0"))
    elif law_kind in ("local_linear_approx", "add", "sub", "scale", "mul", "div", "chain"):
        phi = _eval_formal_2jet_operator(op_def, op_defs)
        a0, la, ra = RatFunc.var("A0"), RatFunc.var("LA"), RatFunc.var("RA")
        b0, lb, rb = RatFunc.var("B0"), RatFunc.var("LB"), RatFunc.var("RB")
        c0 = RatFunc.var("C0")
        if law_kind == "local_linear_approx":
            lhs_at_x0 = _subst_2jet_phi(phi, a0, la, ra)
        elif law_kind == "add":
            lhs_at_x0 = _subst_2jet_phi(phi, a0.add(b0), la.add(lb), ra.add(rb))
        elif law_kind == "sub":
            lhs_at_x0 = _subst_2jet_phi(phi, a0.sub(b0), la.sub(lb), ra.sub(rb))
        elif law_kind == "scale":
            lhs_at_x0 = _subst_2jet_phi(phi, c0.mul(a0), c0.mul(la), c0.mul(ra))
        elif law_kind == "mul":
            lhs_at_x0 = _subst_2jet_phi(
                phi,
                a0.mul(b0),
                la.mul(b0).add(a0.mul(lb)),
                ra.mul(b0).add(la.mul(lb)).add(a0.mul(rb)),
            )
        elif law_kind == "div":
            b0_sq = b0.mul(b0)
            b0_cu = b0_sq.mul(b0)
            f0_div = a0.div(b0)
            lf_div = la.mul(b0).sub(a0.mul(lb)).div(b0_sq)
            rf_div = (
                ra.mul(b0_sq)
                .sub(la.mul(lb).mul(b0))
                .sub(a0.mul(rb).mul(b0))
                .add(a0.mul(lb).mul(lb))
                .div(b0_cu)
            )
            lhs_at_x0 = _subst_2jet_phi(phi, f0_div, lf_div, rf_div)
        else:  # "chain"
            f0, lf, rf = RatFunc.var("F0"), RatFunc.var("LF"), RatFunc.var("RF")
            lg, rg = RatFunc.var("LG"), RatFunc.var("RG")
            lhs_at_x0 = _subst_2jet_phi(
                phi,
                f0,
                lf.mul(lg),
                lf.mul(rg).add(rf.mul(lg).mul(lg)),
            )
    else:
        raise EpistemicSecurityError(f"unsupported law_kind: {law_kind!r}")

    rhs_rf = eval_expr_exact(claimed, op_defs)
    if not lhs_at_x0.equals(rhs_rf):
        raise EpistemicSecurityError(
            f"AFFINE_LAW_PROOF ({law_kind}) failed: computed {lhs_at_x0} != claimed {rhs_rf}"
        )
    return {"verified_rule": "AFFINE_LAW_PROOF", "law_kind": law_kind}


def _verify_induction_power_step(
    step: Mapping[str, Any],
    op_defs: Mapping[str, OperatorDef],
    uses_records: Mapping[str, KnowledgeRecord],
) -> Dict[str, Any]:
    """Verify inductive proof of power law op(A^n, x) = n * A^(n-1) * op(A, x) from product law."""
    required = {"rule", "op_id", "product_lemma_id", "base_rhs", "step_lhs", "step_rhs"}
    if set(step.keys()) != required:
        raise EpistemicSecurityError(f"INDUCTION_POWER_PROOF invalid keys: {sorted(step.keys())}")
    op_id = _check_ident(step["op_id"])
    prod_id = _check_ident(step["product_lemma_id"])
    if op_id not in op_defs:
        raise EpistemicSecurityError(f"undeclared op_id {op_id!r}")
    if prod_id not in uses_records:
        raise EpistemicSecurityError(f"product_lemma_id {prod_id!r} not in record.uses")
    prod_rec = uses_records[prod_id]
    if prod_rec.kind not in ("LEMMA", "THEOREM"):
        raise EpistemicSecurityError(
            f"product_lemma_id {prod_id!r} must have kind LEMMA or THEOREM, got {prod_rec.kind!r}"
        )
    if prod_rec.statement.get("law_kind") != "mul" or prod_rec.statement.get("op_id") != op_id:
        raise EpistemicSecurityError("product_lemma_id must be a verified 'mul' law for the same op_id")
    if "rhs" not in prod_rec.statement:
        raise EpistemicSecurityError("product_lemma_id missing verified 'rhs'")
    # Product lemma MUST be the exact derivation law: LA * B0 + A0 * LB, backed by AFFINE_LAW_PROOF!
    expected_mul = RatFunc.var("LA").mul(RatFunc.var("B0")).add(RatFunc.var("A0").mul(RatFunc.var("LB")))
    actual_mul = eval_expr_exact(_deep_copy_json(prod_rec.statement["rhs"]), op_defs)
    if not actual_mul.equals(expected_mul):
        raise EpistemicSecurityError(
            f"INDUCTION_POWER_PROOF requires derivation product law LA*B0 + A0*LB, got {actual_mul}"
        )
    if not any(
        st.get("rule") == "AFFINE_LAW_PROOF"
        and st.get("op_id") == op_id
        and st.get("law_kind") == "mul"
        and "claimed_rhs" in st
        and eval_expr_exact(_deep_copy_json(st["claimed_rhs"]), op_defs).equals(expected_mul)
        for st in prod_rec.steps
    ):
        raise EpistemicSecurityError(
            f"product_lemma_id {prod_id!r} must contain a verified AFFINE_LAW_PROOF('mul') step for {op_id!r}"
        )

    # Base case n = 1: certify universal 2-jet locality op(A, x)|_{x=x0} == base_rhs == LA for ALL regular Q(x)
    phi = _eval_formal_2jet_operator(op_defs[op_id], op_defs)
    lhs_base = _subst_2jet_phi(phi, RatFunc.var("A0"), RatFunc.var("LA"), RatFunc.var("RA"))
    rhs_base = eval_expr_exact(_deep_copy_json(step["base_rhs"]), op_defs)
    if not rhs_base.equals(RatFunc.var("LA")) or not lhs_base.equals(rhs_base):
        raise EpistemicSecurityError(f"INDUCTION_POWER_PROOF base case must equal LA: got {lhs_base} vs {rhs_base}")

    # Inductive step: step_lhs MUST equal product-rule expansion LA * Ak + A0 * (k * Akm1 * LA),
    # and step_rhs MUST equal (k + 1) * Ak * LA; after substituting Ak = A0 * Akm1 they must match!
    lhs_step = eval_expr_exact(_deep_copy_json(step["step_lhs"]), op_defs)
    rhs_step = eval_expr_exact(_deep_copy_json(step["step_rhs"]), op_defs)
    expected_step_lhs = RatFunc.var("LA").mul(RatFunc.var("Ak")).add(
        RatFunc.var("A0").mul(RatFunc.var("k")).mul(RatFunc.var("Akm1")).mul(RatFunc.var("LA"))
    )
    expected_step_rhs = RatFunc.var("k").add(RatFunc.const(1)).mul(RatFunc.var("Ak")).mul(RatFunc.var("LA"))
    if not lhs_step.equals(expected_step_lhs):
        raise EpistemicSecurityError(f"INDUCTION_POWER_PROOF step_lhs must match product-rule expansion: {lhs_step}")
    if not rhs_step.equals(expected_step_rhs):
        raise EpistemicSecurityError(f"INDUCTION_POWER_PROOF step_rhs must match (k+1)*Ak*LA: {rhs_step}")
    a0_akm1 = RatFunc.var("A0").mul(RatFunc.var("Akm1"))
    lhs_sub = lhs_step.subst_rat("Ak", a0_akm1)
    rhs_sub = rhs_step.subst_rat("Ak", a0_akm1)
    if not lhs_sub.equals(rhs_sub):
        raise EpistemicSecurityError(f"INDUCTION_POWER_PROOF step failed: {lhs_sub} != {rhs_sub}")
    return {"verified_rule": "INDUCTION_POWER_PROOF"}


def _verify_apply_lemma_step(
    step: Mapping[str, Any],
    op_defs: Mapping[str, OperatorDef],
    uses_records: Mapping[str, KnowledgeRecord],
) -> Dict[str, Any]:
    """Verify instantiation of a previously verified lemma in record.uses."""
    required = {"rule", "lemma_id", "substitutions", "derived_lhs", "derived_rhs"}
    if set(step.keys()) != required:
        raise EpistemicSecurityError(f"APPLY_LEMMA invalid keys: {sorted(step.keys())}")
    lid = _check_ident(step["lemma_id"])
    if lid not in uses_records:
        raise EpistemicSecurityError(f"APPLY_LEMMA lemma {lid!r} not in record.uses")
    lem = uses_records[lid]
    if lem.kind not in ("AXIOM", "LEMMA", "THEOREM"):
        raise EpistemicSecurityError(f"APPLY_LEMMA target {lid!r} has non-theorem kind {lem.kind!r}")
    subs = step["substitutions"]
    if type(subs) is not dict:
        raise EpistemicSecurityError("APPLY_LEMMA substitutions must be dict")
    if "lhs" not in lem.statement or "rhs" not in lem.statement:
        raise EpistemicSecurityError(f"APPLY_LEMMA target {lid!r} does not state an equality lhs/rhs")
    inst_lhs = _deep_copy_json(lem.statement["lhs"])
    inst_rhs = _deep_copy_json(lem.statement["rhs"])
    validate_expr(inst_lhs, allow_holes=False)
    validate_expr(inst_rhs, allow_holes=False)
    for k, v in sorted(subs.items()):
        _check_var(k, "APPLY_LEMMA.sub_var")
        v_expr = _deep_copy_json(v)
        validate_expr(v_expr, allow_holes=False)
        inst_lhs = subst_expr(inst_lhs, k, v_expr)
        validate_expr(inst_lhs, allow_holes=False)
        inst_rhs = subst_expr(inst_rhs, k, v_expr)
        validate_expr(inst_rhs, allow_holes=False)
    d_lhs = _deep_copy_json(step["derived_lhs"])
    d_rhs = _deep_copy_json(step["derived_rhs"])
    if not eval_expr_exact(inst_lhs, op_defs).equals(eval_expr_exact(d_lhs, op_defs)):
        raise EpistemicSecurityError("APPLY_LEMMA derived_lhs does not match instantiated lemma lhs")
    if not eval_expr_exact(inst_rhs, op_defs).equals(eval_expr_exact(d_rhs, op_defs)):
        raise EpistemicSecurityError("APPLY_LEMMA derived_rhs does not match instantiated lemma rhs")
    return {"verified_rule": "APPLY_LEMMA", "lemma_id": lid}


def _verify_local_extremum_cert_step(step: Mapping[str, Any], op_defs: Mapping[str, OperatorDef]) -> Dict[str, Any]:
    """ZERO-CALCULUS independent algebraic proof of strict local minimum or maximum.

    Verifies strictly by exact polynomial algebra (no derivative rules assumed):
      1. objective(x_star) is finite (denominator(x_star) != 0) and equals claimed opt_value,
      2. objective(x_star + h) - objective(x_star) == sign * h^(2k) * Q(h),
         with k >= 1, sign = +1 (min) or -1 (max),
      3. Q(0) > 0 strictly as an exact Fraction (by sign preservation of rational
         functions near h = 0, this implies f(x_star + h) > f(x_star) for all small h != 0),
      4. All domain constraints hold at x_star.
    """
    required = {"rule", "objective", "var", "x_star", "opt_kind", "opt_value", "even_order_k", "q_witness"}
    optional = {"domain_constraints"}
    keys = set(step.keys())
    if not required.issubset(keys) or not keys.issubset(required | optional):
        raise EpistemicSecurityError(f"LOCAL_EXTREMUM_CERT invalid keys: {sorted(keys)}")
    var = _check_var(step["var"], "LOCAL_EXTREMUM_CERT.var")
    x_star = parse_exact_rational(step["x_star"], "LOCAL_EXTREMUM_CERT.x_star")
    opt_kind = step["opt_kind"]
    if opt_kind not in ("min", "max"):
        raise EpistemicSecurityError(f"opt_kind must be 'min' or 'max', got {opt_kind!r}")
    opt_val = parse_exact_rational(step["opt_value"], "LOCAL_EXTREMUM_CERT.opt_value")
    k = step["even_order_k"]
    if type(k) is not int or not (1 <= k <= 8):
        raise EpistemicSecurityError(f"even_order_k must be int in 1..8, got {k!r}")
    if "domain_constraints" in step:
        _verify_domain_constraints(x_star, _deep_copy_json(step["domain_constraints"]))

    # Evaluate objective strictly WITHOUT using any OPDEFs (zero-calculus independence!)
    obj_expr = _deep_copy_json(step["objective"])
    obj_rf = eval_expr_exact(obj_expr, op_defs={})
    extra_vars = (obj_rf.num.variables | obj_rf.den.variables) - {var}
    if extra_vars:
        raise EpistemicSecurityError(f"LOCAL_EXTREMUM_CERT objective has extra variables: {sorted(extra_vars)}")
    den_at_x = obj_rf.den.eval_var(var, x_star)
    if den_at_x.is_zero():
        raise EpistemicSecurityError("objective denominator vanishes at x_star")
    num_at_x = obj_rf.num.eval_var(var, x_star)
    actual_val = num_at_x.const_value() / den_at_x.const_value()
    if actual_val != opt_val:
        raise EpistemicSecurityError(f"opt_value mismatch: actual {actual_val} != claimed {opt_val}")

    # Shift var -> x_star + h
    h_var = "__ext_h" if var != "__ext_h" else "__ext_h2"
    shifted = obj_rf.subst_rat(var, RatFunc.const(x_star).add(RatFunc.var(h_var)))
    diff = shifted.sub(RatFunc.const(actual_val))

    # Check claimed Q(h) witness: strictly univariate in 'h' BEFORE renaming 'h' -> h_var
    q_expr = _deep_copy_json(step["q_witness"])
    validate_expr(q_expr, allow_holes=False)
    q_orig = eval_expr_exact(q_expr, op_defs={})
    if (q_orig.num.variables | q_orig.den.variables) - {"h"}:
        raise EpistemicSecurityError("q_witness must depend only on 'h'")
    q_rf = q_orig.subst_rat("h", RatFunc.var(h_var)) if h_var != "h" else q_orig
    q_den0 = q_rf.den.eval_var(h_var, Fraction(0))
    if q_den0.is_zero():
        raise EpistemicSecurityError("q_witness denominator vanishes at h=0")
    q0 = q_rf.num.eval_var(h_var, Fraction(0)).const_value() / q_den0.const_value()
    if q0 <= 0:
        raise EpistemicSecurityError(f"q_witness(0) must be strictly positive, got {q0}")

    sign = 1 if opt_kind == "min" else -1
    rhs = RatFunc.const(sign).mul(RatFunc.var(h_var).pow(2 * k)).mul(q_rf)
    if not diff.equals(rhs):
        raise EpistemicSecurityError("LOCAL_EXTREMUM_CERT algebraic factorization mismatch")
    return {
        "verified_rule": "LOCAL_EXTREMUM_CERT",
        "x_star": format_exact_rational(x_star),
        "opt_value": format_exact_rational(actual_val),
        "q0": format_exact_rational(q0),
    }


def _verify_global_sos_cert_step(step: Mapping[str, Any]) -> Dict[str, Any]:
    """Verify global extremum via exact Sum-of-Squares: sign*(f(x) - f(x*)) == sum c_i * P_i(x)^2."""
    required = {"rule", "objective", "var", "x_star", "opt_kind", "opt_value", "sos_terms"}
    if set(step.keys()) != required:
        raise EpistemicSecurityError(f"GLOBAL_SOS_CERT invalid keys: {sorted(step.keys())}")
    var = _check_var(step["var"])
    x_star = parse_exact_rational(step["x_star"])
    opt_kind = step["opt_kind"]
    if opt_kind not in ("min", "max"):
        raise EpistemicSecurityError("opt_kind must be 'min' or 'max'")
    opt_val = parse_exact_rational(step["opt_value"])
    obj_rf = eval_expr_exact(_deep_copy_json(step["objective"]), op_defs={})
    extra_vars = (obj_rf.num.variables | obj_rf.den.variables) - {var}
    if extra_vars:
        raise EpistemicSecurityError(f"GLOBAL_SOS_CERT objective has extra variables: {sorted(extra_vars)}")
    den_at_x = obj_rf.den.eval_var(var, x_star)
    if den_at_x.is_zero():
        raise EpistemicSecurityError("denominator vanishes at x_star")
    actual_val = obj_rf.num.eval_var(var, x_star).const_value() / den_at_x.const_value()
    if actual_val != opt_val:
        raise EpistemicSecurityError("opt_value mismatch in GLOBAL_SOS_CERT")
    sign = 1 if opt_kind == "min" else -1
    lhs = RatFunc.const(sign).mul(obj_rf.sub(RatFunc.const(actual_val)))
    sos_terms = step["sos_terms"]
    if type(sos_terms) is not tuple and type(sos_terms) is not list:
        raise EpistemicSecurityError("sos_terms must be list")
    if not (1 <= len(sos_terms) <= MAX_SOS_TERMS):
        raise EpistemicSecurityError(f"sos_terms must have 1..{MAX_SOS_TERMS} terms")
    acc = RatFunc.const(0)
    for term in sos_terms:
        if type(term) not in (dict, MappingProxyType) or set(term.keys()) != {"coeff", "poly"}:
            raise EpistemicSecurityError("each sos_term requires {'coeff', 'poly'}")
        c = parse_exact_rational(term["coeff"], "sos.coeff")
        if c <= 0:
            raise EpistemicSecurityError("SOS coefficient must be strictly positive")
        p_rf = eval_expr_exact(_deep_copy_json(term["poly"]), op_defs={})
        if (p_rf.num.variables | p_rf.den.variables) - {var}:
            raise EpistemicSecurityError("SOS term polynomial has extra variables")
        acc = acc.add(RatFunc.const(c).mul(p_rf.pow(2)))
    if not lhs.equals(acc):
        raise EpistemicSecurityError("GLOBAL_SOS_CERT algebraic identity failed")
    return {"verified_rule": "GLOBAL_SOS_CERT", "opt_value": format_exact_rational(actual_val)}


_CMP_RELS = frozenset({"eq", "ne", "gt", "ge", "lt", "le"})
_NEGATED_REL = {
    "eq": "ne",
    "ne": "eq",
    "gt": "le",
    "ge": "lt",
    "lt": "ge",
    "le": "gt",
}


def _check_cmp_rational(lhs: Fraction, rel: str, rhs: Fraction) -> bool:
    if rel == "eq":
        return lhs == rhs
    if rel == "ne":
        return lhs != rhs
    if rel == "gt":
        return lhs > rhs
    if rel == "ge":
        return lhs >= rhs
    if rel == "lt":
        return lhs < rhs
    if rel == "le":
        return lhs <= rhs
    raise EpistemicSecurityError(f"unsupported comparison relation: {rel!r}")


def _validate_conjunction_predicate(
    pred: Any,
    ctx: str,
    allowed_vars: Optional[Set[str]] = None,
    op_defs: Optional[Mapping[str, OperatorDef]] = None,
) -> List[Tuple[RatFunc, str, RatFunc]]:
    """Validate and parse a domain-agnostic CONJUNCTION predicate over exact RatFuncs."""
    if type(pred) is not dict or set(pred.keys()) != {"predicate", "clauses"}:
        raise EpistemicSecurityError(f"{ctx}: predicate must be dict with exact keys {{'predicate', 'clauses'}}")
    if pred["predicate"] != "CONJUNCTION":
        raise EpistemicSecurityError(f"{ctx}: unsupported predicate kind {pred['predicate']!r}")
    clauses = pred["clauses"]
    if type(clauses) is not list or not (1 <= len(clauses) <= MAX_CONJUNCTION_CLAUSES):
        raise EpistemicSecurityError(f"{ctx}: clauses must be list of 1..{MAX_CONJUNCTION_CLAUSES} items")
    out: List[Tuple[RatFunc, str, RatFunc]] = []
    for idx, cl in enumerate(clauses):
        if type(cl) is not dict or set(cl.keys()) != {"lhs", "rel", "rhs"}:
            raise EpistemicSecurityError(f"{ctx}.clauses[{idx}]: must have exact keys {{'lhs', 'rel', 'rhs'}}")
        rel = cl["rel"]
        if type(rel) is not str or rel not in _CMP_RELS:
            raise EpistemicSecurityError(f"{ctx}.clauses[{idx}]: invalid relation {rel!r}")
        lhs_rf = eval_expr_exact(_deep_copy_json(cl["lhs"]), op_defs or {})
        rhs_rf = eval_expr_exact(_deep_copy_json(cl["rhs"]), op_defs or {})
        if allowed_vars is not None:
            used = lhs_rf.num.variables | lhs_rf.den.variables | rhs_rf.num.variables | rhs_rf.den.variables
            extra = used - allowed_vars
            if extra:
                raise EpistemicSecurityError(f"{ctx}.clauses[{idx}]: variables outside allowed set: {sorted(extra)}")
        out.append((lhs_rf, rel, rhs_rf))
    return out


def _eval_conjunction_on_world(
    parsed_clauses: Sequence[Tuple[RatFunc, str, RatFunc]],
    env: Mapping[str, Fraction],
    ctx: str,
) -> bool:
    all_ok = True
    for idx, (lhs_rf, rel, rhs_rf) in enumerate(parsed_clauses):
        ld = lhs_rf.den.eval_all(env)
        rd = rhs_rf.den.eval_all(env)
        if ld == 0 or rd == 0:
            raise EpistemicSecurityError(f"{ctx}.clauses[{idx}]: denominator vanishes on world")
        lv = lhs_rf.num.eval_all(env) / ld
        rv = rhs_rf.num.eval_all(env) / rd
        if not _check_cmp_rational(lv, rel, rv):
            all_ok = False
    return all_ok


def _den_is_const_or_monomial_in(den: Poly, nonzero_vars: Set[str]) -> bool:
    if not den.variables:
        return True
    return len(den.terms) == 1 and den.variables.issubset(nonzero_vars)


def _check_symbolic_rel_on_branch(diff: RatFunc, rel: str, nonzero_vars: Set[str]) -> bool:
    """Soundly check whether `diff <rel> 0` holds identically for all nonzero values of `nonzero_vars`."""
    if not _den_is_const_or_monomial_in(diff.den, nonzero_vars):
        return False
    if rel == "eq":
        return diff.is_zero()
    if rel == "ne":
        # A nonzero single monomial in `nonzero_vars` never vanishes on (Q \ {0})^|nonzero_vars|.
        return len(diff.num.terms) == 1 and diff.num.variables.issubset(nonzero_vars)
    if not diff.is_const():
        return False
    return _check_cmp_rational(diff.const_value(), rel, Fraction(0))


def _verify_two_worlds_split_step(step: Mapping[str, Any], op_defs: Mapping[str, OperatorDef]) -> Dict[str, Any]:
    """Verify two concrete worlds match on every catalog probe yet differ on target query."""
    required = {"rule", "world_1", "world_2", "catalog_probes", "target_probe", "expected_w1", "expected_w2"}
    if set(step.keys()) != required:
        raise EpistemicSecurityError(f"TWO_WORLDS_SPLIT invalid keys: {sorted(step.keys())}")
    w1 = _deep_copy_json(step["world_1"])
    w2 = _deep_copy_json(step["world_2"])
    if (
        type(w1) is not dict
        or type(w2) is not dict
        or not (1 <= len(w1) <= MAX_WORLD_KEYS)
        or set(w1.keys()) != set(w2.keys())
    ):
        raise EpistemicSecurityError(
            f"world_1 and world_2 must be dicts of 1..{MAX_WORLD_KEYS} identical parameter keys"
        )
    for k in w1:
        _check_var(k, "TWO_WORLDS_SPLIT.world_key")
    env1 = {k: parse_exact_rational(v, f"w1.{k}") for k, v in w1.items()}
    env2 = {k: parse_exact_rational(v, f"w2.{k}") for k, v in w2.items()}

    probes = step["catalog_probes"]
    if type(probes) not in (list, tuple) or not (1 <= len(probes) <= MAX_CATALOG_PROBES):
        raise EpistemicSecurityError(f"catalog_probes must be list of 1..{MAX_CATALOG_PROBES} probes")
    for p in probes:
        p_rf = eval_expr_exact(_deep_copy_json(p), op_defs)
        d1 = p_rf.den.eval_all(env1)
        d2 = p_rf.den.eval_all(env2)
        if d1 == 0 or d2 == 0:
            raise EpistemicSecurityError("catalog probe denominator vanishes on world")
        v1 = p_rf.num.eval_all(env1) / d1
        v2 = p_rf.num.eval_all(env2) / d2
        if v1 != v2:
            raise EpistemicSecurityError(f"catalog probe separated worlds: {v1} != {v2}")

    # Target query is either a generic CONJUNCTION predicate OR an exact rational Expr
    tp = _deep_copy_json(step["target_probe"])
    if type(tp) is not dict:
        raise EpistemicSecurityError("target_probe must be dict")
    if "predicate" in tp:
        parsed_clauses = _validate_conjunction_predicate(tp, "TWO_WORLDS_SPLIT.target_probe", set(env1.keys()), op_defs)
        if type(step["expected_w1"]) is not bool or type(step["expected_w2"]) is not bool:
            raise EpistemicSecurityError("CONJUNCTION target_probe expects bool expected_w1/expected_w2")
        ans1 = _eval_conjunction_on_world(parsed_clauses, env1, "TWO_WORLDS_SPLIT.w1")
        ans2 = _eval_conjunction_on_world(parsed_clauses, env2, "TWO_WORLDS_SPLIT.w2")
        if ans1 != step["expected_w1"] or ans2 != step["expected_w2"] or ans1 == ans2:
            raise EpistemicSecurityError("TWO_WORLDS_SPLIT target predicate did not split worlds as claimed")
    else:
        t_rf = eval_expr_exact(tp, op_defs)
        td1 = t_rf.den.eval_all(env1)
        td2 = t_rf.den.eval_all(env2)
        if td1 == 0 or td2 == 0:
            raise EpistemicSecurityError("target probe denominator vanishes on world")
        t1 = t_rf.num.eval_all(env1) / td1
        t2 = t_rf.num.eval_all(env2) / td2
        if t1 != parse_exact_rational(step["expected_w1"]) or t2 != parse_exact_rational(step["expected_w2"]) or t1 == t2:
            raise EpistemicSecurityError("TWO_WORLDS_SPLIT target expression did not split worlds as claimed")
    return {"verified_rule": "TWO_WORLDS_SPLIT"}


def _verify_measurement_optimality_step(step: Mapping[str, Any]) -> Dict[str, Any]:
    """Verify out-of-catalog measurement design and strict cost-optimality lower bound."""
    mode = step.get("mode")
    if mode == "LINEAR_ADVERSARY_LB":
        required = {
            "rule",
            "mode",
            "catalog_ids",
            "proposed_id",
            "proposed_cost",
            "param_vars",
            "kernel_vars",
            "target_predicate",
            "probe_matrix",
            "probe_matrix_inv",
            "adversary_branches",
        }
        if set(step.keys()) != required:
            raise EpistemicSecurityError(f"MEASUREMENT_OPTIMALITY_CERT invalid keys: {sorted(step.keys())}")
        raw_cat = step["catalog_ids"]
        if type(raw_cat) not in (list, tuple):
            raise EpistemicSecurityError("catalog_ids must be list[ident]")
        cat_ids = {_check_ident(x, "LINEAR_ADVERSARY_LB.catalog_id") for x in raw_cat}
        pid = _check_ident(step["proposed_id"])
        if pid in cat_ids:
            raise EpistemicSecurityError("proposed measurement must be strictly outside catalog")
        cost = step["proposed_cost"]
        if type(cost) is not int or not (2 <= cost <= MAX_LINEAR_DIM):
            raise EpistemicSecurityError(f"LINEAR_ADVERSARY_LB requires proposed_cost in 2..{MAX_LINEAR_DIM}")

        raw_pvars = step["param_vars"]
        raw_kvars = step["kernel_vars"]
        if (
            type(raw_pvars) not in (list, tuple)
            or type(raw_kvars) not in (list, tuple)
            or len(raw_pvars) != cost
            or len(raw_kvars) != cost
        ):
            raise EpistemicSecurityError("param_vars and kernel_vars must be lists of length proposed_cost")
        param_vars = [_check_var(v, "LINEAR_ADVERSARY_LB.param_var") for v in raw_pvars]
        kernel_vars = [_check_var(v, "LINEAR_ADVERSARY_LB.kernel_var") for v in raw_kvars]
        param_set = set(param_vars)
        kernel_set = set(kernel_vars)
        if len(param_set) != cost or len(kernel_set) != cost or (param_set & kernel_set):
            raise EpistemicSecurityError("param_vars and kernel_vars must be distinct and mutually disjoint")

        parsed_pred = _validate_conjunction_predicate(
            _deep_copy_json(step["target_predicate"]),
            "LINEAR_ADVERSARY_LB.target_predicate",
            param_set,
            op_defs={},
        )

        # 1. Verify probe_matrix * probe_matrix_inv == I_d (dimension check BEFORE rational parsing!)
        raw_mat = step["probe_matrix"]
        raw_inv = step["probe_matrix_inv"]
        d = cost
        if (
            type(raw_mat) not in (list, tuple)
            or type(raw_inv) not in (list, tuple)
            or len(raw_mat) != d
            or len(raw_inv) != d
            or any(type(r) not in (list, tuple) or len(r) != d for r in raw_mat)
            or any(type(r) not in (list, tuple) or len(r) != d for r in raw_inv)
        ):
            raise EpistemicSecurityError("probe_matrix and inverse must be d x d lists with d == proposed_cost")
        mat = [[parse_exact_rational(x) for x in row] for row in raw_mat]
        inv = [[parse_exact_rational(x) for x in row] for row in raw_inv]
        for i in range(d):
            for j in range(d):
                dot = sum((mat[i][t] * inv[t][j] for t in range(d)), Fraction(0))
                expected = Fraction(1) if i == j else Fraction(0)
                if dot != expected:
                    raise EpistemicSecurityError("probe_matrix * probe_matrix_inv != I")

        # 2. Verify symbolic kernel-direction adversary covers EVERY nonzero u in ker(M) \ {0} (Q^d \ {0})
        branches = step["adversary_branches"]
        if type(branches) not in (list, tuple) or not (1 <= len(branches) <= (1 << d)):
            raise EpistemicSecurityError("adversary_branches must be non-empty bounded list")

        kernel_idx = {v: i for i, v in enumerate(kernel_vars)}
        covered_masks: Set[int] = set()
        for b_idx, br in enumerate(branches):
            if type(br) is not dict or set(br.keys()) != {
                "zero_vars",
                "nonzero_vars",
                "w1",
                "w2",
                "violated_clause_index",
            }:
                raise EpistemicSecurityError(f"branch[{b_idx}]: invalid adversary branch keys")
            raw_zv = br["zero_vars"]
            raw_nzv = br["nonzero_vars"]
            if type(raw_zv) not in (list, tuple) or type(raw_nzv) not in (list, tuple):
                raise EpistemicSecurityError(f"branch[{b_idx}]: zero_vars and nonzero_vars must be lists")
            zv_list = [_check_var(v, f"branch[{b_idx}].zero_var") for v in raw_zv]
            nzv_list = [_check_var(v, f"branch[{b_idx}].nonzero_var") for v in raw_nzv]
            z_set = set(zv_list)
            nz_set = set(nzv_list)
            if (
                len(z_set) != len(zv_list)
                or len(nz_set) != len(nzv_list)
                or not nz_set
                or not z_set.issubset(kernel_set)
                or not nz_set.issubset(kernel_set)
                or (z_set & nz_set)
            ):
                raise EpistemicSecurityError(f"branch[{b_idx}]: invalid zero_vars/nonzero_vars partition")

            w1_raw = br["w1"]
            w2_raw = br["w2"]
            if (
                type(w1_raw) is not dict
                or type(w2_raw) is not dict
                or set(w1_raw.keys()) != param_set
                or set(w2_raw.keys()) != param_set
            ):
                raise EpistemicSecurityError(f"branch[{b_idx}]: w1 and w2 must map exact param_vars")

            v_idx = br["violated_clause_index"]
            if type(v_idx) is not int or not (0 <= v_idx < len(parsed_pred)):
                raise EpistemicSecurityError(f"branch[{b_idx}]: violated_clause_index out of range")

            def _eval_branch_map(raw_map: Mapping[str, Any], label: str) -> Dict[str, RatFunc]:
                out_m: Dict[str, RatFunc] = {}
                for pv in param_vars:
                    rf = eval_expr_exact(_deep_copy_json(raw_map[pv]), op_defs={})
                    for zv in sorted(z_set):
                        rf = rf.subst_rat(zv, RatFunc.const(0))
                    used_v = rf.num.variables | rf.den.variables
                    if not used_v.issubset(kernel_set - z_set):
                        raise EpistemicSecurityError(
                            f"branch[{b_idx}].{label}.{pv}: uses variables outside active kernel_vars"
                        )
                    if not _den_is_const_or_monomial_in(rf.den, nz_set):
                        raise EpistemicSecurityError(
                            f"branch[{b_idx}].{label}.{pv}: denominator must be constant or single monomial in nonzero_vars"
                        )
                    out_m[pv] = rf
                return out_m

            w1_map = _eval_branch_map(w1_raw, "w1")
            w2_map = _eval_branch_map(w2_raw, "w2")

            def _subst_world(rf: RatFunc, wmap: Mapping[str, RatFunc]) -> RatFunc:
                cur = rf
                for pv in param_vars:
                    if pv in cur.num.variables or pv in cur.den.variables:
                        cur = cur.subst_rat(pv, wmap[pv])
                return cur

            # Verify w1 satisfies ALL clauses identically on the branch (pole-safe before subtraction)
            for c_i, (lhs_rf, rel, rhs_rf) in enumerate(parsed_pred):
                l1 = _subst_world(lhs_rf, w1_map)
                r1 = _subst_world(rhs_rf, w1_map)
                if not _den_is_const_or_monomial_in(l1.den, nz_set) or not _den_is_const_or_monomial_in(r1.den, nz_set):
                    raise EpistemicSecurityError(f"branch[{b_idx}]: w1 clause {c_i} has uncontrolled pole")
                if not _check_symbolic_rel_on_branch(l1.sub(r1), rel, nz_set):
                    raise EpistemicSecurityError(
                        f"branch[{b_idx}]: w1 fails predicate clause {c_i} ({rel})"
                    )

            # Verify w2 strictly violates clause `v_idx` identically on the branch (pole-safe before subtraction)
            v_lhs, v_rel, v_rhs = parsed_pred[v_idx]
            l2 = _subst_world(v_lhs, w2_map)
            r2 = _subst_world(v_rhs, w2_map)
            if not _den_is_const_or_monomial_in(l2.den, nz_set) or not _den_is_const_or_monomial_in(r2.den, nz_set):
                raise EpistemicSecurityError(f"branch[{b_idx}]: w2 clause {v_idx} has uncontrolled pole")
            if not _check_symbolic_rel_on_branch(l2.sub(r2), _NEGATED_REL[v_rel], nz_set):
                raise EpistemicSecurityError(
                    f"branch[{b_idx}]: w2 does not strictly negate predicate clause {v_idx} ({v_rel})"
                )

            # Verify kernel-direction proportionality: (w1 - w2) || u on the branch, proving M*(w1 - w2) == 0
            # simultaneously for ALL (d - 1) rows of any (d - 1) x d measurement matrix M with u in ker(M).
            deltas = [w1_map[pv].sub(w2_map[pv]) for pv in param_vars]
            u_vec = [RatFunc.const(0) if kv in z_set else RatFunc.var(kv) for kv in kernel_vars]
            for i_p in range(d):
                for j_p in range(i_p + 1, d):
                    if not deltas[i_p].mul(u_vec[j_p]).equals(deltas[j_p].mul(u_vec[i_p])):
                        raise EpistemicSecurityError(
                            f"branch[{b_idx}]: (w1 - w2) not proportional to kernel vector u at ({i_p}, {j_p})"
                        )

            z_mask = sum(1 << kernel_idx[v] for v in z_set)
            nz_mask = sum(1 << kernel_idx[v] for v in nz_set)
            for m in range(1, 1 << d):
                if (m & nz_mask) == nz_mask and (m & z_mask) == 0:
                    covered_masks.add(m)

        if len(covered_masks) != (1 << d) - 1:
            raise EpistemicSecurityError(
                f"adversary branches incomplete: covered {len(covered_masks)} of {(1 << d) - 1} nonzero orthants"
            )
        return {"verified_rule": "MEASUREMENT_OPTIMALITY_CERT", "mode": mode, "optimal_cost": cost}

    if mode == "SYMMETRIC_MULTISET_LB":
        required = {
            "rule",
            "mode",
            "catalog_ids",
            "proposed_id",
            "proposed_cost",
            "points_a",
            "points_b",
            "distinguishing_pair_index",
            "distinguishing_prime",
        }
        if set(step.keys()) != required:
            raise EpistemicSecurityError(f"SYMMETRIC_MULTISET_LB invalid keys: {sorted(step.keys())}")
        raw_cat = step["catalog_ids"]
        if type(raw_cat) not in (list, tuple):
            raise EpistemicSecurityError("catalog_ids must be list[ident]")
        cat_ids = {_check_ident(x, "SYMMETRIC_MULTISET_LB.catalog_id") for x in raw_cat}
        pid = _check_ident(step["proposed_id"])
        if pid in cat_ids:
            raise EpistemicSecurityError("proposed measurement must be outside catalog")
        if type(step["proposed_cost"]) is not int or step["proposed_cost"] != 1:
            raise EpistemicSecurityError("minimal symmetry-breaking cost must be exact int 1")
        raw_pa = step["points_a"]
        raw_pb = step["points_b"]
        if type(raw_pa) not in (list, tuple) or type(raw_pb) not in (list, tuple):
            raise EpistemicSecurityError("points_a and points_b must be lists")
        if len(raw_pa) != len(raw_pb) or not (4 <= len(raw_pa) <= 32):
            raise EpistemicSecurityError("need equal-size point configurations with 4 <= n <= 32")
        pts_a = [parse_exact_rational(x) for x in raw_pa]
        pts_b = [parse_exact_rational(x) for x in raw_pb]
        pairs_a = [abs(pts_a[i] - pts_a[j]) for i in range(len(pts_a)) for j in range(i + 1, len(pts_a))]
        pairs_b = [abs(pts_b[i] - pts_b[j]) for i in range(len(pts_b)) for j in range(i + 1, len(pts_b))]
        if sorted(pairs_a) != sorted(pairs_b):
            raise EpistemicSecurityError("points_a and points_b do not have identical unlabeled distance multisets")
        k_idx = step["distinguishing_pair_index"]
        if type(k_idx) is not int or not (0 <= k_idx < len(pairs_a)):
            raise EpistemicSecurityError("distinguishing_pair_index out of range")
        if pairs_a[k_idx] == pairs_b[k_idx]:
            raise EpistemicSecurityError("proposed pair probe does not separate points_a and points_b")
        prime = step["distinguishing_prime"]
        if (
            type(prime) is not int
            or prime < 3
            or prime > MAX_CERT_PRIME
            or any(prime % t == 0 for t in range(2, math.isqrt(prime) + 1))
        ):
            raise EpistemicSecurityError(f"distinguishing_prime must be an odd prime <= {MAX_CERT_PRIME}")
        return {
            "verified_rule": "MEASUREMENT_OPTIMALITY_CERT",
            "mode": mode,
            "optimal_cost": 1,
            "d_a": format_exact_rational(pairs_a[k_idx]),
            "d_b": format_exact_rational(pairs_b[k_idx]),
        }

    raise EpistemicSecurityError(f"unsupported MEASUREMENT_OPTIMALITY_CERT mode: {mode!r}")


# ---- Self-Contained Exact Linear Algebra & Sparse Tensor Witness Helpers (Zero External Module Imports) ----

def _check_q_bits(q: Fraction, ctx: str) -> Fraction:
    if q.numerator.bit_length() > MAX_RATIONAL_BITS or q.denominator.bit_length() > MAX_RATIONAL_BITS:
        raise EpistemicSecurityError(f"{ctx}: rational bit-length exceeds {MAX_RATIONAL_BITS}")
    return q


def _rref_and_nullspace_q(
    matrix: Sequence[Sequence[Fraction]],
    ncols: int,
    ctx: str = "rref_q",
) -> Tuple[int, List[int], List[List[Fraction]]]:
    """Self-contained exact RREF over Q returning (rank, pivot_cols, right_nullspace_basis)."""
    m = len(matrix)
    if ncols < 0 or ncols > MAX_KERNEL_OMEGA_SUPPORT or m > MAX_KERNEL_OMEGA_SUPPORT * 4:
        raise EpistemicSecurityError(f"{ctx}: matrix {m}x{ncols} exceeds kernel limits")
    A = [list(row) for row in matrix]
    pivots: List[int] = []
    r = 0
    for c in range(ncols):
        if r >= m:
            break
        piv = None
        for i in range(r, m):
            if A[i][c] != 0:
                piv = i
                break
        if piv is None:
            continue
        if piv != r:
            A[r], A[piv] = A[piv], A[r]
        pv = A[r][c]
        if pv != 1:
            A[r] = [_check_q_bits(x / pv, ctx) for x in A[r]]
        for i in range(m):
            if i != r and A[i][c] != 0:
                f = A[i][c]
                A[i] = [_check_q_bits(A[i][j] - f * A[r][j], ctx) for j in range(ncols)]
        pivots.append(c)
        r += 1
    piv_set = set(pivots)
    free_cols = [c for c in range(ncols) if c not in piv_set]
    null_basis: List[List[Fraction]] = []
    for fc in free_cols:
        vec = [Fraction(0)] * ncols
        vec[fc] = Fraction(1)
        for row_idx, pc in enumerate(pivots):
            if A[row_idx][fc] != 0:
                vec[pc] = -A[row_idx][fc]
        null_basis.append(vec)
    return len(pivots), pivots, null_basis


def _validate_sparse_tensor_spec(
    raw: Any,
    ctx: str,
) -> Tuple[Tuple[int, ...], Tuple[Tuple[Tuple[int, ...], Fraction], ...]]:
    """Validate explicit sparse tensor {'shape': [...], 'entries': [[coords, rational], ...]}."""
    if type(raw) is not dict or set(raw.keys()) != {"shape", "entries"}:
        raise EpistemicSecurityError(f"{ctx}: tensor spec must have exact keys {{'shape', 'entries'}}")
    raw_shape = raw["shape"]
    if type(raw_shape) is not list or not (2 <= len(raw_shape) <= MAX_KERNEL_TENSOR_ORDER):
        raise EpistemicSecurityError(f"{ctx}: shape must have order in 2..{MAX_KERNEL_TENSOR_ORDER}")
    shape: List[int] = []
    total_elems = 1
    for a, dim in enumerate(raw_shape):
        if type(dim) is not int or not (1 <= dim <= MAX_KERNEL_TENSOR_DIM):
            raise EpistemicSecurityError(f"{ctx}: shape[{a}] out of range 1..{MAX_KERNEL_TENSOR_DIM}")
        shape.append(dim)
        total_elems *= dim
    if total_elems > MAX_KERNEL_TENSOR_ELEMS:
        raise EpistemicSecurityError(f"{ctx}: tensor element count {total_elems} exceeds cap {MAX_KERNEL_TENSOR_ELEMS}")
    order = len(shape)
    raw_entries = raw["entries"]
    if type(raw_entries) is not list or len(raw_entries) > MAX_KERNEL_TENSOR_NNZ:
        raise EpistemicSecurityError(f"{ctx}: entries must be list of len <= {MAX_KERNEL_TENSOR_NNZ}")
    parsed: List[Tuple[Tuple[int, ...], Fraction]] = []
    prev_coord: Optional[Tuple[int, ...]] = None
    for idx, item in enumerate(raw_entries):
        if type(item) is not list or len(item) != 2:
            raise EpistemicSecurityError(f"{ctx}.entries[{idx}]: must be [coords, value]")
        c_raw, v_raw = item
        if type(c_raw) is not list or len(c_raw) != order:
            raise EpistemicSecurityError(f"{ctx}.entries[{idx}]: coord length mismatch")
        coord_list: List[int] = []
        for a, ci in enumerate(c_raw):
            if type(ci) is not int or not (0 <= ci < shape[a]):
                raise EpistemicSecurityError(f"{ctx}.entries[{idx}]: coord[{a}] out of range")
            coord_list.append(ci)
        coord = tuple(coord_list)
        if prev_coord is not None and not (prev_coord < coord):
            raise EpistemicSecurityError(f"{ctx}.entries[{idx}]: coordinates must be strictly ascending")
        prev_coord = coord
        val = parse_exact_rational(v_raw, f"{ctx}.entries[{idx}].val")
        if val == 0:
            raise EpistemicSecurityError(f"{ctx}.entries[{idx}]: sparse entries must be nonzero")
        parsed.append((coord, val))
    return tuple(shape), tuple(parsed)


def _poly_mul_trunc_q_kernel(a: Sequence[Fraction], b: Sequence[Fraction], deg_cap: int, ctx: str) -> List[Fraction]:
    out_len = min(len(a) + len(b) - 1, deg_cap + 1)
    res = [Fraction(0)] * out_len
    for i, ca in enumerate(a):
        if ca == 0 or i > deg_cap:
            continue
        lim = min(len(b), deg_cap + 1 - i)
        for j in range(lim):
            cb = b[j]
            if cb != 0:
                res[i + j] = _check_q_bits(res[i + j] + ca * cb, ctx)
    return res


def _verify_border_cp_witness_q(
    shape: Tuple[int, ...],
    entries: Tuple[Tuple[Tuple[int, ...], Fraction], ...],
    cert: Any,
    ctx: str,
) -> int:
    """Self-contained exact Q[eps]/(eps^{e+1}) border-CP contraction verifier; returns rank R."""
    if type(cert) is not dict or set(cert.keys()) != {"error_degree", "terms"}:
        raise EpistemicSecurityError(f"{ctx}: border_cp must have exact keys {{'error_degree', 'terms'}}")
    err_deg = cert["error_degree"]
    if type(err_deg) is not int or not (0 <= err_deg <= MAX_KERNEL_BORDER_DEGREE):
        raise EpistemicSecurityError(f"{ctx}: error_degree must be int in 0..{MAX_KERNEL_BORDER_DEGREE}")
    terms = cert["terms"]
    if type(terms) is not list or not (1 <= len(terms) <= MAX_KERNEL_BORDER_RANK):
        raise EpistemicSecurityError(f"{ctx}: terms must be list of len 1..{MAX_KERNEL_BORDER_RANK}")
    order = len(shape)
    entry_map = dict(entries)

    def _parse_poly(raw_p: Any, pctx: str) -> List[Fraction]:
        if type(raw_p) is not list or not (1 <= len(raw_p) <= err_deg + 1):
            raise EpistemicSecurityError(f"{pctx}: poly must be list of len 1..{err_deg + 1}")
        return [parse_exact_rational(c, f"{pctx}[{k}]") for k, c in enumerate(raw_p)]

    coords_list = list(itertools.product(*(range(n) for n in shape)))
    acc: List[List[Fraction]] = [[Fraction(0)] * (err_deg + 1) for _ in range(len(coords_list))]
    for tidx, term in enumerate(terms):
        if type(term) is not dict or set(term.keys()) != {"scale_poly", "factors"}:
            raise EpistemicSecurityError(f"{ctx}.terms[{tidx}]: must have exact keys {{'scale_poly', 'factors'}}")
        scale_p = _parse_poly(term["scale_poly"], f"{ctx}.terms[{tidx}].scale_poly")
        raw_factors = term["factors"]
        if type(raw_factors) is not list or len(raw_factors) != order:
            raise EpistemicSecurityError(f"{ctx}.terms[{tidx}]: factor count mismatch")
        factors_p: List[List[List[Fraction]]] = []
        for m, fvec in enumerate(raw_factors):
            if type(fvec) is not list or len(fvec) != shape[m]:
                raise EpistemicSecurityError(f"{ctx}.terms[{tidx}].factors[{m}]: length mismatch")
            factors_p.append([_parse_poly(p_raw, f"{ctx}.terms[{tidx}].f[{m}][{ci}]") for ci, p_raw in enumerate(fvec)])
        for flat_i, coord in enumerate(coords_list):
            prod = scale_p
            for m, ci in enumerate(coord):
                prod = _poly_mul_trunc_q_kernel(prod, factors_p[m][ci], err_deg, ctx)
                if all(x == 0 for x in prod):
                    break
            cell = acc[flat_i]
            for deg, coeff in enumerate(prod):
                if coeff != 0:
                    cell[deg] = _check_q_bits(cell[deg] + coeff, ctx)

    for flat_i, coord in enumerate(coords_list):
        cell = acc[flat_i]
        for deg in range(err_deg):
            if cell[deg] != 0:
                raise EpistemicSecurityError(f"{ctx}: nonzero lower-order eps^{deg} term at {coord}")
        expected = entry_map.get(coord, Fraction(0))
        if cell[err_deg] != expected:
            raise EpistemicSecurityError(f"{ctx}: eps^{err_deg} mismatch at {coord}: {cell[err_deg]} != {expected}")
    return len(terms)


def _verify_111_border_apolarity_q(
    shape: Tuple[int, ...],
    entries: Tuple[Tuple[Tuple[int, ...], Fraction], ...],
    ctx: str,
) -> int:
    """Self-contained exact (1,...,1)-border apolarity LB over Q for concise equidimensional tensors."""
    order = len(shape)
    if order < 3:
        raise EpistemicSecurityError(f"{ctx}: (1,...,1)-border apolarity requires order >= 3")
    D = shape[0]
    if D < 2 or any(dim != D for dim in shape):
        raise EpistemicSecurityError(f"{ctx}: requires equidimensional shape (D,...,D) with D >= 2")

    supp_coords = [c for c, _ in entries]
    supp_by_mode: List[List[Tuple[int, ...]]] = []
    supp_sets: List[Set[Tuple[int, ...]]] = []
    for r in range(order):
        s_set = {c[:r] + c[r + 1 :] for c in supp_coords}
        supp_sets.append(s_set)
        supp_by_mode.append(sorted(s_set))

    # Hash join on modes 0 and 1, filtered by remaining modes 2..order-1
    tail_to_x0: Dict[Tuple[int, ...], List[int]] = {}
    for tup1 in supp_by_mode[1]:
        tail_to_x0.setdefault(tup1[1:], []).append(tup1[0])
    omega_list: List[Tuple[int, ...]] = []
    for tup0 in supp_by_mode[0]:
        tail = tup0[1:]
        for x0 in tail_to_x0.get(tail, ()):
            cand = (x0,) + tup0
            if all((cand[:r] + cand[r + 1 :]) in supp_sets[r] for r in range(2, order)):
                omega_list.append(cand)
                if len(omega_list) > MAX_KERNEL_OMEGA_SUPPORT:
                    raise EpistemicSecurityError(f"{ctx}: Omega support exceeds cap {MAX_KERNEL_OMEGA_SUPPORT}")
    omega_list.sort()
    omega_index = {c: idx for idx, c in enumerate(omega_list)}
    n_vars = len(omega_list)

    # Incremental sparse pivot-indexed row-echelon basis (avoids dense 1344x512 RREF)
    # while deterministically enforcing total_rows <= MAX_BORDER_APOLARITY_ROWS (2048).
    basis: Dict[int, Dict[int, Fraction]] = {}
    total_rows = 0
    for r in range(order):
        cols = supp_by_mode[r]
        col_map = {k: idx for idx, k in enumerate(cols)}
        mat = [[Fraction(0)] * len(cols) for _ in range(D)]
        for coord, val in entries:
            mat[coord[r]][col_map[coord[:r] + coord[r + 1 :]]] += val
        rk, _, null_basis = _rref_and_nullspace_q(mat, len(cols), f"{ctx}.mode{r}")
        if rk != D:
            raise EpistemicSecurityError(f"{ctx}: tensor not concise on mode {r} (rank {rk} < {D})")
        for nv in null_basis:
            nz = [(cols[j], coeff) for j, coeff in enumerate(nv) if coeff != 0]
            for slice_idx in range(D):
                srow: Dict[int, Fraction] = {}
                for rest, coeff in nz:
                    full = rest[:r] + (slice_idx,) + rest[r:]
                    v_idx = omega_index.get(full)
                    if v_idx is not None:
                        nv_val = _check_q_bits(srow.get(v_idx, Fraction(0)) + coeff, ctx)
                        if nv_val == 0:
                            srow.pop(v_idx, None)
                        else:
                            srow[v_idx] = nv_val
                if not srow:
                    continue
                total_rows += 1
                if total_rows > MAX_BORDER_APOLARITY_ROWS:
                    raise EpistemicSecurityError(
                        f"{ctx}.constraints: row count exceeds cap {MAX_BORDER_APOLARITY_ROWS}"
                    )
                if n_vars - len(basis) < D:
                    continue
                while srow:
                    piv_c = min(srow.keys())
                    if piv_c in basis:
                        factor = srow[piv_c]
                        brow = basis[piv_c]
                        for c_j, b_val in brow.items():
                            nv_val = _check_q_bits(srow.get(c_j, Fraction(0)) - factor * b_val, ctx)
                            if nv_val == 0:
                                srow.pop(c_j, None)
                            else:
                                srow[c_j] = nv_val
                    else:
                        pv = srow[piv_c]
                        if pv != 1:
                            srow = {c_j: _check_q_bits(v / pv, ctx) for c_j, v in srow.items()}
                        basis[piv_c] = srow
                        break
    c_rank = len(basis)
    dim_w = n_vars - c_rank
    if dim_w >= D:
        raise EpistemicSecurityError(f"{ctx}: (1,...,1)-border apolarity obstruction absent (dim W={dim_w} >= D={D})")
    return D + 1


def _compute_max_koszul_lb_order3_q(
    shape: Tuple[int, ...],
    entries: Tuple[Tuple[Tuple[int, ...], Fraction], ...],
    ctx: str,
) -> int:
    """Compute exact max Koszul K_1/K_2 border-rank lower bound across all 6 mode pairs of an order-3 tensor."""
    if len(shape) != 3:
        raise EpistemicSecurityError(f"{ctx}: Koszul flattening requires order-3 tensor")
    entry_map = dict(entries)
    best_lb = 0
    for mw in range(3):
        na = shape[mw]
        for md in range(3):
            if md == mw:
                continue
            mc = 3 - mw - md
            nb, nc = shape[md], shape[mc]
            for p_deg in (1, 2):
                if p_deg >= na:
                    continue
                basis_p = list(itertools.combinations(range(na), p_deg))
                basis_p1 = list(itertools.combinations(range(na), p_deg + 1))
                nrows = len(basis_p1) * nc
                ncols = len(basis_p) * nb
                if nrows > MAX_KERNEL_KOSZUL_DIM or ncols > MAX_KERNEL_KOSZUL_DIM:
                    raise EpistemicSecurityError(
                        f"{ctx}: Koszul matrix {nrows}x{ncols} exceeds cap {MAX_KERNEL_KOSZUL_DIM}"
                    )
                p1_idx = {tup: idx for idx, tup in enumerate(basis_p1)}
                mat = [[Fraction(0)] * ncols for _ in range(nrows)]
                for bp_i, comb_p in enumerate(basis_p):
                    comb_set = set(comb_p)
                    for j in range(nb):
                        col = bp_i * nb + j
                        for a in range(na):
                            if a in comb_set:
                                continue
                            inv = sum(1 for x in comb_p if x < a)
                            sign = Fraction(-1 if (inv & 1) else 1)
                            merged = tuple(sorted(comb_p + (a,)))
                            row_block = p1_idx[merged]
                            for k in range(nc):
                                coords = [0, 0, 0]
                                coords[mw] = a
                                coords[md] = j
                                coords[mc] = k
                                val = entry_map.get((coords[0], coords[1], coords[2]))
                                if val is not None:
                                    mat[row_block * nc + k][col] += sign * val
                rk, _, _ = _rref_and_nullspace_q(mat, ncols, f"{ctx}.K{p_deg}")
                div = math.comb(na - 1, p_deg)
                lb = (rk + div - 1) // div
                if lb > best_lb:
                    best_lb = lb
    return best_lb


def _verify_inexpressibility_step(step: Mapping[str, Any]) -> Dict[str, Any]:
    """Verify mathematically that a closed base algebra cannot express a target operation.

    Supports:
      - FINITE_STENCIL_INVARIANCE: base algebra with pointwise rational ops + any finite
        stencil S = {x0, x0 + h_1, ..., x0 + h_r} preserves equality on S, yet witness
        polynomials f1, f2 agree identically on S while having distinct exact limit slopes
        at x0 (constructive Lagrange-vanishing obstruction).
      - KOSZUL_RANK_INVARIANCE: self-contained verification on arbitrary explicit sparse
        order-3 tensors (src_tensor, dst_tensor) + explicit border-CP witness for src_tensor,
        proving max Koszul K1/K2 LB on dst_tensor <= border UB of src_tensor < (1,1,1)-border
        apolarity LB of dst_tensor.
    """
    mode = step.get("mode")
    if mode == "FINITE_STENCIL_INVARIANCE":
        required = {
            "rule",
            "mode",
            "base_generators",
            "x0",
            "stencil_offsets",
            "witness_f1",
            "witness_f2",
            "var",
        }
        if set(step.keys()) != required:
            raise EpistemicSecurityError(f"INEXPRESSIBILITY_CERT invalid keys: {sorted(step.keys())}")
        raw_gens = step["base_generators"]
        if type(raw_gens) not in (list, tuple) or not all(type(x) is str for x in raw_gens):
            raise EpistemicSecurityError("base_generators must be list[str]")
        gens = set(raw_gens)
        allowed_base_gens = {"const", "var_x0", "eval_stencil", "add", "sub", "mul", "div", "pow_int"}
        if not gens or not gens.issubset(allowed_base_gens):
            raise EpistemicSecurityError(f"base_generators outside allowed finite-stencil set: {sorted(gens)}")
        var = _check_var(step["var"])
        x0 = parse_exact_rational(step["x0"])
        raw_offsets = step["stencil_offsets"]
        if type(raw_offsets) not in (list, tuple):
            raise EpistemicSecurityError("stencil_offsets must be list")
        if len(raw_offsets) > MAX_STENCIL_POINTS:
            raise EpistemicSecurityError("too many stencil points")
        offsets = [parse_exact_rational(h) for h in raw_offsets]
        if any(h == 0 for h in offsets):
            raise EpistemicSecurityError("stencil_offsets must all be nonzero")
        stencil_pts = [x0] + [x0 + h for h in offsets]
        if len(set(stencil_pts)) != len(stencil_pts):
            raise EpistemicSecurityError("stencil_offsets must be pairwise distinct")

        f1_rf = eval_expr_exact(_deep_copy_json(step["witness_f1"]), op_defs={})
        f2_rf = eval_expr_exact(_deep_copy_json(step["witness_f2"]), op_defs={})
        if (f1_rf.num.variables | f1_rf.den.variables | f2_rf.num.variables | f2_rf.den.variables) - {var}:
            raise EpistemicSecurityError("witness functions must be univariate in var")

        # 1. Verify exact agreement on EVERY stencil point s in S!
        for s in stencil_pts:
            d1 = f1_rf.den.eval_var(var, s)
            d2 = f2_rf.den.eval_var(var, s)
            if d1.is_zero() or d2.is_zero():
                raise EpistemicSecurityError("witness undefined on stencil point")
            v1 = f1_rf.num.eval_var(var, s).const_value() / d1.const_value()
            v2 = f2_rf.num.eval_var(var, s).const_value() / d2.const_value()
            if v1 != v2:
                raise EpistemicSecurityError(f"witnesses disagree at stencil point {s}: {v1} != {v2}")

        # 2. Verify exact target limit slope differs at x0!
        h_var = "__inexp_h"

        def _slope_at_x0(rf: RatFunc) -> Fraction:
            val0 = rf.num.eval_var(var, x0).const_value() / rf.den.eval_var(var, x0).const_value()
            shifted = rf.subst_rat(var, RatFunc.const(x0).add(RatFunc.var(h_var)))
            quot = shifted.sub(RatFunc.const(val0)).div(RatFunc.var(h_var))
            lim_rf = quot.eval_limit(h_var, RatFunc.const(0))
            return lim_rf.const_value()

        s1 = _slope_at_x0(f1_rf)
        s2 = _slope_at_x0(f2_rf)
        if s1 == s2:
            raise EpistemicSecurityError(f"witnesses have identical target slopes at x0: {s1} == {s2}")
        return {
            "verified_rule": "INEXPRESSIBILITY_CERT",
            "mode": mode,
            "stencil_size": len(stencil_pts),
            "slope_f1": format_exact_rational(s1),
            "slope_f2": format_exact_rational(s2),
        }

    if mode == "KOSZUL_RANK_INVARIANCE":
        required = {
            "rule",
            "mode",
            "src_tensor",
            "src_border_cp",
            "dst_tensor",
            "koszul_lb_b",
            "ub_a",
            "extended_lb_b",
        }
        optional = {"src_name", "dst_name"}
        keys = set(step.keys())
        if not required.issubset(keys) or not keys.issubset(required | optional):
            raise EpistemicSecurityError(f"KOSZUL_RANK_INVARIANCE invalid keys: {sorted(keys)}")
        if "src_name" in step:
            _check_ident(step["src_name"], "KOSZUL_RANK_INVARIANCE.src_name")
        if "dst_name" in step:
            _check_ident(step["dst_name"], "KOSZUL_RANK_INVARIANCE.dst_name")
        k_lb = step["koszul_lb_b"]
        ub_a = step["ub_a"]
        ext_lb = step["extended_lb_b"]
        if not (type(k_lb) is int and type(ub_a) is int and type(ext_lb) is int):
            raise EpistemicSecurityError("rank bounds must be exact ints")

        src_shape, src_entries = _validate_sparse_tensor_spec(step["src_tensor"], "KOSZUL_RANK_INVARIANCE.src_tensor")
        dst_shape, dst_entries = _validate_sparse_tensor_spec(step["dst_tensor"], "KOSZUL_RANK_INVARIANCE.dst_tensor")
        if len(src_shape) != 3 or len(dst_shape) != 3:
            raise EpistemicSecurityError("KOSZUL_RANK_INVARIANCE requires order-3 tensors")
        actual_ub_a = _verify_border_cp_witness_q(src_shape, src_entries, step["src_border_cp"], "KOSZUL_RANK_INVARIANCE.src_border_cp")
        actual_k_lb = _compute_max_koszul_lb_order3_q(dst_shape, dst_entries, "KOSZUL_RANK_INVARIANCE.dst_koszul")
        actual_ext_lb = _verify_111_border_apolarity_q(dst_shape, dst_entries, "KOSZUL_RANK_INVARIANCE.dst_apolar")
        if actual_k_lb != k_lb or actual_ub_a != ub_a or actual_ext_lb != ext_lb:
            raise EpistemicSecurityError(
                f"KOSZUL_RANK_INVARIANCE mismatch: actual ({actual_k_lb}, {actual_ub_a}, {actual_ext_lb}) "
                f"!= claimed ({k_lb}, {ub_a}, {ext_lb})"
            )
        if not (actual_k_lb <= actual_ub_a < actual_ext_lb):
            raise EpistemicSecurityError("strict separation koszul_lb <= ub_a < extended_lb failed")
        return {
            "verified_rule": "INEXPRESSIBILITY_CERT",
            "mode": mode,
            "koszul_lb": actual_k_lb,
            "ub_a": actual_ub_a,
            "extended_lb": actual_ext_lb,
        }

    raise EpistemicSecurityError(f"unsupported INEXPRESSIBILITY_CERT mode: {mode!r}")


def _verify_dual_extension_soundness_step(
    step: Mapping[str, Any],
    op_defs: Mapping[str, OperatorDef],
) -> Dict[str, Any]:
    """Verify by exact structural induction that DUAL_RING_Q_EPS2 agrees with reference MACRO_SCHEMA."""
    required = {"rule", "extension_op_id", "reference_macro_op_id", "generators"}
    if set(step.keys()) != required:
        raise EpistemicSecurityError(f"DUAL_EXTENSION_SOUNDNESS invalid keys: {sorted(step.keys())}")
    ext_id = _check_ident(step["extension_op_id"])
    ref_id = _check_ident(step["reference_macro_op_id"])
    if ext_id not in op_defs or ref_id not in op_defs:
        raise EpistemicSecurityError("extension_op_id or reference_macro_op_id undeclared")
    if op_defs[ext_id].kind != "ALGEBRA_EXTENSION" or op_defs[ref_id].kind != "MACRO_SCHEMA":
        raise EpistemicSecurityError("DUAL_EXTENSION_SOUNDNESS requires ALGEBRA_EXTENSION and MACRO_SCHEMA")

    raw_gens = step["generators"]
    if type(raw_gens) not in (list, tuple) or not all(type(x) is str for x in raw_gens):
        raise EpistemicSecurityError("DUAL_EXTENSION_SOUNDNESS generators must be list[str]")
    gens = set(raw_gens)
    required_gens = {"const", "var", "add", "sub", "mul", "div", "pow"}
    if gens != required_gens:
        raise EpistemicSecurityError(f"DUAL_EXTENSION_SOUNDNESS must cover all 7 ring generators: {sorted(required_gens)}")

    # Certify universal 2-jet locality of reference MACRO_SCHEMA (Phi_ref(F) == LF on ALL regular Q(x))
    res_ref = _eval_formal_2jet_operator(op_defs[ref_id], op_defs)
    if not res_ref.phi.equals(RatFunc.var(res_ref.v_lf)):
        raise EpistemicSecurityError(
            f"DUAL_EXTENSION_SOUNDNESS requires reference MACRO_SCHEMA to equal exact 1-jet slope, got {res_ref.phi}"
        )

    x = e_var("x")
    x0 = e_var("x0")
    dx = e_sub(x, x0)
    a_expr = e_add(e_add(e_var("A0"), e_mul(e_var("LA"), dx)), e_mul(e_var("RA"), e_pow(dx, 2)))
    b_expr = e_add(e_add(e_var("B0"), e_mul(e_var("LB"), dx)), e_mul(e_var("RB"), e_pow(dx, 2)))
    cases: Dict[str, Expr] = {
        "const": e_var("C0"),
        "var": x,
        "add": e_add(a_expr, b_expr),
        "sub": e_sub(a_expr, b_expr),
        "mul": e_mul(a_expr, b_expr),
        "div": e_div(a_expr, b_expr),
        "pow": e_pow(a_expr, 3),
    }
    for gname, expr in cases.items():
        ext_rf = eval_expr_exact(e_call(ext_id, [expr, x]), op_defs).subst_rat("x", RatFunc.var("x0"))
        ref_rf = eval_expr_exact(e_call(ref_id, [expr, x]), op_defs).subst_rat("x", RatFunc.var("x0"))
        if not ext_rf.equals(ref_rf):
            raise EpistemicSecurityError(
                f"DUAL_EXTENSION_SOUNDNESS mismatch on generator {gname!r}: {ext_rf} != {ref_rf}"
            )
    return {"verified_rule": "DUAL_EXTENSION_SOUNDNESS", "verified_generators": sorted(required_gens)}


def _verify_tensor_non_degen_bridge_step(step: Mapping[str, Any]) -> Dict[str, Any]:
    """Self-contained exact tensor non-degeneration verifier (src_tensor !|> dst_tensor).

    Verifies from explicit sparse tensor witnesses (zero external module imports):
      1. Equal order n >= 3 between src_tensor and dst_tensor,
      2. Explicit Q[eps]/(eps^{e+1}) border-CP decomposition certifies underline_R(src) <= src_border_ub,
      3. Exact (1,...,1)-border apolarity on concise dst_tensor certifies underline_R(dst) >= dst_border_lb,
      4. Strict gap src_border_ub < dst_border_lb.
    """
    required = {"rule", "src_tensor", "src_border_cp", "dst_tensor", "src_border_ub", "dst_border_lb"}
    optional = {"src_name", "dst_name"}
    keys = set(step.keys())
    if not required.issubset(keys) or not keys.issubset(required | optional):
        raise EpistemicSecurityError(f"TENSOR_NON_DEGEN_BRIDGE invalid keys: {sorted(keys)}")
    if "src_name" in step:
        _check_ident(step["src_name"], "TENSOR_NON_DEGEN_BRIDGE.src_name")
    if "dst_name" in step:
        _check_ident(step["dst_name"], "TENSOR_NON_DEGEN_BRIDGE.dst_name")
    claimed_ub = step["src_border_ub"]
    claimed_lb = step["dst_border_lb"]
    if type(claimed_ub) is not int or type(claimed_lb) is not int:
        raise EpistemicSecurityError("TENSOR_NON_DEGEN_BRIDGE bounds must be exact ints")

    src_shape, src_entries = _validate_sparse_tensor_spec(step["src_tensor"], "TENSOR_NON_DEGEN_BRIDGE.src_tensor")
    dst_shape, dst_entries = _validate_sparse_tensor_spec(step["dst_tensor"], "TENSOR_NON_DEGEN_BRIDGE.dst_tensor")
    if len(src_shape) != len(dst_shape) or len(src_shape) < 3:
        raise EpistemicSecurityError("TENSOR_NON_DEGEN_BRIDGE requires equal tensor order >= 3")

    ub = _verify_border_cp_witness_q(src_shape, src_entries, step["src_border_cp"], "TENSOR_NON_DEGEN_BRIDGE.src_border_cp")
    lb = _verify_111_border_apolarity_q(dst_shape, dst_entries, "TENSOR_NON_DEGEN_BRIDGE.dst_apolar")
    if ub != claimed_ub or lb != claimed_lb or not (ub < lb):
        raise EpistemicSecurityError(f"TENSOR_NON_DEGEN_BRIDGE failed: ub={ub}, lb={lb}")
    return {"verified_rule": "TENSOR_NON_DEGEN_BRIDGE", "ub": ub, "lb": lb}


def _parse_strict_bitmask_subset(raw: Any, universe_size: int, *, allow_empty: bool, ctx: str) -> int:
    """Parse strictly ascending integer indices in [0, universe_size) into a bitmask."""
    if type(raw) is not list:
        raise EpistemicSecurityError(f"{ctx}: must be list[int]")
    if not allow_empty and not raw:
        raise EpistemicSecurityError(f"{ctx}: must be non-empty")
    if len(raw) > universe_size:
        raise EpistemicSecurityError(f"{ctx}: length exceeds universe_size {universe_size}")
    mask = 0
    prev = -1
    for idx, val in enumerate(raw):
        if type(val) is not int or not (0 <= val < universe_size):
            raise EpistemicSecurityError(f"{ctx}[{idx}]: element {val!r} outside 0..{universe_size - 1}")
        if val <= prev:
            raise EpistemicSecurityError(f"{ctx}[{idx}]: elements must be strictly ascending without duplicates")
        prev = val
        mask |= 1 << val
    return mask


def _verify_finite_hitting_set_step(step: Mapping[str, Any]) -> Dict[str, Any]:
    """Domain-agnostic, strictly iterative (zero-recursion) finite hitting-set verifier.

    Modes over abstract candidate universe U = {0, ..., universe_size - 1} (1..64):
      - SUFFICIENCY: proves `selected` hits every clause in `clauses`.
      - COUNTEREXAMPLE: proves `selected` fails to hit `failing_clause`.
      - UNSAT_REFUTATION_TREE: proves via an explicit iterative preorder refutation tree
        (capped at MAX_REFUTATION_NODES) that NO subset of U of size <= max_size hits
        all clauses in `clauses` (zero unverified symmetry axioms).
    """
    mode = step.get("mode")
    u_size = step.get("universe_size")
    if type(u_size) is not int or not (1 <= u_size <= MAX_HITTING_SET_UNIVERSE):
        raise EpistemicSecurityError(f"FINITE_HITTING_SET_CERT universe_size must be int in 1..{MAX_HITTING_SET_UNIVERSE}")

    if mode == "SUFFICIENCY":
        required = {"rule", "mode", "universe_size", "selected", "clauses"}
        if set(step.keys()) != required:
            raise EpistemicSecurityError(f"FINITE_HITTING_SET_CERT(SUFFICIENCY) invalid keys: {sorted(step.keys())}")
        sel_mask = _parse_strict_bitmask_subset(step["selected"], u_size, allow_empty=True, ctx="selected")
        raw_clauses = step["clauses"]
        if type(raw_clauses) is not list or not (1 <= len(raw_clauses) <= MAX_HITTING_SET_CLAUSES):
            raise EpistemicSecurityError(f"clauses must be list of 1..{MAX_HITTING_SET_CLAUSES} clauses")
        for idx, cl in enumerate(raw_clauses):
            cmask = _parse_strict_bitmask_subset(cl, u_size, allow_empty=False, ctx=f"clauses[{idx}]")
            if (sel_mask & cmask) == 0:
                raise EpistemicSecurityError(f"FINITE_HITTING_SET_CERT(SUFFICIENCY): selected misses clause {idx}")
        return {
            "verified_rule": "FINITE_HITTING_SET_CERT",
            "mode": mode,
            "universe_size": u_size,
            "hitting_set_size": len(step["selected"]),
            "clause_count": len(raw_clauses),
        }

    if mode == "COUNTEREXAMPLE":
        required = {"rule", "mode", "universe_size", "selected", "failing_clause"}
        if set(step.keys()) != required:
            raise EpistemicSecurityError(f"FINITE_HITTING_SET_CERT(COUNTEREXAMPLE) invalid keys: {sorted(step.keys())}")
        sel_mask = _parse_strict_bitmask_subset(step["selected"], u_size, allow_empty=True, ctx="selected")
        cmask = _parse_strict_bitmask_subset(step["failing_clause"], u_size, allow_empty=False, ctx="failing_clause")
        if (sel_mask & cmask) != 0:
            raise EpistemicSecurityError("FINITE_HITTING_SET_CERT(COUNTEREXAMPLE): selected actually hits failing_clause")
        return {
            "verified_rule": "FINITE_HITTING_SET_CERT",
            "mode": mode,
            "universe_size": u_size,
            "selected_size": len(step["selected"]),
        }

    if mode == "UNSAT_REFUTATION_TREE":
        required = {"rule", "mode", "universe_size", "max_size", "clauses", "tree"}
        if set(step.keys()) != required:
            raise EpistemicSecurityError(f"FINITE_HITTING_SET_CERT(UNSAT_REFUTATION_TREE) invalid keys: {sorted(step.keys())}")
        max_size = step["max_size"]
        if type(max_size) is not int or not (0 <= max_size < u_size):
            raise EpistemicSecurityError(f"max_size must be int in 0..{u_size - 1}")
        raw_clauses = step["clauses"]
        if type(raw_clauses) is not list or not (1 <= len(raw_clauses) <= MAX_HITTING_SET_CLAUSES):
            raise EpistemicSecurityError(f"clauses must be list of 1..{MAX_HITTING_SET_CLAUSES} clauses")
        clause_masks = [
            _parse_strict_bitmask_subset(cl, u_size, allow_empty=False, ctx=f"clauses[{idx}]")
            for idx, cl in enumerate(raw_clauses)
        ]
        n_clauses = len(clause_masks)
        tree = step["tree"]
        if type(tree) is not list or not (1 <= len(tree) <= MAX_REFUTATION_NODES):
            raise EpistemicSecurityError(f"tree must be list of 1..{MAX_REFUTATION_NODES} clause indices")

        # Strictly iterative preorder DFS over explicit stack (zero recursion!)
        full_avail = (1 << u_size) - 1
        stack: List[Tuple[int, int, int]] = [(0, full_avail, max_size)]
        cursor = 0
        n_nodes = len(tree)
        while stack:
            chosen, avail, rem = stack.pop()
            if cursor >= n_nodes:
                raise EpistemicSecurityError("FINITE_HITTING_SET_CERT(UNSAT_REFUTATION_TREE): truncated refutation tree")
            w_idx = tree[cursor]
            cursor += 1
            if type(w_idx) is not int or not (0 <= w_idx < n_clauses):
                raise EpistemicSecurityError(f"tree[{cursor - 1}]: invalid clause index {w_idx!r}")
            cmask = clause_masks[w_idx]
            if (chosen & cmask) != 0:
                raise EpistemicSecurityError(
                    f"tree[{cursor - 1}]: chosen subset already hits clause {w_idx}"
                )
            if rem > 0:
                choices = cmask & avail
                children: List[Tuple[int, int, int]] = []
                cur_avail = avail
                while choices:
                    bit = choices & -choices
                    choices -= bit
                    cur_avail &= ~bit
                    children.append((chosen | bit, cur_avail, rem - 1))
                # Push in reverse order so LIFO stack visits bits in canonical ascending preorder
                for ch in reversed(children):
                    stack.append(ch)
        if cursor != n_nodes:
            raise EpistemicSecurityError(
                f"FINITE_HITTING_SET_CERT(UNSAT_REFUTATION_TREE): {n_nodes - cursor} trailing unused tree nodes"
            )
        return {
            "verified_rule": "FINITE_HITTING_SET_CERT",
            "mode": mode,
            "universe_size": u_size,
            "max_size": max_size,
            "nodes_checked": cursor,
            "clause_count": n_clauses,
        }

    raise EpistemicSecurityError(f"unsupported FINITE_HITTING_SET_CERT mode: {mode!r}")


# ---- Whole Knowledge-Base Independent Verifier ----

@dataclasses.dataclass(frozen=True)
class VerifiedKnowledgeBase:
    """Immutable verified epistemic knowledge base."""

    records: Mapping[str, KnowledgeRecord]
    op_defs: Mapping[str, OperatorDef]
    topo_order: Tuple[str, ...]
    record_digests: Mapping[str, str]
    kb_sha256: str
    total_mdl_cost: int


def _verify_record_conclusion_binding(
    rec: KnowledgeRecord,
    verified_step_summaries: Sequence[Tuple[str, Dict[str, Any], Dict[str, Any]]],
    verified_ops: Mapping[str, OperatorDef],
) -> None:
    """Fail-closed check ensuring rec.statement is actually proved by rec.steps (prevents dummy-step forgery)."""
    if rec.kind in ("AXIOM", "DEFINITION", "OBLIGATION"):
        return
    if rec.kind == "OPERATOR_DEF":
        assert rec.operator_def is not None
        if rec.statement.get("op_id") != rec.operator_def.op_id:
            raise EpistemicSecurityError(f"OPERATOR_DEF {rec.record_id!r}: statement.op_id mismatch")
        return

    stmt = _deep_copy_json(rec.statement)

    if rec.kind == "MEASUREMENT_DESIGN":
        pid = stmt.get("proposed_id")
        pcost = stmt.get("proposed_cost")
        matched = False
        for rule, raw_step, _ in verified_step_summaries:
            if rule != "MEASUREMENT_OPTIMALITY_CERT":
                continue
            if not _json_strict_eq(raw_step.get("proposed_id"), pid) or not _json_strict_eq(raw_step.get("proposed_cost"), pcost):
                continue
            if "distinguishing_pair_index" in stmt and not _json_strict_eq(
                raw_step.get("distinguishing_pair_index"), stmt["distinguishing_pair_index"]
            ):
                continue
            if "distinguishing_prime" in stmt and not _json_strict_eq(
                raw_step.get("distinguishing_prime"), stmt["distinguishing_prime"]
            ):
                continue
            matched = True
        if not matched:
            raise EpistemicSecurityError(f"MEASUREMENT_DESIGN {rec.record_id!r}: statement not established by step")
        return

    if rec.kind == "IMPOSSIBILITY":
        imp_schemas = 0

        if "stencil_size" in stmt or "inexpressible" in stmt:
            imp_schemas += 1
            if not any(
                rule == "INEXPRESSIBILITY_CERT"
                and raw_step.get("mode") == "FINITE_STENCIL_INVARIANCE"
                and _json_strict_eq(stmt.get("stencil_size"), info.get("stencil_size"))
                and stmt.get("inexpressible") is True
                for rule, raw_step, info in verified_step_summaries
            ):
                raise EpistemicSecurityError(
                    f"IMPOSSIBILITY {rec.record_id!r}: finite-stencil inexpressibility not established by step"
                )

        if any(k in stmt for k in ("koszul_lb", "ub_a", "extended_lb", "tensor_a", "tensor_b")):
            imp_schemas += 1
            if not any(
                rule == "INEXPRESSIBILITY_CERT"
                and raw_step.get("mode") == "KOSZUL_RANK_INVARIANCE"
                and _json_strict_eq(stmt.get("koszul_lb"), info.get("koszul_lb"))
                and _json_strict_eq(stmt.get("ub_a"), info.get("ub_a"))
                and _json_strict_eq(stmt.get("extended_lb"), info.get("extended_lb"))
                and ("tensor_a" not in stmt or _json_strict_eq(stmt.get("tensor_a"), raw_step.get("src_name")))
                and ("tensor_b" not in stmt or _json_strict_eq(stmt.get("tensor_b"), raw_step.get("dst_name")))
                for rule, raw_step, info in verified_step_summaries
            ):
                raise EpistemicSecurityError(
                    f"IMPOSSIBILITY {rec.record_id!r}: Koszul rank invariance not established by step"
                )

        trig3 = "max_size" in stmt or "infeasible" in stmt
        if trig3:
            imp_schemas += 1
            if not any(
                rule == "FINITE_HITTING_SET_CERT"
                and raw_step.get("mode") == "UNSAT_REFUTATION_TREE"
                and _json_strict_eq(stmt.get("universe_size"), info.get("universe_size"))
                and _json_strict_eq(stmt.get("max_size"), info.get("max_size"))
                and stmt.get("infeasible") is True
                for rule, raw_step, info in verified_step_summaries
            ):
                raise EpistemicSecurityError(
                    f"IMPOSSIBILITY {rec.record_id!r}: hitting-set infeasibility not established by step"
                )

        trig4 = "selected" in stmt or "hits_all" in stmt
        if trig4:
            imp_schemas += 1
            if not any(
                rule == "FINITE_HITTING_SET_CERT"
                and raw_step.get("mode") == "COUNTEREXAMPLE"
                and _json_strict_eq(stmt.get("universe_size"), info.get("universe_size"))
                and _json_strict_eq(stmt.get("selected"), raw_step.get("selected"))
                and stmt.get("hits_all") is False
                for rule, raw_step, info in verified_step_summaries
            ):
                raise EpistemicSecurityError(
                    f"IMPOSSIBILITY {rec.record_id!r}: hitting-set counterexample not established by step"
                )

        if "universe_size" in stmt and not trig3 and not trig4:
            raise EpistemicSecurityError(
                f"IMPOSSIBILITY {rec.record_id!r}: 'universe_size' requires UNSAT_REFUTATION_TREE or COUNTEREXAMPLE schema"
            )

        if imp_schemas != 1:
            raise EpistemicSecurityError(
                f"IMPOSSIBILITY {rec.record_id!r}: statement must match exclusively 1 impossibility schema (matched {imp_schemas})"
            )
        return

    # LEMMA / THEOREM / SOLUTION: check ALL 7 claim schema triggers and require EXCLUSIVELY ONE (no shadowing!)
    matched_schemas = 0

    trig_eq = ("lhs" in stmt) or (
        "rhs" in stmt and "unified_expr" not in stmt and "op_id" not in stmt and "law_kind" not in stmt
    )
    if trig_eq:
        matched_schemas += 1
        if "lhs" not in stmt or "rhs" not in stmt:
            raise EpistemicSecurityError(f"{rec.kind} {rec.record_id!r}: equality schema requires both lhs and rhs")
        stmt_lhs = eval_expr_exact(stmt["lhs"], verified_ops)
        stmt_rhs = eval_expr_exact(stmt["rhs"], verified_ops)
        matched = False
        for rule, raw_step, _ in verified_step_summaries:
            if rule in ("POLY_EQ", "LIMIT_EVAL"):
                if (
                    eval_expr_exact(raw_step["lhs"], verified_ops).equals(stmt_lhs)
                    and eval_expr_exact(raw_step["rhs"], verified_ops).equals(stmt_rhs)
                ):
                    matched = True
            elif rule == "APPLY_LEMMA":
                if (
                    eval_expr_exact(raw_step["derived_lhs"], verified_ops).equals(stmt_lhs)
                    and eval_expr_exact(raw_step["derived_rhs"], verified_ops).equals(stmt_rhs)
                ):
                    matched = True
        if not matched:
            raise EpistemicSecurityError(f"{rec.kind} {rec.record_id!r}: lhs/rhs equality not established by steps")

    if "unified_expr" in stmt:
        matched_schemas += 1
        if "rhs" not in stmt:
            raise EpistemicSecurityError(f"{rec.kind} {rec.record_id!r}: unified_expr schema requires rhs")
        u_rf = eval_expr_exact(stmt["unified_expr"], verified_ops)
        r_rf = eval_expr_exact(stmt["rhs"], verified_ops)
        matched = any(
            rule in ("LIMIT_EVAL", "POLY_EQ")
            and eval_expr_exact(raw_step["lhs"], verified_ops).equals(u_rf)
            and eval_expr_exact(raw_step["rhs"], verified_ops).equals(r_rf)
            for rule, raw_step, _ in verified_step_summaries
        )
        if not matched:
            raise EpistemicSecurityError(f"{rec.kind} {rec.record_id!r}: unified_expr not established by steps")

    if "op_id" in stmt or "law_kind" in stmt:
        matched_schemas += 1
        if "op_id" not in stmt or "law_kind" not in stmt:
            raise EpistemicSecurityError(f"{rec.kind} {rec.record_id!r}: operator law schema requires op_id and law_kind")
        oid, lk = stmt["op_id"], stmt["law_kind"]
        if lk == "pow":
            if stmt.get("formula") != "n * A^(n-1) * op(A)":
                raise EpistemicSecurityError(
                    f"{rec.kind} {rec.record_id!r}: pow law must declare canonical formula 'n * A^(n-1) * op(A)'"
                )
            matched = any(
                rule == "INDUCTION_POWER_PROOF" and _json_strict_eq(raw_step.get("op_id"), oid)
                for rule, raw_step, _ in verified_step_summaries
            )
        else:
            if "rhs" not in stmt:
                raise EpistemicSecurityError(f"{rec.kind} {rec.record_id!r}: operator law statement missing 'rhs'")
            stmt_rhs_rf = eval_expr_exact(stmt["rhs"], verified_ops)
            matched = any(
                rule == "AFFINE_LAW_PROOF"
                and _json_strict_eq(raw_step.get("op_id"), oid)
                and _json_strict_eq(raw_step.get("law_kind"), lk)
                and eval_expr_exact(raw_step["claimed_rhs"], verified_ops).equals(stmt_rhs_rf)
                for rule, raw_step, _ in verified_step_summaries
            )
        if not matched:
            raise EpistemicSecurityError(f"{rec.kind} {rec.record_id!r}: operator law not established by steps")

    if "opt_kind" in stmt or "x_star" in stmt or "opt_value" in stmt:
        matched_schemas += 1
        if not ("opt_kind" in stmt and "x_star" in stmt and "opt_value" in stmt):
            raise EpistemicSecurityError(f"{rec.kind} {rec.record_id!r}: extremum schema requires opt_kind, x_star, opt_value")
        stmt_obj_rf = eval_expr_exact(stmt["objective"], op_defs={}) if "objective" in stmt else None
        stmt_x_star = parse_exact_rational(stmt["x_star"], "stmt.x_star")
        stmt_opt_val = parse_exact_rational(stmt["opt_value"], "stmt.opt_value")
        stmt_dc = None
        if "domain_constraints" in stmt:
            _verify_domain_constraints(stmt_x_star, stmt["domain_constraints"])
            stmt_dc = [(c["rel"], parse_exact_rational(c["bound"], "stmt.dc.bound")) for c in stmt["domain_constraints"]]
        matched = False
        for rule, raw_step, _ in verified_step_summaries:
            if rule not in ("LOCAL_EXTREMUM_CERT", "GLOBAL_SOS_CERT"):
                continue
            if not _json_strict_eq(raw_step.get("opt_kind"), stmt["opt_kind"]):
                continue
            if parse_exact_rational(raw_step["x_star"]) != stmt_x_star:
                continue
            if parse_exact_rational(raw_step["opt_value"]) != stmt_opt_val:
                continue
            if stmt_obj_rf is not None:
                step_obj_rf = eval_expr_exact(raw_step["objective"], op_defs={})
                if not step_obj_rf.equals(stmt_obj_rf):
                    continue
            if stmt_dc is not None:
                raw_dc = raw_step.get("domain_constraints")
                if type(raw_dc) not in (list, tuple):
                    continue
                step_dc = [(c["rel"], parse_exact_rational(c["bound"], "step.dc.bound")) for c in raw_dc]
                if step_dc != stmt_dc:
                    continue
            matched = True
        if not matched:
            raise EpistemicSecurityError(f"{rec.kind} {rec.record_id!r}: extremum conclusion not established by steps")

    if stmt.get("relation") == "NON_DEGENERATION":
        matched_schemas += 1
        matched = any(
            rule == "TENSOR_NON_DEGEN_BRIDGE"
            and _json_strict_eq(raw_step.get("src_border_ub"), stmt.get("ub"))
            and _json_strict_eq(raw_step.get("dst_border_lb"), stmt.get("lb"))
            and ("src" not in stmt or _json_strict_eq(raw_step.get("src_name"), stmt.get("src")))
            and ("dst" not in stmt or _json_strict_eq(raw_step.get("dst_name"), stmt.get("dst")))
            for rule, raw_step, _ in verified_step_summaries
        )
        if not matched:
            raise EpistemicSecurityError(f"{rec.kind} {rec.record_id!r}: non-degeneration not established by steps")

    if "w1" in stmt or "w2" in stmt:
        matched_schemas += 1
        if "w1" not in stmt or "w2" not in stmt or type(stmt["w1"]) is not dict or type(stmt["w2"]) is not dict:
            raise EpistemicSecurityError(f"{rec.kind} {rec.record_id!r}: two-worlds schema requires dict w1 and w2")
        stmt_w1 = {k: parse_exact_rational(v, f"stmt.w1.{k}") for k, v in stmt["w1"].items()}
        stmt_w2 = {k: parse_exact_rational(v, f"stmt.w2.{k}") for k, v in stmt["w2"].items()}

        def _expected_matches(step_v: Any, stmt_v: Any) -> bool:
            if type(step_v) is bool or type(stmt_v) is bool:
                return type(step_v) is bool and type(stmt_v) is bool and step_v == stmt_v
            return parse_exact_rational(step_v) == parse_exact_rational(stmt_v)

        matched = False
        for rule, raw_step, _ in verified_step_summaries:
            if rule != "TWO_WORLDS_SPLIT":
                continue
            step_w1 = {k: parse_exact_rational(v) for k, v in raw_step["world_1"].items()}
            step_w2 = {k: parse_exact_rational(v) for k, v in raw_step["world_2"].items()}
            if step_w1 != stmt_w1 or step_w2 != stmt_w2:
                continue
            if "expected_w1" in stmt and not _expected_matches(raw_step["expected_w1"], stmt["expected_w1"]):
                continue
            if "expected_w2" in stmt and not _expected_matches(raw_step["expected_w2"], stmt["expected_w2"]):
                continue
            matched = True
        if not matched:
            raise EpistemicSecurityError(f"{rec.kind} {rec.record_id!r}: two-worlds split not established by steps")

    if "universe_size" in stmt or "hitting_set_size" in stmt or "min_hitting_set_exact" in stmt:
        matched_schemas += 1
        if "universe_size" not in stmt or "hitting_set_size" not in stmt:
            raise EpistemicSecurityError(f"{rec.kind} {rec.record_id!r}: hitting-set schema requires universe_size and hitting_set_size")
        u_sz = stmt["universe_size"]
        h_sz = stmt["hitting_set_size"]
        if type(u_sz) is not int or type(h_sz) is not int:
            raise EpistemicSecurityError(f"{rec.kind} {rec.record_id!r}: hitting-set sizes must be ints")
        suff_steps = [
            raw_step
            for rule, raw_step, info in verified_step_summaries
            if rule == "FINITE_HITTING_SET_CERT"
            and raw_step.get("mode") == "SUFFICIENCY"
            and _json_strict_eq(info.get("universe_size"), u_sz)
            and _json_strict_eq(info.get("hitting_set_size"), h_sz)
            and ("selected" not in stmt or _json_strict_eq(raw_step.get("selected"), stmt["selected"]))
        ]
        if not suff_steps:
            raise EpistemicSecurityError(f"{rec.kind} {rec.record_id!r}: hitting-set sufficiency not established by steps")
        if "min_hitting_set_exact" in stmt:
            m_ex = stmt["min_hitting_set_exact"]
            if type(m_ex) is not int or m_ex != h_sz or h_sz < 1:
                raise EpistemicSecurityError(f"{rec.kind} {rec.record_id!r}: min_hitting_set_exact must be int equal to hitting_set_size >= 1")
            min_ok = False
            for s_step in suff_steps:
                suff_clause_set = {tuple(c) for c in s_step["clauses"]}
                for rule, raw_step, info in verified_step_summaries:
                    if (
                        rule == "FINITE_HITTING_SET_CERT"
                        and raw_step.get("mode") == "UNSAT_REFUTATION_TREE"
                        and _json_strict_eq(info.get("universe_size"), u_sz)
                        and _json_strict_eq(info.get("max_size"), h_sz - 1)
                        and {tuple(c) for c in raw_step["clauses"]}.issubset(suff_clause_set)
                    ):
                        min_ok = True
                        break
                if min_ok:
                    break
            if not min_ok:
                raise EpistemicSecurityError(
                    f"{rec.kind} {rec.record_id!r}: min_hitting_set_exact not backed by matching UNSAT_REFUTATION_TREE"
                )

    if matched_schemas != 1:
        raise EpistemicSecurityError(
            f"{rec.kind} {rec.record_id!r}: statement must match exclusively 1 conclusion schema (matched {matched_schemas}): {sorted(stmt.keys())}"
        )


def _collect_called_ops_in_obj(obj: Any) -> Set[str]:
    out: Set[str] = set()
    if _is_expr_dict(obj):
        copied = _deep_copy_json(obj)
        validate_expr(copied, allow_holes=True)
        if copied["op"] == "call":
            out.add(str(copied["name"]))
            for a in copied["args"]:
                out |= _collect_called_ops_in_obj(a)
        elif copied["op"] in ("add", "sub", "mul", "div"):
            out |= _collect_called_ops_in_obj(copied["args"][0]) | _collect_called_ops_in_obj(copied["args"][1])
        elif copied["op"] == "pow":
            out |= _collect_called_ops_in_obj(copied["base"])
        elif copied["op"] == "subst":
            out |= _collect_called_ops_in_obj(copied["body"]) | _collect_called_ops_in_obj(copied["repl"])
        elif copied["op"] == "lim":
            out |= _collect_called_ops_in_obj(copied["target"]) | _collect_called_ops_in_obj(copied["body"])
        return out
    if isinstance(obj, (dict, MappingProxyType)):
        for v in obj.values():
            out |= _collect_called_ops_in_obj(v)
    elif isinstance(obj, (list, tuple)):
        for v in obj:
            out |= _collect_called_ops_in_obj(v)
    return out


def verify_knowledge_base(raw_records: Sequence[Mapping[str, Any]]) -> VerifiedKnowledgeBase:
    """Zero-trust independent verification of an entire sequence of KnowledgeRecords.

    Verifies:
      - No duplicate record_ids or duplicate op_ids,
      - Strict topological DAG order on `uses` (no cycles, no forward/missing references),
      - Every non-AXIOM record has at least one verified proof step (except pure MACRO_SCHEMA
        OPERATOR_DEF or honest OBLIGATION),
      - Every proof step passes independent zero-float, zero-solver verification.
    """
    if len(raw_records) > MAX_KB_OBJECTS:
        raise EpistemicSecurityError(f"KB exceeds MAX_KB_OBJECTS ({MAX_KB_OBJECTS})")
    parsed: List[KnowledgeRecord] = []
    by_id: Dict[str, KnowledgeRecord] = {}
    for item in raw_records:
        rec = item if isinstance(item, KnowledgeRecord) else KnowledgeRecord.from_dict(item)
        if rec.record_id in by_id:
            raise EpistemicSecurityError(f"duplicate record_id: {rec.record_id!r}")
        by_id[rec.record_id] = rec
        parsed.append(rec)

    # Topological sort (Kahn) to enforce strict acyclic DAG over `uses`
    in_deg: Dict[str, int] = {r.record_id: 0 for r in parsed}
    children: Dict[str, List[str]] = {r.record_id: [] for r in parsed}
    for r in parsed:
        for u in r.uses:
            if u not in by_id:
                raise EpistemicSecurityError(f"record {r.record_id!r} uses undeclared object {u!r}")
            in_deg[r.record_id] += 1
            children[u].append(r.record_id)

    queue: List[str] = [r.record_id for r in parsed if in_deg[r.record_id] == 0]
    topo: List[str] = []
    while queue:
        cur = queue.pop(0)
        topo.append(cur)
        for ch in children[cur]:
            in_deg[ch] -= 1
            if in_deg[ch] == 0:
                queue.append(ch)
    if len(topo) != len(parsed):
        raise EpistemicSecurityError("cycle detected in KnowledgeRecord `uses` DAG")

    verified_records: Dict[str, KnowledgeRecord] = {}
    verified_ops: Dict[str, OperatorDef] = {}
    op_owner_record: Dict[str, str] = {}
    transitive_uses: Dict[str, Set[str]] = {}
    digests: Dict[str, str] = {}
    total_cost = 0

    for rid in topo:
        rec = by_id[rid]
        uses_map = {u: verified_records[u] for u in rec.uses}
        t_uses: Set[str] = set(rec.uses)
        for u in rec.uses:
            t_uses |= transitive_uses[u]
        transitive_uses[rid] = t_uses

        # Register operator definition if present (before checking soundness steps if ALGEBRA_EXTENSION)
        if rec.kind == "OPERATOR_DEF":
            if rec.operator_def is None:
                raise EpistemicSecurityError(f"OPERATOR_DEF record {rid!r} missing operator_def")
            oid = rec.operator_def.op_id
            if oid in verified_ops:
                raise EpistemicSecurityError(f"duplicate op_id {oid!r}")
            if rec.operator_def.kind == "MACRO_SCHEMA":
                if rec.operator_def.body is None:
                    raise EpistemicSecurityError(f"MACRO_SCHEMA {oid!r} missing body")
                validate_expr(rec.operator_def.body, allow_holes=True)
                if free_vars(rec.operator_def.body):
                    raise EpistemicSecurityError(
                        f"MACRO_SCHEMA {oid!r} body must be closed (no free variables): {sorted(free_vars(rec.operator_def.body))}"
                    )
            verified_ops[oid] = rec.operator_def
            op_owner_record[oid] = rid
            if rec.operator_def.kind == "ALGEBRA_EXTENSION":
                spec_kind = (rec.operator_def.extension_spec or {}).get("extension_kind")
                if spec_kind == "DUAL_RING_Q_EPS2":
                    if len(rec.operator_def.params) != 2:
                        raise EpistemicSecurityError(f"DUAL_RING_Q_EPS2 {oid!r} requires exactly 2 params")
                    if not any(
                        s.get("rule") == "DUAL_EXTENSION_SOUNDNESS" and s.get("extension_op_id") == oid
                        for s in rec.steps
                    ):
                        raise EpistemicSecurityError(
                            f"ALGEBRA_EXTENSION {oid!r} requires a DUAL_EXTENSION_SOUNDNESS proof step for itself"
                        )
        elif rec.operator_def is not None:
            raise EpistemicSecurityError(f"non-OPERATOR_DEF record {rid!r} must not carry operator_def")

        # Enforce explicit provenance:
        # - MACRO_SCHEMA.body references MUST belong strictly to transitive `uses` (direct self-recursion FORBIDDEN!)
        # - statement/steps references MUST belong to `rid` itself or transitive `uses`.
        if rec.operator_def is not None and rec.operator_def.body is not None:
            body_ops = _collect_called_ops_in_obj(rec.operator_def.body)
            for bop in body_ops:
                if bop not in op_owner_record:
                    raise EpistemicSecurityError(f"record {rid!r} operator_def.body references undeclared operator {bop!r}")
                b_owner = op_owner_record[bop]
                if b_owner == rid:
                    raise EpistemicSecurityError(
                        f"record {rid!r} operator_def.body forbids direct self-recursion on {bop!r}"
                    )
                if b_owner not in t_uses:
                    raise EpistemicSecurityError(
                        f"record {rid!r} operator_def.body invokes {bop!r} without declaring {b_owner!r} in `uses`"
                    )
        referenced_ops = _collect_called_ops_in_obj(rec.statement) | _collect_called_ops_in_obj(rec.steps)
        for st_ref in rec.steps:
            for key in ("op_id", "extension_op_id", "reference_macro_op_id"):
                val = st_ref.get(key)
                if type(val) is str:
                    referenced_ops.add(val)
        for rop in referenced_ops:
            if rop not in op_owner_record:
                raise EpistemicSecurityError(f"record {rid!r} references undeclared operator {rop!r}")
            owner = op_owner_record[rop]
            if owner != rid and owner not in t_uses:
                raise EpistemicSecurityError(
                    f"record {rid!r} invokes operator {rop!r} without declaring {owner!r} in `uses`"
                )

        # Require proof steps for provable kinds
        if rec.kind in ("LEMMA", "THEOREM", "SOLUTION", "MEASUREMENT_DESIGN", "IMPOSSIBILITY"):
            if not rec.steps:
                raise EpistemicSecurityError(f"{rec.kind} record {rid!r} must contain at least one proof step")

        verified_step_summaries: List[Tuple[str, Dict[str, Any], Dict[str, Any]]] = []
        for raw_step in rec.steps:
            step = _deep_copy_json(raw_step)
            rule = step.get("rule")
            if type(rule) is not str or rule not in ALLOWED_STEP_KINDS:
                raise EpistemicSecurityError(f"record {rid!r}: unknown step rule {rule!r}")
            if rule == "POLY_EQ":
                info = _verify_poly_eq_step(step, verified_ops)
            elif rule == "LIMIT_EVAL":
                info = _verify_limit_eval_step(step, verified_ops)
            elif rule == "AFFINE_LAW_PROOF":
                info = _verify_affine_law_proof_step(step, verified_ops)
            elif rule == "INDUCTION_POWER_PROOF":
                info = _verify_induction_power_step(step, verified_ops, uses_map)
            elif rule == "APPLY_LEMMA":
                info = _verify_apply_lemma_step(step, verified_ops, uses_map)
            elif rule == "LOCAL_EXTREMUM_CERT":
                info = _verify_local_extremum_cert_step(step, verified_ops)
            elif rule == "GLOBAL_SOS_CERT":
                info = _verify_global_sos_cert_step(step)
            elif rule == "TWO_WORLDS_SPLIT":
                info = _verify_two_worlds_split_step(step, verified_ops)
            elif rule == "MEASUREMENT_OPTIMALITY_CERT":
                info = _verify_measurement_optimality_step(step)
            elif rule == "INEXPRESSIBILITY_CERT":
                info = _verify_inexpressibility_step(step)
            elif rule == "DUAL_EXTENSION_SOUNDNESS":
                info = _verify_dual_extension_soundness_step(step, verified_ops)
            elif rule == "TENSOR_NON_DEGEN_BRIDGE":
                info = _verify_tensor_non_degen_bridge_step(step)
            elif rule == "FINITE_HITTING_SET_CERT":
                info = _verify_finite_hitting_set_step(step)
            else:
                raise EpistemicSecurityError(f"unhandled rule {rule!r}")
            verified_step_summaries.append((rule, step, info))

        _verify_record_conclusion_binding(rec, verified_step_summaries, verified_ops)

        verified_records[rid] = rec
        digests[rid] = rec.record_sha256()
        total_cost += rec.mdl_cost()

    kb_hash = sha256_canonical([verified_records[rid].to_dict() for rid in topo])
    return VerifiedKnowledgeBase(
        records=MappingProxyType(verified_records),
        op_defs=MappingProxyType(verified_ops),
        topo_order=tuple(topo),
        record_digests=MappingProxyType(digests),
        kb_sha256=kb_hash,
        total_mdl_cost=total_cost,
    )


def poly_to_expr(poly: Poly) -> Expr:
    """Convert an exact Poly canonically into an Expr AST."""
    if poly.is_zero():
        return e_const(0)
    ordered = sorted(poly.terms.items(), key=lambda kv: (-sum(e for _, e in kv[0]), kv[0]))
    acc: Optional[Expr] = None
    for mon, coeff in ordered:
        factors: List[Expr] = []
        if coeff != 1 or not mon:
            factors.append(e_const(coeff))
        for v, e in mon:
            factors.append(e_var(v) if e == 1 else e_pow(e_var(v), e))
        term = factors[0]
        for f in factors[1:]:
            term = e_mul(term, f)
        acc = term if acc is None else e_add(acc, term)
    assert acc is not None
    return acc


def ratfunc_to_expr(rf: RatFunc) -> Expr:
    """Convert an exact RatFunc canonically into an Expr AST."""
    n_e = poly_to_expr(rf.num)
    if rf.den.is_const():
        if rf.den.const_value() == 1:
            return n_e
        return e_div(n_e, e_const(rf.den.const_value()))
    return e_div(n_e, poly_to_expr(rf.den))

