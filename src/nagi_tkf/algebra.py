"""NAGI-TKF L2/L3 Certified Knowledge Algebra Kernel.

Separates mathematical knowledge semantics (L2) and algebraic operations (L3)
from the L0/L1 physical binary container (.ntkf / .ntkp):

- Elementary knowledge object: K = (V, D, A, C, R, E)
- Three identities:
    1. Physical identity (L0/L1 file/Merkle SHA-256 provenance)
    2. Structural identity (de Bruijn alpha-invariant SHA-256 of (V, D, A, C, R))
    3. Mathematical equivalence (explicit checkable EQUIV_CERT; never hashed, never grants PROVED)
- Three-valued epistemic status: PROVED | UNRESOLVED | REFUTED
- Six pure algebraic operators:
    COMPOSE, TRANSFER, RELAX, REMOVE, GENERALIZE (exact universality cost Delta), VERIFY
- Zero-trust deterministic verifier kernel:
    Pure Python stdlib, exact fractions.Fraction arithmetic ONLY, zero floats,
    zero solver calls inside VERIFY, every conclusion must be certified for PROVED,
    derived certificates (COMPOSE/TRANSFER) require store verification, fail-closed on
    every invariant violation or malformed payload.
"""

from __future__ import annotations

import collections
import dataclasses
import enum
import hashlib
import itertools
import json
import math
from fractions import Fraction
from typing import Any, Dict, FrozenSet, List, Mapping, Optional, Sequence, Set, Tuple

# ---- Hard Security & DoS Caps ----
MAX_VARS = 256
MAX_ASSUMPTIONS = 512
MAX_CONCLUSIONS = 128
MAX_SKOLEM_EDGES = 1024
MAX_MINIMAX_CASES = 64
MAX_MINIMAX_METHODS = 64
MAX_RATIONAL_STR_LEN = 256
MAX_RATIONAL_BITS = 4096
MAX_VERTEX_SYSTEMS = 25_000
MAX_CERTIFICATES = 32
MAX_TEXT_LEN = 4096


class AlgebraSecurityError(ValueError):
    """Raised fail-closed whenever an L2/L3 invariant or certificate check fails."""


class ScopeCycleError(AlgebraSecurityError):
    """Raised when Skolem/DQBF dependency edges R form a cycle or invalid direction."""


class EpistemicStatus(str, enum.Enum):
    PROVED = "PROVED"
    UNRESOLVED = "UNRESOLVED"
    REFUTED = "REFUTED"


class Quantifier(str, enum.Enum):
    FORALL = "FORALL"
    EXISTS = "EXISTS"
    PARAM = "PARAM"


# ---- Exact Rational Parsing (Zero Floats, Bounded Bit Length) ----

def parse_rational(value: Any, ctx: str = "rational") -> Fraction:
    """Parse an exact rational strictly from int, Fraction, or canonical 'p/q' string."""
    if isinstance(value, bool):
        raise AlgebraSecurityError(f"{ctx}: bool is not a valid rational")
    if isinstance(value, Fraction):
        q = value
    elif isinstance(value, int):
        q = Fraction(value, 1)
    elif isinstance(value, str):
        s = value.strip()
        if not s or len(s) > MAX_RATIONAL_STR_LEN:
            raise AlgebraSecurityError(f"{ctx}: invalid rational string length")
        if "." in s or "e" in s.lower():
            raise AlgebraSecurityError(f"{ctx}: floating-point decimal/exponent string refused: {s!r}")
        try:
            q = Fraction(s)
        except (ValueError, ZeroDivisionError) as exc:
            raise AlgebraSecurityError(f"{ctx}: invalid rational {s!r}: {exc}") from exc
    else:
        raise AlgebraSecurityError(f"{ctx}: unsupported type {type(value).__name__} (floats forbidden)")
    if q.numerator.bit_length() > MAX_RATIONAL_BITS or q.denominator.bit_length() > MAX_RATIONAL_BITS:
        raise AlgebraSecurityError(f"{ctx}: rational bit-length exceeds cap ({MAX_RATIONAL_BITS})")
    return q


def fmt_rational(q: Fraction) -> str:
    return str(q.numerator) if q.denominator == 1 else f"{q.numerator}/{q.denominator}"


def _check_nonempty_str(val: Any, ctx: str, max_len: int = 128) -> str:
    if not isinstance(val, str) or not val or len(val) > max_len:
        raise AlgebraSecurityError(f"{ctx}: expected non-empty str (<= {max_len} chars), got {val!r}")
    return val


def _check_strict_int(val: Any, ctx: str) -> int:
    if type(val) is not int:
        raise AlgebraSecurityError(f"{ctx}: expected exact int, got {type(val).__name__}")
    return val


def _check_sha256_hex(val: Any, ctx: str) -> str:
    if not isinstance(val, str) or len(val) != 64 or any(ch not in "0123456789abcdef" for ch in val):
        raise AlgebraSecurityError(f"{ctx}: invalid 64-hex SHA-256 digest: {val!r}")
    return val


def _check_str_mapping(val: Any, ctx: str) -> Dict[str, str]:
    if not isinstance(val, Mapping):
        raise AlgebraSecurityError(f"{ctx}: expected mapping")
    out: Dict[str, str] = {}
    for k, v in val.items():
        out[_check_nonempty_str(k, f"{ctx}.key")] = _check_nonempty_str(v, f"{ctx}.val")
    return out


# ---- L2 Mathematical Data Structures ----

@dataclasses.dataclass(frozen=True)
class VarBinding:
    name: str
    sort: str
    quantifier: Quantifier

    def __post_init__(self) -> None:
        _check_nonempty_str(self.name, "VarBinding.name")
        _check_nonempty_str(self.sort, "VarBinding.sort")
        if not isinstance(self.quantifier, Quantifier):
            raise AlgebraSecurityError(f"Invalid quantifier: {self.quantifier!r}")


@dataclasses.dataclass(frozen=True)
class LinearIneq:
    """Exact rational linear inequality: sum(c_i * x_i) <= rhs."""
    coeffs: Tuple[Tuple[str, Fraction], ...]
    rhs: Fraction
    label: str = ""

    @staticmethod
    def from_mapping(coeffs: Any, rhs: Any, label: str = "") -> "LinearIneq":
        if not isinstance(coeffs, Mapping):
            raise AlgebraSecurityError("LinearIneq.coeffs must be a mapping")
        canon: List[Tuple[str, Fraction]] = []
        for k in sorted(coeffs.keys()):
            _check_nonempty_str(k, "LinearIneq.var")
            v = parse_rational(coeffs[k], f"LinearIneq[{k}]")
            if v != 0:
                canon.append((k, v))
        return LinearIneq(tuple(canon), parse_rational(rhs, "LinearIneq.rhs"), label)

    def as_dict(self) -> Dict[str, Fraction]:
        return dict(self.coeffs)

    def evaluate_lhs(self, assignment: Mapping[str, Fraction]) -> Fraction:
        total = Fraction(0)
        for v, c in self.coeffs:
            if v not in assignment:
                raise AlgebraSecurityError(f"Assignment missing variable {v!r}")
            total += c * assignment[v]
        return total

    def is_satisfied(self, assignment: Mapping[str, Fraction]) -> bool:
        return self.evaluate_lhs(assignment) <= self.rhs

    def substitute(self, subst: Mapping[str, str]) -> "LinearIneq":
        acc: Dict[str, Fraction] = {}
        for v, c in self.coeffs:
            nv = subst.get(v, v)
            acc[nv] = acc.get(nv, Fraction(0)) + c
        return LinearIneq.from_mapping(acc, self.rhs, self.label)

    def to_canonical_obj(self, var_map: Mapping[str, str]) -> Dict[str, Any]:
        mapped: Dict[str, Fraction] = {}
        for v, c in self.coeffs:
            mv = var_map.get(v, f"sym:{v}")
            mapped[mv] = mapped.get(mv, Fraction(0)) + c
        items = [[k, fmt_rational(mapped[k])] for k in sorted(mapped.keys()) if mapped[k] != 0]
        return {"coeffs": items, "rhs": fmt_rational(self.rhs)}


@dataclasses.dataclass(frozen=True)
class Predicate:
    """Structured first-order predicate pred(arg_1, ..., arg_k)."""
    name: str
    args: Tuple[str, ...]

    def __post_init__(self) -> None:
        _check_nonempty_str(self.name, "Predicate.name")
        for a in self.args:
            _check_nonempty_str(a, "Predicate.arg")

    def substitute(self, subst: Mapping[str, str], sym_map: Optional[Mapping[str, str]] = None) -> "Predicate":
        nname = sym_map.get(self.name, self.name) if sym_map else self.name
        nargs = tuple(subst.get(a, sym_map.get(a, a) if sym_map else a) for a in self.args)
        return Predicate(nname, nargs)

    def to_canonical_obj(self, var_map: Mapping[str, str]) -> Dict[str, Any]:
        return {"name": self.name, "args": [var_map.get(a, f"sym:{a}") for a in self.args]}


@dataclasses.dataclass(frozen=True)
class OpenObligation:
    """Explicit unformalized premise; NEVER silently dropped or discharged by theory axioms."""
    text: str
    origin_label: str = ""

    def __post_init__(self) -> None:
        _check_nonempty_str(self.text, "OpenObligation.text", MAX_TEXT_LEN)

    def to_canonical_obj(self, _var_map: Mapping[str, str]) -> Dict[str, Any]:
        return {"text": self.text, "origin_label": self.origin_label}


@dataclasses.dataclass(frozen=True)
class MinimaxSpec:
    """Finite rational loss table (X, Q, L) with explicit dependency partition `groups`."""
    cases: Tuple[str, ...]
    methods: Tuple[str, ...]
    groups: Tuple[str, ...]
    loss: Tuple[Tuple[Fraction, ...], ...]

    def __post_init__(self) -> None:
        n, m = len(self.cases), len(self.methods)
        if not (1 <= n <= MAX_MINIMAX_CASES and 1 <= m <= MAX_MINIMAX_METHODS):
            raise AlgebraSecurityError(f"MinimaxSpec dimensions out of bounds: {n}x{m}")
        for c in self.cases:
            _check_nonempty_str(c, "MinimaxSpec.case")
        for meth in self.methods:
            _check_nonempty_str(meth, "MinimaxSpec.method")
        if len(set(self.cases)) != n or len(set(self.methods)) != m:
            raise AlgebraSecurityError("MinimaxSpec duplicate case or method names")
        if len(self.groups) != n:
            raise AlgebraSecurityError("MinimaxSpec groups length mismatch")
        for g in self.groups:
            _check_nonempty_str(g, "MinimaxSpec.group")
        if len(self.loss) != n or any(len(row) != m for row in self.loss):
            raise AlgebraSecurityError("MinimaxSpec loss matrix shape mismatch")
        for row in self.loss:
            for cell in row:
                parse_rational(cell, "MinimaxSpec.loss")

    def group_blocks(self) -> Dict[str, Dict[str, Tuple[Fraction, ...]]]:
        blocks: Dict[str, Dict[str, Tuple[Fraction, ...]]] = {}
        for g, c, row in zip(self.groups, self.cases, self.loss):
            blocks.setdefault(g, {})[c] = row
        return blocks

    def to_canonical_obj(self, _var_map: Mapping[str, str]) -> Dict[str, Any]:
        return {
            "cases": list(self.cases),
            "methods": list(self.methods),
            "groups": list(self.groups),
            "loss": [[fmt_rational(x) for x in row] for row in self.loss],
        }


@dataclasses.dataclass(frozen=True)
class MinimaxBound:
    """Exact minimax bound conclusion, optionally with universality penalty Delta."""
    value: Fraction
    delta: Optional[Fraction] = None
    relaxed_value: Optional[Fraction] = None

    def __post_init__(self) -> None:
        parse_rational(self.value, "MinimaxBound.value")
        if self.delta is not None:
            parse_rational(self.delta, "MinimaxBound.delta")
        if self.relaxed_value is not None:
            parse_rational(self.relaxed_value, "MinimaxBound.relaxed_value")

    def to_canonical_obj(self, _var_map: Mapping[str, str]) -> Dict[str, Any]:
        out: Dict[str, Any] = {"value": fmt_rational(self.value)}
        if self.delta is not None:
            out["delta"] = fmt_rational(self.delta)
        if self.relaxed_value is not None:
            out["relaxed_value"] = fmt_rational(self.relaxed_value)
        return out


VALID_STATEMENT_KINDS = frozenset({
    "LINEAR_INEQ",
    "PREDICATE",
    "OPEN_OBLIGATION",
    "MINIMAX_SPEC",
    "MINIMAX_BOUND",
})


@dataclasses.dataclass(frozen=True)
class Statement:
    kind: str
    payload: Any

    def __post_init__(self) -> None:
        if self.kind not in VALID_STATEMENT_KINDS:
            raise AlgebraSecurityError(f"Unknown Statement kind: {self.kind!r}")
        expected = {
            "LINEAR_INEQ": LinearIneq,
            "PREDICATE": Predicate,
            "OPEN_OBLIGATION": OpenObligation,
            "MINIMAX_SPEC": MinimaxSpec,
            "MINIMAX_BOUND": MinimaxBound,
        }[self.kind]
        if not isinstance(self.payload, expected):
            raise AlgebraSecurityError(f"Statement({self.kind}) payload type mismatch: {type(self.payload).__name__}")

    def substitute(self, subst: Mapping[str, str], sym_map: Optional[Mapping[str, str]] = None) -> "Statement":
        if self.kind == "LINEAR_INEQ":
            return Statement("LINEAR_INEQ", self.payload.substitute(subst))
        if self.kind == "PREDICATE":
            return Statement("PREDICATE", self.payload.substitute(subst, sym_map))
        return self

    def to_canonical_obj(self, var_map: Mapping[str, str]) -> Dict[str, Any]:
        return {"kind": self.kind, "payload": self.payload.to_canonical_obj(var_map)}


def _stmt_key(st: Statement) -> str:
    return json.dumps(st.to_canonical_obj({}), sort_keys=True, separators=(",", ":"), ensure_ascii=True)


@dataclasses.dataclass(frozen=True)
class DomainContext:
    theory_id: str
    sorts: Tuple[str, ...]
    symbols: Tuple[str, ...]
    constraints: Tuple[Statement, ...] = ()

    def __post_init__(self) -> None:
        _check_nonempty_str(self.theory_id, "DomainContext.theory_id")

    def to_canonical_obj(self, var_map: Mapping[str, str]) -> Dict[str, Any]:
        return {
            "theory_id": self.theory_id,
            "sorts": sorted(set(self.sorts)),
            "symbols": sorted(set(self.symbols)),
            "constraints": [c.to_canonical_obj(var_map) for c in self.constraints],
        }


@dataclasses.dataclass(frozen=True)
class PhysicalProvenance:
    """Identity #1: cryptographic link back to the L0/L1 .ntkf container."""
    file_sha256: str = ""
    root_merkle_sha256: str = ""
    node_id: int = -1
    label: str = ""


VALID_CERT_KINDS = frozenset({
    "FARKAS_INEQ_CERT",
    "MINIMAX_SCOPE_CERT",
    "THEORY_AXIOM_CERT",
    "COMPOSE_CUT_CERT",
    "TRANSFER_MORPHISM_CERT",
    "COUNTEREXAMPLE_CERT",
    "EQUIV_CERT",
})


@dataclasses.dataclass(frozen=True)
class Certificate:
    kind: str
    data: Dict[str, Any]

    def __post_init__(self) -> None:
        if self.kind not in VALID_CERT_KINDS:
            raise AlgebraSecurityError(f"Unknown Certificate kind: {self.kind!r}")
        if not isinstance(self.data, dict):
            raise AlgebraSecurityError("Certificate.data must be a dict")


@dataclasses.dataclass(frozen=True)
class Evidence:
    status: EpistemicStatus
    certificates: Tuple[Certificate, ...] = ()
    unresolved_reasons: Tuple[str, ...] = ()
    provenance: Optional[PhysicalProvenance] = None


@dataclasses.dataclass(frozen=True)
class TheoryMorphism:
    """MMT-style truth-preserving theory morphism mu: source_theory -> target_theory."""
    name: str
    source_theory: str
    target_theory: str
    sort_map: Mapping[str, str]
    symbol_map: Mapping[str, str]
    var_rename: Mapping[str, str] = dataclasses.field(default_factory=dict)


@dataclasses.dataclass(frozen=True)
class KnowledgeObject:
    """Elementary knowledge object K = (V, D, A, C, R, E) with Identity #2 (structural_sha256)."""
    obj_id: str
    variables: Tuple[VarBinding, ...]
    domain: DomainContext
    assumptions: Tuple[Statement, ...]
    conclusions: Tuple[Statement, ...]
    skolem_deps: Tuple[Tuple[str, str], ...]
    evidence: Evidence
    structural_sha256: str


# ---- Identity #2: De Bruijn Alpha-Canonical Structural Hash ----

def compute_structural_sha256(
    variables: Sequence[VarBinding],
    domain: DomainContext,
    assumptions: Sequence[Statement],
    conclusions: Sequence[Statement],
    skolem_deps: Sequence[Tuple[str, str]],
) -> str:
    """Compute alpha-invariant de Bruijn canonical SHA-256 of (V, D, A, C, R)."""
    var_map: Dict[str, str] = {}
    canon_vars: List[List[str]] = []
    for idx, vb in enumerate(variables):
        if vb.name in var_map:
            raise AlgebraSecurityError(f"Duplicate variable binding: {vb.name!r}")
        slot = f"@{idx}"
        var_map[vb.name] = slot
        canon_vars.append([slot, vb.sort, vb.quantifier.value])

    canon_deps = sorted([var_map.get(u, f"sym:{u}"), var_map.get(v, f"sym:{v}")] for u, v in skolem_deps)
    payload = {
        "V": canon_vars,
        "D": domain.to_canonical_obj(var_map),
        "A": [a.to_canonical_obj(var_map) for a in assumptions],
        "C": [c.to_canonical_obj(var_map) for c in conclusions],
        "R": canon_deps,
    }
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def make_knowledge_object(
    obj_id: str,
    variables: Sequence[VarBinding],
    domain: DomainContext,
    assumptions: Sequence[Statement],
    conclusions: Sequence[Statement],
    skolem_deps: Sequence[Tuple[str, str]],
    evidence: Evidence,
) -> KnowledgeObject:
    vs = tuple(variables)
    as_ = tuple(assumptions)
    cs = tuple(conclusions)
    rs = tuple(sorted(set(skolem_deps)))
    sh = compute_structural_sha256(vs, domain, as_, cs, rs)
    return KnowledgeObject(obj_id, vs, domain, as_, cs, rs, evidence, sh)


# ---- Skolem / DQBF Acyclicity Verification ----

def verify_skolem_dag(variables: Sequence[VarBinding], skolem_deps: Sequence[Tuple[str, str]]) -> None:
    """Verify R is an acyclic DAG and no FORALL variable depends on an EXISTS variable."""
    if len(variables) > MAX_VARS:
        raise AlgebraSecurityError(f"Too many variables: {len(variables)} > {MAX_VARS}")
    if len(skolem_deps) > MAX_SKOLEM_EDGES:
        raise AlgebraSecurityError(f"Too many Skolem edges: {len(skolem_deps)} > {MAX_SKOLEM_EDGES}")

    vmap: Dict[str, VarBinding] = {}
    for vb in variables:
        if vb.name in vmap:
            raise AlgebraSecurityError(f"Duplicate variable: {vb.name!r}")
        vmap[vb.name] = vb

    adj: Dict[str, List[str]] = {vb.name: [] for vb in variables}
    indeg: Dict[str, int] = {vb.name: 0 for vb in variables}

    for dep, on in skolem_deps:
        if dep not in vmap or on not in vmap:
            raise ScopeCycleError(f"Skolem dependency references unknown variable: ({dep!r}, {on!r})")
        if dep == on:
            raise ScopeCycleError(f"Self-referential Skolem dependency forbidden: ({dep!r}, {dep!r})")
        if vmap[dep].quantifier == Quantifier.FORALL and vmap[on].quantifier == Quantifier.EXISTS:
            raise ScopeCycleError(
                f"Illegal Skolem direction: FORALL variable {dep!r} cannot depend on EXISTS variable {on!r}"
            )
        adj[dep].append(on)
        indeg[on] += 1

    q = collections.deque(name for name, d in indeg.items() if d == 0)
    visited = 0
    while q:
        u = q.popleft()
        visited += 1
        for nxt in adj[u]:
            indeg[nxt] -= 1
            if indeg[nxt] == 0:
                q.append(nxt)
    if visited != len(vmap):
        raise ScopeCycleError("Skolem dependency graph R contains a cycle")


def _verify_partition_coarsening(relaxed_groups: Sequence[str], strict_groups: Sequence[str], ctx: str) -> None:
    if len(relaxed_groups) != len(strict_groups):
        raise AlgebraSecurityError(f"{ctx}: relaxed_groups length mismatch")
    gmap: Dict[str, str] = {}
    for rg, stg in zip(relaxed_groups, strict_groups):
        _check_nonempty_str(rg, f"{ctx}.relaxed_group")
        _check_nonempty_str(stg, f"{ctx}.strict_group")
        if rg in gmap and gmap[rg] != stg:
            raise AlgebraSecurityError(
                f"{ctx}: strict_groups splits relaxed group {rg!r} (not a valid scope coarsening)"
            )
        gmap[rg] = stg


# ---- Exact Rational Certificate Verifiers (Zero Solver, Zero Floats, O(poly)) ----

def verify_farkas_cert(
    assumptions: Sequence[Statement],
    conclusions: Sequence[Statement],
    cert_data: Mapping[str, Any],
) -> int:
    """Verify exact rational Farkas multipliers lambda >= 0; returns certified conclusion_idx."""
    if not isinstance(cert_data, Mapping):
        raise AlgebraSecurityError("FARKAS_INEQ_CERT data must be a mapping")
    c_idx = _check_strict_int(cert_data.get("conclusion_idx"), "FARKAS.conclusion_idx")
    if not (0 <= c_idx < len(conclusions)):
        raise AlgebraSecurityError(f"FARKAS_INEQ_CERT conclusion_idx out of range: {c_idx}")
    target_stmt = conclusions[c_idx]
    if target_stmt.kind != "LINEAR_INEQ":
        raise AlgebraSecurityError("FARKAS_INEQ_CERT target conclusion is not LINEAR_INEQ")
    target: LinearIneq = target_stmt.payload

    mults_raw = cert_data.get("multipliers")
    if not isinstance(mults_raw, list) or len(mults_raw) != len(assumptions):
        raise AlgebraSecurityError("FARKAS_INEQ_CERT multipliers must be a list matching len(assumptions)")

    lhs_acc: Dict[str, Fraction] = {}
    rhs_acc = Fraction(0)
    for idx, (stmt, m_raw) in enumerate(zip(assumptions, mults_raw)):
        lam = parse_rational(m_raw, f"FARKAS.lambda[{idx}]")
        if lam < 0:
            raise AlgebraSecurityError(f"FARKAS_INEQ_CERT negative multiplier at index {idx}: {lam}")
        if lam == 0:
            continue
        if stmt.kind != "LINEAR_INEQ":
            raise AlgebraSecurityError(f"FARKAS_INEQ_CERT non-zero multiplier on non-linear assumption {idx}")
        ineq: LinearIneq = stmt.payload
        for var, coeff in ineq.coeffs:
            lhs_acc[var] = lhs_acc.get(var, Fraction(0)) + lam * coeff
        rhs_acc += lam * ineq.rhs

    lhs_clean = {k: v for k, v in lhs_acc.items() if v != 0}
    target_dict = target.as_dict()
    if lhs_clean != target_dict:
        raise AlgebraSecurityError(
            f"FARKAS_INEQ_CERT LHS mismatch: combined {lhs_clean} != target {target_dict}"
        )
    if rhs_acc > target.rhs:
        raise AlgebraSecurityError(
            f"FARKAS_INEQ_CERT RHS bound fails: combined {rhs_acc} > target {target.rhs}"
        )
    return c_idx


def _check_prob_dist(weights: Any, names: Sequence[str], ctx: str) -> List[Fraction]:
    if not isinstance(weights, Mapping) or set(weights.keys()) != set(names):
        raise AlgebraSecurityError(f"{ctx}: distribution keys mismatch")
    vec = [parse_rational(weights[n], f"{ctx}[{n}]") for n in names]
    if any(p < 0 for p in vec) or sum(vec, Fraction(0)) != 1:
        raise AlgebraSecurityError(f"{ctx}: not a valid exact probability distribution")
    return vec


def _dot_q(a: Sequence[Fraction], b: Sequence[Fraction]) -> Fraction:
    return sum((x * y for x, y in zip(a, b)), Fraction(0))


def verify_minimax_block_proof(spec: MinimaxSpec, cert_block: Mapping[str, Any], ctx: str = "MINIMAX") -> Fraction:
    """Verify exact primal/dual von Neumann-Farkas minimax optimality certificate in O(nm)."""
    if not isinstance(cert_block, Mapping) or set(cert_block.keys()) != {"value", "blocks"}:
        raise AlgebraSecurityError(f"{ctx}: malformed minimax certificate envelope")
    blocks = spec.group_blocks()
    proofs = cert_block["blocks"]
    if not isinstance(proofs, Mapping) or set(proofs.keys()) != set(blocks.keys()):
        raise AlgebraSecurityError(f"{ctx}: group keys mismatch")

    group_vals: List[Fraction] = []
    for gname, rows in blocks.items():
        w = proofs[gname]
        if not isinstance(w, Mapping) or set(w.keys()) != {"value", "methods", "cases"}:
            raise AlgebraSecurityError(f"{ctx}[{gname}]: malformed block witness")
        v = parse_rational(w["value"], f"{ctx}[{gname}].value")
        q = _check_prob_dist(w["methods"], spec.methods, f"{ctx}[{gname}].methods")
        case_names = list(rows.keys())
        r = _check_prob_dist(w["cases"], case_names, f"{ctx}[{gname}].cases")
        for cname in case_names:
            if _dot_q(rows[cname], q) > v:
                raise AlgebraSecurityError(f"{ctx}[{gname}]: primal upper bound failed on case {cname!r}")
        row_list = [rows[cname] for cname in case_names]
        for col_idx in range(len(spec.methods)):
            col = [row[col_idx] for row in row_list]
            if _dot_q(r, col) < v:
                raise AlgebraSecurityError(
                    f"{ctx}[{gname}]: dual lower bound failed on method {spec.methods[col_idx]!r}"
                )
        group_vals.append(v)

    claimed = parse_rational(cert_block["value"], f"{ctx}.value")
    actual = max(group_vals)
    if claimed != actual:
        raise AlgebraSecurityError(f"{ctx}: claimed value {claimed} != max group value {actual}")
    return actual


def verify_minimax_cert(
    assumptions: Sequence[Statement],
    conclusions: Sequence[Statement],
    cert_data: Mapping[str, Any],
) -> int:
    """Verify MINIMAX_SCOPE_CERT bound to explicit conclusion_idx; enforces partition coarsening."""
    if not isinstance(cert_data, Mapping):
        raise AlgebraSecurityError("MINIMAX_SCOPE_CERT data must be a mapping")
    c_idx = _check_strict_int(cert_data.get("conclusion_idx", 0), "MINIMAX.conclusion_idx")
    a_idx = _check_strict_int(cert_data.get("assumption_idx", 0), "MINIMAX.assumption_idx")
    if not (0 <= a_idx < len(assumptions)) or assumptions[a_idx].kind != "MINIMAX_SPEC":
        raise AlgebraSecurityError("MINIMAX_SCOPE_CERT assumption_idx does not reference a MINIMAX_SPEC")
    if not (0 <= c_idx < len(conclusions)) or conclusions[c_idx].kind != "MINIMAX_BOUND":
        raise AlgebraSecurityError("MINIMAX_SCOPE_CERT conclusion_idx does not reference a MINIMAX_BOUND")

    spec: MinimaxSpec = assumptions[a_idx].payload
    bound: MinimaxBound = conclusions[c_idx].payload
    if "strict" not in cert_data:
        raise AlgebraSecurityError("MINIMAX_SCOPE_CERT missing 'strict' proof block")
    v_strict = verify_minimax_block_proof(spec, cert_data["strict"], "MINIMAX.strict")
    if bound.value != v_strict:
        raise AlgebraSecurityError(f"MINIMAX_SCOPE_CERT bound {bound.value} != verified {v_strict}")

    if bound.delta is not None or "relaxed" in cert_data or "relaxed_groups" in cert_data:
        if "relaxed" not in cert_data or "relaxed_groups" not in cert_data:
            raise AlgebraSecurityError("MINIMAX_SCOPE_CERT delta requires both 'relaxed' and 'relaxed_groups'")
        rg_raw = cert_data["relaxed_groups"]
        if not isinstance(rg_raw, list):
            raise AlgebraSecurityError("MINIMAX_SCOPE_CERT relaxed_groups must be a list of non-empty strings")
        _verify_partition_coarsening(rg_raw, spec.groups, "MINIMAX.coarsening")
        relaxed_spec = MinimaxSpec(spec.cases, spec.methods, tuple(rg_raw), spec.loss)
        v_relaxed = verify_minimax_block_proof(relaxed_spec, cert_data["relaxed"], "MINIMAX.relaxed")
        expected_delta = v_strict - v_relaxed
        if bound.relaxed_value is not None and bound.relaxed_value != v_relaxed:
            raise AlgebraSecurityError("MINIMAX_SCOPE_CERT relaxed_value mismatch")
        if bound.delta != expected_delta:
            raise AlgebraSecurityError(f"MINIMAX_SCOPE_CERT delta {bound.delta} != {expected_delta}")
        if expected_delta < 0:
            raise AlgebraSecurityError("MINIMAX_SCOPE_CERT negative delta violates monotonicity")
    return c_idx


def verify_counterexample_cert(
    assumptions: Sequence[Statement],
    conclusions: Sequence[Statement],
    cert_data: Mapping[str, Any],
) -> int:
    """Verify an explicit rational counterexample; fails closed if non-linear assumptions exist."""
    if not isinstance(cert_data, Mapping):
        raise AlgebraSecurityError("COUNTEREXAMPLE_CERT data must be a mapping")
    c_idx = _check_strict_int(cert_data.get("conclusion_idx"), "COUNTEREXAMPLE.conclusion_idx")
    if not (0 <= c_idx < len(conclusions)):
        raise AlgebraSecurityError("COUNTEREXAMPLE_CERT conclusion_idx out of range")
    target_stmt = conclusions[c_idx]
    if target_stmt.kind != "LINEAR_INEQ":
        raise AlgebraSecurityError("COUNTEREXAMPLE_CERT only verifies LINEAR_INEQ conclusions")
    # CRITICAL SOUNDNESS GUARD: rational assignment cannot witness non-linear/open assumptions!
    for i, a in enumerate(assumptions):
        if a.kind != "LINEAR_INEQ":
            raise AlgebraSecurityError(
                f"COUNTEREXAMPLE_CERT refused: assumption {i} has non-linear kind {a.kind!r} "
                "(cannot be witnessed by a rational assignment alone)"
            )
    raw_assign = cert_data.get("assignment")
    if not isinstance(raw_assign, Mapping) or not raw_assign:
        raise AlgebraSecurityError("COUNTEREXAMPLE_CERT missing non-empty assignment")
    assign: Dict[str, Fraction] = {}
    for k, v in raw_assign.items():
        assign[_check_nonempty_str(k, "COUNTEREXAMPLE.var")] = parse_rational(v, f"COUNTEREXAMPLE[{k}]")

    for i, a in enumerate(assumptions):
        if not a.payload.is_satisfied(assign):
            raise AlgebraSecurityError(f"COUNTEREXAMPLE_CERT violates assumption {i}")
    if target_stmt.payload.is_satisfied(assign):
        raise AlgebraSecurityError("COUNTEREXAMPLE_CERT does not refute target conclusion")
    return c_idx


def _compute_compose_expected(
    k1: KnowledgeObject,
    k2: KnowledgeObject,
    subst_map: Mapping[str, str],
    c_idx: int,
    a_idx: int,
) -> Tuple[Tuple[VarBinding, ...], Tuple[Statement, ...], Tuple[Tuple[str, str], ...], List[int], Dict[int, int]]:
    """Shared deterministic specification of COMPOSE used by both compose() and verify_compose_cert()."""
    if not (0 <= c_idx < len(k1.conclusions)):
        raise AlgebraSecurityError(f"compose: conclusion_idx out of range: {c_idx}")
    if not (0 <= a_idx < len(k2.assumptions)):
        raise AlgebraSecurityError(f"compose: assumption_idx out of range: {a_idx}")

    c1_sub = k1.conclusions[c_idx].substitute(subst_map)
    a2_target = k2.assumptions[a_idx]
    if c1_sub != a2_target:
        raise AlgebraSecurityError(
            f"compose: substituted conclusion {c1_sub!r} does not match target assumption {a2_target!r}"
        )

    # Check injectivity of subst_map over K1.variables and quantifier+sort agreement on shared vars!
    merged_vars: List[VarBinding] = []
    seen_k1: Dict[str, VarBinding] = {}
    for vb in k1.variables:
        nname = subst_map.get(vb.name, vb.name)
        nvb = VarBinding(nname, vb.sort, vb.quantifier)
        if nname in seen_k1:
            raise AlgebraSecurityError(f"compose: non-injective substitution collapses K1 variables onto {nname!r}")
        seen_k1[nname] = nvb
        merged_vars.append(nvb)

    seen_vars: Dict[str, VarBinding] = dict(seen_k1)
    for vb in k2.variables:
        if vb.name in seen_vars:
            if seen_vars[vb.name].sort != vb.sort:
                raise AlgebraSecurityError(f"compose: sort conflict on {vb.name!r}")
            if seen_vars[vb.name].quantifier != vb.quantifier:
                raise AlgebraSecurityError(
                    f"compose: quantifier capture forbidden on {vb.name!r} "
                    f"({seen_vars[vb.name].quantifier.value} vs {vb.quantifier.value})"
                )
        else:
            seen_vars[vb.name] = vb
            merged_vars.append(vb)

    merged_deps_raw: List[Tuple[str, str]] = []
    for u, v in k1.skolem_deps:
        merged_deps_raw.append((subst_map.get(u, u), subst_map.get(v, v)))
    for u, v in k2.skolem_deps:
        merged_deps_raw.append((u, v))
    merged_deps = tuple(sorted(set(merged_deps_raw)))
    verify_skolem_dag(merged_vars, merged_deps)

    a1_sub = [a.substitute(subst_map) for a in k1.assumptions]
    new_assumptions: List[Statement] = []
    seen_keys: Dict[str, int] = {}
    a1_idx_map: List[int] = []
    for st in a1_sub:
        key = _stmt_key(st)
        if key not in seen_keys:
            seen_keys[key] = len(new_assumptions)
            new_assumptions.append(st)
        a1_idx_map.append(seen_keys[key])
    a2_idx_map: Dict[int, int] = {}
    for orig_i, st in enumerate(k2.assumptions):
        if orig_i == a_idx:
            continue
        key = _stmt_key(st)
        if key not in seen_keys:
            seen_keys[key] = len(new_assumptions)
            new_assumptions.append(st)
        a2_idx_map[orig_i] = seen_keys[key]

    return tuple(merged_vars), tuple(new_assumptions), merged_deps, a1_idx_map, a2_idx_map


def _compute_transfer_expected(
    k: KnowledgeObject,
    morphism: TheoryMorphism,
    discharged_keys: Set[str],
) -> Tuple[Tuple[VarBinding, ...], Tuple[Statement, ...], Tuple[Statement, ...], Tuple[Tuple[str, str], ...], List[Statement]]:
    """Shared deterministic specification of TRANSFER used by both transfer() and verify_transfer_cert()."""
    if k.domain.theory_id != morphism.source_theory:
        raise AlgebraSecurityError(
            f"transfer: source theory mismatch ({k.domain.theory_id!r} != {morphism.source_theory!r})"
        )
    new_vars: List[VarBinding] = []
    seen_names: Set[str] = set()
    for vb in k.variables:
        if vb.sort not in morphism.sort_map:
            raise AlgebraSecurityError(f"transfer: morphism {morphism.name!r} unmapped sort {vb.sort!r}")
        nname = morphism.var_rename.get(vb.name, vb.name)
        if nname in seen_names:
            raise AlgebraSecurityError(f"transfer: non-injective var_rename collapses onto {nname!r}")
        seen_names.add(nname)
        new_vars.append(VarBinding(nname, morphism.sort_map[vb.sort], vb.quantifier))

    new_deps = tuple(sorted(set((morphism.var_rename.get(u, u), morphism.var_rename.get(v, v)) for u, v in k.skolem_deps)))
    verify_skolem_dag(new_vars, new_deps)

    translated_assumps = [a.substitute(morphism.var_rename, morphism.symbol_map) for a in k.assumptions]
    translated_concls = tuple(c.substitute(morphism.var_rename, morphism.symbol_map) for c in k.conclusions)

    remaining: List[Statement] = []
    discharged: List[Statement] = []
    for st in translated_assumps:
        # OPEN_OBLIGATION can NEVER be discharged by theory axioms!
        if st.kind != "OPEN_OBLIGATION" and _stmt_key(st) in discharged_keys:
            discharged.append(st)
        else:
            remaining.append(st)
    return tuple(new_vars), tuple(remaining), translated_concls, new_deps, discharged


def verify_theory_axiom_cert(
    obj: KnowledgeObject,
    cert_data: Mapping[str, Any],
    trusted_axioms: Optional[Mapping[str, Set[str] | FrozenSet[str]]] = None,
) -> Optional[int]:
    """Verify THEORY_AXIOM_CERT. Only grants PROVED if obj.structural_sha256 is in trusted_axioms[theory_id]."""
    if not isinstance(cert_data, Mapping):
        raise AlgebraSecurityError("THEORY_AXIOM_CERT data must be a mapping")
    tid = _check_nonempty_str(cert_data.get("theory_id"), "THEORY_AXIOM.theory_id")
    _check_nonempty_str(cert_data.get("axiom_name"), "THEORY_AXIOM.axiom_name")
    c_idx = _check_strict_int(cert_data.get("conclusion_idx", 0), "THEORY_AXIOM.conclusion_idx")
    if tid != obj.domain.theory_id:
        raise AlgebraSecurityError("THEORY_AXIOM_CERT theory_id mismatch")
    if not (0 <= c_idx < len(obj.conclusions)):
        raise AlgebraSecurityError("THEORY_AXIOM_CERT conclusion_idx out of range")
    if trusted_axioms is None or obj.structural_sha256 not in trusted_axioms.get(tid, ()):
        return None
    return c_idx


def verify_compose_cert(
    obj: KnowledgeObject,
    cert_data: Mapping[str, Any],
    store: Optional[Mapping[str, KnowledgeObject]],
    trusted_axioms: Optional[Mapping[str, Set[str] | FrozenSet[str]]],
    trusted_target_axioms: Optional[Mapping[str, Sequence[Statement]]],
    visiting: Set[str],
) -> bool:
    """Verify COMPOSE_CUT_CERT. Returns True (grants PROVED) ONLY when fully verified against `store`."""
    if not isinstance(cert_data, Mapping):
        raise AlgebraSecurityError("COMPOSE_CUT_CERT data must be a mapping")
    for key in ("k1_structural_sha256", "k2_structural_sha256", "conclusion_idx", "assumption_idx", "subst"):
        if key not in cert_data:
            raise AlgebraSecurityError(f"COMPOSE_CUT_CERT missing {key!r}")
    h1 = _check_sha256_hex(cert_data["k1_structural_sha256"], "COMPOSE.k1_sha256")
    h2 = _check_sha256_hex(cert_data["k2_structural_sha256"], "COMPOSE.k2_sha256")
    c_idx = _check_strict_int(cert_data["conclusion_idx"], "COMPOSE.conclusion_idx")
    a_idx = _check_strict_int(cert_data["assumption_idx"], "COMPOSE.assumption_idx")
    subst_map = _check_str_mapping(cert_data["subst"], "COMPOSE.subst")
    if cert_data.get("skolem_acyclic_verified") is not True:
        raise AlgebraSecurityError("COMPOSE_CUT_CERT missing skolem_acyclic_verified=True")

    if store is None:
        return False
    if h1 not in store or h2 not in store:
        raise AlgebraSecurityError("COMPOSE_CUT_CERT parent object missing from store")
    k1, k2 = store[h1], store[h2]
    if k1.structural_sha256 != h1 or k2.structural_sha256 != h2:
        raise AlgebraSecurityError("COMPOSE_CUT_CERT store key does not match parent structural_sha256")
    verify_knowledge_object(
        k1, store=store, trusted_axioms=trusted_axioms, trusted_target_axioms=trusted_target_axioms, _visiting=visiting
    )
    verify_knowledge_object(
        k2, store=store, trusted_axioms=trusted_axioms, trusted_target_axioms=trusted_target_axioms, _visiting=visiting
    )

    exp_vars, exp_assumps, exp_deps, _, _ = _compute_compose_expected(k1, k2, subst_map, c_idx, a_idx)
    if obj.variables != exp_vars:
        raise AlgebraSecurityError("COMPOSE_CUT_CERT variables do not match exact cut output")
    if obj.assumptions != exp_assumps:
        raise AlgebraSecurityError("COMPOSE_CUT_CERT assumptions do not match exact cut output")
    if obj.conclusions != k2.conclusions:
        raise AlgebraSecurityError("COMPOSE_CUT_CERT conclusions do not match K2.conclusions")
    if obj.skolem_deps != exp_deps:
        raise AlgebraSecurityError("COMPOSE_CUT_CERT skolem_deps do not match exact cut output")

    return k1.evidence.status == EpistemicStatus.PROVED and k2.evidence.status == EpistemicStatus.PROVED


def verify_transfer_cert(
    obj: KnowledgeObject,
    cert_data: Mapping[str, Any],
    store: Optional[Mapping[str, KnowledgeObject]],
    trusted_axioms: Optional[Mapping[str, Set[str] | FrozenSet[str]]],
    trusted_target_axioms: Optional[Mapping[str, Sequence[Statement]]],
    visiting: Set[str],
) -> bool:
    """Verify TRANSFER_MORPHISM_CERT. Grants PROVED ONLY when fully verified against `store` + target axioms."""
    if not isinstance(cert_data, Mapping):
        raise AlgebraSecurityError("TRANSFER_MORPHISM_CERT data must be a mapping")
    for key in (
        "source_structural_sha256",
        "morphism_name",
        "source_theory",
        "target_theory",
        "sort_map",
        "symbol_map",
        "var_rename",
        "discharged_count",
        "remaining_count",
    ):
        if key not in cert_data:
            raise AlgebraSecurityError(f"TRANSFER_MORPHISM_CERT missing {key!r}")
    src_h = _check_sha256_hex(cert_data["source_structural_sha256"], "TRANSFER.source_sha256")
    mname = _check_nonempty_str(cert_data["morphism_name"], "TRANSFER.morphism_name")
    src_th = _check_nonempty_str(cert_data["source_theory"], "TRANSFER.source_theory")
    tgt_th = _check_nonempty_str(cert_data["target_theory"], "TRANSFER.target_theory")
    sort_map = _check_str_mapping(cert_data["sort_map"], "TRANSFER.sort_map")
    symbol_map = _check_str_mapping(cert_data["symbol_map"], "TRANSFER.symbol_map")
    var_rename = _check_str_mapping(cert_data["var_rename"], "TRANSFER.var_rename")
    d_cnt = _check_strict_int(cert_data["discharged_count"], "TRANSFER.discharged_count")
    r_cnt = _check_strict_int(cert_data["remaining_count"], "TRANSFER.remaining_count")

    if tgt_th != obj.domain.theory_id:
        raise AlgebraSecurityError("TRANSFER_MORPHISM_CERT target_theory mismatch")
    if r_cnt != len(obj.assumptions):
        raise AlgebraSecurityError("TRANSFER_MORPHISM_CERT remaining_count mismatch")

    if store is None:
        return False
    if src_h not in store:
        raise AlgebraSecurityError("TRANSFER_MORPHISM_CERT source object missing from store")
    src = store[src_h]
    if src.structural_sha256 != src_h:
        raise AlgebraSecurityError("TRANSFER_MORPHISM_CERT store key mismatch")
    verify_knowledge_object(
        src, store=store, trusted_axioms=trusted_axioms, trusted_target_axioms=trusted_target_axioms, _visiting=visiting
    )

    # Discharged assumptions MUST be backed by caller-supplied trusted_target_axioms!
    allowed_axioms = (trusted_target_axioms or {}).get(tgt_th, ())
    allowed_keys = {_stmt_key(ax) for ax in allowed_axioms if ax.kind != "OPEN_OBLIGATION"}

    morph = TheoryMorphism(mname, src_th, tgt_th, sort_map, symbol_map, var_rename)
    exp_vars, exp_rem, exp_concls, exp_deps, discharged = _compute_transfer_expected(src, morph, allowed_keys)
    if len(discharged) != d_cnt:
        raise AlgebraSecurityError(
            f"TRANSFER_MORPHISM_CERT discharged_count {d_cnt} != verified target-axiom discharges {len(discharged)}"
        )
    if obj.variables != exp_vars:
        raise AlgebraSecurityError("TRANSFER_MORPHISM_CERT variables mismatch")
    if obj.assumptions != exp_rem:
        raise AlgebraSecurityError("TRANSFER_MORPHISM_CERT remaining assumptions mismatch")
    if obj.conclusions != exp_concls:
        raise AlgebraSecurityError("TRANSFER_MORPHISM_CERT translated conclusions mismatch")
    if obj.skolem_deps != exp_deps:
        raise AlgebraSecurityError("TRANSFER_MORPHISM_CERT translated skolem_deps mismatch")

    return src.evidence.status == EpistemicStatus.PROVED


def _parse_linear_list(raw: Any, ctx: str) -> List[Statement]:
    if not isinstance(raw, list):
        raise AlgebraSecurityError(f"{ctx}: expected list")
    out: List[Statement] = []
    for i, item in enumerate(raw):
        if not isinstance(item, Mapping) or "coeffs" not in item or "rhs" not in item:
            raise AlgebraSecurityError(f"{ctx}[{i}]: expected dict with 'coeffs' and 'rhs'")
        out.append(Statement("LINEAR_INEQ", LinearIneq.from_mapping(item["coeffs"], item["rhs"])))
    return out


def verify_equiv_cert(
    cert_data: Mapping[str, Any],
    owner_obj: Optional[KnowledgeObject] = None,
    store: Optional[Mapping[str, KnowledgeObject]] = None,
) -> None:
    """Verify Identity #3 (EQUIV_CERT). NEVER grants PROVED to owner_obj."""
    if not isinstance(cert_data, Mapping):
        raise AlgebraSecurityError("EQUIV_CERT data must be a mapping")
    for key in ("k1_structural_sha256", "k2_structural_sha256", "forward_farkas", "backward_farkas"):
        if key not in cert_data:
            raise AlgebraSecurityError(f"EQUIV_CERT missing {key!r}")
    h1 = _check_sha256_hex(cert_data["k1_structural_sha256"], "EQUIV.k1_sha256")
    h2 = _check_sha256_hex(cert_data["k2_structural_sha256"], "EQUIV.k2_sha256")
    if owner_obj is not None and owner_obj.structural_sha256 not in (h1, h2):
        raise AlgebraSecurityError("EQUIV_CERT does not reference its owning KnowledgeObject")

    parsed_dirs: Dict[str, Tuple[List[Statement], List[Statement]]] = {}
    for direction in ("forward_farkas", "backward_farkas"):
        block = cert_data[direction]
        if not isinstance(block, Mapping):
            raise AlgebraSecurityError(f"EQUIV_CERT.{direction} must be a mapping")
        src_ineqs = _parse_linear_list(block.get("assumptions"), f"EQUIV.{direction}.assumptions")
        dst_ineqs = _parse_linear_list(block.get("conclusions"), f"EQUIV.{direction}.conclusions")
        if not src_ineqs or not dst_ineqs:
            raise AlgebraSecurityError(f"EQUIV_CERT.{direction} empty linear system")
        certs = block.get("certs")
        if not isinstance(certs, list) or len(certs) != len(dst_ineqs):
            raise AlgebraSecurityError(f"EQUIV_CERT.{direction} cert list mismatch")
        covered: Set[int] = set()
        for c in certs:
            covered.add(verify_farkas_cert(src_ineqs, dst_ineqs, c))
        if covered != set(range(len(dst_ineqs))):
            raise AlgebraSecurityError(f"EQUIV_CERT.{direction} does not cover all conclusions")
        parsed_dirs[direction] = (src_ineqs, dst_ineqs)

    # Cross-direction consistency: forward (S1 => S2) and backward (S2 => S1) MUST share S1 and S2!
    fwd_s1, fwd_s2 = parsed_dirs["forward_farkas"]
    bwd_s2, bwd_s1 = parsed_dirs["backward_farkas"]
    if [_stmt_key(x) for x in fwd_s1] != [_stmt_key(x) for x in bwd_s1]:
        raise AlgebraSecurityError("EQUIV_CERT S1 mismatch between forward and backward proofs")
    if [_stmt_key(x) for x in fwd_s2] != [_stmt_key(x) for x in bwd_s2]:
        raise AlgebraSecurityError("EQUIV_CERT S2 mismatch between forward and backward proofs")

    # Bind S1 / S2 directly to owner_obj's actual conclusions (preventing unrelated tautology embedding)!
    if owner_obj is not None:
        owner_lins = [_stmt_key(s) for s in owner_obj.conclusions if s.kind == "LINEAR_INEQ"]
        expected_side = [_stmt_key(x) for x in (fwd_s1 if owner_obj.structural_sha256 == h1 else fwd_s2)]
        if owner_lins != expected_side:
            raise AlgebraSecurityError("EQUIV_CERT embedded linear system does not match owner_obj.conclusions")
    if store is not None:
        if h1 in store:
            k1_lins = [_stmt_key(s) for s in store[h1].conclusions if s.kind == "LINEAR_INEQ"]
            if k1_lins != [_stmt_key(x) for x in fwd_s1]:
                raise AlgebraSecurityError("EQUIV_CERT S1 does not match store[k1].conclusions")
        if h2 in store:
            k2_lins = [_stmt_key(s) for s in store[h2].conclusions if s.kind == "LINEAR_INEQ"]
            if k2_lins != [_stmt_key(x) for x in fwd_s2]:
                raise AlgebraSecurityError("EQUIV_CERT S2 does not match store[k2].conclusions")


def verify_knowledge_object(
    obj: KnowledgeObject,
    store: Optional[Mapping[str, KnowledgeObject]] = None,
    trusted_axioms: Optional[Mapping[str, Set[str] | FrozenSet[str]]] = None,
    trusted_target_axioms: Optional[Mapping[str, Sequence[Statement]]] = None,
    _visiting: Optional[Set[str]] = None,
) -> Dict[str, Any]:
    """L3 Operator VERIFY(K): Zero-trust deterministic verifier kernel.

    - Recomputes de Bruijn structural SHA-256 and enforces hard bounds & Skolem DAG acyclicity.
    - Every conclusion 0..len(C)-1 MUST be certified for status == PROVED (zero multi-conclusion smuggling).
    - EQUIV_CERT is checked as Identity #3 and NEVER grants PROVED.
    - Derived certificates (COMPOSE_CUT_CERT, TRANSFER_MORPHISM_CERT) grant PROVED ONLY when
      verified against `store` (and `trusted_target_axioms` for axiom discharges).
    - THEORY_AXIOM_CERT grants PROVED ONLY when obj.structural_sha256 is in `trusted_axioms[theory_id]`.
    """
    if len(obj.variables) > MAX_VARS:
        raise AlgebraSecurityError("Too many variables")
    if len(obj.assumptions) > MAX_ASSUMPTIONS:
        raise AlgebraSecurityError("Too many assumptions")
    if len(obj.conclusions) > MAX_CONCLUSIONS:
        raise AlgebraSecurityError("Too many conclusions")
    if len(obj.evidence.certificates) > MAX_CERTIFICATES:
        raise AlgebraSecurityError("Too many certificates")

    expected_sha = compute_structural_sha256(
        obj.variables, obj.domain, obj.assumptions, obj.conclusions, obj.skolem_deps
    )
    if obj.structural_sha256 != expected_sha:
        raise AlgebraSecurityError(
            f"Structural SHA-256 mismatch: stored {obj.structural_sha256} != computed {expected_sha}"
        )

    vis = set() if _visiting is None else set(_visiting)
    if obj.structural_sha256 in vis:
        raise AlgebraSecurityError(f"Derivation cycle detected on {obj.structural_sha256}")
    vis.add(obj.structural_sha256)

    verify_skolem_dag(obj.variables, obj.skolem_deps)

    proved_conclusions: Set[int] = set()
    refuted_conclusions: Set[int] = set()
    checked_kinds: List[str] = []

    for cert in obj.evidence.certificates:
        if cert.kind == "FARKAS_INEQ_CERT":
            proved_conclusions.add(verify_farkas_cert(obj.assumptions, obj.conclusions, cert.data))
        elif cert.kind == "MINIMAX_SCOPE_CERT":
            proved_conclusions.add(verify_minimax_cert(obj.assumptions, obj.conclusions, cert.data))
        elif cert.kind == "THEORY_AXIOM_CERT":
            c_idx = verify_theory_axiom_cert(obj, cert.data, trusted_axioms=trusted_axioms)
            if c_idx is not None:
                proved_conclusions.add(c_idx)
        elif cert.kind == "COMPOSE_CUT_CERT":
            if verify_compose_cert(obj, cert.data, store, trusted_axioms, trusted_target_axioms, vis):
                proved_conclusions.update(range(len(obj.conclusions)))
        elif cert.kind == "TRANSFER_MORPHISM_CERT":
            if verify_transfer_cert(obj, cert.data, store, trusted_axioms, trusted_target_axioms, vis):
                proved_conclusions.update(range(len(obj.conclusions)))
        elif cert.kind == "COUNTEREXAMPLE_CERT":
            refuted_conclusions.add(verify_counterexample_cert(obj.assumptions, obj.conclusions, cert.data))
        elif cert.kind == "EQUIV_CERT":
            verify_equiv_cert(cert.data, owner_obj=obj, store=store)
        checked_kinds.append(cert.kind)

    if proved_conclusions & refuted_conclusions:
        raise AlgebraSecurityError("Contradictory certificates: conclusion both proved and refuted")

    open_obligations = [a for a in obj.assumptions if a.kind == "OPEN_OBLIGATION"]
    status = obj.evidence.status

    if status == EpistemicStatus.PROVED:
        if refuted_conclusions:
            raise AlgebraSecurityError("PROVED object cannot carry COUNTEREXAMPLE_CERT")
        if not obj.conclusions or proved_conclusions != set(range(len(obj.conclusions))):
            raise AlgebraSecurityError(
                f"PROVED object must certify ALL {len(obj.conclusions)} conclusions "
                f"(verified indices: {sorted(proved_conclusions)}; derived certs require store)"
            )
        if open_obligations:
            raise AlgebraSecurityError(
                f"PROVED object cannot carry {len(open_obligations)} undischarged OPEN_OBLIGATION(s)"
            )
        if obj.evidence.unresolved_reasons:
            raise AlgebraSecurityError("PROVED object cannot carry unresolved_reasons")
    elif status == EpistemicStatus.REFUTED:
        if not refuted_conclusions:
            raise AlgebraSecurityError("REFUTED object must carry a verified COUNTEREXAMPLE_CERT")
    elif status == EpistemicStatus.UNRESOLVED:
        pass
    else:
        raise AlgebraSecurityError(f"Unknown epistemic status: {status!r}")

    return {
        "verified": True,
        "obj_id": obj.obj_id,
        "status": status.value,
        "structural_sha256": obj.structural_sha256,
        "certificates_verified": checked_kinds,
        "proved_conclusions": sorted(proved_conclusions),
        "open_obligations": len(open_obligations),
        "skolem_edges": len(obj.skolem_deps),
    }


# ---- Exact Rational Solvers (Untrusted Search -> Always Verified by VERIFY!) ----

def _solve_linear_system_q(matrix: Sequence[Sequence[Fraction]]) -> Optional[List[Fraction]]:
    n = len(matrix)
    a = [list(row) for row in matrix]
    for col in range(n):
        pivot = next((r for r in range(col, n) if a[r][col] != 0), None)
        if pivot is None:
            return None
        if pivot != col:
            a[col], a[pivot] = a[pivot], a[col]
        piv_val = a[col][col]
        a[col] = [x / piv_val for x in a[col]]
        for r in range(n):
            if r != col and a[r][col] != 0:
                factor = a[r][col]
                a[r] = [x - factor * y for x, y in zip(a[r], a[col])]
    return [row[-1] for row in a]


def _minimize_minimax_block_q(rows: Sequence[Sequence[Fraction]]) -> Tuple[Fraction, List[Fraction]]:
    n, m = len(rows), len(rows[0])
    if n == 1 or m == 1:
        best_j = min(range(m), key=lambda k: max(row[k] for row in rows))
        return max(row[best_j] for row in rows), [Fraction(1 if i == best_j else 0) for i in range(m)]
    if math.comb(n + m, min(n, m)) - 1 > MAX_VERTEX_SYSTEMS:
        raise AlgebraSecurityError("Game size exceeds exact vertex-enumeration solver cap (verifier still O(nm))")

    best: Optional[Tuple[Fraction, List[Fraction]]] = None
    for k in range(1, min(n, m) + 1):
        for cols in itertools.combinations(range(m), k):
            for active in itertools.combinations(rows, k):
                mat = [[row[j] for j in cols] + [Fraction(-1), Fraction(0)] for row in active]
                mat.append([Fraction(1)] * k + [Fraction(0), Fraction(1)])
                sol = _solve_linear_system_q(mat)
                if sol is None or min(sol[:-1]) < 0:
                    continue
                q = [Fraction(0)] * m
                for j, w in zip(cols, sol[:-1]):
                    q[j] = w
                val = max(_dot_q(row, q) for row in rows)
                if best is None or val < best[0]:
                    best = (val, q)
    if best is None:
        raise AlgebraSecurityError("Minimax solver found no feasible candidate")
    return best


def solve_minimax_scope(spec: MinimaxSpec) -> Dict[str, Any]:
    blocks = spec.group_blocks()
    proofs: Dict[str, Any] = {}
    vals: List[Fraction] = []
    for gname, rows_map in blocks.items():
        case_names = list(rows_map.keys())
        mat = [rows_map[c] for c in case_names]
        v_primal, q = _minimize_minimax_block_q(mat)
        neg_transpose = [[-row[j] for row in mat] for j in range(len(spec.methods))]
        v_neg_dual, r = _minimize_minimax_block_q(neg_transpose)
        if v_primal != -v_neg_dual:
            raise AlgebraSecurityError(f"Duality gap failed to close on group {gname!r}: {v_primal} vs {-v_neg_dual}")
        proofs[gname] = {
            "value": fmt_rational(v_primal),
            "methods": {m: fmt_rational(w) for m, w in zip(spec.methods, q)},
            "cases": {c: fmt_rational(w) for c, w in zip(case_names, r)},
        }
        vals.append(v_primal)
    cert_block = {"value": fmt_rational(max(vals)), "blocks": proofs}
    verify_minimax_block_proof(spec, cert_block, "solve_minimax_scope")
    return cert_block


def solve_farkas_ineq(
    assumptions: Sequence[Statement],
    target: LinearIneq,
) -> Optional[List[Fraction]]:
    lin_indices = [i for i, s in enumerate(assumptions) if s.kind == "LINEAR_INEQ"]
    if not lin_indices:
        if not target.coeffs and target.rhs >= 0:
            return [Fraction(0)] * len(assumptions)
        return None

    all_vars = sorted({v for i in lin_indices for v, _ in assumptions[i].payload.coeffs} | {v for v, _ in target.coeffs})
    d = len(all_vars)
    if d == 0:
        if target.rhs >= 0:
            return [Fraction(0)] * len(assumptions)
        return None
    if len(lin_indices) > 16:
        return None

    v_to_row = {v: r for r, v in enumerate(all_vars)}
    cols: List[List[Fraction]] = []
    rhss: List[Fraction] = []
    for i in lin_indices:
        col = [Fraction(0)] * d
        for v, c in assumptions[i].payload.coeffs:
            col[v_to_row[v]] = c
        cols.append(col)
        rhss.append(assumptions[i].payload.rhs)
    t_vec = [Fraction(0)] * d
    for v, c in target.coeffs:
        t_vec[v_to_row[v]] = c

    best_lam: Optional[Tuple[Fraction, List[Fraction]]] = None
    for k in range(1, min(d, len(lin_indices)) + 1):
        for subset in itertools.combinations(range(len(lin_indices)), k):
            row_idxs: List[int] = []
            basis_rows: List[List[Fraction]] = []
            for r in range(d):
                cand = [cols[j][r] for j in subset]
                test = [list(br) for br in basis_rows] + [list(cand)]
                rank = 0
                for c_idx in range(k):
                    piv = next((rr for rr in range(rank, len(test)) if test[rr][c_idx] != 0), None)
                    if piv is None:
                        continue
                    test[rank], test[piv] = test[piv], test[rank]
                    pv = test[rank][c_idx]
                    test[rank] = [x / pv for x in test[rank]]
                    for rr in range(len(test)):
                        if rr != rank and test[rr][c_idx] != 0:
                            fac = test[rr][c_idx]
                            test[rr] = [x - fac * y for x, y in zip(test[rr], test[rank])]
                    rank += 1
                if rank > len(basis_rows):
                    basis_rows.append(cand)
                    row_idxs.append(r)
                    if len(row_idxs) == k:
                        break
            if len(row_idxs) < k:
                continue
            mat = [[cols[j][r] for j in subset] + [t_vec[r]] for r in row_idxs]
            sol = _solve_linear_system_q(mat)
            if sol is None or any(x < 0 for x in sol):
                continue
            ok = True
            for r in range(d):
                if sum((sol[p] * cols[subset[p]][r] for p in range(k)), Fraction(0)) != t_vec[r]:
                    ok = False
                    break
            if not ok:
                continue
            comb_rhs = sum((sol[p] * rhss[subset[p]] for p in range(k)), Fraction(0))
            if comb_rhs <= target.rhs:
                full = [Fraction(0)] * len(assumptions)
                for p, s_idx in enumerate(subset):
                    full[lin_indices[s_idx]] = sol[p]
                if best_lam is None or comb_rhs < best_lam[0]:
                    best_lam = (comb_rhs, full)
    return best_lam[1] if best_lam is not None else None


def find_linear_counterexample(
    assumptions: Sequence[Statement],
    target: LinearIneq,
) -> Optional[Dict[str, Fraction]]:
    """Search for an exact rational counterexample. Refuses non-linear assumptions fail-closed."""
    if any(s.kind != "LINEAR_INEQ" for s in assumptions):
        return None
    lin_assumps = [s.payload for s in assumptions]
    all_vars = sorted({v for a in lin_assumps for v, _ in a.coeffs} | {v for v, _ in target.coeffs})
    d = len(all_vars)
    if d == 0 or d > 8 or len(lin_assumps) > 20:
        return None
    v_to_idx = {v: i for i, v in enumerate(all_vars)}

    candidates: List[Dict[str, Fraction]] = [{v: Fraction(0) for v in all_vars}]
    for a in lin_assumps:
        if len(a.coeffs) == 1:
            v, c = a.coeffs[0]
            pt = {u: Fraction(0) for u in all_vars}
            pt[v] = a.rhs / c
            candidates.append(pt)
    aug_ineqs = list(lin_assumps) + [LinearIneq(target.coeffs, target.rhs + 1)]
    if len(aug_ineqs) >= d and math.comb(len(aug_ineqs), d) <= 4000:
        for subset in itertools.combinations(aug_ineqs, d):
            mat: List[List[Fraction]] = []
            for ineq in subset:
                row = [Fraction(0)] * (d + 1)
                for v, c in ineq.coeffs:
                    row[v_to_idx[v]] = c
                row[d] = ineq.rhs
                mat.append(row)
            sol = _solve_linear_system_q(mat)
            if sol is not None:
                candidates.append({all_vars[i]: sol[i] for i in range(d)})

    feasible_pts: List[Dict[str, Fraction]] = []
    for pt in candidates:
        if all(a.is_satisfied(pt) for a in lin_assumps):
            if not target.is_satisfied(pt):
                return pt
            feasible_pts.append(pt)

    for base in feasible_pts[:16]:
        for v, c in target.coeffs:
            step_dir = Fraction(1) if c > 0 else Fraction(-1)
            for scale in (Fraction(1), Fraction(10), Fraction(1000)):
                pt = dict(base)
                pt[v] = base[v] + step_dir * scale
                if all(a.is_satisfied(pt) for a in lin_assumps) and not target.is_satisfied(pt):
                    return pt
    return None


# ---- L3 Algebraic Operators: COMPOSE, TRANSFER, RELAX, REMOVE, GENERALIZE, EQUIV ----

def compose(
    k1: KnowledgeObject,
    k2: KnowledgeObject,
    subst: Mapping[str, str] = (),
    conclusion_idx: int = 0,
    assumption_idx: int = 0,
    obj_id: str = "",
    store: Optional[Mapping[str, KnowledgeObject]] = None,
    trusted_axioms: Optional[Mapping[str, Set[str] | FrozenSet[str]]] = None,
) -> KnowledgeObject:
    """L3 Operator COMPOSE(K1, K2): Cut / Modus Ponens with Skolem acyclicity & quantifier-capture guards."""
    verify_knowledge_object(k1, store=store, trusted_axioms=trusted_axioms)
    verify_knowledge_object(k2, store=store, trusted_axioms=trusted_axioms)
    subst_map = _check_str_mapping(dict(subst), "compose.subst") if subst else {}
    c_idx = _check_strict_int(conclusion_idx, "compose.conclusion_idx")
    a_idx = _check_strict_int(assumption_idx, "compose.assumption_idx")

    merged_vars, new_assumptions, merged_deps, a1_idx_map, a2_idx_map = _compute_compose_expected(
        k1, k2, subst_map, c_idx, a_idx
    )
    a2_target = k2.assumptions[a_idx]

    new_domain = DomainContext(
        theory_id=k2.domain.theory_id if k1.domain.theory_id == k2.domain.theory_id else f"{k1.domain.theory_id}+{k2.domain.theory_id}",
        sorts=tuple(sorted(set(k1.domain.sorts) | set(k2.domain.sorts))),
        symbols=tuple(sorted(set(k1.domain.symbols) | set(k2.domain.symbols))),
        constraints=tuple(k1.domain.constraints) + tuple(k2.domain.constraints),
    )

    certs: List[Certificate] = [
        Certificate(
            "COMPOSE_CUT_CERT",
            {
                "k1_structural_sha256": k1.structural_sha256,
                "k2_structural_sha256": k2.structural_sha256,
                "conclusion_idx": c_idx,
                "assumption_idx": a_idx,
                "subst": subst_map,
                "discharged_statement": a2_target.to_canonical_obj({}),
                "skolem_acyclic_verified": True,
            },
        )
    ]

    # Compose exact Farkas multipliers for every FARKAS_INEQ_CERT on K2 when K1 proves c_idx via Farkas
    f1 = next((c for c in k1.evidence.certificates if c.kind == "FARKAS_INEQ_CERT" and c.data.get("conclusion_idx") == c_idx), None)
    if f1 is not None:
        lam1 = [parse_rational(x, "compose.f1") for x in f1.data["multipliers"]]
        for f2 in k2.evidence.certificates:
            if f2.kind != "FARKAS_INEQ_CERT":
                continue
            lam2 = [parse_rational(x, "compose.f2") for x in f2.data["multipliers"]]
            scale = lam2[a_idx]
            comp_lam = [Fraction(0)] * len(new_assumptions)
            for i, v in enumerate(lam1):
                comp_lam[a1_idx_map[i]] += scale * v
            for orig_i, v in enumerate(lam2):
                if orig_i != a_idx:
                    comp_lam[a2_idx_map[orig_i]] += v
            certs.append(
                Certificate(
                    "FARKAS_INEQ_CERT",
                    {
                        "conclusion_idx": f2.data["conclusion_idx"],
                        "multipliers": [fmt_rational(x) for x in comp_lam],
                    },
                )
            )

    unresolved: List[str] = []
    if k1.evidence.status != EpistemicStatus.PROVED:
        unresolved.append(f"Input K1 ({k1.obj_id}) is {k1.evidence.status.value}")
    if k2.evidence.status != EpistemicStatus.PROVED:
        unresolved.append(f"Input K2 ({k2.obj_id}) is {k2.evidence.status.value}")
    for st in new_assumptions:
        if st.kind == "OPEN_OBLIGATION":
            unresolved.append(f"Open obligation preserved: {st.payload.text}")

    status = EpistemicStatus.PROVED if not unresolved else EpistemicStatus.UNRESOLVED
    out = make_knowledge_object(
        obj_id=obj_id or f"compose({k1.obj_id},{k2.obj_id})",
        variables=merged_vars,
        domain=new_domain,
        assumptions=new_assumptions,
        conclusions=k2.conclusions,
        skolem_deps=merged_deps,
        evidence=Evidence(status=status, certificates=tuple(certs), unresolved_reasons=tuple(unresolved)),
    )
    check_store = dict(store or {})
    check_store[k1.structural_sha256] = k1
    check_store[k2.structural_sha256] = k2
    verify_knowledge_object(out, store=check_store, trusted_axioms=trusted_axioms)
    return out


def transfer(
    k: KnowledgeObject,
    morphism: TheoryMorphism,
    target_axioms: Sequence[Statement] = (),
    obj_id: str = "",
    store: Optional[Mapping[str, KnowledgeObject]] = None,
    trusted_axioms: Optional[Mapping[str, Set[str] | FrozenSet[str]]] = None,
) -> KnowledgeObject:
    """L3 Operator TRANSFER(K, mu): MMT theory morphism translation with explicit obligation discharge."""
    verify_knowledge_object(k, store=store, trusted_axioms=trusted_axioms)
    sort_map = _check_str_mapping(morphism.sort_map, "transfer.sort_map")
    symbol_map = _check_str_mapping(morphism.symbol_map, "transfer.symbol_map")
    var_rename = _check_str_mapping(morphism.var_rename, "transfer.var_rename") if morphism.var_rename else {}
    clean_morph = TheoryMorphism(
        _check_nonempty_str(morphism.name, "transfer.name"),
        _check_nonempty_str(morphism.source_theory, "transfer.source_theory"),
        _check_nonempty_str(morphism.target_theory, "transfer.target_theory"),
        sort_map,
        symbol_map,
        var_rename,
    )

    axiom_keys = {_stmt_key(ax) for ax in target_axioms if ax.kind != "OPEN_OBLIGATION"}
    new_vars, remaining, translated_concls, new_deps, discharged = _compute_transfer_expected(
        k, clean_morph, axiom_keys
    )

    unresolved: List[str] = []
    for st in remaining:
        if st.kind == "OPEN_OBLIGATION":
            unresolved.append(f"Undischarged transferred obligation in {clean_morph.target_theory}: {st.payload.text}")
        elif st.kind == "PREDICATE":
            unresolved.append(
                f"Missing target-theory axiom in {clean_morph.target_theory}: {st.payload.name}({', '.join(st.payload.args)})"
            )
    if k.evidence.status != EpistemicStatus.PROVED:
        unresolved.append(f"Source object {k.obj_id} is {k.evidence.status.value}")

    translated_constraints = tuple(c.substitute(var_rename, symbol_map) for c in k.domain.constraints)
    new_domain = DomainContext(
        theory_id=clean_morph.target_theory,
        sorts=tuple(sorted(set(sort_map.values()))),
        symbols=tuple(sorted(set(symbol_map.get(s, s) for s in k.domain.symbols))),
        constraints=translated_constraints,
    )

    certs: List[Certificate] = [
        Certificate(
            "TRANSFER_MORPHISM_CERT",
            {
                "source_structural_sha256": k.structural_sha256,
                "morphism_name": clean_morph.name,
                "source_theory": clean_morph.source_theory,
                "target_theory": clean_morph.target_theory,
                "sort_map": sort_map,
                "symbol_map": symbol_map,
                "var_rename": var_rename,
                "discharged_count": len(discharged),
                "discharged": [d.to_canonical_obj({}) for d in discharged],
                "remaining_count": len(remaining),
            },
        )
    ]

    for f_src in k.evidence.certificates:
        if f_src.kind != "FARKAS_INEQ_CERT":
            continue
        c_idx = f_src.data["conclusion_idx"]
        if len(remaining) == len(k.assumptions):
            certs.append(Certificate("FARKAS_INEQ_CERT", dict(f_src.data)))
        elif translated_concls[c_idx].kind == "LINEAR_INEQ":
            new_lam = solve_farkas_ineq(remaining, translated_concls[c_idx].payload)
            if new_lam is not None:
                certs.append(
                    Certificate(
                        "FARKAS_INEQ_CERT",
                        {"conclusion_idx": c_idx, "multipliers": [fmt_rational(x) for x in new_lam]},
                    )
                )

    status = EpistemicStatus.PROVED if not unresolved else EpistemicStatus.UNRESOLVED
    out = make_knowledge_object(
        obj_id=obj_id or f"transfer({k.obj_id},{clean_morph.name})",
        variables=new_vars,
        domain=new_domain,
        assumptions=remaining,
        conclusions=translated_concls,
        skolem_deps=new_deps,
        evidence=Evidence(status=status, certificates=tuple(certs), unresolved_reasons=tuple(unresolved)),
    )
    check_store = dict(store or {})
    check_store[k.structural_sha256] = k
    verify_knowledge_object(
        out,
        store=check_store,
        trusted_axioms=trusted_axioms,
        trusted_target_axioms={clean_morph.target_theory: target_axioms},
    )
    return out


def relax(
    k: KnowledgeObject,
    assumption_idx: int,
    new_rhs: Any,
    obj_id: str = "",
) -> KnowledgeObject:
    """L3 Operator RELAX(K, idx, new_rhs): weaken linear assumption rhs -> PROVED | REFUTED | UNRESOLVED."""
    verify_knowledge_object(k)
    a_idx = _check_strict_int(assumption_idx, "relax.assumption_idx")
    if not (0 <= a_idx < len(k.assumptions)):
        raise AlgebraSecurityError(f"relax: assumption_idx out of range: {a_idx}")
    old_st = k.assumptions[a_idx]
    if old_st.kind != "LINEAR_INEQ":
        raise AlgebraSecurityError("relax: target assumption must be LINEAR_INEQ")
    nr = parse_rational(new_rhs, "relax.new_rhs")
    if nr < old_st.payload.rhs:
        raise AlgebraSecurityError(f"relax: new_rhs ({nr}) strengthens rather than relaxes ({old_st.payload.rhs})")

    relaxed_ineq = LinearIneq(old_st.payload.coeffs, nr, old_st.payload.label)
    new_assumps = list(k.assumptions)
    new_assumps[a_idx] = Statement("LINEAR_INEQ", relaxed_ineq)

    lin_concl_idxs = [i for i, c in enumerate(k.conclusions) if c.kind == "LINEAR_INEQ"]
    if not lin_concl_idxs or len(lin_concl_idxs) != len(k.conclusions):
        raise AlgebraSecurityError("relax: requires all conclusions to be LINEAR_INEQ")

    has_open = any(a.kind == "OPEN_OBLIGATION" for a in new_assumps)
    all_linear_assumps = all(a.kind == "LINEAR_INEQ" for a in new_assumps)

    # 1) Try to re-prove ALL conclusions under relaxed bound
    if not has_open:
        farkas_certs: List[Certificate] = []
        for ci in lin_concl_idxs:
            lam = solve_farkas_ineq(new_assumps, k.conclusions[ci].payload)
            if lam is None:
                farkas_certs = []
                break
            farkas_certs.append(
                Certificate("FARKAS_INEQ_CERT", {"conclusion_idx": ci, "multipliers": [fmt_rational(x) for x in lam]})
            )
        if farkas_certs:
            out = make_knowledge_object(
                obj_id=obj_id or f"relax({k.obj_id},a{a_idx}<={fmt_rational(nr)})",
                variables=k.variables,
                domain=k.domain,
                assumptions=new_assumps,
                conclusions=k.conclusions,
                skolem_deps=k.skolem_deps,
                evidence=Evidence(status=EpistemicStatus.PROVED, certificates=tuple(farkas_certs)),
            )
            verify_knowledge_object(out)
            return out

    # 2) Only emit REFUTED with COUNTEREXAMPLE_CERT when ALL remaining assumptions are LINEAR_INEQ!
    if all_linear_assumps:
        for ci in lin_concl_idxs:
            cex = find_linear_counterexample(new_assumps, k.conclusions[ci].payload)
            if cex is not None:
                cert = Certificate(
                    "COUNTEREXAMPLE_CERT",
                    {"conclusion_idx": ci, "assignment": {v: fmt_rational(val) for v, val in sorted(cex.items())}},
                )
                out = make_knowledge_object(
                    obj_id=obj_id or f"relax({k.obj_id},a{a_idx}<={fmt_rational(nr)})",
                    variables=k.variables,
                    domain=k.domain,
                    assumptions=new_assumps,
                    conclusions=k.conclusions,
                    skolem_deps=k.skolem_deps,
                    evidence=Evidence(status=EpistemicStatus.REFUTED, certificates=(cert,)),
                )
                verify_knowledge_object(out)
                return out

    # 3) Otherwise honestly UNRESOLVED!
    out = make_knowledge_object(
        obj_id=obj_id or f"relax({k.obj_id},a{a_idx}<={fmt_rational(nr)})",
        variables=k.variables,
        domain=k.domain,
        assumptions=new_assumps,
        conclusions=k.conclusions,
        skolem_deps=k.skolem_deps,
        evidence=Evidence(
            status=EpistemicStatus.UNRESOLVED,
            unresolved_reasons=(f"Relaxing assumption {a_idx} to rhs={fmt_rational(nr)} left conclusion unproved",),
        ),
    )
    verify_knowledge_object(out)
    return out


def remove_assumption(
    k: KnowledgeObject,
    assumption_idx: int,
    obj_id: str = "",
) -> KnowledgeObject:
    """L3 Operator REMOVE(K, idx): ablate a premise -> PROVED (dead premise) | REFUTED | UNRESOLVED."""
    verify_knowledge_object(k)
    a_idx = _check_strict_int(assumption_idx, "remove_assumption.assumption_idx")
    if not (0 <= a_idx < len(k.assumptions)):
        raise AlgebraSecurityError(f"remove_assumption: index out of range: {a_idx}")
    new_assumps = [a for i, a in enumerate(k.assumptions) if i != a_idx]
    has_open = any(a.kind == "OPEN_OBLIGATION" for a in new_assumps)
    all_linear_assumps = all(a.kind == "LINEAR_INEQ" for a in new_assumps)
    all_linear_concls = bool(k.conclusions) and all(c.kind == "LINEAR_INEQ" for c in k.conclusions)

    if all_linear_concls:
        if not has_open:
            farkas_certs: List[Certificate] = []
            for ci, c in enumerate(k.conclusions):
                lam = solve_farkas_ineq(new_assumps, c.payload)
                if lam is None:
                    farkas_certs = []
                    break
                farkas_certs.append(
                    Certificate("FARKAS_INEQ_CERT", {"conclusion_idx": ci, "multipliers": [fmt_rational(x) for x in lam]})
                )
            if farkas_certs:
                out = make_knowledge_object(
                    obj_id=obj_id or f"remove({k.obj_id},a{a_idx})",
                    variables=k.variables,
                    domain=k.domain,
                    assumptions=new_assumps,
                    conclusions=k.conclusions,
                    skolem_deps=k.skolem_deps,
                    evidence=Evidence(status=EpistemicStatus.PROVED, certificates=tuple(farkas_certs)),
                )
                verify_knowledge_object(out)
                return out

        if all_linear_assumps:
            for ci, c in enumerate(k.conclusions):
                cex = find_linear_counterexample(new_assumps, c.payload)
                if cex is not None:
                    cert = Certificate(
                        "COUNTEREXAMPLE_CERT",
                        {"conclusion_idx": ci, "assignment": {v: fmt_rational(val) for v, val in sorted(cex.items())}},
                    )
                    out = make_knowledge_object(
                        obj_id=obj_id or f"remove({k.obj_id},a{a_idx})",
                        variables=k.variables,
                        domain=k.domain,
                        assumptions=new_assumps,
                        conclusions=k.conclusions,
                        skolem_deps=k.skolem_deps,
                        evidence=Evidence(status=EpistemicStatus.REFUTED, certificates=(cert,)),
                    )
                    verify_knowledge_object(out)
                    return out

    out = make_knowledge_object(
        obj_id=obj_id or f"remove({k.obj_id},a{a_idx})",
        variables=k.variables,
        domain=k.domain,
        assumptions=new_assumps,
        conclusions=k.conclusions,
        skolem_deps=k.skolem_deps,
        evidence=Evidence(
            status=EpistemicStatus.UNRESOLVED,
            unresolved_reasons=(f"Removed assumption {a_idx}; no proof or sound counterexample established",),
        ),
    )
    verify_knowledge_object(out)
    return out


def generalize_scope(
    spec_relaxed: MinimaxSpec,
    strict_groups: Sequence[str],
    domain: Optional[DomainContext] = None,
    obj_id: str = "scope_universality_cost",
    provenance: Optional[PhysicalProvenance] = None,
) -> KnowledgeObject:
    """L3 Operator GENERALIZE(K, strict_groups): exact cost of universality Delta = v_strict - v_relaxed."""
    sg = tuple(strict_groups)
    _verify_partition_coarsening(spec_relaxed.groups, sg, "generalize_scope")

    spec_strict = MinimaxSpec(spec_relaxed.cases, spec_relaxed.methods, sg, spec_relaxed.loss)
    relaxed_cert = solve_minimax_scope(spec_relaxed)
    strict_cert = solve_minimax_scope(spec_strict)
    v_relaxed = parse_rational(relaxed_cert["value"], "v_relaxed")
    v_strict = parse_rational(strict_cert["value"], "v_strict")
    delta = v_strict - v_relaxed

    dom = domain or DomainContext(
        theory_id="MinimaxScopeAlgebra",
        sorts=("Case", "MethodDist", "Rational"),
        symbols=("ExpectedLoss", "UniversalBound", "ScopePenalty"),
    )
    unique_strict = len(set(sg))
    if unique_strict == 1:
        vs = (
            VarBinding("q", "MethodDist", Quantifier.EXISTS),
            VarBinding("x", "Case", Quantifier.FORALL),
        )
        r_deps: Tuple[Tuple[str, str], ...] = ()
    else:
        vs = (
            VarBinding("g", "Group", Quantifier.FORALL),
            VarBinding("q", "MethodDist", Quantifier.EXISTS),
            VarBinding("x", "Case", Quantifier.FORALL),
        )
        r_deps = (("q", "g"),)

    cert = Certificate(
        "MINIMAX_SCOPE_CERT",
        {
            "assumption_idx": 0,
            "conclusion_idx": 0,
            "strict": strict_cert,
            "relaxed": relaxed_cert,
            "relaxed_groups": list(spec_relaxed.groups),
        },
    )
    out = make_knowledge_object(
        obj_id=obj_id,
        variables=vs,
        domain=dom,
        assumptions=(Statement("MINIMAX_SPEC", spec_strict),),
        conclusions=(Statement("MINIMAX_BOUND", MinimaxBound(value=v_strict, delta=delta, relaxed_value=v_relaxed)),),
        skolem_deps=r_deps,
        evidence=Evidence(status=EpistemicStatus.PROVED, certificates=(cert,), provenance=provenance),
    )
    verify_knowledge_object(out)
    return out


def certify_linear_equivalence(
    k1: KnowledgeObject,
    k2: KnowledgeObject,
    store: Optional[Mapping[str, KnowledgeObject]] = None,
    trusted_axioms: Optional[Mapping[str, Set[str] | FrozenSet[str]]] = None,
) -> Certificate:
    """Construct and verify Identity #3 (EQUIV_CERT) proving two structurally distinct linear systems equivalent."""
    verify_knowledge_object(k1, store=store, trusted_axioms=trusted_axioms)
    verify_knowledge_object(k2, store=store, trusted_axioms=trusted_axioms)
    c1 = [s for s in k1.conclusions if s.kind == "LINEAR_INEQ"]
    c2 = [s for s in k2.conclusions if s.kind == "LINEAR_INEQ"]
    if not c1 or not c2:
        raise AlgebraSecurityError("certify_linear_equivalence requires LINEAR_INEQ conclusions in both objects")

    def _prove_dir(src: Sequence[Statement], dst: Sequence[Statement], label: str) -> Dict[str, Any]:
        certs_out: List[Dict[str, Any]] = []
        for idx, st in enumerate(dst):
            lam = solve_farkas_ineq(src, st.payload)
            if lam is None:
                raise AlgebraSecurityError(f"Equivalence direction {label} failed at conclusion {idx}")
            certs_out.append({"conclusion_idx": idx, "multipliers": [fmt_rational(x) for x in lam]})
        return {
            "assumptions": [{"coeffs": {v: fmt_rational(c) for v, c in s.payload.coeffs}, "rhs": fmt_rational(s.payload.rhs)} for s in src],
            "conclusions": [{"coeffs": {v: fmt_rational(c) for v, c in s.payload.coeffs}, "rhs": fmt_rational(s.payload.rhs)} for s in dst],
            "certs": certs_out,
        }

    cert = Certificate(
        "EQUIV_CERT",
        {
            "k1_structural_sha256": k1.structural_sha256,
            "k2_structural_sha256": k2.structural_sha256,
            "forward_farkas": _prove_dir(c1, c2, "K1=>K2"),
            "backward_farkas": _prove_dir(c2, c1, "K2=>K1"),
        },
    )
    check_store = dict(store or {})
    check_store[k1.structural_sha256] = k1
    check_store[k2.structural_sha256] = k2
    verify_equiv_cert(cert.data, owner_obj=k1, store=check_store)
    return cert
