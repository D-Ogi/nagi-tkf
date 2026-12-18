"""Unit and hostile-security tests for the NAGI-TKF Epistemic Proof Kernel."""

from __future__ import annotations

from fractions import Fraction
import unittest

from nagi_tkf import epistemic_kernel as ek


class TestEpistemicKernelMath(unittest.TestCase):
    def test_exact_limit_cancellation_rational_and_nested(self) -> None:
        x, h = ek.e_var("x"), ek.e_var("h")
        # lim_{h->0} (1/(x+h) - 1/x) / h == -1 / x^2
        expr = ek.e_lim(
            "h",
            ek.e_const(0),
            ek.e_div(ek.e_sub(ek.e_div(ek.e_const(1), ek.e_add(x, h)), ek.e_div(ek.e_const(1), x)), h),
        )
        rf = ek.eval_expr_exact(expr)
        expected = ek.eval_expr_exact(ek.e_div(ek.e_const(-1), ek.e_pow(x, 2)))
        self.assertTrue(rf.equals(expected))

        # Divergent pole lim_{h->0} 1/h must fail closed
        with self.assertRaises(ek.EpistemicSecurityError):
            ek.eval_expr_exact(ek.e_lim("h", ek.e_const(0), ek.e_div(ek.e_const(1), h)))

    def test_debruijn_alpha_invariance(self) -> None:
        u0, d = ek.e_var("u0"), ek.e_var("delta")
        t0, tau = ek.e_var("t0"), ek.e_var("tau")
        e1 = ek.e_lim("delta", ek.e_const(0), ek.e_div(ek.e_sub(ek.e_pow(ek.e_add(u0, d), 2), ek.e_pow(u0, 2)), d))
        e2 = ek.e_lim("tau", ek.e_const(0), ek.e_div(ek.e_sub(ek.e_pow(ek.e_add(t0, tau), 2), ek.e_pow(t0, 2)), tau))
        self.assertEqual(
            ek.expr_structural_sha256(e1, normalize_free_vars=True),
            ek.expr_structural_sha256(e2, normalize_free_vars=True),
        )
        e3 = ek.e_lim("tau", ek.e_const(0), ek.e_div(ek.e_sub(ek.e_pow(ek.e_add(t0, tau), 3), ek.e_pow(t0, 3)), tau))
        self.assertNotEqual(
            ek.expr_structural_sha256(e1, normalize_free_vars=True),
            ek.expr_structural_sha256(e3, normalize_free_vars=True),
        )

    def test_hygienic_macro_expansion_avoids_variable_capture(self) -> None:
        # Macro uses bound var `_u0`; caller passes expression containing free var `_u0`!
        body = ek.e_lim(
            "_u0",
            ek.e_const(0),
            ek.e_div(
                ek.e_sub(
                    ek.e_subst(ek.e_hole(0), "__param_1", ek.e_add(ek.e_hole(1), ek.e_var("_u0"))),
                    ek.e_hole(0),
                ),
                ek.e_var("_u0"),
            ),
        )
        op = ek.OperatorDef(op_id="op:test_hygiene", kind="MACRO_SCHEMA", params=("F", "v"), body=body)
        # Differentiate `_u0 * x^2` with respect to `x` -> MUST equal `2 * _u0 * x`, NOT capture `_u0`!
        f = ek.e_mul(ek.e_var("_u0"), ek.e_pow(ek.e_var("x"), 2))
        rf = ek.eval_expr_exact(ek.e_call("op:test_hygiene", [f, ek.e_var("x")]), {"op:test_hygiene": op})
        expected = ek.eval_expr_exact(ek.e_mul(ek.e_mul(ek.e_const(2), ek.e_var("_u0")), ek.e_var("x")))
        self.assertTrue(rf.equals(expected))

    def test_global_sos_and_local_extremum_positive(self) -> None:
        x, h = ek.e_var("x"), ek.e_var("h")
        # f(x) = x^2 - 6x + 11 = (x - 3)^2 + 2
        obj = ek.e_add(ek.e_sub(ek.e_pow(x, 2), ek.e_mul(ek.e_const(6), x)), ek.e_const(11))
        rec = ek.KnowledgeRecord(
            record_id="sol:quad_sos",
            kind="SOLUTION",
            title="Global and local min of x^2 - 6x + 11",
            assumptions=(),
            uses=(),
            statement={"opt_kind": "min", "x_star": "3", "opt_value": "2"},
            steps=(
                {
                    "rule": "GLOBAL_SOS_CERT",
                    "objective": obj,
                    "var": "x",
                    "x_star": "3",
                    "opt_kind": "min",
                    "opt_value": "2",
                    "sos_terms": [{"coeff": "1", "poly": ek.e_sub(x, ek.e_const(3))}],
                },
                {
                    "rule": "LOCAL_EXTREMUM_CERT",
                    "objective": obj,
                    "var": "x",
                    "x_star": "3",
                    "opt_kind": "min",
                    "opt_value": "2",
                    "even_order_k": 1,
                    "q_witness": ek.e_const(1),
                },
            ),
        )
        vkb = ek.verify_knowledge_base([rec])
        self.assertIn("sol:quad_sos", vkb.records)


class TestEpistemicKernelHostileSecurity(unittest.TestCase):
    def test_reject_floats_and_bools(self) -> None:
        for bad in (
            1.5, float("nan"), float("inf"), True, False, "1.5", "1e3",
            "1/-2", "1/+2", "1_000", "1 / 2", "1/0",
        ):
            with self.assertRaises(ek.EpistemicSecurityError):
                ek.parse_exact_rational(bad)
        self.assertEqual(ek.parse_exact_rational("-1/2"), Fraction(-1, 2))
        self.assertEqual(ek.parse_exact_rational("+1/2"), Fraction(1, 2))

    def test_reject_dummy_step_conclusion_forgery(self) -> None:
        # Attacker claims x == 0 in statement, supplies valid dummy step 1 == 1!
        forged = ek.KnowledgeRecord(
            record_id="lem:forged",
            kind="LEMMA",
            title="Forged lemma with unrelated true step",
            assumptions=(),
            uses=(),
            statement={"lhs": ek.e_var("x"), "rhs": ek.e_const(0)},
            steps=({"rule": "POLY_EQ", "lhs": ek.e_const(1), "rhs": ek.e_const(1)},),
        )
        with self.assertRaises(ek.EpistemicSecurityError):
            ek.verify_knowledge_base([forged])

    def test_reject_undeclared_operator_provenance_bypass(self) -> None:
        op = ek.OperatorDef(
            op_id="op:dbl",
            kind="MACRO_SCHEMA",
            params=("F",),
            body=ek.e_mul(ek.e_const(2), ek.e_hole(0)),
        )
        op_rec = ek.KnowledgeRecord(
            record_id="opdef:dbl",
            kind="OPERATOR_DEF",
            title="Double",
            assumptions=(),
            uses=(),
            statement={"op_id": "op:dbl"},
            steps=(),
            operator_def=op,
        )
        # Uses `op:dbl` WITHOUT declaring `"opdef:dbl"` in `uses`!
        sneaky = ek.KnowledgeRecord(
            record_id="lem:sneaky",
            kind="LEMMA",
            title="Undeclared use of op:dbl",
            assumptions=(),
            uses=(),
            statement={"lhs": ek.e_call("op:dbl", [ek.e_var("x")]), "rhs": ek.e_mul(ek.e_const(2), ek.e_var("x"))},
            steps=(
                {
                    "rule": "POLY_EQ",
                    "lhs": ek.e_call("op:dbl", [ek.e_var("x")]),
                    "rhs": ek.e_mul(ek.e_const(2), ek.e_var("x")),
                },
            ),
        )
        with self.assertRaises(ek.EpistemicSecurityError):
            ek.verify_knowledge_base([op_rec, sneaky])

    def test_reject_saddle_and_wrong_sign_extremum(self) -> None:
        x, h = ek.e_var("x"), ek.e_var("h")
        # Saddle point x^3 at x = 0: f(h) - f(0) = h^3 (odd power!)
        saddle = ek.KnowledgeRecord(
            record_id="sol:bad_saddle",
            kind="SOLUTION",
            title="Fake min at saddle x^3",
            assumptions=(),
            uses=(),
            statement={"opt_kind": "min", "x_star": "0", "opt_value": "0"},
            steps=(
                {
                    "rule": "LOCAL_EXTREMUM_CERT",
                    "objective": ek.e_pow(x, 3),
                    "var": "x",
                    "x_star": "0",
                    "opt_kind": "min",
                    "opt_value": "0",
                    "even_order_k": 1,
                    "q_witness": h,
                },
            ),
        )
        with self.assertRaises(ek.EpistemicSecurityError):
            ek.verify_knowledge_base([saddle])

        # Local max -x^2 claimed as min
        wrong_sign = ek.KnowledgeRecord(
            record_id="sol:wrong_sign",
            kind="SOLUTION",
            title="Max claimed as min",
            assumptions=(),
            uses=(),
            statement={"opt_kind": "min", "x_star": "0", "opt_value": "0"},
            steps=(
                {
                    "rule": "LOCAL_EXTREMUM_CERT",
                    "objective": ek.e_mul(ek.e_const(-1), ek.e_pow(x, 2)),
                    "var": "x",
                    "x_star": "0",
                    "opt_kind": "min",
                    "opt_value": "0",
                    "even_order_k": 1,
                    "q_witness": ek.e_const(-1),
                },
            ),
        )
        with self.assertRaises(ek.EpistemicSecurityError):
            ek.verify_knowledge_base([wrong_sign])

    def test_reject_cyclic_uses_and_invalid_inexpressibility(self) -> None:
        r1 = ek.KnowledgeRecord(
            record_id="a:1",
            kind="AXIOM",
            title="A1",
            assumptions=(),
            uses=("a:2",),
            statement={},
            steps=(),
        )
        r2 = ek.KnowledgeRecord(
            record_id="a:2",
            kind="AXIOM",
            title="A2",
            assumptions=(),
            uses=("a:1",),
            statement={},
            steps=(),
        )
        with self.assertRaises(ek.EpistemicSecurityError):
            ek.verify_knowledge_base([r1, r2])

        # Witnesses disagree on stencil point s = 1 (f1(1)=0 != f2(1)=1)
        bad_inexp = ek.KnowledgeRecord(
            record_id="imp:bad",
            kind="IMPOSSIBILITY",
            title="Bogus stencil witness",
            assumptions=(),
            uses=(),
            statement={"stencil_size": 2, "inexpressible": True},
            steps=(
                {
                    "rule": "INEXPRESSIBILITY_CERT",
                    "mode": "FINITE_STENCIL_INVARIANCE",
                    "base_generators": ["const", "eval_stencil", "add"],
                    "x0": "0",
                    "stencil_offsets": ["1"],
                    "witness_f1": ek.e_const(0),
                    "witness_f2": ek.e_var("x"),
                    "var": "x",
                },
            ),
        )
        with self.assertRaises(ek.EpistemicSecurityError):
            ek.verify_knowledge_base([bad_inexp])

    def test_poc1_reject_induction_power_forgery_on_zero_operator(self) -> None:
        # PoC 1 (BLOCKER #2): op:zero satisfies mul (0 == 0*B0 + A0*0? No, 0 == 0) -> must reject forged pow!
        op_zero = ek.OperatorDef(op_id="op:zero", kind="MACRO_SCHEMA", params=("F", "v"), body=ek.e_const(0))
        rec_op = ek.KnowledgeRecord(
            record_id="opdef:zero",
            kind="OPERATOR_DEF",
            title="Zero op",
            assumptions=(),
            uses=(),
            statement={"op_id": "op:zero"},
            steps=(),
            operator_def=op_zero,
        )
        rec_mul = ek.KnowledgeRecord(
            record_id="lem:zero_mul",
            kind="LEMMA",
            title="Zero mul",
            assumptions=(),
            uses=("opdef:zero",),
            statement={"op_id": "op:zero", "law_kind": "mul", "rhs": ek.e_const(0)},
            steps=({"rule": "AFFINE_LAW_PROOF", "op_id": "op:zero", "law_kind": "mul", "claimed_rhs": ek.e_const(0)},),
        )
        forged_pow = ek.KnowledgeRecord(
            record_id="lem:zero_pow",
            kind="LEMMA",
            title="Forged pow on zero op",
            assumptions=(),
            uses=("opdef:zero", "lem:zero_mul"),
            statement={"op_id": "op:zero", "law_kind": "pow", "formula": "FORGED: 1 = 0"},
            steps=(
                {
                    "rule": "INDUCTION_POWER_PROOF",
                    "op_id": "op:zero",
                    "product_lemma_id": "lem:zero_mul",
                    "base_rhs": ek.e_const(0),
                    "step_lhs": ek.e_const(1),
                    "step_rhs": ek.e_const(1),
                },
            ),
        )
        with self.assertRaises(ek.EpistemicSecurityError):
            ek.verify_knowledge_base([rec_op, rec_mul, forged_pow])

    def test_poc2_and_poc3_reject_objective_swap_and_string_provenance_bypass(self) -> None:
        x = ek.e_var("x")
        # PoC 2 (BLOCKER #3): statement claims objective x^3, step certifies x^2!
        forged_sos = ek.KnowledgeRecord(
            record_id="sol:swap_obj",
            kind="SOLUTION",
            title="Swapped objective forgery",
            assumptions=(),
            uses=(),
            statement={"objective": ek.e_pow(x, 3), "opt_kind": "min", "x_star": "0", "opt_value": "0"},
            steps=(
                {
                    "rule": "GLOBAL_SOS_CERT",
                    "objective": ek.e_pow(x, 2),
                    "var": "x",
                    "x_star": "0",
                    "opt_kind": "min",
                    "opt_value": "0",
                    "sos_terms": [{"coeff": "1", "poly": x}],
                },
            ),
        )
        with self.assertRaises(ek.EpistemicSecurityError):
            ek.verify_knowledge_base([forged_sos])

        # PoC 3 (BLOCKER #3): AFFINE_LAW_PROOF omits opdef:zero from `uses`!
        op_zero = ek.OperatorDef(op_id="op:zero", kind="MACRO_SCHEMA", params=("F", "v"), body=ek.e_const(0))
        rec_op = ek.KnowledgeRecord(
            record_id="opdef:zero",
            kind="OPERATOR_DEF",
            title="Zero op",
            assumptions=(),
            uses=(),
            statement={"op_id": "op:zero"},
            steps=(),
            operator_def=op_zero,
        )
        bypass = ek.KnowledgeRecord(
            record_id="lem:bypass",
            kind="LEMMA",
            title="Provenance bypass",
            assumptions=(),
            uses=(),
            statement={"op_id": "op:zero", "law_kind": "mul", "rhs": ek.e_const(0)},
            steps=({"rule": "AFFINE_LAW_PROOF", "op_id": "op:zero", "law_kind": "mul", "claimed_rhs": ek.e_const(0)},),
        )
        with self.assertRaises(ek.EpistemicSecurityError):
            ek.verify_knowledge_base([rec_op, bypass])

    def test_poc4_poc12_poc13_reject_bivariate_sos_poles_bad_types_bool_and_huge_prime(self) -> None:
        x, y = ek.e_var("x"), ek.e_var("y")
        # PoC 4: bivariate SOS
        biv = ek.KnowledgeRecord(
            record_id="sol:biv",
            kind="SOLUTION",
            title="Bivariate SOS",
            assumptions=(),
            uses=(),
            statement={"opt_kind": "min", "x_star": "0", "opt_value": "0"},
            steps=(
                {
                    "rule": "GLOBAL_SOS_CERT",
                    "objective": ek.e_mul(ek.e_pow(x, 2), ek.e_pow(y, 2)),
                    "var": "x",
                    "x_star": "0",
                    "opt_kind": "min",
                    "opt_value": "0",
                    "sos_terms": [{"coeff": "1", "poly": ek.e_mul(x, y)}],
                },
            ),
        )
        with self.assertRaises(ek.EpistemicSecurityError):
            ek.verify_knowledge_base([biv])

        # PoC 12: zero denominator, missing vars in CONJUNCTION, non-dict target_probe in TWO_WORLDS_SPLIT
        for bad_step in (
            {
                "rule": "TWO_WORLDS_SPLIT",
                "world_1": {"a0": "0"},
                "world_2": {"a0": "0"},
                "catalog_probes": [ek.e_div(ek.e_const(1), ek.e_var("a0"))],
                "target_probe": ek.e_var("a0"),
                "expected_w1": "0",
                "expected_w2": "1",
            },
            {
                "rule": "TWO_WORLDS_SPLIT",
                "world_1": {"a0": "0"},
                "world_2": {"a0": "0"},
                "catalog_probes": [ek.e_var("a0")],
                "target_probe": {
                    "predicate": "CONJUNCTION",
                    "clauses": [{"lhs": ek.e_var("a1"), "rel": "eq", "rhs": ek.e_const(0)}],
                },
                "expected_w1": True,
                "expected_w2": False,
            },
            {
                "rule": "TWO_WORLDS_SPLIT",
                "world_1": {"a0": "0"},
                "world_2": {"a0": "0"},
                "catalog_probes": [ek.e_var("a0")],
                "target_probe": "not_a_dict",
                "expected_w1": "0",
                "expected_w2": "1",
            },
        ):
            rec = ek.KnowledgeRecord(
                record_id="thm:bad_tw",
                kind="THEOREM",
                title="Bad two worlds",
                assumptions=(),
                uses=(),
                statement={"w1": {"a0": "0"}, "w2": {"a0": "0"}},
                steps=(bad_step,),
            )
            with self.assertRaises(ek.EpistemicSecurityError):
                ek.verify_knowledge_base([rec])

        # PoC 13: non-list catalog_ids, bool proposed_cost=True, and huge prime DoS in SYMMETRIC_MULTISET_LB
        bloom_base = {
            "rule": "MEASUREMENT_OPTIMALITY_CERT",
            "mode": "SYMMETRIC_MULTISET_LB",
            "catalog_ids": ["c0"],
            "proposed_id": "p1",
            "proposed_cost": 1,
            "points_a": ["0", "1", "4", "10", "12", "17"],
            "points_b": ["0", "1", "8", "11", "13", "17"],
            "distinguishing_pair_index": 1,
            "distinguishing_prime": 7,
        }
        for mut in (
            {"catalog_ids": 123},
            {"proposed_cost": True},
            {"distinguishing_prime": 10_000_000_019},
        ):
            st = dict(bloom_base)
            st.update(mut)
            rec = ek.KnowledgeRecord(
                record_id="meas:bad",
                kind="MEASUREMENT_DESIGN",
                title="Bad meas",
                assumptions=(),
                uses=(),
                statement={"proposed_id": "p1", "proposed_cost": 1},
                steps=(st,),
            )
            with self.assertRaises(ek.EpistemicSecurityError):
                ek.verify_knowledge_base([rec])

    def test_kernel_zero_tensor_imports_and_zero_domain_hardcoding(self) -> None:
        import ast
        import pathlib

        kpath = pathlib.Path(__file__).resolve().parents[1] / "src" / "nagi_tkf" / "epistemic_kernel.py"
        src = kpath.read_text(encoding="utf-8")
        tree = ast.parse(src)
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    self.assertNotIn("tensor_", alias.name)
            elif isinstance(node, ast.ImportFrom):
                self.assertNotIn("tensor_", node.module or "")
                for alias in node.names:
                    self.assertNotIn("tensor_", alias.name)
        for forbidden in ("CW_4", "V_3", "strict_local_min_quad", "SYMMETRIC_MULTISET_BLOOM_LB"):
            self.assertNotIn(forbidden, src)

    def test_finite_hitting_set_cert_positive_and_hostile_attacks(self) -> None:
        # Positive: universe {0,1,2}, clauses {0,1},{1,2},{0,2} => exact min hitting set = 2
        clauses = [[0, 1], [1, 2], [0, 2]]
        # Refutation tree for max_size = 1: root clause 0 ({0,1}) -> branch 0 misses clause 1 ({1,2});
        # branch 1 misses clause 2 ({0,2})!
        rec_ok = ek.KnowledgeRecord(
            record_id="sol:k3_hit",
            kind="SOLUTION",
            title="Exact min hitting set = 2 for K3 triangle clauses",
            assumptions=(),
            uses=(),
            statement={"universe_size": 3, "hitting_set_size": 2, "min_hitting_set_exact": 2, "selected": [0, 1]},
            steps=(
                {
                    "rule": "FINITE_HITTING_SET_CERT",
                    "mode": "SUFFICIENCY",
                    "universe_size": 3,
                    "selected": [0, 1],
                    "clauses": clauses,
                },
                {
                    "rule": "FINITE_HITTING_SET_CERT",
                    "mode": "UNSAT_REFUTATION_TREE",
                    "universe_size": 3,
                    "max_size": 1,
                    "clauses": clauses,
                    "tree": [0, 1, 2],
                },
            ),
        )
        vkb = ek.verify_knowledge_base([rec_ok])
        self.assertIn("sol:k3_hit", vkb.records)

        # Hostile 1: truncated refutation tree
        for bad_tree in ([0, 1], [0, 1, 2, 0], [0, 0, 2]):
            bad_rec = ek.KnowledgeRecord(
                record_id="imp:bad_tree",
                kind="IMPOSSIBILITY",
                title="Bad tree",
                assumptions=(),
                uses=(),
                statement={"universe_size": 3, "max_size": 1, "infeasible": True},
                steps=(
                    {
                        "rule": "FINITE_HITTING_SET_CERT",
                        "mode": "UNSAT_REFUTATION_TREE",
                        "universe_size": 3,
                        "max_size": 1,
                        "clauses": clauses,
                        "tree": bad_tree,
                    },
                ),
            )
            with self.assertRaises(ek.EpistemicSecurityError):
                ek.verify_knowledge_base([bad_rec])

        # Hostile 2: mismatched clauses between SUFFICIENCY and UNSAT_REFUTATION_TREE (forgery attempt!)
        forged_opt = ek.KnowledgeRecord(
            record_id="sol:forged_opt",
            kind="SOLUTION",
            title="Forged optimality pairing unrelated clauses",
            assumptions=(),
            uses=(),
            statement={"universe_size": 3, "hitting_set_size": 2, "min_hitting_set_exact": 2},
            steps=(
                {
                    "rule": "FINITE_HITTING_SET_CERT",
                    "mode": "SUFFICIENCY",
                    "universe_size": 3,
                    "selected": [0, 1],
                    "clauses": [[0, 1]],
                },
                {
                    "rule": "FINITE_HITTING_SET_CERT",
                    "mode": "UNSAT_REFUTATION_TREE",
                    "universe_size": 3,
                    "max_size": 1,
                    "clauses": clauses,
                    "tree": [0, 1, 2],
                },
            ),
        )
        with self.assertRaises(ek.EpistemicSecurityError):
            ek.verify_knowledge_base([forged_opt])

        # Hostile 3: forged border-CP witness in TENSOR_NON_DEGEN_BRIDGE
        bad_bridge = ek.KnowledgeRecord(
            record_id="lem:bad_bridge",
            kind="LEMMA",
            title="Bogus tensor bridge",
            assumptions=(),
            uses=(),
            statement={"relation": "NON_DEGENERATION", "ub": 1, "lb": 3},
            steps=(
                {
                    "rule": "TENSOR_NON_DEGEN_BRIDGE",
                    "src_tensor": {"shape": [2, 2, 2], "entries": [[[0, 0, 0], "1"], [[1, 1, 1], "1"]]},
                    "src_border_cp": {
                        "error_degree": 0,
                        "terms": [{"scale_poly": ["1"], "factors": [[["1"], ["0"]], [["1"], ["0"]], [["1"], ["0"]]]}],
                    },
                    "dst_tensor": {"shape": [2, 2, 2], "entries": [[[0, 0, 0], "1"], [[1, 1, 1], "1"]]},
                    "src_border_ub": 1,
                    "dst_border_lb": 3,
                },
            ),
        )
        with self.assertRaises(ek.EpistemicSecurityError):
            ek.verify_knowledge_base([bad_bridge])

    def test_audit_regressions_dos_forgery_soundness_and_strict_types(self) -> None:
        # 1. BLOCKER-1: Exponential macro DAG blowup (k=10 -> 2^10 expansions) MUST be blocked by shared fuel!
        recs: list[ek.KnowledgeRecord] = [
            ek.KnowledgeRecord(
                record_id="opdef:f0",
                kind="OPERATOR_DEF",
                title="Base identity op",
                assumptions=(),
                uses=(),
                statement={"op_id": "op:f0"},
                steps=(),
                operator_def=ek.OperatorDef(op_id="op:f0", kind="MACRO_SCHEMA", params=("x",), body=ek.e_hole(0)),
            )
        ]
        for k in range(1, 10):
            prev = f"op:f{k - 1}"
            recs.append(
                ek.KnowledgeRecord(
                    record_id=f"opdef:f{k}",
                    kind="OPERATOR_DEF",
                    title=f"Doubling macro {k}",
                    assumptions=(),
                    uses=(f"opdef:f{k - 1}",),
                    statement={"op_id": f"op:f{k}"},
                    steps=(),
                    operator_def=ek.OperatorDef(
                        op_id=f"op:f{k}",
                        kind="MACRO_SCHEMA",
                        params=("x",),
                        body=ek.e_add(ek.e_call(prev, [ek.e_hole(0)]), ek.e_call(prev, [ek.e_hole(0)])),
                    ),
                )
            )
        recs.append(
            ek.KnowledgeRecord(
                record_id="thm:exp_bomb",
                kind="THEOREM",
                title="Exponential macro bomb",
                assumptions=(),
                uses=("opdef:f9",),
                statement={"lhs": ek.e_call("op:f9", [ek.e_const(1)]), "rhs": ek.e_const(512)},
                steps=({"rule": "POLY_EQ", "lhs": ek.e_call("op:f9", [ek.e_const(1)]), "rhs": ek.e_const(512)},),
            )
        )
        with self.assertRaises(ek.EpistemicSecurityError):
            ek.verify_knowledge_base(recs)

        # 1b. Direct self-recursion in MACRO_SCHEMA.body MUST be rejected!
        rec_self = ek.KnowledgeRecord(
            record_id="opdef:self_rec",
            kind="OPERATOR_DEF",
            title="Self recursive macro",
            assumptions=(),
            uses=(),
            statement={"op_id": "op:self_rec"},
            steps=(),
            operator_def=ek.OperatorDef(
                op_id="op:self_rec",
                kind="MACRO_SCHEMA",
                params=("x",),
                body=ek.e_call("op:self_rec", [ek.e_hole(0)]),
            ),
        )
        with self.assertRaises(ek.EpistemicSecurityError):
            ek.verify_knowledge_base([rec_self])

        # 2. BLOCKER-2: Exponential subst DAG blowup MUST be rejected by bounded subst_expr!
        e = ek.e_add(ek.e_var("x14"), ek.e_var("x14"))
        for i in range(14, 0, -1):
            e = ek.e_subst(e, f"x{i}", ek.e_add(ek.e_var(f"x{i - 1}"), ek.e_var(f"x{i - 1}")))
        e = ek.e_subst(e, "x0", ek.e_const(1))
        with self.assertRaises(ek.EpistemicSecurityError):
            ek.eval_expr_exact(e)

        # 3. BLOCKER-3: Free-variable collision in MACRO_SCHEMA.body MUST be rejected!
        with self.assertRaises(ek.EpistemicSecurityError):
            ek.OperatorDef.from_dict(
                {"op_id": "op:free_var_leak", "kind": "MACRO_SCHEMA", "params": ["F", "v"], "body": ek.e_var("LA")}
            )

        # 4. BLOCKER-4: d=3 kernel-direction adversary rejects cost-2 predicate forged as cost-3 AND rejects poles!
        pred_cost2 = {
            "predicate": "CONJUNCTION",
            "clauses": [
                {"lhs": ek.e_var("p1"), "rel": "eq", "rhs": ek.e_const(0)},
                {"lhs": ek.e_var("p2"), "rel": "gt", "rhs": ek.e_const(0)},
            ],
        }
        # On kernel branch u=(0, 0, u3), proportionality forces w1[p1]==w2[p1] and w1[p2]==w2[p2], so flipping fails!
        forged_d3 = ek.KnowledgeRecord(
            record_id="meas:forged_d3",
            kind="MEASUREMENT_DESIGN",
            title="Forged cost-3 LB on cost-2 predicate",
            assumptions=(),
            uses=(),
            statement={"proposed_id": "probe:p3", "proposed_cost": 3},
            steps=(
                {
                    "rule": "MEASUREMENT_OPTIMALITY_CERT",
                    "mode": "LINEAR_ADVERSARY_LB",
                    "catalog_ids": ["probe:p0"],
                    "proposed_id": "probe:p3",
                    "proposed_cost": 3,
                    "param_vars": ["p1", "p2", "p3"],
                    "kernel_vars": ["u1", "u2", "u3"],
                    "target_predicate": pred_cost2,
                    "probe_matrix": [["1", "0", "0"], ["0", "1", "0"], ["0", "0", "1"]],
                    "probe_matrix_inv": [["1", "0", "0"], ["0", "1", "0"], ["0", "0", "1"]],
                    "adversary_branches": [
                        {
                            "zero_vars": ["u1", "u2"],
                            "nonzero_vars": ["u3"],
                            "w1": {"p1": ek.e_const(0), "p2": ek.e_const(1), "p3": ek.e_const(0)},
                            "w2": {"p1": ek.e_const(0), "p2": ek.e_const(-1), "p3": ek.e_const(0)},
                            "violated_clause_index": 1,
                        },
                    ],
                },
            ),
        )
        with self.assertRaises(ek.EpistemicSecurityError):
            ek.verify_knowledge_base([forged_d3])

        # 5. MUST-FIX-2: Trailing newline in ident/var/rational and bool==int conclusion confusion MUST fail!
        for bad_id in ("ax:foo\n", "x\n"):
            with self.assertRaises(ek.EpistemicSecurityError):
                ek._check_ident(bad_id)
        with self.assertRaises(ek.EpistemicSecurityError):
            ek._check_var("x\n")
        with self.assertRaises(ek.EpistemicSecurityError):
            ek.parse_exact_rational("1/\n2")
        from nagi_tkf import core as tc
        self.assertIsNone(tc._SAFE_ART_NAME_RE.match("readme.txt\n"))
        bool_hit = ek.KnowledgeRecord(
            record_id="sol:bool_hit",
            kind="SOLUTION",
            title="Bool confused with int in hitting set",
            assumptions=(),
            uses=(),
            statement={"universe_size": 1, "hitting_set_size": 1, "selected": [False], "min_hitting_set_exact": True},
            steps=(
                {
                    "rule": "FINITE_HITTING_SET_CERT",
                    "mode": "SUFFICIENCY",
                    "universe_size": 1,
                    "selected": [0],
                    "clauses": [[0]],
                },
                {
                    "rule": "FINITE_HITTING_SET_CERT",
                    "mode": "UNSAT_REFUTATION_TREE",
                    "universe_size": 1,
                    "max_size": 0,
                    "clauses": [[0]],
                    "tree": [0],
                },
            ),
        )
        with self.assertRaises(ek.EpistemicSecurityError):
            ek.verify_knowledge_base([bool_hit])

        # 6. MUST-FIX-1 & N1: Malformed q_witness and literal __ext_h in LOCAL_EXTREMUM_CERT MUST raise EpistemicSecurityError!
        for bad_qw in ("not_an_expr", ek.e_add(ek.e_const(1), ek.e_var("__ext_h"))):
            bad_ext = ek.KnowledgeRecord(
                record_id="sol:bad_qw",
                kind="SOLUTION",
                title="Bad q_witness",
                assumptions=(),
                uses=(),
                statement={"opt_kind": "min", "x_star": "0", "opt_value": "0"},
                steps=(
                    {
                        "rule": "LOCAL_EXTREMUM_CERT",
                        "objective": ek.e_pow(ek.e_var("x"), 2),
                        "var": "x",
                        "x_star": "0",
                        "opt_kind": "min",
                        "opt_value": "0",
                        "even_order_k": 1,
                        "q_witness": bad_qw,
                    },
                ),
            )
            with self.assertRaises(ek.EpistemicSecurityError):
                ek.verify_knowledge_base([bad_ext])

        # 7. MUST-FIX-3: Zero/duplicate stencil offsets MUST be rejected!
        bad_stencil = ek.KnowledgeRecord(
            record_id="imp:dup_s",
            kind="IMPOSSIBILITY",
            title="Duplicate stencil",
            assumptions=(),
            uses=(),
            statement={"stencil_size": 3, "inexpressible": True},
            steps=(
                {
                    "rule": "INEXPRESSIBILITY_CERT",
                    "mode": "FINITE_STENCIL_INVARIANCE",
                    "base_generators": ["const", "var_x0", "eval_stencil"],
                    "x0": "0",
                    "stencil_offsets": ["1", "1"],
                    "witness_f1": ek.e_const(0),
                    "witness_f2": ek.e_mul(ek.e_var("x"), ek.e_sub(ek.e_var("x"), ek.e_const(1))),
                    "var": "x",
                },
            ),
        )
        with self.assertRaises(ek.EpistemicSecurityError):
            ek.verify_knowledge_base([bad_stencil])

        # 8. Recheck MUST-FIX-1: Deep 60-macro x depth-27 chain (1,620 logical frames) MUST pass iteratively without RecursionError!
        def _wrap_pow1(inner: ek.Expr, layers: int) -> ek.Expr:
            cur = inner
            for _ in range(layers):
                cur = ek.e_pow(cur, 1)
            return cur

        deep_recs: list[ek.KnowledgeRecord] = [
            ek.KnowledgeRecord(
                record_id="opdef:r0",
                kind="OPERATOR_DEF",
                title="Base identity op",
                assumptions=(),
                uses=(),
                statement={"op_id": "op:r0"},
                steps=(),
                operator_def=ek.OperatorDef(op_id="op:r0", kind="MACRO_SCHEMA", params=("x",), body=_wrap_pow1(ek.e_hole(0), 25)),
            )
        ]
        for k in range(1, 60):
            deep_recs.append(
                ek.KnowledgeRecord(
                    record_id=f"opdef:r{k}",
                    kind="OPERATOR_DEF",
                    title=f"Deep chain {k}",
                    assumptions=(),
                    uses=(f"opdef:r{k - 1}",),
                    statement={"op_id": f"op:r{k}"},
                    steps=(),
                    operator_def=ek.OperatorDef(
                        op_id=f"op:r{k}",
                        kind="MACRO_SCHEMA",
                        params=("x",),
                        body=_wrap_pow1(ek.e_call(f"op:r{k - 1}", [ek.e_hole(0)]), 25),
                    ),
                )
            )
        deep_recs.append(
            ek.KnowledgeRecord(
                record_id="lem:deep_ok",
                kind="LEMMA",
                title="Deep iterative macro chain passes cleanly",
                assumptions=(),
                uses=("opdef:r59",),
                statement={"lhs": ek.e_call("op:r59", [ek.e_const(7)]), "rhs": ek.e_const(7)},
                steps=({"rule": "POLY_EQ", "lhs": ek.e_call("op:r59", [ek.e_const(7)]), "rhs": ek.e_const(7)},),
            )
        )
        vkb_deep = ek.verify_knowledge_base(deep_recs)
        self.assertIn("lem:deep_ok", vkb_deep.records)

        # 9. Recheck MUST-FIX-2: IMPOSSIBILITY shadowing (stencil + unproved hitting-set/koszul or stray universe_size) MUST fail!
        for bad_imp_stmt in (
            {
                "stencil_size": 1,
                "inexpressible": True,
                "universe_size": 64,
                "max_size": 63,
                "infeasible": True,
            },
            {
                "stencil_size": 1,
                "inexpressible": True,
                "universe_size": 999,
            },
        ):
            shadowed_imp = ek.KnowledgeRecord(
                record_id="imp:shadowed",
                kind="IMPOSSIBILITY",
                title="Shadowed impossibility",
                assumptions=(),
                uses=(),
                statement=bad_imp_stmt,
                steps=(
                    {
                        "rule": "INEXPRESSIBILITY_CERT",
                        "mode": "FINITE_STENCIL_INVARIANCE",
                        "base_generators": ["const", "var_x0", "eval_stencil"],
                        "x0": "0",
                        "stencil_offsets": [],
                        "witness_f1": ek.e_const(0),
                        "witness_f2": ek.e_var("x"),
                        "var": "x",
                    },
                ),
            )
            with self.assertRaises(ek.EpistemicSecurityError):
                ek.verify_knowledge_base([shadowed_imp])

        # 10. Recheck SHOULD-FIX-1: 10**4300 boundary raises EpistemicSecurityError (NOT uncaught ValueError)!
        with self.assertRaises(ek.EpistemicSecurityError):
            ek._assert_no_floats(10 ** 4300, "boundary_test")

    def test_formal_2jet_rejects_six_point_stencil_centered_pade_and_pole_attacks(self) -> None:
        """Soundness regression: non-local finite stencils and pole-cancellation tricks MUST be rejected."""
        h = ek.e_var("h")
        f_at = lambda shift: ek.e_subst(ek.e_hole(0), "__param_1", ek.e_add(ek.e_hole(1), shift))
        f_sub = lambda shift: ek.e_subst(ek.e_hole(0), "__param_1", ek.e_sub(ek.e_hole(1), shift))
        sym_diff = lambda j: ek.e_sub(f_at(ek.e_const(j)), f_sub(ek.e_const(j)))

        # 1. 6-point central finite-difference stencil T(F) = 3/4 B1 - 3/20 B2 + 1/60 B3
        # Exact on all polynomials of deg <= 6, FALSE on x^7 (T(x^7) = 7x^6 + 36 != 7x^6)!
        six_pt_body = ek.e_add(
            ek.e_add(
                ek.e_mul(ek.e_const(Fraction(3, 4)), sym_diff(1)),
                ek.e_mul(ek.e_const(Fraction(-3, 20)), sym_diff(2)),
            ),
            ek.e_mul(ek.e_const(Fraction(1, 60)), sym_diff(3)),
        )
        op_six = ek.OperatorDef(op_id="op:six_point", kind="MACRO_SCHEMA", params=("F", "v"), body=six_pt_body)
        # Direct concrete laws const/id are genuinely true for op:six_point
        ek._verify_affine_law_proof_step(
            {"rule": "AFFINE_LAW_PROOF", "op_id": "op:six_point", "law_kind": "const", "claimed_rhs": ek.e_const(0)},
            {"op:six_point": op_six},
        )
        ek._verify_affine_law_proof_step(
            {"rule": "AFFINE_LAW_PROOF", "op_id": "op:six_point", "law_kind": "id", "claimed_rhs": ek.e_const(1)},
            {"op:six_point": op_six},
        )
        # ALL 7 universal function-space laws MUST be rejected!
        for lk, rhs in (
            ("local_linear_approx", ek.e_var("LA")),
            ("add", ek.e_add(ek.e_var("LA"), ek.e_var("LB"))),
            ("sub", ek.e_sub(ek.e_var("LA"), ek.e_var("LB"))),
            ("scale", ek.e_mul(ek.e_var("C0"), ek.e_var("LA"))),
            ("mul", ek.e_add(ek.e_mul(ek.e_var("LA"), ek.e_var("B0")), ek.e_mul(ek.e_var("A0"), ek.e_var("LB")))),
            ("div", ek.e_div(ek.e_sub(ek.e_mul(ek.e_var("LA"), ek.e_var("B0")), ek.e_mul(ek.e_var("A0"), ek.e_var("LB"))), ek.e_pow(ek.e_var("B0"), 2))),
            ("chain", ek.e_mul(ek.e_var("LF"), ek.e_var("LG"))),
        ):
            with self.assertRaises(ek.EpistemicSecurityError, msg=f"six_point must fail {lk}"):
                ek._verify_affine_law_proof_step(
                    {"rule": "AFFINE_LAW_PROOF", "op_id": "op:six_point", "law_kind": lk, "claimed_rhs": rhs},
                    {"op:six_point": op_six},
                )

        # DUAL_EXTENSION_SOUNDNESS with op:six_point MUST also fail!
        op_dual = ek.OperatorDef(
            op_id="op:dual_test",
            kind="ALGEBRA_EXTENSION",
            params=("F", "v"),
            extension_spec={"extension_kind": "DUAL_RING_Q_EPS2"},
        )
        with self.assertRaises(ek.EpistemicSecurityError):
            ek._verify_dual_extension_soundness_step(
                {
                    "rule": "DUAL_EXTENSION_SOUNDNESS",
                    "extension_op_id": "op:dual_test",
                    "reference_macro_op_id": "op:six_point",
                    "generators": ["const", "var", "add", "sub", "mul", "div", "pow"],
                },
                {"op:dual_test": op_dual, "op:six_point": op_six},
            )

        # 2. Centered difference F(x+1/2) - F(x-1/2) (exact on deg <= 2, FALSE on x^3!)
        centered_body = ek.e_sub(f_at(ek.e_const(Fraction(1, 2))), f_sub(ek.e_const(Fraction(1, 2))))
        op_cen = ek.OperatorDef(op_id="op:centered", kind="MACRO_SCHEMA", params=("F", "v"), body=centered_body)
        for lk, rhs in (
            ("local_linear_approx", ek.e_var("LA")),
            ("add", ek.e_add(ek.e_var("LA"), ek.e_var("LB"))),
        ):
            with self.assertRaises(ek.EpistemicSecurityError):
                ek._verify_affine_law_proof_step(
                    {"rule": "AFFINE_LAW_PROOF", "op_id": "op:centered", "law_kind": lk, "claimed_rhs": rhs},
                    {"op:centered": op_cen},
                )

        # 3. Hidden non-local pole inside limit: lim(h->0) ((F(x+h)-F(x))/h + h * F(x+1))
        fwd_q = ek.e_div(ek.e_sub(f_at(h), ek.e_hole(0)), h)
        hidden_pole_body = ek.e_lim("h", ek.e_const(0), ek.e_add(fwd_q, ek.e_mul(h, f_at(ek.e_const(1)))))
        op_hp = ek.OperatorDef(op_id="op:hidden_pole", kind="MACRO_SCHEMA", params=("F", "v"), body=hidden_pole_body)
        with self.assertRaises(ek.EpistemicSecurityError):
            ek._verify_affine_law_proof_step(
                {"rule": "AFFINE_LAW_PROOF", "op_id": "op:hidden_pole", "law_kind": "local_linear_approx", "claimed_rhs": ek.e_var("LA")},
                {"op:hidden_pole": op_hp},
            )

        # 4. Remainder-pole cancellation attack: lim(h->0) ((F(x+h)-F(x))/h + h / (rem_probe - 5))
        rem_probe = ek.e_div(
            ek.e_sub(
                ek.e_div(ek.e_sub(f_at(h), ek.e_hole(0)), h),
                ek.e_div(ek.e_sub(f_at(ek.e_mul(ek.e_const(2), h)), ek.e_hole(0)), ek.e_mul(ek.e_const(2), h)),
            ),
            h,
        )
        pole_cancel_body = ek.e_lim(
            "h",
            ek.e_const(0),
            ek.e_add(fwd_q, ek.e_div(h, ek.e_sub(rem_probe, ek.e_const(5)))),
        )
        op_pc = ek.OperatorDef(op_id="op:pole_cancel", kind="MACRO_SCHEMA", params=("F", "v"), body=pole_cancel_body)
        with self.assertRaises(ek.EpistemicSecurityError):
            ek._verify_affine_law_proof_step(
                {"rule": "AFFINE_LAW_PROOF", "op_id": "op:pole_cancel", "law_kind": "local_linear_approx", "claimed_rhs": ek.e_var("LA")},
                {"op:pole_cancel": op_pc},
            )

        # 5. Zero-numerator pole erasure attack: lim(h->0) ((F(x+h)-F(x))/h + 0 / (rem_probe - 5))
        zero_erasure_body = ek.e_lim(
            "h",
            ek.e_const(0),
            ek.e_add(fwd_q, ek.e_div(ek.e_const(0), ek.e_sub(rem_probe, ek.e_const(5)))),
        )
        op_ze = ek.OperatorDef(op_id="op:zero_erase", kind="MACRO_SCHEMA", params=("F", "v"), body=zero_erasure_body)
        with self.assertRaises(ek.EpistemicSecurityError):
            ek._verify_affine_law_proof_step(
                {"rule": "AFFINE_LAW_PROOF", "op_id": "op:zero_erase", "law_kind": "local_linear_approx", "claimed_rhs": ek.e_var("LA")},
                {"op:zero_erase": op_ze},
            )

        # 6. Nested F(F(x)) and lim target depending on F(x) MUST be rejected
        nested_f = ek.e_subst(ek.e_hole(0), "__param_1", ek.e_hole(0))
        op_nf = ek.OperatorDef(op_id="op:nested_f", kind="MACRO_SCHEMA", params=("F", "v"), body=nested_f)
        with self.assertRaises(ek.EpistemicSecurityError):
            ek._eval_formal_2jet_operator(op_nf, {"op:nested_f": op_nf})

        lim_tgt_f = ek.e_lim("h", ek.e_hole(0), ek.e_const(0))
        op_ltf = ek.OperatorDef(op_id="op:lim_tgt_f", kind="MACRO_SCHEMA", params=("F", "v"), body=lim_tgt_f)
        with self.assertRaises(ek.EpistemicSecurityError):
            ek._eval_formal_2jet_operator(op_ltf, {"op:lim_tgt_f": op_ltf})

    def test_formal_2jet_accepts_all_valid_local_limit_derivatives_and_curvature(self) -> None:
        """Positive check: forward, backward, central, 4th-order, and lim(h->x) derivatives + F'' all pass."""
        h = ek.e_var("h")
        f_at = lambda arg: ek.e_subst(ek.e_hole(0), "__param_1", arg)
        v = ek.e_hole(1)

        valid_first_order = {
            "op:fwd": ek.e_lim("h", ek.e_const(0), ek.e_div(ek.e_sub(f_at(ek.e_add(v, h)), ek.e_hole(0)), h)),
            "op:bwd": ek.e_lim("h", ek.e_const(0), ek.e_div(ek.e_sub(ek.e_hole(0), f_at(ek.e_sub(v, h))), h)),
            "op:cen": ek.e_lim(
                "h",
                ek.e_const(0),
                ek.e_div(ek.e_sub(f_at(ek.e_add(v, h)), f_at(ek.e_sub(v, h))), ek.e_mul(ek.e_const(2), h)),
            ),
            "op:rich4": ek.e_lim(
                "h",
                ek.e_const(0),
                ek.e_div(
                    ek.e_add(
                        ek.e_sub(
                            ek.e_sub(
                                ek.e_mul(ek.e_const(-1), f_at(ek.e_add(v, ek.e_mul(ek.e_const(2), h)))),
                                ek.e_mul(ek.e_const(8), f_at(ek.e_sub(v, h))),
                            ),
                            ek.e_mul(ek.e_const(-8), f_at(ek.e_add(v, h))),
                        ),
                        f_at(ek.e_sub(v, ek.e_mul(ek.e_const(2), h))),
                    ),
                    ek.e_mul(ek.e_const(12), h),
                ),
            ),
            "op:lim_to_x": ek.e_lim("h", v, ek.e_div(ek.e_sub(f_at(h), ek.e_hole(0)), ek.e_sub(h, v))),
        }
        mul_rhs = ek.e_add(ek.e_mul(ek.e_var("LA"), ek.e_var("B0")), ek.e_mul(ek.e_var("A0"), ek.e_var("LB")))
        for oid, body in valid_first_order.items():
            opd = ek.OperatorDef(op_id=oid, kind="MACRO_SCHEMA", params=("F", "v"), body=body)
            ek._verify_affine_law_proof_step(
                {"rule": "AFFINE_LAW_PROOF", "op_id": oid, "law_kind": "local_linear_approx", "claimed_rhs": ek.e_var("LA")},
                {oid: opd},
            )
            ek._verify_affine_law_proof_step(
                {"rule": "AFFINE_LAW_PROOF", "op_id": oid, "law_kind": "mul", "claimed_rhs": mul_rhs},
                {oid: opd},
            )

        # Second-order central curvature lim(h->0) (F(v+h) - 2F(v) + F(v-h))/h^2 certifies 2*RA universally
        curv_body = ek.e_lim(
            "h",
            ek.e_const(0),
            ek.e_div(
                ek.e_add(
                    ek.e_sub(f_at(ek.e_add(v, h)), ek.e_mul(ek.e_const(2), ek.e_hole(0))),
                    f_at(ek.e_sub(v, h)),
                ),
                ek.e_pow(h, 2),
            ),
        )
        op_curv = ek.OperatorDef(op_id="op:curv2", kind="MACRO_SCHEMA", params=("F", "v"), body=curv_body)
        ek._verify_affine_law_proof_step(
            {
                "rule": "AFFINE_LAW_PROOF",
                "op_id": "op:curv2",
                "law_kind": "local_linear_approx",
                "claimed_rhs": ek.e_mul(ek.e_const(2), ek.e_var("RA")),
            },
            {"op:curv2": op_curv},
        )


if __name__ == "__main__":
    unittest.main()
