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
        for bad in (1.5, float("nan"), float("inf"), True, False, "1.5", "1e3"):
            with self.assertRaises(ek.EpistemicSecurityError):
                ek.parse_exact_rational(bad)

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

        # PoC 12: zero denominator, missing a1/a2, non-dict target_probe in TWO_WORLDS_SPLIT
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
                "target_probe": {"predicate": "strict_local_min_quad"},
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

        # PoC 13: non-list catalog_ids, bool proposed_cost=True, and huge prime DoS in Bloom LB
        bloom_base = {
            "rule": "MEASUREMENT_OPTIMALITY_CERT",
            "mode": "SYMMETRIC_MULTISET_BLOOM_LB",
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


if __name__ == "__main__":
    unittest.main()
