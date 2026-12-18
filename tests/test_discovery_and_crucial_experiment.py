"""Tests for Milestones 1-4, Anti-Cheating Isolation, and the Crucial Derivative Experiment."""

from __future__ import annotations

import ast
import pathlib
import unittest

from nagi_tkf import crucial_experiment as ce
from nagi_tkf import discovery_engine as de
from nagi_tkf import epistemic_kernel as ek
from nagi_tkf import hidden_eval_suite as hs


REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]


class TestAntiCheatIsolation(unittest.TestCase):
    def test_discovery_engine_never_imports_hidden_suite(self) -> None:
        src_path = REPO_ROOT / "src" / "nagi_tkf" / "discovery_engine.py"
        tree = ast.parse(src_path.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    self.assertNotIn("hidden_eval_suite", alias.name)
                    self.assertNotIn("crucial_experiment", alias.name)
            elif isinstance(node, ast.ImportFrom):
                mod = node.module or ""
                self.assertNotIn("hidden_eval_suite", mod)
                self.assertNotIn("crucial_experiment", mod)
                for alias in node.names:
                    self.assertNotIn("hidden_eval_suite", alias.name)
                    self.assertNotIn("crucial_experiment", alias.name)

    def test_concept_and_law_discovery_contain_no_hardcoded_calculus_names(self) -> None:
        src_text = (REPO_ROOT / "src" / "nagi_tkf" / "discovery_engine.py").read_text(encoding="utf-8")
        tree = ast.parse(src_text)
        forbidden = ("derivative", "differentiate", "leibniz", "extremum", "optimization", "opt_kind")
        for node in tree.body:
            if isinstance(node, ast.FunctionDef) and node.name in (
                "anti_unify_exprs",
                "extract_higher_order_operator",
                "discover_operator_laws",
                "run_phase1_concept_discovery",
                "algebraic_contact_linear_coeff",
                "decode_contact_tree_to_expr",
                "synthesize_operator_from_contact_spec",
                "run_ab_initio_concept_discovery",
            ):
                fn_src = ast.get_source_segment(src_text, node) or ""
                lower = fn_src.lower()
                for tok in forbidden:
                    self.assertNotIn(tok, lower, f"forbidden token {tok!r} found in {node.name}")

    def test_generality_on_non_derivative_operators(self) -> None:
        u, t, h = ek.e_var("u"), ek.e_var("t"), ek.e_var("h")
        # 1. Symmetric midpoint average (F(v+1) + F(v-1))/2 (NOT a derivation!)
        avg = lambda f, v: ek.e_div(
            ek.e_add(
                ek.subst_expr(f, v, ek.e_add(ek.e_var(v), ek.e_const(1))),
                ek.subst_expr(f, v, ek.e_sub(ek.e_var(v), ek.e_const(1))),
            ),
            ek.e_const(2),
        )
        op_avg, _ = de.extract_higher_order_operator(
            [avg(ek.e_pow(u, 2), "u"), avg(ek.e_add(ek.e_pow(t, 3), t), "t")]
        )
        laws_avg = de.discover_operator_laws(op_avg, "opdef:avg")
        by_kind = {str(l.statement["law_kind"]): l for l in laws_avg}
        self.assertIn("const", by_kind)
        self.assertTrue(ek.eval_expr_exact(by_kind["const"].statement["rhs"]).equals(ek.RatFunc.var("C0")))
        # Must NOT hallucinate a Leibniz product rule for midpoint average!
        self.assertNotIn("mul", by_kind)

        # Verify PoC 9 (MUST-FIX #1): _apply_proven_concept_laws executes actual proven ASTs (NOT hardcoded derivative rules!)
        lm_avg = hs.extract_proven_law_map(laws_avg)
        self.assertEqual(
            hs._apply_proven_concept_laws(ek.e_const(7), "x", lm_avg, ek.ComputeBudget(100)),
            ek.e_const(7),
        )
        self.assertEqual(
            hs._apply_proven_concept_laws(ek.e_var("x"), "x", lm_avg, ek.ComputeBudget(100)),
            ek.e_var("x"),
        )
        with self.assertRaises(ek.EpistemicSecurityError):
            hs._apply_proven_concept_laws(ek.e_mul(ek.e_var("x"), ek.e_var("x")), "x", lm_avg, ek.ComputeBudget(100))

        # 2. Second-order central curvature lim_{h->0} (F(v+h) - 2F(v) + F(v-h))/h^2
        curv = lambda f, v: ek.e_lim(
            "h",
            ek.e_const(0),
            ek.e_div(
                ek.e_add(
                    ek.e_sub(ek.subst_expr(f, v, ek.e_add(ek.e_var(v), h)), ek.e_mul(ek.e_const(2), f)),
                    ek.subst_expr(f, v, ek.e_sub(ek.e_var(v), h)),
                ),
                ek.e_pow(h, 2),
            ),
        )
        op_curv, _ = de.extract_higher_order_operator(
            [curv(ek.e_pow(u, 3), "u"), curv(ek.e_add(ek.e_pow(t, 4), ek.e_pow(t, 2)), "t")]
        )
        laws_curv = de.discover_operator_laws(op_curv, "opdef:curv")
        c_by_kind = {str(l.statement["law_kind"]): l for l in laws_curv}
        self.assertTrue(
            ek.eval_expr_exact(c_by_kind["local_linear_approx"].statement["rhs"]).equals(
                ek.RatFunc.const(2).mul(ek.RatFunc.var("RA"))
            )
        )


class TestFourMilestonesAndCrucialExperiment(unittest.TestCase):
    def test_milestone_1_missing_theorem(self) -> None:
        m1 = de.run_milestone1_missing_theorem()
        self.assertTrue(m1["verified"])
        self.assertEqual(
            m1["discovered_lemmas"],
            ["lem:m1_bilinear_shift_quotient", "lem:m1_tensor_rank_gap_bridge"],
        )
        self.assertEqual(len(m1["solved_targets"]), 2)

    def test_milestone_2_missing_question_and_optimality(self) -> None:
        m2 = de.run_milestone2_missing_question()
        self.assertTrue(m2["verified"])
        self.assertEqual(m2["linear_optimal_cost"], 2)
        self.assertEqual(m2["bloom_optimal_cost"], 1)
        self.assertEqual(m2["bloom_sep_prime"], 7)

    def test_milestone_3_mdl_compression_with_overhead(self) -> None:
        pkg = de.run_phase1_concept_discovery()
        self.assertEqual(len(pkg.discovered_law_kinds), 10)
        mdl = hs.run_hidden_mdl_compression_benchmark(pkg)
        self.assertTrue(mdl["baseline_verified"])
        self.assertTrue(mdl["concept_verified"])
        self.assertTrue(mdl["strict_compression_achieved"])
        self.assertGreater(mdl["net_mdl_savings"], 0)
        self.assertLess(mdl["concept_total_mdl_including_overhead"], mdl["baseline_total_mdl"])

    def test_milestone_4_inexpressibility_and_algebra_extension(self) -> None:
        pkg = de.run_phase1_concept_discovery()
        m4 = de.run_milestone4_algebra_extension(pkg)
        self.assertTrue(m4["verified"])
        self.assertEqual(len(m4["inexpressibility_proofs"]), 3)
        self.assertEqual(m4["new_algebra_extensions"], ["op:dual_ring_ext", "op:border_apolarity_111"])

    def test_proof_repair_and_hitting_set_minimality(self) -> None:
        rep = de.run_proof_repair_minimality_case()
        self.assertTrue(rep["verified"])
        self.assertEqual(rep["m4_exact_min"], 5)
        self.assertGreater(rep["m4_refutation_nodes"], 0)
        self.assertLessEqual(rep["m4_refutation_nodes"], 128)
        self.assertEqual(rep["m6_design_size"], 10)
        self.assertEqual(rep["m6_minimal_clauses"], 975)

    def test_a3_axioms_epistemic_verification(self) -> None:
        a3 = de.run_a3_axioms_verification_case()
        self.assertTrue(a3["verified"])
        self.assertEqual(len(a3["verified_lemmas"]), 4)
        self.assertEqual(a3["open_obligations"], ["obl:a3_prokhorov_global_existence"])

    def test_crucial_experiment_end_to_end_budget_advantage(self) -> None:
        base_path = REPO_ROOT / "examples" / "nagi-tkf-discoveries.ntkf"
        res = ce.run_full_epistemic_suite(base_path, out_path=None)
        self.assertTrue(res["milestone_1"]["verified"])
        self.assertTrue(res["milestone_2"]["verified"])
        self.assertTrue(res["milestone_3_mdl"]["strict_compression_achieved"])
        self.assertTrue(res["milestone_4"]["verified"])

        sweep = {row["budget"]: row for row in res["crucial_experiment"]["budget_sweep"]}
        # Realistic crossover: tie on trivial tasks at B=150, strict advantage at B=400, 1000, 2500
        self.assertGreaterEqual(sweep[150]["concept_verified"], sweep[150]["baseline_verified"])
        for b in (400, 1000, 2500):
            self.assertGreater(sweep[b]["concept_verified"], sweep[b]["baseline_verified"])
        # At B=1000, frozen concept solves 16/16; at B=6000, fair baseline also solves 16/16 (at >3.5x ops)
        self.assertEqual(sweep[1000]["concept_verified"], 16)
        self.assertEqual(sweep[6000]["baseline_verified"], 16)
        self.assertEqual(sweep[6000]["concept_verified"], 16)
        self.assertGreater(sweep[6000]["baseline_total_ops"], 3 * sweep[6000]["concept_total_ops"])

    def test_external_transfer_task_17_product_of_powers(self) -> None:
        """Out-of-distribution transfer check: maximize x^4 * (13 - x)^3 on (0, 13) -> x* = 52/7."""
        from nagi_tkf import core, hidden_eval_suite as hs

        frozen_pkg = de.run_phase1_concept_discovery()
        x = ek.e_var("x")
        task17 = hs.HiddenOptimizationTask(
            task_id="opt:17",
            tier="composite",
            description="Maximize product of powers x^4 * (13 - x)^3 on 0 < x < 13",
            objective=ek.e_mul(ek.e_pow(x, 4), ek.e_pow(ek.e_sub(ek.e_const(13), x), 3)),
            var_name="x",
            opt_kind="max",
            domain_constraints=({"rel": "gt", "bound": "0"}, {"rel": "lt", "bound": "13"}),
        )
        base_out = hs.solve_hidden_task(task17, budget_limit=1000, frozen_pkg=None)
        conc_out = hs.solve_hidden_task(task17, budget_limit=1000, frozen_pkg=frozen_pkg)
        self.assertTrue(base_out.verified)
        self.assertTrue(conc_out.verified)
        self.assertEqual(conc_out.x_star, "52/7")
        self.assertEqual(conc_out.opt_value, "433717749504/823543")
        self.assertEqual(base_out.x_star, conc_out.x_star)
        self.assertEqual(base_out.opt_value, conc_out.opt_value)
        self.assertGreater(base_out.budget_used, 3 * conc_out.budget_used)
        assert conc_out.record is not None

        # Verify independently inside a sealed native 20-section v1-rc1 container with pinned BOOT
        base_ntkf = (REPO_ROOT / "examples" / "nagi-npt-cqa.ntkf").read_bytes()
        sealed = core.with_epistemic_payload(base_ntkf, (*frozen_pkg.records, conc_out.record), embed_boot=True)
        decoded = core.decode_tkf(sealed)
        self.assertTrue(decoded.embed_boot)
        self.assertEqual(core.encode_tkf(decoded), sealed)
        assert decoded.verified_kb is not None
        self.assertIn(conc_out.record.record_id, decoded.verified_kb.records)

    def test_stage1a_contact_synthesis_ab_initio_and_100_holdout_identities(self) -> None:
        """Stage 1A synthesizes the difference quotient from pure 2nd-order polynomial contact (zero templates)."""
        import random

        # 1. Generality check: on 1st-order evaluation targets P(a), synthesis recovers F(x) WITHOUT a limit!
        eval_targets = []
        for poly, pt in de.DEFAULT_CONTACT_SAMPLES:
            val = sum(c * (pt ** i) for i, c in enumerate(poly))
            eval_targets.append((poly, pt, val))
        eval_synth = de.synthesize_operator_from_contact_spec(targets=eval_targets)
        assert eval_synth.chosen is not None
        self.assertFalse(eval_synth.chosen.uses_limit)
        self.assertEqual(eval_synth.chosen.expression, "F(x)")

        # 2. Ab-initio 2nd-order contact synthesis -> Phase 1B anti-unification + universal 2-jet laws
        synth, ab_pkg = de.run_ab_initio_concept_discovery()
        self.assertEqual(synth.tested_count, 851544)
        self.assertEqual(synth.without_limit_count, 107928)
        self.assertEqual(synth.surviving_without_limit, 0)
        self.assertEqual(len(synth.survivors), 6)
        assert synth.chosen is not None
        self.assertTrue(synth.chosen.uses_limit)
        self.assertEqual(synth.chosen.expression, "lim(h->0) ((F((x+h))-F(x))/h)")

        # Exact bit-for-bit structural identity with the positive control operator and all 10 universal laws
        control = de.run_phase1_concept_discovery()
        self.assertEqual(ab_pkg.op_def.structural_sha256(), control.op_def.structural_sha256())
        self.assertEqual(ab_pkg.op_def.op_id, "op:c_e401448e")
        self.assertEqual(len(ab_pkg.discovered_law_kinds), 10)

        # 3. 100 fresh holdout rational/polynomial exact identities (50 deg 5-10 polynomials + 50 rationals)
        x = ek.e_var("x")

        def _poly_expr(coeffs: list[int]) -> ek.Expr:
            acc = ek.e_const(coeffs[0])
            for i, c in enumerate(coeffs[1:], 1):
                if c:
                    acc = ek.e_add(acc, ek.e_mul(ek.e_const(c), ek.e_pow(x, i)))
            return acc

        def _ref_slope_poly(coeffs: list[int]) -> ek.Expr:
            return _poly_expr([i * c for i, c in enumerate(coeffs) if i])

        rng = random.Random(73129)
        op_map = {ab_pkg.op_def.op_id: ab_pkg.op_def}
        for i in range(100):
            a_c = [rng.randint(-6, 6) for _ in range(5 + (i % 6))] + [rng.choice([-3, -2, -1, 1, 2, 3])]
            f_expr, ref_expr = _poly_expr(a_c), _ref_slope_poly(a_c)
            if i >= 50:
                b_c = [rng.randint(-6, 6) for _ in range(1 + (i % 4))] + [rng.choice([-3, -2, -1, 1, 2, 3])]
                g_expr, dg_expr = _poly_expr(b_c), _ref_slope_poly(b_c)
                ref_expr = ek.e_div(
                    ek.e_sub(ek.e_mul(ref_expr, g_expr), ek.e_mul(f_expr, dg_expr)),
                    ek.e_pow(g_expr, 2),
                )
                f_expr = ek.e_div(f_expr, g_expr)
            actual = ek.eval_expr_exact(ek.e_call(ab_pkg.op_def.op_id, [f_expr, x]), op_map)
            self.assertTrue(actual.equals(ek.eval_expr_exact(ref_expr)), f"holdout {i} mismatch")

    def test_six_point_and_centered_stencils_never_receive_universal_laws_in_phase1(self) -> None:
        """Regression from external audit: non-local 6-point & centered stencils admit ONLY const/id."""
        from fractions import Fraction

        raw_curves = de.build_visible_raw_curves()

        def _sym_diff(f: ek.Expr, v: str, d: Fraction) -> ek.Expr:
            vx = ek.e_var(v)
            return ek.e_sub(
                ek.subst_expr(f, v, ek.e_add(vx, ek.e_const(d))),
                ek.subst_expr(f, v, ek.e_sub(vx, ek.e_const(d))),
            )

        six_tasks = []
        cen_tasks = []
        for tid, fam, desc, curve, vname in raw_curves:
            s_expr = ek.e_add(
                ek.e_add(
                    ek.e_mul(ek.e_const(Fraction(3, 4)), _sym_diff(curve, vname, Fraction(1))),
                    ek.e_mul(ek.e_const(Fraction(-3, 20)), _sym_diff(curve, vname, Fraction(2))),
                ),
                ek.e_mul(ek.e_const(Fraction(1, 60)), _sym_diff(curve, vname, Fraction(3))),
            )
            six_tasks.append(de.VisibleTask(tid, fam, desc, s_expr, vname))
            cen_tasks.append(de.VisibleTask(tid, fam, desc, _sym_diff(curve, vname, Fraction(1, 2)), vname))

        six_pkg = de.run_phase1_concept_discovery(visible_tasks=six_tasks)
        self.assertEqual(six_pkg.discovered_law_kinds, ("const", "id"))
        cen_pkg = de.run_phase1_concept_discovery(visible_tasks=cen_tasks)
        self.assertEqual(cen_pkg.discovered_law_kinds, ("const", "id"))

        # Audit hardening: decode_contact_tree_to_expr rejects free-var capture, unbound 'h', malformed trees, and bools
        tree_fwd = ("/", ("-", ("F", ("+", "x", "h")), ("F", "x")), "h")
        with self.assertRaises(ek.EpistemicSecurityError):
            de.decode_contact_tree_to_expr(tree_fwd, True, "x", ek.e_mul(ek.e_var("x"), ek.e_var("h")), limit_var="h")
        with self.assertRaises(ek.EpistemicSecurityError):
            de.decode_contact_tree_to_expr("h", False, "x", ek.e_var("x"))
        for bad_tree in (123, (), ("F",), ("+", "x"), ("F", "x", "1")):
            with self.assertRaises(ek.EpistemicSecurityError):
                de.decode_contact_tree_to_expr(bad_tree, False, "x", ek.e_var("x"))
        with self.assertRaises(ek.EpistemicSecurityError):
            de._poly_monic_remainder((1, 2), (0, True))


if __name__ == "__main__":
    unittest.main()
