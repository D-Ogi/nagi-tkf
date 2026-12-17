"""Adversarial mathematical, security, algebraic-law, and real-.ntkf tests for NAGI-TKF L2/L3."""

from __future__ import annotations

import dataclasses
import pathlib
import random
import sys
import unittest
from fractions import Fraction

_REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_REPO_ROOT / "src"))

from nagi_tkf import algebra as alg  # noqa: E402
from nagi_tkf import algebra_bridge as ab  # noqa: E402
from nagi_tkf import core as tc  # noqa: E402


def _dom_lin() -> alg.DomainContext:
    return alg.DomainContext("LinearQ", ("Q",), ("le",))


def _lin_thm(obj_id: str, var_names: tuple[str, ...], assumps, concl, mults) -> alg.KnowledgeObject:
    vs = tuple(alg.VarBinding(v, "Q", alg.Quantifier.FORALL) for v in var_names)
    a_stmts = tuple(alg.Statement("LINEAR_INEQ", alg.LinearIneq.from_mapping(c, r)) for c, r in assumps)
    c_stmt = alg.Statement("LINEAR_INEQ", alg.LinearIneq.from_mapping(concl[0], concl[1]))
    cert = alg.Certificate("FARKAS_INEQ_CERT", {"conclusion_idx": 0, "multipliers": list(mults)})
    return alg.make_knowledge_object(
        obj_id=obj_id,
        variables=vs,
        domain=_dom_lin(),
        assumptions=a_stmts,
        conclusions=(c_stmt,),
        skolem_deps=(),
        evidence=alg.Evidence(status=alg.EpistemicStatus.PROVED, certificates=(cert,)),
    )


class TestKnowledgeAlgebra(unittest.TestCase):
    def test_01_rational_parser_rejects_floats_bools_and_dos_bitlength(self) -> None:
        self.assertEqual(alg.parse_rational("3/7"), Fraction(3, 7))
        self.assertEqual(alg.parse_rational(-5), Fraction(-5, 1))
        for bad in (1.5, True, False, "1.5", "1e3", "1/0", "", "a/b", "9" * 300, Fraction(1, 2**5000)):
            with self.assertRaises(alg.AlgebraSecurityError):
                alg.parse_rational(bad)

    def test_02_identity2_alpha_invariance_and_quantifier_order_sensitivity(self) -> None:
        dom = alg.DomainContext("Order", ("T", "M"), ("C",))
        k_fe_1 = alg.make_knowledge_object(
            "fe1",
            (alg.VarBinding("T", "T", alg.Quantifier.FORALL), alg.VarBinding("F", "M", alg.Quantifier.EXISTS)),
            dom,
            (),
            (alg.Statement("PREDICATE", alg.Predicate("C", ("F", "T"))),),
            (("F", "T"),),
            alg.Evidence(alg.EpistemicStatus.UNRESOLVED),
        )
        # Alpha-rename T -> X, F -> G
        k_fe_2 = alg.make_knowledge_object(
            "fe2",
            (alg.VarBinding("X", "T", alg.Quantifier.FORALL), alg.VarBinding("G", "M", alg.Quantifier.EXISTS)),
            dom,
            (),
            (alg.Statement("PREDICATE", alg.Predicate("C", ("G", "X"))),),
            (("G", "X"),),
            alg.Evidence(alg.EpistemicStatus.UNRESOLVED),
        )
        # Swap quantifier order: exists F forall T with R = empty
        k_ef = alg.make_knowledge_object(
            "ef",
            (alg.VarBinding("F", "M", alg.Quantifier.EXISTS), alg.VarBinding("T", "T", alg.Quantifier.FORALL)),
            dom,
            (),
            (alg.Statement("PREDICATE", alg.Predicate("C", ("F", "T"))),),
            (),
            alg.Evidence(alg.EpistemicStatus.UNRESOLVED),
        )
        self.assertEqual(k_fe_1.structural_sha256, k_fe_2.structural_sha256)
        self.assertNotEqual(k_fe_1.structural_sha256, k_ef.structural_sha256)

    def test_03_skolem_dag_rejects_cycles_self_loops_and_forall_on_exists(self) -> None:
        vs = (
            alg.VarBinding("x", "Q", alg.Quantifier.FORALL),
            alg.VarBinding("y", "Q", alg.Quantifier.EXISTS),
            alg.VarBinding("z", "Q", alg.Quantifier.EXISTS),
        )
        # Valid acyclic chain: z -> y -> x
        alg.verify_skolem_dag(vs, (("z", "y"), ("y", "x")))
        # Self-loop
        with self.assertRaises(alg.ScopeCycleError):
            alg.verify_skolem_dag(vs, (("y", "y"),))
        # 2-cycle between EXISTS variables
        with self.assertRaises(alg.ScopeCycleError):
            alg.verify_skolem_dag(vs, (("y", "z"), ("z", "y")))
        # Illegal FORALL depending on EXISTS
        with self.assertRaises(alg.ScopeCycleError):
            alg.verify_skolem_dag(vs, (("x", "y"),))
        # Unknown variable
        with self.assertRaises(alg.ScopeCycleError):
            alg.verify_skolem_dag(vs, (("y", "ghost"),))

    def test_04_compose_rejects_skolem_cycle_smuggling_fail_closed(self) -> None:
        dom = alg.DomainContext("SkolemCompose", ("Q",), ("P", "Qpred"))
        k1 = alg.make_knowledge_object(
            "k1",
            (alg.VarBinding("a", "Q", alg.Quantifier.EXISTS), alg.VarBinding("b", "Q", alg.Quantifier.EXISTS)),
            dom,
            (),
            (alg.Statement("PREDICATE", alg.Predicate("P", ("a", "b"))),),
            (("a", "b"),),
            alg.Evidence(alg.EpistemicStatus.UNRESOLVED),
        )
        k2 = alg.make_knowledge_object(
            "k2",
            (alg.VarBinding("a", "Q", alg.Quantifier.EXISTS), alg.VarBinding("b", "Q", alg.Quantifier.EXISTS)),
            dom,
            (alg.Statement("PREDICATE", alg.Predicate("P", ("a", "b"))),),
            (alg.Statement("PREDICATE", alg.Predicate("Qpred", ("a", "b"))),),
            (("b", "a"),),
            alg.Evidence(alg.EpistemicStatus.UNRESOLVED),
        )
        with self.assertRaises(alg.ScopeCycleError):
            alg.compose(k1, k2)

    def test_05_farkas_verifier_rejects_forged_certificates(self) -> None:
        k = _lin_thm("t", ("x", "y"), [({"x": 1}, 2), ({"y": 1}, 3)], ({"x": 1, "y": 1}, 5), ["1", "1"])
        self.assertTrue(alg.verify_knowledge_object(k)["verified"])

        # Negative multiplier
        bad_neg = dataclasses.replace(
            k, evidence=alg.Evidence(alg.EpistemicStatus.PROVED, (alg.Certificate("FARKAS_INEQ_CERT", {"conclusion_idx": 0, "multipliers": ["-1", "1"]}),))
        )
        with self.assertRaises(alg.AlgebraSecurityError):
            alg.verify_knowledge_object(bad_neg)

        # Tighter fake RHS (x + y <= 4 does NOT follow from x<=2, y<=3)
        bad_rhs = _lin_thm("t_bad", ("x", "y"), [({"x": 1}, 2), ({"y": 1}, 3)], ({"x": 1, "y": 1}, 4), ["1", "1"])
        with self.assertRaises(alg.AlgebraSecurityError):
            alg.verify_knowledge_object(bad_rhs)

        # LHS mismatch
        bad_lhs = _lin_thm("t_lhs", ("x", "y"), [({"x": 1}, 2), ({"y": 1}, 3)], ({"x": 2, "y": 1}, 5), ["1", "1"])
        with self.assertRaises(alg.AlgebraSecurityError):
            alg.verify_knowledge_object(bad_lhs)

    def test_06_minimax_verifier_rejects_forged_primal_dual_and_delta(self) -> None:
        spec = alg.MinimaxSpec(("X", "Y"), ("A", "B"), ("X", "Y"), ((Fraction(0), Fraction(2)), (Fraction(2), Fraction(0))))
        k = alg.generalize_scope(spec, ("shared", "shared"))
        self.assertEqual(k.conclusions[0].payload.delta, Fraction(1))

        # Forged overly optimistic strict value (v=1/2 fails primal upper bound)
        cert_data = dict(k.evidence.certificates[0].data)
        bad_strict = {
            "value": "1/2",
            "blocks": {
                "shared": {"value": "1/2", "methods": {"A": "1/2", "B": "1/2"}, "cases": {"X": "1/2", "Y": "1/2"}}
            },
        }
        cert_data["strict"] = bad_strict
        with self.assertRaises(alg.AlgebraSecurityError):
            alg.verify_minimax_block_proof(k.assumptions[0].payload, bad_strict)

        # Splitting a relaxed group in strict_groups must fail closed
        spec_g = alg.MinimaxSpec(("X", "Y"), ("A", "B"), ("same", "same"), ((Fraction(0), Fraction(2)), (Fraction(2), Fraction(0))))
        with self.assertRaises(alg.AlgebraSecurityError):
            alg.generalize_scope(spec_g, ("g1", "g2"))

    def test_07_randomized_60_rational_games_exact_minimax_duality_and_nonneg_delta(self) -> None:
        rng = random.Random(20261217)
        for trial in range(60):
            n = rng.choice((2, 3, 4))
            m = rng.choice((2, 3, 4))
            if n == 4 and m == 4:
                m = 3
            cases = tuple(f"c{i}" for i in range(n))
            methods = tuple(f"m{j}" for j in range(m))
            loss = tuple(
                tuple(Fraction(rng.randint(-4, 9), rng.choice((1, 2, 3))) for _ in range(m))
                for _ in range(n)
            )
            spec_indep = alg.MinimaxSpec(cases, methods, cases, loss)
            k_univ = alg.generalize_scope(spec_indep, tuple("all" for _ in range(n)), obj_id=f"rand_{trial}")
            res = alg.verify_knowledge_object(k_univ)
            self.assertTrue(res["verified"])
            bound = k_univ.conclusions[0].payload
            self.assertGreaterEqual(bound.delta, Fraction(0))
            self.assertEqual(bound.value - bound.relaxed_value, bound.delta)

    def test_08_epistemic_status_integrity_and_tampered_structural_hash(self) -> None:
        k = _lin_thm("ok", ("x",), [({"x": 1}, 3)], ({"x": 1}, 3), ["1"])
        # Tamper structural_sha256
        tampered = dataclasses.replace(k, structural_sha256="0" * 64)
        with self.assertRaises(alg.AlgebraSecurityError):
            alg.verify_knowledge_object(tampered)

        # PROVED with zero certificates
        no_cert = dataclasses.replace(k, evidence=alg.Evidence(alg.EpistemicStatus.PROVED, ()))
        with self.assertRaises(alg.AlgebraSecurityError):
            alg.verify_knowledge_object(no_cert)

        # PROVED with OPEN_OBLIGATION must be rejected
        k_open = alg.make_knowledge_object(
            "bad_open",
            (alg.VarBinding("x", "Q", alg.Quantifier.FORALL),),
            _dom_lin(),
            (
                alg.Statement("LINEAR_INEQ", alg.LinearIneq.from_mapping({"x": 1}, 3)),
                alg.Statement("OPEN_OBLIGATION", alg.OpenObligation("unformalized lemma")),
            ),
            (alg.Statement("LINEAR_INEQ", alg.LinearIneq.from_mapping({"x": 1}, 3)),),
            (),
            alg.Evidence(
                alg.EpistemicStatus.PROVED,
                (alg.Certificate("FARKAS_INEQ_CERT", {"conclusion_idx": 0, "multipliers": ["1", "0"]}),),
            ),
        )
        with self.assertRaises(alg.AlgebraSecurityError):
            alg.verify_knowledge_object(k_open)

        # REFUTED without COUNTEREXAMPLE_CERT must be rejected
        bad_ref = dataclasses.replace(k, evidence=alg.Evidence(alg.EpistemicStatus.REFUTED, ()))
        with self.assertRaises(alg.AlgebraSecurityError):
            alg.verify_knowledge_object(bad_ref)

    def test_09_compose_farkas_and_store_verification_and_obligation_monotonicity(self) -> None:
        # K1: x <= 2 => 2x <= 4 (mult [2])
        k1 = _lin_thm("k1", ("x",), [({"x": 1}, 2)], ({"x": 2}, 4), ["2"])
        # K2: 2x <= 4 and y - 2x <= 1 => y <= 5 (mult [1, 1])
        k2 = _lin_thm("k2", ("x", "y"), [({"x": 2}, 4), ({"y": 1, "x": -2}, 1)], ({"y": 1}, 5), ["1", "1"])
        kc = alg.compose(k1, k2)
        store = {k1.structural_sha256: k1, k2.structural_sha256: k2}
        v = alg.verify_knowledge_object(kc, store=store)
        self.assertEqual(v["status"], "PROVED")
        self.assertIn("FARKAS_INEQ_CERT", v["certificates_verified"])
        self.assertIn("COMPOSE_CUT_CERT", v["certificates_verified"])

        # Obligation monotonicity: if K1 has an OPEN_OBLIGATION (UNRESOLVED), composed result MUST stay UNRESOLVED
        k1_open = alg.make_knowledge_object(
            "k1_open",
            (alg.VarBinding("x", "Q", alg.Quantifier.FORALL),),
            _dom_lin(),
            (
                alg.Statement("LINEAR_INEQ", alg.LinearIneq.from_mapping({"x": 1}, 2)),
                alg.Statement("OPEN_OBLIGATION", alg.OpenObligation("external continuity hypothesis")),
            ),
            (alg.Statement("LINEAR_INEQ", alg.LinearIneq.from_mapping({"x": 2}, 4)),),
            (),
            alg.Evidence(alg.EpistemicStatus.UNRESOLVED, unresolved_reasons=("open obligation",)),
        )
        kc_open = alg.compose(k1_open, k2)
        self.assertEqual(kc_open.evidence.status, alg.EpistemicStatus.UNRESOLVED)
        self.assertTrue(any(a.kind == "OPEN_OBLIGATION" for a in kc_open.assumptions))

        # Forged PROVED compose from UNRESOLVED parent rejected when store is checked
        forged_proved = dataclasses.replace(
            kc_open,
            assumptions=tuple(a for a in kc_open.assumptions if a.kind != "OPEN_OBLIGATION"),
        )
        forged_proved = alg.make_knowledge_object(
            "forged",
            forged_proved.variables,
            forged_proved.domain,
            forged_proved.assumptions,
            forged_proved.conclusions,
            forged_proved.skolem_deps,
            alg.Evidence(alg.EpistemicStatus.PROVED, kc_open.evidence.certificates),
        )
        with self.assertRaises(alg.AlgebraSecurityError):
            alg.verify_knowledge_object(
                forged_proved, store={k1_open.structural_sha256: k1_open, k2.structural_sha256: k2}
            )

    def test_10_relax_and_remove_dead_vs_load_bearing_premises(self) -> None:
        # x <= 2 (load-bearing), z <= 10 (dead), x <= 3 conclusion (has slack of 1!)
        k = _lin_thm("k", ("x", "z"), [({"x": 1}, 2), ({"z": 1}, 10)], ({"x": 1}, 3), ["1", "0"])
        # Remove dead premise z <= 10 -> still PROVED!
        k_rm_dead = alg.remove_assumption(k, 1)
        self.assertEqual(k_rm_dead.evidence.status, alg.EpistemicStatus.PROVED)
        self.assertEqual(len(k_rm_dead.assumptions), 1)
        # Relax x <= 2 to x <= 3 -> STILL PROVED (within slack)!
        k_rel_ok = alg.relax(k, 0, 3)
        self.assertEqual(k_rel_ok.evidence.status, alg.EpistemicStatus.PROVED)
        # Relax x <= 2 to x <= 4 -> REFUTED with exact rational COUNTEREXAMPLE_CERT!
        k_rel_bad = alg.relax(k, 0, 4)
        self.assertEqual(k_rel_bad.evidence.status, alg.EpistemicStatus.REFUTED)
        alg.verify_knowledge_object(k_rel_bad)
        # Remove load-bearing premise x <= 2 -> REFUTED with counterexample!
        k_rm_load = alg.remove_assumption(k, 0)
        self.assertEqual(k_rm_load.evidence.status, alg.EpistemicStatus.REFUTED)
        alg.verify_knowledge_object(k_rm_load)
        # Attempting to strengthen via relax() must be refused
        with self.assertRaises(alg.AlgebraSecurityError):
            alg.relax(k, 0, 1)

    def test_11_mmt_transfer_partial_and_full_axiom_discharge(self) -> None:
        dom1 = alg.DomainContext("T1", ("S",), ("P", "Q", "R"))
        k_src = alg.make_knowledge_object(
            "src",
            (alg.VarBinding("x", "S", alg.Quantifier.FORALL),),
            dom1,
            (
                alg.Statement("PREDICATE", alg.Predicate("P", ("x",))),
                alg.Statement("PREDICATE", alg.Predicate("Q", ("x",))),
            ),
            (alg.Statement("PREDICATE", alg.Predicate("R", ("x",))),),
            (),
            alg.Evidence(
                alg.EpistemicStatus.PROVED,
                (
                    alg.Certificate(
                        "THEORY_AXIOM_CERT",
                        {"theory_id": "T1", "axiom_name": "ax_src", "conclusion_idx": 0},
                    ),
                ),
            ),
        )
        trusted = {"T1": {k_src.structural_sha256}}
        mu = alg.TheoryMorphism("mu", "T1", "T2", {"S": "S2"}, {"P": "P2", "Q": "Q2", "R": "R2"})
        k_part = alg.transfer(
            k_src,
            mu,
            target_axioms=(alg.Statement("PREDICATE", alg.Predicate("P2", ("x",))),),
            trusted_axioms=trusted,
        )
        self.assertEqual(k_part.evidence.status, alg.EpistemicStatus.UNRESOLVED)
        self.assertEqual(len(k_part.assumptions), 1)
        full_axioms = (
            alg.Statement("PREDICATE", alg.Predicate("P2", ("x",))),
            alg.Statement("PREDICATE", alg.Predicate("Q2", ("x",))),
        )
        k_full = alg.transfer(k_src, mu, target_axioms=full_axioms, trusted_axioms=trusted)
        self.assertEqual(k_full.evidence.status, alg.EpistemicStatus.PROVED)
        self.assertEqual(len(k_full.assumptions), 0)
        alg.verify_knowledge_object(
            k_full,
            store={k_src.structural_sha256: k_src},
            trusted_axioms=trusted,
            trusted_target_axioms={"T2": full_axioms},
        )
        # Without trusted_target_axioms or store, PROVED transfer MUST fail closed
        with self.assertRaises(alg.AlgebraSecurityError):
            alg.verify_knowledge_object(k_full)
        with self.assertRaises(alg.AlgebraSecurityError):
            alg.verify_knowledge_object(k_full, store={k_src.structural_sha256: k_src}, trusted_axioms=trusted)

        # Unmapped sort fails closed
        mu_bad = alg.TheoryMorphism("mu_bad", "T1", "T2", {}, {})
        with self.assertRaises(alg.AlgebraSecurityError):
            alg.transfer(k_src, mu_bad, trusted_axioms=trusted)

    def test_12_identity3_equivalence_cert_positive_and_negative(self) -> None:
        k1 = _lin_thm("e1", ("x",), [({"x": 1}, 2)], ({"x": 1}, 2), ["1"])
        k2 = _lin_thm("e2", ("x",), [({"x": 3}, 6)], ({"x": 3}, 6), ["1"])
        k3 = _lin_thm("e3", ("x",), [({"x": 1}, 5)], ({"x": 1}, 5), ["1"])
        self.assertNotEqual(k1.structural_sha256, k2.structural_sha256)
        cert = alg.certify_linear_equivalence(k1, k2)
        alg.verify_equiv_cert(cert.data, owner_obj=k1, store={k1.structural_sha256: k1, k2.structural_sha256: k2})
        # Wrong owner must fail
        with self.assertRaises(alg.AlgebraSecurityError):
            alg.verify_equiv_cert(cert.data, owner_obj=k3)
        # Non-equivalent x<=2 vs x<=5 must fail
        with self.assertRaises(alg.AlgebraSecurityError):
            alg.certify_linear_equivalence(k1, k3)

    def test_13_real_ntkf_bridge_openai_and_npt_cqa_end_to_end(self) -> None:
        openai_p = _REPO_ROOT / "examples" / "openai-sac-atg.ntkf"
        npt_p = _REPO_ROOT / "examples" / "nagi-npt-cqa.ntkf"
        res = ab.run_real_corpora_algebra_demo(openai_p, npt_p)

        oa = res["openai_case_study"]
        self.assertEqual(oa["thm_a3_node_id"], 13)
        self.assertEqual(oa["key_node_roles"]["node_46"], "SUMMARY_MENTION")
        self.assertEqual(oa["key_node_roles"]["node_52"], "PROOF_OF_TARGET")
        self.assertEqual(oa["key_node_roles"]["node_58"], "LOGICAL_PREMISE")
        self.assertEqual(oa["key_node_roles"]["node_622"], "PREMISE_SETUP")
        self.assertEqual(oa["key_node_roles"]["node_623"], "LOGICAL_PREMISE")
        self.assertEqual(oa["key_node_roles"]["node_624"], "PROOF_STEP")
        self.assertEqual(oa["universality_cost_2x2"]["delta"], "1")
        self.assertEqual(oa["universality_cost_3x3"]["delta"], "4/3")
        self.assertTrue(oa["skolem_cycle_rejected_fail_closed"])

        nc = res["npt_cqa_case_study"]
        self.assertTrue(nc["compose_verified"]["verified"])
        self.assertEqual(nc["compose_verified"]["status"], "PROVED")
        self.assertEqual(nc["compose_farkas_multipliers"], ["4", "0", "1", "1"])
        self.assertEqual(nc["remove_dead_premise"]["status"], "PROVED")
        self.assertEqual(nc["relax_load_bearing_premise"]["status"], "REFUTED")
        self.assertEqual(nc["mmt_transfer_rdna2_to_cuda"]["partial_status"], "UNRESOLVED")
        self.assertEqual(nc["mmt_transfer_rdna2_to_cuda"]["full_status"], "PROVED")
        self.assertTrue(nc["three_identities"]["alpha_renamed_structural_hash_equal"])
        self.assertTrue(nc["three_identities"]["scaled_form_structural_hash_distinct"])
        self.assertTrue(nc["three_identities"]["equivalence_cert_verified"])

    def test_14_real_ntkf_skeleton_extraction_is_honestly_unresolved(self) -> None:
        npt_p = _REPO_ROOT / "examples" / "nagi-npt-cqa.ntkf"
        sk = ab.extract_l2_skeleton(npt_p, "thm:deficit")
        self.assertEqual(sk.evidence.status, alg.EpistemicStatus.UNRESOLVED)
        self.assertEqual(sk.evidence.provenance.node_id, 26)
        self.assertEqual(sk.evidence.provenance.label, "thm:deficit")
        self.assertEqual(len(sk.evidence.provenance.file_sha256), 64)
        self.assertTrue(alg.verify_knowledge_object(sk)["verified"])

    # ---- Adversarial PoC Regression Tests (Hostile Audit Findings) ----

    def test_15_poc1_reject_proved_forgery_on_false_claim_via_compose_transfer_equiv(self) -> None:
        false_concl = (alg.Statement("LINEAR_INEQ", alg.LinearIneq.from_mapping({}, -1)),)
        taut = _lin_thm("taut", ("x",), [({"x": 1}, 1)], ({"x": 1}, 1), ["1"])

        # PoC 1A: Forged COMPOSE_CUT_CERT with store=None -> MUST FAIL
        fake_comp = alg.make_knowledge_object(
            "fake_comp", (), _dom_lin(), (), false_concl, (),
            alg.Evidence(
                alg.EpistemicStatus.PROVED,
                (alg.Certificate("COMPOSE_CUT_CERT", {
                    "k1_structural_sha256": "0" * 64,
                    "k2_structural_sha256": "1" * 64,
                    "conclusion_idx": 0,
                    "assumption_idx": 0,
                    "subst": {},
                    "skolem_acyclic_verified": True,
                }),),
            ),
        )
        with self.assertRaises(alg.AlgebraSecurityError):
            alg.verify_knowledge_object(fake_comp)

        # PoC 1A-store: Forged COMPOSE_CUT_CERT dropping assumptions even WITH store -> MUST FAIL
        k1 = _lin_thm("k1", ("x",), [({"x": 1}, 2)], ({"x": 2}, 4), ["2"])
        k2 = _lin_thm("k2", ("x", "y"), [({"x": 2}, 4), ({"y": 1, "x": -2}, 1)], ({"y": 1}, 5), ["1", "1"])
        kc_stripped = alg.make_knowledge_object(
            "stripped", k2.variables, _dom_lin(), (), k2.conclusions, (),
            alg.Evidence(
                alg.EpistemicStatus.PROVED,
                (alg.Certificate("COMPOSE_CUT_CERT", {
                    "k1_structural_sha256": k1.structural_sha256,
                    "k2_structural_sha256": k2.structural_sha256,
                    "conclusion_idx": 0,
                    "assumption_idx": 0,
                    "subst": {},
                    "skolem_acyclic_verified": True,
                }),),
            ),
        )
        with self.assertRaises(alg.AlgebraSecurityError):
            alg.verify_knowledge_object(kc_stripped, store={k1.structural_sha256: k1, k2.structural_sha256: k2})

        # PoC 1B: Forged TRANSFER_MORPHISM_CERT pointing to valid tautology -> MUST FAIL (with or without store)
        fake_tr = alg.make_knowledge_object(
            "fake_tr", (), _dom_lin(), (), false_concl, (),
            alg.Evidence(
                alg.EpistemicStatus.PROVED,
                (alg.Certificate("TRANSFER_MORPHISM_CERT", {
                    "source_structural_sha256": taut.structural_sha256,
                    "morphism_name": "evil",
                    "source_theory": "LinearQ",
                    "target_theory": "LinearQ",
                    "sort_map": {"Q": "Q"},
                    "symbol_map": {},
                    "var_rename": {},
                    "discharged_count": 0,
                    "remaining_count": 0,
                }),),
            ),
        )
        with self.assertRaises(alg.AlgebraSecurityError):
            alg.verify_knowledge_object(fake_tr)
        with self.assertRaises(alg.AlgebraSecurityError):
            alg.verify_knowledge_object(fake_tr, store={taut.structural_sha256: taut})

        # PoC 1C: Forged EQUIV_CERT embedding unrelated x<=1 <=> x<=1 to prove 0<=-1 -> MUST FAIL
        fake_eq_obj = alg.make_knowledge_object(
            "fake_eq", (), _dom_lin(), (), false_concl, (), alg.Evidence(alg.EpistemicStatus.PROVED)
        )
        eq_data = {
            "k1_structural_sha256": fake_eq_obj.structural_sha256,
            "k2_structural_sha256": fake_eq_obj.structural_sha256,
            "forward_farkas": {
                "assumptions": [{"coeffs": {"x": "1"}, "rhs": "1"}],
                "conclusions": [{"coeffs": {"x": "1"}, "rhs": "1"}],
                "certs": [{"conclusion_idx": 0, "multipliers": ["1"]}],
            },
            "backward_farkas": {
                "assumptions": [{"coeffs": {"x": "1"}, "rhs": "1"}],
                "conclusions": [{"coeffs": {"x": "1"}, "rhs": "1"}],
                "certs": [{"conclusion_idx": 0, "multipliers": ["1"]}],
            },
        }
        fake_eq_obj = dataclasses.replace(
            fake_eq_obj, evidence=alg.Evidence(alg.EpistemicStatus.PROVED, (alg.Certificate("EQUIV_CERT", eq_data),))
        )
        with self.assertRaises(alg.AlgebraSecurityError):
            alg.verify_knowledge_object(fake_eq_obj)

        # Even valid EQUIV_CERT matching own conclusion (0<=-1 <=> 0<=-1) MUST NOT grant PROVED!
        self_eq_data = {
            "k1_structural_sha256": fake_eq_obj.structural_sha256,
            "k2_structural_sha256": fake_eq_obj.structural_sha256,
            "forward_farkas": {
                "assumptions": [{"coeffs": {}, "rhs": "-1"}],
                "conclusions": [{"coeffs": {}, "rhs": "-1"}],
                "certs": [{"conclusion_idx": 0, "multipliers": ["1"]}],
            },
            "backward_farkas": {
                "assumptions": [{"coeffs": {}, "rhs": "-1"}],
                "conclusions": [{"coeffs": {}, "rhs": "-1"}],
                "certs": [{"conclusion_idx": 0, "multipliers": ["1"]}],
            },
        }
        self_eq_obj = dataclasses.replace(
            fake_eq_obj, evidence=alg.Evidence(alg.EpistemicStatus.PROVED, (alg.Certificate("EQUIV_CERT", self_eq_data),))
        )
        with self.assertRaises(alg.AlgebraSecurityError):
            alg.verify_knowledge_object(self_eq_obj)

    def test_16_poc2_reject_multi_conclusion_smuggling(self) -> None:
        # C[0] proved (x<=1 => x<=1), C[1] unproved false claim (0<=-1) -> MUST FAIL
        smuggled = alg.make_knowledge_object(
            "smuggled",
            (alg.VarBinding("x", "Q", alg.Quantifier.FORALL),),
            _dom_lin(),
            (alg.Statement("LINEAR_INEQ", alg.LinearIneq.from_mapping({"x": 1}, 1)),),
            (
                alg.Statement("LINEAR_INEQ", alg.LinearIneq.from_mapping({"x": 1}, 1)),
                alg.Statement("LINEAR_INEQ", alg.LinearIneq.from_mapping({}, -1)),
            ),
            (),
            alg.Evidence(
                alg.EpistemicStatus.PROVED,
                (alg.Certificate("FARKAS_INEQ_CERT", {"conclusion_idx": 0, "multipliers": ["1"]}),),
            ),
        )
        with self.assertRaises(alg.AlgebraSecurityError):
            alg.verify_knowledge_object(smuggled)

    def test_17_poc3_counterexample_and_relax_refuse_nonlinear_or_open_assumptions(self) -> None:
        # A = (x <= 1, OPEN_OBLIGATION("x == 0")), C = (x <= 0): rational assignment x=1 MUST NOT refute!
        k_open_cex = alg.make_knowledge_object(
            "open_cex",
            (alg.VarBinding("x", "Q", alg.Quantifier.FORALL),),
            _dom_lin(),
            (
                alg.Statement("LINEAR_INEQ", alg.LinearIneq.from_mapping({"x": 1}, 1)),
                alg.Statement("OPEN_OBLIGATION", alg.OpenObligation("x == 0")),
            ),
            (alg.Statement("LINEAR_INEQ", alg.LinearIneq.from_mapping({"x": 1}, 0)),),
            (),
            alg.Evidence(
                alg.EpistemicStatus.REFUTED,
                (alg.Certificate("COUNTEREXAMPLE_CERT", {"conclusion_idx": 0, "assignment": {"x": "1"}}),),
            ),
        )
        with self.assertRaises(alg.AlgebraSecurityError):
            alg.verify_knowledge_object(k_open_cex)

        # relax() on an object carrying an OPEN_OBLIGATION must return UNRESOLVED, never REFUTED
        k_open_unres = dataclasses.replace(
            k_open_cex, evidence=alg.Evidence(alg.EpistemicStatus.UNRESOLVED, unresolved_reasons=("open",))
        )
        rel = alg.relax(k_open_unres, 0, 2)
        self.assertEqual(rel.evidence.status, alg.EpistemicStatus.UNRESOLVED)

    def test_18_poc4_compose_rejects_quantifier_capture_and_non_injective_subst(self) -> None:
        dom = alg.DomainContext("Capture", ("Q",), ("P", "R"))
        k1 = alg.make_knowledge_object(
            "k1",
            (alg.VarBinding("y", "Q", alg.Quantifier.EXISTS),),
            dom,
            (),
            (alg.Statement("PREDICATE", alg.Predicate("P", ("y",))),),
            (),
            alg.Evidence(alg.EpistemicStatus.UNRESOLVED),
        )
        k2 = alg.make_knowledge_object(
            "k2",
            (alg.VarBinding("y", "Q", alg.Quantifier.FORALL),),
            dom,
            (alg.Statement("PREDICATE", alg.Predicate("P", ("y",))),),
            (alg.Statement("PREDICATE", alg.Predicate("R", ("y",))),),
            (),
            alg.Evidence(alg.EpistemicStatus.UNRESOLVED),
        )
        # Quantifier mismatch (EXISTS y vs FORALL y) MUST fail closed!
        with self.assertRaises(alg.AlgebraSecurityError):
            alg.compose(k1, k2)

        # Non-injective subst collapsing distinct K1 vars (a, b) -> z MUST fail closed!
        k1_two = alg.make_knowledge_object(
            "k1_two",
            (alg.VarBinding("a", "Q", alg.Quantifier.FORALL), alg.VarBinding("b", "Q", alg.Quantifier.FORALL)),
            dom,
            (),
            (alg.Statement("PREDICATE", alg.Predicate("P", ("a",))),),
            (),
            alg.Evidence(alg.EpistemicStatus.UNRESOLVED),
        )
        with self.assertRaises(alg.AlgebraSecurityError):
            alg.compose(k1_two, k2, subst={"a": "y", "b": "y"})

        # transfer() MUST NEVER discharge an OPEN_OBLIGATION even if target_axioms contains identical text!
        ob = alg.Statement("OPEN_OBLIGATION", alg.OpenObligation("secret gap"))
        k_ob = alg.make_knowledge_object(
            "k_ob",
            (alg.VarBinding("x", "Q", alg.Quantifier.FORALL),),
            dom,
            (ob,),
            (alg.Statement("PREDICATE", alg.Predicate("R", ("x",))),),
            (),
            alg.Evidence(alg.EpistemicStatus.UNRESOLVED),
        )
        mu = alg.TheoryMorphism("m", "Capture", "Capture2", {"Q": "Q2"}, {"R": "R2"})
        tr = alg.transfer(k_ob, mu, target_axioms=(ob,))
        self.assertEqual(tr.evidence.status, alg.EpistemicStatus.UNRESOLVED)
        self.assertEqual(len(tr.assumptions), 1)

    def test_19_poc5_malformed_cert_payloads_raise_security_error_not_crash(self) -> None:
        k = _lin_thm("ok", ("x",), [({"x": 1}, 1)], ({"x": 1}, 1), ["1"])
        # Malformed EQUIV_CERT (empty dict in assumptions list -> must raise AlgebraSecurityError, NOT KeyError)
        bad_eq = {
            "k1_structural_sha256": k.structural_sha256,
            "k2_structural_sha256": k.structural_sha256,
            "forward_farkas": {"assumptions": [{}], "conclusions": [{}], "certs": []},
            "backward_farkas": {"assumptions": [{}], "conclusions": [{}], "certs": []},
        }
        with self.assertRaises(alg.AlgebraSecurityError):
            alg.verify_equiv_cert(bad_eq, owner_obj=k)

        # Malformed MINIMAX_SCOPE_CERT (non-list relaxed_groups=12345 -> must raise AlgebraSecurityError, NOT TypeError)
        spec = alg.MinimaxSpec(("X", "Y"), ("A", "B"), ("s", "s"), ((Fraction(0), Fraction(2)), (Fraction(2), Fraction(0))))
        strict_cert = alg.solve_minimax_scope(spec)
        with self.assertRaises(alg.AlgebraSecurityError):
            alg.verify_minimax_cert(
                (alg.Statement("MINIMAX_SPEC", spec),),
                (alg.Statement("MINIMAX_BOUND", alg.MinimaxBound(Fraction(1), Fraction(1), Fraction(0))),),
                {"assumption_idx": 0, "conclusion_idx": 0, "strict": strict_cert, "relaxed": strict_cert, "relaxed_groups": 12345},
            )

        # Malformed COMPOSE_CUT_CERT (bool conclusion_idx -> must raise AlgebraSecurityError, NOT TypeError)
        with self.assertRaises(alg.AlgebraSecurityError):
            alg.verify_compose_cert(
                k,
                {
                    "k1_structural_sha256": k.structural_sha256,
                    "k2_structural_sha256": k.structural_sha256,
                    "conclusion_idx": True,
                    "assumption_idx": 0,
                    "subst": {},
                    "skolem_acyclic_verified": True,
                },
                store=None,
                trusted_axioms=None,
                trusted_target_axioms=None,
                visiting=set(),
            )

    def test_20_poc6_minimax_cert_rejects_unrelated_relaxed_partition(self) -> None:
        # strict_groups = ("g1", "g2", "g1"), relaxed_groups = ("r1", "r1", "r2") -> NOT a coarsening!
        loss = (
            (Fraction(0), Fraction(2)),
            (Fraction(2), Fraction(0)),
            (Fraction(0), Fraction(2)),
        )
        spec_s = alg.MinimaxSpec(("c0", "c1", "c2"), ("A", "B"), ("g1", "g2", "g1"), loss)
        spec_r = alg.MinimaxSpec(("c0", "c1", "c2"), ("A", "B"), ("r1", "r1", "r2"), loss)
        cs = alg.solve_minimax_scope(spec_s)
        cr = alg.solve_minimax_scope(spec_r)
        vs = alg.parse_rational(cs["value"])
        vr = alg.parse_rational(cr["value"])
        with self.assertRaises(alg.AlgebraSecurityError):
            alg.verify_minimax_cert(
                (alg.Statement("MINIMAX_SPEC", spec_s),),
                (alg.Statement("MINIMAX_BOUND", alg.MinimaxBound(vs, vs - vr, vr)),),
                {
                    "assumption_idx": 0,
                    "conclusion_idx": 0,
                    "strict": cs,
                    "relaxed": cr,
                    "relaxed_groups": ["r1", "r1", "r2"],
                },
            )


if __name__ == "__main__":
    unittest.main(verbosity=2)
