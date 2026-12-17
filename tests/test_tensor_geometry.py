"""Adversarial mathematical, security, and discovery tests for NAGI-TKF Tensor Geometry (L2/L3)."""

from __future__ import annotations

import pathlib
import random
import sys
import unittest
from fractions import Fraction

_REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_REPO_ROOT / "src"))

from nagi_tkf import algebra as alg  # noqa: E402
from nagi_tkf import tensor_geometry as tg  # noqa: E402


class TestTensorGeometry(unittest.TestCase):
    def test_01_tensor_bounds_and_semiring_operations(self) -> None:
        # Reject floats, bools, OOB order/dims
        with self.assertRaises(alg.AlgebraSecurityError):
            tg.ExactTensor.from_sparse((2, 2, 2), [((0, 0, 0), 1.5)])
        with self.assertRaises(alg.AlgebraSecurityError):
            tg.ExactTensor.from_sparse((2, 2, 2), [((0, 0, 0), True)])
        with self.assertRaises(alg.AlgebraSecurityError):
            tg.ExactTensor.from_sparse((17, 2, 2), [])
        with self.assertRaises(alg.AlgebraSecurityError):
            tg.ExactTensor.from_sparse((2, 2, 2), [((0, 0, 2), 1)])

        # Direct sum, Kronecker product, and mode contraction
        e = tg.ExactTensor.from_sparse((2, 2, 2), [((0, 0, 0), 1), ((1, 1, 1), 1)], name="I2")
        ds = tg.direct_sum(e, e)
        self.assertEqual(ds.shape, (4, 4, 4))
        self.assertEqual(ds.nnz(), 4)
        self.assertEqual(tg.multilinear_rank(ds), (4, 4, 4))

        kp = tg.kronecker_product(e, e)
        self.assertEqual(kp.shape, (4, 4, 4))
        self.assertEqual(kp.nnz(), 4)
        self.assertEqual(tg.multilinear_rank(kp), (4, 4, 4))

        # Contract mode 0 and mode 1 of I2 -> vector [1, 1]
        tr = tg.contract_modes(e, 0, 1)
        self.assertEqual(tr.shape, (2,))
        self.assertEqual(tr.entries, (Fraction(1), Fraction(1)))

    def test_02_theorem_A_slice_rank_obstruction_randomized_full_other_slices(self) -> None:
        # Any 3x3x3 tensor with rank(B_2) <= 1 MUST have det(K_1(T)) == 0 even when B_0, B_1 are full rank 3!
        rng = random.Random(20261217)
        for _ in range(25):
            entries = []
            # Full-rank random B0, B1
            for i in (0, 1):
                for j in range(3):
                    for k in range(3):
                        entries.append(((i, j, k), rng.randint(-5, 5)))
            # Rank-1 outer product u * v^T for B2
            u = [rng.randint(-3, 3) for _ in range(3)]
            v = [rng.randint(-3, 3) for _ in range(3)]
            for j in range(3):
                for k in range(3):
                    entries.append(((2, j, k), u[j] * v[k]))
            t = tg.ExactTensor.from_sparse((3, 3, 3), entries)
            K = tg.koszul_flattening(t, 0, 1, 1)
            self.assertEqual(tg.exact_det(K), Fraction(0))
            ns = tg.exact_nullspace(K)
            self.assertGreaterEqual(len(ns), 1)
            # Kernel vector with z = 0 must exist!
            self.assertTrue(tg.verify_kernel_cert(t, {"right_kernel": ns[0]})["verified"])

    def test_03_theorem_B_unique_nnz6_orbit_and_char2_collapse(self) -> None:
        cls = tg.classify_all_333_nnz6_orbits()
        self.assertEqual(cls["canonical_rank222_cases_checked"], 324)
        self.assertEqual(cls["nonzero_symbolic_supports"], 2)
        self.assertEqual(cls["nonzero_unsigned_binary_supports"], 0)
        for orb in cls["orbits"]:
            self.assertEqual(len(orb["monomials"]), 2)
            self.assertEqual(orb["eval_at_all_ones"], 0)

    def test_04_theorem_C_sign_flip_separation_f2_jump_and_21_lines(self) -> None:
        t6p = tg.make_t6_plus()
        t6pm = tg.make_t6_pm()
        self.assertEqual(tg.multilinear_rank(t6p), (3, 3, 3))
        self.assertEqual(tg.multilinear_rank(t6pm), (3, 3, 3))

        # Exact Q rank of T6+ is 4
        cp4 = tg.verify_cp_cert(t6p, tg.t6_plus_hadamard_cp_cert())
        self.assertEqual(cp4["rank_upper_bound"], 4)
        kos4 = tg.verify_koszul_minor_cert(t6p, tg.build_koszul_minor_cert(t6p))
        self.assertEqual(kos4["border_rank_lb"], 4)

        # Exact Q rank of T6pm is 5, det(K1)=2, bad reduction ONLY at p=2
        cp5 = tg.verify_cp_cert(t6pm, tg.t6_pm_rational_cp_cert())
        self.assertEqual(cp5["rank_upper_bound"], 5)
        kos5_cert = tg.build_koszul_minor_cert(t6pm)
        kos5 = tg.verify_koszul_minor_cert(t6pm, kos5_cert)
        self.assertEqual(kos5["border_rank_lb"], 5)
        self.assertFalse(kos5["unimodular_all_characteristics"])
        self.assertEqual(tg.exact_det(tg.koszul_flattening(t6pm)), Fraction(2))
        self.assertEqual(tg.exact_rank_mod_p(tg.koszul_flattening(t6pm), 2), 8)
        self.assertEqual(tg.exact_rank_mod_p(tg.koszul_flattening(t6pm), 3), 9)
        self.assertEqual(tg.exact_rank_mod_p(tg.koszul_flattening(t6pm), 5), 9)

        # Certified non-restriction & non-degeneration T6+ !>= T6pm
        nr = tg.verify_non_restriction_cert(
            t6p, t6pm, {"src_cp_cert": tg.t6_plus_hadamard_cp_cert(), "dst_koszul_cert": kos5_cert}
        )
        self.assertTrue(nr["non_degeneration_proved"])

        # Exact F_2 rank jump on T6+: R_Q = 4 -> R_{F2} = 5
        f2_lb = tg.verify_f2_333_rank_gt4(t6p)
        self.assertEqual(f2_lb["four_spaces_checked"], 63)
        self.assertEqual(f2_lb["f2_rank_lower_bound"], 5)
        f2_ub = tg.verify_cp_cert(t6p, tg.t6_plus_f2_cp_cert())
        self.assertEqual(f2_ub["rank_upper_bound"], 5)

        # 21 off-support coordinate lines inside sigma_4 + 6 transverse directions
        l21 = tg.verify_21_off_support_lines_in_sigma4()
        self.assertEqual(l21["on_support_transverse_directions"], 6)
        self.assertEqual(l21["off_support_coordinate_lines_in_sigma4"], 21)

    def test_05_theorem_D_unimodular_binary_nnz7_all_characteristics(self) -> None:
        t7 = tg.make_t7_star()
        self.assertEqual(t7.nnz(), 7)
        sym = tg.symbolic_det_k1_333(tg.T7_STAR_COORDS)
        self.assertEqual(len(sym), 1)
        self.assertEqual(tg.exact_det(tg.koszul_flattening(t7)), Fraction(-1))
        kos = tg.verify_koszul_minor_cert(t7, tg.build_koszul_minor_cert(t7))
        self.assertEqual(kos["border_rank_lb"], 5)
        self.assertTrue(kos["unimodular_all_characteristics"])
        for p in (2, 3, 5, 7, 11):
            self.assertEqual(tg.exact_rank_mod_p(tg.koszul_flattening(t7), p), 9)
        f2_ub = tg.verify_cp_cert(t7, tg.t7_star_f2_cp_cert())
        self.assertEqual(f2_ub["rank_upper_bound"], 5)

    def test_06_theorem_E_strassen_222_and_restriction_and_padic(self) -> None:
        m222 = tg.make_matmul_222()
        self.assertEqual(tg.multilinear_rank(m222), (4, 4, 4))
        self.assertEqual(tg.verify_cp_cert(m222, tg.strassen_222_cp_cert())["rank_upper_bound"], 7)
        kos = tg.verify_koszul_minor_cert(m222, tg.build_koszul_minor_cert(m222))
        self.assertEqual(kos["border_rank_lb"], 6)
        self.assertTrue(kos["unimodular_all_characteristics"])

        # Restriction check: projecting <2,2,2> to its top-left 1x1x1 entry gives e0 x e0 x e0
        proj = [[1, 0, 0, 0]]
        e0 = tg.ExactTensor.from_sparse((1, 1, 1), [((0, 0, 0), 1)])
        self.assertTrue(tg.verify_restriction_cert(m222, e0, {"maps": [proj, proj, proj]})["verified"])

        # p-adic tensor functional Pi_p(T) = -min v_p(T_I) (def:A-price)
        t_padic = tg.ExactTensor.from_sparse((2, 2, 2), [((0, 0, 0), Fraction(3, 8)), ((1, 1, 1), Fraction(5, 2))])
        self.assertEqual(tg.padic_tensor_functional(t_padic, 2), 3)
        self.assertEqual(tg.padic_tensor_functional(t_padic, 3), 0)

    def test_07_adversarial_certificate_forgery_rejected_fail_closed(self) -> None:
        t6p = tg.make_t6_plus()
        t6pm = tg.make_t6_pm()
        kos5 = tg.build_koszul_minor_cert(t6pm)

        # 1) Tamper 1 entry of inverse matrix U in KOSZUL_MINOR_CERT -> MUST FAIL
        bad_kos = dict(kos5)
        bad_inv = [list(r) for r in kos5["inverse_matrix"]]
        bad_inv[0][0] = "999"
        bad_kos["inverse_matrix"] = bad_inv
        with self.assertRaises(alg.AlgebraSecurityError):
            tg.verify_koszul_minor_cert(t6pm, bad_kos)

        # 2) Duplicate row index in KOSZUL_MINOR_CERT -> MUST FAIL
        dup_kos = dict(kos5)
        dup_kos["row_indices"] = [0, 0, 2, 3, 4, 5, 6, 7, 8]
        with self.assertRaises(alg.AlgebraSecurityError):
            tg.verify_koszul_minor_cert(t6pm, dup_kos)

        # 3) Overclaimed border_rank_lb (claim 6 from 9x9 minor / 2 = 5) -> MUST FAIL
        over_kos = dict(kos5, claimed_border_rank_lb=6)
        with self.assertRaises(alg.AlgebraSecurityError):
            tg.verify_koszul_minor_cert(t6pm, over_kos)

        # 4) Applying T6pm's Koszul cert to T6+ -> MUST FAIL
        with self.assertRaises(alg.AlgebraSecurityError):
            tg.verify_koszul_minor_cert(t6p, kos5)

        # 5) Reversed NON_RESTRICTION_CERT (claiming T6pm !>= T6+ with 5 <= 4) -> MUST FAIL
        with self.assertRaises(alg.AlgebraSecurityError):
            tg.verify_non_restriction_cert(
                t6pm, t6p, {"src_cp_cert": tg.t6_pm_rational_cp_cert(), "dst_koszul_cert": tg.build_koszul_minor_cert(t6p)}
            )

        # 6) Modular F_2 CP cert smuggled into Q NON_RESTRICTION_CERT -> MUST FAIL
        with self.assertRaises(alg.AlgebraSecurityError):
            tg.verify_non_restriction_cert(
                t6p, t6pm, {"src_cp_cert": tg.t6_plus_f2_cp_cert(), "dst_koszul_cert": kos5}
            )

        # 7) Tampered CP decomposition -> MUST FAIL
        bad_cp = tg.t6_plus_hadamard_cp_cert()
        bad_cp["terms"][0]["scale"] = "1/4"
        with self.assertRaises(alg.AlgebraSecurityError):
            tg.verify_cp_cert(t6p, bad_cp)

        # 8) Zero vector in KOSZUL_KERNEL_CERT -> MUST FAIL
        with self.assertRaises(alg.AlgebraSecurityError):
            tg.verify_kernel_cert(t6p, {"right_kernel": [0] * 9})

        # 9) False restriction T6+ -> T6pm with identity maps -> MUST FAIL
        eye3 = [[1, 0, 0], [0, 1, 0], [0, 0, 1]]
        with self.assertRaises(alg.AlgebraSecurityError):
            tg.verify_restriction_cert(t6p, t6pm, {"maps": [eye3, eye3, eye3]})

        # 10) Float injected into inverse matrix -> MUST FAIL
        flt_kos = dict(kos5)
        flt_inv = [list(r) for r in kos5["inverse_matrix"]]
        flt_inv[0][0] = 0.5
        flt_kos["inverse_matrix"] = flt_inv
        with self.assertRaises(alg.AlgebraSecurityError):
            tg.verify_koszul_minor_cert(t6pm, flt_kos)

    def test_08_end_to_end_real_ntkf_discoveries_suite(self) -> None:
        res = tg.run_tensor_geometry_discoveries(
            _REPO_ROOT / "examples" / "openai-sac-atg.ntkf",
            _REPO_ROOT / "examples" / "nagi-npt-cqa.ntkf",
        )
        self.assertEqual(res["ntkf_provenance"]["openai_monograph"]["def_restriction_node"], 8)
        self.assertEqual(res["ntkf_provenance"]["openai_monograph"]["thm_A3_node"], 13)
        self.assertEqual(res["ntkf_provenance"]["npt_cqa_paper"]["thm_bilinear_node"], 32)
        self.assertTrue(res["theorem_C_sign_flip_and_char2_jump"]["non_degeneration_T6_plus_to_T6_pm"]["verified"])
        self.assertTrue(res["theorem_D_unimodular_binary_nnz7"]["koszul_cert"]["unimodular_all_characteristics"])
        self.assertEqual(res["theorem_E_matmul_222_and_quantization_escape"]["quantization_secant_escape"]["entrywise_perturbed_koszul_lb"], 5)

    def test_09_poc1_poc2_reject_modular_cp_denominator_cancellation_forgery(self) -> None:
        # PoC 1: Hadamard Z[1/4] 4-term CP of T6+ MUST NOT pass as an F_2 rank-4 CP!
        t6p = tg.make_t6_plus()
        forged_t6_f2 = dict(tg.t6_plus_hadamard_cp_cert(), mod_prime=2)
        with self.assertRaises(alg.AlgebraSecurityError):
            tg.verify_cp_cert(t6p, forged_t6_f2)

        # PoC 2: Border-rank-2 degeneration 1/2*(e0+2e1)^3 - 1/2*e0^3 MUST NOT forge R_{F2}(W) <= 2!
        w_state = tg.ExactTensor.from_sparse((2, 2, 2), [((1, 0, 0), 1), ((0, 1, 0), 1), ((0, 0, 1), 1)], name="W")
        forged_w_f2 = {
            "mod_prime": 2,
            "terms": [
                {"scale": "1/2", "factors": [[1, 2], [1, 2], [1, 2]]},
                {"scale": "-1/2", "factors": [[1, 0], [1, 0], [1, 0]]},
            ],
        }
        with self.assertRaises(alg.AlgebraSecurityError):
            tg.verify_cp_cert(w_state, forged_w_f2)

    def test_10_poc3_poc4_primality_bounds_malformed_inputs_and_f2_negative_control(self) -> None:
        t6p = tg.make_t6_plus()
        # PoC 3: Composite prime=4 and huge prime=10**400 must raise AlgebraSecurityError (no OverflowError/bogus rank)
        with self.assertRaises(alg.AlgebraSecurityError):
            tg.exact_rank_mod_p([[Fraction(2), Fraction(0)], [Fraction(0), Fraction(2)]], 4)
        with self.assertRaises(alg.AlgebraSecurityError):
            tg.padic_valuation_q(Fraction(1), 10**400)
        with self.assertRaises(alg.AlgebraSecurityError):
            tg.verify_cp_cert(t6p, {"mod_prime": 10**400, "terms": []})
        with self.assertRaises(alg.AlgebraSecurityError):
            tg.exact_rank_mod_p([[Fraction(1)], [Fraction(1), Fraction(2)]], 3)

        # PoC 4: Malformed payloads must raise AlgebraSecurityError, never AttributeError/TypeError/silent pass
        with self.assertRaises(alg.AlgebraSecurityError):
            tg.verify_non_restriction_cert(t6p, t6p, {"src_cp_cert": None, "dst_koszul_cert": {}})
        with self.assertRaises(alg.AlgebraSecurityError):
            tg.verify_restriction_cert(t6p, t6p, {"maps": 123})
        e0 = tg.ExactTensor.from_sparse((1, 1, 1), [((0, 0, 0), 1)])
        with self.assertRaises(alg.AlgebraSecurityError):
            tg.verify_restriction_cert(e0, e0, {"maps": "111"})
        with self.assertRaises(alg.AlgebraSecurityError):
            tg.verify_kernel_cert(t6p, {"mode_wedge": 0.0, "mode_domain": 1, "p": 1, "right_kernel": [1] + [0] * 8})
        with self.assertRaises(alg.AlgebraSecurityError):
            tg.verify_kernel_cert(t6p, {"mode_wedge": False, "mode_domain": True, "p": 1, "right_kernel": [1] + [0] * 8})
        with self.assertRaises(alg.AlgebraSecurityError):
            tg.ExactTensor((1,), ("1/2",))  # type: ignore[arg-type]
        with self.assertRaises(alg.AlgebraSecurityError):
            t6p.get(0.0, 0, 0)  # type: ignore[arg-type]
        with self.assertRaises(alg.AlgebraSecurityError):
            tg.contract_modes(t6p, 0.0, 1)  # type: ignore[arg-type]
        with self.assertRaises(alg.AlgebraSecurityError):
            tg.ExactTensor.from_sparse(("a",), [])  # type: ignore[arg-type]
        with self.assertRaises(alg.AlgebraSecurityError):
            tg.ExactTensor.from_sparse((2,), [123])  # type: ignore[list-item]
        with self.assertRaises(alg.AlgebraSecurityError):
            tg.symbolic_det_k1_333([(9, 0, 0)])
        with self.assertRaises(alg.AlgebraSecurityError):
            tg.verify_koszul_minor_cert(tg.make_t6_pm(), dict(tg.build_koszul_minor_cert(tg.make_t6_pm()), claimed_border_rank_lb=0))

        # Negative control on verify_f2_333_rank_gt4: diagonal unit tensor <3> has F_2 rank 3 -> MUST reject!
        unit3 = tg.ExactTensor.from_sparse((3, 3, 3), [((0, 0, 0), 1), ((1, 1, 1), 1), ((2, 2, 2), 1)])
        with self.assertRaises(alg.AlgebraSecurityError):
            tg.verify_f2_333_rank_gt4(unit3)


if __name__ == "__main__":
    unittest.main(verbosity=2)
