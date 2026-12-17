"""Adversarial mathematical, security, and discovery tests for NAGI-TKF border deformations
(Polynomial Border Deformations, Peeling-Monomial Koszul, Theorem F-J).
"""

from __future__ import annotations

import pathlib
import sys
import unittest
from fractions import Fraction

_REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_REPO_ROOT / "src"))

from nagi_tkf import algebra as alg  # noqa: E402
from nagi_tkf import tensor_deformations as td  # noqa: E402
from nagi_tkf import tensor_geometry as tg  # noqa: E402


class TestTensorDeformations(unittest.TestCase):
    def test_01_theorem_F_per3_det3_char2_phase_transition_and_f4_fibers(self) -> None:
        per3 = td.make_per3()
        det3 = td.make_det3()
        # Universal Z[eps] border-rank-4 decomposition works over Q and F_2 (and for det3 mod 2!)
        b_q = td.verify_border_cp_cert(per3, td.per3_universal_border_cp_cert())
        self.assertEqual(b_q["border_rank_upper_bound"], 4)
        self.assertEqual(b_q["error_degree"], 3)
        self.assertTrue(b_q["unimodular_all_characteristics"])

        b_f2_per = td.verify_border_cp_cert(per3, td.per3_universal_border_cp_cert(mod_prime=2))
        self.assertEqual(b_f2_per["field"], "F_2")
        self.assertEqual(b_f2_per["border_rank_upper_bound"], 4)

        b_f2_det = td.verify_border_cp_cert(det3, td.per3_universal_border_cp_cert(mod_prime=2))
        self.assertEqual(b_f2_det["border_rank_upper_bound"], 4)

        # Must FAIL for det3 over Q and over F_3 (border rank of det3 is 5 in char != 2!)
        with self.assertRaises(alg.AlgebraSecurityError):
            td.verify_border_cp_cert(det3, td.per3_universal_border_cp_cert())
        with self.assertRaises(alg.AlgebraSecurityError):
            td.verify_border_cp_cert(det3, td.per3_universal_border_cp_cert(mod_prime=3))

        # Exhaustive F_4 fiber-cardinality <= 2 check across all 1,365 4-spaces
        f4 = td.verify_char2_per3_f4_fiber_obstruction()
        self.assertEqual(f4["p5_f4_four_spaces_total"], 1365)
        self.assertEqual(f4["max_rank1_in_any_4space"], 2)
        self.assertEqual(f4["size_1_symmetric_fibers"], 21)
        self.assertEqual(f4["size_2_transpose_pair_fibers"], 210)
        self.assertEqual(f4["f4_rank_lower_bound"], 5)

    def test_02_theorem_G_universal_koszul_sparsity_floor(self) -> None:
        # 4x4x4 with nnz=7 MUST have at least 1 zero column in K_1 (floor = 2*4 = 8)
        t7_444 = tg.ExactTensor.from_sparse(
            (4, 4, 4),
            [((0, 0, 0), 1), ((1, 1, 1), 1), ((1, 2, 2), 1), ((2, 0, 1), 1),
             ((2, 2, 3), 1), ((3, 3, 0), 1), ((3, 3, 2), 1)],
        )
        fl = td.verify_koszul_sparsity_floor(t7_444, 0, 1, 1)
        self.assertEqual(fl["min_nnz_full_col_rank"], 8)
        self.assertGreaterEqual(fl["zero_cols"], 1)

        # <2,2,2> saturates nnz=8 with 0 zero columns
        fl_m222 = td.verify_koszul_sparsity_floor(tg.make_matmul_222(), 0, 1, 1)
        self.assertEqual(fl_m222["nnz"], 8)
        self.assertEqual(fl_m222["zero_cols"], 0)

        # T15* saturates 5x5x5 K_2 floor nnz=15 with 0 zero cols and 0 zero rows
        fl_t15 = td.verify_koszul_sparsity_floor(td.make_t15_star(), 0, 1, 2)
        self.assertEqual(fl_t15["nnz"], 15)
        self.assertEqual(fl_t15["min_nnz_full_col_rank"], 15)
        self.assertEqual(fl_t15["min_nnz_full_row_rank"], 15)
        self.assertEqual(fl_t15["zero_cols"], 0)
        self.assertEqual(fl_t15["zero_rows"], 0)

    def test_03_theorem_H_t15_star_peeling_monomial_and_mode_asymmetry(self) -> None:
        # T7* 9/9 peeling
        c7 = td.build_koszul_peeling_monomial_cert((3, 3, 3), tg.T7_STAR_COORDS, 0, 1, 1)
        r7 = td.verify_koszul_peeling_monomial_cert((3, 3, 3), tg.T7_STAR_COORDS, c7)
        self.assertEqual(r7["monomial_sign"], -1)
        self.assertEqual(r7["degree"], 9)
        self.assertEqual(r7["border_rank_lb_all_toric_all_fields"], 5)

        # T15* 50/50 peeling over Z[x_0..x_14]
        c15 = td.build_koszul_peeling_monomial_cert((5, 5, 5), td.T15_STAR_COORDS, 0, 1, 2)
        r15 = td.verify_koszul_peeling_monomial_cert((5, 5, 5), td.T15_STAR_COORDS, c15)
        self.assertEqual(r15["matrix_size"], 50)
        self.assertEqual(r15["monomial_sign"], 1)
        self.assertEqual(r15["degree"], 50)
        self.assertEqual(r15["exponents"], [5, 2, 3, 4, 2, 4, 3, 4, 3, 4, 3, 3, 2, 4, 4])
        self.assertEqual(r15["border_rank_lb_all_toric_all_fields"], 9)

        # Cross-check unimodular 50x50 inverse & mode asymmetry
        t15 = td.make_t15_star()
        kos15 = tg.verify_koszul_minor_cert(t15, tg.build_koszul_minor_cert(t15, 0, 1, 2))
        self.assertEqual(kos15["border_rank_lb"], 9)
        self.assertTrue(kos15["unimodular_all_characteristics"])
        self.assertEqual(tg.exact_det(tg.koszul_flattening(t15, 0, 1, 2)), Fraction(1))
        self.assertEqual(tg.exact_det(tg.koszul_flattening(t15, 1, 0, 2)), Fraction(0))
        self.assertEqual(tg.exact_det(tg.koszul_flattening(t15, 2, 0, 2)), Fraction(0))

    def test_04_theorem_I_cw_q_border_certs_composition_and_non_degeneration(self) -> None:
        for q in (1, 2, 3):
            cw = td.make_cw_q(q)
            res_q = td.verify_border_cp_cert(cw, td.cw_q_universal_border_cp_cert(q))
            res_f2 = td.verify_border_cp_cert(cw, td.cw_q_universal_border_cp_cert(q, mod_prime=2))
            self.assertEqual(res_q["border_rank_upper_bound"], q + 2)
            self.assertTrue(res_q["unimodular_all_characteristics"])
            self.assertEqual(res_f2["border_rank_upper_bound"], q + 2)

        # Strict non-degeneration chain: CW_1 !|> per_3 (all chars) and per_3 !|> T15* (all chars)
        cw1 = td.make_cw_q(1)
        per3 = td.make_per3()
        t15 = td.make_t15_star()
        nr1 = td.verify_border_non_restriction_cert(
            cw1, per3,
            {"src_border_cp_cert": td.cw_q_universal_border_cp_cert(1), "dst_koszul_cert": tg.build_koszul_minor_cert(per3)},
        )
        self.assertTrue(nr1["valid_all_characteristics"])
        self.assertEqual(nr1["src_border_rank_ub"], 3)
        self.assertEqual(nr1["dst_border_rank_lb"], 4)

        nr2 = td.verify_border_non_restriction_cert(
            per3, t15,
            {"src_border_cp_cert": td.per3_universal_border_cp_cert(), "dst_koszul_cert": tg.build_koszul_minor_cert(t15, 0, 1, 2)},
        )
        self.assertTrue(nr2["valid_all_characteristics"])
        self.assertEqual(nr2["dst_border_rank_lb"], 9)

        # Transitive restriction composition
        t6p = tg.make_t6_plus()
        p0 = [[0, 0, 1], [0, 1, 0], [1, 0, 0]]
        i3 = [[1, 0, 0], [0, 1, 0], [0, 0, 1]]
        r_sw = [[0, 1, 0], [1, 0, 0], [0, 0, 1]]
        comp = td.compose_restriction_certs(t6p, per3, t6p, {"maps": [p0, i3, r_sw]}, {"maps": [p0, i3, r_sw]})
        self.assertTrue(tg.verify_restriction_cert(t6p, t6p, comp)["verified"])

    def test_05_theorem_J_collinear_hn_iqs_padic_loss_on_tc_family(self) -> None:
        # Theorem J (cor:A-first node 58): d_p(T_C(q, t)) = ((q - 2) / q) * ord_p(t) for middle C, 0 for A/B
        cases = [
            (3, 2, 2, "1/3"),
            (3, 4, 2, "2/3"),
            (4, 2, 2, "1/2"),
            (5, 6, 2, "3/5"),
            (5, 6, 3, "3/5"),
            (5, 6, 5, "0"),
        ]
        for q, t_val, pr, expected in cases:
            tc_t = td.make_three_index_tc(q, t_val)
            cert_c = td.build_tc_hn_iqs_cert(q, t_val, pr, middle_mode=2)
            res_c = td.verify_hn_iqs_block_cert(tc_t, cert_c)
            self.assertEqual(res_c["dp_coeff_over_log_p"], expected)

            for mid in (0, 1):
                cert_ab = td.build_tc_hn_iqs_cert(q, t_val, pr, middle_mode=mid)
                res_ab = td.verify_hn_iqs_block_cert(tc_t, cert_ab)
                self.assertEqual(res_ab["dp_coeff_over_log_p"], "0")

    def test_06_adversarial_security_forgeries_rejected_fail_closed(self) -> None:
        per3 = td.make_per3()
        det3 = td.make_det3()

        # 1) Modular border-CP denominator-cancellation forgery over F_2[eps] (hidden 1/2 in scale OR factor!)
        w_state = tg.ExactTensor.from_sparse((2, 2, 2), [((1, 0, 0), 1), ((0, 1, 0), 1), ((0, 0, 1), 1)])
        forged_bcp_scale = {
            "mod_prime": 2,
            "error_degree": 0,
            "terms": [
                {"scale_poly": ["1/2"], "factors": [[[1], [2]], [[1], [2]], [[1], [2]]]},
                {"scale_poly": ["-1/2"], "factors": [[[1], [0]], [[1], [0]], [[1], [0]]]},
            ],
        }
        with self.assertRaises(alg.AlgebraSecurityError):
            td.verify_border_cp_cert(w_state, forged_bcp_scale)

        forged_bcp_factor = {
            "mod_prime": 2,
            "error_degree": 0,
            "terms": [
                {"scale_poly": [1], "factors": [[["1/2"], [1]], [[1], [2]], [[1], [2]]]},
                {"scale_poly": [-1], "factors": [[["1/2"], [0]], [[1], [0]], [[1], [0]]]},
            ],
        }
        with self.assertRaises(alg.AlgebraSecurityError):
            td.verify_border_cp_cert(w_state, forged_bcp_factor)

        # 2) Nonzero lower-order term in border CP (wrong error_degree=2 instead of 3)
        bad_deg = dict(td.per3_universal_border_cp_cert(), error_degree=2)
        with self.assertRaises(alg.AlgebraSecurityError):
            td.verify_border_cp_cert(per3, bad_deg)

        # 3) Error degree DoS cap / bool / composite prime
        with self.assertRaises(alg.AlgebraSecurityError):
            td.verify_border_cp_cert(per3, {"error_degree": 13, "terms": []})
        with self.assertRaises(alg.AlgebraSecurityError):
            td.verify_border_cp_cert(per3, {"error_degree": True, "terms": []})
        with self.assertRaises(alg.AlgebraSecurityError):
            td.verify_border_cp_cert(per3, dict(td.per3_universal_border_cp_cert(), mod_prime=4))

        # 4) Peeling cert forgery: non-degree-1 step, wrong sign, wrong exponents, duplicate step
        c7 = td.build_koszul_peeling_monomial_cert((3, 3, 3), tg.T7_STAR_COORDS, 0, 1, 1)
        bad_sign = dict(c7, claimed_sign=1)
        with self.assertRaises(alg.AlgebraSecurityError):
            td.verify_koszul_peeling_monomial_cert((3, 3, 3), tg.T7_STAR_COORDS, bad_sign)
        bad_order = dict(c7, steps=list(reversed(c7["steps"])))
        with self.assertRaises(alg.AlgebraSecurityError):
            td.verify_koszul_peeling_monomial_cert((3, 3, 3), tg.T7_STAR_COORDS, bad_order)
        # T6+ has binomial det -> peeling MUST fail to build!
        with self.assertRaises(alg.AlgebraSecurityError):
            td.build_koszul_peeling_monomial_cert((3, 3, 3), tg.T6_COORDS, 0, 1, 1)

        # 5) Border non-restriction forgery: modular F_2 cert smuggled into Q non-restriction
        with self.assertRaises(alg.AlgebraSecurityError):
            td.verify_border_non_restriction_cert(
                per3, det3,
                {"src_border_cp_cert": td.per3_universal_border_cp_cert(mod_prime=2),
                 "dst_koszul_cert": tg.build_koszul_minor_cert(det3)},
            )

        # 6) HN/IQS cert forgery: non-p-integral V_c (using L=I, R=I on T_C(3,2) with bad B_inv), tampered L_inv, wrong dp_coeff
        tc32 = td.make_three_index_tc(3, 2)
        good_hn = td.build_tc_hn_iqs_cert(3, 2, 2, middle_mode=2)
        bad_dp = dict(good_hn, claimed_dp_coeff="0")
        with self.assertRaises(alg.AlgebraSecurityError):
            td.verify_hn_iqs_block_cert(tc32, bad_dp)
        bad_linv = dict(good_hn, L_inv=[["1", "0", "0"], ["0", "1", "0"], ["0", "0", "1"]])
        with self.assertRaises(alg.AlgebraSecurityError):
            td.verify_hn_iqs_block_cert(tc32, bad_linv)
        bad_binv = dict(good_hn, B_inv_mod_p=[[1, 0, 0], [0, 1, 0], [0, 0, 1]])
        with self.assertRaises(alg.AlgebraSecurityError):
            td.verify_hn_iqs_block_cert(tc32, bad_binv)
        # Forged L = diag(2, 1, 1) makes V_c non-2-integral (1/2) -> MUST reject!
        non_int_l = dict(
            good_hn,
            L=[["2", "0", "0"], ["0", "1", "0"], ["0", "0", "1"]],
            L_inv=[["1/2", "0", "0"], ["0", "1", "0"], ["0", "0", "1"]],
        )
        with self.assertRaises(alg.AlgebraSecurityError):
            td.verify_hn_iqs_block_cert(tc32, non_int_l)

        # Non-p-primitive scalar-inflated tensor 2*I_3 MUST be rejected (prevents trivial dp_coeff inflation)
        t_2_i3 = tg.ExactTensor.from_sparse(
            (3, 3, 1),
            [((0, 0, 0), 2), ((1, 1, 0), 2), ((2, 2, 0), 2)],
        )
        cert_scaled = {
            "prime": 2,
            "middle_mode": 2,
            "L": [["2", "0", "0"], ["0", "2", "0"], ["0", "0", "2"]],
            "L_inv": [["1/2", "0", "0"], ["0", "1/2", "0"], ["0", "0", "1/2"]],
            "R": [["1", "0", "0"], ["0", "1", "0"], ["0", "0", "1"]],
            "R_inv": [["1", "0", "0"], ["0", "1", "0"], ["0", "0", "1"]],
            "Y_slices": [[[1]]],
            "B_inv_mod_p": [[1, 0, 0], [0, 1, 0], [0, 0, 1]],
            "claimed_dp_coeff": "1",
        }
        with self.assertRaises(alg.AlgebraSecurityError):
            td.verify_hn_iqs_block_cert(t_2_i3, cert_scaled)

        # Float / bool middle_mode in build_tc_hn_iqs_cert MUST raise AlgebraSecurityError, never TypeError
        with self.assertRaises(alg.AlgebraSecurityError):
            td.build_tc_hn_iqs_cert(3, 2, 2, middle_mode=0.0)  # type: ignore[arg-type]
        with self.assertRaises(alg.AlgebraSecurityError):
            td.build_tc_hn_iqs_cert(3, 2, 2, middle_mode=False)  # type: ignore[arg-type]

        # 7) Gauss valuation rejects composite primes and floats
        self.assertEqual(td.gauss_valuation_poly(["4", "2", "6"], 2), 1)
        self.assertIsNone(td.gauss_valuation_poly(["0", "0"], 2))
        with self.assertRaises(alg.AlgebraSecurityError):
            td.gauss_valuation_poly([1.5], 2)
        with self.assertRaises(alg.AlgebraSecurityError):
            td.gauss_valuation_poly([1], 4)

    def test_07_end_to_end_real_ntkf_deformation_discoveries_suite(self) -> None:
        res = td.run_deformation_discoveries(
            _REPO_ROOT / "examples" / "openai-sac-atg.ntkf",
            _REPO_ROOT / "examples" / "nagi-npt-cqa.ntkf",
        )
        self.assertEqual(res["ntkf_provenance"]["openai_monograph"]["def_gauss_node"], 63)
        self.assertEqual(res["ntkf_provenance"]["openai_monograph"]["cor_A_first_node"], 58)
        self.assertEqual(res["ntkf_provenance"]["openai_monograph"]["def_frobenius_collision_node"], 739)
        self.assertTrue(res["theorem_F_char2_phase_transition_per3_vs_det3"]["iso_T6_plus_per3"])
        self.assertTrue(res["theorem_F_char2_phase_transition_per3_vs_det3"]["iso_T6_pm_det3"])
        self.assertEqual(res["theorem_H_5x5x5_T15_star_peeling_monomial_and_asymmetry"]["T15_star_peeling"]["border_rank_lb_all_toric_all_fields"], 9)
        self.assertTrue(res["theorem_I_cw_q_border_rank_and_non_degeneration_chain"]["composed_identity_maps_verified"])
        self.assertEqual(res["theorem_J_collinear_hn_iqs_padic_loss"]["q3_t2_p2"]["middle_C"]["dp_coeff_over_log_p"], "1/3")
        self.assertEqual(res["theorem_J_collinear_hn_iqs_padic_loss"]["q5_t6_p3"]["middle_C"]["dp_coeff_over_log_p"], "3/5")


if __name__ == "__main__":
    unittest.main(verbosity=2)
