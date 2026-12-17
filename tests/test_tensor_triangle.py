"""Adversarial mathematical, security, and discovery tests for NAGI-TKF triangle geometry
(Theorems K & L: Koszul Axis Detection, T_C(q, t) Rank Gap, Collinear Blindness,
and Non-Collinear Triangle Rigidity).
"""

from __future__ import annotations

import pathlib
import sys
import unittest

_REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_REPO_ROOT / "src"))

from nagi_tkf import algebra as alg  # noqa: E402
from nagi_tkf import tensor_deformations as td  # noqa: E402
from nagi_tkf import tensor_geometry as tg  # noqa: E402
from nagi_tkf import tensor_triangle as tt  # noqa: E402


class TestTensorTriangle(unittest.TestCase):
    def test_01_theorem_K_koszul_axis_detection_and_general_border_cp(self) -> None:
        # q=3, t=0: identical Gram diagonals [2,1,1] across all 3 modes, yet K_1 detects axis C ([7,7,6])!
        r30 = tt.verify_tc_koszul_axis_detection(3, 0, 2)
        self.assertEqual(r30["gram_diags"], [[2, 1, 1], [2, 1, 1], [2, 1, 1]])
        self.assertEqual(r30["koszul_K1_ranks_Q"], [7, 7, 6])
        self.assertEqual(r30["koszul_K1_ranks_Fp"], [7, 7, 6])

        # q=3,4,5 with t=2: mode C jumps by comb(q-1, 2) over Q and F_3, drops back at p=2!
        for q, exp_jump in ((3, 1), (4, 3), (5, 6)):
            rp2 = tt.verify_tc_koszul_axis_detection(q, 2, 2)
            rp3 = tt.verify_tc_koszul_axis_detection(q, 2, 3)
            self.assertEqual(rp2["mode_C_jump_comb_q_minus_1_choose_2"], exp_jump)
            self.assertEqual(rp2["koszul_K1_ranks_Fp"][2], (q * (q + 1)) // 2)
            self.assertEqual(rp3["koszul_K1_ranks_Fp"][2], q * q - q + 1)
            self.assertEqual(rp2["mode_B_border_rank_lb"], q + 1)
            self.assertTrue(rp2["mode_B_unimodular"])

            # General (2q-2)-term Z[eps] border-rank certificate valid over Q and F_2
            tc_q = td.make_three_index_tc(q, 2)
            b_q = td.verify_border_cp_cert(tc_q, tt.tc_general_border_cp_cert(q, 2))
            b_f2 = td.verify_border_cp_cert(tc_q, tt.tc_general_border_cp_cert(q, 2, mod_prime=2))
            self.assertEqual(b_q["border_rank_upper_bound"], 2 * q - 2)
            self.assertTrue(b_q["unimodular_all_characteristics"])
            self.assertEqual(b_f2["border_rank_upper_bound"], 2 * q - 2)

        # Substitution + Kronecker Jordan block proof: R_K(T_C(3, t)) = 5 > 4 = underline_R_K
        for tv in (1, 2, -3):
            g = tt.verify_tc3_substitution_rank5_obstruction(tv)
            self.assertEqual(g["exact_rank_all_fields_t_nonzero"], 5)
            self.assertEqual(g["exact_border_rank_all_fields"], 4)
            self.assertEqual(g["jordan_block_minor_det"], -tv)

    def test_02_theorem_L_collinear_blindness_d2_blowups(self) -> None:
        res = tt.verify_collinear_blindness_d2_blowups()
        for label in ("per_3", "det_3"):
            self.assertEqual(len(res[label]), 9)
            self.assertTrue(all(v == "0" for v in res[label].values()))
        self.assertEqual(res["per3_t2_at_p2"], {"p2_mid0": "0", "p2_mid1": "0", "p2_mid2": "0"})
        self.assertEqual(res["three_way_koszul_contrast"]["per_3_det_K1_Q"], "0")
        self.assertEqual(res["three_way_koszul_contrast"]["det_3_det_K1_Q"], "-2")
        self.assertEqual(res["three_way_koszul_contrast"]["per3_t2_det_K1_Q"], "2")
        self.assertEqual(res["three_way_koszul_contrast"]["per3_t2_nnz_mod2"], 5)

    def test_03_theorem_L_triangle_edge_matmul_rigidity_and_adversarial_rejection(self) -> None:
        G_AB = [[1, 0], [0, 2]]
        G_AB_inv = [["1", "0"], ["0", "1/2"]]
        G_BC = [[1, 1], [0, 4]]
        G_BC_inv = [["1", "-1/4"], ["0", "1/4"]]
        G_CA = [[1, 0], [0, 1]]
        G_CA_inv = [["1", "0"], ["0", "1"]]
        U_A = [[1, 1, 0, 0], [0, 1, 0, 0], [0, 0, 1, 1], [0, 0, 0, 1]]
        U_A_inv = [[1, -1, 0, 0], [0, 1, 0, 0], [0, 0, 1, -1], [0, 0, 0, 1]]
        eye4 = [[1 if i == j else 0 for j in range(4)] for i in range(4)]

        base = tt.make_weighted_edge_matmul(G_AB, G_BC, G_CA)
        conj = tg.apply_restriction(base, [U_A, eye4, eye4])
        good_cert = {
            "prime": 2,
            "G_AB": G_AB, "G_AB_inv": G_AB_inv,
            "G_BC": G_BC, "G_BC_inv": G_BC_inv,
            "G_CA": G_CA, "G_CA_inv": G_CA_inv,
            "U_A": U_A, "U_A_inv": U_A_inv,
            "U_B": eye4, "U_B_inv": eye4,
            "U_C": eye4, "U_C_inv": eye4,
            "triangle_sides": [3, 4, 5],
            "claimed_dp_coeff": "3/2",
        }
        ok = tt.verify_triangle_edge_matmul_cert(conj, good_cert)
        self.assertEqual(ok["dp_coeff_over_log_p"], "3/2")
        self.assertEqual(ok["triangle_metric"]["semiperimeter_W"], "6")
        self.assertEqual(ok["triangle_metric"]["gromov_alpha"], "3")
        self.assertEqual(ok["triangle_metric"]["gromov_beta"], "2")
        self.assertEqual(ok["triangle_metric"]["gromov_gamma"], "1")

        # 1) Collinear triangle sides (1, 1, 2) MUST be rejected!
        with self.assertRaises(alg.AlgebraSecurityError):
            tt.verify_triangle_edge_matmul_cert(conj, dict(good_cert, triangle_sides=[1, 1, 2]))

        # 2) Non-2-primitive scalar-inflated tensor 2 * base MUST be rejected!
        inflated = tg.ExactTensor(base.shape, tuple(2 * x for x in base.entries))
        with self.assertRaises(alg.AlgebraSecurityError):
            tt.verify_triangle_edge_matmul_cert(inflated, dict(good_cert, G_CA=[[2, 0], [0, 2]], G_CA_inv=[["1/2", "0"], ["0", "1/2"]]))

        # 3) Non-unimodular vertex map U_A (det=2, so U_A_inv has 1/2 -> not 2-integral!) MUST be rejected!
        bad_ua = [[2, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]]
        bad_ua_inv = [["1/2", "0", "0", "0"], ["0", "1", "0", "0"], ["0", "0", "1", "0"], ["0", "0", "0", "1"]]
        bad_conj = tg.apply_restriction(base, [bad_ua, eye4, eye4])
        with self.assertRaises(alg.AlgebraSecurityError):
            tt.verify_triangle_edge_matmul_cert(bad_conj, dict(good_cert, U_A=bad_ua, U_A_inv=bad_ua_inv))

        # 4) Wrong claimed_dp_coeff, wrong U_A_inv, composite prime, bool/float args MUST fail closed!
        with self.assertRaises(alg.AlgebraSecurityError):
            tt.verify_triangle_edge_matmul_cert(conj, dict(good_cert, claimed_dp_coeff="1"))
        with self.assertRaises(alg.AlgebraSecurityError):
            tt.verify_triangle_edge_matmul_cert(conj, dict(good_cert, U_A_inv=eye4))
        with self.assertRaises(alg.AlgebraSecurityError):
            tt.verify_triangle_edge_matmul_cert(conj, dict(good_cert, prime=4))
        with self.assertRaises(alg.AlgebraSecurityError):
            tt.verify_tc3_substitution_rank5_obstruction(0)
        with self.assertRaises(alg.AlgebraSecurityError):
            tt.verify_tc3_substitution_rank5_obstruction(True)  # type: ignore[arg-type]
        with self.assertRaises(alg.AlgebraSecurityError):
            tt.verify_tc_koszul_axis_detection(3, 2.0, 2)  # type: ignore[arg-type]

    def test_04_end_to_end_real_ntkf_triangle_discoveries_suite(self) -> None:
        res = tt.run_triangle_discoveries(
            _REPO_ROOT / "examples" / "openai-sac-atg.ntkf",
            _REPO_ROOT / "examples" / "nagi-npt-cqa.ntkf",
        )
        self.assertEqual(res["ntkf_provenance"]["openai_monograph"]["lem_A_convex_node"], 55)
        self.assertEqual(res["ntkf_provenance"]["openai_monograph"]["def_tap_node"], 105)
        self.assertEqual(res["theorem_K_tc_family_koszul_axis_and_rank_gap"]["tc3_substitution_rank5_gap"]["exact_rank_all_fields_t_nonzero"], 5)
        self.assertEqual(res["theorem_L_collinear_blindness_and_triangle_rigidity"]["triangle_rigidity_equilateral"]["dp_coeff_over_log_p"], "3/2")
        self.assertEqual(res["theorem_L_collinear_blindness_and_triangle_rigidity"]["triangle_rigidity_scalene_3_4_5"]["dp_coeff_over_log_p"], "3/2")


if __name__ == "__main__":
    unittest.main(verbosity=2)
