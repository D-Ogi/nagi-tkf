"""Adversarial mathematical, security, and discovery tests for NAGI-TKF higher-order tensors
(Theorems M & N: W_3^(x)2 Triangular Koszul & Char-2 Jump 7 -> 8, Order-4 Geometry).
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
from nagi_tkf import tensor_higher as th  # noqa: E402


class TestTensorHigher(unittest.TestCase):
    def test_01_theorem_M_w3_square_universal_rank7_and_f2_rank8(self) -> None:
        res = th.verify_w3_square_universal_rank7_and_f2_rank8()
        self.assertEqual(res["symbolic_8x8_lower_triangular_diag"], [-1, 1, 1, -1, 1, 1, 1, -1])
        self.assertEqual(res["symbolic_8x8_constant_det"], -1)
        self.assertEqual(res["universal_rank_lb_all_fields"], 7)
        self.assertEqual(res["Q_exact_rank"], 7)
        self.assertEqual(res["F2_substitution_cases_exhausted"], 128)
        self.assertEqual(res["F2_four_spaces_total_exhausted"], 8064)
        self.assertEqual(res["F2_exact_rank"], 8)
        self.assertEqual(res["exact_border_rank_all_fields"], 4)
        self.assertTrue(res["border_cp_Q"]["unimodular_all_characteristics"])
        self.assertTrue(res["koszul_12x12_lb"]["unimodular_all_characteristics"])

        # Attempting to smuggle the Q 7-term Z[1/4] CP of W_3^(x)2 as an F_2 CP MUST be blocked!
        w3sq = th.make_w3_square()
        forged_f2 = dict(th.w3_square_rational_cp7_cert(), mod_prime=2)
        with self.assertRaises(alg.AlgebraSecurityError):
            tg.verify_cp_cert(w3sq, forged_f2)

    def test_02_theorem_N_order4_c4_per4_det4_and_w4(self) -> None:
        c4 = th.make_c4_square(2)
        self.assertEqual(c4.shape, (4, 4, 4, 4))
        self.assertEqual(c4.nnz(), 16)
        b01 = th.verify_bipartite_minor_cert(c4, th.build_bipartite_minor_cert(c4, (0, 1)))
        b02 = th.verify_bipartite_minor_cert(c4, th.build_bipartite_minor_cert(c4, (0, 2)))
        b03 = th.verify_bipartite_minor_cert(c4, th.build_bipartite_minor_cert(c4, (0, 3)))
        self.assertEqual(b01["border_rank_lb"], 4)
        self.assertEqual(b02["border_rank_lb"], 16)
        self.assertTrue(b02["unimodular_all_characteristics"])
        self.assertEqual(b03["border_rank_lb"], 4)

        # Contractions (cor:C6) yield unimodular 4x4 matrices
        for mb, exp_det in ((1, Fraction(-1)), (2, Fraction(1)), (3, Fraction(-1))):
            tr = tg.contract_modes(c4, 0, mb)
            mat = [[tr.get(i, j) for j in range(4)] for i in range(4)]
            self.assertEqual(tg.exact_det(mat), exp_det)

        # per_4 and det_4 unimodular 6x6 bipartite minors
        for tens in (th.make_per4(), th.make_det4()):
            bip = th.verify_bipartite_minor_cert(tens, th.build_bipartite_minor_cert(tens, (0, 1)))
            self.assertEqual(bip["border_rank_lb"], 6)
            self.assertTrue(bip["unimodular_all_characteristics"])

        # Order-4 W_4 exact border rank 2 across all characteristics
        w4 = th.make_w4()
        w4_bip = th.verify_bipartite_minor_cert(w4, th.build_bipartite_minor_cert(w4, (0, 1)))
        w4_bcp_q = td.verify_border_cp_cert(w4, th.w4_universal_border_cp2_cert())
        w4_bcp_f2 = td.verify_border_cp_cert(w4, th.w4_universal_border_cp2_cert(mod_prime=2))
        self.assertEqual(w4_bip["border_rank_lb"], 2)
        self.assertTrue(w4_bip["unimodular_all_characteristics"])
        self.assertEqual(w4_bcp_q["border_rank_upper_bound"], 2)
        self.assertTrue(w4_bcp_q["unimodular_all_characteristics"])
        self.assertEqual(w4_bcp_f2["border_rank_upper_bound"], 2)

    def test_03_adversarial_bipartite_forgeries_rejected_fail_closed(self) -> None:
        w4 = th.make_w4()
        good = th.build_bipartite_minor_cert(w4, (0, 1))

        # Order-3 tensor rejected by order-4 bipartite flattener
        with self.assertRaises(alg.AlgebraSecurityError):
            th.bipartite_flattening_4(th.make_w3(), (0, 1))
        # Invalid left_modes (duplicate, OOB, float, bool, string)
        for bad_lm in ((0, 0), (0, 4), (0.0, 1), (False, True), "01"):
            with self.assertRaises(alg.AlgebraSecurityError):
                th.bipartite_flattening_4(w4, bad_lm)  # type: ignore[arg-type]
        # Tampered inverse matrix, overclaimed LB, LB=0, float entry
        bad_inv = dict(good, inverse_matrix=[["2", "0"], ["0", "1"]])
        with self.assertRaises(alg.AlgebraSecurityError):
            th.verify_bipartite_minor_cert(w4, bad_inv)
        with self.assertRaises(alg.AlgebraSecurityError):
            th.verify_bipartite_minor_cert(w4, dict(good, claimed_border_rank_lb=3))
        with self.assertRaises(alg.AlgebraSecurityError):
            th.verify_bipartite_minor_cert(w4, dict(good, claimed_border_rank_lb=0))
        with self.assertRaises(alg.AlgebraSecurityError):
            th.make_c4_square(4)
        with self.assertRaises(alg.AlgebraSecurityError):
            th.make_c4_square(True)  # type: ignore[arg-type]

    def test_04_end_to_end_real_ntkf_higher_discoveries_suite(self) -> None:
        res = th.run_higher_order_discoveries(
            _REPO_ROOT / "examples" / "openai-sac-atg.ntkf",
            _REPO_ROOT / "examples" / "nagi-npt-cqa.ntkf",
        )
        self.assertEqual(res["ntkf_provenance"]["openai_monograph"]["cor_C6_node"], 250)
        self.assertEqual(res["theorem_M_w3_square_rank_jump_and_triangular_koszul"]["Q_exact_rank"], 7)
        self.assertEqual(res["theorem_M_w3_square_rank_jump_and_triangular_koszul"]["F2_exact_rank"], 8)
        self.assertEqual(res["theorem_N_order4_bipartite_c4_per4_det4_and_w4"]["C4_2_bipartite_crossing_02"]["border_rank_lb"], 16)


if __name__ == "__main__":
    unittest.main(verbosity=2)
