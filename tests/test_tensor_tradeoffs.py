"""Unit and hostile-input tests for Theorems S & T (complexity frontier & pairwise dichotomy)."""

from __future__ import annotations

import pathlib
import unittest
from fractions import Fraction

from nagi_tkf import algebra as alg
from nagi_tkf import core as tc
from nagi_tkf import tensor_tradeoffs as tt
from nagi_tkf.mmap_engine import MmapTKF

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent


class TestTensorTradeoffs(unittest.TestCase):
    def test_theorem_S_partition_pigeonhole_exact(self) -> None:
        self.assertEqual(tt.exact_partition_cumulative_count(0), 1)
        self.assertEqual(tt.exact_partition_cumulative_count(5), 1 + 1 + 2 + 3 + 5 + 7)
        self.assertEqual(tt.ceil_log2_2c(1), 1)
        self.assertEqual(tt.ceil_log2_2c(2), 2)
        self.assertEqual(tt.ceil_log2_2c(3), 3)
        self.assertEqual(tt.ceil_log2_2c(128), 8)

        c128 = tt.verify_partition_pigeonhole_cert(128, 128, 128)
        self.assertEqual(c128["B_cap"], 1024)
        self.assertEqual(c128["max_abs_coeff"], "128")
        self.assertEqual(c128["N_B_upper_bound"], "1593246994423919853229575685224004")
        self.assertEqual(c128["min_colliding_matrices_sharing_L2"], "106789")
        self.assertTrue(c128["single_prime_reconstruction_impossible"])

    def test_theorem_S_self_certifying_snf_and_sharpness(self) -> None:
        # Non-trivial rectangular, negative, singular, and non-coprime integer matrices
        diag1, _, _ = tt.exact_snf_int([[2, 4, 4], [-6, 6, 12], [10, -4, -16]])
        self.assertEqual(diag1, (2, 6, 12))

        diag2, _, _ = tt.exact_snf_int([[0, 0, 0], [0, 6, 10], [0, 15, 25]])
        self.assertEqual(diag2, (1,))

        diag_zero, _, _ = tt.exact_snf_int([[0, 0], [0, 0]])
        self.assertEqual(diag_zero, ())

        # Hadamard-Smith exact multiplicative budget
        hs = tt.verify_hadamard_smith_budget_cert([[2, 4, 4], [-6, 6, 12], [10, -4, -16]])
        self.assertTrue(hs["hadamard_smith_holds"])
        self.assertEqual(hs["rank"], 3)

        # (n+1)-entry two-site sharpness across n=2..6 including minimal edge case (2, 1)
        for n, q in ((2, 1), (5, 2), (6, 1), (6, 2), (6, 5)):
            cert = tt.verify_two_site_sharpness_cert(n, q)
            self.assertEqual(cert["nnz"], n + 1)
            self.assertEqual(cert["unique_snf_profiles"], (1 << (n - 1)) - 1)
            self.assertTrue(cert["all_subsets_decoded_and_budget_verified"])

        # Large valid integers (> 4300 decimal digits product) must serialize safely via hex fallback
        big4 = [[(1 << 1000) if i == j else (1 << 1000) + i + j for j in range(4)] for i in range(4)]
        hs_big4 = tt.verify_hadamard_smith_budget_cert(big4)
        self.assertTrue(hs_big4["hadamard_smith_holds"])
        self.assertTrue(hs_big4["rhs_prod_2abs_x"].startswith("0x"))

        big16 = [[(1 << 1000) if i == j else 0 for j in range(16)] for i in range(16)]
        hs_big16 = tt.verify_hadamard_smith_budget_cert(big16)
        self.assertTrue(hs_big16["hadamard_smith_holds"])
        self.assertTrue(hs_big16["lhs_2r_prod_d"].startswith("0x"))

    def test_theorem_T_trilateration_and_pairwise_reflection_obstruction(self) -> None:
        # Generic 3n-6 trilateration
        pts = [[0, 0], [5, 0], [1, 4], [3, 2], [-2, 7], [6, -3], [Fraction(3, 2), Fraction(7, 4)]]
        tr = tt.verify_generic_trilateration_cert(pts)
        self.assertEqual(tr["edges_used"], 15)
        self.assertEqual(tr["V_G_nnz"], 31)
        self.assertEqual(tr["total_pairs_recovered"], 21)
        self.assertTrue(tr["all_pairs_exact_match"])

        # Minimal n=3 anchors-only boundary and high-denominator Fraction anchors (>4300 decimal digits det)
        tr3 = tt.verify_generic_trilateration_cert([(0, 0), (1, 0), (0, 1)])
        self.assertEqual(tr3["edges_used"], 3)
        self.assertTrue(tr3["all_pairs_exact_match"])

        tr_huge_den = tt.verify_generic_trilateration_cert([
            (Fraction(1, 2 ** 4000), Fraction(1, 3 ** 2500)),
            (Fraction(1, 5 ** 1700), Fraction(1, 7 ** 1400)),
            (Fraction(1, 11 ** 1100), Fraction(1, 13 ** 1050)),
        ])
        self.assertTrue(tr_huge_den["all_pairs_exact_match"])
        self.assertIn("0x", tr_huge_den["anchor_area_det"])

        # Reflection obstruction kills 3n-6 graph for n >= 7 and any graph with delta <= n-3
        for n in (7, 8, 10):
            obs = tt.verify_pairwise_reflection_obstruction(n, tt.make_trilateration_graph(n))
            self.assertTrue(obs["verified"])
            self.assertTrue(obs["all_edge_lengths_identical"])
            self.assertTrue(obs["unlabeled_multisets_distinct"])
            self.assertGreaterEqual(obs["min_dist_sq_P1"], 4)
            self.assertEqual(obs["min_dist_sq_P2"], 1)

        # K_4 minus 2 incident edges (delta = 1 <= 4 - 3)
        obs4 = tt.verify_pairwise_reflection_obstruction(4, [(0, 1), (1, 2), (1, 3), (2, 3)])
        self.assertTrue(obs4["verified"])

    def test_compendium_ntkf_and_tradeoffs_runner(self) -> None:
        comp_path = REPO_ROOT / "examples" / "nagi-tkf-discoveries.ntkf"
        raw = tc.read_bounded_regular_file(comp_path, tc.MAX_FILE_BYTES)
        doc = tc.decode_tkf(raw)
        self.assertEqual(doc.profile, tc.PROFILE_SEMANTIC_TENSOR)
        self.assertEqual(len(doc.tokens), 0)
        art_names = [doc.symbols[a.name_sym_id] for a in doc.artifacts]
        self.assertEqual(
            art_names,
            ["NAGI-TKF-COMPENDIUM.tex", "EPISTEMIC-DISCOVERY-REPORT.md"],
        )
        with MmapTKF(comp_path) as mm:
            self.assertIsNotNone(mm.label_lookup("thm:S"))
            self.assertIsNotNone(mm.label_lookup("thm:T"))

        res = tt.run_complexity_tradeoff_discoveries(
            REPO_ROOT / "examples" / "openai-sac-atg.ntkf",
            REPO_ROOT / "examples" / "nagi-npt-cqa.ntkf",
            comp_path,
        )
        self.assertEqual(len(res["ntkf_anchors"]), 3)
        self.assertTrue(res["theorem_S_smith_partition_frontier"]["pigeonhole_n128_s128_C128"]["single_prime_reconstruction_impossible"])

    def test_hostile_inputs_rejected(self) -> None:
        class _FracSub(Fraction):
            pass

        huge = 1 << 10000
        with self.assertRaises(alg.AlgebraSecurityError):
            tt.exact_partition_cumulative_count(True)  # type: ignore[arg-type]
        with self.assertRaises(alg.AlgebraSecurityError):
            tt.exact_partition_cumulative_count(tt.MAX_PARTITION_B + 1)
        with self.assertRaises(alg.AlgebraSecurityError):
            tt.verify_partition_pigeonhole_cert(128, 128, huge)
        with self.assertRaises(alg.AlgebraSecurityError):
            tt.exact_snf_int([[1.5, 2], [3, 4]])
        with self.assertRaises(alg.AlgebraSecurityError):
            tt.exact_snf_int([[True, 0], [0, 1]])
        with self.assertRaises(alg.AlgebraSecurityError):
            tt.exact_snf_int([[huge, 1], [0, 1]])
        with self.assertRaises(alg.AlgebraSecurityError):
            tt.make_two_site_sharpness_tensor(6, 6)  # q must be <= n - 1
        with self.assertRaises(alg.AlgebraSecurityError):
            # K_4 has delta = 3 > 4 - 3 = 1 -> reflection obstruction must refuse
            tt.verify_pairwise_reflection_obstruction(
                4, [(0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3)]
            )
        with self.assertRaises(alg.AlgebraSecurityError):
            # Self-loop and duplicate edge rejected
            tt.verify_pairwise_reflection_obstruction(4, [(0, 0)])
        with self.assertRaises(alg.AlgebraSecurityError):
            tt.verify_pairwise_reflection_obstruction(4, [(0, 1), (1, 0)])
        with self.assertRaises(alg.AlgebraSecurityError):
            # Collinear anchors must fail generic trilateration
            tt.verify_generic_trilateration_cert([[0, 0], [1, 1], [2, 2], [0, 5]])
        with self.assertRaises(alg.AlgebraSecurityError):
            tt.verify_generic_trilateration_cert([[0.0, 0.0], [1, 0], [0, 1]])
        with self.assertRaises(alg.AlgebraSecurityError):
            tt.verify_generic_trilateration_cert([[_FracSub(0), 0], [1, 0], [0, 1]])


if __name__ == "__main__":
    unittest.main()
