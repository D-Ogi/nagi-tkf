"""Unit and hostile-input tests for Theorems Q & R (universal metric tensors U_n and V_n)."""

from __future__ import annotations

import pathlib
import unittest
from fractions import Fraction

from nagi_tkf import algebra as alg
from nagi_tkf import core as tc
from nagi_tkf import tensor_universal as tu
from nagi_tkf.mmap_engine import MmapTKF

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent


class TestTensorUniversal(unittest.TestCase):
    def test_theorem_Q_border_apolarity_beats_koszul_on_V3_and_order_n(self) -> None:
        E3 = tu.make_edge_sum_e3()
        for p in (None, 2, 3, 5):
            cert = tu.verify_111_border_apolarity_cert(E3, mod=p)
            self.assertTrue(cert["minimal_border_rank_obstructed"])
            self.assertEqual(cert["dim_W_111"], 3)
            self.assertEqual(cert["certified_border_rank_lb"], 6)

        V3 = tu.make_universal_v(3)
        self.assertEqual(V3.shape, (6, 6, 6))
        self.assertEqual(V3.nnz, 7)
        c_v3 = tu.verify_111_border_apolarity_cert(V3)
        self.assertTrue(c_v3["minimal_border_rank_obstructed"])
        self.assertEqual(c_v3["dim_W_111"], 4)
        self.assertEqual(c_v3["certified_border_rank_lb"], 7)

        # Higher order V_4, V_5 and full U_3
        c_v4 = tu.verify_111_border_apolarity_cert(tu.make_universal_v(4))
        self.assertEqual((c_v4["concise_dim"], c_v4["dim_W_111"], c_v4["certified_border_rank_lb"]), (10, 7, 11))

        c_v5 = tu.verify_111_border_apolarity_cert(tu.make_universal_v(5))
        self.assertEqual((c_v5["concise_dim"], c_v5["dim_W_111"], c_v5["certified_border_rank_lb"]), (15, 11, 16))

        c_u3 = tu.verify_111_border_apolarity_cert(tu.make_universal_u(3))
        self.assertEqual((c_u3["concise_dim"], c_u3["dim_W_111"], c_u3["certified_border_rank_lb"]), (19, 15, 20))

        # Positive controls: unit_3 and W_3 have minimal border rank -> MUST NOT be obstructed
        unit3 = tu.SparseOrderNTensor.from_sparse(
            (3, 3, 3),
            [((0, 0, 0), 1), ((1, 1, 1), 1), ((2, 2, 2), 1)],
            name="unit_3",
        )
        c_unit = tu.verify_111_border_apolarity_cert(unit3)
        self.assertFalse(c_unit["minimal_border_rank_obstructed"])
        self.assertEqual(c_unit["dim_W_111"], 3)

        w3 = tu.SparseOrderNTensor.from_sparse(
            (2, 2, 2),
            [((1, 0, 0), 1), ((0, 1, 0), 1), ((0, 0, 1), 1)],
            name="W_3",
        )
        c_w3 = tu.verify_111_border_apolarity_cert(w3)
        self.assertFalse(c_w3["minimal_border_rank_obstructed"])
        self.assertEqual(c_w3["dim_W_111"], 2)

    def test_theorem_Q_prime_selective_edge_deletion(self) -> None:
        res_v2 = tu.verify_prime_selective_edge_deletion(2, compact=True)
        self.assertTrue(res_v2["all_edge_deletions_verified"])
        self.assertEqual(res_v2["p2_mlrank"], [1, 1])

        res_u2 = tu.verify_prime_selective_edge_deletion(2, compact=False)
        self.assertTrue(res_u2["all_edge_deletions_verified"])
        self.assertEqual(res_u2["p2_mlrank"], [10, 10])

        for n in (3, 4):
            res_v = tu.verify_prime_selective_edge_deletion(n, compact=True)
            self.assertTrue(res_v["all_edge_deletions_verified"])
            self.assertEqual(res_v["p2_mlrank"], [1] * n)
        res_u3 = tu.verify_prime_selective_edge_deletion(3, compact=False)
        self.assertTrue(res_u3["all_edge_deletions_verified"])
        self.assertEqual(res_u3["p2_mlrank"], [1, 2, 2])
        self.assertEqual(res_u3["q0_mlrank"], [10, 10, 10])

    def test_theorem_R_cumulants_vandermonde_chebyshev_and_bloom(self) -> None:
        c_cum = tu.verify_un_cumulant_cancellation_cert(
            [Fraction(1, 1), Fraction(4, 3), Fraction(7, 4), Fraction(2, 1)],
            Fraction(19, 5),
        )
        self.assertTrue(c_cum["verified"])
        self.assertEqual(c_cum["centered_raw_m3"], "0")
        self.assertEqual(c_cum["quadratic_residual"], "0")
        self.assertEqual(c_cum["z_recovery_residual"], "0")

        for m in (1, 3, 6, 8):
            vc = tu.verify_squared_vandermonde_and_chebyshev_cert(m)
            self.assertTrue(vc["squared_vandermonde_matches_product_formula"])
            self.assertTrue(vc["chebyshev_matches_product_formula"])

        # Exact 2D Gram realization (3-4-5 right triangle)
        gram = tu.verify_exact_gram_distance_cert(
            [[0, 0], [3, 0], [0, 4]],
            [9, 16, 25],
        )
        self.assertEqual(gram["gram_rank"], 2)
        self.assertTrue(gram["exact_gram_matches_XXT"])

        bloom = tu.verify_bloom_homometric_disambiguation_cert()
        self.assertTrue(bloom["verified"])
        self.assertEqual(bloom["first_separating_pair"]["prime"], 7)
        self.assertEqual(bloom["V6_mod7_drop"], [2, 1, 2, 1, 1, 1])
        self.assertEqual(bloom["U6_mod7_drop"], [4, 2, 4, 2, 2, 2])

    def test_grounded_compendium_ntkf_and_universal_runner(self) -> None:
        comp_path = REPO_ROOT / "examples" / "nagi-tkf-discoveries.ntkf"
        self.assertTrue(comp_path.is_file())
        raw = tc.read_bounded_regular_file(comp_path, tc.MAX_FILE_BYTES)
        doc = tc.decode_tkf(raw)
        self.assertEqual(doc.profile, tc.PROFILE_SEMANTIC_TENSOR)
        self.assertEqual(len(doc.tokens), 0)
        self.assertGreaterEqual(len(doc.nodes), 40)
        art_names = [doc.symbols[a.name_sym_id] for a in doc.artifacts]
        self.assertEqual(art_names, ["NAGI-TKF-COMPENDIUM.tex", "EPISTEMIC-DISCOVERY-REPORT.md"])
        with MmapTKF(comp_path) as mm:
            self.assertIsNotNone(mm.label_lookup("thm:A"))
            self.assertIsNotNone(mm.label_lookup("thm:Q"))
            self.assertIsNotNone(mm.label_lookup("thm:R"))
            self.assertIsNotNone(mm.label_lookup("def:format-boundary"))

        res = tu.run_universal_metric_discoveries(
            REPO_ROOT / "examples" / "openai-sac-atg.ntkf",
            REPO_ROOT / "examples" / "nagi-npt-cqa.ntkf",
            comp_path,
        )
        self.assertEqual(len(res["ntkf_anchors"]), 3)
        self.assertEqual(res["theorem_Q_border_apolarity_and_edge_deletion"]["V3_Q"]["certified_border_rank_lb"], 7)

    def test_hostile_inputs_rejected(self) -> None:
        # Floats, bools, duplicate coords, out-of-range coords, non-primes, non-concise tensors
        with self.assertRaises(alg.AlgebraSecurityError):
            tu.SparseOrderNTensor.from_sparse((3, 3, 3), [((0, 0, 0), 1.5)])
        with self.assertRaises(alg.AlgebraSecurityError):
            tu.SparseOrderNTensor.from_sparse((3, 3, 3), [((0, 0, 0), True)])
        with self.assertRaises(alg.AlgebraSecurityError):
            tu.SparseOrderNTensor(
                shape=(3, 3, 3),
                entries=(((0, 0, 0), Fraction(1)), ((0, 0, 0), Fraction(2))),
                name="dup",
            )
        with self.assertRaises(alg.AlgebraSecurityError):
            tu.SparseOrderNTensor.from_sparse((3, 3, 3), [((0, 0, 3), 1)])
        with self.assertRaises(alg.AlgebraSecurityError):
            tu.make_universal_v(True)  # type: ignore[arg-type]
        with self.assertRaises(alg.AlgebraSecurityError):
            tu.verify_111_border_apolarity_cert(tu.make_universal_v(3), mod=4)
        with self.assertRaises(alg.AlgebraSecurityError):
            # V_3 mod 5 is NOT concise (edge 1 deleted) -> must raise AlgebraSecurityError
            tu.verify_111_border_apolarity_cert(tu.make_universal_v(3), mod=5)
        with self.assertRaises(alg.AlgebraSecurityError):
            # Non-p-integral entry must fail mod p
            frac_t = tu.SparseOrderNTensor.from_sparse((2, 2, 2), [((0, 0, 0), Fraction(1, 3))])
            tu.order_n_mode_flattening_rank(frac_t, 0, mod=3)
        with self.assertRaises(alg.AlgebraSecurityError):
            tu.verify_un_cumulant_cancellation_cert([1.0, 2.0], Fraction(5))
        with self.assertRaises(alg.AlgebraSecurityError):
            tu.verify_un_cumulant_cancellation_cert([Fraction(0)], Fraction(5))
        with self.assertRaises(alg.AlgebraSecurityError):
            tu.verify_exact_gram_distance_cert([[0, 0], [1, 0]], [99])
        with self.assertRaises(alg.AlgebraSecurityError):
            tu.verify_exact_gram_distance_cert([[0.0, 0.0], [1.0, 0.0]], [1])

        # Huge rational bit-length DoS cap (MAX_RATIONAL_BITS) and Fraction subclass rejection
        class _FracSub(Fraction):
            pass

        huge = 1 << 10000
        with self.assertRaises(alg.AlgebraSecurityError):
            tu.SparseOrderNTensor.from_sparse((2, 2), [((0, 0), _FracSub(1, 2))])
        with self.assertRaises(alg.AlgebraSecurityError):
            tu.SparseOrderNTensor.from_sparse((2, 2), [((0, 0), Fraction(huge))])
        with self.assertRaises(alg.AlgebraSecurityError):
            tu.SparseOrderNTensor(shape=(2, 2), entries=(((0, 0), Fraction(huge)),), name="huge")
        with self.assertRaises(alg.AlgebraSecurityError):
            tu.verify_un_cumulant_cancellation_cert([Fraction(huge)], Fraction(1))
        with self.assertRaises(alg.AlgebraSecurityError):
            tu.verify_exact_gram_distance_cert([[0], [huge]], [huge * huge])


if __name__ == "__main__":
    unittest.main()
