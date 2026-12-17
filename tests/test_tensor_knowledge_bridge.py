"""Adversarial mathematical, security, L4 discovery, and bridge tests
(Theorem O: Order-4 per_4 vs det_4 Reshaped Koszul & Theorem P: Certified Tensor Knowledge Store).
"""

from __future__ import annotations

import copy
import hashlib
import json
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
from nagi_tkf import tensor_knowledge_bridge as tkb  # noqa: E402
from nagi_tkf import tensor_tradeoffs as ttr  # noqa: E402
from nagi_tkf import tensor_triangle as tt  # noqa: E402
from nagi_tkf import tensor_universal as tu  # noqa: E402


class TestTensorKnowledgeBridge(unittest.TestCase):
    def test_01_theorem_O_per4_vs_det4_reshaped_koszul_and_char2_drop(self) -> None:
        res = tkb.verify_theorem_O_per4_vs_det4()
        self.assertTrue(res["verified"])
        self.assertEqual(res["per_4_reshaped_koszul_20x20"]["border_rank_lb"], 7)
        self.assertTrue(res["per_4_reshaped_koszul_20x20"]["unimodular_all_characteristics"])
        self.assertEqual(res["det_4_reshaped_koszul_24x24"]["border_rank_lb"], 8)
        self.assertFalse(res["det_4_reshaped_koszul_24x24"]["unimodular_all_characteristics"])
        self.assertEqual(res["det_4_24x24_minor_det"], "16")
        self.assertEqual(res["det_4_K1_rank_F2"], 20)
        self.assertEqual(res["det_4_K1_rank_F3"], 24)
        self.assertEqual(res["per_4_glynn_cp8_Q"]["rank_upper_bound"], 8)
        self.assertEqual(res["per_4_border_cp8_Q"]["border_rank_upper_bound"], 8)
        self.assertTrue(res["per_4_border_cp8_Q"]["unimodular_all_characteristics"])
        self.assertEqual(res["det_4_border_cp8_F2"]["border_rank_upper_bound"], 8)

        # det_4 border CP8 MUST fail over Q and F_3 (only valid mod 2 where det_4 == per_4!)
        det4 = th.make_det4()
        with self.assertRaises(alg.AlgebraSecurityError):
            td.verify_border_cp_cert(det4, tkb.per4_universal_border_cp8_cert())
        with self.assertRaises(alg.AlgebraSecurityError):
            td.verify_border_cp_cert(det4, tkb.per4_universal_border_cp8_cert(mod_prime=3))

        # Glynn Z[1/8] CP8 of per_4 MUST be rejected if smuggled as F_2 CP!
        with self.assertRaises(alg.AlgebraSecurityError):
            tg.verify_cp_cert(th.make_per4(), dict(tkb.per4_glynn_cp8_cert(), mod_prime=2))

    def test_02_theorem_P_store_constructive_compose_transfer_and_deduce(self) -> None:
        store = tkb.TensorKnowledgeStore()
        t6p = tg.make_t6_plus()
        per3 = td.make_per3()
        det3 = td.make_det3()
        h_t6p = store.register_tensor(t6p)
        h_per3 = store.register_tensor(per3)
        h_det3 = store.register_tensor(det3)

        p0 = [[0, 0, 1], [0, 1, 0], [1, 0, 0]]
        i3 = [[1, 0, 0], [0, 1, 0], [0, 0, 1]]
        r_sw = [[0, 1, 0], [1, 0, 0], [0, 0, 1]]

        f1 = store.admit_fact("r1", "RESTRICTION", h_t6p, {"maps": [p0, i3, r_sw]}, dst_tensor_sha256=h_per3)
        f2 = store.admit_fact("r2", "RESTRICTION", h_per3, {"maps": [p0, i3, r_sw]}, dst_tensor_sha256=h_t6p)
        f_cp = store.admit_fact("cp_t6p", "CP_RANK_UB", h_t6p, tg.t6_plus_hadamard_cp_cert())
        f_bcp = store.admit_fact("bcp_per3", "BORDER_RANK_UB", h_per3, td.per3_universal_border_cp_cert())
        f_kos = store.admit_fact("kos_det3", "KOSZUL_BORDER_RANK_LB", h_det3, tg.build_koszul_minor_cert(det3))

        f_comp = store.compose_restrictions("r_comp", f1.fact_id, f2.fact_id)
        self.assertEqual(f_comp.parent_fact_ids, ("r1", "r2"))
        self.assertTrue(f_comp.verified_summary["verified"])

        f_tr_cp = store.transfer_cp_upper_bound("cp_per3", f1.fact_id, f_cp.fact_id)
        self.assertEqual(f_tr_cp.tensor_sha256, h_per3)
        self.assertEqual(f_tr_cp.verified_summary["rank_upper_bound"], 4)

        f_tr_bcp = store.transfer_border_cp_upper_bound("bcp_t6p", f2.fact_id, f_bcp.fact_id)
        self.assertEqual(f_tr_bcp.tensor_sha256, h_t6p)
        self.assertEqual(f_tr_bcp.verified_summary["border_rank_upper_bound"], 4)

        f_nd = store.deduce_non_degeneration("nd_t6p_det3", f_tr_bcp.fact_id, f_kos.fact_id)
        self.assertTrue(f_nd.verified_summary["non_degeneration_proved"])

    def test_03_adversarial_store_and_reshape_forgeries_rejected_fail_closed(self) -> None:
        store = tkb.TensorKnowledgeStore()
        t6p = tg.make_t6_plus()
        per3 = td.make_per3()
        det3 = td.make_det3()
        h_t6p = store.register_tensor(t6p)
        h_per3 = store.register_tensor(per3)
        h_det3 = store.register_tensor(det3)

        p0 = [[0, 0, 1], [0, 1, 0], [1, 0, 0]]
        i3 = [[1, 0, 0], [0, 1, 0], [0, 0, 1]]
        r_sw = [[0, 1, 0], [1, 0, 0], [0, 0, 1]]

        # 1) Unknown kind, duplicate fact_id, unknown tensor, wrong dst_tensor_sha256, tampered cert
        with self.assertRaises(alg.AlgebraSecurityError):
            store.admit_fact("bad_kind", "BOGUS_KIND", h_t6p, {})
        with self.assertRaises(alg.AlgebraSecurityError):
            store.admit_fact("unknown_t", "CP_RANK_UB", "0" * 64, tg.t6_plus_hadamard_cp_cert())
        with self.assertRaises(alg.AlgebraSecurityError):
            store.admit_fact("bad_dst", "CP_RANK_UB", h_t6p, tg.t6_plus_hadamard_cp_cert(), dst_tensor_sha256=h_per3)
        with self.assertRaises(alg.AlgebraSecurityError):
            store.admit_fact("forged_cp", "CP_RANK_UB", h_det3, tg.t6_plus_hadamard_cp_cert())

        # 2) Modular F_2 CP/border-CP cannot be transferred over Q or deduced into Q NON_DEGENERATION
        f_r = store.admit_fact("r_ok", "RESTRICTION", h_t6p, {"maps": [p0, i3, r_sw]}, dst_tensor_sha256=h_per3)
        f_f2_cp = store.admit_fact("cp_f2", "CP_RANK_UB", h_t6p, tg.t6_plus_f2_cp_cert())
        f_f2_bcp = store.admit_fact("bcp_f2", "BORDER_RANK_UB", h_per3, td.per3_universal_border_cp_cert(mod_prime=2))
        f_kos_det3 = store.admit_fact("kos_d3", "KOSZUL_BORDER_RANK_LB", h_det3, tg.build_koszul_minor_cert(det3))

        with self.assertRaises(alg.AlgebraSecurityError):
            store.transfer_cp_upper_bound("tr_f2_cp", f_r.fact_id, f_f2_cp.fact_id)
        with self.assertRaises(alg.AlgebraSecurityError):
            store.deduce_non_degeneration("nd_f2", f_f2_bcp.fact_id, f_kos_det3.fact_id)

        # 3) Mismatched middle tensor in compose_restrictions
        with self.assertRaises(alg.AlgebraSecurityError):
            store.compose_restrictions("bad_comp", f_r.fact_id, f_r.fact_id)

        # 4) Reshape rejects order-3 tensor, non-str name, and middle dimension > MAX_TENSOR_DIM (5*5=25 > 16)
        with self.assertRaises(alg.AlgebraSecurityError):
            tkb.reshape_order4_merge_middle(t6p)
        with self.assertRaises(alg.AlgebraSecurityError):
            tkb.reshape_order4_merge_middle(th.make_w4(), name=0)  # type: ignore[arg-type]
        t5 = tg.ExactTensor.from_sparse((2, 5, 5, 2), [((0, 0, 0, 0), 1)])
        with self.assertRaises(alg.AlgebraSecurityError):
            tkb.reshape_order4_merge_middle(t5)

        # 5) Non-JSON payloads (Fraction/object/tuple keys) and floats (NaN/Inf) MUST raise AlgebraSecurityError!
        valid_cp = tg.t6_plus_hadamard_cp_cert()
        bad_frac_cp = {"terms": [dict(valid_cp["terms"][0], scale=Fraction(1, 4))] + valid_cp["terms"][1:]}
        with self.assertRaises(alg.AlgebraSecurityError):
            store.admit_fact("p1a", "CP_RANK_UB", h_t6p, bad_frac_cp)
        with self.assertRaises(alg.AlgebraSecurityError):
            store.admit_fact("p1b", "CP_RANK_UB", h_t6p, valid_cp, provenance={"v": Fraction(1, 2)})
        with self.assertRaises(alg.AlgebraSecurityError):
            store.admit_fact("p1c", "CP_RANK_UB", h_t6p, valid_cp, provenance={"v": object()})
        with self.assertRaises(alg.AlgebraSecurityError):
            store.admit_fact("p1k", "CP_RANK_UB", h_t6p, valid_cp, provenance={(1, 2): "x"})  # type: ignore[dict-item]
        with self.assertRaises(alg.AlgebraSecurityError):
            store.admit_fact("p1d", "CP_RANK_UB", h_t6p, valid_cp, provenance={"score": float("nan")})
        with self.assertRaises(alg.AlgebraSecurityError):
            store.admit_fact("p1e", "CP_RANK_UB", h_t6p, dict(valid_cp, junk=float("inf")))

        # 6) Returned TensorFact summary & provenance are deeply immutable (cannot corrupt internal store state!)
        f_imm = store.admit_fact("imm_ok", "CP_RANK_UB", h_t6p, valid_cp, provenance={"src": "honest"})
        with self.assertRaises(TypeError):
            f_imm.verified_summary["verified"] = False  # type: ignore[index]
        with self.assertRaises(TypeError):
            f_imm.provenance["src"] = "FORGED"  # type: ignore[index]
        self.assertTrue(store.get_fact("imm_ok").verified_summary["verified"])
        self.assertEqual(store.get_fact("imm_ok").provenance["src"], "honest")

    def test_04_end_to_end_real_ntkf_bridge_suite(self) -> None:
        res = tkb.run_knowledge_bridge_discoveries(
            _REPO_ROOT / "examples" / "openai-sac-atg.ntkf",
            _REPO_ROOT / "examples" / "nagi-npt-cqa.ntkf",
        )
        self.assertEqual(res["theorem_O_order4_reshaped_koszul_per4_vs_det4"]["det_4_24x24_minor_det"], "16")
        self.assertEqual(res["theorem_P_certified_tensor_knowledge_store"]["transferred_cp_per3_ub"], 4)
        self.assertEqual(res["theorem_P_certified_tensor_knowledge_store"]["transferred_bcp_t6p_ub"], 4)
        self.assertTrue(res["theorem_P_certified_tensor_knowledge_store"]["deduced_non_degeneration_T6p_to_T15"]["valid_all_characteristics"])

    def test_05_unified_l4_discovery_and_cross_order_security_guards(self) -> None:
        # Unimodular q=6 Koszul minor and C4(3) order-4 size guard
        r6 = tt.verify_tc_koszul_axis_detection(6, 2, 2)
        self.assertTrue(r6["mode_B_unimodular"])
        self.assertEqual(r6["mode_B_border_rank_lb"], 7)
        with self.assertRaises(alg.AlgebraSecurityError):
            th.make_c4_square(3)

        # Unified store + automated L4 discovery (deduces CW_4 !|> V_3 via Border Apolarity!)
        store, l4 = tkb.build_unified_tensor_store(_REPO_ROOT / "examples" / "nagi-tkf-discoveries.ntkf")
        self.assertTrue(l4["converged"])
        self.assertGreaterEqual(l4["discovered_count"], 1)
        nd_facts = [f for f in store.list_facts() if f.kind == "NON_DEGENERATION"]
        self.assertGreaterEqual(len(nd_facts), 1)
        # Every deduced NON_DEGENERATION MUST be strictly same-order
        for fact in nd_facts:
            assert fact.tensor_sha256 is not None and fact.dst_tensor_sha256 is not None
            o_src = len(store.get_tensor(fact.tensor_sha256).shape)
            o_dst = len(store.get_order_n_tensor(fact.dst_tensor_sha256).shape)
            self.assertEqual(o_src, o_dst)
        self.assertTrue(
            any(f.verified_summary.get("method") == "BORDER_APOLARITY_OBSTRUCTION" for f in nd_facts)
        )

        # Snapshot zero-trust round-trip & hostile tampering rejections
        snap = store.export_snapshot()
        replayed = tkb.TensorKnowledgeStore.verify_snapshot(snap)
        self.assertEqual(replayed.export_snapshot()["store_sha256"], snap["store_sha256"])

        def _reseal_snap(d: dict) -> dict:
            out = {k: v for k, v in d.items() if k != "store_sha256"}
            raw = json.dumps(out, sort_keys=True, separators=(",", ":"), ensure_ascii=True, allow_nan=False).encode("utf-8")
            out["store_sha256"] = hashlib.sha256(raw).hexdigest()
            return out

        bad_snap_id = copy.deepcopy(snap)
        bad_snap_id["facts"][0]["fact_id"] = "tampered_id"
        with self.assertRaises(alg.AlgebraSecurityError):
            tkb.TensorKnowledgeStore.verify_snapshot(bad_snap_id)

        bad_snap_extra = copy.deepcopy(snap)
        bad_snap_extra["smuggled_field"] = "evil"
        with self.assertRaises(alg.AlgebraSecurityError):
            tkb.TensorKnowledgeStore.verify_snapshot(_reseal_snap(bad_snap_extra))

        bad_snap_dup = copy.deepcopy(snap)
        bad_snap_dup["exact_tensors"].append(copy.deepcopy(bad_snap_dup["exact_tensors"][0]))
        with self.assertRaises(alg.AlgebraSecurityError):
            tkb.TensorKnowledgeStore.verify_snapshot(_reseal_snap(bad_snap_dup))

        # Cross-order NON_DEGENERATION (order-3 CW_4 vs order-4 V_4) rejected fail-closed
        s = tkb.TensorKnowledgeStore()
        h_cw4 = s.register_tensor(td.make_cw_q(4))
        h_v4 = s.register_order_n_tensor(tu.make_universal_v(4))
        h_v3 = s.register_order_n_tensor(tu.make_universal_v(3))
        s.admit_fact("ub_cw4", "BORDER_RANK_UB", h_cw4, td.cw_q_universal_border_cp_cert(4))
        s.admit_fact("lb_v4", "BORDER_APOLARITY_LB", h_v4, {"claimed_border_rank_lb": 11})
        with self.assertRaises(alg.AlgebraSecurityError):
            s.deduce_non_degeneration("bad_cross_order_nd", "ub_cw4", "lb_v4")

        # Non-positive BORDER_APOLARITY_LB and malformed PARTITION_PIGEONHOLE_LB rejected
        for bad_lb in (-5, 0):
            with self.assertRaises(alg.AlgebraSecurityError):
                s.admit_fact(f"bad_ap_{bad_lb}", "BORDER_APOLARITY_LB", h_v3, {"claimed_border_rank_lb": bad_lb})
        with self.assertRaises(alg.AlgebraSecurityError):
            s.admit_fact("bad_pig1", "PARTITION_PIGEONHOLE_LB", None, {"n": 128, "nnz_cap": 128, "max_abs_coeff": "1" * 2000})
        with self.assertRaises(alg.AlgebraSecurityError):
            s.admit_fact("bad_pig2", "PARTITION_PIGEONHOLE_LB", None, {"n": 128, "nnz_cap": 128, "max_abs_coeff": "not_an_int"})

        # SparseOrderNTensor.from_canonical_dict rejects duplicates, unsorted, zero, extra keys
        for bad_t in (
            {"kind": "sparse_order_n", "name": "t", "shape": [2, 2, 2], "entries": [[[0, 0, 0], "1"], [[0, 0, 0], "2"]]},
            {"kind": "sparse_order_n", "name": "t", "shape": [2, 2, 2], "entries": [[[0, 0, 1], "1"], [[0, 0, 0], "2"]]},
            {"kind": "sparse_order_n", "name": "t", "shape": [2, 2, 2], "entries": [[[0, 0, 0], "0"]]},
            {"kind": "sparse_order_n", "name": "t", "shape": [2, 2, 2], "entries": [[[0, 0, 0], "1"]], "extra": 1},
        ):
            with self.assertRaises(alg.AlgebraSecurityError):
                tu.SparseOrderNTensor.from_canonical_dict(bad_t)


if __name__ == "__main__":
    unittest.main(verbosity=2)
