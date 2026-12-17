"""Tests for bounded reversible exploration trials on native 20-section NAGI-TKF v1-rc1."""

from __future__ import annotations

import json
import pathlib
import subprocess
import sys
import tempfile
import unittest

from nagi_tkf import core, expl_agent as agent, exploration as ex, gain
from nagi_tkf.mmap_engine import MmapTKF

REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]
NPT_EXAMPLE = REPO_ROOT / "examples" / "nagi-npt-cqa.ntkf"
POS1_EXAMPLE = REPO_ROOT / "conformance" / "valid" / "pos_01_minimal_semantic.ntkf"


class TestBoundedExploration(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.start = POS1_EXAMPLE.read_bytes()
        cls.options = {"past": "DDMDPDDD", "salt": 217}
        cls.trial = ex.run(cls.start, future="DDMP", **cls.options)

    def test_blind_precommit_independent_of_future(self) -> None:
        pin = ex.precommit(self.start, horizon=4, **self.options)
        self.assertEqual(self.trial.expl["decision_sha256"], pin["decision_sha256"])
        bad = ex.run(self.start, future="PPPP", **self.options)
        self.assertEqual(bad.expl["decision_sha256"], pin["decision_sha256"])
        self.assertNotEqual(bad.hist["tip"], self.trial.hist["tip"])
        self.assertEqual(bad.expl["plan"], self.trial.expl["plan"])
        self.assertEqual(pin["plan"]["choice"], "D")
        self.assertEqual(agent.plan(horizon=4, policy="greedy", **self.options)["choice"], "inline")

    def test_policy_choices_and_budget_bounds(self) -> None:
        self.assertEqual(agent.plan("MPMMMDMM", 12)["choice"], "M")
        for kwargs in ({"horizon": 1}, {"horizon": 12, "budget": 714}, {"horizon": 12, "margin": 65_535}):
            self.assertEqual(agent.plan(**self.options, **kwargs)["choice"], "inline")
        self.assertEqual(agent.plan("PPPPPPPP", 12)["choice"], "inline")
        self.assertEqual(agent.plan("DDD", 12, budget=715)["choice"], "D")
        with self.assertRaises(ValueError):
            agent.plan("DD", 12, budget=714, policy="D")

    def test_real_stream_costs_commit_and_independent_stream_verifier(self) -> None:
        t = self.trial
        chk = ex.verify_streams(*t.streams())
        self.assertEqual(chk["saved_bytes"], t.expl["outcome"]["net"])
        self.assertEqual(chk["first_positive"], 2)
        self.assertEqual([e["net"] for e in t.hist["events"][:3]], [-715, -225, 449])
        self.assertEqual(t.expl["outcome"]["decision"], "COMMIT")
        assert t.doc.verified_kb is not None
        self.assertIn("opdef:expl_D", t.doc.verified_kb.records)
        self.assertNotIn("opdef:expl_M", t.doc.verified_kb.records)
        self.assertEqual(t.summary()["hypotheses"]["one_hit"], "REFUTED")
        self.assertEqual(t.summary()["hypotheses"]["two_hits"], "SUPPORTED")
        self.assertEqual(t.summary()["hypotheses"]["payoff_M"], "REFUTED")
        self.assertEqual(t.summary()["hypotheses"]["payoff_D"], "SUPPORTED")

        # Tampered or CRLF stream fails independent verifier
        common, inline, sent = t.streams()
        with self.assertRaises(ValueError):
            ex.verify_streams(common, inline, sent.replace(b"\n", b"\r\n"))

        # Hostile PoC 1: cheating reflexive sent stream (lhs == rhs, zero macro/limit) MUST be rejected!
        from nagi_tkf import epistemic_kernel as ek
        cheat_lines = []
        for raw_line in inline.splitlines():
            obj = json.loads(raw_line.decode("ascii"))
            rhs = obj["statement"]["rhs"]
            cheat_rec = ek.KnowledgeRecord(
                record_id=obj["record_id"],
                kind="SOLUTION",
                title=obj["title"],
                assumptions=(),
                uses=(),
                statement={"family": obj["statement"]["family"], "lhs": rhs, "rhs": rhs},
                steps=({"rule": "POLY_EQ", "lhs": rhs, "rhs": rhs},),
            )
            cheat_lines.append(gain.canonical(cheat_rec.to_dict()) + b"\n")
        with self.assertRaises(ValueError):
            ex.verify_streams(common, inline, b"".join(cheat_lines))

        # Hostile PoC 2a: OBLIGATION in inline rejected
        obl_rec = ek.KnowledgeRecord(
            record_id="sol:fake_obl",
            kind="OBLIGATION",
            title="Fake obligation",
            assumptions=(),
            uses=(),
            statement={"rhs": ek.e_const(1)},
            steps=(),
        )
        triv_rec = ek.KnowledgeRecord(
            record_id="sol:fake_obl",
            kind="SOLUTION",
            title="Trivial",
            assumptions=(),
            uses=(),
            statement={"lhs": ek.e_const(1), "rhs": ek.e_const(1)},
            steps=({"rule": "POLY_EQ", "lhs": ek.e_const(1), "rhs": ek.e_const(1)},),
        )
        with self.assertRaises(ValueError):
            ex.verify_streams(b"", gain.canonical(obl_rec.to_dict()) + b"\n", gain.canonical(triv_rec.to_dict()) + b"\n")

        # Hostile PoC 2b: non-lhs/rhs LOCAL_EXTREMUM_CERT mismatch rejected (no None == None bypass)
        x = ek.e_var("x")
        ext_in = ek.KnowledgeRecord(
            record_id="sol:ext",
            kind="SOLUTION",
            title="min (x-5)^2",
            assumptions=(),
            uses=(),
            statement={"opt_kind": "min", "x_star": "5", "opt_value": "0"},
            steps=(
                {
                    "rule": "LOCAL_EXTREMUM_CERT",
                    "objective": ek.e_pow(ek.e_sub(x, ek.e_const(5)), 2),
                    "var": "x",
                    "x_star": "5",
                    "opt_kind": "min",
                    "opt_value": "0",
                    "even_order_k": 1,
                    "q_witness": ek.e_const(1),
                },
            ),
        )
        ext_sent = ek.KnowledgeRecord(
            record_id="sol:ext",
            kind="SOLUTION",
            title="min x^2",
            assumptions=(),
            uses=(),
            statement={"opt_kind": "min", "x_star": "0", "opt_value": "0"},
            steps=(
                {
                    "rule": "LOCAL_EXTREMUM_CERT",
                    "objective": ek.e_pow(x, 2),
                    "var": "x",
                    "x_star": "0",
                    "opt_kind": "min",
                    "opt_value": "0",
                    "even_order_k": 1,
                    "q_witness": ek.e_const(1),
                },
            ),
        )
        with self.assertRaises(ValueError):
            ex.verify_streams(b"", gain.canonical(ext_in.to_dict()) + b"\n", gain.canonical(ext_sent.to_dict()) + b"\n")

    def test_audit_regressions_grace_review_and_pilot_collision_precommit(self) -> None:
        # PoC 10: grace > horizon rejected
        with self.assertRaises(ValueError):
            agent.plan("DD", horizon=4, grace=5)

        # PoC 11: malformed decision dict raises ValueError (not KeyError)
        for bad_dec in ({}, {"choice": "D"}, {"choice": "D", "horizon": 4, "grace": 4, "candidates": {}}):
            with self.assertRaises(ValueError):
                agent.review(bad_dec, "PP", "shared")

        # PoC 7: parent colliding with calibration pilot claim rejected right at precommit()
        import dataclasses
        from nagi_tkf import expl_algebra as alg
        pilot0 = dataclasses.replace(alg.pilots()[0], record_id="sol:user_dup_pilot")
        bad_parent = core.with_epistemic_payload(self.start, [pilot0])
        with self.assertRaises(core.TKFSecurityError):
            ex.precommit(bad_parent, horizon=4, **self.options)

    def test_rollback_carries_sunk_cost_and_wait_vs_early_stop(self) -> None:
        rb = ex.run(self.start, future="DPPP", **self.options)
        out = rb.expl["outcome"]
        self.assertEqual(out["decision"], "ROLLBACK")
        self.assertEqual(out["net"], -225)
        self.assertEqual(out["retained_net"], 0)
        self.assertEqual(rb.fallback(), rb.active_ntkf)
        self.assertEqual(ex.replay(rb.active_ntkf, rb.ledger_bytes).origin, self.start)
        assert rb.doc.verified_kb is not None
        self.assertNotIn("opdef:expl_D", rb.doc.verified_kb.records)

        early = ex.run(self.start, future="PPPDDD", grace=3, **self.options)
        self.assertEqual((early.expl["outcome"]["decision"], early.expl["outcome"]["exit_step"], early.expl["outcome"]["net"]), ("ROLLBACK", 3, -715))
        self.assertEqual(early.summary()["hypotheses"]["payoff_D"], "SUPPORTED")
        self.assertEqual(early.summary()["hypotheses"]["two_hits"], "UNTESTED")

        # Default grace == horizon waits through PPP and commits on DDD
        waited = ex.run(self.start, future="PPPDDD", **self.options)
        self.assertEqual(waited.expl["outcome"]["decision"], "COMMIT")
        self.assertEqual(waited.expl["plan"]["grace"], 6)

    def test_idle_sunk_cost_review_and_conditional_guards(self) -> None:
        plan_obj = agent.plan(horizon=12, **self.options)
        self.assertEqual(agent.review(plan_obj, "PPP", "shared")["action"], "KEEP")
        self.assertEqual(agent.review(plan_obj, "PPP", "fresh")["action"], "DROP")
        self.assertEqual(agent.review(plan_obj, "PPP", "fresh")["marginal_on_sample"], -616)
        for bad_prefix in ("D", "P" * 12):
            with self.assertRaises(ValueError):
                agent.review(plan_obj, bad_prefix)

        with self.assertRaises(ValueError):
            ex.precommit(
                self.start,
                horizon=12,
                **self.options,
                guards=[{"id": "bad", "assumptions": [], "claim": ["typo", "<", 1]}],
            )

        for cond, expected_status, expected_state in ((5, "UNTESTED", "ROLLBACK"), (1, "REFUTED", "ROLLBACK"), (2, "SUPPORTED", "COMMIT")):
            g = [{"id": "extra", "assumptions": [["step", "==", cond]], "claim": ["net", ">", 0]}]
            t = ex.run(self.start, future="DDMP", guards=g, **self.options)
            self.assertEqual(t.summary()["hypotheses"]["extra"], expected_status)
            self.assertEqual(t.expl["outcome"]["decision"], expected_state)
            self.assertNotEqual(self.trial.hist["anchor"], t.hist["anchor"])

    def test_hash_chain_replay_and_reject_rehashed_lies(self) -> None:
        t = self.trial
        parent = t.expl["decision_sha256"]
        for seq, event in enumerate(t.hist["events"]):
            self.assertEqual(event["parent"], parent)
            self.assertEqual(event["seq"], seq)
            parent = gain.key(event)
        self.assertEqual(parent, t.hist["tip"])
        self.assertEqual(ex.replay(t.active_ntkf, t.ledger_bytes, expect_tip=parent).active_ntkf, t.active_ntkf)
        for opt in ("expect_tip", "expect_decision"):
            with self.assertRaises(ValueError):
                ex.replay(t.active_ntkf, t.ledger_bytes, **{opt: "0" * 64})
        self.assertEqual(len(core.decode_tkf(t.fallback(2)).knowledge_records), len(t.common) + 2)
        with self.assertRaises(ValueError):
            t.fallback(5)

        # Mutating ANY ledger section (even with recomputed HIST hash chain) fails replay!
        for field in ("gain", "expl", "hyp", "hist"):
            with self.subTest(tampered=field):
                obj = json.loads(t.ledger_bytes.decode("ascii"))
                if field == "gain":
                    obj["gain"]["records"] += 1
                elif field == "expl":
                    obj["expl"]["outcome"]["sent_bytes"] -= 1
                elif field == "hyp":
                    obj["hyp"]["tests"][0]["status"] = "REFUTED"
                elif field == "hist":
                    obj["hist"]["events"][1]["net"] += 1
                    cur = obj["hist"]["anchor"]
                    for ev in obj["hist"]["events"]:
                        ev["parent"] = cur
                        cur = gain.key(ev)
                    obj["hist"]["tip"] = cur
                fake_ledger = gain.canonical(obj) + b"\n"
                with self.assertRaises(core.TKFSecurityError):
                    ex.replay(t.active_ntkf, fake_ledger)

        # Non-canonical whitespace in ledger rejected fail-closed
        with self.assertRaises((ValueError, core.TKFSecurityError)):
            ex.replay(t.active_ntkf, t.ledger_bytes.replace(b":", b": ", 1))

    def test_native_v1_rc1_parent_with_boot_mmap_and_cli_end_to_end(self) -> None:
        raw_parent = NPT_EXAMPLE.read_bytes()
        t = ex.run(raw_parent, past="MMM", future="MMM")
        self.assertEqual(ex.verify_streams(*t.streams())["solutions"], 3)
        self.assertEqual(ex.replay(t.active_ntkf, t.ledger_bytes).origin, raw_parent)
        # Active container IS a native 20-section v1-rc1 with preserved embed_boot=True!
        active_doc = core.decode_tkf(t.active_ntkf)
        self.assertTrue(active_doc.embed_boot)
        with MmapTKF(memoryview(t.active_ntkf)) as mm:
            self.assertTrue(mm.has_boot())
            self.assertEqual(mm.boot_bytes(), core.CANONICAL_BOOT_V1)
            self.assertEqual(mm.section_offset(b"ARTS"), 4096)
            self.assertEqual(mm.verify_epistemic().kb_sha256, active_doc.verified_kb.kb_sha256)

        # Nested session on active trial rejected (reserved prefix guard)
        with self.assertRaises(ValueError):
            ex.run(t.active_ntkf, past="MMM", future="M")

        # Full CLI end-to-end (plan -> run -> verify -> replay -> inspect -> restore -> fallback -> streams -> check-streams)
        def _cli(*args: object, ok: bool = True) -> bytes:
            res = subprocess.run(
                [sys.executable, "-B", str(REPO_ROOT / "tkf.py"), *(str(a) for a in args)],
                capture_output=True,
                check=False,
            )
            self.assertEqual(res.returncode == 0, ok, res.stderr.decode("utf-8", errors="replace"))
            return res.stdout

        with tempfile.TemporaryDirectory() as td:
            d = pathlib.Path(td)
            plan_out = json.loads(_cli("expl", "plan", NPT_EXAMPLE, "--past", "DDMDPDDD", "--horizon", "4", "--salt", "217"))
            dec = plan_out["decision_sha256"]
            rev_out = json.loads(_cli("expl", "review", NPT_EXAMPLE, "--past", "DDMDPDDD", "--horizon", "12", "--salt", "217", "--prefix", "PPP", "--delivery", "shared"))
            self.assertEqual(rev_out["review"]["action"], "KEEP")

            out_ntkf = d / "active.ntkf"
            out_ledger = d / "active.trial.json"
            run_out = json.loads(
                _cli(
                    "expl", "run", NPT_EXAMPLE,
                    "--past", "DDMDPDDD", "--future", "DDMP", "--salt", "217",
                    "--expect-decision", dec, "--out", out_ntkf, "--ledger", out_ledger,
                )
            )
            tip = run_out["tip"]
            self.assertEqual(json.loads(_cli("verify", out_ntkf))["status"], "VERIFIED")
            self.assertEqual(json.loads(_cli("expl", "replay", out_ntkf, out_ledger, "--expect-tip", tip))["status"], "VERIFIED")
            insp = json.loads(_cli("expl", "inspect", out_ntkf, out_ledger))
            self.assertEqual(insp["HIST"]["tip"], tip)

            restored = d / "restored.ntkf"
            _cli("expl", "restore", out_ntkf, out_ledger, "--out", restored)
            self.assertEqual(restored.read_bytes(), raw_parent)

            fb = d / "fb2.ntkf"
            _cli("expl", "fallback", out_ntkf, out_ledger, "--step", "2", "--out", fb)
            self.assertEqual(json.loads(_cli("verify", fb))["status"], "VERIFIED")

            sdir = d / "streams"
            sdir.mkdir()
            _cli("expl", "streams", out_ntkf, out_ledger, "--out", sdir)
            chk = json.loads(_cli("expl", "check-streams", sdir / "common.jsonl", sdir / "inline.jsonl", sdir / "sent.jsonl"))
            self.assertEqual(chk["status"], "VERIFIED")
            self.assertEqual(chk["saved_bytes"], run_out["outcome"]["net"])


if __name__ == "__main__":
    unittest.main()
