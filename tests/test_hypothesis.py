"""Tests for finite conditional hypotheses (NTKF-HYP/1) and strict epistemic quarantine."""

from __future__ import annotations

import itertools
import json
import pathlib
import subprocess
import sys
import tempfile
import unittest

from nagi_tkf.hypothesis import MAX_INTEGER, evaluate

REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]


def _hyp(name: str = "gain", conditions: list | None = None, claim: list | None = None) -> dict:
    return {
        "id": name,
        "assumptions": [] if conditions is None else conditions,
        "claim": ["saving", ">", 0] if claim is None else claim,
    }


class TestHypothesis(unittest.TestCase):
    def test_scopes_isolated_and_counterexample_index_absolute(self) -> None:
        hyps = [
            _hyp("positive", [["x", ">", 0]]),
            _hyp("negative", [["x", "<", 0]]),
            _hyp("zero", [["x", "==", 0]]),
        ]
        obs = [{"x": 1, "saving": 3}, {"x": -1, "saving": 1}, {"x": -2, "saving": 0}, {"x": -4, "saving": -1}]
        rows = evaluate(hyps, obs)
        self.assertEqual([r["id"] for r in rows], ["positive", "negative", "zero"])
        self.assertEqual([r["status"] for r in rows], ["SUPPORTED", "REFUTED", "UNTESTED"])
        self.assertEqual(len({r["scope_sha256"] for r in rows}), 3)
        self.assertEqual(rows[1]["first_counterexample"], 2)
        self.assertEqual(rows[1]["applicable"], 3)
        self.assertEqual(rows[1]["support"], 1)
        self.assertEqual(rows[1]["counterexamples"], 2)
        self.assertIsNone(rows[2]["first_counterexample"])
        self.assertEqual(rows, evaluate(hyps[::-1], obs)[::-1])

    def test_empty_evidence_and_canonical_scope_identity(self) -> None:
        self.assertEqual(evaluate([_hyp()], [])[0]["status"], "UNTESTED")
        self.assertEqual(evaluate([], []), [])
        a = _hyp("left", [["x", ">=", -1], ["x", "!=", -1], ["x", "!=", 8]])
        b = _hyp("right", [["x", "!=", 8], ["x", ">", -1]], ["x", "==", 4])
        first, second = evaluate([a, b], [])
        self.assertEqual(first["scope_sha256"], second["scope_sha256"])
        self.assertEqual(len(first["scope_sha256"]), 64)
        a["assumptions"][0][2] = 100
        self.assertEqual(first["assumptions"][0][2], -1)

    def test_reject_contradictory_scopes(self) -> None:
        for conds in (
            [(">", 0), ("<", 1)],
            [("==", 5), ("!=", 5)],
            [(">=", 1), ("<=", 2), ("!=", 2), ("!=", 1)],
            [(">", MAX_INTEGER)],
            [("<", -MAX_INTEGER)],
        ):
            with self.subTest(conds=conds), self.assertRaises(ValueError):
                evaluate([_hyp(conditions=[["x", op, n] for op, n in conds])], [])

    def test_exhaustive_finite_domain_crosscheck(self) -> None:
        preds = list(itertools.product([">", "<", "==", "!=", ">=", "<="], range(-2, 3)))
        domain = [{"saving": n} for n in range(-2, 3)]

        def _ok(n: int, op: str, k: int) -> bool:
            return {">": n > k, "<": n < k, "==": n == k, "!=": n != k, ">=": n >= k, "<=": n <= k}[op]

        for a, b in itertools.product(preds, repeat=2):
            expected = [n for n in range(-2, 3) if _ok(n, *a) and _ok(n, *b)]
            conds = [["saving", ">=", -2], ["saving", "<=", 2], ["saving", *a], ["saving", *b]]
            if not expected:
                with self.assertRaises(ValueError):
                    evaluate([_hyp(conditions=conds)], domain)
            else:
                (row,) = evaluate([_hyp(conditions=conds)], domain)
                self.assertEqual(row["applicable"], len(expected))
                self.assertEqual(row["support"], sum(n > 0 for n in expected))

    def test_reject_untrusted_inputs_and_boundaries(self) -> None:
        for invalid in (True, False, 1.0, "0", None, {}, [], MAX_INTEGER + 1, -MAX_INTEGER - 1):
            with self.assertRaises(ValueError):
                evaluate([_hyp()], [{"saving": invalid}])  # type: ignore[dict-item]
            with self.assertRaises(ValueError):
                evaluate([_hyp(claim=["saving", "==", invalid])], [])
        for bad in (
            _hyp("a b"),
            _hyp("a\n"),
            _hyp("x" * 33),
            _hyp("nonascii_z\u017c"),
            _hyp(claim=["x", "in", 1]),
            _hyp(claim=["x)", "==", 0]),
            _hyp(claim=["x", "<"]),
            _hyp(claim=("x", "<", 1)),  # type: ignore[arg-type]
            _hyp(conditions={}),  # type: ignore[arg-type]
            {**_hyp(), "extra": 0},
            {"id": "a"},
        ):
            with self.assertRaises(ValueError):
                evaluate([bad], [])
        with self.assertRaises(ValueError):
            evaluate([_hyp(), _hyp()], [])
        with self.assertRaises(ValueError):
            evaluate([_hyp()], [{"other": 1}])
        with self.assertRaises(ValueError):
            evaluate([_hyp()], [{"saving": 1}, {"unknown": 2}])
        self.assertEqual(evaluate([_hyp("a" * 32)], [{"saving": MAX_INTEGER}] * 128)[0]["support"], 128)
        with self.assertRaises(ValueError):
            evaluate([_hyp(f"h{i}") for i in range(17)], [])
        with self.assertRaises(ValueError):
            evaluate([_hyp()], [{"saving": 1}] * 129)
        with self.assertRaises(ValueError):
            evaluate([_hyp(conditions=[["x", ">", 0]] * 7)], [])
        with self.assertRaises(ValueError):
            evaluate([], [{f"v{i}": 1 for i in range(17)}])

    def test_cli_hyp_assess_rejects_floats_and_duplicate_keys(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            p = pathlib.Path(td) / "obs.json"
            p.write_text(
                json.dumps({"hypotheses": [_hyp("pos", [["x", ">", 0]])], "observations": [{"x": 1, "saving": 5}]}),
                encoding="utf-8",
            )
            ok = subprocess.run([sys.executable, "-B", str(REPO_ROOT / "tkf.py"), "hyp", "assess", str(p)], capture_output=True, check=False)
            self.assertEqual(ok.returncode, 0, ok.stderr.decode("utf-8", errors="replace"))
            out = json.loads(ok.stdout)
            self.assertEqual(out[0]["status"], "SUPPORTED")

            p_dup = pathlib.Path(td) / "dup.json"
            p_dup.write_text('{"hypotheses":[],"observations":[{"x":1,"x":2}]}', encoding="utf-8")
            bad = subprocess.run([sys.executable, "-B", str(REPO_ROOT / "tkf.py"), "hyp", "assess", str(p_dup)], capture_output=True, check=False)
            self.assertNotEqual(bad.returncode, 0)


if __name__ == "__main__":
    unittest.main()
