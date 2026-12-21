"""Unit, adversarial, CLI, and cross-verifier tests for nagi_tkf.quantities."""

from __future__ import annotations

import contextlib
import io
import json
import pathlib
import subprocess
import sys
import tempfile
import unittest
from fractions import Fraction

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from nagi_tkf import cli  # noqa: E402
from nagi_tkf import core as tc  # noqa: E402
from nagi_tkf import epistemic_kernel as ek  # noqa: E402
from nagi_tkf import quantities as qmod  # noqa: E402


def _make_doc_with_quantities(records: list[qmod.QuantityRecord], group: str = "bench") -> tc.TKFDocument:
    kobj = qmod.build_quantity_kobj(group, f"Structured quantities: {group}", records)
    doc = tc.TKFDocument(
        artifacts=[],
        symbols=["Structured Quantities Test", "doc:root"],
        nodes=[
            tc.NodeRec(
                node_id=0,
                kind=tc.NODE_KIND_BY_NAME["ROOT"],
                flags=tc.NODE_FLAG_HAS_LABEL,
                depth=0,
                parent_id=tc.NONE_U32,
                label_sym_id=1,
                title_sym_id=0,
                art_id=tc.NONE_U32,
                src_byte_start=0,
                src_byte_end=0,
                tok_offset=0,
                tok_len=0,
                math_offset=0,
                math_len=0,
            ),
        ],
        tokens=[],
        math_exprs=[],
        mast_nodes=[],
        edges=tc.EdgeCSR(1, (0, 0), (), (), ()),
        hyperedges=tc.HypergraphRec((), (), (0,), (), ()),
        sym_matrix=tc.SymMatrixCSR(1, 2, (0, 0), (), ()),
        features=[0.0] * tc.FEAT_DIMS,
        coverage=[],
        profile=tc.PROFILE_SEMANTIC_TENSOR,
        knowledge_records=(kobj,),
        embed_boot=True,
    )
    raw = tc.encode_tkf(doc)
    return tc.decode_tkf(raw)


class QuantitiesTests(unittest.TestCase):
    def test_parse_and_format_exact_rationals(self):
        self.assertEqual(qmod.parse_exact_rational(42), Fraction(42, 1))
        self.assertEqual(qmod.parse_exact_rational(-7), Fraction(-7, 1))
        self.assertEqual(qmod.parse_exact_rational("74.52"), Fraction(1863, 25))
        self.assertEqual(qmod.parse_exact_rational("-0.125"), Fraction(-1, 8))
        self.assertEqual(qmod.parse_exact_rational("+3.50"), Fraction(7, 2))
        self.assertEqual(qmod.parse_exact_rational("1/3"), Fraction(1, 3))
        self.assertEqual(qmod.parse_exact_rational({"num": 7452, "den": 100}), Fraction(1863, 25))
        self.assertEqual(qmod.parse_exact_rational(Fraction(5, 4)), Fraction(5, 4))

        self.assertEqual(qmod.format_exact_quantity(Fraction(42, 1)), "42")
        self.assertEqual(qmod.format_exact_quantity(Fraction(0, 1)), "0")
        self.assertEqual(qmod.format_exact_quantity(qmod.parse_exact_rational("-0.0")), "0")
        self.assertEqual(qmod.format_exact_quantity(Fraction(1863, 25)), "74.52")
        self.assertEqual(qmod.format_exact_quantity(Fraction(-1, 8)), "-0.125")
        self.assertEqual(qmod.format_exact_quantity(Fraction(1, 3)), "1/3")
        # Bounded decimal places and huge bit-length fallback never trigger 5**N / 4300-digit crash.
        self.assertEqual(qmod.format_exact_quantity(Fraction(1, 1 << 4095)), f"1/{1 << 4095}")
        self.assertEqual(qmod.format_exact_quantity(Fraction(1, 1 << 6200)), f"1/{1 << 6200}")
        huge_frac = qmod.format_exact_quantity(Fraction(1, 1 << 20000))
        self.assertTrue(huge_frac.startswith("1/0x"))
        self.assertEqual(qmod.rational_to_wire(Fraction(7452, 100)), {"num": 1863, "den": 25})

    def test_parse_exact_rational_rejects_floats_bools_overflow_and_malformed(self):
        bad_inputs = [
            74.52,
            0.0,
            float("nan"),
            float("inf"),
            True,
            False,
            "",
            "   ",
            "1e5",
            "74.52.1",
            "1/0",
            "1/-2",
            "abc",
            {"num": 1},
            {"num": 1, "den": 0},
            {"num": 1, "den": -3},
            {"num": True, "den": 1},
            {"num": 1.0, "den": 1},
            {"num": 1, "den": 2, "extra": 3},
            "\u0661\u0662.\u0665",
            "\u0661/1\u0660",
            " 74.52",
            "74.52\n",
            1 << (ek.MAX_RATIONAL_BITS + 1),
            None,
            [1, 2],
        ]
        for bad in bad_inputs:
            with self.assertRaises(ValueError, msg=f"expected ValueError for {bad!r}"):
                qmod.parse_exact_rational(bad)
        # Pre-reduction bit-length guard on huge integers (tested separately to avoid repr() >4300-digit limit).
        with self.assertRaisesRegex(ValueError, "MAX_RATIONAL_BITS"):
            qmod.parse_exact_rational({"num": 1 << 50000, "den": 1 << 50000})

    def test_quantity_record_validation_and_adversarial_rejections(self):
        good = qmod.QuantityRecord.from_raw(
            {
                "id": "M933#0",
                "node": "fact:M933",
                "subject": "Qwen3.6-35B-A3B UD-IQ2_M",
                "metric": "tg128",
                "value": "74.52",
                "unit": "tok/s",
                "relation": "eq",
                "conditions": {"backend": "HIP", "gpu_layers": 99, "warm": True},
                "uncertainty": "0.18",
                "baseline": {"subject": "bc250-rocm", "value": "71.2"},
                "status": "CONFIRMED",
                "date": "2026-10-31",
                "evidence": "../evidence/windows/2026-10-31-hip-llama-parity/README.md",
            }
        )
        qd = good.to_query_dict()
        self.assertEqual(qd["value"], "74.52")
        self.assertEqual(qd["value_rational"], {"num": 1863, "den": 25})
        self.assertEqual(qd["baseline"]["delta"], "3.32")
        self.assertEqual(qd["baseline"]["delta_pct"], "4.66")
        self.assertIsInstance(qd["baseline"]["delta_pct"], str)

        base = {
            "id": "q1",
            "node": "fact:M1",
            "subject": "S",
            "metric": "fps",
            "value": "60",
            "unit": "FPS",
        }
        # Unknown key rejected
        with self.assertRaisesRegex(ValueError, "unknown keys"):
            qmod.QuantityRecord.from_raw({**base, "op": "ADD"})
        # Invalid relation rejected
        with self.assertRaisesRegex(ValueError, "relation"):
            qmod.QuantityRecord.from_raw({**base, "relation": "neq"})
        # Float condition rejected
        with self.assertRaisesRegex(ValueError, "forbids float"):
            qmod.QuantityRecord.from_raw({**base, "conditions": {"temp": 75.5}})
        # Negative uncertainty rejected
        with self.assertRaisesRegex(ValueError, "non-negative"):
            qmod.QuantityRecord.from_raw({**base, "uncertainty": "-0.1"})
        # Invalid calendar date rejected
        with self.assertRaisesRegex(ValueError, "calendar date"):
            qmod.QuantityRecord.from_raw({**base, "date": "2026-02-30"})
        # Bad baseline keys rejected
        with self.assertRaisesRegex(ValueError, "baseline"):
            qmod.QuantityRecord.from_raw({**base, "baseline": {"subject": "x"}})
        # Bidi control chars rejected via tc.validate_symbol_text
        with self.assertRaises(ValueError):
            qmod.QuantityRecord.from_raw({**base, "subject": "evil\u202ename"})
        # Reserved 'op' key in conditions rejected (prevents Expr AST hijacking in Python & Rust).
        with self.assertRaisesRegex(ValueError, "reserved"):
            qmod.QuantityRecord.from_raw({**base, "conditions": {"op": "add"}})
        with self.assertRaisesRegex(ValueError, "reserved"):
            qmod.QuantityRecord.from_raw({**base, "conditions": {"op": "var", "name": "x"}})
        # Oversized condition integer rejected in _parse_conditions.
        with self.assertRaisesRegex(ValueError, "MAX_RATIONAL_BITS"):
            qmod.QuantityRecord.from_raw({**base, "conditions": {"n": 1 << 20000}})
        # Empty / invalid group_id rejected in build_quantity_kobj.
        with self.assertRaisesRegex(ValueError, "group_id"):
            qmod.build_quantity_kobj("", "empty", [])
        with self.assertRaisesRegex(ValueError, "group_id"):
            qmod.build_quantity_kobj("bad group", "bad", [])

    def test_extreme_4096bit_quantities_query_and_unit_case_sensitivity(self):
        # Two valid <=4096-bit records whose spread/delta/ratio exceed 4096 bits must still query cleanly.
        r_hi = qmod.QuantityRecord.from_raw(
            {
                "id": "ext#0",
                "node": "fact:M1",
                "subject": "MaxBound",
                "metric": "energy",
                "value": (1 << 4096) - 1,
                "unit": "mW",
                "baseline": {"subject": "Tiny", "value": {"num": -1, "den": 1 << 4095}},
            }
        )
        r_lo = qmod.QuantityRecord.from_raw(
            {
                "id": "ext#1",
                "node": "fact:M1",
                "subject": "MinBound",
                "metric": "energy",
                "value": {"num": -1, "den": 1 << 4095},
                "unit": "mW",
                "baseline": {"subject": "ZeroBase", "value": 0},
            }
        )
        r_mw = qmod.QuantityRecord.from_raw(
            {
                "id": "ext#2",
                "node": "fact:M1",
                "subject": "Megawatt",
                "metric": "energy",
                "value": 5,
                "unit": "MW",
            }
        )
        doc = _make_doc_with_quantities([r_hi, r_lo, r_mw], group="extreme")

        # Case-sensitive SI unit matching: mW must NOT match MW.
        q_milli = qmod.query_quantities(doc, unit="mW", limit=0)
        self.assertEqual(q_milli["matched"], 2)
        self.assertEqual(q_milli["shown"], 2)
        self.assertFalse(q_milli["truncated"])
        self.assertIn("unit_summary", q_milli)
        self.assertEqual(q_milli["unit_summary"]["unit"], "mW")
        # Baseline == 0 omits ratio_rational and delta_pct cleanly.
        lo_rec = next(r for r in q_milli["records"] if r["id"] == "ext#1")
        self.assertNotIn("ratio_rational", lo_rec["baseline"])
        self.assertNotIn("delta_pct", lo_rec["baseline"])
        # Derived >4096-bit delta/ratio omits *_rational cleanly without crashing.
        hi_rec = next(r for r in q_milli["records"] if r["id"] == "ext#0")
        self.assertNotIn("delta_rational", hi_rec["baseline"])
        self.assertNotIn("ratio_rational", hi_rec["baseline"])

        # Multi-unit result omits unit_summary cleanly.
        q_all = qmod.query_quantities(doc, limit=0)
        self.assertEqual(q_all["matched"], 3)
        self.assertNotIn("unit_summary", q_all)

        # extract_quantities enforces MAX_QUANTITIES_PER_GROUP fail-closed.
        fake_rec = type("Rec", (), {"record_id": "ax:quantities:big", "statement": {"schema": qmod.SCHEMA_VERSION, "records": [{}] * (qmod.MAX_QUANTITIES_PER_GROUP + 1)}})()
        fake_doc = type("Doc", (), {"knowledge_records": (fake_rec,)})()
        with self.assertRaisesRegex(ValueError, "MAX_QUANTITIES_PER_GROUP"):
            qmod.extract_quantities(fake_doc)  # type: ignore[arg-type]

        # CLI rejects empty or duplicate --cond cleanly.
        with tempfile.TemporaryDirectory() as tmp:
            p = pathlib.Path(tmp) / "q.ntkf"
            p.write_bytes(tc.encode_tkf(doc))
            for bad_args in (
                ["quantities", str(p), "--cond", "=v"],
                ["quantities", str(p), "--cond", "k=1", "--cond", "k=2"],
                ["quantities", str(p), "--cond", "noequals"],
            ):
                with self.assertRaises(SystemExit), contextlib.redirect_stderr(io.StringIO()):
                    cli.main(bad_args)

    def test_roundtrip_query_cli_and_duplicate_id_refusal(self):
        r1 = qmod.QuantityRecord.from_raw(
            {
                "id": "M933#0",
                "node": "fact:M933",
                "subject": "Qwen3.6-35B-A3B UD-IQ2_M (run 1)",
                "metric": "tg128",
                "value": "74.52",
                "unit": "tok/s",
                "conditions": {"backend": "HIP", "os": "Windows"},
                "baseline": {"subject": "bc250-rocm Linux", "value": "71.2"},
                "date": "2026-10-31",
            }
        )
        r2 = qmod.QuantityRecord.from_raw(
            {
                "id": "M933#1",
                "node": "fact:M933",
                "subject": "Qwen3.6-35B-A3B UD-IQ2_M (run 2)",
                "metric": "tg128",
                "value": "74.48",
                "unit": "tok/s",
                "conditions": {"backend": "HIP", "os": "Windows"},
                "date": "2026-10-31",
            }
        )
        r3 = qmod.QuantityRecord.from_raw(
            {
                "id": "M776#0",
                "node": "fact:M776",
                "subject": "BC-250 GDDR6 256-bit",
                "metric": "bandwidth",
                "value": "388",
                "unit": "GB/s",
                "conditions": {"os": "Windows"},
                "date": "2026-11-12",
            }
        )
        with self.assertRaisesRegex(ValueError, "duplicate quantity record id"):
            qmod.build_quantity_kobj("dup", "dup", [r1, r1])

        doc = _make_doc_with_quantities([r3, r1, r2])
        self.assertEqual(doc.profile, tc.PROFILE_SEMANTIC_TENSOR)
        self.assertEqual(len(doc.tokens), 0)

        res = qmod.query_quantities(
            doc,
            metric="tg128",
            subject="Qwen3.6",
            conditions={"backend": "hip"},
            min_value="74.49",
            sort_by="value",
            descending=True,
        )
        self.assertEqual(res["total_in_document"], 3)
        self.assertEqual(res["matched"], 1)
        self.assertEqual(res["records"][0]["id"], "M933#0")
        self.assertEqual(res["unit_summary"]["min"], "74.52")
        self.assertEqual(res["unit_summary"]["max"], "74.52")
        self.assertEqual(res["unit_summary"]["spread"], "0")

        res_all_tg = qmod.query_quantities(doc, metric="tg128", sort_by="value", descending=False)
        self.assertEqual([r["id"] for r in res_all_tg["records"]], ["M933#1", "M933#0"])
        self.assertEqual(res_all_tg["unit_summary"]["spread"], "0.04")

        with self.assertRaisesRegex(ValueError, "non-negative"):
            qmod.query_quantities(doc, limit=-1)

        # CLI + clean-room Rust verifier end-to-end check
        with tempfile.TemporaryDirectory() as tmp:
            ntkf_path = pathlib.Path(tmp) / "quantities.ntkf"
            ntkf_path.write_bytes(tc.encode_tkf(doc))

            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                cli.main([
                    "quantities",
                    str(ntkf_path),
                    "--metric", "tg128",
                    "--cond", "os=Windows",
                    "--min", "74.50",
                ])
            parsed = json.loads(buf.getvalue())
            self.assertEqual(parsed["matched"], 1)
            self.assertEqual(parsed["records"][0]["value"], "74.52")

            rust_bin = ROOT / "verifier-rs" / "target" / "release" / (
                "nagi-tkf-verifier.exe" if sys.platform == "win32" else "nagi-tkf-verifier"
            )
            if rust_bin.is_file():
                proc = subprocess.run(
                    [str(rust_bin), str(ntkf_path)],
                    capture_output=True,
                    text=True,
                    check=False,
                )
                self.assertEqual(proc.returncode, 0, msg=f"Rust verifier failed: {proc.stdout}\n{proc.stderr}")


if __name__ == "__main__":
    unittest.main()
