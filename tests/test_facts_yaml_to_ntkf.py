"""Unit and adversarial tests for tools/facts_yaml_to_ntkf.py and examples/amdgpu-wddm-facts.ntkf."""

from __future__ import annotations

import pathlib
import sys
import tempfile
import unittest
from unittest.mock import patch

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "tools"))

import facts_yaml_to_ntkf as conv  # noqa: E402
from nagi_tkf import core as tc  # noqa: E402
from nagi_tkf import mmap_engine as me  # noqa: E402
from nagi_tkf import tensor_factor as tf  # noqa: E402


class FactsYamlToNtkfTests(unittest.TestCase):
    def test_synthetic_facts_yaml_compiles_deterministically_and_queries(self):
        hw_yaml = (
            "area: hardware\n"
            "facts:\n"
            "  - id: M1\n"
            "    status: CONFIRMED\n"
            "    date: 2026-12-01\n"
            "    claim: \"gfx1013 unified GDDR6 bandwidth reaches 388 GB/s\"\n"
            "    detail: \"Measured across 256-bit bus with 32B channels.\"\n"
            "    edges: []\n"
            "  - id: M2\n"
            "    status: MEASURED\n"
            "    date: 2026-12-02\n"
            "    claim: \"Large 2 MiB VRAM pages cut TLB misses on gfx1013\"\n"
            "    detail: \"Verified on WDDM2 VidMm and llama-bench.\"\n"
            "    edges:\n"
            "      - {\"type\": \"uses\", \"to\": \"M1\"}\n"
            "      - {\"type\": \"uses\", \"to\": \"M1\"}\n"
            "  - id: M3\n"
            "    status: REFUTED\n"
            "    date: 2026-12-03\n"
            "    claim: \"Legacy hypothesis that BAR0 is coherent with VRAM\"\n"
            "    edges: [{\"type\": \"refutes\", \"to\": \"M2\"}]\n"
        )
        with tempfile.TemporaryDirectory() as tmp:
            tdir = pathlib.Path(tmp)
            (tdir / "hardware.yaml").write_text(hw_yaml, encoding="utf-8")
            doc1, raw1 = conv.compile_facts_dir_to_ntkf(tdir, rank=4, max_concepts=32)
            doc2, raw2 = conv.compile_facts_dir_to_ntkf(tdir, rank=4, max_concepts=32)
            self.assertEqual(raw1, raw2)
            self.assertTrue(doc1.embed_boot)
            self.assertEqual(len(doc1.nodes), 5)  # ROOT + 1 area + 3 facts
            self.assertEqual(len(doc1.knowledge_records), 1)
            stmt = doc1.knowledge_records[0].statement
            meta = doc1.knowledge_records[0].metadata
            self.assertEqual(stmt["facts"], 3)
            self.assertEqual(stmt["refuted"], 1)
            # Duplicate uses edge M2->M1 must deduplicate consistently in ECSR, RELT, and KOBJ.
            self.assertEqual(stmt["typed_edges"], 2)
            self.assertEqual(meta["uses_edges"], 1)
            self.assertEqual(meta["refutes_edges"], 1)

            out_file = tdir / "facts.ntkf"
            out_file.write_bytes(raw1)
            with me.MmapTKF(out_file) as mm:
                cone = mm.cone_zero_copy("fact:M2", max_depth=2)
                self.assertGreaterEqual(len(cone["cone_nodes"]), 2)
                qres = tf.semantic_query(doc1, "gfx1013 vram", top=2)
                self.assertTrue(qres["top_nodes"])

    def test_adversarial_parser_security_and_invariant_rejections(self):
        with tempfile.TemporaryDirectory() as tmp:
            tdir = pathlib.Path(tmp)

            # 1. Invalid rank / max_concepts rejected fail-closed.
            (tdir / "a.yaml").write_text("area: a\nfacts: []\n", encoding="utf-8")
            for bad_rank in (0, -1, tc.MAX_FACT_RANK + 1, True):
                with self.assertRaises(ValueError):
                    conv.compile_facts_dir_to_ntkf(tdir, rank=bad_rank)  # type: ignore[arg-type]
            for bad_mc in (0, -2, tc.MAX_FACT_CONCEPTS + 1, False):
                with self.assertRaises(ValueError):
                    conv.compile_facts_dir_to_ntkf(tdir, max_concepts=bad_mc)  # type: ignore[arg-type]

            # 2. Empty area compiles cleanly with 0 facts and 0 concepts.
            empty_doc, empty_raw = conv.compile_facts_dir_to_ntkf(tdir, rank=2, max_concepts=8)
            self.assertEqual(tc.encode_tkf(empty_doc), empty_raw)
            self.assertEqual(empty_doc.knowledge_records[0].statement["facts"], 0)

            # 3. Duplicate fact ID rejected fail-closed.
            (tdir / "a.yaml").write_text(
                "area: a\nfacts:\n"
                "  - id: M1\n    status: CONFIRMED\n    claim: \"first\"\n    edges: []\n"
                "  - id: M1\n    status: MEASURED\n    claim: \"second\"\n    edges: []\n",
                encoding="utf-8",
            )
            with self.assertRaisesRegex(ValueError, "Duplicate fact id"):
                conv.compile_facts_dir_to_ntkf(tdir, rank=2, max_concepts=8)

            # 4. Self-edge rejected fail-closed.
            (tdir / "a.yaml").write_text(
                "area: a\nfacts:\n"
                "  - id: M1\n    status: CONFIRMED\n    claim: \"self\"\n"
                "    edges:\n      - {\"type\": \"uses\", \"to\": \"M1\"}\n",
                encoding="utf-8",
            )
            with self.assertRaisesRegex(ValueError, "Self-edge"):
                conv.compile_facts_dir_to_ntkf(tdir, rank=2, max_concepts=8)

            # 5. Unknown edge type rejected fail-closed.
            (tdir / "a.yaml").write_text(
                "area: a\nfacts:\n"
                "  - id: M1\n    status: CONFIRMED\n    claim: \"one\"\n"
                "    edges:\n      - {\"type\": \"bogus\", \"to\": \"M2\"}\n",
                encoding="utf-8",
            )
            with self.assertRaisesRegex(ValueError, "unknown edge type"):
                conv.compile_facts_dir_to_ntkf(tdir, rank=2, max_concepts=8)

            # 6. Stray edge after 'edges: []' and misindented line rejected fail-closed.
            (tdir / "a.yaml").write_text(
                "area: a\nfacts:\n"
                "  - id: M1\n    status: CONFIRMED\n    claim: \"one\"\n"
                "    edges: []\n      - {\"type\": \"uses\", \"to\": \"M2\"}\n",
                encoding="utf-8",
            )
            with self.assertRaisesRegex(ValueError, "outside an open edges list"):
                conv.compile_facts_dir_to_ntkf(tdir, rank=2, max_concepts=8)

            (tdir / "a.yaml").write_text(
                "area: a\nfacts:\n"
                "  - id: M1\n   bad_indent: \"oops\"\n",
                encoding="utf-8",
            )
            with self.assertRaisesRegex(ValueError, "unrecognized or misindented"):
                conv.compile_facts_dir_to_ntkf(tdir, rank=2, max_concepts=8)

            # 7. Non-UTF-8 input rejected fail-closed.
            (tdir / "a.yaml").write_bytes(b"\xff\xfeinvalid")
            with self.assertRaisesRegex(ValueError, "not valid UTF-8"):
                conv.compile_facts_dir_to_ntkf(tdir, rank=2, max_concepts=8)

            # 8. Per-artifact unresolved_refs attribution + DEL/C1/bidi stripping.
            (tdir / "a.yaml").write_text(
                "area: a\nfacts:\n"
                "  - id: M1\n    status: CONFIRMED\n"
                "    claim: \"clean\\u007f\\u0085\\u202eclaim\"\n    edges: []\n",
                encoding="utf-8",
            )
            (tdir / "b.yaml").write_text(
                "area: b\nfacts:\n"
                "  - id: M2\n    status: MEASURED\n    claim: \"ref missing\"\n"
                "    edges:\n      - {\"type\": \"uses\", \"to\": \"M999\"}\n",
                encoding="utf-8",
            )
            doc_unres, raw_unres = conv.compile_facts_dir_to_ntkf(tdir, rank=2, max_concepts=8)
            self.assertEqual(tc.encode_tkf(doc_unres), raw_unres)
            self.assertEqual(doc_unres.coverage[0].unresolved_refs, 0)
            self.assertEqual(doc_unres.coverage[1].unresolved_refs, 1)

            # 9. Symlink directory, symlink input file, and symlink output path rejected fail-closed.
            with patch.object(pathlib.Path, "is_symlink", lambda p: p == tdir):
                with self.assertRaisesRegex(ValueError, "non-symlink directory"):
                    conv.compile_facts_dir_to_ntkf(tdir, rank=2, max_concepts=8)
            with patch.object(pathlib.Path, "is_symlink", lambda p: p.name == "a.yaml"):
                with self.assertRaisesRegex(ValueError, "Refusing symlink input"):
                    conv.compile_facts_dir_to_ntkf(tdir, rank=2, max_concepts=8)
            out_target = tdir / "out.ntkf"
            with patch.object(pathlib.Path, "is_symlink", lambda p: p == out_target):
                with self.assertRaisesRegex(ValueError, "Refusing symlink output"):
                    conv.main(["--facts-dir", str(tdir), "--out", str(out_target)])

    def test_bundled_amdgpu_wddm_facts_container_verifies_and_queries(self):
        bundled = ROOT / "examples" / "amdgpu-wddm-facts.ntkf"
        self.assertTrue(bundled.is_file(), f"missing {bundled}")
        raw = bundled.read_bytes()
        doc = tc.decode_tkf(raw)
        self.assertEqual(tc.encode_tkf(doc), raw)
        self.assertTrue(doc.embed_boot)
        self.assertEqual(len(doc.artifacts), 8)
        self.assertGreaterEqual(len(doc.nodes), 900)
        self.assertGreaterEqual(len(doc.edges.dst), 1400)
        self.assertEqual(len(doc.edge_roles), len(doc.edges.dst))
        self.assertEqual(len(doc.knowledge_records), 1)
        with me.MmapTKF(bundled) as mm:
            cone = mm.cone_zero_copy("fact:M934", max_depth=3)
            self.assertGreaterEqual(len(cone["cone_nodes"]), 2)


if __name__ == "__main__":
    unittest.main()
