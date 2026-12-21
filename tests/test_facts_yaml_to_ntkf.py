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
from nagi_tkf import quantities as qmod  # noqa: E402
from nagi_tkf import tensor_factor as tf  # noqa: E402


class FactsYamlToNtkfTests(unittest.TestCase):
    def test_synthetic_facts_yaml_compiles_deterministically_and_queries(self):
        long_claim = (
            "On unit A with tester.35 installed, llama-bench runs pp512 at 2157.75 and 2159.37 "
            "for qwen2.5-1.5B Q4_K_M, 578.09 and 39.97 for Qwen3-8B Q8_0, and 662.50 and 74.52 "
            "tokens per second for Qwen3.6-35B-A3B UD-IQ2_M with zero truncation past 200 chars"
        )
        self.assertGreater(len(long_claim), 240)
        hw_yaml = (
            "area: hardware\n"
            "title: \"Hardware facts\"\n"
            "description: \"Verified silicon measurements\"\n"
            "facts:\n"
            "  - id: M1\n"
            "    status: CONFIRMED\n"
            "    date: 2026-12-01\n"
            "    date_from: 2026-11-15\n"
            "    source: \"lab-unit-a\"\n"
            f"    claim: \"{long_claim}\"\n"
            "    status_text: \"CONFIRMED (two invocations, zero regression)\"\n"
            "    detail: \"Measured across 256-bit bus with 32B channels and ggml-hip.dll 8E7D9FD1.\"\n"
            "    why: \"Establishes bandwidth and inference baseline.\"\n"
            "    evidence: \"[HIP parity](../evidence/windows/2026-12-01-parity/README.md)\"\n"
            "    edges: []\n"
            "    measurements:\n"
            "      - {\"subject\": \"Qwen3.6-35B-A3B UD-IQ2_M\", \"metric\": \"tg64\", \"value\": \"74.52\", \"unit\": \"tok/s\", \"conditions\": {\"backend\": \"HIP\", \"cu\": 40}, \"baseline\": {\"subject\": \"bc250-rocm\", \"value\": \"71.2\"}}\n"
            "  - id: M2\n"
            "    status: MEASURED\n"
            "    date: 2026-12-02\n"
            "    claim: \"Large 2 MiB VRAM pages cut TLB misses on gfx1013\"\n"
            "    detail: \"Verified on WDDM2 VidMm and llama-bench.\"\n"
            "    edges:\n"
            "      - {\"type\": \"uses\", \"to\": \"M1\"}\n"
            "      - {\"type\": \"uses\", \"to\": \"M1\"}\n"
            "    measurements: [{\"subject\": \"BC-250 GDDR6\", \"metric\": \"bandwidth\", \"value\": \"388\", \"unit\": \"GB/s\", \"relation\": \"ge\"}]\n"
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
            self.assertEqual(doc1.profile, tc.PROFILE_SEMANTIC_TENSOR)
            self.assertTrue(doc1.embed_boot)
            self.assertEqual(len(doc1.nodes), 5)  # ROOT + 1 area + 3 facts
            self.assertEqual(len(doc1.tokens), 0)
            self.assertEqual(len(doc1.knowledge_records), 2)  # graph summary + ax:quantities:hardware
            stmt = doc1.knowledge_records[0].statement
            meta = doc1.knowledge_records[0].metadata
            self.assertEqual(stmt["facts"], 3)
            self.assertEqual(stmt["refuted"], 1)
            # Duplicate uses edge M2->M1 must deduplicate consistently in ECSR, RELT, and KOBJ.
            self.assertEqual(stmt["typed_edges"], 2)
            self.assertEqual(meta["uses_edges"], 1)
            self.assertEqual(meta["refutes_edges"], 1)
            self.assertEqual(meta["truncated_claims"], 0)
            self.assertEqual(meta["tokens_total"], 0)
            self.assertEqual(meta["quantities_total"], 2)
            self.assertEqual(meta["profile"], "SEMANTIC_TENSOR")

            # Verify zero truncation in title and exact structured quantities query without TOKS dump.
            m1_node = next(nd for nd in doc1.nodes if doc1.symbols[nd.label_sym_id] == "fact:M1")
            m1_title = doc1.symbols[m1_node.title_sym_id]
            self.assertEqual(m1_title, f"[CONFIRMED] {long_claim}")
            self.assertNotIn("...", m1_title)
            self.assertEqual(conv.extract_node_text(doc1, "fact:M1"), f"[CONFIRMED] {long_claim}")

            q_tg = qmod.query_quantities(doc1, metric="tg64", subject="Qwen3.6")
            self.assertEqual(q_tg["matched"], 1)
            self.assertEqual(q_tg["records"][0]["value"], "74.52")
            self.assertEqual(q_tg["records"][0]["baseline"]["delta"], "3.32")

            # Verify structured RELT carries date, date_from, source, CITES evidence, and quantity index triples.
            m1_rel_tails = {
                (tc.REL_TYPE_NAMES[doc1.relations.rel_type[i]], doc1.symbols[doc1.relations.tail_id[i]])
                for i in range(len(doc1.relations.head_node))
                if doc1.relations.head_node[i] == m1_node.node_id and not doc1.relations.tail_is_node[i]
            }
            self.assertIn(("RELATED_CONCEPT", "date:2026-12-01"), m1_rel_tails)
            self.assertIn(("RELATED_CONCEPT", "date_from:2026-11-15"), m1_rel_tails)
            self.assertIn(("RELATED_CONCEPT", "source:lab-unit-a"), m1_rel_tails)
            self.assertIn(("CITES", "[HIP parity](../evidence/windows/2026-12-01-parity/README.md)"), m1_rel_tails)
            self.assertIn(("RELATED_CONCEPT", "subject:Qwen3.6-35B-A3B UD-IQ2_M"), m1_rel_tails)
            self.assertIn(("RELATED_CONCEPT", "metric:tg64"), m1_rel_tails)
            self.assertIn(("RELATED_CONCEPT", "unit:tok/s"), m1_rel_tails)
            self.assertIn(("EQUALS_EXPR", "tg64=74.52 tok/s [Qwen3.6-35B-A3B UD-IQ2_M]"), m1_rel_tails)

            # Verify opt-in VERBATIM profile preserves every scalar field in TOKS.
            doc_verb, raw_verb = conv.compile_facts_dir_to_ntkf(
                tdir, rank=4, max_concepts=32, profile=tc.PROFILE_VERBATIM
            )
            self.assertEqual(tc.encode_tkf(doc_verb), raw_verb)
            self.assertEqual(doc_verb.profile, tc.PROFILE_VERBATIM)
            self.assertGreater(len(doc_verb.tokens), 50)
            m1_text = conv.extract_node_text(doc_verb, "fact:M1")
            for needle in (
                "Qwen3.6-35B-A3B",
                "UD-IQ2_M",
                "74.52",
                "CONFIRMED (two invocations, zero regression)",
                "ggml-hip.dll 8E7D9FD1.",
                "Establishes bandwidth and inference baseline.",
                "[HIP parity](../evidence/windows/2026-12-01-parity/README.md)",
                "2026-12-01",
                "2026-11-15",
                "lab-unit-a",
            ):
                self.assertIn(needle, m1_text)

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
            for bad_prof in (-1, 2, 99, True, False):
                with self.assertRaises(ValueError):
                    conv.compile_facts_dir_to_ntkf(tdir, profile=bad_prof)  # type: ignore[arg-type]

            # Duplicate top-level key rejected fail-closed.
            (tdir / "a.yaml").write_text("area: a\narea: b\nfacts: []\n", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "duplicate top-level key"):
                conv.compile_facts_dir_to_ntkf(tdir, rank=2, max_concepts=8)
            (tdir / "a.yaml").write_text("area: a\nfacts: []\n", encoding="utf-8")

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
            with self.assertRaisesRegex(ValueError, "outside an open edges or measurements list"):
                conv.compile_facts_dir_to_ntkf(tdir, rank=2, max_concepts=8)

            # Measurement security rejections: float value, node spoofing, NaN, duplicate JSON key, duplicate measurements:
            (tdir / "a.yaml").write_text(
                "area: a\nfacts:\n  - id: M1\n    status: MEASURED\n    claim: \"one\"\n"
                "    measurements:\n      - {\"subject\": \"S\", \"metric\": \"fps\", \"value\": 60.5, \"unit\": \"FPS\"}\n",
                encoding="utf-8",
            )
            with self.assertRaisesRegex(ValueError, "forbids float"):
                conv.compile_facts_dir_to_ntkf(tdir, rank=2, max_concepts=8)

            (tdir / "a.yaml").write_text(
                "area: a\nfacts:\n  - id: M1\n    status: MEASURED\n    claim: \"one\"\n"
                "    measurements:\n      - {\"node\": \"fact:M999\", \"subject\": \"S\", \"metric\": \"fps\", \"value\": \"60\", \"unit\": \"FPS\"}\n",
                encoding="utf-8",
            )
            with self.assertRaisesRegex(ValueError, "cannot target"):
                conv.compile_facts_dir_to_ntkf(tdir, rank=2, max_concepts=8)

            (tdir / "a.yaml").write_text(
                "area: a\nfacts:\n  - id: M1\n    status: MEASURED\n    claim: \"one\"\n"
                "    measurements:\n      - {\"subject\": \"S\", \"metric\": \"fps\", \"value\": NaN, \"unit\": \"FPS\"}\n",
                encoding="utf-8",
            )
            with self.assertRaisesRegex(ValueError, "non-standard JSON constant"):
                conv.compile_facts_dir_to_ntkf(tdir, rank=2, max_concepts=8)

            (tdir / "a.yaml").write_text(
                "area: a\nfacts:\n  - id: M1\n    status: MEASURED\n    claim: \"one\"\n"
                "    measurements:\n      - {\"subject\": \"S\", \"subject\": \"S2\", \"metric\": \"fps\", \"value\": \"60\", \"unit\": \"FPS\"}\n",
                encoding="utf-8",
            )
            with self.assertRaisesRegex(ValueError, "duplicate JSON key"):
                conv.compile_facts_dir_to_ntkf(tdir, rank=2, max_concepts=8)

            # Duplicate measurements: key, Infinity/-Infinity, non-object items, stray item after [], cross-area duplicate id.
            (tdir / "a.yaml").write_text(
                "area: a\nfacts:\n  - id: M1\n    status: MEASURED\n    claim: \"one\"\n"
                "    measurements: []\n    measurements: []\n",
                encoding="utf-8",
            )
            with self.assertRaisesRegex(ValueError, "duplicate key 'measurements'"):
                conv.compile_facts_dir_to_ntkf(tdir, rank=2, max_concepts=8)

            for bad_const in ("Infinity", "-Infinity"):
                (tdir / "a.yaml").write_text(
                    "area: a\nfacts:\n  - id: M1\n    status: MEASURED\n    claim: \"one\"\n"
                    f"    measurements:\n      - {{\"subject\": \"S\", \"metric\": \"fps\", \"value\": {bad_const}, \"unit\": \"FPS\"}}\n",
                    encoding="utf-8",
                )
                with self.assertRaisesRegex(ValueError, "non-standard JSON constant"):
                    conv.compile_facts_dir_to_ntkf(tdir, rank=2, max_concepts=8)

            (tdir / "a.yaml").write_text(
                "area: a\nfacts:\n  - id: M1\n    status: MEASURED\n    claim: \"one\"\n"
                "    measurements:\n      - [1, 2]\n",
                encoding="utf-8",
            )
            with self.assertRaisesRegex(ValueError, "measurement must be a JSON object"):
                conv.compile_facts_dir_to_ntkf(tdir, rank=2, max_concepts=8)

            (tdir / "a.yaml").write_text(
                "area: a\nfacts:\n  - id: M1\n    status: MEASURED\n    claim: \"one\"\n"
                "    measurements: [123]\n",
                encoding="utf-8",
            )
            with self.assertRaisesRegex(ValueError, "inline measurement must be a JSON object"):
                conv.compile_facts_dir_to_ntkf(tdir, rank=2, max_concepts=8)

            (tdir / "a.yaml").write_text(
                "area: a\nfacts:\n  - id: M1\n    status: MEASURED\n    claim: \"one\"\n"
                "    measurements: []\n      - {\"subject\": \"S\", \"metric\": \"fps\", \"value\": \"1\", \"unit\": \"FPS\"}\n",
                encoding="utf-8",
            )
            with self.assertRaisesRegex(ValueError, "outside an open edges or measurements list"):
                conv.compile_facts_dir_to_ntkf(tdir, rank=2, max_concepts=8)

            (tdir / "a.yaml").write_text(
                "area: a\nfacts:\n  - id: M1\n    status: MEASURED\n    claim: \"one\"\n"
                "    measurements:\n      - {\"id\": \"shared\", \"subject\": \"S1\", \"metric\": \"fps\", \"value\": \"1\", \"unit\": \"FPS\"}\n",
                encoding="utf-8",
            )
            (tdir / "b.yaml").write_text(
                "area: b\nfacts:\n  - id: M2\n    status: MEASURED\n    claim: \"two\"\n"
                "    measurements:\n      - {\"id\": \"shared\", \"subject\": \"S2\", \"metric\": \"fps\", \"value\": \"2\", \"unit\": \"FPS\"}\n",
                encoding="utf-8",
            )
            with self.assertRaisesRegex(ValueError, "duplicate quantity record id across facts"):
                conv.compile_facts_dir_to_ntkf(tdir, rank=2, max_concepts=8)
            (tdir / "b.yaml").unlink()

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

    def test_audit_regressions_id_status_keys_state_cr_and_math_tokens(self):
        with tempfile.TemporaryDirectory() as tmp:
            tdir = pathlib.Path(tmp)

            # 1. Non-canonical / bidi / whitespace / empty fact IDs rejected fail-closed.
            for bad_id in ('"M1\\u202e"', '"M1 "', '"   \\u202e  "', '""'):
                (tdir / "a.yaml").write_text(
                    f"area: a\nfacts:\n  - id: {bad_id}\n    status: CONFIRMED\n    claim: \"x\"\n    edges: []\n",
                    encoding="utf-8",
                )
                with self.assertRaisesRegex(ValueError, "invalid or non-canonical fact id"):
                    conv.compile_facts_dir_to_ntkf(tdir, rank=2, max_concepts=8)

            # 2. Leading-underscore fact keys rejected fail-closed (never silently dropped).
            (tdir / "a.yaml").write_text(
                "area: a\nfacts:\n  - id: M1\n    status: CONFIRMED\n    _secret: \"lost\"\n    claim: \"x\"\n",
                encoding="utf-8",
            )
            with self.assertRaisesRegex(ValueError, "unrecognized or misindented"):
                conv.compile_facts_dir_to_ntkf(tdir, rank=2, max_concepts=8)

            # 3. Duplicate edges: key rejected fail-closed.
            (tdir / "a.yaml").write_text(
                "area: a\nfacts:\n"
                "  - id: M1\n    status: CONFIRMED\n    claim: \"x\"\n"
                "    edges:\n      - {\"type\": \"uses\", \"to\": \"M2\"}\n"
                "    edges: []\n",
                encoding="utf-8",
            )
            with self.assertRaisesRegex(ValueError, "duplicate key 'edges'"):
                conv.compile_facts_dir_to_ntkf(tdir, rank=2, max_concepts=8)

            # 4. facts: state machine rejects facts after 'facts: []', duplicate 'facts:', and metadata after 'facts:'.
            (tdir / "a.yaml").write_text(
                "area: a\nfacts: []\n  - id: M1\n    status: CONFIRMED\n    claim: \"x\"\n",
                encoding="utf-8",
            )
            with self.assertRaisesRegex(ValueError, "fact entry not allowed"):
                conv.compile_facts_dir_to_ntkf(tdir, rank=2, max_concepts=8)

            (tdir / "a.yaml").write_text(
                "area: a\nfacts:\n  - id: M1\n    status: CONFIRMED\n    claim: \"x\"\nfacts:\n",
                encoding="utf-8",
            )
            with self.assertRaisesRegex(ValueError, "duplicate or misplaced"):
                conv.compile_facts_dir_to_ntkf(tdir, rank=2, max_concepts=8)

            (tdir / "a.yaml").write_text(
                "area: a\nfacts:\ntitle: \"late\"\n",
                encoding="utf-8",
            )
            with self.assertRaisesRegex(ValueError, "unrecognized or misindented"):
                conv.compile_facts_dir_to_ntkf(tdir, rank=2, max_concepts=8)

            # 5. Invalid JSON scalar and lone UTF-16 surrogate rejected cleanly with line context.
            (tdir / "a.yaml").write_text(
                "area: a\nfacts:\n  - id: M1\n    claim: \"unterminated\n",
                encoding="utf-8",
            )
            with self.assertRaisesRegex(ValueError, r"a\.yaml:4: invalid quoted scalar"):
                conv.compile_facts_dir_to_ntkf(tdir, rank=2, max_concepts=8)

            (tdir / "a.yaml").write_text(
                "area: a\nfacts:\n  - id: M1\n    claim: \"\\ud800\"\n",
                encoding="utf-8",
            )
            with self.assertRaisesRegex(ValueError, r"a\.yaml:4:.*surrogate"):
                conv.compile_facts_dir_to_ntkf(tdir, rank=2, max_concepts=8)

            # 6. Status bidi/whitespace normalization (no duplicate FACT concept_sym_ids or KOBJ/NODE mismatch),
            #    bare \r separation, forbidden-only area title fallback, area order + lowercase bool in TOKS.
            (tdir / "a.yaml").write_text(
                "area: a\n"
                "order: 3\n"
                "title: \"\\u202e\"\n"
                "facts:\n"
                "  - id: M1\n    status: \"CONFIRMED\"\n    claim: \"hello\\rworld\"\n    verified: true\n    edges: []\n"
                "  - id: M2\n    status: \"CONFIRMED\\u202e\"\n    claim: \"second confirmed\"\n    verified: false\n    edges: []\n"
                "  - id: M3\n    status: \"CONFIRMED \"\n    claim: \"third confirmed\"\n    edges: []\n",
                encoding="utf-8",
            )
            doc, raw = conv.compile_facts_dir_to_ntkf(
                tdir, rank=2, max_concepts=32, profile=tc.PROFILE_VERBATIM
            )
            self.assertEqual(tc.encode_tkf(doc), raw)
            self.assertEqual(doc.knowledge_records[0].statement["confirmed"], 3)
            self.assertEqual(len(doc.factor.concept_sym_ids), len(set(doc.factor.concept_sym_ids)))
            area_node = next(nd for nd in doc.nodes if doc.symbols[nd.label_sym_id] == "area:a")
            self.assertEqual(doc.symbols[area_node.title_sym_id], "Facts area: a")
            self.assertIn("[order] 3", conv.extract_node_text(doc, "area:a"))
            m1_txt = conv.extract_node_text(doc, "fact:M1")
            self.assertIn("hello world", m1_txt)
            self.assertIn("[verified] true", m1_txt)
            self.assertIn("[verified] false", conv.extract_node_text(doc, "fact:M2"))

            # 7. extract_node_text handles TOKEN_MATH_BIT safely without IndexError.
            math_doc = tc.TKFDocument(
                artifacts=[],
                symbols=["lbl", "prefix", "x"],
                nodes=[
                    tc.NodeRec(0, 0, tc.NODE_FLAG_HAS_LABEL | tc.NODE_FLAG_HAS_MATH_AST, 0, tc.NONE_U32, 0, 0, tc.NONE_U32, 0, 0, 0, 2, 0, 1),
                ],
                tokens=[1, tc.TOKEN_MATH_BIT | 0],
                math_exprs=[tc.MathExprRec(0, 0, 0, 0, 0, 0, 1, tc.NONE_U32, 1)],
                mast_nodes=[tc.MastNodeRec(1, 0, 0, tc.NONE_U32, 2)],
                edges=tc.EdgeCSR(1, (0, 0), (), (), ()),
                hyperedges=tc.HypergraphRec((), (), (0,), (), ()),
                sym_matrix=tc.SymMatrixCSR(1, 3, (0, 0), (), ()),
                features=[0.0] * tc.FEAT_DIMS,
                coverage=[],
                profile=tc.PROFILE_VERBATIM,
            )
            self.assertEqual(conv.extract_node_text(math_doc, "lbl"), "prefix <MATH#0>")

    def test_bundled_amdgpu_wddm_facts_container_verifies_and_queries(self):
        bundled = ROOT / "examples" / "amdgpu-wddm-facts.ntkf"
        self.assertTrue(bundled.is_file(), f"missing {bundled}")
        raw = bundled.read_bytes()
        doc = tc.decode_tkf(raw)
        self.assertEqual(tc.encode_tkf(doc), raw)
        self.assertEqual(doc.profile, tc.PROFILE_SEMANTIC_TENSOR)
        self.assertTrue(doc.embed_boot)
        self.assertEqual(len(doc.artifacts), 8)
        self.assertGreaterEqual(len(doc.nodes), 900)
        self.assertEqual(len(doc.tokens), 0)
        self.assertGreaterEqual(len(doc.edges.dst), 1400)
        self.assertEqual(len(doc.edge_roles), len(doc.edges.dst))
        self.assertGreaterEqual(len(doc.knowledge_records), 5)
        self.assertEqual(doc.knowledge_records[0].metadata["truncated_claims"], 0)
        self.assertEqual(doc.knowledge_records[0].metadata["tokens_total"], 0)
        self.assertGreaterEqual(doc.knowledge_records[0].metadata["quantities_total"], 50)

        # Regression check: zero 200-char '...' claim truncations, and structured M933 quantities exact.
        fact_nodes = [nd for nd in doc.nodes if nd.depth == 2]
        self.assertGreaterEqual(len(fact_nodes), 900)
        for nd in fact_nodes:
            self.assertEqual(nd.tok_len, 0)
            title = doc.symbols[nd.title_sym_id]
            self.assertFalse(title.endswith("..."), f"Truncated title detected on {doc.symbols[nd.label_sym_id]}")
        m933_title = conv.extract_node_text(doc, "fact:M933")
        for needle in ("Qwen3.6-35B-A3B", "UD-IQ2_M", "74.52", "74.48", "4894 of 4894"):
            self.assertIn(needle, m933_title)

        q_qwen36 = qmod.query_quantities(doc, subject="Qwen3.6-35B-A3B", metric="tg64", node_label="fact:M933")
        self.assertEqual(q_qwen36["matched"], 2)
        self.assertEqual([r["value"] for r in q_qwen36["records"]], ["74.52", "74.48"])
        self.assertEqual(q_qwen36["records"][0]["baseline"]["value"], "71.2")
        self.assertEqual(q_qwen36["records"][0]["baseline"]["delta"], "3.32")

        with me.MmapTKF(bundled) as mm:
            cone = mm.cone_zero_copy("fact:M934", max_depth=3)
            self.assertGreaterEqual(len(cone["cone_nodes"]), 2)


if __name__ == "__main__":
    unittest.main()
