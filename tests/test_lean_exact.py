"""Byte-exact Lean artifacts and the ban on proof claims about Lean (SPEC-NAGI-TKF-v1.md, sections 4.4 and 4.5)."""

from __future__ import annotations

import contextlib
import dataclasses
import hashlib
import io
import pathlib
import sys
import tempfile
import unittest

_REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_REPO_ROOT / "src"))
sys.path.insert(0, str(_REPO_ROOT / "tools"))

from generate_conformance_vectors import LEAN_SOURCE as SOURCE  # noqa: E402
from generate_conformance_vectors import build_lean_doc as lean_doc  # noqa: E402
from nagi_tkf import cli  # noqa: E402
from nagi_tkf import core as tc  # noqa: E402


class TestLeanText(unittest.TestCase):
    def test_text_survives(self) -> None:
        for text in (SOURCE, "", "\\", "\\n", "\\\\t", "\r", "\u00a0\u2028\ufeff𝔽"):
            with self.subTest(text=text):
                symbol = tc.escape_exact_text(text)
                tc.validate_symbol_text(symbol)
                self.assertEqual(tc.unescape_exact_text(symbol), text)

    def test_control_and_bidi_characters_have_no_symbol(self) -> None:
        for text in ("\x00", "\x0b", "\x1b[31m", "\x7f", "\x85", "\u061c", "\u200e", "\u202e", "\u2069"):
            with self.subTest(text=text):
                with self.assertRaises(tc.TKFSecurityError):
                    tc.escape_exact_text(text)

    def test_only_four_escapes(self) -> None:
        for symbol in ("\\", "a\\", "\\N", "\\0", "\\u{9}", "\\x09", "\\ ", "\\\\\\", "\\é"):
            with self.subTest(symbol=symbol):
                with self.assertRaises(tc.TKFSecurityError):
                    tc.unescape_exact_text(symbol)


class TestExactLeanArtifacts(unittest.TestCase):
    def _refused(self, doc: tc.TKFDocument, why: str) -> None:
        with self.assertRaisesRegex(tc.TKFSecurityError, why):
            tc.encode_tkf(doc)

    def test_exact_source_comes_back(self) -> None:
        raw = tc.encode_tkf(lean_doc())
        doc = tc.decode_tkf(raw)
        self.assertEqual(tc.encode_tkf(doc), raw)
        self.assertEqual(tc.exact_artifact_ids(doc), [1])
        self.assertEqual(tc.exact_artifact_bytes(doc, 1), SOURCE.encode("utf-8"))

    def test_empty_source(self) -> None:
        doc = tc.decode_tkf(tc.encode_tkf(lean_doc(b"", ())))
        self.assertEqual(tc.exact_artifact_bytes(doc, 1), b"")

    def test_old_joined_tokens_are_refused(self) -> None:
        self._refused(lean_doc(b"def a := 1", [(0, 10, ["def", "a", ":=", "1"])]), "Exact artifact")

    def test_changed_text_with_the_same_length_is_refused(self) -> None:
        self._refused(lean_doc(b"def a := 1", [(0, 10, ["def", " ", "a", " ", ":=", " ", "2"])]), "SHA-256")

    def test_missing_rows_are_refused(self) -> None:
        self._refused(lean_doc(b"def a", ()), "Exact artifact")

    def test_gap_overlap_and_order_are_refused(self) -> None:
        ab = (["a"], ["b"])
        for spans in (((0, 1), (0, 1)), ((1, 2), (0, 1)), ((0, 2), (1, 2)), ((0, 1), (1, 1))):
            with self.subTest(spans=spans):
                self._refused(lean_doc(b"ab", [(s, e, t) for (s, e), t in zip(spans, ab)]), "Exact artifact")

    def test_empty_symbol_is_refused(self) -> None:
        self._refused(lean_doc(b"ab", [(0, 2, ["a", "", "b"])]), "Exact artifact")

    def test_bad_escape_is_refused(self) -> None:
        self._refused(lean_doc(b"a\x1b", [(0, 2, ["a", "\\u{1b}"])]), "escape")

    def test_repeated_long_symbol_cannot_expand(self) -> None:
        block = "a" * tc.MAX_STRING_BYTES
        self._refused(lean_doc(b"a", [(0, 1, [block] * 100_000)]), "Exact artifact")

    def test_total_size_has_a_cap(self) -> None:
        self._refused(lean_doc(b"a", [(0, 1, ["a"])], byte_len=tc.MAX_FILE_BYTES + 1), "MAX_FILE_BYTES")

    def test_flag_needs_role_and_profile(self) -> None:
        self._refused(lean_doc(role=1), "EXACT_TEXT")
        self._refused(lean_doc(profile=tc.PROFILE_SEMANTIC_TENSOR), "EXACT_TEXT")
        self._refused(lean_doc(art_flags=2), "undefined flag")

    def test_coverage_must_be_complete(self) -> None:
        doc = lean_doc()
        size = doc.artifacts[1].byte_len
        for covered, good in ((size, True), (size - 1, False)):
            doc.coverage = [tc.CoverageRec(1, size, covered, 0, 0, 0)]
            if good:
                tc.encode_tkf(doc)
            else:
                self._refused(doc, "COVG")

    def test_whitespace_coverage_must_agree(self) -> None:
        doc = lean_doc()
        size = doc.artifacts[1].byte_len
        doc.coverage = [tc.CoverageRec(1, size, size, 3, 2, 0)]
        self._refused(doc, "COVG")

    def test_exact_artifacts_have_different_names(self) -> None:
        for flags, good in ((0, True), (tc.ART_FLAG_EXACT_TEXT, False)):
            doc = lean_doc(art_flags=flags)
            doc.artifacts.append(dataclasses.replace(doc.artifacts[1], art_id=2, byte_len=0, sha256=hashlib.sha256(b"").digest()))
            if good:
                tc.encode_tkf(doc)
            else:
                self._refused(doc, "same name")

    def test_without_the_flag_nothing_changes(self) -> None:
        for profile in tc.PROFILE_NAMES:
            with self.subTest(profile=profile):
                doc = tc.decode_tkf(tc.encode_tkf(lean_doc(b"def a", [(0, 5, ["def", "a"])], art_flags=0, profile=profile)))
                self.assertEqual(tc.exact_artifact_ids(doc), [])
                with self.assertRaises(tc.TKFSecurityError):
                    tc.exact_artifact_bytes(doc, 1)

    def test_interleaved_artifacts(self) -> None:
        doc = lean_doc(b"ac", [(0, 1, ["a"]), (0, 1, ["b"]), (1, 2, ["c"])])
        doc.symbols = ["A.lean", "B.lean", "a", "b", "c", "main.tex"]
        first, second = doc.artifacts
        doc.artifacts = [
            dataclasses.replace(first, name_sym_id=5), dataclasses.replace(second, name_sym_id=0),
            dataclasses.replace(second, art_id=2, name_sym_id=1, byte_len=1, sha256=hashlib.sha256(b"b").digest()),
        ]
        doc.nodes[3] = dataclasses.replace(doc.nodes[3], art_id=2)
        doc.tokens = [2, 3, 4]
        doc.sym_matrix = dataclasses.replace(doc.sym_matrix, num_syms=6)
        got = tc.decode_tkf(tc.encode_tkf(doc))
        self.assertEqual([tc.exact_artifact_bytes(got, a) for a in (1, 2)], [b"ac", b"b"])


class TestExport(unittest.TestCase):
    def setUp(self) -> None:
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.dir = pathlib.Path(tmp.name)

    def _export(self, doc: tc.TKFDocument, out: pathlib.Path) -> None:
        box = self.dir / "box.ntkf"
        box.write_bytes(tc.encode_tkf(doc))
        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            cli.main(["export-exact", str(box), "--out", str(out)])

    def test_writes_into_a_new_directory(self) -> None:
        self._export(lean_doc(), self.dir / "new" / "out")
        self.assertEqual((self.dir / "new" / "out" / "A.lean").read_bytes(), SOURCE.encode("utf-8"))

    def test_an_existing_directory_is_refused(self) -> None:
        out, outside = self.dir / "out", self.dir / "outside.txt"
        out.mkdir()
        try:
            (out / "A.lean").symlink_to(outside)  # a link that leads out of the directory
        except OSError:
            pass  # no right to make links: the plain directory is still a case
        with self.assertRaises(SystemExit):
            self._export(lean_doc(), out)
        self.assertFalse(outside.exists())

    def test_names_that_can_be_one_file(self) -> None:
        doc = lean_doc(b"a.lean", [(0, 6, ["a.lean"])])
        twin = dataclasses.replace(doc.artifacts[1], art_id=2, byte_len=0, sha256=hashlib.sha256(b"").digest())
        doc.artifacts.append(dataclasses.replace(twin, name_sym_id=doc.symbols.index("a.lean")))
        with self.assertRaises(SystemExit):
            self._export(doc, self.dir / "out")
        self.assertFalse((self.dir / "out").exists())


class TestBundledLeanStatements(unittest.TestCase):
    def test_sources_come_back(self) -> None:
        raw = (_REPO_ROOT / "examples" / "lean41.ntkf").read_bytes()
        doc = tc.decode_tkf(raw)
        self.assertEqual(tc.encode_tkf(doc), raw)
        exact = tc.exact_artifact_ids(doc)
        self.assertEqual(len(exact), 62)  # 41 statements and 21 files with the definitions behind them
        statements = 0
        for art_id in exact:
            text = tc.exact_artifact_bytes(doc, art_id).decode("utf-8")
            self.assertIn("\n  ", text)  # the layout is there, not only the words
            statements += "theorem statement : Statement" in text
        self.assertEqual(statements, 41)


class TestNoProofClaimOnLean(unittest.TestCase):
    """Node 0 is TeX, nodes 1 to 3 are Lean; the same structure without a Lean node is valid."""

    def _check(self, **fields) -> None:
        for profile in tc.PROFILE_NAMES:
            for role, refused in ((1, False), (tc.ART_ROLE_LEAN, True)):
                with self.subTest(profile=profile, role=role):
                    doc = lean_doc(role=role, art_flags=0, profile=profile)
                    for name, value in fields.items():
                        setattr(doc, name, value)
                    if refused:
                        with self.assertRaisesRegex(tc.TKFSecurityError, "Proof claim"):
                            tc.encode_tkf(doc)
                    else:
                        tc.encode_tkf(doc)

    def test_proved_flag(self) -> None:
        with self.assertRaisesRegex(tc.TKFSecurityError, "Proof claim"):
            tc.encode_tkf(lean_doc(node_flags=tc.NODE_FLAG_PROVED))

    def test_edges(self) -> None:
        proves, ref = tc.EDGE_TYPE_BY_NAME["PROVES"], tc.EDGE_TYPE_BY_NAME["REF_DEP"]
        target = tc.EDGE_ROLE_ENUM["PROOF_OF_TARGET"]
        for etype, role in ((proves, 0), (ref, target)):
            self._check(edges=tc.EdgeCSR(4, (0, 1, 1, 1, 1), (2,), (etype,), (1,)), edge_roles=(role,))
            self._check(edges=tc.EdgeCSR(4, (0, 0, 0, 1, 1), (0,), (etype,), (1,)), edge_roles=(role,))

    def test_relations(self) -> None:
        for head, tail in ((0, 2), (2, 0)):
            self._check(relations=tc.RelationTensor((head,), (0,), (True,), (tail,), (tc.NONE_U32,), (1,)))

    def test_hyperedges(self) -> None:
        self._check(hyperedges=tc.HypergraphRec((0,), (2,), (0, 1), (0,), (0,)))
        for role in (0, 1):
            self._check(hyperedges=tc.HypergraphRec((1,), (0,), (0, 1), (2,), (role,)))


if __name__ == "__main__":
    unittest.main()
