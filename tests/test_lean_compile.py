"""Lean files through the compiler and the command line: exact bytes, nodes, edges and refusals."""

from __future__ import annotations

import contextlib
import io
import json
import pathlib
import sys
import tempfile
import unittest

_REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_REPO_ROOT / "src"))

from nagi_tkf import cli  # noqa: E402
from nagi_tkf import core as tc  # noqa: E402
from nagi_tkf import latex_compiler as compiler  # noqa: E402

BASIC = "import Mathlib\n\nnamespace Demo\n\n/-- Twice. -/\ndef double (n : ℕ) : ℕ :=\n  n + n\n\nend Demo\n"
MAIN = (
    "import Lib.Basic\r\n\r\ntheorem four : Demo.double 2 = 4 := by\r\n\tdecide -- \\alpha $x$\r\n"
    "theorem four : True := sorry"
)
TEX = r"""\documentclass{article}
\title{Demo}
\begin{document}
\section{One}\label{sec:one}
\begin{theorem}\label{thm:four}Twice two is four, see \ref{lean:Main:four}.\end{theorem}
\begin{proof}[Proof of \ref{lean:Main:four}]In Lean.\end{proof}
\end{document}
"""


class TestLeanCompile(unittest.TestCase):
    def setUp(self) -> None:
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.dir = pathlib.Path(tmp.name)
        self.files = {"Lib/Basic.lean": BASIC, "Main.lean": MAIN, "Empty.lean": ""}
        (self.dir / "lean" / "Lib").mkdir(parents=True)
        for name, text in self.files.items():
            (self.dir / "lean" / name).write_bytes(text.encode("utf-8"))
        (self.dir / "main.tex").write_text(TEX, encoding="utf-8", newline="\n")
        (self.dir / "README.md").write_text("# Demo\n", encoding="utf-8", newline="\n")
        (self.dir / "scope.md").write_bytes(b"# Scope\n\n    indented $x$  \n")

    def compile(self, profile: int = tc.PROFILE_VERBATIM, **kwargs) -> tc.TKFDocument:
        options = {"lean_name": None, "pdf_name": None, "lean_root": "lean", "lean_sources": tuple(self.files), "rank": 4}
        doc, raw = compiler.compile_openai_paper(self.dir, profile=profile, **{**options, **kwargs})
        self.assertEqual(tc.encode_tkf(doc), raw)
        return doc

    def _labels(self, doc: tc.TKFDocument) -> dict:
        return {doc.symbols[n.label_sym_id]: n for n in doc.nodes if n.label_sym_id != tc.NONE_U32}

    def _targets(self, doc: tc.TKFDocument, node: tc.NodeRec, edge: str) -> set:
        e = doc.edges
        return {
            doc.symbols[doc.nodes[e.dst[k]].label_sym_id] for k in range(e.indptr[node.node_id], e.indptr[node.node_id + 1])
            if e.etype[k] == tc.EDGE_TYPE_BY_NAME[edge] and doc.nodes[e.dst[k]].label_sym_id != tc.NONE_U32
        }

    def test_exact_bytes_for_every_file(self) -> None:
        doc = self.compile()
        got = {doc.symbols[doc.artifacts[a].name_sym_id]: tc.exact_artifact_bytes(doc, a)
               for a in tc.exact_artifact_ids(doc)}
        self.assertEqual(got, {n.replace("/", "."): t.encode("utf-8") for n, t in self.files.items()})
        for cov in doc.coverage:
            if doc.artifacts[cov.art_id].role == tc.ART_ROLE_LEAN:
                self.assertEqual(cov.covered_bytes, cov.total_bytes)

    def test_nodes_and_edges(self) -> None:
        for profile in tc.PROFILE_NAMES:
            with self.subTest(profile=profile):
                doc = self.compile(profile)
                labels = self._labels(doc)
                self.assertEqual(labels["lean:Lib.Basic:Demo.double"].kind, tc.NODE_KIND_BY_NAME["DEFINITION"])
                four = labels["lean:Main:four"]
                self.assertEqual(four.kind, tc.NODE_KIND_BY_NAME["THEOREM"])
                self.assertEqual(self._targets(doc, four, "REF_DEP"), {"lean:Lib.Basic:Demo.double"})
                self.assertEqual(self._targets(doc, labels["artifact:Main.lean"], "REF_DEP"), {"artifact:Lib.Basic.lean"})
                self.assertIn("lean:Main:four", self._targets(doc, labels["thm:four"], "REF_DEP"))

    def test_a_tex_proof_does_not_prove_a_lean_node(self) -> None:
        doc = self.compile()
        four = self._labels(doc)["lean:Main:four"]
        self.assertFalse(four.flags & tc.NODE_FLAG_PROVED)
        proof = next(n for n in doc.nodes if n.kind == tc.NODE_KIND_BY_NAME["PROOF"])
        self.assertIn("lean:Main:four", self._targets(doc, proof, "REF_DEP"))
        self.assertNotIn("lean:Main:four", self._targets(doc, proof, "PROVES"))

    def test_flag_marks_only_exact_sources(self) -> None:
        for profile in tc.PROFILE_NAMES:
            doc = self.compile(profile, lean_name="scope.md")
            flagged = {doc.symbols[a.name_sym_id] for a in doc.artifacts if a.flags & tc.ART_FLAG_EXACT_TEXT}
            exact = {n.replace("/", ".") for n in self.files} if profile == tc.PROFILE_VERBATIM else set()
            self.assertEqual(flagged, exact)

    def test_refused_sources(self) -> None:
        (self.dir / "lean" / "Bad.lean").write_bytes(b"def a := \xff")
        (self.dir / "lean" / "Bidi.lean").write_bytes("def a := 1 -- \u202e".encode("utf-8"))
        (self.dir / "lean" / "main.lean").write_bytes(MAIN.encode("utf-8"))
        for paths in (("Main.lean", "main.lean"), ("../README.lean",), ("Main.txt",), ("/Main.lean",), ("Main.lean", "Main.lean"), ("Bad.lean",), ("Bidi.lean",),
                      ("Missing.lean",)):
            with self.subTest(paths=paths):
                with self.assertRaises((tc.TKFSecurityError, OSError)):
                    self.compile(lean_sources=paths)

    def _cli(self, *args: str) -> dict:
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            cli.main(list(args))
        return json.loads(out.getvalue())

    def test_command_line(self) -> None:
        box, out = str(self.dir / "demo.ntkf"), self.dir / "out"
        self._cli("compile", "--ref-dir", str(self.dir), "--no-lean", "--no-pdf", "--profile", "verbatim", "--rank", "4",
                  "--lean-root", "lean", "--lean-source", "Lib/Basic.lean", "--lean-source", "Main.lean", "--out", box)
        self.assertEqual(self._cli("verify", box)["exact_artifacts"], ["Lib.Basic.lean", "Main.lean"])
        self.assertIn("  n + n\n", self._cli("node", box, "lean:Lib.Basic:Demo.double", "--text")["compact_text"])
        self._cli("export-exact", box, "--out", str(out))
        self.assertEqual((out / "Lib.Basic.lean").read_bytes(), BASIC.encode("utf-8"))
        self.assertEqual((out / "Main.lean").read_bytes(), MAIN.encode("utf-8"))
        with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):  # only into a new directory
            self._cli("export-exact", box, "--out", str(out))


if __name__ == "__main__":
    unittest.main()
