"""The text view of a node: the whole text, with the formulas as LaTeX and nothing lost from them."""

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

FORMULAS = {
    r"\mathrm{rank}\left(F(x)_a \cap F(x')_b\right) = P(X \geq a, X' \geq b)":
        r"\mathrm{rank}(F(x)_a \cap F(x')_b) = P(X \geq a, X' \geq b)",
    r"[0,1) \cup (2,3] \cup [4,5] \cup (6,7)": r"[0, 1) \cup (2, 3] \cup [4, 5] \cup (6, 7)",
    r"x''_i \in \{-1, 0\}": r"x''_i \in \{-1, 0\}",
    r"\sum_{i=1}^{n} \frac{a_i}{2} \leq -\log |q| + 2 n": r"\sum_{i = 1}^{n}\frac{a_i}{2} \leq -\log|q| + 2n",
    r"\overline{\mathbb{F}}_p \otimes B_{\mathrm{dR}}": r"\overline{\mathbb{F}}_p \otimes B_{\mathrm{dR}}",
}
BLOCK = "\\begin{verbatim}\ndef f (x : Nat) : Nat :=\n    x + 1  -- costs $5, not $x$\n\nend\n\\end{verbatim}"
TEX = (
    "\\documentclass{article}\n\\title{Demo}\n\\begin{document}\n\\section{One}\\label{sec:one}\n"
    "\\begin{remark}[Long]\\label{rem:long}\n" + "word " * 700 + "lastword.\n\\end{remark}\n"
    "\\begin{remark}[Prose]\\label{rem:prose}\nSee Remark~\\ref{rem:long} (file Zeta/Main.lean, version 4.34.1): "
    "it is short, e.g. here. The $n$-th end \\cite{Abc}.\n\\end{remark}\n"
    "\\begin{remark}[Display]\\label{rem:display}\nThen\n\\begin{equation}\\label{eq:one}\na' = b .\n\\end{equation}\n"
    "holds.\n\\end{remark}\n"
    "\\begin{remark}[Block]\\label{rem:block}\nThe text is\n" + BLOCK + "\nand no more.\n\\end{remark}\n"
    + "".join(f"\\begin{{remark}}[F]\\label{{rem:f{i}}}\nPut ${source}$ here.\n\\end{{remark}}\n" for i, source in enumerate(FORMULAS))
    + "\\begin{thebibliography}{9}\n\\bibitem{Abc} A book.\n\\end{thebibliography}\n\\end{document}\n"
)


class TestTextView(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        tmp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(tmp.cleanup)
        folder = pathlib.Path(tmp.name)
        (folder / "main.tex").write_text(TEX, encoding="utf-8", newline="\n")
        (folder / "README.md").write_text("# Demo\n", encoding="utf-8", newline="\n")
        _, raw = compiler.compile_openai_paper(folder, profile=tc.PROFILE_VERBATIM, lean_name=None, pdf_name=None, rank=4)
        cls.box = str(folder / "demo.ntkf")
        pathlib.Path(cls.box).write_bytes(raw)

    def _node(self, *args: str) -> dict:
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            cli.main(["node", self.box, *args])
        return json.loads(out.getvalue())

    def test_the_whole_node_is_shown(self) -> None:
        for flag, text in (("--text", lambda r: r["compact_text"]), ("--tokens", lambda r: " ".join(r["token_stream"]))):
            with self.subTest(flag=flag):
                got = self._node("rem:long", flag)
                self.assertFalse(got["truncated"])
                self.assertIn("lastword", text(got))
                self.assertEqual(text(got).count("word"), 701)

    def test_a_limit_is_possible_and_reported(self) -> None:
        got = self._node("rem:long", "--text", "--max-tokens", "50")
        self.assertTrue(got["truncated"])
        self.assertNotIn("lastword", got["compact_text"])

    def test_formulas_are_latex(self) -> None:
        for i, wanted in enumerate(FORMULAS.values()):
            with self.subTest(formula=wanted):
                self.assertIn(f"Put ${wanted}$ here.", self._node(f"rem:f{i}", "--text")["compact_text"])

    def test_a_displayed_formula_keeps_its_label(self) -> None:
        self.assertIn(r"Then \[a' = b.\]\label{eq:one} holds.", self._node("rem:display", "--text")["compact_text"])

    def test_a_verbatim_block_keeps_its_text(self) -> None:
        self.assertIn("The text is " + BLOCK + " and no more.", self._node("rem:block", "--text")["compact_text"])

    def test_prose_has_normal_spaces(self) -> None:
        text = self._node("rem:prose", "--text")["compact_text"]
        self.assertIn(r"See Remark \ref{rem:long} (file Zeta/Main.lean, version 4.34.1): it is short, e.g. here. The $n$-th end \cite{Abc}.", text)

    def test_formulas_of_the_examples_give_the_same_tree(self) -> None:
        from nagi_tkf import text_view

        seen = 0
        for path in sorted((_REPO_ROOT / "examples").glob("*.ntkf")):
            doc = tc.decode_tkf(path.read_bytes())
            for expr in doc.math_exprs:
                if tc.MATH_MODE_NAMES[expr.mode] == "TIKZ_GEOM":
                    continue
                nodes = doc.mast_nodes[expr.ast_offset : expr.ast_offset + expr.ast_len]
                tree = [(n.opcode, n.parent_rel, doc.symbols[n.sym_id] if n.sym_id != tc.NONE_U32 else None) for n in nodes]
                latex = text_view.formula(doc, expr.expr_id)
                again = [(n.opcode, n.parent_rel, n.sym) for n in compiler.compile_math_ast_iterative(latex)[0]]
                self.assertEqual(again, tree, f"{path.name}, formula {expr.expr_id}: {latex}")
                seen += 1
        self.assertGreater(seen, 1000)


if __name__ == "__main__":
    unittest.main()
