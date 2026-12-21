"""Tests of the Lean source reader: exact text first, then segments, names and edges."""

from __future__ import annotations

import pathlib
import sys
import time
import unittest

_REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_REPO_ROOT / "src"))

from nagi_tkf import lean_source as ls  # noqa: E402

_SAMPLE = '''/- Copyright. A nested /- comment -/ here. -/
import Mathlib
import Shared.Basic

/-! # Sample file
theorem not_a_command : False -/

namespace Outer.Inner
open Nat in
/-- A doc comment. -/
@[simp, foo [1]]
private noncomputable def double (n : ℕ) : ℕ :=
  n + n

-- belongs to the next theorem
theorem double_eq (n : ℕ) : double n = 2 * n := by
-- a comment in column 0 inside the proof
  unfold double
  omega

lemma uses_text : "theorem x" = "theorem x" := rfl

axiom choice' : True

example : double 1 = 2 := rfl

instance (priority := low) inst : Inhabited ℕ := ⟨double 0⟩

instance : Inhabited Bool := ⟨true⟩
end Outer.Inner

theorem outside : Outer.Inner.double 1 = 2 := Outer.Inner.double_eq 1
'''


def _by_title(source: ls.LeanSource) -> dict:
    return {s.title: s for s in source.segments}


class TestExactPieces(unittest.TestCase):
    def test_pieces_concatenate_to_the_text(self) -> None:
        texts = [_SAMPLE, "", " ", "\n\n", "a\r\n\tb  \n", "x'\u00a0y\u2028z\ufeff", "\u202eabc\x00\x7f",
                 " " * 1000, "a" * 1000, "𝔽₂ →ₗ[ℤ] «a b».c"]
        for text in texts:
            with self.subTest(text=text[:20]):
                pieces = ls.exact_pieces(text)
                self.assertEqual("".join(pieces), text)
                self.assertTrue(all(pieces))
                self.assertLessEqual(max(map(len, pieces), default=0), 256)


class TestSegments(unittest.TestCase):
    def test_segments_tile_the_text(self) -> None:
        for text in (_SAMPLE, "", "just words", "\n\n  \n", "theorem", "/- open", '"open', "end end\nend\n",
                     "@[simp", "namespace\n", "open A in\n", "/-!", "'", "«", "r#\"x"):
            with self.subTest(text=text[:20]):
                cursor = 0
                for segment in ls.parse_lean_source(text).segments:
                    self.assertEqual(segment.start, cursor)
                    self.assertGreater(segment.end, segment.start)
                    cursor = segment.end
                self.assertEqual(cursor, len(text))

    def test_kinds_and_names(self) -> None:
        source = ls.parse_lean_source(_SAMPLE)
        self.assertEqual(source.imports, ("Mathlib", "Shared.Basic"))
        got = [(s.kind, s.name) for s in source.segments if s.kind != "PARAGRAPH"]
        self.assertEqual(got, [
            ("DEFINITION", "Outer.Inner.double"),
            ("THEOREM", "Outer.Inner.double_eq"),
            ("LEMMA", "Outer.Inner.uses_text"),
            ("PROSE_CLAIM", "Outer.Inner.choice'"),
            ("EXAMPLE", None),
            ("DEFINITION", "Outer.Inner.inst"),
            ("DEFINITION", None),
            ("THEOREM", "outside"),
        ])

    def test_prefixes_stay_with_their_declaration(self) -> None:
        segments = _by_title(ls.parse_lean_source(_SAMPLE))
        double = segments["def Outer.Inner.double"]
        self.assertTrue(_SAMPLE[double.start:double.end].startswith("open Nat in\n/-- A doc comment. -/\n@[simp"))
        theorem = segments["theorem Outer.Inner.double_eq"]
        body = _SAMPLE[theorem.start:theorem.end]
        self.assertTrue(body.startswith("-- belongs to the next theorem\n"))
        self.assertIn("omega", body)

    def test_module_comment_is_its_own_segment(self) -> None:
        segments = _by_title(ls.parse_lean_source(_SAMPLE))
        self.assertIn("Sample file", segments)

    def test_unterminated_input_is_linear(self) -> None:
        for text in ('"' + '\\"' * 100_000, "/-" * 100_000, "-- x\n" * 60_000 + "y", "@[" * 60_000,
                     "'" * 100_000, "«" * 50_000, 'r#"' * 60_000, "a." * 100_000, "private\n" * 60_000,
                     "def x := " + "a." * 100_000, "namespace a\ndef x := y\n" * 20_000,
                     "open A\ndef x := y z\n" * 20_000, "def x := y\n" * 60_000):
            with self.subTest(text=text[:6]):
                started = time.perf_counter()
                ls.resolve_uses({"M": ls.parse_lean_source(text)})
                self.assertLess(time.perf_counter() - started, 5.0)


class TestResolve(unittest.TestCase):
    def _edges(self, files: dict) -> set:
        sources = {name: ls.parse_lean_source(text) for name, text in files.items()}
        return {
            (sources[m].segments[i].name, tm, sources[tm].segments[ti].name)
            for (m, i), targets in ls.resolve_uses(sources).items() for tm, ti in targets
        }

    def test_same_file(self) -> None:
        edges = self._edges({"M": _SAMPLE})
        self.assertIn(("Outer.Inner.double_eq", "M", "Outer.Inner.double"), edges)
        self.assertIn(("outside", "M", "Outer.Inner.double"), edges)
        self.assertIn(("outside", "M", "Outer.Inner.double_eq"), edges)

    def test_import_decides_visibility(self) -> None:
        files = {"A": "def f := 1\n", "B": "def g := f\n", "C": "import B\ndef h := f\n",
                 "D": "import A\ndef k := f\n", "E": "import D\ndef m := f\n"}
        self.assertEqual(self._edges(files), {("k", "A", "f"), ("m", "A", "f")})

    def test_open_and_ambiguous_names(self) -> None:
        text = ("namespace A\ndef x := 1\nend A\nnamespace B\ndef x := 2\nend B\n"
                "section\nopen A\ndef one := x\nend\ndef none := x\nopen A B\ndef two := x\n")
        self.assertEqual(self._edges({"M": text}), {("one", "M", "A.x")})

    def test_comments_strings_and_fields_are_not_uses(self) -> None:
        text = 'def foo := 1\ndef a := 2 -- foo\ndef b := "foo"\ndef c := (3).foo\ndef d := foo.succ\n'
        self.assertEqual(self._edges({"M": text}), {("d", "M", "foo")})

    def test_cyclic_imports_end(self) -> None:
        self.assertEqual(self._edges({"A": "import B\ndef a := b\n", "B": "import A\ndef b := 1\n"}),
                         {("a", "B", "b")})


if __name__ == "__main__":
    unittest.main()
