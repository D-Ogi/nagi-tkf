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


def edges(text: str) -> set:
    """(user, used) pairs of one module."""
    source = ls.parse_lean_source(text)
    return {
        (source.segments[i].name, source.segments[k].name)
        for (_, i), targets in ls.resolve_uses({"M": source}).items() for _, k in targets
    }


def names(text: str) -> list:
    return [s.name for s in ls.parse_lean_source(text).segments if s.name is not None]


class TestLocalNames(unittest.TestCase):
    """`def n` and `def g` are global. An edge to `n` is right only where no local name hides it."""

    def _user(self, declaration: str, before: str = "") -> set:
        return {used for user, used in edges(f"def n := 1\ndef g := 2\n{before}{declaration}\n") if user not in ("n", "g")}

    def test_a_local_name_hides_a_global_one(self) -> None:
        for declaration in (
            "def f (n : Nat) := g n",
            "def f (a n : Nat) := g n",
            "def f {n} : Fin n := g",
            "def f n := g n",
            "def f [n : Foo] := g n",
            "theorem t :\n    ∀ n, g n",
            "theorem t : ∃ n : Nat, g n",
            "def f := fun n => g n",
            "def f := fun (a, n) => g n",
            "def f := fun ⟨a, n⟩ ↦ g n",
            "def f := {n : Nat | g n}",
            "def f := {n | g n}",
            "def f := let n := 3\n  g n",
            "theorem t : g := by\n  intro a n\n  exact n",
            "theorem t : g := by\n  obtain ⟨a, n⟩ := h\n  exact n",
            "theorem t : g := by\n  rcases h with ⟨a, n⟩\n  exact n",
            "theorem t : g := by\n  have n : p := q\n  exact n",
            "def f : Nat → Nat\n  | 0 => g\n  | n + 1 => n",
            "structure S where\n  n : Nat\n  h : g n",
            "inductive T\n  | mk (n : Nat) (h : g n) : T",
            "def f := h (n := g)",
            "def f := { n := g }",
            "def f := {\n  a := 1\n  n := g }",
            "instance : S where\n  n := g",
        ):
            with self.subTest(declaration=declaration):
                self.assertEqual(self._user(declaration), {"g"})

    def test_a_global_name_keeps_its_edge(self) -> None:
        for declaration in (
            "def f := n",
            "def f : Fin n := 0",
            "theorem t : n := by\n  rfl",
            "theorem t : (n : Int) = 1 := rfl",
            "theorem t (h : ∀ i, n i) : p := q",
            "theorem t : p := by\n  rw [(n h).symm, k]",
            "theorem t : p := by\n  grind [intro n]",
            "theorem t : p := by\n  suffices n = 1 by simp\n  rfl",
            "theorem t : p := by\n  first\n  | exact n\n  | rfl",
            "def f (a : Nat) [Foo n] := a",
            "structure S extends n where\n  a : Nat",
            "structure S where\n  a : Nat →\n    n",
            "def f := { a := n }",
            "def f := ∑ i ∈ s with p i, n := by",
            "def f := ∑ i ∈ s with n i, i := by",
            "theorem t : p := by\n  intro a\n  exact n",
        ):
            with self.subTest(declaration=declaration):
                self.assertEqual(self._user(declaration), {"n"})

    def test_variable_commands(self) -> None:
        self.assertEqual(self._user("def f := g n", "variable (n : Nat)\n"), {"g"})
        self.assertEqual(self._user("def f := g n", "variable (n : Nat) in\n"), {"g"})
        self.assertEqual(self._user("def f := n", "section\nvariable (n : Nat)\nend\n"), {"n"})
        self.assertEqual(self._user("def f := n", "variable [Foo n]\n"), {"n"})


class TestLexicalTraps(unittest.TestCase):
    def test_byte_order_mark(self) -> None:
        self.assertEqual(names("\ufeffnamespace A\ndef f := 1\nend A\n"), ["A.f"])

    def test_interpolated_string(self) -> None:
        for text in ('s!"{ "\ndef hidden := 1\n" }"', 'm!"a {f "{" } \\{ {s!"{x}"}"', 's!"{\'"\'}"'):
            with self.subTest(text=text):
                self.assertEqual(names(f"def a := {text}\ndef b := 2\n"), ["a", "b"])

    def test_a_string_that_does_not_close_hides_nothing(self) -> None:
        for text in ('s!"{ f \\"x\\" }"', 's!"{"', """s!"'{'\""""):
            with self.subTest(text=text):
                self.assertEqual(names(f"def a := {text}\ndef b := 2\ndef c := 3\n"), ["a", "b", "c"])

    def test_escape_in_the_code_of_a_string(self) -> None:
        # The later brace and quote would close what a wrong reading of the escapes left open, and hide `b`.
        self.assertEqual(names('def a := s!"{ f \\"x\\" }"\ndef b := y -- }\ndef c := "z"\n'), ["a", "b", "c"])

    def test_cardinality_is_not_a_command(self) -> None:
        self.assertEqual(edges("def univ := 1\ndef f := #univ\n"), {("f", "univ")})
        for name in ("k₀", "card₀", "card'"):
            with self.subTest(name=name):
                self.assertEqual(edges(f"def {name} := 1\ntheorem t :\n#{name} = 1 := by\n  rfl\n"), {("t", name)})
        self.assertEqual(len(ls.parse_lean_source("def a := 1\n#eval a\n#check a\n").segments), 2)

    def test_root_name(self) -> None:
        text = "namespace A\ndef _root_.B.f := 1\ndef g := B.f\ndef h := _root_.B.f\nend A\n"
        self.assertEqual(names(text), ["B.f", "A.g", "A.h"])
        self.assertEqual(edges(text), {("A.g", "B.f"), ("A.h", "B.f")})

    def test_a_module_with_the_name_all(self) -> None:
        self.assertEqual(ls.parse_lean_source("import all\nimport all B\n").imports, ("all", "B"))

    def test_title_is_plain_text(self) -> None:
        self.assertEqual(ls.parse_lean_source("/-! # The \\sum -/\n").segments[0].title, "The \\sum")


class TestHostileSizes(unittest.TestCase):
    def test_many_unknown_names_in_many_open_namespaces(self) -> None:
        text = "".join(f"namespace N{i}\n" for i in range(64)) + "".join(f"open O{i}\n" for i in range(256))
        source = ls.parse_lean_source(text + "".join(f"def d{i} := zz{i} yy{i} d{i - 1}\n" for i in range(20_000)))
        started = time.perf_counter()
        self.assertEqual(len(ls.resolve_uses({"M": source})), 19_999)
        self.assertLess(time.perf_counter() - started, 5.0)

    def test_time_grows_with_the_size(self) -> None:
        for part in ("a b\n", "fun ( ", "| a\n", "a --\n", "a : = ", 's!"{', 's!"{" ', "section\nopen Q\ndef x := a.b.c.d\nend\n"):
            with self.subTest(part=part):
                started = time.perf_counter()
                source = ls.parse_lean_source("def f := " + part * (600_000 // len(part)))
                ls.resolve_uses({"M": source})
                self.assertLess(time.perf_counter() - started, 6.0)  # about 1 s; minutes when it is quadratic

    def test_long_namespace_does_not_multiply(self) -> None:
        source = ls.parse_lean_source("namespace " + "a" * 200_000 + "\n" + "def x := 1\n" * 1_000)
        self.assertLess(sum(len(s.name or "") + len(s.title) for s in source.segments), 1_000_000)


if __name__ == "__main__":
    unittest.main()
