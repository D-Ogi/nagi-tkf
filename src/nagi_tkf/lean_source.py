"""Structure of a Lean 4 source for the NAGI-TKF compiler (stdlib only, no Lean tool chain).

Two separate jobs:

- `exact_pieces` cuts a text into short pieces whose concatenation is the text. It knows no Lean, so it cannot
  lose a space, an indent or a line end. The container carries these pieces as tokens.
- `parse_lean_source` finds the top level commands, their names and the names that they use. This is a lexical
  reading, not an elaboration: it decides only where nodes start, how they are labelled and which edges they get.
  A command must start in column 0. A wrong guess here, for example about a macro with its own syntax, can give a
  coarse node, a wrong label or a wrong edge. It cannot change the text.
"""

from __future__ import annotations

import dataclasses
import re
from typing import Any, Dict, FrozenSet, List, Mapping, Optional, Sequence, Set, Tuple

# Every character matches one alternative, so the pieces always concatenate to the input.
_PIECE_RE = re.compile(r"\n| {1,256}|\w[\w']{0,255}|.", re.DOTALL)

_COMPONENT = r"(?:«[^»\n]{0,256}»|(?![λΠΣ])[^\W\d][\w'!?]*)"
# No alternative can fail after a long scan: an unterminated string matches up to the end of the text, and a name in
# guillemets has a length limit.
_LEX_RE = re.compile(
    r"(?P<line_comment>--[^\n]*)"
    r"|(?P<block_open>/-)"
    r"|(?P<raw_open>r#*\")"
    r"|(?P<string>\"(?:[^\"\\]|\\.)*(?:\"|\\?\Z))"
    r"|(?P<char>'(?:\\x[0-9A-Fa-f]{2}|\\u[0-9A-Fa-f]{4}|\\.|[^\\'\n])')"
    rf"|(?P<ident>{_COMPONENT}(?:\.{_COMPONENT})*)"
    r"|(?P<hash>#[a-z_]{4,}(?![\w'!?]))"  # `#eval`, `#check`; not `#s`, the cardinality of `s`
    r"|(?P<number>\d\w*)"
    r"|(?P<space>\s+)"
    r"|(?P<other>.)",
    re.DOTALL,
)
_BLOCK_EDGE_RE = re.compile(r"/-|-/")
_INTERPOLATED = ("s!", "f!", "m!")  # the string after one of these can hold code in braces
_INTERPOLATION_RE: Mapping[str, "re.Pattern[str]"] = {
    '"': re.compile(r'\\.|["{]', re.DOTALL),  # text with interpolation
    "{": re.compile(r"'(?:\\.|[^\\'\n])'|\\.|[\"{}]", re.DOTALL),  # code
    "'": re.compile(r'\\.|"', re.DOTALL),  # a plain string in the code
}

_DECL_KIND: Mapping[str, str] = {
    "theorem": "THEOREM",
    "lemma": "LEMMA",
    "example": "EXAMPLE",
    "axiom": "PROSE_CLAIM",  # stated, not proved
    "def": "DEFINITION",
    "abbrev": "DEFINITION",
    "structure": "DEFINITION",
    "class": "DEFINITION",
    "inductive": "DEFINITION",
    "coinductive": "DEFINITION",
    "instance": "DEFINITION",
    "opaque": "DEFINITION",
    "alias": "DEFINITION",
    "irreducible_def": "DEFINITION",
}
_MODIFIERS: FrozenSet[str] = frozenset(
    "private protected public meta noncomputable unsafe partial nonrec scoped local".split()
)
_OTHER_COMMANDS: FrozenSet[str] = frozenset(
    "import module prelude namespace section mutual end open export universe variable set_option attribute "
    "notation notation3 infix infixl infixr prefix postfix macro macro_rules syntax elab elab_rules "
    "declare_syntax_cat initialize builtin_initialize register_option register_simp_attr add_decl_doc "
    "include omit deriving suppress_compilation unsuppress_compilation run_cmd run_meta run_elab "
    "assert_not_exists library_note simproc dsimproc simproc_decl grind_pattern unif_hint".split()
)
_COMMANDS: FrozenSet[str] = frozenset(_DECL_KIND) | _OTHER_COMMANDS
_COMMENTS = ("line_comment", "block_comment")
_TITLE_CHARS = 160
# A source beyond these limits is not a normal one. It keeps its text and segments and gets no names or edges there,
# so that the time stays linear in the size of the file.
_MAX_SCOPES = 64
_MAX_OPENED = 256
_MAX_NAME_PARTS = 16
_MAX_NAMESPACE_CHARS = 1024

_OPENING = "([{⟨⦃"
_CLOSING = ")]}⟩⦄"
# Local names follow these words and signs, up to a sign such as `:`, `,` or `=` or to the end of the line.
_BINDERS: FrozenSet[str] = frozenset("fun λ Π Σ ∀ ∃ ∑ ∏ ⋃ ⋂ ⨆ ⨅ ⨁ ∫ ∮ let letI have haveI for".split())
_TACTIC_BINDERS: FrozenSet[str] = frozenset(  # not in a list such as `grind [intro foo]`
    "intro intros rintro obtain replace set choose ext rename_i by_cases case next".split()
)
_BINDER_SIGNS = "@!|'⁻"  # signs that can stand between a binder and its names
_AFTER_BINDERS: FrozenSet[str] = frozenset("where by extends from in with at do then else using ₀".split())


@dataclasses.dataclass(frozen=True)
class LeanSegment:
    """One contiguous part of a source. The segments of a file tile it without a gap."""

    start: int  # character offsets
    end: int
    kind: str  # NODE_KIND name
    title: str
    name: Optional[str]  # full name of the declaration, None when it has no name
    uses: Tuple[str, ...] = ()  # names in the code, as written, each one time
    spaces: Tuple[str, ...] = ()  # components of the enclosing namespace
    opened: Tuple[str, ...] = ()  # opened namespaces


@dataclasses.dataclass(frozen=True)
class LeanSource:
    imports: Tuple[str, ...]
    segments: Tuple[LeanSegment, ...]


@dataclasses.dataclass(frozen=True)
class _Lex:
    kind: str
    start: int
    end: int
    text: str


@dataclasses.dataclass
class _Scope:
    name: Optional[str]  # namespace component, None for a section
    opened: List[str] = dataclasses.field(default_factory=list)
    variables: Set[str] = dataclasses.field(default_factory=set)  # names of `variable` commands


@dataclasses.dataclass(frozen=True)
class _Command:
    first: int  # index of the first lexeme, with comments, attributes and modifiers
    keyword: int  # index of the keyword; equal to `first` for a module comment


@dataclasses.dataclass
class _Level:
    """One bracket level of a declaration while its local names are collected."""

    bracket: str
    collect: bool  # names here are local names
    inherited: bool  # the value of `collect` at the bracket
    one_line: bool = False  # the end of the line ends the names
    pending: Optional[List[str]] = None  # names that are local only if a `:` follows


def exact_pieces(text: str) -> List[str]:
    """Cut `text` into words, space runs, line feeds and single characters; `"".join` gives it back."""
    return _PIECE_RE.findall(text)


def _interpolated_end(text: str, quote: int) -> Optional[int]:
    """End of the interpolated string that starts at `quote`: code in braces can hold strings of its own.

    None when the string does not close.
    """
    open_parts, pos = ['"'], quote + 1
    while open_parts:
        m = _INTERPOLATION_RE[open_parts[-1]].search(text, pos)
        if m is None:
            return None
        part, sign, pos = open_parts[-1], m.group(), m.end()
        if len(sign) > 1:  # an escape or a character literal
            continue
        if (part in "\"'" and sign == '"') or sign == "}":
            open_parts.pop()
        elif sign == "{":
            open_parts.append("{")
        else:
            open_parts.append('"' if text[max(0, m.start() - 2) : m.start()] in _INTERPOLATED else "'")
    return pos


def _lex(text: str) -> List[_Lex]:
    out: List[_Lex] = []
    pos = 0
    interpolation = True  # after a string that does not close, the rest is read as plain strings: one more try for
    while pos < len(text):  # each string would read the file again, and a string must not hide the declarations after it
        m = _LEX_RE.match(text, pos)
        assert m is not None and m.lastgroup is not None  # `other` takes any character
        kind, end = m.lastgroup, m.end()
        if kind == "block_open":
            kind, depth = "block_comment", 1
            while depth:
                edge = _BLOCK_EDGE_RE.search(text, end)
                if edge is None:
                    end = len(text)
                    break
                depth += 1 if edge.group() == "/-" else -1
                end = edge.end()
        elif kind == "raw_open":
            closing = '"' + "#" * (len(m.group()) - 2)
            hit = text.find(closing, end)
            kind, end = "string", len(text) if hit < 0 else hit + len(closing)
        elif kind == "string" and interpolation and out and out[-1].text in _INTERPOLATED:
            closed = _interpolated_end(text, pos)
            interpolation = closed is not None
            end = end if closed is None else closed
        elif kind == "hash" and pos and text[pos - 1] not in "\n\ufeff":  # `#univ` in a term
            kind, end = "other", pos + 1
        out.append(_Lex(kind, pos, end, text[pos:end]))
        pos = end
    return out


def _is_module_comment(lx: _Lex) -> bool:
    return lx.kind == "block_comment" and lx.text.startswith("/-!")


def _skip_blank(lexemes: Sequence[_Lex], i: int) -> int:
    """Index of the first lexeme at or after `i` that is not space or an ordinary comment."""
    while i < len(lexemes) and (
        lexemes[i].kind == "space" or (lexemes[i].kind in _COMMENTS and not _is_module_comment(lexemes[i]))
    ):
        i += 1
    return i


def _skip_brackets(lexemes: Sequence[_Lex], i: int, opening: str, closing: str) -> int:
    """`i` is at an opening bracket; return the index after its partner."""
    depth = 0
    while i < len(lexemes):
        if lexemes[i].text == opening:
            depth += 1
        elif lexemes[i].text == closing:
            depth -= 1
            if depth == 0:
                return i + 1
        i += 1
    return i


def _command_at(lexemes: Sequence[_Lex], first: int) -> Tuple[Optional[_Command], int]:
    """Read comments, attributes and modifiers from `first`; a command keyword must follow them.

    Also returns the index after the lexemes that were read, so that no caller reads them again.
    """
    if _is_module_comment(lexemes[first]):
        return _Command(first, first), first + 1
    i = first
    while True:
        i = _skip_blank(lexemes, i)
        if i >= len(lexemes):
            return None, i
        lx = lexemes[i]
        if lx.text == "@" and i + 1 < len(lexemes) and lexemes[i + 1].text == "[":
            i = _skip_brackets(lexemes, i + 1, "[", "]")
        elif lx.kind == "ident" and lx.text in _MODIFIERS:
            i += 1
        elif lx.kind == "hash" or (lx.kind == "ident" and lx.text in _COMMANDS):
            if lx.text == "deriving":  # the command is `deriving instance`; a bare clause belongs to a type
                following = _skip_blank(lexemes, i + 1)
                if following >= len(lexemes) or lexemes[following].text != "instance":
                    return None, i + 1
            return _Command(first, i), i + 1
        else:
            return None, max(i, first + 1)


def _find_commands(text: str, lexemes: Sequence[_Lex]) -> List[_Command]:
    commands: List[_Command] = []
    i = 0
    while i < len(lexemes):
        lx = lexemes[i]
        at_line_start = lx.start == 0 or text[lx.start - 1] == "\n" or (lx.start == 1 and text[0] == "\ufeff")
        if at_line_start and lx.kind != "space":
            command, i = _command_at(lexemes, i)
            if command is not None:
                commands.append(command)
        else:
            i += 1
    return commands


def _next_ident(lexemes: Sequence[_Lex], i: int, end: int) -> Optional[str]:
    i = _skip_blank(lexemes, i)
    return lexemes[i].text if i < end and lexemes[i].kind == "ident" else None


def _name_index(lexemes: Sequence[_Lex], keyword: int, end: int) -> Optional[int]:
    """Index of the name that the declaration at `keyword` gives, None when it gives no name."""
    i = _skip_blank(lexemes, keyword + 1)
    word = lexemes[keyword].text
    if word == "example":
        return None
    if word == "class" and i < end and lexemes[i].text in ("inductive", "abbrev"):
        i = _skip_blank(lexemes, i + 1)
    if word == "instance" and i < end and lexemes[i].text == "(":  # (priority := low)
        i = _skip_blank(lexemes, _skip_brackets(lexemes, i, "(", ")"))
    return i if i < end and lexemes[i].kind == "ident" else None


def _opened_names(lexemes: Sequence[_Lex], keyword: int, end: int) -> List[str]:
    """Namespaces of an `open` command; a list in brackets, `hiding` or `renaming` ends the plain names."""
    names: List[str] = []
    for lx in lexemes[keyword + 1 : end]:
        if lx.kind == "ident":
            if lx.text in ("in", "hiding", "renaming"):
                break
            if lx.text != "scoped":
                names.append(lx.text)
        elif lx.kind != "space" and lx.kind not in _COMMENTS:
            break
    return names


def _ends_with_in(lexemes: Sequence[_Lex], first: int, end: int) -> bool:
    for lx in reversed(lexemes[first:end]):
        if lx.kind != "space" and lx.kind not in _COMMENTS:
            return lx.text == "in"
    return False


def _is_pattern(lexemes: Sequence[_Lex], i: int, end: int) -> bool:
    """Whether the `|` at `i` starts a match arm: its line has a `=>` that is not the one of a `fun`."""
    for k in range(i + 1, end - 1):
        lx = lexemes[k]
        if lx.text in ("fun", "λ") or (lx.kind == "space" and "\n" in lx.text):
            return False
        if lx.text == "=" and lexemes[k + 1].text == ">":
            return True
    return False


def _local_names(lexemes: Sequence[_Lex], start: int, end: int, keyword: str) -> Tuple[Set[str], Set[int]]:
    """Names that a declaration binds itself, and the places that only name a field or an argument (`n := 3`).

    `start` is after the name of the declaration, so parameters come first. A local name hides a global one in the
    whole declaration: this can lose an edge, but an edge to a wrong declaration is worse. One pass, no backtracking.
    """
    bound: Set[str] = set()
    assigned: Set[int] = set()
    levels = [_Level("", True, True)]
    in_where, field_indent, line_start, previous = False, None, False, ""
    for i in range(start, end):
        lx, level = lexemes[i], levels[-1]
        if lx.kind in _COMMENTS:
            continue
        if lx.kind == "space":
            if "\n" in lx.text:
                line_start = True
                level.collect = level.collect and not level.one_line
                if in_where and keyword in ("structure", "class") and len(levels) == 1:
                    indent = lx.text.rsplit("\n", 1)[1]
                    field_indent = indent if field_indent is None else field_indent
                    if indent == field_indent:
                        level.collect = level.one_line = True
            continue
        sign = lx.text
        if (
            (sign in _BINDERS and previous != ".")
            or (sign in _TACTIC_BINDERS and previous != "." and level.bracket != "[")
            or (sign == "|" and line_start and ("inductive" in keyword or _is_pattern(lexemes, i, end)))
            or (sign == "with" and i + 2 < end and lexemes[i + 2].text == "⟨")  # `rcases h with ⟨x, y⟩`
        ):
            level.collect, level.one_line, level.pending = True, True, None
        elif sign in _OPENING:
            if level.pending is not None:
                level.collect, level.pending = False, None
            optional = sign == "[" or (sign == "{" and not level.collect)  # `[Group G]`, `{x : T | p}`
            levels.append(_Level(sign, level.collect or optional, level.collect, pending=[] if optional else None))
        elif sign in _CLOSING:
            if len(levels) > 1:
                levels.pop()
            else:
                level.collect = False
        elif sign == ",":
            in_pattern = level.bracket == "⟨" or (level.bracket == "(" and level.collect and not level.one_line)
            level.collect = level.inherited and in_pattern  # `⟨x, y⟩`, `(x, y)`; not `(∀ x, p)`
        elif lx.kind == "ident" and sign not in _AFTER_BINDERS:
            following = _skip_blank(lexemes, i + 1)
            if following + 1 < end and lexemes[following].text == ":" and lexemes[following + 1].text == "=":
                in_fields = level.bracket == "{" and (previous == "," or line_start)
                if previous in ("(", "{") or in_fields or (line_start and in_where):
                    assigned.add(i)
                    level.pending = None
            if level.collect and "." not in sign:
                if level.pending is not None:
                    level.pending.append(sign)
                elif i not in assigned:
                    bound.add(sign)
        elif sign not in _BINDER_SIGNS or level.pending is not None:
            if level.pending and (sign == ":" or (level.bracket == "{" and len(level.pending) == 1 and sign in "|∈/")):
                bound.update(level.pending)
            level.pending = None
            level.collect = False
            in_where = in_where or (sign == "where" and len(levels) == 1)
        line_start, previous = False, sign
    return bound, assigned


def _first_line(text: str) -> str:
    for line in text.splitlines():
        line = " ".join(line.strip("/-!# \t").split())
        if line:
            return line[:_TITLE_CHARS]
    return ""


def parse_lean_source(text: str) -> LeanSource:
    """Split a Lean 4 source into segments at its top level commands."""
    lexemes = _lex(text)
    commands = _find_commands(text, lexemes)
    imports: List[str] = []
    scopes: List[_Scope] = []
    segments: List[LeanSegment] = []
    carried: Optional[int] = None  # first lexeme of a `... in` prefix that belongs to the next command
    carried_open: List[str] = []
    carried_variables: Set[str] = set()

    line, counted = 1, 0  # number of the line that holds the character offset `counted`

    def add(first: int, end: int, kind: str, title: str, name: Optional[str] = None, **names: Any) -> None:
        start = lexemes[first].start if segments else 0
        stop = lexemes[end].start if end < len(lexemes) else len(text)
        segments.append(LeanSegment(start, stop, kind, title[:_TITLE_CHARS], name, **names))

    plain_open = False  # the last segment is a run of non-declaration commands and can grow
    for index, command in enumerate(commands):
        end = commands[index + 1].first if index + 1 < len(commands) else len(lexemes)
        first = command.first if carried is None else carried
        word = lexemes[command.keyword]
        line, counted = line + text.count("\n", counted, word.start), word.start
        if _is_module_comment(word):
            add(first, end, "PARAGRAPH", _first_line(word.text) or "module comment")
            carried, carried_open, carried_variables, plain_open = None, [], set(), False
            continue
        if word.text not in _DECL_KIND and _ends_with_in(lexemes, command.keyword, end) and index + 1 < len(commands):
            carried = first
            if word.text == "open":
                carried_open += _opened_names(lexemes, command.keyword, end)
            elif word.text == "variable":
                carried_variables |= _local_names(lexemes, command.keyword + 1, end, word.text)[0]
            continue

        if word.text in _DECL_KIND:
            at = _name_index(lexemes, command.keyword, end)
            name, names = None, {}
            spaces = tuple(s.name for s in scopes if s.name is not None) if len(scopes) <= _MAX_SCOPES else None
            if spaces is not None and sum(map(len, spaces)) <= _MAX_NAMESPACE_CHARS:
                if at is not None:
                    short = lexemes[at].text
                    name = short[len("_root_.") :] if short.startswith("_root_.") else ".".join([*spaces, short])
                if sum(len(s.opened) for s in scopes) + len(carried_open) <= _MAX_OPENED:
                    after_name = (command.keyword if at is None else at) + 1
                    bound, assigned = _local_names(lexemes, after_name, end, word.text)
                    hidden = [bound, carried_variables, *(s.variables for s in scopes if s.variables)]
                    used = (
                        lx.text
                        for i, lx in enumerate(lexemes[command.keyword + 1 : end], command.keyword + 1)
                        if lx.kind == "ident" and i != at and i not in assigned
                        and lx.text not in _COMMANDS and lexemes[i - 1].text != "."
                        and not any(lx.text.split(".", 1)[0] in names for names in hidden)
                    )
                    names = {
                        "uses": tuple(dict.fromkeys(used)),
                        "spaces": spaces,
                        "opened": tuple([n for s in scopes for n in s.opened] + carried_open),
                    }
            title = f"{word.text} {name}" if name is not None else f"{word.text} at line {line}"
            add(first, end, _DECL_KIND[word.text], title, name, **names)
            carried, carried_open, carried_variables, plain_open = None, [], set(), False
            continue

        argument = _next_ident(lexemes, command.keyword + 1, end)
        if word.text == "import":
            if argument == "all":  # `import all M`, or a module `all` when no name follows
                argument = _next_ident(lexemes, _skip_blank(lexemes, command.keyword + 1) + 1, end) or argument
            if argument is not None:
                imports.append(argument)
        elif word.text == "namespace" and argument is not None:
            scopes += [_Scope(part) for part in argument.split(".")]
        elif word.text in ("section", "mutual"):
            count = len(argument.split(".")) if argument is not None and word.text == "section" else 1
            scopes += [_Scope(None) for _ in range(count)]
        elif word.text == "end":
            count = len(argument.split(".")) if argument is not None else 1
            del scopes[max(0, len(scopes) - count) :]
        elif word.text in ("open", "variable"):
            if not scopes:
                scopes.append(_Scope(None))  # file scope; an `end` never names it in a correct file
            if word.text == "open":
                scopes[-1].opened += _opened_names(lexemes, command.keyword, end)
            else:
                scopes[-1].variables |= _local_names(lexemes, command.keyword + 1, end, word.text)[0]
        if plain_open:
            last = segments[-1]
            stop = lexemes[end].start if end < len(lexemes) else len(text)
            segments[-1] = dataclasses.replace(last, end=stop)
        else:
            add(first, end, "PARAGRAPH", f"commands from line {line}")
            plain_open = True
        carried, carried_open, carried_variables = None, [], set()

    if text and not segments:
        segments.append(LeanSegment(0, len(text), "PARAGRAPH", _first_line(text) or "text", None))
    return LeanSource(tuple(dict.fromkeys(imports)), tuple(segments))


def resolve_uses(sources: Mapping[str, LeanSource]) -> Dict[Tuple[str, int], List[Tuple[str, int]]]:
    """Map (module, segment index) to the declarations that it uses, inside the given modules only.

    A declaration is visible when it comes earlier in the same module or from a module that is imported,
    directly or through others. A name that can mean two visible declarations gives nothing.
    """
    declared: Dict[str, Dict[str, List[int]]] = {}  # full name -> module -> its first two segments
    prefixes_of: Dict[str, Set[str]] = {}  # last components of a full name -> what can stand before them
    for module, source in sources.items():
        for index, segment in enumerate(source.segments):
            if segment.name is None:
                continue
            if segment.name not in declared:
                parts = segment.name.split(".")
                for cut in range(max(0, len(parts) - _MAX_NAME_PARTS), len(parts)):
                    prefixes_of.setdefault(".".join(parts[cut:]), set()).add(".".join(parts[:cut]))
            places = declared.setdefault(segment.name, {}).setdefault(module, [])
            if len(places) < 2:  # two are enough to make a name ambiguous
                places.append(index)

    out: Dict[Tuple[str, int], List[Tuple[str, int]]] = {}
    for module, source in sources.items():
        visible: Set[str] = set()
        queue = list(source.imports)
        while queue:
            other = queue.pop()
            if other in sources and other not in visible and other != module:
                visible.add(other)
                queue += sources[other].imports

        def target(used: str, groups: Sequence[Sequence[str]], index: int) -> Optional[Tuple[str, int]]:
            """The one declaration that `used` means. `a.b.c` can also be the field `c` of `a.b`."""
            parts = used.split(".")[:_MAX_NAME_PARTS]
            for size in range(len(parts), 0, -1):
                rest = ".".join(parts[:size])
                known = prefixes_of.get(rest)
                if known is None:
                    continue
                for group in groups:
                    names = [f"{prefix}.{rest}" if prefix else rest for prefix in group if prefix in known]
                    hits = [
                        (m, i) for full in names for m, places in declared[full].items() for i in places
                        if m in visible or (m == module and i < index)
                    ]
                    if hits:
                        return hits[0] if len(hits) == 1 else None
            return None

        for index, segment in enumerate(source.segments):
            # What can stand before a name, one group per priority: the inner namespace first, then the opened ones.
            spaces = segment.spaces
            groups = [[".".join(spaces[:depth])] for depth in range(len(spaces), -1, -1)]
            groups.append(list(dict.fromkeys(segment.opened)))
            found = [
                target(used[len("_root_.") :], [[""]], index) if used.startswith("_root_.") else target(used, groups, index)
                for used in segment.uses
            ]
            hits = [hit for hit in found if hit is not None]
            if hits:
                out[(module, index)] = hits
    return out
