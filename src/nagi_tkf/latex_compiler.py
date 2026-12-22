"""Lossless, strictly iterative LaTeX + companion artifact compiler to NAGI-TKF/v1."""

from __future__ import annotations

import collections
import dataclasses
import hashlib
import math
import pathlib
import re
import sys
from typing import Dict, List, Optional, Sequence, Set, Tuple

from . import core as tc
from . import lean_source as ls
from . import tensor_factor as tf

_PROSE_STOPWORDS = frozenset({
    "the", "and", "for", "that", "with", "this", "from", "are", "was", "were", "have",
    "has", "had", "not", "but", "all", "can", "may", "will", "into", "its", "such",
    "then", "than", "when", "where", "which", "while", "also", "only", "each", "both",
    "more", "most", "some", "any", "one", "two", "three", "since", "thus", "hence",
    "let", "see", "our", "their", "these", "those", "there", "here", "over", "under",
    "between", "through", "across", "using", "used", "given", "show", "follows", "holds",
    "being", "other", "same", "first", "second", "third", "every", "above", "below",
    "because", "within", "without", "therefore", "however", "moreover", "namely",
    "resp", "respectively", "note", "remark", "proof", "theorem", "lemma", "proposition",
    "corollary", "definition", "section", "subsection", "equation", "table", "figure",
})
_DOMAIN_WORD_RE = re.compile(r"^[A-Za-z][A-Za-z0-9_-]{2,48}$")


# ---- Math Operator Classification Tables ----
_REL_SYMS = frozenset({
    "=", "<", ">", r"\le", r"\leq", r"\ge", r"\geq", r"\ne", r"\neq",
    r"\in", r"\notin", r"\ni", r"\subset", r"\subseteq", r"\supset", r"\supseteq",
    r"\equiv", r"\sim", r"\simeq", r"\approx", r"\cong", r"\propto",
    r"\to", r"\rightarrow", r"\leftarrow", r"\leftrightarrow", r"\mapsto",
    r"\implies", r"\iff", r"\Rightarrow", r"\Leftarrow", r"\Leftrightarrow",
    r"\hookrightarrow", r"\twoheadrightarrow", r"\prec", r"\preceq", r"\succ", r"\succeq",
    r"\mid", r"\nmid", r"\parallel", r"\perp", r"\coloneqq", r"\eqqcolon", ":=",
})

_BIN_OPS = frozenset({
    "+", "-", "*", "/", r"\cdot", r"\times", r"\otimes", r"\oplus", r"\odot",
    r"\circ", r"\wedge", r"\vee", r"\cap", r"\cup", r"\setminus", r"\pm", r"\mp",
    r"\star", r"\ast", r"\bullet", r"\boxplus", r"\boxtimes", r"\triangleleft",
})

_BIG_OPS = frozenset({
    r"\sum", r"\prod", r"\coprod", r"\int", r"\iint", r"\oint",
    r"\bigcup", r"\bigcap", r"\bigoplus", r"\bigotimes", r"\bigvee", r"\bigwedge",
    r"\sup", r"\inf", r"\lim", r"\limsup", r"\liminf", r"\max", r"\min", r"\arg",
})

_QUANTIFIERS = frozenset({r"\forall", r"\exists", r"\nexists"})

_FUNCS = frozenset({
    r"\log", r"\ln", r"\exp", r"\sin", r"\cos", r"\tan", r"\det", r"\dim",
    r"\ker", r"\hom", r"\deg", r"\gcd", r"\lcm", r"\Pr", r"\Re", r"\Im",
    r"\operatorname", r"\operatorname*", r"\sqrt",
})

_ACCENTS = frozenset({
    r"\hat", r"\widehat", r"\tilde", r"\widetilde", r"\bar", r"\overline",
    r"\underline", r"\vec", r"\dot", r"\ddot", r"\check", r"\breve",
    r"\mathbb", r"\mathcal", r"\mathscr", r"\mathfrak", r"\mathrm", r"\mathbf",
    r"\mathsf", r"\mathtt", r"\mathit", r"\bm", r"\boldsymbol", r"\operatorname",
})

_TEXT_CMDS = frozenset({r"\text", r"\textrm", r"\textit", r"\textbf", r"\mbox", r"\hbox"})

_MATH_TOK_RE = re.compile(
    r"(\\[A-Za-z@]+\*?|\\[^A-Za-z\s]|[0-9]+(?:\.[0-9]+)?|[A-Za-z]+|:=|[{}()\[\]^_&.,:;!+\-*/=<>|'])"
)


class _SymInterner:
    """Collects symbols during build; remaps to canonical sorted SYMT IDs at finalize."""

    def __init__(self) -> None:
        self._set: Set[str] = set()

    def add(self, s: str) -> str:
        # Strip NUL if ever produced during token slicing; C0/C1/bidi fail closed in validate_symbol_text.
        if "\x00" in s:
            s = s.replace("\x00", "")
        self._set.add(s)
        return s

    def finalize(self) -> Tuple[List[str], Dict[str, int]]:
        # Canonical ascending raw UTF-8 byte order
        ordered = sorted(self._set, key=lambda x: x.encode("utf-8"))
        mapping = {s: i for i, s in enumerate(ordered)}
        return ordered, mapping


@dataclasses.dataclass
class _DraftMast:
    opcode: int
    arity: int
    depth: int
    parent_rel: int
    sym: Optional[str]


def compile_math_ast_iterative(
    expr_src: str, is_tikz: bool = False
) -> Tuple[List[_DraftMast], int, int, List[str]]:
    """Strictly iterative (zero-recursion) LaTeX math / TikZ -> MAST opcode compiler.

    Returns (mast_nodes, max_depth, complexity_score, math_symbols_list).
    Enforces MAX_AST_DEPTH strictly.
    """
    nodes: List[_DraftMast] = []
    math_syms: List[str] = []

    def add_node(op: int, parent_rel: int, depth: int, sym: Optional[str]) -> int:
        clamped_depth = min(depth, tc.MAX_AST_DEPTH)
        idx = len(nodes)
        nodes.append(_DraftMast(op, 0, clamped_depth, parent_rel, sym))
        if parent_rel != tc.NONE_U32:
            p = nodes[parent_rel]
            if p.arity < 255:
                p.arity += 1
        return idx

    if is_tikz:
        root = add_node(tc.MAST_OP_BY_NAME["TIKZ_PRIM"], tc.NONE_U32, 0, "tikzpicture")
        for m in re.finditer(r"\\(draw|fill|filldraw|path|node|coordinate|foreach|clip|shade)\b([^\n;]*)", expr_src):
            cmd = "\\" + m.group(1)
            args = m.group(2).strip()[:96]
            pidx = add_node(tc.MAST_OP_BY_NAME["TIKZ_PRIM"], root, 1, cmd)
            math_syms.append(cmd)
            if args:
                add_node(tc.MAST_OP_BY_NAME["TEXT_ANNOT"], pidx, 2, args)
        max_d = max((n.depth for n in nodes), default=0)
        return nodes, max_d, len(nodes), math_syms

    # Strip \label{...} from math AST (captured separately on MATH/NODE)
    cleaned = re.sub(r"\\label\{[^}]*\}", "", expr_src)
    tokens = _MATH_TOK_RE.findall(cleaned)
    root = add_node(tc.MAST_OP_BY_NAME["SEQ"], tc.NONE_U32, 0, None)

    # Explicit stack of (parent_idx, depth, close_kind)
    # close_kind: "brace", "group", "pending1" (consume 1 atom/group), "pending2" (consume 2)
    stack: List[List[int | str]] = [[root, 0, "root"]]
    i = 0
    n_tok = len(tokens)
    complexity = 0

    def cur_parent() -> Tuple[int, int]:
        return int(stack[-1][0]), int(stack[-1][1])

    def pop_pending() -> None:
        while len(stack) > 1 and stack[-1][2] in ("pending1", "pending2"):
            if stack[-1][2] == "pending2":
                stack[-1][2] = "pending1"
                break
            stack.pop()

    while i < n_tok:
        tok = tokens[i]
        i += 1
        pidx, pdepth = cur_parent()
        ndepth = min(pdepth + 1, tc.MAX_AST_DEPTH)

        if tok == "{":
            if pdepth < tc.MAX_AST_DEPTH - 1:
                gidx = add_node(tc.MAST_OP_BY_NAME["DELIM_GROUP"], pidx, ndepth, "{}")
                stack.append([gidx, ndepth, "brace"])
            continue
        if tok == "}":
            # Pop until matching brace if present
            if any(frame[2] == "brace" for frame in stack):
                while len(stack) > 1 and stack[-1][2] != "brace":
                    stack.pop()
                if len(stack) > 1 and stack[-1][2] == "brace":
                    stack.pop()
                pop_pending()
            continue

        if tok in ("(", "["):
            if pdepth < tc.MAX_AST_DEPTH - 1:
                gidx = add_node(tc.MAST_OP_BY_NAME["DELIM_GROUP"], pidx, ndepth, tok)
                stack.append([gidx, ndepth, "paren"])
            complexity += 1
            continue
        if tok in (")", "]"):
            if any(frame[2] == "paren" for frame in stack):
                while len(stack) > 1 and stack[-1][2] != "paren":
                    stack.pop()
                if len(stack) > 1 and stack[-1][2] == "paren":
                    group = nodes[int(stack.pop()[0])]
                    if group.sym + tok not in ("()", "[]"):  # a half-open interval keeps both delimiters
                        group.sym += tok
                pop_pending()
            continue

        if tok == r"\begin" and i + 2 < n_tok and tokens[i] == "{":
            env_name = tokens[i + 1]
            # advance past }
            j = i + 2
            while j < n_tok and tokens[j] != "}":
                env_name += tokens[j]
                j += 1
            i = min(j + 1, n_tok)
            if pdepth < tc.MAX_AST_DEPTH - 1:
                midx = add_node(tc.MAST_OP_BY_NAME["MATRIX_CASES"], pidx, ndepth, env_name)
                stack.append([midx, ndepth, "env"])
            complexity += 3
            continue
        if tok == r"\end" and i + 2 < n_tok and tokens[i] == "{":
            j = i + 2
            while j < n_tok and tokens[j] != "}":
                j += 1
            i = min(j + 1, n_tok)
            if any(frame[2] == "env" for frame in stack):
                while len(stack) > 1 and stack[-1][2] != "env":
                    stack.pop()
                if len(stack) > 1 and stack[-1][2] == "env":
                    stack.pop()
                pop_pending()
            continue

        if tok == "^":
            if pdepth < tc.MAX_AST_DEPTH - 1:
                sidx = add_node(tc.MAST_OP_BY_NAME["SUP"], pidx, ndepth, "^")
                stack.append([sidx, ndepth, "pending1"])
            complexity += 2
            continue
        if tok == "_":
            if pdepth < tc.MAX_AST_DEPTH - 1:
                sidx = add_node(tc.MAST_OP_BY_NAME["SUB"], pidx, ndepth, "_")
                stack.append([sidx, ndepth, "pending1"])
            complexity += 1
            continue
        if tok in (r"\frac", r"\dfrac", r"\tfrac", r"\binom"):
            if pdepth < tc.MAX_AST_DEPTH - 1:
                fidx = add_node(tc.MAST_OP_BY_NAME["FRAC"], pidx, ndepth, tok)
                stack.append([fidx, ndepth, "pending2"])
            math_syms.append(tok)
            complexity += 3
            continue
        if tok in _ACCENTS:
            if pdepth < tc.MAX_AST_DEPTH - 1:
                aidx = add_node(tc.MAST_OP_BY_NAME["ACCENT_DECOR"], pidx, ndepth, tok)
                stack.append([aidx, ndepth, "pending1"])
            math_syms.append(tok)
            complexity += 1
            continue
        if tok in _TEXT_CMDS:
            if pdepth < tc.MAX_AST_DEPTH - 1:
                tidx = add_node(tc.MAST_OP_BY_NAME["TEXT_ANNOT"], pidx, ndepth, tok)
                stack.append([tidx, ndepth, "pending1"])
            continue
        if tok in (r"\left", r"\right", r"\bigl", r"\bigr", r"\Bigl", r"\Bigr", r"\big", r"\Big", r"\,", r"\;", r"\:", r"\!", r"\quad", r"\qquad", r"\displaystyle"):
            # Formatting spacing / sizing hint - non-semantic for algebra, skip
            continue

        # Leaf / operator classification
        if tok in _REL_SYMS:
            op = tc.MAST_OP_BY_NAME["REL"]
            math_syms.append(tok)
            complexity += 2
        elif tok in _BIN_OPS:
            op = tc.MAST_OP_BY_NAME["OP_BIN"]
            math_syms.append(tok)
            complexity += 2
        elif tok in _BIG_OPS:
            op = tc.MAST_OP_BY_NAME["BIG_OP"]
            math_syms.append(tok)
            complexity += 4
        elif tok in _QUANTIFIERS:
            op = tc.MAST_OP_BY_NAME["QUANTIFIER"]
            math_syms.append(tok)
            complexity += 3
        elif tok in _FUNCS:
            op = tc.MAST_OP_BY_NAME["FUNC_CALL"]
            math_syms.append(tok)
            complexity += 2
        elif tok[0].isdigit():
            op = tc.MAST_OP_BY_NAME["NUMBER"]
            complexity += 1
        elif tok.startswith("\\"):
            op = tc.MAST_OP_BY_NAME["CMD_SYM"]
            math_syms.append(tok)
            complexity += 2
        elif tok[0].isalpha():
            op = tc.MAST_OP_BY_NAME["IDENT"]
            math_syms.append(tok)
            complexity += 1
        elif tok in (",", ";", ":", "|"):
            op = tc.MAST_OP_BY_NAME["SET_TUPLE"]
            complexity += 1
        else:
            op = tc.MAST_OP_BY_NAME["OP_UNARY"]
            complexity += 1

        add_node(op, pidx, ndepth, tok)
        pop_pending()

    max_d = max((n.depth for n in nodes), default=0)
    return nodes, max_d, complexity, math_syms


# ---- Guaranteed Linear-Time O(n) Iterative Math-Span Scanner (Zero ReDoS) ----
_MATH_OPEN_RE = re.compile(
    r"\\begin\{(?P<env>equation\*?|align\*?|tikzpicture)\}"
    r"|(?P<disp>\\\[)"
    r"|(?P<inl1>\\\()"
    r"|(?<!\\)(?P<inl2>\$)"
)


def iter_math_spans_linear(text: str) -> List[Tuple[int, int, str, int, bool]]:
    """Scan all nested math environments & inline/display math in guaranteed O(n) time.

    Returns list of (span_start, span_end, inner_body, math_mode, is_tikz).
    Caches failed closing delimiter searches so unclosed adversarial openers NEVER cause O(n^2) backtracking!
    """
    spans: List[Tuple[int, int, str, int, bool]] = []
    n = len(text)
    pos = 0
    # Once a closing delimiter is not found anywhere at or after `pos`, record its key as exhausted
    no_more_closer: Set[str] = set()

    while pos < n:
        m = _MATH_OPEN_RE.search(text, pos)
        if not m:
            break
        start = m.start()
        body_start = m.end()

        if m.group("env") is not None:
            ename = m.group("env")
            close_pat = f"\\end{{{ename}}}"
            if close_pat in no_more_closer:
                pos = body_start
                continue
            cpos = text.find(close_pat, body_start)
            if cpos == -1:
                no_more_closer.add(close_pat)
                pos = body_start
                continue
            mode = 4 if ename == "tikzpicture" else (2 if ename.startswith("equation") else 3)
            spans.append((start, cpos + len(close_pat), text[body_start:cpos], mode, ename == "tikzpicture"))
            pos = cpos + len(close_pat)
        elif m.group("disp") is not None:
            if r"\]" in no_more_closer:
                pos = body_start
                continue
            cpos = text.find(r"\]", body_start)
            if cpos == -1:
                no_more_closer.add(r"\]")
                pos = body_start
                continue
            spans.append((start, cpos + 2, text[body_start:cpos], 1, False))
            pos = cpos + 2
        elif m.group("inl1") is not None:
            if r"\)" in no_more_closer:
                pos = body_start
                continue
            cpos = text.find(r"\)", body_start)
            if cpos == -1:
                no_more_closer.add(r"\)")
                pos = body_start
                continue
            spans.append((start, cpos + 2, text[body_start:cpos], 0, False))
            pos = cpos + 2
        else:
            # Inline $...$ on single line (skip escaped \$)
            nl = text.find("\n", body_start)
            limit = nl if nl != -1 else n
            j = body_start
            cpos = -1
            while j < limit:
                idx = text.find("$", j, limit)
                if idx == -1:
                    break
                if idx == body_start or text[idx - 1] != "\\":
                    cpos = idx
                    break
                j = idx + 1
            if cpos == -1 or cpos == body_start:
                pos = body_start
                continue
            spans.append((start, cpos + 1, text[body_start:cpos], 0, False))
            pos = cpos + 1

    return spans

_WORD_TOK_RE = re.compile(r"\\[A-Za-z@]+\*?|[A-Za-z0-9_'-]+|[^\sA-Za-z0-9_']")


def _extract_brace_arg(text: str, pos: int) -> Tuple[str, int]:
    """Iterative balanced-brace argument reader starting at `{`."""
    n = len(text)
    if pos >= n or text[pos] != "{":
        return "", pos
    depth = 0
    start = pos + 1
    i = pos
    while i < n:
        ch = text[i]
        if ch == "\\" and i + 1 < n:
            i += 2
            continue
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return text[start:i], i + 1
        i += 1
    return text[start:], n


def _extract_opt_arg(text: str, pos: int) -> Tuple[Optional[str], int]:
    """Iterative balanced `[...]` optional argument reader."""
    n = len(text)
    while pos < n and text[pos] in " \t\r\n":
        pos += 1
    if pos >= n or text[pos] != "[":
        return None, pos
    depth = 0
    start = pos + 1
    i = pos
    while i < n:
        ch = text[i]
        if ch == "\\" and i + 1 < n:
            i += 2
            continue
        if ch == "[":
            depth += 1
        elif ch == "]":
            depth -= 1
            if depth == 0:
                return text[start:i], i + 1
        i += 1
    return text[start:], n


@dataclasses.dataclass
class _DraftNode:
    node_id: int
    kind: int
    flags: int
    depth: int
    parent_id: int
    label: Optional[str]
    title: Optional[str]
    art_id: int
    src_start: int
    src_end: int
    raw_body: str
    is_display_math_env: bool = False
    math_mode: int = 0
    is_tikz: bool = False
    tok_offset: int = 0
    tok_len: int = 0
    math_offset: int = 0
    math_len: int = 0
    refs: List[str] = dataclasses.field(default_factory=list)
    cites: List[str] = dataclasses.field(default_factory=list)
    extra_labels: List[str] = dataclasses.field(default_factory=list)
    # Tokens of a Lean source as symbols (SPEC 4.4); None for a body that the LaTeX tokenizer reads.
    exact_tokens: Optional[List[str]] = None


_ENV_KIND_MAP = {
    "abstract": "ABSTRACT",
    "definition": "DEFINITION",
    "lemma": "LEMMA",
    "proposition": "PROPOSITION",
    "theorem": "THEOREM",
    "corollary": "COROLLARY",
    "proof": "PROOF",
    "example": "EXAMPLE",
    "remark": "REMARK",
    "equation": "EQUATION",
    "equation*": "EQUATION",
    "align": "EQUATION",
    "align*": "EQUATION",
    "figure": "FIGURE_GRAPH",
}

_CLAIM_KINDS = frozenset({
    tc.NODE_KIND_BY_NAME["THEOREM"],
    tc.NODE_KIND_BY_NAME["LEMMA"],
    tc.NODE_KIND_BY_NAME["PROPOSITION"],
    tc.NODE_KIND_BY_NAME["COROLLARY"],
})

_STRUCT_CMD_RE = re.compile(
    r"\\(?P<cmd>paperpart|section|subsection|subsubsection|paragraph)\*?(?=\s*\{)"
    r"|\\begin\{(?P<env>abstract|definition|lemma|proposition|theorem|corollary|proof|example|remark|equation\*?|align\*?|figure|thebibliography)\}"
)


def _find_matching_end(text: str, env_name: str, search_start: int) -> Tuple[int, int]:
    """Iterative nesting-aware finder for `\\end{env_name}`."""
    begin_pat = f"\\begin{{{env_name}}}"
    end_pat = f"\\end{{{env_name}}}"
    depth = 1
    pos = search_start
    n = len(text)
    while pos < n:
        nb = text.find(begin_pat, pos)
        ne = text.find(end_pat, pos)
        if ne == -1:
            return n, n
        if nb != -1 and nb < ne:
            depth += 1
            pos = nb + len(begin_pat)
        else:
            depth -= 1
            if depth == 0:
                return ne, ne + len(end_pat)
            pos = ne + len(end_pat)
    return n, n


@dataclasses.dataclass(frozen=True)
class _LeanPart:
    kind: str
    label: Optional[str]
    title: str
    byte_start: int
    byte_end: int
    tokens: List[str]
    refs: List[str]


@dataclasses.dataclass
class _LeanModule:
    art_id: int
    name: str
    raw: bytes
    source: ls.LeanSource
    parts: List[_LeanPart] = dataclasses.field(default_factory=list)

    @property
    def artifact_name(self) -> str:
        return f"{self.name}.lean"

    @property
    def file_label(self) -> str:
        return f"artifact:{self.artifact_name}"


def _split_verbatim(body: str) -> List[Tuple[str, bool]]:
    """Cut a body into prose and the insides of verbatim blocks (second item true)."""
    parts: List[Tuple[str, bool]] = []
    start = 0
    while True:
        a = body.find(r"\begin{verbatim}", start)
        b = body.find(r"\end{verbatim}", a) if a >= 0 else -1
        if b < 0:
            return parts + [(body[start:], False)]
        a += len(r"\begin{verbatim}")
        parts += [(body[start:a], False), (body[a:b], True)]
        start = b


def _exact_tokens(text: str) -> List[str]:
    return [tc.escape_exact_text(piece) for piece in ls.exact_pieces(text)]


def _read_lean_modules(root: pathlib.Path, paths: Sequence[str], first_art_id: int) -> List[_LeanModule]:
    """Read Lean files and lay out their nodes: one part per segment, with labels, byte spans, tokens and refs."""
    modules: List[_LeanModule] = []
    texts: List[str] = []
    for path in paths:
        relative = pathlib.PurePosixPath(path.replace("\\", "/"))
        if relative.suffix != ".lean" or relative.is_absolute() or ".." in relative.parts:
            raise tc.TKFSecurityError(f"Not a relative path of a .lean file: {path!r}")
        raw = tc.read_bounded_regular_file(root / relative, tc.MAX_FILE_BYTES)
        try:
            texts.append(raw.decode("utf-8"))
        except UnicodeDecodeError as exc:
            raise tc.TKFSecurityError(f"Lean source is not valid UTF-8: {path!r}") from exc
        name = ".".join(relative.with_suffix("").parts)
        modules.append(_LeanModule(first_art_id + len(modules), name, raw, ls.parse_lean_source(texts[-1])))

    sources = {m.name: m.source for m in modules}
    labels: Dict[Tuple[str, int], str] = {}
    for module in modules:
        taken: Set[str] = set()
        for index, segment in enumerate(module.source.segments):
            if segment.name is not None and segment.name not in taken:  # a second one with the name gets no label
                taken.add(segment.name)
                labels[(module.name, index)] = f"lean:{module.name}:{segment.name}"
    uses = ls.resolve_uses(sources)
    for module, text in zip(modules, texts):
        cursor = 0
        for index, segment in enumerate(module.source.segments):
            body = text[segment.start : segment.end]
            size = len(body.encode("utf-8"))
            module.parts.append(_LeanPart(
                kind=segment.kind,
                label=labels.get((module.name, index)),
                title=segment.title,
                byte_start=cursor,
                byte_end=cursor + size,
                tokens=_exact_tokens(body),
                refs=[labels[target] for target in uses.get((module.name, index), ()) if target in labels],
            ))
            cursor += size
    return modules


def compile_openai_paper(
    ref_dir: pathlib.Path,
    profile: int = tc.PROFILE_SEMANTIC_TENSOR,
    rank: int = 24,
    *,
    main_name: str = "main.tex",
    readme_name: str = "README.md",
    readme_title: str = "OpenAI preprint README and BibTeX citation",
    lean_name: Optional[str] = "lean-385.md",
    pdf_name: Optional[str] = "paper.pdf",
    lean_root: str = ".",
    lean_sources: Sequence[str] = (),
    knowledge_records: Sequence[Any] = (),
    embed_boot: bool = False,
) -> Tuple[tc.TKFDocument, bytes]:
    """Compile a LaTeX monograph + companion artifacts into 20-section NAGI-TKF v1-rc1.

    `lean_sources` are paths of Lean files relative to `ref_dir / lean_root`; `A/B.lean` is the module `A.B`.
    """
    if profile not in tc.PROFILE_NAMES:
        raise tc.TKFSecurityError(f"Unknown profile: {profile}")
    interner = _SymInterner()

    main_tex_path = ref_dir / main_name
    readme_path = ref_dir / readme_name
    lean_doc_path = (ref_dir / lean_name) if lean_name is not None else None
    pdf_path = (ref_dir / pdf_name) if pdf_name is not None else None

    main_bytes = tc.read_bounded_regular_file(main_tex_path, tc.MAX_FILE_BYTES)
    main_text = main_bytes.decode("utf-8")
    readme_bytes = tc.read_bounded_regular_file(readme_path, tc.MAX_FILE_BYTES)
    readme_text = readme_bytes.decode("utf-8")
    lean_bytes = tc.read_bounded_regular_file(lean_doc_path, tc.MAX_FILE_BYTES) if lean_doc_path is not None else None
    lean_text = lean_bytes.decode("utf-8") if lean_bytes is not None else None
    pdf_bytes = tc.read_bounded_regular_file(pdf_path, tc.MAX_FILE_BYTES) if pdf_path is not None else None

    # Byte-offset lookup table for UTF-8 char index -> byte offset (exact O(1) provenance!)
    def build_char_to_byte(text: str) -> List[int]:
        c2b = [0] * (len(text) + 1)
        b = 0
        for idx, ch in enumerate(text):
            b += len(ch.encode("utf-8"))
            c2b[idx + 1] = b
        return c2b

    main_c2b = build_char_to_byte(main_text)
    readme_c2b = build_char_to_byte(readme_text)
    lean_c2b = build_char_to_byte(lean_text) if lean_text is not None else None

    art_specs: List[Tuple[int, int, str, bytes]] = [
        (0, 0, main_name, main_bytes),
        (1, 1, readme_name, readme_bytes),
    ]
    lean_art_id: Optional[int] = None
    pdf_art_id: Optional[int] = None
    if lean_name is not None and lean_bytes is not None:
        lean_art_id = len(art_specs)
        art_specs.append((lean_art_id, 3, lean_name, lean_bytes))
    if pdf_name is not None and pdf_bytes is not None:
        pdf_art_id = len(art_specs)
        art_specs.append((pdf_art_id, 2, pdf_name, pdf_bytes))
    lean_modules = _read_lean_modules(ref_dir / lean_root, lean_sources, first_art_id=len(art_specs))
    art_specs += [(m.art_id, tc.ART_ROLE_LEAN, m.artifact_name, m.raw) for m in lean_modules]
    for _, _, aname, _ in art_specs:
        tc.validate_artifact_name(aname)
        interner.add(aname)
    if len({aname.casefold() for _, _, aname, _ in art_specs}) != len(art_specs):  # one file on some systems
        raise tc.TKFSecurityError("Two artifacts have the same name (upper and lower case are equal)")

    draft_nodes: List[_DraftNode] = []

    def add_draft_node(
        kind_name: str,
        parent_id: int,
        depth: int,
        art_id: int,
        src_start: int,
        src_end: int,
        raw_body: str,
        label: Optional[str] = None,
        title: Optional[str] = None,
        flags: int = 0,
        is_display_math_env: bool = False,
        math_mode: int = 0,
        is_tikz: bool = False,
    ) -> _DraftNode:
        nid = len(draft_nodes)
        if label:
            interner.add(label)
            flags |= 1
        if title:
            interner.add(title)
        nd = _DraftNode(
            node_id=nid,
            kind=tc.NODE_KIND_BY_NAME[kind_name],
            flags=flags,
            depth=depth,
            parent_id=parent_id,
            label=label,
            title=title,
            art_id=art_id,
            src_start=src_start,
            src_end=src_end,
            raw_body=raw_body,
            is_display_math_env=is_display_math_env,
            math_mode=math_mode,
            is_tikz=is_tikz,
        )
        draft_nodes.append(nd)
        return nd

    # Root node (id 0) - extract real \title{...} from main.tex preamble
    doc_title = "LaTeX Monograph"
    tm = re.search(r"\\title\{", main_text[:2500])
    if tm:
        raw_t, _ = _extract_brace_arg(main_text, tm.end() - 1)
        doc_title = " ".join(raw_t.replace("\n", " ").split())[:180]
    root_label = (
        "paper:openai:sac-atg"
        if "Simultaneous adelic" in doc_title
        else "paper:nagi:root"
    )
    root = add_draft_node(
        "ROOT",
        tc.NONE_U32,
        0,
        0,
        0,
        len(main_bytes),
        "",
        label=root_label,
        title=doc_title,
    )

    # Split main.tex into preamble + body + postamble
    doc_begin = main_text.find(r"\begin{document}")
    doc_end = main_text.rfind(r"\end{document}")
    body_start = doc_begin + len(r"\begin{document}")
    if doc_begin == -1 or doc_end == -1 or doc_end < body_start:
        raise tc.TKFSecurityError("Invalid LaTeX document: missing or inverted \\begin{document}/\\end{document}")

    # Preamble node (covers 0 .. body_start)
    add_draft_node(
        "PREAMBLE_MACRO",
        root.node_id,
        1,
        0,
        0,
        main_c2b[body_start],
        main_text[:body_start],
        label="preamble:main",
        title="LaTeX preamble, theorem styles, and macro definitions",
    )

    # Hierarchy state stack: [root, part, section, subsection, paragraph]
    level_rank = {
        "paperpart": 1,
        "section": 2,
        "subsection": 3,
        "subsubsection": 4,
        "paragraph": 4,
    }
    level_kind = {
        "paperpart": "PART",
        "section": "SECTION",
        "subsection": "SUBSECTION",
        "subsubsection": "PARAGRAPH",
        "paragraph": "PARAGRAPH",
    }
    active_parents: Dict[int, int] = {0: root.node_id}

    def current_parent() -> Tuple[int, int]:
        max_lvl = max(active_parents.keys())
        pid = active_parents[max_lvl]
        return pid, draft_nodes[pid].depth + 1

    def emit_interstitial_prose(c_start: int, c_end: int) -> None:
        seg = main_text[c_start:c_end]
        if not seg.strip():
            return
        pid, dep = current_parent()
        lbls = re.findall(r"\\label\{([^}]+)\}", seg)
        nd = add_draft_node(
            "PROSE_CLAIM",
            pid,
            dep,
            0,
            main_c2b[c_start],
            main_c2b[c_end],
            seg,
            label=lbls[0] if lbls else None,
        )
        if len(lbls) > 1:
            nd.extra_labels.extend(lbls[1:])

    # Track PROVES pairs: (proof_node_id, optional_target_ref_or_prev_claim_id)
    proves_links: List[Tuple[int, int, Optional[str]]] = []
    last_claim_node_id: Optional[int] = None

    pos = body_start
    while pos < doc_end:
        m = _STRUCT_CMD_RE.search(main_text, pos, doc_end)
        if not m:
            emit_interstitial_prose(pos, doc_end)
            break

        if m.start() > pos:
            emit_interstitial_prose(pos, m.start())

        if m.group("cmd"):
            cmd = m.group("cmd")
            brace_pos = main_text.find("{", m.end())
            title_txt, after_title = _extract_brace_arg(main_text, brace_pos)
            # Check for immediate \label{...}
            lbl: Optional[str] = None
            lm = re.match(r"\s*\\label\{([^}]+)\}", main_text[after_title:doc_end])
            end_c = after_title
            if lm:
                lbl = lm.group(1)
                end_c = after_title + lm.end()

            rk = level_rank[cmd]
            # Pop deeper levels
            for k in list(active_parents.keys()):
                if k >= rk:
                    del active_parents[k]
            parent_lvl = max(active_parents.keys())
            pid = active_parents[parent_lvl]
            nd = add_draft_node(
                level_kind[cmd],
                pid,
                draft_nodes[pid].depth + 1,
                0,
                main_c2b[m.start()],
                main_c2b[end_c],
                main_text[m.start():end_c],
                label=lbl,
                title=title_txt.strip(),
            )
            active_parents[rk] = nd.node_id
            pos = end_c
            continue

        env = m.group("env")
        env_body_start = m.end()
        env_end_inner, env_end_outer = _find_matching_end(main_text, env, env_body_start)
        raw_env_full = main_text[m.start():env_end_outer]

        if env == "thebibliography":
            # Parse every \bibitem as a CITATION node under a dedicated BIB container
            bib_parent = add_draft_node(
                "SECTION",
                root.node_id,
                1,
                0,
                main_c2b[m.start()],
                main_c2b[env_end_outer],
                "",
                label="sec:bibliography",
                title="Bibliography",
            )
            bib_inner = main_text[env_body_start:env_end_inner]
            bib_matches = list(re.finditer(r"\\bibitem(?:\[[^\]]*\])?\{([^}]+)\}", bib_inner))
            for idx, bm in enumerate(bib_matches):
                b_start = env_body_start + bm.start()
                b_end = (
                    env_body_start + bib_matches[idx + 1].start()
                    if idx + 1 < len(bib_matches)
                    else env_end_inner
                )
                key = bm.group(1).strip()
                entry_txt = main_text[b_start:b_end].strip()
                add_draft_node(
                    "CITATION",
                    bib_parent.node_id,
                    2,
                    0,
                    main_c2b[b_start],
                    main_c2b[b_end],
                    entry_txt,
                    label=f"cite:{key}",
                    title=key,
                )
            pos = env_end_outer
            continue

        # Optional title `[...]` after \begin{env}
        opt_title, after_opt = _extract_opt_arg(main_text, env_body_start)
        inner_body = main_text[after_opt:env_end_inner]
        all_labels = re.findall(r"\\label\{([^}]+)\}", inner_body)
        # Do not let inner equation/figure labels inside a proof alias the PROOF node's primary label
        if env == "proof":
            primary_label = next((lb for lb in all_labels if lb.startswith(("prf:", "proof:"))), None)
            remaining_labels = [lb for lb in all_labels if lb != primary_label]
        else:
            primary_label = all_labels[0] if all_labels else None
            remaining_labels = all_labels[1:] if len(all_labels) > 1 else []

        kind_name = _ENV_KIND_MAP[env]
        pid, dep = current_parent()
        is_disp_math = env in ("equation", "equation*", "align", "align*")
        is_tikz = env == "figure" and r"\begin{tikzpicture}" in inner_body
        m_mode = 2 if env.startswith("equation") else (3 if env.startswith("align") else (4 if is_tikz else 0))

        # For figure, use \caption{...} as title if present
        title_str = opt_title.strip() if opt_title else None
        if env == "figure" and not title_str:
            cm = re.search(r"\\caption\{", inner_body)
            if cm:
                cap, _ = _extract_brace_arg(inner_body, cm.end() - 1)
                title_str = " ".join(cap.split())[:160]

        nd = add_draft_node(
            kind_name,
            pid,
            dep,
            0,
            main_c2b[m.start()],
            main_c2b[env_end_outer],
            raw_env_full,
            label=primary_label,
            title=title_str,
            is_display_math_env=is_disp_math,
            math_mode=m_mode,
            is_tikz=is_tikz,
        )
        if remaining_labels:
            nd.extra_labels.extend(remaining_labels)

        if nd.kind in _CLAIM_KINDS:
            last_claim_node_id = nd.node_id
        elif kind_name == "PROOF":
            # Check if optional title explicitly references a theorem/lemma/prop/cor
            opt_ref_m = re.search(r"\\ref\{([^}]+)\}", opt_title or "")
            explicit_ref = opt_ref_m.group(1) if opt_ref_m else None
            proves_links.append((nd.node_id, last_claim_node_id if last_claim_node_id is not None else -1, explicit_ref))

        pos = env_end_outer

    # Cover \end{document} tail if any
    if doc_end < len(main_text):
        add_draft_node(
            "PREAMBLE_MACRO",
            root.node_id,
            1,
            0,
            main_c2b[doc_end],
            len(main_bytes),
            main_text[doc_end:],
            label="postamble:main",
            title="LaTeX document closing marker",
        )

    # Companion artifacts encoded as ARTIFACT_DOC nodes
    companion_node_ids: Set[int] = set()
    readme_node = add_draft_node(
        "ARTIFACT_DOC",
        root.node_id,
        1,
        1,
        0,
        len(readme_bytes),
        readme_text,
        label=f"artifact:{readme_name}",
        title=readme_title,
    )
    companion_node_ids.add(readme_node.node_id)
    if lean_art_id is not None and lean_bytes is not None and lean_text is not None and lean_name is not None:
        lean_node = add_draft_node(
            "ARTIFACT_DOC",
            root.node_id,
            1,
            lean_art_id,
            0,
            len(lean_bytes),
            lean_text,
            label=f"artifact:{lean_name}",
            title="OpenAI Family 385 Lean 4 formalization scope notice",
        )
        companion_node_ids.add(lean_node.node_id)
    if pdf_art_id is not None and pdf_bytes is not None and pdf_name is not None:
        pdf_node = add_draft_node(
            "ARTIFACT_DOC",
            root.node_id,
            1,
            pdf_art_id,
            0,
            len(pdf_bytes),
            f"PDF_PROVENANCE bytes={len(pdf_bytes)} sha256={hashlib.sha256(pdf_bytes).hexdigest()}",
            label=f"artifact:{pdf_name}",
            title="Compiled PDF artifact cryptographic provenance",
        )
        companion_node_ids.add(pdf_node.node_id)
    for module in lean_modules:
        file_node = add_draft_node(
            "ARTIFACT_DOC", root.node_id, 1, module.art_id, 0, len(module.raw), "",
            label=module.file_label, title=f"Lean source {module.name}",
        )
        file_node.exact_tokens = []
        file_node.refs = [m.file_label for m in lean_modules if m.name in module.source.imports and m is not module]
        companion_node_ids.add(file_node.node_id)
        for part in module.parts:
            part_node = add_draft_node(
                part.kind, file_node.node_id, 2, module.art_id, part.byte_start, part.byte_end, "",
                label=part.label, title=part.title,
            )
            part_node.exact_tokens = part.tokens
            part_node.refs = part.refs

    # ---- Pass 2: Compile Tokens + Math-ASTs + Collect References/Citations/Symbols ----
    draft_tokens: List[Tuple[bool, str | int]] = []  # (is_math, sym_str_or_expr_id)
    draft_math: List[Tuple[int, int, int, int, int, int, Optional[str], int]] = []
    draft_mast: List[_DraftMast] = []
    node_math_sym_counts: List[collections.Counter] = [collections.Counter() for _ in draft_nodes]

    def register_math_expr(owner_nid: int, expr_src: str, mode: int, is_tikz: bool = False) -> int:
        eid = len(draft_math)
        ast_off = len(draft_mast)
        ast_nodes, max_d, complexity, msyms = compile_math_ast_iterative(expr_src, is_tikz=is_tikz)
        for an in ast_nodes:
            if an.sym is not None:
                interner.add(an.sym)
        draft_mast.extend(ast_nodes)
        for s in msyms:
            interner.add(s)
            node_math_sym_counts[owner_nid][s] += 1
        lbl_m = re.search(r"\\label\{([^}]+)\}", expr_src)
        elbl = lbl_m.group(1) if lbl_m else None
        if elbl:
            interner.add(elbl)
        draft_math.append((eid, owner_nid, mode, 0, max_d, ast_off, len(ast_nodes), elbl, complexity))
        return eid

    for nd in draft_nodes:
        if nd.exact_tokens is not None:
            nd.tok_offset, nd.math_offset = len(draft_tokens), len(draft_math)
            for symbol in nd.exact_tokens:
                interner.add(symbol)
                draft_tokens.append((False, symbol))
            nd.tok_len = len(nd.exact_tokens)
            continue
        body = nd.raw_body
        if nd.kind != tc.NODE_KIND_BY_NAME["PREAMBLE_MACRO"]:
            raw_refs = re.findall(r"\\(?:eq|page|auto|c|C)?ref\{([^}]+)\}", body)
            # Exclude LaTeX macro formal parameter placeholders (#1..#9) inside local \newcommand definitions
            nd.refs = [r for r in raw_refs if not re.fullmatch(r"#[1-9]", r.strip())]
            # Also capture \entry{...}{...}{label} summary-table hyperlinks if present
            for em in re.findall(r"\\entry\{[^}]*\}\{[^}]*\}\{([^}]+)\}", body):
                em = em.strip()
                if em and not re.fullmatch(r"#[1-9]", em):
                    nd.refs.append(em)
            for cm in re.findall(r"\\cite(?:\[[^\]]*\])?\{([^}]+)\}", body):
                for ck in cm.split(","):
                    ck = ck.strip()
                    if ck:
                        nd.cites.append(ck)

        nd.tok_offset = len(draft_tokens)
        nd.math_offset = len(draft_math)

        if nd.is_display_math_env:
            eid = register_math_expr(nd.node_id, body, nd.math_mode, is_tikz=False)
            draft_tokens.append((True, eid))
        else:
            for part, is_verbatim in _split_verbatim(body):
                last = 0
                for s0, s1, expr_s, mode, is_tz in () if is_verbatim else iter_math_spans_linear(part):
                    if s0 > last:
                        for wt in _WORD_TOK_RE.findall(part[last:s0]):
                            interner.add(wt)
                            draft_tokens.append((False, wt))
                    eid = register_math_expr(nd.node_id, expr_s, mode, is_tikz=is_tz)
                    draft_tokens.append((True, eid))
                    last = s1
                for wt in _exact_tokens(part) if is_verbatim else _WORD_TOK_RE.findall(part[last:]):
                    interner.add(wt)
                    draft_tokens.append((False, wt))

        nd.tok_len = len(draft_tokens) - nd.tok_offset
        nd.math_len = len(draft_math) - nd.math_offset
        if nd.math_len > 0:
            nd.flags |= 2  # has_math_ast

    # ---- Pass 3: Build Label & Citation Lookup Tables and Directed Edges (ECSR) ----
    label_to_node: Dict[str, int] = {}
    cite_to_node: Dict[str, int] = {}
    for nd in draft_nodes:
        if nd.label:
            if nd.kind == tc.NODE_KIND_BY_NAME["CITATION"] and nd.label.startswith("cite:"):
                cite_to_node[nd.label[5:]] = nd.node_id
            else:
                label_to_node[nd.label] = nd.node_id
        for ex in nd.extra_labels:
            label_to_node[ex] = nd.node_id

    # Accumulate edges: (src, dst, etype) -> weight
    edge_weights: Dict[Tuple[int, int, int], int] = collections.Counter()

    # CONTAINS edges + SEQ_NEXT edges
    children_by_parent: Dict[int, List[int]] = collections.defaultdict(list)
    for nd in draft_nodes:
        if nd.parent_id != tc.NONE_U32:
            et = tc.EDGE_TYPE_BY_NAME["COMPANION_DOC"] if nd.node_id in companion_node_ids else tc.EDGE_TYPE_BY_NAME["CONTAINS"]
            edge_weights[(nd.parent_id, nd.node_id, et)] += 1
            children_by_parent[nd.parent_id].append(nd.node_id)

    for pid, chs in children_by_parent.items():
        for a, b in zip(chs, chs[1:]):
            edge_weights[(a, b, tc.EDGE_TYPE_BY_NAME["SEQ_NEXT"])] += 1

    # PROVES edges
    proved_claim_to_proof: Dict[int, int] = {}
    for proof_nid, fallback_claim_nid, explicit_ref in proves_links:
        target_nid = label_to_node.get(explicit_ref, -1) if explicit_ref else fallback_claim_nid
        if 0 <= target_nid < len(draft_nodes) and art_specs[draft_nodes[target_nid].art_id][1] == tc.ART_ROLE_LEAN:
            draft_nodes[proof_nid].refs.append(explicit_ref)  # SPEC 4.5: no proof claim on a Lean node
        elif 0 <= target_nid < len(draft_nodes):
            edge_weights[(proof_nid, target_nid, tc.EDGE_TYPE_BY_NAME["PROVES"])] += 1
            draft_nodes[target_nid].flags |= 8  # proved
            proved_claim_to_proof[target_nid] = proof_nid

    # REF_DEP & CITES edges
    unresolved_refs = 0
    in_deg_ref = [0] * len(draft_nodes)
    out_deg_ref = [0] * len(draft_nodes)
    ref_adj_out: List[Set[int]] = [set() for _ in draft_nodes]
    cite_adj_out: List[Set[int]] = [set() for _ in draft_nodes]

    for nd in draft_nodes:
        for rlbl in nd.refs:
            dst = label_to_node.get(rlbl)
            if dst is None:
                unresolved_refs += 1
            else:
                if dst != nd.node_id:
                    edge_weights[(nd.node_id, dst, tc.EDGE_TYPE_BY_NAME["REF_DEP"])] += 1
                    ref_adj_out[nd.node_id].add(dst)
        for ckey in nd.cites:
            dst = cite_to_node.get(ckey)
            if dst is None:
                unresolved_refs += 1
            else:
                edge_weights[(nd.node_id, dst, tc.EDGE_TYPE_BY_NAME["CITES"])] += 1
                cite_adj_out[nd.node_id].add(dst)

    for (src, dst, et), _ in edge_weights.items():
        if et == tc.EDGE_TYPE_BY_NAME["REF_DEP"]:
            out_deg_ref[src] += 1
            in_deg_ref[dst] += 1

    # Build canonical sorted ECSR
    n_nodes = len(draft_nodes)
    rows: List[List[Tuple[int, int, int]]] = [[] for _ in range(n_nodes)]
    for (src, dst, et), w in edge_weights.items():
        rows[src].append((dst, et, min(w, 0xFFFF)))
    e_indptr = [0]
    e_dst: List[int] = []
    e_etype: List[int] = []
    e_weight: List[int] = []
    for r in range(n_nodes):
        rows[r].sort(key=lambda t: (t[0], t[1]))
        for d, et, w in rows[r]:
            e_dst.append(d)
            e_etype.append(et)
            e_weight.append(w)
        e_indptr.append(len(e_dst))
    edges = tc.EdgeCSR(n_nodes, tuple(e_indptr), tuple(e_dst), tuple(e_etype), tuple(e_weight))

    # ---- Pass 4: Build N-ary Hyperedges (HYPE) ----
    he_kind: List[int] = []
    he_head: List[int] = []
    he_indptr = [0]
    he_members: List[int] = []
    he_roles: List[int] = []

    # 4a. PROOF_BUNDLE hyperedges: {claim, proof, all REF_DEP targets of claim+proof, all CITES}
    for claim_nid, proof_nid in sorted(proved_claim_to_proof.items()):
        he_kind.append(0)  # PROOF_BUNDLE
        he_head.append(claim_nid)
        he_members.append(claim_nid)
        he_roles.append(0)  # CLAIM
        he_members.append(proof_nid)
        he_roles.append(1)  # PROOF
        deps = sorted((ref_adj_out[claim_nid] | ref_adj_out[proof_nid]) - {claim_nid, proof_nid})
        for d in deps:
            he_members.append(d)
            he_roles.append(2)  # DEPENDS_ON
        cits = sorted(cite_adj_out[claim_nid] | cite_adj_out[proof_nid])
        for c in cits:
            he_members.append(c)
            he_roles.append(3)  # CITES
        he_indptr.append(len(he_members))

    # 4b. SECTION_CLUSTER hyperedges: each SECTION + all direct/descendant claims & defs
    for nd in draft_nodes:
        if nd.kind == tc.NODE_KIND_BY_NAME["SECTION"]:
            # Iterative BFS over CONTAINS descendants
            q = collections.deque([nd.node_id])
            members: List[int] = []
            while q:
                cur = q.popleft()
                for ch in children_by_parent.get(cur, ()):
                    q.append(ch)
                    if draft_nodes[ch].kind in (
                        tc.NODE_KIND_BY_NAME["DEFINITION"],
                        tc.NODE_KIND_BY_NAME["LEMMA"],
                        tc.NODE_KIND_BY_NAME["PROPOSITION"],
                        tc.NODE_KIND_BY_NAME["THEOREM"],
                        tc.NODE_KIND_BY_NAME["COROLLARY"],
                    ):
                        members.append(ch)
            if members:
                he_kind.append(1)  # SECTION_CLUSTER
                he_head.append(nd.node_id)
                for m_id in sorted(set(members)):
                    he_members.append(m_id)
                    he_roles.append(4)  # MEMBER
                he_indptr.append(len(he_members))

    hyperedges = tc.HypergraphRec(
        tuple(he_kind), tuple(he_head), tuple(he_indptr), tuple(he_members), tuple(he_roles)
    )

    # ---- Pass 4.5: Extract Semantic Concepts & Typed Propositions (RELT) ----
    # Enclosing section scope per node (iterative parent walk)
    node_scope_sec: List[int] = [tc.NONE_U32] * n_nodes
    for nid in range(n_nodes):
        cur = draft_nodes[nid].parent_id
        while cur != tc.NONE_U32:
            if draft_nodes[cur].kind in (
                tc.NODE_KIND_BY_NAME["SECTION"],
                tc.NODE_KIND_BY_NAME["PART"],
            ):
                node_scope_sec[nid] = cur
                break
            cur = draft_nodes[cur].parent_id

    # Collect per-node domain term counts (math symbols + meaningful alphanumeric concepts)
    node_concept_counts: List[Dict[str, float]] = [collections.defaultdict(float) for _ in range(n_nodes)]
    global_concept_df: Dict[str, int] = collections.Counter()
    for nid, nd in enumerate(draft_nodes):
        seen_in_node: Set[str] = set()
        # 1) Math symbols (boost weight 2.0)
        for msym, cnt in node_math_sym_counts[nid].items():
            if len(msym) >= 1 and msym not in ("{", "}", "(", ")", "[", "]", ",", ".", ";", ":"):
                node_concept_counts[nid][msym] += 2.0 * cnt
                seen_in_node.add(msym)
        # 2) Domain words from prose tokens & titles (normalized lowercase for clean concept merging)
        if nd.title:
            for w in re.findall(r"[A-Za-z][A-Za-z0-9_-]{2,48}", nd.title):
                wl = w.lower()
                if wl not in _PROSE_STOPWORDS and _DOMAIN_WORD_RE.match(wl):
                    node_concept_counts[nid][wl] += 2.5
                    seen_in_node.add(wl)
        for t_idx in range(nd.tok_offset, nd.tok_offset + nd.tok_len):
            is_m, val = draft_tokens[t_idx]
            if not is_m:
                tok_s = str(val)
                if tok_s.startswith("\\"):
                    continue
                wl = tok_s.lower()
                if wl not in _PROSE_STOPWORDS and _DOMAIN_WORD_RE.match(wl):
                    node_concept_counts[nid][wl] += 1.0
                    seen_in_node.add(wl)
        for c in seen_in_node:
            global_concept_df[c] += 1

    # Select top semantic concepts C <= min(2048, MAX_FACT_CONCEPTS) by TF-IDF signal
    cand_concepts: List[Tuple[float, str]] = []
    for cname, df_c in global_concept_df.items():
        if df_c < 2 and not cname.startswith("\\") and len(cname) < 4:
            continue
        idf_c = math.log((n_nodes + 1.0) / (df_c + 1.0)) + 1.0
        # Prefer medium-df domain terms and math symbols over ultra-generic tokens
        if df_c > max(5, int(n_nodes * 0.65)):
            continue
        score = idf_c * math.log(df_c + 1.5)
        cand_concepts.append((score, cname))
    cand_concepts.sort(key=lambda x: (-x[0], x[1]))
    selected_concepts_set: Set[str] = {c for _, c in cand_concepts[: min(2048, tc.MAX_FACT_CONCEPTS)]}

    # Build raw RELT propositions: (head_node, rel_type, tail_is_node, tail_obj, scope_node, weight)
    raw_rels: Dict[Tuple[int, int, bool, int | str, int], int] = {}

    def add_rel(head: int, rtype_name: str, tail_is_node: bool, tail_obj: int | str, w: int = 1) -> None:
        if len(raw_rels) >= tc.MAX_RELATIONS:
            return
        rt = tc.REL_TYPE_BY_NAME[rtype_name]
        sc = node_scope_sec[head]
        key = (head, rt, tail_is_node, tail_obj, sc)
        raw_rels[key] = min(0xFFFF, raw_rels.get(key, 0) + max(1, w))

    # From ECSR edges -> PROVES, USES, CITES
    for src in range(n_nodes):
        for k in range(e_indptr[src], e_indptr[src + 1]):
            et = e_etype[k]
            dst = e_dst[k]
            wt = e_weight[k]
            if et == tc.EDGE_TYPE_BY_NAME["PROVES"]:
                add_rel(src, "PROVES", True, dst, wt)
            elif et == tc.EDGE_TYPE_BY_NAME["REF_DEP"]:
                add_rel(src, "USES", True, dst, wt)
            elif et == tc.EDGE_TYPE_BY_NAME["CITES"]:
                add_rel(src, "CITES", True, dst, wt)

    # From node kinds, math relations, and top selected concepts -> DEFINES, BOUNDS, EQUALS_EXPR, CONTAINS_TERM
    ineq_syms = {"<", ">", r"\le", r"\leq", r"\ge", r"\geq"}
    eq_syms = {"=", r"\equiv", r"\coloneqq", ":="}
    for nid, nd in enumerate(draft_nodes):
        mcounts = node_math_sym_counts[nid]
        has_ineq = any(s in mcounts for s in ineq_syms)
        has_eq = any(s in mcounts for s in eq_syms)
        # Top semantic concepts in this node
        top_terms = sorted(
            ((wt, cname) for cname, wt in node_concept_counts[nid].items() if cname in selected_concepts_set),
            key=lambda x: (-x[0], x[1]),
        )
        if nd.kind == tc.NODE_KIND_BY_NAME["DEFINITION"]:
            for wt, cname in top_terms[:5]:
                add_rel(nid, "DEFINES", False, cname, min(255, max(1, int(round(wt)))))
        if nd.kind in (
            tc.NODE_KIND_BY_NAME["THEOREM"],
            tc.NODE_KIND_BY_NAME["LEMMA"],
            tc.NODE_KIND_BY_NAME["PROPOSITION"],
            tc.NODE_KIND_BY_NAME["COROLLARY"],
        ):
            if has_ineq:
                for wt, cname in top_terms[:4]:
                    add_rel(nid, "BOUNDS", False, cname, min(255, max(1, int(round(wt)))))
            if has_eq:
                for wt, cname in top_terms[:4]:
                    add_rel(nid, "EQUALS_EXPR", False, cname, min(255, max(1, int(round(wt)))))
        # Record top-6 CONTAINS_TERM per substantive node so RELT captures core semantic bindings
        if nd.kind not in (tc.NODE_KIND_BY_NAME["ROOT"], tc.NODE_KIND_BY_NAME["PREAMBLE_MACRO"]):
            for wt, cname in top_terms[:6]:
                add_rel(nid, "CONTAINS_TERM", False, cname, min(255, max(1, int(round(wt)))))

    # ---- Pass 5: Finalize Canonical SYMT (Profile-Aware Pruning!) + Remap All IDs ----
    if profile == tc.PROFILE_SEMANTIC_TENSOR:
        # Keep ONLY structural, math, SMTX, RELT, and FACT concept symbols (drop raw prose filler!)
        sem_interner = _SymInterner()
        for _, _, aname, _ in art_specs:
            sem_interner.add(aname)
        for nd in draft_nodes:
            if nd.label is not None:
                sem_interner.add(nd.label)
            if nd.title is not None:
                sem_interner.add(nd.title)
        for _, _, _, _, _, _, _, elbl, _ in draft_math:
            if elbl is not None:
                sem_interner.add(elbl)
        for an in draft_mast:
            if an.sym is not None:
                sem_interner.add(an.sym)
        for nid in range(n_nodes):
            for s in node_math_sym_counts[nid]:
                sem_interner.add(s)
        for cname in selected_concepts_set:
            sem_interner.add(cname)
        for (_, _, tin, tobj, _) in raw_rels:
            if not tin:
                sem_interner.add(str(tobj))
        symbols, sym_map = sem_interner.finalize()
    else:
        for cname in selected_concepts_set:
            interner.add(cname)
        for (_, _, tin, tobj, _) in raw_rels:
            if not tin:
                interner.add(str(tobj))
        symbols, sym_map = interner.finalize()
    n_syms = len(symbols)

    exact_ids = {m.art_id for m in lean_modules} if profile == tc.PROFILE_VERBATIM else set()
    artifacts = [
        tc.ArtifactRec(
            art_id=aid,
            role=role,
            flags=tc.ART_FLAG_EXACT_TEXT if aid in exact_ids else 0,
            byte_len=len(ab),
            sha256=hashlib.sha256(ab).digest(),
            name_sym_id=sym_map[aname],
        )
        for aid, role, aname, ab in art_specs
    ]

    if profile == tc.PROFILE_SEMANTIC_TENSOR:
        final_nodes = [
            tc.NodeRec(
                node_id=nd.node_id,
                kind=nd.kind,
                flags=nd.flags,
                depth=nd.depth,
                parent_id=nd.parent_id,
                label_sym_id=sym_map[nd.label] if nd.label is not None else tc.NONE_U32,
                title_sym_id=sym_map[nd.title] if nd.title is not None else tc.NONE_U32,
                art_id=nd.art_id,
                src_byte_start=nd.src_start,
                src_byte_end=nd.src_end,
                tok_offset=0,
                tok_len=0,
                math_offset=nd.math_offset,
                math_len=nd.math_len,
            )
            for nd in draft_nodes
        ]
        final_tokens: List[int] = []
    else:
        final_nodes = [
            tc.NodeRec(
                node_id=nd.node_id,
                kind=nd.kind,
                flags=nd.flags,
                depth=nd.depth,
                parent_id=nd.parent_id,
                label_sym_id=sym_map[nd.label] if nd.label is not None else tc.NONE_U32,
                title_sym_id=sym_map[nd.title] if nd.title is not None else tc.NONE_U32,
                art_id=nd.art_id,
                src_byte_start=nd.src_start,
                src_byte_end=nd.src_end,
                tok_offset=nd.tok_offset,
                tok_len=nd.tok_len,
                math_offset=nd.math_offset,
                math_len=nd.math_len,
            )
            for nd in draft_nodes
        ]
        final_tokens = [
            (tc.TOKEN_MATH_BIT | int(val)) if is_m else sym_map[str(val)]
            for is_m, val in draft_tokens
        ]

    final_math = [
        tc.MathExprRec(
            expr_id=eid,
            owner_node_id=own,
            mode=mode,
            flags=fl,
            max_depth=md,
            ast_offset=aoff,
            ast_len=alen,
            label_sym_id=sym_map[elbl] if elbl is not None else tc.NONE_U32,
            complexity=comp,
        )
        for (eid, own, mode, fl, md, aoff, alen, elbl, comp) in draft_math
    ]

    final_mast = [
        tc.MastNodeRec(
            opcode=an.opcode,
            arity=an.arity,
            depth=an.depth,
            parent_rel=an.parent_rel,
            sym_id=sym_map[an.sym] if an.sym is not None else tc.NONE_U32,
        )
        for an in draft_mast
    ]

    # ---- Pass 6: Build Sparse Node x Math-Symbol Matrix (SMTX) ----
    sm_indptr = [0]
    sm_sym_id: List[int] = []
    sm_freq: List[int] = []
    for nid in range(n_nodes):
        items = sorted((sym_map[s], cnt) for s, cnt in node_math_sym_counts[nid].items())
        for sid, cnt in items:
            sm_sym_id.append(sid)
            sm_freq.append(cnt)
        sm_indptr.append(len(sm_sym_id))
    sym_matrix = tc.SymMatrixCSR(n_nodes, n_syms, tuple(sm_indptr), tuple(sm_sym_id), tuple(sm_freq))

    # ---- Pass 6.5: Finalize Canonical RELT & Build NPT-CQA Factor Tensor (FACT) ----
    resolved_rels: List[Tuple[int, int, int, int, int, int]] = []
    for (hn, rt, tin, tobj, sc), wt in raw_rels.items():
        tid = int(tobj) if tin else sym_map[str(tobj)]
        sc_sort = 0 if sc == tc.NONE_U32 else sc + 1
        resolved_rels.append((hn, rt, int(tin), tid, sc_sort, wt))
    resolved_rels.sort()
    relations = tc.RelationTensor(
        head_node=tuple(r[0] for r in resolved_rels),
        rel_type=tuple(r[1] for r in resolved_rels),
        tail_is_node=tuple(bool(r[2]) for r in resolved_rels),
        tail_id=tuple(r[3] for r in resolved_rels),
        scope_node=tuple(tc.NONE_U32 if r[4] == 0 else (r[4] - 1) for r in resolved_rels),
        weight=tuple(r[5] for r in resolved_rels),
    )

    concept_sym_ids = sorted(sym_map[c] for c in selected_concepts_set)
    node_term_weights_ids: List[Dict[int, float]] = [
        {sym_map[c]: w for c, w in node_concept_counts[nid].items() if c in selected_concepts_set}
        for nid in range(n_nodes)
    ]
    factor = tf.build_factor_tensor(
        num_nodes=n_nodes,
        node_term_weights=node_term_weights_ids,
        concept_sym_ids=concept_sym_ids,
        rank=rank,
        max_residuals=min(32768, tc.MAX_FACT_RESIDUAL),
        residual_threshold=0.14,
    )

    # ---- Pass 7: Compute PageRank & Proof-Cone Features (FEAT: float32[N x 12]) ----
    # Power-iteration PageRank on REF_DEP + PROVES directed graph (25 iterations, deterministic)
    ref_in_list: List[List[int]] = [[] for _ in range(n_nodes)]
    ref_out_cnt = [0] * n_nodes
    for src in range(n_nodes):
        for k in range(e_indptr[src], e_indptr[src + 1]):
            if e_etype[k] in (tc.EDGE_TYPE_BY_NAME["REF_DEP"], tc.EDGE_TYPE_BY_NAME["PROVES"]):
                dst = e_dst[k]
                ref_in_list[dst].append(src)
                ref_out_cnt[src] += 1

    pr = [1.0 / max(n_nodes, 1)] * n_nodes
    damping = 0.85
    base_pr = (1.0 - damping) / max(n_nodes, 1)
    for _ in range(25):
        nxt = [base_pr] * n_nodes
        for dst in range(n_nodes):
            s = 0.0
            for src in ref_in_list[dst]:
                if ref_out_cnt[src] > 0:
                    s += pr[src] / ref_out_cnt[src]
            nxt[dst] += damping * s
        pr = nxt

    # Iterative dependency cone size per node (BFS along REF_DEP + PROVES reverse-linked proof)
    cone_sizes = [0] * n_nodes
    for nid in range(n_nodes):
        seen: Set[int] = {nid}
        q = collections.deque([nid])
        if nid in proved_claim_to_proof:
            pn = proved_claim_to_proof[nid]
            seen.add(pn)
            q.append(pn)
        while q:
            cur = q.popleft()
            for dst in ref_adj_out[cur]:
                if dst not in seen:
                    seen.add(dst)
                    q.append(dst)
                    if dst in proved_claim_to_proof:
                        pn = proved_claim_to_proof[dst]
                        if pn not in seen:
                            seen.add(pn)
                            q.append(pn)
        cone_sizes[nid] = len(seen) - 1

    features: List[float] = []
    for nid, nd in enumerate(draft_nodes):
        ast_cnt = sum(final_math[m].ast_len for m in range(nd.math_offset, nd.math_offset + nd.math_len))
        max_ad = max((final_math[m].max_depth for m in range(nd.math_offset, nd.math_offset + nd.math_len)), default=0)
        dist_syms = sm_indptr[nid + 1] - sm_indptr[nid]
        span = max(0, nd.src_end - nd.src_start)
        row_feat = [
            float(nd.kind),
            float(nd.depth),
            float(in_deg_ref[nid]),
            float(out_deg_ref[nid]),
            float(cone_sizes[nid]),
            float(nd.math_len),
            float(ast_cnt),
            float(max_ad),
            float(dist_syms),
            float(nd.tok_len),
            float(pr[nid] * 1000.0),
            float(math.log2(span + 1.0)),
        ]
        features.extend(row_feat)

    # ---- Pass 8: Compute Exact Source Byte Coverage (COVG) ----
    def calc_coverage(art_id: int, raw_b: bytes, unres: int) -> tc.CoverageRec:
        total = len(raw_b)
        covered_mask = bytearray(total)
        for nd in draft_nodes:
            if nd.art_id == art_id and nd.kind != tc.NODE_KIND_BY_NAME["ROOT"]:
                s0 = max(0, min(nd.src_start, total))
                s1 = max(s0, min(nd.src_end, total))
                covered_mask[s0:s1] = b"\x01" * (s1 - s0)
        cov_bytes = sum(covered_mask)
        ws = {9, 10, 13, 32}
        nonws = 0
        cov_nonws = 0
        for idx, bval in enumerate(raw_b):
            if bval not in ws:
                nonws += 1
                if covered_mask[idx]:
                    cov_nonws += 1
        return tc.CoverageRec(art_id, total, cov_bytes, nonws, cov_nonws, unres)

    coverage = [
        calc_coverage(0, main_bytes, unresolved_refs),
        calc_coverage(1, readme_bytes, 0),
    ]
    if lean_art_id is not None and lean_bytes is not None:
        coverage.append(calc_coverage(lean_art_id, lean_bytes, 0))
    if pdf_art_id is not None and pdf_bytes is not None:
        coverage.append(tc.CoverageRec(pdf_art_id, len(pdf_bytes), len(pdf_bytes), len(pdf_bytes), len(pdf_bytes), 0))
    coverage += [calc_coverage(module.art_id, module.raw, 0) for module in lean_modules]

    from . import algebra_bridge as ab

    doc = tc.TKFDocument(
        artifacts=artifacts,
        symbols=symbols,
        nodes=final_nodes,
        tokens=final_tokens,
        math_exprs=final_math,
        mast_nodes=final_mast,
        edges=edges,
        hyperedges=hyperedges,
        sym_matrix=sym_matrix,
        features=features,
        coverage=coverage,
        profile=profile,
        relations=relations,
        factor=factor,
        edge_roles=(),
        knowledge_records=tuple(knowledge_records),
        embed_boot=embed_boot,
    )
    doc.edge_roles = ab.compute_canonical_l2_edge_roles(doc)
    raw = tc.encode_tkf(doc)
    # Round-trip decode to guarantee 100% fail-closed compliance and populate digests
    verified = tc.decode_tkf(raw)
    return verified, raw
