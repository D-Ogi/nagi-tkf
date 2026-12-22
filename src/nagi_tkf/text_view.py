"""Text of a node for a reader.

A node of an exact artifact gives its exact text. Other nodes hold words and formula trees without the spaces of the
source: here they get normal spaces, and each formula is written as LaTeX again.
"""

from __future__ import annotations

import re
from typing import List, Tuple

from . import core as tc

_OP = tc.MAST_OP_BY_NAME
_CLOSER = {"{}": "}", "(": ")", "[": "]", "[)": ")", "(]": "]"}
_WORD_COMMAND = re.compile(r"\\[A-Za-z@]+\*?")
_KEY_COMMANDS = frozenset({r"\begin", r"\end", r"\label", r"\ref", r"\eqref", r"\pageref", r"\autoref", r"\cref", r"\Cref",
                           r"\cite", r"\bibitem"})  # the argument is a name, not prose
_NO_SPACE_BEFORE = frozenset(",.;:!?)]}/'")
_NO_SPACE_AFTER = frozenset("([{/")
_ABBREVIATIONS = frozenset({"e", "g", "i", "etc", "resp", "cf", "al", "vs"})


def _formula_tokens(doc: tc.TKFDocument, expr_id: int) -> List[Tuple[str, int]]:
    """The LaTeX tokens of a formula, each with the opcode of its tree node."""
    expr = doc.math_exprs[expr_id]
    nodes = doc.mast_nodes[expr.ast_offset : expr.ast_offset + expr.ast_len]
    children: List[List[int]] = [[] for _ in nodes]
    for i, node in enumerate(nodes):
        if node.parent_rel != tc.NONE_U32:
            children[node.parent_rel].append(i)
    out: List[Tuple[str, int]] = []
    todo: List[Tuple[str, int, int]] = [("", 0, 0)] if nodes else []
    while todo:
        text, op, index = todo.pop()
        if index < 0:
            out.append((text, op))
            continue
        node = nodes[index]
        symbol = doc.symbols[node.sym_id] if node.sym_id != tc.NONE_U32 else ""
        if node.opcode == _OP["DELIM_GROUP"]:
            out.append((symbol[0], node.opcode))
            todo.append((_CLOSER[symbol], node.opcode, -1))
        elif node.opcode == _OP["MATRIX_CASES"]:
            out.append((f"\\begin{{{symbol}}}", node.opcode))
            todo.append((f"\\end{{{symbol}}}", node.opcode, -1))
        elif symbol:
            out.append((symbol, node.opcode))
        todo.extend(("", 0, child) for child in reversed(children[index]))
    return out


def formula(doc: tc.TKFDocument, expr_id: int) -> str:
    """A formula as LaTeX. The tree does not hold spaces, sizes such as \\left, and labels."""
    out: List[str] = []
    before, before_op, sign = "", _OP["SEQ"], False  # sign: `before` is a sign, not a binary operator
    for text, op in _formula_tokens(doc, expr_id):
        opens = before in ("", "(", "[", "{", "^", "_", r"\{")
        if opens or text in (")", "]", "}", ",", ";", ":", ".", "!", "^", "_", "'"):
            space = False
        elif _OP["REL"] in (op, before_op) or op == _OP["OP_BIN"] or before in (",", ";", ":", "&", r"\\") or text in ("&", r"\\"):
            space = True
        elif before_op == _OP["OP_BIN"]:
            space = not sign or (_WORD_COMMAND.fullmatch(before) is not None and text[0].isalnum())
        elif _WORD_COMMAND.fullmatch(before):
            space = text[0].isalnum() or op == _OP["MATRIX_CASES"]
        else:  # keep two words or two numbers apart; the rest is for the eye
            alike = (before[-1].isalpha() and text[0].isalpha()) or (before[-1].isdigit() and text[0].isdigit())
            space = alike or (before == "}" and text[0].isalnum()) or (before[-1].isalnum() and _WORD_COMMAND.match(text) is not None)
        out.append((" " if space else "") + text)
        sign = op == _OP["OP_BIN"] and (opens or before_op in (_OP["REL"], _OP["OP_BIN"]) or before in (",", ";", ":", "&", r"\\"))
        before, before_op = text, op
    return "".join(out)


def _join_names(words: List[Tuple[str, bool]]) -> List[Tuple[str, bool]]:
    """Make one word of a key command with its argument, and of a verbatim block with its exact text."""
    out: List[Tuple[str, bool]] = []
    i = 0
    while i < len(words):
        word, is_formula = words[i]
        i += 1
        if not is_formula and word in _KEY_COMMANDS and i < len(words) and words[i][0] == "{":
            while i < len(words) and not word.endswith("}"):
                word += words[i][0]
                i += 1
        out.append((word, is_formula))
        if word == r"\begin{verbatim}":
            end = next((j for j in range(i, len(words)) if words[j][0] == r"\end"), len(words))
            block = "".join(tc.unescape_exact_text(w) for w, _ in words[i:end])
            if "\n" in block:  # older containers hold only the words of a block
                out.append((block, True))
                i = end
    return out


def _prose(words: List[Tuple[str, bool]]) -> str:
    """Words, signs and finished pieces (second item true) with the spaces of normal prose."""
    out: List[str] = []
    glued, before, before_that = True, "", ""  # glued: no space before the next word
    for word, is_finished in _join_names(words):
        if word == "~" and not is_finished:
            continue
        if is_finished:
            glued = glued or word.startswith("\n")
        elif word in _NO_SPACE_BEFORE or (word in ("{", "[") and (before.startswith("\\") or before == "}")):
            glued = True
        elif word[0] == "-" and len(word) > 1 and out and out[-1].endswith("$"):  # $n$-th
            glued = True
        elif before == ".":  # a version number or a file name
            glued = (before_that[-1:].isdigit() and word[0].isdigit()) or (
                word[0].islower() and (before_that not in _ABBREVIATIONS or len(word) == 1))
        out.append(word if glued else " " + word)
        glued = not is_finished and word in _NO_SPACE_AFTER or is_finished and word.endswith("\n")
        before, before_that = ("" if is_finished else word), before
    return "".join(out).strip()


def node_text(doc: tc.TKFDocument, node_id: int, max_tokens: int = 0) -> Tuple[str, bool]:
    """The text of a node, and whether `max_tokens` (0 = no limit) cut it."""
    node = doc.nodes[node_id]
    shown = node.tok_len if max_tokens <= 0 else min(node.tok_len, max_tokens)
    tokens = doc.tokens[node.tok_offset : node.tok_offset + shown]
    if node.art_id in tc.exact_artifact_ids(doc):
        return "".join(tc.unescape_exact_text(doc.symbols[t]) for t in tokens), shown < node.tok_len
    words: List[Tuple[str, bool]] = []
    for token in tokens:
        if not token & tc.TOKEN_MATH_BIT:
            words.append((doc.symbols[token], False))
            continue
        expr = doc.math_exprs[token & ~tc.TOKEN_MATH_BIT]
        mode = tc.MATH_MODE_NAMES[expr.mode]
        if mode == "TIKZ_GEOM":
            words.append((f"<TIKZ#{expr.expr_id}>", True))
        elif mode == "INLINE":
            words.append((f"${formula(doc, expr.expr_id)}$", True))
        else:
            label = f"\\label{{{doc.symbols[expr.label_sym_id]}}}" if expr.label_sym_id != tc.NONE_U32 else ""
            words.append((f"\\[{formula(doc, expr.expr_id)}\\]{label}", True))
    return _prose(words), shown < node.tok_len
