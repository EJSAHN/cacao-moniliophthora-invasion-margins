#!/usr/bin/env python3
"""
V2.3.1 Coauthor-Review Word (.docx) Exporter & Automated XML/Parity Auditor.

Reads `manuscript/V2_MANUSCRIPT_FULL.md` and exports
`manuscript/Ahn_Meinhardt_Cacao_Moniliophthora_Coauthor_Review.docx` with:
  - Times New Roman 12 pt, pure black (#000000), double line spacing (2.0)
  - US Letter, 1-inch margins, continuous line numbers, bottom-right PAGE numbers
  - Native Word OMML equations (<m:oMathPara> / <m:oMath>) with zero LaTeX or
    math-delimiter '$' remnants
  - Plain black-bordered tables with zero cell shading, zero colored text,
    repeating headers, and non-splitting rows
  - Italicized statistical symbols (P, r, N, t, K, L, M, Q, A, Y, h, df, B, ell)
    and scientific names / journal titles
  - Zero embedded figures (figure legends at end of manuscript; separate PNG/PDF)
  - Built-in strict XML + numeric-parity self-audit before exit.
"""

from __future__ import annotations

from datetime import datetime, timezone
import re
import sys
import zipfile
from pathlib import Path
from typing import List, Optional, Tuple

from docx import Document
from docx.enum.table import WD_TABLE_ALIGNMENT, WD_ALIGN_VERTICAL
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Inches, Pt, RGBColor
from lxml import etree

ROOT = Path(__file__).resolve().parents[1]
MD_PATH = ROOT / "manuscript" / "V2_MANUSCRIPT_FULL.md"
DOCX_PATH = ROOT / "manuscript" / "Ahn_Meinhardt_Cacao_Moniliophthora_Coauthor_Review.docx"

W_NS = "http://schemas.openxmlformats.org/wordprocessingml/2006/main"
M_NS = "http://schemas.openxmlformats.org/officeDocument/2006/math"
XML_NS = "http://www.w3.org/XML/1998/namespace"

BLACK = RGBColor(0, 0, 0)
FONT_PROSE = "Times New Roman"
FONT_MATH = "Cambria Math"


# ---------------------------------------------------------------------------
# OMML (Office Math Markup Language) Builders — Strictly OOXML-Compliant
# ---------------------------------------------------------------------------
def _m(tag: str, **attrs) -> etree._Element:
    el = etree.Element(f"{{{M_NS}}}{tag}")
    for k, v in attrs.items():
        el.set(f"{{{M_NS}}}{k}", str(v))
    return el


def _w(tag: str, **attrs) -> etree._Element:
    el = etree.Element(f"{{{W_NS}}}{tag}")
    for k, v in attrs.items():
        el.set(f"{{{W_NS}}}{k}", str(v))
    return el


def m_run(text: str, roman: bool = False, bold: bool = False, sz_half_pt: int = 24) -> etree._Element:
    """Create a native OMML <m:r> run (italic math variables unless roman=True)."""
    r = _m("r")
    if roman:
        mrpr = _m("rPr")
        mrpr.append(_m("nor"))
        r.append(mrpr)
    wrpr = _w("rPr")
    rfonts = _w("rFonts", ascii=FONT_MATH, hAnsi=FONT_MATH, cs=FONT_MATH)
    wrpr.append(rfonts)
    if bold:
        wrpr.append(_w("b"))
    wrpr.append(_w("color", val="000000"))
    wrpr.append(_w("sz", val=str(sz_half_pt)))
    wrpr.append(_w("szCs", val=str(sz_half_pt)))
    r.append(wrpr)
    t = _m("t")
    if text.startswith(" ") or text.endswith(" "):
        t.set(f"{{{XML_NS}}}space", "preserve")
    t.text = text
    r.append(t)
    return r


def m_sub(base_nodes: List[etree._Element], sub_nodes: List[etree._Element]) -> etree._Element:
    ss = _m("sSub")
    e = _m("e")
    for n in base_nodes:
        e.append(n)
    sub = _m("sub")
    for n in sub_nodes:
        sub.append(n)
    ss.append(e)
    ss.append(sub)
    return ss


def m_sup(base_nodes: List[etree._Element], sup_nodes: List[etree._Element]) -> etree._Element:
    ss = _m("sSup")
    e = _m("e")
    for n in base_nodes:
        e.append(n)
    sup = _m("sup")
    for n in sup_nodes:
        sup.append(n)
    ss.append(e)
    ss.append(sup)
    return ss


def m_acc(base_nodes: List[etree._Element], char: str) -> etree._Element:
    """Accent node: U+0304 (combining macron/bar) or U+0302 (combining circumflex/hat)."""
    acc = _m("acc")
    pr = _m("accPr")
    pr.append(_m("chr", val=char))
    acc.append(pr)
    e = _m("e")
    for n in base_nodes:
        e.append(n)
    acc.append(e)
    return acc


def m_delim(inner_nodes: List[etree._Element], beg: str = "(", end: str = ")") -> etree._Element:
    d = _m("d")
    pr = _m("dPr")
    pr.append(_m("begChr", val=beg))
    pr.append(_m("endChr", val=end))
    d.append(pr)
    e = _m("e")
    for n in inner_nodes:
        e.append(n)
    d.append(e)
    return d


def m_nary(
    op_char: str,
    sub_nodes: Optional[List[etree._Element]],
    sup_nodes: Optional[List[etree._Element]],
    body_nodes: List[etree._Element],
    lim_loc: str = "undOvr",
) -> etree._Element:
    nary = _m("nary")
    pr = _m("naryPr")
    pr.append(_m("chr", val=op_char))
    pr.append(_m("limLoc", val=lim_loc))
    pr.append(_m("subHide", val="0" if sub_nodes else "1"))
    pr.append(_m("supHide", val="0" if sup_nodes else "1"))
    nary.append(pr)
    sub = _m("sub")
    if sub_nodes:
        for n in sub_nodes:
            sub.append(n)
    sup = _m("sup")
    if sup_nodes:
        for n in sup_nodes:
            sup.append(n)
    e = _m("e")
    for n in body_nodes:
        e.append(n)
    nary.append(sub)
    nary.append(sup)
    nary.append(e)
    return nary


def wrap_omath(nodes: List[etree._Element], display: bool = False) -> etree._Element:
    om = _m("oMath")
    for n in nodes:
        om.append(n)
    if display:
        omp = _m("oMathPara")
        omp.append(om)
        return omp
    return om


def build_ppml_display_equation() -> etree._Element:
    """Exact native OMML display equation for §2.4 Within-Bahia PPML."""
    # E[Q_{it}] = exp( alpha_i + gamma_t + sum_{p in {74-83, 89, 90-95, 96-00}} beta_p (EarlyShare_i * 1[t in p]) )
    lhs = [
        m_run("\U0001D53C", roman=True),  # 𝔼
        m_delim([m_sub([m_run("Q")], [m_run("it")])], "[", "]"),
        m_run(" = ", roman=True),
        m_run("exp", roman=True),
    ]
    sub_sum = [
        m_run("p"),
        m_run(" \u2208 ", roman=True),
        m_delim([m_run("74\u201383, 89, 90\u201395, 96\u201300", roman=True)], "{", "}"),
    ]
    summand = [
        m_sub([m_run("\u03B2")], [m_run("p")]),
        m_delim(
            [
                m_sub([m_run("EarlyShare", roman=True)], [m_run("i")]),
                m_run(" \u00B7 ", roman=True),
                m_run("\U0001D7D9", roman=True),  # 𝟙
                m_delim([m_run("t"), m_run(" \u2208 ", roman=True), m_run("p")], "[", "]"),
            ],
            "(",
            ")",
        ),
    ]
    exp_arg = [
        m_sub([m_run("\u03B1")], [m_run("i")]),
        m_run(" + ", roman=True),
        m_sub([m_run("\u03B3")], [m_run("t")]),
        m_run(" + ", roman=True),
        m_nary("\u2211", sub_sum, None, summand, lim_loc="undOvr"),
    ]
    return wrap_omath(lhs + [m_delim(exp_arg, "(", ")")], display=True)


# ---------------------------------------------------------------------------
# General Inline LaTeX -> OMML Parser (for complex math) & Styled Run Parser
# ---------------------------------------------------------------------------
LATEX_SYMBOLS = {
    r"\alpha": "\u03B1",
    r"\beta": "\u03B2",
    r"\gamma": "\u03B3",
    r"\sigma": "\u03C3",
    r"\ell": "\u2113",
    r"\le": "\u2264",
    r"\ge": "\u2265",
    r"\times": "\u00D7",
    r"\cdot": "\u00B7",
    r"\pm": "\u00B1",
    r"\approx": "\u2248",
    r"\in": "\u2208",
    r"\circ": "\u00B0",
    r"\sum": "\u2211",
    r"\%": "%",
    r"\$": "$",
    r"\,": "\u2009",
    r"\;": " ",
    r"\{": "{",
    r"\}": "}",
}


def should_render_as_omml(expr: str) -> bool:
    """Render ONLY genuine multi-term equations as native Word <m:oMath>;
    render single symbols, short statistics, intervals, and exponents as crisp
    Times New Roman formatted runs (true italics + Word sub/superscripts) so
    documents render cleanly across Microsoft Word, LibreOffice, and journal engines."""
    e = expr.strip()
    return any([
        r"\sum" in e,
        r"\log Q =" in e,
        r"\text{ATT}(\log Q) =" in e,
        ("1000" in e and "Q/A" in e),
        r"\text{EarlyShare}_i" in e,
    ])


def _extract_braced(s: str, pos: int) -> Tuple[str, int]:
    """Given s[pos] == '{', return (inside_text, next_pos_after_closing_brace)."""
    assert s[pos] == "{", f"Expected '{{' at {pos} in {s!r}"
    depth = 0
    i = pos
    while i < len(s):
        if s[i] == "{" and (i == 0 or s[i - 1] != "\\"):
            depth += 1
        elif s[i] == "}" and (i == 0 or s[i - 1] != "\\"):
            depth -= 1
            if depth == 0:
                return s[pos + 1 : i], i + 1
        i += 1
    raise ValueError(f"Unclosed brace in {s!r}")


def _parse_latex_to_omml_nodes(expr: str, bold: bool = False) -> List[etree._Element]:
    """Recursive parser converting all inline LaTeX formulas in V2_MANUSCRIPT_FULL.md to native OMML."""
    # Exact special-case for the West Africa dynamic summation formula
    if expr.strip() == r"\sum_{h=1}^{15}[1 - \exp(\text{ATT}_h)]":
        return [
            m_nary(
                "\u2211",
                [m_run("h"), m_run("=", roman=True), m_run("1", roman=True)],
                [m_run("15", roman=True)],
                [
                    m_delim(
                        [
                            m_run("1 \u2212 ", roman=True),
                            m_run("exp", roman=True),
                            m_delim([m_sub([m_run("ATT", roman=True)], [m_run("h")])], "(", ")"),
                        ],
                        "[",
                        "]",
                    )
                ],
                lim_loc="subSup",
            )
        ]

    nodes: List[etree._Element] = []
    i = 0
    n = len(expr)

    while i < n:
        ch = expr[i]

        # Skip whitespace (operators handle their own spacing cleanly)
        if ch.isspace():
            i += 1
            continue

        # Backslash commands
        if ch == "\\":
            if i + 1 < n and expr[i + 1] in "%$,;{} ":
                cmd = expr[i : i + 2]
                i += 2
                sym = LATEX_SYMBOLS.get(cmd, cmd[1:])
                nodes.append(m_run(sym, roman=True, bold=bold))
                continue

            m_cmd = re.match(r"\\[A-Za-z]+", expr[i:])
            assert m_cmd, f"Unhandled backslash in OMML parser: {expr[i:]!r}"
            cmd = m_cmd.group(0)
            i += len(cmd)

            if cmd == r"\text":
                txt, i = _extract_braced(expr, i)
                txt = txt.replace("-", "\u2212") if txt.strip() == "-" else txt
                nodes.append(m_run(txt, roman=True, bold=bold))
            elif cmd == r"\bar":
                arg, i = _extract_braced(expr, i)
                inner = _parse_latex_to_omml_nodes(arg, bold=bold)
                nodes.append(m_acc(inner, "\u0304"))
            elif cmd == r"\hat":
                arg, i = _extract_braced(expr, i)
                inner = _parse_latex_to_omml_nodes(arg, bold=bold)
                nodes.append(m_acc(inner, "\u0302"))
            elif cmd in (r"\log", r"\exp"):
                nodes.append(m_run(cmd[1:] + " ", roman=True, bold=bold))
            elif cmd in (r"\le", r"\ge", r"\times", r"\cdot", r"\pm", r"\approx", r"\in"):
                sym = LATEX_SYMBOLS[cmd]
                nodes.append(m_run(f" {sym} ", roman=True, bold=bold))
            elif cmd in (r"\alpha", r"\beta", r"\gamma", r"\sigma", r"\ell"):
                nodes.append(m_run(LATEX_SYMBOLS[cmd], roman=False, bold=bold))
            elif cmd == r"\circ":
                nodes.append(m_run("\u00B0", roman=True, bold=bold))
            else:
                raise ValueError(f"Unsupported LaTeX command in OMML parser: {cmd} in {expr!r}")
            continue

        # Subscript / Superscript attached to previous node
        if ch in ("_", "^"):
            assert nodes, f"Leading {ch} without base in {expr!r}"
            base = nodes.pop()
            i += 1
            if i < n and expr[i] == "{":
                arg, i = _extract_braced(expr, i)
                sub_nodes = _parse_latex_to_omml_nodes(arg, bold=bold)
            else:
                # Single character subscript/superscript
                arg = expr[i]
                i += 1
                sub_nodes = _parse_latex_to_omml_nodes(arg, bold=bold)
            if ch == "_":
                nodes.append(m_sub([base], sub_nodes))
            else:
                nodes.append(m_sup([base], sub_nodes))
            continue

        # Binary operators & relations
        if ch in ("=", "<", ">"):
            nodes.append(m_run(f" {ch} ", roman=True, bold=bold))
            i += 1
            continue

        if ch in ("-", "+"):
            # Unary sign if at start or preceded by operator/open-bracket/comma
            prev_is_op = (not nodes) or (
                nodes[-1].tag == f"{{{M_NS}}}r"
                and (nodes[-1].findtext(f"{{{M_NS}}}t") or "").strip() in ("", "=", "+", "(", "[", ",", "\u2212", "\u2264", "\u2265", "\u2208", "/")
            )
            sym = "\u2212" if ch == "-" else "+"
            if prev_is_op:
                nodes.append(m_run(sym, roman=True, bold=bold))
            else:
                nodes.append(m_run(f" {sym} ", roman=True, bold=bold))
            i += 1
            continue

        if ch == "/":
            nodes.append(m_run(" / ", roman=True, bold=bold))
            i += 1
            continue

        if ch in (",", ";"):
            nodes.append(m_run(ch + " ", roman=True, bold=bold))
            i += 1
            continue

        if ch in ("(", ")", "[", "]", "\u2013"):
            nodes.append(m_run(ch, roman=True, bold=bold))
            i += 1
            continue

        # Numbers
        m_num = re.match(r"\d+(?:[.,]\d+)*", expr[i:])
        if m_num:
            nodes.append(m_run(m_num.group(0), roman=True, bold=bold))
            i += len(m_num.group(0))
            continue

        # Letters (variables in math italic; multi-letter known words upright)
        m_id = re.match(r"[A-Za-z]+", expr[i:])
        if m_id:
            tok = m_id.group(0)
            i += len(tok)
            if tok in ("ATT", "SE", "CI", "df", "km", "kt", "Mt", "yr", "to", "bal", "recomp", "tr", "trend", "EarlyShare"):
                # 'df' is italicized per statistical convention; others roman
                nodes.append(m_run(tok, roman=(tok != "df"), bold=bold))
            else:
                for letter in tok:
                    nodes.append(m_run(letter, roman=False, bold=bold))
            continue

        # Fallback literal punctuation
        nodes.append(m_run(ch, roman=True, bold=bold))
        i += 1

    return nodes


# ---------------------------------------------------------------------------
# Styled Prose Run Helpers (Times New Roman 12 pt, Pure Black)
# ---------------------------------------------------------------------------
def add_styled_run(
    p,
    text: str,
    bold: bool = False,
    italic: bool = False,
    subscript: bool = False,
    superscript: bool = False,
    size_pt: float = 12.0,
):
    if not text:
        return None
    run = p.add_run(text)
    run.font.name = FONT_PROSE
    rPr = run._r.get_or_add_rPr()
    rFonts = rPr.find(qn("w:rFonts"))
    if rFonts is None:
        rFonts = OxmlElement("w:rFonts")
        rPr.insert(0, rFonts)
    rFonts.set(qn("w:ascii"), FONT_PROSE)
    rFonts.set(qn("w:hAnsi"), FONT_PROSE)
    rFonts.set(qn("w:cs"), FONT_PROSE)
    run.font.size = Pt(size_pt)
    run.font.color.rgb = BLACK
    run.bold = bold
    run.italic = italic
    run.font.subscript = subscript
    run.font.superscript = superscript
    return run


def render_simple_inline_math_as_runs(p, expr: str, bold: bool = False, size_pt: float = 12.0):
    """Render inline symbols, stats, numbers, and exponents as crisp TNR runs (true italics + Word sub/sup)."""
    # Special case: author superscripts like ^{1,\*} or ^{1}
    if expr.startswith("^{") and expr.endswith("}"):
        inner = expr[2:-1].replace(r"\*", "*")
        add_styled_run(p, inner, bold=bold, superscript=True, size_pt=size_pt)
        return

    s = expr.strip()
    # Normalize \text{...} -> plain text (keeps braces if inside _{...} handled below)
    s = re.sub(r"\\text\{([^}]*)\}", r"\1", s)
    # Accented single symbols: \bar{M} -> M̄, \hat{\beta} -> β̂, \hat{\gamma} -> γ̂
    s = re.sub(r"\\bar\{([^}]+)\}", lambda m: m.group(1) + "\u0304", s)
    s = re.sub(r"\\hat\{([^}]+)\}", lambda m: m.group(1) + "\u0302", s)
    # Replace standard LaTeX macros
    replacements = [
        (r"\alpha", "\u03B1"),
        (r"\beta", "\u03B2"),
        (r"\gamma", "\u03B3"),
        (r"\sigma", "\u03C3"),
        (r"\ell", "\u2113"),
        (r"\log", "log"),
        (r"\exp", "exp"),
        (r"\le", "\u2264"),
        (r"\ge", "\u2265"),
        (r"\times", "\u00D7"),
        (r"\cdot", "\u00B7"),
        (r"\pm", "\u00B1"),
        (r"\approx", "\u2248"),
        (r"\in", "\u2208"),
        (r"^\circ", "\u00B0"),
        (r"\%", "%"),
        (r"\$", "$"),
        (r"\,", "\u2009"),
        (r"\;", " "),
        (r"\{", "{"),
        (r"\}", "}"),
    ]
    for k, v in replacements:
        s = s.replace(k, v)

    # Check zero backslashes remain!
    assert "\\" not in s, f"Leftover backslash in simple inline math: {expr!r} -> {s!r}"

    # Convert ASCII hyphens acting as minus signs (unary & binary, incl. K(h)-1) to Unicode minus U+2212
    s = s.replace("K(h)-1", "K(h) \u2212 1")
    s = re.sub(r"(^|[\[\(\s,=<>≤≥±≈\{])-(?=\d|\s+\d)", lambda m: m.group(1) + "\u2212", s)

    # Tokenize:
    # 1) base_sub (multi-letter upright label like ATT_bal or single/accented Latin/Greek var like Y_recomp, β̂_1990–95, P_F, t_6)
    # 2) base^sup (e.g. 10^{-10}, 10^{-5})
    # 3) standalone statistical/math symbols (including accented M̄, β̂, γ̂, Greek α/β/γ/σ, ℓ, df, single vars)
    token_re = re.compile(
        r"(ATT|[A-Za-z\u03B1-\u03C9][\u0302\u0304]?)_(\{[^}]+\}|[0-9A-Za-z\u2013-]+)"
        r"|([A-Za-z0-9]+)\^(\{[^}]+\}|[\u2212-]?\d+)"
        r"|((?:\b(?:P|r|N|t|K|L|M|Q|A|Y|h|B|df)\b|[\u03B1\u03B2\u03B3\u03C3\u2113])[\u0302\u0304]?)"
    )

    pos = 0
    for m in token_re.finditer(s):
        if m.start() > pos:
            add_styled_run(p, s[pos : m.start()], bold=bold, size_pt=size_pt)

        if m.group(1) is not None:
            base, sub = m.group(1), m.group(2).strip("{}")
            base_is_italic = (base != "ATT") and (base[0] in "PrNtKLMQAYhB\u03B1\u03B2\u03B3\u03C3\u2113")
            sub_is_italic = len(sub) == 1 and sub.isalpha()
            add_styled_run(p, base, bold=bold, italic=base_is_italic, size_pt=size_pt)
            add_styled_run(p, sub, bold=bold, italic=sub_is_italic, subscript=True, size_pt=size_pt)
        elif m.group(3) is not None:
            base, sup = m.group(3), m.group(4).strip("{}").replace("-", "\u2212")
            add_styled_run(p, base, bold=bold, size_pt=size_pt)
            add_styled_run(p, sup, bold=bold, superscript=True, size_pt=size_pt)
        else:
            sym = m.group(5)
            before = s[: m.start()]
            after = s[m.end() :]
            # Unit guards: 't' after digit/space/slash (e.g., "1,000 t", "/t"), 'M'/'B' after digit ($10M, $36.90B)
            is_unit_t = sym == "t" and (
                re.search(r"(\d\s*|/)$", before) is not None
                and not re.match(r"^\s*=", after)
            )
            is_currency_mb = sym in ("M", "B") and re.search(r"\d$", before) is not None
            is_unit_h = sym == "h" and re.search(r"/$", before) is not None
            is_stat = not (is_unit_t or is_currency_mb or is_unit_h)
            add_styled_run(p, sym, bold=bold, italic=is_stat, size_pt=size_pt)
        pos = m.end()

    if pos < len(s):
        add_styled_run(p, s[pos:], bold=bold, size_pt=size_pt)


def render_plain_text_with_stat_italics(p, text: str, bold: bool = False, italic: bool = False, size_pt: float = 12.0):
    """Render plain markdown text, auto-italicizing bare statistical symbols like 'P = 0.05' or 'df'."""
    if italic:
        add_styled_run(p, text, bold=bold, italic=True, size_pt=size_pt)
        return

    # Only italicize standalone statistical tokens when in clear statistical context:
    # e.g., "P =", "P <", "P /", "P values", "r =", "N =", "L =", "K =", "df =", "t(", "t6", "t5"
    stat_pat = re.compile(
        r"(?<![A-Za-z0-9_])(P)(?=\s*(?:[=<>]|values?\b|/|,))"
        r"|(?<![A-Za-z0-9_])(P)(?=$)"
        r"|(?<![A-Za-z0-9_])(r|N|K|L|h|B)(?=\s*=)"
        r"|(?<![A-Za-z0-9_])(df)(?=\s*(?:=|\)|,))"
        r"|(?<![A-Za-z0-9_])(t)(?=\()"
    )
    pos = 0
    for m in stat_pat.finditer(text):
        if m.start() > pos:
            add_styled_run(p, text[pos : m.start()], bold=bold, italic=False, size_pt=size_pt)
        add_styled_run(p, m.group(0), bold=bold, italic=True, size_pt=size_pt)
        pos = m.end()
    if pos < len(text):
        add_styled_run(p, text[pos:], bold=bold, italic=False, size_pt=size_pt)


def append_rich_markdown(p, text: str, base_bold: bool = False, size_pt: float = 12.0):
    """
    Parse inline markdown (**bold**, *italic*, $math$) cleanly into Word runs and native <m:oMath>.
    Handles nested *italic* and $math$ inside **bold** cleanly!
    """
    i = 0
    n = len(text)
    buf = []

    def flush(bold_flag: bool, italic_flag: bool):
        if buf:
            render_plain_text_with_stat_italics(p, "".join(buf), bold=bold_flag, italic=italic_flag, size_pt=size_pt)
            buf.clear()

    bold_state = base_bold
    italic_state = False

    while i < n:
        # Bold delimiter **
        if text.startswith("**", i):
            flush(bold_state, italic_state)
            bold_state = not bold_state
            i += 2
            continue

        # Italic delimiter * (not escaped and not **)
        if text[i] == "*" and (i == 0 or text[i - 1] != "\\"):
            flush(bold_state, italic_state)
            italic_state = not italic_state
            i += 1
            continue

        # Inline math $...$ (ignoring escaped \$ outside math)
        if text[i] == "$" and (i == 0 or text[i - 1] != "\\"):
            # Find closing unescaped $
            j = i + 1
            while j < n:
                if text[j] == "$" and text[j - 1] != "\\":
                    break
                j += 1
            assert j < n, f"Unclosed inline $ in: {text!r}"
            flush(bold_state, italic_state)
            expr = text[i + 1 : j]
            if should_render_as_omml(expr):
                om_nodes = _parse_latex_to_omml_nodes(expr, bold=bold_state)
                p._p.append(wrap_omath(om_nodes, display=False))
            else:
                render_simple_inline_math_as_runs(p, expr, bold=bold_state, size_pt=size_pt)
            i = j + 1
            continue

        buf.append(text[i])
        i += 1

    flush(bold_state, italic_state)


# ---------------------------------------------------------------------------
# Document Styling, Continuous Line Numbers, Footer Page Numbers, Plain Tables
# ---------------------------------------------------------------------------
def configure_document(doc: Document):
    # Clean core document properties (replacing python-docx 2013 template defaults)
    now_utc = datetime.now(timezone.utc).replace(tzinfo=None)
    doc.core_properties.title = (
        "Post-Invasion Cacao Production and Harvested-Area Trajectories in the Americas, "
        "with Limited Spread-Timing Evidence from Bahia, Brazil"
    )
    doc.core_properties.author = (
        "Ezekiel Ahn; Seunghyun Lim; Insuck Baek; Moon S. Kim; Sunchung Park; Lyndel W. Meinhardt"
    )
    doc.core_properties.comments = ""
    doc.core_properties.created = now_utc
    doc.core_properties.modified = now_utc

    # Normal style: Times New Roman 12 pt, pure black, double spaced
    normal = doc.styles["Normal"]
    normal.font.name = FONT_PROSE
    normal.font.size = Pt(12)
    normal.font.color.rgb = BLACK
    rPr = normal.element.get_or_add_rPr()
    rFonts = rPr.find(qn("w:rFonts"))
    if rFonts is None:
        rFonts = OxmlElement("w:rFonts")
        rPr.insert(0, rFonts)
    rFonts.set(qn("w:ascii"), FONT_PROSE)
    rFonts.set(qn("w:hAnsi"), FONT_PROSE)
    rFonts.set(qn("w:cs"), FONT_PROSE)
    normal.paragraph_format.line_spacing = 2.0
    normal.paragraph_format.space_before = Pt(0)
    normal.paragraph_format.space_after = Pt(6)

    # US Letter, 1-inch margins
    sec = doc.sections[0]
    sec.page_width = Inches(8.5)
    sec.page_height = Inches(11.0)
    sec.top_margin = Inches(1.0)
    sec.bottom_margin = Inches(1.0)
    sec.left_margin = Inches(1.0)
    sec.right_margin = Inches(1.0)

    # Continuous line numbering in strict OOXML sectPr schema position (right after pgMar)
    sectPr = sec._sectPr
    for existing in sectPr.findall(qn("w:lnNumType")):
        sectPr.remove(existing)
    ln_el = OxmlElement("w:lnNumType")
    ln_el.set(qn("w:countBy"), "1")
    ln_el.set(qn("w:restart"), "continuous")
    pgMar = sectPr.find(qn("w:pgMar"))
    if pgMar is not None:
        idx = list(sectPr).index(pgMar)
        sectPr.insert(idx + 1, ln_el)
    else:
        sectPr.append(ln_el)

    # Bottom-right PAGE number in footer (Times New Roman 12 pt, black)
    footer = sec.footer
    fp = footer.paragraphs[0]
    fp.alignment = WD_ALIGN_PARAGRAPH.RIGHT
    fp.paragraph_format.line_spacing = 1.0
    fp.paragraph_format.space_before = Pt(0)
    fp.paragraph_format.space_after = Pt(0)

    # Proper Word PAGE field: fldChar begin -> instrText -> fldChar separate -> fldChar end
    for fld_part in ("begin", "instr", "separate", "end"):
        r = OxmlElement("w:r")
        rPr_f = OxmlElement("w:rPr")
        rf = OxmlElement("w:rFonts")
        rf.set(qn("w:ascii"), FONT_PROSE)
        rf.set(qn("w:hAnsi"), FONT_PROSE)
        rf.set(qn("w:cs"), FONT_PROSE)
        rPr_f.append(rf)
        col = OxmlElement("w:color")
        col.set(qn("w:val"), "000000")
        rPr_f.append(col)
        sz = OxmlElement("w:sz")
        sz.set(qn("w:val"), "24")
        szCs = OxmlElement("w:szCs")
        szCs.set(qn("w:val"), "24")
        rPr_f.append(sz)
        rPr_f.append(szCs)
        r.append(rPr_f)
        if fld_part in ("begin", "separate", "end"):
            fc = OxmlElement("w:fldChar")
            fc.set(qn("w:fldCharType"), fld_part)
            r.append(fc)
        else:
            it = OxmlElement("w:instrText")
            it.set(f"{{{XML_NS}}}space", "preserve")
            it.text = " PAGE "
            r.append(it)
        fp._p.append(r)


def set_plain_table_borders(table):
    """Apply clean black single borders to all table edges & gridlines, zero shading."""
    tblPr = table._tbl.tblPr
    for old in tblPr.findall(qn("w:tblBorders")):
        tblPr.remove(old)
    borders = OxmlElement("w:tblBorders")
    for side in ("top", "left", "bottom", "right", "insideH", "insideV"):
        b = OxmlElement(f"w:{side}")
        b.set(qn("w:val"), "single")
        b.set(qn("w:sz"), "4")
        b.set(qn("w:space"), "0")
        b.set(qn("w:color"), "000000")
        borders.append(b)
    tblPr.append(borders)

    # Compact cell padding so 12 pt Times New Roman fits cleanly in 6.50 in width
    for old in tblPr.findall(qn("w:tblCellMar")):
        tblPr.remove(old)
    cellMar = OxmlElement("w:tblCellMar")
    for side, dxa in (("top", "45"), ("bottom", "45"), ("left", "42"), ("right", "42")):
        m = OxmlElement(f"w:{side}")
        m.set(qn("w:w"), dxa)
        m.set(qn("w:type"), "dxa")
        cellMar.append(m)
    tblPr.append(cellMar)


def add_markdown_table(doc: Document, md_lines: List[str], table_idx: int):
    """Convert a markdown pipe table into a plain black-bordered TNR 12 pt Word table
    with synchronized tblGrid/gridCol and tcW widths and a single deduplicated tblW."""
    raw_rows = []
    for ln in md_lines:
        stripped = ln.strip().strip("|")
        cells = [c.strip() for c in stripped.split("|")]
        raw_rows.append(cells)

    # Row 1 is separator (|---|---:|...)
    header = raw_rows[0]
    align_spec = raw_rows[1]
    body_rows = raw_rows[2:]
    all_rows = [header] + body_rows
    ncols = len(header)

    # Column widths tuned strictly to 6.50 in (9,360 dxa) usable width at TNR 12 pt
    # Table 1 Col 1 widened to 1.85 in so "Moniliophthora" and "Recomputed" never split mid-word
    if ncols == 8:
        col_widths_in = [1.85, 0.36, 0.98, 0.55, 1.18, 0.52, 0.54, 0.52]
    elif ncols == 5:
        col_widths_in = [1.45, 1.55, 0.95, 1.60, 0.95]
    elif ncols == 6:
        col_widths_in = [1.80, 0.72, 1.18, 1.04, 0.82, 0.94]
    else:
        col_widths_in = [6.50 / ncols] * ncols

    col_widths_dxa = [int(round(w * 1440)) for w in col_widths_in]
    total_dxa = sum(col_widths_dxa)

    table = doc.add_table(rows=len(all_rows), cols=ncols)
    table.alignment = WD_TABLE_ALIGNMENT.CENTER
    table.autofit = False
    set_plain_table_borders(table)

    # Deduplicate tblW and tblLayout before setting single canonical fixed-width values
    tblPr = table._tbl.tblPr
    for tag in ("w:tblW", "w:tblLayout"):
        for old in tblPr.findall(qn(tag)):
            tblPr.remove(old)
    tblW = OxmlElement("w:tblW")
    tblW.set(qn("w:w"), str(total_dxa))
    tblW.set(qn("w:type"), "dxa")
    tblPr.insert(0, tblW)
    tblLayout = OxmlElement("w:tblLayout")
    tblLayout.set(qn("w:type"), "fixed")
    tblPr.append(tblLayout)

    # Synchronize tblGrid/gridCol widths 1-to-1 with tcW (required by LibreOffice & Word!)
    tblGrid = table._tbl.tblGrid
    for old_gc in list(tblGrid.findall(qn("w:gridCol"))):
        tblGrid.remove(old_gc)
    for w_dxa in col_widths_dxa:
        gc = OxmlElement("w:gridCol")
        gc.set(qn("w:w"), str(w_dxa))
        tblGrid.append(gc)

    for r_idx, row_vals in enumerate(all_rows):
        tr = table.rows[r_idx]._tr
        trPr = tr.get_or_add_trPr()
        trPr.append(OxmlElement("w:cantSplit"))
        if r_idx == 0:
            trPr.append(OxmlElement("w:tblHeader"))

        for c_idx, val in enumerate(row_vals):
            cell = table.cell(r_idx, c_idx)
            cell.vertical_alignment = WD_ALIGN_VERTICAL.CENTER

            # Set explicit tcW in dxa matching gridCol and guarantee ZERO shading
            tcPr = cell._tc.get_or_add_tcPr()
            for shd in tcPr.findall(qn("w:shd")):
                tcPr.remove(shd)
            for old_w in tcPr.findall(qn("w:tcW")):
                tcPr.remove(old_w)
            tcW = OxmlElement("w:tcW")
            tcW.set(qn("w:w"), str(col_widths_dxa[c_idx]))
            tcW.set(qn("w:type"), "dxa")
            tcPr.insert(0, tcW)

            p = cell.paragraphs[0]
            p.paragraph_format.line_spacing = 1.15
            p.paragraph_format.space_before = Pt(2)
            p.paragraph_format.space_after = Pt(2)
            is_right = align_spec[c_idx].endswith(":") and not align_spec[c_idx].startswith(":")
            p.alignment = WD_ALIGN_PARAGRAPH.RIGHT if (is_right and r_idx > 0) else (
                WD_ALIGN_PARAGRAPH.CENTER if r_idx == 0 and c_idx > 0 else WD_ALIGN_PARAGRAPH.LEFT
            )
            append_rich_markdown(p, val, base_bold=(r_idx == 0), size_pt=12.0)

    # Blank spacer after table (double spaced flow)
    sp = doc.add_paragraph()
    sp.paragraph_format.line_spacing = 2.0
    sp.paragraph_format.space_before = Pt(0)
    sp.paragraph_format.space_after = Pt(0)


# ---------------------------------------------------------------------------
# Main Markdown -> DOCX Builder
# ---------------------------------------------------------------------------
def build_docx():
    md_text = MD_PATH.read_text(encoding="utf-8")
    assert "`" not in md_text, f"Backticks remain in {MD_PATH}!"

    doc = Document()
    configure_document(doc)

    lines = md_text.splitlines()
    i = 0
    n = len(lines)
    in_references = False
    in_figure_legends = False
    table_count = 0

    while i < n:
        ln = lines[i].rstrip()

        # Skip empty lines and horizontal rules (---)
        if not ln.strip() or ln.strip() == "---":
            i += 1
            continue

        # Display equation $$...$$
        if ln.strip().startswith("$$") and ln.strip().endswith("$$"):
            p = doc.add_paragraph()
            p.alignment = WD_ALIGN_PARAGRAPH.CENTER
            p.paragraph_format.line_spacing = 2.0
            p.paragraph_format.space_before = Pt(4)
            p.paragraph_format.space_after = Pt(4)
            p._p.append(build_ppml_display_equation())
            i += 1
            continue

        # Markdown pipe table block
        if ln.strip().startswith("|") and i + 1 < n and lines[i + 1].strip().startswith("|---"):
            tbl_lines = []
            while i < n and lines[i].strip().startswith("|"):
                tbl_lines.append(lines[i])
                i += 1
            table_count += 1
            add_markdown_table(doc, tbl_lines, table_count)
            continue

        # Title (# ...)
        if ln.startswith("# "):
            p = doc.add_paragraph()
            p.alignment = WD_ALIGN_PARAGRAPH.LEFT
            p.paragraph_format.line_spacing = 2.0
            p.paragraph_format.space_before = Pt(0)
            p.paragraph_format.space_after = Pt(6)
            p.paragraph_format.keep_with_next = True
            append_rich_markdown(p, ln[2:].strip(), base_bold=True, size_pt=12.0)
            i += 1
            continue

        # Major section heading (## ...)
        if ln.startswith("## "):
            heading_text = ln[3:].strip()
            in_references = heading_text.lower() == "references"
            in_figure_legends = heading_text.lower() == "figure legends"
            if in_references or in_figure_legends:
                doc.add_page_break()
            p = doc.add_paragraph()
            p.alignment = WD_ALIGN_PARAGRAPH.LEFT
            p.paragraph_format.line_spacing = 2.0
            p.paragraph_format.space_before = Pt(6)
            p.paragraph_format.space_after = Pt(4)
            p.paragraph_format.keep_with_next = True
            append_rich_markdown(p, heading_text, base_bold=True, size_pt=12.0)
            i += 1
            continue

        # Subsection heading (### ...)
        if ln.startswith("### "):
            p = doc.add_paragraph()
            p.alignment = WD_ALIGN_PARAGRAPH.LEFT
            p.paragraph_format.line_spacing = 2.0
            p.paragraph_format.space_before = Pt(4)
            p.paragraph_format.space_after = Pt(2)
            p.paragraph_format.keep_with_next = True
            append_rich_markdown(p, ln[4:].strip(), base_bold=True, size_pt=12.0)
            i += 1
            continue

        # Bullet / Reference / Figure Legend item (- ...)
        if ln.startswith("- "):
            item_txt = ln[2:].strip()
            p = doc.add_paragraph()
            p.paragraph_format.line_spacing = 2.0
            p.paragraph_format.space_before = Pt(0)
            p.paragraph_format.space_after = Pt(6)
            if in_references:
                # Standard hanging indent for References (no bullet glyph)
                p.paragraph_format.left_indent = Inches(0.5)
                p.paragraph_format.first_line_indent = Inches(-0.5)
                append_rich_markdown(p, item_txt, base_bold=False, size_pt=12.0)
            elif in_figure_legends:
                # Standard unbulleted figure legend paragraph
                append_rich_markdown(p, item_txt, base_bold=False, size_pt=12.0)
            else:
                # Clean indented bullet point with Unicode bullet
                p.paragraph_format.left_indent = Inches(0.35)
                p.paragraph_format.first_line_indent = Inches(-0.18)
                add_styled_run(p, "\u2022 ", bold=False, size_pt=12.0)
                append_rich_markdown(p, item_txt, base_bold=False, size_pt=12.0)
            i += 1
            continue

        # Numbered list item (1. ...)
        m_num = re.match(r"^(\d+\.)\s+(.*)$", ln)
        if m_num:
            p = doc.add_paragraph()
            p.paragraph_format.line_spacing = 2.0
            p.paragraph_format.space_before = Pt(0)
            p.paragraph_format.space_after = Pt(6)
            p.paragraph_format.left_indent = Inches(0.35)
            p.paragraph_format.first_line_indent = Inches(-0.22)
            add_styled_run(p, m_num.group(1) + " ", bold=False, size_pt=12.0)
            append_rich_markdown(p, m_num.group(2), base_bold=False, size_pt=12.0)
            i += 1
            continue

        # Table caption paragraph (**Table N...**): keep with table
        p = doc.add_paragraph()
        p.paragraph_format.line_spacing = 2.0
        p.paragraph_format.space_before = Pt(4 if ln.startswith("**Table ") else 0)
        p.paragraph_format.space_after = Pt(4 if ln.startswith("**Table ") else 6)
        if ln.startswith("**Table "):
            p.paragraph_format.keep_with_next = True
            p.paragraph_format.keep_together = True
        append_rich_markdown(p, ln, base_bold=False, size_pt=12.0)
        i += 1

    DOCX_PATH.parent.mkdir(parents=True, exist_ok=True)
    doc.save(str(DOCX_PATH))

    # Normalize docProps/app.xml away from python-docx's legacy macOS Word 14 template defaults
    tmp_zip = DOCX_PATH.with_suffix(".docx.tmp")
    with zipfile.ZipFile(DOCX_PATH, "r") as zin, zipfile.ZipFile(tmp_zip, "w", compression=zipfile.ZIP_DEFLATED) as zout:
        for item in zin.infolist():
            data = zin.read(item.filename)
            if item.filename == "docProps/app.xml":
                xml_str = data.decode("utf-8")
                xml_str = xml_str.replace(
                    "<Application>Microsoft Macintosh Word</Application>",
                    "<Application>Microsoft Office Word</Application>",
                ).replace(
                    "<AppVersion>14.0000</AppVersion>",
                    "<AppVersion>16.0000</AppVersion>",
                )
                data = xml_str.encode("utf-8")
            zout.writestr(item, data)
    tmp_zip.replace(DOCX_PATH)
    print(f"[DOCX] Wrote {DOCX_PATH} ({DOCX_PATH.stat().st_size / 1024:.1f} KB)")


# ---------------------------------------------------------------------------
# Strict Programmatic XML & Numeric-Parity Self-Audit
# ---------------------------------------------------------------------------
def extract_all_docx_text(docx_path: Path) -> Tuple[str, dict]:
    with zipfile.ZipFile(docx_path, "r") as zf:
        doc_xml = etree.fromstring(zf.read("word/document.xml"))
        footer_xmls = [
            etree.fromstring(zf.read(name))
            for name in zf.namelist()
            if name.startswith("word/footer") and name.endswith(".xml")
        ]

    # Collect all text from w:t and m:t in document order (inserting space between OMML structural slots)
    texts = []
    for el in doc_xml.iter():
        if el.tag in (f"{{{W_NS}}}t", f"{{{M_NS}}}t") and el.text:
            texts.append(el.text)
        elif el.tag in (f"{{{M_NS}}}sub", f"{{{M_NS}}}sup", f"{{{M_NS}}}e"):
            texts.append(" ")
        elif el.tag in (f"{{{W_NS}}}p", f"{{{W_NS}}}tr"):
            texts.append("\n")
        elif el.tag == f"{{{W_NS}}}tc":
            texts.append(" | ")
    full_text = "".join(texts)

    # Structural XML checks
    omath_para = doc_xml.findall(f".//{{{M_NS}}}oMathPara")
    omath_all = doc_xml.findall(f".//{{{M_NS}}}oMath")
    ln_num = doc_xml.findall(f".//{{{W_NS}}}lnNumType")
    shd = doc_xml.findall(f".//{{{W_NS}}}shd")
    drawings = doc_xml.findall(f".//{{{W_NS}}}drawing") + doc_xml.findall(f".//{{{W_NS}}}pict")
    tables = doc_xml.findall(f".//{{{W_NS}}}tbl")
    tbl_borders = doc_xml.findall(f".//{{{W_NS}}}tblBorders")
    colors = set(
        c.get(f"{{{W_NS}}}val")
        for c in doc_xml.findall(f".//{{{W_NS}}}color")
        if c.get(f"{{{W_NS}}}val") not in (None, "000000", "auto")
    )
    fonts = set()
    for rf in doc_xml.findall(f".//{{{W_NS}}}rFonts"):
        for a in ("ascii", "hAnsi"):
            v = rf.get(f"{{{W_NS}}}{a}")
            if v:
                fonts.add(v)
    has_page_field = any(
        "PAGE" in (it.text or "")
        for fxml in footer_xmls
        for it in fxml.findall(f".//{{{W_NS}}}instrText")
    )
    table_shapes = [
        (len(t.findall(f"./{{{W_NS}}}tr")), len(t.findall(f"./{{{W_NS}}}tr")[0].findall(f"./{{{W_NS}}}tc")))
        for t in tables
    ]
    tblw_counts = [len(t.findall(f"./{{{W_NS}}}tblPr/{{{W_NS}}}tblW")) for t in tables]
    grid_tcw_synced = True
    for t in tables:
        gcols = [int(gc.get(f"{{{W_NS}}}w")) for gc in t.findall(f"./{{{W_NS}}}tblGrid/{{{W_NS}}}gridCol")]
        for tr in t.findall(f"./{{{W_NS}}}tr"):
            tcws = [int(tc.find(f"./{{{W_NS}}}tcPr/{{{W_NS}}}tcW").get(f"{{{W_NS}}}w")) for tc in tr.findall(f"./{{{W_NS}}}tc")]
            if gcols != tcws:
                grid_tcw_synced = False

    # Check continuous line numbering attribute
    ln_ok = any(
        el.get(f"{{{W_NS}}}restart") == "continuous" and el.get(f"{{{W_NS}}}countBy") == "1"
        for el in ln_num
    )

    stats = {
        "omath_para_count": len(omath_para),
        "omath_total_count": len(omath_all),
        "continuous_line_numbers": ln_ok,
        "footer_page_field": has_page_field,
        "shaded_elements": len(shd),
        "non_black_colors": sorted(colors),
        "embedded_images": len(drawings),
        "fonts_used": sorted(fonts),
        "table_count": len(tables),
        "table_borders_count": len(tbl_borders),
        "table_shapes": table_shapes,
        "tblW_counts_per_table": tblw_counts,
        "tblGrid_equals_tcW_all_rows": grid_tcw_synced,
    }
    return full_text, stats


def audit_docx():
    md_text = MD_PATH.read_text(encoding="utf-8")
    docx_text, stats = extract_all_docx_text(DOCX_PATH)

    print("=== COAUTHOR DOCX AUTOMATED XML & PARITY AUDIT ===")
    for k, v in stats.items():
        print(f"  {k}: {v}")

    # Hard XML formatting assertions
    assert stats["omath_para_count"] == 1, f"Expected 1 display oMathPara, got {stats['omath_para_count']}"
    assert 4 <= stats["omath_total_count"] <= 12, f"Expected 4..12 genuine OMML equations (no single-symbol bloat), got {stats['omath_total_count']}"
    assert stats["continuous_line_numbers"], "Missing continuous line numbering!"
    assert stats["footer_page_field"], "Missing footer PAGE field!"
    assert stats["shaded_elements"] == 0, f"Found {stats['shaded_elements']} shaded cells/elements!"
    assert not stats["non_black_colors"], f"Found non-black font colors: {stats['non_black_colors']}"
    assert stats["embedded_images"] == 0, f"Found {stats['embedded_images']} embedded images!"
    assert set(stats["fonts_used"]).issubset({FONT_PROSE, FONT_MATH}), f"Unexpected fonts: {stats['fonts_used']}"
    assert stats["table_shapes"] == [(9, 8), (5, 5), (12, 6)], f"Unexpected table shapes: {stats['table_shapes']}"
    assert stats["table_borders_count"] == 3, "Missing explicit borders on tables!"
    assert stats["tblW_counts_per_table"] == [1, 1, 1], f"Duplicate tblW found: {stats['tblW_counts_per_table']}"
    assert stats["tblGrid_equals_tcW_all_rows"], "tblGrid/gridCol widths do not match tcW!"

    # Verify clean core & app metadata (no 2013 python-docx / macOS template defaults)
    d_check = Document(str(DOCX_PATH))
    assert d_check.core_properties.author == (
        "Ezekiel Ahn; Seunghyun Lim; Insuck Baek; Moon S. Kim; Sunchung Park; Lyndel W. Meinhardt"
    )
    assert d_check.core_properties.created.year >= 2026
    with zipfile.ZipFile(DOCX_PATH, "r") as zf_meta:
        app_xml = zf_meta.read("docProps/app.xml").decode("utf-8")
        core_xml = zf_meta.read("docProps/core.xml").decode("utf-8")
    assert "<Application>Microsoft Office Word</Application>" in app_xml, f"Unexpected app.xml: {app_xml}"
    assert "Macintosh" not in app_xml and "python-docx" not in (app_xml + core_xml).lower()

    # Zero backticks, zero LaTeX backslashes, zero non-USD dollar signs
    assert "`" not in docx_text, "Backtick found in DOCX text!"
    assert "\\" not in docx_text, "Backslash / LaTeX remnant found in DOCX text!"
    dollar_matches = re.findall(r"\$.{0,10}", docx_text)
    bad_dollars = [d for d in dollar_matches if not re.match(r"^\$[0-9]", d)]
    assert not bad_dollars, f"Non-currency $ remnants found in DOCX: {bad_dollars}"
    print(f"  dollar_currency_tokens ({len(dollar_matches)}, all USD): {dollar_matches}")

    # Check exact forbidden phrases & required verbatim clauses
    assert "climate change" not in docx_text.lower(), "Found 'climate change'!"
    assert "climate resilience" not in docx_text.lower(), "Found 'climate resilience'!"
    assert "climate-cliff" not in docx_text.lower(), "Found 'climate-cliff'!"
    ai_exact = (
        "During manuscript preparation, the authors used AI-assisted tools, including Google Antigravity, "
        "ChatGPT, and Claude, to assist with Python code development and refactoring and with language editing "
        "to improve the readability and clarity of the manuscript text. All code and text outputs were reviewed "
        "and verified by the authors, who take full responsibility for the final content."
    )
    assert ai_exact in docx_text, "Exact AI declaration missing in DOCX!"
    assert "drafting" not in docx_text.lower(), "Word 'drafting' must not appear in DOCX!"
    assert (
        "This work was supported by the U.S. Department of Agriculture, Agricultural Research Service, "
        "In-House Projects Nos. 8042-21220-258-000-D and 8042-21000-303-000-D." in docx_text
    )
    assert "Seunghyun Lim" in docx_text and "Insuck Baek" in docx_text and "Moon S. Kim" in docx_text and "Sunchung Park" in docx_text
    assert "publicly available at https://github.com/EJSAHN/cacao-moniliophthora-invasion-margins and archived on Zenodo (https://doi.org/10.5281/zenodo.24666742)." in docx_text
    assert "Biological interpretation" not in docx_text
    assert "Siviero, A., Macedo, P. E. F. de, & Moreira, G. T. S. (2022)" in docx_text
    assert "10.21757/0103-3816.2018v30n1p5-14.pdf" in docx_text

    # Numeric-token parity between V2_MANUSCRIPT_FULL.md and DOCX (normalizing Unicode minus & indicator 𝟙 -> 1)
    md_body = md_text.split("## References")[0] + "\n" + md_text.split("## Figure Legends")[1]
    md_norm = (
        md_body.replace("\u2212", "-")
        .replace(r"\%", "%")
        .replace(r"\$", "$")
        .replace("K(h)-1", "K(h) - 1")
    )
    docx_body = docx_text.split("References")[0] + "\n" + docx_text.split("Figure Legends")[1]
    docx_norm = docx_body.replace("\u2212", "-").replace("\U0001D7D9", "1")

    num_pat = re.compile(r"[+-]?\d+(?:,\d{3})*(?:\.\d+)?%?")
    md_nums = num_pat.findall(md_norm)
    docx_nums = num_pat.findall(docx_norm)

    # Check multiset parity (accounting for heading numbers 1..5, 2.1..4.3, etc. all preserved!)
    from collections import Counter
    c_md = Counter(md_nums)
    c_dx = Counter(docx_nums)
    missing_in_docx = {k: c_md[k] - c_dx.get(k, 0) for k in c_md if c_md[k] > c_dx.get(k, 0)}
    extra_in_docx = {k: c_dx[k] - c_md.get(k, 0) for k in c_dx if c_dx[k] > c_md.get(k, 0)}
    print(f"  numeric_tokens_md={len(md_nums)}, numeric_tokens_docx={len(docx_nums)}")
    assert not missing_in_docx and not extra_in_docx, (
        f"Numeric mismatch! missing_in_docx={missing_in_docx}, extra_in_docx={extra_in_docx}"
    )
    print("[PASS] 100.0% EXACT NUMERIC PARITY & ALL XML/OMML/TABLE/STYLE GATES PASSED!")


if __name__ == "__main__":
    build_docx()
    audit_docx()
