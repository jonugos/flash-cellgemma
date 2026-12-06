"""Build TeX-grade preprint PDFs for Manuscript A and Manuscript B using Typst."""

from __future__ import annotations

import re
from pathlib import Path

import typst
from markdown_it import MarkdownIt
from pypdf import PdfReader

ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = ROOT / "submissions"
OUT_DIR.mkdir(parents=True, exist_ok=True)

TARGETS = [
    (
        ROOT / "manuscript" / "main.md",
        OUT_DIR / "Manuscript_B_FlashCellGemma.pdf",
        "FlashCellGemma: Single-Pass Logit Readout and Conformal Calibration",
        "Preprint",
    ),
    (
        ROOT / "manuscript" / "supplementary.md",
        OUT_DIR / "Supplementary_B_FlashCellGemma.pdf",
        "Supplementary Information: FlashCellGemma",
        "Supplementary Information",
    ),
]


def _escape_typst(text: str) -> str:
    """Escape characters that have special meaning in Typst markup mode."""
    out: list[str] = []
    for ch in text:
        if ch == "\\":
            out.append("\\\\")
        elif ch == ";":
            out.append("\\u{3b}")
        elif ch in "#$*`_@<>[]~":
            out.append("\\" + ch)
        else:
            out.append(ch)
    return "".join(out)


def _extract_braced(s: str, pos: int) -> tuple[str, int]:
    assert s[pos] == "{", f"Expected '{{' at {pos} in {s!r}"
    depth = 0
    start = pos + 1
    i = pos
    while i < len(s):
        if s[i] == "{":
            depth += 1
        elif s[i] == "}":
            depth -= 1
            if depth == 0:
                return s[start:i], i + 1
        i += 1
    raise ValueError(f"Unclosed brace in TeX expression: {s!r}")


def _tex_to_typst_math(expr: str) -> str:
    """Translate inline/display LaTeX expressions into valid Typst math syntax."""
    s = expr.strip()

    def _replace_macro_arg(src: str, macro: str, fmt_fn) -> str:
        pat = re.compile(re.escape(macro) + r"\s*\{")
        while m := pat.search(src):
            arg, end = _extract_braced(src, m.end() - 1)
            src = src[: m.start()] + fmt_fn(arg) + src[end:]
        return src

    for _ in range(3):
        pat_frac = re.compile(r"\\frac\s*\{")
        while m := pat_frac.search(s):
            num, p1 = _extract_braced(s, m.end() - 1)
            while p1 < len(s) and s[p1].isspace():
                p1 += 1
            den, p2 = _extract_braced(s, p1)
            s = s[: m.start()] + f"frac({num}, {den})" + s[p2:]

        s = _replace_macro_arg(s, r"\text", lambda a: '"' + a.replace('"', '\\"') + '"')
        s = _replace_macro_arg(s, r"\mathrm", lambda a: '"' + a.replace('"', '\\"') + '"')
        s = _replace_macro_arg(s, r"\mathbf", lambda a: f"bold({a})")
        s = _replace_macro_arg(s, r"\bar", lambda a: f"overline({a})")
        s = _replace_macro_arg(s, r"\hat", lambda a: f"hat({a})")
        s = _replace_macro_arg(s, r"\tilde", lambda a: f"tilde({a})")
        s = _replace_macro_arg(s, r"\mathbb", lambda a: a + a if a in "RNZCQ" else a)
        s = _replace_macro_arg(s, r"\mathcal", lambda a: f"cal({a})")

    for op in ("_", "^"):
        pat_sc = re.compile(re.escape(op) + r"\{")
        while m := pat_sc.search(s):
            inner, end = _extract_braced(s, m.end() - 1)
            if inner.startswith("\\min"):
                inner = '"min"'
            s = s[: m.start()] + f"{op}({inner})" + s[end:]

    s = s.replace(r"\arg\max", 'op("arg max", limits: #true)')
    s = re.sub(r"\\left\s*", "", s)
    s = re.sub(r"\\right\s*", "", s)
    for pat_tex, rep_typ in (
        (r"\\mid", " mid(|) "),
        (r"\\times", " times "),
        (r"\\neq", " != "),
        (r"\\approx", " approx "),
        (r"\\sim", " tilde.op "),
        (r"\\sum", " sum "),
        (r"\\leq?", " <= "),
        (r"\\geq?", " >= "),
        (r"\\to", " -> "),
        (r"\\in", " in "),
    ):
        s = re.sub(pat_tex + r"(?![A-Za-z])", rep_typ, s)
    s = s.replace(r"\qquad", " wide ").replace(r"\quad", " quad ").replace(r"\,", " thin ")
    s = s.replace(r"\%", "%").replace(r"\_", "_")

    greek = {
        r"\Delta": "Delta",
        r"\alpha": "alpha",
        r"\beta": "beta",
        r"\gamma": "gamma",
        r"\delta": "delta",
        r"\epsilon": "epsilon",
        r"\varepsilon": "epsilon.alt",
        r"\eta": "eta",
        r"\theta": "theta",
        r"\lambda": "lambda",
        r"\mu": "mu",
        r"\rho": "rho",
        r"\sigma": "sigma",
        r"\tau": "tau",
        r"\phi": "phi",
    }
    for k, v in greek.items():
        s = re.sub(re.escape(k) + r"(?![A-Za-z])", f" {v} ", s)

    s = s.replace(r"\log", "log").replace(r"\max", "max").replace(r"\min", "min").replace(r"\exp", "exp")
    s = re.sub(r"\s+", " ", s).strip()
    return f"${s}$"


def _tex_block_to_typst(expr: str) -> str:
    inner = _tex_to_typst_math(expr)[1:-1]
    return f"\n#align(center)[$ {inner} $]\n"


def _parse_author_block(block_html: str) -> tuple[str, list[str], str, str, str]:
    name = r"João Rocha-Gomes, MD, MSc#super[1,\*]"
    affils: list[str] = []
    corresp = "jngomes@med.up.pt"
    orcid = ""
    meta = ""
    for line in block_html.splitlines():
        if 'class="author-name"' in line:
            m = re.search(r'class="author-name">(.*?)<sup>(.*?)</sup>', line)
            if m:
                name = f"{_escape_typst(m.group(1).strip())}#super[{_escape_typst(m.group(2).strip())}]"
        elif 'class="affil-line"' in line:
            m = re.search(r"<sup>(\d+)</sup>\s*(.*?)</div>", line)
            if m:
                affils.append(f"#super[{m.group(1)}] {_escape_typst(m.group(2).strip())}")
        elif 'class="corresp-line"' in line:
            m = re.search(r'href="mailto:([^"]+)"', line)
            if m:
                corresp = m.group(1)
            m_orc = re.search(r'href="https://orcid\.org/([^"]+)"', line)
            if m_orc:
                orcid = m_orc.group(1).strip()
        elif 'class="meta-line"' in line:
            m = re.search(r'class="meta-line">(.*?)</div>', line)
            if m:
                meta = m.group(1).strip()
    return name, affils, corresp, orcid, meta


def _render_inline_text(
    raw_text: str,
    inline_maths: list[str],
    known_labels: set[str] | None = None,
    max_ref: int = 0,
    link_xrefs: bool = True,
) -> str:
    """Convert raw inline text (with stashed math & cross-references) into Typst markup."""
    if not raw_text:
        return ""
    tokens: list[tuple[str, str]] = []
    pat_slot = re.compile(r"@@INLINEMATH(\d+)@@|\u2212")
    pos = 0
    for m in pat_slot.finditer(raw_text):
        if m.start() > pos:
            tokens.append(("text", raw_text[pos : m.start()]))
        if m.group(0) == "\u2212":
            tokens.append(("math", "$-$"))
        else:
            tokens.append(("math", _tex_to_typst_math(inline_maths[int(m.group(1))])))
        pos = m.end()
    if pos < len(raw_text):
        tokens.append(("text", raw_text[pos:]))

    out_parts: list[str] = []
    for kind, val in tokens:
        if kind == "math":
            out_parts.append(val)
            continue
        val = val.replace("\u2014", ", ").replace("\u2581", "_")
        val = val.replace("₁", "#sub[1]").replace("⁺", "#super[+]")
        if not link_xrefs or not known_labels:
            out_parts.append(_escape_typst(val))
            continue

        xref_re = re.compile(
            r"(?P<st>\bSupplementary\s+Tables?\s+S\d+(?:\s*[–-]\s*S?\d+)?(?!\s*\|))"
            r"|(?P<sn>\bSupplementary\s+Notes?\s+S?\d+(?:\s*[–-]\s*S?\d+)?(?!\s*\|))"
            r"|(?P<tb>\bTables?\s+\d+(?:\s*[–-]\s*\d+)?(?!\s*\|))"
            r"|(?P<fg>\b(?:Figs?\.\s*|Figures?\s+)\d+[a-z]?(?:\s*[–-]\s*\d+[a-z]?)?(?!\s*\|))"
            r"|(?P<sc>\bSections?\s+\d+(?:\.\d+)?(?:\s*[–-]\s*\d+(?:\.\d+)?)?)"
            r"|(?P<ct>\[[0-9][0-9,\s–-]*\])"
        )
        p = 0
        for xm in xref_re.finditer(val):
            if xm.start() > p:
                out_parts.append(_escape_typst(val[p : xm.start()]))
            seg = xm.group(0)
            if xm.group("st"):
                mm = re.match(r"^(\bSupplementary\s+Tables?\s+)S(\d+)(?:\s*([–-])\s*S?(\d+))?$", seg)
                if mm and f"supp-table-s{mm.group(2)}" in known_labels:
                    s = f"#link(<supp-table-s{mm.group(2)}>)[{_escape_typst(mm.group(1) + 'S' + mm.group(2))}]"
                    if mm.group(4) and f"supp-table-s{mm.group(4)}" in known_labels:
                        s += _escape_typst(mm.group(3)) + f"#link(<supp-table-s{mm.group(4)}>)[{_escape_typst(mm.group(4))}]"
                    out_parts.append(s)
                else:
                    out_parts.append(_escape_typst(seg))
            elif xm.group("sn"):
                mm = re.match(r"^(\bSupplementary\s+Notes?\s+)(S?)(\d+)(?:\s*([–-])\s*S?(\d+))?$", seg)
                base = "supp-note-s" if (mm and mm.group(2)) else "supp-note-"
                if mm and f"{base}{mm.group(3)}" in known_labels:
                    s = f"#link(<{base}{mm.group(3)}>)[{_escape_typst(mm.group(1) + mm.group(2) + mm.group(3))}]"
                    if mm.group(5) and f"{base}{mm.group(5)}" in known_labels:
                        s += _escape_typst(mm.group(4)) + f"#link(<{base}{mm.group(5)}>)[{_escape_typst(mm.group(2) + mm.group(5))}]"
                    out_parts.append(s)
                else:
                    out_parts.append(_escape_typst(seg))
            elif xm.group("tb"):
                mm = re.match(r"^(\bTables?\s+)(\d+)(?:\s*([–-])\s*(\d+))?$", seg)
                if mm and f"table-{mm.group(2)}" in known_labels:
                    s = f"#link(<table-{mm.group(2)}>)[{_escape_typst(mm.group(1) + mm.group(2))}]"
                    if mm.group(4) and f"table-{mm.group(4)}" in known_labels:
                        s += _escape_typst(mm.group(3)) + f"#link(<table-{mm.group(4)}>)[{_escape_typst(mm.group(4))}]"
                    out_parts.append(s)
                else:
                    out_parts.append(_escape_typst(seg))
            elif xm.group("fg"):
                mm = re.match(r"^((?:Figs?\.\s*|Figures?\s+))(\d+)([a-z]?)(?:(\s*[–-]\s*)(\d+)([a-z]?))?$", seg)
                if mm and f"fig-{mm.group(2)}" in known_labels:
                    s = f"#link(<fig-{mm.group(2)}>)[{_escape_typst(mm.group(1) + mm.group(2) + mm.group(3))}]"
                    if mm.group(5) and f"fig-{mm.group(5)}" in known_labels:
                        s += _escape_typst(mm.group(4)) + f"#link(<fig-{mm.group(5)}>)[{_escape_typst(mm.group(5) + mm.group(6))}]"
                    out_parts.append(s)
                else:
                    out_parts.append(_escape_typst(seg))
            elif xm.group("sc"):
                mm = re.match(r"^(\bSections?\s+)(\d+(?:\.\d+)?)(?:(\s*[–-]\s*)(\d+(?:\.\d+)?))?$", seg)
                t1 = f"sec-{mm.group(2).replace('.', '-')}" if mm else ""
                if mm and t1 in known_labels:
                    s = f"#link(<{t1}>)[{_escape_typst(mm.group(1) + mm.group(2))}]"
                    if mm.group(4):
                        t2 = f"sec-{mm.group(4).replace('.', '-')}"
                        if t2 in known_labels:
                            s += _escape_typst(mm.group(3)) + f"#link(<{t2}>)[{_escape_typst(mm.group(4))}]"
                        else:
                            s += _escape_typst(mm.group(3) + mm.group(4))
                    out_parts.append(s)
                else:
                    out_parts.append(_escape_typst(seg))
            elif xm.group("ct") and max_ref > 0:
                inner = seg[1:-1]
                chunks = [c.strip() for c in inner.split(",")]
                valid = True
                rendered: list[str] = []
                for ch in chunks:
                    if rm := re.fullmatch(r"(\d+)\s*([–-])\s*(\d+)", ch):
                        a, dash, b = int(rm.group(1)), rm.group(2), int(rm.group(3))
                        if not (1 <= a <= b <= max_ref):
                            valid = False
                            break
                        rendered.append(f"#link(<ref-{a}>)[{a}]{_escape_typst(dash)}#link(<ref-{b}>)[{b}]")
                    elif re.fullmatch(r"\d+", ch):
                        k = int(ch)
                        if not (1 <= k <= max_ref):
                            valid = False
                            break
                        rendered.append(f"#link(<ref-{k}>)[{k}]")
                    else:
                        valid = False
                        break
                if valid:
                    out_parts.append("\\[" + ", ".join(rendered) + "\\]")
                else:
                    out_parts.append(_escape_typst(seg))
            else:
                out_parts.append(_escape_typst(seg))
            p = xm.end()
        if p < len(val):
            out_parts.append(_escape_typst(val[p:]))

    res = "".join(out_parts)
    res = res.replace("\\#sub\\[1\\]", "#sub[1]").replace("\\#super\\[+\\]", "#super[+]")
    return res


def _render_inline_tokens(
    children: list,
    inline_maths: list[str],
    known_labels: set[str] | None = None,
    max_ref: int = 0,
    link_xrefs: bool = True,
) -> str:
    if not children:
        return ""
    out: list[str] = []
    i = 0
    while i < len(children):
        tok = children[i]
        t = tok.type
        if t == "text":
            out.append(_render_inline_text(tok.content, inline_maths, known_labels, max_ref, link_xrefs))
        elif t == "code_inline":
            c = tok.content.replace("\u2581", "_").replace("₁", "1").replace("⁺", "+").replace("\u2014", ", ")
            c_esc = c.replace("\\", "\\\\").replace('"', '\\"')
            out.append(f'#raw("{c_esc}")')
        elif t == "softbreak":
            out.append(" ")
        elif t == "hardbreak":
            out.append(" \\\n")
        elif t == "strong_open":
            inner_toks = []
            depth = 1
            i += 1
            while i < len(children) and depth > 0:
                if children[i].type == "strong_open":
                    depth += 1
                elif children[i].type == "strong_close":
                    depth -= 1
                    if depth == 0:
                        break
                inner_toks.append(children[i])
                i += 1
            inner_str = _render_inline_tokens(inner_toks, inline_maths, known_labels, max_ref, link_xrefs)
            out.append(f"#strong[{inner_str}]")
        elif t == "em_open":
            inner_toks = []
            depth = 1
            i += 1
            while i < len(children) and depth > 0:
                if children[i].type == "em_open":
                    depth += 1
                elif children[i].type == "em_close":
                    depth -= 1
                    if depth == 0:
                        break
                inner_toks.append(children[i])
                i += 1
            inner_str = _render_inline_tokens(inner_toks, inline_maths, known_labels, max_ref, link_xrefs)
            out.append(f"#emph[{inner_str}]")
        elif t == "link_open":
            href = dict(tok.attrs or {}).get("href", "")
            inner_toks = []
            depth = 1
            i += 1
            while i < len(children) and depth > 0:
                if children[i].type == "link_open":
                    depth += 1
                elif children[i].type == "link_close":
                    depth -= 1
                    if depth == 0:
                        break
                inner_toks.append(children[i])
                i += 1
            inner_str = _render_inline_tokens(inner_toks, inline_maths, known_labels, max_ref, link_xrefs=False)
            out.append(f'#link("{href}")[{inner_str}]')
        elif t == "html_inline":
            ht = tok.content.strip()
            if ht == "<sub>" and i + 2 < len(children) and children[i + 2].content.strip() == "</sub>":
                out.append(f"#sub[{_escape_typst(children[i + 1].content)}]")
                i += 2
            elif ht == "<sup>" and i + 2 < len(children) and children[i + 2].content.strip() == "</sup>":
                out.append(f"#super[{_escape_typst(children[i + 1].content)}]")
                i += 2
        elif t == "image":
            out.append("")
        i += 1
    return "".join(out)


def _heading_label(plain_heading: str) -> str | None:
    low = plain_heading.strip().lower()
    if low.startswith("abstract"):
        return "abstract"
    if low.startswith("references"):
        return "references"
    if low.startswith("declarations"):
        return "declarations"
    if m := re.match(r"^Supplementary Table S(\d+)\b", plain_heading):
        return f"supp-table-s{m.group(1)}"
    if m := re.match(r"^Supplementary Note S(\d+)\b", plain_heading):
        return f"supp-note-s{m.group(1)}"
    if m := re.match(r"^Supplementary Note (\d+)\b", plain_heading):
        return f"supp-note-{m.group(1)}"
    if m := re.match(r"^(\d+(?:\.\d+)?)\b", plain_heading):
        return "sec-" + m.group(1).replace(".", "-")
    return None


def _tokens_plain_text(children: list | None, inline_maths: list[str] | None = None) -> str:
    if not children:
        return ""
    s = "".join(c.content for c in children if c.type in {"text", "code_inline"})
    if inline_maths:
        s = re.sub(r"@@INLINEMATH(\d+)@@", lambda m: inline_maths[int(m.group(1))], s)
    return s


def _stash_math_before_markdown(raw_md: str) -> tuple[str, list[str], list[str]]:
    """Protect backtick code spans and stash LaTeX math before CommonMark emphasis parsing."""
    code_slots: list[str] = []
    math_blocks: list[str] = []
    inline_maths: list[str] = []

    def _stash_code(m: re.Match[str]) -> str:
        code_slots.append(m.group(0))
        return f"@@CODESLOT{len(code_slots) - 1}@@"

    text = re.sub(r"`[^`\n]+`", _stash_code, raw_md)

    def _stash_block(m: re.Match[str]) -> str:
        math_blocks.append(m.group(1).strip())
        return f"\n@@MATHBLOCK{len(math_blocks) - 1}@@\n"

    text = re.sub(r"\$\$(.+?)\$\$", _stash_block, text, flags=re.DOTALL)

    def _stash_inline(m: re.Match[str]) -> str:
        inline_maths.append(m.group(1).strip())
        return f"@@INLINEMATH{len(inline_maths) - 1}@@"

    text = re.sub(r"(?<!\$)\$(?!\s)([^$\n]+?)(?<!\s)\$(?!\$)", _stash_inline, text)

    for idx, val in enumerate(code_slots):
        text = text.replace(f"@@CODESLOT{idx}@@", val)
    return text, math_blocks, inline_maths


def _build_typst_document(md_path: Path, short_title: str, doc_kind: str) -> str:
    raw = md_path.read_text(encoding="utf-8")
    preprocessed, math_blocks, inline_maths = _stash_math_before_markdown(raw)

    md = MarkdownIt("commonmark", {"html": True, "typographer": False}).enable("table")
    tokens = md.parse(preprocessed)

    known_labels: set[str] = set()
    max_ref = 0
    i = 0
    while i < len(tokens):
        tk = tokens[i]
        if tk.type == "heading_open":
            lbl = _heading_label(_tokens_plain_text(tokens[i + 1].children, inline_maths))
            if lbl:
                known_labels.add(lbl)
                if lbl == "references":
                    j = i + 3
                    while j < len(tokens) and tokens[j].type != "heading_open":
                        if tokens[j].type == "list_item_open" and tokens[j].level <= 1:
                            max_ref += 1
                        j += 1
        elif tk.type == "blockquote_open":
            j = i + 1
            btxt = ""
            while j < len(tokens) and tokens[j].type != "blockquote_close":
                if tokens[j].type == "inline":
                    btxt += _tokens_plain_text(tokens[j].children, inline_maths)
                j += 1
            if fm := re.match(r"^\s*Figure\s+(\d+)\b", btxt):
                known_labels.add(f"fig-{fm.group(1)}")
        elif tk.type == "paragraph_open":
            ptxt = _tokens_plain_text(tokens[i + 1].children, inline_maths)
            if tm := re.match(r"^\s*Table\s+(\d+)\s*\|", ptxt):
                known_labels.add(f"table-{tm.group(1)}")
        i += 1
    for rk in range(1, max_ref + 1):
        known_labels.add(f"ref-{rk}")

    title_str = ""
    author_name = r"João Rocha-Gomes, MD, MSc#super[1,\*]"
    affils: list[str] = []
    corresp = "jngomes@med.up.pt"
    orcid = ""
    meta_line = ""
    body_blocks: list[str] = []
    abstract_blocks: list[str] = []
    disclaimer_text = ""

    in_abstract = False
    in_references = False
    ref_idx = 0
    seen_title = False
    seen_abstract = False

    def _collect_list(start_idx: int, ordered: bool) -> tuple[str, int]:
        nonlocal ref_idx
        items_out: list[str] = []
        k = start_idx + 1
        while k < len(tokens):
            if tokens[k].type == ("ordered_list_close" if ordered else "bullet_list_close"):
                return "\n".join(items_out), k
            if tokens[k].type == "list_item_open":
                k += 1
                sub_parts: list[str] = []
                while k < len(tokens) and tokens[k].type != "list_item_close":
                    if tokens[k].type == "paragraph_open":
                        sub_parts.append(
                            _render_inline_tokens(
                                tokens[k + 1].children,
                                inline_maths,
                                known_labels,
                                max_ref,
                                link_xrefs=(not in_references),
                            )
                        )
                        k += 3
                    elif tokens[k].type in {"bullet_list_open", "ordered_list_open"}:
                        nested, nk = _collect_list(k, tokens[k].type == "ordered_list_open")
                        sub_parts.append(nested)
                        k = nk + 1
                    else:
                        k += 1
                item_body = "\n".join(sub_parts)
                if in_references:
                    ref_idx += 1
                    items_out.append(
                        f'#par(hanging-indent: 1.6em, first-line-indent: 0em, spacing: 0.52em, leading: 0.48em)[#text(size: 9.1pt)[#box[#text(weight: "semibold")[\\[{ref_idx}\\]]] <ref-{ref_idx}> #h(0.3em) {item_body}]]'
                    )
                else:
                    indent = "  " if tokens[start_idx].level > 0 else ""
                    marker = "+" if ordered else "-"
                    items_out.append(f"{indent}{marker} {item_body}")
            k += 1
        return "\n".join(items_out), k

    i = 0
    while i < len(tokens):
        tk = tokens[i]
        if tk.type == "hr":
            i += 1
            continue

        if tk.type == "html_block" and 'class="author-header"' in tk.content:
            author_name, affils, corresp, orcid, meta_line = _parse_author_block(tk.content)
            i += 1
            continue

        if tk.type == "heading_open":
            lvl = int(tk.tag[1])
            inline_tok = tokens[i + 1]
            plain = _tokens_plain_text(inline_tok.children, inline_maths)
            if lvl == 1 and not seen_title:
                title_str = _render_inline_tokens(inline_tok.children, inline_maths, link_xrefs=False)
                seen_title = True
                i += 3
                continue
            in_abstract = plain.strip().lower().startswith("abstract")
            if in_abstract:
                seen_abstract = True
                i += 3
                continue
            in_references = plain.strip().lower().startswith("references")
            typ_lvl = lvl - 1
            lbl = _heading_label(plain)
            heading_txt = _render_inline_tokens(inline_tok.children, inline_maths, known_labels, max_ref, link_xrefs=False)
            if lbl:
                body_blocks.append(f"#heading(level: {typ_lvl}, numbering: none)[{heading_txt}] <{lbl}>")
            else:
                body_blocks.append(f"#heading(level: {typ_lvl}, numbering: none)[{heading_txt}]")
            i += 3
            continue

        if (
            tk.type == "paragraph_open"
            and tokens[i + 1].children
            and any(c.type == "image" for c in tokens[i + 1].children)
        ):
            img_tok = next(c for c in tokens[i + 1].children if c.type == "image")
            src_rel = dict(img_tok.attrs or {}).get("src", "")
            img_abs = (md_path.parent / src_rel).resolve()
            pdf_alt = img_abs.with_suffix(".pdf")
            chosen = pdf_alt if pdf_alt.exists() else img_abs
            chosen_rel = chosen.relative_to(ROOT).as_posix()

            cap_text = ""
            fig_lbl = None
            nxt = i + 3
            if nxt < len(tokens) and tokens[nxt].type == "blockquote_open":
                j = nxt + 1
                cap_parts: list[str] = []
                while j < len(tokens) and tokens[j].type != "blockquote_close":
                    if tokens[j].type == "inline":
                        plain_cap = _tokens_plain_text(tokens[j].children, inline_maths)
                        if fm := re.match(r"^\s*Figure\s+(\d+)\b", plain_cap):
                            fig_lbl = f"fig-{fm.group(1)}"
                        cap_parts.append(
                            _render_inline_tokens(tokens[j].children, inline_maths, known_labels, max_ref, link_xrefs=True)
                        )
                    j += 1
                cap_text = " ".join(cap_parts)
                i = j + 1
            else:
                i += 3

            placement = "auto" if doc_kind == "Preprint" else "none"
            lbl_suffix = f" <{fig_lbl}>" if fig_lbl else ""
            body_blocks.append(
                f'#figure(\n  placement: {placement},\n  supplement: none,\n  caption: [#align(left)[#text(size: 8.6pt)[{cap_text}]]],\n)[#image("{chosen_rel}", width: 100%)]{lbl_suffix}'
            )
            continue

        if tk.type == "blockquote_open":
            j = i + 1
            parts: list[str] = []
            while j < len(tokens) and tokens[j].type != "blockquote_close":
                if tokens[j].type == "inline":
                    parts.append(_render_inline_tokens(tokens[j].children, inline_maths, known_labels, max_ref))
                j += 1
            txt = " ".join(parts)
            if not seen_abstract:
                disclaimer_text = txt
            else:
                body_blocks.append(
                    f'#block(inset: 7pt, stroke: 0.5pt + rgb("#9CA3AF"), radius: 2pt, fill: rgb("#F9FAFB"))[#text(size: 8.6pt)[{txt}]]'
                )
            i = j + 1
            continue

        if tk.type == "paragraph_open":
            raw_content = tokens[i + 1].content.strip()
            if bm := re.fullmatch(r"@@MATHBLOCK(\d+)@@", raw_content):
                body_blocks.append(_tex_block_to_typst(math_blocks[int(bm.group(1))]))
                i += 3
                continue

            ptxt = _tokens_plain_text(tokens[i + 1].children, inline_maths)
            rendered = _render_inline_tokens(tokens[i + 1].children, inline_maths, known_labels, max_ref, link_xrefs=True)

            if tm := re.match(r"^\s*Table\s+(\d+)\s*\|", ptxt):
                tbl_lbl = f"table-{tm.group(1)}"
                cap_rendered = _render_inline_tokens(tokens[i + 1].children, inline_maths, known_labels, max_ref, link_xrefs=False)
                if i + 3 < len(tokens) and tokens[i + 3].type == "table_open":
                    tbl_typ, end_tbl = _render_table_tokens(
                        tokens, i + 3, inline_maths, known_labels, max_ref, caption=cap_rendered, label=tbl_lbl
                    )
                    body_blocks.append(tbl_typ)
                    i = end_tbl + 1
                    continue

            if in_abstract:
                abstract_blocks.append(rendered)
            else:
                body_blocks.append(rendered)
            i += 3
            continue

        if tk.type in {"bullet_list_open", "ordered_list_open"}:
            lst, end_l = _collect_list(i, tk.type == "ordered_list_open")
            body_blocks.append(lst)
            i = end_l + 1
            continue

        if tk.type == "table_open":
            tbl_typ, end_tbl = _render_table_tokens(tokens, i, inline_maths, known_labels, max_ref)
            body_blocks.append(tbl_typ)
            i = end_tbl + 1
            continue

        i += 1

    affil_typ = "\n".join(f"#par(spacing: 0.28em)[#text(size: 8.5pt)[{a}]]" for a in affils)
    meta_typ = f'\n#text(size: 7.9pt, fill: rgb("#4B5563"))[{_escape_typst(meta_line)}]' if meta_line else ""
    abstract_typ = ""
    if abstract_blocks:
        abs_inner = "\n\n".join(abstract_blocks)
        abstract_typ = f"""
#v(0.5em)
#pad(x: 0.22in)[
  #line(length: 100%, stroke: 0.5pt + black)
  #v(0.25em)
  #align(center)[#text(weight: "bold", size: 9.8pt)[Abstract]]
  #v(0.15em)
  #text(size: 9.2pt)[{abs_inner}] <abstract>
  #v(0.25em)
  #line(length: 100%, stroke: 0.5pt + black)
]
"""
    disclaimer_typ = ""
    if disclaimer_text:
        disclaimer_typ = f"""
#v(0.4em)
#pad(x: 0.22in)[
  #block(width: 100%, inset: 6.5pt, stroke: 0.45pt + rgb("#9CA3AF"), fill: rgb("#FAFAFA"))[
    #text(size: 8.2pt, fill: rgb("#374151"))[{disclaimer_text}]
  ]
]
"""

    short_esc = _escape_typst(short_title)
    kind_esc = _escape_typst(doc_kind)
    corresp_esc = _escape_typst(corresp)
    orcid_typ = f' · ORCID: #link("https://orcid.org/{orcid}")[{_escape_typst(orcid)}]' if orcid else ""
    preamble = f"""
#set page(
  paper: "us-letter",
  margin: (top: 0.78in, bottom: 0.68in, left: 0.72in, right: 0.72in),
  header: context {{
    if counter(page).get().first() == 1 {{
      grid(
        columns: (1fr, auto),
        [#text(size: 7.8pt, tracking: 0.08em, fill: rgb("#374151"))[#smallcaps[{kind_esc}]]],
        [#text(size: 8.2pt, style: "italic", fill: rgb("#374151"))[December 2026]],
      )
      v(-0.45em)
      line(length: 100%, stroke: 0.45pt + rgb("#4B5563"))
    }} else {{
      align(center)[#text(size: 8.2pt, style: "italic", fill: rgb("#374151"))[{short_esc}]]
      v(-0.45em)
      line(length: 100%, stroke: 0.4pt + rgb("#9CA3AF"))
    }}
  }},
  footer: context {{
    align(right)[#text(size: 8.8pt, fill: rgb("#374151"))[#counter(page).display()]]
  }},
)

#set text(
  font: "New Computer Modern",
  size: 10pt,
  lang: "en",
  fill: rgb("#111111"),
)
#show math.equation: set text(font: "New Computer Modern Math")
#show raw: set text(font: "New Computer Modern Mono", size: 8.6pt)
#show link: set text(fill: rgb("#143866"))
#set par(justify: true, leading: 0.56em, spacing: 0.80em)
#show list: set par(justify: false)
#show enum: set par(justify: false)
#show table: set par(justify: false, leading: 0.44em)

#show heading.where(level: 1): it => {{
  v(0.95em, weak: true)
  block(sticky: true, below: 0.55em)[#text(size: 11.8pt, weight: "bold")[#it.body]]
}}
#show heading.where(level: 2): it => {{
  v(0.80em, weak: true)
  block(sticky: true, below: 0.45em)[#text(size: 10.4pt, weight: "bold")[#it.body]]
}}
#set figure.caption(separator: [ ])

#text(size: 15.8pt, weight: "bold", hyphenate: false)[#par(leading: 0.42em)[{title_str}]]
#v(0.45em)
#text(size: 10.4pt, weight: "bold")[{author_name}]
#v(0.25em)
{affil_typ}
#par(spacing: 0.30em)[#text(size: 8.5pt, style: "italic")[#super[\\*]Correspondence: #link("mailto:{corresp}")[{corresp_esc}]{orcid_typ}]]{meta_typ}
{abstract_typ}
{disclaimer_typ}
#v(0.4em)
"""
    return preamble + "\n\n" + "\n\n".join(body_blocks) + "\n"


def _render_table_tokens(
    tokens: list,
    start_idx: int,
    inline_maths: list[str],
    known_labels: set[str],
    max_ref: int,
    caption: str | None = None,
    label: str | None = None,
) -> tuple[str, int]:
    """Convert markdown-it table tokens into a crisp booktabs Typst table."""
    aligns: list[str] = []
    headers: list[str] = []
    rows: list[list[str]] = []
    in_head = False
    cur_row: list[str] = []
    i = start_idx + 1
    while i < len(tokens) and tokens[i].type != "table_close":
        tk = tokens[i]
        if tk.type == "thead_open":
            in_head = True
        elif tk.type == "thead_close":
            in_head = False
        elif tk.type == "tr_open":
            cur_row = []
        elif tk.type == "tr_close":
            if in_head:
                headers = cur_row
            else:
                rows.append(cur_row)
        elif tk.type in {"th_open", "td_open"}:
            if in_head:
                style = dict(tk.attrs or {}).get("style", "")
                aligns.append("right" if "right" in style else "left")
            cell_txt = _render_inline_tokens(tokens[i + 1].children, inline_maths, known_labels, max_ref, link_xrefs=True)
            cur_row.append(cell_txt)
            i += 2
        i += 1

    ncols = len(headers)
    if ncols == 8 and "95% CI" in " ".join(headers):
        col_spec = "(1.55fr, auto, auto, auto, auto, 1.08fr, 1.08fr, 1.08fr)"
    elif ncols > 7:
        col_spec = "(" + ", ".join(["1.45fr"] + ["1fr"] * (ncols - 1)) + ")"
    elif ncols == 5 and len(rows) > 15:
        col_spec = "(auto, 1.55fr, auto, auto, 1.25fr)"
    else:
        col_spec = "(" + ", ".join(["auto" if c == 0 else "1fr" if ncols <= 6 else "auto" for c in range(ncols)]) + ")"

    align_spec = "(" + ", ".join(aligns or ["left"] * ncols) + ")"
    fsize = "6.8pt" if ncols >= 8 else "7.5pt"

    hdr_cells = ", ".join(f"[#strong[{h}]]" for h in headers)
    body_cells = ",\n    ".join(", ".join(f"[{c}]" for c in r) for r in rows)

    cap_line = ""
    if caption:
        lbl_part = f" <{label}>" if label else ""
        cap_line = f'#block(sticky: true, below: 0.35em)[#text(size: 8.4pt)[{caption}]{lbl_part}]\n'

    tbl_code = (
        f"#text(size: {fsize}, hyphenate: false)[\n"
        f"  #table(\n"
        f"    columns: {col_spec},\n"
        f"    align: {align_spec},\n"
        f"    stroke: none,\n"
        f"    inset: (x: 3.5pt, y: 2.8pt),\n"
        f"    table.hline(stroke: 0.9pt + black),\n"
        f"    table.header({hdr_cells}),\n"
        f"    table.hline(stroke: 0.5pt + rgb(\"#374151\")),\n"
        f"    {body_cells},\n"
        f"    table.hline(stroke: 0.9pt + black),\n"
        f"  )\n"
        f"]"
    )
    if len(rows) <= 15:
        return f"#block(breakable: false, above: 0.7em, below: 0.7em)[\n{cap_line}{tbl_code}\n]", i
    return f"{cap_line}{tbl_code}", i


def audit_pdf(pdf_path: Path) -> tuple[int, int, int, int]:
    reader = PdfReader(str(pdf_path))
    n_pages = len(reader.pages)
    raw = pdf_path.read_bytes()
    t3 = len(re.findall(rb"/Subtype\s*/Type3\b", raw))
    pg = len(re.findall(rb"PGothic", raw))
    full_txt = "\n".join((p.extract_text() or "") for p in reader.pages)
    text_em = full_txt.count("\u2014")
    tex_leaks = re.findall(r"\\(?:hat|bar|mathrm|text|sigma|Delta|max|frac)", full_txt)
    assert not tex_leaks, f"Raw TeX leak in {pdf_path.name}: {tex_leaks}"
    return n_pages, t3, pg, text_em


def main() -> None:
    for src_md, dst_pdf, short_title, doc_kind in TARGETS:
        assert src_md.exists(), f"Missing markdown source: {src_md}"
        typ_src = _build_typst_document(src_md, short_title, doc_kind)
        assert "\u2014" not in typ_src, f"Unexpected U+2014 character in generated source for {src_md.name}"
        assert "@@INLINEMATH" not in typ_src and "@@MATHBLOCK" not in typ_src, (
            f"Unresolved math stash slot in {src_md.name}"
        )
        pdf_bytes = typst.compile(typ_src.encode("utf-8"), root=str(ROOT))
        dst_pdf.write_bytes(pdf_bytes)
        n_pages, t3, pg, text_em = audit_pdf(dst_pdf)
        mb = len(pdf_bytes) / (1024.0 * 1024.0)
        print(f"[PDF OK] {dst_pdf.name}: pages={n_pages}, size={mb:.2f} MB, Type3={t3}, PGothic={pg}, EM={text_em}")
        assert t3 == 0 and pg == 0, f"Font issue in {dst_pdf}: Type3={t3}, PGothic={pg}"
        assert text_em == 0, f"Unexpected U+2014 character inside PDF text of {dst_pdf}: {text_em}"
        assert mb < 20.0, f"PDF exceeds 20 MB limit: {dst_pdf} ({mb:.2f} MB)"


if __name__ == "__main__":
    main()
