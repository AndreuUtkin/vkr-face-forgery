"""Конвертер Markdown -> DOCX (python-docx) для отчёта с рисунками, таблицами и формулами.

Поддерживает: заголовки #..####, абзацы, списки (-, 1.), таблицы (|..|),
изображения ![alt](path), **жирный**, > цитаты, --- разделители,
формулы LaTeX: инлайн $...$ и выносные $$...$$ (конвертируются в нативные
формулы Word OMML через latex2mathml + MML2OMML.XSL).

    python scripts/md_to_docx.py ОТЧЁТ_предварительный.md ОТЧЁТ_предварительный.docx
"""
from __future__ import annotations

import os
import re
import sys

from docx import Document
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.shared import Cm, Pt, RGBColor


# --------------------------- формулы LaTeX -> OMML ---------------------------
def _find_xsl():
    cands = [
        r"C:\Program Files\Microsoft Office\Office14\MML2OMML.XSL",
        r"C:\Program Files\Microsoft Office\root\Office16\MML2OMML.XSL",
        r"C:\Program Files (x86)\Microsoft Office\root\Office16\MML2OMML.XSL",
        r"C:\Program Files\Microsoft Office\Office15\MML2OMML.XSL",
        r"C:\Program Files (x86)\Microsoft Office\Office14\MML2OMML.XSL",
        "/usr/share/libreoffice/share/xslt_mathml2omml/MML2OMML.XSL",
        "/usr/lib/libreoffice/share/xslt_mathml2omml/MML2OMML.XSL",
    ]
    for c in cands:
        if os.path.exists(c):
            return c
    return None


_XSLT = None


def _init_xslt():
    global _XSLT
    if _XSLT is not None:
        return
    path = _find_xsl()
    if not path:
        print("math: MML2OMML.XSL не найден — формулы будут как текст")
        return
    try:
        from lxml import etree
        _XSLT = etree.XSLT(etree.parse(path))
    except Exception as e:  # noqa: BLE001
        print("math: XSLT init failed:", e)


def latex_omml(latex: str):
    """LaTeX -> элемент m:oMath (OMML) для Word, либо None при ошибке."""
    _init_xslt()
    if _XSLT is None:
        return None
    try:
        from latex2mathml.converter import convert as l2m
        from lxml import etree
        ml = l2m(latex.strip())
        root = _XSLT(etree.fromstring(ml.encode("utf-8"))).getroot()
        return root
    except Exception as e:  # noqa: BLE001
        print("math warn:", repr(latex[:60]), "->", e)
        return None


def add_display_math(doc, latex: str):
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_before = Pt(4)
    p.paragraph_format.space_after = Pt(4)
    el = latex_omml(latex)
    if el is not None:
        p._p.append(el)
    else:
        r = p.add_run(latex)
        r.italic = True
    return p


# --------------------------- текст/форматирование ---------------------------
def add_runs(par, text: str):
    """Разбирает **жирный** и инлайн-формулы $...$ внутри строки."""
    text = re.sub(r"`([^`]+)`", r"\1", text)  # убрать code-тики
    pieces = re.split(r"(?<!\\)\$([^$]+)\$", text)
    for j, piece in enumerate(pieces):
        if piece == "":
            continue
        if j % 2 == 1:  # инлайн-формула
            el = latex_omml(piece)
            if el is not None:
                par._p.append(el)
            else:
                r = par.add_run(piece)
                r.italic = True
            continue
        for i, part in enumerate(re.split(r"\*\*", piece)):
            if part == "":
                continue
            r = par.add_run(part)
            r.bold = (i % 2 == 1)


def flush_table(doc, rows):
    if not rows:
        return
    ncol = max(len(r) for r in rows)
    t = doc.add_table(rows=0, cols=ncol)
    t.style = "Table Grid"
    for ri, row in enumerate(rows):
        cells = t.add_row().cells
        for ci in range(ncol):
            txt = row[ci] if ci < len(row) else ""
            cells[ci].text = ""
            p = cells[ci].paragraphs[0]
            add_runs(p, txt)
            for r in p.runs:
                r.font.size = Pt(9)
                if ri == 0:
                    r.bold = True
    doc.add_paragraph()


def main():
    src, dst = sys.argv[1], sys.argv[2]
    base = os.path.dirname(os.path.abspath(src)) or "."
    lines = open(src, encoding="utf-8").read().split("\n")

    doc = Document()
    style = doc.styles["Normal"]
    style.font.name = "Times New Roman"
    style.font.size = Pt(12)
    for s in doc.sections:
        s.left_margin = s.right_margin = Cm(2.5)

    i = 0
    tbl = []
    first_title_done = False
    code_buf = []
    in_code = False
    while i < len(lines):
        ln = lines[i].rstrip()

        # блоки кода ```
        if ln.strip().startswith("```"):
            if in_code:
                p = doc.add_paragraph()
                p.paragraph_format.space_after = Pt(2)
                for j, cl in enumerate(code_buf):
                    r = p.add_run()
                    if j:
                        r.add_break()
                    r.add_text(cl)
                    r.font.name = "Consolas"; r.font.size = Pt(8)
                code_buf = []; in_code = False
            else:
                in_code = True
            i += 1
            continue
        if in_code:
            code_buf.append(ln)
            i += 1
            continue

        # выносная формула $$ ... $$ (в т.ч. многострочная)
        if ln.strip().startswith("$$"):
            rest = ln.strip()[2:]
            if rest.rstrip().endswith("$$"):
                formula = rest.rstrip()[:-2]
                i += 1
            else:
                buf = [rest]
                i += 1
                while i < len(lines) and not lines[i].strip().rstrip().endswith("$$"):
                    buf.append(lines[i].strip())
                    i += 1
                if i < len(lines):
                    last = lines[i].strip().rstrip()
                    buf.append(last[:-2] if last.endswith("$$") else last)
                    i += 1
                formula = " ".join(x for x in buf if x)
            add_display_math(doc, formula)
            continue

        # таблица
        if ln.startswith("|"):
            cells = [c.strip() for c in ln.strip("|").split("|")]
            if all(re.fullmatch(r":?-{2,}:?", c or "-") for c in cells):
                i += 1
                continue
            tbl.append(cells)
            i += 1
            continue
        else:
            if tbl:
                flush_table(doc, tbl)
                tbl = []

        if not ln.strip():
            i += 1
            continue

        # изображение
        m = re.match(r"!\[([^\]]*)\]\(([^)]+)\)", ln.strip())
        if m:
            path = os.path.join(base, m.group(2))
            if os.path.exists(path):
                p = doc.add_paragraph()
                p.alignment = WD_ALIGN_PARAGRAPH.CENTER
                p.add_run().add_picture(path, width=Cm(14))
                c = doc.add_paragraph()
                c.alignment = WD_ALIGN_PARAGRAPH.CENTER
                rr = c.add_run(m.group(1))
                rr.italic = True; rr.font.size = Pt(10)
            else:
                doc.add_paragraph(f"[нет файла: {m.group(2)}]")
            i += 1
            continue

        # заголовки
        hm = re.match(r"^(#{1,4})\s+(.*)$", ln)
        if hm:
            lvl = len(hm.group(1))
            h = doc.add_heading(level=min(lvl, 4))
            add_runs(h, hm.group(2))
            if lvl == 1 and not first_title_done:
                h.alignment = WD_ALIGN_PARAGRAPH.CENTER
                first_title_done = True
            i += 1
            continue

        if ln.strip() in ("---", "***", "___"):
            i += 1
            continue

        # цитата
        if ln.strip().startswith(">"):
            p = doc.add_paragraph()
            add_runs(p, ln.strip().lstrip("> ").strip())
            p.paragraph_format.left_indent = Cm(0.8)
            for r in p.runs:
                r.italic = True; r.font.color.rgb = RGBColor(0x55, 0x55, 0x55)
            i += 1
            continue

        # списки
        bm = re.match(r"^\s*[-*]\s+(.*)$", ln)
        om = re.match(r"^\s*\d+\.\s+(.*)$", ln)
        if bm:
            p = doc.add_paragraph(style="List Bullet"); add_runs(p, bm.group(1)); i += 1; continue
        if om:
            p = doc.add_paragraph(style="List Number"); add_runs(p, om.group(1)); i += 1; continue

        # обычный абзац
        p = doc.add_paragraph(); add_runs(p, ln.strip()); i += 1

    if tbl:
        flush_table(doc, tbl)

    doc.save(dst)
    print("готово ->", dst, f"({os.path.getsize(dst)/1024:.0f} КБ)")


if __name__ == "__main__":
    main()
