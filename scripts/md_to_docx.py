"""Конвертер Markdown -> DOCX (python-docx) для отчёта с рисунками и таблицами.

Поддерживает: заголовки #..####, абзацы, списки (-, 1.), таблицы (|..|),
изображения ![alt](path), **жирный**, > цитаты, --- разделители.

    python scripts/md_to_docx.py ОТЧЁТ_предварительный.md ОТЧЁТ_предварительный.docx
"""
from __future__ import annotations

import os
import re
import sys

from docx import Document
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.shared import Cm, Pt, RGBColor


def add_runs(par, text: str):
    """Разбирает **жирный** внутри строки."""
    text = re.sub(r"`([^`]+)`", r"\1", text)  # убрать code-тики
    for i, part in enumerate(re.split(r"\*\*", text)):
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
