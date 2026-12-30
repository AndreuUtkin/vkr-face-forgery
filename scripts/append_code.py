"""Дописывает в отчёт раздел «Приложение А — исходный код» (идемпотентно).

    python scripts/append_code.py ОТЧЁТ_предварительный.md
"""
from __future__ import annotations

import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MARK = "## Приложение А — исходный код"

FILES = [
    "scripts/env.sh",
    "scripts/train_manifest.py",
    "scripts/train_local.py",
    "scripts/build_dataset.py",
    "scripts/check_leakage.py",
    "scripts/fetch_crossgen.py",
    "scripts/assemble_cross.py",
    "scripts/build_xgen.py",
    "scripts/build_xgen2.py",
    "scripts/train_multi.py",
    "scripts/eval_multi.py",
    "demo_local.py",
    "demo.py",
    "scripts/harmonize.py",
    "scripts/eval_protocol.py",
    "scripts/crossgen_eval.py",
    "scripts/crossreal_eval.py",
    "scripts/overfit_checks.py",
    "scripts/control_freq.py",
    "scripts/linear_probe.py",
    "scripts/train_bce.py",
    "scripts/train_freq2.py",
    "scripts/freq2.py",
    "scripts/stack_eval.py",
    "scripts/compute_cost.py",
    "scripts/make_figures.py",
    "scripts/make_arch.py",
    "scripts/live.sh",
    "scripts/stop.sh",
    "scripts/md_to_docx.py",
    "scripts/append_code.py",
]

LANG = {".py": "python", ".sh": "bash", ".yaml": "yaml", ".html": "html"}


def main():
    path = sys.argv[1]
    text = open(path, encoding="utf-8").read()
    if MARK in text:
        text = text.split(MARK)[0].rstrip() + "\n"
    parts = [text, "\n---\n\n", MARK, "\n\n",
             "Ниже приведён полный исходный код проекта (каркас `src/` и практические скрипты `scripts/`).\n\n"]
    for rel in FILES:
        p = os.path.join(ROOT, rel)
        if not os.path.exists(p):
            continue
        code = open(p, encoding="utf-8", errors="replace").read().rstrip()
        lang = LANG.get(os.path.splitext(rel)[1], "text")
        parts.append(f"### `{rel}`\n\n```{lang}\n{code}\n```\n\n")
    open(path, "w", encoding="utf-8").write("".join(parts))
    print(f"код добавлен в {path} ({len(FILES)} файлов)")


if __name__ == "__main__":
    main()
