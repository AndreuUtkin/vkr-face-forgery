"""Дописывает в отчёт «Приложение А — основные листинги кода» (идемпотентно).

    python scripts/append_code_report.py ОТЧЁТ_практика_НИР_Уткин.md
"""
from __future__ import annotations

import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MARK = "## Приложение А — основные листинги кода"

FILES = [
    "scripts/build_dataset.py",
    "scripts/harmonize.py",
    "scripts/fetch_crossgen.py",
    "scripts/build_xgen2.py",
    "scripts/freq2.py",
    "scripts/train_manifest.py",
    "scripts/train_multi.py",
    "scripts/eval_multi.py",
    "scripts/run_logo.py",
    "scripts/eval_protocol.py",
    "scripts/check_xgen2.py",
    "scripts/make_smoke_data.py",
    "scripts/make_logo_fig.py",
]

LANG = {".py": "python", ".sh": "bash", ".yaml": "yaml"}


def main():
    path = sys.argv[1]
    text = open(path, encoding="utf-8").read()
    if MARK in text:
        text = text.split(MARK)[0].rstrip() + "\n"
    if "Приложение А" not in text.split("## Содержание")[1].split("## 1.")[0]:
        text = text.replace("5. Список литературы\n",
                            "5. Список литературы\n\nПриложение А. Основные листинги кода\n", 1)
    parts = [text, "\n---\n\n", MARK, "\n\n",
             "Ниже приведены основные листинги кода, реализующие сборку данных, гармонизацию, "
             "семантическую и частотную ветви, мультиклассовый open-set детектор, протокол "
             "leave-one-generator-out и честную оценку. Полный код проекта доступен в репозитории "
             "https://github.com/AndreuUtkin/vkr-face-forgery.\n\n"]
    for rel in FILES:
        p = os.path.join(ROOT, rel)
        if not os.path.exists(p):
            print("нет файла:", rel)
            continue
        code = open(p, encoding="utf-8", errors="replace").read().rstrip()
        lang = LANG.get(os.path.splitext(rel)[1], "text")
        parts.append(f"### `{rel}`\n\n```{lang}\n{code}\n```\n\n")
    open(path, "w", encoding="utf-8").write("".join(parts))
    print(f"код добавлен в {path} ({len(FILES)} файлов)")


if __name__ == "__main__":
    main()
