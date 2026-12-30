"""Проверка собранного мульти-генераторного набора (data_xgen2): состав, утечки, конфаундеры.

  * число изображений по (split, generator) и (split, source);
  * дубликаты по md5 между split'ами (train∩val, train∩test, val∩test);
  * пересечение имён файлов между split'ами;
  * баланс источников реальных в train/val/test.

    python scripts/check_xgen2.py --root data_xgen2
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import os
from collections import Counter, defaultdict


def md5(path):
    h = hashlib.md5()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="data_xgen2")
    ap.add_argument("--max_hash", type=int, default=0, help="0 = все файлы")
    a = ap.parse_args()
    rows = list(csv.DictReader(open(os.path.join(a.root, "manifest.csv"), encoding="utf-8")))
    print(f"root={a.root}  rows={len(rows)}")
    print("\nсостав (split, generator):")
    for k, v in sorted(Counter((r["split"], r["generator"]) for r in rows).items()):
        print(f"  {k[0]:5s} {k[1]:10s} {v}")
    print("\nисточники реальных (split, source):")
    for k, v in sorted(Counter((r["split"], r["source"]) for r in rows if r["label"] == "0").items()):
        print(f"  {k[0]:5s} {k[1]:10s} {v}")
    print("\nисточники фейков (split, generator, source):")
    for k, v in sorted(Counter((r["split"], r["generator"], r["source"]) for r in rows if r["label"] == "1").items()):
        print(f"  {k[0]:5s} {k[1]:10s} {k[2]:10s} {v}")

    sel = rows if not a.max_hash else rows[:: max(1, len(rows) // a.max_hash)]
    by_hash = defaultdict(set)
    by_name = defaultdict(set)
    for r in sel:
        p = os.path.join(a.root, r["path"])
        if os.path.exists(p):
            by_hash[md5(p)].add(r["split"])
            by_name[os.path.basename(r["path"])].add(r["split"])
    cross_hash = [h for h, s in by_hash.items() if len(s) > 1]
    cross_name = [n for n, s in by_name.items() if len(s) > 1]
    print(f"\nmd5-дубликаты между split'ами: {len(cross_hash)} (проверено файлов: {len(sel)})")
    for h in cross_hash[:10]:
        print("   ", h, sorted(by_hash[h]))
    print(f"совпадения имён файлов между split'ами: {len(cross_name)}")
    for n in cross_name[:10]:
        print("   ", n, sorted(by_name[n]))


if __name__ == "__main__":
    main()
