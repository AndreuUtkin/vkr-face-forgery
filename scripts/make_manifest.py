"""Сборка воспроизводимого рабочего набора для обучения (под ограничения Colab).

Идея: не качать весь OmniFake (1,24 ТБ), а собрать детерминированное подмножество:
  - fake: отдельные самодостаточные zip-генераторы OmniFake И/ИЛИ лёгкие HF-датасеты;
  - real: из лёгкого HF-датасета (OmniFake real/val — разрезанные архивы, брать нельзя).

Примеры:
  # посмотреть план и объём, ничего не качая
  python scripts/make_manifest.py --dry-run --generators ADM DDPM GLIDE Midjourney_V_4 \
      --num_per_gen 5000 --num_real 20000 --real_source hemg

  # реально скачать и собрать
  python scripts/make_manifest.py --execute --generators ADM DDPM --num_per_gen 3000 \
      --num_real 12000 --real_source hemg --out_dir /content/work

  # список генераторов OmniFake и их размеров
  python scripts/make_manifest.py --list
"""
from __future__ import annotations

import argparse
import csv
import glob
import json
import os
import random
import re
import shutil
import sys
import urllib.request
import zipfile

HF_API = "https://huggingface.co/api/datasets"
OMNIFAKE_REPO = "MoeNew/OmniFake"
CACHE = "/tmp/opencode/hf_tree"
IMG_EXT = (".jpg", ".jpeg", ".png", ".webp", ".bmp")

# размеры (ГБ) лёгких real/fake-источников — примерно
LIGHT_SIZES_GB = {
    "hemg": 1.9,          # Hemg/AI-Generated-vs-Real-Images-Datasets (~120k)
    "forensynths": 4.0,   # juhi-neeved/forensynths-faces (лица, 20 GAN)
}


def _http_json(url: str, cache_path: str | None = None):
    if cache_path and os.path.exists(cache_path):
        with open(cache_path, "r", encoding="utf-8") as f:
            return json.load(f)
    req = urllib.request.Request(url, headers={"User-Agent": "vkr-manifest/1.0"})
    with urllib.request.urlopen(req, timeout=60) as r:
        data = json.loads(r.read().decode("utf-8"))
    if cache_path:
        os.makedirs(os.path.dirname(cache_path), exist_ok=True)
        with open(cache_path, "w", encoding="utf-8") as f:
            json.dump(data, f)
    return data


def omnifake_inventory():
    """-> dict[gen] = {'zip': bytes, 'single': bool}; плюс set split-генераторов."""
    url = f"{HF_API}/{OMNIFAKE_REPO}/tree/main/data?recursive=true"
    tree = _http_json(url, os.path.join(CACHE, "omnifake_data.json"))
    files = {e["path"]: int(e.get("size", 0)) for e in tree if e.get("type") == "file"}
    split = set()
    for p in files:
        m = re.match(r"data/(.+?)\.z\d+$", p)
        if m:
            split.add(m.group(1))
    gens = {}
    for p, sz in files.items():
        m = re.match(r"data/(.+)\.zip$", p)
        if m:
            g = m.group(1)
            gens[g] = {"zip": sz, "single": g not in split}
    return gens, split


def cmd_list():
    gens, _ = omnifake_inventory()
    single = sorted((g for g, v in gens.items() if v["single"] and g not in ("real", "val")),
                    key=lambda g: gens[g]["zip"])
    print(f"OmniFake: самодостаточные (одиночный zip) генераторы: {len(single)}")
    for g in single:
        print(f"  {gens[g]['zip']/1e9:6.2f} GB  {g}")
    print("\nРазрезанные (НЕ брать целиком): real, val и крупные генераторы.")
    return single


def build_plan(args):
    gens, _ = omnifake_inventory()
    plan = {"fake": [], "gib": 0.0, "skipped": []}
    budget = args.max_gb

    if args.fake_source == "omnifake":
        for g in args.generators:
            info = gens.get(g)
            if info is None:
                plan["skipped"].append((g, "нет такого генератора"))
                continue
            if not info["single"]:
                plan["skipped"].append((g, "разрезанный архив (all-or-nothing)"))
                continue
            gb = info["zip"] / 1e9
            if plan["gib"] + gb > budget:
                plan["skipped"].append((g, f"не влезает (лимит {budget} ГБ)"))
                continue
            plan["fake"].append(g)
            plan["gib"] += gb
    else:
        plan["gib"] += LIGHT_SIZES_GB.get(args.fake_source, 0.0)

    if args.real_source != "none":
        plan["gib"] += LIGHT_SIZES_GB.get(args.real_source, 0.0)
    return plan


def _extract_images(zip_path: str, dst: str) -> list[str]:
    """Распаковать zip и вернуть список путей к изображениям."""
    with zipfile.ZipFile(zip_path) as z:
        z.extractall(dst)
    return sorted(p for p in glob.glob(os.path.join(dst, "**", "*"), recursive=True)
                  if p.lower().endswith(IMG_EXT))


def _save_stream_images(repo: str, label_field: str, want_label, n: int, dst: str,
                        seed: int, class_field: str | None = None,
                        only_classes=None) -> list[tuple[str, str]]:
    """Стримит HF-датасет, сохраняет n картинок нужного класса. -> [(path, class_name)]."""
    from datasets import load_dataset

    os.makedirs(dst, exist_ok=True)
    ds = load_dataset(repo, split="train", streaming=True)
    ds = ds.shuffle(seed=seed, buffer_size=2000)
    out, i = [], 0
    for row in ds:
        cls = row.get(class_field) if class_field else ""
        if only_classes and cls not in only_classes:
            continue
        if class_field and cls == "real":
            lab = 0
        else:
            lab = row[label_field]
        if lab != want_label:
            continue
        img = row["image"].convert("RGB")
        name = f"{i:07d}.jpg"
        p = os.path.join(dst, name)
        img.save(p, quality=92)
        out.append((p, str(cls)))
        i += 1
        if i >= n:
            break
    return out


def execute(args):
    rng = random.Random(args.seed)
    data_dir = os.path.join(args.out_dir, "data")
    arch_dir = os.path.join(args.out_dir, "archives")
    os.makedirs(data_dir, exist_ok=True)

    rows = []  # (relpath, label, source, generator)

    # ---- FAKE ----
    if args.fake_source == "omnifake":
        from huggingface_hub import hf_hub_download

        for g in args.generators:
            info = omnifake_inventory()[0].get(g)
            if not info or not info["single"]:
                continue
            print(f"[fake] скачиваю OmniFake/{g}.zip ...")
            z = hf_hub_download(OMNIFAKE_REPO, f"data/{g}.zip", repo_type="dataset",
                                local_dir=arch_dir)
            tmp = os.path.join(arch_dir, f"_x_{g}")
            imgs = _extract_images(z, tmp)
            rng.shuffle(imgs)
            picked = imgs[: args.num_per_gen]
            dst = os.path.join(data_dir, "fake", g)
            os.makedirs(dst, exist_ok=True)
            for j, src in enumerate(picked):
                rel = os.path.join("fake", g, f"{j:06d}{os.path.splitext(src)[1].lower()}")
                shutil.copy(src, os.path.join(data_dir, rel))
                rows.append((os.path.join("data", rel), 1, "omnifake", g))
            shutil.rmtree(tmp, ignore_errors=True)
            print(f"  -> {len(picked)} изображений из {g}")
            if not args.keep_archives:
                os.remove(z)

    elif args.fake_source == "hemg":
        print("[fake] стримлю Hemg (label 0=AiArtData)...")
        dst = os.path.join(data_dir, "fake", "hemg")
        got = _save_stream_images("Hemg/AI-Generated-vs-Real-Images-Datasets",
                                  "label", 0, args.num_per_gen * max(1, len(args.generators)),
                                  dst, args.seed)
        for p, _ in got:
            rows.append((os.path.join("data", "fake", "hemg", os.path.basename(p)), 1, "hemg", "hemg"))

    elif args.fake_source == "forensynths":
        print("[fake] стримлю forensynths-faces (лица, binary_label=1)...")
        dst = os.path.join(data_dir, "fake", "forensynths")
        got = _save_stream_images("juhi-neeved/forensynths-faces", "binary_label", 1,
                                  args.num_per_gen, dst, args.seed,
                                  class_field="class_name")
        for p, cls in got:
            rows.append((os.path.join("data", "fake", "forensynths", os.path.basename(p)), 1,
                         "forensynths", cls))

    # ---- REAL ----
    if args.real_source == "hemg":
        print("[real] стримлю Hemg (label 1=RealArt)...")
        dst = os.path.join(data_dir, "real")
        got = _save_stream_images("Hemg/AI-Generated-vs-Real-Images-Datasets",
                                  "label", 1, args.num_real, dst, args.seed)
        for p, _ in got:
            rows.append((os.path.join("data", "real", os.path.basename(p)), 0, "hemg", "real"))
    elif args.real_source == "forensynths":
        print("[real] стримлю forensynths-faces (real)...")
        dst = os.path.join(data_dir, "real")
        got = _save_stream_images("juhi-neeved/forensynths-faces", "binary_label", 0,
                                  args.num_real, dst, args.seed, class_field="class_name")
        for p, _ in got:
            rows.append((os.path.join("data", "real", os.path.basename(p)), 0, "forensynths", "real"))

    # ---- manifest ----
    man = os.path.join(args.out_dir, "manifest.csv")
    with open(man, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["path", "label", "source", "generator"])
        for r in rows:
            w.writerow(r)
    n_real = sum(1 for r in rows if r[1] == 0)
    n_fake = sum(1 for r in rows if r[1] == 1)
    print(f"\nГотово: real={n_real}, fake={n_fake}, всего={len(rows)}")
    print(f"Манифест: {man}")


def main():
    ap = argparse.ArgumentParser(description="Сборка рабочего набора под Colab")
    ap.add_argument("--out_dir", default="/content/work")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--max_gb", type=float, default=40.0)
    ap.add_argument("--num_per_gen", type=int, default=5000)
    ap.add_argument("--num_real", type=int, default=20000)
    ap.add_argument("--generators", nargs="*", default=["ADM", "DDPM", "GLIDE", "Midjourney_V_4"])
    ap.add_argument("--fake_source", choices=["omnifake", "hemg", "forensynths"], default="omnifake")
    ap.add_argument("--real_source", choices=["hemg", "forensynths", "none"], default="hemg")
    ap.add_argument("--keep_archives", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--execute", action="store_true")
    ap.add_argument("--list", action="store_true")
    args = ap.parse_args()

    if args.list:
        cmd_list()
        return

    plan = build_plan(args)
    print("=== ПЛАН РАБОЧЕГО НАБОРА ===")
    print(f"fake_source  : {args.fake_source}  ({args.num_per_gen} шт/генератор)")
    print(f"real_source  : {args.real_source}  ({args.num_real} шт)")
    if args.fake_source == "omnifake":
        print(f"генераторы   : {', '.join(plan['fake']) or '(пусто)'}")
    if plan["skipped"]:
        print("пропущено    :")
        for g, why in plan["skipped"]:
            print(f"   - {g}: {why}")
    print(f"ОЦЕНКА ОБЪЁМА: ~{plan['gib']:.1f} ГБ (лимит {args.max_gb} ГБ)")
    print("===========================")

    if not args.execute:
        print("Это dry-run. Для реальной сборки добавьте --execute.")
        return
    execute(args)


if __name__ == "__main__":
    main()
