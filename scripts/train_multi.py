"""Мультиклассовый детектор (CE по генераторам) + uniformity-лосс + опциональная частотная ветвь.

Скор «фейковости» = 1 − P(real) (семантика). При --freq 1 добавляется частотная ветвь
(FreqNet2: high-pass + log|DCT| + log|FFT| + радиальный профиль, BCE real/fake на том же
train-сплите). Ансамбль: z(sem) + ensemble_w * z(freq), z-нормировка по val.
Leave-one-family-out: held-out генератор только в test.

    python scripts/train_multi.py --root data_xgen2 --epochs 12 --uniformity 0.1 --name multi_fs
    python scripts/train_multi.py --root data_xgen2 --epochs 12 --uniformity 0.1 --freq 1 --name multi_fs_freq
"""
from __future__ import annotations

import argparse
import csv
import os
import sys
import time
from collections import Counter

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import timm
from PIL import Image
from torch.utils.data import DataLoader, Dataset

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import train_manifest as tm  # noqa: E402
from freq2 import FreqNet2  # noqa: E402


class MultiDataset(Dataset):
    def __init__(self, root, rows, g2id, image_size, train, freq_size=0):
        self.root = root; self.rows = rows; self.g2id = g2id
        self.freq_size = freq_size
        self.tf, _ = tm.build_transforms(image_size, image_size, train=train)

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        r = self.rows[i]
        im = Image.open(os.path.join(self.root, r["path"])).convert("RGB")
        out = {"x": self.tf(im), "cls": torch.tensor(self.g2id.get(r["generator"], -1)),
               "label": torch.tensor(int(r["label"])), "gen": r["generator"]}
        if self.freq_size:
            imf = im if im.size == (self.freq_size, self.freq_size) else \
                im.resize((self.freq_size, self.freq_size), Image.BICUBIC)
            out["raw"] = torch.from_numpy(np.array(imf)).permute(2, 0, 1).float() / 255.0
        return out


class MultiNet(nn.Module):
    def __init__(self, backbone, K, dropout=0.1, pretrained=True):
        super().__init__()
        self.backbone = timm.create_model(backbone, pretrained=pretrained, num_classes=0)
        self.head = nn.Linear(self.backbone.num_features, K)
        self.drop = nn.Dropout(dropout)

    def forward(self, x):
        f = self.backbone(x)
        return self.head(self.drop(f)), f


def uniformity(feat, t=2.0):
    z = F.normalize(feat, dim=1)
    sq = torch.pdist(z, p=2).pow(2)
    return torch.log(torch.exp(-t * sq).mean() + 1e-9)


def _z(x, mu, sd):
    return (x - mu) / (sd + 1e-8)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="data_xgen2")
    ap.add_argument("--out", default="runs/multi_fs")
    ap.add_argument("--backbone", default="convnext_tiny")
    ap.add_argument("--pretrained", type=int, default=1)
    ap.add_argument("--image_size", type=int, default=160)
    ap.add_argument("--epochs", type=int, default=12)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--lr", type=float, default=3e-5)
    ap.add_argument("--uniformity", type=float, default=0.1)
    ap.add_argument("--patience", type=int, default=5)
    ap.add_argument("--num_workers", type=int, default=2)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--freq", type=int, default=0, help="1 = добавить частотную ветвь")
    ap.add_argument("--freq_size", type=int, default=256)
    ap.add_argument("--freq_lr", type=float, default=3e-4)
    ap.add_argument("--freq_weight", type=float, default=1.0)
    ap.add_argument("--ensemble_w", type=float, default=1.0)
    a = ap.parse_args()

    torch.manual_seed(a.seed); np.random.seed(a.seed)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    os.makedirs(a.out, exist_ok=True)
    rows = list(csv.DictReader(open(f"{a.root}/manifest.csv", encoding="utf-8")))
    tr = [r for r in rows if r["split"] == "train"]
    va = [r for r in rows if r["split"] == "val"]
    te = [r for r in rows if r["split"] == "test"]
    gens = sorted({r["generator"] for r in tr})
    g2id = {g: i for i, g in enumerate(gens)}
    real_id = g2id["real"]
    use_freq = bool(a.freq)
    fsz = a.freq_size if use_freq else 0
    print("классы:", g2id, "| train", len(tr), "val", len(va), "test", len(te),
          "| freq:", "ON" if use_freq else "OFF")
    print("test generators:", Counter(r["generator"] for r in te))

    dl_tr = DataLoader(MultiDataset(a.root, tr, g2id, a.image_size, True, fsz), a.batch, shuffle=True,
                       num_workers=a.num_workers, drop_last=True)
    dl_va = DataLoader(MultiDataset(a.root, va, g2id, a.image_size, False, fsz), 32,
                       num_workers=a.num_workers)
    dl_te = DataLoader(MultiDataset(a.root, te, g2id, a.image_size, False, fsz), 32,
                       num_workers=a.num_workers)

    model = MultiNet(a.backbone, len(gens), pretrained=bool(a.pretrained)).to(dev)
    freq = FreqNet2(a.freq_size).to(dev) if use_freq else None
    pg = [{"params": model.parameters(), "lr": a.lr}]
    if freq is not None:
        pg.append({"params": freq.parameters(), "lr": a.freq_lr})
    opt = torch.optim.AdamW(pg, lr=a.lr, weight_decay=0.05)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=a.epochs)
    scaler = torch.cuda.amp.GradScaler(enabled=False)
    ce = nn.CrossEntropyLoss()
    bce = nn.BCEWithLogitsLoss()

    from sklearn.metrics import roc_auc_score

    @torch.no_grad()
    def infer(dl):
        model.eval()
        if freq is not None:
            freq.eval()
        s, fs, y, g = [], [], [], []
        for b in dl:
            with torch.cuda.amp.autocast(enabled=False):
                logit, _ = model(b["x"].to(dev))
            p = torch.softmax(logit.float(), 1)[:, real_id]      # P(real)
            s.append((1 - p).cpu().numpy()); y.append(b["label"].numpy()); g += list(b["gen"])
            if freq is not None:
                fs.append(freq(b["raw"].to(dev)).float().cpu().numpy())
        if freq is not None:
            return np.concatenate(s), np.concatenate(fs), np.concatenate(y), np.array(g)
        return np.concatenate(s), None, np.concatenate(y), np.array(g)

    best, noimp = -1e9, 0
    feat_sum = feat_sq = None
    feat_n = 0
    for ep in range(1, a.epochs + 1):
        model.train()
        if freq is not None:
            freq.train()
        t0 = time.time(); run = 0.0
        for b in dl_tr:
            x = b["x"].to(dev); y = b["cls"].to(dev)
            opt.zero_grad(set_to_none=True)
            with torch.cuda.amp.autocast(enabled=False):
                logit, feat = model(x)
                loss = ce(logit, y) + a.uniformity * uniformity(feat.float())
                if freq is not None:
                    fl = freq(b["raw"].to(dev)).float()
                    loss = loss + a.freq_weight * bce(fl, b["label"].float().to(dev))
            if not torch.isfinite(loss):
                continue
            with torch.no_grad():
                mask = y == real_id
                if mask.any():
                    rf = feat[mask].float().detach()
                    feat_sum = rf.sum(0).cpu() if feat_sum is None else feat_sum + rf.sum(0).cpu()
                    feat_sq = (rf ** 2).sum(0).cpu() if feat_sq is None else feat_sq + (rf ** 2).sum(0).cpu()
                    feat_n += int(mask.sum())
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(list(model.parameters()) +
                                           (list(freq.parameters()) if freq is not None else []), 1.0)
            scaler.step(opt); scaler.update(); sched.step()
            run += float(loss)
        sv, fv, yv, _ = infer(dl_va)
        auc_sem = roc_auc_score(yv, sv)
        if use_freq:
            auc_f = roc_auc_score(yv, fv)
            mu_s, sd_s = float(sv.mean()), float(sv.std() + 1e-8)
            mu_f, sd_f = float(fv.mean()), float(fv.std() + 1e-8)
            ens_v = _z(sv, mu_s, sd_s) + a.ensemble_w * _z(fv, mu_f, sd_f)
            auc = roc_auc_score(yv, ens_v)
            print(f"[ep {ep}] loss={run/max(len(dl_tr),1):.4f} val AUC sem={auc_sem:.4f} "
                  f"freq={auc_f:.4f} ens={auc:.4f} ({time.time()-t0:.0f}s)")
        else:
            mu_s = sd_s = mu_f = sd_f = 0.0
            auc = auc_sem
            print(f"[ep {ep}] loss={run/max(len(dl_tr),1):.4f} val AUC={auc:.4f} ({time.time()-t0:.0f}s)")
        if auc > best:
            best = auc; noimp = 0
            ck = {"model": model.state_dict(), "g2id": g2id, "args": vars(a)}
            if feat_n > 0:
                fmu = feat_sum / feat_n
                fvar = (feat_sq / feat_n - fmu ** 2).clamp(min=1e-6)
                ck["stats"] = {"real_mu": fmu.tolist(), "real_var": fvar.tolist()}
            if use_freq:
                ck["freq"] = freq.state_dict()
                ck["freq_size"] = a.freq_size
                ck["ens"] = {"sem_mu": mu_s, "sem_sd": sd_s, "freq_mu": mu_f, "freq_sd": sd_f,
                             "w": a.ensemble_w}
            torch.save(ck, f"{a.out}/best.pt")
        else:
            noimp += 1
            if noimp >= a.patience:
                print("early stop"); break

    ck = torch.load(f"{a.out}/best.pt", map_location="cpu", weights_only=False)
    model.load_state_dict(ck["model"]); model.eval()
    if use_freq:
        freq.load_state_dict(ck["freq"]); freq.eval()
        ens = ck["ens"]
    st, ft, yt, gt = infer(dl_te)

    def report(name, s, y, mask=None, fake=None):
        if mask is not None:
            if not (mask.any() and fake.any()):
                return
            yy = np.r_[np.zeros(mask.sum()), np.ones(fake.sum())]
            sc = np.r_[s[mask], s[fake]]
        else:
            yy, sc = y, s
        print(f"    {name:4s} AUC={roc_auc_score(yy, sc):.4f}", end="")

    print(f"\n### TEST (real vs fake) sem AUC={roc_auc_score(yt, st):.4f}")
    if use_freq:
        fe = _z(ft, ens["freq_mu"], ens["freq_sd"])
        se = _z(st, ens["sem_mu"], ens["sem_sd"])
        en = se + ens["w"] * fe
        print(f"### TEST freq AUC={roc_auc_score(yt, ft):.4f}  ens AUC={roc_auc_score(yt, en):.4f}")
    else:
        en = None
    for gname in sorted(set(gt)):
        if gname == "real":
            continue
        m = gt == "real"; f = gt == gname
        if not (m.any() and f.any()):
            continue
        print(f"  real vs {gname:10s}:")
        report("sem", st, yt, m, f)
        if use_freq:
            report("freq", ft, yt, m, f)
            report("ens", en, yt, m, f)
        print()


if __name__ == "__main__":
    main()
