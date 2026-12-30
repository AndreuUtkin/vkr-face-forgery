"""Обучение детектора real/fake по manifest.csv (самодостаточно, для Colab).

Читает манифест (path,label,source,generator), при желании режет лица (MTCNN),
учит OmniDFA-подобную модель (двухпутевой ConvNeXt + supcon + sphere center loss)
с early stopping и считает метрики (ACC/AP/ROC AUC/EER/F1, real/fake acc).

Пример:
    python train_manifest.py --root /content/work --epochs 60 --face_crop mtcnn
"""
from __future__ import annotations

import argparse
import csv
import os
import random
import time
from collections import defaultdict

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler

import timm
from PIL import Image
from torchvision import transforms as T

# --------------------------- face crop ---------------------------
_MTCNN = None


def mtcnn_crop(img: Image.Image, margin: float, device: str) -> Image.Image:
    global _MTCNN
    try:
        from facenet_pytorch import MTCNN
    except ImportError:
        return img
    if _MTCNN is None:
        _MTCNN = MTCNN(keep_all=False, device=device)
    boxes, _ = _MTCNN.detect(img)
    if boxes is None or len(boxes) == 0:
        return img
    x1, y1, x2, y2 = boxes[0]
    w, h = x2 - x1, y2 - y1
    mx, my = margin * w, margin * h
    x1 = max(0, int(x1 - mx)); y1 = max(0, int(y1 - my))
    x2 = min(img.width, int(x2 + mx)); y2 = min(img.height, int(y2 + my))
    if x2 <= x1 or y2 <= y1:
        return img
    return img.crop((x1, y1, x2, y2))


# --------------------------- transforms ---------------------------
def _jpeg_aug(im, q):
    import io as _io
    b = _io.BytesIO(); im.convert("RGB").save(b, "JPEG", quality=q); b.seek(0)
    return Image.open(b).convert("RGB")


def _resize_aug(im):
    import random as _r
    w, h = im.size; s = _r.uniform(0.5, 0.85)
    im2 = im.resize((max(8, int(w * s)), max(8, int(h * s))), Image.BICUBIC)
    return im2.resize((w, h), Image.BICUBIC)


def build_transforms(image_size: int, local_crop_size: int, train: bool):
    mean = [0.485, 0.456, 0.406]
    std = [0.229, 0.224, 0.225]
    if train:
        import random as _r
        aug = [
            T.RandAugment(num_ops=2, magnitude=9),
            T.RandomApply([T.Lambda(lambda im: _jpeg_aug(im, _r.randint(30, 100)))], p=0.5),
            T.RandomApply([T.GaussianBlur(5, sigma=(0.1, 2.0))], p=0.3),
            T.RandomApply([T.Lambda(_resize_aug)], p=0.25),
        ]
        g = T.Compose([T.Resize(image_size, interpolation=T.InterpolationMode.BICUBIC),
                       T.CenterCrop(image_size), *aug, T.ToTensor(), T.Normalize(mean, std)])
        l = T.Compose([T.RandomResizedCrop(local_crop_size, scale=(0.3, 1.0)), *aug,
                       T.ToTensor(), T.Normalize(mean, std)])
    else:
        g = T.Compose([T.Resize(image_size, interpolation=T.InterpolationMode.BICUBIC),
                       T.CenterCrop(image_size), T.ToTensor(), T.Normalize(mean, std)])
        l = T.Compose([T.Resize(int(local_crop_size * 1.14)), T.CenterCrop(local_crop_size),
                       T.ToTensor(), T.Normalize(mean, std)])
    return g, l


# --------------------------- dataset ---------------------------
class ManifestDataset(Dataset):
    def __init__(self, root, rows, face_crop="none", margin=0.3, face_device="cpu",
                 image_size=224, local_crop_size=224, train=True):
        self.root = root
        self.rows = rows
        self.face_crop = face_crop
        self.margin = margin
        self.face_device = face_device
        self.tf_g, self.tf_l = build_transforms(image_size, local_crop_size, train)
        gens = sorted({r["generator"] for r in rows})
        self.gen2id = {g: i for i, g in enumerate(gens)}

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        r = self.rows[i]
        img = Image.open(os.path.join(self.root, r["path"])).convert("RGB")
        if self.face_crop == "mtcnn":
            img = mtcnn_crop(img, self.margin, self.face_device)
        return {
            "global": self.tf_g(img),
            "local": self.tf_l(img),
            "label": torch.tensor(int(r["label"]), dtype=torch.long),
            "gen": torch.tensor(self.gen2id.get(r["generator"], -1), dtype=torch.long),
        }


# --------------------------- model ---------------------------
class OmniDFAModel(nn.Module):
    def __init__(self, backbone="convnext_small", pretrained=True, hidden_dim=512,
                 embed_dim=128, dropout=0.0, dual_path=True):
        super().__init__()
        self.backbone = timm.create_model(backbone, pretrained=pretrained, num_classes=0)
        feat = self.backbone.num_features
        self.dual_path = dual_path
        self.proj = nn.Linear(feat, hidden_dim)
        mlp_in = hidden_dim * 2 if dual_path else hidden_dim
        self.mlp = nn.Sequential(nn.Linear(mlp_in, hidden_dim), nn.GELU(),
                                 nn.Dropout(dropout), nn.Linear(hidden_dim, embed_dim))

    def forward(self, xg, xl=None):
        fg = self.proj(self.backbone(xg))
        if self.dual_path and xl is not None:
            f = torch.cat([fg, self.proj(self.backbone(xl))], dim=1)
        else:
            f = fg
        return self.mlp(f)

    @property
    def embed_dim(self):
        return self.mlp[-1].out_features


# --------------------------- losses ---------------------------
class SupConLoss(nn.Module):
    def __init__(self, tau=0.07):
        super().__init__(); self.tau = tau

    def forward(self, emb, labels):
        dev = emb.device
        z = F.normalize(emb, dim=1)
        sim = z @ z.t() / self.tau
        n = z.size(0)
        mask = torch.ones((n, n), dtype=torch.bool, device=dev); mask.fill_diagonal_(False)
        labels = labels.view(-1, 1)
        pos = (labels == labels.t()) & mask
        sim = sim - sim.max(dim=1, keepdim=True).values.detach()
        log_prob = sim - torch.log((torch.exp(sim) * mask).sum(1, keepdim=True) + 1e-12)
        cnt = pos.sum(1).clamp(min=1)
        loss = -(pos.float() * log_prob).sum(1) / cnt
        valid = pos.any(1)
        return loss[valid].mean() if valid.any() else torch.zeros((), device=dev, requires_grad=True)


class SphereCenterLoss(nn.Module):
    def __init__(self, dim):
        super().__init__(); self.center = nn.Parameter(F.normalize(torch.randn(dim), dim=0))

    def forward(self, emb, is_real):
        if is_real.sum() == 0:
            return torch.zeros((), device=emb.device, requires_grad=True)
        z = F.normalize(emb[is_real].float(), dim=1); c = F.normalize(self.center.float(), dim=0)
        return (1.0 - z @ c).mean()


class BoundaryEstimator:
    def __init__(self, beta=0.99, init=0.5):
        self.beta, self.gamma = beta, init

    @torch.no_grad()
    def update(self, emb, center):
        if emb.numel() == 0:
            return self.gamma
        z = F.normalize(emb.float(), dim=1); c = F.normalize(center.float(), dim=0)
        a = torch.acos((z @ c).clamp(-1 + 1e-6, 1 - 1e-6))
        if a.numel() < 4:
            return self.gamma
        q1, q3 = torch.quantile(a, 0.25), torch.quantile(a, 0.75)
        self.gamma = self.beta * self.gamma + (1 - self.beta) * float(q3 + 1.5 * (q3 - q1))
        return self.gamma


def angular_distance(emb, center):
    z = F.normalize(emb.float(), dim=1); c = F.normalize(center.float(), dim=0)
    return torch.acos((z @ c).clamp(-1 + 1e-6, 1 - 1e-6))


# --------------------------- metrics ---------------------------
_trapz = getattr(np, "trapezoid", None) or getattr(np, "trapz")


def _roc(y, s):
    order = np.argsort(-s)
    y = y[order]
    P, N = max(y.sum(), 1), max((1 - y).sum(), 1)
    tpr = np.cumsum(y) / P
    fpr = np.cumsum(1 - y) / N
    return order, fpr, tpr


def metrics_report(y, s, thr=None):
    y = np.asarray(y).astype(int); s = np.asarray(s, float)
    order, fpr, tpr = _roc(y, s)
    auc = float(_trapz(tpr, fpr))
    fnr = 1 - tpr
    i = int(np.nanargmin(np.abs(fnr - fpr)))
    eer = float((fpr[i] + fnr[i]) / 2)
    if thr is None:
        k = int(np.nanargmax(tpr - fpr))
        thr = float(s[order[k]])
    pred = (s >= thr).astype(int)
    acc = float((pred == y).mean())
    tp = int(((pred == 1) & (y == 1)).sum()); fp = int(((pred == 1) & (y == 0)).sum())
    fn = int(((pred == 0) & (y == 1)).sum())
    f1 = float(2 * tp / max(2 * tp + fp + fn, 1))
    ys = y[order]
    ctp = np.cumsum(ys)
    cprec = ctp / (np.arange(len(ys)) + 1)
    crec = ctp / max(ys.sum(), 1)
    ap = float(_trapz(cprec, crec))
    real_acc = float((pred[y == 0] == 0).mean()) if (y == 0).any() else float("nan")
    fake_acc = float((pred[y == 1] == 1).mean()) if (y == 1).any() else float("nan")
    return dict(acc=acc, ap=ap, roc_auc=auc, eer=eer, f1=f1, real_acc=real_acc, fake_acc=fake_acc, thr=thr)


def fmt(m):
    return " | ".join(f"{k}={m[k]:.4f}" for k in ["acc", "ap", "roc_auc", "eer", "f1", "real_acc", "fake_acc"])


# --------------------------- data split ---------------------------
def split_rows(rows, val_frac, seed):
    rng = random.Random(seed)
    by = defaultdict(list)
    for r in rows:
        by[(r["source"], r["generator"])].append(r)
    tr, va = [], []
    for _, v in by.items():
        rng.shuffle(v)
        nv = max(1, int(len(v) * val_frac))
        va += v[:nv]; tr += v[nv:]
    return tr, va


def make_sampler(rows, fake_ratio):
    labels = np.array([int(r["label"]) for r in rows])
    n_r = max((labels == 0).sum(), 1); n_f = max((labels == 1).sum(), 1)
    w = np.where(labels == 1, fake_ratio / n_f, 1.0 / n_r)
    return WeightedRandomSampler(torch.as_tensor(w, dtype=torch.double), len(labels), replacement=True)


@torch.no_grad()
def evaluate(model, loader, center, device, gamma=None):
    model.eval(); sc, yy = [], []
    for b in loader:
        emb = model(b["global"].to(device), b["local"].to(device))
        sc.append(angular_distance(emb, center.to(device)).cpu().numpy())
        yy.append(b["label"].numpy())
    return metrics_report(np.concatenate(yy), np.concatenate(sc), thr=gamma)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="/content/work")
    ap.add_argument("--manifest", default=None)
    ap.add_argument("--out", default=None)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--val_frac", type=float, default=0.15)
    ap.add_argument("--image_size", type=int, default=224)
    ap.add_argument("--local_crop_size", type=int, default=224)
    ap.add_argument("--backbone", default="convnext_small")
    ap.add_argument("--no_pretrained", action="store_true")
    ap.add_argument("--dual_path", type=int, default=1)
    ap.add_argument("--embed_dim", type=int, default=128)
    ap.add_argument("--face_crop", choices=["none", "mtcnn"], default="none")
    ap.add_argument("--margin", type=float, default=0.3)
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--batch_fake", type=int, default=32)
    ap.add_argument("--batch_real", type=int, default=8)
    ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument("--weight_decay", type=float, default=0.05)
    ap.add_argument("--tau", type=float, default=0.07)
    ap.add_argument("--lam_center", type=float, default=0.01)
    ap.add_argument("--patience", type=int, default=10)
    ap.add_argument("--num_workers", type=int, default=2)
    ap.add_argument("--limit", type=int, default=0, help="ограничить число строк (для теста)")
    args = ap.parse_args()

    random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    manifest = args.manifest or os.path.join(args.root, "manifest.csv")
    out_dir = args.out or os.path.join(args.root, "out")
    os.makedirs(out_dir, exist_ok=True)

    rows = list(csv.DictReader(open(manifest, encoding="utf-8")))
    if args.limit:
        rows = rows[: args.limit]
    tr, va = split_rows(rows, args.val_frac, args.seed)
    print(f"данные: train={len(tr)} val={len(va)}  device={device}")

    ds_tr = ManifestDataset(args.root, tr, args.face_crop, args.margin, device,
                            args.image_size, args.local_crop_size, train=True)
    ds_va = ManifestDataset(args.root, va, args.face_crop, args.margin, device,
                            args.image_size, args.local_crop_size, train=False)
    bs = args.batch_fake + args.batch_real
    samp = make_sampler(tr, fake_ratio=args.batch_fake / args.batch_real)
    dl_tr = DataLoader(ds_tr, bs, sampler=samp, num_workers=args.num_workers,
                       drop_last=True, pin_memory=True)
    dl_va = DataLoader(ds_va, bs, shuffle=False, num_workers=args.num_workers, pin_memory=True)

    model = OmniDFAModel(args.backbone, not args.no_pretrained, embed_dim=args.embed_dim,
                         dual_path=bool(args.dual_path)).to(device)
    center = SphereCenterLoss(model.embed_dim).to(device)
    supcon = SupConLoss(args.tau)
    boundary = BoundaryEstimator()
    opt = torch.optim.AdamW(list(model.parameters()) + list(center.parameters()),
                            lr=args.lr, weight_decay=args.weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)
    scaler = torch.cuda.amp.GradScaler(enabled=(device == "cuda"))

    best, no_imp, ckpt = -1e9, 0, os.path.join(out_dir, "best.pt")
    for ep in range(1, args.epochs + 1):
        model.train(); t0 = time.time(); run = 0.0
        for b in dl_tr:
            g = b["global"].to(device, non_blocking=True)
            l = b["local"].to(device, non_blocking=True)
            y = b["label"].to(device, non_blocking=True)
            opt.zero_grad(set_to_none=True)
            with torch.cuda.amp.autocast(enabled=scaler.is_enabled()):
                emb = model(g, l)
                loss = supcon(emb, y) + args.lam_center * center(emb, y == 0)
            scaler.scale(loss).backward(); scaler.step(opt); scaler.update()
            run += float(loss.detach())
            with torch.no_grad():
                boundary.update(emb[y == 0].detach(), center.center.detach())
        sched.step()
        m = evaluate(model, dl_va, center.center, device)
        print(f"[ep {ep:3d}] loss={run/max(len(dl_tr),1):.4f} gamma={boundary.gamma:.3f} {fmt(m)} ({time.time()-t0:.0f}s)")
        if m["roc_auc"] > best + 1e-4:
            best = m["roc_auc"]; no_imp = 0
            torch.save({"model": model.state_dict(), "center": center.center.detach().cpu(),
                        "embed_dim": model.embed_dim, "gamma": boundary.gamma, "args": vars(args)}, ckpt)
            print(f"   saved {ckpt} (roc_auc={best:.4f})")
        else:
            no_imp += 1
            if no_imp >= args.patience:
                print(f"early stopping на эпохе {ep} (patience={args.patience})"); break
    print(f"Готово. best roc_auc={best:.4f}")


if __name__ == "__main__":
    main()
