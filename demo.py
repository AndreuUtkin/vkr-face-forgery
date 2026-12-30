"""Демо-прототип детектора поддельных лиц (CLIP + линейный слой; идея UniversalFakeDetect).

Обучение на demo_data/{real,fake} (все доступные типы), интерфейс Gradio с тремя вердиктами.

    python demo.py train                 # обучить и сохранить demo.joblib
    python demo.py                       # запустить веб-интерфейс (http://127.0.0.1:7860)
    python demo.py predict img1.jpg ...  # предсказать для файлов из консоли
"""
from __future__ import annotations

import glob
import io
import os
import sys

import joblib
import numpy as np
import torch
import torch.nn.functional as F
import timm
from PIL import Image

MODEL = os.environ.get("DEMO_CLIP", "vit_large_patch14_clip_224.openai")
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

_net = None
_tf = None


def net():
    global _net, _tf
    if _net is None:
        _net = timm.create_model(MODEL, pretrained=True, num_classes=0).to(DEVICE).eval()
        _tf = timm.data.create_transform(**timm.data.resolve_model_data_config(_net), is_training=False)
    return _net, _tf


def unify(im: Image.Image) -> Image.Image:
    s = min(im.size); l, t = (im.width - s) // 2, (im.height - s) // 2
    im = im.convert("RGB").crop((l, t, l + s, t + s)).resize((256, 256), Image.BICUBIC)
    b = io.BytesIO(); im.save(b, "JPEG", quality=92); b.seek(0)
    return Image.open(b).convert("RGB")


@torch.no_grad()
def feats(images):
    m, tf = net()
    out = []
    for i in range(0, len(images), 16):
        x = torch.stack([tf(unify(im)) for im in images[i:i + 16]]).to(DEVICE)
        with torch.autocast(device_type="cuda", enabled=(DEVICE == "cuda")):
            v = m(x)
        out.append(F.normalize(v.float(), dim=1).cpu().numpy())
    return np.concatenate(out)


def train():
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import roc_auc_score
    from sklearn.model_selection import train_test_split
    files, y = [], []
    for lab, name in enumerate(["real", "fake"]):
        f = sorted(glob.glob(f"demo_data/{name}/**/*.*", recursive=True))
        files += f; y += [lab] * len(f)
    print(f"обучающих картинок: {len(files)} (real={y.count(0)} fake={y.count(1)})")
    X = feats([Image.open(f) for f in files]); y = np.array(y)
    Xtr, Xr, ytr, yr = train_test_split(X, y, test_size=0.3, stratify=y, random_state=42)
    Xv, Xt, yv, yt = train_test_split(Xr, yr, test_size=0.5, stratify=yr, random_state=42)
    clf = LogisticRegression(max_iter=3000).fit(Xtr, ytr)
    pv, pt = clf.predict_proba(Xv)[:, 1], clf.predict_proba(Xt)[:, 1]
    lo, hi = sorted([np.quantile(pv[yv == 1], 0.05), np.quantile(pv[yv == 0], 0.95)])
    ok = (pt < lo) | (pt > hi)
    print("test AUC %.4f | доля уверенных ответов %.3f | точность уверенных %.3f"
          % (roc_auc_score(yt, pt), ok.mean(), ((pt[ok] > hi) == yt[ok]).mean() if ok.any() else float("nan")))
    joblib.dump((clf, lo, hi), "demo.joblib")
    print("сохранено: demo.joblib (порог lo=%.3f hi=%.3f)" % (lo, hi))


_clf = None
_det = None


def load():
    global _clf, _det
    if _clf is None:
        _clf, _lo, _hi = joblib.load("demo.joblib")
        _clf = (_clf, _lo, _hi)
    return _clf


def _face_crop(im: Image.Image) -> Image.Image:
    import cv2
    global _det
    if _det is None:
        _det = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")
    faces = _det.detectMultiScale(cv2.cvtColor(np.array(im), cv2.COLOR_RGB2GRAY), 1.1, 5)
    if len(faces) == 0:
        return im
    x, y, w, h = max(faces, key=lambda r: r[2] * r[3])
    m = int(0.3 * w)
    return im.crop((max(0, x - m), max(0, y - m), min(im.width, x + w + m), min(im.height, y + h + m)))


def predict(im):
    if im is None:
        return "Загрузите фото"
    clf, lo, hi = load()
    p = clf.predict_proba(feats([_face_crop(im.convert("RGB"))]))[0, 1]
    v = "ПОДДЕЛКА" if p > hi else ("НАСТОЯЩЕЕ" if p < lo else "НЕ УВЕРЕН")
    return f"{v} (оценка подделки {p:.2f})"


def main():
    if len(sys.argv) >= 2 and sys.argv[1] == "train":
        train(); return
    if len(sys.argv) >= 3 and sys.argv[1] == "predict":
        for f in sys.argv[2:]:
            print(f"{os.path.basename(f):30s} -> {predict(Image.open(f))}")
        return
    try:
        import gradio as gr
    except ImportError:
        print("gradio не установлен. Используйте: python demo.py predict <файлы>"); return
    gr.Interface(predict, gr.Image(type="pil"), "text",
                 title="Детектор поддельных лиц (прототип)").launch()


if __name__ == "__main__":
    main()
