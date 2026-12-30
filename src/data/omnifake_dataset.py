"""Датасет OmniFake (подмножество) для детекции real/fake изображений.

Ожидаемая структура корня:
    <root>/<split>/real/*.jpg
    <root>/<split>/<GeneratorName>/*.jpg
где real -> label 0, любой генератор -> label 1.
"""
from __future__ import annotations

import os
import random
from typing import Callable, Dict, List, Optional, Tuple

import torch
from PIL import Image
from torch.utils.data import Dataset

from .face_crop import crop_face


def _list_images(d: str) -> List[str]:
    if not os.path.isdir(d):
        return []
    exts = (".jpg", ".jpeg", ".png", ".webp", ".bmp")
    return [
        os.path.join(d, f)
        for f in sorted(os.listdir(d))
        if f.lower().endswith(exts)
    ]


class OmniFakeDataset(Dataset):
    def __init__(
        self,
        root: str,
        split: str = "train",
        generators: Optional[List[str]] = None,
        num_real: Optional[int] = None,
        num_fake_per_gen: Optional[int] = None,
        face_crop: bool = True,
        face_margin: float = 0.3,
        face_fallback_full: bool = True,
        face_device: str = "cpu",
        transform_global: Optional[Callable] = None,
        transform_local: Optional[Callable] = None,
        seed: int = 42,
    ):
        self.root = os.path.join(root, split)
        self.face_crop = face_crop
        self.face_margin = face_margin
        self.face_fallback_full = face_fallback_full
        self.face_device = face_device
        self.transform_global = transform_global
        self.transform_local = transform_local

        rng = random.Random(seed)
        self.samples: List[Tuple[str, int, int]] = []  # (path, label, gen_id)

        # real
        real_dir = os.path.join(self.root, "real")
        real_paths = _list_images(real_dir)
        if num_real is not None and len(real_paths) > num_real:
            real_paths = rng.sample(real_paths, num_real)
        for p in real_paths:
            self.samples.append((p, 0, -1))

        # fake
        if generators is None:
            generators = [
                d
                for d in sorted(os.listdir(self.root))
                if os.path.isdir(os.path.join(self.root, d)) and d != "real"
            ] if os.path.isdir(self.root) else []

        self.generators = list(generators)
        for gi, gen in enumerate(self.generators):
            paths = _list_images(os.path.join(self.root, gen))
            if num_fake_per_gen is not None and len(paths) > num_fake_per_gen:
                paths = rng.sample(paths, num_fake_per_gen)
            for p in paths:
                self.samples.append((p, 1, gi))

        if len(self.samples) == 0:
            raise RuntimeError(
                f"Не найдено изображений в {self.root}. Проверьте путь и структуру датасета."
            )

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        path, label, gen_id = self.samples[idx]
        img = Image.open(path).convert("RGB")
        if self.face_crop:
            img = crop_face(
                img,
                margin=self.face_margin,
                fallback_full=self.face_fallback_full,
                device=self.face_device,
            )
        g = self.transform_global(img) if self.transform_global else None
        l = self.transform_local(img) if self.transform_local else None
        return {
            "global": g,
            "local": l,
            "label": torch.tensor(label, dtype=torch.long),
            "gen_id": torch.tensor(gen_id, dtype=torch.long),
        }


def _jpeg_compress(im: Image.Image, quality_low: int, quality_high: int) -> Image.Image:
    import io

    q = random.randint(quality_low, quality_high)
    buf = io.BytesIO()
    im.save(buf, format="JPEG", quality=q)
    buf.seek(0)
    return Image.open(buf).convert("RGB")


def build_transforms(image_size: int, local_crop_size: int, train: bool, cfg: dict | None = None):
    """Возвращает (transform_global, transform_local) — оба PIL -> Tensor.

    global: глобальный вид (aspect-preserving resize + center crop)
    local:  локальный вид (random/center crop) для двухпутевой схемы
    """
    from torchvision import transforms as T

    mean = [0.485, 0.456, 0.406]
    std = [0.229, 0.224, 0.225]
    cfg = cfg or {}

    if train:
        aug: List = []
        if cfg.get("randaugment", True):
            aug.append(T.RandAugment(num_ops=2, magnitude=9))
        jr = cfg.get("jpeg_range", [30, 100])
        aug.append(T.RandomApply([T.Lambda(lambda im: _jpeg_compress(im, jr[0], jr[1]))], p=0.3))
        blur_p = float(cfg.get("gaussian_blur_p", 0.0))
        if blur_p > 0:
            aug.append(T.RandomApply([T.GaussianBlur(5, sigma=(0.1, 2.0))], p=blur_p))
        global_tf = T.Compose([
            T.Resize(image_size, interpolation=T.InterpolationMode.BICUBIC),
            T.CenterCrop(image_size),
            *aug,
            T.ToTensor(),
            T.Normalize(mean, std),
        ])
        local_tf = T.Compose([
            T.RandomResizedCrop(local_crop_size, scale=(0.3, 1.0)),
            *aug,
            T.ToTensor(),
            T.Normalize(mean, std),
        ])
    else:
        global_tf = T.Compose([
            T.Resize(image_size, interpolation=T.InterpolationMode.BICUBIC),
            T.CenterCrop(image_size),
            T.ToTensor(),
            T.Normalize(mean, std),
        ])
        local_tf = T.Compose([
            T.Resize(int(local_crop_size * 1.14)),
            T.CenterCrop(local_crop_size),
            T.ToTensor(),
            T.Normalize(mean, std),
        ])
    return global_tf, local_tf
