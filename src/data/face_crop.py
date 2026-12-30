"""Детекция и выравнивание лица (face-aware предобработка).

Основной детектор — MTCNN (facenet-pytorch). Резервные:
  - YuNet (OpenCV DNN);
  - Haar cascade (OpenCV).
Если лицо не найдено — по флагу возвращается всё изображение (fallback).
"""
from __future__ import annotations

import os
from typing import Optional, Tuple

from PIL import Image

_PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
_DEFAULT_YUNET = os.path.join(_PROJECT_ROOT, "models", "face_detection_yunet_2023mar.onnx")

_MTCNN = None
_YUNET = None
_HAAR = None

Box = Tuple[int, int, int, int]  # x, y, w, h


def _get_mtcnn(device: str = "cpu"):
    global _MTCNN
    if _MTCNN is None:
        from facenet_pytorch import MTCNN

        _MTCNN = MTCNN(keep_all=False, device=device)
    return _MTCNN


def _detect_mtcnn(image: Image.Image, device: str = "cpu") -> Optional[Box]:
    try:
        detector = _get_mtcnn(device)
    except ImportError:
        return None
    boxes, _ = detector.detect(image)
    if boxes is None or len(boxes) == 0:
        return None
    x1, y1, x2, y2 = boxes[0]
    return int(x1), int(y1), int(x2 - x1), int(y2 - y1)


def _get_yunet(model_path: Optional[str] = None):
    global _YUNET
    if _YUNET is None:
        import cv2

        path = model_path or os.environ.get("YUNET_MODEL", _DEFAULT_YUNET)
        if not os.path.exists(path):
            return None
        _YUNET = cv2.FaceDetectorYN.create(
            path, "", (320, 320), score_threshold=0.5, nms_threshold=0.3, top_k=5000
        )
    return _YUNET


def _detect_yunet(image: Image.Image, model_path: Optional[str] = None) -> Optional[Box]:
    import numpy as np

    det = _get_yunet(model_path)
    if det is None:
        return None
    img = np.array(image)[:, :, ::-1].copy()  # RGB -> BGR
    h, w = img.shape[:2]
    det.setInputSize((w, h))
    _, faces = det.detect(img)
    if faces is None or len(faces) == 0:
        return None
    f = max(faces, key=lambda x: float(x[2]) * float(x[3]))
    x, y, bw, bh = (int(v) for v in f[:4])
    return x, y, bw, bh


def _get_haar():
    global _HAAR
    if _HAAR is None:
        import cv2

        p = os.path.join(cv2.data.haarcascades, "haarcascade_frontalface_default.xml")
        _HAAR = cv2.CascadeClassifier(p)
    return _HAAR


def _detect_haar(image: Image.Image) -> Optional[Box]:
    import cv2
    import numpy as np

    casc = _get_haar()
    if casc is None or casc.empty():
        return None
    gray = cv2.equalizeHist(cv2.cvtColor(np.array(image)[:, :, ::-1], cv2.COLOR_BGR2GRAY))
    faces = casc.detectMultiScale(gray, scaleFactor=1.08, minNeighbors=5, minSize=(40, 40))
    if len(faces) == 0:
        return None
    x, y, w, h = max(faces, key=lambda r: r[2] * r[3])
    return int(x), int(y), int(w), int(h)


def detect_face_box(
    image: Image.Image,
    backend: str = "mtcnn",
    device: str = "cpu",
    yunet_model: Optional[str] = None,
) -> Optional[Box]:
    order = {
        "mtcnn": ["mtcnn", "yunet", "haar"],
        "yunet": ["yunet", "mtcnn", "haar"],
        "haar": ["haar"],
        "auto": ["mtcnn", "yunet", "haar"],
    }.get(backend, ["mtcnn", "yunet", "haar"])
    for b in order:
        box = None
        if b == "mtcnn":
            box = _detect_mtcnn(image, device)
        elif b == "yunet":
            box = _detect_yunet(image, yunet_model)
        elif b == "haar":
            box = _detect_haar(image)
        if box is not None:
            return box
    return None


def crop_face(
    image: Image.Image,
    margin: float = 0.3,
    fallback_full: bool = True,
    device: str = "cpu",
    backend: str = "mtcnn",
    yunet_model: Optional[str] = None,
) -> Image.Image:
    """Возвращает кроп лица с отступом margin (доля от bbox).

    backend: mtcnn | yunet | haar | auto
    """
    image = image.convert("RGB")
    W, H = image.size
    box = detect_face_box(image, backend=backend, device=device, yunet_model=yunet_model)
    if box is None:
        return image if fallback_full else image

    x, y, w, h = box
    mx, my = int(margin * w), int(margin * h)
    x1, y1 = max(0, x - mx), max(0, y - my)
    x2, y2 = min(W, x + w + mx), min(H, y + h + my)
    if x2 <= x1 or y2 <= y1:
        return image if fallback_full else image
    return image.crop((x1, y1, x2, y2))


def reset_detector() -> None:
    global _MTCNN, _YUNET, _HAAR
    _MTCNN = _YUNET = _HAAR = None
