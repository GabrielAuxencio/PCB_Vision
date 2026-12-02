"""Operações geométricas vetorizadas sobre caixas no formato (x1, y1, x2, y2) em pixels."""
from __future__ import annotations

import numpy as np


def box_area(b: np.ndarray) -> np.ndarray:
    b = np.asarray(b, dtype=np.float64).reshape(-1, 4)
    return np.clip(b[:, 2] - b[:, 0], 0, None) * np.clip(b[:, 3] - b[:, 1], 0, None)


def _inter(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    a = np.asarray(a, dtype=np.float64).reshape(-1, 4)
    b = np.asarray(b, dtype=np.float64).reshape(-1, 4)
    x1 = np.maximum(a[:, None, 0], b[None, :, 0])
    y1 = np.maximum(a[:, None, 1], b[None, :, 1])
    x2 = np.minimum(a[:, None, 2], b[None, :, 2])
    y2 = np.minimum(a[:, None, 3], b[None, :, 3])
    return np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)


def iou_matrix(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """IoU = |A∩B| / |A∪B|, matriz (len(a), len(b))."""
    inter = _inter(a, b)
    union = box_area(a)[:, None] + box_area(b)[None, :] - inter
    return np.where(union > 0, inter / np.maximum(union, 1e-12), 0.0)


def ios_matrix(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Intersection over Smaller = |A∩B| / min(|A|,|B|). Detecta fragmentos contidos em outra caixa."""
    inter = _inter(a, b)
    smaller = np.minimum(box_area(a)[:, None], box_area(b)[None, :])
    return np.where(smaller > 0, inter / np.maximum(smaller, 1e-12), 0.0)


def nms(boxes: np.ndarray, scores: np.ndarray, iou_thr: float = 0.5,
        ios_thr: float | None = None) -> np.ndarray:
    """NMS guloso. Suprime j se IoU(i,j) ≥ iou_thr ou (opcional) IoS(i,j) ≥ ios_thr.

    Retorna os índices mantidos, ordenados por score decrescente.
    """
    boxes = np.asarray(boxes, dtype=np.float64).reshape(-1, 4)
    scores = np.asarray(scores, dtype=np.float64).reshape(-1)
    if len(boxes) == 0:
        return np.zeros(0, dtype=int)
    order = np.argsort(-scores, kind="stable")
    keep: list[int] = []
    suppressed = np.zeros(len(boxes), dtype=bool)
    # Bloco a bloco para não montar uma matriz N×N gigante em imagens com milhares de caixas.
    for idx in order:
        if suppressed[idx]:
            continue
        keep.append(idx)
        rest = order[~suppressed[order]]
        rest = rest[rest != idx]
        if len(rest) == 0:
            continue
        iou = iou_matrix(boxes[idx:idx + 1], boxes[rest])[0]
        kill = iou >= iou_thr
        if ios_thr is not None:
            kill |= ios_matrix(boxes[idx:idx + 1], boxes[rest])[0] >= ios_thr
        suppressed[rest[kill]] = True
    return np.asarray(keep, dtype=int)


def clip_boxes(boxes: np.ndarray, width: int, height: int) -> np.ndarray:
    b = np.asarray(boxes, dtype=np.float64).reshape(-1, 4).copy()
    b[:, [0, 2]] = np.clip(b[:, [0, 2]], 0, width)
    b[:, [1, 3]] = np.clip(b[:, [1, 3]], 0, height)
    return b


def xyxy_to_yolo(boxes: np.ndarray, width: int, height: int) -> np.ndarray:
    """(x1,y1,x2,y2) px → (xc,yc,w,h) normalizados em [0,1]."""
    b = np.asarray(boxes, dtype=np.float64).reshape(-1, 4)
    xc = (b[:, 0] + b[:, 2]) / 2 / width
    yc = (b[:, 1] + b[:, 3]) / 2 / height
    w = (b[:, 2] - b[:, 0]) / width
    h = (b[:, 3] - b[:, 1]) / height
    return np.stack([xc, yc, w, h], axis=1)


def yolo_to_xyxy(yolo: np.ndarray, width: int, height: int) -> np.ndarray:
    y = np.asarray(yolo, dtype=np.float64).reshape(-1, 4)
    x1 = (y[:, 0] - y[:, 2] / 2) * width
    y1 = (y[:, 1] - y[:, 3] / 2) * height
    x2 = (y[:, 0] + y[:, 2] / 2) * width
    y2 = (y[:, 1] + y[:, 3] / 2) * height
    return np.stack([x1, y1, x2, y2], axis=1)
