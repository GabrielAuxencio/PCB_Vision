"""Desenho das detecções sobre a imagem."""
from __future__ import annotations

import cv2
import numpy as np

from .classes import ClassConfig, load_class_config
from .counting import STATUS_UNCERTAIN, CountResult

# Designadores de referência usuais em serigrafia (ASCII, pois cv2.putText não renderiza acentos).
SHORT = {"resistor": "R", "capacitor": "C", "diode": "D", "transistor": "Q", "ic": "U",
         "led": "LED", "inductor": "L", "connector": "J"}


def _dashed_rect(img, p1, p2, color, thickness, dash):
    x1, y1 = p1
    x2, y2 = p2
    for (a, b) in [((x1, y1), (x2, y1)), ((x2, y1), (x2, y2)), ((x2, y2), (x1, y2)), ((x1, y2), (x1, y1))]:
        length = int(np.hypot(b[0] - a[0], b[1] - a[1]))
        for s in range(0, max(length, 1), dash * 2):
            e = min(s + dash, length)
            pa = (int(a[0] + (b[0] - a[0]) * s / max(length, 1)), int(a[1] + (b[1] - a[1]) * s / max(length, 1)))
            pb = (int(a[0] + (b[0] - a[0]) * e / max(length, 1)), int(a[1] + (b[1] - a[1]) * e / max(length, 1)))
            cv2.line(img, pa, pb, color, thickness, cv2.LINE_AA)


def draw_components(image_bgr: np.ndarray, res: CountResult, classes: ClassConfig | None = None,
                    show_labels: bool = True, show_conf: bool = True, show_uncertain: bool = True,
                    only_classes: set[str] | None = None) -> np.ndarray:
    classes = classes or load_class_config()
    img = image_bgr.copy()
    h, w = img.shape[:2]
    scale = max(h, w) / 1500.0
    th = max(1, int(round(2 * scale)))
    fs = max(0.35, 0.45 * scale)
    ft = max(1, int(round(scale)))
    for comp in res.components:
        if only_classes is not None and comp.cls not in only_classes:
            continue
        if comp.status == STATUS_UNCERTAIN and not show_uncertain:
            continue
        color = classes.by_key(comp.cls).bgr
        x1, y1, x2, y2 = (int(round(v)) for v in comp.box)
        if comp.status == STATUS_UNCERTAIN:
            _dashed_rect(img, (x1, y1), (x2, y2), color, th, max(3, int(6 * scale)))
        else:
            cv2.rectangle(img, (x1, y1), (x2, y2), color, th, cv2.LINE_AA)
        if show_labels:
            txt = SHORT.get(comp.cls, comp.cls)
            if comp.status == STATUS_UNCERTAIN:
                txt += "?"
            if show_conf:
                txt += f" {comp.conf:.2f}"
            (tw, tht), base = cv2.getTextSize(txt, cv2.FONT_HERSHEY_SIMPLEX, fs, ft)
            ty = y1 - 3 if y1 - tht - 4 > 0 else y2 + tht + 3
            cv2.rectangle(img, (x1, ty - tht - 2), (x1 + tw + 2, ty + base - 1), color, -1)
            cv2.putText(img, txt, (x1 + 1, ty - 1), cv2.FONT_HERSHEY_SIMPLEX, fs, (255, 255, 255), ft, cv2.LINE_AA)
    return img


def encode_png(image_bgr: np.ndarray) -> bytes:
    ok, buf = cv2.imencode(".png", image_bgr)
    if not ok:
        raise RuntimeError("falha ao codificar PNG")
    return buf.tobytes()
