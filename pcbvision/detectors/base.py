"""Interface comum dos detectores e inferência fatiada (tiles multi-escala)."""
from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Callable

import cv2
import numpy as np

from ..detections import Detections
from ..tiling import Window, make_windows, pyramid_scales, window_to_image


class Detector(ABC):
    """Todo backend recebe BGR uint8 e devolve detecções BRUTAS em coordenadas da imagem original.

    A remoção final de duplicatas e a contagem são responsabilidade de `pcbvision.counting`.
    """

    name: str = "detector"

    @abstractmethod
    def detect(self, image_bgr: np.ndarray) -> Detections: ...

    @property
    def info(self) -> dict:
        return {"backend": self.name}


def drop_internal_edge_boxes(det: Detections, win: Window, scaled_w: int, scaled_h: int,
                             margin: float = 2.0) -> Detections:
    """Remove caixas que tocam bordas INTERNAS da janela (objeto provavelmente cortado).

    Objetos cortados numa janela aparecem inteiros em outra janela (sobreposição) ou numa escala
    mais grosseira; manter o fragmento geraria contagem dupla.
    """
    if len(det) == 0:
        return det
    b = det.boxes
    bad = np.zeros(len(det), dtype=bool)
    if win.x0 > 0:
        bad |= b[:, 0] <= margin
    if win.y0 > 0:
        bad |= b[:, 1] <= margin
    if win.x0 + win.w < scaled_w:
        bad |= b[:, 2] >= win.w - margin
    if win.y0 + win.h < scaled_h:
        bad |= b[:, 3] >= win.h - margin
    return det.subset(np.where(~bad)[0])


def sliced_detect(image_bgr: np.ndarray, predict_batch: Callable[[list[np.ndarray]], list[Detections]],
                  tile: int = 1024, overlap: float = 0.25, scales: list[float] | None = None,
                  batch: int = 8, progress: Callable[[float], None] | None = None) -> Detections:
    h, w = image_bgr.shape[:2]
    scales = scales or pyramid_scales(w, h, tile)
    wins = make_windows(w, h, tile, overlap, scales)
    out: list[Detections] = []
    done = 0
    for s in scales:
        sw, sh = max(1, round(w * s)), max(1, round(h * s))
        img_s = image_bgr if s == 1.0 else cv2.resize(image_bgr, (sw, sh), interpolation=cv2.INTER_AREA)
        ws = [win for win in wins if win.scale == s]
        for i in range(0, len(ws), batch):
            chunk = ws[i:i + batch]
            crops = [np.ascontiguousarray(img_s[win.y0:win.y0 + win.h, win.x0:win.x0 + win.w]) for win in chunk]
            preds = predict_batch(crops)
            for win, det in zip(chunk, preds):
                det = drop_internal_edge_boxes(det, win, sw, sh)
                if len(det):
                    det = Detections(window_to_image(det.boxes, win), det.scores, det.cls_ids, det.probs)
                    out.append(det)
            done += len(chunk)
            if progress:
                progress(done / len(wins))
    res = Detections.concat(out)
    res.meta.update({"n_windows": len(wins), "scales": [round(s, 4) for s in scales]})
    return res
