"""Contêiner vetorizado de detecções."""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


@dataclass
class Detections:
    boxes: np.ndarray                       # (N, 4) x1,y1,x2,y2 em pixels da imagem original
    scores: np.ndarray                      # (N,) confiança da classe predita
    cls_ids: np.ndarray                     # (N,) id canônico
    probs: np.ndarray | None = None         # (N, K) distribuição por classe, se o backend fornecer
    meta: dict = field(default_factory=dict)

    def __post_init__(self):
        self.boxes = np.asarray(self.boxes, dtype=np.float64).reshape(-1, 4)
        self.scores = np.asarray(self.scores, dtype=np.float64).reshape(-1)
        self.cls_ids = np.asarray(self.cls_ids, dtype=int).reshape(-1)
        n = len(self.scores)
        if self.probs is not None:
            p = np.asarray(self.probs, dtype=np.float64)
            if p.ndim != 2:
                p = p.reshape(n, -1) if n else p.reshape(0, 0)
            self.probs = p
        assert len(self.boxes) == n and len(self.cls_ids) == n, "tamanhos inconsistentes"

    def __len__(self) -> int:
        return len(self.scores)

    @classmethod
    def empty(cls, n_classes: int | None = None) -> "Detections":
        return cls(np.zeros((0, 4)), np.zeros(0), np.zeros(0, dtype=int),
                   None if n_classes is None else np.zeros((0, n_classes)))

    def subset(self, idx) -> "Detections":
        idx = np.asarray(idx)
        return Detections(self.boxes[idx], self.scores[idx], self.cls_ids[idx],
                          None if self.probs is None else self.probs[idx], dict(self.meta))

    @staticmethod
    def concat(items: list["Detections"]) -> "Detections":
        items = [d for d in items if d is not None]
        if not items:
            return Detections.empty()
        has_p = all(d.probs is not None for d in items) and len({d.probs.shape[1] for d in items}) == 1
        return Detections(
            np.concatenate([d.boxes for d in items]),
            np.concatenate([d.scores for d in items]),
            np.concatenate([d.cls_ids for d in items]),
            np.concatenate([d.probs for d in items]) if has_p else None,
            dict(items[0].meta),
        )
