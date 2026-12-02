"""Pipeline ponta a ponta: imagem → detector → contagem → relatório."""
from __future__ import annotations

import time
from dataclasses import dataclass

import numpy as np

from .classes import ClassConfig, load_class_config
from .counting import CountConfig, CountResult, count_components
from .detections import Detections
from .detectors.base import Detector


@dataclass
class PipelineResult:
    raw: Detections
    counts: CountResult
    timings: dict
    image_size: tuple[int, int]


class PCBVisionPipeline:
    def __init__(self, detector: Detector, classes: ClassConfig | None = None):
        self.detector = detector
        self.classes = classes or load_class_config()

    def detect_raw(self, image_bgr: np.ndarray, progress=None) -> tuple[Detections, float]:
        t0 = time.perf_counter()
        try:
            raw = self.detector.detect(image_bgr, progress=progress)
        except TypeError:
            raw = self.detector.detect(image_bgr)
        return raw, time.perf_counter() - t0

    def count(self, raw: Detections, cfg: CountConfig) -> tuple[CountResult, float]:
        t0 = time.perf_counter()
        res = count_components(raw, cfg, self.classes)
        return res, time.perf_counter() - t0

    def run(self, image_bgr: np.ndarray, cfg: CountConfig | None = None, progress=None) -> PipelineResult:
        cfg = cfg or CountConfig()
        raw, t_det = self.detect_raw(image_bgr, progress)
        res, t_cnt = self.count(raw, cfg)
        h, w = image_bgr.shape[:2]
        return PipelineResult(raw, res, {"deteccao": round(t_det, 3), "contagem": round(t_cnt, 4),
                                         "total": round(t_det + t_cnt, 3)}, (w, h))
