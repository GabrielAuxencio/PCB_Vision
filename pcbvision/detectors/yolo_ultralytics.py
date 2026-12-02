"""Backend YOLO via Ultralytics (pesos .pt — YOLO26/YOLO11/YOLOv8)."""
from __future__ import annotations

import numpy as np

from ..classes import load_class_config, normalize_type
from ..detections import Detections
from .base import Detector, sliced_detect


def build_name_map(model_names: dict, classes=None) -> np.ndarray:
    """Mapeia ids do modelo → ids canônicos via nome (aceita nomes de datasets externos)."""
    classes = classes or load_class_config()
    keys = classes.keys
    lut = np.full(max(model_names) + 1, -1, dtype=int)
    for i, n in model_names.items():
        k = normalize_type(str(n))
        k = classes.external_mapping.get(k, k)
        if k in keys:
            lut[int(i)] = keys.index(k)
    return lut


class UltralyticsYOLODetector(Detector):
    name = "yolo-ultralytics"

    def __init__(self, weights: str, tile: int = 1024, overlap: float = 0.25, conf: float = 0.05,
                 iou: float = 0.6, device: str | None = None, half: bool = False, batch: int = 8):
        from ultralytics import YOLO  # import tardio: dependência opcional
        self.weights = str(weights)
        self.model = YOLO(self.weights)
        self.tile, self.overlap, self.conf, self.iou = tile, overlap, conf, iou
        self.device, self.half, self.batch = device, half, batch
        self.lut = build_name_map(self.model.names)
        if (self.lut < 0).all():
            raise ValueError(f"nenhuma classe do modelo corresponde às classes do PCB Vision: {self.model.names}")

    def _predict(self, crops):
        results = self.model.predict(crops, imgsz=self.tile, conf=self.conf, iou=self.iou, max_det=2000,
                                     device=self.device, half=self.half, verbose=False)
        out = []
        for r in results:
            b = r.boxes
            xyxy = b.xyxy.cpu().numpy()
            conf = b.conf.cpu().numpy()
            cls = self.lut[b.cls.cpu().numpy().astype(int)]
            k = cls >= 0
            out.append(Detections(xyxy[k], conf[k], cls[k]))
        return out

    def detect(self, image_bgr, progress=None):
        return sliced_detect(image_bgr, self._predict, self.tile, self.overlap, batch=self.batch, progress=progress)

    @property
    def info(self):
        return {"backend": self.name, "pesos": self.weights, "tile": self.tile, "overlap": self.overlap,
                "classes_modelo": {int(k): str(v) for k, v in self.model.names.items()}}
