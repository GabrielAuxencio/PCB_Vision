"""Backend YOLO exportado para ONNX, executado com onnxruntime (sem PyTorch).

Suporta as duas saídas do Ultralytics:
  • (1, 4+nc, N)  — YOLOv8/YOLO11 (e YOLO26 exportado com end2end=False): requer NMS.
  • (1, N, 6)     — YOLO26 end-to-end (padrão): [x1, y1, x2, y2, score, cls], sem NMS.
"""
from __future__ import annotations

import ast

import cv2
import numpy as np

from ..classes import load_class_config
from ..detections import Detections
from ..geometry import nms
from .base import Detector, sliced_detect
from .yolo_ultralytics import build_name_map


def letterbox(img: np.ndarray, new_hw: tuple[int, int], color=(114, 114, 114)):
    h, w = img.shape[:2]
    r = min(new_hw[0] / h, new_hw[1] / w)
    nh, nw = int(round(h * r)), int(round(w * r))
    resized = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_LINEAR if r > 1 else cv2.INTER_AREA)
    top = (new_hw[0] - nh) // 2
    left = (new_hw[1] - nw) // 2
    out = np.full((new_hw[0], new_hw[1], 3), color, dtype=np.uint8)
    out[top:top + nh, left:left + nw] = resized
    return out, r, (left, top)


def decode_yolo_output(out: np.ndarray, nc: int, conf_thr: float, iou_thr: float) -> tuple[np.ndarray, ...]:
    """Decodifica a saída bruta de UMA imagem. Retorna (xyxy, score, cls) no espaço da entrada da rede."""
    a = np.asarray(out)
    if a.ndim == 3:
        a = a[0]
    if a.shape[-1] == 6 and a.shape[0] != 4 + nc:               # end-to-end
        k = a[:, 4] >= conf_thr
        return a[k, :4].astype(np.float64), a[k, 4].astype(np.float64), a[k, 5].astype(int)
    if a.shape[0] == 4 + nc:                                    # (4+nc, N) → (N, 4+nc)
        a = a.T
    if a.shape[1] != 4 + nc:
        raise ValueError(f"formato de saída ONNX inesperado: {out.shape} para nc={nc}")
    sc = a[:, 4:]
    cls = sc.argmax(1)
    conf = sc[np.arange(len(sc)), cls]
    k = conf >= conf_thr
    xywh, conf, cls = a[k, :4], conf[k], cls[k]
    xyxy = np.stack([xywh[:, 0] - xywh[:, 2] / 2, xywh[:, 1] - xywh[:, 3] / 2,
                     xywh[:, 0] + xywh[:, 2] / 2, xywh[:, 1] + xywh[:, 3] / 2], 1)
    if len(xyxy) == 0:
        return xyxy, conf, cls
    off = cls[:, None] * 1e5                                    # NMS por classe via deslocamento
    keep = nms(xyxy + off, conf, iou_thr)
    return xyxy[keep], conf[keep], cls[keep]


class OnnxYOLODetector(Detector):
    name = "yolo-onnx"

    def __init__(self, path: str, tile: int = 1024, overlap: float = 0.25, conf: float = 0.05, iou: float = 0.6,
                 names: dict | None = None, providers: list[str] | None = None):
        import onnxruntime as ort
        self.path = str(path)
        self.sess = ort.InferenceSession(self.path, providers=providers or ["CPUExecutionProvider"])
        self.inp = self.sess.get_inputs()[0]
        meta = self.sess.get_modelmeta().custom_metadata_map or {}
        if names is None and "names" in meta:
            names = ast.literal_eval(meta["names"])               # literal seguro (dict de str)
        if names is None:
            names = {i: k for i, k in enumerate(load_class_config().keys)}
        self.names = {int(k): str(v) for k, v in names.items()}
        self.nc = len(self.names)
        self.lut = build_name_map(self.names)
        shp = self.inp.shape
        fixed = all(isinstance(s, int) for s in shp[2:])
        self.hw = (int(shp[2]), int(shp[3])) if fixed else (tile, tile)
        self.tile, self.overlap, self.conf, self.iou = tile, overlap, conf, iou

    def _predict(self, crops):
        out = []
        for crop in crops:
            lb, r, (dx, dy) = letterbox(crop, self.hw)
            x = lb[:, :, ::-1].transpose(2, 0, 1)[None].astype(np.float32) / 255.0
            raw = self.sess.run(None, {self.inp.name: np.ascontiguousarray(x)})[0]
            xyxy, conf, cls = decode_yolo_output(raw, self.nc, self.conf, self.iou)
            xyxy = (xyxy - np.array([dx, dy, dx, dy])) / r
            mapped = self.lut[np.clip(cls, 0, len(self.lut) - 1)] if len(cls) else cls
            k = mapped >= 0
            out.append(Detections(xyxy[k], conf[k], mapped[k]))
        return out

    def detect(self, image_bgr, progress=None):
        return sliced_detect(image_bgr, self._predict, self.tile, self.overlap, batch=4, progress=progress)

    @property
    def info(self):
        return {"backend": self.name, "pesos": self.path, "entrada": list(self.hw), "classes_modelo": self.names}
