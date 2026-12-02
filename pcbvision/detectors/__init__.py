"""Fábrica de detectores a partir do arquivo de pesos."""
from __future__ import annotations

from pathlib import Path

from .base import Detector


def load_detector(path: str | Path, **kw) -> Detector:
    path = Path(path)
    ext = path.suffix.lower()
    if ext == ".pt":
        from .yolo_ultralytics import UltralyticsYOLODetector
        return UltralyticsYOLODetector(str(path), **kw)
    if ext == ".onnx":
        from .yolo_onnx import OnnxYOLODetector
        return OnnxYOLODetector(str(path), **kw)
    if ext == ".joblib":
        from .classical import ClassicalDetector
        return ClassicalDetector.load(str(path))
    raise ValueError(f"formato de modelo não suportado: {ext} (use .pt, .onnx ou .joblib)")


__all__ = ["Detector", "load_detector"]
