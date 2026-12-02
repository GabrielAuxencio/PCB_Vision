"""Baseline clássico em dois estágios (sem deep learning) — "R-CNN clássico".

Objetivo: permitir treino e avaliação REAIS em máquinas sem GPU e sem PyTorch e servir de
referência inferior para o YOLO. Não substitui o YOLO.

Estágio 1 — mapa semântico por pixel
  Atributos multiescala (skimage.multiscale_basic_features, em Lab, σ ∈ {1,2,4,8,16}) →
  Random Forest com rótulos 0 = fundo e k+1 = NÚCLEO (centro 50%) do componente k.
Propostas de regiões
  (a) ilhas do mapa de probabilidade (vários limiares × fatores de expansão) — boas para passivos;
  (b) Selective Search (OpenCV contrib) a 1200 px — boa para componentes grandes (CIs, conectores).
Estágio 2 — classificador de regiões
  HistGradientBoosting sobre: HOG 32×32 (orientação canônica), estatísticas Lab (caixa, núcleo,
  anel, grade 3×3, relativas à mediana da placa), probabilidades médias do estágio 1 (caixa,
  núcleo, anel) e geometria (inclusive tamanho relativo ao componente típico da placa).
  Saída: P(fundo), P(classe k). Caixas finais = propostas (sem regressão).
"""
from __future__ import annotations

from dataclasses import dataclass, field

import cv2
import numpy as np

from ..detections import Detections
from .base import Detector


@dataclass
class ClassicalParams:
    work_long: int = 1600
    max_upscale: float = 2.0
    sigma_min: float = 1.0
    sigma_max: float = 16.0
    core_frac: float = 0.5
    bg_ring_px: int = 2
    blob_thresholds: tuple = (0.5, 0.65, 0.8)
    class_thresholds: tuple = (0.15, 0.3)
    blob_factors: tuple = (1.0, 1.5, 2.0, 2.6)
    blob_min_area: int = 4
    ss_long: int = 1200
    ss_max: int = 12000
    min_box_px: float = 4.0
    min_score: float = 0.02
    extra: dict = field(default_factory=dict)


# ----------------------------------------------------------------------------- estágio 1
def work_scale(h: int, w: int, p: ClassicalParams) -> float:
    return min(p.max_upscale, p.work_long / max(h, w))


def resize_to_work(img_bgr: np.ndarray, p: ClassicalParams) -> tuple[np.ndarray, float]:
    h, w = img_bgr.shape[:2]
    s = work_scale(h, w, p)
    interp = cv2.INTER_AREA if s < 1 else cv2.INTER_CUBIC
    return cv2.resize(img_bgr, (max(1, round(w * s)), max(1, round(h * s))), interpolation=interp), s


def pixel_features_from_work(im_s: np.ndarray, p: ClassicalParams) -> np.ndarray:
    from skimage.feature import multiscale_basic_features
    lab = cv2.cvtColor(im_s, cv2.COLOR_BGR2LAB).astype(np.float32) / 255.0
    f = multiscale_basic_features(lab, channel_axis=-1, intensity=True, edges=True, texture=True,
                                  sigma_min=p.sigma_min, sigma_max=p.sigma_max)
    return f.astype(np.float32, copy=False)


def pixel_features(img_bgr: np.ndarray, p: ClassicalParams) -> tuple[np.ndarray, float]:
    im_s, s = resize_to_work(img_bgr, p)
    return pixel_features_from_work(im_s, p), s


def label_map(shape_hw, boxes_s: np.ndarray, cls_ids: np.ndarray, ignore_s: np.ndarray,
              p: ClassicalParams) -> np.ndarray:
    """−1 = não amostrar, 0 = fundo, k+1 = núcleo da classe k. Caixas já na escala de trabalho."""
    H, W = shape_hw
    lab = np.zeros((H, W), dtype=np.int16)
    allb = np.concatenate([boxes_s, ignore_s]) if len(ignore_s) else boxes_s
    r = p.bg_ring_px
    for (x1, y1, x2, y2) in allb:
        lab[max(0, int(y1) - r):min(H, int(np.ceil(y2)) + r), max(0, int(x1) - r):min(W, int(np.ceil(x2)) + r)] = -1
    m = (1 - p.core_frac) / 2
    areas = (boxes_s[:, 2] - boxes_s[:, 0]) * (boxes_s[:, 3] - boxes_s[:, 1]) if len(boxes_s) else np.zeros(0)
    for i in np.argsort(-areas):  # maiores primeiro; menores sobrescrevem
        x1, y1, x2, y2 = boxes_s[i]
        bw, bh = x2 - x1, y2 - y1
        cx1, cy1 = int(round(x1 + m * bw)), int(round(y1 + m * bh))
        cx2, cy2 = max(cx1 + 1, int(round(x2 - m * bw))), max(cy1 + 1, int(round(y2 - m * bh)))
        lab[max(0, cy1):min(H, cy2), max(0, cx1):min(W, cx2)] = int(cls_ids[i]) + 1
    return lab


def predict_proba_map(model, feats: np.ndarray, n_out: int, chunk: int = 250_000) -> np.ndarray:
    H, W, F = feats.shape
    X = feats.reshape(-1, F)
    full = np.zeros((X.shape[0], n_out), dtype=np.float32)
    cols = model.classes_.astype(int)
    for i in range(0, X.shape[0], chunk):
        full[i:i + chunk, cols] = model.predict_proba(X[i:i + chunk])
    return full.reshape(H, W, n_out)


# ----------------------------------------------------------------------------- propostas
def blob_proposals(P: np.ndarray, p: ClassicalParams) -> tuple[np.ndarray, float]:
    """Caixas (escala de trabalho) a partir das ilhas do mapa; também devolve a área típica das ilhas."""
    fg = 1.0 - P[..., 0]
    lab = P.argmax(-1)
    masks = [(fg > t).astype(np.uint8) for t in p.blob_thresholds]
    masks += [(lab == c).astype(np.uint8) for c in range(1, P.shape[-1])]
    masks += [(P[..., c] > t).astype(np.uint8) for t in p.class_thresholds for c in range(1, P.shape[-1])]
    out, areas = [], []
    for m in masks:
        n, _, st, _ = cv2.connectedComponentsWithStats(m, connectivity=4)
        st = st[1:]
        st = st[st[:, 4] >= p.blob_min_area]
        if len(st) == 0:
            continue
        areas.append(st[:, 4])
        cx, cy = st[:, 0] + st[:, 2] / 2, st[:, 1] + st[:, 3] / 2
        for f in p.blob_factors:
            w, h = st[:, 2] * f, st[:, 3] * f
            out.append(np.c_[cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2])
    typical = float(np.median(np.concatenate(areas))) if areas else 100.0
    return (np.concatenate(out) if out else np.zeros((0, 4))), typical


def ss_proposals(im_s: np.ndarray, p: ClassicalParams) -> np.ndarray:
    if not hasattr(cv2, "ximgproc"):
        return np.zeros((0, 4))
    h, w = im_s.shape[:2]
    r = min(1.0, p.ss_long / max(h, w))
    small = cv2.resize(im_s, (max(1, round(w * r)), max(1, round(h * r))), interpolation=cv2.INTER_AREA)
    ss = cv2.ximgproc.segmentation.createSelectiveSearchSegmentation()
    ss.setBaseImage(small)
    ss.switchToSelectiveSearchFast()
    R = ss.process()[: p.ss_max]
    return np.c_[R[:, 0], R[:, 1], R[:, 0] + R[:, 2], R[:, 1] + R[:, 3]].astype(np.float64) / r


def clean_proposals(boxes: np.ndarray, W: int, H: int, p: ClassicalParams) -> np.ndarray:
    b = boxes.copy()
    b[:, [0, 2]] = np.clip(b[:, [0, 2]], 0, W)
    b[:, [1, 3]] = np.clip(b[:, [1, 3]], 0, H)
    wh = np.c_[b[:, 2] - b[:, 0], b[:, 3] - b[:, 1]]
    b = b[(wh.min(1) >= p.min_box_px) & (wh.max(1) <= 0.9 * max(W, H))]
    q = np.unique(np.round(b / 2).astype(np.int32), axis=0) * 2   # deduplicação por quantização (2 px)
    return q.astype(np.float64)


# ----------------------------------------------------------------------------- estágio 2
_HOG = None


def _hog():
    global _HOG
    if _HOG is None:
        _HOG = cv2.HOGDescriptor((32, 32), (16, 16), (8, 8), (8, 8), 9)
    return _HOG


def _box_means(ii: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Média por canal em caixas inteiras via imagem integral ii (H+1, W+1, C)."""
    x1, y1, x2, y2 = (b[:, i] for i in range(4))
    s = ii[y2, x2] - ii[y1, x2] - ii[y2, x1] + ii[y1, x1]
    area = np.maximum((x2 - x1) * (y2 - y1), 1)[:, None]
    return s / area


def _int_boxes(b, W, H):
    q = np.round(b).astype(int)
    q[:, [0, 2]] = np.clip(q[:, [0, 2]], 0, W)
    q[:, [1, 3]] = np.clip(q[:, [1, 3]], 0, H)
    q[:, 2] = np.maximum(q[:, 2], q[:, 0] + 1)
    q[:, 3] = np.maximum(q[:, 3], q[:, 1] + 1)
    q[:, [0, 2]] = np.clip(q[:, [0, 2]], 0, W)
    q[:, [1, 3]] = np.clip(q[:, [1, 3]], 0, H)
    q[:, 0] = np.minimum(q[:, 0], q[:, 2] - 1)
    q[:, 1] = np.minimum(q[:, 1], q[:, 3] - 1)
    return q


def _scaled(b, f):
    cx, cy = (b[:, 0] + b[:, 2]) / 2, (b[:, 1] + b[:, 3]) / 2
    w, h = (b[:, 2] - b[:, 0]) * f, (b[:, 3] - b[:, 1]) * f
    return np.c_[cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2]


def region_features(im_s: np.ndarray, P: np.ndarray, boxes: np.ndarray, typical_area: float) -> np.ndarray:
    H, W = im_s.shape[:2]
    lab = cv2.cvtColor(im_s, cv2.COLOR_BGR2LAB).astype(np.float64)
    gray = cv2.cvtColor(im_s, cv2.COLOR_BGR2GRAY)
    med = np.median(lab.reshape(-1, 3), axis=0)
    ii_lab = cv2.integral(lab)
    ii_lab2 = cv2.integral(lab * lab)
    ii_p = np.dstack([cv2.integral(P[..., k].astype(np.float64)) for k in range(P.shape[-1])])

    b = _int_boxes(boxes, W, H)
    core = _int_boxes(_scaled(boxes, 0.5), W, H)
    outer = _int_boxes(_scaled(boxes, 1.6), W, H)
    bw, bh = (b[:, 2] - b[:, 0]).astype(float), (b[:, 3] - b[:, 1]).astype(float)
    a_box = bw * bh
    a_out = ((outer[:, 2] - outer[:, 0]) * (outer[:, 3] - outer[:, 1])).astype(float)

    def ring(ii):
        so = _box_means(ii, outer) * a_out[:, None]
        sb = _box_means(ii, b) * a_box[:, None]
        return (so - sb) / np.maximum(a_out - a_box, 1)[:, None]

    m_lab = _box_means(ii_lab, b)
    sd_lab = np.sqrt(np.clip(_box_means(ii_lab2, b) - m_lab ** 2, 0, None))
    feats = [
        np.c_[np.log(bw), np.log(bh), np.log(np.maximum(bw, bh) / np.minimum(bw, bh)),
              np.log(a_box / max(typical_area, 1.0)), (bw >= bh).astype(float), np.log(a_box / (H * W))],
        m_lab - med, sd_lab, _box_means(ii_lab, core) - med, ring(ii_lab) - med, m_lab - ring(ii_lab),
        _box_means(ii_p, b), _box_means(ii_p, core), ring(ii_p),
    ]
    # grade 3×3 de médias Lab (orientação canônica: lado maior na horizontal)
    grid = np.zeros((len(b), 27))
    for gi in range(3):
        for gj in range(3):
            cell = np.c_[b[:, 0] + bw * gj / 3, b[:, 1] + bh * gi / 3, b[:, 0] + bw * (gj + 1) / 3, b[:, 1] + bh * (gi + 1) / 3]
            grid[:, (gi * 3 + gj) * 3:(gi * 3 + gj) * 3 + 3] = _box_means(ii_lab, _int_boxes(cell, W, H)) - med
    vert = bh > bw
    g = grid.reshape(-1, 3, 3, 3)
    g[vert] = g[vert].transpose(0, 2, 1, 3)
    feats.append(g.reshape(-1, 27))
    # HOG
    hog = _hog()
    H_ = np.zeros((len(b), 324), dtype=np.float32)
    for i, (x1, y1, x2, y2) in enumerate(b):
        crop = gray[y1:y2, x1:x2]
        if vert[i]:
            crop = cv2.rotate(crop, cv2.ROTATE_90_CLOCKWISE)
        crop = cv2.resize(crop, (32, 32), interpolation=cv2.INTER_AREA if crop.shape[0] > 32 else cv2.INTER_LINEAR)
        H_[i] = hog.compute(crop).ravel()
    feats.append(H_)
    return np.hstack([np.asarray(f, dtype=np.float32) for f in feats])


def stage1(img_bgr: np.ndarray, rf, p: ClassicalParams, n_out: int):
    im_s, s = resize_to_work(img_bgr, p)
    feats = pixel_features_from_work(im_s, p)
    P = predict_proba_map(rf, feats, n_out)
    return im_s, s, P


def proposals(im_s: np.ndarray, P: np.ndarray, p: ClassicalParams) -> tuple[np.ndarray, float]:
    bp, typical = blob_proposals(P, p)
    sp = ss_proposals(im_s, p)
    H, W = im_s.shape[:2]
    return clean_proposals(np.concatenate([bp, sp]) if len(sp) else bp, W, H, p), typical


class ClassicalDetector(Detector):
    name = "baseline-classico"

    def __init__(self, bundle: dict):
        self.rf = bundle["pixel_model"]
        self.clf = bundle["region_model"]
        self.p: ClassicalParams = bundle["params"]
        self.n_classes = bundle["n_classes"]
        self.meta = bundle.get("meta", {})

    @classmethod
    def load(cls, path: str) -> "ClassicalDetector":
        import joblib
        return cls(joblib.load(path))

    def detect(self, image_bgr: np.ndarray, progress=None) -> Detections:
        K = self.n_classes
        im_s, s, P = stage1(image_bgr, self.rf, self.p, K + 1)
        if progress:
            progress(0.45)
        boxes, typical = proposals(im_s, P, self.p)
        if progress:
            progress(0.75)
        if len(boxes) == 0:
            return Detections.empty(K)
        X = region_features(im_s, P, boxes, typical)
        pr = np.zeros((len(X), K + 1))
        pr[:, self.clf.classes_.astype(int)] = self.clf.predict_proba(X)
        cls = pr[:, 1:].argmax(1)
        score = pr[np.arange(len(pr)), cls + 1]
        k = score >= self.p.min_score
        fgp = pr[k, 1:] / np.maximum(pr[k, 1:].sum(1, keepdims=True), 1e-9)
        det = Detections(boxes[k] / s, score[k], cls[k], fgp)
        h, w = image_bgr.shape[:2]
        det.boxes[:, [0, 2]] = np.clip(det.boxes[:, [0, 2]], 0, w)
        det.boxes[:, [1, 3]] = np.clip(det.boxes[:, [1, 3]], 0, h)
        det.meta.update({"propostas": int(len(boxes))})
        if progress:
            progress(1.0)
        return det

    @property
    def info(self):
        return {"backend": self.name, **self.meta}
