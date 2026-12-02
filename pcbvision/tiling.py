"""Geração de janelas (tiles) multi-escala — usada no treino e na inferência fatiada.

Convenção: uma imagem de lado maior L é reamostrada em escalas s ∈ {1, 1/2, 1/4, ...}
enquanto L·s > tile; por fim inclui-se a "visão global" (lado maior = tile). Em cada escala,
a imagem é varrida com janelas tile×tile e sobreposição `overlap` (fração do tile).
Treino e inferência usam a MESMA pirâmide, de modo que o modelo vê, em produção, a mesma
distribuição de tamanhos aparentes vista no treino.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Window:
    scale: float      # fator aplicado à imagem original
    x0: int           # canto superior esquerdo, em pixels da imagem JÁ reescalada
    y0: int
    w: int
    h: int
    is_global: bool = False


def _starts(length: int, tile: int, stride: int) -> list[int]:
    if length <= tile:
        return [0]
    xs = list(range(0, length - tile + 1, stride))
    if xs[-1] + tile < length:
        xs.append(length - tile)
    return xs


def pyramid_scales(width: int, height: int, tile: int, max_levels: int = 4,
                   min_scale: float = 0.0) -> list[float]:
    """Escalas em potências de 1/2 (≥ min_scale) + escala global (lado maior = tile)."""
    long_side = max(width, height)
    if long_side <= tile:
        return [1.0]
    scales = []
    s = 1.0
    while long_side * s > tile * 1.25 and len(scales) < max_levels:
        if s >= min_scale:
            scales.append(s)
        s /= 2
    g = tile / long_side
    if not scales or abs(scales[-1] - g) > 1e-6:
        scales.append(g)
    return scales


def make_windows(width: int, height: int, tile: int = 1024, overlap: float = 0.25,
                 scales: list[float] | None = None) -> list[Window]:
    if scales is None:
        scales = pyramid_scales(width, height, tile)
    stride = max(1, int(round(tile * (1 - overlap))))
    g = min(1.0, tile / max(width, height))
    wins: list[Window] = []
    for s in scales:
        sw, sh = max(1, int(round(width * s))), max(1, int(round(height * s)))
        is_global = abs(s - g) < 1e-6
        for y0 in _starts(sh, tile, stride):
            for x0 in _starts(sw, tile, stride):
                wins.append(Window(scale=s, x0=x0, y0=y0, w=min(tile, sw - x0), h=min(tile, sh - y0),
                                   is_global=is_global))
    return wins


def boxes_to_window(boxes: np.ndarray, win: Window) -> tuple[np.ndarray, np.ndarray]:
    """Projeta caixas da imagem original para a janela. Retorna (caixas_recortadas, fração_visível)."""
    b = np.asarray(boxes, dtype=np.float64).reshape(-1, 4) * win.scale
    b[:, [0, 2]] -= win.x0
    b[:, [1, 3]] -= win.y0
    area = np.clip(b[:, 2] - b[:, 0], 0, None) * np.clip(b[:, 3] - b[:, 1], 0, None)
    c = b.copy()
    c[:, [0, 2]] = np.clip(c[:, [0, 2]], 0, win.w)
    c[:, [1, 3]] = np.clip(c[:, [1, 3]], 0, win.h)
    carea = np.clip(c[:, 2] - c[:, 0], 0, None) * np.clip(c[:, 3] - c[:, 1], 0, None)
    vis = np.where(area > 0, carea / np.maximum(area, 1e-12), 0.0)
    return c, vis


def window_to_image(boxes: np.ndarray, win: Window) -> np.ndarray:
    """Converte caixas no referencial da janela de volta para a imagem original."""
    b = np.asarray(boxes, dtype=np.float64).reshape(-1, 4).copy()
    b[:, [0, 2]] += win.x0
    b[:, [1, 3]] += win.y0
    return b / win.scale
