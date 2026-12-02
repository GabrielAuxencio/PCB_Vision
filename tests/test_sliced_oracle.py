"""Teste ponta a ponta da inferência fatiada: um 'detector oráculo' devolve, em cada janela, as caixas
verdadeiras visíveis nela. Após a fusão de janelas/escalas e a contagem, cada objeto deve aparecer
exatamente uma vez — valida remoção de bordas internas, mapeamento de coordenadas e deduplicação."""
import numpy as np

from pcbvision.counting import CountConfig, count_components
from pcbvision.detections import Detections
from pcbvision.detectors.base import sliced_detect
from pcbvision.geometry import iou_matrix


def test_oracle_counts_each_object_once():
    rng = np.random.default_rng(0)
    W, H = 4000, 2600
    n = 250
    xy = rng.uniform(0, [W - 300, H - 300], (n, 2))
    wh = np.where(rng.uniform(size=(n, 1)) < 0.9, rng.uniform(12, 60, (n, 2)), rng.uniform(200, 700, (n, 2)))
    gt = np.c_[xy, xy + wh]
    keep = [0]
    for i in range(1, n):            # evita objetos sobrepostos no GT
        if iou_matrix(gt[i:i + 1], gt[keep]).max() == 0:
            keep.append(i)
    gt = gt[keep]
    cls = rng.integers(0, 8, len(gt))
    img = np.zeros((H, W, 3), np.uint8)
    state = {"scale_crops": []}

    from pcbvision.tiling import make_windows, pyramid_scales
    wins = make_windows(W, H, 1024, 0.25, pyramid_scales(W, H, 1024))
    it = iter(wins)

    def oracle(crops):
        out = []
        for _ in crops:
            win = next(it)
            b = gt * win.scale - [win.x0, win.y0, win.x0, win.y0]
            inside = (b[:, 0] >= 0) & (b[:, 1] >= 0) & (b[:, 2] <= win.w) & (b[:, 3] <= win.h)
            # objeto cortado → oráculo devolve o fragmento visível (pior caso realista)
            cut = ~inside & (b[:, 2] > 0) & (b[:, 3] > 0) & (b[:, 0] < win.w) & (b[:, 1] < win.h)
            bb = b.copy()
            bb[:, [0, 2]] = bb[:, [0, 2]].clip(0, win.w); bb[:, [1, 3]] = bb[:, [1, 3]].clip(0, win.h)
            sel = inside | cut
            sc = np.where(inside, 0.9, 0.6)[sel]
            out.append(Detections(bb[sel], sc, cls[sel]))
        state["scale_crops"].append(len(crops))
        return out

    raw = sliced_detect(img, oracle, tile=1024, overlap=0.25, batch=4)
    res = count_components(raw, CountConfig(det_conf=0.1, cls_conf=0.5))
    pred = np.array([c.box for c in res.components])
    M = iou_matrix(gt, pred)
    assert len(pred) == len(gt), (len(pred), len(gt))
    assert (M.max(1) > 0.95).all()
