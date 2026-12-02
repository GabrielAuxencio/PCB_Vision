"""Métricas de detecção (AP estilo COCO, P/R/F1) e de contagem, calculadas na imagem inteira."""
from __future__ import annotations

import numpy as np
import pandas as pd

from .geometry import iou_matrix

IOU_THRS = np.round(np.arange(0.5, 0.96, 0.05), 2)


def _match(pb, ps, gb, thr):
    """Casamento guloso por score (COCO). Retorna flags TP na ordem decrescente de score."""
    order = np.argsort(-ps, kind="stable")
    tp = np.zeros(len(pb), dtype=bool)
    if len(gb) == 0 or len(pb) == 0:
        return tp, ps[order]
    M = iou_matrix(pb[order], gb)
    used = np.zeros(len(gb), dtype=bool)
    for i in range(len(order)):
        cand = np.where(~used & (M[i] >= thr))[0]
        if len(cand):
            j = cand[np.argmax(M[i, cand])]
            used[j] = True
            tp[i] = True
    return tp, ps[order]


def average_precision(tp_all: np.ndarray, scores_all: np.ndarray, n_gt: int) -> float:
    """AP com interpolação de 101 pontos (COCO)."""
    if n_gt == 0:
        return float("nan")
    if len(tp_all) == 0:
        return 0.0
    o = np.argsort(-scores_all, kind="stable")
    tp = tp_all[o].astype(float)
    ctp, cfp = np.cumsum(tp), np.cumsum(1 - tp)
    rec = ctp / n_gt
    prec = ctp / np.maximum(ctp + cfp, 1e-12)
    prec = np.maximum.accumulate(prec[::-1])[::-1]
    rs = np.linspace(0, 1, 101)
    idx = np.searchsorted(rec, rs, side="left")
    return float(np.mean([prec[i] if i < len(prec) else 0.0 for i in idx]))


def evaluate(preds: list[dict], gts: list[dict], class_keys: list[str], score_thr: float = 0.25,
             compute_ap: bool = True) -> dict:
    """preds/gts: listas alinhadas por imagem com chaves boxes (N,4), cls (N,), [scores (N,)]."""
    K = len(class_keys)
    rows = []
    for k in range(K):
        n_gt = sum(int((g["cls"] == k).sum()) for g in gts)
        ap_t = []
        for t in (IOU_THRS if compute_ap else []):
            tps, scs = [], []
            for p, g in zip(preds, gts):
                pm, gm = p["cls"] == k, g["cls"] == k
                tp, sc = _match(p["boxes"][pm], p["scores"][pm], g["boxes"][gm], t)
                tps.append(tp); scs.append(sc)
            ap_t.append(average_precision(np.concatenate(tps) if tps else np.zeros(0, bool),
                                          np.concatenate(scs) if scs else np.zeros(0), n_gt))
        # P/R/F1 no limiar de operação, IoU 0.5
        TP = FP = 0
        for p, g in zip(preds, gts):
            pm = (p["cls"] == k) & (p["scores"] >= score_thr)
            tp, _ = _match(p["boxes"][pm], p["scores"][pm], g["boxes"][g["cls"] == k], 0.5)
            TP += int(tp.sum()); FP += int((~tp).sum())
        FN = n_gt - TP
        P = TP / (TP + FP) if TP + FP else float("nan")
        R = TP / n_gt if n_gt else float("nan")
        F1 = 2 * P * R / (P + R) if (TP and P + R) else 0.0
        if not ap_t:
            ap_t = [float("nan")]
        rows.append({"classe": class_keys[k], "n_gt": n_gt, "AP50": ap_t[0], "AP50_95": float(np.nanmean(ap_t)) if (n_gt and compute_ap) else float("nan"),
                     "precisao": P, "recall": R, "F1": F1, "TP": TP, "FP": FP, "FN": FN})
    df = pd.DataFrame(rows)
    valid = df[df.n_gt > 0]
    summary = {"mAP50": float(valid.AP50.mean()), "mAP50_95": float(valid.AP50_95.mean()),
               "score_thr": score_thr}
    return {"per_class": df, "summary": summary}


def counting_metrics(pred_counts: list[dict], gt_counts: list[dict], class_keys: list[str],
                     image_names: list[str]) -> dict:
    rows = []
    for name, pc, gc in zip(image_names, pred_counts, gt_counts):
        for k in class_keys:
            rows.append({"imagem": name, "classe": k, "real": gc.get(k, 0), "previsto": pc.get(k, 0)})
    df = pd.DataFrame(rows)
    df["erro"] = df["previsto"] - df["real"]
    df["erro_abs"] = df["erro"].abs()
    per_class = df.groupby("classe").agg(real_total=("real", "sum"), previsto_total=("previsto", "sum"),
                                         MAE_por_imagem=("erro_abs", "mean")).reindex(class_keys)
    per_class["erro_relativo_total"] = ((per_class["previsto_total"] - per_class["real_total"])
                                        / per_class["real_total"].replace(0, np.nan))
    tot = df.groupby("imagem").agg(real=("real", "sum"), previsto=("previsto", "sum"))
    tot["erro_abs"] = (tot["previsto"] - tot["real"]).abs()
    tot["erro_rel"] = tot["erro_abs"] / tot["real"].replace(0, np.nan)
    return {"detail": df, "per_class": per_class, "per_image": tot,
            "summary": {"MAE_total_por_imagem": float(tot["erro_abs"].mean()),
                        "erro_relativo_medio_total": float(tot["erro_rel"].mean())}}
