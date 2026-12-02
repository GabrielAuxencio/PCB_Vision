#!/usr/bin/env python3
"""Treina o baseline clássico em dois estágios (CPU, sem PyTorch).

  python scripts/train_classical.py --data data --out models/baseline_classico.joblib

1. Estágio 1 (pixel RF) com o conjunto de TREINO; mapas de probabilidade "out-of-fold" (3 folds por
   placa física) para as imagens de treino, evitando que o estágio 2 aprenda com mapas superajustados.
2. Propostas + atributos de região; rótulos por IoU com a anotação (≥ 0,55 → classe; < 0,3 → fundo).
3. Estágio 2 (HistGradientBoosting); validação no conjunto de VALIDAÇÃO.
A avaliação final no TESTE é feita por scripts/evaluate.py, igual para qualquer backend.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import cv2
import joblib
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from pcbvision.classes import load_class_config  # noqa: E402
from pcbvision.detectors.classical import (ClassicalParams, label_map, pixel_features_from_work,  # noqa: E402
                                           predict_proba_map, proposals, region_features, resize_to_work)
from pcbvision.geometry import iou_matrix  # noqa: E402

LOG_T0 = time.time()


def log(*a):
    print(f"[{time.time() - LOG_T0:6.0f}s]", *a, flush=True)


def board_gt(ann, board, cfg):
    sub = ann[(ann.board == board) & ann.keep]
    tg, ig = sub[sub.role == "target"], sub[sub.role == "ignore"]
    return (tg[["x1", "y1", "x2", "y2"]].to_numpy(float), np.array([cfg.id_of(c) for c in tg.cls], int),
            ig[["x1", "y1", "x2", "y2"]].to_numpy(float))


def make_rf(args, n_jobs=-1):
    from sklearn.ensemble import RandomForestClassifier
    return RandomForestClassifier(n_estimators=args.trees, min_samples_leaf=args.min_leaf, max_features="sqrt",
                                  max_samples=args.max_samples, class_weight="balanced_subsample",
                                  n_jobs=n_jobs, random_state=args.seed)


def jitter_boxes(b, rng, n=2, amp=0.08):
    out = []
    for _ in range(n):
        w, h = b[:, 2] - b[:, 0], b[:, 3] - b[:, 1]
        d = rng.uniform(-amp, amp, size=(len(b), 4)) * np.c_[w, h, w, h]
        out.append(b + d)
    return np.concatenate(out) if out else np.zeros((0, 4))


def region_samples(im_s, s, P, gt_b, gt_c, ign_b, p, rng, n_bg, pos_iou, neg_iou, add_gt=True):
    props, typical = proposals(im_s, P, p)
    G = gt_b * s
    if add_gt and len(G):
        props = np.concatenate([props, G, jitter_boxes(G, rng)])
    if len(G):
        M = iou_matrix(props, G)
        best = M.argmax(1)
        miou = M.max(1)
    else:
        best, miou = np.zeros(len(props), int), np.zeros(len(props))
    y = np.full(len(props), -1, dtype=int)
    pos = miou >= pos_iou
    y[pos] = gt_c[best[pos]] + 1
    neg = miou < neg_iou
    if len(ign_b):
        neg &= iou_matrix(props, ign_b * s).max(1) < 0.3
    nidx = np.flatnonzero(neg)
    if len(nidx) > n_bg:
        nidx = rng.choice(nidx, n_bg, replace=False)
    y_sel = np.zeros(len(props), dtype=bool)
    y_sel[np.flatnonzero(pos)] = True
    y_sel[nidx] = True
    y[nidx] = 0
    idx = np.flatnonzero(y_sel)
    X = region_features(im_s, P, props[idx], typical)
    return X, y[idx], len(props)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data")
    ap.add_argument("--out", default="models/baseline_classico.joblib")
    ap.add_argument("--reports", default="reports/baseline")
    ap.add_argument("--work-long", type=int, default=1600)
    ap.add_argument("--n-bg-px", type=int, default=12000, help="pixels de fundo por imagem (estágio 1)")
    ap.add_argument("--n-cls-px", type=int, default=2500, help="pixels por classe por imagem (estágio 1)")
    ap.add_argument("--n-bg-reg", type=int, default=4000, help="regiões de fundo por imagem (estágio 2)")
    ap.add_argument("--trees", type=int, default=40)
    ap.add_argument("--min-leaf", type=int, default=20)
    ap.add_argument("--max-samples", type=float, default=0.3)
    ap.add_argument("--folds", type=int, default=3)
    ap.add_argument("--pos-iou", type=float, default=0.55)
    ap.add_argument("--neg-iou", type=float, default=0.3)
    ap.add_argument("--hgb-iter", type=int, default=400)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--cache-dir", default=None)
    args = ap.parse_args()

    from sklearn.ensemble import HistGradientBoostingClassifier

    cfg = load_class_config()
    K = len(cfg.keys)
    data = Path(args.data)
    rep = Path(args.reports); rep.mkdir(parents=True, exist_ok=True)
    cache = Path(args.cache_dir or data / "processed" / "classical_cache"); cache.mkdir(parents=True, exist_ok=True)
    boards = pd.read_csv(data / "processed" / "boards.csv")
    ann = pd.read_csv(data / "processed" / "annotations.csv")
    p = ClassicalParams(work_long=args.work_long)
    rng = np.random.default_rng(args.seed)
    train = boards[boards.split == "train"].reset_index(drop=True)
    val = boards[boards.split == "val"].reset_index(drop=True)

    # ---------------- estágio 1: amostras de pixels por placa
    px = {}
    for b in train.itertuples():
        f = cache / f"px_{b.board}.npz"
        if f.exists():
            z = np.load(f); px[b.board] = (z["X"], z["y"]); continue
        img = cv2.imread(b.image, cv2.IMREAD_COLOR)
        im_s, s = resize_to_work(img, p)
        feats = pixel_features_from_work(im_s, p)
        gb, gc, ib = board_gt(ann, b.board, cfg)
        lab = label_map(feats.shape[:2], gb * s, gc, ib * s, p).ravel()
        Xs, ys = [], []
        for v in np.unique(lab):
            if v < 0:
                continue
            idx = np.flatnonzero(lab == v)
            k = args.n_bg_px if v == 0 else args.n_cls_px
            if len(idx) > k:
                idx = rng.choice(idx, k, replace=False)
            Xs.append(feats.reshape(-1, feats.shape[-1])[idx]); ys.append(np.full(len(idx), v, np.int16))
        px[b.board] = (np.concatenate(Xs), np.concatenate(ys))
        np.savez_compressed(f, X=px[b.board][0], y=px[b.board][1])
        log("amostras px", b.board, len(px[b.board][1]))

    def fit_rf(board_list, n_jobs=-1):
        X = np.concatenate([px[x][0] for x in board_list]); y = np.concatenate([px[x][1] for x in board_list])
        return make_rf(args, n_jobs).fit(X, y)

    t = time.time()
    rf_full = fit_rf(train.board.tolist())
    t_rf = time.time() - t
    log(f"RF estágio 1 (completo) treinado em {t_rf:.0f}s")

    # folds por grupo físico para mapas out-of-fold
    groups = sorted(train.group.unique())
    order = np.random.default_rng(args.seed).permutation(len(groups))
    fold_of = {groups[g]: i % args.folds for i, g in enumerate(order)}
    train["fold"] = train.group.map(fold_of)

    def stage1_P(img, rf):
        im_s, s = resize_to_work(img, p)
        feats = pixel_features_from_work(im_s, p)
        return im_s, s, predict_proba_map(rf, feats, K + 1)

    # ---------------- estágio 2: amostras de regiões
    Xr, yr, src = [], [], []
    for fold in range(args.folds):
        tr_boards = train[train.fold != fold].board.tolist()
        rf_k = fit_rf(tr_boards)
        log(f"RF fold {fold} treinado ({len(tr_boards)} placas)")
        for b in train[train.fold == fold].itertuples():
            f = cache / f"reg_{b.board}.npz"
            if f.exists():
                z = np.load(f); Xr.append(z["X"]); yr.append(z["y"]); src += [b.board] * len(z["y"]); continue
            img = cv2.imread(b.image, cv2.IMREAD_COLOR)
            im_s, s, P = stage1_P(img, rf_k)
            gb, gc, ib = board_gt(ann, b.board, cfg)
            X, y, n_prop = region_samples(im_s, s, P, gb, gc, ib, p, rng, args.n_bg_reg, args.pos_iou, args.neg_iou)
            np.savez_compressed(f, X=X, y=y)
            Xr.append(X); yr.append(y); src += [b.board] * len(y)
            log(f"regiões {b.board:24s} propostas={n_prop:6d} amostras={len(y):6d} pos={(y > 0).sum()}")
        del rf_k
    Xr, yr = np.concatenate(Xr), np.concatenate(yr)
    dist = {("fundo" if v == 0 else cfg.keys[v - 1]): int((yr == v).sum()) for v in np.unique(yr)}
    log("amostras de regiões:", dist)

    # pesos: equilibra classes raras sem anular o fundo
    cnt = np.bincount(yr, minlength=K + 1).astype(float)
    w_cls = np.where(cnt > 0, (cnt[1:].mean() / np.maximum(cnt, 1)) ** 0.5, 0)
    w_cls[0] = 1.0
    t = time.time()
    clf = HistGradientBoostingClassifier(max_iter=args.hgb_iter, learning_rate=0.08, max_leaf_nodes=48,
                                         l2_regularization=1.0, early_stopping=True, validation_fraction=0.1,
                                         n_iter_no_change=25, random_state=args.seed)
    clf.fit(Xr, yr, sample_weight=w_cls[yr])
    t_hgb = time.time() - t
    log(f"HGB estágio 2 treinado em {t_hgb:.0f}s ({clf.n_iter_} iterações)")

    meta = {"modelo": "baseline clássico: RF por pixel + propostas (ilhas + Selective Search) + HGB por região",
            "treino_placas": int(len(train)), "amostras_regioes": dist, "rf_arvores": args.trees,
            "hgb_iteracoes": int(clf.n_iter_), "work_long": args.work_long,
            "tempo_treino_s": {"rf": round(t_rf, 1), "hgb": round(t_hgb, 1)}, "seed": args.seed}
    bundle = {"pixel_model": rf_full, "region_model": clf, "params": p, "n_classes": K,
              "class_keys": cfg.keys, "meta": meta}
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(bundle, args.out, compress=3)
    (rep / "train_meta.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False))
    log(f"modelo salvo em {args.out} ({Path(args.out).stat().st_size / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
