#!/usr/bin/env python3
"""Avaliação ponta a ponta (imagem inteira → detector → contagem) para QUALQUER backend.

  python scripts/evaluate.py --model models/baseline_classico.joblib --split test
  python scripts/evaluate.py --model runs/pcb/yolo26s/weights/best.pt --split test

Mede: AP50 e AP50:95 por classe (estilo COCO, sobre as detecções finais pós-deduplicação),
precisão/recall/F1 no limiar de operação, erro de contagem por classe e por imagem, tempo por
imagem. Também gera figuras (AP por classe, contagem real × prevista, exemplos anotados).
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from pcbvision.classes import load_class_config  # noqa: E402
from pcbvision.counting import CountConfig, count_components  # noqa: E402
from pcbvision.detections import Detections  # noqa: E402
from pcbvision.detectors import load_detector  # noqa: E402
from pcbvision.evaluation import counting_metrics, evaluate  # noqa: E402
from pcbvision.visualize import draw_components  # noqa: E402


def gt_for(ann, board, cfg):
    t = ann[(ann.board == board) & ann.keep & (ann.role == "target")]
    return {"boxes": t[["x1", "y1", "x2", "y2"]].to_numpy(float),
            "cls": np.array([cfg.id_of(c) for c in t.cls], int)}


def comps_at(res, thr: float, cfg):
    """Componentes com confiança ≥ thr. Como a deduplicação é gulosa por score, filtrar DEPOIS da
    contagem a um limiar baixo equivale a contar diretamente no limiar thr (ver tests/test_counting.py)."""
    comps = [c for c in res.components if c.conf >= thr]
    if not comps:
        return {"boxes": np.zeros((0, 4)), "scores": np.zeros(0), "cls": np.zeros(0, int)}, comps
    return {"boxes": np.array([x.box for x in comps]), "scores": np.array([x.conf for x in comps]),
            "cls": np.array([cfg.id_of(x.cls) for x in comps])}, comps


def plots(per_class, cnt_pc, out, cfg, title):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    names = [cfg.by_key(k).plural_pt for k in per_class.classe]
    colors = [cfg.by_key(k).color for k in per_class.classe]
    fig, ax = plt.subplots(figsize=(9, 4), dpi=130)
    x = np.arange(len(names))
    b1 = ax.bar(x - 0.2, per_class.AP50.fillna(0), 0.4, color=colors, label="AP50")
    b2 = ax.bar(x + 0.2, per_class.AP50_95.fillna(0), 0.4, color=colors, alpha=0.45, label="AP50:95")
    ax.bar_label(b1, fmt="%.2f", fontsize=7); ax.bar_label(b2, fmt="%.2f", fontsize=7)
    ax.set_xticks(x, names, rotation=25, ha="right"); ax.set_ylim(0, 1)
    ax.set_title(f"AP por classe — {title}"); ax.legend(); ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout(); fig.savefig(out / "ap_por_classe.png"); plt.close(fig)

    fig, ax = plt.subplots(figsize=(9, 4), dpi=130)
    b1 = ax.bar(x - 0.2, cnt_pc.real_total.values, 0.4, color="#9AA5B1", label="Real (anotação)")
    b2 = ax.bar(x + 0.2, cnt_pc.previsto_total.values, 0.4, color=colors, label="Previsto")
    ax.bar_label(b1, fontsize=7); ax.bar_label(b2, fontsize=7)
    ax.set_xticks(x, names, rotation=25, ha="right"); ax.set_yscale("symlog")
    ax.set_title(f"Contagem total real × prevista — {title}"); ax.legend()
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout(); fig.savefig(out / "contagem_real_vs_prevista.png"); plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--data", default="data")
    ap.add_argument("--split", default="test", choices=["train", "val", "test"])
    ap.add_argument("--out", default=None)
    ap.add_argument("--conf", type=float, default=None, help="limiar de operação (padrão: melhor F1 micro no split)")
    ap.add_argument("--tune", action="store_true",
                    help="busca em grade dos parâmetros de pós-processamento (use SOMENTE na validação)")
    ap.add_argument("--params-from", default=None,
                    help="metricas.json da validação: aplica o limiar e o pós-processamento escolhidos lá")
    ap.add_argument("--eval-conf", type=float, default=0.01, help="limiar mínimo para curvas/AP")
    ap.add_argument("--examples", type=int, default=3)
    args = ap.parse_args()

    cfg = load_class_config()
    data = Path(args.data)
    boards = pd.read_csv(data / "processed" / "boards.csv")
    ann = pd.read_csv(data / "processed" / "annotations.csv")
    sel = boards[boards.split == args.split]
    out = Path(args.out or f"reports/eval_{Path(args.model).stem}_{args.split}")
    out.mkdir(parents=True, exist_ok=True)
    det = load_detector(args.model)

    raws, gts, names, times, imgs = [], [], [], [], {}
    mtime = Path(args.model).stat().st_mtime
    for b in sel.itertuples():
        cache = out / "cache" / f"raw_{b.board}.npz"
        z = np.load(cache) if cache.exists() else None
        if z is not None and float(z["mtime"]) == mtime:
            raw = Detections(z["boxes"], z["scores"], z["cls"], z["probs"] if z["probs"].size else None)
            dt = float(z["time"])
        else:
            img = cv2.imread(b.image, cv2.IMREAD_COLOR)
            t0 = time.perf_counter()
            raw = det.detect(img)
            dt = time.perf_counter() - t0
            cache.parent.mkdir(exist_ok=True)
            np.savez_compressed(cache, boxes=raw.boxes, scores=raw.scores, cls=raw.cls_ids,
                                probs=raw.probs if raw.probs is not None else np.zeros(0), time=dt, mtime=mtime)
        times.append(dt)
        raws.append(raw); gts.append(gt_for(ann, b.board, cfg)); names.append(b.board)
        imgs[b.board] = b.image
        print(f"[{args.split}] {b.board:24s} bruto={len(raw):5d}  gt={len(gts[-1]['cls']):4d}  {times[-1]:.1f}s", flush=True)

    gt_counts = [{k: int((g["cls"] == i).sum()) for i, k in enumerate(cfg.keys)} for g in gts]
    pp = {"nms_iou": 0.5, "ios_thr": 0.85, "cross_iou": 0.6}
    fixed_thr = args.conf
    if args.params_from:
        prev = json.loads(Path(args.params_from).read_text())
        pp = prev.get("pos_processamento", pp)
        fixed_thr = prev["limiar_operacao"] if fixed_thr is None else fixed_thr

    def sweep_for(pp_):
        lows_ = [count_components(r, CountConfig(det_conf=args.eval_conf, cls_conf=0.5, **pp_), cfg) for r in raws]
        rows = []
        for t in np.round(np.r_[np.arange(0.05, 0.951, 0.05), [0.97, 0.99]], 2):
            preds = [comps_at(r, t, cfg)[0] for r in lows_]
            pc = evaluate(preds, gts, cfg.keys, score_thr=t, compute_ap=False)["per_class"]
            P_ = pc.TP.sum() / max(pc.TP.sum() + pc.FP.sum(), 1)
            R_ = pc.TP.sum() / max(pc.n_gt.sum(), 1)
            mae = float(np.mean([abs(len(p["cls"]) - len(g["cls"])) for p, g in zip(preds, gts)]))
            rows.append({"limiar": t, "F1_micro": 2 * P_ * R_ / max(P_ + R_, 1e-9),
                         "F1_macro": float(pc[pc.n_gt > 0].F1.mean()), "precisao_micro": P_, "recall_micro": R_,
                         "MAE_contagem_total": mae, **pp_})
        return lows_, pd.DataFrame(rows)

    if args.tune:
        grid = [{"nms_iou": a, "ios_thr": b, "cross_iou": c} for a in (0.3, 0.4, 0.5) for b in (0.6, 0.75, 0.85)
                for c in (0.3, 0.45, 0.6)]
        allsw = pd.concat([sweep_for(g)[1] for g in grid], ignore_index=True)
        allsw.to_csv(out / "busca_pos_processamento.csv", index=False)
        best = allsw.loc[allsw.F1_micro.idxmax()]
        pp = {k: float(best[k]) for k in ("nms_iou", "ios_thr", "cross_iou")}
        print("[tune] pós-processamento escolhido:", pp)
    lows, sweep = sweep_for(pp)
    sweep.to_csv(out / "varredura_limiar.csv", index=False)
    # critério: F1 micro (todas as detecções) — equilibra FP e FN, o que também reduz o erro de contagem
    thr = fixed_thr if fixed_thr is not None else float(sweep.loc[sweep.F1_micro.idxmax(), "limiar"])
    thr_src = ("validação (--params-from)" if args.params_from else "argumento --conf") if fixed_thr is not None \
        else f"melhor F1 micro neste conjunto ({args.split})"

    # AP sobre detecções finais com limiar mínimo; P/R/F1 e contagem no limiar de operação
    preds_low = [comps_at(r, args.eval_conf, cfg)[0] for r in lows]
    ev = evaluate(preds_low, gts, cfg.keys, score_thr=thr)
    per_class = ev["per_class"]
    results = [count_components(r, CountConfig(det_conf=thr, cls_conf=max(thr, 0.5), **pp), cfg) for r in raws]
    pred_counts = [r.counts() for r in results]
    cm = counting_metrics(pred_counts, gt_counts, cfg.keys, names)

    per_class.to_csv(out / "metricas_por_classe.csv", index=False)
    cm["per_class"].to_csv(out / "contagem_por_classe.csv")
    cm["per_image"].to_csv(out / "contagem_por_imagem.csv")
    cm["detail"].to_csv(out / "contagem_detalhe.csv", index=False)
    summary = {"modelo": args.model, "backend": det.info.get("backend"), "split": args.split,
               "imagens": len(names), "placas": names, **ev["summary"], "limiar_operacao": thr,
               "origem_limiar": thr_src, "pos_processamento": pp, **cm["summary"],
               "tempo_medio_por_imagem_s": float(np.mean(times)),
               "incertos_no_limiar": int(sum(r.totals["incertos"] for r in results)),
               "detectados_no_limiar": int(sum(r.totals["detectados"] for r in results))}
    (out / "metricas.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False))
    plots(per_class, cm["per_class"], out, cfg, f"{args.split} ({len(names)} placas)")

    for name, res in list(zip(names, results))[: args.examples]:
        img = cv2.imread(imgs[name], cv2.IMREAD_COLOR)
        vis = draw_components(img, res, cfg, show_labels=True, show_conf=False)
        h, w = vis.shape[:2]; s = min(1.0, 1800 / max(h, w))
        cv2.imwrite(str(out / f"exemplo_{name}.jpg"), cv2.resize(vis, (int(w * s), int(h * s))),
                    [cv2.IMWRITE_JPEG_QUALITY, 88])

    pd.set_option("display.width", 200)
    print(per_class.round(3).to_string(index=False))
    print(cm["per_class"].round(3).to_string())
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
