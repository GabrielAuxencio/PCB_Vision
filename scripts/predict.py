#!/usr/bin/env python3
"""Inferência em lote pela linha de comando (mesmo pipeline do app).

  python scripts/predict.py --model models/baseline_classico.joblib --source fotos/ --out saidas/
Para cada imagem gera: <nome>_anotada.png, <nome>_componentes.csv, <nome>_resumo.csv, <nome>.json
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import cv2

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from pcbvision.counting import CountConfig  # noqa: E402
from pcbvision.detectors import load_detector  # noqa: E402
from pcbvision.pipeline import PCBVisionPipeline  # noqa: E402
from pcbvision.report import build_report, components_table, summary_table, to_csv_bytes, to_json_bytes  # noqa: E402
from pcbvision.visualize import draw_components  # noqa: E402

IMG_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--source", required=True, help="imagem ou pasta")
    ap.add_argument("--out", default="outputs")
    ap.add_argument("--conf", type=float, default=None, help="limiar de detecção (padrão: cartão do modelo ou 0.25)")
    ap.add_argument("--cls-conf", type=float, default=None, help="limiar de classificação (padrão: cartão ou 0.5)")
    args = ap.parse_args()

    src = Path(args.source)
    files = [src] if src.is_file() else sorted(p for p in src.rglob("*") if p.suffix.lower() in IMG_EXT)
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    pipe = PCBVisionPipeline(load_detector(args.model))
    card_path = Path(args.model).with_suffix(".json")
    card = json.loads(card_path.read_text(encoding="utf-8")) if card_path.exists() else {}
    rec = card.get("limiares_recomendados", {})
    pp = card.get("pos_processamento_recomendado") or {}
    cfg = CountConfig(det_conf=args.conf if args.conf is not None else rec.get("deteccao", 0.25),
                      cls_conf=args.cls_conf if args.cls_conf is not None else rec.get("classificacao", 0.5),
                      **{k: v for k, v in pp.items() if k in ("nms_iou", "ios_thr", "cross_iou")})
    print(f"[config] {cfg}")
    for f in files:
        img = cv2.imread(str(f), cv2.IMREAD_COLOR)
        if img is None:
            print(f"[erro] não foi possível ler {f}")
            continue
        r = pipe.run(img, cfg)
        cv2.imwrite(str(out / f"{f.stem}_anotada.png"), draw_components(img, r.counts))
        (out / f"{f.stem}_componentes.csv").write_bytes(to_csv_bytes(components_table(r.counts)))
        (out / f"{f.stem}_resumo.csv").write_bytes(to_csv_bytes(summary_table(r.counts)))
        rep = build_report(r.counts, image_name=f.name, image_size=r.image_size,
                           model_info=pipe.detector.info, timings=r.timings)
        (out / f"{f.stem}.json").write_bytes(to_json_bytes(rep))
        t = r.counts.totals
        print(f"{f.name}: {t['detectados']} componentes ({t['classificados']} classificados, "
              f"{t['incertos']} incertos) em {r.timings['total']:.1f}s — " +
              ", ".join(f"{k}={v}" for k, v in r.counts.counts().items() if v))


if __name__ == "__main__":
    main()
