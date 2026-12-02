#!/usr/bin/env python3
"""Treino YOLO (Ultralytics) nos tiles gerados por prepare_dataset.py.

Requer GPU para tempo razoável (ex.: Colab T4). Exemplo:
  python scripts/train_yolo.py --data data/yolo_tiles/data.yaml --model yolo26s.pt --epochs 100 --device 0

Ao final: valida no split de teste (tiles, métrica Ultralytics) e roda a avaliação ponta a ponta
nas imagens inteiras do teste (scripts/evaluate.py), que é a métrica real do sistema.
"""
from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent.parent


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=str(ROOT / "data" / "yolo_tiles" / "data.yaml"))
    ap.add_argument("--model", default="yolo26s.pt", help="yolo26n/s/m.pt (ou yolo11s.pt em versões antigas)")
    ap.add_argument("--imgsz", type=int, default=1024)
    ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--device", default=None, help="0, 0,1, cpu, mps")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--project", default=str(ROOT / "runs" / "pcb"))
    ap.add_argument("--name", default=None)
    ap.add_argument("--patience", type=int, default=30)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--skip-e2e", action="store_true", help="não rodar evaluate.py ao final")
    args = ap.parse_args()

    from ultralytics import YOLO

    # garante caminho absoluto correto em data.yaml (útil se a pasta foi movida)
    data_yaml = Path(args.data).resolve()
    d = yaml.safe_load(data_yaml.read_text())
    if not Path(d.get("path", "")).exists():
        d["path"] = str(data_yaml.parent)
        data_yaml.write_text(yaml.safe_dump(d, sort_keys=False))

    name = args.name or Path(args.model).stem
    try:
        model = YOLO(args.model)
    except Exception as e:  # versões antigas do ultralytics não conhecem yolo26
        print(f"[aviso] não foi possível carregar {args.model} ({e}); usando yolo11s.pt")
        model, name = YOLO("yolo11s.pt"), args.name or "yolo11s"

    model.train(
        data=str(data_yaml), imgsz=args.imgsz, epochs=args.epochs, batch=args.batch, device=args.device,
        workers=args.workers, project=args.project, name=name, exist_ok=True, seed=args.seed,
        patience=args.patience, resume=args.resume, cos_lr=True, close_mosaic=10,
        # PCB não tem orientação canônica: flips vertical e horizontal; sem rotação arbitrária
        fliplr=0.5, flipud=0.5, degrees=0.0, mosaic=1.0, mixup=0.0, scale=0.5, translate=0.1,
        hsv_h=0.015, hsv_s=0.6, hsv_v=0.4, plots=True,
    )
    run_dir = Path(args.project) / name
    best = run_dir / "weights" / "best.pt"
    print(f"[ok] melhores pesos: {best}")

    # métrica Ultralytics no teste (tiles)
    m = YOLO(str(best)).val(data=str(data_yaml), split="test", imgsz=args.imgsz, batch=args.batch,
                            device=args.device, plots=True, project=str(run_dir), name="test_tiles", exist_ok=True)
    tiles = {"mAP50": float(m.box.map50), "mAP50_95": float(m.box.map), "precisao": float(m.box.mp),
             "recall": float(m.box.mr), "por_classe_AP50_95": {m.names[int(i)]: float(v) for i, v in
                                                               zip(m.box.ap_class_index, m.box.maps[m.box.ap_class_index])}}
    (run_dir / "test_tiles_metrics.json").write_text(json.dumps(tiles, indent=2))
    print(json.dumps(tiles, indent=2))

    if not args.skip_e2e:
        ev = ROOT / "scripts" / "evaluate.py"
        val_dir, test_dir = ROOT / "reports" / f"eval_{name}_val", ROOT / "reports" / f"eval_{name}_test"
        # 1) limiar de operação escolhido na VALIDAÇÃO; 2) aplicado sem ajustes no TESTE
        subprocess.run([sys.executable, str(ev), "--model", str(best), "--split", "val", "--tune", "--out", str(val_dir)],
                       check=True)
        subprocess.run([sys.executable, str(ev), "--model", str(best), "--split", "test",
                        "--params-from", str(val_dir / "metricas.json"), "--out", str(test_dir)], check=True)
        dst = ROOT / "models" / f"pcb_{name}.pt"
        dst.parent.mkdir(exist_ok=True)
        shutil.copy2(best, dst)
        subprocess.run([sys.executable, str(ROOT / "scripts" / "make_model_card.py"), "--model", str(dst),
                        "--val", str(val_dir / "metricas.json"), "--test", str(test_dir / "metricas.json"),
                        "--descricao", f"YOLO ({name}) treinado nos tiles do PCB-WACV-2019"], check=True)
        print(f"[ok] modelo para o app: {dst}")

if __name__ == "__main__":
    main()
