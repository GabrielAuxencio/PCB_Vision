#!/usr/bin/env python3
"""Exporta pesos YOLO (.pt) para ONNX — permite rodar o app só com onnxruntime (sem PyTorch).

  python scripts/export_onnx.py --weights runs/pcb/yolo26s/weights/best.pt --imgsz 1024
"""
import argparse
import shutil
from pathlib import Path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", required=True)
    ap.add_argument("--imgsz", type=int, default=1024)
    ap.add_argument("--out", default="models/pcb_yolo.onnx")
    ap.add_argument("--half", action="store_true")
    args = ap.parse_args()
    from ultralytics import YOLO
    path = YOLO(args.weights).export(format="onnx", imgsz=args.imgsz, dynamic=False, simplify=True, half=args.half)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(path, args.out)
    print(f"[ok] ONNX salvo em {args.out}")


if __name__ == "__main__":
    main()
