#!/usr/bin/env python3
"""Funde datasets externos em formato YOLO (Roboflow, Hugging Face) ao conjunto de TREINO.

Datasets sugeridos (baixe na sua máquina; este script não acessa a internet):
  • Hugging Face  ParsaVictor/pcb-component-detection (tiles 1024, 13 classes):
        from huggingface_hub import snapshot_download
        snapshot_download("ParsaVictor/pcb-component-detection", repo_type="dataset", local_dir="ext/hf_pcb")
  • Roboflow  pcbjana/pcb-component-3 — exporte em "YOLOv8"/"YOLO11" e descompacte em ext/rf_pcb3

Uso:
  python scripts/merge_external.py --base data/yolo_tiles --ext ext/hf_pcb ext/rf_pcb3 --out data/yolo_merged

Regras anti-vazamento:
  • dados externos entram SOMENTE no treino; validação e teste continuam sendo as placas do
    PCB-WACV-2019 separadas por placa física;
  • --leak-check compara (ORB + homografia) cada imagem externa com as placas de val/teste e descarta
    imagens que pareçam ser a mesma placa (o dataset do HF declara usar conjuntos públicos).
"""
from __future__ import annotations

import argparse
import shutil
import sys
from collections import Counter
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from pcbvision.classes import load_class_config, normalize_type  # noqa: E402

IMG_EXT = {".jpg", ".jpeg", ".png", ".bmp"}


def read_names(root: Path) -> dict[int, str]:
    y = next(iter(sorted(root.rglob("data.yaml"))), None)
    if y is None:
        raise FileNotFoundError(f"data.yaml não encontrado em {root}")
    names = yaml.safe_load(y.read_text())["names"]
    return {i: n for i, n in enumerate(names)} if isinstance(names, list) else {int(k): v for k, v in names.items()}


def iter_pairs(root: Path):
    for img in sorted(root.rglob("*")):
        if img.suffix.lower() not in IMG_EXT or "images" not in img.parts:
            continue
        parts = list(img.parts)
        i = len(parts) - 1 - parts[::-1].index("images")
        lab = Path(*parts[:i], "labels", *parts[i + 1:]).with_suffix(".txt")
        yield img, lab


class LeakChecker:
    def __init__(self, ref_images: list[str], max_side=1200, min_inliers=40):
        self.orb = cv2.ORB_create(3000)
        self.bf = cv2.BFMatcher(cv2.NORM_HAMMING)
        self.refs = []
        self.min_inliers = min_inliers
        for p in ref_images:
            im = cv2.imread(p, cv2.IMREAD_GRAYSCALE)
            s = max_side / max(im.shape)
            im = cv2.resize(im, None, fx=s, fy=s) if s < 1 else im
            kp, des = self.orb.detectAndCompute(im, None)
            self.refs.append((Path(p).stem, kp, des))

    def match(self, img_path: Path) -> str | None:
        im = cv2.imread(str(img_path), cv2.IMREAD_GRAYSCALE)
        kp, des = self.orb.detectAndCompute(im, None)
        if des is None or len(kp) < 20:
            return None
        for name, rkp, rdes in self.refs:
            if rdes is None:
                continue
            ms = self.bf.knnMatch(des, rdes, k=2)
            good = [m for m, n in (p for p in ms if len(p) == 2) if m.distance < 0.75 * n.distance]
            if len(good) < self.min_inliers:
                continue
            src = np.float32([kp[m.queryIdx].pt for m in good])
            dst = np.float32([rkp[m.trainIdx].pt for m in good])
            H, mask = cv2.findHomography(src, dst, cv2.RANSAC, 5.0)
            if H is not None and int(mask.sum()) >= self.min_inliers:
                return name
        return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default="data/yolo_tiles")
    ap.add_argument("--ext", nargs="+", required=True)
    ap.add_argument("--out", default="data/yolo_merged")
    ap.add_argument("--data", default="data", help="raiz com processed/boards.csv (para leak-check)")
    ap.add_argument("--leak-check", action="store_true")
    ap.add_argument("--link", action="store_true", help="usar hardlinks em vez de copiar")
    args = ap.parse_args()

    cfg = load_class_config()
    keys = cfg.keys
    base, out = Path(args.base), Path(args.out)
    if out.exists():
        shutil.rmtree(out)
    put = (lambda s, d: d.hardlink_to(s)) if args.link else shutil.copy2
    for s in ("train", "val", "test"):
        for kind in ("images", "labels"):
            (out / kind / s).mkdir(parents=True, exist_ok=True)
            for f in (base / kind / s).glob("*"):
                put(f, out / kind / s / f.name)

    checker = None
    if args.leak_check:
        b = pd.read_csv(Path(args.data) / "processed" / "boards.csv")
        checker = LeakChecker(b[b.split.isin(["val", "test"])].image.tolist())

    report = []
    for ext in map(Path, args.ext):
        names = read_names(ext)
        lut = {}
        for i, n in names.items():
            k = cfg.external_mapping.get(normalize_type(n))
            lut[i] = keys.index(k) if k in keys else None
        print(f"[{ext.name}] mapeamento:", {names[i]: (keys[v] if v is not None else "descartado") for i, v in lut.items()})
        stats = Counter()
        for img, lab in iter_pairs(ext):
            if not lab.exists():
                stats["sem_label"] += 1
                continue
            if checker is not None:
                hit = checker.match(img)
                if hit:
                    stats["descartada_vazamento"] += 1
                    report.append({"dataset": ext.name, "imagem": img.name, "parecida_com": hit})
                    continue
            lines = []
            for ln in lab.read_text().splitlines():
                p = ln.split()
                if len(p) != 5:          # ignora polígonos/segmentação
                    stats["linha_invalida"] += 1
                    continue
                c = lut.get(int(float(p[0])))
                if c is None:
                    stats["obj_descartado"] += 1
                    continue
                x, y, w, h = map(float, p[1:])
                if not (0 <= x <= 1 and 0 <= y <= 1 and 0 < w <= 1 and 0 < h <= 1):
                    stats["caixa_invalida"] += 1
                    continue
                lines.append(f"{c} {x:.6f} {y:.6f} {w:.6f} {h:.6f}")
                stats[keys[c]] += 1
            stem = f"ext_{ext.name}_{img.parent.name}_{img.stem}"
            put(img, out / "images" / "train" / f"{stem}{img.suffix.lower()}")
            (out / "labels" / "train" / f"{stem}.txt").write_text("\n".join(lines) + ("\n" if lines else ""))
            stats["imagens"] += 1
        print(f"[{ext.name}]", dict(stats))
    d = {"path": str(out.resolve()), "train": "images/train", "val": "images/val", "test": "images/test",
         "nc": len(keys), "names": {i: k for i, k in enumerate(keys)}}
    (out / "data.yaml").write_text(yaml.safe_dump(d, sort_keys=False))
    if report:
        pd.DataFrame(report).to_csv(out / "vazamento_descartado.csv", index=False)
    print(f"[ok] {out / 'data.yaml'}")


if __name__ == "__main__":
    main()
