"""Fusão de dataset externo: mapeamento de classes por nome e verificação anti-vazamento (ORB)."""
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parent.parent


def _textured(seed, h=600, w=800):
    rng = np.random.default_rng(seed)
    img = np.full((h, w, 3), 40, np.uint8)
    for _ in range(300):
        x, y = rng.integers(0, w - 30), rng.integers(0, h - 30)
        cv2.rectangle(img, (int(x), int(y)), (int(x + rng.integers(5, 30)), int(y + rng.integers(5, 30))),
                      tuple(int(c) for c in rng.integers(0, 255, 3)), -1)
    return img


def test_merge_maps_classes_and_drops_leaks(tmp_path):
    base = tmp_path / "base"
    for s in ("train", "val", "test"):
        (base / "images" / s).mkdir(parents=True); (base / "labels" / s).mkdir(parents=True)
        cv2.imwrite(str(base / "images" / s / f"b_{s}.jpg"), _textured(1))
        (base / "labels" / s / f"b_{s}.txt").write_text("0 0.5 0.5 0.1 0.1\n")
    # placa de teste "real" usada pelo leak-check
    data = tmp_path / "data"; (data / "processed").mkdir(parents=True)
    test_img = tmp_path / "testboard.jpg"; cv2.imwrite(str(test_img), _textured(7))
    pd.DataFrame([{"board": "T", "split": "test", "image": str(test_img)}]).to_csv(data / "processed" / "boards.csv")
    ext = tmp_path / "ext"
    (ext / "train" / "images").mkdir(parents=True); (ext / "train" / "labels").mkdir(parents=True)
    (ext / "data.yaml").write_text(yaml.safe_dump({"names": ["Resistor", "Oscillator", "Electrolytic Capacitor"]}))
    cv2.imwrite(str(ext / "train" / "images" / "ok.jpg"), _textured(3))
    (ext / "train" / "labels" / "ok.txt").write_text("0 0.5 0.5 0.1 0.1\n1 0.2 0.2 0.1 0.1\n2 0.7 0.7 0.1 0.1\n")
    cv2.imwrite(str(ext / "train" / "images" / "leak.jpg"), _textured(7)[50:550, 50:750])  # recorte da placa de teste
    (ext / "train" / "labels" / "leak.txt").write_text("0 0.5 0.5 0.1 0.1\n")
    out = tmp_path / "merged"
    r = subprocess.run([sys.executable, str(ROOT / "scripts" / "merge_external.py"), "--base", str(base), "--ext",
                        str(ext), "--out", str(out), "--data", str(data), "--leak-check"], capture_output=True, text=True)
    assert r.returncode == 0, r.stderr[-2000:]
    lab = (out / "labels" / "train" / "ext_ext_images_ok.txt").read_text().split("\n")
    assert [ln.split()[0] for ln in lab if ln] == ["0", "1"]       # Resistor→0, Electrolytic→capacitor(1)
    assert not (out / "labels" / "train" / "ext_ext_images_leak.txt").exists()
    assert (out / "images" / "test" / "b_test.jpg").exists()       # val/test intocados
    assert len(list((out / "images" / "train").glob("ext_*"))) == 1
