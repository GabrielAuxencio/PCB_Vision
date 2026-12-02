"""Integração: gera um mini-dataset VOC sintético e roda scripts/prepare_dataset.py."""
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parent.parent


def _xml(fn, w, h, objs):
    o = "".join(f"<object><name>{n}</name><bndbox><xmin>{a}</xmin><ymin>{b}</ymin><xmax>{c}</xmax><ymax>{d}</ymax>"
                f"</bndbox></object>" for n, (a, b, c, d) in objs)
    return (f"<annotation><filename>{fn}</filename><size><width>{w}</width><height>{h}</height><depth>3</depth>"
            f"</size>{o}</annotation>")


def test_prepare_end_to_end(tmp_path):
    rng = np.random.default_rng(0)
    src = tmp_path / "src"
    boards = ["Alpha_Top", "Alpha_Bottom", "Beta", "Gamma_Top", "Gamma_Bottom", "Delta", "Eps", "Zeta"]
    types = ["resistor", "capacitor", "diode", "transistor", "ic", "led", "inductor", "connector",
             '"electrolytic capacitor"', "text", "unknown"]
    for bname in boards:
        d = src / bname; d.mkdir(parents=True)
        W, H = 1500, 1100
        img = rng.integers(0, 255, (H, W, 3), dtype=np.uint8)
        cv2.imwrite(str(d / f"{bname}.jpg"), img)
        objs = []
        for i in range(40):
            x, y = rng.integers(0, W - 80), rng.integers(0, H - 80)
            objs.append((f"{types[i % len(types)]} X{i}", (x, y, x + rng.integers(10, 70), y + rng.integers(10, 70))))
        objs.append(("resistor R99", objs[0][1]))           # duplicata exata de um resistor
        objs.append(("capacitor C98", (W - 10, 5, W + 30, 40)))  # fora da imagem
        (d / f"{bname}.xml").write_text(_xml(f"{bname}.jpg", W, H, objs))
    out, rep = tmp_path / "data", tmp_path / "rep"
    r = subprocess.run([sys.executable, str(ROOT / "scripts" / "prepare_dataset.py"), "--src", str(src),
                        "--out", str(out), "--reports", str(rep), "--split-iters", "3000"],
                       capture_output=True, text=True)
    assert r.returncode == 0, r.stderr[-2000:]
    b = pd.read_csv(out / "processed" / "boards.csv")
    assert b.groupby("group").split.nunique().max() == 1          # sem vazamento
    assert b[b.group == "Alpha"].split.nunique() == 1
    assert set(b.split) == {"train", "val", "test"}
    q = pd.read_csv(out / "processed" / "qa_issues.csv")
    assert {"exact_duplicate", "out_of_bounds"} <= set(q.kind)
    for root in ("yolo_full", "yolo_tiles"):
        d = yaml.safe_load((out / root / "data.yaml").read_text())
        assert d["nc"] == 8 and d["names"][0] == "resistor"
        for f in (out / root / "labels").rglob("*.txt"):
            for ln in f.read_text().split("\n"):
                if ln:
                    c, *v = ln.split()
                    assert 0 <= int(c) < 8 and all(0 <= float(x) <= 1 for x in v)
    ann = pd.read_csv(out / "processed" / "annotations.csv")
    kept = ann[(ann.role == "target") & ann.keep]
    n_lab = sum(len([ln for ln in f.read_text().split("\n") if ln]) for f in (out / "yolo_full" / "labels").rglob("*.txt"))
    assert n_lab == len(kept)
    assert (rep / "dataset_report.md").exists() and (rep / "class_distribution.png").exists()
