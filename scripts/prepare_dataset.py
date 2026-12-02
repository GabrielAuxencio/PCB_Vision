#!/usr/bin/env python3
"""Preparação do dataset PCB-WACV-2019 (Pascal VOC) para YOLO.

Etapas:
  1. Inventário das placas (uma pasta = uma foto), escolha da imagem e detecção de imagens duplicadas.
  2. Leitura das anotações VOC, normalização dos nomes de tipos e mapeamento para as classes canônicas.
  3. Auditoria: caixas inválidas, fora da imagem, degeneradas, duplicadas, conflitos entre classes,
     nomes malformados, tipos não mapeados e divergência de tamanho XML × imagem.
  4. Divisão treino/validação/teste POR PLACA FÍSICA (Top/Bottom/fotos repetidas da mesma placa
     ficam sempre no mesmo conjunto), com busca estratificada pelas contagens por classe.
  5. Exportação: YOLO em resolução original (yolo_full) e YOLO em tiles multi-escala (yolo_tiles),
     ambos com data.yaml; tabelas CSV, gráficos e relatório markdown.

Uso:
  python scripts/prepare_dataset.py --src /caminho/pcb_wacv_2019 --out data --reports reports/dataset
"""
from __future__ import annotations

import argparse
import json
import re
import shutil
import sys
from collections import Counter, defaultdict
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from pcbvision.classes import load_class_config, normalize_type  # noqa: E402
from pcbvision.geometry import iou_matrix, xyxy_to_yolo  # noqa: E402
from pcbvision.tiling import boxes_to_window, make_windows, pyramid_scales  # noqa: E402
from pcbvision.voc import parse_voc  # noqa: E402

IMG_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}
SPLITS = ("train", "val", "test")

# Revisões de projeto da mesma família são agrupadas por prudência (evita vazamento de layout).
GROUP_ALIASES = {"Spartan6Redux": "Spartan6"}


def board_group(board: str) -> str:
    g = re.sub(r"_(Top|Bottom)\d*$", "", board, flags=re.I)
    return GROUP_ALIASES.get(g, g)


# ----------------------------------------------------------------------------- inventário
def choose_image(folder: Path, xml_filename: str) -> tuple[Path | None, list[Path]]:
    imgs = sorted(p for p in folder.iterdir() if p.suffix.lower() in IMG_EXT)
    chosen = None
    for p in imgs:
        if p.name.lower() == xml_filename.lower():
            chosen = p
    if chosen is None:
        jpgs = [p for p in imgs if p.suffix.lower() in {".jpg", ".jpeg"}]
        chosen = (jpgs or imgs or [None])[0]
    others = [p for p in imgs if p != chosen]
    return chosen, others


def same_scene(a: np.ndarray, b_path: Path) -> float:
    b = cv2.imread(str(b_path), cv2.IMREAD_COLOR)
    if b is None or a.shape[:2] != b.shape[:2]:
        return float("inf")
    sa = cv2.resize(a, (256, 256), interpolation=cv2.INTER_AREA).astype(np.float32)
    sb = cv2.resize(b, (256, 256), interpolation=cv2.INTER_AREA).astype(np.float32)
    return float(np.abs(sa - sb).mean())


# ----------------------------------------------------------------------------- auditoria
def audit_board(board: str, ann, img_w: int, img_h: int, cfg, dup_iou: float, conflict_iou: float):
    rows, issues = [], []

    def issue(kind, detail, obj_idx=None):
        issues.append({"board": board, "obj_idx": obj_idx, "kind": kind, "detail": detail})

    if (ann.width, ann.height) != (img_w, img_h):
        issue("size_mismatch", f"xml={ann.width}x{ann.height} img={img_w}x{img_h}")
    sx = img_w / ann.width if ann.width else 1.0
    sy = img_h / ann.height if ann.height else 1.0

    for i, o in enumerate(ann.objects):
        role, cls = cfg.map_raw(o.raw_type)
        r = dict(board=board, obj_idx=i, raw_name=o.raw_name.replace("\t", "\\t"), raw_type=o.raw_type,
                 norm_type=normalize_type(o.raw_type), text_label=o.text_label, role=role, cls=cls,
                 x1=o.xmin * sx, y1=o.ymin * sy, x2=o.xmax * sx, y2=o.ymax * sy,
                 difficult=o.difficult, flags="", keep=True)
        flags = []
        if o.malformed_name:
            flags.append("malformed_name")
            issue("malformed_name", repr(o.raw_name), i)
        if role == "unmapped":
            flags.append("unmapped_type")
            issue("unmapped_type", o.raw_type, i)
            r["keep"] = False
        vals = [r["x1"], r["y1"], r["x2"], r["y2"]]
        if any(np.isnan(v) for v in vals):
            flags.append("nan_coord"); issue("nan_coord", str(vals), i); r["keep"] = False
        else:
            if r["x2"] <= r["x1"] or r["y2"] <= r["y1"]:
                # caixa com cantos trocados: corrige se não for degenerada
                x1, x2 = sorted((r["x1"], r["x2"])); y1, y2 = sorted((r["y1"], r["y2"]))
                flags.append("swapped_corners"); issue("swapped_corners", str(vals), i)
                r.update(x1=x1, x2=x2, y1=y1, y2=y2)
            if r["x1"] < 0 or r["y1"] < 0 or r["x2"] > img_w or r["y2"] > img_h:
                flags.append("out_of_bounds"); issue("out_of_bounds", str(vals), i)
                r["x1"], r["x2"] = np.clip([r["x1"], r["x2"]], 0, img_w)
                r["y1"], r["y2"] = np.clip([r["y1"], r["y2"]], 0, img_h)
            if (r["x2"] - r["x1"]) < 2 or (r["y2"] - r["y1"]) < 2:
                flags.append("degenerate"); issue("degenerate", f"w={r['x2']-r['x1']:.1f} h={r['y2']-r['y1']:.1f}", i)
                r["keep"] = False
        r["flags"] = flags
        rows.append(r)

    # duplicatas e conflitos (apenas entre objetos-alvo válidos)
    tgt = [r for r in rows if r["role"] == "target" and r["keep"]]
    if tgt:
        B = np.array([[r["x1"], r["y1"], r["x2"], r["y2"]] for r in tgt])
        M = iou_matrix(B, B)
        for a in range(len(tgt)):
            if not tgt[a]["keep"]:
                continue
            for b in range(a + 1, len(tgt)):
                if not tgt[b]["keep"]:
                    continue
                same_cls = tgt[a]["cls"] == tgt[b]["cls"]
                if same_cls and M[a, b] >= 0.999:
                    tgt[b]["keep"] = False; tgt[b]["flags"].append("exact_duplicate")
                    issue("exact_duplicate", f"igual ao obj {tgt[a]['obj_idx']}", tgt[b]["obj_idx"])
                elif same_cls and M[a, b] >= dup_iou:
                    tgt[b]["keep"] = False; tgt[b]["flags"].append("near_duplicate")
                    issue("near_duplicate", f"IoU={M[a, b]:.3f} com obj {tgt[a]['obj_idx']}", tgt[b]["obj_idx"])
                elif not same_cls and M[a, b] >= conflict_iou:
                    for t in (tgt[a], tgt[b]):
                        t["flags"].append("class_conflict")
                    issue("class_conflict",
                          f"{tgt[a]['cls']}(obj {tgt[a]['obj_idx']}) × {tgt[b]['cls']}(obj {tgt[b]['obj_idx']}) IoU={M[a, b]:.3f}",
                          tgt[b]["obj_idx"])
    for r in rows:
        r["flags"] = ";".join(r["flags"])
    return rows, issues


# ----------------------------------------------------------------------------- split
def optimize_split(group_counts: pd.DataFrame, group_imgs: pd.Series, fracs=(0.70, 0.15, 0.15),
                   min_rare=8, iters=40000, seed=42):
    """Busca aleatória de atribuição grupo→split minimizando desvio das frações-alvo por classe."""
    rng = np.random.default_rng(seed)
    groups = list(group_counts.index)
    C = group_counts.to_numpy(dtype=float)              # (G, K)
    I = group_imgs.loc[groups].to_numpy(dtype=float)    # (G,)
    tot = C.sum(0)
    w = 1.0 / np.sqrt(np.maximum(tot, 1))
    w = w / w.sum()
    target = np.array(fracs)
    best, best_cost = None, np.inf
    for _ in range(iters):
        assign = rng.choice(3, size=len(groups), p=fracs)
        if len(set(assign)) < 3:
            continue
        S = np.stack([C[assign == s].sum(0) for s in range(3)])       # (3, K)
        frac = S / np.maximum(tot, 1)
        cost = float((w * ((frac - target[:, None]) ** 2).sum(0)).sum())
        img_frac = np.array([I[assign == s].sum() for s in range(3)]) / I.sum()
        cost += 0.5 * float(((img_frac - target) ** 2).sum())
        # cada classe precisa de exemplos em val e teste
        short = np.clip(min(min_rare, 1e9) - S[1:], 0, None).sum()
        cost += 0.05 * short
        if cost < best_cost:
            best_cost, best = cost, assign.copy()
    return {g: SPLITS[s] for g, s in zip(groups, best)}, best_cost


# ----------------------------------------------------------------------------- export
def write_yolo_labels(path: Path, cls_ids, yolo_boxes):
    lines = [f"{c} {x:.6f} {y:.6f} {w:.6f} {h:.6f}" for c, (x, y, w, h) in zip(cls_ids, yolo_boxes)]
    path.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")


def write_data_yaml(path: Path, root: Path, keys: list[str], has_test=True):
    d = {"path": str(root.resolve()), "train": "images/train", "val": "images/val"}
    if has_test:
        d["test"] = "images/test"
    d["nc"] = len(keys)
    d["names"] = {i: k for i, k in enumerate(keys)}
    path.write_text(yaml.safe_dump(d, sort_keys=False, allow_unicode=True), encoding="utf-8")


def fill_mask(img: np.ndarray, boxes: np.ndarray) -> np.ndarray:
    """Preenche regiões a ignorar com a cor mediana da janela (+ruído leve)."""
    if len(boxes) == 0:
        return img
    med = np.median(img.reshape(-1, 3), axis=0)
    rng = np.random.default_rng(0)
    out = img.copy()
    for x1, y1, x2, y2 in boxes.astype(int):
        if x2 <= x1 or y2 <= y1:
            continue
        noise = rng.normal(0, 4, size=(y2 - y1, x2 - x1, 3))
        out[y1:y2, x1:x2] = np.clip(med + noise, 0, 255).astype(np.uint8)
    return out


def export_tiles(img, board, split, tgt_boxes, tgt_cls, ign_boxes, out_root: Path, tile, overlap,
                 min_vis, min_px, min_median_px, stats):
    h, w = img.shape[:2]
    # descarta escalas em que o componente mediano ficaria pequeno demais
    if len(tgt_boxes):
        short = np.minimum(tgt_boxes[:, 2] - tgt_boxes[:, 0], tgt_boxes[:, 3] - tgt_boxes[:, 1])
        med_short = float(np.median(short))
    else:
        med_short = 1e9
    scales = pyramid_scales(w, h, tile)
    g = min(1.0, tile / max(w, h))
    scales = [s for s in scales if med_short * s >= min_median_px or abs(s - g) < 1e-6]
    wins = make_windows(w, h, tile, overlap, scales)
    cache = {}
    n = 0
    for k, win in enumerate(wins):
        if win.scale not in cache:
            cache[win.scale] = img if win.scale == 1.0 else cv2.resize(
                img, (max(1, round(w * win.scale)), max(1, round(h * win.scale))), interpolation=cv2.INTER_AREA)
        crop = cache[win.scale][win.y0:win.y0 + win.h, win.x0:win.x0 + win.w]
        cb, vis = boxes_to_window(tgt_boxes, win)
        bw, bh = cb[:, 2] - cb[:, 0], cb[:, 3] - cb[:, 1]
        lab = (vis >= min_vis) & (np.minimum(bw, bh) >= min_px)
        partial = (vis > 0) & (vis < min_vis)            # cortados pela borda → mascarar
        ib, ivis = boxes_to_window(ign_boxes, win) if len(ign_boxes) else (np.zeros((0, 4)), np.zeros(0))
        mask_boxes = np.concatenate([cb[partial], ib[ivis > 0]]) if len(ib) else cb[partial]
        crop = fill_mask(crop, mask_boxes)
        if lab.sum() == 0 and not win.is_global:
            stats["empty_tiles_skipped"] += 1
            continue
        name = f"{board}_s{win.scale:.3f}_x{win.x0}_y{win.y0}"
        cv2.imwrite(str(out_root / "images" / split / f"{name}.jpg"), crop, [cv2.IMWRITE_JPEG_QUALITY, 95])
        yb = xyxy_to_yolo(cb[lab], win.w, win.h)
        write_yolo_labels(out_root / "labels" / split / f"{name}.txt", tgt_cls[lab], yb)
        stats["tiles"][split] += 1
        stats["tile_labels"][split] += int(lab.sum())
        stats["masked_regions"] += int(len(mask_boxes))
        n += 1
    return n


# ----------------------------------------------------------------------------- relatório
def make_plots(ann_df: pd.DataFrame, cfg, rep_dir: Path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    keys = cfg.keys
    names = [cfg.by_key(k).plural_pt for k in keys]
    colors = [cfg.by_key(k).color for k in keys]
    kept = ann_df[(ann_df.role == "target") & ann_df.keep]

    fig, ax = plt.subplots(figsize=(9, 4.2), dpi=130)
    cnt = kept.cls.value_counts().reindex(keys, fill_value=0)
    bars = ax.bar(names, cnt.values, color=colors)
    ax.bar_label(bars, fontsize=8)
    ax.set_ylabel("Instâncias anotadas")
    ax.set_title("PCB-WACV-2019 — instâncias por classe (após limpeza)")
    ax.spines[["top", "right"]].set_visible(False)
    plt.xticks(rotation=25, ha="right")
    fig.tight_layout(); fig.savefig(rep_dir / "class_distribution.png"); plt.close(fig)

    fig, ax = plt.subplots(figsize=(9, 4.2), dpi=130)
    tab = kept.groupby(["cls", "split"]).size().unstack(fill_value=0).reindex(keys, fill_value=0)
    tab = tab.reindex(columns=list(SPLITS), fill_value=0)
    x = np.arange(len(keys)); wd = 0.27
    for j, (s, col) in enumerate(zip(SPLITS, ["#4C72B0", "#DD8452", "#55A868"])):
        b = ax.bar(x + (j - 1) * wd, tab[s].values, wd, label=s, color=col)
        ax.bar_label(b, fontsize=6)
    ax.set_xticks(x, names, rotation=25, ha="right")
    ax.set_yscale("log"); ax.set_ylabel("Instâncias (escala log)")
    ax.set_title("Distribuição por classe e conjunto (divisão por placa física)")
    ax.legend(); ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout(); fig.savefig(rep_dir / "split_distribution.png"); plt.close(fig)

    fig, ax = plt.subplots(figsize=(9, 4.2), dpi=130)
    for k, n_, c in zip(keys, names, colors):
        sub = kept[kept.cls == k]
        if len(sub):
            ax.hist(np.sqrt(sub.area_rel.values) * 100, bins=np.logspace(-1, 1.6, 40), histtype="step",
                    lw=1.6, label=n_, color=c)
    ax.set_xscale("log"); ax.set_xlabel("√(área da caixa / área da imagem)  [%]")
    ax.set_ylabel("Instâncias"); ax.set_title("Tamanho relativo dos componentes")
    ax.legend(fontsize=7, ncol=2); ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout(); fig.savefig(rep_dir / "box_size_distribution.png"); plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--src", required=True, help="pasta pcb_wacv_2019 (uma subpasta por placa)")
    ap.add_argument("--out", default="data", help="pasta de saída dos dados processados")
    ap.add_argument("--reports", default="reports/dataset")
    ap.add_argument("--config", default=None, help="configs/classes.yaml alternativo")
    ap.add_argument("--tile", type=int, default=1024)
    ap.add_argument("--overlap", type=float, default=0.25)
    ap.add_argument("--min-vis", type=float, default=0.5, help="fração visível mínima p/ rotular no tile")
    ap.add_argument("--min-px", type=float, default=3.0, help="menor lado mínimo (px no tile) p/ rotular")
    ap.add_argument("--min-median-px", type=float, default=8.0,
                    help="não gera escala em que o componente mediano fique menor que isso")
    ap.add_argument("--dup-iou", type=float, default=0.9)
    ap.add_argument("--conflict-iou", type=float, default=0.9)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--split-iters", type=int, default=40000)
    ap.add_argument("--no-tiles", action="store_true", help="não gerar yolo_tiles")
    args = ap.parse_args()

    cfg = load_class_config(args.config) if args.config else load_class_config()
    src, out, rep = Path(args.src), Path(args.out), Path(args.reports)
    out.mkdir(parents=True, exist_ok=True); rep.mkdir(parents=True, exist_ok=True)

    # 1–3. inventário + auditoria
    boards, all_rows, all_issues = [], [], []
    folders = sorted(p for p in src.iterdir() if p.is_dir())
    for folder in folders:
        xmls = sorted(folder.glob("*.xml"))
        if len(xmls) != 1:
            all_issues.append({"board": folder.name, "obj_idx": None, "kind": "xml_count", "detail": str(len(xmls))})
            if not xmls:
                continue
        ann = parse_voc(xmls[0])
        img_path, others = choose_image(folder, ann.filename)
        if img_path is None:
            all_issues.append({"board": folder.name, "obj_idx": None, "kind": "missing_image", "detail": ann.filename})
            continue
        img = cv2.imread(str(img_path), cv2.IMREAD_COLOR)
        if img is None:
            all_issues.append({"board": folder.name, "obj_idx": None, "kind": "unreadable_image", "detail": img_path.name})
            continue
        h, w = img.shape[:2]
        for o in others:
            d = same_scene(img, o)
            all_issues.append({"board": folder.name, "obj_idx": None, "kind": "duplicate_image",
                               "detail": f"{o.name} ≈ {img_path.name} (dif. média {d:.2f}/255) — ignorada"})
        if ann.filename.lower() != img_path.name.lower():
            all_issues.append({"board": folder.name, "obj_idx": None, "kind": "filename_mismatch",
                               "detail": f"xml={ann.filename} usado={img_path.name}"})
        rows, issues = audit_board(folder.name, ann, w, h, cfg, args.dup_iou, args.conflict_iou)
        for r in rows:
            r["img_w"], r["img_h"] = w, h
        all_rows += rows; all_issues += issues
        boards.append({"board": folder.name, "group": board_group(folder.name), "image": str(img_path),
                       "image_name": img_path.name, "width": w, "height": h, "n_objects_xml": len(ann.objects)})
        print(f"[inventário] {folder.name:24s} {w}x{h}  objetos={len(ann.objects)}")

    ann_df = pd.DataFrame(all_rows)
    ann_df["w"] = ann_df.x2 - ann_df.x1
    ann_df["h"] = ann_df.y2 - ann_df.y1
    ann_df["area_rel"] = (ann_df.w * ann_df.h) / (ann_df.img_w * ann_df.img_h)
    board_df = pd.DataFrame(boards)
    issues_df = pd.DataFrame(all_issues, columns=["board", "obj_idx", "kind", "detail"])

    # 4. split por placa física
    kept = ann_df[(ann_df.role == "target") & ann_df.keep]
    bg = board_df.set_index("board").group
    gc = kept.assign(group=kept.board.map(bg)).groupby(["group", "cls"]).size().unstack(fill_value=0)
    gc = gc.reindex(columns=cfg.keys, fill_value=0).reindex(sorted(bg.unique()), fill_value=0)
    gi = board_df.groupby("group").size()
    split_map, cost = optimize_split(gc, gi, iters=args.split_iters, seed=args.seed)
    board_df["split"] = board_df.group.map(split_map)
    ann_df["group"] = ann_df.board.map(bg)
    ann_df["split"] = ann_df.board.map(board_df.set_index("board").split)
    # verificação explícita de vazamento
    leak = board_df.groupby("group").split.nunique()
    assert (leak == 1).all(), f"vazamento: grupos em mais de um split {leak[leak > 1]}"
    print(f"[split] custo={cost:.5f}  grupos={len(gi)}  " +
          "  ".join(f"{s}={sorted(board_df[board_df.split == s].group.unique())}" for s in ("val", "test")))

    # 5. exportação
    keys = cfg.keys
    full_root, tile_root = out / "yolo_full", out / "yolo_tiles"
    for root in ([full_root] + ([] if args.no_tiles else [tile_root])):
        if root.exists():
            shutil.rmtree(root)
        for s in SPLITS:
            (root / "images" / s).mkdir(parents=True, exist_ok=True)
            (root / "labels" / s).mkdir(parents=True, exist_ok=True)
    tstats = {"tiles": Counter(), "tile_labels": Counter(), "masked_regions": 0, "empty_tiles_skipped": 0}
    for b in board_df.itertuples():
        img = cv2.imread(b.image, cv2.IMREAD_COLOR)
        sub = ann_df[(ann_df.board == b.board) & ann_df.keep]
        tg = sub[sub.role == "target"]
        ig = sub[sub.role == "ignore"]
        tb = tg[["x1", "y1", "x2", "y2"]].to_numpy(float)
        tc = np.array([cfg.id_of(c) for c in tg.cls], dtype=int)
        ib = ig[["x1", "y1", "x2", "y2"]].to_numpy(float)
        ext = Path(b.image_name).suffix.lower()
        shutil.copy2(b.image, full_root / "images" / b.split / f"{b.board}{ext}")
        write_yolo_labels(full_root / "labels" / b.split / f"{b.board}.txt", tc, xyxy_to_yolo(tb, b.width, b.height))
        if not args.no_tiles:
            export_tiles(img, b.board, b.split, tb, tc, ib, tile_root, args.tile, args.overlap,
                         args.min_vis, args.min_px, args.min_median_px, tstats)
    write_data_yaml(full_root / "data.yaml", full_root, keys)
    if not args.no_tiles:
        write_data_yaml(tile_root / "data.yaml", tile_root, keys)

    # tabelas
    proc = out / "processed"; proc.mkdir(exist_ok=True)
    ann_df.to_csv(proc / "annotations.csv", index=False)
    issues_df.to_csv(proc / "qa_issues.csv", index=False)
    board_df.to_csv(proc / "boards.csv", index=False)

    raw_counts = ann_df.groupby("norm_type").agg(instances=("obj_idx", "size"), images=("board", "nunique"),
                                                 role=("role", "first"), mapped_to=("cls", "first"))
    raw_counts = raw_counts.sort_values("instances", ascending=False)
    raw_counts.to_csv(rep / "raw_types.csv")
    per_class = kept.groupby("cls").agg(instances=("obj_idx", "size"), images=("board", "nunique"),
                                        median_w_px=("w", "median"), median_h_px=("h", "median"))
    per_class = per_class.reindex(keys)
    split_tab = ann_df[(ann_df.role == "target") & ann_df.keep].groupby(["cls", "split"]).size() \
        .unstack(fill_value=0).reindex(keys, fill_value=0).reindex(columns=list(SPLITS), fill_value=0)
    split_tab.loc["TOTAL"] = split_tab.sum()
    split_imgs = board_df.groupby("split").agg(placas=("board", "size"), grupos=("group", "nunique")) \
        .reindex(list(SPLITS))
    per_class.to_csv(rep / "class_counts.csv")
    split_tab.to_csv(rep / "split_counts.csv")
    board_df[["board", "group", "split", "width", "height", "image_name"]].to_csv(rep / "board_split.csv", index=False)
    checks = ["xml_count", "missing_image", "unreadable_image", "duplicate_image", "filename_mismatch",
              "size_mismatch", "malformed_name", "unmapped_type", "nan_coord", "swapped_corners", "out_of_bounds",
              "degenerate", "exact_duplicate", "near_duplicate", "class_conflict"]
    issue_summary = issues_df.kind.value_counts().reindex(checks, fill_value=0)
    issue_summary = pd.concat([issue_summary, issues_df.kind.value_counts().drop(checks, errors="ignore")])
    issue_summary.index.name = "verificacao"
    issue_summary.to_csv(rep / "qa_summary.csv")
    make_plots(ann_df.assign(split=ann_df.split), cfg, rep)

    summary = {
        "n_boards": int(len(board_df)), "n_groups": int(board_df.group.nunique()),
        "n_objects_xml": int(len(ann_df)),
        "n_target_kept": int(len(kept)),
        "per_class": {k: int(v) for k, v in kept.cls.value_counts().reindex(keys, fill_value=0).items()},
        "roles": {k: int(v) for k, v in ann_df.role.value_counts().items()},
        "issues": {k: int(v) for k, v in issue_summary.items()},
        "split_boards": {s: int((board_df.split == s).sum()) for s in SPLITS},
        "split_instances": {s: int(split_tab.loc["TOTAL", s]) for s in SPLITS},
        "tiles": dict(tstats["tiles"]), "tile_labels": dict(tstats["tile_labels"]),
        "masked_regions": tstats["masked_regions"], "empty_tiles_skipped": tstats["empty_tiles_skipped"],
        "tile": args.tile, "overlap": args.overlap, "seed": args.seed, "split_cost": cost,
    }
    (rep / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")

    # relatório markdown
    def md(df):
        return df.to_markdown() if hasattr(df, "to_markdown") else df.to_string()
    try:
        import tabulate  # noqa: F401
        to_md = md
    except ImportError:
        def to_md(df):
            d = df.reset_index()
            cols = [str(c) for c in d.columns]
            lines = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
            for row in d.itertuples(index=False):
                lines.append("| " + " | ".join(f"{v:.1f}" if isinstance(v, float) else str(v) for v in row) + " |")
            return "\n".join(lines)
    grp = board_df.groupby(["split", "group"]).board.apply(lambda s: ", ".join(sorted(s))).reset_index()
    rep_md = f"""# Relatório do dataset — PCB-WACV-2019

Gerado por `scripts/prepare_dataset.py` (seed={args.seed}).

## Visão geral
- Placas (fotos): **{summary['n_boards']}** · placas físicas (grupos): **{summary['n_groups']}**
- Objetos no XML: **{summary['n_objects_xml']}** · componentes-alvo após limpeza: **{summary['n_target_kept']}**
- Papéis dos rótulos: {summary['roles']}

## Tipos brutos encontrados e mapeamento
{to_md(raw_counts)}

## Classes canônicas (após limpeza)
{to_md(per_class)}

![distribuição](class_distribution.png)

## Problemas encontrados na auditoria
{to_md(issue_summary.rename('ocorrências').to_frame())}

Detalhes linha a linha em `data/processed/qa_issues.csv`.

## Divisão por placa física (sem vazamento)
Fotos da mesma placa (Top/Bottom, repetições, revisão Spartan6/Spartan6Redux) ficam no mesmo conjunto.

{to_md(split_imgs)}

{to_md(split_tab)}

![split](split_distribution.png)

### Placas por conjunto
{to_md(grp.set_index(['split', 'group']))}

## Tiles para treino YOLO
- Tile {args.tile}px, sobreposição {args.overlap:.0%}, pirâmide de escalas 1, ½, ¼… + visão global.
- Tiles gerados: {dict(tstats['tiles'])} · rótulos: {dict(tstats['tile_labels'])}
- Regiões mascaradas (objetos cortados < {args.min_vis:.0%} visíveis e tipo `unknown`): {tstats['masked_regions']}

![tamanhos](box_size_distribution.png)
"""
    (rep / "dataset_report.md").write_text(rep_md, encoding="utf-8")
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
