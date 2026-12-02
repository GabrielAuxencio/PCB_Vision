"""Relatórios: tabela de componentes, resumo por classe, CSV e JSON."""
from __future__ import annotations

import io
import json
from datetime import datetime, timezone

import pandas as pd

from .classes import ClassConfig, load_class_config
from .counting import STATUS_CONFIRMED, STATUS_UNCERTAIN, CountResult


def components_table(res: CountResult, classes: ClassConfig | None = None) -> pd.DataFrame:
    classes = classes or load_class_config()
    rows = []
    for c in res.components:
        x1, y1, x2, y2 = c.box
        rows.append({
            "id": c.id, "classe": c.cls, "classe_pt": classes.by_key(c.cls).name_pt,
            "status": c.status, "confianca": round(c.conf, 4),
            "x1": round(x1, 1), "y1": round(y1, 1), "x2": round(x2, 1), "y2": round(y2, 1),
            "largura_px": round(x2 - x1, 1), "altura_px": round(y2 - y1, 1),
            "centro_x": round((x1 + x2) / 2, 1), "centro_y": round((y1 + y2) / 2, 1),
            "classe_alternativa": c.alt_cls or "",
            "confianca_alternativa": "" if c.alt_conf is None else round(c.alt_conf, 4),
            "motivo_incerteza": c.reason,
        })
    cols = ["id", "classe", "classe_pt", "status", "confianca", "x1", "y1", "x2", "y2", "largura_px",
            "altura_px", "centro_x", "centro_y", "classe_alternativa", "confianca_alternativa", "motivo_incerteza"]
    return pd.DataFrame(rows, columns=cols)


def summary_table(res: CountResult, classes: ClassConfig | None = None) -> pd.DataFrame:
    classes = classes or load_class_config()
    rows = []
    for ci in classes.classes:
        v = res.per_class[ci.key]
        rows.append({"classe": ci.key, "classe_pt": ci.plural_pt, "obrigatoria": ci.required,
                     "total": v["total"], "classificados": v[STATUS_CONFIRMED], "incertos": v[STATUS_UNCERTAIN]})
    df = pd.DataFrame(rows)
    df.loc[len(df)] = {"classe": "TOTAL", "classe_pt": "Total", "obrigatoria": "",
                       "total": res.totals["detectados"], "classificados": res.totals["classificados"],
                       "incertos": res.totals["incertos"]}
    return df


def build_report(res: CountResult, *, image_name: str, image_size: tuple[int, int], model_info: dict,
                 timings: dict, classes: ClassConfig | None = None) -> dict:
    classes = classes or load_class_config()
    return {
        "sistema": "PCB Vision",
        "gerado_em": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "imagem": {"nome": image_name, "largura": image_size[0], "altura": image_size[1]},
        "modelo": model_info,
        "parametros": res.config,
        "tempo_processamento_s": timings,
        "definicoes": {
            "detectado": "detecção final após limiar de confiança mínima e remoção de duplicatas",
            "classificado": "detectado com confiança ≥ limiar de classificação, sem conflito de classe e margem suficiente",
            "incerto": "detectado que não atende a algum critério de classificação; contado na classe mais provável",
        },
        "resumo": {
            "totais": res.totals,
            "por_classe": {k: dict(v, nome_pt=classes.by_key(k).plural_pt) for k, v in res.per_class.items()},
            "pos_processamento": res.stats,
        },
        "componentes": components_table(res, classes).to_dict(orient="records"),
    }


def to_csv_bytes(df: pd.DataFrame) -> bytes:
    buf = io.StringIO()
    df.to_csv(buf, index=False)
    return buf.getvalue().encode("utf-8-sig")  # BOM: abre corretamente no Excel


def to_json_bytes(report: dict) -> bytes:
    return json.dumps(report, ensure_ascii=False, indent=2).encode("utf-8")
