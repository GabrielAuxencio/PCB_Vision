#!/usr/bin/env python3
"""Gera o "cartão do modelo" (models/<nome>.json) lido pelo app: limiares e métricas MEDIDAS.

  python scripts/make_model_card.py --model models/baseline_classico.joblib \
      --val reports/eval_baseline_val/metricas.json --test reports/eval_baseline_test/metricas.json

O limiar recomendado vem da VALIDAÇÃO (melhor F1 macro); as métricas exibidas vêm do TESTE.
"""
import argparse
import json
from pathlib import Path

import pandas as pd


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--val", required=True)
    ap.add_argument("--test", required=True)
    ap.add_argument("--descricao", default=None)
    ap.add_argument("--aviso", default=None)
    args = ap.parse_args()
    v = json.loads(Path(args.val).read_text())
    t = json.loads(Path(args.test).read_text())
    pc = pd.read_csv(Path(args.test).parent / "metricas_por_classe.csv")
    card = {
        "modelo": Path(args.model).name,
        "descricao": args.descricao or f"Backend: {t.get('backend')}",
        "limiares_recomendados": {"deteccao": round(float(v["limiar_operacao"]), 2),
                                  "classificacao": round(min(0.95, float(v["limiar_operacao"]) + 0.2), 2)},
        "pos_processamento_recomendado": v.get("pos_processamento"),
        "metricas_teste": {"placas": t["imagens"], "mAP50": t["mAP50"], "mAP50_95": t["mAP50_95"],
                           "limiar": t["limiar_operacao"],
                           "MAE_contagem_total_por_imagem": t["MAE_total_por_imagem"],
                           "por_classe_AP50": {r.classe: (None if pd.isna(r.AP50) else round(float(r.AP50), 4))
                                               for r in pc.itertuples() if r.n_gt > 0}},
        "aviso": args.aviso,
    }
    out = Path(args.model).with_suffix(".json")
    out.write_text(json.dumps(card, indent=2, ensure_ascii=False))
    print(json.dumps(card, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
