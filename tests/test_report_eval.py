import json

import numpy as np

from pcbvision.classes import load_class_config
from pcbvision.counting import CountConfig, count_components
from pcbvision.detections import Detections
from pcbvision.evaluation import average_precision, evaluate
from pcbvision.report import build_report, components_table, summary_table, to_csv_bytes, to_json_bytes

CFG = load_class_config()


def _res():
    d = Detections(np.array([[0, 0, 10, 10], [20, 20, 40, 30], [50, 50, 60, 70]], float), [0.9, 0.4, 0.8],
                   [0, 1, 4])
    return count_components(d, CountConfig(det_conf=0.3, cls_conf=0.5))


def test_tables_and_exports():
    res = _res()
    comp, summ = components_table(res), summary_table(res)
    assert len(comp) == 3
    assert summ.loc[summ.classe == "TOTAL", "total"].item() == summ[summ.classe != "TOTAL"].total.sum() == 3
    rep = build_report(res, image_name="x.png", image_size=(100, 80), model_info={"backend": "t"},
                       timings={"total": 0.1})
    j = json.loads(to_json_bytes(rep))
    assert j["resumo"]["totais"]["detectados"] == 3 and len(j["componentes"]) == 3
    assert to_csv_bytes(comp).decode("utf-8-sig").splitlines()[0].startswith("id,classe")


def test_ap_perfect_and_empty():
    gt = [{"boxes": np.array([[0, 0, 10, 10], [20, 20, 30, 30]], float), "cls": np.array([0, 1])}]
    perfect = [{"boxes": gt[0]["boxes"].copy(), "scores": np.array([0.9, 0.8]), "cls": np.array([0, 1])}]
    ev = evaluate(perfect, gt, CFG.keys)
    assert np.isclose(ev["summary"]["mAP50"], 1.0) and np.isclose(ev["summary"]["mAP50_95"], 1.0)
    none = [{"boxes": np.zeros((0, 4)), "scores": np.zeros(0), "cls": np.zeros(0, int)}]
    assert evaluate(none, gt, CFG.keys)["summary"]["mAP50"] == 0.0
    # metade correta, ranking perfeito: AP = 0.5 (101 pontos)
    assert np.isclose(average_precision(np.array([True]), np.array([0.9]), 2), 51 / 101)
