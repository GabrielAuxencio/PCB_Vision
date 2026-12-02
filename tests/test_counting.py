import numpy as np
import pytest

from pcbvision.classes import load_class_config
from pcbvision.counting import STATUS_CONFIRMED, STATUS_UNCERTAIN, CountConfig, count_components
from pcbvision.detections import Detections

CFG = load_class_config()
R, C, IC = CFG.id_of("resistor"), CFG.id_of("capacitor"), CFG.id_of("ic")


def test_duplicates_and_conflicts():
    boxes = [[0, 0, 10, 20], [1, 0, 11, 20],          # mesmo resistor visto em dois tiles → 1
             [0, 0, 10, 9],                             # fragmento do mesmo resistor (contido) → removido
             [100, 100, 140, 140], [101, 101, 141, 141],  # mesmo objeto, IC × capacitor → conflito
             [300, 300, 310, 320]]                      # resistor de baixa confiança → incerto
    d = Detections(np.array(boxes, float), [0.9, 0.8, 0.6, 0.85, 0.7, 0.35], [R, R, R, IC, C, R])
    res = count_components(d, CountConfig(det_conf=0.3, cls_conf=0.5))
    assert res.totals["detectados"] == 3
    assert res.per_class["resistor"] == {"total": 2, STATUS_CONFIRMED: 1, STATUS_UNCERTAIN: 1}
    assert res.per_class["ic"]["total"] == 1 and res.per_class["ic"][STATUS_UNCERTAIN] == 1
    ic = [c for c in res.components if c.cls == "ic"][0]
    assert ic.alt_cls == "capacitor" and "conflito" in ic.reason
    assert res.stats["duplicatas_removidas"] == 2 and res.stats["conflitos_resolvidos"] == 1
    res.check()


@pytest.mark.parametrize("seed", range(5))
def test_invariants_random(seed):
    rng = np.random.default_rng(seed)
    n = 300
    xy = rng.uniform(0, 1000, (n, 2)); wh = rng.uniform(5, 60, (n, 2))
    d = Detections(np.c_[xy, xy + wh], rng.uniform(0, 1, n), rng.integers(0, len(CFG.keys), n),
                   rng.dirichlet(np.ones(len(CFG.keys)), n))
    res = count_components(d, CountConfig(det_conf=0.2, cls_conf=0.6))
    assert sum(v["total"] for v in res.per_class.values()) == res.totals["detectados"]
    assert res.totals["detectados"] == res.totals["classificados"] + res.totals["incertos"]
    assert all(c.conf >= 0.2 for c in res.components)
    assert all(c.status == STATUS_UNCERTAIN for c in res.components if c.conf < 0.6)


def test_empty_and_threshold_order():
    res = count_components(Detections.empty(), CountConfig(det_conf=0.5, cls_conf=0.1))
    assert res.totals == {"detectados": 0, "classificados": 0, "incertos": 0}
    assert res.config["cls_conf"] == 0.5  # τ_cls nunca abaixo de τ_det


@pytest.mark.parametrize("seed", range(3))
def test_filter_after_equals_count_at_threshold(seed):
    """Propriedade usada em scripts/evaluate.py: contar no limiar t == contar em t0<t e filtrar conf ≥ t."""
    rng = np.random.default_rng(100 + seed)
    n = 400
    xy = rng.uniform(0, 600, (n, 2)); wh = rng.uniform(8, 50, (n, 2))
    d = Detections(np.c_[xy, xy + wh], rng.uniform(0, 1, n), rng.integers(0, len(CFG.keys), n))
    low = count_components(d, CountConfig(det_conf=0.05, cls_conf=0.5))
    for t in (0.2, 0.45, 0.7):
        direct = count_components(d, CountConfig(det_conf=t, cls_conf=0.5))
        a = sorted((c.cls, round(c.conf, 9), c.box) for c in direct.components)
        b = sorted((c.cls, round(c.conf, 9), c.box) for c in low.components if c.conf >= t)
        assert a == b
