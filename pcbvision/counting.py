"""Módulo independente de contagem de componentes.

Entrada: detecções brutas de qualquer backend (podem conter repetições vindas de tiles e escalas
sobrepostas). Saída: lista final de componentes + contagens por classe e por status.

Definições (usadas na interface e nos relatórios):
  • Componente DETECTADO  — detecção final, após filtro de confiança mínima (τ_det) e remoção de
                            duplicatas. Cada componente físico deve corresponder a uma única linha.
  • Componente CLASSIFICADO — detectado cuja classe é considerada confiável: confiança ≥ τ_cls,
                            sem conflito com outra classe na mesma região e (quando o backend
                            fornece distribuição por classe) margem top-1 − top-2 ≥ margem mínima.
  • CLASSIFICAÇÃO INCERTA — detectado que não atende a algum critério acima. Continua contado na
                            classe mais provável, mas sinalizado com o motivo.

Invariantes garantidos (verificados em `CountResult.check`):
  detectados = classificados + incertos
  Σ_classes total[c] = detectados ;  total[c] = classificados[c] + incertos[c]
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field

import numpy as np

from .classes import ClassConfig, load_class_config
from .detections import Detections
from .geometry import ios_matrix, iou_matrix, nms

STATUS_CONFIRMED = "classificado"
STATUS_UNCERTAIN = "incerto"


@dataclass
class CountConfig:
    det_conf: float = 0.25          # τ_det: confiança mínima para existir como detecção
    cls_conf: float = 0.50          # τ_cls: confiança mínima para classificação "confiável"
    nms_iou: float = 0.50           # mesma classe: IoU acima disso = duplicata
    ios_thr: float = 0.85           # mesma classe: fragmento contido em outra caixa = duplicata
    cross_iou: float = 0.60         # classes diferentes: IoU acima disso = mesmo objeto (conflito)
    min_margin: float = 0.15        # margem top1−top2 mínima (se houver probs)

    def validate(self) -> "CountConfig":
        if not (0 <= self.det_conf <= 1 and 0 <= self.cls_conf <= 1):
            raise ValueError("limiares devem estar em [0, 1]")
        if self.cls_conf < self.det_conf:
            self.cls_conf = self.det_conf
        return self


@dataclass
class Component:
    id: int
    cls: str
    conf: float
    box: tuple[float, float, float, float]
    status: str
    reason: str = ""
    alt_cls: str | None = None
    alt_conf: float | None = None


@dataclass
class CountResult:
    components: list[Component]
    per_class: dict[str, dict[str, int]]      # {cls: {"total","classificado","incerto"}}
    totals: dict[str, int]                     # {"detectados","classificados","incertos"}
    stats: dict[str, int] = field(default_factory=dict)
    config: dict = field(default_factory=dict)

    def check(self) -> None:
        t = self.totals
        assert t["detectados"] == t["classificados"] + t["incertos"], "detectados ≠ classificados + incertos"
        assert sum(v["total"] for v in self.per_class.values()) == t["detectados"], "Σ classes ≠ total"
        for c, v in self.per_class.items():
            assert v["total"] == v[STATUS_CONFIRMED] + v[STATUS_UNCERTAIN], f"inconsistência em {c}"
        assert len(self.components) == t["detectados"]

    def counts(self) -> dict[str, int]:
        return {c: v["total"] for c, v in self.per_class.items()}


def _dedupe_same_class(d: Detections, cfg: CountConfig) -> tuple[np.ndarray, int]:
    keep_all = []
    for c in np.unique(d.cls_ids):
        idx = np.where(d.cls_ids == c)[0]
        k = nms(d.boxes[idx], d.scores[idx], cfg.nms_iou, cfg.ios_thr)
        keep_all.append(idx[k])
    keep = np.sort(np.concatenate(keep_all)) if keep_all else np.zeros(0, dtype=int)
    return keep, len(d) - len(keep)


def count_components(dets: Detections, cfg: CountConfig | None = None,
                     classes: ClassConfig | None = None) -> CountResult:
    cfg = (cfg or CountConfig()).validate()
    classes = classes or load_class_config()
    keys = classes.keys
    n_in = len(dets)

    # 1) confiança mínima
    d = dets.subset(np.where(dets.scores >= cfg.det_conf)[0]) if n_in else dets
    n_conf = len(d)

    # 2) duplicatas da mesma classe (tiles/escalas sobrepostos, fragmentos)
    keep, n_dup = _dedupe_same_class(d, cfg) if len(d) else (np.zeros(0, dtype=int), 0)
    d = d.subset(keep)

    # 3) conflitos entre classes: mesmo objeto físico com rótulos diferentes
    order = np.argsort(-d.scores, kind="stable")
    alive = np.ones(len(d), dtype=bool)
    conflict_alt: dict[int, tuple[int, float]] = {}
    n_conflict = 0
    if len(d) > 1:
        for i in order:
            if not alive[i]:
                continue
            others = np.where(alive & (d.cls_ids != d.cls_ids[i]))[0]
            others = others[others != i]
            if len(others) == 0:
                continue
            iou = iou_matrix(d.boxes[i:i + 1], d.boxes[others])[0]
            ios = ios_matrix(d.boxes[i:i + 1], d.boxes[others])[0]
            hit = others[(iou >= cfg.cross_iou) | ((ios >= 0.9) & (iou >= 0.4))]
            if len(hit):
                best = hit[np.argmax(d.scores[hit])]
                conflict_alt[i] = (int(d.cls_ids[best]), float(d.scores[best]))
                alive[hit] = False
                n_conflict += len(hit)
    d = d.subset(np.where(alive)[0]) if len(d) else d
    # reindexa conflitos para os índices sobreviventes
    remap = {old: new for new, old in enumerate(np.where(alive)[0])}
    conflict_alt = {remap[k]: v for k, v in conflict_alt.items() if k in remap}

    # 4) status
    comps: list[Component] = []
    per_class = {k: {"total": 0, STATUS_CONFIRMED: 0, STATUS_UNCERTAIN: 0} for k in keys}
    order = np.argsort(-d.scores, kind="stable")
    for new_id, i in enumerate(order, start=1):
        c = keys[int(d.cls_ids[i])]
        conf = float(d.scores[i])
        reasons, alt, alt_conf = [], None, None
        if conf < cfg.cls_conf:
            reasons.append(f"confiança {conf:.2f} < {cfg.cls_conf:.2f}")
        if i in conflict_alt:
            a, s = conflict_alt[i]
            alt, alt_conf = keys[a], s
            reasons.append(f"conflito com {keys[a]} ({s:.2f})")
        if d.probs is not None and d.probs.shape[1] >= 2:
            p = np.sort(d.probs[i])[::-1]
            if p[0] - p[1] < cfg.min_margin:
                reasons.append(f"margem top1−top2 {p[0] - p[1]:.2f} < {cfg.min_margin:.2f}")
                if alt is None:
                    j = int(np.argsort(d.probs[i])[::-1][1])
                    alt, alt_conf = keys[j], float(d.probs[i][j])
        status = STATUS_UNCERTAIN if reasons else STATUS_CONFIRMED
        x1, y1, x2, y2 = (float(v) for v in d.boxes[i])
        comps.append(Component(new_id, c, conf, (x1, y1, x2, y2), status, "; ".join(reasons), alt, alt_conf))
        per_class[c]["total"] += 1
        per_class[c][status] += 1

    n_conf_ok = sum(1 for x in comps if x.status == STATUS_CONFIRMED)
    res = CountResult(
        components=comps,
        per_class=per_class,
        totals={"detectados": len(comps), "classificados": n_conf_ok, "incertos": len(comps) - n_conf_ok},
        stats={"entrada_bruta": n_in, "acima_limiar": n_conf, "duplicatas_removidas": n_dup,
               "conflitos_resolvidos": n_conflict},
        config=asdict(cfg),
    )
    res.check()
    return res


def components_to_detections(res: CountResult, classes: ClassConfig | None = None) -> Detections:
    classes = classes or load_class_config()
    if not res.components:
        return Detections.empty()
    return Detections(
        np.array([c.box for c in res.components]),
        np.array([c.conf for c in res.components]),
        np.array([classes.id_of(c.cls) for c in res.components]),
    )
