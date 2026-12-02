"""PCB Vision — aplicação web (Streamlit).

Execute:  streamlit run app.py
"""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import streamlit as st

from pcbvision import __version__
from pcbvision.classes import load_class_config
from pcbvision.counting import STATUS_CONFIRMED, STATUS_UNCERTAIN, CountConfig
from pcbvision.detectors import load_detector
from pcbvision.pipeline import PCBVisionPipeline
from pcbvision.report import build_report, components_table, summary_table, to_csv_bytes, to_json_bytes
from pcbvision.visualize import draw_components, encode_png

ROOT = Path(__file__).resolve().parent
MODELS_DIR = Path(os.environ.get("PCB_VISION_MODELS", ROOT / "models"))
EXAMPLES_DIR = ROOT / "assets" / "examples"
MAX_SIDE = 8000          # imagens maiores são reduzidas (memória/tempo)
DISPLAY_SIDE = 1800      # redução apenas para exibição no navegador

CLASSES = load_class_config()

st.set_page_config(page_title="PCB Vision", page_icon="🔍", layout="wide", initial_sidebar_state="auto")

# ----------------------------------------------------------------------------- estilo
st.markdown("""
<style>
:root { --pv-navy:#0B1F33; --pv-teal:#14B8A6; --pv-muted:#64748B; --pv-card:#FFFFFF; --pv-border:#E2E8F0; }
.block-container { padding-top: 1.2rem; padding-bottom: 3rem; max-width: 1400px; }
.pv-hero { position:relative; overflow:hidden; border-radius:16px; padding:22px 26px; margin-bottom:18px;
  color:#E6F1F8; background:
   repeating-linear-gradient(90deg, rgba(20,184,166,.08) 0 1px, transparent 1px 28px),
   repeating-linear-gradient(0deg, rgba(20,184,166,.08) 0 1px, transparent 1px 28px),
   linear-gradient(135deg, #0B1F33 0%, #12385A 60%, #0E4D4A 100%); }
.pv-hero h1 { font-size: clamp(1.6rem, 4vw, 2.4rem); margin:0; color:#fff; letter-spacing:-.5px; }
.pv-hero h1 span { color: var(--pv-teal); }
.pv-hero p { margin:.35rem 0 0 0; font-size: clamp(.9rem, 2.2vw, 1.02rem); color:#C9DCEA; max-width: 900px; }
.pv-chip { display:inline-block; font-size:.72rem; padding:2px 9px; border-radius:999px; margin-right:6px;
  background: rgba(20,184,166,.18); color:#9FF3E6; border:1px solid rgba(20,184,166,.35); }
.pv-grid { display:grid; gap:12px; grid-template-columns: repeat(auto-fit, minmax(150px, 1fr)); margin: 6px 0 14px 0; }
.pv-card { background: var(--pv-card); border:1px solid var(--pv-border); border-radius:14px; padding:12px 14px;
  border-left:6px solid var(--accent, #14B8A6); box-shadow: 0 1px 2px rgba(15,23,42,.05); }
.pv-card .lbl { font-size:.78rem; color: var(--pv-muted); text-transform: uppercase; letter-spacing:.4px; }
.pv-card .val { font-size: 1.9rem; font-weight: 700; color:#0F172A; line-height:1.15; }
.pv-card .sub { font-size:.78rem; color: var(--pv-muted); }
.pv-card.kpi .val { font-size: 2.1rem; }
.pv-section { font-weight:700; font-size:1.05rem; margin: 10px 0 2px 0; color:#0F172A; }
.pv-note { font-size:.82rem; color: var(--pv-muted); }
@media (max-width: 640px) {
  .pv-hero { padding: 16px; border-radius: 12px; }
  .pv-card .val { font-size: 1.5rem; }
  .pv-grid { grid-template-columns: repeat(2, minmax(0, 1fr)); }
}
@media (prefers-color-scheme: dark) {
  :root { --pv-card:#0F172A; --pv-border:#1E293B; --pv-muted:#94A3B8; }
  .pv-card .val, .pv-section { color:#F1F5F9; }
}
</style>
""", unsafe_allow_html=True)


# ----------------------------------------------------------------------------- utilidades
def stretch(fn, *args, **kwargs):
    """Chama widgets ocupando a largura disponível, compatível com versões novas e antigas do Streamlit."""
    try:
        return fn(*args, width="stretch", **kwargs)
    except Exception:
        return fn(*args, use_container_width=True, **kwargs)


def list_models() -> list[Path]:
    if not MODELS_DIR.exists():
        return []
    pri = {".pt": 0, ".onnx": 1, ".joblib": 2}
    files = [p for p in MODELS_DIR.iterdir() if p.suffix.lower() in pri]
    return sorted(files, key=lambda p: (pri[p.suffix.lower()], p.name))


def model_card(path: Path) -> dict:
    side = path.with_suffix(".json")
    if side.exists():
        try:
            return json.loads(side.read_text(encoding="utf-8"))
        except Exception:
            return {}
    return {}


@st.cache_resource(show_spinner="Carregando modelo…")
def get_pipeline(path: str, mtime: float) -> PCBVisionPipeline:  # mtime invalida o cache se o arquivo mudar
    return PCBVisionPipeline(load_detector(path), CLASSES)


def decode_image(data: bytes) -> np.ndarray | None:
    arr = np.frombuffer(data, dtype=np.uint8)
    img = cv2.imdecode(arr, cv2.IMREAD_COLOR)  # aplica orientação EXIF (fotos de celular)
    if img is None:
        return None
    h, w = img.shape[:2]
    if max(h, w) > MAX_SIDE:
        s = MAX_SIDE / max(h, w)
        img = cv2.resize(img, (round(w * s), round(h * s)), interpolation=cv2.INTER_AREA)
    return img


def for_display(img: np.ndarray) -> np.ndarray:
    h, w = img.shape[:2]
    s = min(1.0, DISPLAY_SIDE / max(h, w))
    return img if s == 1.0 else cv2.resize(img, (round(w * s), round(h * s)), interpolation=cv2.INTER_AREA)


def card(label: str, value, sub: str = "", accent: str = "#14B8A6", kpi: bool = False) -> str:
    return (f'<div class="pv-card{" kpi" if kpi else ""}" style="--accent:{accent}">'
            f'<div class="lbl">{label}</div><div class="val">{value}</div><div class="sub">{sub}</div></div>')


def bar_chart(summary: pd.DataFrame):
    df = summary[summary.classe != "TOTAL"].copy()
    long = df.melt(id_vars=["classe", "classe_pt"], value_vars=["classificados", "incertos"],
                   var_name="status", value_name="quantidade")
    order = [CLASSES.by_key(k).plural_pt for k in CLASSES.keys]
    colors = [CLASSES.by_key(k).color for k in CLASSES.keys]
    try:
        import altair as alt
        chart = alt.Chart(long).mark_bar(cornerRadiusTopLeft=4, cornerRadiusTopRight=4).encode(
            x=alt.X("classe_pt:N", sort=order, title=None, axis=alt.Axis(labelAngle=-30)),
            y=alt.Y("sum(quantidade):Q", title="Componentes"),
            color=alt.Color("classe_pt:N", scale=alt.Scale(domain=order, range=colors), legend=None),
            opacity=alt.Opacity("status:N", scale=alt.Scale(domain=["classificados", "incertos"], range=[1.0, 0.4]),
                                legend=alt.Legend(title="Status", orient="top")),
            order=alt.Order("status:N", sort="ascending"),
            tooltip=[alt.Tooltip("classe_pt:N", title="Classe"), alt.Tooltip("status:N", title="Status"),
                     alt.Tooltip("quantidade:Q", title="Quantidade")],
        ).properties(height=340)
        stretch(st.altair_chart, chart)
    except Exception:
        pivot = df.set_index("classe_pt")[["classificados", "incertos"]].reindex(order)
        st.bar_chart(pivot)


# ----------------------------------------------------------------------------- cabeçalho
st.markdown("""
<div class="pv-hero">
  <span class="pv-chip">Visão computacional</span><span class="pv-chip">Detecção · Classificação · Contagem</span>
  <h1>PCB <span>Vision</span></h1>
  <p>Envie a foto de uma placa de circuito impresso para localizar, classificar e contar automaticamente
  resistores, capacitores, diodos, transistores e circuitos integrados — com LEDs, indutores e conectores como
  classes adicionais. Os resultados podem ser exportados em CSV, JSON e PNG.</p>
</div>
""", unsafe_allow_html=True)

# ----------------------------------------------------------------------------- barra lateral
models = list_models()
with st.sidebar:
    st.header("Configurações")
    if not models:
        st.error(f"Nenhum modelo encontrado em `{MODELS_DIR}`. Coloque um arquivo `.pt`, `.onnx` ou `.joblib` lá.")
        st.stop()
    env_model = os.environ.get("PCB_VISION_MODEL")
    default_idx = next((i for i, m in enumerate(models) if env_model and m.name == Path(env_model).name), 0)
    model_path = st.selectbox("Modelo", models, index=default_idx, format_func=lambda p: p.name)
    mcard = model_card(model_path)
    rec = mcard.get("limiares_recomendados", {})
    if mcard.get("descricao"):
        st.caption(mcard["descricao"])

    st.subheader("Limiares")
    det_conf = st.slider("Limiar de confiança (detecção)", 0.01, 0.95, float(rec.get("deteccao", 0.25)), 0.01,
                         help="Detecções abaixo deste valor são descartadas.")
    cls_conf = st.slider("Limiar de classificação confiável", 0.01, 0.99,
                         max(det_conf, float(rec.get("classificacao", 0.5))), 0.01,
                         help="Detecções com confiança entre os dois limiares são contadas, mas marcadas como "
                              "'classificação incerta'.")
    if cls_conf < det_conf:
        st.caption("O limiar de classificação foi ajustado para ser ≥ limiar de detecção.")
        cls_conf = det_conf
    ppr = mcard.get("pos_processamento_recomendado") or {}
    with st.expander("Pós-processamento (avançado)"):
        st.caption("Valores iniciais: os escolhidos na validação para este modelo (quando disponíveis).")
        nms_iou = st.slider("IoU para duplicatas (mesma classe)", 0.2, 0.9, float(ppr.get("nms_iou", 0.5)), 0.05)
        ios_thr = st.slider("Fragmento contido (IoS, mesma classe)", 0.5, 1.0, float(ppr.get("ios_thr", 0.85)), 0.05,
                            help="Caixa menor com esta fração da sua área dentro de outra da mesma classe é "
                                 "tratada como fragmento/duplicata.")
        cross_iou = st.slider("IoU para conflito entre classes", 0.2, 0.95, float(ppr.get("cross_iou", 0.6)), 0.05)
        margin = st.slider("Margem mínima top-1 − top-2", 0.0, 0.5, 0.15, 0.01,
                           help="Usada quando o modelo fornece a distribuição de probabilidades por classe.")

    st.subheader("Visualização")
    show_labels = st.toggle("Mostrar rótulos", value=True)
    show_conf = st.toggle("Mostrar confiança", value=True)
    show_unc = st.toggle("Mostrar classificações incertas", value=True)
    vis_classes = st.multiselect("Classes exibidas", CLASSES.keys, default=CLASSES.keys,
                                 format_func=lambda k: CLASSES.by_key(k).plural_pt)

    if mcard.get("metricas_teste"):
        with st.expander("Desempenho medido do modelo"):
            mt = mcard["metricas_teste"]
            st.markdown(f"Conjunto de teste: **{mt.get('placas', '?')} placas** não vistas no treino.")
            st.markdown(f"mAP50 = **{mt.get('mAP50', float('nan')):.3f}** · mAP50:95 = **{mt.get('mAP50_95', float('nan')):.3f}**")
            if "por_classe_AP50" in mt:
                st.dataframe(pd.DataFrame({"AP50": mt["por_classe_AP50"]}).rename(
                    index=lambda k: CLASSES.by_key(k).plural_pt).round(3))
            if mcard.get("aviso"):
                st.warning(mcard["aviso"])
    st.caption(f"PCB Vision v{__version__}")

count_cfg = CountConfig(det_conf=det_conf, cls_conf=cls_conf, nms_iou=nms_iou, ios_thr=ios_thr, cross_iou=cross_iou,
                        min_margin=margin)

# ----------------------------------------------------------------------------- entrada
c_up, c_ex = st.columns([3, 2])
with c_up:
    up = st.file_uploader("Imagem da PCB (JPG, JPEG ou PNG)", type=["jpg", "jpeg", "png"])
examples = sorted(EXAMPLES_DIR.glob("*.jpg")) + sorted(EXAMPLES_DIR.glob("*.png")) if EXAMPLES_DIR.exists() else []
with c_ex:
    ex_choice = None
    if examples:
        ex_choice = st.selectbox("…ou use uma imagem de exemplo", ["—"] + [p.name for p in examples])

data, name = None, None
if up is not None:
    data, name = up.getvalue(), up.name
elif ex_choice and ex_choice != "—":
    data, name = (EXAMPLES_DIR / ex_choice).read_bytes(), ex_choice

if data is None:
    st.info("Envie uma imagem para começar. Fotos de cima, bem iluminadas, com a placa ocupando a maior parte do "
            "quadro, dão os melhores resultados.")
    st.stop()

image = decode_image(data)
if image is None:
    st.error("Não foi possível ler a imagem. Verifique se o arquivo é um JPG/PNG válido.")
    st.stop()

img_hash = hashlib.sha1(data).hexdigest()[:16]
run_key = f"{img_hash}|{model_path.name}|{model_path.stat().st_mtime}"
h, w = image.shape[:2]

col_img, col_act = st.columns([3, 1])
with col_img:
    st.image(for_display(image), channels="BGR", caption=f"Imagem original — {name} ({w}×{h} px)")
with col_act:
    st.markdown('<div class="pv-section">Análise</div>', unsafe_allow_html=True)
    st.markdown(f'<div class="pv-note">Modelo: <b>{model_path.name}</b></div>', unsafe_allow_html=True)
    clicked = stretch(st.button, "Detectar componentes", type="primary")
    if st.session_state.get("run_key") == run_key:
        st.success("Detecção concluída. Ajuste os limiares na barra lateral — a contagem é recalculada na hora.")

if clicked:
    try:
        pipe = get_pipeline(str(model_path), model_path.stat().st_mtime)
        bar = st.progress(0.0, text="Detectando componentes…")
        raw, t_det = pipe.detect_raw(image, progress=lambda f: bar.progress(min(1.0, f), text="Detectando componentes…"))
        bar.empty()
        st.session_state.update(run_key=run_key, raw=raw, t_det=t_det, model_info=pipe.detector.info)
    except Exception as e:  # noqa: BLE001
        st.error(f"Falha na detecção: {e}")
        st.exception(e)
        st.stop()
    st.rerun()  # fora do try: st.rerun() funciona lançando uma exceção de controle

if st.session_state.get("run_key") != run_key:
    st.stop()

# ----------------------------------------------------------------------------- resultados
pipe = get_pipeline(str(model_path), model_path.stat().st_mtime)
res, t_cnt = pipe.count(st.session_state["raw"], count_cfg)
t_det = st.session_state["t_det"]
timings = {"deteccao": round(t_det, 3), "contagem": round(t_cnt, 4), "total": round(t_det + t_cnt, 3)}
tot = res.totals

st.markdown('<div class="pv-section">Resumo</div>', unsafe_allow_html=True)
st.markdown('<div class="pv-grid">' + "".join([
    card("Componentes detectados", tot["detectados"], "após remoção de duplicatas", "#0EA5E9", True),
    card("Classificados", tot[ "classificados"], f"confiança ≥ {cls_conf:.2f}, sem conflito", "#22C55E", True),
    card("Classificação incerta", tot["incertos"], "contados, mas sinalizados", "#F59E0B", True),
    card("Tempo de processamento", f"{timings['total']:.2f} s",
         f"detecção {timings['deteccao']:.2f} s · contagem {timings['contagem'] * 1000:.0f} ms", "#64748B", True),
]) + "</div>", unsafe_allow_html=True)

st.markdown('<div class="pv-section">Contagem por classe</div>', unsafe_allow_html=True)
cards = []
for ci in CLASSES.classes:
    v = res.per_class[ci.key]
    tag = "" if ci.required else " · adicional"
    cards.append(card(ci.plural_pt, v["total"], f"{v[STATUS_CONFIRMED]} classificados · {v[STATUS_UNCERTAIN]} incertos{tag}",
                      ci.color))
st.markdown('<div class="pv-grid">' + "".join(cards) + "</div>", unsafe_allow_html=True)

annotated = draw_components(image, res, CLASSES, show_labels=show_labels, show_conf=show_conf,
                            show_uncertain=show_unc, only_classes=set(vis_classes))
comp_df = components_table(res, CLASSES)
summ_df = summary_table(res, CLASSES)

tab_img, tab_det, tab_chart, tab_rep = st.tabs(["Imagens", "Detecções", "Distribuição", "Relatório"])
with tab_img:
    a, b = st.columns(2)
    with a:
        st.image(for_display(image), channels="BGR", caption="Original")
    with b:
        st.image(for_display(annotated), channels="BGR",
                 caption="Componentes identificados (tracejado = classificação incerta)")
    st.caption("Legenda: " + " · ".join(
        f"<span style='color:{c.color};font-weight:700'>■</span> {c.plural_pt}" for c in CLASSES.classes),
        unsafe_allow_html=True)

with tab_det:
    f1, f2 = st.columns(2)
    with f1:
        f_cls = st.multiselect("Filtrar classes", CLASSES.keys, default=CLASSES.keys,
                               format_func=lambda k: CLASSES.by_key(k).plural_pt, key="f_cls")
    with f2:
        f_st = st.multiselect("Filtrar status", [STATUS_CONFIRMED, STATUS_UNCERTAIN],
                              default=[STATUS_CONFIRMED, STATUS_UNCERTAIN], key="f_st")
    view = comp_df[comp_df.classe.isin(f_cls) & comp_df.status.isin(f_st)]
    st.caption(f"{len(view)} de {len(comp_df)} componentes")
    stretch(st.dataframe, view[["id", "classe_pt", "status", "confianca", "x1", "y1", "x2", "y2",
                                "classe_alternativa", "motivo_incerteza"]],
            hide_index=True, height=420,
            column_config={"classe_pt": "Classe", "status": "Status",
                           "confianca": st.column_config.ProgressColumn("Confiança", min_value=0.0, max_value=1.0,
                                                                        format="%.2f"),
                           "classe_alternativa": "Classe alternativa", "motivo_incerteza": "Motivo da incerteza"})

with tab_chart:
    bar_chart(summ_df)
    st.caption("Barras sólidas: classificados. Barras translúcidas: classificação incerta.")

with tab_rep:
    st.markdown("**Resumo por classe**")
    stretch(st.dataframe, summ_df.rename(columns={"classe_pt": "Classe", "obrigatoria": "Obrigatória",
                                                   "total": "Total", "classificados": "Classificados",
                                                   "incertos": "Incertos"}).drop(columns=["classe"]),
            hide_index=True)
    s = res.stats
    st.markdown(f"""
**Pós-processamento**
- Detecções brutas do modelo (todas as janelas/escalas): **{s['entrada_bruta']}**
- Acima do limiar de confiança ({det_conf:.2f}): **{s['acima_limiar']}**
- Duplicatas removidas (mesma classe, IoU ≥ {nms_iou:.2f} ou fragmento com IoS ≥ {ios_thr:.2f}): **{s['duplicatas_removidas']}**
- Conflitos entre classes resolvidos (IoU ≥ {cross_iou:.2f}): **{s['conflitos_resolvidos']}**
- Componentes finais: **{tot['detectados']}** = {tot['classificados']} classificados + {tot['incertos']} incertos

**Definições**
- *Detectado*: detecção final após o limiar de confiança e a remoção de duplicatas — um por componente físico.
- *Classificado*: detectado com confiança ≥ {cls_conf:.2f}, sem conflito com outra classe na mesma região e com margem suficiente entre as duas classes mais prováveis.
- *Classificação incerta*: detectado que não atende a algum critério acima; continua contado na classe mais provável.
""")
    with st.expander("Detalhes do modelo"):
        st.json(st.session_state.get("model_info", {}))

report = build_report(res, image_name=name, image_size=(w, h), model_info=st.session_state.get("model_info", {}),
                      timings=timings, classes=CLASSES)
stem = Path(name).stem
st.markdown('<div class="pv-section">Exportar resultados</div>', unsafe_allow_html=True)
d1, d2, d3, d4 = st.columns(4)
with d1:
    stretch(st.download_button, "Relatório CSV", to_csv_bytes(comp_df), f"{stem}_componentes.csv", "text/csv")
with d2:
    stretch(st.download_button, "Resumo CSV", to_csv_bytes(summ_df), f"{stem}_resumo.csv", "text/csv")
with d3:
    stretch(st.download_button, "Relatório JSON", to_json_bytes(report), f"{stem}_relatorio.json", "application/json")
with d4:
    stretch(st.download_button, "Imagem anotada (PNG)", encode_png(annotated), f"{stem}_anotada.png", "image/png")

if mcard.get("aviso"):
    st.caption(f"⚠️ {mcard['aviso']}")
