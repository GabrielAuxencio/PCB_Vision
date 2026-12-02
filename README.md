# PCB Vision

**Sistema de detecção, classificação e contagem de componentes eletrônicos em placas de circuito impresso.**

Recebe a foto de uma PCB e entrega: caixas delimitadoras por componente, classe e confiança, contagem por classe
(com distinção entre *classificados* e *classificação incerta*), imagem anotada, relatório e exportação em
CSV, JSON e PNG — por uma aplicação web Streamlit responsiva (desktop e celular) ou pela linha de comando.

Classes obrigatórias: **resistor, capacitor, diodo, transistor, circuito integrado**. Classes adicionais
(o dataset permite): **LED, indutor, conector**.

---

## 1. Estado do projeto — o que foi executado e o que está pendente

| Item | Situação |
|---|---|
| Inspeção e auditoria do dataset PCB-WACV-2019 | **Executado** (seção 3) |
| Conversão VOC → YOLO, normalização, `data.yaml`, split por placa física, tiles | **Executado** |
| Módulo de contagem independente, relatórios CSV/JSON/PNG, avaliação | **Executado e testado** (pytest) |
| Baseline clássico (CPU, sem deep learning) treinado e avaliado no teste | **Executado** — métricas reais na seção 6 |
| Aplicação Streamlit | Implementada; fluxo completo executado com simulador da API (ver seção 8) |
| **Treino do YOLO26** | **PENDENTE** — o ambiente de desenvolvimento não tinha GPU, PyTorch nem acesso à rede para instalar o `ultralytics`. Scripts e notebook Colab prontos (seção 5). |
| Fusão com datasets externos (Hugging Face / Roboflow) | **PENDENTE** — sem acesso à rede para baixá-los; script `merge_external.py` pronto |

Nenhuma métrica de YOLO é apresentada neste repositório porque nenhum YOLO foi treinado aqui.

---

## 2. Início rápido

```bash
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
streamlit run app.py                                     # abre em http://localhost:8501
```

O app lista os modelos da pasta `models/` (`.pt` > `.onnx` > `.joblib`). O repositório já traz
`models/baseline_classico.joblib` (baseline clássico); depois de treinar o YOLO, copie `best.pt` (ou o `.onnx`)
para `models/` e selecione-o na barra lateral.

Linha de comando (mesmo pipeline):
```bash
python scripts/predict.py --model models/baseline_classico.joblib --source assets/examples --out outputs
```

Testes: `python -m pytest -q tests`

---

## 3. Dataset PCB-WACV-2019 — inspeção e preparação

```bash
python scripts/prepare_dataset.py --src /caminho/pcb_wacv_2019 --out data --reports reports/dataset
```

Saídas: `data/yolo_full/` (YOLO em resolução original), `data/yolo_tiles/` (tiles multiescala para treino),
`data/*/data.yaml`, `data/processed/{annotations,boards,qa_issues}.csv`, `reports/dataset/dataset_report.md` e gráficos.

### 3.1 O que foi encontrado (execução real)

| Item | Valor |
|---|---|
| Fotos / placas físicas | **47 fotos** de **28 placas físicas** (pares Top/Bottom e fotos repetidas da mesma placa) |
| Resolução | de 560×701 a 5 985×3 990 px |
| Objetos nos XML | **18 201** — dos quais 9 190 `text` e 995 `component text` (rótulos de texto, não componentes) |
| Tipos distintos | 33 (31 tipos de componente + 2 de texto), listados em `reports/dataset/raw_types.csv` |
| Componentes-alvo após mapeamento | **6 452** · fundo: 11 468 · ignorados (`unknown`): 281 |

| Classe | Instâncias | Fotos com a classe | Mediana L×A (px) |
|---|---:|---:|---|
| Resistor | 2 191 | 44 | 32 × 33 |
| Capacitor | 2 780 | 43 | 36 × 35 |
| Diodo | 77 | 23 | 77 × 80 |
| Transistor | 84 | 20 | 64,5 × 61 |
| Circuito integrado | 386 | 39 | 105 × 110,5 |
| LED | 214 | 30 | 57 × 65 |
| Indutor | 99 | 22 | 58 × 81 |
| Conector | 621 | 47 | 148 × 148 |

Auditoria (15 verificações; detalhes em `data/processed/qa_issues.csv`):

* **6 imagens duplicadas**: 6 pastas trazem a mesma foto em `.jpg` e `.png` (diferença média 0,5–2,3/255; dois PNG
  com canal alfa totalmente opaco). Usa-se só a imagem referenciada no XML — evita contar a mesma placa duas vezes.
* **4 nomes malformados** (TAB como separador, aspas desbalanceadas), por exemplo `connector\t"Port 2"`; o parser
  os interpreta corretamente.
* **Zero** caixas inválidas, com cantos trocados, fora da imagem, degeneradas (< 2 px), duplicatas exatas ou quase
  exatas (IoU ≥ 0,9), conflitos entre classes (IoU ≥ 0,9), tipos não mapeados ou divergência de tamanho XML × imagem.
  Nenhum par de caixas da mesma classe tem IoU ≥ 0,5. Menor caixa-alvo: 6 × 6 px.
* Observação: o README do dataset menciona "cerca de 60 mil instâncias"; os XML entregues contêm 18 201 objetos.
  Os números deste projeto são os contados nos arquivos.

Divisão resultante (seed 42):

| Conjunto | Fotos | Placas físicas | Resist. | Capac. | Diodos | Trans. | CIs | LEDs | Indut. | Conect. | Total |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Treino | 33 | 19 | 1 726 | 2 162 | 54 | 59 | 258 | 150 | 71 | 420 | 4 900 |
| Validação | 6 | 4 | 261 | 255 | 12 | 14 | 40 | 27 | 10 | 124 | 743 |
| Teste | 8 | 5 | 204 | 363 | 11 | 11 | 88 | 37 | 18 | 77 | 809 |

Validação: DigitalDiscovery, DuetWIFI, XCM-307A, Zybo · Teste: EDA-008, RPI3B, SystemAce, ThingMagicM6e, UTL-103.

Tiles YOLO gerados: 619 (treino) / 124 (val.) / 82 (teste), com 23 215 / 3 607 / 2 581 rótulos; 2 944 regiões
mascaradas (objetos cortados ou `unknown`).

### 3.2 Decisões de mapeamento (configuráveis em `configs/classes.yaml`)

| Classe canônica | Tipos brutos incluídos |
|---|---|
| resistor | resistor, resistor network (rede resistiva = 1 componente), resistor jumper (0 Ω) |
| capacitor | capacitor, electrolytic capacitor, capacitor jumper |
| diode | diode, zener diode, diode zener array |
| transistor | transistor |
| ic | ic |
| led | led (mantido separado de diodo) |
| inductor | inductor, ferrite bead (elemento indutivo de ferrite) |
| connector | connector |

* **Fundo** (não são alvo; permanecem na imagem como negativos): text, component text, pads, pins, test point,
  button, jumper, switch, emi filter, clock, fuse, potentiometer, display, heatsink, transformer, battery, buzzer.
* **Ignorado** (`unknown`): componente físico de tipo desconhecido. Nos tiles de treino a região é mascarada para
  não ensinar ao modelo que "componente = fundo".
* Nomes no formato `TIPO RÓTULO` são analisados com suporte a tipos entre aspas (`"emi filter" EM5`) e separadores
  TAB malformados (`connector\t"Port 2"`).

### 3.3 Divisão sem vazamento

Uma pasta = uma foto, mas várias fotos são da **mesma placa física** (Top/Bottom, `ML450_Top1/Top2`,
`XLVDSproSupply_*`). As fotos são agrupadas por placa (e, por prudência, a revisão `Spartan6Redux` fica no grupo
`Spartan6`); cada grupo vai inteiro para treino, validação ou teste. A atribuição é feita por busca aleatória
(seed 42) que aproxima 70/15/15 por classe e exige exemplos de todas as classes em validação e teste.
O script verifica explicitamente que nenhum grupo aparece em dois conjuntos.

### 3.4 Alta resolução → tiles multiescala

As fotos vão de 560 px a 5 985 px de largura, e o tamanho relativo dos componentes varia ~12× entre placas.
Cada imagem é varrida em pirâmide (escala 1, ½, ¼… + visão global com lado = 1024) com janelas de 1024 px e
25 % de sobreposição. Um objeto é rotulado no tile se ≥ 50 % dele estiver visível; objetos cortados abaixo disso
são mascarados. **A inferência usa exatamente a mesma pirâmide**, descarta caixas que tocam bordas internas
da janela (objeto cortado — ele aparece inteiro em outra janela ou escala) e funde tudo no módulo de contagem.

---

## 4. Arquitetura

```
imagem ─► Detector (backend) ─► detecções brutas (todas as janelas/escalas)
                                        │
                                        ▼
                         pcbvision/counting.py  (módulo independente)
                 limiar τ_det → duplicatas da mesma classe (IoU, fragmento contido)
                 → conflitos entre classes (mesmo objeto, rótulos diferentes)
                 → status: classificado | incerto
                                        │
             ┌──────────────────────────┼──────────────────────────┐
             ▼                          ▼                          ▼
   visualize.py (PNG)        report.py (CSV / JSON)        app.py (Streamlit)
```

Backends (`pcbvision/detectors/`), escolhidos pela extensão do arquivo do modelo:

| Arquivo | Backend | Requisitos |
|---|---|---|
| `.pt` | YOLO26/YOLO11 via Ultralytics + inferência fatiada | `ultralytics`, PyTorch |
| `.onnx` | YOLO exportado, via onnxruntime (saídas end-to-end `(1,N,6)` e `(1,4+nc,N)`) | só `onnxruntime` |
| `.joblib` | Baseline clássico (RF por pixel + propostas + HGB por região) | scikit-learn 1.9.1, OpenCV contrib |

### Módulo de contagem — definições

* **Detectado**: detecção final após o limiar de confiança (τ_det) e a remoção de duplicatas; um por componente.
* **Classificado**: detectado com confiança ≥ τ_cls, sem conflito com outra classe na mesma região e, quando o
  backend fornece distribuição por classe, com margem top-1 − top-2 ≥ 0,15.
* **Classificação incerta**: detectado que falha em algum critério acima. Continua contado na classe mais
  provável, com o motivo registrado (`motivo_incerteza`) e a classe alternativa.

Invariantes verificados a cada execução: `detectados = classificados + incertos` e
`Σ_classes total[c] = detectados`, com `total[c] = classificados[c] + incertos[c]`.

---

## 5. Treino do YOLO (pendente — instruções)

Recomendado: GPU (Colab T4 serve). Notebook pronto: `notebooks/train_yolo_colab.ipynb`.

```bash
pip install -r requirements-train.txt
pip uninstall -y opencv-python opencv-python-headless && pip install --force-reinstall opencv-contrib-python-headless
python scripts/prepare_dataset.py --src /caminho/pcb_wacv_2019 --out data
python scripts/train_yolo.py --data data/yolo_tiles/data.yaml --model yolo26s.pt --imgsz 1024 --epochs 100 --batch 8 --device 0
```

`train_yolo.py` treina com flips horizontal/vertical (PCB não tem orientação canônica), valida nos tiles do
teste, roda a avaliação ponta a ponta na **validação** para escolher o limiar e aplica esse limiar, sem ajuste,
no **teste**; copia os pesos para `models/pcb_yolo26s.pt` e gera `models/pcb_yolo26s.json` (cartão do modelo
lido pelo app, com as métricas medidas). Exportação para ONNX: `scripts/export_onnx.py`.

### Datasets externos (somente treino)

```bash
python -c "from huggingface_hub import snapshot_download as s; s('ParsaVictor/pcb-component-detection', repo_type='dataset', local_dir='ext/hf_pcb')"
# Roboflow pcbjana/pcb-component-3: exporte em formato YOLO e extraia em ext/rf_pcb3
python scripts/merge_external.py --base data/yolo_tiles --ext ext/hf_pcb ext/rf_pcb3 --out data/yolo_merged --leak-check
python scripts/train_yolo.py --data data/yolo_merged/data.yaml
```

As classes externas são mapeadas por nome (`external_mapping` em `configs/classes.yaml`): *Electrolytic Capacitor*
→ capacitor; *Oscillator, Switch/Button, Other, Marker, potentiometer* são descartadas. Os dados externos entram
**apenas no treino**; validação e teste continuam sendo placas do PCB-WACV-2019 nunca vistas. `--leak-check`
compara cada imagem externa (ORB + homografia) com as placas de validação/teste e descarta coincidências —
importante porque o dataset do Hugging Face declara ter sido montado a partir de conjuntos públicos.
Verifique as licenças: o dataset do HF pede contato antes de redistribuição comercial; o Roboflow indicado é CC BY 4.0.

---

## 6. Resultados medidos

### 6.1 YOLO
**Não treinado neste ambiente** (sem GPU, sem PyTorch e sem rede para instalar o `ultralytics`). Não há métricas
de YOLO aqui. Ao rodar `train_yolo.py` (ou o notebook), as métricas reais são gravadas em `reports/eval_<nome>_test/`
e no cartão `models/pcb_<nome>.json`, que o app exibe.

### 6.2 Baseline clássico (CPU) — medido no conjunto de teste

Protocolo: treino nas 33 fotos de treino; limiar de operação e parâmetros de pós-processamento escolhidos **somente
na validação** (busca em grade, critério F1 micro: limiar 0,65, IoU duplicatas 0,30, IoS 0,60, IoU entre classes
0,30); aplicados sem ajuste às 8 fotos de teste (5 placas nunca vistas). Métricas na imagem inteira, sobre as
detecções finais após a deduplicação (o que o usuário vê).

| Classe | Instâncias (teste) | AP50 | AP50:95 | Precisão | Recall | Contagem real | Contagem prevista |
|---|---:|---:|---:|---:|---:|---:|---:|
| Resistor | 204 | 0,548 | 0,205 | 0,440 | 0,701 | 204 | 325 |
| Capacitor | 363 | 0,689 | 0,261 | 0,545 | 0,818 | 363 | 545 |
| Diodo | 11 | 0,000 | 0,000 | 0,000 | 0,000 | 11 | 4 |
| Transistor | 11 | 0,000 | 0,000 | 0,000 | 0,000 | 11 | 6 |
| Circuito integrado | 88 | 0,347 | 0,152 | 0,421 | 0,455 | 88 | 95 |
| LED | 37 | 0,188 | 0,112 | 0,146 | 0,189 | 37 | 48 |
| Indutor | 18 | 0,000 | 0,000 | — | 0,000 | 18 | 2 |
| Conector | 77 | 0,122 | 0,052 | 0,137 | 0,247 | 77 | 139 |
| **Geral** | **809** | **mAP50 0,237** | **mAP50:95 0,098** | **0,435** (micro) | **0,625** (micro) | **809** | **1 164** |

* Erro absoluto médio da contagem total por foto: **44,6 componentes** (contagem superestimada em 44 % no agregado).
* Tempo médio de detecção: **36 s por foto no teste e 52 s na validação** (2 núcleos de CPU); a maior parte é Selective Search e o RF por pixel.
* Validação (mesmo modelo): mAP50 0,296 · mAP50:95 0,126.
* Transparência: o teste foi avaliado duas vezes — com o pós-processamento padrão (mAP50 0,240; erro de contagem
  83,9 por foto) e, depois, com os parâmetros escolhidos na validação (valores acima). Nenhum parâmetro foi
  escolhido olhando o teste.
* Uma primeira versão só com segmentação por pixel obteve mAP50 ≈ 0,05 na validação e foi descartada.

Arquivos: `reports/eval_baseline_test/` (métricas por classe, contagem por classe/foto, varredura de limiar,
gráficos `ap_por_classe.png` e `contagem_real_vs_prevista.png`, exemplos anotados) e `reports/eval_baseline_val/`.

**Leitura:** o baseline serve para o sistema funcionar ponta a ponta sem GPU e como piso de comparação. Ele não é
adequado para contagem confiável: superconta resistores, capacitores e conectores e não detecta diodos,
transistores nem indutores (apenas 54–71 exemplos de treino de cada).

---

## 7. Estrutura

```
app.py                        aplicação Streamlit
configs/classes.yaml          classes canônicas, cores, mapeamentos (PCB-WACV e externos)
pcbvision/
  voc.py  classes.py  geometry.py  tiling.py  detections.py
  counting.py                 módulo independente de contagem
  visualize.py  report.py  evaluation.py  pipeline.py
  detectors/  base.py (inferência fatiada)  yolo_ultralytics.py  yolo_onnx.py  classical.py
scripts/
  prepare_dataset.py          auditoria + VOC→YOLO + split por placa + tiles + data.yaml + relatório
  train_yolo.py  export_onnx.py  merge_external.py
  train_classical.py          baseline CPU
  evaluate.py                 avaliação ponta a ponta (qualquer backend)
  make_model_card.py  predict.py
notebooks/train_yolo_colab.ipynb
models/                       baseline_classico.joblib + cartão .json
reports/                      dataset/, baseline/, eval_baseline_test/, eval_baseline_val/
assets/examples/              3 fotos do conjunto de TESTE (reduzidas) para demonstração
tests/                        pytest (geometria, VOC, contagem, fatiamento, ONNX, relatórios, preparação, app)
```

---

## 8. Limitações conhecidas

* **YOLO não treinado aqui** — é a peça que falta para resultados úteis. O repositório de referência relata, com
  outro dataset e outro protocolo, mAP50 de 0,43 (13 classes, teste); não é comparável diretamente com estes números.
* **Classes raras**: diodos (77), transistores (84) e indutores (99) têm poucos exemplos; validação e teste têm
  10–18 instâncias de cada, então as métricas dessas classes têm alta variância. Os datasets externos são a forma
  mais direta de melhorar isso.
* **Conjunto de teste pequeno**: 8 fotos / 5 placas físicas. Diferenças de poucos pontos de mAP não são significativas.
* **Escala**: o tamanho aparente dos componentes varia ~12× entre fotos; a pirâmide de tiles reduz o problema,
  mas fotos muito diferentes das do dataset (ângulo oblíquo, desfoque, iluminação dura) devem perder desempenho.
* **Mapeamentos discutíveis**: `resistor network` → resistor e `ferrite bead` → indutor são escolhas; altere em
  `configs/classes.yaml` e rode `prepare_dataset.py` de novo, se preferir outra convenção.
* **Interface**: o Streamlit não estava instalado no ambiente de desenvolvimento. O app foi executado do início
  ao fim com um simulador da API do Streamlit (upload → detectar → recarregar → resultados → 4 downloads), e
  `tests/test_app.py` (harness oficial `AppTest`) roda automaticamente quando o Streamlit estiver instalado.
  A aparência visual não foi conferida em navegador.
* O baseline `.joblib` exige `scikit-learn==1.9.1` (formato do pickle) e OpenCV contrib; se não puder usar essa
  versão, retreine com `python scripts/train_classical.py` (~40 min em 2 núcleos).

---

## 9. Créditos e licenças

* Dataset: Kuo, C.-W., Ashmore, J., Huggins, D., Kira, Z. *Data-Efficient Graph Embedding Learning for PCB
  Component Detection*. WACV 2019. arXiv:1811.06994. As imagens de exemplo em `assets/examples/` vêm desse dataset.
* Inspiração: [ParsaVictor/pcb-component-detection-yolo26](https://github.com/ParsaVictor/pcb-component-detection-yolo26)
  (tiles 1024 px com 25 % de sobreposição, split por placa, passagem global para componentes grandes).
* Ultralytics YOLO é distribuído sob AGPL-3.0; uso comercial fechado exige licença da Ultralytics.
# PCB_Vision
# PCB_Vision
# PCB_Vision
# PCB_Vision
# PCB_Vision
