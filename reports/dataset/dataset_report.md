# Relatório do dataset — PCB-WACV-2019

Gerado por `scripts/prepare_dataset.py` (seed=42).

## Visão geral
- Placas (fotos): **47** · placas físicas (grupos): **28**
- Objetos no XML: **18201** · componentes-alvo após limpeza: **6452**
- Papéis dos rótulos: {'background': 11468, 'target': 6452, 'ignore': 281}

## Tipos brutos encontrados e mapeamento
| norm_type              |   instances |   images | role       | mapped_to   |
|:-----------------------|------------:|---------:|:-----------|:------------|
| text                   |        9190 |       47 | background | nan         |
| capacitor              |        2532 |       43 | target     | capacitor   |
| resistor               |        2111 |       44 | target     | resistor    |
| component text         |         995 |       43 | background | nan         |
| connector              |         621 |       47 | target     | connector   |
| ic                     |         386 |       39 | target     | ic          |
| pads                   |         332 |       38 | background | nan         |
| pins                   |         317 |       19 | background | nan         |
| test point             |         292 |       23 | background | nan         |
| unknown                |         281 |       16 | ignore     | nan         |
| electrolytic capacitor |         246 |       19 | target     | capacitor   |
| led                    |         214 |       30 | target     | led         |
| jumper                 |          85 |       21 | background | nan         |
| button                 |          85 |       22 | background | nan         |
| transistor             |          84 |       20 | target     | transistor  |
| resistor network       |          74 |       20 | target     | resistor    |
| inductor               |          69 |       19 | target     | inductor    |
| diode                  |          69 |       20 | target     | diode       |
| switch                 |          58 |       19 | background | nan         |
| emi filter             |          51 |       10 | background | nan         |
| clock                  |          37 |       19 | background | nan         |
| ferrite bead           |          30 |        8 | target     | inductor    |
| potentiometer          |           7 |        5 | background | nan         |
| fuse                   |           7 |        4 | background | nan         |
| resistor jumper        |           6 |        4 | target     | resistor    |
| zener diode            |           5 |        3 | target     | diode       |
| display                |           5 |        5 | background | nan         |
| heatsink               |           4 |        2 | background | nan         |
| diode zener array      |           3 |        2 | target     | diode       |
| capacitor jumper       |           2 |        1 | target     | capacitor   |
| battery                |           1 |        1 | background | nan         |
| buzzer                 |           1 |        1 | background | nan         |
| transformer            |           1 |        1 | background | nan         |

## Classes canônicas (após limpeza)
| cls        |   instances |   images |   median_w_px |   median_h_px |
|:-----------|------------:|---------:|--------------:|--------------:|
| resistor   |        2191 |       44 |          32   |          33   |
| capacitor  |        2780 |       43 |          36   |          35   |
| diode      |          77 |       23 |          77   |          80   |
| transistor |          84 |       20 |          64.5 |          61   |
| ic         |         386 |       39 |         105   |         110.5 |
| led        |         214 |       30 |          57   |          65   |
| inductor   |          99 |       22 |          58   |          81   |
| connector  |         621 |       47 |         148   |         148   |

![distribuição](class_distribution.png)

## Problemas encontrados na auditoria
| verificacao       |   ocorrências |
|:------------------|--------------:|
| xml_count         |             0 |
| missing_image     |             0 |
| unreadable_image  |             0 |
| duplicate_image   |             6 |
| filename_mismatch |             0 |
| size_mismatch     |             0 |
| malformed_name    |             4 |
| unmapped_type     |             0 |
| nan_coord         |             0 |
| swapped_corners   |             0 |
| out_of_bounds     |             0 |
| degenerate        |             0 |
| exact_duplicate   |             0 |
| near_duplicate    |             0 |
| class_conflict    |             0 |

Detalhes linha a linha em `data/processed/qa_issues.csv` (cópia em `reports/dataset/tabelas/`).

## Divisão por placa física (sem vazamento)
Fotos da mesma placa (Top/Bottom, repetições, revisão Spartan6/Spartan6Redux) ficam no mesmo conjunto.

| split   |   placas |   grupos |
|:--------|---------:|---------:|
| train   |       33 |       19 |
| val     |        6 |        4 |
| test    |        8 |        5 |

| cls        |   train |   val |   test |
|:-----------|--------:|------:|-------:|
| resistor   |    1726 |   261 |    204 |
| capacitor  |    2162 |   255 |    363 |
| diode      |      54 |    12 |     11 |
| transistor |      59 |    14 |     11 |
| ic         |     258 |    40 |     88 |
| led        |     150 |    27 |     37 |
| inductor   |      71 |    10 |     18 |
| connector  |     420 |   124 |     77 |
| TOTAL      |    4900 |   743 |    809 |

![split](split_distribution.png)

### Placas por conjunto
|                             | board                                                                  |
|:----------------------------|:-----------------------------------------------------------------------|
| ('test', 'EDA-008')         | EDA-008_Bottom, EDA-008_Top                                            |
| ('test', 'RPI3B')           | RPI3B_Bottom, RPI3B_Top                                                |
| ('test', 'SystemAce')       | SystemAce_Bottom, SystemAce_Top                                        |
| ('test', 'ThingMagicM6e')   | ThingMagicM6e                                                          |
| ('test', 'UTL-103')         | UTL-103                                                                |
| ('train', 'ACM-109')        | ACM-109_Bottom, ACM-109_Top                                            |
| ('train', 'ATTIOT')         | ATTIOT_Bottom, ATTIOT_Top                                              |
| ('train', 'ArduinoMega')    | ArduinoMega_Bottom, ArduinoMega_Top                                    |
| ('train', 'Arty')           | Arty_Bottom, Arty_Top                                                  |
| ('train', 'HackRF')         | HackRF                                                                 |
| ('train', 'ML365')          | ML365_Bottom, ML365_Top                                                |
| ('train', 'ML450')          | ML450_Bottom1, ML450_Bottom2, ML450_Top1, ML450_Top2                   |
| ('train', 'MicroZed')       | MicroZed_Bottom, MicroZed_Top                                          |
| ('train', 'OlimexRed')      | OlimexRed                                                              |
| ('train', 'STK644')         | STK644                                                                 |
| ('train', 'Spartan3')       | Spartan3                                                               |
| ('train', 'Spartan6')       | Spartan6Redux_Bottom, Spartan6Redux_Top, Spartan6_Bottom, Spartan6_Top |
| ('train', 'UTL-016')        | UTL-016                                                                |
| ('train', 'Virtex5')        | Virtex5                                                                |
| ('train', 'Virtex6')        | Virtex6                                                                |
| ('train', 'XLVDSproSupply') | XLVDSproSupply_Bottom1, XLVDSproSupply_Bottom2, XLVDSproSupply_Top1    |
| ('train', 'ZTurn')          | ZTurn                                                                  |
| ('train', 'Zedboard')       | Zedboard                                                               |
| ('train', 'Ztex')           | Ztex                                                                   |
| ('val', 'DigitalDiscovery') | DigitalDiscovery                                                       |
| ('val', 'DuetWIFI')         | DuetWIFI_Bottom, DuetWIFI_Top                                          |
| ('val', 'XCM-307A')         | XCM-307A_Bottom, XCM-307A_Top                                          |
| ('val', 'Zybo')             | Zybo                                                                   |

## Tiles para treino YOLO
- Tile 1024px, sobreposição 25%, pirâmide de escalas 1, ½, ¼… + visão global.
- Tiles gerados: {'train': 619, 'val': 124, 'test': 82} · rótulos: {'train': 23215, 'val': 3607, 'test': 2581}
- Regiões mascaradas (objetos cortados < 50% visíveis e tipo `unknown`): 2944

![tamanhos](box_size_distribution.png)
