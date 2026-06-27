# Reporte Etapa 4: Sensibilidad e Identificabilidad

Fecha tecnica: 2026-06-25

## Configuracion

- GPU/PyTorch: `cuda`
- CUDA disponible: `True`
- GPU: `NVIDIA GeForce RTX 4090`
- Layout sensores: `stay_dense`
- Numero de sensores: `24`
- Tirantes evaluados: `8`
- Posiciones de vehiculo: `21`
- Carriles: `left, center, right`
- Severidades: `0.05, 0.1, 0.2`
- SNR de referencia: `40.0 dB`
- Umbral de deteccion normalizado: `3.0`

## Sensores mas informativos

| Rank | Sensor | Tipo | Fisher normalizado | Separacion area/prestres |
|---:|---|---|---:|---:|
| 1 | stay_P2_200_L | cable_force | 1.000 | 509.953 |
| 2 | stay_P1_200_R | cable_force | 0.895 | 468.341 |
| 3 | stay_P2_320_R | cable_force | 0.448 | 130.785 |
| 4 | stay_P1_080_L | cable_force | 0.431 | 124.885 |
| 5 | stay_P2_200_R | cable_force | 0.426 | 145.469 |
| 6 | stay_P1_200_L | cable_force | 0.399 | 136.940 |
| 7 | stay_P2_240_R | cable_force | 0.398 | 344.113 |
| 8 | stay_P1_160_L | cable_force | 0.384 | 333.777 |

## Area vs pretensado

| Tirante | cos(area,pretensado) | Separacion z | Flag indistinguible |
|---|---:|---:|---:|
| C_P1_L_020 | 0.891 | 515.577 | 0 |
| C_P1_R_080 | 0.701 | 301.369 | 0 |
| C_P1_L_160 | 0.895 | 467.021 | 0 |
| C_P1_R_200 | 0.911 | 691.321 | 0 |
| C_P2_L_200 | 0.905 | 755.119 | 0 |
| C_P2_R_240 | 0.893 | 480.325 | 0 |
| C_P2_L_320 | 0.815 | 261.120 | 0 |
| C_P2_R_380 | 0.894 | 519.903 | 0 |

## Umbral minimo detectable

| Mecanismo | Tirante | Min detectable | 5% | 10% | 20% |
|---|---|---:|---:|---:|---:|
| area_loss | C_P1_L_020 | 0.05 | 1 | 1 | 1 |
| prestress_loss | C_P1_L_020 | 0.05 | 1 | 1 | 1 |
| area_loss | C_P1_R_080 | 0.05 | 1 | 1 | 1 |
| prestress_loss | C_P1_R_080 | 0.05 | 1 | 1 | 1 |
| area_loss | C_P1_L_160 | 0.05 | 1 | 1 | 1 |
| prestress_loss | C_P1_L_160 | 0.05 | 1 | 1 | 1 |
| area_loss | C_P1_R_200 | 0.05 | 1 | 1 | 1 |
| prestress_loss | C_P1_R_200 | 0.05 | 1 | 1 | 1 |
| area_loss | C_P2_L_200 | 0.05 | 1 | 1 | 1 |
| prestress_loss | C_P2_L_200 | 0.05 | 1 | 1 | 1 |
| area_loss | C_P2_R_240 | 0.05 | 1 | 1 | 1 |
| prestress_loss | C_P2_R_240 | 0.05 | 1 | 1 | 1 |
| area_loss | C_P2_L_320 | 0.05 | 1 | 1 | 1 |
| prestress_loss | C_P2_L_320 | 0.05 | 1 | 1 | 1 |
| area_loss | C_P2_R_380 | 0.05 | 1 | 1 | 1 |
| prestress_loss | C_P2_R_380 | 0.05 | 1 | 1 | 1 |

## Lectura tecnica

La matriz de sensibilidad compara respuestas normalizadas por ruido de referencia.
Correlaciones altas entre columnas indican mecanismos potencialmente indistinguibles.
El ranking de sensores debe interpretarse como configuracion inicial defendible, no como diseno optimo final.

## Archivos

- `sensitivity_signatures.csv`
- `sensor_ranking.csv`
- `parameter_correlation.csv`
- `area_vs_prestress_identifiability.csv`
- `detectability_thresholds.csv`
- `recommended_sensors.csv`
- `sensitivity_matrix.npz`
- `identifiability_summary.json`
