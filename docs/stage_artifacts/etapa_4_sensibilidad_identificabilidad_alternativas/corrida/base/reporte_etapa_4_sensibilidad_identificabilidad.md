# Reporte Etapa 4: Sensibilidad e Identificabilidad

Fecha tecnica: 2026-06-25

## Configuracion

- GPU/PyTorch: `cuda`
- CUDA disponible: `True`
- GPU: `NVIDIA GeForce RTX 4090`
- Layout sensores: `base`
- Numero de sensores: `12`
- Tirantes evaluados: `8`
- Posiciones de vehiculo: `21`
- Carriles: `left, center, right`
- Severidades: `0.05, 0.1, 0.2`
- SNR de referencia: `40.0 dB`
- Umbral de deteccion normalizado: `3.0`

## Sensores mas informativos

| Rank | Sensor | Tipo | Fisher normalizado | Separacion area/prestres |
|---:|---|---|---:|---:|
| 1 | stay_P2_240_L | cable_force | 1.000 | 85.857 |
| 2 | stay_P1_160_R | cable_force | 0.983 | 81.910 |
| 3 | stay_P1_020_L | cable_force | 0.618 | 343.506 |
| 4 | stay_P2_380_R | cable_force | 0.602 | 345.008 |
| 5 | drift_P1 | disp | 0.579 | 61.050 |
| 6 | drift_P2 | disp | 0.513 | 59.030 |
| 7 | uz_D20 | disp | 0.020 | 17.080 |
| 8 | uz_D30 | disp | 0.014 | 11.888 |

## Area vs pretensado

| Tirante | cos(area,pretensado) | Separacion z | Flag indistinguible |
|---|---:|---:|---:|
| C_P1_L_020 | 0.305 | 699.205 | 0 |
| C_P1_R_080 | 1.000 | 1.389 | 1 |
| C_P1_L_160 | 1.000 | 69.802 | 1 |
| C_P1_R_200 | 1.000 | 113.257 | 1 |
| C_P2_L_200 | 1.000 | 119.954 | 1 |
| C_P2_R_240 | 1.000 | 69.216 | 1 |
| C_P2_L_320 | 1.000 | 1.587 | 1 |
| C_P2_R_380 | 0.259 | 702.265 | 0 |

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
