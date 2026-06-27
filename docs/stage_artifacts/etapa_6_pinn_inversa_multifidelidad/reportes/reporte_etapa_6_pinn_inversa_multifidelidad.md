# Etapa 6 - PINN inversa y multi-fidelidad

## Objetivo

Evolucionar el ROM/PINN hacia inferencia inversa: reconstruccion del campo de desplazamientos no medido y estimacion de parametros fisicos de dano, apoyos y variables nuisance.

## Modelo implementado

- Entrada: historias de sensores escasos/densos de tirantes, desplazamientos y aceleraciones virtuales.
- Salida 1: coeficientes POD del campo completo de desplazamientos verticales del tablero.
- Salida 2: vector fisico inverso con perdidas de area, perdidas de pretensado, dano tablero/pilono, perdida de rigidez de apoyos, carga y temperatura.
- Incertidumbre: varianza heteroscedastica por salida mas MC-dropout en evaluacion.
- Multi-fidelidad: entrenamiento con volumen MF y anclas HF ponderadas.
- Priors fisicos: cotas de parametros y regularizacion de esparsidad de dano.

## Configuracion de corrida

- Registros MF: `96`
- Anclas HF: `16`
- Posiciones por escenario: `9`
- Epocas: `140`
- Rank POD: `8`
- Dispositivo PyTorch: `cuda`
- GPU: `NVIDIA GeForce RTX 4090`

## Metricas principales

| Split | Fid | N | Campo MAE mm | Area MAE % | Pretensado MAE % | Deck MAE % | Pylon MAE % | Apoyo MAE % | F1 param | F1 esc | FPR D0 | Cov theta 90 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| train | ALL | 66 | 0.408 | 1.20 | 0.52 | 0.69 | 0.81 | 5.32 | 0.614 | 0.830 | 0.556 | 0.995 |
| validation | ALL | 18 | 1.323 | 1.89 | 1.21 | 0.62 | 1.00 | 20.23 | 0.128 | 0.839 | 1.000 | 0.860 |
| test | ALL | 18 | 0.862 | 2.18 | 0.90 | 0.84 | 1.17 | 12.27 | 0.049 | 0.857 | 0.333 | 0.881 |
| blind | ALL | 10 | 1.526 | 2.25 | 0.94 | 0.93 | 1.04 | 21.02 | 0.154 | 0.889 | 1.000 | 0.848 |

## Lectura tecnica

Esta etapa ya no evalua solo reconstruccion: la red estima parametros fisicos inversos y cuantifica incertidumbre.
Las metricas de dano deben leerse por grupo: area y pretensado de cables son los objetivos mas directamente observables con sensores de fuerza; tablero, pilono y apoyos son mas globales y requieren mas escenarios para bajar incertidumbre.
`F1 param` mide localizacion fina por parametro; `F1 esc` mide deteccion de presencia de dano a nivel escenario.
Las variables de carga y temperatura se tratan como nuisance: se predicen para evitar que la red confunda variabilidad ambiental con dano.

## Archivos

- `dataset/manifest.csv`
- `model/inverse_multifidelity_pinn.pt`
- `metrics/inverse_metrics.csv`
- `metrics/inverse_predictions.csv`
- `stage6_summary.json`
