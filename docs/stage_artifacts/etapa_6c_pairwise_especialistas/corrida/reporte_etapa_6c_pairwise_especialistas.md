# Etapa 6C - PINN inversa pareada con especialistas por mecanismo

## Objetivo

Reducir la confusion fina por parametro usando pares baseline-dano, normalizacion contra D0 y cabezas especialistas para area de cable, pretensado, tablero, pilono y apoyos.

## Cambios frente a 6B

- Cada registro contiene respuesta danada y respuesta D0 comparable bajo el mismo trafico, temperatura, carril y fidelidad.
- La entrada principal es el delta de sensores normalizado por la escala del baseline D0.
- La red tiene especialistas por mecanismo, no una sola cabeza plana para todos los parametros.
- Se usa una penalizacion explicita de confusion area/pretensado en el mismo cable.
- La calibracion usa score `probabilidad x severidad normalizada`, no solo probabilidad.
- Los umbrales se calibran con restriccion de falso positivo parametrico y compuerta global de escenario.

## Configuracion

- Layout sensores: `stay_dense`
- Positivos por parametro: `8`
- Parametros de dano: `26`
- D0: `72`
- Combinaciones: `56`
- Anclas HF: `24`
- Registros pareados: `360`
- Posiciones por escenario: `9`
- Epocas: `260`
- GPU: `NVIDIA GeForce RTX 4090`
- Compuerta global score: `0.031`

## Metricas principales

| Split | Fid | N | F1 param | Recall param | FPR param | F1 esc | FPR esc | Top1 | Top3 | Area F1 | Pret F1 | Swap A/P | Campo MAE mm |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| train | ALL | 223 | 0.998 | 1.000 | 0.000 | 1.000 | 0.000 | 1.000 | 1.000 | 1.000 | 0.992 | 0.000 | 0.042 |
| validation | ALL | 50 | 0.776 | 0.660 | 0.002 | 0.889 | 0.091 | 0.872 | 0.897 | 0.769 | 0.889 | 0.000 | 0.172 |
| test | ALL | 48 | 0.756 | 0.667 | 0.004 | 0.914 | 0.000 | 0.816 | 0.921 | 0.800 | 0.815 | 0.000 | 0.165 |
| blind | ALL | 39 | 0.716 | 0.649 | 0.006 | 0.881 | 0.000 | 0.818 | 0.939 | 0.800 | 0.778 | 0.000 | 0.151 |

## Lectura tecnica

`F1 param` sigue siendo la metrica dura: exige detectar el parametro exacto. `Top3` mide si el parametro correcto aparece entre las tres sospechas principales.
`Swap A/P` mide la confusion directa entre perdida de area y perdida de pretensado en el mismo cable; debe bajar si el pareo D0 esta ayudando.
La etapa queda preparada para comparar `stay_dense` contra `hybrid` sin cambiar codigo, usando `--layout-name hybrid`.

## Archivos

- `dataset/manifest.csv`
- `model/pairwise_specialist_pinn.pt`
- `metrics/stage6c_metrics.csv`
- `metrics/stage6c_predictions.csv`
- `metrics/calibrated_score_thresholds.csv`
- `metrics/global_gate.json`
- `stage6c_summary.json`
