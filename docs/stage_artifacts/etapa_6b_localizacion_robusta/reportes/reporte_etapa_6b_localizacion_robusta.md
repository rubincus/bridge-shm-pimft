# Etapa 6B - PINN inversa robusta para localizacion fina

## Objetivo

Mejorar la localizacion fina por parametro respecto de Etapa 6 mediante datos balanceados por parametro, clasificacion focal, severidad condicionada y umbrales calibrados.

## Cambios frente a Etapa 6

- Dataset focalizado: positivos por cada parametro fisico de dano.
- Casos D0 con variabilidad de carga/temperatura para controlar falsos positivos.
- Casos multi-parametro para evitar que la red aprenda solo dano aislado.
- Cabeza explicita de clasificacion/localizacion por parametro.
- Cabeza de severidad fisica acotada por parametro.
- Umbrales calibrados por parametro en validacion.
- Incertidumbre por MC-dropout en probabilidades y severidad.

## Configuracion

- Positivos por parametro: `8`
- Parametros de dano: `26`
- D0: `56`
- Combinaciones: `48`
- Anclas HF: `32`
- Registros totales: `344`
- Epocas: `220`
- GPU: `NVIDIA GeForce RTX 4090`

## Metricas principales

| Split | Fid | N | F1 param | Recall param | FPR param | F1 esc | Top1 | Top3 | Campo MAE mm | Area MAE+ % | Pret MAE+ % |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| train | ALL | 213 | 0.652 | 0.995 | 0.044 | 0.942 | 1.000 | 1.000 | 0.284 | 2.85 | 7.79 |
| validation | ALL | 47 | 0.333 | 0.489 | 0.058 | 0.875 | 0.184 | 0.447 | 1.269 | 11.36 | 14.79 |
| test | ALL | 46 | 0.090 | 0.128 | 0.070 | 0.864 | 0.158 | 0.316 | 1.543 | 13.54 | 17.67 |
| blind | ALL | 38 | 0.085 | 0.122 | 0.075 | 0.899 | 0.118 | 0.206 | 1.476 | 16.21 | 16.41 |

## Lectura tecnica

`F1 param` mide si el parametro exacto fue detectado. `Top1` y `Top3` miden localizacion por ranking cuando existe dano.
Esta etapa debe compararse con Etapa 6: si sube F1 param y Top-k sin destruir la respuesta de campo, el dataset balanceado y la perdida focal estan funcionando.

## Archivos

- `dataset/manifest.csv`
- `model/robust_localization_pinn.pt`
- `metrics/stage6b_metrics.csv`
- `metrics/stage6b_predictions.csv`
- `metrics/calibrated_thresholds.csv`
- `stage6b_summary.json`
