# Reporte Etapa 3: Piloto Experimental Controlado

Fecha tecnica: 2026-06-25

## Configuracion

- Escenarios: `64`
- Posiciones de vehiculo por escenario: `21`
- Semilla: `20260624`
- Clases: `D0-D7` balanceadas
- Carriles: `left`, `center`, `right`
- Ruido/dropout: activado
- Sensores: layout escaso por defecto
- Energia POD retenida: `0.999696`

## Splits por escenario

| Split | D0 | D1 | D2 | D3 | D4 | D5 | D6 | D7 | Total |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| train | 4 | 4 | 4 | 4 | 4 | 4 | 4 | 4 | 32 |
| validation | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 8 |
| test | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 16 |
| blind | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 8 |

## Primera tabla de metricas

| Split | Recon MAE mm | Recon RMSE mm | Dano MAE % | Dano RMSE % | FPR D0 | TPR danados |
|---|---:|---:|---:|---:|---:|---:|
| train | 1.414 | 2.302 | 6.17 | 7.73 | 0.000 | 1.000 |
| validation | 1.784 | 3.014 | 16.95 | 23.15 | 1.000 | 1.000 |
| test | 1.627 | 2.813 | 13.31 | 18.16 | 1.000 | 1.000 |
| blind | 1.421 | 2.369 | 13.07 | 15.79 | 1.000 | 1.000 |

## Interpretacion inicial

La reconstruccion de desplazamientos del tablero es estable para un piloto MF.
El baseline de dano es deliberadamente simple y muestra una limitacion importante:
la tasa de falsos positivos en D0 fuera de entrenamiento permanece alta.

El umbral de deteccion se calibro solo con D0 de entrenamiento: `0.075810`.
Cuando los D0 de validacion/test/blind quedan por encima de ese umbral,
el resultado indica confusion entre variabilidad ambiental/carga y dano.
Esto no cierra la identificacion inversa; define una linea base que la PINN fisica debe superar.

## Archivos

- `dataset/manifest.csv`
- `splits/scenario_splits.csv`
- `splits/split_summary.csv`
- `metrics/reconstruction_metrics.csv`
- `metrics/reconstruction_by_scenario.csv`
- `metrics/damage_metrics.csv`
- `metrics/damage_predictions.csv`
- `model/reconstruction_rom_pinn.pt`

## Nota tecnica

Este es un piloto MF controlado. Las metricas son una primera linea base; no reemplazan la PINN inversa completa ni la validacion HF/experimental.
