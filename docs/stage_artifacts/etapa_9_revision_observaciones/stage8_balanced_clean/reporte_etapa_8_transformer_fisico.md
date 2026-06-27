# Etapa 8 - Transformer fisicamente informado

## Objetivo

Combinar el encoder temporal Transformer de mejor desempeno en Etapa 7 con restricciones fisicas de la PINN: cabezales especialistas por mecanismo, regularizacion de dano nulo, exclusion area/pretensado en el mismo cable, ponderacion HF y reconstruccion POD del campo.

## Configuracion

- Dataset benchmark: `C:\Investigación\Puente\etapa_9_revision_observaciones\balanced_clean_dataset`
- Corridas pareadas: `30`
- Metodos: `pit_late_fusion, pit_full, transformer, pinn_full, pit_no_physics, pit_no_multifidelity`
- Epocas redes: `80`
- Rank POD: `10`
- GPU: `NVIDIA GeForce RTX 4090`
- Runtime total s: `866.3`
- Metodo propuesto/reference: `pit_late_fusion`
- Delta blind F1 param propuesto - transformer: `+0.000`
- Delta blind campo MAE mm propuesto - transformer: `-0.019`

## Ranking blind

| Metodo | F1 param | IC95 | F1 bearing | Top3 | FPR param | Campo MAE mm | Runtime s |
|---|---:|---:|---:|---:|---:|---:|---:|
| PINN 6D completa | 0.727 | [0.717, 0.737] | 0.968 | 0.974 | 0.012 | 0.117 | 3.18 |
| Transformer hibrido sin regularizacion fisica | 0.727 | [0.719, 0.734] | 0.998 | 0.975 | 0.018 | 0.089 | 4.55 |
| Fusion Transformer + rama fisica | 0.713 | [0.705, 0.721] | 0.990 | 0.946 | 0.015 | 0.092 | 7.81 |
| Transformer supervisado Etapa 7 | 0.713 | [0.705, 0.721] | 0.990 | 0.946 | 0.015 | 0.111 | 2.62 |
| Transformer fisicamente informado | 0.703 | [0.691, 0.715] | 0.982 | 0.973 | 0.019 | 0.092 | 5.15 |
| Transformer fisico sin anclas HF | 0.580 | [0.560, 0.600] | 0.817 | 0.933 | 0.032 | 0.133 | 5.10 |

## Pruebas pareadas contra pit_late_fusion

Para F1/Top3, delta positivo favorece a `pit_late_fusion`. Para `field_mae_mm`, delta positivo significa que `pit_late_fusion` tuvo mayor error.

| Split | Metodo | Metrica | Delta | p t-pareada | p Wilcoxon | dz |
|---|---|---|---:|---:|---:|---:|
| blind | PINN 6D completa | param_f1 | -0.014 | 0.0434 | 0.0427 | -0.386 |
| blind | PINN 6D completa | bearing_f1 | 0.022 | 0.0499 | 0.225 | 0.374 |
| blind | PINN 6D completa | field_mae_mm | -0.025 | 9.91e-15 | 1.86e-09 | -2.626 |
| blind | Transformer fisicamente informado | param_f1 | 0.010 | 0.133 | 0.071 | 0.282 |
| blind | Transformer fisicamente informado | bearing_f1 | 0.008 | 0.379 | 0.51 | 0.163 |
| blind | Transformer fisicamente informado | field_mae_mm | 0.000 | nan | 1 | nan |
| blind | Transformer fisico sin anclas HF | param_f1 | 0.133 | 3.14e-13 | 1.86e-09 | 2.288 |
| blind | Transformer fisico sin anclas HF | bearing_f1 | 0.172 | 1.24e-13 | 3.57e-06 | 2.375 |
| blind | Transformer fisico sin anclas HF | field_mae_mm | -0.041 | 1.15e-15 | 1.86e-09 | -2.854 |
| blind | Transformer hibrido sin regularizacion fisica | param_f1 | -0.014 | 0.0115 | 0.0234 | -0.493 |
| blind | Transformer hibrido sin regularizacion fisica | bearing_f1 | -0.008 | 0.154 | 0.066 | -0.267 |
| blind | Transformer hibrido sin regularizacion fisica | field_mae_mm | 0.003 | 0.0058 | 0.00466 | 0.544 |
| blind | Transformer supervisado Etapa 7 | param_f1 | 0.000 | nan | 1 | nan |
| blind | Transformer supervisado Etapa 7 | bearing_f1 | 0.000 | nan | 1 | nan |
| blind | Transformer supervisado Etapa 7 | field_mae_mm | -0.019 | 4.83e-10 | 5.59e-09 | -1.669 |

## Lectura tecnica

- La penalizacion fisica dura (`pit_full`) es defendible solo si mejora o empata estadisticamente al Transformer puro en blind y mantiene FPR bajo.
- La fusion tardia conserva la localizacion del Transformer y usa la rama fisica para reconstruccion de campo/nuisance.
- `pit_no_physics` mide si la arquitectura por si sola explica la mejora.
- `pit_no_multifidelity` mide cuanto aportan las anclas HF dentro del mismo encoder.

## Archivos

- `stage8_runs.csv`
- `stage8_summary_stats.csv`
- `stage8_paired_tests.csv`
- `stage8_summary.json`
