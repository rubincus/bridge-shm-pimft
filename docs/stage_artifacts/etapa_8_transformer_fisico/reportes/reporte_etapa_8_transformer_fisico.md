# Etapa 8 - Transformer fisicamente informado

## Objetivo

Combinar el encoder temporal Transformer de mejor desempeno en Etapa 7 con restricciones fisicas de la PINN: cabezales especialistas por mecanismo, regularizacion de dano nulo, exclusion area/pretensado en el mismo cable, ponderacion HF y reconstruccion POD del campo.

## Configuracion

- Dataset benchmark: `C:\Investigación\Puente\etapa_6d_bearing_ablation\corrida\layouts\bearing_support_seed_20260624\dataset`
- Corridas pareadas: `30`
- Metodos: `pit_late_fusion, pit_full, transformer, pinn_full, pit_no_physics, pit_no_multifidelity`
- Epocas redes: `80`
- Rank POD: `10`
- GPU: `NVIDIA GeForce RTX 4090`
- Runtime total s: `501.0`
- Metodo propuesto/reference: `pit_late_fusion`
- Delta blind F1 param propuesto - transformer: `+0.000`
- Delta blind campo MAE mm propuesto - transformer: `-0.017`

## Ranking blind

| Metodo | F1 param | IC95 | F1 bearing | Top3 | FPR param | Campo MAE mm | Runtime s |
|---|---:|---:|---:|---:|---:|---:|---:|
| Fusion Transformer + rama fisica | 0.879 | [0.862, 0.896] | 0.970 | 1.000 | 0.004 | 0.038 | 4.48 |
| Transformer supervisado Etapa 7 | 0.879 | [0.862, 0.896] | 0.970 | 1.000 | 0.004 | 0.055 | 1.52 |
| Transformer hibrido sin regularizacion fisica | 0.824 | [0.802, 0.847] | 0.942 | 1.000 | 0.006 | 0.039 | 2.66 |
| Transformer fisicamente informado | 0.764 | [0.738, 0.790] | 0.894 | 1.000 | 0.010 | 0.038 | 2.97 |
| PINN 6D completa | 0.718 | [0.693, 0.743] | 0.864 | 1.000 | 0.007 | 0.045 | 1.82 |
| Transformer fisico sin anclas HF | 0.286 | [0.239, 0.332] | 0.740 | 1.000 | 0.118 | 0.117 | 2.96 |

## Pruebas pareadas contra pit_late_fusion

Para F1/Top3, delta positivo favorece a `pit_late_fusion`. Para `field_mae_mm`, delta positivo significa que `pit_late_fusion` tuvo mayor error.

| Split | Metodo | Metrica | Delta | p t-pareada | p Wilcoxon | dz |
|---|---|---|---:|---:|---:|---:|
| blind | PINN 6D completa | param_f1 | 0.161 | 6.61e-11 | 2.54e-06 | 1.826 |
| blind | PINN 6D completa | bearing_f1 | 0.106 | 2.04e-07 | 2.81e-05 | 1.234 |
| blind | PINN 6D completa | field_mae_mm | -0.007 | 8.8e-06 | 2.37e-05 | -0.982 |
| blind | Transformer fisicamente informado | param_f1 | 0.115 | 3.63e-08 | 4.78e-06 | 1.353 |
| blind | Transformer fisicamente informado | bearing_f1 | 0.077 | 8.11e-05 | 0.000664 | 0.836 |
| blind | Transformer fisicamente informado | field_mae_mm | 0.000 | nan | 1 | nan |
| blind | Transformer fisico sin anclas HF | param_f1 | 0.594 | 1.94e-22 | 1.73e-06 | 5.069 |
| blind | Transformer fisico sin anclas HF | bearing_f1 | 0.230 | 4.87e-16 | 1.67e-06 | 2.950 |
| blind | Transformer fisico sin anclas HF | field_mae_mm | -0.079 | 4.57e-12 | 1.86e-09 | -2.048 |
| blind | Transformer hibrido sin regularizacion fisica | param_f1 | 0.055 | 0.000323 | 0.000514 | 0.745 |
| blind | Transformer hibrido sin regularizacion fisica | bearing_f1 | 0.028 | 0.0566 | 0.0802 | 0.362 |
| blind | Transformer hibrido sin regularizacion fisica | field_mae_mm | -0.001 | 0.364 | 0.382 | -0.169 |
| blind | Transformer supervisado Etapa 7 | param_f1 | 0.000 | nan | 1 | nan |
| blind | Transformer supervisado Etapa 7 | bearing_f1 | 0.000 | nan | 1 | nan |
| blind | Transformer supervisado Etapa 7 | field_mae_mm | -0.017 | 3.75e-09 | 9.31e-09 | -1.516 |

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
