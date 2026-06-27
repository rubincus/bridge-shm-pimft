# Etapa 8 - Transformer fisicamente informado

## Objetivo

Combinar el encoder temporal Transformer de mejor desempeno en Etapa 7 con restricciones fisicas de la PINN: cabezales especialistas por mecanismo, regularizacion de dano nulo, exclusion area/pretensado en el mismo cable, ponderacion HF y reconstruccion POD del campo.

## Configuracion

- Dataset benchmark: `C:\Investigación\Puente\etapa_9_revision_observaciones\balanced_noisy_reference_dataset`
- Corridas pareadas: `30`
- Metodos: `pit_late_fusion, transformer`
- Epocas redes: `80`
- Rank POD: `10`
- GPU: `NVIDIA GeForce RTX 4090`
- Runtime total s: `316.1`
- Metodo propuesto/reference: `pit_late_fusion`
- Delta blind F1 param propuesto - transformer: `+0.000`
- Delta blind campo MAE mm propuesto - transformer: `-0.034`

## Ranking blind

| Metodo | F1 param | IC95 | F1 bearing | Top3 | FPR param | Campo MAE mm | Runtime s |
|---|---:|---:|---:|---:|---:|---:|---:|
| Fusion Transformer + rama fisica | 0.716 | [0.707, 0.724] | 0.965 | 0.944 | 0.014 | 0.101 | 7.70 |
| Transformer supervisado Etapa 7 | 0.716 | [0.707, 0.724] | 0.965 | 0.944 | 0.014 | 0.135 | 2.61 |

## Pruebas pareadas contra pit_late_fusion

Para F1/Top3, delta positivo favorece a `pit_late_fusion`. Para `field_mae_mm`, delta positivo significa que `pit_late_fusion` tuvo mayor error.

| Split | Metodo | Metrica | Delta | p t-pareada | p Wilcoxon | dz |
|---|---|---|---:|---:|---:|---:|
| blind | Transformer supervisado Etapa 7 | param_f1 | 0.000 | nan | 1 | nan |
| blind | Transformer supervisado Etapa 7 | bearing_f1 | 0.000 | nan | 1 | nan |
| blind | Transformer supervisado Etapa 7 | field_mae_mm | -0.034 | 3.66e-17 | 1.86e-09 | -3.253 |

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
