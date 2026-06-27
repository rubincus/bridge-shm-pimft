# Etapa 7 - Baselines, ablaciones y estadistica

## Objetivo

Comparar la PINN completa contra baselines clasicos, redes supervisadas y ablaciones usando 30 corridas pareadas sobre los mismos escenarios train/validation/test/blind.

## Configuracion

- Dataset benchmark: `C:\Investigación\Puente\etapa_9_revision_observaciones\balanced_clean_dataset`
- Corridas/semillas: `30`
- Metodos: `pinn_full, opensees_fe_update, ensemble_kalman, mlp, lstm, transformer, pod_gp, pinn_no_physics, pinn_no_multifidelity, pinn_no_temperature, pinn_no_cable_sensors`
- Epocas redes: `50`
- Rank POD: `10`
- GPU: `NVIDIA GeForce RTX 4090`
- Runtime total s: `459.6`

## Ranking blind

| Metodo | F1 param | IC95 | F1 bearing | Top3 | FPR param | Campo MAE mm | Runtime s |
|---|---:|---:|---:|---:|---:|---:|---:|
| pinn_no_physics | 0.698 | [0.687, 0.710] | 0.982 | 0.974 | 0.016 | 0.120 | 1.83 |
| pinn_full | 0.693 | [0.683, 0.702] | 0.952 | 0.975 | 0.016 | 0.120 | 2.16 |
| opensees_fe_update | 0.687 | [0.675, 0.699] | 0.838 | 0.958 | 0.011 | 0.092 | 0.14 |
| pinn_no_temperature | 0.682 | [0.671, 0.693] | 0.929 | 0.975 | 0.016 | 0.116 | 2.12 |
| pinn_no_multifidelity | 0.653 | [0.644, 0.662] | 0.946 | 0.933 | 0.016 | 0.146 | 2.10 |
| pinn_no_cable_sensors | 0.647 | [0.638, 0.656] | 0.959 | 0.937 | 0.021 | 0.112 | 2.12 |
| transformer | 0.644 | [0.632, 0.656] | 0.981 | 0.945 | 0.023 | 0.117 | 1.72 |
| mlp | 0.644 | [0.633, 0.654] | 0.974 | 0.945 | 0.021 | 0.131 | 1.09 |
| lstm | 0.604 | [0.592, 0.616] | 0.978 | 0.939 | 0.025 | 0.118 | 1.12 |
| ensemble_kalman | 0.397 | [0.382, 0.411] | 0.694 | 0.709 | 0.050 | 0.092 | 0.11 |
| pod_gp | 0.000 | [0.000, 0.000] | 0.000 | 0.263 | 0.000 | 0.498 | 0.16 |

## Pruebas pareadas

Las pruebas pareadas comparan cada metodo contra `pinn_full` usando las mismas 30 semillas. Para `field_mae_mm`, diferencia positiva significa que `pinn_full` tuvo mayor error; para F1/Top3, diferencia positiva favorece a `pinn_full`.

| Split | Metodo | Metrica | Delta | p t-pareada | p Wilcoxon | dz |
|---|---|---|---:|---:|---:|---:|
| blind | ensemble_kalman | param_f1 | 0.296 | 6.73e-25 | 1.86e-09 | 6.197 |
| blind | ensemble_kalman | bearing_f1 | 0.259 | 3.8e-12 | 2.32e-06 | 2.064 |
| blind | ensemble_kalman | field_mae_mm | 0.027 | 4.96e-14 | 1.86e-09 | 2.464 |
| blind | lstm | param_f1 | 0.089 | 7.58e-12 | 1.86e-09 | 2.005 |
| blind | lstm | bearing_f1 | -0.026 | 0.0353 | 0.0618 | -0.403 |
| blind | lstm | field_mae_mm | 0.002 | 0.549 | 0.777 | 0.111 |
| blind | mlp | param_f1 | 0.049 | 2.72e-07 | 1.77e-05 | 1.214 |
| blind | mlp | bearing_f1 | -0.022 | 0.0866 | 0.0863 | -0.324 |
| blind | mlp | field_mae_mm | -0.011 | 0.000984 | 0.00202 | -0.669 |
| blind | opensees_fe_update | param_f1 | 0.006 | 0.426 | 0.404 | 0.147 |
| blind | opensees_fe_update | bearing_f1 | 0.114 | 5.25e-11 | 3.72e-06 | 1.844 |
| blind | opensees_fe_update | field_mae_mm | 0.027 | 4.96e-14 | 1.86e-09 | 2.464 |
| blind | pinn_no_cable_sensors | param_f1 | 0.046 | 5.42e-08 | 4.28e-06 | 1.325 |
| blind | pinn_no_cable_sensors | bearing_f1 | -0.006 | 0.682 | 0.639 | -0.075 |
| blind | pinn_no_cable_sensors | field_mae_mm | 0.008 | 0.00176 | 0.00237 | 0.629 |
| blind | pinn_no_multifidelity | param_f1 | 0.040 | 1.22e-07 | 6.91e-07 | 1.269 |
| blind | pinn_no_multifidelity | bearing_f1 | 0.006 | 0.705 | 0.555 | 0.070 |
| blind | pinn_no_multifidelity | field_mae_mm | -0.026 | 1.42e-09 | 3.54e-08 | -1.588 |
| blind | pinn_no_physics | param_f1 | -0.006 | 0.381 | 0.393 | -0.162 |
| blind | pinn_no_physics | bearing_f1 | -0.030 | 0.0299 | 0.0369 | -0.417 |
| blind | pinn_no_physics | field_mae_mm | 0.000 | 0.963 | 0.792 | 0.009 |
| blind | pinn_no_temperature | param_f1 | 0.011 | 0.0498 | 0.0397 | 0.374 |
| blind | pinn_no_temperature | bearing_f1 | 0.024 | 0.14 | 0.143 | 0.277 |
| blind | pinn_no_temperature | field_mae_mm | 0.004 | 0.0487 | 0.0732 | 0.376 |
| blind | pod_gp | param_f1 | 0.693 | 1.05e-43 | 1.73e-06 | 27.905 |
| blind | pod_gp | bearing_f1 | 0.952 | 7.62e-37 | 1.08e-06 | 16.165 |
| blind | pod_gp | field_mae_mm | -0.378 | 1.07e-42 | 1.86e-09 | -25.758 |
| blind | transformer | param_f1 | 0.049 | 4.82e-06 | 1.22e-05 | 1.022 |
| blind | transformer | bearing_f1 | -0.028 | 0.0126 | 0.0153 | -0.486 |
| blind | transformer | field_mae_mm | 0.003 | 0.117 | 0.0803 | 0.295 |

## Archivos

- `stage7_runs.csv`
- `stage7_summary_stats.csv`
- `stage7_paired_tests.csv`
- `stage7_summary.json`
