# Etapa 7 - Baselines, ablaciones y estadistica

## Objetivo

Comparar la PINN completa contra baselines clasicos, redes supervisadas y ablaciones usando 30 corridas pareadas sobre los mismos escenarios train/validation/test/blind.

## Configuracion

- Dataset benchmark: `C:\Investigación\Puente\etapa_6d_bearing_ablation\corrida\layouts\bearing_support_seed_20260624\dataset`
- Corridas/semillas: `30`
- Metodos: `pinn_full, opensees_fe_update, ensemble_kalman, mlp, lstm, transformer, pod_gp, pinn_no_physics, pinn_no_multifidelity, pinn_no_temperature, pinn_no_cable_sensors`
- Epocas redes: `50`
- Rank POD: `10`
- GPU: `NVIDIA GeForce RTX 4090`
- Runtime total s: `269.2`

## Ranking blind

| Metodo | F1 param | IC95 | F1 bearing | Top3 | FPR param | Campo MAE mm | Runtime s |
|---|---:|---:|---:|---:|---:|---:|---:|
| transformer | 0.851 | [0.825, 0.877] | 0.946 | 1.000 | 0.006 | 0.054 | 1.03 |
| opensees_fe_update | 0.751 | [0.711, 0.792] | 0.870 | 1.000 | 0.009 | 0.058 | 0.02 |
| mlp | 0.742 | [0.712, 0.771] | 0.840 | 1.000 | 0.008 | 0.057 | 0.65 |
| pinn_no_physics | 0.725 | [0.698, 0.751] | 0.851 | 1.000 | 0.006 | 0.046 | 1.07 |
| lstm | 0.720 | [0.697, 0.743] | 0.906 | 1.000 | 0.015 | 0.070 | 0.66 |
| pinn_no_cable_sensors | 0.716 | [0.698, 0.735] | 0.817 | 1.000 | 0.004 | 0.040 | 1.19 |
| pinn_full | 0.685 | [0.662, 0.707] | 0.842 | 1.000 | 0.008 | 0.047 | 1.23 |
| pinn_no_temperature | 0.672 | [0.648, 0.696] | 0.836 | 1.000 | 0.009 | 0.043 | 1.22 |
| pinn_no_multifidelity | 0.639 | [0.619, 0.660] | 0.690 | 1.000 | 0.010 | 0.100 | 1.23 |
| pod_gp | 0.580 | [0.539, 0.621] | 0.644 | 0.876 | 0.019 | 0.294 | 0.04 |
| ensemble_kalman | 0.351 | [0.328, 0.373] | 0.744 | 0.771 | 0.051 | 0.058 | 0.09 |

## Pruebas pareadas

Las pruebas pareadas comparan cada metodo contra `pinn_full` usando las mismas 30 semillas. Para `field_mae_mm`, diferencia positiva significa que `pinn_full` tuvo mayor error; para F1/Top3, diferencia positiva favorece a `pinn_full`.

| Split | Metodo | Metrica | Delta | p t-pareada | p Wilcoxon | dz |
|---|---|---|---:|---:|---:|---:|
| blind | ensemble_kalman | param_f1 | 0.334 | 2.14e-20 | 1.73e-06 | 4.279 |
| blind | ensemble_kalman | bearing_f1 | 0.097 | 1.16e-05 | 0.000267 | 0.965 |
| blind | ensemble_kalman | field_mae_mm | -0.011 | 0.0413 | 0.00146 | -0.390 |
| blind | lstm | param_f1 | -0.036 | 0.017 | 0.0256 | -0.462 |
| blind | lstm | bearing_f1 | -0.064 | 0.00174 | 0.00136 | -0.630 |
| blind | lstm | field_mae_mm | -0.024 | 7.81e-12 | 1.86e-09 | -2.002 |
| blind | mlp | param_f1 | -0.057 | 0.00583 | 0.0091 | -0.543 |
| blind | mlp | bearing_f1 | 0.002 | 0.926 | 0.958 | 0.017 |
| blind | mlp | field_mae_mm | -0.011 | 4.29e-08 | 3.54e-08 | -1.341 |
| blind | opensees_fe_update | param_f1 | -0.067 | 0.00456 | 0.0072 | -0.561 |
| blind | opensees_fe_update | bearing_f1 | -0.029 | 0.0546 | 0.0226 | -0.366 |
| blind | opensees_fe_update | field_mae_mm | -0.011 | 0.0413 | 0.00146 | -0.390 |
| blind | pinn_no_cable_sensors | param_f1 | -0.032 | 0.0694 | 0.0733 | -0.344 |
| blind | pinn_no_cable_sensors | bearing_f1 | 0.025 | 0.157 | 0.282 | 0.265 |
| blind | pinn_no_cable_sensors | field_mae_mm | 0.007 | 3.09e-05 | 3.05e-05 | 0.900 |
| blind | pinn_no_multifidelity | param_f1 | 0.045 | 0.00208 | 0.00407 | 0.617 |
| blind | pinn_no_multifidelity | bearing_f1 | 0.152 | 8.55e-10 | 5.74e-06 | 1.626 |
| blind | pinn_no_multifidelity | field_mae_mm | -0.054 | 8.29e-12 | 1.86e-09 | -1.997 |
| blind | pinn_no_physics | param_f1 | -0.040 | 0.0102 | 0.00709 | -0.501 |
| blind | pinn_no_physics | bearing_f1 | -0.010 | 0.602 | 0.431 | -0.096 |
| blind | pinn_no_physics | field_mae_mm | 0.001 | 0.622 | 0.887 | 0.091 |
| blind | pinn_no_temperature | param_f1 | 0.013 | 0.379 | 0.241 | 0.163 |
| blind | pinn_no_temperature | bearing_f1 | 0.005 | 0.77 | 0.713 | 0.054 |
| blind | pinn_no_temperature | field_mae_mm | 0.004 | 0.00611 | 0.00664 | 0.540 |
| blind | pod_gp | param_f1 | 0.105 | 0.000132 | 2.13e-06 | 0.804 |
| blind | pod_gp | bearing_f1 | 0.197 | 5.29e-09 | 9.76e-07 | 1.491 |
| blind | pod_gp | field_mae_mm | -0.247 | 1.62e-28 | 1.86e-09 | -8.304 |
| blind | transformer | param_f1 | -0.166 | 1.83e-10 | 3.51e-06 | -1.745 |
| blind | transformer | bearing_f1 | -0.105 | 5.68e-06 | 0.000105 | -1.011 |
| blind | transformer | field_mae_mm | -0.008 | 3.63e-05 | 1.6e-05 | -0.889 |

## Archivos

- `stage7_runs.csv`
- `stage7_summary_stats.csv`
- `stage7_paired_tests.csv`
- `stage7_summary.json`
