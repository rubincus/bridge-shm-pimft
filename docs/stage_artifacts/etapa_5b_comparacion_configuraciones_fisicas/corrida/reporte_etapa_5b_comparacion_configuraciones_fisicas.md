# Etapa 5B - Comparacion de configuraciones fisicas HF

## Objetivo

Evaluar si conviene mantener el HF propuesto en Etapa 5 o reemplazarlo por una configuracion fisica alternativa antes de usarlo en optimizacion y experimentos extensos.

## Alternativas evaluadas

- **A_hf_baseline**: modelo HF actual con tirantes tension-only, Ernst, pretensado por deformacion inicial, form-finding y fundaciones flexibles.
- **B_hf_fixed_foundation**: igual a A, pero con bases de pilonos rigidas para aislar el efecto de la fundacion.
- **C_hf_catenary_4seg**: igual a A, pero cada tirante se discretiza en 4 segmentos con sag geometrico parabolico aproximado.

## Criterios de decision

- Convergencia del form-finding y de los analisis estaticos.
- Tirantes en traccion positiva bajo servicio.
- Separacion de firmas area vs perdida de pretensado en cables criticos de Etapa 4.
- Costo computacional relativo.
- Fidelidad fisica adicional que sea defendible para un modelo HF.

## Resumen comparativo

| variant | form_converged | analysis_ok | nodes | elements | total_cable_segments | max_catenary_sag_m | min_cable_force_kN | moving_max_abs_deck_uz_m | moving_first_frequency_hz | first_frequency_shift_vs_baseline | local_mode_risk | mean_separation_ratio | total_runtime_s | decision_score |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| A_hf_baseline | True | 0 | 273 | 390 | 36 | 0 | 3057.82 | 0.052866 | 0.876597 | 0 | False | 0.293761 | 21.6397 | 84.1453 |
| B_hf_fixed_foundation | True | 0 | 269 | 386 | 36 | 0 | 3057.82 | 0.0527418 | 0.876734 | 0.000156555 | False | 0.293767 | 20.8331 | 82.6555 |
| C_hf_catenary_4seg | True | 0 | 381 | 498 | 144 | 0.2 | 3057.8 | 0.0528703 | 0.550004 | 0.37257 | True | 0.294076 | 12.281 | 63.8217 |

## Separacion area vs pretensado

| variant | target | area_signature_norm | prestress_signature_norm | area_vs_prestress_separation_ratio |
| --- | --- | --- | --- | --- |
| A_hf_baseline | C_P1_R_080 | 839.561 | 625.206 | 0.292686 |
| A_hf_baseline | C_P2_L_320 | 839.822 | 624.027 | 0.294837 |
| B_hf_fixed_foundation | C_P1_R_080 | 839.561 | 625.203 | 0.29269 |
| B_hf_fixed_foundation | C_P2_L_320 | 839.822 | 624.023 | 0.294844 |
| C_hf_catenary_4seg | C_P1_R_080 | 839.538 | 624.989 | 0.293 |
| C_hf_catenary_4seg | C_P2_L_320 | 839.799 | 623.81 | 0.295151 |

## Recomendacion

- Modelo recomendado para optimizacion: **A_hf_baseline**.
- Modelo recomendado para validacion HF selectiva: **C_hf_catenary_4seg**.
- Ganancia separacion base rigida vs baseline: 0.00%.
- Ganancia separacion catenaria vs baseline: 0.11%.
- Tiempo medido catenaria vs baseline: 0.57x.
- Cambio primera frecuencia catenaria vs baseline: 37.26%.
- Riesgo de modo local en catenaria: True.

El HF baseline es la opcion de produccion: converge, mantiene fundaciones flexibles y la catenaria aproximada no mejora la separacion lo suficiente para reemplazarlo. La variante catenaria queda como validacion selectiva porque agrega fidelidad geometrica, pero puede introducir modos locales de tirantes segmentados.

## Interpretacion para escritura

La configuracion A queda como modelo HF de produccion porque mantiene fundaciones flexibles, conserva una respuesta modal global comparable y no pierde identificabilidad. La configuracion C queda documentada como modelo HF selectivo para validar candidatos criticos, porque incorpora sag geometrico explicito, aunque debe tratarse con cuidado si aparecen modos locales de tirantes segmentados.

## Archivos principales

- `stage5b_variant_summary.csv`
- `stage5b_area_prestress_separation.csv`
- `stage5b_decision_matrix.csv`
- `variants/*/form_finding/form_finding_history.csv`
- `variants/*/hf_selective/hf_selective_case_metrics.csv`