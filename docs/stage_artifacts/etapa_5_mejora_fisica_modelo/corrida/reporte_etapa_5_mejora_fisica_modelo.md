# Etapa 5 - Mejora fisica del modelo

## Objetivo

Subir la fidelidad estructural desde el modelo MF validado hacia una familia LF/MF/HF utilizable en experimentos y optimizacion.

## Cambios implementados

- Cables HF con comportamiento tension-only mediante `ElasticPPGap`.
- Pretensado HF por `InitStrainMaterial`, interpretable como longitud no deformada/deformacion inicial.
- Correccion de rigidez axial por sag con aproximacion tipo Ernst.
- Form-finding iterativo de deformaciones iniciales para acercar fuerzas de servicio a objetivos.
- Fundaciones elasticas en bases de pilonos para HF.
- Ruta de carga por etapas y modelos independientes S1/S2/S3 para revisar construccion por etapas.
- Casos HF selectivos sobre cables criticos de Etapa 4.

## Resultado LF/MF/HF

| fidelity | analysis_ok | nodes | elements | cables | deck_step_m | tension_only | sag_ernst | prestress_mode | foundation_flexible | min_deck_uz_m | first_frequency_hz |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| LF | 0 | 89 | 146 | 36 | 20 | False | False | equivalent_load | False | -0.053981 | 0.866562 |
| MF | 0 | 149 | 226 | 36 | 10 | False | False | equivalent_load | False | -0.0535623 | 0.866584 |
| HF | 0 | 273 | 390 | 36 | 5 | True | True | initial_strain | True | -0.0338466 | 0.871837 |

## Respuesta movil intacta

| fidelity | moving_steps | moving_min_deck_uz_m | moving_max_abs_deck_uz_m | moving_first_frequency_hz |
| --- | --- | --- | --- | --- |
| LF | 9 | -0.0733578 | 0.0733578 | 0.871066 |
| MF | 9 | -0.073151 | 0.073151 | 0.87109 |
| HF | 9 | -0.052866 | 0.052866 | 0.876597 |

## Form-finding

- Convergio: True
- Iteraciones: 13
- Maximo error relativo de fuerza: 0.0457446
- Tolerancia: 0.05

## Construccion por etapas

| stage | analysis_ok | active_cables | nodes | elements | min_deck_uz_m | max_cable_force_kN |
| --- | --- | --- | --- | --- | --- | --- |
| S1_deck_pylons_no_stays | 0 | 0 | 273 | 354 | -0.325058 | nan |
| S2_balanced_partial_stays | 0 | 24 | 273 | 378 | -0.157501 | 4292.83 |
| S3_full_stay_system | 0 | 36 | 273 | 390 | -0.0338466 | 3313.63 |

## HF selectivo: area vs pretensado

| target | area_signature_norm | prestress_signature_norm | area_vs_prestress_separation_ratio |
| --- | --- | --- | --- |
| C_P1_R_080 | 952.014 | 708.917 | 0.292726 |
| C_P2_L_320 | 952.298 | 707.58 | 0.294866 |

## Limitaciones tecnicas

- La catenaria completa aun no se discretiza como cable curvo con multiples elementos; se usa rigidez efectiva tipo Ernst y peso propio nodal.
- La construccion por etapas aun es una ruta incremental y un conjunto de estados S1/S2/S3, no una simulacion historica completa con activacion irreversible de elementos.
- El HF es selectivo por costo computacional; debe reservarse para casos criticos o para validar soluciones candidatas del optimizador.

## Archivos principales

- `lf_mf_hf_model_summary.csv`
- `cable_properties_lf_mf_hf.csv`
- `form_finding/form_finding_history.csv`
- `construction/construction_stage_models.csv`
- `hf_selective/hf_area_prestress_separation.csv`