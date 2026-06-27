# Structural verification report

- Generated UTC: `2026-06-25T11:51:30.070249+00:00`
- Overall status: `WARN`
- Counts: `{'PASS': 7, 'WARN': 2, 'FAIL': 0}`

| Check | Status | Metric | Tolerance | Message |
|---|---:|---:|---:|---|
| component_closed_form_benchmarks | PASS | 2.18575e-16 | 5e-05 | OpenSees beam, truss and bearing components match analytical solutions. |
| model_inventory_and_topology | PASS | 0 | 0 | Node, element, bearing and cable counts match the configured topology. |
| dead_load_reaction_balance | PASS | 3.37749e-16 | 1e-06 | Global reactions balance the permanent-load ledger. |
| service_state_symmetry | PASS | 1.45719e-16 | 1e-06 | Symmetric permanent loads produce symmetric deck response. |
| modal_sanity | PASS | 0.866477 |  | Service-state modal frequencies are finite, positive, ordered and plausible. |
| cable_axial_response_and_prestress_scale | WARN | 0.142351 | 0.5 | Cable axial responses are finite, but much lower than nominal prestress; current MF model still uses equivalent nodal prestress, not unstressed lengths. |
| moving_load_linearity_and_output_contract | PASS | 5.13037e-05 | 0.05 | Moving-load response scales linearly and output arrays satisfy the dataset contract. |
| thermal_action_activation | WARN | 0 | 1e-10 | Cable temperature is active, but deck uniform/gradient thermal actions are not yet active. |
| scenario_sampler_contract | PASS | 8 | 8 | Scenario sampler covers D0-D7 and respects prescribed factor ranges. |

## Details
### component_closed_form_benchmarks
```json
{
  "cantilever_tip_uy_rel": 2.185751579730777e-16,
  "truss_axial_ux_rel": 0.0,
  "bearing_spring_ux_rel": 0.0
}
```
### model_inventory_and_topology
```json
{
  "actual": {
    "named_nodes": 149,
    "unique_nodes": 145,
    "elements": 226,
    "cables": 36
  },
  "expected": {
    "named_nodes": 149,
    "unique_nodes": 145,
    "elements": 226,
    "cables": 36
  },
  "mismatches": {}
}
```
### dead_load_reaction_balance
```json
{
  "ledger_kN": {
    "deck_longitudinal_kN": 73600.0,
    "deck_nonstructural_kN": 16800.0,
    "deck_transverse_kN": 16072.0,
    "pylon_vertical_kN": 60000.0,
    "pylon_crossbeams_kN": 4252.5,
    "cables_kN": 1615.2775252783101,
    "total_kN": 172339.7775252783
  },
  "reaction_sum": [
    -3.410605131648481e-12,
    -1.6009026787396525e-14,
    172339.77752527824,
    1.1745666661511223e-09,
    58678.44647982901,
    -1.4650841335202194e-10
  ],
  "vertical_relative_error": 3.377494258684979e-16,
  "horizontal_relative_error": 1.9790223434035816e-17
}
```
### service_state_symmetry
```json
{
  "max_abs_uz_left_right_relative": 1.457193009116869e-16,
  "max_abs_centerline_uy_m": 3.272762821024149e-19,
  "max_abs_deck_uz_m": 0.04761822119989816
}
```
### modal_sanity
```json
{
  "frequencies_hz": [
    0.8664768132107119,
    0.9143550425398916,
    0.9814244971938506,
    1.2323787750387896,
    1.6531997594425745,
    1.658745891556776,
    2.357780000820457,
    2.385917465048643
  ],
  "finite": true,
  "positive": true,
  "ordered": true,
  "first_mode_in_0p05_5hz_band": true
}
```
### cable_axial_response_and_prestress_scale
```json
{
  "analysis_code": 0,
  "n_cables": 36,
  "min_force_kN": -579.4492297492335,
  "max_force_kN": 543.7550556377516,
  "min_abs_force_kN": 44.95684025098251,
  "median_abs_force_kN": 466.0006893456245,
  "nominal_initial_prestress_kN": 3273.6,
  "median_abs_force_to_nominal_ratio": 0.14235113921848255,
  "sign_convention_note": "OpenSees truss axial force sign depends on element orientation."
}
```
### moving_load_linearity_and_output_contract
```json
{
  "traffic_steps": 7,
  "linearity_ratio_norm_double_over_two_single": 0.9999486962608617,
  "linearity_ratio_error": 5.130373913830866e-05,
  "min_incremental_deck_uz_m": -0.01959133963716693,
  "finite_sensor_channels": true,
  "deck_uz_shape": [
    7,
    41
  ],
  "expected_deck_uz_shape": [
    7,
    41
  ],
  "cable_force_channel_count": 36,
  "modal_frequency_count": 8
}
```
### thermal_action_activation
```json
{
  "deck_temperature_response_norm_m": 0.0,
  "cable_temperature_response_norm_m": 0.062496663337370445,
  "note": "Stage 1 currently treats cable temperature through equivalent prestress change."
}
```
### scenario_sampler_contract
```json
{
  "n": 16,
  "class_counts": {
    "D0": 2,
    "D1": 2,
    "D2": 2,
    "D3": 2,
    "D4": 2,
    "D5": 2,
    "D6": 2,
    "D7": 2
  },
  "speed_range_mps": [
    5.311165248857335,
    29.352881431632493
  ],
  "load_scale_range": [
    0.7311473556986082,
    1.2677383638931046
  ],
  "dropout_range": [
    0.012763685491344259,
    0.2820119194977099
  ],
  "lanes": [
    "center",
    "left",
    "right"
  ]
}
```
