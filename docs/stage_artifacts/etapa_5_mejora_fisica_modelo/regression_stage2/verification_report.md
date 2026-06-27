# Structural verification report: stage_2_structural_verification

- Generated UTC: `2026-06-25T13:18:52.421961+00:00`
- Overall status: `WARN`
- Counts: `{'PASS': 8, 'WARN': 2, 'FAIL': 0}`

| Check | Status | Metric | Tolerance | Message |
|---|---:|---:|---:|---|
| component_closed_form_benchmarks | PASS | 2.18575e-16 | 5e-05 | OpenSees beam, truss and bearing components match analytical solutions. |
| model_inventory_and_topology | PASS | 0 | 0 | Node, element, bearing and cable counts match the configured topology. |
| dead_load_reaction_balance | PASS | 1.6926e-16 | 1e-06 | Global reactions balance the permanent-load ledger. |
| service_state_symmetry | PASS | 2.18571e-16 | 1e-06 | Symmetric permanent loads produce symmetric deck response. |
| units_mass_cost_carbon_balance | WARN | 6.77039e-16 | 1e-06 | Mass, cost and carbon ledgers are balanced, but at least one section weight differs materially from area times material density. |
| mesh_convergence_service_response | PASS | 0.00214242 | 0.03 | Mesh refinement is stable for service displacement and preserves total weight. |
| modal_convergence_first_modes | PASS | 0.0060884 | 0.05 | First service-state modal frequencies converge under mesh refinement. |
| mode_classification_vertical_lateral_torsional | PASS | 1 | 1 | Vertical, lateral and torsional mode families are present and classified. |
| cable_force_symmetry_and_service_limits | WARN | 0.056643 | 0.45 | Cable force symmetry and stress checks pass, but the equivalent-prestress model produces forces below the nominal target scale. |
| moving_load_linearity_and_output_contract | PASS | 6.12588e-05 | 0.05 | Moving-load response scales linearly and output arrays satisfy the dataset contract. |

## Details
### component_closed_form_benchmarks
```json
{
  "cantilever_tip_uy_rel": 2.185751579730777e-16,
  "column_axial_shortening_rel": 0.0,
  "truss_axial_ux_rel": 0.0,
  "bearing_spring_ux_rel": 0.0,
  "component_rows": [
    {
      "case": "cantilever_beam_tip_deflection",
      "computed": -0.0009920634920634918,
      "closed_form": -0.000992063492063492,
      "relative_error": 2.185751579730777e-16,
      "analysis_code": 0
    },
    {
      "case": "column_axial_shortening",
      "computed": -0.0003333333333333333,
      "closed_form": -0.0003333333333333333,
      "relative_error": 0.0,
      "analysis_code": 0
    },
    {
      "case": "stay_truss_axial_extension",
      "computed": 0.005,
      "closed_form": 0.005,
      "relative_error": 0.0,
      "analysis_code": 0
    },
    {
      "case": "bearing_zero_length_spring",
      "computed": 0.004,
      "closed_form": 0.004,
      "relative_error": 0.0,
      "analysis_code": 0
    }
  ]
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
    "deck_transverse_kN": 15680.0,
    "pylon_vertical_kN": 60000.0,
    "pylon_crossbeams_kN": 4252.5,
    "cables_kN": 1615.2775252783101,
    "total_kN": 171947.7775252783
  },
  "reaction_sum": [
    -1.2505552149377763e-12,
    3.667811882331623e-14,
    171947.77752527833,
    1.9711623444607085e-09,
    58688.85950445442,
    6.104330014760468e-10
  ],
  "vertical_relative_error": 1.6925970707853496e-16,
  "horizontal_relative_error": 7.276005495229257e-18
}
```
### service_state_symmetry
```json
{
  "max_abs_uz_left_right_relative": 2.1857108144704365e-16,
  "max_abs_centerline_uy_m": 1.8122882064666754e-18,
  "max_abs_deck_uz_m": 0.04761993575249167
}
```
### units_mass_cost_carbon_balance
```json
{
  "dead_load_total_kN": 171947.7775252783,
  "mass_weight_from_nodal_mass_kN": 171947.77752527842,
  "mass_balance_relative_error": 6.770388283141398e-16,
  "nodal_mass_dof_sum": [
    17527.806067816353,
    17527.806067816353,
    17527.806067816353,
    7300.560652395517,
    7300.560652395517,
    7300.560652395517
  ],
  "cost_proxy": 36298675.22062273,
  "co2_proxy_kg": 19427213.10454763,
  "max_section_weight_density_relative_error": 0.23365739188736168,
  "quantity_rows": [
    {
      "component": "deck_longitudinal",
      "material_group": "structural_steel",
      "weight_kN": 73600.0,
      "mass_t": 7502.548419979612,
      "cost_proxy": 26258919.46992864,
      "co2_proxy_kg": 14254841.997961262
    },
    {
      "component": "deck_transverse",
      "material_group": "structural_steel",
      "weight_kN": 15680.0,
      "mass_t": 1598.3690112130478,
      "cost_proxy": 5594291.539245667,
      "co2_proxy_kg": 3036901.121304791
    },
    {
      "component": "deck_nonstructural",
      "material_group": "nonstructural",
      "weight_kN": 16800.0,
      "mass_t": 1712.538226299694,
      "cost_proxy": 1541284.4036697247,
      "co2_proxy_kg": 856269.113149847
    },
    {
      "component": "pylon_vertical",
      "material_group": "concrete",
      "weight_kN": 60000.0,
      "mass_t": 6116.207951070336,
      "cost_proxy": 1712538.226299694,
      "co2_proxy_kg": 856269.113149847
    },
    {
      "component": "pylon_crossbeams",
      "material_group": "concrete",
      "weight_kN": 4252.5,
      "mass_t": 433.48623853211006,
      "cost_proxy": 121376.14678899082,
      "co2_proxy_kg": 60688.07339449541
    },
    {
      "component": "cables",
      "material_group": "cable_steel",
      "weight_kN": 1615.2775252783101,
      "mass_t": 164.65622072154028,
      "cost_proxy": 1070265.434690012,
      "co2_proxy_kg": 362243.68558738864
    }
  ],
  "unit_note": "Core structural units are kN, m, s; nodal mass is kN*s^2/m, numerically tonnes.",
  "cost_carbon_note": "Cost and carbon are transparent proxies for consistency, not final estimating data."
}
```
### mesh_convergence_service_response
```json
{
  "mesh_rows": [
    {
      "deck_step_m": 20.0,
      "unique_nodes": 85,
      "elements": 146,
      "dead_load_total_kN": 171947.7775252783,
      "midspan_uz_m": -0.04830858293488902,
      "max_downward_uz_m": -0.04830858293488902,
      "first_frequency_hz": 0.8664515227289805,
      "analysis_code": 0
    },
    {
      "deck_step_m": 10.0,
      "unique_nodes": 145,
      "elements": 226,
      "dead_load_total_kN": 171947.7775252783,
      "midspan_uz_m": -0.047889798432864256,
      "max_downward_uz_m": -0.047889798432864256,
      "first_frequency_hz": 0.8664737565742893,
      "analysis_code": 0
    },
    {
      "deck_step_m": 5.0,
      "unique_nodes": 265,
      "elements": 386,
      "dead_load_total_kN": 171947.7775252783,
      "midspan_uz_m": -0.0477874174955458,
      "max_downward_uz_m": -0.04786846219086323,
      "first_frequency_hz": 0.866463028314586,
      "analysis_code": 0
    }
  ],
  "midspan_relative_error_20m_to_10m": 0.00874475390853551,
  "midspan_relative_error_10m_to_5m": 0.0021424245687267133,
  "dead_load_relative_variation": 0.0
}
```
### modal_convergence_first_modes
```json
{
  "modal_rows": [
    {
      "deck_step_m": 20.0,
      "unique_nodes": 85,
      "analysis_code": 0,
      "f1_hz": 0.8664515227289779,
      "f2_hz": 0.9272153460933873,
      "f3_hz": 0.9900496414782632,
      "f4_hz": 1.2323905153243364,
      "f5_hz": 1.6490078845506007,
      "f6_hz": 1.6532043264441847
    },
    {
      "deck_step_m": 10.0,
      "unique_nodes": 145,
      "analysis_code": 0,
      "f1_hz": 0.8664737565742658,
      "f2_hz": 0.9139089815403378,
      "f3_hz": 0.9802794189849121,
      "f4_hz": 1.2323464175679468,
      "f5_hz": 1.6532014028741013,
      "f6_hz": 1.6579529873164471
    },
    {
      "deck_step_m": 5.0,
      "unique_nodes": 265,
      "analysis_code": 0,
      "f1_hz": 0.8664630283144833,
      "f2_hz": 0.9083784080802272,
      "f3_hz": 0.9761311777183247,
      "f4_hz": 1.2322666919294016,
      "f5_hz": 1.6531968962607375,
      "f6_hz": 1.6592383750610291
    }
  ],
  "relative_errors_10m_to_5m": [
    1.2381670575620204e-05,
    0.0060884025984270194,
    0.004249676028465556,
    6.469836364753358e-05,
    2.7259991680438295e-06,
    0.0007746854001822975
  ],
  "max_relative_error_10m_to_5m": 0.0060884025984270194,
  "first_mode_relative_error_10m_to_5m": 1.2381670575620204e-05
}
```
### mode_classification_vertical_lateral_torsional
```json
{
  "mode_rows": [
    {
      "mode": 1,
      "frequency_hz": 0.8664737565742797,
      "classification": "vertical",
      "ux_participation": 0.0035438758602872704,
      "uy_participation": 2.816580588166609e-10,
      "uz_participation": 0.9964561238335614,
      "rz_participation": 2.4493184402199345e-11,
      "torsion_participation": 1.295211007571097e-27
    },
    {
      "mode": 2,
      "frequency_hz": 0.9139089815403092,
      "classification": "lateral",
      "ux_participation": 0.0019327209242730404,
      "uy_participation": 0.9385323690712224,
      "uz_participation": 0.01982374288962682,
      "rz_participation": 6.36813356240891e-05,
      "torsion_participation": 0.03964748577925363
    },
    {
      "mode": 3,
      "frequency_hz": 0.9802794189848807,
      "classification": "lateral",
      "ux_participation": 0.005360450858677815,
      "uy_participation": 0.8863815105191116,
      "uz_participation": 0.03602162739948943,
      "rz_participation": 0.00019315642374235722,
      "torsion_participation": 0.07204325479897883
    },
    {
      "mode": 4,
      "frequency_hz": 1.2323464175679792,
      "classification": "vertical",
      "ux_participation": 0.20822638835890336,
      "uy_participation": 1.8180816766025833e-08,
      "uz_participation": 0.79177359188577,
      "rz_participation": 1.5745098202617543e-09,
      "torsion_participation": 3.0088717797975127e-27
    },
    {
      "mode": 5,
      "frequency_hz": 1.6532014028740596,
      "classification": "vertical",
      "ux_participation": 0.003092511970547399,
      "uy_participation": 3.0917737197710185e-10,
      "uz_participation": 0.9969074876938324,
      "rz_participation": 2.6442907290372958e-11,
      "torsion_participation": 5.1359547258889496e-26
    },
    {
      "mode": 6,
      "frequency_hz": 1.657952987316296,
      "classification": "lateral",
      "ux_participation": 0.00439248294305996,
      "uy_participation": 0.9927470574712091,
      "uz_participation": 0.0008999882936181168,
      "rz_participation": 0.00016049470487654923,
      "torsion_participation": 0.001799976587236234
    },
    {
      "mode": 7,
      "frequency_hz": 2.3571933365640896,
      "classification": "torsional",
      "ux_participation": 0.0002898088356509724,
      "uy_participation": 0.12378957646656362,
      "uz_participation": 0.291968802153354,
      "rz_participation": 1.4208237723329139e-05,
      "torsion_participation": 0.5839376043067079
    },
    {
      "mode": 8,
      "frequency_hz": 2.385362231030688,
      "classification": "torsional",
      "ux_participation": 0.004740317774720556,
      "uy_participation": 0.18897026507238504,
      "uz_participation": 0.2687030254878064,
      "rz_participation": 0.00018034068947538065,
      "torsion_participation": 0.5374060509756127
    },
    {
      "mode": 9,
      "frequency_hz": 2.613988360559501,
      "classification": "vertical",
      "ux_participation": 0.14497442973092878,
      "uy_participation": 1.171626885493967e-08,
      "uz_participation": 0.8550255575750012,
      "rz_participation": 9.778011506886883e-10,
      "torsion_participation": 1.1673453040754314e-27
    },
    {
      "mode": 10,
      "frequency_hz": 2.8337702392140742,
      "classification": "vertical",
      "ux_participation": 0.018309632186522967,
      "uy_participation": 1.2781710666423777e-09,
      "uz_participation": 0.9816903664312314,
      "rz_participation": 1.040744970908055e-10,
      "torsion_participation": 5.928910135095621e-27
    }
  ],
  "present_classes": [
    "lateral",
    "torsional",
    "vertical"
  ],
  "missing_required_classes": []
}
```
### cable_force_symmetry_and_service_limits
```json
{
  "analysis_code": 0,
  "n_cables": 36,
  "max_left_right_abs_relative_error": 0.0,
  "max_abs_force_to_nominal_capacity": 0.05664297209551266,
  "min_abs_force_to_target_prestress": 0.013732343279484438,
  "median_abs_force_to_target_prestress": 0.14235060533743626,
  "nominal_capacity_kN": 10230.0,
  "target_prestress_kN": 3273.6,
  "cable_rows": [
    {
      "cable_left": "C_P1_L_020",
      "cable_right": "C_P1_R_020",
      "force_left_kN": 528.0538832948887,
      "force_right_kN": 528.0538832948887,
      "abs_pair_relative_error": 0.0,
      "abs_force_to_nominal_capacity_left": 0.05161817041005755,
      "abs_force_to_nominal_capacity_right": 0.05161817041005755
    },
    {
      "cable_left": "C_P1_L_040",
      "cable_right": "C_P1_R_040",
      "force_left_kN": 426.28282637825737,
      "force_right_kN": 426.28282637825737,
      "abs_pair_relative_error": 0.0,
      "abs_force_to_nominal_capacity_left": 0.04166987550129593,
      "abs_force_to_nominal_capacity_right": 0.04166987550129593
    },
    {
      "cable_left": "C_P1_L_060",
      "cable_right": "C_P1_R_060",
      "force_left_kN": 266.4307096718911,
      "force_right_kN": 266.4307096718911,
      "abs_pair_relative_error": 0.0,
      "abs_force_to_nominal_capacity_left": 0.026044057641436084,
      "abs_force_to_nominal_capacity_right": 0.026044057641436084
    },
    {
      "cable_left": "C_P1_L_080",
      "cable_right": "C_P1_R_080",
      "force_left_kN": 56.77841216911871,
      "force_right_kN": 56.77841216911871,
      "abs_pair_relative_error": 0.0,
      "abs_force_to_nominal_capacity_left": 0.005550186917802415,
      "abs_force_to_nominal_capacity_right": 0.005550186917802415
    },
    {
      "cable_left": "C_P1_L_120",
      "cable_right": "C_P1_R_120",
      "force_left_kN": -368.2270668594335,
      "force_right_kN": -368.2270668594335,
      "abs_pair_relative_error": 0.0,
      "abs_force_to_nominal_capacity_left": 0.035994825694959286,
      "abs_force_to_nominal_capacity_right": 0.035994825694959286
    },
    {
      "cable_left": "C_P1_L_140",
      "cable_right": "C_P1_R_140",
      "force_left_kN": -469.0427671108118,
      "force_right_kN": -469.0427671108118,
      "abs_pair_relative_error": 0.0,
      "abs_force_to_nominal_capacity_left": 0.04584973285540682,
      "abs_force_to_nominal_capacity_right": 0.04584973285540682
    },
    {
      "cable_left": "C_P1_L_160",
      "cable_right": "C_P1_R_160",
      "force_left_kN": -513.84546256099,
      "force_right_kN": -513.84546256099,
      "abs_pair_relative_error": 0.0,
      "abs_force_to_nominal_capacity_left": 0.05022927297761388,
      "abs_force_to_nominal_capacity_right": 0.05022927297761388
    },
    {
      "cable_left": "C_P1_L_180",
      "cable_right": "C_P1_R_180",
      "force_left_kN": -536.6631107820609,
      "force_right_kN": -536.6631107820609,
      "abs_pair_relative_error": 0.0,
      "abs_force_to_nominal_capacity_left": 0.05245973712434613,
      "abs_force_to_nominal_capacity_right": 0.05245973712434613
    },
    {
      "cable_left": "C_P1_L_200",
      "cable_right": "C_P1_R_200",
      "force_left_kN": -550.1562808649114,
      "force_right_kN": -550.1562808649114,
      "abs_pair_relative_error": 0.0,
      "abs_force_to_nominal_capacity_left": 0.05377871758210278,
      "abs_force_to_nominal_capacity_right": 0.05377871758210278
    },
    {
      "cable_left": "C_P2_L_200",
      "cable_right": "C_P2_R_200",
      "force_left_kN": -579.4576045370945,
      "force_right_kN": -579.4576045370945,
      "abs_pair_relative_error": 0.0,
      "abs_force_to_nominal_capacity_left": 0.05664297209551266,
      "abs_force_to_nominal_capacity_right": 0.05664297209551266
    },
    {
      "cable_left": "C_P2_L_220",
      "cable_right": "C_P2_R_220",
      "force_left_kN": -556.7456076008572,
      "force_right_kN": -556.7456076008572,
      "abs_pair_relative_error": 0.0,
      "abs_force_to_nominal_capacity_left": 0.05442283554260578,
      "abs_force_to_nominal_capacity_right": 0.05442283554260578
    },
    {
      "cable_left": "C_P2_L_240",
      "cable_right": "C_P2_R_240",
      "force_left_kN": -520.9782056599421,
      "force_right_kN": -520.9782056599421,
      "abs_pair_relative_error": 0.0,
      "abs_force_to_nominal_capacity_left": 0.05092651081719864,
      "abs_force_to_nominal_capacity_right": 0.05092651081719864
    },
    {
      "cable_left": "C_P2_L_260",
      "cable_right": "C_P2_R_260",
      "force_left_kN": -462.955116154451,
      "force_right_kN": -462.955116154451,
      "abs_pair_relative_error": 0.0,
      "abs_force_to_nominal_capacity_left": 0.045254654560552394,
      "abs_force_to_nominal_capacity_right": 0.045254654560552394
    },
    {
      "cable_left": "C_P2_L_280",
      "cable_right": "C_P2_R_280",
      "force_left_kN": -356.39482699042213,
      "force_right_kN": -356.39482699042213,
      "abs_pair_relative_error": 0.0,
      "abs_force_to_nominal_capacity_left": 0.03483820400688389,
      "abs_force_to_nominal_capacity_right": 0.03483820400688389
    },
    {
      "cable_left": "C_P2_L_320",
      "cable_right": "C_P2_R_320",
      "force_left_kN": 44.95419895972026,
      "force_right_kN": 44.95419895972026,
      "abs_pair_relative_error": 0.0,
      "abs_force_to_nominal_capacity_left": 0.00439434984943502,
      "abs_force_to_nominal_capacity_right": 0.00439434984943502
    },
    {
      "cable_left": "C_P2_L_340",
      "cable_right": "C_P2_R_340",
      "force_left_kN": 259.1126886797011,
      "force_right_kN": 259.1126886797011,
      "abs_pair_relative_error": 0.0,
      "abs_force_to_nominal_capacity_left": 0.02532870857084077,
      "abs_force_to_nominal_capacity_right": 0.02532870857084077
    },
    {
      "cable_left": "C_P2_L_360",
      "cable_right": "C_P2_R_360",
      "force_left_kN": 430.5947890689299,
      "force_right_kN": 430.5947890689299,
      "abs_pair_relative_error": 0.0,
      "abs_force_to_nominal_capacity_left": 0.042091377230589436,
      "abs_force_to_nominal_capacity_right": 0.042091377230589436
    },
    {
      "cable_left": "C_P2_L_380",
      "cable_right": "C_P2_R_380",
      "force_left_kN": 543.7584157986106,
      "force_right_kN": 543.7584157986106,
      "abs_pair_relative_error": 0.0,
      "abs_force_to_nominal_capacity_left": 0.05315331532733242,
      "abs_force_to_nominal_capacity_right": 0.05315331532733242
    }
  ],
  "sign_convention_note": "OpenSees axial-force sign is element-orientation dependent; checks use absolute pair forces."
}
```
### moving_load_linearity_and_output_contract
```json
{
  "traffic_steps": 5,
  "linearity_ratio_norm_double_over_two_single": 0.9999387411873892,
  "linearity_ratio_error": 6.125881261076493e-05,
  "min_incremental_deck_uz_m": -0.019591454595071327,
  "finite_sensor_channels": true,
  "deck_uz_shape": [
    5,
    41
  ],
  "expected_deck_uz_shape": [
    5,
    41
  ],
  "cable_force_channel_count": 36,
  "modal_frequency_count": 8
}
```
