# Stage 6 - Inverse PINN and multi-fidelity learning

## Purpose

Move from response reconstruction to inverse physical-parameter estimation.

## Main code

- `scripts/bridge_pinns/stage6.py`
- `scripts/bridge_pinns/stage6b.py`
- `scripts/bridge_pinns/stage6c.py`
- `scripts/bridge_pinns/stage6d.py`
- `scripts/bridge_pinns/rom_pinn.py`

## Typical commands

```powershell
python .\scripts\run_bridge_pinns_pipeline.py stage6-inverse --output-dir .\outputs\stage6_inverse
python .\scripts\run_bridge_pinns_pipeline.py stage6b-robust --output-dir .\outputs\stage6b_robust
python .\scripts\run_bridge_pinns_pipeline.py stage6c-pairwise --output-dir .\outputs\stage6c_pairwise
python .\scripts\run_bridge_pinns_pipeline.py stage6d-bearing --output-dir .\outputs\stage6d_bearing
```

## Targets

- Unmeasured vertical deck-response field.
- Cable area loss.
- Cable prestress loss.
- Deck and pylon stiffness degradation.
- Bearing-system stiffness loss.
- Temperature and load as nuisance variables.
- POD coefficients for reduced-order reconstruction.

## Iterations

- Stage 6: first inverse multi-fidelity PINN.
- Stage 6B: more robust localization with more simulated data.
- Stage 6C: baseline-damage pairs and mechanism specialists.
- Stage 6D: bearing-focused sensor ablation and support observability.

## Archived artifacts

- `docs/stage_artifacts/etapa_6_pinn_inversa_multifidelidad/`
- `docs/stage_artifacts/etapa_6b_localizacion_robusta/`
- `docs/stage_artifacts/etapa_6c_pairwise_especialistas/`
- `docs/stage_artifacts/etapa_6d_bearing_ablation/`
