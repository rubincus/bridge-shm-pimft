# Stage 5 - Physics upgrade and HF alternatives

## Purpose

Increase structural fidelity after the pilot and identifiability stages.

## Main code

- `scripts/bridge_pinns/stage5.py`
- `scripts/bridge_pinns/stage5b.py`
- `scripts/bridge_pinns/config.py`
- `scripts/bridge_pinns/opensees_model.py`

## Typical commands

```powershell
python .\scripts\run_bridge_pinns_pipeline.py stage5-physics --output-dir .\outputs\stage5_physics
python .\scripts\run_bridge_pinns_pipeline.py stage5b-compare --output-dir .\outputs\stage5b_compare
```

## Implemented upgrades

- LF/MF/HF model hierarchy.
- Stay tension-only approximation.
- Sag/Ernst or catenary-inspired cable correction.
- More physical prestress representation.
- Form-finding-oriented checks.
- Selective HF anchors for critical cases.
- More realistic support/foundation variants.

## Stage 5B

Stage 5B compares physics alternatives rather than assuming one HF model is
best. This is where the final HF anchor strategy was selected.

## Archived artifacts

- `docs/stage_artifacts/etapa_5_mejora_fisica_modelo/`
- `docs/stage_artifacts/etapa_5b_comparacion_configuraciones_fisicas/`
