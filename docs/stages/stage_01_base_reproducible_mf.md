# Stage 1 - Reproducible MF base

## Purpose

Build the first reproducible medium-fidelity (MF) OpenSeesPy bridge model and
ensure that every run writes outputs, manifests, metrics and a fixed random
seed.

## Main code

- `scripts/bridge_pinns/config.py`
- `scripts/bridge_pinns/opensees_model.py`
- `scripts/bridge_pinns/scenarios.py`
- `scripts/run_bridge_pinns_pipeline.py`

## Typical commands

```powershell
python .\scripts\run_bridge_pinns_pipeline.py scenario --output-dir .\outputs\stage1_scenario --steps 21
python .\scripts\run_bridge_pinns_pipeline.py dataset --output-dir .\outputs\stage1_dataset --n 16 --steps 21
python .\scripts\run_bridge_pinns_pipeline.py verify --output-dir .\outputs\stage1_verify
```

## Implemented capabilities

- 3D cable-stayed bridge model.
- D0-D7 damage scenario representation.
- Quasi-static moving traffic positions and lanes.
- Temperature variables, noise and dropout.
- Virtual sensors and seed-controlled outputs.

## Archived artifacts

See `docs/stage_artifacts/etapa_1_base_reproducible_mf/`.

## Engineering note

Stage 1 is not the final verification layer. It is the reproducibility layer:
same configuration plus same seed should produce traceable files.
