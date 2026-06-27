# Stage 3 - Controlled experimental pilot

## Purpose

Run a small but complete campaign to test the full data-generation and
learning loop before scaling the inverse problem.

## Main code

- `scripts/bridge_pinns/pilot.py`
- `scripts/bridge_pinns/rom_pinn.py`
- `scripts/bridge_pinns/scenarios.py`

## Typical command

```powershell
python .\scripts\run_bridge_pinns_pipeline.py pilot-stage3 --output-dir .\outputs\stage3_pilot --n 96 --vehicle-positions 21
```

## Experimental design

- 64-128 scenarios.
- D0-D7 classes balanced.
- 21 vehicle positions.
- Three lanes.
- Temperature variation.
- Sparse sensors, active noise and dropout.
- Split by complete scenario: train, validation, test and held-out.

## Outputs

Pilot reports include reconstruction error, damage error and false-positive
rates. The goal is not final performance; it is evidence that the pipeline
works end to end.

## Archived artifacts

See `docs/stage_artifacts/etapa_3_piloto_experimental_controlado/`.
