# Stage 2 - Structural verification

## Purpose

Demonstrate that the structural model is credible before using it to generate
machine-learning data.

## Main code

- `scripts/bridge_pinns/verification.py`
- `scripts/bridge_pinns/opensees_model.py`
- `scripts/run_bridge_pinns_pipeline.py`

## Typical command

```powershell
python .\scripts\run_bridge_pinns_pipeline.py verify-stage2 --output-dir .\outputs\verification
```

## Checks

- Permanent-load equilibrium and reaction balance.
- Symmetry checks.
- Analytical component cases: beam, column, tie and support.
- Mesh convergence and modal convergence.
- Vertical/lateral/torsional mode classification.
- Stay-force checks.
- Unit, mass, cost and carbon balance.

## Outputs

The verification suite writes CSV and JSON summaries with pass/fail flags and
tolerances. The consolidated article table is in `article/tables/tab02_verification.tex`.

## Archived artifacts

See `docs/stage_artifacts/etapa_2_verificacion_estructural/`.
