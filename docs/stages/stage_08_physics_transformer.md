# Stage 8 - PI-MF-T physics-informed Transformer

## Purpose

Evaluate the final task-decoupled PI-MF-T model and the late-fusion strategy.

## Main code

- `scripts/bridge_pinns/stage8.py`

## Typical command

```powershell
python .\scripts\run_bridge_pinns_pipeline.py stage8-hybrid --output-dir .\outputs\stage8_hybrid --runs 30
```

## Model definition

PI-MF-T is a weakly physics-informed late-fusion multi-fidelity Transformer.
The supervised Transformer branch handles damage localization and severity,
while the physics-guided branch handles POD deck-response reconstruction and
nuisance variables.

## Key audits

- Balanced held-out evaluation.
- Damage-increment reconstruction versus the trivial intact predictor.
- Noisy intact-reference audit.
- HF-anchor ablation.
- Comparison against no-physics and hard PI-MF-T variants.

## Archived artifacts

- `docs/stage_artifacts/etapa_8_transformer_fisico/`
- `results/stage8_balanced_clean/`
- `results/stage8_noisy_reference_audit/`
