# Stage 7 - Baselines, ablations and statistics

## Purpose

Demonstrate that model differences are not accidental by comparing against
strong baselines and ablations over paired random runs.

## Main code

- `scripts/bridge_pinns/stage7.py`

## Typical command

```powershell
python .\scripts\run_bridge_pinns_pipeline.py stage7-stats --output-dir .\outputs\stage7_stats --runs 30
```

## Compared methods

- FE updating.
- Ensemble Kalman filtering.
- MLP, LSTM and supervised Transformer.
- POD plus Gaussian process.
- Full PINN / MF-PINN variants.
- Ablations without physics, HF anchors, temperature head or cable sensors.

## Statistical outputs

- Mean metrics over paired seeds.
- 95% confidence intervals.
- Paired t-tests and Wilcoxon tests.
- Runtime summaries.
- Held-out numerical evaluation.

## Archived artifacts

See `docs/stage_artifacts/etapa_7_baselines_ablaciones_estadistica/`.

The consolidated final result summaries are also in `results/stage7_balanced_clean/`.
