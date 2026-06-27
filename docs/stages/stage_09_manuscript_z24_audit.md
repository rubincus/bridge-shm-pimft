# Stage 9 - Manuscript audit and Z24 dynamic-data check

## Purpose

Prepare the article for submission and add an external experimental audit using
processed Z24 acceleration records.

## Main code

- `scripts/bridge_pinns/stage9_z24.py`
- `scripts/generate_article_assets.py`
- `article/bridge_inverse_transformer_article.tex`

## Typical command

```powershell
python .\scripts\run_bridge_pinns_pipeline.py stage9-z24 --output-dir .\outputs\stage9_z24 --n-runs 10 --split-scheme segment
```

The Z24 script downloads processed arrays from HuggingFace if they are not
available locally. Those arrays are intentionally ignored by Git.

## Interpretation

Z24 is not a cable-stayed bridge, so this stage does not validate cable area
loss, prestress loss or the physical damage parameters of the main benchmark.
It tests a narrower question: whether the workflow can process measured
dynamic acceleration data when the healthy reference is a statistical bank of
measured healthy records rather than an exact intact vector.

## Result summary

On the segment-held-out Z24 check, PI-MF-T-lite improved binary damage F1 and
hidden-sensor dynamic-feature reconstruction. The supervised Transformer still
retained lower healthy false positives and higher scenario macro-F1, so the
claim is limited to damage/no-damage assimilation and hidden-feature
reconstruction.

## Archived artifacts

- `docs/stage_artifacts/etapa_9_revision_observaciones/`
- `docs/stage_artifacts/etapa_9_z24_experimental/`
- `results/stage9_z24_segment/`
