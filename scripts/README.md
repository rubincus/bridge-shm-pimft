# Scripts

This folder contains the executable research code.

## Entry points

- `run_bridge_pinns_pipeline.py`: command-line driver for the structural,
  dataset, verification, inverse-learning and Z24 stages.
- `generate_article_assets.py`: regenerates manuscript figures and LaTeX
  tables from lightweight result files.

## Package

`bridge_pinns/` contains the reusable modules:

- `config.py`: geometry, material, damage and sensor configuration.
- `opensees_model.py`: 3D OpenSeesPy bridge model and moving-load response.
- `verification.py`: structural verification checks.
- `identifiability.py`: sensitivity and sensor-observability analysis.
- `pilot.py`, `rom_pinn.py`: controlled pilot and reduced PINN utilities.
- `stage5.py` to `stage9_z24.py`: research-stage implementations.

Run:

```powershell
python .\scripts\run_bridge_pinns_pipeline.py --help
```
