# Bridge SHM PI-MF-T benchmark

This repository contains the code, article assets, stage documentation and
lightweight result summaries for an observability-guided multi-fidelity
workflow for inverse damage identification in a cable-stayed bridge benchmark.

The core contribution is a reproducible OpenSeesPy/PyTorch pipeline that
connects structural modelling, verification, virtual sensing, multi-fidelity
simulation, inverse PINN/Transformer models, statistical baselines and a limited
external Z24 dynamic-data assimilation audit.

## Repository layout

```text
.
|-- scripts/
|   |-- run_bridge_pinns_pipeline.py     # command-line entry point
|   |-- generate_article_assets.py       # figures/tables for the manuscript
|   `-- bridge_pinns/                    # structural and ML modules
|-- article/
|   |-- bridge_inverse_transformer_article.tex
|   |-- bridge_inverse_transformer_article.pdf
|   |-- cas-refs.bib
|   |-- figures/
|   `-- tables/
|-- results/                             # lightweight final CSV/JSON/PNG outputs
|-- docs/
|   |-- stages/                          # README by research stage
|   `-- stage_artifacts/                 # archived lightweight reports by stage
`-- legacy/
    `-- optimization_bridge/             # first parametric bridge optimizer code
```

Large raw arrays, checkpoints and packaged ZIP files are intentionally excluded
from Git. The Stage-9 Z24 code can download the processed Z24 arrays when it is
run.

## Installation

Create a clean Python environment and install the dependencies:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

GPU use is automatic for the PyTorch stages when `torch.cuda.is_available()` is
true. CPU execution is supported but slower for the neural stages.

## Quick smoke tests

From the repository root:

```powershell
python .\scripts\run_bridge_pinns_pipeline.py scenario --output-dir .\outputs\smoke_scenario --steps 9
python .\scripts\run_bridge_pinns_pipeline.py verify-stage2 --output-dir .\outputs\verification_smoke
```

The first command runs one moving-load scenario. The second runs the structural
verification suite and writes CSV/JSON reports.

## Main pipeline

The main entry point is:

```powershell
python .\scripts\run_bridge_pinns_pipeline.py --help
```

Important subcommands include:

- `scenario`: one parametric moving-load simulation.
- `dataset`: scenario sampling and dataset generation.
- `verify-stage2`: structural verification suite.
- `pilot-stage3`: controlled pilot dataset and ROM/PINN check.
- `identifiability-stage4` and `compare-sensors-stage4`: sensor sensitivity and identifiability.
- `stage5-physics` and `stage5b-compare`: improved physics and HF alternatives.
- `stage6-inverse`, `stage6b-robust`, `stage6c-pairwise`, `stage6d-bearing`: inverse multi-fidelity/PINN iterations.
- `stage7-stats`: baselines, ablations and paired statistics.
- `stage8-hybrid`: PI-MF-T late-fusion physics-informed Transformer.
- `stage9-z24`: external Z24 dynamic-data assimilation audit.

## Stage documentation

The stage READMEs are in `docs/stages/`:

- `stage_01_base_reproducible_mf.md`
- `stage_02_structural_verification.md`
- `stage_03_controlled_pilot.md`
- `stage_04_sensitivity_identifiability.md`
- `stage_05_physics_upgrade.md`
- `stage_06_inverse_multifidelity.md`
- `stage_07_baselines_statistics.md`
- `stage_08_physics_transformer.md`
- `stage_09_manuscript_z24_audit.md`

Each file explains the purpose, main code, outputs, checks and archived
artifacts for that stage.

## Manuscript

The Engineering Structures style manuscript is under `article/`. To compile:

```powershell
cd article
.\compile_article.ps1
```

If PowerShell execution policy blocks the script, run the commands in
`compile_article.ps1` manually or use an installed MiKTeX/TeX Live `pdflatex`
and `bibtex`.

## Data policy

Git includes only lightweight, auditable outputs: CSV summaries, JSON manifests,
Markdown reports and figures. Files such as `.npy`, `.npz`, model checkpoints
and ZIP packages are ignored. Re-run the pipeline to regenerate them.

## Authors

- Jose Garcia, Pontificia Universidad Catolica de Valparaiso
- Luis Rojas, Pontificia Universidad Catolica de Valparaiso
- David Martinez-Munoz, Universitat Politecnica de Valencia

Correspondence: `damarmu1@cam.upv.es`

## License

No license has been selected yet. Add a `LICENSE` file before making the
repository public.
