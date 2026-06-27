# Data policy

This repository is designed to be Git-friendly.

## Included

- Source code.
- Manuscript source and compiled PDF.
- Generated figures and LaTeX tables.
- Lightweight result summaries: CSV, JSON, Markdown and PNG.
- Stage reports and manifests.

## Excluded

- Raw Z24 arrays: `inputs.npy`, `labels.npy`.
- Generated feature arrays: `.npy`, `.npz`.
- Model checkpoints: `.pt`, `.pth`, `.ckpt`.
- ZIP packages and temporary output directories.

The external Z24 stage can download processed arrays when it is run. Generated
arrays should stay outside Git or be archived separately with a persistent data
record.
