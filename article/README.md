# Article

This folder contains the Engineering Structures manuscript and assets.

## Main files

- `bridge_inverse_transformer_article.tex`: manuscript source.
- `bridge_inverse_transformer_article.pdf`: compiled manuscript.
- `cas-refs.bib`: bibliography.
- `figures/`: generated manuscript figures.
- `tables/`: generated LaTeX tables.

## Compile

```powershell
.\compile_article.ps1
```

If PowerShell execution policy blocks the script, run `pdflatex`, `bibtex`,
`pdflatex`, `pdflatex` manually from this folder.
