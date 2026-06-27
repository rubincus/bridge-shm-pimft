param(
    [string]$MainTex = "bridge_inverse_transformer_article.tex"
)

$ErrorActionPreference = "Stop"

$scriptDir = Split-Path -Parent $MyInvocation.MyCommand.Path
Set-Location $scriptDir

$miktexBin = "C:\Users\Admin\AppData\Local\Programs\MiKTeX\miktex\bin\x64"
$pdflatex = Get-Command pdflatex -ErrorAction SilentlyContinue
$bibtex = Get-Command bibtex -ErrorAction SilentlyContinue

if (-not $pdflatex -and (Test-Path (Join-Path $miktexBin "pdflatex.exe"))) {
    $pdflatex = Join-Path $miktexBin "pdflatex.exe"
}
if (-not $bibtex -and (Test-Path (Join-Path $miktexBin "bibtex.exe"))) {
    $bibtex = Join-Path $miktexBin "bibtex.exe"
}

if (-not $pdflatex) {
    throw "pdflatex was not found. Install MiKTeX or TeX Live, or add pdflatex to PATH."
}
if (-not $bibtex) {
    throw "bibtex was not found. Install MiKTeX or TeX Live, or add bibtex to PATH."
}

$job = [System.IO.Path]::GetFileNameWithoutExtension($MainTex)

& $pdflatex -interaction=nonstopmode -halt-on-error $MainTex
& $bibtex $job
& $pdflatex -interaction=nonstopmode -halt-on-error $MainTex
& $pdflatex -interaction=nonstopmode -halt-on-error $MainTex

Write-Host "Compiled $job.pdf"
