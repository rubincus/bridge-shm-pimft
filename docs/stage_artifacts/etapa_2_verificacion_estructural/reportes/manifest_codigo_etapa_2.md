# Manifiesto de codigo: Etapa 2 Verificacion Estructural

Fecha: 2026-06-25

Este entregable contiene el codigo fuente actualizado para reproducir la
verificacion estructural ampliada de Etapa 2.

## Codigo principal

- `bridge_pinns/config.py`
- `bridge_pinns/opensees_model.py`
- `bridge_pinns/scenarios.py`
- `bridge_pinns/rom_pinn.py`
- `bridge_pinns/verification.py`
- `bridge_pinns/__init__.py`
- `run_bridge_pinns_pipeline.py`
- `verificar_entorno.py`
- `requirements-opensees-pytorch.txt`
- `README.md`

## Scripts complementarios incluidos

- `puente_atirantado_dinamico.py`
- `experimentos_optimizacion.py`
- `ejemplo_evaluacion_optimizador.py`
- `analisis_codigo_original.md`

## Reportes incluidos

- `reporte_etapa_2_verificacion_estructural.md`
- `verification_report.md`
- `verification_report.json`
- `component_benchmarks.csv`
- `mesh_convergence.csv`
- `modal_convergence.csv`
- `mode_classification.csv`
- `cable_forces.csv`
- `quantity_ledger.csv`

## Comando principal

```powershell
.\.venv\Scripts\python.exe .\run_bridge_pinns_pipeline.py verify-stage2 --steps 7 --output-dir resultados_pinns\verification_stage2
```

## Exclusiones

- `.venv/`
- `__pycache__/`
- datasets generados `.npz`;
- resultados pesados de optimizacion;
- caches locales.

