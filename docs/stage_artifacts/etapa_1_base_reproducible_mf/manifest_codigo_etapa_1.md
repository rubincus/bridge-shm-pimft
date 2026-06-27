# Manifiesto de codigo: Etapa 1 Base Reproducible MF

Fecha: 2026-06-25

Este entregable contiene el codigo fuente minimo para reproducir la Etapa 1.
No incluye el entorno virtual `.venv`, datasets grandes ni caches Python.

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

## Modelos y scripts complementarios incluidos

- `puente_atirantado_dinamico.py`
- `experimentos_optimizacion.py`
- `ejemplo_evaluacion_optimizador.py`
- `analisis_codigo_original.md`

## Reportes incluidos

- `reporte_etapa_1_base_reproducible_mf.md`
- `verification_report.md`
- `verification_report.json`

## Comando principal

```powershell
.\.venv\Scripts\python.exe .\run_bridge_pinns_pipeline.py verify --steps 7 --output-dir resultados_pinns\verification
```

## Exclusiones

- `.venv/`
- `__pycache__/`
- datasets generados `.npz` salvo reportes pequenos;
- resultados pesados de experimentos;
- caches locales.

