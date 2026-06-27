# Reporte Etapa 1: Base Reproducible MF

Fecha de cierre tecnico: 2026-06-25

Proyecto: puente atirantado dificil para experimentos OpenSees/PyTorch.

## 1. Objetivo

Construir una base reproducible de fidelidad media (MF) para iniciar los
experimentos del documento `engineering_structures_bridge_pinns.pdf`.

La meta de esta etapa es que cualquier corrida produzca:

- archivos de salida reproducibles;
- manifiesto de escenarios;
- metricas verificables;
- semillas registradas;
- reporte estructural automatico;
- codigo modular para extender hacia verificacion avanzada, PINNs inversas y
  alta fidelidad.

## 2. Alcance de la etapa

La Etapa 1 cubre un modelo 3D MF en OpenSeesPy, no un modelo HF final. El
modelo actual es adecuado como base experimental inicial, con advertencias
tecnicas documentadas.

Entregables cubiertos:

| Entregable | Estado | Evidencia |
|---|---:|---|
| Modelo 3D MF estable del puente | OK | `bridge_pinns/opensees_model.py` |
| Escenarios D0-D7 | OK | `bridge_pinns/scenarios.py` |
| Trafico movil por ejes y carriles | OK | `run_bridge_pinns_pipeline.py scenario` |
| Temperatura | Parcial | activa en cables via pretensado equivalente |
| Ruido y dropout | OK | generacion de sensores con SNR y dropout |
| Sensores virtuales | OK | desplazamiento, aceleracion aproximada, fuerzas de cables |
| Generacion de dataset | OK | `.npz`, `manifest.csv`, `metadata.json` |
| Entrenamiento ROM/PINN basico | OK | `bridge_pinns/rom_pinn.py` |
| Verificacion estructural automatica | OK con advertencias | `run_bridge_pinns_pipeline.py verify` |
| Semillas y reproducibilidad | OK | `seed` en escenarios y entrenamiento |

Dictamen: Etapa 1 aprobada con observaciones tecnicas.

## 3. Arquitectura modular implementada

La base quedo separada en los siguientes modulos:

- `bridge_pinns/config.py`: materiales, secciones, vehiculo, escenarios,
  sensores y configuracion geometrica.
- `bridge_pinns/opensees_model.py`: construccion del modelo 3D MF en OpenSees,
  cargas, masas, prestensado equivalente, trafico movil, sensores y respuestas.
- `bridge_pinns/scenarios.py`: muestreo Latin Hypercube, clases D0-D7 y
  escritura de datasets reproducibles.
- `bridge_pinns/rom_pinn.py`: base POD y red PyTorch reducida para sensado
  virtual.
- `bridge_pinns/verification.py`: suite de verificacion estructural de Etapa 1.
- `run_bridge_pinns_pipeline.py`: interfaz CLI para escenario, dataset,
  entrenamiento y verificacion.

## 4. Validaciones estructurales agregadas

La verificacion estructural de Etapa 1 contiene nueve pruebas:

1. Benchmarks cerrados de componentes OpenSees:
   viga en voladizo, tirante axial y apoyo elastico.
2. Inventario de modelo:
   nodos, elementos, apoyos y 36 tirantes.
3. Balance peso propio-reacciones:
   comparacion entre ledger de cargas permanentes y reacciones globales.
4. Simetria de estado de servicio:
   respuesta izquierda/derecha bajo cargas permanentes simetricas.
5. Sanidad modal:
   frecuencias positivas, finitas, ordenadas y plausibles.
6. Respuesta axial de tirantes:
   fuerzas finitas y escala de pretensado documentada.
7. Linealidad de trafico movil:
   respuesta incremental casi lineal al duplicar la escala de carga.
8. Activacion termica:
   chequeo de respuesta ante temperatura.
9. Contrato del muestreador:
   cobertura D0-D7 y rangos de factores experimentales.

## 5. Resultado de la verificacion

Comando ejecutado:

```powershell
.\.venv\Scripts\python.exe .\run_bridge_pinns_pipeline.py verify --steps 7 --output-dir resultados_pinns\verification
```

Resultado:

```text
overall_status: WARN
PASS: 7
WARN: 2
FAIL: 0
```

Metricas principales:

| Prueba | Resultado | Metrica |
|---|---:|---:|
| Benchmarks analiticos | PASS | error maximo relativo 2.19e-16 |
| Inventario del modelo | PASS | 149 nodos nombrados, 145 unicos, 226 elementos, 36 cables |
| Balance peso-reaccion | PASS | error relativo vertical 3.38e-16 |
| Simetria de servicio | PASS | error relativo L/R 1.46e-16 |
| Sanidad modal | PASS | primera frecuencia 0.8665 Hz |
| Respuesta axial de cables | WARN | mediana abs fuerza / pretensado nominal 0.142 |
| Linealidad trafico movil | PASS | error de linealidad 5.13e-05 |
| Activacion termica | WARN | temperatura de tablero/pilono aun no activa |
| Muestreador D0-D7 | PASS | 8 clases cubiertas |

Ledger de peso propio utilizado en la verificacion:

| Componente | Peso kN |
|---|---:|
| Tablero longitudinal | 73600.0 |
| No estructural tablero | 16800.0 |
| Transversales tablero | 16072.0 |
| Pilonos verticales | 60000.0 |
| Travesanos pilonos | 4252.5 |
| Tirantes | 1615.3 |
| Total | 172339.8 |

## 6. Advertencias tecnicas vigentes

La Etapa 1 no debe presentarse como modelo HF definitivo. Las advertencias
activas son:

1. Pretensado de tirantes simplificado.
   Actualmente se aplica como cargas nodales equivalentes. Para etapas
   posteriores debe migrar a longitud no deformada, deformacion inicial,
   tension-only y form-finding.

2. Temperatura de tablero y pilonos parcial.
   La temperatura de cables afecta el prestensado equivalente. Aun falta
   implementar expansion uniforme/gradiente termico en tablero y pilonos.

Estas advertencias no bloquean la Etapa 1 porque estan explicitamente
registradas y la base MF sigue siendo apta para pruebas reproducibles.

## 7. Comandos reproducibles

Verificar entorno:

```powershell
.\.venv\Scripts\python.exe .\verificar_entorno.py
```

Correr un escenario:

```powershell
.\.venv\Scripts\python.exe .\run_bridge_pinns_pipeline.py scenario --steps 11 --no-noise
```

Generar dataset:

```powershell
.\.venv\Scripts\python.exe .\run_bridge_pinns_pipeline.py dataset --n 32 --steps 21 --output-dir resultados_pinns\dataset
```

Entrenar ROM/PINN basico:

```powershell
.\.venv\Scripts\python.exe .\run_bridge_pinns_pipeline.py train-pinn --dataset-dir resultados_pinns\dataset --rank 6 --epochs 100
```

Verificacion estructural:

```powershell
.\.venv\Scripts\python.exe .\run_bridge_pinns_pipeline.py verify --steps 7 --output-dir resultados_pinns\verification
```

## 8. Criterio de cierre

La Etapa 1 se considera cerrada si se cumple:

- el modelo construye sin errores;
- `verify` no produce fallos (`FAIL = 0`);
- los reportes `verification_report.json` y `verification_report.md` se generan;
- escenario, dataset y entrenamiento basico tienen comandos reproducibles;
- las limitaciones fisicas se documentan como advertencias y no se ocultan.

Estado actual:

```text
Etapa 1 cerrada como base MF reproducible.
Estado: OK con advertencias tecnicas.
```

## 9. Siguiente etapa recomendada

La Etapa 2 debe enfocarse en verificacion estructural mas rigurosa:

- temperatura uniforme y gradiente en tablero/pilon;
- tension-only y pretensado por longitud no deformada;
- form-finding inicial;
- convergencia de malla;
- clasificacion modal y MAC;
- sensibilidad de sensores frente a parametros de dano;
- reporte de no convergencia por escenario.

