# Reporte Etapa 2: Verificacion Estructural

Fecha de cierre tecnico: 2026-06-25

Proyecto: puente atirantado dificil para experimentos OpenSees/PyTorch.

## 1. Objetivo

Demostrar que el modelo estructural MF no esta produciendo respuestas
arbitrarias antes de usarlo para IA, generacion masiva de datos o inferencia
inversa.

La etapa verifica:

- equilibrio peso-reaccion;
- simetria estructural;
- benchmarks analiticos de viga, columna, tirante y apoyo;
- convergencia de malla;
- convergencia modal;
- clasificacion modal vertical, lateral y torsional;
- consistencia de fuerzas en tirantes;
- balance de unidades, masa, costo y carbono proxy.

## 2. Cambios implementados

Se agrego una suite ampliada en:

- `bridge_pinns/verification.py`
- `run_bridge_pinns_pipeline.py`

Tambien se corrigio una dependencia del mallado en:

- `bridge_pinns/config.py`
- `bridge_pinns/opensees_model.py`

La correccion clave fue convertir las vigas transversales del tablero en una
representacion distribuida con espaciamiento de referencia. Antes, al refinar
la malla, el numero de transversales aumentaba y cambiaba artificialmente la
masa, el peso y la rigidez transversal. Ahora la malla de 20 m, 10 m y 5 m
representa el mismo puente global.

## 3. Comando de verificacion

```powershell
.\.venv\Scripts\python.exe .\run_bridge_pinns_pipeline.py verify-stage2 --steps 7 --output-dir resultados_pinns\verification_stage2
```

## 4. Resultado general

```text
overall_status: WARN
PASS: 8
WARN: 2
FAIL: 0
```

Dictamen:

```text
Etapa 2 implementada y ejecutada sin fallos.
El modelo MF es apto para experimentos controlados, con advertencias tecnicas
activas sobre peso/seccion y pretensado equivalente de tirantes.
```

## 5. Matriz de verificacion

| Verificacion | Estado | Criterio / metrica |
|---|---:|---|
| Benchmarks analiticos | PASS | error maximo relativo 2.19e-16 |
| Inventario topologico | PASS | 149 nodos nombrados, 145 nodos unicos, 226 elementos, 36 cables |
| Equilibrio peso-reaccion | PASS | error relativo vertical 1.69e-16 |
| Simetria de servicio | PASS | error relativo L/R 2.19e-16 |
| Balance masa/costo/carbono | WARN | masa balanceada, secciones con diferencia peso-density max 23.37% |
| Convergencia de malla | PASS | error 10 m a 5 m en flecha: 0.214% |
| Convergencia modal | PASS | error maximo 10 m a 5 m: 0.609% |
| Clasificacion modal | PASS | modos verticales, laterales y torsionales presentes |
| Fuerzas en tirantes | WARN | simetria y limite OK; escala de pretensado equivalente baja |
| Linealidad de trafico y contrato de salida | PASS | error de linealidad 5.13e-05 |

## 6. Benchmarks analiticos

Casos cerrados ejecutados:

- viga en voladizo: flecha de punta;
- columna: acortamiento axial;
- tirante/truss: extension axial;
- apoyo elastico: desplazamiento fuerza/rigidez.

Todos pasaron con error numerico practicamente nulo.

Archivo: `component_benchmarks.csv`.

## 7. Equilibrio y masa

Ledger de peso propio:

| Componente | Peso kN |
|---|---:|
| Tablero longitudinal | 73600.0 |
| No estructural tablero | 16800.0 |
| Transversales tablero | 15680.0 |
| Pilonos verticales | 60000.0 |
| Travesanos pilonos | 4252.5 |
| Tirantes | 1615.3 |
| Total | 171947.8 |

La suma de reacciones verticales coincide con el ledger total.

La masa nodal tambien coincide:

```text
peso desde masa nodal: 171947.8 kN
peso desde ledger:     171947.8 kN
error relativo:        6.77e-16
```

Advertencia:

La masa esta balanceada, pero algunas propiedades de seccion no se derivan
exactamente como `area * peso especifico`. El mayor desacople es 23.37%. Esto
debe resolverse en una etapa posterior con secciones fisicas de tablero,
idealmente cajon mixto o grillage calibrado desde una seccion real.

Archivo: `quantity_ledger.csv`.

## 8. Convergencia de malla

Se evaluaron tres discretizaciones del mismo puente:

| Paso malla | Nodos unicos | Elementos | Peso total kN | Flecha centro m | f1 Hz |
|---:|---:|---:|---:|---:|---:|
| 20 m | 85 | 146 | 171947.8 | -0.048309 | 0.866452 |
| 10 m | 145 | 226 | 171947.8 | -0.047890 | 0.866474 |
| 5 m | 265 | 386 | 171947.8 | -0.047787 | 0.866463 |

Resultados:

- error flecha 20 m a 10 m: 0.874%;
- error flecha 10 m a 5 m: 0.214%;
- variacion de peso total: 0.0%.

Archivo: `mesh_convergence.csv`.

## 9. Convergencia modal

Se compararon las primeras seis frecuencias entre malla base de 10 m y malla
fina de 5 m.

Error maximo relativo: 0.609%.

La primera frecuencia cambio solo 1.24e-05 relativo, por lo que la frecuencia
fundamental queda estable para el nivel MF.

Archivo: `modal_convergence.csv`.

## 10. Clasificacion modal

La clasificacion usa participacion de desplazamientos modales del tablero:

- `uz`: vertical;
- `uy`: lateral;
- diferencia `uz_R - uz_L`: torsional;
- `ux`: longitudinal.

Familias detectadas en los primeros 10 modos:

- vertical;
- lateral;
- torsional.

Primeros modos relevantes:

| Modo | Frecuencia Hz | Clasificacion |
|---:|---:|---|
| 1 | 0.8665 | vertical |
| 2 | 0.9139 | lateral |
| 3 | 0.9803 | lateral |
| 4 | 1.2323 | vertical |
| 7 | 2.3572 | torsional |
| 8 | 2.3854 | torsional |

Archivo: `mode_classification.csv`.

## 11. Tirantes

Chequeos ejecutados:

- extraccion finita de fuerzas en los 36 tirantes;
- simetria izquierda/derecha para pares equivalentes;
- limite de servicio contra capacidad nominal;
- deteccion de tirantes con fuerza muy baja;
- advertencia de escala respecto al pretensado nominal.

Resultados:

```text
max error par L/R:                  0.0
max |N| / capacidad nominal:        0.0566
min |N| / pretensado objetivo:      0.0137
mediana |N| / pretensado objetivo:  0.1424
```

Advertencia:

El modelo pasa simetria y limite de tension, pero el esquema de pretensado
equivalente produce fuerzas menores que la escala nominal. Esto confirma que
la siguiente mejora estructural debe ser pretensado por longitud no deformada,
tension-only y form-finding.

Archivo: `cable_forces.csv`.

## 12. Archivos generados

La carpeta `verification_stage2` contiene:

- `verification_report.json`
- `verification_report.md`
- `component_benchmarks.csv`
- `mesh_convergence.csv`
- `modal_convergence.csv`
- `mode_classification.csv`
- `cable_forces.csv`
- `quantity_ledger.csv`

## 13. Criterio de cierre

La Etapa 2 queda aceptada si:

- no hay `FAIL`;
- equilibrio peso-reaccion pasa;
- simetria pasa;
- benchmarks analiticos pasan;
- malla y modos muestran convergencia;
- los modos vertical/lateral/torsional estan identificados;
- fuerzas de tirantes son finitas, simetricas y bajo limites de servicio;
- masa/costo/carbono tienen ledger trazable;
- advertencias tecnicas quedan documentadas.

Estado:

```text
Etapa 2 cerrada como verificacion estructural MF automatizada.
Estado: OK con advertencias tecnicas.
```

## 14. Proximo paso recomendado

La Etapa 3 puede iniciar una campana piloto experimental con confianza
razonable en la base MF:

- 64 a 128 escenarios;
- D0-D7 balanceado;
- 21 posiciones de vehiculo;
- train/val/test/blind split por escenario completo;
- metricas de reconstruccion, dano y falsos positivos.

Antes de cerrar una version publicable HF, deben resolverse:

- temperatura de tablero/pilon;
- pretensado por longitud no deformada;
- cable tension-only/catenaria o sag-calibrated;
- form-finding y etapas constructivas;
- secciones fisicas calibradas.

