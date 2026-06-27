# Puente dificil propuesto

Este subproyecto contiene un puente distinto al SCCB original: un puente
atirantado de 400 m con dos pilonos, tablero continuo y tirantes pretensados.

## Archivos

- `puente_atirantado_dinamico.py`: calculador principal.
- `bridge_pinns/`: plataforma OpenSees/PyTorch para gemelo digital, escenarios,
  sensores virtuales y PINN reducido.
- `run_bridge_pinns_pipeline.py`: CLI para correr escenarios, datasets y
  entrenamiento PINN/ROM.
- `experimentos_optimizacion.py`: campanas experimentales tipo paper.
- `ejemplo_evaluacion_optimizador.py`: ejemplo minimo de conexion a un optimizador.
- `analisis_codigo_original.md`: diagnostico tecnico del codigo SCCB original.
- `resultados/resultados_puente_atirantado.json`: resumen de la corrida.
- `resultados/envolvente_tablero.csv`: envolvente de desplazamientos nodales.
- `resultados/envolvente_elementos_tablero.csv`: envolvente de momento y
  cortante por elemento de tablero.

## Ejecucion

### Entorno OpenSeesPy/PyTorch

El entorno virtual local esta en `.venv`.

Activar en PowerShell:

```powershell
.\.venv\Scripts\Activate.ps1
```

Usar sin activar:

```powershell
.\.venv\Scripts\python.exe .\verificar_entorno.py
```

Recrear dependencias:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r .\requirements-opensees-pytorch.txt
```

Paquetes principales instalados:

- `openseespy`
- `torch`, `torchvision`, `torchaudio` CPU
- `numpy`, `scipy`, `pandas`, `matplotlib`, `scikit-learn`

### Plataforma OpenSees/PINN

Un escenario de trafico movil sobre el modelo espacial 3D:

```powershell
.\.venv\Scripts\python.exe .\run_bridge_pinns_pipeline.py scenario --steps 11 --no-noise
```

Generar dataset con escenarios de trafico, temperatura, ruido y clases de dano:

```powershell
.\.venv\Scripts\python.exe .\run_bridge_pinns_pipeline.py dataset --n 32 --steps 21 --output-dir resultados_pinns\dataset
```

Entrenar baseline ROM/PINN en PyTorch:

```powershell
.\.venv\Scripts\python.exe .\run_bridge_pinns_pipeline.py train-pinn --dataset-dir resultados_pinns\dataset --rank 6 --epochs 100
```

Verificacion estructural de Etapa 1:

```powershell
.\.venv\Scripts\python.exe .\run_bridge_pinns_pipeline.py verify --steps 7 --output-dir resultados_pinns\verification
```

Verificacion estructural ampliada de Etapa 2:

```powershell
.\.venv\Scripts\python.exe .\run_bridge_pinns_pipeline.py verify-stage2 --steps 7 --output-dir resultados_pinns\verification_stage2
```

Piloto experimental controlado de Etapa 3:

```powershell
.\.venv\Scripts\python.exe .\run_bridge_pinns_pipeline.py pilot-stage3 --n 64 --steps 21 --epochs 60 --output-dir resultados_pinns\pilot_stage3
```

Sensibilidad e identificabilidad de Etapa 4:

```powershell
.\.venv\Scripts\python.exe .\run_bridge_pinns_pipeline.py identifiability-stage4 --steps 21 --output-dir resultados_pinns\identifiability_stage4
```

Comparacion de tres alternativas de sensores para Etapa 4:

```powershell
.\.venv\Scripts\python.exe .\run_bridge_pinns_pipeline.py compare-sensors-stage4 --steps 21 --output-dir resultados_pinns\identifiability_stage4_alternatives
```

El comando genera:

- `verification_report.json`: reporte reproducible con metricas y tolerancias.
- `verification_report.md`: resumen legible para auditoria tecnica.
- `component_benchmarks.csv`: viga, columna, tirante y apoyo contra soluciones cerradas.
- `mesh_convergence.csv`: convergencia 20 m, 10 m y 5 m.
- `modal_convergence.csv`: convergencia de las primeras frecuencias.
- `mode_classification.csv`: clasificacion vertical, lateral y torsional.
- `cable_forces.csv`: pares de tirantes y limites de servicio.
- `quantity_ledger.csv`: masa, costo y carbono proxy por componente.

Las pruebas actuales verifican:

- benchmarks cerrados de viga en voladizo, tirante axial y apoyo elastico;
- inventario de nodos, elementos, apoyos y 36 tirantes;
- balance peso propio-reacciones con ledger auditable;
- simetria bajo cargas permanentes;
- frecuencias modales positivas y plausibles;
- fuerzas axiales de tirantes y escala de pretensado;
- linealidad de carga movil y contrato de salida del dataset;
- activacion termica;
- cobertura D0-D7 y rangos del muestreador de escenarios.

La verificacion de Etapa 2 agrega:

- columna axial como benchmark cerrado;
- balance de masa nodal contra peso propio;
- ledger de costo y carbono proxy;
- convergencia de malla;
- convergencia modal;
- clasificacion de modos verticales, laterales y torsionales;
- consistencia de fuerzas en pares de tirantes y limites de servicio.

La campana piloto de Etapa 3 genera:

- 64 escenarios balanceados D0-D7;
- 21 posiciones de vehiculo por escenario;
- tres carriles, temperatura variable, ruido y dropout;
- splits por escenario completo: train, validation, test y blind;
- entrenamiento ROM/PINN reducido para reconstruccion de tablero;
- baseline de severidad de dano y tasa de falsos positivos;
- `pilot_summary.json`, `scenario_splits.csv`, `reconstruction_metrics.csv`,
  `damage_metrics.csv` y reporte Markdown.

La Etapa 4 genera:

- sensibilidad de sensores frente a perdida de area y perdida de pretensado;
- matriz de correlacion entre parametros de dano;
- ranking de sensores por informacion de Fisher;
- seleccion greedy de sensores recomendados;
- pares area/pretensado potencialmente indistinguibles;
- umbral minimo detectable para 5%, 10% y 20%;
- `sensitivity_signatures.csv`, `sensor_ranking.csv`,
  `parameter_correlation.csv`, `area_vs_prestress_identifiability.csv`,
  `detectability_thresholds.csv`, `recommended_sensors.csv` y
  `sensitivity_matrix.npz`.

La comparacion de alternativas evalua:

- A: layout base escaso actual;
- B: layout denso de fuerzas en tirantes;
- C: layout hibrido con tirantes, tablero y pilonos;
- score agregado de detectabilidad, separacion area/pretensado, correlacion,
  condicionamiento y costo de instrumentacion.

La implementacion actual incluye:

- modelo MF 3D OpenSees con tablero espacial, dos planos de tirantes, pilonos y
  apoyos elasticos;
- 36 tirantes, al duplicar los 18 tirantes conceptuales en dos planos;
- pretensado equivalente, peso propio con ledger de tablero/pilono/tirantes,
  cargas moviles por ejes y carriles;
- escenarios D0-D7: intacto, perdida de area de tirante, perdida de pretensado,
  dano combinado, dos tirantes danados, rigidez local de tablero/pilon,
  degradacion de apoyos y discrepancia;
- sensores virtuales de desplazamiento, aceleracion aproximada y fuerzas de
  tirantes;
- guardado reproducible en `.npz`, `manifest.csv` y `metadata.json`;
- baseline reducido con base POD y red PyTorch con regularizacion fisica modal.

### Modelo parametrico actual

Desde esta carpeta:

```powershell
.\.venv\Scripts\python.exe .\puente_atirantado_dinamico.py
```

Si tienes Python con NumPy en el PATH:

```powershell
python .\puente_atirantado_dinamico.py
```

## Que hace mas dificil este puente

- Pasa de un cajon mixto continuo de 3 vanos a un sistema atirantado con
  interaccion tablero-pilon-tirante.
- Incluye pretensado inicial en cables.
- Evalua trafico movil por ejes con posicion arbitraria.
- Agrega gradiente termico, viento, asiento impuesto y analisis modal.
- Genera envolventes de respuesta, no solo un caso fijo.

## Interfaz parametrica para optimizacion

El modelo ahora tiene `49` variables de diseno:

- 13 variables globales de seccion/materiales.
- 18 areas de tirantes.
- 18 ratios de pretensado inicial.

La funcion que debe llamar un algoritmo de optimizacion es:

```python
from puente_atirantado_dinamico import (
    default_design,
    design_to_vector,
    design_variable_metadata,
    evaluate_design_vector,
)

x0 = design_to_vector(default_design())
metadata = design_variable_metadata()
result = evaluate_design_vector(x0)

print(result["objectives"])
print(result["constraints"])  # factible si todo g(x) <= 0
```

Objetivos disponibles:

- `cost_proxy_eur`
- `co2_proxy_kg`
- `steel_kg`
- `max_structural_utilization`
- `service_deflection_ratio`

Restricciones normalizadas `g(x) <= 0`:

- `g_ELU_deck_flex_shear_interaction`
- `g_ELU_pylon_normal_bending`
- `g_ELU_cable_stress`
- `g_ELS_deck_stress`
- `g_ELS_cable_stress_0_45fpu`
- `g_ELS_deflection_L_400`
- `g_fatigue_cable_delta_sigma_0_15fpu`
- `g_no_cable_slack_min_0_02fpu`
- `g_modal_frequency_min_1Hz`
- `g_pylon_top_drift_H_500`

## Experimentos tipo paper

Corrida corta de prueba:

```powershell
python .\experimentos_optimizacion.py --runs 2 --iterations 5 --population 4
```

Corrida equivalente a la metodologia del articulo:

```powershell
python .\experimentos_optimizacion.py --runs 30 --iterations 600 --population 10 --objective cost
python .\experimentos_optimizacion.py --runs 30 --iterations 600 --population 10 --objective co2
```

Algoritmos incluidos:

- `Random0.3`
- `Random0.5`
- `SA`
- `TransferSCA`
- `HybridSCA`

Salidas:

- `resultados_experimentos/runs.csv`: cada ejecucion.
- `resultados_experimentos/summary.json`: promedio, minimo, maximo, desviacion, tasa factible y Wilcoxon.
- `resultados_experimentos/boxplot_objective.png`: boxplot si `matplotlib` esta disponible.

## Resultado de referencia

En la corrida incluida:

- Flecha maxima de servicio: aproximadamente `-0.0742 m` en el centro del vano.
- Limite orientativo `L/400` del vano principal: `0.500 m`.
- Primeras frecuencias: `1.17, 1.30, 2.04, 3.27, 4.34, 4.77 Hz`.
- Elemento critico del tablero: `Tablero_10`.
- Tirante critico: `T_P2_85_D36`.
