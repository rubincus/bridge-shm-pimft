# Puente dificil propuesto

Este subproyecto contiene un puente distinto al SCCB original: un puente
atirantado de 400 m con dos pilonos, tablero continuo y tirantes pretensados.

## Archivos

- `puente_atirantado_dinamico.py`: calculador principal.
- `experimentos_optimizacion.py`: campanas experimentales tipo paper.
- `ejemplo_evaluacion_optimizador.py`: ejemplo minimo de conexion a un optimizador.
- `analisis_codigo_original.md`: diagnostico tecnico del codigo SCCB original.
- `resultados/resultados_puente_atirantado.json`: resumen de la corrida.
- `resultados/envolvente_tablero.csv`: envolvente de desplazamientos nodales.
- `resultados/envolvente_elementos_tablero.csv`: envolvente de momento y
  cortante por elemento de tablero.

## Ejecucion

Desde esta carpeta:

```powershell
& 'C:\Users\Admin\.cache\codex-runtimes\codex-primary-runtime\dependencies\python\python.exe' .\puente_atirantado_dinamico.py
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
