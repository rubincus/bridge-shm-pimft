# Etapa 9 - Validacion experimental externa con Z24

## Proposito

Este ejercicio no valida directamente perdida de area de cables ni perdida de pretensado, porque Z24 no es un puente atirantado. La prueba evalua una pregunta mas acotada: si el flujo PI-MF-T puede asimilar datos experimentales dinamicos con ruido real cuando la referencia sana no es un vector intacto matematicamente controlado.

## Datos

- Fuente: `thanglexuan/Z24-dataset-processed` en HuggingFace, derivado del benchmark Z24 de KU Leuven.
- Forma procesada: 1530 registros, 27 acelerometros, 6000 muestras temporales por registro.
- Etiquetas: 17 escenarios balanceados con 90 segmentos por escenario.
- Particion: setups 0-5 para entrenamiento, setup 6 validacion, setup 7 test y setup 8 held-out.
- Entrada del modelo: sensores escasos seleccionados cada `sensor_stride`; los sensores restantes se usan para evaluar reconstruccion no medida.

## Diseno experimental

La referencia sana se define como un banco estadistico formado solo por registros sanos de entrenamiento. Para cada registro se busca el vecino sano mas cercano en el espacio de features dinamicas de sensores escasos. La rama PI-MF-T-lite recibe features absolutas y diferencias respecto de esa referencia sana medida; una rama ROM reconstruye features dinamicas de sensores no medidos mediante coordenadas PCA.

## Resultados principales

- Held-out damage F1, healthy bank: 0.970.
- Held-out damage F1, ST absoluto: 0.084.
- Held-out damage F1, PI-MF-T-lite: 0.000.
- Held-out healthy FPR, PI-MF-T-lite: 0.000.
- Held-out scenario macro F1, PI-MF-T-lite: 0.024.
- Held-out hidden-sensor feature MAE, healthy reference: 0.929 z.
- Held-out hidden-sensor feature MAE, PI-MF-T-lite: 0.960 z.
- Held-out reconstruction skill vs healthy reference: -0.033.

## Lectura para el articulo

Si el desempeno se mantiene con FPR bajo y skill positivo frente al banco sano, el resultado es util como validacion externa de asimilacion dinamica. La redaccion debe evitar afirmar identificacion fisica de parametros del puente atirantado en Z24; la contribucion defendible es que el flujo acepta ruido experimental, referencias sanas no exactas y cambios de setup.

## Archivos

- `stage9_runs.csv`: metricas por corrida, metodo y split.
- `stage9_summary_stats.csv`: medias e intervalos por metodo.
- `stage9_paired_tests.csv`: pruebas pareadas.
- `figures/`: graficos para revision del articulo.
