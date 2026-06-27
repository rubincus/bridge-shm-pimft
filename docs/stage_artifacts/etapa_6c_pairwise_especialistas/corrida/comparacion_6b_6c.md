# Comparacion Etapa 6B vs Etapa 6C

La Etapa 6C cambia la formulacion del problema: pasa de respuesta absoluta a pares baseline-dano, normaliza contra D0 comparable, usa sensores `stay_dense` seleccionados desde Etapa 4 y separa la inferencia con especialistas por mecanismo.

| Split | F1 param 6B | F1 param 6C | Top3 6B | Top3 6C | FPR param 6B | FPR param 6C | Campo MAE 6B mm | Campo MAE 6C mm |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| test | 0.090 | 0.756 | 0.316 | 0.921 | 0.070 | 0.004 | 1.543 | 0.165 |
| blind | 0.085 | 0.716 | 0.206 | 0.939 | 0.075 | 0.006 | 1.476 | 0.151 |

## Lectura

- La localizacion fina por parametro deja de ser marginal: test sube de 0.090 a 0.756 y blind de 0.085 a 0.716.
- La localizacion por ranking queda fuerte: Top3 blind llega a 0.939.
- El falso positivo parametrico cae cerca de un orden de magnitud.
- La confusion directa area/pretensado en el mismo cable queda en 0.000 en test y blind.
- El apoyo/bearing sigue siendo el mecanismo mas debil; aparece con F1 0.000 y error positivo alto. Esto sugiere que el layout `stay_dense` es excelente para cables, pero no suficiente para apoyos.

## Conclusion

6C si es una mejora real respecto de 6B para el objetivo principal de localizacion fina. La limitacion remanente no esta en cables area/pretensado, sino en apoyo/bearing y, en menor medida, dano de tablero.
