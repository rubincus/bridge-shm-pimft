# Revision de Observaciones.txt

Fecha: 2026-06-25

Archivos revisados/corregidos:

- `C:\Investigación\Puente\Bridge_EngineeringStructures_work\bridge_inverse_transformer_article.tex`
- `C:\Investigación\Puente\Bridge_Engineering_Structures\scripts\generate_article_assets.py`

## Observaciones incorporadas

1. Contribucion principal: observabilidad fisica e identificabilidad.
   - Pertinente.
   - Se reforzo que el resultado fuerte no es solo algoritmico: los sensores de fuerza de tirantes separan area/prestresado y los sensores de apoyo hacen observable el dano de bearing.

2. PI-MF-T no mejora localizacion por si mismo.
   - Pertinente.
   - Se corrigio la lectura: PI-MF-T preserva la localizacion de ST porque usa esa rama para dano/severidad; la rama fisica aporta reconstruccion de campo y nuisance.

3. La mejora de reconstruccion no demuestra que la regularizacion fisica sea la causa principal.
   - Pertinente.
   - Se agrego la comparacion PI-MF-T vs PI-MF-T without physics: MAE 0.03797 vs 0.03859 mm, sin significancia estadistica (t pareada p=0.364; Wilcoxon p=0.382).

4. Verificacion estructural no equivale a validacion fisica independiente.
   - Pertinente.
   - Se reforzo la limitacion del pretensado MF: el modelo es aceptable como generador controlado, pero falta calibracion cable a cable contra fuerzas objetivo y estado HF form-found.

5. Detalles de reproducibilidad.
   - Parcialmente pertinente.
   - Se agregaron solver, numberer, constraints, algoritmo, test de convergencia, tolerancias, masa lumped, GPU, epocas, batch, rank POD y runtime Etapa 8.
   - Quedo declarado que las versiones exactas de Python/OpenSeesPy/PyTorch/CUDA no estaban archivadas.

6. El conjunto llamado blind no permanecio completamente ciego.
   - Critico y pertinente.
   - Se renombro en el manuscrito como held-out development set.
   - Se explico que el split archivado aun se llama `blind`, pero fue inspeccionado durante la ablation de sensores de apoyo; por tanto no es blind externo.

7. Ablaciones PI-MF-T no son quirurgicas.
   - Pertinente.
   - Se aclaro que las ablaciones son model-family ablations retrenadas, no remociones aisladas con ramas congeladas.

8. Estadistica sobre 30 corridas.
   - Pertinente.
   - Se aclaro que las CI/p-values cuantifican variabilidad entre inicializaciones sobre un particionado fijo, no 30 experimentos fisicos independientes.

9. Baseline sano pareado es idealizado.
   - Pertinente.
   - Se explicito que el benchmark es diferencial intacto-danado y que falta evaluar referencias sanas ruidosas, sesgadas o historicas.

10. Uso de "physics-informed".
    - Pertinente.
    - Se mantuvo el nombre PI-MF-T por consistencia, pero se aclaro que es weakly physics-informed/physics-guided, no PINN strong-form con residuales diferenciales.

11. Trafico y temperatura.
    - Pertinente.
    - Se reforzo que la carga movil es cuasiestatica y que las aceleraciones son derivadas numericas de una secuencia pseudo-temporal.
    - Se redefinio la temperatura como incremento respecto al estado de referencia y `G_T` como proxy de diferencia termica, no como termoelasticidad completa.

12. HF catenary.
    - Pertinente.
    - Se agrego que el rechazo de la alternativa catenaria por shift modal es una decision de consistencia del benchmark; una comparacion estricta requiere MAC/mode tracking.

13. Definicion de parameter F1.
    - Pertinente.
    - Se aclaro que el F1 de parametros es un agregado pooled sobre escenarios y parametros, por lo que debe leerse junto con metricas por mecanismo.

14. Inconsistencias ST Etapa 7 vs ST Etapa 8.
    - Pertinente.
    - Se explico que el ST-only de Etapa 8 corresponde a la rama entrenada bajo el protocolo/umbrales de late fusion, no al baseline generico de Etapa 7.

15. Top-3 saturado.
    - Pertinente.
    - Se mantuvo como sanity check, pero se aclaro que no es una metrica discriminante para ranking.

## Segunda ronda de observaciones

16. Faltaban resultados de severidad, variables nuisance y coeficientes POD.
    - Pertinente.
    - Se extendio la evaluacion de Stage 8 para reportar MAE de severidad positiva por mecanismo, correlacion de severidad, error de escala de carga, temperatura uniforme, gradiente termico y recuperacion de coeficientes POD.
    - Se reejecuto Stage 8 en GPU con el protocolo de 30 semillas; la corrida tomo 426.1 s en CUDA/RTX 4090.
    - Se agregaron la Tabla 13 y la Figura 12 para que la afirmacion de identificacion inversa no dependa solo de F1 y MAE de desplazamiento.

17. Los grupos de dano de pilonos podian interpretarse como solapados.
    - Pertinente.
    - Se agrego una tabla especifica de grupos de pilonos con regla de seleccion por tags, condicion de solape y regla de combinacion.
    - La redaccion ahora explica que los grupos P1/P2 y Z55/TOP no son una particion disjunta estricta: representan variables diagnosticas de identidad de torre y altura, combinadas mediante retencion multiplicativa de rigidez cuando un elemento cae en mas de un grupo.

18. El dano de apoyos es un parametro global del sistema de apoyos.
    - Pertinente.
    - Se corrigio la nomenclatura del manuscrito y de las figuras/tablas generadas: se usa bearing-stiffness-loss identification/detection o support-system stiffness estimation.
    - Se eliminaron expresiones que podian sugerir localizacion de un apoyo individual.

19. Solo ocho de los 36 tirantes son parametros diagnosticos de dano.
    - Pertinente.
    - Se incorporo explicitamente que el modelo identifica dano dentro de un subconjunto diagnostico predefinido de ocho tirantes de los 36 tirantes fisicos.
    - El texto enumera los ocho stays seleccionados y explica que la seleccion cubre ambos pilonos, planos de cable y brazos de palanca relevantes manteniendo una dimension inversa manejable.

20. Prueba fuera de distribucion con dano en los 28 tirantes no diagnosticos.
    - Pertinente como experimento adicional, pero se dejo fuera del cuerpo principal.
    - La prueba requiere simular una nueva familia OOD y fijar una regla de rechazo/desconocido; queda propuesta como extension natural del benchmark, no como parte de los resultados actuales.

## Tercera ronda de observaciones

21. La metrica de campo dependia de una referencia sana conocida.
    - Pertinente y resuelto.
    - Se agregaron metricas explicitas sobre el incremento de dano: `field_delta_mae_mm`, `field_delta_rmse_mm`, el predictor trivial `u_hat = u0` y el skill score relativo a esa referencia.
    - Se reejecutaron Stage 7 y Stage 8. En el held-out balanceado, PI-MF-T obtuvo 0.092 mm de MAE de incremento, ST obtuvo 0.111 mm y el predictor trivial 0.544 mm.
    - Se agregaron la Tabla 15 y la Figura 12 al manuscrito.

22. El held-out final seguia siendo pequeno y sin positivos de todos los mecanismos.
    - Pertinente y resuelto para la version numerica actual.
    - Se genero un conjunto balanceado nuevo de 424 registros: 408 MF y 16 HF anchors.
    - El held-out contiene 45 registros, con positivos de area, prestresado, tablero, pilono y apoyo.
    - Se agrego la Tabla 7 con el conteo por mecanismo y se actualizaron todos los resultados reportados de Stage 7 y Stage 8.

23. La referencia intacta era demasiado ideal.
    - Pertinente y resuelto como audit adicional.
    - Se construyo una segunda version del dataset que conserva los mismos escenarios, pero reinyecta ruido y dropout en los canales de la referencia intacta antes de formar las diferencias.
    - El audit con 30 semillas mostro que PI-MF-T conserva F1 de parametros cercano al caso limpio y cambia el MAE de incremento de 0.092 a 0.101 mm; ST cambia de 0.111 a 0.135 mm.
    - Se agrego esta comparacion en la Tabla 15 y la Figura 12.

24. La carga movil no es dinamica.
    - Pertinente y ya controlado en la redaccion.
    - El manuscrito usa "quasi-static moving loads" y evita presentar el estudio como analisis transiente de interaccion vehiculo-puente.
    - Los canales denominados aceleracion se describen como derivadas numericas de una secuencia pseudo-temporal, no como aceleraciones medidas o resultado de una integracion dinamica.

25. El pretensado MF requeria una auditoria cable por cable.
    - Pertinente y resuelto.
    - Se agrego `cable_force_audit.csv`, la Tabla 9 y la Figura 5 con `N_target`, `N_MF`, `N_HF`, MF/target y HF/target para los 36 tirantes.
    - El resultado muestra que MF preserva simetria pero queda bajo la escala de fuerza objetivo; la mediana MF/target es 0.146.
    - El estado HF form-found recupera la escala de servicio con relaciones HF/target entre 0.954 y 1.043. La interpretacion de pretensado queda anclada a HF, mientras MF se mantiene como generador numerico controlado.

26. El parrafo introductorio de metodologia sonaba defensivo.
    - Pertinente y corregido.
    - Se reemplazo por una introduccion mas natural que explica el orden de construccion del benchmark: modelo estructural, condiciones de carga/ambiente, sensores, datasets pareados y algoritmos inversos.

## Observaciones dejadas fuera o como trabajo futuro

1. Generar un nuevo blind externo.
   - No se hizo en esta pasada porque requiere congelar protocolo y simular nuevos escenarios. Se dejo indicado como requisito para validacion estricta.

2. Sensibilidad por numero de HF anchors.
   - No se ejecuto una curva de anchor-count. Se dejo como limitacion necesaria para generalizar el efecto observado de las anclas HF.

3. Ablaciones quirurgicas congelando ST.
   - No se ejecutaron. Requieren un nuevo diseno experimental: congelar localizador ST y modificar solo la rama de reconstruccion.

4. Validacion con referencia sana historica o sesgada.
   - Se incorporo una referencia sana ruidosa con dropout. Queda fuera una referencia historica no pareada, con deriva de sensores o cambios ambientales no sincronizados.

5. Validacion fisica externa.
   - No se puede resolver con el material actual. Requiere datos de laboratorio/campo o una familia estructural independiente.

6. Tabla completa de hiperparametros/versiones para todos los baselines.
   - Se agrego lo esencial en el manuscrito. El detalle exhaustivo se dejo fuera del cuerpo principal para no sobrecargar el articulo y porque algunas versiones exactas no estaban archivadas.

7. Resultados por mecanismo completos.
   - Se recomienda moverlos a suplemento cuando se generen tablas especificas. En el texto se agrego la advertencia de no interpretar el F1 agregado como mecanismo-especifico.

8. Dano OOD en tirantes no incluidos en el subconjunto diagnostico.
   - No se ejecuto en esta pasada. Se dejo fuera porque requiere una campana adicional con dano fuera del vector inverso definido y un criterio explicito de rechazo o asignacion a "desconocido".

## Conclusion de la revision

Las observaciones eran mayoritariamente pertinentes. Los cambios reducen afirmaciones excesivas, corrigen la nomenclatura del conjunto held-out, hacen mas precisa la naturaleza weakly physics-informed del metodo y fortalecen la lectura estructural del articulo: la contribucion defendible es observabilidad fisica + representacion diferencial + late fusion, no una mejora general de localizacion causada por una PINN. La segunda ronda fortalecio la afirmacion de identificacion inversa al reportar variables continuas, aclarar el alcance del subconjunto diagnostico de tirantes y distinguir la perdida global de rigidez de apoyos de una localizacion individual de apoyo. La tercera ronda cerro los puntos mas sensibles antes de envio: incremento de dano contra baseline trivial, held-out balanceado con todos los mecanismos, referencia intacta ruidosa y auditoria cable por cable de la escala de pretensado MF/HF.
