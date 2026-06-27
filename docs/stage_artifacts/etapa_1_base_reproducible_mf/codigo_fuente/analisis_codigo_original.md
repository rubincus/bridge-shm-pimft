# Analisis tecnico del codigo SCCB original

El proyecto original modela un puente mixto tipo cajon continuo de tres vanos
`60 + 100 + 60 m`. La idea base es razonable: discretiza el tablero como una
viga equivalente con tres grados de libertad por nodo, calcula rigidez,
acciones, envolventes, comprobaciones ELU/ELS y usa simulated annealing para
optimizar coste.

## Problemas principales encontrados

1. Variables derivadas no se recalculan al optimizar.
   `simulated_annealing.cambia_variables()` modifica valores como `bsup`,
   `alphaw`, `hc`, `hb`, `ew`, `fck`, etc. Sin embargo, `datos.py` calcula al
   importar variables derivadas como `H`, `hw`, `binf`, `bf2`, `lw`, pesos,
   viento, materiales y numero de grados de libertad. Despues de cambiar el
   vector de diseno, gran parte del calculo sigue usando valores antiguos.

2. Matrices y secciones quedan congeladas al importar modulos.
   `empotramiento_perfecto.py` calcula `rbarras, rglobalred, auxv2 =
   riglobal(...)` a nivel global. `fuerzas_acciones.py`, `comprobaciones.py` y
   `mediciones.py` tambien guardan secciones o posiciones globales al importar.
   Esto hace que una nueva geometria no actualice rigidez ni caracteristicas
   mecanicas salvo que se recarguen modulos.

3. Cargas de trafico demasiado rigidas y con indices fijos.
   `envolventes.py` usa saltos fijos `i + 49`, validos solo para el caso
   original con `sum(nb)=44`. Si cambia el numero de barras, vanos o malla, la
   envolvente apunta a casos de carga incorrectos.

4. Torsor de cargas puntuales con error dimensional.
   En `f0sctpunt`, terminos como `cn1p / 2 * vdQ[0] + vdQ[1]` suman una fuerza
   por distancia con una distancia pura. Deberia multiplicarse cada rueda por
   su brazo, por ejemplo `(cn1p / 2) * (vdQ[0] + vdQ[1])`.

5. Funcion objetivo de coste afectada por argumentos desordenados.
   `mediciones.coste()` llama a `mideacero(...)` con una secuencia que no
   coincide con la firma declarada. Esto distorsiona el peso/coste de acero,
   que luego gobierna la optimizacion.

6. Condiciones de contorno poco trazables.
   La reduccion de matriz marca grados de libertad restringidos poniendo filas
   y columnas en `1` y reconstruyendo la matriz por filtrado. Funciona para el
   caso original, pero es fragil y dificil de verificar cuando cambia la
   estructura.

7. Asientos, temperatura y trafico se tratan como casos muy simplificados.
   La estructura tiene una base util para flexion/torsion, pero no incorpora
   analisis modal, pretensado, cables, ni cargas moviles con posicion arbitraria
   dentro de cada barra.

## Enfoque usado en el puente nuevo

El nuevo archivo `puente_atirantado_dinamico.py` evita estados globales
mutables. Cada nodo, elemento, tirante, seccion y carga vive dentro de un objeto
`BridgeModel`. La rigidez, masa, cargas equivalentes y combinaciones se
ensamblan desde ese modelo en cada ejecucion.

Mejoras incluidas:

- Puente atirantado de 400 m con dos pilonos y 18 tirantes.
- Vector parametrico de 49 variables de diseno.
- Elementos de portico 2D para tablero y pilonos.
- Tirantes tipo celosia con pretensado inicial y rigidez geometrica por tension.
- Carga movil por ejes en posicion arbitraria, no solo una barra completa.
- Carga repartida parcial usando integracion de Gauss.
- Gradiente termico, viento horizontal, asiento impuesto y carga permanente.
- Matriz de masa consistente y extraccion de frecuencias naturales.
- Envolventes CSV de desplazamientos, cortantes y momentos.
- Objetivos de coste, CO2, acero, utilizacion estructural y flecha.
- Restricciones normalizadas `g(x) <= 0` para ELU, ELS, fatiga, no destensado,
  frecuencia minima y deriva de pilonos.

## Limitaciones del nuevo modelo

El modelo nuevo es una herramienta academica de comparacion y diseno
preliminar, no un proyecto constructivo. Es 2D, por lo que la torsion del
tablero se informa como entrada torsional equivalente del trafico, no como
respuesta torsional acoplada 3D. Para un proyecto real convendria extenderlo a
un modelo espacial con diafragmas, rigidez torsional, viento aeroelastico y
fases constructivas.
