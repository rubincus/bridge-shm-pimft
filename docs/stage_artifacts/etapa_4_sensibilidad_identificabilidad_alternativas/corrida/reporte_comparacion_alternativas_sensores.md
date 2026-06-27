# Comparacion de alternativas de sensores: Etapa 4

Fecha tecnica: 2026-06-25

## Alternativas probadas

| Alternativa | Fundamento | Sensores | Score | Confundidos | cos medio | Sep z media |
|---|---|---:|---:|---:|---:|---:|
| B_stay_force_dense | Agrega pares de fuerzas en tirantes porque area y pretensado modifican primero la redistribucion axial local. | 24 | 141.13 | 0 | 0.863 | 498.97 |
| C_hybrid_global_local | Combina fuerzas de tirantes con desplazamientos verticales/laterales para capturar redistribucion global, torsion y respuesta de pilonos. | 35 | 139.19 | 0 | 0.879 | 414.22 |
| A_base_sparse | Representa la instrumentacion escasa actual: desplazamientos de tablero, derivas de pilono y pocas fuerzas de tirantes. | 12 | 121.64 | 6 | 0.821 | 222.08 |

## Seleccion

Alternativa seleccionada: `B_stay_force_dense`.

Criterio: maximizar detectabilidad y separacion area/pretensado, reducir correlacion/condicionamiento y penalizar instrumentacion excesiva.

## Lectura tecnica

Si una alternativa mejora la separacion pero mantiene correlaciones cercanas a 1.0 en tirantes interiores,
eso indica que se requiere otro tipo de observable o excitacion, no solo mas sensores del mismo tipo.
