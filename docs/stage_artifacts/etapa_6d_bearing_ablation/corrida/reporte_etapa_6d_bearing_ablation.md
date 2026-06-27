# Etapa 6D - Ablacion de sensores y foco en apoyos

## Objetivo

Probar si la debilidad de `bearing` observada en 6C se debe a falta de observabilidad local. Para eso se compara `stay_dense`, `hybrid` y `bearing_support` sobre un dataset pareado con sobre-muestreo de perdida de rigidez de apoyos.

## Diseno experimental

- Layouts: `stay_dense, hybrid, bearing_support`
- Semillas: `20260624`
- Positivos por parametro no-bearing: `3`
- Casos D0: `36`
- Casos combinados: `18`
- Casos bearing focalizados: `72`
- Anclas HF por layout/semilla: `9`
- Epocas por corrida: `170`
- GPU: `NVIDIA GeForce RTX 4090`

## Resultado comparativo

| Layout | Split | F1 param | F1 bearing | Top3 | FPR param | F1 esc | Campo MAE mm | Score |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| bearing_support | blind | 0.750 | 0.909 | 1.000 | 0.007 | 0.857 | 0.038 | 4.164 |
| bearing_support | test | 0.736 | 0.909 | 0.975 | 0.011 | 0.933 | 0.074 | 4.222 |
| bearing_support | validation | 0.875 | 0.957 | 1.000 | 0.000 | 0.963 | 0.111 | 4.545 |
| hybrid | blind | 0.706 | 0.833 | 1.000 | 0.010 | 0.800 | 0.064 | 3.786 |
| hybrid | test | 0.681 | 0.667 | 1.000 | 0.017 | 0.962 | 0.122 | 3.347 |
| hybrid | validation | 0.788 | 0.909 | 1.000 | 0.004 | 0.929 | 0.118 | 4.236 |
| stay_dense | blind | 0.667 | 0.833 | 1.000 | 0.013 | 0.750 | 0.079 | 3.640 |
| stay_dense | test | 0.791 | 0.783 | 1.000 | 0.008 | 0.935 | 0.141 | 3.823 |
| stay_dense | validation | 0.765 | 0.909 | 1.000 | 0.006 | 0.929 | 0.141 | 4.209 |

## Mejor configuracion

- Layout: `bearing_support`
- Split de seleccion: `blind`
- F1 bearing: `0.909`
- F1 parametro: `0.750`
- Top3: `1.000`
- Score: `4.164`

## Lectura tecnica

Si `bearing_support` supera a `stay_dense`, entonces la falla de 6C no era principalmente de arquitectura, sino de observabilidad. Si no lo supera, el problema apunta al modelo estructural de apoyo o a la parametrizacion global de rigidez de bearing.

## Archivos

- `stage6d_comparison.csv`
- `stage6d_summary.json`
- `layouts/<layout>_seed_<seed>/metrics/stage6c_metrics.csv`
- `layouts/<layout>_seed_<seed>/model/pairwise_specialist_pinn.pt`
