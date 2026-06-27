# Stage 4 - Sensitivity and identifiability

## Purpose

Answer whether different physical damage mechanisms can be distinguished from
the available sensors, especially cable area loss versus prestress loss.

## Main code

- `scripts/bridge_pinns/identifiability.py`
- `scripts/run_bridge_pinns_pipeline.py`

## Typical commands

```powershell
python .\scripts\run_bridge_pinns_pipeline.py identifiability-stage4 --output-dir .\outputs\stage4_identifiability
python .\scripts\run_bridge_pinns_pipeline.py compare-sensors-stage4 --output-dir .\outputs\stage4_sensor_compare
```

## Analyses

- Sensor sensitivity to damage parameters.
- Parameter correlation and confounding.
- Sensor ranking and observability.
- Indistinguishable damage pairs.
- Minimum detectable thresholds: 5%, 10% and 20%.

## Iterations

The historical work includes the original layout and three sensor-layout
alternatives. Those alternatives are archived under:

- `docs/stage_artifacts/etapa_4_sensibilidad_identificabilidad/`
- `docs/stage_artifacts/etapa_4_sensibilidad_identificabilidad_alternativas/`

## Conclusion

Cable-force sensors and support-region sensors are necessary for the strongest
inverse-identification claims. Without them, the inverse problem becomes
physically under-observed.
