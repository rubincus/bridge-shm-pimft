"""Stage-5 physics upgrade: LF/MF/HF bridge models and selective HF checks."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path
import csv
import json
import shutil
import zipfile
from typing import Dict, Iterable, List, Sequence, Tuple

import numpy as np
import openseespy.opensees as ops

from .config import (
    BridgeConfig3D,
    Damage,
    Scenario,
    SensorLayout,
    config_for_fidelity,
    default_sensor_layout,
    stay_force_dense_sensor_layout,
)
from .opensees_model import OpenSeesBridge3D, run_scenario


CRITICAL_STAGE4_CABLES = ("C_P1_R_080", "C_P2_L_320")


def _json_ready(value: object) -> object:
    if isinstance(value, dict):
        return {str(k): _json_ready(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_ready(v) for v in value]
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, (np.floating, np.integer)):
        return value.item()
    return value


def _write_rows(path: Path, rows: Sequence[Dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    fieldnames: List[str] = []
    for row in rows:
        for key in row:
            if key not in fieldnames:
                fieldnames.append(key)
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def _material_law_probe(output_dir: Path) -> List[Dict[str, object]]:
    """Sample the exact OpenSees uniaxial laws used for HF cables."""
    output_dir.mkdir(parents=True, exist_ok=True)
    rows: List[Dict[str, object]] = []
    E = 195.0e6
    init = 0.003
    strains = (-0.006, -0.003, -0.001, 0.0, 0.001, 0.003, 0.006)

    probes = (
        ("elastic", lambda: ops.uniaxialMaterial("Elastic", 1, E)),
        ("tension_only", lambda: ops.uniaxialMaterial("ElasticPPGap", 1, E, 0.95 * 1860.0e3, 0.0, 0.0)),
    )
    for name, define in probes:
        ops.wipe()
        define()
        ops.testUniaxialMaterial(1)
        for strain in strains:
            ops.setStrain(strain)
            rows.append(
                {
                    "material": name,
                    "strain": strain,
                    "stress_kN_m2": ops.getStress(),
                    "tangent_kN_m2": ops.getTangent(),
                }
            )

    ops.wipe()
    ops.uniaxialMaterial("ElasticPPGap", 1, E, 0.95 * 1860.0e3, 0.0, 0.0)
    ops.uniaxialMaterial("InitStrainMaterial", 2, 1, init)
    ops.testUniaxialMaterial(2)
    for strain in strains:
        ops.setStrain(strain)
        rows.append(
            {
                "material": "tension_only_initial_strain",
                "strain": strain,
                "stress_kN_m2": ops.getStress(),
                "tangent_kN_m2": ops.getTangent(),
            }
        )
    ops.wipe()
    _write_rows(output_dir / "material_laws_opensees.csv", rows)
    return rows


def _service_scenario(scenario_id: str = "intact_service") -> Scenario:
    return Scenario(
        scenario_id=scenario_id,
        speed_mps=18.0,
        load_scale=1.0,
        lane="center",
        temperature_uniform_c=5.0,
        deck_gradient_c=4.0,
        cable_temperature_c=6.6,
        damping_ratio=0.01,
        noise_snr_db=80.0,
        dropout_rate=0.0,
        seed=20260624,
    )


def _layout_for_config(layout: SensorLayout, cfg: BridgeConfig3D, reference_step: float = 10.0) -> SensorLayout:
    """Map deck-node sensors by physical x-coordinate across LF/MF/HF meshes."""
    mapped = []
    for sensor in layout.sensors:
        target = sensor.target
        if len(target) == 4 and target.startswith("D") and target[1:3].isdigit() and target[3] in {"L", "C", "R"}:
            x = int(target[1:3]) * reference_step
            station = int(round(x / cfg.deck_step))
            target = f"D{station:02d}{target[3]}"
        mapped.append(replace(sensor, target=target))
    return SensorLayout(tuple(mapped))


def run_form_finding(
    cfg: BridgeConfig3D,
    output_dir: str | Path,
    scenario: Scenario | None = None,
    tolerance: float | None = None,
    max_iterations: int | None = None,
) -> Dict[str, object]:
    """Calibrate per-cable initial strain to recover target service forces."""
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    scenario = scenario or _service_scenario("form_finding")
    tolerance = cfg.form_finding_tolerance if tolerance is None else tolerance
    max_iterations = cfg.form_finding_iterations if max_iterations is None else max_iterations

    strains: Dict[str, float] = dict(cfg.cable_initial_strain_overrides)
    history_rows: List[Dict[str, object]] = []
    converged = False
    max_abs_error = float("inf")

    for iteration in range(1, max_iterations + 1):
        iter_cfg = replace(
            cfg,
            cable_initial_strain_overrides=strains,
            construction_stages_enabled=False,
            cable_prestress_mode="initial_strain",
        )
        model = OpenSeesBridge3D(iter_cfg, scenario)
        model.build()
        model.apply_dead_loads()
        ok = model.analyze_static(steps=8)
        forces = model.cable_forces()
        props = model.cable_properties
        iter_errors = []
        updated: Dict[str, float] = {}

        for name in sorted(props):
            prop = props[name]
            target = float(prop["target_force_kN"])
            actual = max(0.0, float(forces.get(name, np.nan)))
            area = float(prop["area_m2"])
            effective_E = float(prop["effective_E_kN_m2"])
            initial = float(strains.get(name, prop["initial_strain"]))
            rel_error = (target - actual) / max(abs(target), 1.0e-9)
            correction = 0.65 * (target - actual) / max(effective_E * area, 1.0e-9)
            corrected = float(np.clip(initial + np.clip(correction, -0.0010, 0.0010), 0.0001, 0.0120))
            updated[name] = corrected
            iter_errors.append(abs(rel_error))
            history_rows.append(
                {
                    "iteration": iteration,
                    "analysis_ok": int(ok),
                    "cable": name,
                    "target_force_kN": target,
                    "actual_force_kN": actual,
                    "relative_error": rel_error,
                    "initial_strain_old": initial,
                    "initial_strain_new": corrected,
                    "effective_E_kN_m2": effective_E,
                }
            )

        max_abs_error = float(np.nanmax(iter_errors)) if iter_errors else float("nan")
        strains = updated
        ops.wipe()
        if ok == 0 and max_abs_error <= tolerance:
            converged = True
            break

    _write_rows(output / "form_finding_history.csv", history_rows)
    strain_path = output / "form_finding_initial_strains.json"
    strain_path.write_text(json.dumps(_json_ready(strains), indent=2), encoding="utf-8")
    summary = {
        "converged": converged,
        "iterations": iteration if history_rows else 0,
        "max_relative_force_error": max_abs_error,
        "tolerance": tolerance,
        "initial_strains_file": str(strain_path),
    }
    (output / "form_finding_summary.json").write_text(json.dumps(_json_ready(summary), indent=2), encoding="utf-8")
    summary["strains"] = strains
    return summary


def _summarize_static_model(level: str, cfg: BridgeConfig3D, output_dir: Path) -> Tuple[Dict[str, object], List[Dict[str, object]], List[Dict[str, object]]]:
    output_dir.mkdir(parents=True, exist_ok=True)
    scenario = _service_scenario(f"{level}_static")
    model = OpenSeesBridge3D(cfg, scenario)
    model.build()
    ledger = model.dead_load_ledger()
    ok = model.initialize_service_state()
    deck_uz = model.deck_vertical_displacements()
    forces = model.cable_forces()
    freqs = model.modal_frequencies(8)
    props_rows = []
    for name, prop in sorted(model.cable_properties.items()):
        row = {"fidelity": level, "cable": name}
        row.update(prop)
        row["service_force_kN"] = forces.get(name, float("nan"))
        props_rows.append(row)
    stage_rows = [{"fidelity": level, **row} for row in model.construction_stage_log]
    summary = {
        "fidelity": level,
        "analysis_ok": int(ok),
        "nodes": len(model.node_tags),
        "elements": len(model.element_tags),
        "cables": len(model.cable_tags),
        "deck_step_m": cfg.deck_step,
        "tension_only": bool(cfg.cable_tension_only),
        "sag_ernst": bool(cfg.cable_sag_ernst),
        "prestress_mode": cfg.cable_prestress_mode,
        "foundation_flexible": bool(cfg.foundation_flexible),
        "construction_stages_enabled": bool(cfg.construction_stages_enabled),
        "dead_load_total_kN": ledger["total_kN"],
        "min_deck_uz_m": float(np.nanmin(deck_uz)),
        "max_abs_deck_uz_m": float(np.nanmax(np.abs(deck_uz))),
        "min_cable_force_kN": float(np.nanmin(list(forces.values()))) if forces else float("nan"),
        "max_cable_force_kN": float(np.nanmax(list(forces.values()))) if forces else float("nan"),
        "first_frequency_hz": float(freqs[0]) if len(freqs) else float("nan"),
        "second_frequency_hz": float(freqs[1]) if len(freqs) > 1 else float("nan"),
    }
    (output_dir / f"dead_load_ledger_{level}.json").write_text(json.dumps(_json_ready(ledger), indent=2), encoding="utf-8")
    ops.wipe()
    return summary, props_rows, stage_rows


def _run_intact_response(level: str, cfg: BridgeConfig3D, output_dir: Path, n_steps: int) -> Dict[str, object]:
    output_dir.mkdir(parents=True, exist_ok=True)
    layout = _layout_for_config(default_sensor_layout(), cfg)
    scenario = _service_scenario(f"{level}_moving_intact")
    result = run_scenario(cfg, scenario, layout, n_steps=n_steps, include_noise=False)
    sensor_names = list(result.sensors)
    np.savez_compressed(
        output_dir / f"response_{level}.npz",
        time=result.time,
        vehicle_front_x=result.vehicle_front_x,
        deck_uz=result.deck_uz,
        sensors=np.column_stack([result.sensors[name] for name in sensor_names]),
        sensor_names=np.array(sensor_names),
        modal_frequencies_hz=result.modal_frequencies_hz,
    )
    return {
        "fidelity": level,
        "moving_steps": n_steps,
        "moving_min_deck_uz_m": float(np.nanmin(result.deck_uz)),
        "moving_max_abs_deck_uz_m": float(np.nanmax(np.abs(result.deck_uz))),
        "moving_first_frequency_hz": float(result.modal_frequencies_hz[0]) if len(result.modal_frequencies_hz) else float("nan"),
    }


def _active_cables_near_pylons(cfg: BridgeConfig3D, max_distance: float) -> Tuple[Tuple[float, ...], Tuple[float, ...]]:
    active = []
    for p, x_values in enumerate(cfg.cable_anchor_x):
        px = cfg.pylon_x[p]
        active.append(tuple(float(x) for x in x_values if abs(float(x) - px) <= max_distance))
    return tuple(active)  # type: ignore[return-value]


def _construction_stage_models(cfg: BridgeConfig3D, output_dir: Path) -> List[Dict[str, object]]:
    rows: List[Dict[str, object]] = []
    base = replace(cfg, construction_stages_enabled=False)
    variants = (
        ("S1_deck_pylons_no_stays", replace(base, cable_anchor_x=((), ()), cable_initial_strain_overrides={})),
        ("S2_balanced_partial_stays", replace(base, cable_anchor_x=_active_cables_near_pylons(cfg, 60.0))),
        ("S3_full_stay_system", base),
    )
    for stage_name, stage_cfg in variants:
        scenario = _service_scenario(stage_name)
        model = OpenSeesBridge3D(stage_cfg, scenario)
        model.build()
        model.apply_dead_loads()
        model.apply_prestress_loads()
        ok = model.analyze_static(steps=8)
        deck_uz = model.deck_vertical_displacements()
        forces = model.cable_forces()
        rows.append(
            {
                "stage": stage_name,
                "analysis_ok": int(ok),
                "active_cables": len(model.cable_tags),
                "nodes": len(model.node_tags),
                "elements": len(model.element_tags),
                "min_deck_uz_m": float(np.nanmin(deck_uz)),
                "max_abs_deck_uz_m": float(np.nanmax(np.abs(deck_uz))),
                "min_cable_force_kN": float(np.nanmin(list(forces.values()))) if forces else float("nan"),
                "max_cable_force_kN": float(np.nanmax(list(forces.values()))) if forces else float("nan"),
            }
        )
        ops.wipe()
    _write_rows(output_dir / "construction_stage_models.csv", rows)
    return rows


def _response_vector(result, layout) -> np.ndarray:
    blocks = []
    for sensor in layout.sensors:
        blocks.append(np.asarray(result.sensors[sensor.name], dtype=float))
    return np.concatenate(blocks) if blocks else np.array([], dtype=float)


def _run_hf_selective_cases(cfg: BridgeConfig3D, output_dir: Path, n_steps: int) -> Tuple[List[Dict[str, object]], List[Dict[str, object]]]:
    output_dir.mkdir(parents=True, exist_ok=True)
    layout = _layout_for_config(stay_force_dense_sensor_layout(), cfg)
    cases: List[Tuple[str, Damage]] = [("HF_intact", Damage())]
    for cable in CRITICAL_STAGE4_CABLES:
        cases.append((f"HF_area_10pct_{cable}", Damage(cable_area_loss={cable: 0.10})))
        cases.append((f"HF_prestress_10pct_{cable}", Damage(cable_prestress_loss={cable: 0.10})))

    metrics_rows: List[Dict[str, object]] = []
    vectors: Dict[str, np.ndarray] = {}
    for case_id, damage in cases:
        scenario = replace(_service_scenario(case_id), damage=damage)
        result = run_scenario(cfg, scenario, layout, n_steps=n_steps, include_noise=False)
        vector = _response_vector(result, layout)
        vectors[case_id] = vector
        np.savez_compressed(
            output_dir / f"{case_id}.npz",
            time=result.time,
            vehicle_front_x=result.vehicle_front_x,
            deck_uz=result.deck_uz,
            sensors=np.column_stack([result.sensors[name] for name in result.sensors]),
            sensor_names=np.array(list(result.sensors)),
            modal_frequencies_hz=result.modal_frequencies_hz,
        )
        metrics_rows.append(
            {
                "case_id": case_id,
                "target": next(iter(damage.cable_area_loss or damage.cable_prestress_loss or {"intact": 0.0})),
                "mechanism": "area_loss" if damage.cable_area_loss else ("prestress_loss" if damage.cable_prestress_loss else "intact"),
                "max_abs_deck_uz_m": float(np.nanmax(np.abs(result.deck_uz))),
                "min_deck_uz_m": float(np.nanmin(result.deck_uz)),
                "first_frequency_hz": float(result.modal_frequencies_hz[0]) if len(result.modal_frequencies_hz) else float("nan"),
                "signature_norm": float(np.linalg.norm(vector - vectors["HF_intact"])) if case_id != "HF_intact" else 0.0,
            }
        )

    separation_rows: List[Dict[str, object]] = []
    for cable in CRITICAL_STAGE4_CABLES:
        area_id = f"HF_area_10pct_{cable}"
        prestress_id = f"HF_prestress_10pct_{cable}"
        area_delta = vectors[area_id] - vectors["HF_intact"]
        prestress_delta = vectors[prestress_id] - vectors["HF_intact"]
        denom = 0.5 * (np.linalg.norm(area_delta) + np.linalg.norm(prestress_delta)) + 1.0e-12
        separation_rows.append(
            {
                "target": cable,
                "area_signature_norm": float(np.linalg.norm(area_delta)),
                "prestress_signature_norm": float(np.linalg.norm(prestress_delta)),
                "area_vs_prestress_separation_ratio": float(np.linalg.norm(area_delta - prestress_delta) / denom),
            }
        )

    _write_rows(output_dir / "hf_selective_case_metrics.csv", metrics_rows)
    _write_rows(output_dir / "hf_area_prestress_separation.csv", separation_rows)
    return metrics_rows, separation_rows


def _markdown_table(rows: Sequence[Dict[str, object]], columns: Sequence[str], limit: int | None = None) -> str:
    selected = list(rows if limit is None else rows[:limit])
    if not selected:
        return "_Sin filas._"
    header = "| " + " | ".join(columns) + " |"
    sep = "| " + " | ".join("---" for _ in columns) + " |"
    body = []
    for row in selected:
        vals = []
        for col in columns:
            value = row.get(col, "")
            if isinstance(value, float):
                vals.append(f"{value:.6g}")
            else:
                vals.append(str(value))
        body.append("| " + " | ".join(vals) + " |")
    return "\n".join([header, sep, *body])


def _write_report(
    output_dir: Path,
    form_summary: Dict[str, object],
    model_rows: Sequence[Dict[str, object]],
    response_rows: Sequence[Dict[str, object]],
    construction_rows: Sequence[Dict[str, object]],
    separation_rows: Sequence[Dict[str, object]],
) -> Path:
    report = output_dir / "reporte_etapa_5_mejora_fisica_modelo.md"
    text = [
        "# Etapa 5 - Mejora fisica del modelo",
        "",
        "## Objetivo",
        "",
        "Subir la fidelidad estructural desde el modelo MF validado hacia una familia LF/MF/HF utilizable en experimentos y optimizacion.",
        "",
        "## Cambios implementados",
        "",
        "- Cables HF con comportamiento tension-only mediante `ElasticPPGap`.",
        "- Pretensado HF por `InitStrainMaterial`, interpretable como longitud no deformada/deformacion inicial.",
        "- Correccion de rigidez axial por sag con aproximacion tipo Ernst.",
        "- Form-finding iterativo de deformaciones iniciales para acercar fuerzas de servicio a objetivos.",
        "- Fundaciones elasticas en bases de pilonos para HF.",
        "- Ruta de carga por etapas y modelos independientes S1/S2/S3 para revisar construccion por etapas.",
        "- Casos HF selectivos sobre cables criticos de Etapa 4.",
        "",
        "## Resultado LF/MF/HF",
        "",
        _markdown_table(
            model_rows,
            (
                "fidelity",
                "analysis_ok",
                "nodes",
                "elements",
                "cables",
                "deck_step_m",
                "tension_only",
                "sag_ernst",
                "prestress_mode",
                "foundation_flexible",
                "min_deck_uz_m",
                "first_frequency_hz",
            ),
        ),
        "",
        "## Respuesta movil intacta",
        "",
        _markdown_table(
            response_rows,
            (
                "fidelity",
                "moving_steps",
                "moving_min_deck_uz_m",
                "moving_max_abs_deck_uz_m",
                "moving_first_frequency_hz",
            ),
        ),
        "",
        "## Form-finding",
        "",
        f"- Convergio: {form_summary.get('converged')}",
        f"- Iteraciones: {form_summary.get('iterations')}",
        f"- Maximo error relativo de fuerza: {form_summary.get('max_relative_force_error'):.6g}",
        f"- Tolerancia: {form_summary.get('tolerance')}",
        "",
        "## Construccion por etapas",
        "",
        _markdown_table(
            construction_rows,
            (
                "stage",
                "analysis_ok",
                "active_cables",
                "nodes",
                "elements",
                "min_deck_uz_m",
                "max_cable_force_kN",
            ),
        ),
        "",
        "## HF selectivo: area vs pretensado",
        "",
        _markdown_table(
            separation_rows,
            (
                "target",
                "area_signature_norm",
                "prestress_signature_norm",
                "area_vs_prestress_separation_ratio",
            ),
        ),
        "",
        "## Limitaciones tecnicas",
        "",
        "- La catenaria completa aun no se discretiza como cable curvo con multiples elementos; se usa rigidez efectiva tipo Ernst y peso propio nodal.",
        "- La construccion por etapas aun es una ruta incremental y un conjunto de estados S1/S2/S3, no una simulacion historica completa con activacion irreversible de elementos.",
        "- El HF es selectivo por costo computacional; debe reservarse para casos criticos o para validar soluciones candidatas del optimizador.",
        "",
        "## Archivos principales",
        "",
        "- `lf_mf_hf_model_summary.csv`",
        "- `cable_properties_lf_mf_hf.csv`",
        "- `form_finding/form_finding_history.csv`",
        "- `construction/construction_stage_models.csv`",
        "- `hf_selective/hf_area_prestress_separation.csv`",
    ]
    report.write_text("\n".join(text), encoding="utf-8")
    return report


def run_stage5_physics_upgrade(
    output_dir: str | Path,
    n_steps: int = 9,
    selective_steps: int = 9,
    seed: int = 20260624,
) -> Dict[str, object]:
    del seed
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    (output / "modelos").mkdir(exist_ok=True)
    (output / "form_finding").mkdir(exist_ok=True)
    (output / "responses").mkdir(exist_ok=True)
    (output / "construction").mkdir(exist_ok=True)
    (output / "hf_selective").mkdir(exist_ok=True)

    material_rows = _material_law_probe(output / "modelos")
    hf_seed_cfg = config_for_fidelity("HF")
    form_summary = run_form_finding(hf_seed_cfg, output / "form_finding")
    hf_cfg = replace(hf_seed_cfg, cable_initial_strain_overrides=dict(form_summary["strains"]))
    configs = {
        "LF": config_for_fidelity("LF"),
        "MF": config_for_fidelity("MF"),
        "HF": hf_cfg,
    }

    model_rows: List[Dict[str, object]] = []
    cable_rows: List[Dict[str, object]] = []
    stage_log_rows: List[Dict[str, object]] = []
    response_rows: List[Dict[str, object]] = []
    for level, cfg in configs.items():
        summary, props, stage_rows = _summarize_static_model(level, cfg, output / "modelos")
        response = _run_intact_response(level, cfg, output / "responses", n_steps=n_steps)
        model_rows.append(summary)
        cable_rows.extend(props)
        stage_log_rows.extend(stage_rows)
        response_rows.append(response)

    construction_rows = _construction_stage_models(hf_cfg, output / "construction")
    selective_rows, separation_rows = _run_hf_selective_cases(hf_cfg, output / "hf_selective", n_steps=selective_steps)

    _write_rows(output / "lf_mf_hf_model_summary.csv", model_rows)
    _write_rows(output / "lf_mf_hf_moving_response_summary.csv", response_rows)
    _write_rows(output / "cable_properties_lf_mf_hf.csv", cable_rows)
    _write_rows(output / "construction_stage_log_hf.csv", stage_log_rows)
    _write_rows(output / "modelos/material_law_summary.csv", material_rows)

    summary = {
        "output_dir": str(output),
        "form_finding": {k: v for k, v in form_summary.items() if k != "strains"},
        "model_summary_csv": str(output / "lf_mf_hf_model_summary.csv"),
        "moving_response_csv": str(output / "lf_mf_hf_moving_response_summary.csv"),
        "cable_properties_csv": str(output / "cable_properties_lf_mf_hf.csv"),
        "construction_csv": str(output / "construction" / "construction_stage_models.csv"),
        "hf_selective_csv": str(output / "hf_selective" / "hf_selective_case_metrics.csv"),
        "hf_separation_csv": str(output / "hf_selective" / "hf_area_prestress_separation.csv"),
        "selective_cases": selective_rows,
    }
    report = _write_report(output, form_summary, model_rows, response_rows, construction_rows, separation_rows)
    summary["report"] = str(report)
    (output / "summary_stage5.json").write_text(json.dumps(_json_ready(summary), indent=2), encoding="utf-8")
    return summary


def package_stage5(output_dir: str | Path, package_dir: str | Path) -> Dict[str, str]:
    output = Path(output_dir)
    package = Path(package_dir)
    package.mkdir(parents=True, exist_ok=True)
    code_dir = package / "codigo"
    report_dir = package / "reportes"
    code_dir.mkdir(parents=True, exist_ok=True)
    report_dir.mkdir(parents=True, exist_ok=True)

    root = Path(__file__).resolve().parents[1]
    source_files = [
        root / "run_bridge_pinns_pipeline.py",
        root / "bridge_pinns" / "config.py",
        root / "bridge_pinns" / "opensees_model.py",
        root / "bridge_pinns" / "stage5.py",
    ]
    for source in source_files:
        target = code_dir / source.relative_to(root)
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, target)

    for path in [
        output / "reporte_etapa_5_mejora_fisica_modelo.md",
        output / "summary_stage5.json",
        output / "lf_mf_hf_model_summary.csv",
        output / "lf_mf_hf_moving_response_summary.csv",
        output / "cable_properties_lf_mf_hf.csv",
        output / "construction_stage_log_hf.csv",
        output / "form_finding" / "form_finding_history.csv",
        output / "form_finding" / "form_finding_summary.json",
        output / "construction" / "construction_stage_models.csv",
        output / "hf_selective" / "hf_area_prestress_separation.csv",
        output / "hf_selective" / "hf_selective_case_metrics.csv",
    ]:
        if path.exists():
            target = report_dir / path.relative_to(output)
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(path, target)

    manifest = package / "manifest_codigo_etapa_5.md"
    manifest.write_text(
        "\n".join(
            [
                "# Manifest codigo Etapa 5",
                "",
                "Incluye codigo fuente y resultados compactos para la mejora fisica LF/MF/HF.",
                "",
                "- `codigo/bridge_pinns/config.py`",
                "- `codigo/bridge_pinns/opensees_model.py`",
                "- `codigo/bridge_pinns/stage5.py`",
                "- `reportes/reporte_etapa_5_mejora_fisica_modelo.md`",
            ]
        ),
        encoding="utf-8",
    )

    code_zip = package / "codigo_etapa_5_mejora_fisica_modelo.zip"
    with zipfile.ZipFile(code_zip, "w", zipfile.ZIP_DEFLATED) as zf:
        for path in code_dir.rglob("*"):
            if path.is_file():
                zf.write(path, Path("codigo") / path.relative_to(code_dir))

    package_zip = package / "paquete_etapa_5_mejora_fisica_modelo.zip"
    with zipfile.ZipFile(package_zip, "w", zipfile.ZIP_DEFLATED) as zf:
        zf.write(manifest, manifest.name)
        for base in (code_dir, report_dir):
            for path in base.rglob("*"):
                if path.is_file():
                    zf.write(path, base.name / path.relative_to(base))
    return {"code_zip": str(code_zip), "package_zip": str(package_zip), "manifest": str(manifest)}
