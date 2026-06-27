"""Stage-4 sensitivity and identifiability analysis.

The objective is to quantify whether sparse sensors can distinguish cable
area/stiffness loss from cable prestress loss under moving traffic.
"""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path
import csv
import json
import shutil
import zipfile
from typing import Dict, Iterable, List, Sequence, Tuple

import numpy as np
import torch

from .config import Damage, Scenario, SensorLayout, default_config, sensor_layout_by_name
from .opensees_model import run_scenario
from .scenarios import DAMAGE_CABLES


MECHANISMS = ("area_loss", "prestress_loss")
DEFAULT_SEVERITIES = (0.05, 0.10, 0.20)
DEFAULT_LANES = ("left", "center", "right")
DETECTION_Z_THRESHOLD = 3.0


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


def _damage_for(mechanism: str, target: str, severity: float) -> Damage:
    if mechanism == "area_loss":
        return Damage(cable_area_loss={target: severity})
    if mechanism == "prestress_loss":
        return Damage(cable_prestress_loss={target: severity})
    raise ValueError(f"Unsupported mechanism: {mechanism}")


def _scenario_for(lane: str, mechanism: str | None = None, target: str | None = None, severity: float = 0.0) -> Scenario:
    damage = Damage() if mechanism is None or target is None or severity <= 0.0 else _damage_for(mechanism, target, severity)
    return Scenario(
        scenario_id="intact" if mechanism is None else f"{mechanism}_{target}_{severity:g}_{lane}",
        speed_mps=18.0,
        load_scale=1.0,
        lane=lane,
        temperature_uniform_c=5.0,
        deck_gradient_c=4.0,
        cable_temperature_c=6.6,
        damping_ratio=0.01,
        noise_snr_db=40.0,
        dropout_rate=0.0,
        damage=damage,
        seed=20260624,
    )


def _response_vector(result, layout: SensorLayout) -> Tuple[np.ndarray, Dict[str, np.ndarray]]:
    blocks = []
    by_sensor: Dict[str, np.ndarray] = {}
    for sensor in layout.sensors:
        values = np.asarray(result.sensors[sensor.name], dtype=float)
        by_sensor[sensor.name] = values
        blocks.append(values)
    return np.concatenate(blocks), by_sensor


def _noise_scales(baseline_by_lane: Dict[str, Dict[str, np.ndarray]], layout: SensorLayout, snr_db: float) -> Dict[str, float]:
    scales: Dict[str, float] = {}
    for sensor in layout.sensors:
        data = np.concatenate([baseline_by_lane[lane][sensor.name] for lane in baseline_by_lane])
        signal_scale = float(np.nanstd(data))
        if not np.isfinite(signal_scale) or signal_scale < 1.0e-12:
            signal_scale = max(float(np.nanmax(np.abs(data))), 1.0)
        scales[sensor.name] = signal_scale / (10.0 ** (snr_db / 20.0))
    return scales


def _stack_noise_vector(layout: SensorLayout, noise_scales: Dict[str, float], n_steps: int, n_lanes: int) -> np.ndarray:
    lane_block = []
    for sensor in layout.sensors:
        lane_block.append(np.full(n_steps, noise_scales[sensor.name], dtype=float))
    one_lane = np.concatenate(lane_block)
    return np.tile(one_lane, n_lanes)


def _sensor_slices(layout: SensorLayout, n_steps: int, n_lanes: int) -> Dict[str, np.ndarray]:
    slices: Dict[str, List[int]] = {sensor.name: [] for sensor in layout.sensors}
    offset = 0
    for _ in range(n_lanes):
        for sensor in layout.sensors:
            idx = np.arange(offset, offset + n_steps)
            slices[sensor.name].extend(idx.tolist())
            offset += n_steps
    return {name: np.asarray(idx, dtype=int) for name, idx in slices.items()}


def _torch_device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def _cosine_matrix(weighted_jacobian: np.ndarray, device: torch.device) -> np.ndarray:
    j = torch.tensor(weighted_jacobian, dtype=torch.float64, device=device)
    norms = torch.linalg.norm(j, dim=0).clamp_min(1.0e-30)
    jn = j / norms
    corr = jn.T @ jn
    return corr.detach().cpu().numpy()


def _greedy_sensor_selection(
    weighted_sensitivities: Dict[Tuple[str, str], np.ndarray],
    sensor_indices: Dict[str, np.ndarray],
    sensor_names: Sequence[str],
    device: torch.device,
    max_sensors: int = 6,
) -> List[Dict[str, object]]:
    selected: List[str] = []
    rows: List[Dict[str, object]] = []
    columns = [weighted_sensitivities[key] for key in sorted(weighted_sensitivities)]
    full = np.column_stack(columns)
    for rank in range(1, min(max_sensors, len(sensor_names)) + 1):
        best_name = None
        best_score = -np.inf
        best_condition = np.inf
        for candidate in sensor_names:
            if candidate in selected:
                continue
            idx = np.concatenate([sensor_indices[name] for name in selected + [candidate]])
            j = torch.tensor(full[idx, :], dtype=torch.float64, device=device)
            fisher = j.T @ j + 1.0e-8 * torch.eye(j.shape[1], dtype=torch.float64, device=device)
            sign, logdet = torch.linalg.slogdet(fisher)
            score = float(logdet.detach().cpu()) if int(sign.detach().cpu()) > 0 else -np.inf
            singular = torch.linalg.svdvals(j)
            condition = float((singular[0] / singular[-1].clamp_min(1.0e-12)).detach().cpu()) if len(singular) else np.inf
            if score > best_score:
                best_score = score
                best_name = candidate
                best_condition = condition
        if best_name is None:
            break
        selected.append(best_name)
        rows.append(
            {
                "rank": rank,
                "sensor": best_name,
                "cumulative_logdet": best_score,
                "condition_number": best_condition,
                "selected_set": ";".join(selected),
            }
        )
    return rows


def _safe_ratio(numerator: float, denominator: float) -> float:
    return float(numerator / max(abs(denominator), 1.0e-30))


def run_identifiability_analysis(
    output_dir: str | Path,
    n_steps: int = 21,
    severities: Sequence[float] = DEFAULT_SEVERITIES,
    targets: Sequence[str] = DAMAGE_CABLES,
    lanes: Sequence[str] = DEFAULT_LANES,
    snr_db: float = 40.0,
    detection_z: float = DETECTION_Z_THRESHOLD,
    layout_name: str = "base",
) -> Dict[str, object]:
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    layout = sensor_layout_by_name(layout_name)
    cfg = default_config()
    device = _torch_device()

    baseline_vectors: Dict[str, np.ndarray] = {}
    baseline_by_lane: Dict[str, Dict[str, np.ndarray]] = {}
    for lane in lanes:
        result = run_scenario(cfg, _scenario_for(lane), layout, n_steps=n_steps, include_noise=False)
        vector, by_sensor = _response_vector(result, layout)
        baseline_vectors[lane] = vector
        baseline_by_lane[lane] = by_sensor

    noise_scales = _noise_scales(baseline_by_lane, layout, snr_db)
    noise_vector = _stack_noise_vector(layout, noise_scales, n_steps=n_steps, n_lanes=len(lanes))
    sensor_indices = _sensor_slices(layout, n_steps=n_steps, n_lanes=len(lanes))
    sensor_names = [sensor.name for sensor in layout.sensors]

    baseline_concat = np.concatenate([baseline_vectors[lane] for lane in lanes])
    signature_rows: List[Dict[str, object]] = []
    sensor_contrib: Dict[Tuple[str, str, float], Dict[str, float]] = {}
    weighted_signatures: Dict[Tuple[str, str, float], np.ndarray] = {}
    unit_sensitivities: Dict[Tuple[str, str], List[np.ndarray]] = {}

    for target in targets:
        for mechanism in MECHANISMS:
            for severity in severities:
                damaged_blocks = []
                for lane in lanes:
                    scenario = _scenario_for(lane, mechanism, target, severity)
                    result = run_scenario(cfg, scenario, layout, n_steps=n_steps, include_noise=False)
                    vector, _ = _response_vector(result, layout)
                    damaged_blocks.append(vector)
                damaged = np.concatenate(damaged_blocks)
                delta = damaged - baseline_concat
                weighted = delta / noise_vector
                weighted_signatures[(mechanism, target, severity)] = weighted
                unit_sensitivities.setdefault((mechanism, target), []).append(weighted / severity)
                z_norm = float(np.sqrt(np.mean(weighted**2)))
                l2_norm = float(np.linalg.norm(delta))
                detected = z_norm >= detection_z
                contributions: Dict[str, float] = {}
                for sensor_name, idx in sensor_indices.items():
                    contributions[sensor_name] = float(np.sqrt(np.mean(weighted[idx] ** 2)))
                sensor_contrib[(mechanism, target, severity)] = contributions
                best_sensor = max(contributions, key=contributions.get)
                signature_rows.append(
                    {
                        "mechanism": mechanism,
                        "target": target,
                        "severity": severity,
                        "z_norm_all_sensors": z_norm,
                        "l2_response_norm": l2_norm,
                        "detected": int(detected),
                        "best_sensor": best_sensor,
                        "best_sensor_z_norm": contributions[best_sensor],
                    }
                )

    sensitivity_columns: Dict[Tuple[str, str], np.ndarray] = {
        key: np.mean(np.column_stack(values), axis=1) for key, values in unit_sensitivities.items()
    }
    keys = sorted(sensitivity_columns)
    weighted_jacobian = np.column_stack([sensitivity_columns[key] for key in keys])
    corr = _cosine_matrix(weighted_jacobian, device)

    correlation_rows: List[Dict[str, object]] = []
    for i, key_i in enumerate(keys):
        for j, key_j in enumerate(keys):
            correlation_rows.append(
                {
                    "param_i": f"{key_i[0]}:{key_i[1]}",
                    "param_j": f"{key_j[0]}:{key_j[1]}",
                    "correlation": float(corr[i, j]),
                    "abs_correlation": float(abs(corr[i, j])),
                }
            )

    area_vs_prestress_rows: List[Dict[str, object]] = []
    for target in targets:
        area_key = ("area_loss", target)
        prestress_key = ("prestress_loss", target)
        if area_key not in sensitivity_columns or prestress_key not in sensitivity_columns:
            continue
        a = sensitivity_columns[area_key]
        p = sensitivity_columns[prestress_key]
        cosine = float(np.dot(a, p) / max(np.linalg.norm(a) * np.linalg.norm(p), 1.0e-30))
        separation = float(np.sqrt(np.mean(((a - p)) ** 2)))
        area_norm = float(np.sqrt(np.mean(a**2)))
        prestress_norm = float(np.sqrt(np.mean(p**2)))
        area_to_prestress = _safe_ratio(area_norm, prestress_norm)
        area_vs_prestress_rows.append(
            {
                "target": target,
                "cosine_similarity": cosine,
                "abs_cosine_similarity": abs(cosine),
                "unit_signature_separation_z": separation,
                "area_unit_sensitivity_z": area_norm,
                "prestress_unit_sensitivity_z": prestress_norm,
                "area_to_prestress_sensitivity_ratio": area_to_prestress,
                "indistinguishable_flag": int(abs(cosine) >= 0.95 or separation < 2.0),
            }
        )

    sensor_rows: List[Dict[str, object]] = []
    for sensor_name in sensor_names:
        idx = sensor_indices[sensor_name]
        fisher = float(np.sum(weighted_jacobian[idx, :] ** 2))
        separation_values = []
        for target in targets:
            a = sensitivity_columns.get(("area_loss", target))
            p = sensitivity_columns.get(("prestress_loss", target))
            if a is not None and p is not None:
                separation_values.append(float(np.sqrt(np.mean((a[idx] - p[idx]) ** 2))))
        sensor_rows.append(
            {
                "sensor": sensor_name,
                "kind": next(sensor.kind for sensor in layout.sensors if sensor.name == sensor_name),
                "target": next(sensor.target for sensor in layout.sensors if sensor.name == sensor_name),
                "fisher_score": fisher,
                "mean_area_prestress_separation_z": float(np.mean(separation_values)) if separation_values else 0.0,
            }
        )
    max_fisher = max(row["fisher_score"] for row in sensor_rows) if sensor_rows else 1.0
    for row in sensor_rows:
        row["normalized_fisher_score"] = float(row["fisher_score"] / max(max_fisher, 1.0e-30))
    sensor_rows.sort(key=lambda r: (r["fisher_score"], r["mean_area_prestress_separation_z"]), reverse=True)

    detectability_rows: List[Dict[str, object]] = []
    for target in targets:
        for mechanism in MECHANISMS:
            detections = {}
            min_detectable = None
            for severity in severities:
                row = next(
                    r
                    for r in signature_rows
                    if r["target"] == target and r["mechanism"] == mechanism and abs(float(r["severity"]) - severity) < 1.0e-12
                )
                detections[f"detected_{int(round(100 * severity))}pct"] = int(row["detected"])
                if row["detected"] and min_detectable is None:
                    min_detectable = severity
            detectability_rows.append(
                {
                    "mechanism": mechanism,
                    "target": target,
                    "min_detectable_severity": min_detectable if min_detectable is not None else "",
                    **detections,
                }
            )

    greedy_rows = _greedy_sensor_selection(
        sensitivity_columns,
        sensor_indices,
        sensor_names,
        device=device,
        max_sensors=min(6, len(sensor_names)),
    )

    _write_rows(output / "sensitivity_signatures.csv", signature_rows)
    _write_rows(output / "sensor_ranking.csv", sensor_rows)
    _write_rows(output / "parameter_correlation.csv", correlation_rows)
    _write_rows(output / "area_vs_prestress_identifiability.csv", area_vs_prestress_rows)
    _write_rows(output / "detectability_thresholds.csv", detectability_rows)
    _write_rows(output / "recommended_sensors.csv", greedy_rows)
    (output / "sensitivity_matrix.npz").write_bytes(
        _npz_bytes(
            weighted_jacobian=weighted_jacobian,
            correlation=corr,
            parameter_names=np.array([f"{key[0]}:{key[1]}" for key in keys]),
            sensor_names=np.array(sensor_names),
        )
    )

    detectable_counts = {
        f"{int(round(100 * severity))}pct": int(sum(1 for row in signature_rows if row["severity"] == severity and row["detected"]))
        for severity in severities
    }
    total_per_severity = len(targets) * len(MECHANISMS)
    confounded_targets = [row["target"] for row in area_vs_prestress_rows if row["indistinguishable_flag"]]
    summary = {
        "stage": "stage_4_sensitivity_identifiability",
        "output_dir": str(output),
        "torch_version": torch.__version__,
        "cuda_available": bool(torch.cuda.is_available()),
        "device": str(device),
        "gpu_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "",
        "n_targets": len(targets),
        "targets": list(targets),
        "layout_name": layout_name,
        "n_sensors": len(layout.sensors),
        "sensor_names": sensor_names,
        "n_steps": n_steps,
        "lanes": list(lanes),
        "severities": list(severities),
        "snr_db": snr_db,
        "detection_z_threshold": detection_z,
        "detectable_counts": detectable_counts,
        "total_cases_per_severity": total_per_severity,
        "best_sensors": sensor_rows[:6],
        "recommended_sensors": greedy_rows,
        "confounded_area_vs_prestress_targets": confounded_targets,
        "mean_abs_area_vs_prestress_cosine": float(np.mean([row["abs_cosine_similarity"] for row in area_vs_prestress_rows])),
    }
    (output / "identifiability_summary.json").write_text(json.dumps(_json_ready(summary), indent=2), encoding="utf-8")
    _write_report(output, summary, sensor_rows, area_vs_prestress_rows, detectability_rows)
    return summary


def _npz_bytes(**arrays) -> bytes:
    import io

    buffer = io.BytesIO()
    np.savez_compressed(buffer, **arrays)
    return buffer.getvalue()


def _write_report(
    output: Path,
    summary: Dict[str, object],
    sensor_rows: List[Dict[str, object]],
    area_vs_prestress_rows: List[Dict[str, object]],
    detectability_rows: List[Dict[str, object]],
) -> Path:
    lines = [
        "# Reporte Etapa 4: Sensibilidad e Identificabilidad",
        "",
        "Fecha tecnica: 2026-06-25",
        "",
        "## Configuracion",
        "",
        f"- GPU/PyTorch: `{summary['device']}`",
        f"- CUDA disponible: `{summary['cuda_available']}`",
        f"- GPU: `{summary['gpu_name']}`",
        f"- Layout sensores: `{summary['layout_name']}`",
        f"- Numero de sensores: `{summary['n_sensors']}`",
        f"- Tirantes evaluados: `{summary['n_targets']}`",
        f"- Posiciones de vehiculo: `{summary['n_steps']}`",
        f"- Carriles: `{', '.join(summary['lanes'])}`",
        f"- Severidades: `{', '.join(str(s) for s in summary['severities'])}`",
        f"- SNR de referencia: `{summary['snr_db']} dB`",
        f"- Umbral de deteccion normalizado: `{summary['detection_z_threshold']}`",
        "",
        "## Sensores mas informativos",
        "",
        "| Rank | Sensor | Tipo | Fisher normalizado | Separacion area/prestres |",
        "|---:|---|---|---:|---:|",
    ]
    for i, row in enumerate(sensor_rows[:8], start=1):
        lines.append(
            f"| {i} | {row['sensor']} | {row['kind']} | {row['normalized_fisher_score']:.3f} | {row['mean_area_prestress_separation_z']:.3f} |"
        )

    lines.extend(
        [
            "",
            "## Area vs pretensado",
            "",
            "| Tirante | cos(area,pretensado) | Separacion z | Flag indistinguible |",
            "|---|---:|---:|---:|",
        ]
    )
    for row in area_vs_prestress_rows:
        lines.append(
            f"| {row['target']} | {row['cosine_similarity']:.3f} | {row['unit_signature_separation_z']:.3f} | {row['indistinguishable_flag']} |"
        )

    lines.extend(
        [
            "",
            "## Umbral minimo detectable",
            "",
            "| Mecanismo | Tirante | Min detectable | 5% | 10% | 20% |",
            "|---|---|---:|---:|---:|---:|",
        ]
    )
    for row in detectability_rows:
        lines.append(
            "| {mechanism} | {target} | {min_detectable_severity} | {d5} | {d10} | {d20} |".format(
                mechanism=row["mechanism"],
                target=row["target"],
                min_detectable_severity=row["min_detectable_severity"],
                d5=row.get("detected_5pct", ""),
                d10=row.get("detected_10pct", ""),
                d20=row.get("detected_20pct", ""),
            )
        )

    lines.extend(
        [
            "",
            "## Lectura tecnica",
            "",
            "La matriz de sensibilidad compara respuestas normalizadas por ruido de referencia.",
            "Correlaciones altas entre columnas indican mecanismos potencialmente indistinguibles.",
            "El ranking de sensores debe interpretarse como configuracion inicial defendible, no como diseno optimo final.",
            "",
            "## Archivos",
            "",
            "- `sensitivity_signatures.csv`",
            "- `sensor_ranking.csv`",
            "- `parameter_correlation.csv`",
            "- `area_vs_prestress_identifiability.csv`",
            "- `detectability_thresholds.csv`",
            "- `recommended_sensors.csv`",
            "- `sensitivity_matrix.npz`",
            "- `identifiability_summary.json`",
            "",
        ]
    )
    path = output / "reporte_etapa_4_sensibilidad_identificabilidad.md"
    path.write_text("\n".join(lines), encoding="utf-8")
    return path


ALTERNATIVE_RATIONALE = {
    "base": {
        "label": "A_base_sparse",
        "rationale": "Representa la instrumentacion escasa actual: desplazamientos de tablero, derivas de pilono y pocas fuerzas de tirantes.",
    },
    "stay_dense": {
        "label": "B_stay_force_dense",
        "rationale": "Agrega pares de fuerzas en tirantes porque area y pretensado modifican primero la redistribucion axial local.",
    },
    "hybrid": {
        "label": "C_hybrid_global_local",
        "rationale": "Combina fuerzas de tirantes con desplazamientos verticales/laterales para capturar redistribucion global, torsion y respuesta de pilonos.",
    },
}


def _read_csv_rows(path: Path) -> List[Dict[str, str]]:
    with path.open("r", encoding="utf-8") as file:
        return list(csv.DictReader(file))


def _alternative_score(summary: Dict[str, object], output_dir: Path) -> Dict[str, float]:
    ident_rows = _read_csv_rows(output_dir / "area_vs_prestress_identifiability.csv")
    sensor_rows = _read_csv_rows(output_dir / "sensor_ranking.csv")
    rec_rows = _read_csv_rows(output_dir / "recommended_sensors.csv")
    confounded = len(summary["confounded_area_vs_prestress_targets"])
    mean_cos = float(summary["mean_abs_area_vs_prestress_cosine"])
    mean_sep = float(np.mean([float(r["unit_signature_separation_z"]) for r in ident_rows]))
    mean_fisher_top6 = float(np.mean([float(r["normalized_fisher_score"]) for r in sensor_rows[:6]]))
    final_condition = float(rec_rows[-1]["condition_number"]) if rec_rows else float("inf")
    detectable_5 = float(summary["detectable_counts"]["5pct"]) / float(summary["total_cases_per_severity"])
    n_sensors = float(summary["n_sensors"])
    score = (
        100.0 * detectable_5
        + 30.0 * (1.0 - confounded / max(len(ident_rows), 1))
        + 20.0 * (1.0 - mean_cos)
        + 10.0 * np.tanh(mean_sep / 100.0)
        + 5.0 * mean_fisher_top6
        - 0.15 * n_sensors
        - 2.0 * np.log10(max(final_condition, 1.0)) / 10.0
    )
    return {
        "score": float(score),
        "detectable_5_fraction": detectable_5,
        "confounded_count": float(confounded),
        "mean_abs_area_prestress_cosine": mean_cos,
        "mean_area_prestress_separation_z": mean_sep,
        "mean_top6_fisher": mean_fisher_top6,
        "final_condition_number": final_condition,
        "n_sensors": n_sensors,
    }


def compare_sensor_alternatives(
    output_dir: str | Path,
    n_steps: int = 21,
    severities: Sequence[float] = DEFAULT_SEVERITIES,
    targets: Sequence[str] = DAMAGE_CABLES,
    lanes: Sequence[str] = DEFAULT_LANES,
    snr_db: float = 40.0,
    detection_z: float = DETECTION_Z_THRESHOLD,
    alternatives: Sequence[str] = ("base", "stay_dense", "hybrid"),
) -> Dict[str, object]:
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    rows: List[Dict[str, object]] = []
    summaries: Dict[str, Dict[str, object]] = {}
    for alternative in alternatives:
        alt_dir = output / alternative
        summary = run_identifiability_analysis(
            alt_dir,
            n_steps=n_steps,
            severities=severities,
            targets=targets,
            lanes=lanes,
            snr_db=snr_db,
            detection_z=detection_z,
            layout_name=alternative,
        )
        metrics = _alternative_score(summary, alt_dir)
        rationale = ALTERNATIVE_RATIONALE[alternative]
        row = {
            "alternative": alternative,
            "label": rationale["label"],
            "rationale": rationale["rationale"],
            **metrics,
        }
        rows.append(row)
        summaries[alternative] = summary

    rows.sort(key=lambda r: r["score"], reverse=True)
    best = rows[0]
    _write_rows(output / "alternative_comparison.csv", rows)
    report = _write_alternative_report(output, rows)
    summary = {
        "stage": "stage_4_sensor_alternative_comparison",
        "output_dir": str(output),
        "best_alternative": best["alternative"],
        "best_label": best["label"],
        "best_score": best["score"],
        "alternatives": rows,
        "report": str(report),
        "cuda_available": bool(torch.cuda.is_available()),
        "device": str(_torch_device()),
        "gpu_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "",
    }
    (output / "alternative_comparison_summary.json").write_text(json.dumps(_json_ready(summary), indent=2), encoding="utf-8")
    return summary


def _write_alternative_report(output: Path, rows: List[Dict[str, object]]) -> Path:
    best = rows[0]
    lines = [
        "# Comparacion de alternativas de sensores: Etapa 4",
        "",
        "Fecha tecnica: 2026-06-25",
        "",
        "## Alternativas probadas",
        "",
        "| Alternativa | Fundamento | Sensores | Score | Confundidos | cos medio | Sep z media |",
        "|---|---|---:|---:|---:|---:|---:|",
    ]
    for row in rows:
        lines.append(
            "| {label} | {rationale} | {n_sensors:.0f} | {score:.2f} | {confounded_count:.0f} | {mean_abs_area_prestress_cosine:.3f} | {mean_area_prestress_separation_z:.2f} |".format(
                **row
            )
        )
    lines.extend(
        [
            "",
            "## Seleccion",
            "",
            f"Alternativa seleccionada: `{best['label']}`.",
            "",
            "Criterio: maximizar detectabilidad y separacion area/pretensado, reducir correlacion/condicionamiento y penalizar instrumentacion excesiva.",
            "",
            "## Lectura tecnica",
            "",
            "Si una alternativa mejora la separacion pero mantiene correlaciones cercanas a 1.0 en tirantes interiores,",
            "eso indica que se requiere otro tipo de observable o excitacion, no solo mas sensores del mismo tipo.",
            "",
        ]
    )
    path = output / "reporte_comparacion_alternativas_sensores.md"
    path.write_text("\n".join(lines), encoding="utf-8")
    return path


def package_identifiability(output_dir: str | Path, package_dir: str | Path) -> Dict[str, str]:
    output = Path(output_dir)
    package = Path(package_dir)
    package.mkdir(parents=True, exist_ok=True)
    code_dir = package / "codigo_fuente"
    reports_dir = package / "reportes"
    if code_dir.exists():
        shutil.rmtree(code_dir)
    if reports_dir.exists():
        shutil.rmtree(reports_dir)
    code_dir.mkdir(parents=True, exist_ok=True)
    reports_dir.mkdir(parents=True, exist_ok=True)

    project_root = Path(__file__).resolve().parents[1]
    shutil.copytree(
        project_root / "bridge_pinns",
        code_dir / "bridge_pinns",
        dirs_exist_ok=True,
        ignore=shutil.ignore_patterns("__pycache__"),
    )
    for name in (
        "run_bridge_pinns_pipeline.py",
        "verificar_entorno.py",
        "requirements-opensees-pytorch.txt",
        "README.md",
        "puente_atirantado_dinamico.py",
        "experimentos_optimizacion.py",
        "ejemplo_evaluacion_optimizador.py",
        "analisis_codigo_original.md",
    ):
        source = project_root / name
        if source.exists():
            shutil.copy2(source, code_dir / name)

    for source in output.rglob("*"):
        if source.is_file() and source.suffix.lower() in {".csv", ".json", ".md", ".npz"}:
            destination = reports_dir / source.relative_to(output)
            destination.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(source, destination)

    manifest = package / "manifest_codigo_etapa_4.md"
    manifest.write_text(
        "\n".join(
            [
                "# Manifiesto de codigo: Etapa 4 Sensibilidad e Identificabilidad",
                "",
                "Incluye codigo fuente, reportes y matrices compactas de sensibilidad.",
                "",
                "Comando principal:",
                "",
                "```powershell",
                ".\\.venv\\Scripts\\python.exe .\\run_bridge_pinns_pipeline.py identifiability-stage4 --steps 21 --output-dir C:\\Investigación\\Puente\\etapa_4_sensibilidad_identificabilidad\\corrida",
                "```",
                "",
            ]
        ),
        encoding="utf-8",
    )

    code_zip = package / "codigo_etapa_4_sensibilidad_identificabilidad.zip"
    full_zip = package / "paquete_etapa_4_sensibilidad_identificabilidad.zip"
    shutil.make_archive(str(code_zip.with_suffix("")), "zip", code_dir)
    if full_zip.exists():
        full_zip.unlink()
    with zipfile.ZipFile(full_zip, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.write(code_zip, code_zip.name)
        zf.write(manifest, manifest.name)
        for path in reports_dir.rglob("*"):
            if path.is_file():
                zf.write(path, Path("reportes") / path.relative_to(reports_dir))
    return {"code_zip": str(code_zip), "package_zip": str(full_zip), "manifest": str(manifest)}
