"""Stage-6D bearing-focused validation and sensor ablation.

Stage 6C solved most fine localization issues but left bearing stiffness loss
weak. This stage tests whether that weakness comes from sensor observability by
comparing stay-dense, hybrid and support-neighborhood layouts on a bearing-
focused paired dataset.
"""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path
import json
import shutil
import time
import zipfile
from typing import Dict, List, Sequence, Tuple

import numpy as np
import pandas as pd
import torch

from .config import Damage, Scenario, config_for_fidelity, sensor_layout_by_name
from .stage5 import run_form_finding
from .stage6 import TARGET_NAMES, _torch_device
from .stage6b import (
    DAMAGE_TARGET_NAMES,
    SPLIT_ORDER,
    _balanced_localization_scenarios,
    _json_ready,
    _scenario_base,
    _select_hf_records,
    _split_label,
    _write_rows,
)
from .stage6c import (
    MECHANISM_SLICES,
    _evaluate_pairwise,
    _load_stage6c_arrays,
    _prepare_pairwise_arrays,
    _train_pairwise_specialist,
    _write_paired_record,
)


LAYOUT_LABELS = {
    "stay_dense": "Control 6C: tirantes densos",
    "hybrid": "Global-local: tirantes + tablero/pilono",
    "bearing_support": "Apoyos: hybrid + sensores cercanos a apoyos",
}


def _bearing_focus_rows(n_bearing: int, seed: int) -> List[Tuple[Scenario, str, str]]:
    rng = np.random.default_rng(seed + 60_000)
    rows: List[Tuple[Scenario, str, str]] = []
    for j in range(n_bearing):
        split = _split_label(j, n_bearing)
        severity = float(rng.uniform(0.08, 0.82))
        scenario = _scenario_base(
            f"BRG_FOCUS_{j:03d}",
            rng,
            split,
            Damage(bearing_stiffness_scale=max(0.05, 1.0 - severity)),
            nuisance_shift=float(rng.normal(0.0, 0.25)),
        )
        rows.append((scenario, split, "bearing_focus"))
    return rows


def build_stage6d_dataset(
    output_dir: str | Path,
    layout_name: str,
    positives_per_param: int = 3,
    n_d0: int = 36,
    n_combo: int = 18,
    n_bearing: int = 72,
    n_hf: int = 9,
    n_steps: int = 9,
    seed: int = 20260624,
    reuse_dataset: bool = False,
    include_baseline_noise: bool = False,
) -> Path:
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    manifest_path = output / "manifest.csv"
    if reuse_dataset and manifest_path.exists():
        return manifest_path

    rows = _balanced_localization_scenarios(positives_per_param, n_d0, n_combo, seed)
    rows.extend(_bearing_focus_rows(n_bearing, seed))
    hf_ids = _select_hf_records(rows, n_hf)
    layout = sensor_layout_by_name(layout_name)
    mf_cfg = config_for_fidelity("MF")
    hf_seed_cfg = config_for_fidelity("HF")
    form_summary = run_form_finding(hf_seed_cfg, output / "hf_form_finding")
    hf_cfg = replace(hf_seed_cfg, cable_initial_strain_overrides=dict(form_summary["strains"]))

    manifest_rows: List[Dict[str, object]] = []
    for scenario, split, source in rows:
        manifest_rows.append(
            _write_paired_record(
                output,
                scenario,
                mf_cfg,
                "MF",
                split,
                layout,
                n_steps,
                include_noise=True,
                source=source,
                include_baseline_noise=include_baseline_noise,
            )
        )
        if scenario.scenario_id in hf_ids:
            manifest_rows.append(
                _write_paired_record(
                    output,
                    scenario,
                    hf_cfg,
                    "HF",
                    split,
                    layout,
                    n_steps,
                    include_noise=True,
                    source=source,
                    include_baseline_noise=include_baseline_noise,
                )
            )

    manifest = pd.DataFrame(manifest_rows)
    manifest.to_csv(manifest_path, index=False)
    metadata = {
        "stage": "stage_6d_bearing_focused_dataset",
        "layout_name": layout_name,
        "layout_label": LAYOUT_LABELS.get(layout_name, layout_name),
        "pairing": "damaged_response_minus_intact_D0_same_traffic_temperature_fidelity",
        "baseline_reference_noisy": bool(include_baseline_noise),
        "sensor_names": [sensor.name for sensor in layout.sensors],
        "n_sensors": len(layout.sensors),
        "positives_per_param": positives_per_param,
        "n_d0": n_d0,
        "n_combo": n_combo,
        "n_bearing_focus": n_bearing,
        "n_hf": n_hf,
        "n_records": int(len(manifest)),
        "n_steps": n_steps,
        "target_names": list(TARGET_NAMES),
        "damage_target_names": list(DAMAGE_TARGET_NAMES),
        "hf_form_finding": {k: v for k, v in form_summary.items() if k != "strains"},
    }
    (output / "metadata.json").write_text(json.dumps(_json_ready(metadata), indent=2), encoding="utf-8")
    return manifest_path


def _select_rows(metrics: Sequence[Dict[str, object]], layout_name: str, seed: int) -> List[Dict[str, object]]:
    rows: List[Dict[str, object]] = []
    for row in metrics:
        if row["fidelity"] != "ALL":
            continue
        item = dict(row)
        item["layout_name"] = layout_name
        item["layout_label"] = LAYOUT_LABELS.get(layout_name, layout_name)
        item["seed"] = seed
        rows.append(item)
    return rows


def _score_candidate(row: Dict[str, object]) -> float:
    return float(
        3.0 * float(row.get("bearing_f1", 0.0))
        + 1.0 * float(row.get("param_f1", 0.0))
        + 0.8 * float(row.get("top3_localization_hit", 0.0))
        - 2.0 * float(row.get("param_false_positive_rate", 0.0))
        - 0.5 * float(row.get("scenario_false_positive_rate", 0.0))
    )


def _aggregate_comparison(rows: Sequence[Dict[str, object]]) -> List[Dict[str, object]]:
    grouped: Dict[Tuple[str, str], List[Dict[str, object]]] = {}
    for row in rows:
        grouped.setdefault((str(row["layout_name"]), str(row["split"])), []).append(row)
    output: List[Dict[str, object]] = []
    metric_names = [
        "param_f1",
        "param_precision",
        "param_recall",
        "param_false_positive_rate",
        "scenario_f1",
        "scenario_false_positive_rate",
        "top1_localization_hit",
        "top3_localization_hit",
        "bearing_f1",
        "bearing_mae_positive_pct",
        "field_mae_mm",
        "area_f1",
        "prestress_f1",
        "deck_f1",
        "pylon_f1",
    ]
    for (layout_name, split), items in sorted(grouped.items()):
        row: Dict[str, object] = {
            "layout_name": layout_name,
            "layout_label": LAYOUT_LABELS.get(layout_name, layout_name),
            "split": split,
            "n_runs": len(items),
            "n_records_mean": float(np.mean([float(item["n_records"]) for item in items])),
        }
        for name in metric_names:
            values = np.asarray([float(item[name]) for item in items if item.get(name) not in {None, ""}], dtype=float)
            values = values[np.isfinite(values)]
            row[f"{name}_mean"] = float(np.mean(values)) if len(values) else float("nan")
            row[f"{name}_std"] = float(np.std(values, ddof=0)) if len(values) else float("nan")
        row["selection_score"] = _score_candidate(
            {
                "bearing_f1": row["bearing_f1_mean"],
                "param_f1": row["param_f1_mean"],
                "top3_localization_hit": row["top3_localization_hit_mean"],
                "param_false_positive_rate": row["param_false_positive_rate_mean"],
                "scenario_false_positive_rate": row["scenario_false_positive_rate_mean"],
            }
        )
        output.append(row)
    return output


def _write_report(output_dir: Path, summary: Dict[str, object], comparison: Sequence[Dict[str, object]]) -> Path:
    report = output_dir / "reporte_etapa_6d_bearing_ablation.md"
    selected = [row for row in comparison if row["split"] in {"validation", "test", "blind"}]
    best = summary["best"]
    lines = [
        "# Etapa 6D - Ablacion de sensores y foco en apoyos",
        "",
        "## Objetivo",
        "",
        "Probar si la debilidad de `bearing` observada en 6C se debe a falta de observabilidad local. Para eso se compara `stay_dense`, `hybrid` y `bearing_support` sobre un dataset pareado con sobre-muestreo de perdida de rigidez de apoyos.",
        "",
        "## Diseno experimental",
        "",
        f"- Layouts: `{', '.join(summary['layouts'])}`",
        f"- Semillas: `{', '.join(str(s) for s in summary['seeds'])}`",
        f"- Positivos por parametro no-bearing: `{summary['positives_per_param']}`",
        f"- Casos D0: `{summary['n_d0']}`",
        f"- Casos combinados: `{summary['n_combo']}`",
        f"- Casos bearing focalizados: `{summary['n_bearing']}`",
        f"- Anclas HF por layout/semilla: `{summary['n_hf']}`",
        f"- Epocas por corrida: `{summary['epochs']}`",
        f"- GPU: `{summary['gpu_name']}`",
        "",
        "## Resultado comparativo",
        "",
        "| Layout | Split | F1 param | F1 bearing | Top3 | FPR param | F1 esc | Campo MAE mm | Score |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in selected:
        lines.append(
            "| {layout_name} | {split} | {param_f1_mean:.3f} | {bearing_f1_mean:.3f} | {top3_localization_hit_mean:.3f} | {param_false_positive_rate_mean:.3f} | {scenario_f1_mean:.3f} | {field_mae_mm_mean:.3f} | {selection_score:.3f} |".format(
                **row
            )
        )
    lines.extend(
        [
            "",
            "## Mejor configuracion",
            "",
            f"- Layout: `{best['layout_name']}`",
            f"- Split de seleccion: `{best['split']}`",
            f"- F1 bearing: `{best['bearing_f1_mean']:.3f}`",
            f"- F1 parametro: `{best['param_f1_mean']:.3f}`",
            f"- Top3: `{best['top3_localization_hit_mean']:.3f}`",
            f"- Score: `{best['selection_score']:.3f}`",
            "",
            "## Lectura tecnica",
            "",
            "Si `bearing_support` supera a `stay_dense`, entonces la falla de 6C no era principalmente de arquitectura, sino de observabilidad. Si no lo supera, el problema apunta al modelo estructural de apoyo o a la parametrizacion global de rigidez de bearing.",
            "",
            "## Archivos",
            "",
            "- `stage6d_comparison.csv`",
            "- `stage6d_summary.json`",
            "- `layouts/<layout>_seed_<seed>/metrics/stage6c_metrics.csv`",
            "- `layouts/<layout>_seed_<seed>/model/pairwise_specialist_pinn.pt`",
            "",
        ]
    )
    report.write_text("\n".join(lines), encoding="utf-8")
    return report


def run_stage6d_bearing_ablation(
    output_dir: str | Path,
    layouts: Sequence[str] = ("stay_dense", "hybrid", "bearing_support"),
    seeds: Sequence[int] = (20260624,),
    positives_per_param: int = 3,
    n_d0: int = 36,
    n_combo: int = 18,
    n_bearing: int = 72,
    n_hf: int = 9,
    n_steps: int = 9,
    rank: int = 10,
    epochs: int = 170,
    batch_size: int = 48,
    lr: float = 6.0e-4,
    target_param_fpr: float = 0.035,
    target_scenario_fpr: float = 0.30,
    reuse_dataset: bool = False,
    include_baseline_noise: bool = False,
) -> Dict[str, object]:
    started = time.perf_counter()
    output = Path(output_dir)
    layouts_dir = output / "layouts"
    layouts_dir.mkdir(parents=True, exist_ok=True)
    all_metric_rows: List[Dict[str, object]] = []
    run_summaries: List[Dict[str, object]] = []

    for layout_name in layouts:
        sensor_layout_by_name(layout_name)
        for seed in seeds:
            run_dir = layouts_dir / f"{layout_name}_seed_{seed}"
            dataset_dir = run_dir / "dataset"
            model_dir = run_dir / "model"
            metrics_dir = run_dir / "metrics"
            for path in (dataset_dir, model_dir, metrics_dir):
                path.mkdir(parents=True, exist_ok=True)
            manifest = build_stage6d_dataset(
                dataset_dir,
                layout_name=layout_name,
                positives_per_param=positives_per_param,
                n_d0=n_d0,
                n_combo=n_combo,
                n_bearing=n_bearing,
                n_hf=n_hf,
                n_steps=n_steps,
                seed=seed,
                reuse_dataset=reuse_dataset,
                include_baseline_noise=include_baseline_noise,
            )
            arrays = _load_stage6c_arrays(dataset_dir)
            prepared = _prepare_pairwise_arrays(arrays, rank=rank)
            model_info = _train_pairwise_specialist(
                arrays,
                prepared,
                model_dir,
                rank=rank,
                epochs=epochs,
                batch_size=batch_size,
                lr=lr,
                seed=seed,
                group_positive_multipliers={"bearing": 30.0, "deck": 13.0, "pylon": 13.0},
                bearing_positive_sample_weight=2.2,
            )
            metrics, _, thresholds, global_gate = _evaluate_pairwise(
                arrays,
                prepared,
                model_info,
                metrics_dir,
                target_param_fpr=target_param_fpr,
                target_scenario_fpr=target_scenario_fpr,
            )
            all_metric_rows.extend(_select_rows(metrics, layout_name, seed))
            run_summary = {
                "layout_name": layout_name,
                "seed": seed,
                "run_dir": str(run_dir),
                "dataset_manifest": str(manifest),
                "n_records": int(len(arrays["record_ids"])),
                "n_sensors": int(len(arrays["sensor_names"])),
                "mean_threshold": float(np.mean(thresholds)),
                "global_gate": float(global_gate),
                "metrics": metrics,
            }
            (run_dir / "stage6d_run_summary.json").write_text(json.dumps(_json_ready(run_summary), indent=2), encoding="utf-8")
            run_summaries.append(run_summary)

    raw_path = output / "stage6d_runs_all_splits.csv"
    _write_rows(raw_path, all_metric_rows)
    comparison = _aggregate_comparison(all_metric_rows)
    comparison_path = output / "stage6d_comparison.csv"
    _write_rows(comparison_path, comparison)
    selection_pool = [row for row in comparison if row["split"] == "blind"] or [row for row in comparison if row["split"] == "test"] or comparison
    best = max(selection_pool, key=_score_candidate)
    device = _torch_device()
    summary = {
        "stage": "stage_6d_bearing_sensor_ablation",
        "output_dir": str(output),
        "layouts": list(layouts),
        "seeds": list(seeds),
        "positives_per_param": positives_per_param,
        "n_d0": n_d0,
        "n_combo": n_combo,
        "n_bearing": n_bearing,
        "n_hf": n_hf,
        "n_steps": n_steps,
        "rank": rank,
        "epochs": epochs,
        "batch_size": batch_size,
        "lr": lr,
        "target_param_fpr": target_param_fpr,
        "target_scenario_fpr": target_scenario_fpr,
        "baseline_reference_noisy": bool(include_baseline_noise),
        "device": str(device),
        "cuda_available": bool(torch.cuda.is_available()),
        "gpu_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "",
        "runtime_s": float(time.perf_counter() - started),
        "best": best,
        "comparison_csv": str(comparison_path),
        "raw_runs_csv": str(raw_path),
        "runs": run_summaries,
    }
    report = _write_report(output, summary, comparison)
    summary["report"] = str(report)
    (output / "stage6d_summary.json").write_text(json.dumps(_json_ready(summary), indent=2), encoding="utf-8")
    return summary


def package_stage6d(output_dir: str | Path, package_dir: str | Path) -> Dict[str, str]:
    output = Path(output_dir)
    package = Path(package_dir)
    package.mkdir(parents=True, exist_ok=True)
    code_dir = package / "codigo"
    report_dir = package / "reportes"
    if code_dir.exists():
        shutil.rmtree(code_dir)
    if report_dir.exists():
        shutil.rmtree(report_dir)
    code_dir.mkdir(parents=True, exist_ok=True)
    report_dir.mkdir(parents=True, exist_ok=True)

    root = Path(__file__).resolve().parents[1]
    for source in [
        root / "run_bridge_pinns_pipeline.py",
        root / "bridge_pinns" / "__init__.py",
        root / "bridge_pinns" / "config.py",
        root / "bridge_pinns" / "opensees_model.py",
        root / "bridge_pinns" / "stage5.py",
        root / "bridge_pinns" / "stage6.py",
        root / "bridge_pinns" / "stage6b.py",
        root / "bridge_pinns" / "stage6c.py",
        root / "bridge_pinns" / "stage6d.py",
        root / "bridge_pinns" / "scenarios.py",
    ]:
        target = code_dir / source.relative_to(root)
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, target)

    for source in [
        output / "reporte_etapa_6d_bearing_ablation.md",
        output / "stage6d_summary.json",
        output / "stage6d_comparison.csv",
        output / "stage6d_runs_all_splits.csv",
    ]:
        if source.exists():
            shutil.copy2(source, report_dir / source.name)
    for run_dir in (output / "layouts").glob("*_seed_*"):
        for source in [
            run_dir / "stage6d_run_summary.json",
            run_dir / "dataset" / "manifest.csv",
            run_dir / "dataset" / "metadata.json",
            run_dir / "metrics" / "stage6c_metrics.csv",
            run_dir / "metrics" / "stage6c_predictions.csv",
            run_dir / "metrics" / "calibrated_score_thresholds.csv",
            run_dir / "metrics" / "global_gate.json",
            run_dir / "model" / "pairwise_specialist_pinn.pt",
        ]:
            if source.exists():
                target = report_dir / "layouts" / run_dir.name / source.relative_to(run_dir)
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(source, target)

    manifest = package / "manifest_codigo_etapa_6d.md"
    manifest.write_text(
        "\n".join(
            [
                "# Manifest codigo Etapa 6D",
                "",
                "Incluye codigo, reporte, comparacion de layouts y checkpoints para la ablacion focalizada en apoyos.",
                "",
                "- `codigo/bridge_pinns/stage6d.py`",
                "- `codigo/bridge_pinns/stage6c.py`",
                "- `reportes/reporte_etapa_6d_bearing_ablation.md`",
                "- `reportes/stage6d_comparison.csv`",
            ]
        ),
        encoding="utf-8",
    )

    code_zip = package / "codigo_etapa_6d_bearing_ablation.zip"
    with zipfile.ZipFile(code_zip, "w", zipfile.ZIP_DEFLATED) as zf:
        for path in code_dir.rglob("*"):
            if path.is_file():
                zf.write(path, Path("codigo") / path.relative_to(code_dir))

    package_zip = package / "paquete_etapa_6d_bearing_ablation.zip"
    with zipfile.ZipFile(package_zip, "w", zipfile.ZIP_DEFLATED) as zf:
        zf.write(manifest, manifest.name)
        for base in (code_dir, report_dir):
            for path in base.rglob("*"):
                if path.is_file():
                    zf.write(path, base.name / path.relative_to(base))
    return {"code_zip": str(code_zip), "package_zip": str(package_zip), "manifest": str(manifest)}
