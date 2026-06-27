"""Stage-5B comparison of high-fidelity physics alternatives."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path
import json
import shutil
import time
import zipfile
from typing import Dict, List, Sequence

import numpy as np

from .config import BridgeConfig3D, config_for_fidelity
from .stage5 import (
    _json_ready,
    _markdown_table,
    _run_hf_selective_cases,
    _run_intact_response,
    _summarize_static_model,
    _write_rows,
    run_form_finding,
)


def _variant_seed_configs() -> List[Dict[str, object]]:
    hf = config_for_fidelity("HF")
    return [
        {
            "variant": "A_hf_baseline",
            "short_name": "HF baseline",
            "hypothesis": "Modelo HF de Etapa 5: tension-only, Ernst, pretensado por deformacion inicial y fundaciones flexibles.",
            "physics_rank": 0.75,
            "config": hf,
        },
        {
            "variant": "B_hf_fixed_foundation",
            "short_name": "HF base rigida",
            "hypothesis": "Aisla el efecto de las fundaciones: misma fisica de tirantes, pero bases de pilonos rigidas.",
            "physics_rank": 0.65,
            "config": replace(hf, foundation_flexible=False),
        },
        {
            "variant": "C_hf_catenary_4seg",
            "short_name": "HF catenaria 4 segmentos",
            "hypothesis": "Aproxima sag/catenaria geometrica con 4 segmentos por tirante, manteniendo tension-only y pretensado inicial.",
            "physics_rank": 1.00,
            "config": replace(
                hf,
                cable_discretization_segments=4,
                cable_catenary_sag_ratio=1.0 / 500.0,
                form_finding_iterations=20,
            ),
        },
    ]


def _calibrate_variant(cfg: BridgeConfig3D, output_dir: Path) -> tuple[BridgeConfig3D, Dict[str, object]]:
    form_summary = run_form_finding(cfg, output_dir / "form_finding")
    calibrated = replace(cfg, cable_initial_strain_overrides=dict(form_summary["strains"]))
    return calibrated, form_summary


def _summarize_separation(rows: Sequence[Dict[str, object]]) -> Dict[str, float]:
    values = np.array([float(row["area_vs_prestress_separation_ratio"]) for row in rows], dtype=float)
    return {
        "mean_separation_ratio": float(np.nanmean(values)) if len(values) else float("nan"),
        "min_separation_ratio": float(np.nanmin(values)) if len(values) else float("nan"),
        "max_separation_ratio": float(np.nanmax(values)) if len(values) else float("nan"),
    }


def _add_decision_scores(rows: List[Dict[str, object]]) -> None:
    feasible_rows = [row for row in rows if bool(row["feasible"])]
    if not feasible_rows:
        for row in rows:
            row["decision_score"] = 0.0
        return
    max_sep = max(float(row["mean_separation_ratio"]) for row in feasible_rows)
    min_runtime = min(float(row["total_runtime_s"]) for row in feasible_rows)
    baseline_deflection = abs(float(rows[0]["moving_max_abs_deck_uz_m"])) or 1.0
    baseline_frequency = abs(float(rows[0]["moving_first_frequency_hz"])) or 1.0
    for row in rows:
        modal_shift = abs(float(row["moving_first_frequency_hz"]) - baseline_frequency) / baseline_frequency
        row["first_frequency_shift_vs_baseline"] = float(modal_shift)
        row["local_mode_risk"] = bool(modal_shift > 0.15)
        if not bool(row["feasible"]):
            row["decision_score"] = 0.0
            continue
        sep_score = float(row["mean_separation_ratio"]) / max(max_sep, 1.0e-12)
        time_score = min_runtime / max(float(row["total_runtime_s"]), 1.0e-12)
        physics_score = float(row["physics_rank"])
        response_penalty = abs(float(row["moving_max_abs_deck_uz_m"]) - baseline_deflection) / baseline_deflection
        local_mode_penalty = 25.0 if bool(row["local_mode_risk"]) else 0.0
        row["decision_score"] = float(
            100.0 * (0.40 * sep_score + 0.25 * time_score + 0.20 * physics_score + 0.15) - 15.0 * response_penalty
            - 30.0 * modal_shift
            - local_mode_penalty
        )


def _recommendation(rows: Sequence[Dict[str, object]]) -> Dict[str, object]:
    by_variant = {str(row["variant"]): row for row in rows}
    baseline = by_variant["A_hf_baseline"]
    fixed = by_variant["B_hf_fixed_foundation"]
    cat = by_variant["C_hf_catenary_4seg"]
    base_sep = float(baseline["mean_separation_ratio"])
    fixed_gain = float(fixed["mean_separation_ratio"]) / max(base_sep, 1.0e-12) - 1.0
    cat_gain = float(cat["mean_separation_ratio"]) / max(base_sep, 1.0e-12) - 1.0
    base_time = float(baseline["total_runtime_s"])
    cat_time_ratio = float(cat["total_runtime_s"]) / max(base_time, 1.0e-12)
    cat_modal_shift = float(cat.get("first_frequency_shift_vs_baseline", 0.0))
    cat_local_mode_risk = bool(cat.get("local_mode_risk", False))

    if bool(cat["feasible"]) and cat_gain >= 0.10 and not cat_local_mode_risk:
        selected = "C_hf_catenary_4seg"
        rationale = "La catenaria aproximada mejora la separacion area/pretensado en al menos 10% y converge; se justifica como HF principal."
    elif bool(fixed["feasible"]) and fixed_gain >= 0.05 and float(fixed["total_runtime_s"]) <= 1.15 * base_time:
        selected = "B_hf_fixed_foundation"
        rationale = "La base rigida mejora la separacion con costo similar; conviene usarla si se busca eficiencia y el efecto de fundacion no es objeto de estudio."
    else:
        selected = "A_hf_baseline"
        rationale = (
            "El HF baseline es la opcion de produccion: converge, mantiene fundaciones flexibles y la catenaria aproximada "
            "no mejora la separacion lo suficiente para reemplazarlo. La variante catenaria queda como validacion selectiva "
            "porque agrega fidelidad geometrica, pero puede introducir modos locales de tirantes segmentados."
        )
    return {
        "selected_for_optimization": selected,
        "selected_for_selective_validation": "C_hf_catenary_4seg" if bool(cat["feasible"]) else selected,
        "baseline_to_fixed_separation_gain": fixed_gain,
        "baseline_to_catenary_separation_gain": cat_gain,
        "catenary_runtime_ratio_vs_baseline": cat_time_ratio,
        "catenary_first_frequency_shift_vs_baseline": cat_modal_shift,
        "catenary_local_mode_risk": cat_local_mode_risk,
        "rationale": rationale,
    }


def _write_stage5b_report(
    output_dir: Path,
    variant_rows: Sequence[Dict[str, object]],
    separation_rows: Sequence[Dict[str, object]],
    recommendation: Dict[str, object],
) -> Path:
    report = output_dir / "reporte_etapa_5b_comparacion_configuraciones_fisicas.md"
    text = [
        "# Etapa 5B - Comparacion de configuraciones fisicas HF",
        "",
        "## Objetivo",
        "",
        "Evaluar si conviene mantener el HF propuesto en Etapa 5 o reemplazarlo por una configuracion fisica alternativa antes de usarlo en optimizacion y experimentos extensos.",
        "",
        "## Alternativas evaluadas",
        "",
        "- **A_hf_baseline**: modelo HF actual con tirantes tension-only, Ernst, pretensado por deformacion inicial, form-finding y fundaciones flexibles.",
        "- **B_hf_fixed_foundation**: igual a A, pero con bases de pilonos rigidas para aislar el efecto de la fundacion.",
        "- **C_hf_catenary_4seg**: igual a A, pero cada tirante se discretiza en 4 segmentos con sag geometrico parabolico aproximado.",
        "",
        "## Criterios de decision",
        "",
        "- Convergencia del form-finding y de los analisis estaticos.",
        "- Tirantes en traccion positiva bajo servicio.",
        "- Separacion de firmas area vs perdida de pretensado en cables criticos de Etapa 4.",
        "- Costo computacional relativo.",
        "- Fidelidad fisica adicional que sea defendible para un modelo HF.",
        "",
        "## Resumen comparativo",
        "",
        _markdown_table(
            variant_rows,
            (
                "variant",
                "form_converged",
                "analysis_ok",
                "nodes",
                "elements",
                "total_cable_segments",
                "max_catenary_sag_m",
                "min_cable_force_kN",
                "moving_max_abs_deck_uz_m",
                "moving_first_frequency_hz",
                "first_frequency_shift_vs_baseline",
                "local_mode_risk",
                "mean_separation_ratio",
                "total_runtime_s",
                "decision_score",
            ),
        ),
        "",
        "## Separacion area vs pretensado",
        "",
        _markdown_table(
            separation_rows,
            (
                "variant",
                "target",
                "area_signature_norm",
                "prestress_signature_norm",
                "area_vs_prestress_separation_ratio",
            ),
        ),
        "",
        "## Recomendacion",
        "",
        f"- Modelo recomendado para optimizacion: **{recommendation['selected_for_optimization']}**.",
        f"- Modelo recomendado para validacion HF selectiva: **{recommendation['selected_for_selective_validation']}**.",
        f"- Ganancia separacion base rigida vs baseline: {recommendation['baseline_to_fixed_separation_gain']:.2%}.",
        f"- Ganancia separacion catenaria vs baseline: {recommendation['baseline_to_catenary_separation_gain']:.2%}.",
        f"- Tiempo medido catenaria vs baseline: {recommendation['catenary_runtime_ratio_vs_baseline']:.2f}x.",
        f"- Cambio primera frecuencia catenaria vs baseline: {recommendation['catenary_first_frequency_shift_vs_baseline']:.2%}.",
        f"- Riesgo de modo local en catenaria: {recommendation['catenary_local_mode_risk']}.",
        "",
        str(recommendation["rationale"]),
        "",
        "## Interpretacion para escritura",
        "",
        "La configuracion A queda como modelo HF de produccion porque mantiene fundaciones flexibles, conserva una respuesta modal global comparable y no pierde identificabilidad. La configuracion C queda documentada como modelo HF selectivo para validar candidatos criticos, porque incorpora sag geometrico explicito, aunque debe tratarse con cuidado si aparecen modos locales de tirantes segmentados.",
        "",
        "## Archivos principales",
        "",
        "- `stage5b_variant_summary.csv`",
        "- `stage5b_area_prestress_separation.csv`",
        "- `stage5b_decision_matrix.csv`",
        "- `variants/*/form_finding/form_finding_history.csv`",
        "- `variants/*/hf_selective/hf_selective_case_metrics.csv`",
    ]
    report.write_text("\n".join(text), encoding="utf-8")
    return report


def run_stage5b_physics_alternatives(
    output_dir: str | Path,
    n_steps: int = 7,
    selective_steps: int = 7,
    seed: int = 20260624,
) -> Dict[str, object]:
    del seed
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    variants_dir = output / "variants"
    variants_dir.mkdir(exist_ok=True)

    variant_rows: List[Dict[str, object]] = []
    cable_rows: List[Dict[str, object]] = []
    moving_rows: List[Dict[str, object]] = []
    all_separation_rows: List[Dict[str, object]] = []
    all_selective_rows: List[Dict[str, object]] = []

    for variant in _variant_seed_configs():
        name = str(variant["variant"])
        variant_dir = variants_dir / name
        variant_dir.mkdir(parents=True, exist_ok=True)
        t0 = time.perf_counter()

        cfg, form_summary = _calibrate_variant(variant["config"], variant_dir)  # type: ignore[arg-type]
        static_summary, props, stage_rows = _summarize_static_model(name, cfg, variant_dir / "static")
        moving_summary = _run_intact_response(name, cfg, variant_dir / "moving", n_steps=n_steps)
        selective_rows, separation_rows = _run_hf_selective_cases(cfg, variant_dir / "hf_selective", n_steps=selective_steps)
        elapsed = time.perf_counter() - t0

        sep_summary = _summarize_separation(separation_rows)
        total_segments = int(sum(int(row.get("cable_segments", 1)) for row in props))
        max_sag = float(np.nanmax([float(row.get("catenary_sag_m", 0.0)) for row in props])) if props else 0.0
        feasible = (
            bool(form_summary["converged"])
            and int(static_summary["analysis_ok"]) == 0
            and float(static_summary["min_cable_force_kN"]) > 0.0
            and np.isfinite(float(moving_summary["moving_max_abs_deck_uz_m"]))
        )
        variant_row: Dict[str, object] = {
            "variant": name,
            "short_name": variant["short_name"],
            "hypothesis": variant["hypothesis"],
            "physics_rank": variant["physics_rank"],
            "form_converged": form_summary["converged"],
            "form_iterations": form_summary["iterations"],
            "form_max_relative_force_error": form_summary["max_relative_force_error"],
            "feasible": feasible,
            "total_cable_segments": total_segments,
            "max_catenary_sag_m": max_sag,
            "total_runtime_s": elapsed,
        }
        variant_row.update(static_summary)
        variant_row.update(moving_summary)
        variant_row.update(sep_summary)
        variant_rows.append(variant_row)

        for row in props:
            cable_rows.append({"variant": name, **row})
        for row in stage_rows:
            moving_rows.append({"variant": name, "record_type": "construction_stage", **row})
        moving_rows.append({"variant": name, "record_type": "moving_intact", **moving_summary})
        for row in selective_rows:
            all_selective_rows.append({"variant": name, **row})
        for row in separation_rows:
            all_separation_rows.append({"variant": name, **row})

    _add_decision_scores(variant_rows)
    recommendation = _recommendation(variant_rows)

    _write_rows(output / "stage5b_variant_summary.csv", variant_rows)
    _write_rows(output / "stage5b_decision_matrix.csv", variant_rows)
    _write_rows(output / "stage5b_cable_properties.csv", cable_rows)
    _write_rows(output / "stage5b_response_and_stage_rows.csv", moving_rows)
    _write_rows(output / "stage5b_hf_selective_case_metrics.csv", all_selective_rows)
    _write_rows(output / "stage5b_area_prestress_separation.csv", all_separation_rows)

    recommendation_path = output / "stage5b_recommendation.json"
    recommendation_path.write_text(json.dumps(_json_ready(recommendation), indent=2), encoding="utf-8")
    report = _write_stage5b_report(output, variant_rows, all_separation_rows, recommendation)

    summary = {
        "output_dir": str(output),
        "report": str(report),
        "variant_summary_csv": str(output / "stage5b_variant_summary.csv"),
        "decision_matrix_csv": str(output / "stage5b_decision_matrix.csv"),
        "separation_csv": str(output / "stage5b_area_prestress_separation.csv"),
        "recommendation_json": str(recommendation_path),
        "recommendation": recommendation,
    }
    (output / "summary_stage5b.json").write_text(json.dumps(_json_ready(summary), indent=2), encoding="utf-8")
    return summary


def package_stage5b(output_dir: str | Path, package_dir: str | Path) -> Dict[str, str]:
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
        root / "bridge_pinns" / "stage5b.py",
    ]
    for source in source_files:
        target = code_dir / source.relative_to(root)
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, target)

    report_files = [
        output / "reporte_etapa_5b_comparacion_configuraciones_fisicas.md",
        output / "summary_stage5b.json",
        output / "stage5b_recommendation.json",
        output / "stage5b_variant_summary.csv",
        output / "stage5b_decision_matrix.csv",
        output / "stage5b_area_prestress_separation.csv",
        output / "stage5b_hf_selective_case_metrics.csv",
        output / "stage5b_cable_properties.csv",
        output / "stage5b_response_and_stage_rows.csv",
    ]
    for path in report_files:
        if path.exists():
            target = report_dir / path.relative_to(output)
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(path, target)
    for pattern in (
        "variants/*/form_finding/form_finding_history.csv",
        "variants/*/form_finding/form_finding_summary.json",
        "variants/*/hf_selective/hf_selective_case_metrics.csv",
        "variants/*/hf_selective/hf_area_prestress_separation.csv",
        "variants/*/static/dead_load_ledger_*.json",
    ):
        for path in output.glob(pattern):
            target = report_dir / path.relative_to(output)
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(path, target)

    manifest = package / "manifest_codigo_etapa_5b.md"
    manifest.write_text(
        "\n".join(
            [
                "# Manifest codigo Etapa 5B",
                "",
                "Incluye codigo fuente y resultados compactos de la comparacion de configuraciones fisicas HF.",
                "",
                "- `codigo/bridge_pinns/config.py`",
                "- `codigo/bridge_pinns/opensees_model.py`",
                "- `codigo/bridge_pinns/stage5.py`",
                "- `codigo/bridge_pinns/stage5b.py`",
                "- `reportes/reporte_etapa_5b_comparacion_configuraciones_fisicas.md`",
            ]
        ),
        encoding="utf-8",
    )

    code_zip = package / "codigo_etapa_5b_comparacion_configuraciones_fisicas.zip"
    with zipfile.ZipFile(code_zip, "w", zipfile.ZIP_DEFLATED) as zf:
        for path in code_dir.rglob("*"):
            if path.is_file():
                zf.write(path, Path("codigo") / path.relative_to(code_dir))

    package_zip = package / "paquete_etapa_5b_comparacion_configuraciones_fisicas.zip"
    with zipfile.ZipFile(package_zip, "w", zipfile.ZIP_DEFLATED) as zf:
        zf.write(manifest, manifest.name)
        for base in (code_dir, report_dir):
            for path in base.rglob("*"):
                if path.is_file():
                    zf.write(path, base.name / path.relative_to(base))
    return {"code_zip": str(code_zip), "package_zip": str(package_zip), "manifest": str(manifest)}
