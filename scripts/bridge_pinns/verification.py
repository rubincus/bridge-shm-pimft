"""Structural verification suite for the medium-fidelity bridge model.

The checks in this module are engineering guardrails for Stage 1. They do not
replace code-level design checks or a full validation campaign, but they make
the OpenSees model auditable before generating large datasets.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, replace
from datetime import datetime, timezone
from pathlib import Path
import csv
import json
from typing import Dict, Iterable, List, Tuple

import numpy as np
import openseespy.opensees as ops

from .config import Scenario, default_config
from .opensees_model import G_ACCEL, OpenSeesBridge3D, run_scenario
from .scenarios import sample_scenarios


STATUS_ORDER = {"PASS": 0, "WARN": 1, "FAIL": 2}


@dataclass
class VerificationCheck:
    name: str
    status: str
    message: str
    metric: float | None = None
    tolerance: float | None = None
    details: Dict[str, object] | None = None


@dataclass
class VerificationReport:
    generated_utc: str
    checks: List[VerificationCheck]
    stage: str = "stage_1"

    @property
    def overall_status(self) -> str:
        worst = max((STATUS_ORDER[c.status] for c in self.checks), default=0)
        for name, value in STATUS_ORDER.items():
            if value == worst:
                return name
        return "FAIL"

    def counts(self) -> Dict[str, int]:
        return {status: sum(1 for c in self.checks if c.status == status) for status in STATUS_ORDER}

    def has_failures(self) -> bool:
        return any(c.status == "FAIL" for c in self.checks)

    def has_warnings(self) -> bool:
        return any(c.status == "WARN" for c in self.checks)

    def to_dict(self) -> Dict[str, object]:
        return {
            "stage": self.stage,
            "generated_utc": self.generated_utc,
            "overall_status": self.overall_status,
            "counts": self.counts(),
            "checks": [_json_ready(asdict(c)) for c in self.checks],
        }

    def write(self, output_dir: str | Path) -> Dict[str, Path]:
        output = Path(output_dir)
        output.mkdir(parents=True, exist_ok=True)
        json_path = output / "verification_report.json"
        md_path = output / "verification_report.md"
        json_path.write_text(json.dumps(self.to_dict(), indent=2), encoding="utf-8")
        md_path.write_text(self.to_markdown(), encoding="utf-8")
        paths = {"json": json_path, "markdown": md_path}
        paths.update(_write_detail_tables(output, self.checks))
        return paths

    def to_markdown(self) -> str:
        lines = [
            f"# Structural verification report: {self.stage}",
            "",
            f"- Generated UTC: `{self.generated_utc}`",
            f"- Overall status: `{self.overall_status}`",
            f"- Counts: `{self.counts()}`",
            "",
            "| Check | Status | Metric | Tolerance | Message |",
            "|---|---:|---:|---:|---|",
        ]
        for check in self.checks:
            metric = "" if check.metric is None else f"{check.metric:.6g}"
            tolerance = "" if check.tolerance is None else f"{check.tolerance:.6g}"
            lines.append(f"| {check.name} | {check.status} | {metric} | {tolerance} | {check.message} |")
        lines.append("")
        lines.append("## Details")
        for check in self.checks:
            lines.append(f"### {check.name}")
            lines.append("```json")
            lines.append(json.dumps(_json_ready(check.details or {}), indent=2))
            lines.append("```")
        return "\n".join(lines) + "\n"


def _json_ready(value: object) -> object:
    if isinstance(value, dict):
        return {str(k): _json_ready(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_ready(v) for v in value]
    if isinstance(value, np.ndarray):
        return _json_ready(value.tolist())
    if isinstance(value, (np.floating, np.integer)):
        return value.item()
    return value


def _write_rows(path: Path, rows: List[Dict[str, object]]) -> None:
    if not rows:
        return
    fieldnames: List[str] = []
    for row in rows:
        for key in row:
            if key not in fieldnames:
                fieldnames.append(key)
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows([{k: _json_ready(v) for k, v in row.items()} for row in rows])


def _write_detail_tables(output: Path, checks: List[VerificationCheck]) -> Dict[str, Path]:
    paths: Dict[str, Path] = {}
    table_keys = {
        "mesh_rows": "mesh_convergence.csv",
        "modal_rows": "modal_convergence.csv",
        "mode_rows": "mode_classification.csv",
        "cable_rows": "cable_forces.csv",
        "quantity_rows": "quantity_ledger.csv",
        "component_rows": "component_benchmarks.csv",
    }
    for check in checks:
        details = check.details or {}
        for key, filename in table_keys.items():
            rows = details.get(key)
            if isinstance(rows, list) and rows and isinstance(rows[0], dict):
                path = output / filename
                _write_rows(path, rows)
                paths[key] = path
    return paths


def _relative_error(numerical: float, reference: float) -> float:
    return float(abs(numerical - reference) / max(abs(reference), 1.0e-30))


def _setup_static_analysis(tol: float = 1.0e-12, max_iter: int = 40) -> int:
    ops.system("BandGeneral")
    ops.numberer("RCM")
    ops.constraints("Transformation")
    ops.test("NormDispIncr", tol, max_iter)
    ops.algorithm("Newton")
    ops.integrator("LoadControl", 1.0)
    ops.analysis("Static")
    return int(ops.analyze(1))


def _reaction_sum(tags: Iterable[int]) -> np.ndarray:
    ops.reactions()
    total = np.zeros(6, dtype=float)
    for tag in sorted(set(tags)):
        try:
            reaction = ops.nodeReaction(tag)
        except Exception:
            continue
        if reaction:
            values = np.zeros(6, dtype=float)
            raw = np.array(reaction, dtype=float)
            values[: len(raw)] = raw
            total += values
    return total


def _node_mass_vector(tag: int) -> np.ndarray:
    try:
        raw = np.array(ops.nodeMass(tag), dtype=float)
    except Exception:
        raw = np.array([], dtype=float)
    values = np.zeros(6, dtype=float)
    values[: min(len(raw), 6)] = raw[:6]
    return values


def _sum_node_mass(tags: Iterable[int]) -> np.ndarray:
    total = np.zeros(6, dtype=float)
    for tag in sorted(set(tags)):
        total += _node_mass_vector(tag)
    return total


def _service_summary(cfg, scenario_id: str = "service_summary", modes: int = 8) -> Dict[str, object]:
    model = OpenSeesBridge3D(cfg, Scenario(scenario_id))
    try:
        model.build()
        ledger = model.dead_load_ledger()
        ok = model.initialize_service_state()
        n = int(round(cfg.total_length / cfg.deck_step))
        mid = int(round((0.5 * cfg.total_length) / cfg.deck_step))
        deck_uz = model.deck_vertical_displacements()
        frequencies = model.modal_frequencies(modes)
        masses = _sum_node_mass(model.node_tags.values())
        cable_forces = model.cable_forces()
        return {
            "ok": ok,
            "deck_step_m": cfg.deck_step,
            "unique_nodes": len(set(model.node_tags.values())),
            "elements": len(model.element_tags),
            "dead_load_total_kN": float(ledger["total_kN"]),
            "midspan_uz_m": float(ops.nodeDisp(model.node_tags[f"D{mid:02d}C"], 3)),
            "max_downward_uz_m": float(np.min(deck_uz)),
            "frequencies_hz": frequencies,
            "mass_dof_sum": masses,
            "cable_forces": cable_forces,
            "deck_stations": n + 1,
        }
    finally:
        ops.wipe()


def _mode_participation(model: OpenSeesBridge3D, mode: int) -> Dict[str, float]:
    cfg = model.cfg
    n = int(round(cfg.total_length / cfg.deck_step))
    ux = uy = uz = rz = torsion = 0.0
    for i in range(n + 1):
        for side in ("L", "C", "R"):
            tag = model.node_tags[f"D{i:02d}{side}"]
            try:
                ux += float(ops.nodeEigenvector(tag, mode, 1)) ** 2
                uy += float(ops.nodeEigenvector(tag, mode, 2)) ** 2
                uz += float(ops.nodeEigenvector(tag, mode, 3)) ** 2
                rz += float(ops.nodeEigenvector(tag, mode, 6)) ** 2
            except Exception:
                continue
        try:
            uz_l = float(ops.nodeEigenvector(model.node_tags[f"D{i:02d}L"], mode, 3))
            uz_r = float(ops.nodeEigenvector(model.node_tags[f"D{i:02d}R"], mode, 3))
            torsion += (uz_r - uz_l) ** 2
        except Exception:
            continue
    total = max(ux + uy + uz + rz + torsion, 1.0e-30)
    return {
        "ux": ux / total,
        "uy": uy / total,
        "uz": uz / total,
        "rz": rz / total,
        "torsion": torsion / total,
    }


def _classify_mode(participation: Dict[str, float]) -> str:
    if participation["torsion"] >= 0.25:
        return "torsional"
    if participation["uy"] >= max(participation["uz"], participation["ux"], participation["torsion"]):
        return "lateral"
    if participation["uz"] >= max(participation["uy"], participation["ux"], participation["torsion"]):
        return "vertical"
    return "longitudinal"


def _quantity_ledger(model: OpenSeesBridge3D) -> Tuple[List[Dict[str, object]], Dict[str, float]]:
    """Create a transparent mass, cost and carbon proxy ledger.

    Costs and emissions are placeholders for internal consistency checks, not
    code-compliant estimating data.
    """
    cfg = model.cfg
    ledger = model.dead_load_ledger()
    unit_data = {
        "structural_steel": {"cost_per_t": 3500.0, "co2_per_t": 1900.0},
        "cable_steel": {"cost_per_t": 6500.0, "co2_per_t": 2200.0},
        "concrete": {"cost_per_t": 280.0, "co2_per_t": 140.0},
        "nonstructural": {"cost_per_t": 900.0, "co2_per_t": 500.0},
    }
    raw_rows = [
        ("deck_longitudinal", "structural_steel", ledger["deck_longitudinal_kN"]),
        ("deck_transverse", "structural_steel", ledger["deck_transverse_kN"]),
        ("deck_nonstructural", "nonstructural", ledger["deck_nonstructural_kN"]),
        ("pylon_vertical", "concrete", ledger["pylon_vertical_kN"]),
        ("pylon_crossbeams", "concrete", ledger["pylon_crossbeams_kN"]),
        ("cables", "cable_steel", ledger["cables_kN"]),
    ]
    rows: List[Dict[str, object]] = []
    totals = {"weight_kN": 0.0, "mass_t": 0.0, "cost_proxy": 0.0, "co2_proxy_kg": 0.0}
    for component, material_group, weight in raw_rows:
        mass_t = float(weight) / G_ACCEL
        cost = mass_t * unit_data[material_group]["cost_per_t"]
        co2 = mass_t * unit_data[material_group]["co2_per_t"]
        totals["weight_kN"] += float(weight)
        totals["mass_t"] += mass_t
        totals["cost_proxy"] += cost
        totals["co2_proxy_kg"] += co2
        rows.append(
            {
                "component": component,
                "material_group": material_group,
                "weight_kN": float(weight),
                "mass_t": mass_t,
                "cost_proxy": cost,
                "co2_proxy_kg": co2,
            }
        )

    section_checks = [
        ("deck_section", cfg.deck_section.A, cfg.deck_material.density_weight, cfg.deck_section.weight),
        ("transverse_section", cfg.transverse_section.A, cfg.deck_material.density_weight, cfg.transverse_section.weight),
        ("pylon_lower_section", cfg.pylon_lower_section.A, cfg.pylon_material.density_weight, cfg.pylon_lower_section.weight),
        ("pylon_upper_section", cfg.pylon_upper_section.A, cfg.pylon_material.density_weight, cfg.pylon_upper_section.weight),
        ("cable_section", cfg.cable_section.A, cfg.cable_material.density_weight, cfg.cable_section.weight),
    ]
    max_weight_mismatch = 0.0
    for _, area, density_weight, section_weight in section_checks:
        density_weight_estimate = area * density_weight
        max_weight_mismatch = max(max_weight_mismatch, _relative_error(section_weight, density_weight_estimate))
    totals["max_section_weight_density_relative_error"] = max_weight_mismatch
    totals["ledger_total_kN"] = float(ledger["total_kN"])
    return rows, totals


def check_component_benchmarks() -> VerificationCheck:
    """Verify basic OpenSees components against closed-form solutions."""
    tolerance = 5.0e-5
    errors: Dict[str, float] = {}
    rows: List[Dict[str, object]] = []

    try:
        # Euler-Bernoulli cantilever tip displacement: P L^3 / (3 E I).
        ops.wipe()
        ops.model("basic", "-ndm", 2, "-ndf", 3)
        e, a, iz, length, load = 210.0e6, 0.40, 0.020, 5.0, 100.0
        ops.node(1, 0.0, 0.0)
        ops.node(2, length, 0.0)
        ops.fix(1, 1, 1, 1)
        ops.geomTransf("Linear", 1)
        ops.element("elasticBeamColumn", 1, 1, 2, a, e, iz, 1)
        ops.timeSeries("Linear", 1)
        ops.pattern("Plain", 1, 1)
        ops.load(2, 0.0, -load, 0.0)
        ok = _setup_static_analysis()
        uy = float(ops.nodeDisp(2, 2))
        exact = -load * length**3 / (3.0 * e * iz)
        errors["cantilever_tip_uy_rel"] = _relative_error(uy, exact) if ok == 0 else float("inf")
        rows.append(
            {
                "case": "cantilever_beam_tip_deflection",
                "computed": uy,
                "closed_form": exact,
                "relative_error": errors["cantilever_tip_uy_rel"],
                "analysis_code": ok,
            }
        )

        # Axial column shortening: P L / (E A).
        ops.wipe()
        ops.model("basic", "-ndm", 2, "-ndf", 3)
        e, a, iz, length, load = 30.0e6, 1.20, 0.18, 8.0, 1500.0
        ops.node(1, 0.0, 0.0)
        ops.node(2, 0.0, length)
        ops.fix(1, 1, 1, 1)
        ops.fix(2, 1, 0, 1)
        ops.geomTransf("Linear", 1)
        ops.element("elasticBeamColumn", 1, 1, 2, a, e, iz, 1)
        ops.timeSeries("Linear", 1)
        ops.pattern("Plain", 1, 1)
        ops.load(2, 0.0, -load, 0.0)
        ok = _setup_static_analysis()
        uy = float(ops.nodeDisp(2, 2))
        exact = -load * length / (e * a)
        errors["column_axial_shortening_rel"] = _relative_error(uy, exact) if ok == 0 else float("inf")
        rows.append(
            {
                "case": "column_axial_shortening",
                "computed": uy,
                "closed_form": exact,
                "relative_error": errors["column_axial_shortening_rel"],
                "analysis_code": ok,
            }
        )

        # Axial truss extension: P L / (E A).
        ops.wipe()
        ops.model("basic", "-ndm", 2, "-ndf", 2)
        e, a, length, load = 200.0e6, 0.010, 10.0, 1000.0
        ops.node(1, 0.0, 0.0)
        ops.node(2, length, 0.0)
        ops.fix(1, 1, 1)
        ops.fix(2, 0, 1)
        ops.uniaxialMaterial("Elastic", 1, e)
        ops.element("Truss", 1, 1, 2, a, 1)
        ops.timeSeries("Linear", 1)
        ops.pattern("Plain", 1, 1)
        ops.load(2, load, 0.0)
        ok = _setup_static_analysis()
        ux = float(ops.nodeDisp(2, 1))
        exact = load * length / (e * a)
        errors["truss_axial_ux_rel"] = _relative_error(ux, exact) if ok == 0 else float("inf")
        rows.append(
            {
                "case": "stay_truss_axial_extension",
                "computed": ux,
                "closed_form": exact,
                "relative_error": errors["truss_axial_ux_rel"],
                "analysis_code": ok,
            }
        )

        # Zero-length bearing spring: u = P / k.
        ops.wipe()
        ops.model("basic", "-ndm", 2, "-ndf", 2)
        stiffness, load = 25000.0, 100.0
        ops.node(1, 0.0, 0.0)
        ops.node(2, 0.0, 0.0)
        ops.fix(1, 1, 1)
        ops.fix(2, 0, 1)
        ops.uniaxialMaterial("Elastic", 1, stiffness)
        ops.element("zeroLength", 1, 1, 2, "-mat", 1, "-dir", 1)
        ops.timeSeries("Linear", 1)
        ops.pattern("Plain", 1, 1)
        ops.load(2, load, 0.0)
        ok = _setup_static_analysis()
        ux = float(ops.nodeDisp(2, 1))
        exact = load / stiffness
        errors["bearing_spring_ux_rel"] = _relative_error(ux, exact) if ok == 0 else float("inf")
        rows.append(
            {
                "case": "bearing_zero_length_spring",
                "computed": ux,
                "closed_form": exact,
                "relative_error": errors["bearing_spring_ux_rel"],
                "analysis_code": ok,
            }
        )
    finally:
        ops.wipe()

    metric = float(max(errors.values()))
    status = "PASS" if metric <= tolerance else "FAIL"
    return VerificationCheck(
        "component_closed_form_benchmarks",
        status,
        "OpenSees beam, truss and bearing components match analytical solutions."
        if status == "PASS"
        else "At least one basic OpenSees component benchmark exceeded tolerance.",
        metric=metric,
        tolerance=tolerance,
        details={**errors, "component_rows": rows},
    )


def check_model_inventory() -> VerificationCheck:
    cfg = default_config()
    model = OpenSeesBridge3D(cfg, Scenario("inventory"))
    try:
        model.build()
        n_stations = int(round(cfg.total_length / cfg.deck_step)) + 1
        expected_cables = sum(len(anchor_set) for anchor_set in cfg.cable_anchor_x) * 2
        expected_unique_nodes = 3 * n_stations + len(cfg.pylon_x) * 2 * (1 + len(cfg.pylon_levels_z)) + 2 * 3
        expected_named_nodes = expected_unique_nodes + len(cfg.pylon_x) * 2
        expected_elements = (
            2 * (n_stations - 1)
            + 2 * n_stations
            + len(cfg.pylon_x) * 2 * (len(cfg.pylon_levels_z) + 1)
            + len(cfg.pylon_x) * len(cfg.pylon_levels_z)
            + expected_cables
            + 2 * 3
        )
        actual = {
            "named_nodes": len(model.node_tags),
            "unique_nodes": len(set(model.node_tags.values())),
            "elements": len(model.element_tags),
            "cables": len(model.cable_tags),
        }
    finally:
        ops.wipe()

    expected = {
        "named_nodes": expected_named_nodes,
        "unique_nodes": expected_unique_nodes,
        "elements": expected_elements,
        "cables": expected_cables,
    }
    mismatches = {k: {"actual": actual[k], "expected": expected[k]} for k in expected if actual[k] != expected[k]}
    status = "PASS" if not mismatches else "FAIL"
    return VerificationCheck(
        "model_inventory_and_topology",
        status,
        "Node, element, bearing and cable counts match the configured topology."
        if status == "PASS"
        else "Topology inventory does not match expected bridge counts.",
        metric=float(len(mismatches)),
        tolerance=0.0,
        details={"actual": actual, "expected": expected, "mismatches": mismatches},
    )


def check_dead_load_reaction_balance() -> VerificationCheck:
    cfg = default_config()
    model = OpenSeesBridge3D(cfg, Scenario("dead_load_balance"))
    try:
        model.build()
        ledger = model.dead_load_ledger()
        model.apply_dead_loads()
        ok = model.analyze_static(steps=4)
        reactions = _reaction_sum(model.node_tags.values())
    finally:
        ops.wipe()

    if ok != 0:
        return VerificationCheck(
            "dead_load_reaction_balance",
            "FAIL",
            "Static analysis did not converge under permanent loads.",
            metric=float("inf"),
            tolerance=1.0e-6,
            details={"analysis_code": ok},
        )

    vertical_error = _relative_error(float(reactions[2]), float(ledger["total_kN"]))
    horizontal_error = float(np.linalg.norm(reactions[:2]) / max(float(ledger["total_kN"]), 1.0e-30))
    metric = max(vertical_error, horizontal_error)
    status = "PASS" if metric <= 1.0e-6 else "FAIL"
    return VerificationCheck(
        "dead_load_reaction_balance",
        status,
        "Global reactions balance the permanent-load ledger."
        if status == "PASS"
        else "Permanent-load reactions do not balance the self-weight ledger.",
        metric=metric,
        tolerance=1.0e-6,
        details={
            "ledger_kN": ledger,
            "reaction_sum": reactions.tolist(),
            "vertical_relative_error": vertical_error,
            "horizontal_relative_error": horizontal_error,
        },
    )


def check_service_symmetry() -> VerificationCheck:
    cfg = default_config()
    model = OpenSeesBridge3D(cfg, Scenario("service_symmetry"))
    try:
        model.build()
        ok = model.initialize_service_state()
        n = int(round(cfg.total_length / cfg.deck_step))
        uz_left = np.array([ops.nodeDisp(model.node_tags[f"D{i:02d}L"], 3) for i in range(n + 1)], dtype=float)
        uz_right = np.array([ops.nodeDisp(model.node_tags[f"D{i:02d}R"], 3) for i in range(n + 1)], dtype=float)
        uy_center = np.array([ops.nodeDisp(model.node_tags[f"D{i:02d}C"], 2) for i in range(n + 1)], dtype=float)
    finally:
        ops.wipe()

    if ok != 0:
        return VerificationCheck(
            "service_state_symmetry",
            "FAIL",
            "Service-state analysis did not converge.",
            metric=float("inf"),
            tolerance=1.0e-6,
            details={"analysis_code": ok},
        )

    scale = max(float(np.max(np.abs(uz_left))), float(np.max(np.abs(uz_right))), 1.0e-12)
    left_right_rel = float(np.max(np.abs(uz_left - uz_right)) / scale)
    transverse_abs = float(np.max(np.abs(uy_center)))
    metric = max(left_right_rel, transverse_abs)
    status = "PASS" if left_right_rel <= 1.0e-6 and transverse_abs <= 1.0e-6 else "FAIL"
    return VerificationCheck(
        "service_state_symmetry",
        status,
        "Symmetric permanent loads produce symmetric deck response."
        if status == "PASS"
        else "Symmetric load case produced asymmetric response beyond tolerance.",
        metric=metric,
        tolerance=1.0e-6,
        details={
            "max_abs_uz_left_right_relative": left_right_rel,
            "max_abs_centerline_uy_m": transverse_abs,
            "max_abs_deck_uz_m": scale,
        },
    )


def check_modal_sanity() -> VerificationCheck:
    cfg = default_config()
    model = OpenSeesBridge3D(cfg, Scenario("modal_sanity"))
    try:
        model.build()
        ok = model.initialize_service_state()
        frequencies = model.modal_frequencies(8)
    finally:
        ops.wipe()

    if ok != 0 or len(frequencies) < 6:
        return VerificationCheck(
            "modal_sanity",
            "FAIL",
            "Could not compute at least six converged service-state modes.",
            metric=float(len(frequencies)),
            tolerance=6.0,
            details={"analysis_code": ok, "frequencies_hz": frequencies.tolist()},
        )

    finite = bool(np.all(np.isfinite(frequencies)))
    positive = bool(np.all(frequencies > 0.0))
    sorted_modes = bool(np.all(np.diff(frequencies) >= -1.0e-10))
    first_mode_in_band = bool(0.05 <= frequencies[0] <= 5.0)
    status = "PASS" if finite and positive and sorted_modes and first_mode_in_band else "FAIL"
    return VerificationCheck(
        "modal_sanity",
        status,
        "Service-state modal frequencies are finite, positive, ordered and plausible."
        if status == "PASS"
        else "Modal frequencies failed finite/positive/order/plausibility checks.",
        metric=float(frequencies[0]) if len(frequencies) else None,
        tolerance=None,
        details={
            "frequencies_hz": frequencies.tolist(),
            "finite": finite,
            "positive": positive,
            "ordered": sorted_modes,
            "first_mode_in_0p05_5hz_band": first_mode_in_band,
        },
    )


def check_cable_axial_response() -> VerificationCheck:
    cfg = default_config()
    model = OpenSeesBridge3D(cfg, Scenario("cable_response"))
    try:
        model.build()
        ok = model.initialize_service_state()
        forces = model.cable_forces()
    finally:
        ops.wipe()

    values = np.array(list(forces.values()), dtype=float)
    finite = bool(np.all(np.isfinite(values)))
    nonzero = bool(np.nanmin(np.abs(values)) > 1.0e-6) if len(values) else False
    target = cfg.cable_initial_stress_ratio * cfg.cable_section.fpu * cfg.cable_section.A
    median_ratio = float(np.nanmedian(np.abs(values)) / max(target, 1.0e-30)) if len(values) else 0.0

    if ok != 0 or not finite or not nonzero:
        status = "FAIL"
        message = "Cable force extraction failed or produced zero/non-finite values."
    elif median_ratio < 0.50:
        status = "WARN"
        message = (
            "Cable axial responses are finite, but much lower than nominal prestress; "
            "current MF model still uses equivalent nodal prestress, not unstressed lengths."
        )
    else:
        status = "PASS"
        message = "Cable axial responses are finite and consistent with nominal prestress scale."

    return VerificationCheck(
        "cable_axial_response_and_prestress_scale",
        status,
        message,
        metric=median_ratio,
        tolerance=0.50,
        details={
            "analysis_code": ok,
            "n_cables": len(values),
            "min_force_kN": float(np.nanmin(values)) if len(values) else None,
            "max_force_kN": float(np.nanmax(values)) if len(values) else None,
            "min_abs_force_kN": float(np.nanmin(np.abs(values))) if len(values) else None,
            "median_abs_force_kN": float(np.nanmedian(np.abs(values))) if len(values) else None,
            "nominal_initial_prestress_kN": target,
            "median_abs_force_to_nominal_ratio": median_ratio,
            "sign_convention_note": "OpenSees truss axial force sign depends on element orientation.",
        },
    )


def check_moving_load_linearity_and_sensor_contract(traffic_steps: int = 7) -> VerificationCheck:
    cfg = default_config()
    base = run_scenario(
        cfg,
        Scenario("traffic_base", load_scale=0.0, lane="center", speed_mps=18.0),
        n_steps=traffic_steps,
        include_noise=False,
    )
    unit = run_scenario(
        cfg,
        Scenario("traffic_unit", load_scale=1.0, lane="center", speed_mps=18.0),
        n_steps=traffic_steps,
        include_noise=False,
    )
    double = run_scenario(
        cfg,
        Scenario("traffic_double", load_scale=2.0, lane="center", speed_mps=18.0),
        n_steps=traffic_steps,
        include_noise=False,
    )

    inc1 = unit.deck_uz - base.deck_uz
    inc2 = double.deck_uz - base.deck_uz
    norm1 = float(np.linalg.norm(inc1))
    ratio = float(np.linalg.norm(inc2) / max(2.0 * norm1, 1.0e-30))
    downward_increment = float(np.nanmin(inc1))
    finite_sensors = all(np.all(np.isfinite(v)) for v in unit.sensors.values())
    expected_stations = int(round(cfg.total_length / cfg.deck_step)) + 1
    deck_shape_ok = tuple(unit.deck_uz.shape) == (traffic_steps, expected_stations)
    cable_count_ok = len(unit.cable_forces) == sum(len(a) for a in cfg.cable_anchor_x) * 2
    modal_ok = len(unit.modal_frequencies_hz) >= 6 and np.all(np.isfinite(unit.modal_frequencies_hz[:6]))

    ratio_error = abs(ratio - 1.0)
    status = (
        "PASS"
        if ratio_error <= 0.05
        and downward_increment < -1.0e-6
        and finite_sensors
        and deck_shape_ok
        and cable_count_ok
        and modal_ok
        else "FAIL"
    )
    return VerificationCheck(
        "moving_load_linearity_and_output_contract",
        status,
        "Moving-load response scales linearly and output arrays satisfy the dataset contract."
        if status == "PASS"
        else "Moving-load response or output contract failed.",
        metric=ratio_error,
        tolerance=0.05,
        details={
            "traffic_steps": traffic_steps,
            "linearity_ratio_norm_double_over_two_single": ratio,
            "linearity_ratio_error": ratio_error,
            "min_incremental_deck_uz_m": downward_increment,
            "finite_sensor_channels": finite_sensors,
            "deck_uz_shape": list(unit.deck_uz.shape),
            "expected_deck_uz_shape": [traffic_steps, expected_stations],
            "cable_force_channel_count": len(unit.cable_forces),
            "modal_frequency_count": len(unit.modal_frequencies_hz),
        },
    )


def check_thermal_action_activation() -> VerificationCheck:
    cfg = default_config()

    def service_deck_uz(scenario: Scenario) -> np.ndarray:
        model = OpenSeesBridge3D(cfg, scenario)
        try:
            model.build()
            ok = model.initialize_service_state()
            if ok != 0:
                raise RuntimeError(f"service analysis failed: {ok}")
            return model.deck_vertical_displacements()
        finally:
            ops.wipe()

    base = service_deck_uz(Scenario("thermal_base"))
    deck_temp = service_deck_uz(Scenario("thermal_deck_only", temperature_uniform_c=25.0, deck_gradient_c=12.0))
    cable_temp = service_deck_uz(Scenario("thermal_cable_only", cable_temperature_c=25.0))

    deck_delta = float(np.linalg.norm(deck_temp - base))
    cable_delta = float(np.linalg.norm(cable_temp - base))
    if deck_delta <= 1.0e-10 and cable_delta <= 1.0e-10:
        status = "FAIL"
        message = "No thermal action changed the service response."
    elif deck_delta <= 1.0e-10:
        status = "WARN"
        message = "Cable temperature is active, but deck uniform/gradient thermal actions are not yet active."
    else:
        status = "PASS"
        message = "Thermal action changes the service response."
    return VerificationCheck(
        "thermal_action_activation",
        status,
        message,
        metric=deck_delta,
        tolerance=1.0e-10,
        details={
            "deck_temperature_response_norm_m": deck_delta,
            "cable_temperature_response_norm_m": cable_delta,
            "note": "Stage 1 currently treats cable temperature through equivalent prestress change.",
        },
    )


def check_scenario_sampler_contract(n: int = 16) -> VerificationCheck:
    scenarios = sample_scenarios(n, seed=20260624)
    classes = [s.scenario_id.split("_")[0] for s in scenarios]
    class_counts = {cls: classes.count(cls) for cls in sorted(set(classes))}
    speeds = np.array([s.speed_mps for s in scenarios], dtype=float)
    loads = np.array([s.load_scale for s in scenarios], dtype=float)
    dropout = np.array([s.dropout_rate for s in scenarios], dtype=float)
    lanes = {s.lane for s in scenarios}

    expected_classes = {f"D{i}" for i in range(8)}
    ranges_ok = (
        float(speeds.min()) >= 5.0
        and float(speeds.max()) <= 30.0
        and float(loads.min()) >= 0.7
        and float(loads.max()) <= 1.3
        and float(dropout.min()) >= 0.0
        and float(dropout.max()) <= 0.30
        and lanes.issubset({"left", "center", "right"})
    )
    classes_ok = set(classes) == expected_classes
    status = "PASS" if ranges_ok and classes_ok else "FAIL"
    return VerificationCheck(
        "scenario_sampler_contract",
        status,
        "Scenario sampler covers D0-D7 and respects prescribed factor ranges."
        if status == "PASS"
        else "Scenario sampler failed class coverage or factor-range checks.",
        metric=float(len(set(classes))),
        tolerance=8.0,
        details={
            "n": n,
            "class_counts": class_counts,
            "speed_range_mps": [float(speeds.min()), float(speeds.max())],
            "load_scale_range": [float(loads.min()), float(loads.max())],
            "dropout_range": [float(dropout.min()), float(dropout.max())],
            "lanes": sorted(lanes),
        },
    )


def check_mass_units_cost_carbon_balance() -> VerificationCheck:
    cfg = default_config()
    model = OpenSeesBridge3D(cfg, Scenario("mass_units_cost_carbon"))
    try:
        model.build()
        ledger = model.dead_load_ledger()
        nodal_mass = _sum_node_mass(model.node_tags.values())
        quantity_rows, quantity_totals = _quantity_ledger(model)
    finally:
        ops.wipe()

    mass_weight_kN = float(nodal_mass[0] * G_ACCEL)
    mass_balance_error = _relative_error(mass_weight_kN, float(ledger["total_kN"]))
    cost_positive = quantity_totals["cost_proxy"] > 0.0
    carbon_positive = quantity_totals["co2_proxy_kg"] > 0.0
    section_error = float(quantity_totals["max_section_weight_density_relative_error"])
    metric = max(mass_balance_error, 0.0 if cost_positive and carbon_positive else 1.0)

    if metric > 1.0e-6:
        status = "FAIL"
        message = "Nodal mass, dead-load ledger, cost or carbon ledger is internally inconsistent."
    elif section_error > 0.20:
        status = "WARN"
        message = (
            "Mass, cost and carbon ledgers are balanced, but at least one section weight "
            "differs materially from area times material density."
        )
    else:
        status = "PASS"
        message = "Mass, units, cost and carbon proxy ledgers are internally balanced."

    return VerificationCheck(
        "units_mass_cost_carbon_balance",
        status,
        message,
        metric=mass_balance_error,
        tolerance=1.0e-6,
        details={
            "dead_load_total_kN": float(ledger["total_kN"]),
            "mass_weight_from_nodal_mass_kN": mass_weight_kN,
            "mass_balance_relative_error": mass_balance_error,
            "nodal_mass_dof_sum": nodal_mass.tolist(),
            "cost_proxy": float(quantity_totals["cost_proxy"]),
            "co2_proxy_kg": float(quantity_totals["co2_proxy_kg"]),
            "max_section_weight_density_relative_error": section_error,
            "quantity_rows": quantity_rows,
            "unit_note": "Core structural units are kN, m, s; nodal mass is kN*s^2/m, numerically tonnes.",
            "cost_carbon_note": "Cost and carbon are transparent proxies for consistency, not final estimating data.",
        },
    )


def check_mesh_convergence(deck_steps: Tuple[float, ...] = (20.0, 10.0, 5.0)) -> VerificationCheck:
    rows: List[Dict[str, object]] = []
    summaries: List[Dict[str, object]] = []
    for step in deck_steps:
        cfg = replace(default_config(), deck_step=step)
        summary = _service_summary(cfg, scenario_id=f"mesh_h_{step:g}", modes=6)
        summaries.append(summary)
        freqs = np.asarray(summary["frequencies_hz"], dtype=float)
        rows.append(
            {
                "deck_step_m": step,
                "unique_nodes": summary["unique_nodes"],
                "elements": summary["elements"],
                "dead_load_total_kN": summary["dead_load_total_kN"],
                "midspan_uz_m": summary["midspan_uz_m"],
                "max_downward_uz_m": summary["max_downward_uz_m"],
                "first_frequency_hz": float(freqs[0]) if len(freqs) else float("nan"),
                "analysis_code": summary["ok"],
            }
        )

    coarse_to_base = _relative_error(float(summaries[0]["midspan_uz_m"]), float(summaries[1]["midspan_uz_m"]))
    base_to_fine = _relative_error(float(summaries[1]["midspan_uz_m"]), float(summaries[2]["midspan_uz_m"]))
    load_variation = max(float(row["dead_load_total_kN"]) for row in rows) - min(float(row["dead_load_total_kN"]) for row in rows)
    load_rel = load_variation / max(float(rows[1]["dead_load_total_kN"]), 1.0e-30)
    metric = max(base_to_fine, load_rel)

    if any(int(s["ok"]) != 0 for s in summaries):
        status = "FAIL"
        message = "At least one mesh-refinement service analysis did not converge."
    elif load_rel > 1.0e-10:
        status = "FAIL"
        message = "Mesh refinement changes the permanent-load ledger."
    elif base_to_fine <= 0.03:
        status = "PASS"
        message = "Mesh refinement is stable for service displacement and preserves total weight."
    elif base_to_fine <= 0.08:
        status = "WARN"
        message = "Mesh convergence is acceptable for screening, but not tight enough for final HF validation."
    else:
        status = "FAIL"
        message = "Mesh refinement changed the service displacement beyond tolerance."

    return VerificationCheck(
        "mesh_convergence_service_response",
        status,
        message,
        metric=metric,
        tolerance=0.03,
        details={
            "mesh_rows": rows,
            "midspan_relative_error_20m_to_10m": coarse_to_base,
            "midspan_relative_error_10m_to_5m": base_to_fine,
            "dead_load_relative_variation": load_rel,
        },
    )


def check_modal_convergence(deck_steps: Tuple[float, ...] = (20.0, 10.0, 5.0), modes: int = 6) -> VerificationCheck:
    rows: List[Dict[str, object]] = []
    frequencies_by_step: Dict[float, np.ndarray] = {}
    for step in deck_steps:
        cfg = replace(default_config(), deck_step=step)
        summary = _service_summary(cfg, scenario_id=f"modal_h_{step:g}", modes=modes)
        freqs = np.asarray(summary["frequencies_hz"], dtype=float)[:modes]
        frequencies_by_step[step] = freqs
        row: Dict[str, object] = {
            "deck_step_m": step,
            "unique_nodes": summary["unique_nodes"],
            "analysis_code": summary["ok"],
        }
        for i, freq in enumerate(freqs, start=1):
            row[f"f{i}_hz"] = float(freq)
        rows.append(row)

    base = frequencies_by_step[deck_steps[-2]]
    fine = frequencies_by_step[deck_steps[-1]]
    n_compare = min(len(base), len(fine), modes)
    rel_errors = np.abs(base[:n_compare] - fine[:n_compare]) / np.maximum(np.abs(fine[:n_compare]), 1.0e-30)
    max_error = float(np.max(rel_errors)) if len(rel_errors) else float("inf")
    first_error = float(rel_errors[0]) if len(rel_errors) else float("inf")

    if any(len(frequencies_by_step[step]) < modes for step in deck_steps):
        status = "FAIL"
        message = "Could not extract the requested number of modes for all mesh levels."
    elif max_error <= 0.05:
        status = "PASS"
        message = "First service-state modal frequencies converge under mesh refinement."
    elif max_error <= 0.12:
        status = "WARN"
        message = "Modal convergence is adequate for MF screening but should be tightened for HF validation."
    else:
        status = "FAIL"
        message = "Modal frequencies changed beyond tolerance under mesh refinement."

    return VerificationCheck(
        "modal_convergence_first_modes",
        status,
        message,
        metric=max_error,
        tolerance=0.05,
        details={
            "modal_rows": rows,
            "relative_errors_10m_to_5m": rel_errors.tolist(),
            "max_relative_error_10m_to_5m": max_error,
            "first_mode_relative_error_10m_to_5m": first_error,
        },
    )


def check_mode_classification(modes: int = 10) -> VerificationCheck:
    cfg = default_config()
    model = OpenSeesBridge3D(cfg, Scenario("mode_classification"))
    rows: List[Dict[str, object]] = []
    ok = -1
    try:
        model.build()
        ok = model.initialize_service_state()
        freqs = model.modal_frequencies(modes)
        if ok == 0 and len(freqs) >= modes:
            # Refresh eigenvectors for nodeEigenvector access.
            ops.eigen(modes)
            for mode in range(1, modes + 1):
                participation = _mode_participation(model, mode)
                classification = _classify_mode(participation)
                rows.append(
                    {
                        "mode": mode,
                        "frequency_hz": float(freqs[mode - 1]),
                        "classification": classification,
                        "ux_participation": participation["ux"],
                        "uy_participation": participation["uy"],
                        "uz_participation": participation["uz"],
                        "rz_participation": participation["rz"],
                        "torsion_participation": participation["torsion"],
                    }
                )
    finally:
        ops.wipe()

    classes = {str(row["classification"]) for row in rows}
    required = {"vertical", "lateral", "torsional"}
    missing = sorted(required - classes)
    if ok != 0 or len(rows) < modes:
        status = "FAIL"
        message = "Could not classify requested service-state modes."
    elif not missing:
        status = "PASS"
        message = "Vertical, lateral and torsional mode families are present and classified."
    else:
        status = "WARN"
        message = "Mode classification completed, but not all target mode families appeared in the requested modes."

    metric = float(len(required - set(missing)) / len(required))
    return VerificationCheck(
        "mode_classification_vertical_lateral_torsional",
        status,
        message,
        metric=metric,
        tolerance=1.0,
        details={
            "mode_rows": rows,
            "present_classes": sorted(classes),
            "missing_required_classes": missing,
        },
    )


def check_cable_force_consistency() -> VerificationCheck:
    cfg = default_config()
    model = OpenSeesBridge3D(cfg, Scenario("cable_force_consistency"))
    rows: List[Dict[str, object]] = []
    try:
        model.build()
        ok = model.initialize_service_state()
        forces = model.cable_forces()
    finally:
        ops.wipe()

    force_values = np.array(list(forces.values()), dtype=float)
    nominal_capacity = cfg.cable_section.fpu * cfg.cable_section.A
    target_prestress = cfg.cable_initial_stress_ratio * nominal_capacity
    stress_util = np.abs(force_values) / max(nominal_capacity, 1.0e-30)
    finite = bool(np.all(np.isfinite(force_values)))
    min_abs_ratio = float(np.nanmin(np.abs(force_values)) / max(target_prestress, 1.0e-30))
    max_util = float(np.nanmax(stress_util))

    pair_errors: List[float] = []
    for p in (1, 2):
        anchors = cfg.cable_anchor_x[p - 1]
        for x in anchors:
            left = f"C_P{p}_L_{int(x):03d}"
            right = f"C_P{p}_R_{int(x):03d}"
            if left not in forces or right not in forces:
                continue
            pair_error = _relative_error(abs(forces[left]), abs(forces[right]))
            pair_errors.append(pair_error)
            rows.append(
                {
                    "cable_left": left,
                    "cable_right": right,
                    "force_left_kN": forces[left],
                    "force_right_kN": forces[right],
                    "abs_pair_relative_error": pair_error,
                    "abs_force_to_nominal_capacity_left": abs(forces[left]) / nominal_capacity,
                    "abs_force_to_nominal_capacity_right": abs(forces[right]) / nominal_capacity,
                }
            )
    max_pair_error = float(np.max(pair_errors)) if pair_errors else float("inf")

    if ok != 0 or not finite:
        status = "FAIL"
        message = "Cable force extraction failed or produced non-finite values."
    elif max_pair_error > 1.0e-6:
        status = "FAIL"
        message = "Symmetric left/right cable pairs do not match under symmetric service loads."
    elif max_util > 0.45:
        status = "FAIL"
        message = "At least one service cable force exceeds the 0.45 fpu screening threshold."
    elif min_abs_ratio < 0.01:
        status = "WARN"
        message = "At least one cable has very low absolute force compared with target prestress."
    elif np.nanmedian(np.abs(force_values)) / max(target_prestress, 1.0e-30) < 0.50:
        status = "WARN"
        message = (
            "Cable force symmetry and stress checks pass, but the equivalent-prestress model "
            "produces forces below the nominal target scale."
        )
    else:
        status = "PASS"
        message = "Cable force extraction, symmetry and service stress checks pass."

    return VerificationCheck(
        "cable_force_symmetry_and_service_limits",
        status,
        message,
        metric=max(max_pair_error, max_util),
        tolerance=0.45,
        details={
            "analysis_code": ok,
            "n_cables": len(forces),
            "max_left_right_abs_relative_error": max_pair_error,
            "max_abs_force_to_nominal_capacity": max_util,
            "min_abs_force_to_target_prestress": min_abs_ratio,
            "median_abs_force_to_target_prestress": float(np.nanmedian(np.abs(force_values)) / target_prestress),
            "nominal_capacity_kN": nominal_capacity,
            "target_prestress_kN": target_prestress,
            "cable_rows": rows,
            "sign_convention_note": "OpenSees axial-force sign is element-orientation dependent; checks use absolute pair forces.",
        },
    )


def run_verification_suite(output_dir: str | Path | None = None, traffic_steps: int = 7) -> VerificationReport:
    checks = [
        check_component_benchmarks(),
        check_model_inventory(),
        check_dead_load_reaction_balance(),
        check_service_symmetry(),
        check_modal_sanity(),
        check_cable_axial_response(),
        check_moving_load_linearity_and_sensor_contract(traffic_steps=traffic_steps),
        check_thermal_action_activation(),
        check_scenario_sampler_contract(),
    ]
    report = VerificationReport(datetime.now(timezone.utc).isoformat(), checks, stage="stage_1_base_reproducible_mf")
    if output_dir is not None:
        report.write(output_dir)
    return report


def run_stage2_verification_suite(output_dir: str | Path | None = None, traffic_steps: int = 7) -> VerificationReport:
    checks = [
        check_component_benchmarks(),
        check_model_inventory(),
        check_dead_load_reaction_balance(),
        check_service_symmetry(),
        check_mass_units_cost_carbon_balance(),
        check_mesh_convergence(),
        check_modal_convergence(),
        check_mode_classification(),
        check_cable_force_consistency(),
        check_moving_load_linearity_and_sensor_contract(traffic_steps=traffic_steps),
    ]
    report = VerificationReport(datetime.now(timezone.utc).isoformat(), checks, stage="stage_2_structural_verification")
    if output_dir is not None:
        report.write(output_dir)
    return report
