"""Scenario sampling and dataset generation for the bridge digital twin."""

from __future__ import annotations

from dataclasses import asdict
from pathlib import Path
import json
from typing import Dict, Iterable, List, Sequence

import numpy as np
import pandas as pd
from scipy.stats import qmc

from .config import Damage, Scenario, SensorLayout, default_config, default_sensor_layout
from .opensees_model import ScenarioResult, run_scenario


DAMAGE_CABLES = (
    "C_P1_L_020",
    "C_P1_R_080",
    "C_P1_L_160",
    "C_P1_R_200",
    "C_P2_L_200",
    "C_P2_R_240",
    "C_P2_L_320",
    "C_P2_R_380",
)

DECK_ZONES = ("0-80", "80-140", "140-220", "220-320", "320-400")
PYLON_ZONES = ("P1", "P2", "Z55", "TOP")


def sample_scenarios(
    n: int,
    seed: int = 20260624,
    damage_classes: Sequence[str] = ("D0", "D1", "D2", "D3", "D4", "D5", "D6", "D7"),
) -> List[Scenario]:
    sampler = qmc.LatinHypercube(d=7, seed=seed)
    u = sampler.random(n)
    rng = np.random.default_rng(seed)
    scenarios: List[Scenario] = []

    for i in range(n):
        cls = damage_classes[i % len(damage_classes)]
        speed = 5.0 + 25.0 * u[i, 0]
        load_scale = 0.7 + 0.6 * u[i, 1]
        uniform_temp = -15.0 + 45.0 * u[i, 2]
        gradient = -12.0 + 24.0 * u[i, 3]
        damping = 0.005 + 0.015 * u[i, 4]
        snr = 20.0 + 30.0 * u[i, 5]
        dropout = 0.30 * u[i, 6]
        lane = ("left", "center", "right")[int(rng.integers(0, 3))]
        damage = damage_for_class(cls, rng)
        scenarios.append(
            Scenario(
                scenario_id=f"{cls}_{i:04d}",
                speed_mps=float(speed),
                load_scale=float(load_scale),
                lane=lane,
                temperature_uniform_c=float(uniform_temp),
                deck_gradient_c=float(gradient),
                cable_temperature_c=float(uniform_temp + 0.4 * gradient),
                damping_ratio=float(damping),
                noise_snr_db=float(snr),
                dropout_rate=float(dropout),
                damage=damage,
                seed=seed + i,
            )
        )
    return scenarios


def damage_for_class(cls: str, rng: np.random.Generator) -> Damage:
    if cls == "D0":
        return Damage()
    if cls == "D1":
        stay = str(rng.choice(DAMAGE_CABLES))
        sev = float(rng.choice([0.05, 0.10, 0.20, 0.30]))
        return Damage(cable_area_loss={stay: sev})
    if cls == "D2":
        stay = str(rng.choice(DAMAGE_CABLES))
        sev = float(rng.choice([0.05, 0.10, 0.15, 0.25]))
        return Damage(cable_prestress_loss={stay: sev})
    if cls == "D3":
        stay = str(rng.choice(DAMAGE_CABLES))
        return Damage(
            cable_area_loss={stay: float(rng.choice([0.05, 0.10, 0.20]))},
            cable_prestress_loss={stay: float(rng.choice([0.05, 0.10, 0.15]))},
        )
    if cls == "D4":
        stays = rng.choice(DAMAGE_CABLES, size=2, replace=False)
        return Damage(cable_area_loss={str(stays[0]): 0.10, str(stays[1]): 0.20})
    if cls == "D5":
        zone = str(rng.choice(DECK_ZONES))
        return Damage(deck_stiffness_loss={zone: float(rng.uniform(0.05, 0.25))})
    if cls == "D6":
        return Damage(bearing_stiffness_scale=float(rng.uniform(0.2, 0.8)))
    if cls == "D7":
        zone = str(rng.choice(PYLON_ZONES))
        return Damage(
            pylon_stiffness_loss={zone: float(rng.uniform(0.05, 0.20))},
            bearing_stiffness_scale=float(rng.uniform(0.4, 1.2)),
        )
    raise ValueError(f"Unknown damage class {cls}")


def result_to_arrays(result: ScenarioResult, layout: SensorLayout) -> Dict[str, np.ndarray]:
    sensor_matrix = np.column_stack([result.sensors[s.name] for s in layout.sensors])
    cable_names = sorted(result.cable_forces)
    cable_matrix = np.column_stack([result.cable_forces[name] for name in cable_names])
    return {
        "time": result.time,
        "vehicle_front_x": result.vehicle_front_x,
        "sensors": sensor_matrix,
        "deck_uz": result.deck_uz,
        "cable_forces": cable_matrix,
        "modal_frequencies_hz": result.modal_frequencies_hz,
        "sensor_names": np.array([s.name for s in layout.sensors]),
        "cable_names": np.array(cable_names),
    }


def write_dataset(
    scenarios: Iterable[Scenario],
    output_dir: str | Path,
    n_steps: int = 31,
    include_noise: bool = True,
    layout: SensorLayout | None = None,
) -> Path:
    cfg = default_config()
    layout = layout or default_sensor_layout()
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    manifest_rows = []

    for scenario in scenarios:
        result = run_scenario(cfg, scenario, layout, n_steps=n_steps, include_noise=include_noise)
        arrays = result_to_arrays(result, layout)
        npz_path = output / f"{scenario.scenario_id}.npz"
        np.savez_compressed(npz_path, **arrays)
        manifest_rows.append(
            {
                "scenario_id": scenario.scenario_id,
                "file": npz_path.name,
                "speed_mps": scenario.speed_mps,
                "load_scale": scenario.load_scale,
                "lane": scenario.lane,
                "temperature_uniform_c": scenario.temperature_uniform_c,
                "deck_gradient_c": scenario.deck_gradient_c,
                "cable_temperature_c": scenario.cable_temperature_c,
                "damping_ratio": scenario.damping_ratio,
                "noise_snr_db": scenario.noise_snr_db,
                "dropout_rate": scenario.dropout_rate,
                "damage": json.dumps(asdict(scenario.damage), sort_keys=True),
            }
        )

    manifest = pd.DataFrame(manifest_rows)
    manifest_path = output / "manifest.csv"
    manifest.to_csv(manifest_path, index=False)
    metadata = {
        "n_scenarios": len(manifest_rows),
        "n_steps": n_steps,
        "sensor_names": [s.name for s in layout.sensors],
        "sensor_definitions": [asdict(s) for s in layout.sensors],
    }
    (output / "metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    return manifest_path
