"""Stage-6 inverse multi-fidelity PINN.

The model maps sparse virtual sensors to a full deck displacement field and
physical inverse parameters: cable area loss, cable prestress loss, deck/pylon
stiffness loss, bearing stiffness loss, load scale and temperature variables.
"""

from __future__ import annotations

from dataclasses import asdict, replace
from pathlib import Path
import csv
import json
import shutil
import time
import zipfile
from typing import Dict, Iterable, List, Sequence, Tuple

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from .config import BridgeConfig3D, Damage, Scenario, config_for_fidelity, stay_force_dense_sensor_layout
from .opensees_model import run_scenario
from .scenarios import DAMAGE_CABLES, DECK_ZONES, PYLON_ZONES
from .stage5 import _layout_for_config, run_form_finding


SPLIT_ORDER = ("train", "validation", "test", "blind")
LANES = ("left", "center", "right")
NUISANCE_TARGETS = ("load_scale", "temperature_uniform_c", "deck_gradient_c")
TARGET_NAMES = (
    tuple(f"area_loss:{name}" for name in DAMAGE_CABLES)
    + tuple(f"prestress_loss:{name}" for name in DAMAGE_CABLES)
    + tuple(f"deck_loss:{zone}" for zone in DECK_ZONES)
    + tuple(f"pylon_loss:{zone}" for zone in PYLON_ZONES)
    + ("bearing_stiffness_loss",)
    + NUISANCE_TARGETS
)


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


def _torch_device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def _lane_code(lane: str) -> float:
    return {"left": -1.0, "center": 0.0, "right": 1.0}.get(lane, 0.0)


def _damage_for_inverse_class(cls: str, rng: np.random.Generator) -> Damage:
    if cls == "D0":
        return Damage()
    if cls == "D1":
        return Damage(cable_area_loss={str(rng.choice(DAMAGE_CABLES)): float(rng.uniform(0.05, 0.30))})
    if cls == "D2":
        return Damage(cable_prestress_loss={str(rng.choice(DAMAGE_CABLES)): float(rng.uniform(0.05, 0.25))})
    if cls == "D3":
        cable = str(rng.choice(DAMAGE_CABLES))
        return Damage(
            cable_area_loss={cable: float(rng.uniform(0.05, 0.25))},
            cable_prestress_loss={cable: float(rng.uniform(0.05, 0.20))},
        )
    if cls == "D4":
        cables = rng.choice(DAMAGE_CABLES, size=2, replace=False)
        return Damage(
            cable_area_loss={str(cables[0]): float(rng.uniform(0.05, 0.22))},
            cable_prestress_loss={str(cables[1]): float(rng.uniform(0.05, 0.18))},
        )
    if cls == "D5":
        return Damage(deck_stiffness_loss={str(rng.choice(DECK_ZONES)): float(rng.uniform(0.05, 0.25))})
    if cls == "D6":
        return Damage(bearing_stiffness_scale=float(rng.uniform(0.25, 0.85)))
    if cls == "D7":
        return Damage(
            pylon_stiffness_loss={str(rng.choice(PYLON_ZONES)): float(rng.uniform(0.05, 0.20))},
            bearing_stiffness_scale=float(rng.uniform(0.45, 1.0)),
        )
    raise ValueError(f"Unknown inverse class: {cls}")


def _inverse_scenarios(n_scenarios: int, seed: int) -> List[Scenario]:
    if n_scenarios % 8 != 0:
        raise ValueError("n_mf must be a multiple of 8 to keep D0-D7 balanced.")
    rng = np.random.default_rng(seed)
    scenarios: List[Scenario] = []
    for i in range(n_scenarios):
        cls = f"D{i % 8}"
        lane = LANES[i % len(LANES)]
        speed = float(rng.uniform(8.0, 28.0))
        load_scale = float(rng.uniform(0.75, 1.25))
        temp = float(rng.uniform(-15.0, 35.0))
        gradient = float(rng.uniform(-10.0, 10.0))
        scenarios.append(
            Scenario(
                scenario_id=f"{cls}_INV_{i:04d}",
                speed_mps=speed,
                load_scale=load_scale,
                lane=lane,
                temperature_uniform_c=temp,
                deck_gradient_c=gradient,
                cable_temperature_c=float(temp + 0.4 * gradient),
                damping_ratio=float(rng.uniform(0.006, 0.018)),
                noise_snr_db=float(rng.uniform(30.0, 45.0)),
                dropout_rate=float(rng.uniform(0.0, 0.08)),
                damage=_damage_for_inverse_class(cls, rng),
                seed=seed + i,
            )
        )
    return scenarios


def _split_scenarios(scenarios: Sequence[Scenario]) -> Dict[str, str]:
    split_map: Dict[str, str] = {}
    for cls in [f"D{i}" for i in range(8)]:
        cls_items = [s for s in scenarios if s.scenario_id.startswith(f"{cls}_")]
        n = len(cls_items)
        if n < 4:
            labels = ["train"] * n
            for scenario, split in zip(cls_items, labels):
                split_map[scenario.scenario_id] = split
            continue
        n_blind = max(1, round(0.10 * n))
        n_val = max(1, round(0.15 * n))
        n_test = max(1, round(0.15 * n))
        n_train = max(1, n - n_blind - n_val - n_test)
        while n_train + n_val + n_test + n_blind > n:
            if n_test > 1:
                n_test -= 1
            elif n_val > 1:
                n_val -= 1
            elif n_blind > 1:
                n_blind -= 1
            else:
                break
        labels = ["train"] * n_train + ["validation"] * n_val + ["test"] * n_test + ["blind"] * n_blind
        for scenario, split in zip(cls_items, labels):
            split_map[scenario.scenario_id] = split
    return split_map


def _select_hf_anchor_ids(scenarios: Sequence[Scenario], split_map: Dict[str, str], n_hf: int) -> set[str]:
    quotas = {
        "train": max(1, int(round(0.60 * n_hf))),
        "validation": max(1, int(round(0.15 * n_hf))),
        "test": max(1, int(round(0.15 * n_hf))),
        "blind": max(1, n_hf),
    }
    used = sum(quotas[s] for s in ("train", "validation", "test"))
    quotas["blind"] = max(0, n_hf - used)
    selected: set[str] = set()
    for split in SPLIT_ORDER:
        candidates = [s.scenario_id for s in scenarios if split_map[s.scenario_id] == split]
        by_class: Dict[str, List[str]] = {f"D{i}": [] for i in range(8)}
        for sid in candidates:
            by_class[sid.split("_", 1)[0]].append(sid)
        ordered = []
        while len(ordered) < len(candidates):
            progressed = False
            for cls in [f"D{i}" for i in range(8)]:
                if by_class[cls]:
                    ordered.append(by_class[cls].pop(0))
                    progressed = True
            if not progressed:
                break
        selected.update(ordered[: quotas[split]])
    return selected


def _target_vector(scenario: Scenario) -> np.ndarray:
    damage = scenario.damage
    values: List[float] = []
    values.extend(float(damage.cable_area_loss.get(name, 0.0)) for name in DAMAGE_CABLES)
    values.extend(float(damage.cable_prestress_loss.get(name, 0.0)) for name in DAMAGE_CABLES)
    values.extend(float(damage.deck_stiffness_loss.get(zone, 0.0)) for zone in DECK_ZONES)
    values.extend(float(damage.pylon_stiffness_loss.get(zone, 0.0)) for zone in PYLON_ZONES)
    values.append(float(max(0.0, 1.0 - damage.bearing_stiffness_scale)))
    values.extend([scenario.load_scale, scenario.temperature_uniform_c, scenario.deck_gradient_c])
    return np.asarray(values, dtype=float)


def _deck_to_reference_grid(deck_uz: np.ndarray, cfg: BridgeConfig3D, reference_step: float = 10.0) -> np.ndarray:
    source_x = np.linspace(0.0, cfg.total_length, deck_uz.shape[1])
    target_x = np.arange(0.0, cfg.total_length + 0.5 * reference_step, reference_step)
    rows = [np.interp(target_x, source_x, row) for row in deck_uz]
    return np.asarray(rows, dtype=float)


def _write_inverse_record(
    dataset_dir: Path,
    scenario: Scenario,
    cfg: BridgeConfig3D,
    fidelity: str,
    split: str,
    layout,
    n_steps: int,
    include_noise: bool,
) -> Dict[str, object]:
    mapped_layout = _layout_for_config(layout, cfg)
    result = run_scenario(cfg, scenario, mapped_layout, n_steps=n_steps, include_noise=include_noise)
    sensor_names = list(result.sensors)
    sensors = np.column_stack([result.sensors[name] for name in sensor_names])
    deck_ref = _deck_to_reference_grid(result.deck_uz, cfg)
    theta = _target_vector(scenario)
    record_id = f"{scenario.scenario_id}_{fidelity}"
    npz_name = f"{record_id}.npz"
    np.savez_compressed(
        dataset_dir / npz_name,
        time=result.time,
        vehicle_front_x=result.vehicle_front_x,
        sensors=sensors,
        sensor_names=np.array(sensor_names),
        deck_uz_ref=deck_ref,
        theta=theta,
        target_names=np.array(TARGET_NAMES),
        fidelity=np.array(fidelity),
    )
    row = {
        "record_id": record_id,
        "base_scenario_id": scenario.scenario_id,
        "file": npz_name,
        "split": split,
        "fidelity": fidelity,
        "fidelity_code": 1.0 if fidelity == "HF" else 0.0,
        "damage_class": scenario.scenario_id.split("_", 1)[0],
        "speed_mps": scenario.speed_mps,
        "lane": scenario.lane,
        "load_scale": scenario.load_scale,
        "temperature_uniform_c": scenario.temperature_uniform_c,
        "deck_gradient_c": scenario.deck_gradient_c,
        "cable_temperature_c": scenario.cable_temperature_c,
        "damping_ratio": scenario.damping_ratio,
        "noise_snr_db": scenario.noise_snr_db,
        "dropout_rate": scenario.dropout_rate,
        "damage": json.dumps(asdict(scenario.damage), sort_keys=True),
    }
    for name, value in zip(TARGET_NAMES, theta):
        row[name] = float(value)
    return row


def build_stage6_dataset(
    output_dir: str | Path,
    n_mf: int = 96,
    n_hf: int = 16,
    n_steps: int = 9,
    seed: int = 20260624,
    include_noise: bool = True,
    reuse_dataset: bool = False,
) -> Path:
    dataset = Path(output_dir)
    dataset.mkdir(parents=True, exist_ok=True)
    manifest_path = dataset / "manifest.csv"
    if reuse_dataset and manifest_path.exists():
        return manifest_path

    scenarios = _inverse_scenarios(n_mf, seed)
    split_map = _split_scenarios(scenarios)
    hf_ids = _select_hf_anchor_ids(scenarios, split_map, n_hf)
    layout = stay_force_dense_sensor_layout()
    mf_cfg = config_for_fidelity("MF")
    hf_seed_cfg = config_for_fidelity("HF")
    form_summary = run_form_finding(hf_seed_cfg, dataset / "hf_form_finding")
    hf_cfg = replace(hf_seed_cfg, cable_initial_strain_overrides=dict(form_summary["strains"]))

    rows: List[Dict[str, object]] = []
    for scenario in scenarios:
        split = split_map[scenario.scenario_id]
        rows.append(_write_inverse_record(dataset, scenario, mf_cfg, "MF", split, layout, n_steps, include_noise))
        if scenario.scenario_id in hf_ids:
            rows.append(_write_inverse_record(dataset, scenario, hf_cfg, "HF", split, layout, n_steps, include_noise))

    manifest = pd.DataFrame(rows)
    manifest.to_csv(manifest_path, index=False)
    metadata = {
        "stage": "stage_6_inverse_multifidelity_dataset",
        "n_mf": n_mf,
        "n_hf": n_hf,
        "n_records": int(len(manifest)),
        "n_steps": n_steps,
        "include_noise": include_noise,
        "layout": "stay_force_dense",
        "target_names": list(TARGET_NAMES),
        "hf_form_finding": {k: v for k, v in form_summary.items() if k != "strains"},
    }
    (dataset / "metadata.json").write_text(json.dumps(_json_ready(metadata), indent=2), encoding="utf-8")
    return manifest_path


def _load_stage6_arrays(dataset_dir: Path) -> Dict[str, object]:
    manifest = pd.read_csv(dataset_dir / "manifest.csv")
    x_rows: List[np.ndarray] = []
    theta_rows: List[np.ndarray] = []
    field_rows: List[np.ndarray] = []
    record_ids: List[str] = []
    splits: List[str] = []
    fidelities: List[str] = []
    classes: List[str] = []
    sensor_names: List[str] = []
    for _, row in manifest.iterrows():
        npz = np.load(dataset_dir / row["file"], allow_pickle=True)
        sensors = np.nan_to_num(npz["sensors"].astype(float), nan=0.0)
        time_v = npz["time"].astype(float)
        vehicle_x = npz["vehicle_front_x"].astype(float)
        lane = _lane_code(str(row["lane"]))
        known = np.array(
            [
                float(row["speed_mps"]) / 30.0,
                lane,
                float(row["fidelity_code"]),
            ],
            dtype=float,
        )
        x = np.concatenate(
            [
                sensors.ravel(),
                time_v / max(float(np.nanmax(np.abs(time_v))), 1.0),
                vehicle_x / 400.0,
                known,
            ]
        )
        x_rows.append(x)
        theta_rows.append(npz["theta"].astype(float))
        field_rows.append(npz["deck_uz_ref"].astype(float).ravel())
        record_ids.append(str(row["record_id"]))
        splits.append(str(row["split"]))
        fidelities.append(str(row["fidelity"]))
        classes.append(str(row["damage_class"]))
        if not sensor_names:
            sensor_names = [str(v) for v in npz["sensor_names"]]
    return {
        "manifest": manifest,
        "x": np.vstack(x_rows),
        "theta": np.vstack(theta_rows),
        "field": np.vstack(field_rows),
        "record_ids": np.array(record_ids),
        "splits": np.array(splits),
        "fidelities": np.array(fidelities),
        "classes": np.array(classes),
        "sensor_names": sensor_names,
    }


def _standardize_train(x: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    mean = np.mean(x, axis=0)
    std = np.std(x, axis=0)
    std[std < 1.0e-12] = 1.0
    return (x - mean) / std, mean, std


class InverseMultiFidelityPINN(nn.Module):
    def __init__(self, n_inputs: int, n_theta: int, n_modes: int, hidden: int = 256, depth: int = 4, dropout: float = 0.08) -> None:
        super().__init__()
        layers: List[nn.Module] = []
        width = n_inputs
        for _ in range(depth):
            layers.append(nn.Linear(width, hidden))
            layers.append(nn.LayerNorm(hidden))
            layers.append(nn.SiLU())
            layers.append(nn.Dropout(dropout))
            width = hidden
        self.encoder = nn.Sequential(*layers)
        self.theta_mu = nn.Linear(hidden, n_theta)
        self.theta_logvar = nn.Linear(hidden, n_theta)
        self.q_mu = nn.Linear(hidden, n_modes)
        self.q_logvar = nn.Linear(hidden, n_modes)

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        h = self.encoder(x)
        return self.theta_mu(h), self.theta_logvar(h), self.q_mu(h), self.q_logvar(h)


def _gaussian_nll(mu: torch.Tensor, logvar: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    logvar = torch.clamp(logvar, -7.0, 4.0)
    return 0.5 * (torch.exp(-logvar) * (target - mu) ** 2 + logvar)


def _target_bounds() -> Tuple[np.ndarray, np.ndarray]:
    lower = np.zeros(len(TARGET_NAMES), dtype=float)
    upper = np.ones(len(TARGET_NAMES), dtype=float) * 0.50
    upper[: 2 * len(DAMAGE_CABLES)] = 0.35
    upper[-4] = 0.85
    lower[-3:] = np.array([0.65, -25.0, -15.0], dtype=float)
    upper[-3:] = np.array([1.35, 45.0, 15.0], dtype=float)
    return lower, upper


def _group_slices() -> Dict[str, slice]:
    n_c = len(DAMAGE_CABLES)
    n_d = len(DECK_ZONES)
    n_p = len(PYLON_ZONES)
    i0 = 0
    groups = {
        "area": slice(i0, i0 + n_c),
        "prestress": slice(i0 + n_c, i0 + 2 * n_c),
        "deck": slice(i0 + 2 * n_c, i0 + 2 * n_c + n_d),
        "pylon": slice(i0 + 2 * n_c + n_d, i0 + 2 * n_c + n_d + n_p),
    }
    b0 = i0 + 2 * n_c + n_d + n_p
    groups["bearing"] = slice(b0, b0 + 1)
    groups["nuisance"] = slice(b0 + 1, b0 + 4)
    groups["damage"] = slice(0, b0 + 1)
    return groups


def _physics_bounds_loss(theta_scaled: torch.Tensor, theta_mean: torch.Tensor, theta_std: torch.Tensor) -> torch.Tensor:
    lower_np, upper_np = _target_bounds()
    lower = torch.tensor(lower_np, dtype=theta_scaled.dtype, device=theta_scaled.device)
    upper = torch.tensor(upper_np, dtype=theta_scaled.dtype, device=theta_scaled.device)
    theta = theta_scaled * theta_std + theta_mean
    below = torch.relu(lower - theta)
    above = torch.relu(theta - upper)
    return torch.mean(below**2 + above**2)


def _fit_inverse_model(
    arrays: Dict[str, object],
    output_dir: Path,
    rank: int,
    epochs: int,
    batch_size: int,
    lr: float,
    theta_weight: float,
    field_weight: float,
    physics_weight: float,
    sparsity_weight: float,
    seed: int,
) -> Dict[str, object]:
    torch.manual_seed(seed)
    np.random.seed(seed)
    device = _torch_device()
    output_dir.mkdir(parents=True, exist_ok=True)

    x = arrays["x"]  # type: ignore[assignment]
    theta = arrays["theta"]  # type: ignore[assignment]
    field = arrays["field"]  # type: ignore[assignment]
    splits = arrays["splits"]  # type: ignore[assignment]
    fidelities = arrays["fidelities"]  # type: ignore[assignment]
    train_idx = np.where(splits == "train")[0]
    x_train = x[train_idx]
    theta_train = theta[train_idx]
    field_train = field[train_idx]

    x_train_scaled, x_mean, x_std = _standardize_train(x_train)
    theta_train_scaled, theta_mean, theta_std = _standardize_train(theta_train)
    field_mean = field_train.mean(axis=0)
    centered = field_train - field_mean
    _, singular_values, vt = np.linalg.svd(centered, full_matrices=False)
    basis = vt[:rank].T
    q_train = centered @ basis
    q_train_scaled, q_mean, q_std = _standardize_train(q_train)

    x_all_scaled = (x - x_mean) / x_std
    theta_all_scaled = (theta - theta_mean) / theta_std
    q_all = (field - field_mean) @ basis
    q_all_scaled = (q_all - q_mean) / q_std

    train_weights = np.ones(len(train_idx), dtype=float)
    train_weights[fidelities[train_idx] == "HF"] = 2.5
    theta_dim_weights = np.ones_like(theta_all_scaled, dtype=float)
    damage_slice = _group_slices()["damage"]
    theta_dim_weights[:, damage_slice] += 2.5 * (theta[:, damage_slice] >= 0.04)
    dataset = TensorDataset(
        torch.tensor(x_all_scaled[train_idx], dtype=torch.float32),
        torch.tensor(theta_all_scaled[train_idx], dtype=torch.float32),
        torch.tensor(q_all_scaled[train_idx], dtype=torch.float32),
        torch.tensor(theta_dim_weights[train_idx], dtype=torch.float32),
        torch.tensor(train_weights, dtype=torch.float32),
    )
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=True)
    model = InverseMultiFidelityPINN(x.shape[1], len(TARGET_NAMES), rank).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1.0e-5)
    theta_mean_t = torch.tensor(theta_mean, dtype=torch.float32, device=device)
    theta_std_t = torch.tensor(theta_std, dtype=torch.float32, device=device)

    for _ in range(epochs):
        model.train()
        for xb, tb, qb, twb, wb in loader:
            xb = xb.to(device)
            tb = tb.to(device)
            qb = qb.to(device)
            twb = twb.to(device)
            wb = wb.to(device)
            theta_mu, theta_logvar, q_mu, q_logvar = model(xb)
            loss_theta = torch.mean(wb * (_gaussian_nll(theta_mu, theta_logvar, tb) * twb).mean(dim=1))
            loss_q = torch.mean(wb * _gaussian_nll(q_mu, q_logvar, qb).mean(dim=1))
            bounds = _physics_bounds_loss(theta_mu, theta_mean_t, theta_std_t)
            theta_phys = theta_mu * theta_std_t + theta_mean_t
            sparse = torch.mean(torch.abs(theta_phys[:, damage_slice]))
            loss = theta_weight * loss_theta + field_weight * loss_q + physics_weight * bounds + sparsity_weight * sparse
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()

    checkpoint = {
        "state_dict": model.state_dict(),
        "rank": rank,
        "x_mean": x_mean,
        "x_std": x_std,
        "theta_mean": theta_mean,
        "theta_std": theta_std,
        "q_mean": q_mean,
        "q_std": q_std,
        "field_mean": field_mean,
        "basis": basis,
        "singular_values": singular_values,
        "target_names": list(TARGET_NAMES),
        "sensor_names": arrays["sensor_names"],
        "device": str(device),
    }
    torch.save(checkpoint, output_dir / "inverse_multifidelity_pinn.pt")
    return {"model": model, "checkpoint": checkpoint, "x_all_scaled": x_all_scaled, "q_all_scaled": q_all_scaled}


def _predict_scaled(model: InverseMultiFidelityPINN, x_scaled: np.ndarray, device: torch.device) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    model.eval()
    with torch.no_grad():
        theta_mu, theta_logvar, q_mu, q_logvar = model(torch.tensor(x_scaled, dtype=torch.float32, device=device))
    return (
        theta_mu.cpu().numpy(),
        np.clip(theta_logvar.cpu().numpy(), -7.0, 4.0),
        q_mu.cpu().numpy(),
        np.clip(q_logvar.cpu().numpy(), -7.0, 4.0),
    )


def _reconstruct_field(q_scaled: np.ndarray, checkpoint: Dict[str, object]) -> np.ndarray:
    q = q_scaled * checkpoint["q_std"] + checkpoint["q_mean"]
    return q @ checkpoint["basis"].T + checkpoint["field_mean"]


def _binary_scores(truth: np.ndarray, pred: np.ndarray, threshold: float = 0.05) -> Dict[str, float]:
    truth_bin = truth >= threshold
    pred_bin = pred >= threshold
    tp = float(np.sum(truth_bin & pred_bin))
    fp = float(np.sum(~truth_bin & pred_bin))
    fn = float(np.sum(truth_bin & ~pred_bin))
    tn = float(np.sum(~truth_bin & ~pred_bin))
    precision = tp / max(tp + fp, 1.0)
    recall = tp / max(tp + fn, 1.0)
    f1 = 2.0 * precision * recall / max(precision + recall, 1.0e-12)
    accuracy = (tp + tn) / max(tp + tn + fp + fn, 1.0)
    return {"precision": precision, "recall": recall, "f1": f1, "accuracy": accuracy, "false_positive_rate": fp / max(fp + tn, 1.0)}


def _evaluate_inverse_model(
    arrays: Dict[str, object],
    model_info: Dict[str, object],
    output_dir: Path,
    mc_samples: int = 20,
) -> Tuple[List[Dict[str, object]], List[Dict[str, object]]]:
    output_dir.mkdir(parents=True, exist_ok=True)
    model: InverseMultiFidelityPINN = model_info["model"]
    checkpoint: Dict[str, object] = model_info["checkpoint"]
    device = _torch_device()
    x_scaled = model_info["x_all_scaled"]
    theta_true = arrays["theta"]  # type: ignore[assignment]
    field_true = arrays["field"]  # type: ignore[assignment]
    splits = arrays["splits"]  # type: ignore[assignment]
    fidelities = arrays["fidelities"]  # type: ignore[assignment]
    record_ids = arrays["record_ids"]  # type: ignore[assignment]
    classes = arrays["classes"]  # type: ignore[assignment]
    theta_mu_s, theta_logvar_s, q_mu_s, q_logvar_s = _predict_scaled(model, x_scaled, device)
    theta_pred = theta_mu_s * checkpoint["theta_std"] + checkpoint["theta_mean"]
    theta_sigma = np.sqrt(np.exp(theta_logvar_s)) * checkpoint["theta_std"]
    field_pred = _reconstruct_field(q_mu_s, checkpoint)
    q_sigma_s = np.sqrt(np.exp(q_logvar_s))

    # MC-dropout uncertainty for field and theta means.
    model.train()
    theta_mc = []
    field_mc = []
    with torch.no_grad():
        x_tensor = torch.tensor(x_scaled, dtype=torch.float32, device=device)
        for _ in range(mc_samples):
            tm, _, qm, _ = model(x_tensor)
            theta_mc.append((tm.cpu().numpy() * checkpoint["theta_std"]) + checkpoint["theta_mean"])
            field_mc.append(_reconstruct_field(qm.cpu().numpy(), checkpoint))
    theta_mc = np.stack(theta_mc, axis=0)
    field_mc = np.stack(field_mc, axis=0)
    theta_sigma_total = np.sqrt(theta_sigma**2 + np.var(theta_mc, axis=0))
    field_sigma_total = np.std(field_mc, axis=0)

    groups = _group_slices()
    rows: List[Dict[str, object]] = []
    prediction_rows: List[Dict[str, object]] = []
    for split in SPLIT_ORDER:
        for fidelity in ("MF", "HF", "ALL"):
            mask = splits == split
            if fidelity != "ALL":
                mask = mask & (fidelities == fidelity)
            idx = np.where(mask)[0]
            if len(idx) == 0:
                continue
            theta_e = theta_pred[idx] - theta_true[idx]
            field_e = field_pred[idx] - field_true[idx]
            damage_true = theta_true[idx, groups["damage"]]
            damage_pred = np.clip(theta_pred[idx, groups["damage"]], 0.0, 1.0)
            bin_scores = _binary_scores(damage_true.ravel(), damage_pred.ravel())
            scenario_true_any = (np.max(damage_true, axis=1) >= 0.05).astype(float)
            scenario_pred_any = (np.max(damage_pred, axis=1) >= 0.05).astype(float)
            scenario_scores = _binary_scores(scenario_true_any, scenario_pred_any, threshold=0.5)
            d0_mask = classes[idx] == "D0"
            d0_pred_any = np.max(damage_pred[d0_mask], axis=1) >= 0.05 if np.any(d0_mask) else np.array([], dtype=bool)
            theta_covered = np.abs(theta_e) <= 1.64 * theta_sigma_total[idx]
            field_covered = np.abs(field_e) <= 1.64 * np.maximum(field_sigma_total[idx], 1.0e-9)
            rows.append(
                {
                    "split": split,
                    "fidelity": fidelity,
                    "n_records": int(len(idx)),
                    "field_mae_mm": float(1000.0 * np.mean(np.abs(field_e))),
                    "field_rmse_mm": float(1000.0 * np.sqrt(np.mean(field_e**2))),
                    "field_coverage90": float(np.mean(field_covered)),
                    "area_loss_mae_pct": float(100.0 * np.mean(np.abs(theta_e[:, groups["area"]]))),
                    "prestress_loss_mae_pct": float(100.0 * np.mean(np.abs(theta_e[:, groups["prestress"]]))),
                    "deck_loss_mae_pct": float(100.0 * np.mean(np.abs(theta_e[:, groups["deck"]]))),
                    "pylon_loss_mae_pct": float(100.0 * np.mean(np.abs(theta_e[:, groups["pylon"]]))),
                    "bearing_loss_mae_pct": float(100.0 * np.mean(np.abs(theta_e[:, groups["bearing"]]))),
                    "load_scale_mae": float(np.mean(np.abs(theta_e[:, -3]))),
                    "temperature_mae_C": float(np.mean(np.abs(theta_e[:, -2]))),
                    "deck_gradient_mae_C": float(np.mean(np.abs(theta_e[:, -1]))),
                    "damage_precision": bin_scores["precision"],
                    "damage_recall": bin_scores["recall"],
                    "damage_f1": bin_scores["f1"],
                    "damage_false_positive_rate_all_params": bin_scores["false_positive_rate"],
                    "scenario_damage_precision": scenario_scores["precision"],
                    "scenario_damage_recall": scenario_scores["recall"],
                    "scenario_damage_f1": scenario_scores["f1"],
                    "false_positive_rate_D0_scenario": float(np.mean(d0_pred_any)) if len(d0_pred_any) else float("nan"),
                    "theta_coverage90": float(np.mean(theta_covered)),
                    "mean_theta_sigma": float(np.mean(theta_sigma_total[idx])),
                }
            )

    for i, rid in enumerate(record_ids):
        row = {
            "record_id": str(rid),
            "split": str(splits[i]),
            "fidelity": str(fidelities[i]),
            "damage_class": str(classes[i]),
            "field_mae_mm": float(1000.0 * np.mean(np.abs(field_pred[i] - field_true[i]))),
            "max_true_damage": float(np.max(theta_true[i, groups["damage"]])),
            "max_pred_damage": float(np.max(theta_pred[i, groups["damage"]])),
            "load_scale_true": float(theta_true[i, -3]),
            "load_scale_pred": float(theta_pred[i, -3]),
            "temperature_true_C": float(theta_true[i, -2]),
            "temperature_pred_C": float(theta_pred[i, -2]),
            "gradient_true_C": float(theta_true[i, -1]),
            "gradient_pred_C": float(theta_pred[i, -1]),
        }
        for name, true_value, pred_value, sigma_value in zip(TARGET_NAMES, theta_true[i], theta_pred[i], theta_sigma_total[i]):
            row[f"true_{name}"] = float(true_value)
            row[f"pred_{name}"] = float(pred_value)
            row[f"sigma_{name}"] = float(sigma_value)
        prediction_rows.append(row)

    _write_rows(output_dir / "inverse_metrics.csv", rows)
    _write_rows(output_dir / "inverse_predictions.csv", prediction_rows)
    return rows, prediction_rows


def _write_stage6_report(
    output_dir: Path,
    summary: Dict[str, object],
    metrics: Sequence[Dict[str, object]],
) -> Path:
    report = output_dir / "reporte_etapa_6_pinn_inversa_multifidelidad.md"
    selected = [row for row in metrics if row["fidelity"] == "ALL"]
    lines = [
        "# Etapa 6 - PINN inversa y multi-fidelidad",
        "",
        "## Objetivo",
        "",
        "Evolucionar el ROM/PINN hacia inferencia inversa: reconstruccion del campo de desplazamientos no medido y estimacion de parametros fisicos de dano, apoyos y variables nuisance.",
        "",
        "## Modelo implementado",
        "",
        "- Entrada: historias de sensores escasos/densos de tirantes, desplazamientos y aceleraciones virtuales.",
        "- Salida 1: coeficientes POD del campo completo de desplazamientos verticales del tablero.",
        "- Salida 2: vector fisico inverso con perdidas de area, perdidas de pretensado, dano tablero/pilono, perdida de rigidez de apoyos, carga y temperatura.",
        "- Incertidumbre: varianza heteroscedastica por salida mas MC-dropout en evaluacion.",
        "- Multi-fidelidad: entrenamiento con volumen MF y anclas HF ponderadas.",
        "- Priors fisicos: cotas de parametros y regularizacion de esparsidad de dano.",
        "",
        "## Configuracion de corrida",
        "",
        f"- Registros MF: `{summary['n_mf']}`",
        f"- Anclas HF: `{summary['n_hf']}`",
        f"- Posiciones por escenario: `{summary['n_steps']}`",
        f"- Epocas: `{summary['epochs']}`",
        f"- Rank POD: `{summary['rank']}`",
        f"- Dispositivo PyTorch: `{summary['device']}`",
        f"- GPU: `{summary['gpu_name']}`",
        "",
        "## Metricas principales",
        "",
        "| Split | Fid | N | Campo MAE mm | Area MAE % | Pretensado MAE % | Deck MAE % | Pylon MAE % | Apoyo MAE % | F1 param | F1 esc | FPR D0 | Cov theta 90 |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in selected:
        lines.append(
            "| {split} | {fidelity} | {n_records} | {field_mae_mm:.3f} | {area_loss_mae_pct:.2f} | {prestress_loss_mae_pct:.2f} | {deck_loss_mae_pct:.2f} | {pylon_loss_mae_pct:.2f} | {bearing_loss_mae_pct:.2f} | {damage_f1:.3f} | {scenario_damage_f1:.3f} | {false_positive_rate_D0_scenario:.3f} | {theta_coverage90:.3f} |".format(
                **row
            )
        )
    lines.extend(
        [
            "",
            "## Lectura tecnica",
            "",
            "Esta etapa ya no evalua solo reconstruccion: la red estima parametros fisicos inversos y cuantifica incertidumbre.",
            "Las metricas de dano deben leerse por grupo: area y pretensado de cables son los objetivos mas directamente observables con sensores de fuerza; tablero, pilono y apoyos son mas globales y requieren mas escenarios para bajar incertidumbre.",
            "`F1 param` mide localizacion fina por parametro; `F1 esc` mide deteccion de presencia de dano a nivel escenario.",
            "Las variables de carga y temperatura se tratan como nuisance: se predicen para evitar que la red confunda variabilidad ambiental con dano.",
            "",
            "## Archivos",
            "",
            "- `dataset/manifest.csv`",
            "- `model/inverse_multifidelity_pinn.pt`",
            "- `metrics/inverse_metrics.csv`",
            "- `metrics/inverse_predictions.csv`",
            "- `stage6_summary.json`",
            "",
        ]
    )
    report.write_text("\n".join(lines), encoding="utf-8")
    return report


def run_stage6_inverse_multifidelity(
    output_dir: str | Path,
    n_mf: int = 96,
    n_hf: int = 16,
    n_steps: int = 9,
    rank: int = 8,
    epochs: int = 140,
    batch_size: int = 32,
    lr: float = 8.0e-4,
    seed: int = 20260624,
    reuse_dataset: bool = False,
) -> Dict[str, object]:
    started = time.perf_counter()
    output = Path(output_dir)
    dataset_dir = output / "dataset"
    model_dir = output / "model"
    metrics_dir = output / "metrics"
    for path in (dataset_dir, model_dir, metrics_dir):
        path.mkdir(parents=True, exist_ok=True)

    manifest_path = build_stage6_dataset(
        dataset_dir,
        n_mf=n_mf,
        n_hf=n_hf,
        n_steps=n_steps,
        seed=seed,
        include_noise=True,
        reuse_dataset=reuse_dataset,
    )
    arrays = _load_stage6_arrays(dataset_dir)
    model_info = _fit_inverse_model(
        arrays,
        model_dir,
        rank=rank,
        epochs=epochs,
        batch_size=batch_size,
        lr=lr,
        theta_weight=1.0,
        field_weight=0.65,
        physics_weight=0.08,
        sparsity_weight=0.005,
        seed=seed,
    )
    metrics, _ = _evaluate_inverse_model(arrays, model_info, metrics_dir, mc_samples=20)
    device = _torch_device()
    summary = {
        "stage": "stage_6_inverse_multifidelity_pinn",
        "output_dir": str(output),
        "dataset_manifest": str(manifest_path),
        "n_mf": n_mf,
        "n_hf": n_hf,
        "n_records": int(len(arrays["record_ids"])),
        "n_steps": n_steps,
        "rank": rank,
        "epochs": epochs,
        "batch_size": batch_size,
        "lr": lr,
        "seed": seed,
        "device": str(device),
        "cuda_available": bool(torch.cuda.is_available()),
        "gpu_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "",
        "runtime_s": float(time.perf_counter() - started),
        "metrics": metrics,
    }
    report = _write_stage6_report(output, summary, metrics)
    summary["report"] = str(report)
    (output / "stage6_summary.json").write_text(json.dumps(_json_ready(summary), indent=2), encoding="utf-8")
    return summary


def package_stage6(output_dir: str | Path, package_dir: str | Path) -> Dict[str, str]:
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
    source_files = [
        root / "run_bridge_pinns_pipeline.py",
        root / "bridge_pinns" / "config.py",
        root / "bridge_pinns" / "opensees_model.py",
        root / "bridge_pinns" / "stage5.py",
        root / "bridge_pinns" / "stage6.py",
        root / "bridge_pinns" / "rom_pinn.py",
        root / "bridge_pinns" / "scenarios.py",
    ]
    for source in source_files:
        target = code_dir / source.relative_to(root)
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, target)

    for source in [
        output / "reporte_etapa_6_pinn_inversa_multifidelidad.md",
        output / "stage6_summary.json",
        output / "dataset" / "manifest.csv",
        output / "dataset" / "metadata.json",
        output / "metrics" / "inverse_metrics.csv",
        output / "metrics" / "inverse_predictions.csv",
        output / "model" / "inverse_multifidelity_pinn.pt",
    ]:
        if source.exists():
            target = report_dir / source.relative_to(output)
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(source, target)

    manifest = package / "manifest_codigo_etapa_6.md"
    manifest.write_text(
        "\n".join(
            [
                "# Manifest codigo Etapa 6",
                "",
                "Incluye codigo fuente, reporte, manifiesto de dataset y metricas compactas de la PINN inversa multi-fidelidad.",
                "",
                "- `codigo/bridge_pinns/stage6.py`",
                "- `codigo/bridge_pinns/stage5.py`",
                "- `codigo/bridge_pinns/opensees_model.py`",
                "- `reportes/reporte_etapa_6_pinn_inversa_multifidelidad.md`",
            ]
        ),
        encoding="utf-8",
    )

    code_zip = package / "codigo_etapa_6_pinn_inversa_multifidelidad.zip"
    with zipfile.ZipFile(code_zip, "w", zipfile.ZIP_DEFLATED) as zf:
        for path in code_dir.rglob("*"):
            if path.is_file():
                zf.write(path, Path("codigo") / path.relative_to(code_dir))

    package_zip = package / "paquete_etapa_6_pinn_inversa_multifidelidad.zip"
    with zipfile.ZipFile(package_zip, "w", zipfile.ZIP_DEFLATED) as zf:
        zf.write(manifest, manifest.name)
        for base in (code_dir, report_dir):
            for path in base.rglob("*"):
                if path.is_file():
                    zf.write(path, base.name / path.relative_to(base))
    return {"code_zip": str(code_zip), "package_zip": str(package_zip), "manifest": str(manifest)}
