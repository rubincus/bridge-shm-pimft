"""Stage-6C pairwise inverse localization with mechanism specialists.

This stage attacks the weak fine-parameter localization observed in Stage 6B.
Each damaged response is paired with an intact D0 response under the same
traffic, temperature and fidelity assumptions. The network receives the
baseline-normalized delta and uses mechanism-specific heads for cable area,
cable prestress, deck, pylon and bearing parameters.
"""

from __future__ import annotations

from dataclasses import asdict, replace
from pathlib import Path
import csv
import json
import shutil
import time
import zipfile
from typing import Dict, List, Sequence, Tuple

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from .config import Damage, Scenario, config_for_fidelity, sensor_layout_by_name
from .opensees_model import _add_noise_and_dropout, run_scenario
from .scenarios import DAMAGE_CABLES, DECK_ZONES, PYLON_ZONES
from .stage5 import _layout_for_config, run_form_finding
from .stage6 import TARGET_NAMES, _deck_to_reference_grid, _lane_code, _target_vector, _torch_device
from .stage6b import (
    DAMAGE_TARGET_NAMES,
    NUISANCE_TARGET_NAMES,
    SPLIT_ORDER,
    _balanced_localization_scenarios,
    _binary_scores,
    _damage_upper_bounds,
    _json_ready,
    _positive_mae_pct,
    _select_hf_records,
    _write_rows,
)


MECHANISM_ORDER = ("area", "prestress", "deck", "pylon", "bearing")
MECHANISM_SLICES: Dict[str, slice] = {
    "area": slice(0, len(DAMAGE_CABLES)),
    "prestress": slice(len(DAMAGE_CABLES), 2 * len(DAMAGE_CABLES)),
    "deck": slice(2 * len(DAMAGE_CABLES), 2 * len(DAMAGE_CABLES) + len(DECK_ZONES)),
    "pylon": slice(2 * len(DAMAGE_CABLES) + len(DECK_ZONES), 2 * len(DAMAGE_CABLES) + len(DECK_ZONES) + len(PYLON_ZONES)),
    "bearing": slice(len(DAMAGE_TARGET_NAMES) - 1, len(DAMAGE_TARGET_NAMES)),
}
MECHANISM_DIMS = {name: int(slc.stop - slc.start) for name, slc in MECHANISM_SLICES.items()}
LANES = ("left", "center", "right")


def _sensor_scale(baseline_sensors: np.ndarray) -> np.ndarray:
    spread = np.nanstd(baseline_sensors, axis=0)
    amplitude = np.nanmax(np.abs(baseline_sensors), axis=0)
    scale = np.maximum(spread, 0.05 * amplitude)
    scale = np.where(np.isfinite(scale) & (scale > 1.0e-12), scale, 1.0)
    return scale.astype(float)


def _baseline_scenario(scenario: Scenario) -> Scenario:
    return replace(
        scenario,
        scenario_id=f"{scenario.scenario_id}_BASE",
        damage=Damage(),
        seed=int(scenario.seed + 99_991),
    )


def _write_paired_record(
    dataset_dir: Path,
    scenario: Scenario,
    cfg,
    fidelity: str,
    split: str,
    layout,
    n_steps: int,
    include_noise: bool,
    source: str,
    include_baseline_noise: bool = False,
) -> Dict[str, object]:
    mapped_layout = _layout_for_config(layout, cfg)
    baseline_scenario = _baseline_scenario(scenario)
    baseline = run_scenario(cfg, baseline_scenario, mapped_layout, n_steps=n_steps, include_noise=False)
    damaged = run_scenario(cfg, scenario, mapped_layout, n_steps=n_steps, include_noise=include_noise)

    sensor_names = list(damaged.sensors)
    sensors = np.column_stack([damaged.sensors[name] for name in sensor_names])
    baseline_sensor_series = baseline.sensors
    if include_baseline_noise:
        baseline_sensor_series = _add_noise_and_dropout(baseline_sensor_series, baseline_scenario)
    baseline_sensors = np.column_stack([baseline_sensor_series[name] for name in sensor_names])
    clean_baseline_sensors = np.column_stack([baseline.sensors[name] for name in sensor_names])
    sensor_delta = sensors - baseline_sensors
    scale = _sensor_scale(baseline_sensors)

    deck_ref = _deck_to_reference_grid(damaged.deck_uz, cfg)
    baseline_deck_ref = _deck_to_reference_grid(baseline.deck_uz, cfg)
    deck_delta_ref = deck_ref - baseline_deck_ref
    theta = _target_vector(scenario)
    record_id = f"{scenario.scenario_id}_{fidelity}"
    npz_name = f"{record_id}.npz"
    np.savez_compressed(
        dataset_dir / npz_name,
        time=damaged.time,
        vehicle_front_x=damaged.vehicle_front_x,
        sensors=sensors,
        baseline_sensors=baseline_sensors,
        clean_baseline_sensors=clean_baseline_sensors,
        sensor_delta=sensor_delta,
        sensor_scale=scale,
        sensor_names=np.array(sensor_names),
        deck_uz_ref=deck_ref,
        baseline_deck_uz_ref=baseline_deck_ref,
        deck_delta_ref=deck_delta_ref,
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
        "damage_class": "D0" if float(np.max(theta[: len(DAMAGE_TARGET_NAMES)])) < 0.05 else "DAMAGED",
        "sample_source": source,
        "speed_mps": scenario.speed_mps,
        "lane": scenario.lane,
        "load_scale": scenario.load_scale,
        "temperature_uniform_c": scenario.temperature_uniform_c,
        "deck_gradient_c": scenario.deck_gradient_c,
        "cable_temperature_c": scenario.cable_temperature_c,
        "damping_ratio": scenario.damping_ratio,
        "noise_snr_db": scenario.noise_snr_db,
        "dropout_rate": scenario.dropout_rate,
        "baseline_reference_noisy": bool(include_baseline_noise),
        "damage": json.dumps(asdict(scenario.damage), sort_keys=True),
    }
    for name, value in zip(TARGET_NAMES, theta):
        row[name] = float(value)
    return row


def build_stage6c_dataset(
    output_dir: str | Path,
    positives_per_param: int = 8,
    n_d0: int = 72,
    n_combo: int = 56,
    n_hf: int = 24,
    n_steps: int = 9,
    seed: int = 20260624,
    layout_name: str = "stay_dense",
    reuse_dataset: bool = False,
    include_baseline_noise: bool = False,
) -> Path:
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    manifest_path = output / "manifest.csv"
    if reuse_dataset and manifest_path.exists():
        return manifest_path

    rows = _balanced_localization_scenarios(positives_per_param, n_d0, n_combo, seed)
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
        "stage": "stage_6c_pairwise_specialist_dataset",
        "pairing": "damaged_response_minus_intact_D0_same_traffic_temperature_fidelity",
        "baseline_reference_noisy": bool(include_baseline_noise),
        "layout_name": layout_name,
        "sensor_names": [sensor.name for sensor in layout.sensors],
        "sensor_definitions": [asdict(sensor) for sensor in layout.sensors],
        "positives_per_param": positives_per_param,
        "n_damage_parameters": len(DAMAGE_TARGET_NAMES),
        "n_d0": n_d0,
        "n_combo": n_combo,
        "n_hf": n_hf,
        "n_records": int(len(manifest)),
        "n_steps": n_steps,
        "target_names": list(TARGET_NAMES),
        "damage_target_names": list(DAMAGE_TARGET_NAMES),
        "stage4_sensor_basis": "Stage 4 alternatives selected stay_dense as the best score; hybrid remains available via --layout-name.",
        "hf_form_finding": {k: v for k, v in form_summary.items() if k != "strains"},
    }
    (output / "metadata.json").write_text(json.dumps(_json_ready(metadata), indent=2), encoding="utf-8")
    return manifest_path


def _standardize_train(x: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    mean = x.mean(axis=0)
    std = x.std(axis=0)
    std[std < 1.0e-12] = 1.0
    return (x - mean) / std, mean, std


def _load_stage6c_arrays(dataset_dir: Path) -> Dict[str, object]:
    manifest = pd.read_csv(dataset_dir / "manifest.csv")
    x_rows: List[np.ndarray] = []
    theta_rows: List[np.ndarray] = []
    field_rows: List[np.ndarray] = []
    baseline_field_rows: List[np.ndarray] = []
    field_delta_rows: List[np.ndarray] = []
    record_ids: List[str] = []
    splits: List[str] = []
    fidelities: List[str] = []
    classes: List[str] = []
    sources: List[str] = []
    sensor_names: List[str] = []
    for _, row in manifest.iterrows():
        npz = np.load(dataset_dir / row["file"], allow_pickle=True)
        sensors = np.nan_to_num(npz["sensors"].astype(float), nan=0.0)
        baseline = np.nan_to_num(npz["baseline_sensors"].astype(float), nan=0.0)
        delta = np.nan_to_num(npz["sensor_delta"].astype(float), nan=0.0)
        scale = np.asarray(npz["sensor_scale"], dtype=float).reshape(1, -1)
        scale[~np.isfinite(scale) | (scale < 1.0e-12)] = 1.0
        delta_norm = delta / scale
        relative_delta = delta / (np.abs(baseline) + scale)
        sensors_norm = sensors / scale
        baseline_norm = baseline / scale
        time_v = np.asarray(npz["time"], dtype=float)
        vehicle_x = np.asarray(npz["vehicle_front_x"], dtype=float)
        known = np.array(
            [
                float(row["speed_mps"]) / 30.0,
                _lane_code(str(row["lane"])),
                float(row["fidelity_code"]),
            ],
            dtype=float,
        )
        x = np.concatenate(
            [
                delta_norm.ravel(),
                relative_delta.ravel(),
                sensors_norm.ravel(),
                baseline_norm.ravel(),
                time_v / max(float(np.nanmax(np.abs(time_v))), 1.0),
                vehicle_x / 400.0,
                known,
            ]
        )
        x_rows.append(x)
        theta_rows.append(np.asarray(npz["theta"], dtype=float))
        field = np.asarray(npz["deck_uz_ref"], dtype=float).ravel()
        baseline_field = np.asarray(npz["baseline_deck_uz_ref"], dtype=float).ravel()
        field_delta = np.asarray(npz["deck_delta_ref"], dtype=float).ravel()
        field_rows.append(field)
        baseline_field_rows.append(baseline_field)
        field_delta_rows.append(field_delta)
        record_ids.append(str(row["record_id"]))
        splits.append(str(row["split"]))
        fidelities.append(str(row["fidelity"]))
        classes.append(str(row["damage_class"]))
        sources.append(str(row.get("sample_source", "")))
        if not sensor_names:
            sensor_names = [str(v) for v in npz["sensor_names"]]
    return {
        "manifest": manifest,
        "x": np.vstack(x_rows),
        "theta": np.vstack(theta_rows),
        "field": np.vstack(field_rows),
        "baseline_field": np.vstack(baseline_field_rows),
        "field_delta": np.vstack(field_delta_rows),
        "record_ids": np.array(record_ids),
        "splits": np.array(splits),
        "fidelities": np.array(fidelities),
        "classes": np.array(classes),
        "sources": np.array(sources),
        "sensor_names": sensor_names,
    }


def _prepare_pairwise_arrays(arrays: Dict[str, object], rank: int) -> Dict[str, object]:
    x = arrays["x"]  # type: ignore[assignment]
    theta = arrays["theta"]  # type: ignore[assignment]
    field_delta = arrays["field_delta"]  # type: ignore[assignment]
    splits = arrays["splits"]  # type: ignore[assignment]
    train_idx = np.where(splits == "train")[0]

    _, x_mean, x_std = _standardize_train(x[train_idx])
    delta_mean = field_delta[train_idx].mean(axis=0)
    centered = field_delta[train_idx] - delta_mean
    _, singular_values, vt = np.linalg.svd(centered, full_matrices=False)
    basis = vt[:rank].T
    q = (field_delta - delta_mean) @ basis
    _, q_mean, q_std = _standardize_train(q[train_idx])
    nuisance = theta[:, -3:].astype(float)
    _, nuisance_mean, nuisance_std = _standardize_train(nuisance[train_idx])
    damage = theta[:, : len(DAMAGE_TARGET_NAMES)].astype(float)
    return {
        "x_scaled": (x - x_mean) / x_std,
        "damage": damage,
        "presence": (damage >= 0.05).astype(float),
        "nuisance_scaled": (nuisance - nuisance_mean) / nuisance_std,
        "q_scaled": (q - q_mean) / q_std,
        "x_mean": x_mean,
        "x_std": x_std,
        "nuisance_mean": nuisance_mean,
        "nuisance_std": nuisance_std,
        "q_mean": q_mean,
        "q_std": q_std,
        "field_delta_mean": delta_mean,
        "basis": basis,
        "singular_values": singular_values,
    }


class PairwiseSpecialistPINN(nn.Module):
    def __init__(
        self,
        n_inputs: int,
        n_nuisance: int,
        n_modes: int,
        hidden: int = 360,
        branch_hidden: int = 160,
        depth: int = 4,
        dropout: float = 0.12,
    ) -> None:
        super().__init__()
        layers: List[nn.Module] = []
        width = n_inputs
        for _ in range(depth):
            layers.extend([nn.Linear(width, hidden), nn.LayerNorm(hidden), nn.SiLU(), nn.Dropout(dropout)])
            width = hidden
        self.encoder = nn.Sequential(*layers)
        self.branches = nn.ModuleDict()
        self.logit_heads = nn.ModuleDict()
        self.damage_heads = nn.ModuleDict()
        for group in MECHANISM_ORDER:
            dim = MECHANISM_DIMS[group]
            self.branches[group] = nn.Sequential(
                nn.Linear(hidden, branch_hidden),
                nn.LayerNorm(branch_hidden),
                nn.SiLU(),
                nn.Dropout(dropout),
            )
            self.logit_heads[group] = nn.Linear(branch_hidden, dim)
            self.damage_heads[group] = nn.Linear(branch_hidden, dim)
        self.nuisance = nn.Sequential(nn.Linear(hidden, branch_hidden), nn.SiLU(), nn.Linear(branch_hidden, n_nuisance))
        self.q = nn.Sequential(nn.Linear(hidden, branch_hidden), nn.SiLU(), nn.Linear(branch_hidden, n_modes))

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        h = self.encoder(x)
        logits = []
        damage_raw = []
        for group in MECHANISM_ORDER:
            z = self.branches[group](h)
            logits.append(self.logit_heads[group](z))
            damage_raw.append(self.damage_heads[group](z))
        return torch.cat(logits, dim=1), torch.cat(damage_raw, dim=1), self.nuisance(h), self.q(h)


def _focal_bce_with_logits(logits: torch.Tensor, targets: torch.Tensor, alpha: float = 0.70, gamma: float = 2.3) -> torch.Tensor:
    bce = nn.functional.binary_cross_entropy_with_logits(logits, targets, reduction="none")
    prob = torch.sigmoid(logits)
    p_t = prob * targets + (1.0 - prob) * (1.0 - targets)
    alpha_t = alpha * targets + (1.0 - alpha) * (1.0 - targets)
    return alpha_t * (1.0 - p_t).pow(gamma) * bce


def _same_cable_exclusion_loss(prob: torch.Tensor, presence: torch.Tensor) -> torch.Tensor:
    n_c = len(DAMAGE_CABLES)
    area_p = prob[:, :n_c]
    prestress_p = prob[:, n_c : 2 * n_c]
    area_t = presence[:, :n_c]
    prestress_t = presence[:, n_c : 2 * n_c]
    both_true = area_t * prestress_t
    return torch.mean(area_p * prestress_p * (1.0 - both_true))


def _train_pairwise_specialist(
    arrays: Dict[str, object],
    prepared: Dict[str, object],
    output_dir: Path,
    rank: int,
    epochs: int,
    batch_size: int,
    lr: float,
    seed: int,
    group_positive_multipliers: Dict[str, float] | None = None,
    bearing_positive_sample_weight: float = 1.0,
) -> Dict[str, object]:
    torch.manual_seed(seed)
    np.random.seed(seed)
    device = _torch_device()
    output_dir.mkdir(parents=True, exist_ok=True)
    splits = arrays["splits"]  # type: ignore[assignment]
    fidelities = arrays["fidelities"]  # type: ignore[assignment]
    sources = arrays["sources"]  # type: ignore[assignment]
    train_idx = np.where(splits == "train")[0]
    sample_weights = np.ones(len(train_idx), dtype=float)
    sample_weights[fidelities[train_idx] == "HF"] = 2.2
    sample_weights[sources[train_idx] == "intact_nuisance"] = 1.45
    if bearing_positive_sample_weight != 1.0:
        bearing_presence = prepared["presence"][train_idx, MECHANISM_SLICES["bearing"]]  # type: ignore[index]
        sample_weights[np.max(bearing_presence, axis=1) > 0.5] *= bearing_positive_sample_weight
    upper = _damage_upper_bounds()
    positive_multipliers = np.ones(len(DAMAGE_TARGET_NAMES), dtype=float) * 11.0
    if group_positive_multipliers:
        for group, multiplier in group_positive_multipliers.items():
            if group not in MECHANISM_SLICES:
                raise ValueError(f"Unknown mechanism group: {group}")
            positive_multipliers[MECHANISM_SLICES[group]] = float(multiplier)

    dataset = TensorDataset(
        torch.tensor(prepared["x_scaled"][train_idx], dtype=torch.float32),
        torch.tensor(prepared["presence"][train_idx], dtype=torch.float32),
        torch.tensor(prepared["damage"][train_idx], dtype=torch.float32),
        torch.tensor(prepared["nuisance_scaled"][train_idx], dtype=torch.float32),
        torch.tensor(prepared["q_scaled"][train_idx], dtype=torch.float32),
        torch.tensor(sample_weights, dtype=torch.float32),
    )
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=True)
    model = PairwiseSpecialistPINN(
        prepared["x_scaled"].shape[1],
        len(NUISANCE_TARGET_NAMES),
        rank,
    ).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1.5e-5)
    upper_t = torch.tensor(upper, dtype=torch.float32, device=device)
    positive_multipliers_t = torch.tensor(positive_multipliers, dtype=torch.float32, device=device)

    for _ in range(epochs):
        model.train()
        for xb, pb, db, nb, qb, wb in loader:
            xb = xb.to(device)
            pb = pb.to(device)
            db = db.to(device)
            nb = nb.to(device)
            qb = qb.to(device)
            wb = wb.to(device)
            logits, damage_raw, nuisance_pred, q_pred = model(xb)
            prob = torch.sigmoid(logits)
            damage_pred = torch.sigmoid(damage_raw) * upper_t
            cls_each = _focal_bce_with_logits(logits, pb)
            loss_cls = torch.mean(wb * cls_each.mean(dim=1))
            positive_weight = 1.0 + positive_multipliers_t.reshape(1, -1) * pb
            loss_damage = torch.mean(wb * (positive_weight * torch.abs(damage_pred - db)).mean(dim=1))
            loss_nuisance = torch.mean(wb * torch.mean((nuisance_pred - nb) ** 2, dim=1))
            loss_q = torch.mean(wb * torch.mean((q_pred - qb) ** 2, dim=1))
            negative_sparsity = torch.mean(wb * torch.mean((1.0 - pb) * damage_pred, dim=1))
            intact = torch.max(pb, dim=1).values < 0.5
            if torch.any(intact):
                null_prob = torch.mean(torch.max(prob[intact], dim=1).values**2)
                null_damage = torch.mean(torch.max(damage_pred[intact], dim=1).values**2)
            else:
                null_prob = torch.zeros((), dtype=torch.float32, device=device)
                null_damage = torch.zeros((), dtype=torch.float32, device=device)
            same_cable_exclusion = _same_cable_exclusion_loss(prob, pb)
            loss = (
                1.55 * loss_cls
                + 4.00 * loss_damage
                + 0.18 * loss_nuisance
                + 0.85 * loss_q
                + 0.12 * negative_sparsity
                + 0.40 * null_prob
                + 0.12 * null_damage
                + 0.25 * same_cable_exclusion
            )
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()

    checkpoint = {
        "state_dict": model.state_dict(),
        "rank": rank,
        "x_mean": prepared["x_mean"],
        "x_std": prepared["x_std"],
        "nuisance_mean": prepared["nuisance_mean"],
        "nuisance_std": prepared["nuisance_std"],
        "q_mean": prepared["q_mean"],
        "q_std": prepared["q_std"],
        "field_delta_mean": prepared["field_delta_mean"],
        "basis": prepared["basis"],
        "singular_values": prepared["singular_values"],
        "target_names": list(TARGET_NAMES),
        "damage_target_names": list(DAMAGE_TARGET_NAMES),
        "nuisance_target_names": list(NUISANCE_TARGET_NAMES),
        "damage_upper_bounds": upper,
        "positive_multipliers": positive_multipliers,
        "bearing_positive_sample_weight": bearing_positive_sample_weight,
        "mechanism_order": list(MECHANISM_ORDER),
        "device": str(device),
    }
    torch.save(checkpoint, output_dir / "pairwise_specialist_pinn.pt")
    return {"model": model, "checkpoint": checkpoint}


def _predict_pairwise(
    model: PairwiseSpecialistPINN,
    x_scaled: np.ndarray,
    baseline_field: np.ndarray,
    checkpoint: Dict[str, object],
    mc_samples: int = 20,
) -> Dict[str, np.ndarray]:
    device = _torch_device()
    x_t = torch.tensor(x_scaled, dtype=torch.float32, device=device)
    upper = np.asarray(checkpoint["damage_upper_bounds"], dtype=float)
    model.eval()
    with torch.no_grad():
        logits, damage_raw, nuisance_s, q_s = model(x_t)
    prob = torch.sigmoid(logits).cpu().numpy()
    damage = torch.sigmoid(damage_raw).cpu().numpy() * upper
    nuisance = nuisance_s.cpu().numpy() * checkpoint["nuisance_std"] + checkpoint["nuisance_mean"]
    q = q_s.cpu().numpy() * checkpoint["q_std"] + checkpoint["q_mean"]
    field_delta = q @ checkpoint["basis"].T + checkpoint["field_delta_mean"]
    field = baseline_field + field_delta

    model.train()
    probs_mc = []
    damage_mc = []
    field_mc = []
    with torch.no_grad():
        for _ in range(mc_samples):
            logits_i, damage_raw_i, _, q_i = model(x_t)
            probs_mc.append(torch.sigmoid(logits_i).cpu().numpy())
            damage_mc.append(torch.sigmoid(damage_raw_i).cpu().numpy() * upper)
            q_np = q_i.cpu().numpy() * checkpoint["q_std"] + checkpoint["q_mean"]
            field_mc.append(baseline_field + q_np @ checkpoint["basis"].T + checkpoint["field_delta_mean"])
    return {
        "prob": prob,
        "damage": damage,
        "score": prob * (damage / np.maximum(upper.reshape(1, -1), 1.0e-9)),
        "nuisance": nuisance,
        "field": field,
        "field_delta": field_delta,
        "prob_std": np.std(np.stack(probs_mc, axis=0), axis=0),
        "damage_std": np.std(np.stack(damage_mc, axis=0), axis=0),
        "field_std": np.std(np.stack(field_mc, axis=0), axis=0),
    }


def _calibrate_score_thresholds(
    score: np.ndarray,
    truth_presence: np.ndarray,
    splits: np.ndarray,
    output_dir: Path,
    target_param_fpr: float,
) -> np.ndarray:
    val_idx = np.where(splits == "validation")[0]
    if len(val_idx) == 0:
        val_idx = np.where(splits == "train")[0]
    thresholds = np.full(score.shape[1], 0.50, dtype=float)
    rows = []
    grid = np.linspace(0.02, 0.92, 60)
    for j, name in enumerate(DAMAGE_TARGET_NAMES):
        y = truth_presence[val_idx, j].astype(bool)
        best_feasible = (-1.0, 0.50, 1.0)
        best_penalized = (-1.0, 0.50, 1.0)
        for thr in grid:
            scores = _binary_scores(y, score[val_idx, j] >= thr)
            penalized = scores["f1"] - 0.25 * max(scores["false_positive_rate"] - target_param_fpr, 0.0)
            if scores["false_positive_rate"] <= target_param_fpr and scores["f1"] > best_feasible[0]:
                best_feasible = (scores["f1"], float(thr), scores["false_positive_rate"])
            if penalized > best_penalized[0]:
                best_penalized = (penalized, float(thr), scores["false_positive_rate"])
        if np.any(y):
            chosen = best_feasible if best_feasible[0] >= 0.0 else best_penalized
            thresholds[j] = chosen[1]
            validation_f1 = chosen[0]
            validation_fpr = chosen[2]
        else:
            negatives = score[val_idx, j]
            thresholds[j] = float(np.quantile(negatives, 0.97)) if len(negatives) else 0.70
            validation_f1 = 0.0
            validation_fpr = 0.0
        rows.append(
            {
                "parameter": name,
                "score_threshold": thresholds[j],
                "validation_f1": validation_f1,
                "validation_fpr": validation_fpr,
                "validation_positives": int(np.sum(y)),
            }
        )
    _write_rows(output_dir / "calibrated_score_thresholds.csv", rows)
    return thresholds


def _calibrate_global_gate(
    score: np.ndarray,
    truth_presence: np.ndarray,
    splits: np.ndarray,
    output_dir: Path,
    target_scenario_fpr: float,
) -> float:
    val_idx = np.where(splits == "validation")[0]
    if len(val_idx) == 0:
        val_idx = np.where(splits == "train")[0]
    y = np.max(truth_presence[val_idx], axis=1).astype(bool)
    max_score = np.max(score[val_idx], axis=1)
    grid = np.linspace(0.02, 0.92, 80)
    best_feasible = (-1.0, 0.20, 1.0)
    best_penalized = (-1.0, 0.20, 1.0)
    rows = []
    for gate in grid:
        scores = _binary_scores(y, max_score >= gate)
        penalized = scores["f1"] - 0.35 * max(scores["false_positive_rate"] - target_scenario_fpr, 0.0)
        rows.append({"gate": float(gate), "scenario_f1": scores["f1"], "scenario_fpr": scores["false_positive_rate"]})
        if scores["false_positive_rate"] <= target_scenario_fpr and scores["f1"] > best_feasible[0]:
            best_feasible = (scores["f1"], float(gate), scores["false_positive_rate"])
        if penalized > best_penalized[0]:
            best_penalized = (penalized, float(gate), scores["false_positive_rate"])
    chosen = best_feasible if best_feasible[0] >= 0.0 else best_penalized
    _write_rows(output_dir / "global_gate_scan.csv", rows)
    (output_dir / "global_gate.json").write_text(
        json.dumps(
            {
                "score_gate": chosen[1],
                "validation_scenario_f1": chosen[0],
                "validation_scenario_fpr": chosen[2],
                "target_scenario_fpr": target_scenario_fpr,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    return float(chosen[1])


def _area_prestress_swap_rate(truth_presence: np.ndarray, pred_presence: np.ndarray, idx: np.ndarray) -> float:
    n_c = len(DAMAGE_CABLES)
    swaps: List[int] = []
    for i in idx:
        area_true = truth_presence[i, :n_c]
        prestress_true = truth_presence[i, n_c : 2 * n_c]
        area_pred = pred_presence[i, :n_c]
        prestress_pred = pred_presence[i, n_c : 2 * n_c]
        for j in range(n_c):
            if area_true[j] and not prestress_true[j]:
                swaps.append(int(prestress_pred[j] and not area_pred[j]))
            if prestress_true[j] and not area_true[j]:
                swaps.append(int(area_pred[j] and not prestress_pred[j]))
    return float(np.mean(swaps)) if swaps else float("nan")


def _evaluate_pairwise(
    arrays: Dict[str, object],
    prepared: Dict[str, object],
    model_info: Dict[str, object],
    output_dir: Path,
    target_param_fpr: float,
    target_scenario_fpr: float,
) -> Tuple[List[Dict[str, object]], List[Dict[str, object]], np.ndarray, float]:
    output_dir.mkdir(parents=True, exist_ok=True)
    model: PairwiseSpecialistPINN = model_info["model"]
    checkpoint: Dict[str, object] = model_info["checkpoint"]
    pred = _predict_pairwise(model, prepared["x_scaled"], arrays["baseline_field"], checkpoint)  # type: ignore[arg-type]
    truth_damage = prepared["damage"]
    truth_presence = prepared["presence"].astype(bool)
    splits = arrays["splits"]  # type: ignore[assignment]
    fidelities = arrays["fidelities"]  # type: ignore[assignment]
    record_ids = arrays["record_ids"]  # type: ignore[assignment]
    field_true = arrays["field"]  # type: ignore[assignment]
    field_delta_true = arrays["field_delta"]  # type: ignore[assignment]
    theta_true = arrays["theta"]  # type: ignore[assignment]
    thresholds = _calibrate_score_thresholds(pred["score"], truth_presence, splits, output_dir, target_param_fpr)
    global_gate = _calibrate_global_gate(pred["score"], truth_presence, splits, output_dir, target_scenario_fpr)
    max_score = np.max(pred["score"], axis=1)
    pred_presence = (pred["score"] >= thresholds.reshape(1, -1)) & (max_score.reshape(-1, 1) >= global_gate) & (pred["damage"] >= 0.035)
    pred_damage = np.where(pred_presence, pred["damage"], 0.0)

    metric_rows: List[Dict[str, object]] = []
    for split in SPLIT_ORDER:
        for fidelity in ("MF", "HF", "ALL"):
            mask = splits == split
            if fidelity != "ALL":
                mask = mask & (fidelities == fidelity)
            idx = np.where(mask)[0]
            if len(idx) == 0:
                continue
            param_scores = _binary_scores(truth_presence[idx].ravel(), pred_presence[idx].ravel())
            scenario_scores = _binary_scores(np.max(truth_presence[idx], axis=1), np.max(pred_presence[idx], axis=1))
            damaged_idx = idx[np.max(truth_presence[idx], axis=1)]
            top1_hits = []
            top3_hits = []
            for i in damaged_idx:
                true_set = set(np.where(truth_presence[i])[0].tolist())
                order = np.argsort(pred["score"][i])[::-1]
                top1_hits.append(int(order[0] in true_set))
                top3_hits.append(int(any(j in true_set for j in order[:3])))
            field_err = pred["field"][idx] - field_true[idx]
            delta_err = pred["field_delta"][idx] - field_delta_true[idx]
            row = {
                "split": split,
                "fidelity": fidelity,
                "n_records": int(len(idx)),
                "field_mae_mm": float(1000.0 * np.mean(np.abs(field_err))),
                "field_rmse_mm": float(1000.0 * np.sqrt(np.mean(field_err**2))),
                "field_delta_mae_mm": float(1000.0 * np.mean(np.abs(delta_err))),
                "param_precision": param_scores["precision"],
                "param_recall": param_scores["recall"],
                "param_f1": param_scores["f1"],
                "param_false_positive_rate": param_scores["false_positive_rate"],
                "scenario_precision": scenario_scores["precision"],
                "scenario_recall": scenario_scores["recall"],
                "scenario_f1": scenario_scores["f1"],
                "scenario_false_positive_rate": scenario_scores["false_positive_rate"],
                "top1_localization_hit": float(np.mean(top1_hits)) if top1_hits else float("nan"),
                "top3_localization_hit": float(np.mean(top3_hits)) if top3_hits else float("nan"),
                "area_f1": _binary_scores(
                    truth_presence[idx, MECHANISM_SLICES["area"]].ravel(),
                    pred_presence[idx, MECHANISM_SLICES["area"]].ravel(),
                )["f1"],
                "prestress_f1": _binary_scores(
                    truth_presence[idx, MECHANISM_SLICES["prestress"]].ravel(),
                    pred_presence[idx, MECHANISM_SLICES["prestress"]].ravel(),
                )["f1"],
                "deck_f1": _binary_scores(
                    truth_presence[idx, MECHANISM_SLICES["deck"]].ravel(),
                    pred_presence[idx, MECHANISM_SLICES["deck"]].ravel(),
                )["f1"],
                "pylon_f1": _binary_scores(
                    truth_presence[idx, MECHANISM_SLICES["pylon"]].ravel(),
                    pred_presence[idx, MECHANISM_SLICES["pylon"]].ravel(),
                )["f1"],
                "bearing_f1": _binary_scores(
                    truth_presence[idx, MECHANISM_SLICES["bearing"]].ravel(),
                    pred_presence[idx, MECHANISM_SLICES["bearing"]].ravel(),
                )["f1"],
                "area_prestress_swap_rate": _area_prestress_swap_rate(truth_presence, pred_presence, idx),
                "area_mae_positive_pct": _positive_mae_pct(
                    truth_damage[idx, MECHANISM_SLICES["area"]],
                    pred_damage[idx, MECHANISM_SLICES["area"]],
                ),
                "prestress_mae_positive_pct": _positive_mae_pct(
                    truth_damage[idx, MECHANISM_SLICES["prestress"]],
                    pred_damage[idx, MECHANISM_SLICES["prestress"]],
                ),
                "deck_mae_positive_pct": _positive_mae_pct(
                    truth_damage[idx, MECHANISM_SLICES["deck"]],
                    pred_damage[idx, MECHANISM_SLICES["deck"]],
                ),
                "pylon_mae_positive_pct": _positive_mae_pct(
                    truth_damage[idx, MECHANISM_SLICES["pylon"]],
                    pred_damage[idx, MECHANISM_SLICES["pylon"]],
                ),
                "bearing_mae_positive_pct": _positive_mae_pct(
                    truth_damage[idx, MECHANISM_SLICES["bearing"]],
                    pred_damage[idx, MECHANISM_SLICES["bearing"]],
                ),
                "load_scale_mae": float(np.mean(np.abs(pred["nuisance"][idx, 0] - theta_true[idx, -3]))),
                "temperature_mae_C": float(np.mean(np.abs(pred["nuisance"][idx, 1] - theta_true[idx, -2]))),
                "deck_gradient_mae_C": float(np.mean(np.abs(pred["nuisance"][idx, 2] - theta_true[idx, -1]))),
                "mean_prob_uncertainty": float(np.mean(pred["prob_std"][idx])),
                "mean_field_sigma_mm": float(1000.0 * np.mean(pred["field_std"][idx])),
                "global_score_gate": float(global_gate),
            }
            metric_rows.append(row)

    prediction_rows: List[Dict[str, object]] = []
    for i, rid in enumerate(record_ids):
        true_set = np.where(truth_presence[i])[0]
        pred_set = np.where(pred_presence[i])[0]
        order = np.argsort(pred["score"][i])[::-1]
        row = {
            "record_id": str(rid),
            "split": str(splits[i]),
            "fidelity": str(fidelities[i]),
            "true_parameters": ";".join(DAMAGE_TARGET_NAMES[j] for j in true_set),
            "pred_parameters": ";".join(DAMAGE_TARGET_NAMES[j] for j in pred_set),
            "top1_parameter": DAMAGE_TARGET_NAMES[int(order[0])],
            "top1_score": float(pred["score"][i, order[0]]),
            "top3_parameters": ";".join(DAMAGE_TARGET_NAMES[int(j)] for j in order[:3]),
            "max_true_damage": float(np.max(truth_damage[i])),
            "max_pred_damage": float(np.max(pred_damage[i])),
            "field_mae_mm": float(1000.0 * np.mean(np.abs(pred["field"][i] - field_true[i]))),
            "field_delta_mae_mm": float(1000.0 * np.mean(np.abs(pred["field_delta"][i] - field_delta_true[i]))),
        }
        for j, name in enumerate(DAMAGE_TARGET_NAMES):
            row[f"true_{name}"] = float(truth_damage[i, j])
            row[f"prob_{name}"] = float(pred["prob"][i, j])
            row[f"score_{name}"] = float(pred["score"][i, j])
            row[f"pred_{name}"] = float(pred_damage[i, j])
            row[f"std_{name}"] = float(pred["damage_std"][i, j])
        prediction_rows.append(row)

    _write_rows(output_dir / "stage6c_metrics.csv", metric_rows)
    _write_rows(output_dir / "stage6c_predictions.csv", prediction_rows)
    return metric_rows, prediction_rows, thresholds, global_gate


def _write_report(output_dir: Path, summary: Dict[str, object], metrics: Sequence[Dict[str, object]]) -> Path:
    report = output_dir / "reporte_etapa_6c_pairwise_especialistas.md"
    rows = [row for row in metrics if row["fidelity"] == "ALL"]
    lines = [
        "# Etapa 6C - PINN inversa pareada con especialistas por mecanismo",
        "",
        "## Objetivo",
        "",
        "Reducir la confusion fina por parametro usando pares baseline-dano, normalizacion contra D0 y cabezas especialistas para area de cable, pretensado, tablero, pilono y apoyos.",
        "",
        "## Cambios frente a 6B",
        "",
        "- Cada registro contiene respuesta danada y respuesta D0 comparable bajo el mismo trafico, temperatura, carril y fidelidad.",
        "- La entrada principal es el delta de sensores normalizado por la escala del baseline D0.",
        "- La red tiene especialistas por mecanismo, no una sola cabeza plana para todos los parametros.",
        "- Se usa una penalizacion explicita de confusion area/pretensado en el mismo cable.",
        "- La calibracion usa score `probabilidad x severidad normalizada`, no solo probabilidad.",
        "- Los umbrales se calibran con restriccion de falso positivo parametrico y compuerta global de escenario.",
        "",
        "## Configuracion",
        "",
        f"- Layout sensores: `{summary['layout_name']}`",
        f"- Positivos por parametro: `{summary['positives_per_param']}`",
        f"- Parametros de dano: `{summary['n_damage_parameters']}`",
        f"- D0: `{summary['n_d0']}`",
        f"- Combinaciones: `{summary['n_combo']}`",
        f"- Anclas HF: `{summary['n_hf']}`",
        f"- Registros pareados: `{summary['n_records']}`",
        f"- Posiciones por escenario: `{summary['n_steps']}`",
        f"- Epocas: `{summary['epochs']}`",
        f"- GPU: `{summary['gpu_name']}`",
        f"- Compuerta global score: `{summary['global_score_gate']:.3f}`",
        "",
        "## Metricas principales",
        "",
        "| Split | Fid | N | F1 param | Recall param | FPR param | F1 esc | FPR esc | Top1 | Top3 | Area F1 | Pret F1 | Swap A/P | Campo MAE mm |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in rows:
        lines.append(
            "| {split} | {fidelity} | {n_records} | {param_f1:.3f} | {param_recall:.3f} | {param_false_positive_rate:.3f} | {scenario_f1:.3f} | {scenario_false_positive_rate:.3f} | {top1_localization_hit:.3f} | {top3_localization_hit:.3f} | {area_f1:.3f} | {prestress_f1:.3f} | {area_prestress_swap_rate:.3f} | {field_mae_mm:.3f} |".format(
                **row
            )
        )
    lines.extend(
        [
            "",
            "## Lectura tecnica",
            "",
            "`F1 param` sigue siendo la metrica dura: exige detectar el parametro exacto. `Top3` mide si el parametro correcto aparece entre las tres sospechas principales.",
            "`Swap A/P` mide la confusion directa entre perdida de area y perdida de pretensado en el mismo cable; debe bajar si el pareo D0 esta ayudando.",
            "La etapa queda preparada para comparar `stay_dense` contra `hybrid` sin cambiar codigo, usando `--layout-name hybrid`.",
            "",
            "## Archivos",
            "",
            "- `dataset/manifest.csv`",
            "- `model/pairwise_specialist_pinn.pt`",
            "- `metrics/stage6c_metrics.csv`",
            "- `metrics/stage6c_predictions.csv`",
            "- `metrics/calibrated_score_thresholds.csv`",
            "- `metrics/global_gate.json`",
            "- `stage6c_summary.json`",
            "",
        ]
    )
    report.write_text("\n".join(lines), encoding="utf-8")
    return report


def run_stage6c_pairwise_specialists(
    output_dir: str | Path,
    positives_per_param: int = 8,
    n_d0: int = 72,
    n_combo: int = 56,
    n_hf: int = 24,
    n_steps: int = 9,
    rank: int = 10,
    epochs: int = 260,
    batch_size: int = 48,
    lr: float = 6.0e-4,
    seed: int = 20260624,
    layout_name: str = "stay_dense",
    target_param_fpr: float = 0.04,
    target_scenario_fpr: float = 0.35,
    reuse_dataset: bool = False,
    include_baseline_noise: bool = False,
) -> Dict[str, object]:
    started = time.perf_counter()
    output = Path(output_dir)
    dataset_dir = output / "dataset"
    model_dir = output / "model"
    metrics_dir = output / "metrics"
    for path in (dataset_dir, model_dir, metrics_dir):
        path.mkdir(parents=True, exist_ok=True)

    manifest = build_stage6c_dataset(
        dataset_dir,
        positives_per_param=positives_per_param,
        n_d0=n_d0,
        n_combo=n_combo,
        n_hf=n_hf,
        n_steps=n_steps,
        seed=seed,
        layout_name=layout_name,
        reuse_dataset=reuse_dataset,
        include_baseline_noise=include_baseline_noise,
    )
    arrays = _load_stage6c_arrays(dataset_dir)
    prepared = _prepare_pairwise_arrays(arrays, rank=rank)
    model_info = _train_pairwise_specialist(arrays, prepared, model_dir, rank=rank, epochs=epochs, batch_size=batch_size, lr=lr, seed=seed)
    metrics, _, thresholds, global_gate = _evaluate_pairwise(
        arrays,
        prepared,
        model_info,
        metrics_dir,
        target_param_fpr=target_param_fpr,
        target_scenario_fpr=target_scenario_fpr,
    )
    device = _torch_device()
    summary = {
        "stage": "stage_6c_pairwise_specialist_inverse_localization",
        "output_dir": str(output),
        "dataset_manifest": str(manifest),
        "layout_name": layout_name,
        "positives_per_param": positives_per_param,
        "n_damage_parameters": len(DAMAGE_TARGET_NAMES),
        "n_d0": n_d0,
        "n_combo": n_combo,
        "n_hf": n_hf,
        "n_records": int(len(arrays["record_ids"])),
        "n_steps": n_steps,
        "rank": rank,
        "epochs": epochs,
        "batch_size": batch_size,
        "lr": lr,
        "seed": seed,
        "target_param_fpr": target_param_fpr,
        "target_scenario_fpr": target_scenario_fpr,
        "device": str(device),
        "cuda_available": bool(torch.cuda.is_available()),
        "gpu_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "",
        "runtime_s": float(time.perf_counter() - started),
        "mean_calibrated_score_threshold": float(np.mean(thresholds)),
        "global_score_gate": float(global_gate),
        "metrics": metrics,
    }
    report = _write_report(output, summary, metrics)
    summary["report"] = str(report)
    (output / "stage6c_summary.json").write_text(json.dumps(_json_ready(summary), indent=2), encoding="utf-8")
    return summary


def package_stage6c(output_dir: str | Path, package_dir: str | Path) -> Dict[str, str]:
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
        root / "bridge_pinns" / "scenarios.py",
    ]:
        target = code_dir / source.relative_to(root)
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, target)

    for source in [
        output / "reporte_etapa_6c_pairwise_especialistas.md",
        output / "comparacion_6b_6c.md",
        output / "stage6c_summary.json",
        output / "dataset" / "manifest.csv",
        output / "dataset" / "metadata.json",
        output / "metrics" / "stage6c_metrics.csv",
        output / "metrics" / "stage6c_predictions.csv",
        output / "metrics" / "calibrated_score_thresholds.csv",
        output / "metrics" / "global_gate.json",
        output / "metrics" / "global_gate_scan.csv",
        output / "model" / "pairwise_specialist_pinn.pt",
    ]:
        if source.exists():
            target = report_dir / source.relative_to(output)
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(source, target)

    manifest = package / "manifest_codigo_etapa_6c.md"
    manifest.write_text(
        "\n".join(
            [
                "# Manifest codigo Etapa 6C",
                "",
                "Incluye codigo, reporte, metricas y checkpoint de la PINN inversa pareada con especialistas por mecanismo.",
                "",
                "- `codigo/bridge_pinns/stage6c.py`",
                "- `codigo/bridge_pinns/stage6b.py`",
                "- `codigo/bridge_pinns/stage6.py`",
                "- `reportes/reporte_etapa_6c_pairwise_especialistas.md`",
            ]
        ),
        encoding="utf-8",
    )

    code_zip = package / "codigo_etapa_6c_pairwise_especialistas.zip"
    with zipfile.ZipFile(code_zip, "w", zipfile.ZIP_DEFLATED) as zf:
        for path in code_dir.rglob("*"):
            if path.is_file():
                zf.write(path, Path("codigo") / path.relative_to(code_dir))

    package_zip = package / "paquete_etapa_6c_pairwise_especialistas.zip"
    with zipfile.ZipFile(package_zip, "w", zipfile.ZIP_DEFLATED) as zf:
        zf.write(manifest, manifest.name)
        for base in (code_dir, report_dir):
            for path in base.rglob("*"):
                if path.is_file():
                    zf.write(path, base.name / path.relative_to(base))
    return {"code_zip": str(code_zip), "package_zip": str(package_zip), "manifest": str(manifest)}
