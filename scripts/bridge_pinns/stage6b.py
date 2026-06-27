"""Stage-6B robust inverse localization.

This stage focuses on fine parameter localization. It builds a parameter-
balanced multi-fidelity dataset and trains a model with an explicit damage
classification head, severity head, nuisance head and full-field POD head.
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

from .config import Damage, Scenario, config_for_fidelity, stay_force_dense_sensor_layout
from .scenarios import DAMAGE_CABLES, DECK_ZONES, PYLON_ZONES
from .stage5 import _layout_for_config, run_form_finding
from .stage6 import TARGET_NAMES, _load_stage6_arrays, _target_vector, _torch_device, _write_inverse_record


DAMAGE_TARGET_NAMES = TARGET_NAMES[: 2 * len(DAMAGE_CABLES) + len(DECK_ZONES) + len(PYLON_ZONES) + 1]
NUISANCE_TARGET_NAMES = TARGET_NAMES[-3:]
SPLIT_ORDER = ("train", "validation", "test", "blind")
LANES = ("left", "center", "right")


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


def _damage_from_param(param_name: str, severity: float) -> Damage:
    mechanism, target = param_name.split(":", 1) if ":" in param_name else (param_name, "")
    if mechanism == "area_loss":
        return Damage(cable_area_loss={target: severity})
    if mechanism == "prestress_loss":
        return Damage(cable_prestress_loss={target: severity})
    if mechanism == "deck_loss":
        return Damage(deck_stiffness_loss={target: severity})
    if mechanism == "pylon_loss":
        return Damage(pylon_stiffness_loss={target: severity})
    if mechanism == "bearing_stiffness_loss":
        return Damage(bearing_stiffness_scale=max(0.05, 1.0 - severity))
    raise ValueError(f"Unsupported damage parameter: {param_name}")


def _combine_damages(items: Sequence[Tuple[str, float]]) -> Damage:
    area: Dict[str, float] = {}
    prestress: Dict[str, float] = {}
    deck: Dict[str, float] = {}
    pylon: Dict[str, float] = {}
    bearing_scale = 1.0
    for param_name, severity in items:
        mechanism, target = param_name.split(":", 1) if ":" in param_name else (param_name, "")
        if mechanism == "area_loss":
            area[target] = max(area.get(target, 0.0), severity)
        elif mechanism == "prestress_loss":
            prestress[target] = max(prestress.get(target, 0.0), severity)
        elif mechanism == "deck_loss":
            deck[target] = max(deck.get(target, 0.0), severity)
        elif mechanism == "pylon_loss":
            pylon[target] = max(pylon.get(target, 0.0), severity)
        elif mechanism == "bearing_stiffness_loss":
            bearing_scale = min(bearing_scale, max(0.05, 1.0 - severity))
    return Damage(
        cable_area_loss=area,
        cable_prestress_loss=prestress,
        deck_stiffness_loss=deck,
        pylon_stiffness_loss=pylon,
        bearing_stiffness_scale=bearing_scale,
    )


def _split_label(index: int, total: int) -> str:
    frac = (index + 0.5) / max(total, 1)
    if frac < 0.62:
        return "train"
    if frac < 0.78:
        return "validation"
    if frac < 0.92:
        return "test"
    return "blind"


def _scenario_base(
    scenario_id: str,
    rng: np.random.Generator,
    split: str,
    damage: Damage,
    nuisance_shift: float = 0.0,
) -> Scenario:
    del split
    lane = LANES[int(rng.integers(0, len(LANES)))]
    load_scale = float(np.clip(rng.normal(1.0 + nuisance_shift, 0.12), 0.70, 1.30))
    temp = float(np.clip(rng.normal(8.0 - 5.0 * nuisance_shift, 16.0), -20.0, 42.0))
    gradient = float(np.clip(rng.normal(0.0, 6.5), -14.0, 14.0))
    return Scenario(
        scenario_id=scenario_id,
        speed_mps=float(rng.uniform(8.0, 30.0)),
        load_scale=load_scale,
        lane=lane,
        temperature_uniform_c=temp,
        deck_gradient_c=gradient,
        cable_temperature_c=float(temp + 0.4 * gradient),
        damping_ratio=float(rng.uniform(0.006, 0.018)),
        noise_snr_db=float(rng.uniform(30.0, 48.0)),
        dropout_rate=float(rng.uniform(0.0, 0.10)),
        damage=damage,
        seed=int(rng.integers(1, 2_000_000_000)),
    )


def _balanced_localization_scenarios(
    positives_per_param: int,
    n_d0: int,
    n_combo: int,
    seed: int,
) -> List[Tuple[Scenario, str, str]]:
    rng = np.random.default_rng(seed)
    rows: List[Tuple[Scenario, str, str]] = []
    for param in DAMAGE_TARGET_NAMES:
        for j in range(positives_per_param):
            split = _split_label(j, positives_per_param)
            max_sev = 0.70 if param == "bearing_stiffness_loss" else 0.28
            severity = float(rng.uniform(0.06, max_sev))
            sid = f"P_{param.replace(':', '_').replace('-', '_')}_{j:03d}"
            scenario = _scenario_base(sid, rng, split, _damage_from_param(param, severity))
            rows.append((scenario, split, "single_parameter"))

    for j in range(n_d0):
        split = _split_label(j, n_d0)
        scenario = _scenario_base(f"D0_ROBUST_{j:03d}", rng, split, Damage(), nuisance_shift=float(rng.normal(0.0, 0.4)))
        rows.append((scenario, split, "intact_nuisance"))

    for j in range(n_combo):
        split = _split_label(j, n_combo)
        count = int(rng.choice([2, 2, 3]))
        params = rng.choice(DAMAGE_TARGET_NAMES, size=count, replace=False)
        items = []
        for param in params:
            max_sev = 0.65 if param == "bearing_stiffness_loss" else 0.22
            items.append((str(param), float(rng.uniform(0.05, max_sev))))
        scenario = _scenario_base(f"CMB_ROBUST_{j:03d}", rng, split, _combine_damages(items))
        rows.append((scenario, split, "multi_parameter"))
    return rows


def _select_hf_records(rows: Sequence[Tuple[Scenario, str, str]], n_hf: int) -> set[str]:
    selected: set[str] = set()
    if n_hf <= 0:
        return selected
    by_split = {split: [scenario.scenario_id for scenario, s, _ in rows if s == split] for split in SPLIT_ORDER}
    quotas = {
        "train": max(1, round(0.55 * n_hf)),
        "validation": max(1, round(0.15 * n_hf)),
        "test": max(1, round(0.15 * n_hf)),
        "blind": max(1, n_hf),
    }
    used = quotas["train"] + quotas["validation"] + quotas["test"]
    quotas["blind"] = max(0, n_hf - used)
    for split in SPLIT_ORDER:
        selected.update(by_split[split][: quotas[split]])
    return selected


def build_stage6b_dataset(
    output_dir: str | Path,
    positives_per_param: int = 8,
    n_d0: int = 56,
    n_combo: int = 48,
    n_hf: int = 32,
    n_steps: int = 9,
    seed: int = 20260624,
    reuse_dataset: bool = False,
) -> Path:
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    manifest_path = output / "manifest.csv"
    if reuse_dataset and manifest_path.exists():
        return manifest_path

    rows = _balanced_localization_scenarios(positives_per_param, n_d0, n_combo, seed)
    hf_ids = _select_hf_records(rows, n_hf)
    layout = stay_force_dense_sensor_layout()
    mf_cfg = config_for_fidelity("MF")
    hf_seed_cfg = config_for_fidelity("HF")
    form_summary = run_form_finding(hf_seed_cfg, output / "hf_form_finding")
    hf_cfg = replace(hf_seed_cfg, cable_initial_strain_overrides=dict(form_summary["strains"]))

    manifest_rows: List[Dict[str, object]] = []
    for scenario, split, source in rows:
        mf_row = _write_inverse_record(output, scenario, mf_cfg, "MF", split, layout, n_steps, include_noise=True)
        mf_row["sample_source"] = source
        manifest_rows.append(mf_row)
        if scenario.scenario_id in hf_ids:
            hf_row = _write_inverse_record(output, scenario, hf_cfg, "HF", split, layout, n_steps, include_noise=True)
            hf_row["sample_source"] = source
            manifest_rows.append(hf_row)

    manifest = pd.DataFrame(manifest_rows)
    manifest.to_csv(manifest_path, index=False)
    metadata = {
        "stage": "stage_6b_robust_inverse_localization_dataset",
        "positives_per_param": positives_per_param,
        "n_damage_parameters": len(DAMAGE_TARGET_NAMES),
        "n_d0": n_d0,
        "n_combo": n_combo,
        "n_hf": n_hf,
        "n_records": int(len(manifest)),
        "n_steps": n_steps,
        "target_names": list(TARGET_NAMES),
        "damage_target_names": list(DAMAGE_TARGET_NAMES),
        "hf_form_finding": {k: v for k, v in form_summary.items() if k != "strains"},
    }
    (output / "metadata.json").write_text(json.dumps(_json_ready(metadata), indent=2), encoding="utf-8")
    return manifest_path


def _standardize_train(x: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    mean = x.mean(axis=0)
    std = x.std(axis=0)
    std[std < 1.0e-12] = 1.0
    return (x - mean) / std, mean, std


class RobustLocalizationPINN(nn.Module):
    def __init__(self, n_inputs: int, n_damage: int, n_nuisance: int, n_modes: int, hidden: int = 320, depth: int = 4, dropout: float = 0.10) -> None:
        super().__init__()
        layers: List[nn.Module] = []
        width = n_inputs
        for _ in range(depth):
            layers.extend([nn.Linear(width, hidden), nn.LayerNorm(hidden), nn.SiLU(), nn.Dropout(dropout)])
            width = hidden
        self.encoder = nn.Sequential(*layers)
        self.damage_logits = nn.Linear(hidden, n_damage)
        self.damage_raw = nn.Linear(hidden, n_damage)
        self.nuisance = nn.Linear(hidden, n_nuisance)
        self.q = nn.Linear(hidden, n_modes)

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        h = self.encoder(x)
        return self.damage_logits(h), self.damage_raw(h), self.nuisance(h), self.q(h)


def _focal_bce_with_logits(logits: torch.Tensor, targets: torch.Tensor, alpha: float = 0.72, gamma: float = 2.0) -> torch.Tensor:
    bce = nn.functional.binary_cross_entropy_with_logits(logits, targets, reduction="none")
    prob = torch.sigmoid(logits)
    p_t = prob * targets + (1.0 - prob) * (1.0 - targets)
    alpha_t = alpha * targets + (1.0 - alpha) * (1.0 - targets)
    return alpha_t * (1.0 - p_t).pow(gamma) * bce


def _damage_upper_bounds() -> np.ndarray:
    upper = np.ones(len(DAMAGE_TARGET_NAMES), dtype=float) * 0.35
    upper[-1] = 0.85
    return upper


def _prepare_training_arrays(arrays: Dict[str, object], rank: int) -> Dict[str, object]:
    x = arrays["x"]  # type: ignore[assignment]
    theta = arrays["theta"]  # type: ignore[assignment]
    field = arrays["field"]  # type: ignore[assignment]
    splits = arrays["splits"]  # type: ignore[assignment]
    train_idx = np.where(splits == "train")[0]
    x_train = x[train_idx]
    field_train = field[train_idx]
    x_train_scaled, x_mean, x_std = _standardize_train(x_train)
    field_mean = field_train.mean(axis=0)
    centered = field_train - field_mean
    _, singular_values, vt = np.linalg.svd(centered, full_matrices=False)
    basis = vt[:rank].T
    q = (field - field_mean) @ basis
    q_train_scaled, q_mean, q_std = _standardize_train(q[train_idx])
    nuisance = theta[:, -3:].astype(float)
    nuisance_train_scaled, nuisance_mean, nuisance_std = _standardize_train(nuisance[train_idx])
    del x_train_scaled, q_train_scaled, nuisance_train_scaled
    return {
        "x_scaled": (x - x_mean) / x_std,
        "damage": theta[:, : len(DAMAGE_TARGET_NAMES)].astype(float),
        "presence": (theta[:, : len(DAMAGE_TARGET_NAMES)] >= 0.05).astype(float),
        "nuisance_scaled": (nuisance - nuisance_mean) / nuisance_std,
        "q_scaled": (q - q_mean) / q_std,
        "x_mean": x_mean,
        "x_std": x_std,
        "nuisance_mean": nuisance_mean,
        "nuisance_std": nuisance_std,
        "q_mean": q_mean,
        "q_std": q_std,
        "field_mean": field_mean,
        "basis": basis,
        "singular_values": singular_values,
    }


def _train_model(
    arrays: Dict[str, object],
    prepared: Dict[str, object],
    output_dir: Path,
    rank: int,
    epochs: int,
    batch_size: int,
    lr: float,
    seed: int,
) -> Dict[str, object]:
    torch.manual_seed(seed)
    np.random.seed(seed)
    device = _torch_device()
    output_dir.mkdir(parents=True, exist_ok=True)
    splits = arrays["splits"]  # type: ignore[assignment]
    fidelities = arrays["fidelities"]  # type: ignore[assignment]
    train_idx = np.where(splits == "train")[0]
    sample_weights = np.ones(len(train_idx), dtype=float)
    sample_weights[fidelities[train_idx] == "HF"] = 2.2
    upper = _damage_upper_bounds()

    dataset = TensorDataset(
        torch.tensor(prepared["x_scaled"][train_idx], dtype=torch.float32),
        torch.tensor(prepared["presence"][train_idx], dtype=torch.float32),
        torch.tensor(prepared["damage"][train_idx], dtype=torch.float32),
        torch.tensor(prepared["nuisance_scaled"][train_idx], dtype=torch.float32),
        torch.tensor(prepared["q_scaled"][train_idx], dtype=torch.float32),
        torch.tensor(sample_weights, dtype=torch.float32),
    )
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=True)
    model = RobustLocalizationPINN(
        prepared["x_scaled"].shape[1],
        len(DAMAGE_TARGET_NAMES),
        len(NUISANCE_TARGET_NAMES),
        rank,
    ).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1.0e-5)
    upper_t = torch.tensor(upper, dtype=torch.float32, device=device)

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
            damage_pred = torch.sigmoid(damage_raw) * upper_t
            loss_cls = torch.mean(wb * _focal_bce_with_logits(logits, pb).mean(dim=1))
            positive_weight = 1.0 + 8.0 * pb
            loss_damage = torch.mean(wb * (positive_weight * torch.abs(damage_pred - db)).mean(dim=1))
            loss_nuisance = torch.mean(wb * torch.mean((nuisance_pred - nb) ** 2, dim=1))
            loss_q = torch.mean(wb * torch.mean((q_pred - qb) ** 2, dim=1))
            # Penalize confident damage on intact samples without suppressing real positives.
            negative_sparsity = torch.mean(wb * torch.mean((1.0 - pb) * damage_pred, dim=1))
            loss = 1.25 * loss_cls + 3.0 * loss_damage + 0.25 * loss_nuisance + 0.75 * loss_q + 0.08 * negative_sparsity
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
        "field_mean": prepared["field_mean"],
        "basis": prepared["basis"],
        "singular_values": prepared["singular_values"],
        "target_names": list(TARGET_NAMES),
        "damage_target_names": list(DAMAGE_TARGET_NAMES),
        "nuisance_target_names": list(NUISANCE_TARGET_NAMES),
        "damage_upper_bounds": upper,
        "device": str(device),
    }
    torch.save(checkpoint, output_dir / "robust_localization_pinn.pt")
    return {"model": model, "checkpoint": checkpoint}


def _predict(model: RobustLocalizationPINN, x_scaled: np.ndarray, checkpoint: Dict[str, object], mc_samples: int = 20) -> Dict[str, np.ndarray]:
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
    field = q @ checkpoint["basis"].T + checkpoint["field_mean"]

    model.train()
    probs_mc = []
    damage_mc = []
    with torch.no_grad():
        for _ in range(mc_samples):
            logits_i, damage_raw_i, _, _ = model(x_t)
            probs_mc.append(torch.sigmoid(logits_i).cpu().numpy())
            damage_mc.append(torch.sigmoid(damage_raw_i).cpu().numpy() * upper)
    probs_mc_np = np.stack(probs_mc, axis=0)
    damage_mc_np = np.stack(damage_mc, axis=0)
    return {
        "prob": prob,
        "damage": damage,
        "nuisance": nuisance,
        "field": field,
        "prob_std": np.std(probs_mc_np, axis=0),
        "damage_std": np.std(damage_mc_np, axis=0),
    }


def _binary_scores(truth: np.ndarray, pred: np.ndarray) -> Dict[str, float]:
    truth = truth.astype(bool)
    pred = pred.astype(bool)
    tp = float(np.sum(truth & pred))
    fp = float(np.sum(~truth & pred))
    fn = float(np.sum(truth & ~pred))
    tn = float(np.sum(~truth & ~pred))
    precision = tp / max(tp + fp, 1.0)
    recall = tp / max(tp + fn, 1.0)
    f1 = 2.0 * precision * recall / max(precision + recall, 1.0e-12)
    return {
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "false_positive_rate": fp / max(fp + tn, 1.0),
        "accuracy": (tp + tn) / max(tp + tn + fp + fn, 1.0),
    }


def _calibrate_thresholds(prob: np.ndarray, truth_presence: np.ndarray, splits: np.ndarray, output_dir: Path) -> np.ndarray:
    val_idx = np.where(splits == "validation")[0]
    if len(val_idx) == 0:
        val_idx = np.where(splits == "train")[0]
    thresholds = np.full(prob.shape[1], 0.50, dtype=float)
    rows = []
    grid = np.linspace(0.08, 0.85, 40)
    for j, name in enumerate(DAMAGE_TARGET_NAMES):
        y = truth_presence[val_idx, j].astype(bool)
        best = (0.0, 0.50)
        for thr in grid:
            scores = _binary_scores(y, prob[val_idx, j] >= thr)
            if scores["f1"] > best[0]:
                best = (scores["f1"], float(thr))
        if np.any(y):
            thresholds[j] = best[1]
        rows.append({"parameter": name, "threshold": thresholds[j], "validation_f1": best[0], "validation_positives": int(np.sum(y))})
    _write_rows(output_dir / "calibrated_thresholds.csv", rows)
    return thresholds


def _evaluate(
    arrays: Dict[str, object],
    prepared: Dict[str, object],
    model_info: Dict[str, object],
    output_dir: Path,
) -> Tuple[List[Dict[str, object]], List[Dict[str, object]], np.ndarray]:
    output_dir.mkdir(parents=True, exist_ok=True)
    model: RobustLocalizationPINN = model_info["model"]
    checkpoint: Dict[str, object] = model_info["checkpoint"]
    pred = _predict(model, prepared["x_scaled"], checkpoint)
    truth_damage = prepared["damage"]
    truth_presence = prepared["presence"].astype(bool)
    splits = arrays["splits"]  # type: ignore[assignment]
    fidelities = arrays["fidelities"]  # type: ignore[assignment]
    record_ids = arrays["record_ids"]  # type: ignore[assignment]
    field_true = arrays["field"]  # type: ignore[assignment]
    theta_true = arrays["theta"]  # type: ignore[assignment]
    thresholds = _calibrate_thresholds(pred["prob"], truth_presence, splits, output_dir)
    pred_presence = pred["prob"] >= thresholds.reshape(1, -1)
    pred_damage = np.where(pred_presence, pred["damage"], 0.0)
    groups = {
        "area": slice(0, len(DAMAGE_CABLES)),
        "prestress": slice(len(DAMAGE_CABLES), 2 * len(DAMAGE_CABLES)),
        "deck": slice(2 * len(DAMAGE_CABLES), 2 * len(DAMAGE_CABLES) + len(DECK_ZONES)),
        "pylon": slice(2 * len(DAMAGE_CABLES) + len(DECK_ZONES), 2 * len(DAMAGE_CABLES) + len(DECK_ZONES) + len(PYLON_ZONES)),
        "bearing": slice(len(DAMAGE_TARGET_NAMES) - 1, len(DAMAGE_TARGET_NAMES)),
    }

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
                order = np.argsort(pred["prob"][i])[::-1]
                top1_hits.append(int(order[0] in true_set))
                top3_hits.append(int(any(j in true_set for j in order[:3])))
            field_err = pred["field"][idx] - field_true[idx]
            row = {
                "split": split,
                "fidelity": fidelity,
                "n_records": int(len(idx)),
                "field_mae_mm": float(1000.0 * np.mean(np.abs(field_err))),
                "field_rmse_mm": float(1000.0 * np.sqrt(np.mean(field_err**2))),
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
                "area_mae_positive_pct": _positive_mae_pct(truth_damage[idx, groups["area"]], pred_damage[idx, groups["area"]]),
                "prestress_mae_positive_pct": _positive_mae_pct(truth_damage[idx, groups["prestress"]], pred_damage[idx, groups["prestress"]]),
                "deck_mae_positive_pct": _positive_mae_pct(truth_damage[idx, groups["deck"]], pred_damage[idx, groups["deck"]]),
                "pylon_mae_positive_pct": _positive_mae_pct(truth_damage[idx, groups["pylon"]], pred_damage[idx, groups["pylon"]]),
                "bearing_mae_positive_pct": _positive_mae_pct(truth_damage[idx, groups["bearing"]], pred_damage[idx, groups["bearing"]]),
                "load_scale_mae": float(np.mean(np.abs(pred["nuisance"][idx, 0] - theta_true[idx, -3]))),
                "temperature_mae_C": float(np.mean(np.abs(pred["nuisance"][idx, 1] - theta_true[idx, -2]))),
                "deck_gradient_mae_C": float(np.mean(np.abs(pred["nuisance"][idx, 2] - theta_true[idx, -1]))),
                "mean_prob_uncertainty": float(np.mean(pred["prob_std"][idx])),
            }
            metric_rows.append(row)

    prediction_rows: List[Dict[str, object]] = []
    for i, rid in enumerate(record_ids):
        true_set = np.where(truth_presence[i])[0]
        pred_set = np.where(pred_presence[i])[0]
        row = {
            "record_id": str(rid),
            "split": str(splits[i]),
            "fidelity": str(fidelities[i]),
            "true_parameters": ";".join(DAMAGE_TARGET_NAMES[j] for j in true_set),
            "pred_parameters": ";".join(DAMAGE_TARGET_NAMES[j] for j in pred_set),
            "top1_parameter": DAMAGE_TARGET_NAMES[int(np.argmax(pred["prob"][i]))],
            "top1_probability": float(np.max(pred["prob"][i])),
            "max_true_damage": float(np.max(truth_damage[i])),
            "max_pred_damage": float(np.max(pred_damage[i])),
            "field_mae_mm": float(1000.0 * np.mean(np.abs(pred["field"][i] - field_true[i]))),
        }
        for j, name in enumerate(DAMAGE_TARGET_NAMES):
            row[f"true_{name}"] = float(truth_damage[i, j])
            row[f"prob_{name}"] = float(pred["prob"][i, j])
            row[f"pred_{name}"] = float(pred_damage[i, j])
            row[f"std_{name}"] = float(pred["damage_std"][i, j])
        prediction_rows.append(row)

    _write_rows(output_dir / "stage6b_metrics.csv", metric_rows)
    _write_rows(output_dir / "stage6b_predictions.csv", prediction_rows)
    return metric_rows, prediction_rows, thresholds


def _positive_mae_pct(truth: np.ndarray, pred: np.ndarray) -> float:
    mask = truth >= 0.05
    if not np.any(mask):
        return float("nan")
    return float(100.0 * np.mean(np.abs(pred[mask] - truth[mask])))


def _write_report(output_dir: Path, summary: Dict[str, object], metrics: Sequence[Dict[str, object]]) -> Path:
    report = output_dir / "reporte_etapa_6b_localizacion_robusta.md"
    rows = [row for row in metrics if row["fidelity"] == "ALL"]
    lines = [
        "# Etapa 6B - PINN inversa robusta para localizacion fina",
        "",
        "## Objetivo",
        "",
        "Mejorar la localizacion fina por parametro respecto de Etapa 6 mediante datos balanceados por parametro, clasificacion focal, severidad condicionada y umbrales calibrados.",
        "",
        "## Cambios frente a Etapa 6",
        "",
        "- Dataset focalizado: positivos por cada parametro fisico de dano.",
        "- Casos D0 con variabilidad de carga/temperatura para controlar falsos positivos.",
        "- Casos multi-parametro para evitar que la red aprenda solo dano aislado.",
        "- Cabeza explicita de clasificacion/localizacion por parametro.",
        "- Cabeza de severidad fisica acotada por parametro.",
        "- Umbrales calibrados por parametro en validacion.",
        "- Incertidumbre por MC-dropout en probabilidades y severidad.",
        "",
        "## Configuracion",
        "",
        f"- Positivos por parametro: `{summary['positives_per_param']}`",
        f"- Parametros de dano: `{summary['n_damage_parameters']}`",
        f"- D0: `{summary['n_d0']}`",
        f"- Combinaciones: `{summary['n_combo']}`",
        f"- Anclas HF: `{summary['n_hf']}`",
        f"- Registros totales: `{summary['n_records']}`",
        f"- Epocas: `{summary['epochs']}`",
        f"- GPU: `{summary['gpu_name']}`",
        "",
        "## Metricas principales",
        "",
        "| Split | Fid | N | F1 param | Recall param | FPR param | F1 esc | Top1 | Top3 | Campo MAE mm | Area MAE+ % | Pret MAE+ % |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in rows:
        lines.append(
            "| {split} | {fidelity} | {n_records} | {param_f1:.3f} | {param_recall:.3f} | {param_false_positive_rate:.3f} | {scenario_f1:.3f} | {top1_localization_hit:.3f} | {top3_localization_hit:.3f} | {field_mae_mm:.3f} | {area_mae_positive_pct:.2f} | {prestress_mae_positive_pct:.2f} |".format(
                **row
            )
        )
    lines.extend(
        [
            "",
            "## Lectura tecnica",
            "",
            "`F1 param` mide si el parametro exacto fue detectado. `Top1` y `Top3` miden localizacion por ranking cuando existe dano.",
            "Esta etapa debe compararse con Etapa 6: si sube F1 param y Top-k sin destruir la respuesta de campo, el dataset balanceado y la perdida focal estan funcionando.",
            "",
            "## Archivos",
            "",
            "- `dataset/manifest.csv`",
            "- `model/robust_localization_pinn.pt`",
            "- `metrics/stage6b_metrics.csv`",
            "- `metrics/stage6b_predictions.csv`",
            "- `metrics/calibrated_thresholds.csv`",
            "- `stage6b_summary.json`",
            "",
        ]
    )
    report.write_text("\n".join(lines), encoding="utf-8")
    return report


def run_stage6b_robust_localization(
    output_dir: str | Path,
    positives_per_param: int = 8,
    n_d0: int = 56,
    n_combo: int = 48,
    n_hf: int = 32,
    n_steps: int = 9,
    rank: int = 10,
    epochs: int = 220,
    batch_size: int = 48,
    lr: float = 7.0e-4,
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

    manifest = build_stage6b_dataset(
        dataset_dir,
        positives_per_param=positives_per_param,
        n_d0=n_d0,
        n_combo=n_combo,
        n_hf=n_hf,
        n_steps=n_steps,
        seed=seed,
        reuse_dataset=reuse_dataset,
    )
    arrays = _load_stage6_arrays(dataset_dir)
    prepared = _prepare_training_arrays(arrays, rank=rank)
    model_info = _train_model(arrays, prepared, model_dir, rank=rank, epochs=epochs, batch_size=batch_size, lr=lr, seed=seed)
    metrics, _, thresholds = _evaluate(arrays, prepared, model_info, metrics_dir)
    device = _torch_device()
    summary = {
        "stage": "stage_6b_robust_inverse_localization",
        "output_dir": str(output),
        "dataset_manifest": str(manifest),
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
        "device": str(device),
        "cuda_available": bool(torch.cuda.is_available()),
        "gpu_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "",
        "runtime_s": float(time.perf_counter() - started),
        "mean_calibrated_threshold": float(np.mean(thresholds)),
        "metrics": metrics,
    }
    report = _write_report(output, summary, metrics)
    summary["report"] = str(report)
    (output / "stage6b_summary.json").write_text(json.dumps(_json_ready(summary), indent=2), encoding="utf-8")
    return summary


def package_stage6b(output_dir: str | Path, package_dir: str | Path) -> Dict[str, str]:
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
        root / "bridge_pinns" / "config.py",
        root / "bridge_pinns" / "opensees_model.py",
        root / "bridge_pinns" / "stage5.py",
        root / "bridge_pinns" / "stage6.py",
        root / "bridge_pinns" / "stage6b.py",
        root / "bridge_pinns" / "scenarios.py",
    ]:
        target = code_dir / source.relative_to(root)
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, target)

    for source in [
        output / "reporte_etapa_6b_localizacion_robusta.md",
        output / "stage6b_summary.json",
        output / "dataset" / "manifest.csv",
        output / "dataset" / "metadata.json",
        output / "metrics" / "stage6b_metrics.csv",
        output / "metrics" / "stage6b_predictions.csv",
        output / "metrics" / "calibrated_thresholds.csv",
        output / "model" / "robust_localization_pinn.pt",
    ]:
        if source.exists():
            target = report_dir / source.relative_to(output)
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(source, target)

    manifest = package / "manifest_codigo_etapa_6b.md"
    manifest.write_text(
        "\n".join(
            [
                "# Manifest codigo Etapa 6B",
                "",
                "Incluye codigo fuente, reporte, metricas y checkpoint de la PINN inversa robusta para localizacion fina.",
                "",
                "- `codigo/bridge_pinns/stage6b.py`",
                "- `codigo/bridge_pinns/stage6.py`",
                "- `reportes/reporte_etapa_6b_localizacion_robusta.md`",
            ]
        ),
        encoding="utf-8",
    )

    code_zip = package / "codigo_etapa_6b_localizacion_robusta.zip"
    with zipfile.ZipFile(code_zip, "w", zipfile.ZIP_DEFLATED) as zf:
        for path in code_dir.rglob("*"):
            if path.is_file():
                zf.write(path, Path("codigo") / path.relative_to(code_dir))

    package_zip = package / "paquete_etapa_6b_localizacion_robusta.zip"
    with zipfile.ZipFile(package_zip, "w", zipfile.ZIP_DEFLATED) as zf:
        zf.write(manifest, manifest.name)
        for base in (code_dir, report_dir):
            for path in base.rglob("*"):
                if path.is_file():
                    zf.write(path, base.name / path.relative_to(base))
    return {"code_zip": str(code_zip), "package_zip": str(package_zip), "manifest": str(manifest)}
