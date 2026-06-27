"""Stage-7 baselines, ablations and paired statistics.

The goal is not to generate more OpenSees scenarios for every random seed, but
to use one audited OpenSees benchmark and run multiple stochastic training or
estimation trials on the same train/validation/test/blind scenarios. This makes
paired statistical tests meaningful and keeps compute time traceable.
"""

from __future__ import annotations

from pathlib import Path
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

from scipy import stats
from sklearn.decomposition import PCA
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import ConstantKernel, RBF, WhiteKernel
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler

from .stage6 import _lane_code, _torch_device
from .stage6b import DAMAGE_TARGET_NAMES, NUISANCE_TARGET_NAMES, SPLIT_ORDER, _binary_scores, _damage_upper_bounds, _json_ready, _positive_mae_pct, _write_rows
from .stage6c import MECHANISM_SLICES, PairwiseSpecialistPINN, _same_cable_exclusion_loss
from .stage6d import build_stage6d_dataset


DEFAULT_METHODS = (
    "pinn_full",
    "opensees_fe_update",
    "ensemble_kalman",
    "mlp",
    "lstm",
    "transformer",
    "pod_gp",
    "pinn_no_physics",
    "pinn_no_multifidelity",
    "pinn_no_temperature",
    "pinn_no_cable_sensors",
)

METHOD_LABELS = {
    "pinn_full": "PINN 6D completa",
    "opensees_fe_update": "OpenSees + actualizacion FE linealizada",
    "ensemble_kalman": "Ensemble Kalman inverso",
    "mlp": "MLP supervisado",
    "lstm": "LSTM supervisado",
    "transformer": "Transformer supervisado",
    "pod_gp": "POD + Gaussian Process",
    "pinn_no_physics": "PINN sin regularizacion fisica",
    "pinn_no_multifidelity": "PINN sin multi-fidelidad HF",
    "pinn_no_temperature": "PINN sin desacople de temperatura/nuisance",
    "pinn_no_cable_sensors": "PINN sin sensores de cables",
}


def _seed_list(n_runs: int, base_seed: int) -> List[int]:
    return [base_seed + 101 * i for i in range(n_runs)]


def _sensor_mask(names: Sequence[str], mode: str) -> np.ndarray:
    if mode == "all":
        return np.ones(len(names), dtype=bool)
    if mode == "no_cable":
        return np.asarray([not name.startswith("stay_") for name in names], dtype=bool)
    raise ValueError(f"Unknown sensor mode: {mode}")


def _load_benchmark_features(dataset_dir: str | Path, sensor_mode: str = "all") -> Dict[str, object]:
    dataset = Path(dataset_dir)
    manifest = pd.read_csv(dataset / "manifest.csv")
    flat_rows: List[np.ndarray] = []
    seq_rows: List[np.ndarray] = []
    theta_rows: List[np.ndarray] = []
    field_rows: List[np.ndarray] = []
    baseline_field_rows: List[np.ndarray] = []
    field_delta_rows: List[np.ndarray] = []
    record_ids: List[str] = []
    splits: List[str] = []
    fidelities: List[str] = []
    sensor_names: List[str] = []
    selected_names: List[str] = []

    for _, row in manifest.iterrows():
        npz = np.load(dataset / row["file"], allow_pickle=True)
        names = [str(v) for v in npz["sensor_names"]]
        if not sensor_names:
            sensor_names = names
            selected_names = [name for name, keep in zip(names, _sensor_mask(names, sensor_mode)) if keep]
        mask = _sensor_mask(names, sensor_mode)
        sensors = np.nan_to_num(npz["sensors"].astype(float)[:, mask], nan=0.0)
        baseline = np.nan_to_num(npz["baseline_sensors"].astype(float)[:, mask], nan=0.0)
        delta = np.nan_to_num(npz["sensor_delta"].astype(float)[:, mask], nan=0.0)
        scale = np.asarray(npz["sensor_scale"], dtype=float)[mask].reshape(1, -1)
        scale[~np.isfinite(scale) | (scale < 1.0e-12)] = 1.0
        delta_norm = delta / scale
        relative_delta = delta / (np.abs(baseline) + scale)
        sensors_norm = sensors / scale
        baseline_norm = baseline / scale
        time_v = np.asarray(npz["time"], dtype=float)
        time_norm = time_v / max(float(np.nanmax(np.abs(time_v))), 1.0)
        vehicle_x = np.asarray(npz["vehicle_front_x"], dtype=float) / 400.0
        known = np.array([float(row["speed_mps"]) / 30.0, _lane_code(str(row["lane"])), float(row["fidelity_code"])], dtype=float)
        seq = np.column_stack(
            [
                delta_norm,
                relative_delta,
                sensors_norm,
                baseline_norm,
                time_norm.reshape(-1, 1),
                vehicle_x.reshape(-1, 1),
                np.tile(known.reshape(1, -1), (len(time_norm), 1)),
            ]
        )
        flat = np.concatenate([delta_norm.ravel(), relative_delta.ravel(), sensors_norm.ravel(), baseline_norm.ravel(), time_norm, vehicle_x, known])
        flat_rows.append(flat)
        seq_rows.append(seq)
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

    return {
        "manifest": manifest,
        "x_flat": np.vstack(flat_rows).astype(float),
        "x_seq": np.stack(seq_rows, axis=0).astype(float),
        "theta": np.vstack(theta_rows).astype(float),
        "damage": np.vstack(theta_rows).astype(float)[:, : len(DAMAGE_TARGET_NAMES)],
        "nuisance": np.vstack(theta_rows).astype(float)[:, -3:],
        "field": np.vstack(field_rows).astype(float),
        "baseline_field": np.vstack(baseline_field_rows).astype(float),
        "field_delta": np.vstack(field_delta_rows).astype(float),
        "record_ids": np.asarray(record_ids),
        "splits": np.asarray(splits),
        "fidelities": np.asarray(fidelities),
        "sensor_names": sensor_names,
        "selected_sensor_names": selected_names,
        "sensor_mode": sensor_mode,
    }


def _standardize_flat(x: np.ndarray, train_idx: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    mean = x[train_idx].mean(axis=0)
    std = x[train_idx].std(axis=0)
    std[std < 1.0e-12] = 1.0
    return (x - mean) / std, mean, std


def _standardize_seq(x: np.ndarray, train_idx: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    train = x[train_idx].reshape(-1, x.shape[-1])
    mean = train.mean(axis=0)
    std = train.std(axis=0)
    std[std < 1.0e-12] = 1.0
    return (x - mean.reshape(1, 1, -1)) / std.reshape(1, 1, -1), mean, std


def _prepare_targets(arrays: Dict[str, object], train_idx: np.ndarray, rank: int) -> Dict[str, object]:
    damage = arrays["damage"]  # type: ignore[assignment]
    nuisance = arrays["nuisance"]  # type: ignore[assignment]
    field_delta = arrays["field_delta"]  # type: ignore[assignment]
    delta_mean = field_delta[train_idx].mean(axis=0)
    centered = field_delta[train_idx] - delta_mean
    _, singular_values, vt = np.linalg.svd(centered, full_matrices=False)
    rank_eff = min(rank, vt.shape[0])
    basis = vt[:rank_eff].T
    q = (field_delta - delta_mean) @ basis
    q_mean = q[train_idx].mean(axis=0)
    q_std = q[train_idx].std(axis=0)
    q_std[q_std < 1.0e-12] = 1.0
    n_mean = nuisance[train_idx].mean(axis=0)
    n_std = nuisance[train_idx].std(axis=0)
    n_std[n_std < 1.0e-12] = 1.0
    return {
        "damage": damage,
        "presence": (damage >= 0.05).astype(float),
        "nuisance_scaled": (nuisance - n_mean) / n_std,
        "q_scaled": (q - q_mean) / q_std,
        "q_mean": q_mean,
        "q_std": q_std,
        "basis": basis,
        "field_delta_mean": delta_mean,
        "singular_values": singular_values,
        "nuisance_mean": n_mean,
        "nuisance_std": n_std,
    }


class GenericFlatNet(nn.Module):
    def __init__(self, n_inputs: int, n_damage: int, n_nuisance: int, n_modes: int, hidden: int = 192, depth: int = 3, dropout: float = 0.10) -> None:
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


class LSTMNet(nn.Module):
    def __init__(self, n_features: int, n_damage: int, n_nuisance: int, n_modes: int, hidden: int = 128, dropout: float = 0.10) -> None:
        super().__init__()
        self.lstm = nn.LSTM(n_features, hidden, num_layers=1, batch_first=True, bidirectional=True)
        self.drop = nn.Dropout(dropout)
        width = 2 * hidden
        self.damage_logits = nn.Linear(width, n_damage)
        self.damage_raw = nn.Linear(width, n_damage)
        self.nuisance = nn.Linear(width, n_nuisance)
        self.q = nn.Linear(width, n_modes)

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        y, _ = self.lstm(x)
        h = self.drop(y[:, -1, :])
        return self.damage_logits(h), self.damage_raw(h), self.nuisance(h), self.q(h)


class TinyTransformerNet(nn.Module):
    def __init__(self, n_features: int, n_damage: int, n_nuisance: int, n_modes: int, hidden: int = 128, heads: int = 4, dropout: float = 0.10) -> None:
        super().__init__()
        self.proj = nn.Linear(n_features, hidden)
        layer = nn.TransformerEncoderLayer(d_model=hidden, nhead=heads, dim_feedforward=2 * hidden, dropout=dropout, activation="gelu", batch_first=True)
        self.encoder = nn.TransformerEncoder(layer, num_layers=2)
        self.norm = nn.LayerNorm(hidden)
        self.damage_logits = nn.Linear(hidden, n_damage)
        self.damage_raw = nn.Linear(hidden, n_damage)
        self.nuisance = nn.Linear(hidden, n_nuisance)
        self.q = nn.Linear(hidden, n_modes)

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        h = self.encoder(self.proj(x)).mean(dim=1)
        h = self.norm(h)
        return self.damage_logits(h), self.damage_raw(h), self.nuisance(h), self.q(h)


def _focal_bce(logits: torch.Tensor, targets: torch.Tensor, alpha: float = 0.70, gamma: float = 2.0) -> torch.Tensor:
    bce = nn.functional.binary_cross_entropy_with_logits(logits, targets, reduction="none")
    prob = torch.sigmoid(logits)
    p_t = prob * targets + (1.0 - prob) * (1.0 - targets)
    alpha_t = alpha * targets + (1.0 - alpha) * (1.0 - targets)
    return alpha_t * (1.0 - p_t).pow(gamma) * bce


def _train_neural_method(
    method: str,
    arrays: Dict[str, object],
    targets: Dict[str, object],
    seed: int,
    epochs: int,
    batch_size: int,
    lr: float,
    train_mf_only: bool = False,
) -> Dict[str, object]:
    torch.manual_seed(seed)
    np.random.seed(seed)
    device = _torch_device()
    splits = arrays["splits"]  # type: ignore[assignment]
    fidelities = arrays["fidelities"]  # type: ignore[assignment]
    train_idx = np.where(splits == "train")[0]
    if train_mf_only:
        train_idx = train_idx[fidelities[train_idx] == "MF"]
    flat_scaled, flat_mean, flat_std = _standardize_flat(arrays["x_flat"], train_idx)  # type: ignore[arg-type]
    seq_scaled, seq_mean, seq_std = _standardize_seq(arrays["x_seq"], train_idx)  # type: ignore[arg-type]

    use_seq = method in {"lstm", "transformer"}
    if method == "lstm":
        model: nn.Module = LSTMNet(seq_scaled.shape[-1], len(DAMAGE_TARGET_NAMES), len(NUISANCE_TARGET_NAMES), targets["q_scaled"].shape[1]).to(device)  # type: ignore[index]
    elif method == "transformer":
        model = TinyTransformerNet(seq_scaled.shape[-1], len(DAMAGE_TARGET_NAMES), len(NUISANCE_TARGET_NAMES), targets["q_scaled"].shape[1]).to(device)  # type: ignore[index]
    elif method.startswith("pinn"):
        model = PairwiseSpecialistPINN(flat_scaled.shape[1], len(NUISANCE_TARGET_NAMES), targets["q_scaled"].shape[1], hidden=224, branch_hidden=112, depth=3, dropout=0.10).to(device)  # type: ignore[index]
    else:
        model = GenericFlatNet(flat_scaled.shape[1], len(DAMAGE_TARGET_NAMES), len(NUISANCE_TARGET_NAMES), targets["q_scaled"].shape[1]).to(device)  # type: ignore[index]

    x_data = seq_scaled if use_seq else flat_scaled
    dataset = TensorDataset(
        torch.tensor(x_data[train_idx], dtype=torch.float32),
        torch.tensor(targets["presence"][train_idx], dtype=torch.float32),  # type: ignore[index]
        torch.tensor(targets["damage"][train_idx], dtype=torch.float32),  # type: ignore[index]
        torch.tensor(targets["nuisance_scaled"][train_idx], dtype=torch.float32),  # type: ignore[index]
        torch.tensor(targets["q_scaled"][train_idx], dtype=torch.float32),  # type: ignore[index]
    )
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=True)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1.0e-5)
    upper = torch.tensor(_damage_upper_bounds(), dtype=torch.float32, device=device)
    pos_mult = torch.ones(len(DAMAGE_TARGET_NAMES), dtype=torch.float32, device=device) * 10.0
    pos_mult[MECHANISM_SLICES["bearing"]] = 28.0

    physics = method not in {"pinn_no_physics", "mlp", "lstm", "transformer"}
    nuisance_weight = 0.0 if method == "pinn_no_temperature" else 0.16
    for _ in range(epochs):
        model.train()
        for xb, pb, db, nb, qb in loader:
            xb = xb.to(device)
            pb = pb.to(device)
            db = db.to(device)
            nb = nb.to(device)
            qb = qb.to(device)
            logits, raw, nuisance_pred, q_pred = model(xb)
            prob = torch.sigmoid(logits)
            damage_pred = torch.sigmoid(raw) * upper.reshape(1, -1)
            loss_cls = _focal_bce(logits, pb).mean()
            loss_damage = ((1.0 + pos_mult.reshape(1, -1) * pb) * torch.abs(damage_pred - db)).mean()
            loss_q = torch.mean((q_pred - qb) ** 2)
            loss_nuisance = torch.mean((nuisance_pred - nb) ** 2)
            loss = 1.4 * loss_cls + 3.5 * loss_damage + 0.75 * loss_q + nuisance_weight * loss_nuisance
            if physics:
                negative_sparsity = torch.mean((1.0 - pb) * damage_pred)
                same_cable = _same_cable_exclusion_loss(prob, pb)
                intact = torch.max(pb, dim=1).values < 0.5
                null_prob = torch.mean(torch.max(prob[intact], dim=1).values**2) if torch.any(intact) else torch.zeros((), device=device)
                loss = loss + 0.10 * negative_sparsity + 0.22 * same_cable + 0.25 * null_prob
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()

    model.eval()
    with torch.no_grad():
        x_all = torch.tensor(x_data, dtype=torch.float32, device=device)
        logits, raw, nuisance_pred, q_pred = model(x_all)
    damage = torch.sigmoid(raw).cpu().numpy() * _damage_upper_bounds().reshape(1, -1)
    prob = torch.sigmoid(logits).cpu().numpy()
    q_scaled = q_pred.cpu().numpy()
    nuisance = nuisance_pred.cpu().numpy() * targets["nuisance_std"] + targets["nuisance_mean"]  # type: ignore[operator]
    return {
        "damage": damage,
        "prob": prob,
        "score": prob * damage / np.maximum(_damage_upper_bounds().reshape(1, -1), 1.0e-12),
        "q_scaled": q_scaled,
        "nuisance": nuisance,
        "x_mean": flat_mean,
        "x_std": flat_std,
        "seq_mean": seq_mean,
        "seq_std": seq_std,
    }


def _pca_features(x: np.ndarray, train_idx: np.ndarray, n_components: int = 36) -> Tuple[np.ndarray, PCA, StandardScaler]:
    scaler = StandardScaler()
    x_train = scaler.fit_transform(x[train_idx])
    n_components = min(n_components, x_train.shape[0] - 1, x_train.shape[1])
    pca = PCA(n_components=max(1, n_components), random_state=0)
    z_train = pca.fit_transform(x_train)
    z_all = pca.transform(scaler.transform(x))
    return z_all, pca, scaler


def _classical_predictions(method: str, arrays: Dict[str, object], targets: Dict[str, object], seed: int) -> Dict[str, object]:
    rng = np.random.default_rng(seed)
    splits = arrays["splits"]  # type: ignore[assignment]
    train_idx = np.where(splits == "train")[0]
    z_all, _, _ = _pca_features(arrays["x_flat"], train_idx, n_components=34)  # type: ignore[arg-type]
    boot = rng.choice(train_idx, size=len(train_idx), replace=True)
    y_damage = targets["damage"]  # type: ignore[assignment]
    y_q = targets["q_scaled"]  # type: ignore[assignment]

    if method == "opensees_fe_update":
        damage_model = Ridge(alpha=0.15)
        q_model = Ridge(alpha=0.5)
        damage_model.fit(z_all[boot], y_damage[boot])
        q_model.fit(z_all[boot], y_q[boot])
        damage = np.clip(damage_model.predict(z_all), 0.0, _damage_upper_bounds().reshape(1, -1))
        q_scaled = q_model.predict(z_all)
    elif method == "pod_gp":
        kernel = ConstantKernel(1.0) * RBF(length_scale=1.0) + WhiteKernel(noise_level=1.0e-3)
        damage_model = GaussianProcessRegressor(kernel=kernel, alpha=1.0e-5, optimizer=None, normalize_y=True, random_state=seed)
        q_model = GaussianProcessRegressor(kernel=kernel, alpha=1.0e-5, optimizer=None, normalize_y=True, random_state=seed + 7)
        damage_model.fit(z_all[boot], y_damage[boot])
        q_model.fit(z_all[boot], y_q[boot])
        damage = np.clip(damage_model.predict(z_all), 0.0, _damage_upper_bounds().reshape(1, -1))
        q_scaled = q_model.predict(z_all)
    elif method == "ensemble_kalman":
        z_dim = z_all.shape[1]
        prior = y_damage[boot]
        forward = Ridge(alpha=0.2)
        forward.fit(y_damage[boot], z_all[boot])
        q_model = Ridge(alpha=0.5)
        q_model.fit(z_all[boot], y_q[boot])
        coef = np.asarray(forward.coef_, dtype=float)
        intercept = np.asarray(forward.intercept_, dtype=float)
        ens_n = min(96, max(32, len(boot)))
        damage_rows = []
        obs_noise = 0.08 * np.eye(z_dim)
        for z in z_all:
            ens = prior[rng.choice(len(prior), size=ens_n, replace=True)] + rng.normal(0.0, 0.025, size=(ens_n, prior.shape[1]))
            ens = np.clip(ens, 0.0, _damage_upper_bounds().reshape(1, -1))
            z_ens = ens @ coef.T + intercept.reshape(1, -1)
            x_c = ens - ens.mean(axis=0, keepdims=True)
            z_c = z_ens - z_ens.mean(axis=0, keepdims=True)
            p_xz = x_c.T @ z_c / max(ens_n - 1, 1)
            p_zz = z_c.T @ z_c / max(ens_n - 1, 1) + obs_noise
            gain = p_xz @ np.linalg.pinv(p_zz)
            post = ens.mean(axis=0) + gain @ (z - z_ens.mean(axis=0))
            damage_rows.append(np.clip(post, 0.0, _damage_upper_bounds()))
        damage = np.vstack(damage_rows)
        q_scaled = q_model.predict(z_all)
    else:
        raise ValueError(f"Unknown classical method: {method}")

    prob = np.clip(damage / np.maximum(_damage_upper_bounds().reshape(1, -1), 1.0e-12), 0.0, 1.0)
    return {"damage": damage, "prob": prob, "score": prob * prob, "q_scaled": q_scaled, "nuisance": np.zeros((len(damage), 3), dtype=float)}


def _calibrate(score: np.ndarray, truth_presence: np.ndarray, splits: np.ndarray, target_fpr: float) -> Tuple[np.ndarray, float]:
    val_idx = np.where(splits == "validation")[0]
    if len(val_idx) == 0:
        val_idx = np.where(splits == "train")[0]
    thresholds = np.full(score.shape[1], 0.5, dtype=float)
    grid = np.linspace(0.02, 0.90, 50)
    for j in range(score.shape[1]):
        y = truth_presence[val_idx, j].astype(bool)
        best = (-1.0, 0.5)
        for thr in grid:
            s = _binary_scores(y, score[val_idx, j] >= thr)
            value = s["f1"] - 0.25 * max(s["false_positive_rate"] - target_fpr, 0.0)
            if value > best[0]:
                best = (value, float(thr))
        thresholds[j] = best[1] if np.any(y) else float(np.quantile(score[val_idx, j], 0.97))
    scenario_y = np.max(truth_presence[val_idx], axis=1).astype(bool)
    max_score = np.max(score[val_idx], axis=1)
    gate_best = (-1.0, 0.05)
    for gate in grid:
        s = _binary_scores(scenario_y, max_score >= gate)
        value = s["f1"] - 0.30 * max(s["false_positive_rate"] - 0.30, 0.0)
        if value > gate_best[0]:
            gate_best = (value, float(gate))
    return thresholds, gate_best[1]


def _reconstruct_field(pred: Dict[str, object], arrays: Dict[str, object], targets: Dict[str, object]) -> np.ndarray:
    q = pred["q_scaled"] * targets["q_std"] + targets["q_mean"]  # type: ignore[operator]
    delta = q @ targets["basis"].T + targets["field_delta_mean"]  # type: ignore[operator]
    return arrays["baseline_field"] + delta  # type: ignore[operator]


def _safe_ratio(num: float, den: float) -> float:
    if not np.isfinite(num) or not np.isfinite(den) or abs(den) <= 1.0e-12:
        return float("nan")
    return float(num / den)


def _safe_corr(a: np.ndarray, b: np.ndarray) -> float:
    a = np.asarray(a, dtype=float).ravel()
    b = np.asarray(b, dtype=float).ravel()
    mask = np.isfinite(a) & np.isfinite(b)
    if np.sum(mask) < 2:
        return float("nan")
    a = a[mask]
    b = b[mask]
    if np.std(a) <= 1.0e-12 or np.std(b) <= 1.0e-12:
        return float("nan")
    return float(np.corrcoef(a, b)[0, 1])


def _bin_f1(truth_presence: np.ndarray, pred_presence: np.ndarray, damage_true: np.ndarray, idx: np.ndarray, lower: float, upper: float | None) -> float:
    max_damage = np.max(damage_true[idx], axis=1)
    mask = max_damage >= lower
    if upper is not None:
        mask = mask & (max_damage < upper)
    mask = mask & (max_damage >= 0.05)
    if not np.any(mask):
        return float("nan")
    sub_idx = idx[mask]
    return _binary_scores(truth_presence[sub_idx].ravel(), pred_presence[sub_idx].ravel())["f1"]


def _evaluate_predictions(
    method: str,
    seed: int,
    pred: Dict[str, object],
    arrays: Dict[str, object],
    targets: Dict[str, object],
    elapsed_s: float,
    target_param_fpr: float,
) -> List[Dict[str, object]]:
    damage_true = targets["damage"]  # type: ignore[assignment]
    truth_presence = targets["presence"].astype(bool)  # type: ignore[union-attr]
    score = np.asarray(pred["score"], dtype=float)
    damage_pred_raw = np.asarray(pred["damage"], dtype=float)
    splits = arrays["splits"]  # type: ignore[assignment]
    thresholds, gate = _calibrate(score, truth_presence, splits, target_param_fpr)
    max_score = np.max(score, axis=1)
    pred_presence = (score >= thresholds.reshape(1, -1)) & (max_score.reshape(-1, 1) >= gate) & (damage_pred_raw >= 0.035)
    damage_pred = np.where(pred_presence, damage_pred_raw, 0.0)
    field_pred = _reconstruct_field(pred, arrays, targets)
    field_true = arrays["field"]  # type: ignore[assignment]
    baseline_field = arrays["baseline_field"]  # type: ignore[assignment]
    field_delta_true = arrays["field_delta"]  # type: ignore[assignment]
    field_delta_pred = field_pred - baseline_field
    q_pred = np.asarray(pred["q_scaled"], dtype=float) * targets["q_std"] + targets["q_mean"]  # type: ignore[operator]
    q_true = np.asarray(targets["q_scaled"], dtype=float) * targets["q_std"] + targets["q_mean"]  # type: ignore[operator]
    nuisance_pred = np.asarray(pred["nuisance"], dtype=float)
    theta_true = np.asarray(arrays["theta"], dtype=float) if "theta" in arrays else None

    rows: List[Dict[str, object]] = []
    for split in SPLIT_ORDER:
        idx = np.where(splits == split)[0]
        if len(idx) == 0:
            continue
        param = _binary_scores(truth_presence[idx].ravel(), pred_presence[idx].ravel())
        scenario = _binary_scores(np.max(truth_presence[idx], axis=1), np.max(pred_presence[idx], axis=1))
        damaged_idx = idx[np.max(truth_presence[idx], axis=1)]
        top1 = []
        top3 = []
        for i in damaged_idx:
            true_set = set(np.where(truth_presence[i])[0].tolist())
            order = np.argsort(score[i])[::-1]
            top1.append(int(order[0] in true_set))
            top3.append(int(any(j in true_set for j in order[:3])))
        field_err = field_pred[idx] - field_true[idx]
        field_delta_err = field_delta_pred[idx] - field_delta_true[idx]
        intact_baseline_err = baseline_field[idx] - field_true[idx]
        field_delta_mae = float(1000.0 * np.mean(np.abs(field_delta_err)))
        field_delta_rmse = float(1000.0 * np.sqrt(np.mean(field_delta_err**2)))
        intact_baseline_mae = float(1000.0 * np.mean(np.abs(intact_baseline_err)))
        intact_baseline_rmse = float(1000.0 * np.sqrt(np.mean(intact_baseline_err**2)))
        q_err = q_pred[idx] - q_true[idx]
        positive_mask = damage_true[idx] >= 0.05
        row = {
            "method": method,
            "method_label": METHOD_LABELS.get(method, method),
            "seed": seed,
            "split": split,
            "n_records": int(len(idx)),
            "runtime_s": elapsed_s,
            "param_f1": param["f1"],
            "param_precision": param["precision"],
            "param_recall": param["recall"],
            "param_false_positive_rate": param["false_positive_rate"],
            "scenario_f1": scenario["f1"],
            "scenario_false_positive_rate": scenario["false_positive_rate"],
            "top1_localization_hit": float(np.mean(top1)) if top1 else float("nan"),
            "top3_localization_hit": float(np.mean(top3)) if top3 else float("nan"),
            "bearing_f1": _binary_scores(
                truth_presence[idx, MECHANISM_SLICES["bearing"]].ravel(),
                pred_presence[idx, MECHANISM_SLICES["bearing"]].ravel(),
            )["f1"],
            "area_mae_positive_pct": _positive_mae_pct(
                damage_true[idx, MECHANISM_SLICES["area"]],
                damage_pred[idx, MECHANISM_SLICES["area"]],
            ),
            "prestress_mae_positive_pct": _positive_mae_pct(
                damage_true[idx, MECHANISM_SLICES["prestress"]],
                damage_pred[idx, MECHANISM_SLICES["prestress"]],
            ),
            "deck_mae_positive_pct": _positive_mae_pct(
                damage_true[idx, MECHANISM_SLICES["deck"]],
                damage_pred[idx, MECHANISM_SLICES["deck"]],
            ),
            "pylon_mae_positive_pct": _positive_mae_pct(
                damage_true[idx, MECHANISM_SLICES["pylon"]],
                damage_pred[idx, MECHANISM_SLICES["pylon"]],
            ),
            "bearing_mae_positive_pct": _positive_mae_pct(
                damage_true[idx, MECHANISM_SLICES["bearing"]],
                damage_pred[idx, MECHANISM_SLICES["bearing"]],
            ),
            "severity_mae_positive_pct": float(100.0 * np.mean(np.abs(damage_pred[idx][positive_mask] - damage_true[idx][positive_mask]))) if np.any(positive_mask) else float("nan"),
            "severity_positive_corr": _safe_corr(damage_true[idx][positive_mask], damage_pred[idx][positive_mask]) if np.any(positive_mask) else float("nan"),
            "field_mae_mm": float(1000.0 * np.mean(np.abs(field_err))),
            "field_rmse_mm": float(1000.0 * np.sqrt(np.mean(field_err**2))),
            "field_delta_mae_mm": field_delta_mae,
            "field_delta_rmse_mm": field_delta_rmse,
            "intact_baseline_mae_mm": intact_baseline_mae,
            "intact_baseline_rmse_mm": intact_baseline_rmse,
            "field_delta_mae_ratio_to_intact": _safe_ratio(field_delta_mae, intact_baseline_mae),
            "field_delta_skill_vs_intact": float(1.0 - _safe_ratio(field_delta_mae, intact_baseline_mae)) if np.isfinite(_safe_ratio(field_delta_mae, intact_baseline_mae)) else float("nan"),
            "pod_coeff_rmse_mm": float(1000.0 * np.sqrt(np.mean(q_err**2))),
            "pod_coeff_corr": _safe_corr(q_true[idx], q_pred[idx]),
            "load_scale_mae": float(np.mean(np.abs(nuisance_pred[idx, 0] - theta_true[idx, -3]))) if theta_true is not None else float("nan"),
            "temperature_mae_C": float(np.mean(np.abs(nuisance_pred[idx, 1] - theta_true[idx, -2]))) if theta_true is not None else float("nan"),
            "deck_gradient_mae_C": float(np.mean(np.abs(nuisance_pred[idx, 2] - theta_true[idx, -1]))) if theta_true is not None else float("nan"),
            "low_damage_param_f1": _bin_f1(truth_presence, pred_presence, damage_true, idx, 0.05, 0.10),
            "medium_damage_param_f1": _bin_f1(truth_presence, pred_presence, damage_true, idx, 0.10, 0.20),
            "high_damage_param_f1": _bin_f1(truth_presence, pred_presence, damage_true, idx, 0.20, None),
            "score_gate": gate,
            "mean_param_threshold": float(np.mean(thresholds)),
        }
        rows.append(row)
    return rows


def _run_one_method(method: str, arrays_all: Dict[str, object], arrays_no_cable: Dict[str, object], seed: int, rank: int, epochs: int, batch_size: int, lr: float, target_param_fpr: float) -> List[Dict[str, object]]:
    arrays = arrays_no_cable if method == "pinn_no_cable_sensors" else arrays_all
    splits = arrays["splits"]  # type: ignore[assignment]
    train_idx = np.where(splits == "train")[0]
    targets = _prepare_targets(arrays, train_idx, rank)
    started = time.perf_counter()
    if method in {"opensees_fe_update", "ensemble_kalman", "pod_gp"}:
        pred = _classical_predictions(method, arrays, targets, seed)
    else:
        pred = _train_neural_method(
            method,
            arrays,
            targets,
            seed=seed,
            epochs=epochs,
            batch_size=batch_size,
            lr=lr,
            train_mf_only=(method == "pinn_no_multifidelity"),
        )
    elapsed = time.perf_counter() - started
    return _evaluate_predictions(method, seed, pred, arrays, targets, elapsed, target_param_fpr)


def _summary_stats(rows: Sequence[Dict[str, object]], reference_method: str = "pinn_full") -> Tuple[List[Dict[str, object]], List[Dict[str, object]]]:
    df = pd.DataFrame(rows)
    metrics = [
        "param_f1",
        "bearing_f1",
        "top3_localization_hit",
        "param_false_positive_rate",
        "field_mae_mm",
        "field_rmse_mm",
        "field_delta_mae_mm",
        "field_delta_rmse_mm",
        "intact_baseline_mae_mm",
        "intact_baseline_rmse_mm",
        "field_delta_mae_ratio_to_intact",
        "field_delta_skill_vs_intact",
        "area_mae_positive_pct",
        "prestress_mae_positive_pct",
        "deck_mae_positive_pct",
        "pylon_mae_positive_pct",
        "bearing_mae_positive_pct",
        "severity_mae_positive_pct",
        "severity_positive_corr",
        "pod_coeff_rmse_mm",
        "pod_coeff_corr",
        "load_scale_mae",
        "temperature_mae_C",
        "deck_gradient_mae_C",
        "low_damage_param_f1",
        "medium_damage_param_f1",
        "high_damage_param_f1",
        "runtime_s",
    ]
    summary_rows: List[Dict[str, object]] = []
    for (method, split), group in df.groupby(["method", "split"]):
        item: Dict[str, object] = {"method": method, "method_label": METHOD_LABELS.get(method, method), "split": split, "n_runs": int(len(group))}
        for metric in metrics:
            values = group[metric].astype(float).to_numpy()
            values = values[np.isfinite(values)]
            if len(values) == 0:
                item[f"{metric}_mean"] = float("nan")
                item[f"{metric}_ci95_low"] = float("nan")
                item[f"{metric}_ci95_high"] = float("nan")
                item[f"{metric}_std"] = float("nan")
                continue
            mean = float(np.mean(values))
            std = float(np.std(values, ddof=1)) if len(values) > 1 else 0.0
            half = float(stats.t.ppf(0.975, len(values) - 1) * std / np.sqrt(len(values))) if len(values) > 1 else 0.0
            item[f"{metric}_mean"] = mean
            item[f"{metric}_ci95_low"] = mean - half
            item[f"{metric}_ci95_high"] = mean + half
            item[f"{metric}_std"] = std
        summary_rows.append(item)

    paired_rows: List[Dict[str, object]] = []
    for split in sorted(df["split"].unique()):
        ref = df[(df["method"] == reference_method) & (df["split"] == split)].set_index("seed")
        if ref.empty:
            continue
        for method in sorted(df["method"].unique()):
            if method == reference_method:
                continue
            other = df[(df["method"] == method) & (df["split"] == split)].set_index("seed")
            common = sorted(set(ref.index).intersection(other.index))
            if len(common) < 2:
                continue
            for metric in ["param_f1", "bearing_f1", "top3_localization_hit", "field_mae_mm", "field_delta_mae_mm"]:
                a = ref.loc[common, metric].astype(float).to_numpy()
                b = other.loc[common, metric].astype(float).to_numpy()
                diff = a - b
                try:
                    t_p = float(stats.ttest_rel(a, b, nan_policy="omit").pvalue)
                except Exception:
                    t_p = float("nan")
                try:
                    w_p = float(stats.wilcoxon(diff).pvalue) if np.any(np.abs(diff) > 1.0e-12) else 1.0
                except Exception:
                    w_p = float("nan")
                dz = float(np.mean(diff) / np.std(diff, ddof=1)) if len(diff) > 1 and np.std(diff, ddof=1) > 1.0e-12 else float("nan")
                paired_rows.append(
                    {
                        "reference_method": reference_method,
                        "method": method,
                        "split": split,
                        "metric": metric,
                        "n_pairs": len(common),
                        "reference_mean": float(np.mean(a)),
                        "method_mean": float(np.mean(b)),
                        "mean_difference_reference_minus_method": float(np.mean(diff)),
                        "paired_t_pvalue": t_p,
                        "wilcoxon_pvalue": w_p,
                        "cohen_dz": dz,
                    }
                )
    return summary_rows, paired_rows


def _write_report(output_dir: Path, summary: Dict[str, object], stats_rows: Sequence[Dict[str, object]], paired_rows: Sequence[Dict[str, object]]) -> Path:
    report = output_dir / "reporte_etapa_7_baselines_ablaciones_estadistica.md"
    blind = [row for row in stats_rows if row["split"] == "blind"]
    ordered = sorted(blind, key=lambda r: float(r["param_f1_mean"]), reverse=True)
    lines = [
        "# Etapa 7 - Baselines, ablaciones y estadistica",
        "",
        "## Objetivo",
        "",
        "Comparar la PINN completa contra baselines clasicos, redes supervisadas y ablaciones usando 30 corridas pareadas sobre los mismos escenarios train/validation/test/blind.",
        "",
        "## Configuracion",
        "",
        f"- Dataset benchmark: `{summary['dataset_dir']}`",
        f"- Corridas/semillas: `{summary['n_runs']}`",
        f"- Metodos: `{', '.join(summary['methods'])}`",
        f"- Epocas redes: `{summary['epochs']}`",
        f"- Rank POD: `{summary['rank']}`",
        f"- GPU: `{summary['gpu_name']}`",
        f"- Runtime total s: `{summary['runtime_s']:.1f}`",
        "",
        "## Ranking blind",
        "",
        "| Metodo | F1 param | IC95 | F1 bearing | Top3 | FPR param | Campo MAE mm | Runtime s |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in ordered:
        lines.append(
            "| {method} | {param_f1_mean:.3f} | [{param_f1_ci95_low:.3f}, {param_f1_ci95_high:.3f}] | {bearing_f1_mean:.3f} | {top3_localization_hit_mean:.3f} | {param_false_positive_rate_mean:.3f} | {field_mae_mm_mean:.3f} | {runtime_s_mean:.2f} |".format(
                **row
            )
        )
    lines.extend(
        [
            "",
            "## Pruebas pareadas",
            "",
            "Las pruebas pareadas comparan cada metodo contra `pinn_full` usando las mismas 30 semillas. Para `field_mae_mm`, diferencia positiva significa que `pinn_full` tuvo mayor error; para F1/Top3, diferencia positiva favorece a `pinn_full`.",
            "",
            "| Split | Metodo | Metrica | Delta | p t-pareada | p Wilcoxon | dz |",
            "|---|---|---|---:|---:|---:|---:|",
        ]
    )
    selected = [row for row in paired_rows if row["split"] == "blind" and row["metric"] in {"param_f1", "bearing_f1", "field_mae_mm"}]
    for row in selected:
        lines.append(
            "| {split} | {method} | {metric} | {mean_difference_reference_minus_method:.3f} | {paired_t_pvalue:.3g} | {wilcoxon_pvalue:.3g} | {cohen_dz:.3f} |".format(
                **row
            )
        )
    lines.extend(
        [
            "",
            "## Archivos",
            "",
            "- `stage7_runs.csv`",
            "- `stage7_summary_stats.csv`",
            "- `stage7_paired_tests.csv`",
            "- `stage7_summary.json`",
            "",
        ]
    )
    report.write_text("\n".join(lines), encoding="utf-8")
    return report


def run_stage7_statistics(
    output_dir: str | Path,
    dataset_dir: str | Path | None = None,
    methods: Sequence[str] = DEFAULT_METHODS,
    n_runs: int = 30,
    base_seed: int = 20260624,
    rank: int = 10,
    epochs: int = 70,
    batch_size: int = 48,
    lr: float = 6.0e-4,
    target_param_fpr: float = 0.035,
    reuse_dataset: bool = True,
) -> Dict[str, object]:
    started = time.perf_counter()
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    if dataset_dir is None:
        dataset_path = output / "benchmark_dataset"
        build_stage6d_dataset(dataset_path, layout_name="bearing_support", reuse_dataset=reuse_dataset)
    else:
        dataset_path = Path(dataset_dir)
        if not (dataset_path / "manifest.csv").exists():
            build_stage6d_dataset(dataset_path, layout_name="bearing_support", reuse_dataset=reuse_dataset)

    unknown = [method for method in methods if method not in DEFAULT_METHODS]
    if unknown:
        raise ValueError(f"Unknown Stage-7 methods: {unknown}")

    arrays_all = _load_benchmark_features(dataset_path, sensor_mode="all")
    arrays_no_cable = _load_benchmark_features(dataset_path, sensor_mode="no_cable")
    seeds = _seed_list(n_runs, base_seed)
    run_rows: List[Dict[str, object]] = []
    for seed in seeds:
        for method in methods:
            rows = _run_one_method(method, arrays_all, arrays_no_cable, seed, rank, epochs, batch_size, lr, target_param_fpr)
            run_rows.extend(rows)
    _write_rows(output / "stage7_runs.csv", run_rows)
    stats_rows, paired_rows = _summary_stats(run_rows)
    _write_rows(output / "stage7_summary_stats.csv", stats_rows)
    _write_rows(output / "stage7_paired_tests.csv", paired_rows)
    device = _torch_device()
    summary = {
        "stage": "stage_7_baselines_ablations_statistics",
        "output_dir": str(output),
        "dataset_dir": str(dataset_path),
        "methods": list(methods),
        "n_runs": n_runs,
        "seeds": seeds,
        "rank": rank,
        "epochs": epochs,
        "batch_size": batch_size,
        "lr": lr,
        "target_param_fpr": target_param_fpr,
        "device": str(device),
        "cuda_available": bool(torch.cuda.is_available()),
        "gpu_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "",
        "runtime_s": float(time.perf_counter() - started),
        "n_records": int(len(arrays_all["record_ids"])),
        "n_sensors_all": int(len(arrays_all["selected_sensor_names"])),
        "n_sensors_no_cable": int(len(arrays_no_cable["selected_sensor_names"])),
        "stats_csv": str(output / "stage7_summary_stats.csv"),
        "paired_tests_csv": str(output / "stage7_paired_tests.csv"),
        "runs_csv": str(output / "stage7_runs.csv"),
    }
    report = _write_report(output, summary, stats_rows, paired_rows)
    summary["report"] = str(report)
    (output / "stage7_summary.json").write_text(json.dumps(_json_ready(summary), indent=2), encoding="utf-8")
    return summary


def package_stage7(output_dir: str | Path, package_dir: str | Path) -> Dict[str, str]:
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
        root / "bridge_pinns" / "stage6c.py",
        root / "bridge_pinns" / "stage6d.py",
        root / "bridge_pinns" / "stage7.py",
        root / "bridge_pinns" / "stage6b.py",
        root / "bridge_pinns" / "stage6.py",
    ]:
        target = code_dir / source.relative_to(root)
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, target)

    for source in [
        output / "reporte_etapa_7_baselines_ablaciones_estadistica.md",
        output / "conclusion_etapa_7.md",
        output / "stage7_summary.json",
        output / "stage7_runs.csv",
        output / "stage7_summary_stats.csv",
        output / "stage7_paired_tests.csv",
    ]:
        if source.exists():
            shutil.copy2(source, report_dir / source.name)

    manifest = package / "manifest_codigo_etapa_7.md"
    manifest.write_text(
        "\n".join(
            [
                "# Manifest codigo Etapa 7",
                "",
                "Incluye codigo, reporte, resultados por corrida, estadisticos e inferencia pareada para baselines y ablaciones.",
                "",
                "- `codigo/bridge_pinns/stage7.py`",
                "- `reportes/reporte_etapa_7_baselines_ablaciones_estadistica.md`",
                "- `reportes/stage7_summary_stats.csv`",
                "- `reportes/stage7_paired_tests.csv`",
            ]
        ),
        encoding="utf-8",
    )
    code_zip = package / "codigo_etapa_7_baselines_estadistica.zip"
    with zipfile.ZipFile(code_zip, "w", zipfile.ZIP_DEFLATED) as zf:
        for path in code_dir.rglob("*"):
            if path.is_file():
                zf.write(path, Path("codigo") / path.relative_to(code_dir))
    package_zip = package / "paquete_etapa_7_baselines_estadistica.zip"
    with zipfile.ZipFile(package_zip, "w", zipfile.ZIP_DEFLATED) as zf:
        zf.write(manifest, manifest.name)
        for base in (code_dir, report_dir):
            for path in base.rglob("*"):
                if path.is_file():
                    zf.write(path, base.name / path.relative_to(base))
    return {"code_zip": str(code_zip), "package_zip": str(package_zip), "manifest": str(manifest)}
