"""Reduced-order PyTorch baseline for virtual sensing and damage studies."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset


@dataclass
class PODData:
    features: np.ndarray
    sensors: np.ndarray
    targets: np.ndarray
    basis: np.ndarray
    mean: np.ndarray
    singular_values: np.ndarray
    feature_names: List[str]
    sensor_names: List[str]


class ReducedBridgePINN(nn.Module):
    def __init__(self, n_features: int, n_modes: int, hidden: int = 96, depth: int = 4) -> None:
        super().__init__()
        layers: List[nn.Module] = []
        width_in = n_features
        for _ in range(depth):
            layers.append(nn.Linear(width_in, hidden))
            layers.append(nn.Tanh())
            width_in = hidden
        layers.append(nn.Linear(hidden, n_modes))
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


def _scenario_features(row: pd.Series, time: np.ndarray, vehicle_x: np.ndarray) -> Tuple[np.ndarray, List[str]]:
    lane_map = {"left": -1.0, "center": 0.0, "right": 1.0}
    base = np.column_stack(
        [
            time,
            vehicle_x,
            np.full_like(time, float(row["speed_mps"])),
            np.full_like(time, float(row["load_scale"])),
            np.full_like(time, lane_map.get(str(row["lane"]), 0.0)),
            np.full_like(time, float(row["temperature_uniform_c"])),
            np.full_like(time, float(row["deck_gradient_c"])),
            np.full_like(time, float(row["cable_temperature_c"])),
            np.full_like(time, float(row["damping_ratio"])),
        ]
    )
    names = [
        "time_s",
        "vehicle_front_x_m",
        "speed_mps",
        "load_scale",
        "lane_code",
        "temperature_uniform_c",
        "deck_gradient_c",
        "cable_temperature_c",
        "damping_ratio",
    ]
    return base, names


def load_pod_dataset(dataset_dir: str | Path, rank: int = 8) -> PODData:
    dataset_path = Path(dataset_dir)
    manifest = pd.read_csv(dataset_path / "manifest.csv")
    metadata = None
    if (dataset_path / "metadata.json").exists():
        import json

        metadata = json.loads((dataset_path / "metadata.json").read_text(encoding="utf-8"))

    feature_blocks = []
    sensor_blocks = []
    target_blocks = []
    feature_names: List[str] = []
    sensor_names: List[str] = []
    for _, row in manifest.iterrows():
        npz = np.load(dataset_path / row["file"], allow_pickle=True)
        features, feature_names = _scenario_features(row, npz["time"], npz["vehicle_front_x"])
        feature_blocks.append(features)
        sensor_blocks.append(np.nan_to_num(npz["sensors"].astype(float), nan=0.0))
        target_blocks.append(npz["deck_uz"].astype(float))
        if not sensor_names:
            if "sensor_names" in npz:
                sensor_names = [str(x) for x in npz["sensor_names"]]
            elif metadata:
                sensor_names = list(metadata["sensor_names"])

    features = np.vstack(feature_blocks)
    sensors = np.vstack(sensor_blocks)
    targets = np.vstack(target_blocks)
    mean = targets.mean(axis=0)
    centered = targets - mean
    u, s, vt = np.linalg.svd(centered, full_matrices=False)
    basis = vt[:rank].T
    reduced = centered @ basis
    return PODData(
        features=features,
        sensors=sensors,
        targets=reduced,
        basis=basis,
        mean=mean,
        singular_values=s,
        feature_names=feature_names,
        sensor_names=sensor_names,
    )


def _standardize(x: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    mean = x.mean(axis=0)
    std = x.std(axis=0)
    std[std < 1.0e-12] = 1.0
    return (x - mean) / std, mean, std


def train_reduced_pinn(
    dataset_dir: str | Path,
    output_dir: str | Path,
    rank: int = 8,
    epochs: int = 200,
    batch_size: int = 256,
    lr: float = 1.0e-3,
    physics_weight: float = 1.0e-4,
    seed: int = 20260624,
) -> Dict[str, float]:
    torch.manual_seed(seed)
    data = load_pod_dataset(dataset_dir, rank=rank)
    x = np.hstack([data.features, data.sensors])
    y = data.targets
    x_scaled, x_mean, x_std = _standardize(x)
    y_scaled, y_mean, y_std = _standardize(y)

    x_tensor = torch.tensor(x_scaled, dtype=torch.float32)
    y_tensor = torch.tensor(y_scaled, dtype=torch.float32)
    loader = DataLoader(TensorDataset(x_tensor, y_tensor), batch_size=batch_size, shuffle=True)
    model = ReducedBridgePINN(x_tensor.shape[1], rank)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    mse = nn.MSELoss()
    omega = torch.linspace(2.0 * np.pi * 0.8, 2.0 * np.pi * 5.0, rank)
    zeta = 0.01

    for _ in range(epochs):
        for xb, yb in loader:
            xb = xb.clone().detach().requires_grad_(True)
            pred = model(xb)
            loss_data = mse(pred, yb)
            # The first feature is standardized time. This residual is a reduced,
            # nondimensional oscillator prior; traffic forcing is absorbed by data.
            grads = []
            for mode in range(rank):
                grad_q = torch.autograd.grad(pred[:, mode].sum(), xb, create_graph=True)[0][:, 0]
                grad2_q = torch.autograd.grad(grad_q.sum(), xb, create_graph=True)[0][:, 0]
                residual = grad2_q + 2.0 * zeta * omega[mode] * grad_q + omega[mode] ** 2 * pred[:, mode]
                grads.append((residual**2).mean())
            loss_phys = torch.stack(grads).mean()
            loss = loss_data + physics_weight * loss_phys
            opt.zero_grad()
            loss.backward()
            opt.step()

    with torch.no_grad():
        pred = model(x_tensor)
        train_mse = float(mse(pred, y_tensor).item())
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "state_dict": model.state_dict(),
            "rank": rank,
            "x_mean": x_mean,
            "x_std": x_std,
            "y_mean": y_mean,
            "y_std": y_std,
            "basis": data.basis,
            "target_mean": data.mean,
            "feature_names": data.feature_names,
            "sensor_names": data.sensor_names,
        },
        output / "reduced_bridge_pinn.pt",
    )
    metrics = {
        "train_mse_reduced_scaled": train_mse,
        "n_samples": float(len(x_tensor)),
        "rank": float(rank),
        "energy_rank_fraction": float(np.sum(data.singular_values[:rank] ** 2) / np.sum(data.singular_values**2)),
    }
    (output / "training_metrics.json").write_text(__import__("json").dumps(metrics, indent=2), encoding="utf-8")
    return metrics
