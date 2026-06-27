"""Stage-9 external dynamic-data assimilation check using the Z24 bridge.

This module is deliberately separate from the cable-stayed-bridge inverse
pipeline. Z24 is not a cable-stayed bridge, so the task is not cable-area or
prestress identification. The goal is narrower: test whether the PI-MF-T
workflow can process experimental acceleration data when the healthy reference
is a statistical bank of measured healthy records instead of a mathematically
controlled intact vector.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import json
import math
import time
import urllib.request
import zipfile
from typing import Dict, List, Sequence, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from sklearn.decomposition import PCA
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_recall_fscore_support, roc_auc_score
from sklearn.neighbors import NearestNeighbors


Z24_URLS = {
    "inputs.npy": "https://huggingface.co/datasets/thanglexuan/Z24-dataset-processed/resolve/main/inputs.npy?download=true",
    "labels.npy": "https://huggingface.co/datasets/thanglexuan/Z24-dataset-processed/resolve/main/labels.npy?download=true",
}

DEFAULT_METHODS = ("healthy_bank", "st_absolute", "pimft_lite")
METHOD_LABELS = {
    "healthy_bank": "Nearest healthy-reference bank",
    "st_absolute": "ST on sparse dynamic features",
    "pimft_lite": "PI-MF-T-lite with healthy-bank contrast and ROM branch",
}


@dataclass(frozen=True)
class Stage9Arrays:
    features: np.ndarray
    labels: np.ndarray
    scenario: np.ndarray
    setup: np.ndarray
    segment: np.ndarray
    feature_names: List[str]


def _torch_device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def _json_ready(obj):
    if isinstance(obj, dict):
        return {str(k): _json_ready(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_json_ready(v) for v in obj]
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating,)):
        return float(obj)
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    return obj


def _write_rows(path: Path, rows: Sequence[Dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    pd.DataFrame(rows).to_csv(path, index=False)


def _download_file(url: str, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".part")
    if tmp.exists():
        tmp.unlink()
    urllib.request.urlretrieve(url, tmp)
    tmp.replace(path)


def ensure_z24_processed_data(raw_dir: str | Path, download: bool = True) -> Dict[str, str]:
    raw = Path(raw_dir)
    raw.mkdir(parents=True, exist_ok=True)
    files: Dict[str, str] = {}
    for name, url in Z24_URLS.items():
        path = raw / name
        min_size = 900_000_000 if name == "inputs.npy" else 1_000
        if not path.exists() or path.stat().st_size < min_size:
            if not download:
                raise FileNotFoundError(f"Missing {path}; rerun with download=True or place the Z24 processed file there.")
            _download_file(url, path)
        files[name] = str(path)
    return files


def _feature_names(n_bands: int) -> List[str]:
    names = ["std", "rms", "maxabs", "crest"]
    names.extend([f"band_{i:02d}" for i in range(n_bands)])
    names.extend(["centroid", "bandwidth", "entropy", "dominant_freq"])
    return names


def _extract_batch_features(x: np.ndarray, n_bands: int = 12, eps: float = 1.0e-8) -> np.ndarray:
    x = np.asarray(x, dtype=np.float32)
    x = x - x.mean(axis=-1, keepdims=True)
    rms = np.sqrt(np.mean(x * x, axis=-1) + eps)
    std = np.std(x, axis=-1)
    maxabs = np.max(np.abs(x), axis=-1)
    crest = maxabs / (rms + eps)

    spec = np.fft.rfft(x, axis=-1)
    power = (spec.real * spec.real + spec.imag * spec.imag).astype(np.float32)
    power = power[..., 1:]
    total = power.sum(axis=-1, keepdims=True) + eps
    prob = power / total
    idx_groups = np.array_split(np.arange(power.shape[-1]), n_bands)
    band_energy = np.stack([power[..., idx].sum(axis=-1) for idx in idx_groups], axis=-1)
    band_frac = band_energy / (band_energy.sum(axis=-1, keepdims=True) + eps)

    freqs = np.linspace(0.0, 1.0, power.shape[-1], dtype=np.float32)
    centroid = np.sum(prob * freqs.reshape(1, 1, -1), axis=-1)
    bandwidth = np.sqrt(np.sum(prob * (freqs.reshape(1, 1, -1) - centroid[..., None]) ** 2, axis=-1) + eps)
    entropy = -np.sum(prob * np.log(prob + eps), axis=-1) / math.log(float(power.shape[-1]))
    dominant = freqs[np.argmax(power, axis=-1)]

    return np.concatenate(
        [
            std[..., None],
            rms[..., None],
            maxabs[..., None],
            crest[..., None],
            band_frac,
            centroid[..., None],
            bandwidth[..., None],
            entropy[..., None],
            dominant[..., None],
        ],
        axis=-1,
    ).astype(np.float32)


def extract_z24_dynamic_features(
    raw_dir: str | Path,
    feature_dir: str | Path,
    *,
    force: bool = False,
    batch_size: int = 24,
    n_bands: int = 12,
) -> Stage9Arrays:
    raw = Path(raw_dir)
    out = Path(feature_dir)
    out.mkdir(parents=True, exist_ok=True)
    feature_path = out / "z24_dynamic_features.npy"
    meta_path = out / "z24_metadata.csv"
    manifest_path = out / "z24_feature_manifest.json"

    if feature_path.exists() and meta_path.exists() and manifest_path.exists() and not force:
        features = np.load(feature_path)
        meta = pd.read_csv(meta_path)
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        return Stage9Arrays(
            features=features,
            labels=meta["label"].to_numpy(dtype=int),
            scenario=meta["scenario"].to_numpy(dtype=int),
            setup=meta["setup"].to_numpy(dtype=int),
            segment=meta["segment"].to_numpy(dtype=int),
            feature_names=list(manifest["feature_names"]),
        )

    inputs = np.load(raw / "inputs.npy", mmap_mode="r")
    labels = np.load(raw / "labels.npy").astype(int)
    if inputs.shape[0] != labels.shape[0]:
        raise ValueError(f"Input/label mismatch: {inputs.shape[0]} vs {labels.shape[0]}")

    n, n_sensors, _ = inputs.shape
    names = _feature_names(n_bands)
    features = np.empty((n, n_sensors, len(names)), dtype=np.float32)
    for start in range(0, n, batch_size):
        stop = min(start + batch_size, n)
        features[start:stop] = _extract_batch_features(inputs[start:stop], n_bands=n_bands)

    idx = np.arange(n)
    scenario = idx // 90
    rem = idx % 90
    setup = rem // 10
    segment = rem % 10
    meta = pd.DataFrame(
        {
            "sample_id": idx,
            "label": labels,
            "scenario": scenario,
            "setup": setup,
            "segment": segment,
            "is_damaged": labels > 0,
        }
    )
    np.save(feature_path, features)
    meta.to_csv(meta_path, index=False)
    manifest = {
        "source": "thanglexuan/Z24-dataset-processed",
        "raw_shape": list(inputs.shape),
        "feature_shape": list(features.shape),
        "feature_names": names,
        "n_bands": n_bands,
        "note": "Features are dynamic summaries of acceleration records; frequency axes are normalized because the processed data card does not expose a sampling rate.",
    }
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return Stage9Arrays(features=features, labels=labels, scenario=scenario, setup=setup, segment=segment, feature_names=names)


def _split_names(setup: np.ndarray, segment: np.ndarray, scheme: str = "setup_holdout") -> np.ndarray:
    names = np.empty(setup.shape[0], dtype=object)
    if scheme == "setup_holdout":
        names[np.isin(setup, [0, 1, 2, 3, 4, 5])] = "train"
        names[setup == 6] = "validation"
        names[setup == 7] = "test"
        names[setup == 8] = "held-out"
        return names
    if scheme == "segment_holdout":
        names[np.isin(segment, [0, 1, 2, 3, 4, 5])] = "train"
        names[segment == 6] = "validation"
        names[segment == 7] = "test"
        names[np.isin(segment, [8, 9])] = "held-out"
        return names
    raise ValueError(f"Unknown Z24 split scheme: {scheme}")


def _selected_sensors(n_sensors: int, stride: int) -> np.ndarray:
    idx = np.arange(0, n_sensors, stride, dtype=int)
    if idx[-1] != n_sensors - 1:
        idx = np.unique(np.r_[idx, n_sensors - 1])
    return idx


def _standardize_input(x: np.ndarray, train_idx: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    mean = x[train_idx].mean(axis=0, keepdims=True)
    std = x[train_idx].std(axis=0, keepdims=True)
    std[std < 1.0e-8] = 1.0
    return (x - mean) / std, mean, std


def _standardize_flat(x: np.ndarray, train_idx: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    mean = x[train_idx].mean(axis=0, keepdims=True)
    std = x[train_idx].std(axis=0, keepdims=True)
    std[std < 1.0e-8] = 1.0
    return (x - mean) / std, mean, std


def _prepare_learning_arrays(arrays: Stage9Arrays, *, sensor_stride: int, rank: int, split_scheme: str) -> Dict[str, object]:
    labels = arrays.labels.astype(int)
    split = _split_names(arrays.setup, arrays.segment, split_scheme)
    train_idx = np.where(split == "train")[0]
    selected = _selected_sensors(arrays.features.shape[1], sensor_stride)
    hidden = np.asarray([i for i in range(arrays.features.shape[1]) if i not in set(selected)], dtype=int)

    sparse = arrays.features[:, selected, :]
    sparse_scaled, sparse_mean, sparse_std = _standardize_input(sparse, train_idx)
    target = arrays.features.reshape(arrays.features.shape[0], -1)
    target_scaled, target_mean, target_std = _standardize_flat(target, train_idx)

    healthy_idx = train_idx[labels[train_idx] == 0]
    if healthy_idx.size < 5:
        raise ValueError("The Z24 healthy-reference bank has too few training records.")
    flat_sparse = sparse_scaled.reshape(sparse_scaled.shape[0], -1)
    nn_model = NearestNeighbors(n_neighbors=1)
    nn_model.fit(flat_sparse[healthy_idx])
    distances, nearest = nn_model.kneighbors(flat_sparse)
    ref_idx = healthy_idx[nearest[:, 0]]
    ref_sparse = sparse_scaled[ref_idx]
    ref_target = target_scaled[ref_idx]
    delta = sparse_scaled - ref_sparse
    contrast = np.concatenate([sparse_scaled, delta, np.abs(delta)], axis=-1).astype(np.float32)

    n_components = min(rank, target_scaled[train_idx].shape[0] - 1, target_scaled.shape[1])
    pca = PCA(n_components=n_components, random_state=0)
    q = pca.fit_transform(target_scaled)
    q_mean = q[train_idx].mean(axis=0, keepdims=True)
    q_std = q[train_idx].std(axis=0, keepdims=True)
    q_std[q_std < 1.0e-8] = 1.0
    q_scaled = (q - q_mean) / q_std

    hidden_feature_idx: List[int] = []
    n_feat = arrays.features.shape[2]
    for sensor in hidden:
        hidden_feature_idx.extend(range(sensor * n_feat, (sensor + 1) * n_feat))

    return {
        "labels": labels,
        "binary": (labels > 0).astype(int),
        "split": split,
        "split_scheme": split_scheme,
        "selected_sensors": selected,
        "hidden_sensors": hidden,
        "x_abs": sparse_scaled.astype(np.float32),
        "x_contrast": contrast.astype(np.float32),
        "target_scaled": target_scaled.astype(np.float32),
        "ref_target_scaled": ref_target.astype(np.float32),
        "ref_distance": distances[:, 0].astype(np.float32),
        "pca": pca,
        "q_scaled": q_scaled.astype(np.float32),
        "q_mean": q_mean.astype(np.float32),
        "q_std": q_std.astype(np.float32),
        "hidden_feature_idx": np.asarray(hidden_feature_idx, dtype=int),
        "target_mean": target_mean,
        "target_std": target_std,
        "sparse_mean": sparse_mean,
        "sparse_std": sparse_std,
    }


class Z24Transformer(nn.Module):
    def __init__(self, n_tokens: int, n_features: int, n_classes: int, n_modes: int, hidden: int = 96, heads: int = 4, dropout: float = 0.10) -> None:
        super().__init__()
        self.proj = nn.Linear(n_features, hidden)
        self.pos = nn.Parameter(torch.zeros(1, n_tokens, hidden))
        layer = nn.TransformerEncoderLayer(
            d_model=hidden,
            nhead=heads,
            dim_feedforward=2 * hidden,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
        )
        self.encoder = nn.TransformerEncoder(layer, num_layers=2)
        self.norm = nn.LayerNorm(hidden)
        self.binary = nn.Linear(hidden, 1)
        self.classes = nn.Linear(hidden, n_classes)
        self.q = nn.Linear(hidden, n_modes)

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        h = self.proj(x) + self.pos[:, : x.shape[1], :]
        h = self.encoder(h)
        h = self.norm(h.mean(dim=1))
        return self.binary(h).squeeze(-1), self.classes(h), self.q(h)


def _seed_list(n_runs: int, base_seed: int) -> List[int]:
    return [base_seed + 101 * i for i in range(n_runs)]


def _choose_threshold(y_true: np.ndarray, score: np.ndarray, target_fpr: float = 0.05) -> float:
    candidates = np.unique(np.quantile(score, np.linspace(0.02, 0.98, 97)))
    best = (0.0, float(candidates[0]) if candidates.size else 0.5, 1.0)
    for thr in candidates:
        pred = (score >= thr).astype(int)
        f1 = f1_score(y_true, pred, zero_division=0)
        healthy = y_true == 0
        fpr = float(np.mean(pred[healthy] == 1)) if np.any(healthy) else 0.0
        feasible = fpr <= target_fpr + 1.0e-12
        key = (1 if feasible else 0, f1, -fpr)
        best_key = (1 if best[2] <= target_fpr + 1.0e-12 else 0, best[0], -best[2])
        if key > best_key:
            best = (float(f1), float(thr), float(fpr))
    return best[1]


def _reconstruct_target(pred_q_scaled: np.ndarray, data: Dict[str, object]) -> np.ndarray:
    pca: PCA = data["pca"]  # type: ignore[assignment]
    q = pred_q_scaled * data["q_std"] + data["q_mean"]  # type: ignore[operator]
    return pca.inverse_transform(q)


def _evaluate_predictions(
    method: str,
    seed: int,
    data: Dict[str, object],
    binary_score: np.ndarray,
    class_score: np.ndarray,
    q_scaled_pred: np.ndarray | None,
    threshold: float,
    runtime_s: float,
) -> List[Dict[str, object]]:
    labels: np.ndarray = data["labels"]  # type: ignore[assignment]
    ybin: np.ndarray = data["binary"]  # type: ignore[assignment]
    split: np.ndarray = data["split"]  # type: ignore[assignment]
    target_scaled: np.ndarray = data["target_scaled"]  # type: ignore[assignment]
    ref_target: np.ndarray = data["ref_target_scaled"]  # type: ignore[assignment]
    hidden_idx: np.ndarray = data["hidden_feature_idx"]  # type: ignore[assignment]
    rows: List[Dict[str, object]] = []
    class_pred = np.argmax(class_score, axis=1)
    binary_pred = (binary_score >= threshold).astype(int)
    rec_scaled = _reconstruct_target(q_scaled_pred, data) if q_scaled_pred is not None else None

    for split_name in ["train", "validation", "test", "held-out"]:
        idx = np.where(split == split_name)[0]
        if idx.size == 0:
            continue
        precision, recall, binary_f1, _ = precision_recall_fscore_support(ybin[idx], binary_pred[idx], average="binary", zero_division=0)
        healthy = ybin[idx] == 0
        damaged = ybin[idx] == 1
        healthy_fpr = float(np.mean(binary_pred[idx][healthy] == 1)) if np.any(healthy) else float("nan")
        try:
            auc = float(roc_auc_score(ybin[idx], binary_score[idx])) if len(np.unique(ybin[idx])) == 2 else float("nan")
        except ValueError:
            auc = float("nan")
        scenario_acc = float(accuracy_score(labels[idx], class_pred[idx]))
        scenario_macro_f1 = float(f1_score(labels[idx], class_pred[idx], average="macro", zero_division=0))
        damage_macro_f1 = float(f1_score(labels[idx][damaged], class_pred[idx][damaged], average="macro", zero_division=0)) if np.any(damaged) else float("nan")
        ordinal_mae = float(np.mean(np.abs(class_pred[idx][damaged] - labels[idx][damaged]))) if np.any(damaged) else float("nan")
        ref_mae = float(np.mean(np.abs(ref_target[idx][:, hidden_idx] - target_scaled[idx][:, hidden_idx])))
        model_mae = float("nan")
        skill = float("nan")
        if rec_scaled is not None:
            model_mae = float(np.mean(np.abs(rec_scaled[idx][:, hidden_idx] - target_scaled[idx][:, hidden_idx])))
            skill = float(1.0 - model_mae / ref_mae) if ref_mae > 1.0e-12 else float("nan")
        elif method == "healthy_bank":
            model_mae = ref_mae
            skill = 0.0
        rows.append(
            {
                "method": method,
                "method_label": METHOD_LABELS[method],
                "seed": seed,
                "split": split_name,
                "n": int(idx.size),
                "runtime_s": runtime_s,
                "threshold": threshold,
                "binary_f1": float(binary_f1),
                "binary_precision": float(precision),
                "binary_recall": float(recall),
                "healthy_fpr": healthy_fpr,
                "roc_auc": auc,
                "scenario_accuracy": scenario_acc,
                "scenario_macro_f1": scenario_macro_f1,
                "damage_scenario_macro_f1": damage_macro_f1,
                "ordinal_label_mae": ordinal_mae,
                "hidden_sensor_feature_mae_z": model_mae,
                "healthy_reference_feature_mae_z": ref_mae,
                "reconstruction_skill_vs_healthy": skill,
            }
        )
    return rows


def _train_z24_model(
    method: str,
    data: Dict[str, object],
    *,
    seed: int,
    epochs: int,
    batch_size: int,
    lr: float,
    target_fpr: float,
) -> Tuple[List[Dict[str, object]], Dict[str, np.ndarray]]:
    torch.manual_seed(seed)
    np.random.seed(seed)
    device = _torch_device()
    split: np.ndarray = data["split"]  # type: ignore[assignment]
    train_idx = np.where(split == "train")[0]
    val_idx = np.where(split == "validation")[0]
    labels: np.ndarray = data["labels"]  # type: ignore[assignment]
    ybin: np.ndarray = data["binary"]  # type: ignore[assignment]
    x = data["x_contrast"] if method == "pimft_lite" else data["x_abs"]
    x = np.asarray(x, dtype=np.float32)
    q_scaled: np.ndarray = data["q_scaled"]  # type: ignore[assignment]

    model = Z24Transformer(
        n_tokens=x.shape[1],
        n_features=x.shape[2],
        n_classes=int(labels.max()) + 1,
        n_modes=q_scaled.shape[1],
    ).to(device)
    dataset = TensorDataset(
        torch.tensor(x[train_idx], dtype=torch.float32),
        torch.tensor(ybin[train_idx], dtype=torch.float32),
        torch.tensor(labels[train_idx], dtype=torch.long),
        torch.tensor(q_scaled[train_idx], dtype=torch.float32),
    )
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=True)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1.0e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(epochs, 1), eta_min=lr * 0.1)
    bce = nn.BCEWithLogitsLoss()
    ce = nn.CrossEntropyLoss()
    mse = nn.MSELoss()
    t0 = time.perf_counter()
    for _ in range(epochs):
        model.train()
        for xb, yb, yc, yq in loader:
            xb = xb.to(device)
            yb = yb.to(device)
            yc = yc.to(device)
            yq = yq.to(device)
            blogit, clogit, qpred = model(xb)
            loss = 0.75 * bce(blogit, yb) + ce(clogit, yc)
            if method == "pimft_lite":
                loss = loss + 0.35 * mse(qpred, yq)
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()
        sched.step()
    runtime = time.perf_counter() - t0

    model.eval()
    with torch.no_grad():
        blogit, clogit, qpred = model(torch.tensor(x, dtype=torch.float32, device=device))
    binary_score = torch.sigmoid(blogit).cpu().numpy()
    class_score = torch.softmax(clogit, dim=1).cpu().numpy()
    q_np = qpred.cpu().numpy() if method == "pimft_lite" else None
    threshold = _choose_threshold(ybin[val_idx], binary_score[val_idx], target_fpr=target_fpr)
    rows = _evaluate_predictions(method, seed, data, binary_score, class_score, q_np, threshold, runtime)
    predictions = {
        "binary_score": binary_score,
        "class_pred": np.argmax(class_score, axis=1),
        "class_score": class_score,
    }
    return rows, predictions


def _healthy_bank_rows(data: Dict[str, object], *, target_fpr: float) -> Tuple[List[Dict[str, object]], Dict[str, np.ndarray]]:
    split: np.ndarray = data["split"]  # type: ignore[assignment]
    ybin: np.ndarray = data["binary"]  # type: ignore[assignment]
    labels: np.ndarray = data["labels"]  # type: ignore[assignment]
    dist: np.ndarray = data["ref_distance"]  # type: ignore[assignment]
    val_idx = np.where(split == "validation")[0]
    threshold = _choose_threshold(ybin[val_idx], dist[val_idx], target_fpr=target_fpr)
    class_score = np.zeros((labels.shape[0], int(labels.max()) + 1), dtype=float)
    class_score[:, 0] = 1.0
    class_score[dist >= threshold, 0] = 0.0
    class_score[dist >= threshold, 1] = 1.0
    rows = _evaluate_predictions("healthy_bank", 0, data, dist, class_score, None, threshold, 0.0)
    return rows, {"binary_score": dist, "class_pred": np.argmax(class_score, axis=1), "class_score": class_score}


def _summary_stats(rows: Sequence[Dict[str, object]]) -> List[Dict[str, object]]:
    df = pd.DataFrame(rows)
    metrics = [
        "binary_f1",
        "healthy_fpr",
        "roc_auc",
        "scenario_accuracy",
        "scenario_macro_f1",
        "damage_scenario_macro_f1",
        "ordinal_label_mae",
        "hidden_sensor_feature_mae_z",
        "healthy_reference_feature_mae_z",
        "reconstruction_skill_vs_healthy",
        "runtime_s",
    ]
    out: List[Dict[str, object]] = []
    for (method, split), g in df.groupby(["method", "split"], sort=False):
        for metric in metrics:
            vals = pd.to_numeric(g[metric], errors="coerce").dropna().to_numpy(dtype=float)
            if vals.size == 0:
                continue
            std = float(np.std(vals, ddof=1)) if vals.size > 1 else 0.0
            ci = 1.96 * std / math.sqrt(vals.size) if vals.size > 1 else 0.0
            out.append(
                {
                    "method": method,
                    "method_label": METHOD_LABELS.get(str(method), str(method)),
                    "split": split,
                    "metric": metric,
                    "n_runs": int(vals.size),
                    "mean": float(np.mean(vals)),
                    "std": std,
                    "ci95_low": float(np.mean(vals) - ci),
                    "ci95_high": float(np.mean(vals) + ci),
                }
            )
    return out


def _paired_tests(rows: Sequence[Dict[str, object]]) -> List[Dict[str, object]]:
    df = pd.DataFrame(rows)
    out: List[Dict[str, object]] = []
    comparisons = [("pimft_lite", "st_absolute"), ("pimft_lite", "healthy_bank")]
    metrics = ["binary_f1", "scenario_macro_f1", "hidden_sensor_feature_mae_z", "reconstruction_skill_vs_healthy"]
    for split in ["test", "held-out"]:
        for a, b in comparisons:
            for metric in metrics:
                ga = df[(df["split"] == split) & (df["method"] == a)][["seed", metric]].copy()
                gb = df[(df["split"] == split) & (df["method"] == b)][["seed", metric]].copy()
                if b == "healthy_bank" and not ga.empty and gb.shape[0] == 1:
                    gb = pd.DataFrame({"seed": ga["seed"].to_numpy(), metric: float(gb[metric].iloc[0])})
                merged = ga.merge(gb, on="seed", suffixes=("_a", "_b"))
                vals_a = pd.to_numeric(merged[f"{metric}_a"], errors="coerce")
                vals_b = pd.to_numeric(merged[f"{metric}_b"], errors="coerce")
                mask = vals_a.notna() & vals_b.notna()
                if mask.sum() < 2:
                    continue
                diff = (vals_a[mask] - vals_b[mask]).to_numpy(dtype=float)
                try:
                    from scipy import stats

                    p_t = float(stats.ttest_rel(vals_a[mask], vals_b[mask], nan_policy="omit").pvalue)
                    p_w = float(stats.wilcoxon(diff).pvalue) if np.any(np.abs(diff) > 1.0e-12) else 1.0
                except Exception:
                    p_t = float("nan")
                    p_w = float("nan")
                out.append(
                    {
                        "method_a": a,
                        "method_b": b,
                        "split": split,
                        "metric": metric,
                        "n": int(mask.sum()),
                        "mean_a": float(np.mean(vals_a[mask])),
                        "mean_b": float(np.mean(vals_b[mask])),
                        "mean_diff_a_minus_b": float(np.mean(diff)),
                        "paired_t_p": p_t,
                        "wilcoxon_p": p_w,
                        "cohens_dz": float(np.mean(diff) / np.std(diff, ddof=1)) if np.std(diff, ddof=1) > 1.0e-12 else float("nan"),
                    }
                )
    return out


def _make_figures(output: Path, rows: Sequence[Dict[str, object]], labels: np.ndarray, split: np.ndarray, pred_heldout: np.ndarray) -> Dict[str, str]:
    figures = output / "figures"
    figures.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(rows)
    fig_paths: Dict[str, str] = {}

    held = df[df["split"] == "held-out"]
    pivot = held.groupby("method", sort=False)[["binary_f1", "healthy_fpr", "scenario_macro_f1"]].mean()
    fig, ax = plt.subplots(figsize=(7.0, 3.6))
    x = np.arange(len(pivot))
    width = 0.25
    ax.bar(x - width, pivot["binary_f1"], width, label="damage F1")
    ax.bar(x, pivot["scenario_macro_f1"], width, label="scenario macro F1")
    ax.bar(x + width, pivot["healthy_fpr"], width, label="healthy FPR")
    ax.set_xticks(x)
    ax.set_xticklabels([METHOD_LABELS[m].replace(" with ", "\nwith ") for m in pivot.index], rotation=0, fontsize=8)
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("held-out score")
    ax.legend(frameon=False, ncol=3, fontsize=8)
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    path = figures / "fig_stage9_z24_detection.png"
    fig.savefig(path, dpi=240)
    plt.close(fig)
    fig_paths["detection"] = str(path)

    rec = held[held["method"].isin(["healthy_bank", "pimft_lite"])]
    fig, ax = plt.subplots(figsize=(5.6, 3.4))
    means = rec.groupby("method", sort=False)[["hidden_sensor_feature_mae_z"]].mean()
    labels_plot = ["healthy bank", "PI-MF-T-lite"]
    vals = [float(means.loc[m, "hidden_sensor_feature_mae_z"]) if m in means.index else np.nan for m in ["healthy_bank", "pimft_lite"]]
    ax.bar(labels_plot, vals, color=["#64748B", "#2563EB"])
    ax.set_ylabel("hidden-sensor dynamic-feature MAE (z)")
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    path = figures / "fig_stage9_z24_reconstruction.png"
    fig.savefig(path, dpi=240)
    plt.close(fig)
    fig_paths["reconstruction"] = str(path)

    held_idx = np.arange(labels.shape[0])[split == "held-out"]
    cm = confusion_matrix(labels[held_idx], pred_heldout[held_idx], labels=np.arange(int(labels.max()) + 1))
    fig, ax = plt.subplots(figsize=(6.2, 5.5))
    im = ax.imshow(cm, cmap="Blues")
    ax.set_title("PI-MF-T-lite held-out scenario confusion")
    ax.set_xlabel("predicted scenario")
    ax.set_ylabel("true scenario")
    ax.set_xticks(np.arange(cm.shape[0]))
    ax.set_yticks(np.arange(cm.shape[0]))
    ax.tick_params(labelsize=6)
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    fig.tight_layout()
    path = figures / "fig_stage9_z24_confusion.png"
    fig.savefig(path, dpi=240)
    plt.close(fig)
    fig_paths["confusion"] = str(path)
    return fig_paths


def _write_report(output: Path, summary: Dict[str, object]) -> Path:
    report = output / "reporte_etapa_9_z24_validacion_experimental.md"
    stats = pd.read_csv(output / "stage9_summary_stats.csv")

    def metric(method: str, split: str, name: str) -> float:
        row = stats[(stats["method"] == method) & (stats["split"] == split) & (stats["metric"] == name)]
        return float(row["mean"].iloc[0]) if not row.empty else float("nan")

    lines = [
        "# Etapa 9 - Validacion experimental externa con Z24",
        "",
        "## Proposito",
        "",
        "Este ejercicio no valida directamente perdida de area de cables ni perdida de pretensado, porque Z24 no es un puente atirantado. La prueba evalua una pregunta mas acotada: si el flujo PI-MF-T puede asimilar datos experimentales dinamicos con ruido real cuando la referencia sana no es un vector intacto matematicamente controlado.",
        "",
        "## Datos",
        "",
        "- Fuente: `thanglexuan/Z24-dataset-processed` en HuggingFace, derivado del benchmark Z24 de KU Leuven.",
        "- Forma procesada: 1530 registros, 27 acelerometros, 6000 muestras temporales por registro.",
        "- Etiquetas: 17 escenarios balanceados con 90 segmentos por escenario.",
        f"- Particion: `{summary['split_scheme']}`.",
        "- Entrada del modelo: sensores escasos seleccionados cada `sensor_stride`; los sensores restantes se usan para evaluar reconstruccion no medida.",
        "",
        "## Diseno experimental",
        "",
        "La referencia sana se define como un banco estadistico formado solo por registros sanos de entrenamiento. Para cada registro se busca el vecino sano mas cercano en el espacio de features dinamicas de sensores escasos. La rama PI-MF-T-lite recibe features absolutas y diferencias respecto de esa referencia sana medida; una rama ROM reconstruye features dinamicas de sensores no medidos mediante coordenadas PCA.",
        "",
        "## Resultados principales",
        "",
        f"- Held-out damage F1, healthy bank: {metric('healthy_bank', 'held-out', 'binary_f1'):.3f}.",
        f"- Held-out damage F1, ST absoluto: {metric('st_absolute', 'held-out', 'binary_f1'):.3f}.",
        f"- Held-out damage F1, PI-MF-T-lite: {metric('pimft_lite', 'held-out', 'binary_f1'):.3f}.",
        f"- Held-out healthy FPR, PI-MF-T-lite: {metric('pimft_lite', 'held-out', 'healthy_fpr'):.3f}.",
        f"- Held-out scenario macro F1, PI-MF-T-lite: {metric('pimft_lite', 'held-out', 'scenario_macro_f1'):.3f}.",
        f"- Held-out hidden-sensor feature MAE, healthy reference: {metric('healthy_bank', 'held-out', 'healthy_reference_feature_mae_z'):.3f} z.",
        f"- Held-out hidden-sensor feature MAE, PI-MF-T-lite: {metric('pimft_lite', 'held-out', 'hidden_sensor_feature_mae_z'):.3f} z.",
        f"- Held-out reconstruction skill vs healthy reference: {metric('pimft_lite', 'held-out', 'reconstruction_skill_vs_healthy'):.3f}.",
        "",
        "## Lectura para el articulo",
        "",
        "Si el desempeno se mantiene con FPR bajo y skill positivo frente al banco sano, el resultado es util como validacion externa de asimilacion dinamica. La redaccion debe evitar afirmar identificacion fisica de parametros del puente atirantado en Z24; la contribucion defendible es que el flujo acepta ruido experimental, referencias sanas no exactas y cambios de setup.",
        "",
        "## Archivos",
        "",
        "- `stage9_runs.csv`: metricas por corrida, metodo y split.",
        "- `stage9_summary_stats.csv`: medias e intervalos por metodo.",
        "- `stage9_paired_tests.csv`: pruebas pareadas.",
        "- `figures/`: graficos para revision del articulo.",
    ]
    report.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return report


def run_stage9_z24_experimental_validation(
    output_dir: str | Path,
    *,
    raw_dir: str | Path | None = None,
    feature_dir: str | Path | None = None,
    methods: Sequence[str] = DEFAULT_METHODS,
    n_runs: int = 10,
    base_seed: int = 20260624,
    epochs: int = 80,
    batch_size: int = 64,
    lr: float = 4.0e-4,
    rank: int = 24,
    sensor_stride: int = 3,
    target_fpr: float = 0.05,
    split_scheme: str = "setup_holdout",
    download: bool = True,
    force_features: bool = False,
) -> Dict[str, object]:
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    raw = Path(raw_dir) if raw_dir is not None else output / "raw"
    feats = Path(feature_dir) if feature_dir is not None else output / "features"
    ensure_z24_processed_data(raw, download=download)
    arrays = extract_z24_dynamic_features(raw, feats, force=force_features)
    data = _prepare_learning_arrays(arrays, sensor_stride=sensor_stride, rank=rank, split_scheme=split_scheme)

    rows: List[Dict[str, object]] = []
    predictions: Dict[str, Dict[str, np.ndarray]] = {}
    selected_methods = tuple(methods)
    if "healthy_bank" in selected_methods:
        bank_rows, pred = _healthy_bank_rows(data, target_fpr=target_fpr)
        rows.extend(bank_rows)
        predictions["healthy_bank"] = pred

    for seed in _seed_list(n_runs, base_seed):
        for method in selected_methods:
            if method == "healthy_bank":
                continue
            if method not in {"st_absolute", "pimft_lite"}:
                raise ValueError(f"Unknown Stage-9 method: {method}")
            method_rows, pred = _train_z24_model(
                method,
                data,
                seed=seed,
                epochs=epochs,
                batch_size=batch_size,
                lr=lr,
                target_fpr=target_fpr,
            )
            rows.extend(method_rows)
            predictions[f"{method}_{seed}"] = pred

    stats_rows = _summary_stats(rows)
    paired_rows = _paired_tests(rows)
    _write_rows(output / "stage9_runs.csv", rows)
    _write_rows(output / "stage9_summary_stats.csv", stats_rows)
    _write_rows(output / "stage9_paired_tests.csv", paired_rows)

    last_pimft_key = sorted([k for k in predictions if k.startswith("pimft_lite_")])[-1] if any(k.startswith("pimft_lite_") for k in predictions) else ""
    pred_for_fig = predictions[last_pimft_key]["class_pred"] if last_pimft_key else np.zeros_like(arrays.labels)
    figures = _make_figures(output, rows, arrays.labels, data["split"], pred_for_fig)  # type: ignore[arg-type]

    split_counts = pd.DataFrame({"split": data["split"], "label": data["labels"]}).groupby(["split", "label"]).size().reset_index(name="n")
    split_counts.to_csv(output / "stage9_split_counts.csv", index=False)
    summary = {
        "output_dir": str(output),
        "raw_dir": str(raw),
        "feature_dir": str(feats),
        "methods": list(selected_methods),
        "n_runs": n_runs,
        "base_seed": base_seed,
        "epochs": epochs,
        "batch_size": batch_size,
        "lr": lr,
        "rank": rank,
        "sensor_stride": sensor_stride,
        "target_fpr": target_fpr,
        "split_scheme": split_scheme,
        "selected_sensors": data["selected_sensors"],
        "hidden_sensors": data["hidden_sensors"],
        "device": str(_torch_device()),
        "stats_csv": str(output / "stage9_summary_stats.csv"),
        "runs_csv": str(output / "stage9_runs.csv"),
        "paired_tests_csv": str(output / "stage9_paired_tests.csv"),
        "split_counts_csv": str(output / "stage9_split_counts.csv"),
        "figures": figures,
    }
    (output / "stage9_summary.json").write_text(json.dumps(_json_ready(summary), indent=2), encoding="utf-8")
    report = _write_report(output, summary)
    summary["report"] = str(report)
    return _json_ready(summary)


def package_stage9_z24(output_dir: str | Path, package_dir: str | Path) -> Dict[str, str]:
    output = Path(output_dir)
    package = Path(package_dir)
    package.mkdir(parents=True, exist_ok=True)
    zip_path = package / "paquete_etapa_9_z24_validacion_experimental.zip"
    files = [
        output / "stage9_summary.json",
        output / "stage9_runs.csv",
        output / "stage9_summary_stats.csv",
        output / "stage9_paired_tests.csv",
        output / "stage9_split_counts.csv",
        output / "reporte_etapa_9_z24_validacion_experimental.md",
    ]
    files.extend((output / "figures").glob("*.png"))
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for path in files:
            if path.exists():
                zf.write(path, path.relative_to(output))
    return {"package_zip": str(zip_path)}
