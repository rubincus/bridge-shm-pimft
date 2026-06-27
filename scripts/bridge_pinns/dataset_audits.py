"""Dataset-level audits for paired intact--damaged bridge records."""

from __future__ import annotations

from pathlib import Path
import json
import shutil
from typing import Dict

import numpy as np
import pandas as pd


def _sensor_scale(baseline_sensors: np.ndarray) -> np.ndarray:
    spread = np.nanstd(baseline_sensors, axis=0)
    amplitude = np.nanmax(np.abs(baseline_sensors), axis=0)
    scale = np.maximum(spread, 0.05 * amplitude)
    scale = np.where(np.isfinite(scale) & (scale > 1.0e-12), scale, 1.0)
    return scale.astype(float)


def _stable_seed(record_id: str, base_seed: int) -> int:
    value = int(base_seed) & 0xFFFFFFFF
    for byte in record_id.encode("utf-8"):
        value = ((value * 16777619) ^ byte) & 0xFFFFFFFF
    return int(value)


def _add_measurement_noise(values: np.ndarray, snr_db: float, dropout_rate: float, rng: np.random.Generator) -> np.ndarray:
    noisy = np.array(values, dtype=float, copy=True)
    for j in range(noisy.shape[1]):
        clean = noisy[:, j]
        scale = np.nanstd(clean)
        if not np.isfinite(scale) or scale < 1.0e-12:
            scale = max(abs(float(np.nanmean(clean))), 1.0)
        noise_std = scale / (10.0 ** (float(snr_db) / 20.0))
        noisy[:, j] = clean + rng.normal(0.0, noise_std, size=clean.shape)
    if dropout_rate > 0.0:
        mask = rng.random(size=noisy.shape) < float(dropout_rate)
        noisy[mask] = np.nan
    return noisy


def make_noisy_baseline_reference_dataset(
    source_dir: str | Path,
    output_dir: str | Path,
    seed: int = 20260626,
) -> Dict[str, object]:
    """Copy a paired dataset and inject measurement noise into the intact reference.

    The damaged response is left unchanged. The structural intact displacement
    field remains the same target/reference field, while the measured intact
    sensor channels used in the paired feature vector are corrupted with the
    same SNR/dropout model specified in the manifest.
    """

    source = Path(source_dir)
    output = Path(output_dir)
    if output.exists():
        shutil.rmtree(output)
    output.mkdir(parents=True, exist_ok=True)

    manifest = pd.read_csv(source / "manifest.csv")
    noisy_rows = []
    for _, row in manifest.iterrows():
        src_npz = source / str(row["file"])
        dst_npz = output / str(row["file"])
        data = dict(np.load(src_npz, allow_pickle=True))
        clean_baseline = np.asarray(data.get("clean_baseline_sensors", data["baseline_sensors"]), dtype=float)
        rng = np.random.default_rng(_stable_seed(str(row["record_id"]), seed))
        noisy_baseline = _add_measurement_noise(
            clean_baseline,
            float(row["noise_snr_db"]),
            float(row["dropout_rate"]),
            rng,
        )
        data["clean_baseline_sensors"] = clean_baseline
        data["baseline_sensors"] = noisy_baseline
        data["sensor_delta"] = np.asarray(data["sensors"], dtype=float) - noisy_baseline
        data["sensor_scale"] = _sensor_scale(noisy_baseline)
        np.savez_compressed(dst_npz, **data)
        item = dict(row)
        item["baseline_reference_noisy"] = True
        noisy_rows.append(item)

    pd.DataFrame(noisy_rows).to_csv(output / "manifest.csv", index=False)
    metadata_path = source / "metadata.json"
    if metadata_path.exists():
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    else:
        metadata = {}
    metadata.update(
        {
            "baseline_reference_noisy": True,
            "source_dataset": str(source),
            "noise_replay_seed": int(seed),
            "audit": "intact reference sensor channels replayed with manifest SNR/dropout",
        }
    )
    (output / "metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    return {
        "source_dir": str(source),
        "output_dir": str(output),
        "n_records": int(len(manifest)),
        "seed": int(seed),
    }

