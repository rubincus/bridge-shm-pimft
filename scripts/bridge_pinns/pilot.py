"""Controlled Stage-3 pilot campaign.

This module builds a small but complete scenario-wise experiment:
balanced D0-D7 dataset, sparse noisy sensors, train/validation/test/blind
splits, reduced virtual-sensing model and a first damage-severity baseline.
"""

from __future__ import annotations

from dataclasses import asdict, replace
from pathlib import Path
import csv
import json
import shutil
import zipfile
from typing import Dict, Iterable, List, Sequence, Tuple

import numpy as np
import pandas as pd
import torch
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import accuracy_score, mean_absolute_error, mean_squared_error
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from .config import Scenario, default_config, default_sensor_layout
from .rom_pinn import ReducedBridgePINN, _scenario_features, _standardize
from .scenarios import sample_scenarios, write_dataset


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


def _class_from_id(scenario_id: str) -> str:
    return scenario_id.split("_", 1)[0]


def _damage_dict(row: pd.Series) -> Dict[str, object]:
    value = row.get("damage", "{}")
    if isinstance(value, str):
        return json.loads(value)
    return dict(value)


def _damage_severity(damage: Dict[str, object]) -> float:
    severities: List[float] = []
    for key in ("cable_area_loss", "cable_prestress_loss", "deck_stiffness_loss", "pylon_stiffness_loss"):
        data = damage.get(key, {}) or {}
        if isinstance(data, dict):
            severities.extend(float(v) for v in data.values())
    bearing_scale = float(damage.get("bearing_stiffness_scale", 1.0) or 1.0)
    severities.append(max(0.0, 1.0 - bearing_scale))
    return float(max(severities) if severities else 0.0)


def _balanced_pilot_scenarios(n_scenarios: int, seed: int) -> List[Scenario]:
    if n_scenarios % 8 != 0:
        raise ValueError("n_scenarios must be a multiple of 8 to keep D0-D7 balanced.")
    if n_scenarios < 32:
        raise ValueError("n_scenarios must be at least 32 to create train/validation/test/blind splits per class.")
    scenarios = sample_scenarios(n_scenarios, seed=seed)
    balanced: List[Scenario] = []
    for i, scenario in enumerate(scenarios):
        balanced.append(replace(scenario, lane=LANES[i % len(LANES)]))
    return balanced


def _scenario_splits(manifest: pd.DataFrame) -> pd.DataFrame:
    rows: List[Dict[str, object]] = []
    for cls in sorted({_class_from_id(s) for s in manifest["scenario_id"]}):
        cls_rows = manifest[manifest["scenario_id"].str.startswith(f"{cls}_")].sort_values("scenario_id")
        count = len(cls_rows)
        n_blind = max(1, round(0.125 * count))
        n_val = max(1, round(0.125 * count))
        n_test = max(1, round(0.25 * count))
        n_train = count - n_blind - n_val - n_test
        if n_train < 1:
            raise ValueError(f"Not enough scenarios in class {cls} for scenario-wise split.")
        split_labels = ["train"] * n_train + ["validation"] * n_val + ["test"] * n_test + ["blind"] * n_blind
        for (_, row), split in zip(cls_rows.iterrows(), split_labels):
            rows.append({"scenario_id": row["scenario_id"], "damage_class": cls, "split": split})
    return pd.DataFrame(rows).sort_values(["split", "damage_class", "scenario_id"]).reset_index(drop=True)


def _split_summary(splits: pd.DataFrame) -> pd.DataFrame:
    grouped = splits.groupby(["split", "damage_class"]).size().reset_index(name="n")
    return grouped.sort_values(["split", "damage_class"]).reset_index(drop=True)


def _load_samples(dataset_dir: Path, manifest: pd.DataFrame, scenario_ids: Iterable[str]) -> Tuple[np.ndarray, np.ndarray, np.ndarray, List[str], List[str], List[str]]:
    selected = manifest[manifest["scenario_id"].isin(set(scenario_ids))].copy()
    feature_blocks = []
    sensor_blocks = []
    target_blocks = []
    scenario_index: List[str] = []
    feature_names: List[str] = []
    sensor_names: List[str] = []
    for _, row in selected.iterrows():
        npz = np.load(dataset_dir / row["file"], allow_pickle=True)
        features, feature_names = _scenario_features(row, npz["time"], npz["vehicle_front_x"])
        sensors = np.nan_to_num(npz["sensors"].astype(float), nan=0.0)
        target = npz["deck_uz"].astype(float)
        feature_blocks.append(features)
        sensor_blocks.append(sensors)
        target_blocks.append(target)
        scenario_index.extend([str(row["scenario_id"])] * len(target))
        if not sensor_names:
            sensor_names = [str(x) for x in npz["sensor_names"]]
    return (
        np.vstack(feature_blocks),
        np.vstack(sensor_blocks),
        np.vstack(target_blocks),
        scenario_index,
        feature_names,
        sensor_names,
    )


def _train_reconstruction_model(
    dataset_dir: Path,
    manifest: pd.DataFrame,
    splits: pd.DataFrame,
    output_dir: Path,
    rank: int,
    epochs: int,
    batch_size: int,
    lr: float,
    physics_weight: float,
    seed: int,
) -> Dict[str, object]:
    torch.manual_seed(seed)
    np.random.seed(seed)
    output_dir.mkdir(parents=True, exist_ok=True)

    train_ids = splits.loc[splits["split"] == "train", "scenario_id"].tolist()
    train_features, train_sensors, train_targets_full, _, feature_names, sensor_names = _load_samples(
        dataset_dir, manifest, train_ids
    )
    x_train = np.hstack([train_features, train_sensors])
    target_mean = train_targets_full.mean(axis=0)
    centered = train_targets_full - target_mean
    _, singular_values, vt = np.linalg.svd(centered, full_matrices=False)
    basis = vt[:rank].T
    y_train = centered @ basis
    x_scaled, x_mean, x_std = _standardize(x_train)
    y_scaled, y_mean, y_std = _standardize(y_train)

    model = ReducedBridgePINN(x_scaled.shape[1], rank)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    mse = nn.MSELoss()
    x_tensor = torch.tensor(x_scaled, dtype=torch.float32)
    y_tensor = torch.tensor(y_scaled, dtype=torch.float32)
    loader = DataLoader(TensorDataset(x_tensor, y_tensor), batch_size=batch_size, shuffle=True)
    omega = torch.linspace(2.0 * np.pi * 0.8, 2.0 * np.pi * 5.0, rank)
    zeta = 0.01

    for _ in range(epochs):
        for xb, yb in loader:
            xb = xb.clone().detach().requires_grad_(True)
            pred = model(xb)
            loss_data = mse(pred, yb)
            residual_terms = []
            for mode in range(rank):
                grad_q = torch.autograd.grad(pred[:, mode].sum(), xb, create_graph=True)[0][:, 0]
                grad2_q = torch.autograd.grad(grad_q.sum(), xb, create_graph=True)[0][:, 0]
                residual = grad2_q + 2.0 * zeta * omega[mode] * grad_q + omega[mode] ** 2 * pred[:, mode]
                residual_terms.append((residual**2).mean())
            loss = loss_data + physics_weight * torch.stack(residual_terms).mean()
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

    checkpoint = {
        "state_dict": model.state_dict(),
        "rank": rank,
        "x_mean": x_mean,
        "x_std": x_std,
        "y_mean": y_mean,
        "y_std": y_std,
        "basis": basis,
        "target_mean": target_mean,
        "singular_values": singular_values,
        "feature_names": feature_names,
        "sensor_names": sensor_names,
    }
    torch.save(checkpoint, output_dir / "reconstruction_rom_pinn.pt")
    return {
        "model": model,
        "checkpoint": checkpoint,
        "energy_rank_fraction": float(np.sum(singular_values[:rank] ** 2) / np.sum(singular_values**2)),
        "n_train_samples": int(len(x_scaled)),
    }


def _predict_reconstruction(model: ReducedBridgePINN, checkpoint: Dict[str, object], x: np.ndarray) -> np.ndarray:
    x_scaled = (x - checkpoint["x_mean"]) / checkpoint["x_std"]
    with torch.no_grad():
        pred_scaled = model(torch.tensor(x_scaled, dtype=torch.float32)).numpy()
    y = pred_scaled * checkpoint["y_std"] + checkpoint["y_mean"]
    return y @ checkpoint["basis"].T + checkpoint["target_mean"]


def _evaluate_reconstruction(
    dataset_dir: Path,
    manifest: pd.DataFrame,
    splits: pd.DataFrame,
    model_info: Dict[str, object],
    metrics_dir: Path,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    model = model_info["model"]
    checkpoint = model_info["checkpoint"]
    rows = []
    scenario_rows = []
    for split in SPLIT_ORDER:
        ids = splits.loc[splits["split"] == split, "scenario_id"].tolist()
        features, sensors, targets, scenario_index, _, _ = _load_samples(dataset_dir, manifest, ids)
        x = np.hstack([features, sensors])
        pred = _predict_reconstruction(model, checkpoint, x)
        error = pred - targets
        rows.append(
            {
                "split": split,
                "n_scenarios": len(ids),
                "n_samples": len(targets),
                "deck_mae_m": float(np.mean(np.abs(error))),
                "deck_rmse_m": float(np.sqrt(np.mean(error**2))),
                "deck_max_abs_error_m": float(np.max(np.abs(error))),
                "deck_mae_mm": float(1000.0 * np.mean(np.abs(error))),
                "deck_rmse_mm": float(1000.0 * np.sqrt(np.mean(error**2))),
            }
        )
        for scenario_id in sorted(set(scenario_index)):
            idx = np.array([sid == scenario_id for sid in scenario_index])
            err_s = error[idx]
            scenario_rows.append(
                {
                    "scenario_id": scenario_id,
                    "split": split,
                    "deck_mae_m": float(np.mean(np.abs(err_s))),
                    "deck_rmse_m": float(np.sqrt(np.mean(err_s**2))),
                    "deck_max_abs_error_m": float(np.max(np.abs(err_s))),
                }
            )
    summary = pd.DataFrame(rows)
    by_scenario = pd.DataFrame(scenario_rows)
    summary.to_csv(metrics_dir / "reconstruction_metrics.csv", index=False)
    by_scenario.to_csv(metrics_dir / "reconstruction_by_scenario.csv", index=False)
    return summary, by_scenario


def _damage_features_for_scenario(dataset_dir: Path, row: pd.Series) -> np.ndarray:
    npz = np.load(dataset_dir / row["file"], allow_pickle=True)
    sensors = np.nan_to_num(npz["sensors"].astype(float), nan=0.0)
    sensor_stats = []
    for j in range(sensors.shape[1]):
        channel = sensors[:, j]
        sensor_stats.extend(
            [
                float(np.mean(channel)),
                float(np.std(channel)),
                float(np.min(channel)),
                float(np.max(channel)),
                float(np.ptp(channel)),
                float(channel[-1] - channel[0]),
            ]
        )
    lane_code = {"left": -1.0, "center": 0.0, "right": 1.0}.get(str(row["lane"]), 0.0)
    scenario_features = [
        float(row["speed_mps"]),
        float(row["load_scale"]),
        lane_code,
        float(row["temperature_uniform_c"]),
        float(row["deck_gradient_c"]),
        float(row["cable_temperature_c"]),
        float(row["damping_ratio"]),
        float(row["noise_snr_db"]),
        float(row["dropout_rate"]),
    ]
    return np.array(scenario_features + sensor_stats, dtype=float)


def _damage_table(dataset_dir: Path, manifest: pd.DataFrame, splits: pd.DataFrame) -> pd.DataFrame:
    split_map = dict(zip(splits["scenario_id"], splits["split"]))
    rows = []
    for _, row in manifest.iterrows():
        damage = _damage_dict(row)
        severity = _damage_severity(damage)
        rows.append(
            {
                "scenario_id": row["scenario_id"],
                "damage_class": _class_from_id(str(row["scenario_id"])),
                "split": split_map[str(row["scenario_id"])],
                "damage_present": int(severity > 1.0e-12),
                "damage_severity": severity,
                "features": _damage_features_for_scenario(dataset_dir, row),
            }
        )
    return pd.DataFrame(rows)


def _evaluate_damage_baseline(
    dataset_dir: Path,
    manifest: pd.DataFrame,
    splits: pd.DataFrame,
    metrics_dir: Path,
    seed: int,
    threshold: float = 0.05,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    table = _damage_table(dataset_dir, manifest, splits)
    x_train = np.vstack(table.loc[table["split"] == "train", "features"].to_numpy())
    y_train = table.loc[table["split"] == "train", "damage_severity"].to_numpy(dtype=float)
    model = RandomForestRegressor(n_estimators=200, min_samples_leaf=2, random_state=seed)
    model.fit(x_train, y_train)
    train_table = table[table["split"] == "train"].copy()
    train_pred = np.maximum(0.0, model.predict(x_train))
    train_d0 = train_table["damage_class"].to_numpy() == "D0"
    if np.any(train_d0):
        detection_threshold = max(threshold, float(np.max(train_pred[train_d0])) + 1.0e-6)
    else:
        detection_threshold = threshold

    pred_rows = []
    summary_rows = []
    for split in SPLIT_ORDER:
        part = table[table["split"] == split].copy()
        x = np.vstack(part["features"].to_numpy())
        y = part["damage_severity"].to_numpy(dtype=float)
        pred = np.maximum(0.0, model.predict(x))
        truth_bin = y >= threshold
        pred_bin = pred >= detection_threshold
        d0 = part["damage_class"].to_numpy() == "D0"
        damaged = ~d0
        false_positive_rate = float(np.mean(pred_bin[d0])) if np.any(d0) else float("nan")
        true_positive_rate = float(np.mean(pred_bin[damaged])) if np.any(damaged) else float("nan")
        summary_rows.append(
            {
                "split": split,
                "n_scenarios": int(len(part)),
                "damage_severity_mae": float(mean_absolute_error(y, pred)),
                "damage_severity_rmse": float(np.sqrt(mean_squared_error(y, pred))),
                "damage_binary_accuracy": float(accuracy_score(truth_bin, pred_bin)),
                "false_positive_rate_D0": false_positive_rate,
                "true_positive_rate_damaged": true_positive_rate,
                "label_threshold": threshold,
                "detection_threshold": detection_threshold,
            }
        )
        for (_, row), pred_value, pred_label in zip(part.iterrows(), pred, pred_bin):
            pred_rows.append(
                {
                    "scenario_id": row["scenario_id"],
                    "split": split,
                    "damage_class": row["damage_class"],
                    "damage_present": int(row["damage_present"]),
                    "true_damage_severity": float(row["damage_severity"]),
                    "pred_damage_severity": float(pred_value),
                    "pred_damage_present": int(pred_label),
                    "abs_error": float(abs(pred_value - float(row["damage_severity"]))),
                }
            )
    summary = pd.DataFrame(summary_rows)
    predictions = pd.DataFrame(pred_rows)
    summary.to_csv(metrics_dir / "damage_metrics.csv", index=False)
    predictions.to_csv(metrics_dir / "damage_predictions.csv", index=False)
    return summary, predictions


def _write_pilot_report(
    output_dir: Path,
    n_scenarios: int,
    n_steps: int,
    seed: int,
    reconstruction: pd.DataFrame,
    damage: pd.DataFrame,
    split_summary: pd.DataFrame,
    model_info: Dict[str, object],
) -> Path:
    lines = [
        "# Reporte Etapa 3: Piloto Experimental Controlado",
        "",
        f"Fecha tecnica: 2026-06-25",
        "",
        "## Configuracion",
        "",
        f"- Escenarios: `{n_scenarios}`",
        f"- Posiciones de vehiculo por escenario: `{n_steps}`",
        f"- Semilla: `{seed}`",
        "- Clases: `D0-D7` balanceadas",
        "- Carriles: `left`, `center`, `right`",
        "- Ruido/dropout: activado",
        "- Sensores: layout escaso por defecto",
        f"- Energia POD retenida: `{model_info['energy_rank_fraction']:.6f}`",
        "",
        "## Splits por escenario",
        "",
        "| Split | D0 | D1 | D2 | D3 | D4 | D5 | D6 | D7 | Total |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    pivot = split_summary.pivot(index="split", columns="damage_class", values="n").fillna(0).astype(int)
    for split in SPLIT_ORDER:
        values = [int(pivot.loc[split, cls]) if cls in pivot.columns and split in pivot.index else 0 for cls in [f"D{i}" for i in range(8)]]
        lines.append(f"| {split} | " + " | ".join(str(v) for v in values) + f" | {sum(values)} |")

    lines.extend(
        [
            "",
            "## Primera tabla de metricas",
            "",
            "| Split | Recon MAE mm | Recon RMSE mm | Dano MAE % | Dano RMSE % | FPR D0 | TPR danados |",
            "|---|---:|---:|---:|---:|---:|---:|",
        ]
    )
    rec_map = reconstruction.set_index("split")
    dmg_map = damage.set_index("split")
    for split in SPLIT_ORDER:
        lines.append(
            "| {split} | {mae:.3f} | {rmse:.3f} | {dmae:.2f} | {drmse:.2f} | {fpr:.3f} | {tpr:.3f} |".format(
                split=split,
                mae=float(rec_map.loc[split, "deck_mae_mm"]),
                rmse=float(rec_map.loc[split, "deck_rmse_mm"]),
                dmae=100.0 * float(dmg_map.loc[split, "damage_severity_mae"]),
                drmse=100.0 * float(dmg_map.loc[split, "damage_severity_rmse"]),
                fpr=float(dmg_map.loc[split, "false_positive_rate_D0"]),
                tpr=float(dmg_map.loc[split, "true_positive_rate_damaged"]),
            )
        )

    threshold = float(damage["detection_threshold"].iloc[0]) if "detection_threshold" in damage else float("nan")
    lines.extend(
        [
            "",
            "## Interpretacion inicial",
            "",
            "La reconstruccion de desplazamientos del tablero es estable para un piloto MF.",
            "El baseline de dano es deliberadamente simple y muestra una limitacion importante:",
            "la tasa de falsos positivos en D0 fuera de entrenamiento permanece alta.",
            "",
            f"El umbral de deteccion se calibro solo con D0 de entrenamiento: `{threshold:.6f}`.",
            "Cuando los D0 de validacion/test/blind quedan por encima de ese umbral,",
            "el resultado indica confusion entre variabilidad ambiental/carga y dano.",
            "Esto no cierra la identificacion inversa; define una linea base que la PINN fisica debe superar.",
            "",
            "## Archivos",
            "",
            "- `dataset/manifest.csv`",
            "- `splits/scenario_splits.csv`",
            "- `splits/split_summary.csv`",
            "- `metrics/reconstruction_metrics.csv`",
            "- `metrics/reconstruction_by_scenario.csv`",
            "- `metrics/damage_metrics.csv`",
            "- `metrics/damage_predictions.csv`",
            "- `model/reconstruction_rom_pinn.pt`",
            "",
            "## Nota tecnica",
            "",
            "Este es un piloto MF controlado. Las metricas son una primera linea base; "
            "no reemplazan la PINN inversa completa ni la validacion HF/experimental.",
            "",
        ]
    )
    report = output_dir / "reporte_etapa_3_piloto_experimental_controlado.md"
    report.write_text("\n".join(lines), encoding="utf-8")
    return report


def run_controlled_pilot(
    output_dir: str | Path,
    n_scenarios: int = 64,
    n_steps: int = 21,
    seed: int = 20260624,
    rank: int = 6,
    epochs: int = 60,
    batch_size: int = 128,
    lr: float = 1.0e-3,
    physics_weight: float = 1.0e-4,
    reuse_dataset: bool = False,
) -> Dict[str, object]:
    output = Path(output_dir)
    dataset_dir = output / "dataset"
    splits_dir = output / "splits"
    metrics_dir = output / "metrics"
    model_dir = output / "model"
    for path in (dataset_dir, splits_dir, metrics_dir, model_dir):
        path.mkdir(parents=True, exist_ok=True)

    manifest_path = dataset_dir / "manifest.csv"
    if not reuse_dataset or not manifest_path.exists():
        scenarios = _balanced_pilot_scenarios(n_scenarios, seed=seed)
        write_dataset(scenarios, dataset_dir, n_steps=n_steps, include_noise=True, layout=default_sensor_layout())

    manifest = pd.read_csv(manifest_path)
    splits = _scenario_splits(manifest)
    split_summary = _split_summary(splits)
    splits.to_csv(splits_dir / "scenario_splits.csv", index=False)
    split_summary.to_csv(splits_dir / "split_summary.csv", index=False)
    manifest.merge(splits, on="scenario_id", how="left").to_csv(dataset_dir / "manifest_with_splits.csv", index=False)

    model_info = _train_reconstruction_model(
        dataset_dir,
        manifest,
        splits,
        model_dir,
        rank=rank,
        epochs=epochs,
        batch_size=batch_size,
        lr=lr,
        physics_weight=physics_weight,
        seed=seed,
    )
    reconstruction_summary, _ = _evaluate_reconstruction(dataset_dir, manifest, splits, model_info, metrics_dir)
    damage_summary, _ = _evaluate_damage_baseline(dataset_dir, manifest, splits, metrics_dir, seed=seed)

    report_path = _write_pilot_report(
        output,
        n_scenarios=n_scenarios,
        n_steps=n_steps,
        seed=seed,
        reconstruction=reconstruction_summary,
        damage=damage_summary,
        split_summary=split_summary,
        model_info=model_info,
    )
    summary = {
        "stage": "stage_3_controlled_pilot",
        "output_dir": str(output),
        "n_scenarios": n_scenarios,
        "n_steps": n_steps,
        "seed": seed,
        "rank": rank,
        "epochs": epochs,
        "energy_rank_fraction": model_info["energy_rank_fraction"],
        "n_train_samples": model_info["n_train_samples"],
        "report": str(report_path),
        "reconstruction_metrics": reconstruction_summary.to_dict(orient="records"),
        "damage_metrics": damage_summary.to_dict(orient="records"),
    }
    (output / "pilot_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def package_controlled_pilot(output_dir: str | Path, package_dir: str | Path) -> Dict[str, str]:
    output = Path(output_dir)
    package = Path(package_dir)
    package.mkdir(parents=True, exist_ok=True)
    code_dir = package / "codigo_fuente"
    reports_dir = package / "reportes"
    if code_dir.exists():
        shutil.rmtree(code_dir)
    if reports_dir.exists():
        shutil.rmtree(reports_dir)
    code_dir.mkdir(parents=True, exist_ok=True)
    reports_dir.mkdir(parents=True, exist_ok=True)

    project_root = Path(__file__).resolve().parents[1]
    shutil.copytree(
        project_root / "bridge_pinns",
        code_dir / "bridge_pinns",
        dirs_exist_ok=True,
        ignore=shutil.ignore_patterns("__pycache__"),
    )
    for name in (
        "run_bridge_pinns_pipeline.py",
        "verificar_entorno.py",
        "requirements-opensees-pytorch.txt",
        "README.md",
        "puente_atirantado_dinamico.py",
        "experimentos_optimizacion.py",
        "ejemplo_evaluacion_optimizador.py",
        "analisis_codigo_original.md",
    ):
        source = project_root / name
        if source.exists():
            shutil.copy2(source, code_dir / name)

    for source in [
        output / "reporte_etapa_3_piloto_experimental_controlado.md",
        output / "pilot_summary.json",
        output / "splits" / "scenario_splits.csv",
        output / "splits" / "split_summary.csv",
        output / "metrics" / "reconstruction_metrics.csv",
        output / "metrics" / "reconstruction_by_scenario.csv",
        output / "metrics" / "damage_metrics.csv",
        output / "metrics" / "damage_predictions.csv",
        output / "dataset" / "manifest.csv",
        output / "dataset" / "metadata.json",
        output / "dataset" / "manifest_with_splits.csv",
    ]:
        if source.exists():
            shutil.copy2(source, reports_dir / source.name)

    manifest = package / "manifest_codigo_etapa_3.md"
    manifest.write_text(
        "\n".join(
            [
                "# Manifiesto de codigo: Etapa 3 Piloto Experimental Controlado",
                "",
                "Incluye codigo fuente, reportes, splits y metricas agregadas.",
                "No incluye los archivos `.npz` del dataset ni checkpoints pesados salvo que se consulten en la carpeta de corrida.",
                "",
                "Comando principal:",
                "",
                "```powershell",
                ".\\.venv\\Scripts\\python.exe .\\run_bridge_pinns_pipeline.py pilot-stage3 --n 64 --steps 21 --epochs 60 --output-dir C:\\Investigación\\Puente\\etapa_3_piloto_experimental_controlado\\corrida",
                "```",
                "",
            ]
        ),
        encoding="utf-8",
    )

    code_zip = package / "codigo_etapa_3_piloto_experimental_controlado.zip"
    full_zip = package / "paquete_etapa_3_piloto_experimental_controlado.zip"
    shutil.make_archive(str(code_zip.with_suffix("")), "zip", code_dir)
    if full_zip.exists():
        full_zip.unlink()
    with zipfile.ZipFile(full_zip, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.write(code_zip, code_zip.name)
        zf.write(manifest, manifest.name)
        for path in reports_dir.rglob("*"):
            if path.is_file():
                zf.write(path, Path("reportes") / path.relative_to(reports_dir))
    return {"code_zip": str(code_zip), "package_zip": str(full_zip), "manifest": str(manifest)}
