"""Stage-8 physics-informed Transformer hybrid.

This stage is a controlled follow-up to Stage 7. The supervised Transformer was
the strongest blind baseline, while the PINN carried useful structural priors.
Here both ideas are combined in one model and compared with paired statistics.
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

from .stage6 import _torch_device
from .stage6b import DAMAGE_TARGET_NAMES, NUISANCE_TARGET_NAMES, _damage_upper_bounds, _json_ready, _write_rows
from .stage6c import MECHANISM_ORDER, MECHANISM_SLICES, _same_cable_exclusion_loss
from .stage6d import build_stage6d_dataset
from .stage7 import (
    _evaluate_predictions,
    _focal_bce,
    _load_benchmark_features,
    _prepare_targets,
    _run_one_method,
    _seed_list,
    _standardize_seq,
    _summary_stats,
    _train_neural_method,
)


DEFAULT_STAGE8_METHODS = (
    "pit_late_fusion",
    "pit_full",
    "transformer",
    "pinn_full",
    "pit_no_physics",
    "pit_no_multifidelity",
)

STAGE8_METHOD_LABELS = {
    "pit_late_fusion": "Fusion Transformer + rama fisica",
    "pit_full": "Transformer fisicamente informado",
    "transformer": "Transformer supervisado Etapa 7",
    "pinn_full": "PINN 6D completa",
    "pit_no_physics": "Transformer hibrido sin regularizacion fisica",
    "pit_no_multifidelity": "Transformer fisico sin anclas HF",
}


class PhysicsInformedTransformer(nn.Module):
    """Sequence encoder with mechanism-specialist inverse heads."""

    def __init__(
        self,
        n_features: int,
        n_damage: int,
        n_nuisance: int,
        n_modes: int,
        hidden: int = 160,
        heads: int = 4,
        layers: int = 3,
        branch_hidden: int = 96,
        dropout: float = 0.10,
        max_steps: int = 128,
    ) -> None:
        super().__init__()
        self.proj = nn.Linear(n_features, hidden)
        self.cls = nn.Parameter(torch.zeros(1, 1, hidden))
        self.pos = nn.Parameter(torch.zeros(1, max_steps + 1, hidden))
        layer = nn.TransformerEncoderLayer(
            d_model=hidden,
            nhead=heads,
            dim_feedforward=3 * hidden,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(layer, num_layers=layers)
        self.norm = nn.LayerNorm(hidden)
        self.branches = nn.ModuleDict()
        self.logit_heads = nn.ModuleDict()
        self.raw_heads = nn.ModuleDict()
        for name in MECHANISM_ORDER:
            slc = MECHANISM_SLICES[name]
            dim = int(slc.stop - slc.start)
            self.branches[name] = nn.Sequential(
                nn.Linear(hidden, branch_hidden),
                nn.LayerNorm(branch_hidden),
                nn.SiLU(),
                nn.Dropout(dropout),
            )
            self.logit_heads[name] = nn.Linear(branch_hidden, dim)
            self.raw_heads[name] = nn.Linear(branch_hidden, dim)
        self.nuisance = nn.Sequential(nn.Linear(hidden, hidden // 2), nn.SiLU(), nn.Dropout(dropout), nn.Linear(hidden // 2, n_nuisance))
        self.q = nn.Sequential(nn.Linear(hidden, hidden), nn.SiLU(), nn.Dropout(dropout), nn.Linear(hidden, n_modes))
        self.n_damage = n_damage
        nn.init.trunc_normal_(self.pos, std=0.02)
        nn.init.trunc_normal_(self.cls, std=0.02)

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        batch, steps, _ = x.shape
        h = self.proj(x)
        cls = self.cls.expand(batch, -1, -1)
        h = torch.cat([cls, h], dim=1)
        if steps + 1 <= self.pos.shape[1]:
            h = h + self.pos[:, : steps + 1, :]
        h = self.encoder(h)
        pooled = self.norm(0.65 * h[:, 0, :] + 0.35 * h[:, 1:, :].mean(dim=1))
        logits_parts: List[torch.Tensor] = []
        raw_parts: List[torch.Tensor] = []
        for name in MECHANISM_ORDER:
            branch = self.branches[name](pooled)
            logits_parts.append(self.logit_heads[name](branch))
            raw_parts.append(self.raw_heads[name](branch))
        logits = torch.cat(logits_parts, dim=1)
        raw = torch.cat(raw_parts, dim=1)
        if logits.shape[1] != self.n_damage:
            raise RuntimeError("Mechanism slices do not cover the damage target vector.")
        return logits, raw, self.nuisance(pooled), self.q(pooled)


def _sample_weights(arrays: Dict[str, object], train_idx: np.ndarray, physics: bool) -> np.ndarray:
    if not physics:
        return np.ones(len(train_idx), dtype=float)
    fidelities = arrays["fidelities"]  # type: ignore[assignment]
    damage = arrays["damage"]  # type: ignore[assignment]
    presence = (damage >= 0.05).astype(float)
    weights = np.ones(len(train_idx), dtype=float)
    weights[fidelities[train_idx] == "HF"] *= 2.3
    bearing_slc = MECHANISM_SLICES["bearing"]
    weights[np.max(presence[train_idx, bearing_slc], axis=1) > 0.5] *= 1.9
    multi_damage = np.sum(presence[train_idx], axis=1) >= 2
    weights[multi_damage] *= 1.15
    return weights.astype(float)


def _train_physics_transformer(
    method: str,
    arrays: Dict[str, object],
    targets: Dict[str, object],
    seed: int,
    epochs: int,
    batch_size: int,
    lr: float,
) -> Dict[str, object]:
    torch.manual_seed(seed)
    np.random.seed(seed)
    device = _torch_device()
    splits = arrays["splits"]  # type: ignore[assignment]
    fidelities = arrays["fidelities"]  # type: ignore[assignment]
    train_idx = np.where(splits == "train")[0]
    if method == "pit_no_multifidelity":
        train_idx = train_idx[fidelities[train_idx] == "MF"]
    physics = method != "pit_no_physics"
    seq_scaled, seq_mean, seq_std = _standardize_seq(arrays["x_seq"], train_idx)  # type: ignore[arg-type]

    model = PhysicsInformedTransformer(
        n_features=seq_scaled.shape[-1],
        n_damage=len(DAMAGE_TARGET_NAMES),
        n_nuisance=len(NUISANCE_TARGET_NAMES),
        n_modes=targets["q_scaled"].shape[1],  # type: ignore[index]
    ).to(device)

    weights = _sample_weights(arrays, train_idx, physics)
    dataset = TensorDataset(
        torch.tensor(seq_scaled[train_idx], dtype=torch.float32),
        torch.tensor(targets["presence"][train_idx], dtype=torch.float32),  # type: ignore[index]
        torch.tensor(targets["damage"][train_idx], dtype=torch.float32),  # type: ignore[index]
        torch.tensor(targets["nuisance_scaled"][train_idx], dtype=torch.float32),  # type: ignore[index]
        torch.tensor(targets["q_scaled"][train_idx], dtype=torch.float32),  # type: ignore[index]
        torch.tensor(weights, dtype=torch.float32),
    )
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=True)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=2.0e-5)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(epochs, 1), eta_min=0.20 * lr)
    upper_np = _damage_upper_bounds()
    upper = torch.tensor(upper_np, dtype=torch.float32, device=device)
    pos_mult = torch.ones(len(DAMAGE_TARGET_NAMES), dtype=torch.float32, device=device) * 11.0
    pos_mult[MECHANISM_SLICES["bearing"]] = 34.0
    pos_mult[MECHANISM_SLICES["deck"]] = 13.0
    pos_mult[MECHANISM_SLICES["pylon"]] = 14.0

    for _ in range(epochs):
        model.train()
        for xb, pb, db, nb, qb, wb in loader:
            xb = xb.to(device)
            pb = pb.to(device)
            db = db.to(device)
            nb = nb.to(device)
            qb = qb.to(device)
            wb = wb.to(device)
            logits, raw, nuisance_pred, q_pred = model(xb)
            prob = torch.sigmoid(logits)
            damage_pred = torch.sigmoid(raw) * upper.reshape(1, -1)

            loss_cls = _focal_bce(logits, pb).mean(dim=1)
            damage_abs = torch.abs(damage_pred - db)
            loss_damage = ((1.0 + pos_mult.reshape(1, -1) * pb) * damage_abs).mean(dim=1)
            loss_q = torch.mean((q_pred - qb) ** 2, dim=1)
            loss_nuisance = torch.mean((nuisance_pred - nb) ** 2, dim=1)
            base = 1.35 * loss_cls + 3.9 * loss_damage + 0.80 * loss_q + 0.18 * loss_nuisance
            loss = torch.mean(wb * base)
            if physics:
                negative_sparsity = torch.mean((1.0 - pb) * damage_pred)
                same_cable = _same_cable_exclusion_loss(prob, pb)
                intact = torch.max(pb, dim=1).values < 0.5
                null_prob = torch.mean(torch.max(prob[intact], dim=1).values**2) if torch.any(intact) else torch.zeros((), device=device)
                upper_violation = torch.relu(damage_pred - upper.reshape(1, -1)).mean()
                severity_gate = torch.mean((1.0 - pb) * prob * damage_pred / upper.reshape(1, -1))
                loss = loss + 0.12 * negative_sparsity + 0.26 * same_cable + 0.34 * null_prob + 0.08 * severity_gate + 0.05 * upper_violation
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 4.0)
            opt.step()
        scheduler.step()

    model.eval()
    with torch.no_grad():
        x_all = torch.tensor(seq_scaled, dtype=torch.float32, device=device)
        logits, raw, nuisance_pred, q_pred = model(x_all)
    damage = torch.sigmoid(raw).cpu().numpy() * upper_np.reshape(1, -1)
    prob = torch.sigmoid(logits).cpu().numpy()
    q_scaled = q_pred.cpu().numpy()
    nuisance = nuisance_pred.cpu().numpy() * targets["nuisance_std"] + targets["nuisance_mean"]  # type: ignore[operator]
    return {
        "damage": damage,
        "prob": prob,
        "score": prob * damage / np.maximum(upper_np.reshape(1, -1), 1.0e-12),
        "q_scaled": q_scaled,
        "nuisance": nuisance,
        "seq_mean": seq_mean,
        "seq_std": seq_std,
    }


def _run_stage8_method(
    method: str,
    arrays_all: Dict[str, object],
    arrays_no_cable: Dict[str, object],
    seed: int,
    rank: int,
    epochs: int,
    batch_size: int,
    lr: float,
    target_param_fpr: float,
) -> List[Dict[str, object]]:
    if method in {"transformer", "pinn_full"}:
        rows = _run_one_method(method, arrays_all, arrays_no_cable, seed, rank, epochs, batch_size, lr, target_param_fpr)
    elif method == "pit_late_fusion":
        splits = arrays_all["splits"]  # type: ignore[assignment]
        train_idx = np.where(splits == "train")[0]
        targets = _prepare_targets(arrays_all, train_idx, rank)
        started = time.perf_counter()
        transformer_pred = _train_neural_method("transformer", arrays_all, targets, seed, epochs, batch_size, lr)
        physics_pred = _train_physics_transformer("pit_full", arrays_all, targets, seed, epochs, batch_size, lr)
        pred = {
            "damage": transformer_pred["damage"],
            "prob": transformer_pred["prob"],
            "score": transformer_pred["score"],
            "q_scaled": physics_pred["q_scaled"],
            "nuisance": physics_pred["nuisance"],
        }
        elapsed = time.perf_counter() - started
        rows = _evaluate_predictions(method, seed, pred, arrays_all, targets, elapsed, target_param_fpr)
    else:
        splits = arrays_all["splits"]  # type: ignore[assignment]
        train_idx = np.where(splits == "train")[0]
        if method == "pit_no_multifidelity":
            fidelities = arrays_all["fidelities"]  # type: ignore[assignment]
            train_idx = train_idx[fidelities[train_idx] == "MF"]
        targets = _prepare_targets(arrays_all, train_idx, rank)
        started = time.perf_counter()
        pred = _train_physics_transformer(method, arrays_all, targets, seed, epochs, batch_size, lr)
        elapsed = time.perf_counter() - started
        rows = _evaluate_predictions(method, seed, pred, arrays_all, targets, elapsed, target_param_fpr)
    for row in rows:
        row["method_label"] = STAGE8_METHOD_LABELS.get(method, method)
    return rows


def _label_stats(stats_rows: Sequence[Dict[str, object]]) -> None:
    for row in stats_rows:
        row["method_label"] = STAGE8_METHOD_LABELS.get(str(row["method"]), str(row["method"]))


def _write_report(output_dir: Path, summary: Dict[str, object], stats_rows: Sequence[Dict[str, object]], paired_rows: Sequence[Dict[str, object]]) -> Path:
    report = output_dir / "reporte_etapa_8_transformer_fisico.md"
    blind = [row for row in stats_rows if row["split"] == "blind"]
    ordered = sorted(blind, key=lambda r: float(r["param_f1_mean"]), reverse=True)
    reference_method = str(summary.get("reference_method", "pit_full"))
    proposed = next((row for row in blind if row["method"] == reference_method), None)
    transformer = next((row for row in blind if row["method"] == "transformer"), None)
    delta_txt = "no calculado"
    field_delta_txt = "no calculado"
    if proposed and transformer:
        delta = float(proposed["param_f1_mean"]) - float(transformer["param_f1_mean"])
        delta_txt = f"{delta:+.3f}"
        field_delta = float(proposed["field_mae_mm_mean"]) - float(transformer["field_mae_mm_mean"])
        field_delta_txt = f"{field_delta:+.3f}"
    lines = [
        "# Etapa 8 - Transformer fisicamente informado",
        "",
        "## Objetivo",
        "",
        "Combinar el encoder temporal Transformer de mejor desempeno en Etapa 7 con restricciones fisicas de la PINN: cabezales especialistas por mecanismo, regularizacion de dano nulo, exclusion area/pretensado en el mismo cable, ponderacion HF y reconstruccion POD del campo.",
        "",
        "## Configuracion",
        "",
        f"- Dataset benchmark: `{summary['dataset_dir']}`",
        f"- Corridas pareadas: `{summary['n_runs']}`",
        f"- Metodos: `{', '.join(summary['methods'])}`",
        f"- Epocas redes: `{summary['epochs']}`",
        f"- Rank POD: `{summary['rank']}`",
        f"- GPU: `{summary['gpu_name']}`",
        f"- Runtime total s: `{summary['runtime_s']:.1f}`",
        f"- Metodo propuesto/reference: `{reference_method}`",
        f"- Delta blind F1 param propuesto - transformer: `{delta_txt}`",
        f"- Delta blind campo MAE mm propuesto - transformer: `{field_delta_txt}`",
        "",
        "## Ranking blind",
        "",
        "| Metodo | F1 param | IC95 | F1 bearing | Top3 | FPR param | Campo MAE mm | Runtime s |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in ordered:
        lines.append(
            "| {method_label} | {param_f1_mean:.3f} | [{param_f1_ci95_low:.3f}, {param_f1_ci95_high:.3f}] | {bearing_f1_mean:.3f} | {top3_localization_hit_mean:.3f} | {param_false_positive_rate_mean:.3f} | {field_mae_mm_mean:.3f} | {runtime_s_mean:.2f} |".format(
                **row
            )
        )
    lines.extend(
        [
            "",
            f"## Pruebas pareadas contra {reference_method}",
            "",
            f"Para F1/Top3, delta positivo favorece a `{reference_method}`. Para `field_mae_mm`, delta positivo significa que `{reference_method}` tuvo mayor error.",
            "",
            "| Split | Metodo | Metrica | Delta | p t-pareada | p Wilcoxon | dz |",
            "|---|---|---|---:|---:|---:|---:|",
        ]
    )
    selected = [row for row in paired_rows if row["split"] == "blind" and row["metric"] in {"param_f1", "bearing_f1", "field_mae_mm"}]
    for row in selected:
        label = STAGE8_METHOD_LABELS.get(str(row["method"]), str(row["method"]))
        lines.append(
            "| {split} | {label} | {metric} | {mean_difference_reference_minus_method:.3f} | {paired_t_pvalue:.3g} | {wilcoxon_pvalue:.3g} | {cohen_dz:.3f} |".format(
                label=label,
                **row,
            )
        )
    lines.extend(
        [
            "",
            "## Lectura tecnica",
            "",
            "- La penalizacion fisica dura (`pit_full`) es defendible solo si mejora o empata estadisticamente al Transformer puro en blind y mantiene FPR bajo.",
            "- La fusion tardia conserva la localizacion del Transformer y usa la rama fisica para reconstruccion de campo/nuisance.",
            "- `pit_no_physics` mide si la arquitectura por si sola explica la mejora.",
            "- `pit_no_multifidelity` mide cuanto aportan las anclas HF dentro del mismo encoder.",
            "",
            "## Archivos",
            "",
            "- `stage8_runs.csv`",
            "- `stage8_summary_stats.csv`",
            "- `stage8_paired_tests.csv`",
            "- `stage8_summary.json`",
            "",
        ]
    )
    report.write_text("\n".join(lines), encoding="utf-8")
    conclusion = output_dir / "conclusion_etapa_8.md"
    conclusion.write_text(
        "\n".join(
            [
                "# Conclusion Etapa 8",
                "",
                f"Metodo propuesto/reference: `{reference_method}`.",
                f"Delta blind F1 param propuesto - transformer: `{delta_txt}`.",
                f"Delta blind campo MAE mm propuesto - transformer: `{field_delta_txt}`.",
                "",
                "La conclusion final debe leerse junto con `stage8_paired_tests.csv`, porque la decision no depende de una corrida aislada sino de 30 corridas pareadas.",
                "",
            ]
        ),
        encoding="utf-8",
    )
    return report


def run_stage8_physics_transformer(
    output_dir: str | Path,
    dataset_dir: str | Path | None = None,
    methods: Sequence[str] = DEFAULT_STAGE8_METHODS,
    n_runs: int = 30,
    base_seed: int = 20260624,
    rank: int = 10,
    epochs: int = 80,
    batch_size: int = 48,
    lr: float = 5.5e-4,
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

    unknown = [method for method in methods if method not in DEFAULT_STAGE8_METHODS]
    if unknown:
        raise ValueError(f"Unknown Stage-8 methods: {unknown}")

    arrays_all = _load_benchmark_features(dataset_path, sensor_mode="all")
    arrays_no_cable = _load_benchmark_features(dataset_path, sensor_mode="no_cable")
    seeds = _seed_list(n_runs, base_seed)
    run_rows: List[Dict[str, object]] = []
    for seed in seeds:
        for method in methods:
            rows = _run_stage8_method(method, arrays_all, arrays_no_cable, seed, rank, epochs, batch_size, lr, target_param_fpr)
            run_rows.extend(rows)

    _write_rows(output / "stage8_runs.csv", run_rows)
    reference_method = "pit_late_fusion" if "pit_late_fusion" in methods else "pit_full"
    stats_rows, paired_rows = _summary_stats(run_rows, reference_method=reference_method)
    _label_stats(stats_rows)
    _write_rows(output / "stage8_summary_stats.csv", stats_rows)
    _write_rows(output / "stage8_paired_tests.csv", paired_rows)
    device = _torch_device()
    summary = {
        "stage": "stage_8_physics_informed_transformer",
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
        "reference_method": reference_method,
        "n_records": int(len(arrays_all["record_ids"])),
        "n_sensors_all": int(len(arrays_all["selected_sensor_names"])),
        "runs_csv": str(output / "stage8_runs.csv"),
        "stats_csv": str(output / "stage8_summary_stats.csv"),
        "paired_tests_csv": str(output / "stage8_paired_tests.csv"),
    }
    report = _write_report(output, summary, stats_rows, paired_rows)
    summary["report"] = str(report)
    summary["conclusion"] = str(output / "conclusion_etapa_8.md")
    (output / "stage8_summary.json").write_text(json.dumps(_json_ready(summary), indent=2), encoding="utf-8")
    return summary


def package_stage8(output_dir: str | Path, package_dir: str | Path) -> Dict[str, str]:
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
        root / "bridge_pinns" / "stage6.py",
        root / "bridge_pinns" / "stage6b.py",
        root / "bridge_pinns" / "stage6c.py",
        root / "bridge_pinns" / "stage6d.py",
        root / "bridge_pinns" / "stage7.py",
        root / "bridge_pinns" / "stage8.py",
    ]:
        target = code_dir / source.relative_to(root)
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, target)

    for source in [
        output / "reporte_etapa_8_transformer_fisico.md",
        output / "conclusion_etapa_8.md",
        output / "stage8_summary.json",
        output / "stage8_runs.csv",
        output / "stage8_summary_stats.csv",
        output / "stage8_paired_tests.csv",
    ]:
        if source.exists():
            shutil.copy2(source, report_dir / source.name)

    manifest = package / "manifest_codigo_etapa_8.md"
    manifest.write_text(
        "\n".join(
            [
                "# Manifest codigo Etapa 8",
                "",
                "Incluye codigo, reporte, resultados por corrida y pruebas pareadas para el Transformer fisicamente informado.",
                "",
                "- `codigo/bridge_pinns/stage8.py`",
                "- `codigo/bridge_pinns/stage7.py`",
                "- `reportes/reporte_etapa_8_transformer_fisico.md`",
                "- `reportes/stage8_summary_stats.csv`",
                "- `reportes/stage8_paired_tests.csv`",
            ]
        ),
        encoding="utf-8",
    )
    code_zip = package / "codigo_etapa_8_transformer_fisico.zip"
    with zipfile.ZipFile(code_zip, "w", zipfile.ZIP_DEFLATED) as zf:
        for path in code_dir.rglob("*"):
            if path.is_file():
                zf.write(path, Path("codigo") / path.relative_to(code_dir))
    package_zip = package / "paquete_etapa_8_transformer_fisico.zip"
    with zipfile.ZipFile(package_zip, "w", zipfile.ZIP_DEFLATED) as zf:
        zf.write(manifest, manifest.name)
        for base in (code_dir, report_dir):
            for path in base.rglob("*"):
                if path.is_file():
                    zf.write(path, base.name / path.relative_to(base))
    return {"code_zip": str(code_zip), "package_zip": str(package_zip), "manifest": str(manifest)}
