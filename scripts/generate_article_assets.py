"""Generate figures and LaTeX tables for the bridge inverse-identification paper."""

from __future__ import annotations

from pathlib import Path
import json
import math
import re
from typing import Iterable

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Rectangle
import numpy as np
import pandas as pd


SCRIPT_DIR = Path(__file__).resolve().parent
ARTICLE_DIR = SCRIPT_DIR.parent
PUENTE_ROOT = ARTICLE_DIR.parent
FIG_DIR = ARTICLE_DIR / "figures"
TAB_DIR = ARTICLE_DIR / "tables"
FIG_DIR.mkdir(parents=True, exist_ok=True)
TAB_DIR.mkdir(parents=True, exist_ok=True)

STAGE2 = PUENTE_ROOT / "etapa_2_verificacion_estructural" / "reportes"
STAGE4_ALT = PUENTE_ROOT / "etapa_4_sensibilidad_identificabilidad_alternativas" / "corrida"
STAGE5B = PUENTE_ROOT / "etapa_5b_comparacion_configuraciones_fisicas" / "corrida"
STAGE6 = PUENTE_ROOT / "etapa_6_pinn_inversa_multifidelidad" / "corrida"
STAGE6B = PUENTE_ROOT / "etapa_6b_localizacion_robusta" / "corrida"
STAGE6C = PUENTE_ROOT / "etapa_6c_pairwise_especialistas" / "corrida"
STAGE6D = PUENTE_ROOT / "etapa_6d_bearing_ablation" / "corrida"
REVISION = PUENTE_ROOT / "etapa_9_revision_observaciones"
STAGE7 = REVISION / "stage7_balanced_clean"
STAGE8 = REVISION / "stage8_balanced_clean"
STAGE8_NOISY = REVISION / "stage8_noisy_reference_audit"
DATASET = REVISION / "balanced_clean_dataset"
CABLE_FORCE_AUDIT = REVISION / "cable_force_audit.csv"


COLORS = {
    "blue": "#2E5EAA",
    "green": "#2F855A",
    "orange": "#D97706",
    "red": "#B91C1C",
    "purple": "#6B46C1",
    "gray": "#4B5563",
    "lightgray": "#E5E7EB",
}

METHOD_LABELS = {
    "transformer": "ST",
    "opensees_fe_update": "FE update",
    "ensemble_kalman": "Ensemble Kalman",
    "mlp": "MLP",
    "lstm": "LSTM",
    "pod_gp": "POD + GP",
    "pinn_full": "MF-PINN",
    "pinn_no_physics": "MF-PINN no phys.",
    "pinn_no_multifidelity": "MF-PINN no HF",
    "pinn_no_temperature": "MF-PINN no temp.",
    "pinn_no_cable_sensors": "MF-PINN no cable sens.",
    "pit_late_fusion": "PI-MF-T",
    "pit_full": "hard PI-MF-T",
    "pit_no_physics": "PI-MF-T no phys.",
    "pit_no_multifidelity": "PI-MF-T no HF",
}

STAGE8_ORDER = ["pit_late_fusion", "transformer", "pit_no_physics", "pit_full", "pinn_full", "pit_no_multifidelity"]

SPLIT_LABELS = {
    "train": "train",
    "validation": "validation",
    "test": "test",
    "blind": "held-out",
}

HF_VARIANT_LABELS = {
    "baseline": "baseline",
    "base rigida": "rigid-base HF",
    "base rígida": "rigid-base HF",
    "catenaria 4 segmentos": "four-segment catenary",
}


def setup_style() -> None:
    plt.rcParams.update(
        {
            "figure.dpi": 150,
            "savefig.dpi": 300,
            "font.size": 9,
            "axes.titlesize": 10,
            "axes.labelsize": 9,
            "xtick.labelsize": 8,
            "ytick.labelsize": 8,
            "legend.fontsize": 8,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.alpha": 0.25,
            "grid.linestyle": "-",
        }
    )


def method_label(method: str) -> str:
    return METHOD_LABELS.get(method, method.replace("_", " "))


def split_label(split: str) -> str:
    return SPLIT_LABELS.get(str(split), str(split))


def hf_variant_label(name: str) -> str:
    clean = str(name).replace("HF ", "").replace("_", " ").strip()
    return HF_VARIANT_LABELS.get(clean, clean)


def apply_stage8_order(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out["_order"] = out["method"].map({m: i for i, m in enumerate(STAGE8_ORDER)}).fillna(999)
    return out.sort_values(["_order", "param_f1_mean"], ascending=[True, False]).drop(columns=["_order"])


def savefig(fig: plt.Figure, name: str) -> None:
    for ext in ("pdf", "png"):
        fig.savefig(FIG_DIR / f"{name}.{ext}", bbox_inches="tight")
    plt.close(fig)


def latex_escape(value: object) -> str:
    s = str(value)
    repl = {
        "\\": r"\textbackslash{}",
        "&": r"\&",
        "%": r"\%",
        "$": r"\$",
        "#": r"\#",
        "_": r"\_",
        "{": r"\{",
        "}": r"\}",
        "~": r"\textasciitilde{}",
        "^": r"\textasciicircum{}",
    }
    for a, b in repl.items():
        s = s.replace(a, b)
    return s


def fmt(value: object, digits: int = 3) -> str:
    if value is None:
        return "--"
    try:
        x = float(value)
    except Exception:
        return latex_escape(value)
    if not math.isfinite(x):
        return "--"
    if abs(x) >= 1000:
        return f"{x:.0f}"
    if abs(x) < 1.0e-3 and x != 0.0:
        return f"{x:.1e}"
    return f"{x:.{digits}f}"


def write_latex_table(
    df: pd.DataFrame,
    filename: str,
    caption: str,
    label: str,
    columns: list[str],
    headers: list[str],
    digits: dict[str, int] | None = None,
    align: str | None = None,
    size: str = r"\small",
    tabularx: bool = False,
) -> None:
    digits = digits or {}
    align = align or ("l" + "c" * (len(columns) - 1))
    env_begin = rf"\begin{{tabularx}}{{\textwidth}}{{{align}}}" if tabularx else rf"\begin{{tabular}}{{{align}}}"
    env_end = r"\end{tabularx}" if tabularx else r"\end{tabular}"
    lines = [
        r"\begin{table}[t]",
        r"\centering",
        rf"\caption{{{latex_escape(caption)}}}",
        rf"\label{{{label}}}",
        size,
        env_begin,
        r"\toprule",
        " & ".join(headers) + r" \\",
        r"\midrule",
    ]
    for _, row in df.iterrows():
        cells = []
        for col in columns:
            value = row[col]
            if isinstance(value, str):
                cells.append(latex_escape(value))
            else:
                cells.append(fmt(value, digits.get(col, 3)))
        lines.append(" & ".join(cells) + r" \\")
    lines.extend([r"\bottomrule", env_end, r"\end{table}", ""])
    (TAB_DIR / filename).write_text("\n".join(lines), encoding="utf-8")


def split_counts() -> pd.DataFrame:
    manifest = pd.read_csv(DATASET / "manifest.csv")
    counts = manifest.groupby(["split", "fidelity"]).size().unstack(fill_value=0)
    for col in ("MF", "HF"):
        if col not in counts:
            counts[col] = 0
    counts["Total"] = counts["MF"] + counts["HF"]
    order = ["train", "validation", "test", "blind"]
    out = counts.loc[[x for x in order if x in counts.index]].reset_index()
    out["split"] = out["split"].map(split_label)
    return out


def plot_workflow() -> None:
    setup_style()
    fig, ax = plt.subplots(figsize=(7.2, 4.35))
    ax.axis("off")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_position([0.0, 0.0, 1.0, 1.0])

    ax.text(
        0.500,
        0.935,
        "Methodological workflow for inverse bridge identification",
        ha="center",
        va="center",
        fontsize=11.4,
        weight="bold",
        color="#111827",
        transform=ax.transAxes,
    )
    ax.text(
        0.500,
        0.885,
        "The study links a verified multi-fidelity structural benchmark, controlled simulated evidence, inverse estimators and paired statistical reporting.",
        ha="center",
        va="center",
        fontsize=6.8,
        color="#374151",
        transform=ax.transAxes,
    )

    def add_module(x: float, y: float, w: float, title: str, details: str, color: str) -> None:
        ax.add_patch(
            FancyBboxPatch(
                (x, y),
                w,
                0.075,
                boxstyle="round,pad=0.007,rounding_size=0.012",
                facecolor="white",
                edgecolor=color,
                lw=0.8,
                transform=ax.transAxes,
            )
        )
        ax.text(x + 0.012, y + 0.055, title, ha="left", va="center", fontsize=6.75, weight="bold", color=color, transform=ax.transAxes)
        ax.text(x + 0.012, y + 0.036, details, ha="left", va="top", fontsize=5.9, color="#111827", linespacing=1.05, transform=ax.transAxes)

    phases = [
        (
            "A",
            "Verified\nstructural model",
            COLORS["blue"],
            "#EFF6FF",
            [
                ("Parametric FE bridge", "deck, pylons, stays,\nsupports and units"),
                ("LF/MF/HF hierarchy", "20/10/5 m meshes,\nErnst cable correction"),
                ("Engineering checks", "equilibrium, symmetry,\ncomponent and modal tests"),
            ],
            "Verified FE\nmodel family",
        ),
        (
            "B",
            "Controlled\ncampaign",
            COLORS["green"],
            "#F0FDF4",
            [
                ("Scenario design", "D0-D7 mechanisms,\ntraffic, lanes, temperature"),
                ("Virtual sensing", "deck, pylon, stay and\nsupport channels"),
                ("Data corruption", "noise, dropout and\nseeded manifests"),
            ],
            "Paired baseline-\ndamage records",
        ),
        (
            "C",
            "Inverse\nmodels",
            COLORS["orange"],
            "#FFF7ED",
            [
                ("Strong baselines", "FE update, EnKF,\nPOD+GP, MLP/LSTM/ST"),
                ("Physics branches", "MF-PINN variants and\nPOD regularization"),
                ("PI-MF-T estimator", "late fusion for damage,\nseverity and deck response"),
            ],
            "Predictions and\npaired-run variability",
        ),
        (
            "D",
            "Evidence\nreporting",
            COLORS["gray"],
            "#F8FAFC",
            [
                ("Diagnostics", "parameter F1, FPR,\nsupport stiffness and severity F1"),
                ("Statistical tests", "30 paired runs,\nCI, t-test and Wilcoxon"),
                ("Reproducibility", "scripts, tables, figures\nand held-out archive"),
            ],
            "Held-out comparison\narchive",
        ),
    ]

    x0, y0, w, h, gap = 0.030, 0.210, 0.220, 0.610, 0.022
    for i, (num, title, color, fill, modules, output) in enumerate(phases):
        x = x0 + i * (w + gap)
        ax.add_patch(
            FancyBboxPatch(
                (x, y0),
                w,
                h,
                boxstyle="round,pad=0.010,rounding_size=0.020",
                facecolor=fill,
                edgecolor=color,
                lw=1.15,
                transform=ax.transAxes,
            )
        )
        ax.add_patch(Rectangle((x, y0 + h - 0.115), w, 0.115, facecolor=color, edgecolor=color, lw=0, transform=ax.transAxes))
        ax.text(x + 0.018, y0 + h - 0.058, num, ha="left", va="center", fontsize=15.0, weight="bold", color="white", transform=ax.transAxes)
        ax.text(x + 0.057, y0 + h - 0.058, title, ha="left", va="center", fontsize=7.2, weight="bold", color="white", linespacing=0.95, transform=ax.transAxes)

        module_y = y0 + h - 0.205
        for module_title, module_details in modules:
            add_module(x + 0.018, module_y, w - 0.036, module_title, module_details, color)
            module_y -= 0.105

        ax.add_patch(
            FancyBboxPatch(
                (x + 0.018, y0 + 0.040),
                w - 0.036,
                0.062,
                boxstyle="round,pad=0.006,rounding_size=0.010",
                facecolor="white",
                edgecolor=color,
                lw=0.8,
                alpha=0.95,
                transform=ax.transAxes,
            )
        )
        ax.text(x + w / 2, y0 + 0.071, output, ha="center", va="center", fontsize=5.85, weight="bold", color=color, linespacing=0.95, transform=ax.transAxes)

        if i < len(phases) - 1:
            ymid = y0 + 0.315
            arrow = FancyArrowPatch((x + w + 0.004, ymid), (x + w + gap - 0.004, ymid), arrowstyle="-|>", mutation_scale=10, lw=1.05, color="#4B5563", transform=ax.transAxes)
            ax.add_patch(arrow)

    ax.add_patch(
        FancyBboxPatch(
            (0.030, 0.085),
            0.940,
            0.070,
            boxstyle="round,pad=0.006,rounding_size=0.012",
            facecolor="#FFFFFF",
            edgecolor="#CBD5E1",
            lw=0.9,
            transform=ax.transAxes,
        )
    )
    ax.text(0.047, 0.120, "Traceability layer:", ha="left", va="center", fontsize=6.9, weight="bold", color="#111827", transform=ax.transAxes)
    ax.text(
        0.205,
        0.120,
        "configuration files -> seeded simulations -> manifests -> trained models -> figures/tables -> held-out archive",
        ha="left",
        va="center",
        fontsize=6.1,
        color="#374151",
        transform=ax.transAxes,
    )
    ax.text(
        0.500,
        0.035,
        "Abbreviations: ST = supervised Transformer baseline; MF-PINN = multi-fidelity physics-regularized network; PI-MF-T = weakly physics-informed late-fusion multi-fidelity Transformer.",
        ha="center",
        va="center",
        fontsize=5.9,
        color="#374151",
        transform=ax.transAxes,
    )
    savefig(fig, "fig01_workflow")


def station_x_from_name(name: str) -> float | None:
    m = re.search(r"D(\d{2})", name)
    if m:
        return float(int(m.group(1)) * 10)
    return None


def plot_bridge_sensors() -> None:
    setup_style()
    manifest = pd.read_csv(DATASET / "manifest.csv")
    z = np.load(DATASET / manifest.iloc[0]["file"], allow_pickle=True)
    names = [str(x) for x in z["sensor_names"]]
    fig, ax = plt.subplots(figsize=(11.0, 4.2))
    ax.plot([0, 400], [0, 0], color="#111827", lw=3, label="deck")
    for px in (100, 300):
        ax.plot([px, px], [0, 85], color="#374151", lw=3)
        ax.scatter([px], [85], marker="^", color="#374151", s=35)
    anchors_p1 = [20, 40, 60, 80, 120, 140, 160, 180, 200]
    anchors_p2 = [200, 220, 240, 260, 280, 320, 340, 360, 380]
    for x in anchors_p1:
        ax.plot([100, x], [85, 0], color="#9CA3AF", lw=0.8, alpha=0.75)
    for x in anchors_p2:
        ax.plot([300, x], [85, 0], color="#9CA3AF", lw=0.8, alpha=0.75)

    groups = {
        "deck disp/accel": ([], [], "o", COLORS["blue"]),
        "pylon drift": ([], [], "^", COLORS["purple"]),
        "stay force": ([], [], "s", COLORS["green"]),
        "support": ([], [], "D", COLORS["red"]),
    }
    for name in names:
        if name.startswith("stay"):
            m = re.search(r"_(\d{3})_", name)
            x = float(int(m.group(1))) if m else 200.0
            groups["stay force"][0].append(x)
            groups["stay force"][1].append(6)
        elif name.startswith("drift_P1"):
            groups["pylon drift"][0].append(100)
            groups["pylon drift"][1].append(72 if name.endswith("_y") else 80)
        elif name.startswith("drift_P2"):
            groups["pylon drift"][0].append(300)
            groups["pylon drift"][1].append(72 if name.endswith("_y") else 80)
        elif name.startswith("sup_"):
            x = station_x_from_name(name)
            if x is not None:
                groups["support"][0].append(x)
                groups["support"][1].append(-6)
        else:
            x = station_x_from_name(name)
            if x is not None:
                groups["deck disp/accel"][0].append(x)
                groups["deck disp/accel"][1].append(10 if name.startswith("ax") else 3)

    for label, (xs, ys, marker, color) in groups.items():
        ax.scatter(xs, ys, marker=marker, color=color, edgecolor="white", lw=0.4, s=42, label=f"{label} ({len(xs)})", zorder=5, alpha=0.95)
    ax.set_xlim(-10, 410)
    ax.set_ylim(-15, 98)
    ax.set_xlabel("Longitudinal coordinate x (m)")
    ax.set_ylabel("Schematic elevation z (m)")
    ax.set_title("Bearing-support virtual sensor layout")
    ax.legend(ncol=4, loc="upper center", bbox_to_anchor=(0.5, -0.12), frameon=False)
    savefig(fig, "fig02_bridge_sensor_layout")


def plot_dataset_composition() -> None:
    setup_style()
    manifest = pd.read_csv(DATASET / "manifest.csv")
    counts = split_counts()
    source = manifest["sample_source"].value_counts().rename_axis("source").reset_index(name="count")
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.0), gridspec_kw={"width_ratios": [1.1, 1.0]})
    ax = axes[0]
    x = np.arange(len(counts))
    ax.bar(x, counts["MF"], color=COLORS["blue"], label="MF")
    ax.bar(x, counts["HF"], bottom=counts["MF"], color=COLORS["orange"], label="HF anchors")
    ax.set_xticks(x, counts["split"])
    ax.set_ylabel("Records")
    ax.set_title("Scenario-wise split and fidelity")
    for i, total in enumerate(counts["Total"]):
        ax.text(i, total + 2, str(int(total)), ha="center", va="bottom", fontsize=8)
    ax.legend(frameon=False)

    ax = axes[1]
    source = source.sort_values("count", ascending=True)
    ax.barh(source["source"], source["count"], color=COLORS["green"])
    ax.set_xlabel("Records")
    ax.set_title("Scenario source composition")
    for y, v in enumerate(source["count"]):
        ax.text(v + 1, y, str(int(v)), va="center", fontsize=8)
    fig.tight_layout()
    savefig(fig, "fig03_dataset_composition")


def plot_verification() -> None:
    setup_style()
    report = json.loads((STAGE2 / "verification_report.json").read_text(encoding="utf-8"))
    checks = report.get("checks", [])
    rows = []
    for c in checks:
        rows.append({"check": c["name"], "status": c["status"], "metric": float(c.get("metric", 0.0)), "tolerance": float(c.get("tolerance", 1.0))})
    df = pd.DataFrame(rows)
    df["ratio"] = df.apply(lambda r: abs(r["metric"]) / r["tolerance"] if r["tolerance"] else np.nan, axis=1)
    df = df.sort_values("ratio", ascending=True)
    colors = [COLORS["green"] if s == "PASS" else COLORS["orange"] for s in df["status"]]
    fig, ax = plt.subplots(figsize=(9.0, 5.2))
    ax.barh(np.arange(len(df)), df["ratio"].clip(lower=1e-8), color=colors)
    ax.axvline(1.0, color=COLORS["red"], lw=1.2, ls="--", label="tolerance")
    ax.set_xscale("log")
    ax.set_yticks(np.arange(len(df)), [s.replace("_", " ") for s in df["check"]])
    ax.set_xlabel("Absolute metric / tolerance")
    ax.set_title("Structural verification margins")
    ax.legend(frameon=False)
    savefig(fig, "fig04_structural_verification")


def plot_sensor_alternatives() -> None:
    setup_style()
    df = pd.read_csv(STAGE4_ALT / "alternative_comparison.csv")
    df = df.sort_values("score", ascending=True)
    fig, axes = plt.subplots(1, 3, figsize=(11.0, 3.8), sharey=True)
    labels = df["label"].str.replace("_", " ", regex=False)
    axes[0].barh(labels, df["score"], color=COLORS["blue"])
    axes[0].set_title("Identifiability score")
    axes[0].set_xlabel("Score")
    axes[1].barh(labels, df["confounded_count"], color=COLORS["red"])
    axes[1].set_title("Confounded signatures")
    axes[1].set_xlabel("Count")
    axes[2].barh(labels, df["n_sensors"], color=COLORS["green"])
    axes[2].set_title("Instrumentation")
    axes[2].set_xlabel("Sensors")
    fig.tight_layout()
    savefig(fig, "fig05_sensor_alternatives")


def plot_identifiability_heatmap() -> None:
    setup_style()
    df = pd.read_csv(STAGE4_ALT / "stay_dense" / "parameter_correlation.csv")
    params = sorted(pd.unique(pd.concat([df["param_i"], df["param_j"]])))
    pivot = df.pivot(index="param_i", columns="param_j", values="correlation").reindex(index=params, columns=params)
    labels = [p.replace("area_loss:", "A:").replace("prestress_loss:", "P:") for p in params]
    fig, ax = plt.subplots(figsize=(8.6, 7.6))
    im = ax.imshow(pivot.to_numpy(), cmap="coolwarm", vmin=-1, vmax=1)
    ax.set_xticks(np.arange(len(labels)), labels, rotation=90)
    ax.set_yticks(np.arange(len(labels)), labels)
    ax.set_title("Parameter-signature correlation: stay-force dense layout")
    cbar = fig.colorbar(im, ax=ax, shrink=0.80)
    cbar.set_label("Correlation")
    fig.tight_layout()
    savefig(fig, "fig06_identifiability_correlation")


def plot_hf_variants() -> None:
    setup_style()
    df = pd.read_csv(STAGE5B / "stage5b_variant_summary.csv")
    labels = df["short_name"].map(hf_variant_label)
    fig, axes = plt.subplots(1, 3, figsize=(11.0, 3.8))
    axes[0].bar(labels, df["decision_score"], color=COLORS["blue"])
    axes[0].set_title("Decision score")
    axes[0].tick_params(axis="x", rotation=20)
    axes[1].bar(labels, 100 * df["first_frequency_shift_vs_baseline"], color=COLORS["orange"])
    axes[1].set_title("First natural-frequency shift")
    axes[1].set_ylabel("% vs baseline")
    axes[1].tick_params(axis="x", rotation=20)
    axes[2].bar(labels, df["mean_separation_ratio"], color=COLORS["green"])
    axes[2].set_title("Area/prestress separation")
    axes[2].tick_params(axis="x", rotation=20)
    for ax in axes:
        ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    savefig(fig, "fig07_hf_variant_comparison")


def load_stage6_progression() -> pd.DataFrame:
    rows = []
    f = STAGE6 / "metrics" / "inverse_metrics.csv"
    if f.exists():
        df = pd.read_csv(f)
        r = df[(df["split"] == "blind") & (df["fidelity"] == "ALL")]
        if not r.empty:
            row = r.iloc[0]
            rows.append({"stage": "6A", "label": "Stage 6A\ninitial ROM-PINN", "param_f1": row["damage_f1"], "bearing_f1": np.nan, "field_mae_mm": row["field_mae_mm"]})
    for stage, label, file_path in [
        ("6B", "Stage 6B\nrobust", STAGE6B / "metrics" / "stage6b_metrics.csv"),
        ("6C", "Stage 6C\npairwise", STAGE6C / "metrics" / "stage6c_metrics.csv"),
        ("6D", "Stage 6D\nbearing support", STAGE6D / "layouts" / "bearing_support_seed_20260624" / "metrics" / "stage6c_metrics.csv"),
    ]:
        df = pd.read_csv(file_path)
        r = df[(df["split"] == "blind") & (df["fidelity"] == "ALL")]
        if not r.empty:
            row = r.iloc[0]
            rows.append({"stage": stage, "label": label, "param_f1": row["param_f1"], "bearing_f1": row.get("bearing_f1", np.nan), "field_mae_mm": row["field_mae_mm"]})
    return pd.DataFrame(rows)


def plot_stage6_progression() -> None:
    setup_style()
    df = load_stage6_progression()
    fig, ax1 = plt.subplots(figsize=(8.5, 4.2))
    x = np.arange(len(df))
    w = 0.36
    ax1.bar(x - w / 2, df["param_f1"], width=w, color=COLORS["blue"], label="Param. F1")
    ax1.bar(x + w / 2, df["bearing_f1"], width=w, color=COLORS["orange"], label="Bearing-stiff. F1")
    ax1.set_ylim(0, 1.05)
    ax1.set_ylabel("F1 score")
    ax1.set_xticks(x, df["label"])
    ax2 = ax1.twinx()
    ax2.plot(x, df["field_mae_mm"], color=COLORS["red"], marker="o", lw=1.8, label="Deck-response MAE")
    ax2.set_ylabel("Deck-response MAE (mm)")
    ax1.set_title("Inverse-identification progression across Stage 6 iterations")
    lines, labels = ax1.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax1.legend(lines + lines2, labels + labels2, frameon=False, loc="upper left")
    fig.tight_layout()
    savefig(fig, "fig08_stage6_progression")


def plot_stage7_baselines() -> None:
    setup_style()
    df = pd.read_csv(STAGE7 / "stage7_summary_stats.csv")
    blind = df[df["split"] == "blind"].copy()
    blind = blind.sort_values("param_f1_mean", ascending=True)
    labels = blind["method"].map(method_label)
    fig, ax = plt.subplots(figsize=(9.0, 5.2))
    xerr = np.vstack([blind["param_f1_mean"] - blind["param_f1_ci95_low"], blind["param_f1_ci95_high"] - blind["param_f1_mean"]])
    ax.barh(labels, blind["param_f1_mean"], color=COLORS["blue"], xerr=xerr, capsize=2)
    ax.set_xlim(0, 1.0)
    ax.set_xlabel("Held-out parameter F1")
    ax.set_title("Stage 7 baseline ranking with 95% confidence intervals")
    savefig(fig, "fig09_stage7_baseline_ranking")


def plot_stage8_hybrids() -> None:
    setup_style()
    df = pd.read_csv(STAGE8 / "stage8_summary_stats.csv")
    blind = apply_stage8_order(df[df["split"] == "blind"].copy())
    labels = blind["method"].map(method_label)
    fig, axes = plt.subplots(1, 2, figsize=(11.0, 4.2))
    x = np.arange(len(blind))
    axes[0].bar(x, blind["param_f1_mean"], color=COLORS["blue"])
    axes[0].errorbar(x, blind["param_f1_mean"], yerr=[blind["param_f1_mean"] - blind["param_f1_ci95_low"], blind["param_f1_ci95_high"] - blind["param_f1_mean"]], fmt="none", ecolor="#111827", capsize=2, lw=0.8)
    axes[0].set_ylim(0, 1.0)
    axes[0].set_title("Damage localization")
    axes[0].set_ylabel("Held-out parameter F1")
    axes[0].set_xticks(x, labels, rotation=35, ha="right")
    axes[1].bar(x, blind["field_mae_mm_mean"], color=COLORS["green"])
    axes[1].errorbar(x, blind["field_mae_mm_mean"], yerr=[blind["field_mae_mm_mean"] - blind["field_mae_mm_ci95_low"], blind["field_mae_mm_ci95_high"] - blind["field_mae_mm_mean"]], fmt="none", ecolor="#111827", capsize=2, lw=0.8)
    axes[1].set_title("Deck-response reconstruction")
    axes[1].set_ylabel("Held-out deck-response MAE (mm)")
    axes[1].set_xticks(x, labels, rotation=35, ha="right")
    fig.tight_layout()
    savefig(fig, "fig10_stage8_hybrid_bars")

    fig, ax = plt.subplots(figsize=(7.0, 5.2))
    ax.scatter(blind["field_mae_mm_mean"], blind["param_f1_mean"], s=180 * (1 - blind["param_false_positive_rate_mean"]), c=blind["bearing_f1_mean"], cmap="viridis", vmin=0.7, vmax=1.0, edgecolor="white", lw=0.8)
    offsets = {
        "pit_late_fusion": (8, 4),
        "transformer": (8, -12),
        "pit_no_physics": (8, 4),
        "pit_full": (8, 4),
        "pinn_full": (8, 4),
        "pit_no_multifidelity": (8, 4),
    }
    for _, row in blind.iterrows():
        ax.annotate(method_label(row["method"]), (row["field_mae_mm_mean"], row["param_f1_mean"]), xytext=offsets.get(row["method"], (5, 3)), textcoords="offset points", fontsize=8)
    ax.set_xlabel("Held-out deck-response MAE (mm)")
    ax.set_ylabel("Held-out parameter F1")
    ax.set_title("Stage 8 localization/reconstruction trade-off")
    cbar = fig.colorbar(ax.collections[0], ax=ax)
    cbar.set_label("Bearing-stiffness F1")
    savefig(fig, "fig11_stage8_pareto")


def plot_stage8_paired_tests() -> None:
    setup_style()
    df = pd.read_csv(STAGE8 / "stage8_paired_tests.csv")
    q = df[(df["split"] == "blind") & (df["metric"].isin(["param_f1", "bearing_f1", "field_mae_mm"]))].copy()
    q["method"] = q["method"].map(method_label)
    q["metric_label"] = q["metric"].map({"param_f1": "Param. F1", "bearing_f1": "Bearing-stiff. F1", "field_mae_mm": "Deck MAE"})
    pivot = q.pivot(index="method", columns="metric_label", values="mean_difference_reference_minus_method")
    pivot = pivot.loc[[m for m in ["ST", "PI-MF-T no phys.", "hard PI-MF-T", "MF-PINN", "PI-MF-T no HF"] if m in pivot.index]]
    fig, ax = plt.subplots(figsize=(8.8, 4.5))
    metrics = ["Param. F1", "Bearing-stiff. F1", "Deck MAE"]
    x = np.arange(len(pivot.index))
    width = 0.24
    for i, metric in enumerate(metrics):
        vals = pivot[metric] if metric in pivot else np.zeros(len(pivot))
        ax.bar(x + (i - 1) * width, vals, width=width, label=metric)
    ax.axhline(0, color="#111827", lw=0.9)
    ax.set_xticks(x, pivot.index, rotation=25, ha="right")
    ax.set_ylabel("PI-MF-T minus method")
    ax.set_title("Paired held-out differences relative to PI-MF-T")
    ax.legend(frameon=False, ncol=3)
    fig.tight_layout()
    savefig(fig, "fig12_stage8_paired_differences")


def plot_continuous_inverse_diagnostics() -> None:
    setup_style()
    df = pd.read_csv(STAGE8 / "stage8_summary_stats.csv")
    rows = df[(df["method"] == "pit_late_fusion") & (df["split"].isin(["test", "blind"]))].copy()
    rows["plot_split"] = rows["split"].map({"test": "Test", "blind": "Held-out"})
    rows = rows.set_index("plot_split").reindex(["Test", "Held-out"])

    fig, axes = plt.subplots(1, 3, figsize=(12.5, 3.8))

    mechanisms = [
        ("area_mae_positive_pct_mean", "Area"),
        ("prestress_mae_positive_pct_mean", "Prestress"),
        ("deck_mae_positive_pct_mean", "Deck"),
        ("pylon_mae_positive_pct_mean", "Pylon"),
        ("bearing_mae_positive_pct_mean", "Bearing"),
    ]
    x = np.arange(len(mechanisms))
    width = 0.36
    for i, split in enumerate(["Test", "Held-out"]):
        vals = [rows.loc[split, col] if split in rows.index else np.nan for col, _ in mechanisms]
        axes[0].bar(x + (i - 0.5) * width, vals, width=width, label=split, color=COLORS["blue"] if i == 0 else COLORS["green"], alpha=0.88)
    axes[0].set_xticks(x, [label for _, label in mechanisms], rotation=25, ha="right")
    axes[0].set_ylabel("Positive severity MAE (pp)")
    axes[0].set_title("Continuous damage severity")
    axes[0].legend(frameon=False, fontsize=8)

    diag = [
        ("load_scale_mae_mean", r"$\lambda_P$ x100", 100.0),
        ("temperature_mae_C_mean", r"$T_u$ (C)", 1.0),
        ("deck_gradient_mae_C_mean", r"$G_T$ (C)", 1.0),
        ("pod_coeff_rmse_mm_mean", "POD RMSE (mm)", 1.0),
    ]
    x2 = np.arange(len(diag))
    for i, split in enumerate(["Test", "Held-out"]):
        vals = [(rows.loc[split, col] * scale) if split in rows.index else np.nan for col, _, scale in diag]
        axes[1].bar(x2 + (i - 0.5) * width, vals, width=width, label=split, color=COLORS["orange"] if i == 0 else COLORS["gray"], alpha=0.88)
    axes[1].set_xticks(x2, [label for _, label, _ in diag], rotation=25, ha="right")
    axes[1].set_ylabel("Error scale")
    axes[1].set_title("Nuisance and POD recovery")

    levels = [
        ("low_damage_param_f1_mean", "Low"),
        ("medium_damage_param_f1_mean", "Medium"),
        ("high_damage_param_f1_mean", "High"),
    ]
    x3 = np.arange(len(levels))
    for i, split in enumerate(["Test", "Held-out"]):
        vals = [rows.loc[split, col] if split in rows.index else np.nan for col, _ in levels]
        axes[2].bar(x3 + (i - 0.5) * width, vals, width=width, label=split, color=COLORS["blue"] if i == 0 else COLORS["green"], alpha=0.88)
    axes[2].set_xticks(x3, [label for _, label in levels])
    axes[2].set_ylim(0, 1.05)
    axes[2].set_ylabel("Parameter F1")
    axes[2].set_title("Detection by damage level")

    for ax in axes:
        ax.grid(axis="y", alpha=0.22)
    fig.tight_layout()
    savefig(fig, "fig13_continuous_inverse_diagnostics")


def plot_increment_and_noisy_reference() -> None:
    setup_style()
    clean = pd.read_csv(STAGE8 / "stage8_summary_stats.csv")
    noisy = pd.read_csv(STAGE8_NOISY / "stage8_summary_stats.csv")
    rows = []
    for label, df in [("Clean D0", clean), ("Noisy D0", noisy)]:
        for method in ["pit_late_fusion", "transformer"]:
            r = df[(df["split"] == "blind") & (df["method"] == method)].iloc[0]
            rows.append(
                {
                    "reference": label,
                    "method": method_label(method),
                    "param_f1": r["param_f1_mean"],
                    "field_delta_mae": r["field_delta_mae_mm_mean"],
                    "intact_baseline_mae": r["intact_baseline_mae_mm_mean"],
                    "skill": r["field_delta_skill_vs_intact_mean"],
                }
            )
    q = pd.DataFrame(rows)
    fig, axes = plt.subplots(1, 2, figsize=(10.8, 4.0))
    x = np.arange(2)
    width = 0.24
    for i, method in enumerate(["PI-MF-T", "ST"]):
        vals = q[q["method"] == method].set_index("reference").loc[["Clean D0", "Noisy D0"], "field_delta_mae"]
        axes[0].bar(x + (i - 0.5) * width, vals, width=width, label=method, color=COLORS["blue"] if method == "PI-MF-T" else COLORS["orange"])
    base = q.drop_duplicates("reference").set_index("reference").loc[["Clean D0", "Noisy D0"], "intact_baseline_mae"]
    axes[0].plot(x, base, color=COLORS["red"], marker="o", lw=1.7, label=r"Trivial $\hat{u}=u^0$")
    axes[0].set_xticks(x, ["Clean D0", "Noisy D0"])
    axes[0].set_ylabel("Damage-increment MAE (mm)")
    axes[0].set_title("Increment reconstruction vs intact baseline")
    axes[0].legend(frameon=False, fontsize=8)
    axes[0].grid(axis="y", alpha=0.22)

    for i, method in enumerate(["PI-MF-T", "ST"]):
        vals = q[q["method"] == method].set_index("reference").loc[["Clean D0", "Noisy D0"], "param_f1"]
        axes[1].bar(x + (i - 0.5) * width, vals, width=width, label=method, color=COLORS["green"] if method == "PI-MF-T" else COLORS["gray"])
    axes[1].set_xticks(x, ["Clean D0", "Noisy D0"])
    axes[1].set_ylim(0, 1.0)
    axes[1].set_ylabel("Held-out parameter F1")
    axes[1].set_title("Reference-noise audit")
    axes[1].grid(axis="y", alpha=0.22)
    fig.tight_layout()
    savefig(fig, "fig14_increment_and_noisy_reference")


def plot_cable_force_audit() -> None:
    setup_style()
    df = pd.read_csv(CABLE_FORCE_AUDIT)
    df = df.sort_values("cable")
    fig, ax = plt.subplots(figsize=(10.5, 4.2))
    x = np.arange(len(df))
    ax.plot(x, df["N_MF_over_target"], color=COLORS["orange"], marker="o", ms=3, lw=1.2, label="MF / target")
    ax.plot(x, df["N_HF_over_target"], color=COLORS["blue"], marker="o", ms=3, lw=1.2, label="HF / target")
    ax.axhline(1.0, color="#111827", lw=0.9)
    ax.fill_between(x, 0.95, 1.05, color=COLORS["green"], alpha=0.12, label="+-5% band")
    ax.set_xticks(x[::2], df["cable"].iloc[::2], rotation=55, ha="right")
    ax.set_ylabel("Axial-force ratio")
    ax.set_title("Cable force scale audit")
    ax.legend(frameon=False, ncol=3)
    ax.grid(axis="y", alpha=0.22)
    fig.tight_layout()
    savefig(fig, "fig15_cable_force_audit")


def make_tables() -> None:
    setup = pd.DataFrame(
        [
            ("Geometry", "Total length", "400 m"),
            ("Geometry", "Main / side spans", "200 m / 100 m"),
            ("Geometry", "Deck width", "16 m"),
            ("Model", "MF topology", "145 nodes, 226 elements, 36 stay cables"),
            ("Fidelity", "LF / MF / HF deck step", "20 m / 10 m / 5 m"),
            ("Loading", "Vehicle positions", "9 per paired record"),
            ("Sensors", "Final bearing-support layout", "51 virtual channels"),
            ("Dataset", "Records", "424 total: 408 MF and 16 HF"),
        ],
        columns=["category", "item", "value"],
    )
    write_latex_table(setup, "tab01_model_setup.tex", "Model and dataset setup used in the numerical benchmark.", "tab:model_setup", ["category", "item", "value"], ["Category", "Item", "Value"], align="lll")

    vrows = pd.DataFrame(
        [
            ("Closed-form components", "PASS", 2.18575e-16, "beam, truss and bearing"),
            ("Dead-load reactions", "PASS", 1.69260e-16, "global equilibrium"),
            ("Service symmetry", "PASS", 2.18571e-16, "left/right response"),
            ("Mesh convergence", "PASS", 0.002142, "service displacement"),
            ("Modal convergence", "PASS", 0.006088, "first modes"),
            ("Cable service checks", "WARN", 0.056643, "force scale warning"),
        ],
        columns=["check", "status", "metric", "scope"],
    )
    write_latex_table(vrows, "tab02_verification.tex", "Structural verification summary for the MF bridge model.", "tab:verification_generated", ["check", "status", "metric", "scope"], ["Check", "Status", "Metric", "Scope"], {"metric": 4}, align="llcl")

    counts = split_counts()
    write_latex_table(counts, "tab03_dataset_splits.tex", "Scenario-wise split and fidelity composition of the paired benchmark.", "tab:dataset_splits", ["split", "MF", "HF", "Total"], ["Split", "MF", "HF", "Total"], {"MF": 0, "HF": 0, "Total": 0}, align="lccc")

    manifest = pd.read_csv(DATASET / "manifest.csv")
    mechanism_cols = {
        "area": [c for c in manifest.columns if c.startswith("area_loss:")],
        "prestress": [c for c in manifest.columns if c.startswith("prestress_loss:")],
        "deck": [c for c in manifest.columns if c.startswith("deck_loss:")],
        "pylon": [c for c in manifest.columns if c.startswith("pylon_loss:")],
        "bearing": ["bearing_stiffness_loss"],
    }
    mech_rows = []
    for split in ["train", "validation", "test", "blind"]:
        sub = manifest[manifest["split"] == split]
        row = {"split": split_label(split), "records": len(sub)}
        for name, cols in mechanism_cols.items():
            row[name] = int((sub[cols].max(axis=1) >= 0.05).sum()) if len(sub) else 0
        mech_rows.append(row)
    mech = pd.DataFrame(mech_rows)
    write_latex_table(mech, "tab04_mechanism_split_counts.tex", "Mechanism-positive records in the balanced final dataset.", "tab:mechanism_split_counts", ["split", "records", "area", "prestress", "deck", "pylon", "bearing"], ["Split", "Records", "Area", "Prest.", "Deck", "Pylon", "Bearing"], {"records": 0, "area": 0, "prestress": 0, "deck": 0, "pylon": 0, "bearing": 0}, align="lcccccc")

    alt = pd.read_csv(STAGE4_ALT / "alternative_comparison.csv").sort_values("score", ascending=False)
    alt["label"] = alt["label"].str.replace("_", " ", regex=False)
    write_latex_table(alt, "tab04_sensor_alternatives.tex", "Sensor-layout alternatives from the identifiability study.", "tab:sensor_alternatives_generated", ["label", "n_sensors", "score", "confounded_count", "mean_area_prestress_separation_z"], ["Layout", "Sensors", "Score", "Conf.", "Mean sep. z"], {"n_sensors": 0, "score": 2, "confounded_count": 0, "mean_area_prestress_separation_z": 1}, align="lcccc")

    hf = pd.read_csv(STAGE5B / "stage5b_variant_summary.csv")
    hf["short_name"] = hf["short_name"].map(hf_variant_label)
    hf["freq_shift_pct"] = 100 * hf["first_frequency_shift_vs_baseline"]
    write_latex_table(hf, "tab05_hf_variants.tex", "High-fidelity model variants evaluated before the final inverse experiments.", "tab:hf_variants", ["short_name", "nodes", "elements", "total_cable_segments", "mean_separation_ratio", "freq_shift_pct", "decision_score"], ["Variant", "Nodes", "Elems.", "Cable seg.", "Sep.", "Freq. shift (\\%)", "Score"], {"nodes": 0, "elements": 0, "total_cable_segments": 0, "mean_separation_ratio": 3, "freq_shift_pct": 1, "decision_score": 1}, align="lcccccc")

    prog = load_stage6_progression()
    prog["stage_label"] = prog["stage"] + " " + prog["label"].str.replace("\n", " ", regex=False)
    write_latex_table(prog, "tab06_stage6_progression.tex", "Progression of inverse-identification performance across Stage 6 iterations.", "tab:stage6_progression", ["stage_label", "param_f1", "bearing_f1", "field_mae_mm"], ["Stage", "Param. F1", "B-stiff. F1", "Deck MAE (mm)"], {"param_f1": 3, "bearing_f1": 3, "field_mae_mm": 3}, align="lccc")

    s7 = pd.read_csv(STAGE7 / "stage7_summary_stats.csv")
    s7 = s7[s7["split"] == "blind"].sort_values("param_f1_mean", ascending=False)
    s7["ci"] = s7.apply(lambda r: f"[{r['param_f1_ci95_low']:.3f}, {r['param_f1_ci95_high']:.3f}]", axis=1)
    s7["method"] = s7["method"].map(method_label)
    write_latex_table(s7, "tab07_stage7_baselines.tex", "Stage 7 held-out ranking of baselines and ablations over 30 paired runs.", "tab:stage7_baselines_generated", ["method", "param_f1_mean", "ci", "bearing_f1_mean", "param_false_positive_rate_mean", "field_mae_mm_mean"], ["Method", "Param. F1", "95\\% CI", "B-stiff. F1", "FPR", "Deck MAE"], {"param_f1_mean": 3, "bearing_f1_mean": 3, "param_false_positive_rate_mean": 3, "field_mae_mm_mean": 3}, align=r"@{}>{\raggedright\arraybackslash}Xccccc@{}", size=r"\scriptsize", tabularx=True)

    s8 = pd.read_csv(STAGE8 / "stage8_summary_stats.csv")
    s8 = apply_stage8_order(s8[s8["split"] == "blind"])
    s8["ci"] = s8.apply(lambda r: f"[{r['param_f1_ci95_low']:.3f}, {r['param_f1_ci95_high']:.3f}]", axis=1)
    s8["method"] = s8["method"].map(method_label)
    write_latex_table(s8, "tab08_stage8_hybrids.tex", "Stage 8 held-out comparison of PI-MF-T variants over 30 paired runs.", "tab:stage8_hybrids_generated", ["method", "param_f1_mean", "ci", "bearing_f1_mean", "param_false_positive_rate_mean", "field_mae_mm_mean", "runtime_s_mean"], ["Method", "Param. F1", "95\\% CI", "B-stiff. F1", "FPR", "Deck MAE", "s/run"], {"param_f1_mean": 3, "bearing_f1_mean": 3, "param_false_positive_rate_mean": 3, "field_mae_mm_mean": 3, "runtime_s_mean": 2}, align=r"@{}>{\raggedright\arraybackslash}Xcccccc@{}", size=r"\scriptsize", tabularx=True)

    p8 = pd.read_csv(STAGE8 / "stage8_paired_tests.csv")
    p8 = p8[(p8["split"] == "blind") & (p8["metric"].isin(["param_f1", "bearing_f1", "field_mae_mm"]))].copy()
    p8 = p8[p8["method"].isin(["transformer", "pit_full", "pit_no_physics", "pinn_full", "pit_no_multifidelity"])]
    p8["method"] = p8["method"].map(method_label)
    p8["metric"] = p8["metric"].map({"param_f1": "Param. F1", "bearing_f1": "Bearing-stiff. F1", "field_mae_mm": "Deck MAE"})
    write_latex_table(p8, "tab09_stage8_paired_tests.tex", "Paired held-out differences using late fusion as the reference method.", "tab:stage8_paired_tests_generated", ["method", "metric", "mean_difference_reference_minus_method", "paired_t_pvalue", "wilcoxon_pvalue", "cohen_dz"], ["Method", "Metric", "Delta", "p t-test", "p Wilcoxon", "$d_z$"], {"mean_difference_reference_minus_method": 3, "paired_t_pvalue": 2, "wilcoxon_pvalue": 2, "cohen_dz": 3}, align="llcccc")

    clean = pd.read_csv(STAGE8 / "stage8_summary_stats.csv")
    noisy = pd.read_csv(STAGE8_NOISY / "stage8_summary_stats.csv")
    audit_rows = []
    for reference, df in [("clean D0", clean), ("noisy D0", noisy)]:
        for method in ["pit_late_fusion", "transformer"]:
            r = df[(df["split"] == "blind") & (df["method"] == method)].iloc[0]
            audit_rows.append(
                {
                    "reference": reference,
                    "method": method_label(method),
                    "param_f1": r["param_f1_mean"],
                    "bearing_f1": r["bearing_f1_mean"],
                    "delta_mae": r["field_delta_mae_mm_mean"],
                    "trivial_mae": r["intact_baseline_mae_mm_mean"],
                    "skill": r["field_delta_skill_vs_intact_mean"],
                }
            )
    audit = pd.DataFrame(audit_rows)
    write_latex_table(audit, "tab10_increment_noisy_audit.tex", "Damage-increment reconstruction and noisy-intact-reference audit on the balanced held-out set. Displacement errors are reported in mm.", "tab:increment_noisy_audit", ["reference", "method", "param_f1", "bearing_f1", "delta_mae", "trivial_mae", "skill"], ["Ref.", "Method", "Param. F1", "B-stiff. F1", "$\\Delta u$ MAE", "$u^0$ MAE", "Skill"], {"param_f1": 3, "bearing_f1": 3, "delta_mae": 3, "trivial_mae": 3, "skill": 3}, align=r"@{}>{\raggedright\arraybackslash}p{0.13\textwidth}>{\raggedright\arraybackslash}Xccccc@{}", size=r"\scriptsize", tabularx=True)

    cable = pd.read_csv(CABLE_FORCE_AUDIT)
    cable["N_target_kN"] = cable["N_target_kN"].round(0)
    cable["N_MF_kN"] = cable["N_MF_kN"].round(0)
    cable["N_HF_kN"] = cable["N_HF_kN"].round(0)
    write_latex_table(cable, "tab11_cable_force_audit.tex", "Cable-by-cable axial-force scale audit for the MF and form-found HF states.", "tab:cable_force_audit", ["cable", "N_target_kN", "N_MF_kN", "N_HF_kN", "N_MF_over_target", "N_HF_over_target"], ["Cable", "$N_t$", "$N_{MF}$", "$N_{HF}$", "MF/$N_t$", "HF/$N_t$"], {"N_target_kN": 0, "N_MF_kN": 0, "N_HF_kN": 0, "N_MF_over_target": 3, "N_HF_over_target": 3}, align="lccccc", size=r"\scriptsize")

    inputs = [p.name for p in sorted(TAB_DIR.glob("tab*.tex"))]
    (TAB_DIR / "all_tables_input.tex").write_text("\n".join(rf"\input{{tables/{name}}}" for name in inputs) + "\n", encoding="utf-8")


def write_index() -> None:
    figures = sorted(FIG_DIR.glob("*.pdf"))
    tables = sorted(TAB_DIR.glob("tab*.tex"))
    lines = [
        "# Generated article assets",
        "",
        "All figures are available as both PDF and PNG. Tables are standalone LaTeX snippets using `booktabs`.",
        "",
        "## Figures",
        "",
    ]
    descriptions = {
        "fig01_workflow": "Methodology pipeline schematic.",
        "fig02_bridge_sensor_layout": "Bridge and final bearing-support sensor layout.",
        "fig03_dataset_composition": "Dataset splits, fidelity anchors and scenario-source composition.",
        "fig04_structural_verification": "Verification metric-to-tolerance margins.",
        "fig05_sensor_alternatives": "Stage 4 sensor-layout comparison.",
        "fig06_identifiability_correlation": "Stay-dense parameter-signature correlation heatmap.",
        "fig07_hf_variant_comparison": "Stage 5B HF physics variant comparison.",
        "fig08_stage6_progression": "Stage 6 inverse-model iteration progression.",
        "fig09_stage7_baseline_ranking": "Stage 7 baseline ranking with confidence intervals.",
        "fig10_stage8_hybrid_bars": "Stage 8 F1 and deck-response-MAE bar comparison.",
        "fig11_stage8_pareto": "Stage 8 localization/reconstruction trade-off plot.",
        "fig12_stage8_paired_differences": "Stage 8 paired differences relative to PI-MF-T.",
        "fig13_continuous_inverse_diagnostics": "Continuous inverse diagnostics for severity, nuisance variables and POD coordinates.",
        "fig14_increment_and_noisy_reference": "Damage-increment reconstruction and noisy-reference audit.",
        "fig15_cable_force_audit": "Cable force scale audit for MF and HF states.",
    }
    for fig in figures:
        stem = fig.stem
        lines.append(f"- `{fig.relative_to(ARTICLE_DIR)}`: {descriptions.get(stem, '')}")
    lines.extend(["", "## Tables", ""])
    for tab in tables:
        lines.append(f"- `{tab.relative_to(ARTICLE_DIR)}`")
    lines.extend(
        [
            "",
            "## Suggested compact set",
            "",
            "For a short Engineering Structures article, start with figures 01, 02, 03, 09, 10, 13 and 14.",
            "For tables, start with 01, 02, 03, 04, 07, 08 and 10. Keep the cable-force table as appendix/supplement if space is tight.",
            "",
        ]
    )
    (ARTICLE_DIR / "generated_assets_index.md").write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    setup_style()
    plot_workflow()
    plot_bridge_sensors()
    plot_dataset_composition()
    plot_verification()
    plot_sensor_alternatives()
    plot_identifiability_heatmap()
    plot_hf_variants()
    plot_stage6_progression()
    plot_stage7_baselines()
    plot_stage8_hybrids()
    plot_stage8_paired_tests()
    plot_continuous_inverse_diagnostics()
    plot_increment_and_noisy_reference()
    plot_cable_force_audit()
    make_tables()
    write_index()
    print(json.dumps({"figures": len(list(FIG_DIR.glob("*.pdf"))), "tables": len(list(TAB_DIR.glob("tab*.tex"))), "index": str(ARTICLE_DIR / "generated_assets_index.md")}, indent=2))


if __name__ == "__main__":
    main()
