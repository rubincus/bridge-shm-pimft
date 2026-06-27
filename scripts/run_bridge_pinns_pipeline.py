"""Command-line entry point for the OpenSees/PyTorch bridge experiments."""

from __future__ import annotations

from pathlib import Path
import argparse
import json

import numpy as np

from bridge_pinns import Scenario, default_sensor_layout, run_scenario
from bridge_pinns.identifiability import compare_sensor_alternatives, package_identifiability, run_identifiability_analysis
from bridge_pinns.pilot import package_controlled_pilot, run_controlled_pilot
from bridge_pinns.rom_pinn import train_reduced_pinn
from bridge_pinns.scenarios import sample_scenarios, write_dataset
from bridge_pinns.stage5 import package_stage5, run_stage5_physics_upgrade
from bridge_pinns.stage5b import package_stage5b, run_stage5b_physics_alternatives
from bridge_pinns.stage6 import package_stage6, run_stage6_inverse_multifidelity
from bridge_pinns.stage6b import package_stage6b, run_stage6b_robust_localization
from bridge_pinns.stage6c import package_stage6c, run_stage6c_pairwise_specialists
from bridge_pinns.stage6d import package_stage6d, run_stage6d_bearing_ablation
from bridge_pinns.stage7 import DEFAULT_METHODS, package_stage7, run_stage7_statistics
from bridge_pinns.stage8 import DEFAULT_STAGE8_METHODS, package_stage8, run_stage8_physics_transformer
from bridge_pinns.stage9_z24 import DEFAULT_METHODS as DEFAULT_STAGE9_METHODS
from bridge_pinns.stage9_z24 import package_stage9_z24, run_stage9_z24_experimental_validation
from bridge_pinns.verification import run_stage2_verification_suite, run_verification_suite


def cmd_scenario(args: argparse.Namespace) -> None:
    scenario = Scenario(
        scenario_id=args.scenario_id,
        speed_mps=args.speed,
        load_scale=args.load_scale,
        lane=args.lane,
        noise_snr_db=args.noise_snr,
        dropout_rate=args.dropout,
        seed=args.seed,
    )
    result = run_scenario(scenario=scenario, n_steps=args.steps, include_noise=not args.no_noise)
    output = Path(args.output_dir)
    output.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        output / f"{scenario.scenario_id}.npz",
        time=result.time,
        vehicle_front_x=result.vehicle_front_x,
        deck_uz=result.deck_uz,
        sensors=np.column_stack([result.sensors[name] for name in result.sensors]),
        sensor_names=np.array(list(result.sensors)),
        modal_frequencies_hz=result.modal_frequencies_hz,
    )
    print(
        json.dumps(
            {
                "scenario_id": scenario.scenario_id,
                "steps": args.steps,
                "max_downward_deck_uz_m": float(np.nanmin(result.deck_uz)),
                "first_frequency_hz": float(result.modal_frequencies_hz[0]) if len(result.modal_frequencies_hz) else None,
                "output": str(output / f"{scenario.scenario_id}.npz"),
            },
            indent=2,
        )
    )


def cmd_dataset(args: argparse.Namespace) -> None:
    scenarios = sample_scenarios(args.n, seed=args.seed)
    manifest = write_dataset(
        scenarios,
        args.output_dir,
        n_steps=args.steps,
        include_noise=not args.no_noise,
        layout=default_sensor_layout(),
    )
    print(json.dumps({"n_scenarios": args.n, "manifest": str(manifest)}, indent=2))


def cmd_train_pinn(args: argparse.Namespace) -> None:
    metrics = train_reduced_pinn(
        args.dataset_dir,
        args.output_dir,
        rank=args.rank,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        physics_weight=args.physics_weight,
        seed=args.seed,
    )
    print(json.dumps(metrics, indent=2))


def cmd_verify(args: argparse.Namespace) -> None:
    report = run_verification_suite(args.output_dir, traffic_steps=args.steps)
    payload = report.to_dict()
    payload["output_dir"] = args.output_dir
    print(json.dumps(payload, indent=2))
    if report.has_failures() or (args.strict and report.has_warnings()):
        raise SystemExit(1)


def cmd_verify_stage2(args: argparse.Namespace) -> None:
    report = run_stage2_verification_suite(args.output_dir, traffic_steps=args.steps)
    payload = report.to_dict()
    payload["output_dir"] = args.output_dir
    print(json.dumps(payload, indent=2))
    if report.has_failures() or (args.strict and report.has_warnings()):
        raise SystemExit(1)


def cmd_pilot_stage3(args: argparse.Namespace) -> None:
    summary = run_controlled_pilot(
        args.output_dir,
        n_scenarios=args.n,
        n_steps=args.steps,
        seed=args.seed,
        rank=args.rank,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        physics_weight=args.physics_weight,
        reuse_dataset=args.reuse_dataset,
    )
    if args.package_dir:
        summary["package"] = package_controlled_pilot(args.output_dir, args.package_dir)
    print(json.dumps(summary, indent=2))


def cmd_identifiability_stage4(args: argparse.Namespace) -> None:
    severities = tuple(float(x) for x in args.severities.split(",") if x.strip())
    targets = tuple(x.strip() for x in args.targets.split(",") if x.strip()) if args.targets else None
    summary = run_identifiability_analysis(
        args.output_dir,
        n_steps=args.steps,
        severities=severities,
        targets=targets if targets else __import__("bridge_pinns.scenarios", fromlist=["DAMAGE_CABLES"]).DAMAGE_CABLES,
        snr_db=args.snr,
        detection_z=args.detection_z,
    )
    if args.package_dir:
        summary["package"] = package_identifiability(args.output_dir, args.package_dir)
    print(json.dumps(summary, indent=2))


def cmd_compare_sensors_stage4(args: argparse.Namespace) -> None:
    severities = tuple(float(x) for x in args.severities.split(",") if x.strip())
    targets = tuple(x.strip() for x in args.targets.split(",") if x.strip()) if args.targets else None
    alternatives = tuple(x.strip() for x in args.alternatives.split(",") if x.strip())
    summary = compare_sensor_alternatives(
        args.output_dir,
        n_steps=args.steps,
        severities=severities,
        targets=targets if targets else __import__("bridge_pinns.scenarios", fromlist=["DAMAGE_CABLES"]).DAMAGE_CABLES,
        snr_db=args.snr,
        detection_z=args.detection_z,
        alternatives=alternatives,
    )
    if args.package_dir:
        summary["package"] = package_identifiability(args.output_dir, args.package_dir)
    print(json.dumps(summary, indent=2))


def cmd_stage5_physics(args: argparse.Namespace) -> None:
    summary = run_stage5_physics_upgrade(
        args.output_dir,
        n_steps=args.steps,
        selective_steps=args.selective_steps,
        seed=args.seed,
    )
    if args.package_dir:
        summary["package"] = package_stage5(args.output_dir, args.package_dir)
    print(json.dumps(summary, indent=2))


def cmd_stage5b_compare(args: argparse.Namespace) -> None:
    summary = run_stage5b_physics_alternatives(
        args.output_dir,
        n_steps=args.steps,
        selective_steps=args.selective_steps,
        seed=args.seed,
    )
    if args.package_dir:
        summary["package"] = package_stage5b(args.output_dir, args.package_dir)
    print(json.dumps(summary, indent=2))


def cmd_stage6_inverse(args: argparse.Namespace) -> None:
    summary = run_stage6_inverse_multifidelity(
        args.output_dir,
        n_mf=args.n_mf,
        n_hf=args.n_hf,
        n_steps=args.steps,
        rank=args.rank,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        seed=args.seed,
        reuse_dataset=args.reuse_dataset,
    )
    if args.package_dir:
        summary["package"] = package_stage6(args.output_dir, args.package_dir)
    print(json.dumps(summary, indent=2))


def cmd_stage6b_robust(args: argparse.Namespace) -> None:
    summary = run_stage6b_robust_localization(
        args.output_dir,
        positives_per_param=args.positives_per_param,
        n_d0=args.n_d0,
        n_combo=args.n_combo,
        n_hf=args.n_hf,
        n_steps=args.steps,
        rank=args.rank,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        seed=args.seed,
        reuse_dataset=args.reuse_dataset,
    )
    if args.package_dir:
        summary["package"] = package_stage6b(args.output_dir, args.package_dir)
    print(json.dumps(summary, indent=2))


def cmd_stage6c_pairwise(args: argparse.Namespace) -> None:
    summary = run_stage6c_pairwise_specialists(
        args.output_dir,
        positives_per_param=args.positives_per_param,
        n_d0=args.n_d0,
        n_combo=args.n_combo,
        n_hf=args.n_hf,
        n_steps=args.steps,
        rank=args.rank,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        seed=args.seed,
        layout_name=args.layout_name,
        target_param_fpr=args.target_param_fpr,
        target_scenario_fpr=args.target_scenario_fpr,
        reuse_dataset=args.reuse_dataset,
        include_baseline_noise=args.noisy_baseline_reference,
    )
    if args.package_dir:
        summary["package"] = package_stage6c(args.output_dir, args.package_dir)
    print(json.dumps(summary, indent=2))


def cmd_stage6d_bearing(args: argparse.Namespace) -> None:
    layouts = tuple(x.strip() for x in args.layouts.split(",") if x.strip())
    seeds = tuple(int(x.strip()) for x in args.seeds.split(",") if x.strip())
    summary = run_stage6d_bearing_ablation(
        args.output_dir,
        layouts=layouts,
        seeds=seeds,
        positives_per_param=args.positives_per_param,
        n_d0=args.n_d0,
        n_combo=args.n_combo,
        n_bearing=args.n_bearing,
        n_hf=args.n_hf,
        n_steps=args.steps,
        rank=args.rank,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        target_param_fpr=args.target_param_fpr,
        target_scenario_fpr=args.target_scenario_fpr,
        reuse_dataset=args.reuse_dataset,
        include_baseline_noise=args.noisy_baseline_reference,
    )
    if args.package_dir:
        summary["package"] = package_stage6d(args.output_dir, args.package_dir)
    print(json.dumps(summary, indent=2))


def cmd_stage7_stats(args: argparse.Namespace) -> None:
    methods = tuple(x.strip() for x in args.methods.split(",") if x.strip())
    summary = run_stage7_statistics(
        args.output_dir,
        dataset_dir=args.dataset_dir or None,
        methods=methods,
        n_runs=args.n_runs,
        base_seed=args.seed,
        rank=args.rank,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        target_param_fpr=args.target_param_fpr,
        reuse_dataset=args.reuse_dataset,
    )
    if args.package_dir:
        summary["package"] = package_stage7(args.output_dir, args.package_dir)
    print(json.dumps(summary, indent=2))


def cmd_stage8_hybrid(args: argparse.Namespace) -> None:
    methods = tuple(x.strip() for x in args.methods.split(",") if x.strip())
    summary = run_stage8_physics_transformer(
        args.output_dir,
        dataset_dir=args.dataset_dir or None,
        methods=methods,
        n_runs=args.n_runs,
        base_seed=args.seed,
        rank=args.rank,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        target_param_fpr=args.target_param_fpr,
        reuse_dataset=args.reuse_dataset,
    )
    if args.package_dir:
        summary["package"] = package_stage8(args.output_dir, args.package_dir)
    print(json.dumps(summary, indent=2))


def cmd_stage9_z24(args: argparse.Namespace) -> None:
    methods = tuple(x.strip() for x in args.methods.split(",") if x.strip())
    summary = run_stage9_z24_experimental_validation(
        args.output_dir,
        raw_dir=args.raw_dir or None,
        feature_dir=args.feature_dir or None,
        methods=methods,
        n_runs=args.n_runs,
        base_seed=args.seed,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        rank=args.rank,
        sensor_stride=args.sensor_stride,
        target_fpr=args.target_fpr,
        split_scheme=args.split_scheme,
        download=not args.no_download,
        force_features=args.force_features,
    )
    if args.package_dir:
        summary["package"] = package_stage9_z24(args.output_dir, args.package_dir)
    print(json.dumps(summary, indent=2))


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="OpenSees/PyTorch bridge PINN pipeline")
    sub = parser.add_subparsers(dest="cmd", required=True)

    scenario = sub.add_parser("scenario", help="Run one moving-load scenario")
    scenario.add_argument("--scenario-id", default="smoke")
    scenario.add_argument("--steps", type=int, default=11)
    scenario.add_argument("--speed", type=float, default=18.0)
    scenario.add_argument("--load-scale", type=float, default=1.0)
    scenario.add_argument("--lane", choices=["left", "center", "right"], default="center")
    scenario.add_argument("--noise-snr", type=float, default=40.0)
    scenario.add_argument("--dropout", type=float, default=0.0)
    scenario.add_argument("--seed", type=int, default=20260624)
    scenario.add_argument("--no-noise", action="store_true")
    scenario.add_argument("--output-dir", default="resultados_pinns/single_scenario")
    scenario.set_defaults(func=cmd_scenario)

    dataset = sub.add_parser("dataset", help="Generate a scenario dataset")
    dataset.add_argument("--n", type=int, default=8)
    dataset.add_argument("--steps", type=int, default=11)
    dataset.add_argument("--seed", type=int, default=20260624)
    dataset.add_argument("--no-noise", action="store_true")
    dataset.add_argument("--output-dir", default="resultados_pinns/dataset")
    dataset.set_defaults(func=cmd_dataset)

    train = sub.add_parser("train-pinn", help="Train the reduced PyTorch baseline")
    train.add_argument("--dataset-dir", default="resultados_pinns/dataset")
    train.add_argument("--output-dir", default="resultados_pinns/pinn")
    train.add_argument("--rank", type=int, default=6)
    train.add_argument("--epochs", type=int, default=50)
    train.add_argument("--batch-size", type=int, default=128)
    train.add_argument("--lr", type=float, default=1.0e-3)
    train.add_argument("--physics-weight", type=float, default=1.0e-4)
    train.add_argument("--seed", type=int, default=20260624)
    train.set_defaults(func=cmd_train_pinn)

    verify = sub.add_parser("verify", help="Run Stage-1 structural verification checks")
    verify.add_argument("--steps", type=int, default=7, help="Moving-load positions for the traffic check")
    verify.add_argument("--output-dir", default="resultados_pinns/verification")
    verify.add_argument("--strict", action="store_true", help="Exit non-zero for warnings as well as failures")
    verify.set_defaults(func=cmd_verify)

    verify_stage2 = sub.add_parser("verify-stage2", help="Run Stage-2 structural verification checks")
    verify_stage2.add_argument("--steps", type=int, default=7, help="Moving-load positions for the traffic check")
    verify_stage2.add_argument("--output-dir", default="resultados_pinns/verification_stage2")
    verify_stage2.add_argument("--strict", action="store_true", help="Exit non-zero for warnings as well as failures")
    verify_stage2.set_defaults(func=cmd_verify_stage2)

    pilot = sub.add_parser("pilot-stage3", help="Run the Stage-3 controlled experimental pilot")
    pilot.add_argument("--n", type=int, default=64, help="Number of scenarios; must be a multiple of 8")
    pilot.add_argument("--steps", type=int, default=21, help="Vehicle positions per scenario")
    pilot.add_argument("--seed", type=int, default=20260624)
    pilot.add_argument("--rank", type=int, default=6)
    pilot.add_argument("--epochs", type=int, default=60)
    pilot.add_argument("--batch-size", type=int, default=128)
    pilot.add_argument("--lr", type=float, default=1.0e-3)
    pilot.add_argument("--physics-weight", type=float, default=1.0e-4)
    pilot.add_argument("--reuse-dataset", action="store_true")
    pilot.add_argument("--output-dir", default="resultados_pinns/pilot_stage3")
    pilot.add_argument("--package-dir", default="")
    pilot.set_defaults(func=cmd_pilot_stage3)

    ident = sub.add_parser("identifiability-stage4", help="Run Stage-4 sensitivity and identifiability analysis")
    ident.add_argument("--steps", type=int, default=21, help="Vehicle positions per scenario")
    ident.add_argument("--severities", default="0.05,0.10,0.20")
    ident.add_argument("--targets", default="", help="Comma-separated cable names; default uses representative D0-D7 cable set")
    ident.add_argument("--snr", type=float, default=40.0)
    ident.add_argument("--detection-z", type=float, default=3.0)
    ident.add_argument("--output-dir", default="resultados_pinns/identifiability_stage4")
    ident.add_argument("--package-dir", default="")
    ident.set_defaults(func=cmd_identifiability_stage4)

    compare = sub.add_parser("compare-sensors-stage4", help="Compare Stage-4 sensor alternatives")
    compare.add_argument("--steps", type=int, default=21)
    compare.add_argument("--severities", default="0.05,0.10,0.20")
    compare.add_argument("--targets", default="")
    compare.add_argument("--snr", type=float, default=40.0)
    compare.add_argument("--detection-z", type=float, default=3.0)
    compare.add_argument("--alternatives", default="base,stay_dense,hybrid")
    compare.add_argument("--output-dir", default="resultados_pinns/identifiability_stage4_alternatives")
    compare.add_argument("--package-dir", default="")
    compare.set_defaults(func=cmd_compare_sensors_stage4)

    stage5 = sub.add_parser("stage5-physics", help="Run Stage-5 LF/MF/HF physics upgrade checks")
    stage5.add_argument("--steps", type=int, default=9, help="Vehicle positions for LF/MF/HF intact moving response")
    stage5.add_argument("--selective-steps", type=int, default=9, help="Vehicle positions for selective HF critical cases")
    stage5.add_argument("--seed", type=int, default=20260624)
    stage5.add_argument("--output-dir", default="resultados_pinns/stage5_physics")
    stage5.add_argument("--package-dir", default="")
    stage5.set_defaults(func=cmd_stage5_physics)

    stage5b = sub.add_parser("stage5b-compare", help="Compare Stage-5B high-fidelity physics alternatives")
    stage5b.add_argument("--steps", type=int, default=7, help="Vehicle positions for intact moving response")
    stage5b.add_argument("--selective-steps", type=int, default=7, help="Vehicle positions for selective critical cases")
    stage5b.add_argument("--seed", type=int, default=20260624)
    stage5b.add_argument("--output-dir", default="resultados_pinns/stage5b_compare")
    stage5b.add_argument("--package-dir", default="")
    stage5b.set_defaults(func=cmd_stage5b_compare)

    stage6 = sub.add_parser("stage6-inverse", help="Run Stage-6 inverse multi-fidelity PINN")
    stage6.add_argument("--n-mf", type=int, default=96, help="Number of MF base scenarios; must be a multiple of 8")
    stage6.add_argument("--n-hf", type=int, default=16, help="Number of HF anchor scenarios")
    stage6.add_argument("--steps", type=int, default=9, help="Vehicle positions per scenario")
    stage6.add_argument("--rank", type=int, default=8, help="POD rank for vertical deck-response fields")
    stage6.add_argument("--epochs", type=int, default=140)
    stage6.add_argument("--batch-size", type=int, default=32)
    stage6.add_argument("--lr", type=float, default=8.0e-4)
    stage6.add_argument("--seed", type=int, default=20260624)
    stage6.add_argument("--reuse-dataset", action="store_true")
    stage6.add_argument("--output-dir", default="resultados_pinns/stage6_inverse")
    stage6.add_argument("--package-dir", default="")
    stage6.set_defaults(func=cmd_stage6_inverse)

    stage6b = sub.add_parser("stage6b-robust", help="Run Stage-6B robust inverse localization")
    stage6b.add_argument("--positives-per-param", type=int, default=8)
    stage6b.add_argument("--n-d0", type=int, default=56)
    stage6b.add_argument("--n-combo", type=int, default=48)
    stage6b.add_argument("--n-hf", type=int, default=32)
    stage6b.add_argument("--steps", type=int, default=9)
    stage6b.add_argument("--rank", type=int, default=10)
    stage6b.add_argument("--epochs", type=int, default=220)
    stage6b.add_argument("--batch-size", type=int, default=48)
    stage6b.add_argument("--lr", type=float, default=7.0e-4)
    stage6b.add_argument("--seed", type=int, default=20260624)
    stage6b.add_argument("--reuse-dataset", action="store_true")
    stage6b.add_argument("--output-dir", default="resultados_pinns/stage6b_robust")
    stage6b.add_argument("--package-dir", default="")
    stage6b.set_defaults(func=cmd_stage6b_robust)

    stage6c = sub.add_parser("stage6c-pairwise", help="Run Stage-6C pairwise D0-damage specialist inverse localization")
    stage6c.add_argument("--positives-per-param", type=int, default=8)
    stage6c.add_argument("--n-d0", type=int, default=72)
    stage6c.add_argument("--n-combo", type=int, default=56)
    stage6c.add_argument("--n-hf", type=int, default=24)
    stage6c.add_argument("--steps", type=int, default=9)
    stage6c.add_argument("--rank", type=int, default=10)
    stage6c.add_argument("--epochs", type=int, default=260)
    stage6c.add_argument("--batch-size", type=int, default=48)
    stage6c.add_argument("--lr", type=float, default=6.0e-4)
    stage6c.add_argument("--layout-name", choices=["base", "stay_dense", "hybrid"], default="stay_dense")
    stage6c.add_argument("--target-param-fpr", type=float, default=0.04)
    stage6c.add_argument("--target-scenario-fpr", type=float, default=0.35)
    stage6c.add_argument("--seed", type=int, default=20260624)
    stage6c.add_argument("--reuse-dataset", action="store_true")
    stage6c.add_argument("--noisy-baseline-reference", action="store_true")
    stage6c.add_argument("--output-dir", default="resultados_pinns/stage6c_pairwise")
    stage6c.add_argument("--package-dir", default="")
    stage6c.set_defaults(func=cmd_stage6c_pairwise)

    stage6d = sub.add_parser("stage6d-bearing", help="Run Stage-6D bearing-focused sensor ablation")
    stage6d.add_argument("--layouts", default="stay_dense,hybrid,bearing_support")
    stage6d.add_argument("--seeds", default="20260624")
    stage6d.add_argument("--positives-per-param", type=int, default=3)
    stage6d.add_argument("--n-d0", type=int, default=36)
    stage6d.add_argument("--n-combo", type=int, default=18)
    stage6d.add_argument("--n-bearing", type=int, default=72)
    stage6d.add_argument("--n-hf", type=int, default=9)
    stage6d.add_argument("--steps", type=int, default=9)
    stage6d.add_argument("--rank", type=int, default=10)
    stage6d.add_argument("--epochs", type=int, default=170)
    stage6d.add_argument("--batch-size", type=int, default=48)
    stage6d.add_argument("--lr", type=float, default=6.0e-4)
    stage6d.add_argument("--target-param-fpr", type=float, default=0.035)
    stage6d.add_argument("--target-scenario-fpr", type=float, default=0.30)
    stage6d.add_argument("--reuse-dataset", action="store_true")
    stage6d.add_argument("--noisy-baseline-reference", action="store_true")
    stage6d.add_argument("--output-dir", default="resultados_pinns/stage6d_bearing")
    stage6d.add_argument("--package-dir", default="")
    stage6d.set_defaults(func=cmd_stage6d_bearing)

    stage7 = sub.add_parser("stage7-stats", help="Run Stage-7 baselines, ablations and paired statistics")
    stage7.add_argument("--dataset-dir", default="", help="Existing paired OpenSees benchmark dataset; default creates one under output-dir")
    stage7.add_argument("--methods", default=",".join(DEFAULT_METHODS))
    stage7.add_argument("--n-runs", type=int, default=30)
    stage7.add_argument("--seed", type=int, default=20260624)
    stage7.add_argument("--rank", type=int, default=10)
    stage7.add_argument("--epochs", type=int, default=70)
    stage7.add_argument("--batch-size", type=int, default=48)
    stage7.add_argument("--lr", type=float, default=6.0e-4)
    stage7.add_argument("--target-param-fpr", type=float, default=0.035)
    stage7.add_argument("--reuse-dataset", action="store_true")
    stage7.add_argument("--output-dir", default="resultados_pinns/stage7_stats")
    stage7.add_argument("--package-dir", default="")
    stage7.set_defaults(func=cmd_stage7_stats)

    stage8 = sub.add_parser("stage8-hybrid", help="Run Stage-8 physics-informed Transformer hybrid comparison")
    stage8.add_argument("--dataset-dir", default="", help="Existing paired OpenSees benchmark dataset; default creates one under output-dir")
    stage8.add_argument("--methods", default=",".join(DEFAULT_STAGE8_METHODS))
    stage8.add_argument("--n-runs", type=int, default=30)
    stage8.add_argument("--seed", type=int, default=20260624)
    stage8.add_argument("--rank", type=int, default=10)
    stage8.add_argument("--epochs", type=int, default=80)
    stage8.add_argument("--batch-size", type=int, default=48)
    stage8.add_argument("--lr", type=float, default=5.5e-4)
    stage8.add_argument("--target-param-fpr", type=float, default=0.035)
    stage8.add_argument("--reuse-dataset", action="store_true")
    stage8.add_argument("--output-dir", default="resultados_pinns/stage8_hybrid")
    stage8.add_argument("--package-dir", default="")
    stage8.set_defaults(func=cmd_stage8_hybrid)

    stage9 = sub.add_parser("stage9-z24", help="Run Stage-9 external Z24 dynamic-data assimilation check")
    stage9.add_argument("--raw-dir", default="", help="Directory with Z24 inputs.npy and labels.npy; default is output-dir/raw")
    stage9.add_argument("--feature-dir", default="", help="Directory for extracted dynamic features; default is output-dir/features")
    stage9.add_argument("--methods", default=",".join(DEFAULT_STAGE9_METHODS))
    stage9.add_argument("--n-runs", type=int, default=10)
    stage9.add_argument("--seed", type=int, default=20260624)
    stage9.add_argument("--rank", type=int, default=24)
    stage9.add_argument("--epochs", type=int, default=80)
    stage9.add_argument("--batch-size", type=int, default=64)
    stage9.add_argument("--lr", type=float, default=4.0e-4)
    stage9.add_argument("--sensor-stride", type=int, default=3)
    stage9.add_argument("--target-fpr", type=float, default=0.05)
    stage9.add_argument("--split-scheme", choices=["setup_holdout", "segment_holdout"], default="setup_holdout")
    stage9.add_argument("--no-download", action="store_true")
    stage9.add_argument("--force-features", action="store_true")
    stage9.add_argument("--output-dir", default="resultados_pinns/stage9_z24")
    stage9.add_argument("--package-dir", default="")
    stage9.set_defaults(func=cmd_stage9_z24)
    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
