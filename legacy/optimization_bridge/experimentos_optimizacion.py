"""Campanas experimentales tipo paper para el puente atirantado.

El objetivo es reproducir la logica experimental del articulo:
    - variables discretas,
    - varias ejecuciones por algoritmo,
    - objetivo coste o CO2,
    - restricciones g(x) <= 0 mediante penalizacion,
    - estadisticos por algoritmo,
    - comparacion con Wilcoxon cuando SciPy esta disponible.

Uso rapido:
    python experimentos_optimizacion.py --runs 2 --iterations 5 --population 4

Uso a escala paper:
    python experimentos_optimizacion.py --runs 30 --iterations 600 --population 10
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import argparse
import csv
import json
import math
import time
from typing import Callable, Dict, List, Sequence, Tuple

import numpy as np

from puente_atirantado_dinamico import (
    design_to_vector,
    design_variable_metadata,
    default_design,
    evaluate_design_vector,
)


OBJECTIVES = {
    "cost": "cost_proxy_eur",
    "co2": "co2_proxy_kg",
    "steel": "steel_kg",
}


@dataclass
class CandidateResult:
    indices: Tuple[int, ...]
    x: List[float]
    objective: float
    fitness: float
    feasible: bool
    max_constraint: float
    constraints: Dict[str, float]


@dataclass
class RunResult:
    algorithm: str
    run: int
    objective_key: str
    best_objective: float
    best_fitness: float
    feasible: bool
    max_constraint: float
    elapsed_s: float
    x: List[float]


class DesignEvaluator:
    def __init__(self, domains: List[np.ndarray], objective_name: str, penalty_weight: float = 100.0) -> None:
        self.domains = domains
        self.objective_key = OBJECTIVES[objective_name]
        self.penalty_weight = penalty_weight
        self.cache: Dict[Tuple[int, ...], CandidateResult] = {}

    def vector_from_indices(self, indices: Sequence[int]) -> List[float]:
        return [float(domain[int(idx)]) for domain, idx in zip(self.domains, indices)]

    def evaluate(self, indices: Sequence[int]) -> CandidateResult:
        key = tuple(int(i) for i in indices)
        cached = self.cache.get(key)
        if cached is not None:
            return cached
        x = self.vector_from_indices(key)
        result = evaluate_design_vector(x)
        constraints = result["constraints"]
        violation = sum(max(0.0, value) ** 2 for value in constraints.values())
        objective = float(result["objectives"][self.objective_key])
        fitness = objective * (1.0 + self.penalty_weight * violation)
        candidate = CandidateResult(
            indices=key,
            x=x,
            objective=objective,
            fitness=fitness,
            feasible=bool(result["feasible"]),
            max_constraint=float(max(constraints.values())),
            constraints={name: float(value) for name, value in constraints.items()},
        )
        self.cache[key] = candidate
        return candidate


def make_discrete_domains() -> List[np.ndarray]:
    """Dominios discretos para que el problema sea comparable al paper."""
    domains: List[np.ndarray] = []
    cable_area_values = np.array([0.0045, 0.0055, 0.0065, 0.0075, 0.0090, 0.0110, 0.0130, 0.0150, 0.0180])
    prestress_values = np.round(np.linspace(0.20, 0.45, 11), 4)

    for variable in design_variable_metadata():
        name = variable.name
        if name == "fck_mpa":
            values = np.array([35.0, 40.0, 45.0, 50.0, 55.0])
        elif name == "fyk_mpa":
            values = np.array([355.0, 420.0, 460.0])
        elif name.endswith("_area") and name.startswith("cable_"):
            values = cable_area_values
        elif name.endswith("_prestress_ratio"):
            values = prestress_values
        elif name.endswith("_area"):
            values = np.round(np.linspace(variable.lower, variable.upper, 9), 4)
        elif name.endswith("_inertia"):
            values = np.round(np.linspace(variable.lower, variable.upper, 9), 4)
        else:
            values = np.round(np.linspace(variable.lower, variable.upper, 10), 4)
        domains.append(values)
    return domains


def snap_default_indices(domains: List[np.ndarray]) -> Tuple[int, ...]:
    x0 = design_to_vector(default_design())
    return tuple(int(np.argmin(np.abs(domain - value))) for domain, value in zip(domains, x0))


def random_indices(domains: List[np.ndarray], rng: np.random.Generator) -> Tuple[int, ...]:
    return tuple(int(rng.integers(0, len(domain))) for domain in domains)


def neighbor_indices(
    indices: Sequence[int],
    domains: List[np.ndarray],
    rng: np.random.Generator,
    changes: int = 2,
) -> Tuple[int, ...]:
    candidate = list(indices)
    dims = rng.choice(len(domains), size=min(changes, len(domains)), replace=False)
    for dim in dims:
        step = int(rng.choice([-1, 1]))
        candidate[dim] = int(np.clip(candidate[dim] + step, 0, len(domains[dim]) - 1))
    return tuple(candidate)


def initial_population(domains: List[np.ndarray], rng: np.random.Generator, population: int) -> List[Tuple[int, ...]]:
    base = snap_default_indices(domains)
    pop = [base]
    while len(pop) < population:
        if rng.random() < 0.65:
            pop.append(neighbor_indices(base, domains, rng, changes=int(rng.integers(1, 5))))
        else:
            pop.append(random_indices(domains, rng))
    return pop


def better(a: CandidateResult, b: CandidateResult) -> bool:
    if a.feasible and not b.feasible:
        return True
    if b.feasible and not a.feasible:
        return False
    return a.fitness < b.fitness


def run_random_operator(
    evaluator: DesignEvaluator,
    domains: List[np.ndarray],
    rng: np.random.Generator,
    iterations: int,
    population: int,
    transition_probability: float,
    beta: float = 0.8,
) -> CandidateResult:
    pop = initial_population(domains, rng, population)
    current = [evaluator.evaluate(item) for item in pop]
    best = min(current, key=lambda item: (not item.feasible, item.fitness))
    for _ in range(iterations):
        new_current = []
        for item in current:
            trial = list(item.indices)
            for dim, domain in enumerate(domains):
                if rng.random() < transition_probability:
                    if rng.random() < beta:
                        trial[dim] = best.indices[dim]
                    else:
                        trial[dim] = int(rng.integers(0, len(domain)))
            trial_result = evaluator.evaluate(trial)
            new_current.append(trial_result if better(trial_result, item) else item)
            if better(trial_result, best):
                best = trial_result
        current = new_current
    return best


def run_simulated_annealing(
    evaluator: DesignEvaluator,
    domains: List[np.ndarray],
    rng: np.random.Generator,
    iterations: int,
    population: int,
) -> CandidateResult:
    del population
    current = evaluator.evaluate(snap_default_indices(domains))
    best = current
    temperature = max(current.fitness * 0.05, 1.0)
    for iteration in range(iterations):
        changes = 1 + iteration // max(iterations // 4, 1)
        trial = evaluator.evaluate(neighbor_indices(current.indices, domains, rng, changes=changes))
        delta = trial.fitness - current.fitness
        accept = delta <= 0 or rng.random() < math.exp(-delta / max(temperature, 1.0e-9))
        if accept:
            current = trial
        if better(current, best):
            best = current
        temperature *= 0.96
    return best


def one_dimensional_kmeans(values: np.ndarray, k: int, iterations: int = 12) -> np.ndarray:
    flat = values.reshape(-1)
    if np.allclose(flat, flat[0]):
        return np.zeros_like(flat, dtype=int).reshape(values.shape)
    centers = np.quantile(flat, np.linspace(0.0, 1.0, k))
    labels = np.zeros_like(flat, dtype=int)
    for _ in range(iterations):
        labels = np.argmin(np.abs(flat[:, None] - centers[None, :]), axis=1)
        for cluster in range(k):
            members = flat[labels == cluster]
            if len(members):
                centers[cluster] = float(np.mean(members))
    order = np.argsort(centers)
    remap = {int(old): int(new) for new, old in enumerate(order)}
    return np.array([remap[int(label)] for label in labels], dtype=int).reshape(values.shape)


def run_sca_family(
    evaluator: DesignEvaluator,
    domains: List[np.ndarray],
    rng: np.random.Generator,
    iterations: int,
    population: int,
    mode: str,
    beta: float = 0.8,
) -> CandidateResult:
    pop = initial_population(domains, rng, population)
    current = [evaluator.evaluate(item) for item in pop]
    best = min(current, key=lambda item: (not item.feasible, item.fitness))
    max_indices = np.array([len(domain) - 1 for domain in domains], dtype=float)
    max_indices[max_indices == 0] = 1.0
    transition_probs = np.array([0.1, 0.2, 0.4, 0.8, 0.9])

    for iteration in range(iterations):
        positions = np.array([item.indices for item in current], dtype=float)
        best_position = np.array(best.indices, dtype=float)
        r1 = 2.0 - 2.0 * iteration / max(iterations, 1)
        r2 = 2.0 * math.pi * rng.random(positions.shape)
        r3 = 2.0 * rng.random(positions.shape)
        direction = np.where(rng.random(positions.shape) < 0.5, np.sin(r2), np.cos(r2))
        velocities = np.abs(r1 * direction * np.abs(r3 * best_position - positions) / max_indices)
        if mode == "hybrid":
            labels = one_dimensional_kmeans(velocities, k=5)
            probabilities = transition_probs[labels]
        elif mode == "transfer":
            probabilities = np.abs(np.tanh(velocities))
        else:
            raise ValueError(f"Unknown SCA mode: {mode}")

        updated = []
        for row, item in enumerate(current):
            trial = list(item.indices)
            for dim, domain in enumerate(domains):
                if probabilities[row, dim] > rng.random():
                    if rng.random() < beta:
                        trial[dim] = best.indices[dim]
                    else:
                        trial[dim] = int(rng.integers(0, len(domain)))
            trial_result = evaluator.evaluate(trial)
            updated.append(trial_result if better(trial_result, item) else item)
            if better(trial_result, best):
                best = trial_result
        current = updated
    return best


ALGORITHMS: Dict[str, Callable[[DesignEvaluator, List[np.ndarray], np.random.Generator, int, int], CandidateResult]] = {
    "Random0.3": lambda ev, dom, rng, it, pop: run_random_operator(ev, dom, rng, it, pop, 0.30),
    "Random0.5": lambda ev, dom, rng, it, pop: run_random_operator(ev, dom, rng, it, pop, 0.50),
    "SA": run_simulated_annealing,
    "TransferSCA": lambda ev, dom, rng, it, pop: run_sca_family(ev, dom, rng, it, pop, "transfer"),
    "HybridSCA": lambda ev, dom, rng, it, pop: run_sca_family(ev, dom, rng, it, pop, "hybrid"),
}


def run_campaign(
    algorithms: Sequence[str],
    objective: str,
    runs: int,
    iterations: int,
    population: int,
    seed: int,
    output_dir: Path,
) -> Tuple[List[RunResult], Dict[str, object]]:
    output_dir.mkdir(parents=True, exist_ok=True)
    domains = make_discrete_domains()
    raw_results: List[RunResult] = []

    for algorithm in algorithms:
        if algorithm not in ALGORITHMS:
            raise ValueError(f"Unknown algorithm {algorithm}. Options: {sorted(ALGORITHMS)}")
        for run in range(1, runs + 1):
            rng = np.random.default_rng(seed + 1000 * run + 17 * len(raw_results))
            evaluator = DesignEvaluator(domains, objective)
            start = time.time()
            best = ALGORITHMS[algorithm](evaluator, domains, rng, iterations, population)
            elapsed = time.time() - start
            raw_results.append(
                RunResult(
                    algorithm=algorithm,
                    run=run,
                    objective_key=evaluator.objective_key,
                    best_objective=best.objective,
                    best_fitness=best.fitness,
                    feasible=best.feasible,
                    max_constraint=best.max_constraint,
                    elapsed_s=elapsed,
                    x=best.x,
                )
            )
            print(
                f"{algorithm} run {run}/{runs}: objective={best.objective:.4g}, "
                f"gmax={best.max_constraint:.3g}, feasible={best.feasible}, time={elapsed:.1f}s"
            )

    summary = summarize_campaign(raw_results)
    write_outputs(output_dir, raw_results, summary)
    return raw_results, summary


def summarize_campaign(results: List[RunResult]) -> Dict[str, object]:
    grouped: Dict[str, List[RunResult]] = {}
    for result in results:
        grouped.setdefault(result.algorithm, []).append(result)

    stats: Dict[str, Dict[str, float]] = {}
    for algorithm, items in grouped.items():
        objectives = np.array([item.best_objective for item in items], dtype=float)
        times = np.array([item.elapsed_s for item in items], dtype=float)
        feasible_rate = np.mean([item.feasible for item in items])
        stats[algorithm] = {
            "average": float(np.mean(objectives)),
            "min": float(np.min(objectives)),
            "max": float(np.max(objectives)),
            "std": float(np.std(objectives, ddof=1)) if len(objectives) > 1 else 0.0,
            "average_time_s": float(np.mean(times)),
            "feasible_rate": float(feasible_rate),
        }

    wilcoxon: Dict[str, float | None] = {}
    if "HybridSCA" in grouped:
        try:
            from scipy.stats import wilcoxon as scipy_wilcoxon

            hybrid = np.array([item.best_objective for item in grouped["HybridSCA"]], dtype=float)
            for algorithm, items in grouped.items():
                if algorithm == "HybridSCA" or len(items) != len(hybrid):
                    continue
                values = np.array([item.best_objective for item in items], dtype=float)
                wilcoxon[f"HybridSCA_vs_{algorithm}"] = float(scipy_wilcoxon(hybrid, values).pvalue)
        except Exception:
            for algorithm in grouped:
                if algorithm != "HybridSCA":
                    wilcoxon[f"HybridSCA_vs_{algorithm}"] = None

    return {"statistics": stats, "wilcoxon_p_values": wilcoxon}


def write_outputs(output_dir: Path, results: List[RunResult], summary: Dict[str, object]) -> None:
    raw_csv = output_dir / "runs.csv"
    with raw_csv.open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(
            [
                "algorithm",
                "run",
                "objective_key",
                "best_objective",
                "best_fitness",
                "feasible",
                "max_constraint",
                "elapsed_s",
                "x",
            ]
        )
        for result in results:
            writer.writerow(
                [
                    result.algorithm,
                    result.run,
                    result.objective_key,
                    f"{result.best_objective:.10g}",
                    f"{result.best_fitness:.10g}",
                    result.feasible,
                    f"{result.max_constraint:.10g}",
                    f"{result.elapsed_s:.6f}",
                    json.dumps(result.x),
                ]
            )

    summary_json = output_dir / "summary.json"
    summary_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    try:
        import matplotlib.pyplot as plt

        grouped: Dict[str, List[float]] = {}
        for result in results:
            grouped.setdefault(result.algorithm, []).append(result.best_objective)
        labels = list(grouped)
        values = [grouped[label] for label in labels]
        plt.figure(figsize=(max(7, len(labels) * 1.4), 4.5))
        plt.boxplot(values, labels=labels, showmeans=True)
        plt.ylabel(results[0].objective_key if results else "objective")
        plt.xticks(rotation=20)
        plt.tight_layout()
        plt.savefig(output_dir / "boxplot_objective.png", dpi=180)
        plt.close()
    except Exception:
        pass


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Ejecuta experimentos de optimizacion tipo paper.")
    parser.add_argument("--objective", choices=sorted(OBJECTIVES), default="cost")
    parser.add_argument("--runs", type=int, default=2)
    parser.add_argument("--iterations", type=int, default=5)
    parser.add_argument("--population", type=int, default=4)
    parser.add_argument("--seed", type=int, default=20260624)
    parser.add_argument(
        "--algorithms",
        nargs="+",
        default=["Random0.3", "Random0.5", "SA", "TransferSCA", "HybridSCA"],
        help=f"Opciones: {', '.join(ALGORITHMS)}",
    )
    parser.add_argument(
        "--output-dir",
        default=str(Path(__file__).resolve().parent / "resultados_experimentos"),
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    _, summary = run_campaign(
        algorithms=args.algorithms,
        objective=args.objective,
        runs=args.runs,
        iterations=args.iterations,
        population=args.population,
        seed=args.seed,
        output_dir=Path(args.output_dir),
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
