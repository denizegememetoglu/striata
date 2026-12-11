"""Leave-one-out causal ablation study for PLEDendroTropical (v0.2).

Measures the exact accuracy delta of removing each architectural component
across all four synthetic stress-test datasets using parallel CPU workers.
"""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
import os
import time
import numpy as np

from neuro_decision.datasets import load_all_benchmarks
from neuro_decision.models.ple_dendrotropical import PLEDendroTropical

VARIANTS: list[tuple[str, dict[str, object]]] = [
    ("Full v0.2", {}),
    ("- Quantile PLE", {"use_ple": False}),
    ("- Go/NoGo gate", {"use_global_gate": False}),
    ("- DNOF div gate", {"use_div_gate": False}),
    ("- Dendritic AND", {"use_conjunction": False}),
    ("- Tropical head", {"use_tropical": False}),
    ("- TabM (M=1)", {"n_members": 1}),
]


def _eval_job(args: tuple[str, str, dict[str, object], np.ndarray, np.ndarray, np.ndarray, np.ndarray, int, int]) -> tuple[str, str, float, float, float, float]:
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    ds_name, var_name, kwargs, X_tr, y_tr, X_te, y_te, n_inf, seed = args
    model = PLEDendroTropical(seed=seed, **kwargs)
    t0 = time.perf_counter()
    model.fit(X_tr, y_tr)
    dt = time.perf_counter() - t0
    acc = float(np.mean(model.predict(X_te) == y_te))
    gates = model.feature_gates()
    g_inf = float(np.mean(gates[:n_inf]))
    g_noise = float(np.mean(gates[n_inf:]))
    return ds_name, var_name, acc, dt, g_inf, g_noise


def run_ablation(seeds: tuple[int, ...] = (0, 1), max_workers: int = 4) -> None:
    datasets = load_all_benchmarks()
    jobs = []
    for ds in datasets:
        for var_name, kwargs in VARIANTS:
            for seed in seeds:
                jobs.append(
                    (
                        ds.name,
                        var_name,
                        kwargs,
                        ds.X_train,
                        ds.y_train,
                        ds.X_test,
                        ds.y_test,
                        ds.n_informative,
                        seed,
                    )
                )

    t_start = time.perf_counter()
    scores: dict[tuple[str, str], list[float]] = {}
    times: dict[str, list[float]] = {}

    with ProcessPoolExecutor(max_workers=max_workers) as pool:
        for ds_name, var_name, acc, dt, _g_inf, _g_noise in pool.map(_eval_job, jobs):
            scores.setdefault((ds_name, var_name), []).append(acc)
            times.setdefault(var_name, []).append(dt)

    ds_names = [ds.name for ds in datasets]
    header = f"{'Variant':<18} " + " ".join(f"{n[:12]:>12}" for n in ds_names) + f" {'Mean':>9} {'Delta':>8} {'s/fit':>7}"
    print(f"\n=== Leave-One-Out Ablation (mean over seeds={list(seeds)}, wall={time.perf_counter()-t_start:.1f}s) ===")
    print(header)
    print("-" * len(header))

    full_means = [float(np.mean(scores[(n, "Full v0.2")])) for n in ds_names]
    full_avg = float(np.mean(full_means))

    for var_name, _ in VARIANTS:
        vals = [float(np.mean(scores[(n, var_name)])) for n in ds_names]
        avg = float(np.mean(vals))
        delta = avg - full_avg
        avg_t = float(np.mean(times[var_name]))
        row = f"{var_name:<18} " + " ".join(f"{v:>11.2%}" for v in vals)
        delta_str = "   base" if var_name == "Full v0.2" else f"{delta:>+7.2%}"
        print(f"{row} {avg:>8.2%} {delta_str:>8} {avg_t:>7.1f}")

    print("\nPer-task deltas vs Full v0.2 (negative = removing component HURT accuracy):")
    d_header = f"{'Variant':<18} " + " ".join(f"{n[:12]:>12}" for n in ds_names) + f" {'Mean Δ':>9}"
    print(d_header)
    print("-" * len(d_header))
    for var_name, _ in VARIANTS[1:]:
        deltas = [
            float(np.mean(scores[(n, var_name)])) - full_means[i]
            for i, n in enumerate(ds_names)
        ]
        row = f"{var_name:<18} " + " ".join(f"{d:>+11.2%}" for d in deltas)
        print(f"{row} {float(np.mean(deltas)):>+8.2%}")


if __name__ == "__main__":
    run_ablation()
