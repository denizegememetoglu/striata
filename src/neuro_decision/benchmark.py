"""Run side-by-side decision-making benchmarks across tree, MLP, and SG-LCA models."""

from __future__ import annotations

import time
import numpy as np

from neuro_decision.datasets import load_all_benchmarks
from neuro_decision.models.baselines import build_baselines
from neuro_decision.models.lca_gated import StriatalGatedLCA


def accuracy(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return float(np.mean(y_true == y_pred))


def run_benchmarks() -> None:
    datasets = load_all_benchmarks()
    for ds in datasets:
        print(f"\n=== {ds.name} ({ds.description}) ===")
        print(f"{'Model':<20} {'Test Acc':>10} {'Fit (s)':>9} {'Notes':<32}")
        print("-" * 75)

        for name, model in build_baselines(seed=0).items():
            t0 = time.perf_counter()
            model.fit(ds.X_train, ds.y_train)
            dt = time.perf_counter() - t0
            acc = accuracy(ds.y_test, model.predict(ds.X_test))
            print(f"{name:<20} {acc:>9.2%} {dt:>9.2f} {'single pass':<32}")

        lca = StriatalGatedLCA(seed=0)
        t0 = time.perf_counter()
        lca.fit(ds.X_train, ds.y_train)
        dt = time.perf_counter() - t0
        preds, steps = lca.predict_with_steps(ds.X_test)
        acc = accuracy(ds.y_test, preds)

        gates = lca.feature_gates()
        inf_gate = float(np.mean(gates[: ds.n_informative]))
        noise_gate = float(np.mean(gates[ds.n_informative :]))
        note = (
            f"avg_steps={steps.mean():.2f}/{lca.n_steps} "
            f"g_inf={inf_gate:.2f} g_noise={noise_gate:.2f}"
        )
        print(f"{'SG-LCA (ours)':<20} {acc:>9.2%} {dt:>9.2f} {note:<32}")


if __name__ == "__main__":
    run_benchmarks()
