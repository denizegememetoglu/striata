"""Run side-by-side decision-making benchmarks across tree, MLP, and SG-LCA models."""

from __future__ import annotations

import time
import numpy as np

from neuro_decision.datasets import load_all_benchmarks
from neuro_decision.models.baselines import build_baselines
from neuro_decision.legacy.lca_gated import StriatalGatedLCA
from neuro_decision.legacy.ple_dendrotropical import DendroGateNet, PLEDendroTropical


def accuracy(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return float(np.mean(y_true == y_pred))


def run_benchmarks() -> None:
    datasets = load_all_benchmarks()
    for ds in datasets:
        print(f"\n=== {ds.name} ({ds.description}) ===")
        print(f"{'Model':<24} {'Test Acc':>10} {'Fit (s)':>9} {'Notes':<36}")
        print("-" * 82)

        for name, model in build_baselines(seed=0).items():
            t0 = time.perf_counter()
            model.fit(ds.X_train, ds.y_train)
            dt = time.perf_counter() - t0
            acc = accuracy(ds.y_test, model.predict(ds.X_test))
            print(f"{name:<24} {acc:>9.2%} {dt:>9.2f} {'single pass':<36}")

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
            f"steps={steps.mean():.2f}/{lca.n_steps} "
            f"g_inf={inf_gate:.2f} g_noise={noise_gate:.2f}"
        )
        print(f"{'SG-LCA (v0.1)':<24} {acc:>9.2%} {dt:>9.2f} {note:<36}")

        v2 = PLEDendroTropical(seed=0)
        t0 = time.perf_counter()
        v2.fit(ds.X_train, ds.y_train)
        dt = time.perf_counter() - t0
        preds_v2 = v2.predict(ds.X_test)
        acc_v2 = accuracy(ds.y_test, preds_v2)

        gates_v2 = v2.feature_gates()
        inf_v2 = float(np.mean(gates_v2[: ds.n_informative]))
        noise_v2 = float(np.mean(gates_v2[ds.n_informative :]))
        note_v2 = f"M={v2.n_members} g_inf={inf_v2:.2f} g_noise={noise_v2:.2f}"
        print(f"{'PLE-DendroTrop (v0.2)':<24} {acc_v2:>9.2%} {dt:>9.2f} {note_v2:<36}")

        v21 = DendroGateNet(seed=0)
        t0 = time.perf_counter()
        v21.fit(ds.X_train, ds.y_train)
        dt = time.perf_counter() - t0
        preds_v21 = v21.predict(ds.X_test)
        acc_v21 = accuracy(ds.y_test, preds_v21)

        gates_v21 = v21.feature_gates()
        inf_v21 = float(np.mean(gates_v21[: ds.n_informative]))
        noise_v21 = float(np.mean(gates_v21[ds.n_informative :]))
        note_v21 = f"M={v21.n_members} g_inf={inf_v21:.2f} g_noise={noise_v21:.2f}"
        print(f"{'DendroGateNet (v0.2.1)':<24} {acc_v21:>9.2%} {dt:>9.2f} {note_v21:<36}")


if __name__ == "__main__":
    run_benchmarks()
