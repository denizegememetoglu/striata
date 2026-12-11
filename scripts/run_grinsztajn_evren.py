#!/usr/bin/env python3
"""GPU benchmark runner for Kaggle / local GPU on the Grinsztajn et al. (2022) OpenML suites.

Usage:
    PYTHONPATH=src python3 scripts/run_grinsztajn_evren.py --dry-run
    PYTHONPATH=src python3 scripts/run_grinsztajn_evren.py --suite 337 --folds 3
    PYTHONPATH=src python3 scripts/run_grinsztajn_evren.py --suite 337 334 --folds 3

OpenML Grinsztajn (NeurIPS 2022) classification benchmark suite IDs:
    337: Tabular benchmark numerical classification (16 datasets)
    334: Tabular benchmark categorical + numerical classification (7 datasets)
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import time
import warnings
import numpy as np
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import accuracy_score, log_loss, roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import LabelEncoder, OneHotEncoder, StandardScaler

from neuro_decision.datasets import load_all_benchmarks
from neuro_decision.models.dendrogate_v4_torch import DendroGateNetV4Torch
from neuro_decision.models.preprocessing import normalize_categorical_df

warnings.filterwarnings("ignore", category=UserWarning)

FLAGGED_BENCHMARK_DATASETS = {"electricity", "eye_movements"}


def _expected_calibration_error(y_true: np.ndarray, probs: np.ndarray, n_bins: int = 10) -> float:
    conf = np.max(probs, axis=1)
    preds = np.argmax(probs, axis=1)
    acc = (preds == y_true).astype(np.float64)
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = len(y_true)
    for b in range(n_bins):
        lo, hi = edges[b], edges[b + 1]
        mask = (conf > lo) & (conf <= hi) if b > 0 else (conf >= lo) & (conf <= hi)
        cnt = int(mask.sum())
        if cnt > 0:
            ece += (cnt / n) * abs(float(acc[mask].mean()) - float(conf[mask].mean()))
    return float(ece)


def _build_models(seed: int, device: str) -> dict[str, object]:
    models: dict[str, object] = {
        "RandomForest": RandomForestClassifier(
            n_estimators=300, random_state=seed, n_jobs=-1
        ),
        "HistGBDT": HistGradientBoostingClassifier(max_iter=300, random_state=seed),
        "MLP (ReLU)": make_pipeline(
            StandardScaler(),
            MLPClassifier(
                hidden_layer_sizes=(128, 128),
                max_iter=200,
                early_stopping=True,
                random_state=seed,
            ),
        ),
        "DendroGateV4": DendroGateNetV4Torch(device=device, seed=seed),
    }

    try:
        from xgboost import XGBClassifier

        models["XGBoost"] = XGBClassifier(
            n_estimators=300,
            learning_rate=0.05,
            max_depth=6,
            tree_method="hist",
            device="cuda" if device == "cuda" else "cpu",
            eval_metric="logloss",
            random_state=seed,
            n_jobs=-1,
        )
    except ImportError:
        pass

    try:
        from lightgbm import LGBMClassifier

        models["LightGBM"] = LGBMClassifier(
            n_estimators=300,
            learning_rate=0.05,
            random_state=seed,
            n_jobs=-1,
            verbose=-1,
        )
    except ImportError:
        pass

    try:
        from catboost import CatBoostClassifier

        models["CatBoost"] = CatBoostClassifier(
            iterations=500,
            learning_rate=0.05,
            random_seed=seed,
            verbose=0,
        )
    except ImportError:
        pass

    return models


def _score_model(
    model: object,
    X_tr: object,
    y_tr: np.ndarray,
    X_te: object,
    y_te: np.ndarray,
    cat_cols: list[str] | None = None,
) -> dict[str, float]:
    t0 = time.perf_counter()
    if isinstance(model, DendroGateNetV4Torch):
        model.fit(X_tr, y_tr, cat_cols=cat_cols)
    else:
        model.fit(X_tr, y_tr)
    fit_s = time.perf_counter() - t0
    probs = model.predict_proba(X_te)
    probs = np.clip(probs, 1e-7, 1.0)
    probs = probs / probs.sum(axis=1, keepdims=True)
    if probs.shape[1] < 2:
        raise ValueError("Classification benchmark requires at least 2 classes.")
    preds = np.argmax(probs, axis=1)
    acc = float(accuracy_score(y_te, preds))
    ll = float(log_loss(y_te, probs, labels=np.arange(probs.shape[1])))
    ece = _expected_calibration_error(y_te, probs)
    metrics: dict[str, float] = {"acc": acc, "logloss": ll, "ece": ece, "fit_s": fit_s}
    if probs.shape[1] == 2:
        metrics["auc"] = float(roc_auc_score(y_te, probs[:, 1]))
    if isinstance(model, DendroGateNetV4Torch):
        gd = model.gate_diagnostics_
        kd = model.krf_diagnostics_
        metrics["d_eff"] = float(gd.get("d_total", 0))
        metrics["n_params"] = float(gd.get("n_params", 0))
        metrics["zero_gates"] = float(gd.get("n_zero_gates", 0))
        metrics["best_epoch"] = float(gd.get("best_epoch", 0))
        metrics["krf_alpha"] = float(kd.get("alpha", 0.0))
    return metrics


def _preprocess_baseline_fold(
    X_tr_df, X_te_df, cat_cols: list[str], num_cols: list[str]
) -> tuple[np.ndarray, np.ndarray]:
    """Fair baseline matrix keeping empty columns & explicit missing category sentinel.

    Normalizes categorical columns to object strings with '__MISSING__' BEFORE
    OneHotEncoder so pandas Categorical(bool/int/StringDtype) with missing values
    cannot crash scikit-learn's SimpleImputer.
    """
    X_tr_norm = normalize_categorical_df(X_tr_df, cat_cols)
    X_te_norm = normalize_categorical_df(X_te_df, cat_cols)
    transformers = []
    if num_cols:
        transformers.append(
            ("num", SimpleImputer(strategy="median", keep_empty_features=True), num_cols)
        )
    if cat_cols:
        transformers.append(
            (
                "cat",
                OneHotEncoder(
                    handle_unknown="ignore",
                    max_categories=32,
                    sparse_output=False,
                ),
                cat_cols,
            )
        )
    ct = ColumnTransformer(transformers, remainder="drop")
    return ct.fit_transform(X_tr_norm).astype(np.float32), ct.transform(X_te_norm).astype(np.float32)


def run_dry_run(device: str) -> None:
    print(f"=== Dry-Run on 4 Synthetic Stress Tests (device={device}) ===")
    for ds in load_all_benchmarks():
        print(f"\n--- {ds.name} ---")
        for name, model in _build_models(seed=0, device=device).items():
            m = _score_model(model, ds.X_train, ds.y_train, ds.X_test, ds.y_test)
            extra = ""
            if name == "DendroGateV4":
                extra = (
                    f"  zeros={int(m['zero_gates'])}/{int(m['d_eff'])}"
                    f"  ep={int(m['best_epoch'])}  krf_a={m['krf_alpha']:.2f}"
                )
            print(
                f"{name:<18} acc={m['acc']:.2%}  logloss={m['logloss']:.4f}"
                f"  ece={m['ece']:.4f}  fit={m['fit_s']:.2f}s{extra}"
            )


def run_openml_suites(
    suite_ids: list[int],
    n_folds: int,
    max_rows: int,
    device: str,
    out_path: Path,
) -> None:
    import openml

    out_path.parent.mkdir(parents=True, exist_ok=True)
    completed: set[tuple[int, int]] = set()
    if out_path.exists():
        for line in out_path.read_text().splitlines():
            if not line.strip():
                continue
            rec = json.loads(line)
            completed.add((rec["suite_id"], rec["task_id"]))

    for suite_id in suite_ids:
        suite = openml.study.get_suite(suite_id)
        print(f"\n=== OpenML Suite {suite_id} ({len(suite.tasks)} tasks, device={device}) ===")
        for idx, task_id in enumerate(suite.tasks, start=1):
            if (suite_id, task_id) in completed:
                print(f"[{idx}/{len(suite.tasks)}] task={task_id} already logged, skipping.")
                continue

            task = openml.tasks.get_task(task_id)
            dataset = task.get_dataset()
            X_df, y_ser, cat_mask, attr_names = dataset.get_data(
                target=dataset.default_target_attribute, dataset_format="dataframe"
            )
            y = LabelEncoder().fit_transform(y_ser.to_numpy())

            if len(X_df) > max_rows:
                rng = np.random.default_rng(42)
                sub = rng.choice(len(X_df), size=max_rows, replace=False)
                X_df = X_df.iloc[sub].reset_index(drop=True)
                y = y[sub]

            cat_cols = [c for c, is_cat in zip(attr_names, cat_mask) if is_cat]
            num_cols = [c for c, is_cat in zip(attr_names, cat_mask) if not is_cat]
            skf = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=42)

            agg: dict[str, list[dict[str, float]]] = {}
            d_eff_base = 0
            for fold, (tr_i, te_i) in enumerate(skf.split(X_df, y)):
                X_tr_df = X_df.iloc[tr_i]
                X_te_df = X_df.iloc[te_i]
                X_tr_imp, X_te_imp = _preprocess_baseline_fold(
                    X_tr_df, X_te_df, cat_cols, num_cols
                )
                d_eff_base = int(X_tr_imp.shape[1])
                y_tr, y_te = y[tr_i], y[te_i]
                for name, model in _build_models(seed=fold, device=device).items():
                    if name == "DendroGateV4":
                        agg.setdefault(name, []).append(
                            _score_model(
                                model, X_tr_df, y_tr, X_te_df, y_te, cat_cols=cat_cols
                            )
                        )
                    else:
                        agg.setdefault(name, []).append(
                            _score_model(model, X_tr_imp, y_tr, X_te_imp, y_te)
                        )

            summary = {
                name: {
                    k: float(np.mean([f[k] for f in folds]))
                    for k in folds[0].keys()
                }
                for name, folds in agg.items()
            }
            record = {
                "suite_id": suite_id,
                "task_id": task_id,
                "dataset_name": dataset.name,
                "flagged_leakage_or_drift": dataset.name in FLAGGED_BENCHMARK_DATASETS,
                "n_rows": int(len(X_df)),
                "n_features_raw": int(X_df.shape[1]),
                "n_features_ohe": d_eff_base,
                "n_classes": int(len(np.unique(y))),
                "results": summary,
            }
            with out_path.open("a") as fh:
                fh.write(json.dumps(record) + "\n")

            line_scores = " | ".join(
                f"{name}={vals['acc']:.2%}" for name, vals in summary.items()
            )
            dv4 = summary["DendroGateV4"]
            diag = (
                f"[d_eff={dv4['d_eff']:.0f} params={dv4['n_params']/1e3:.0f}k "
                f"zeros={dv4['zero_gates']:.1f} ep={dv4['best_epoch']:.0f} "
                f"krf={dv4['krf_alpha']:.2f}]"
            )
            print(
                f"[{idx}/{len(suite.tasks)}] {dataset.name} ({len(X_df)}x{X_df.shape[1]}): "
                f"{line_scores}  {diag}"
            )


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark DendroGateNet v0.4 on Grinsztajn suites.")
    parser.add_argument("--dry-run", action="store_true", help="Run on 4 synthetic stress tests only.")
    parser.add_argument("--suite", type=int, nargs="+", default=[337], help="OpenML suite IDs (337, 334).")
    parser.add_argument("--folds", type=int, default=3, help="Stratified CV folds.")
    parser.add_argument("--max-rows", type=int, default=20000, help="Row cap per dataset.")
    parser.add_argument("--device", type=str, default=None, help="cuda or cpu (auto by default).")
    parser.add_argument(
        "--out",
        type=Path,
        default=Path("results/grinsztajn_v04.jsonl"),
        help="Resumable JSONL output path.",
    )
    args = parser.parse_args()

    import torch

    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    if args.dry_run:
        run_dry_run(device)
    else:
        run_openml_suites(args.suite, args.folds, args.max_rows, device, args.out)


if __name__ == "__main__":
    main()
