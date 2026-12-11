#!/usr/bin/env python3
"""GPU benchmark runner for Evren / Kaggle on the Grinsztajn et al. (2022) OpenML tabular suites.

Usage on Evren (with PyTorch CUDA + openml + optional xgboost/lightgbm/catboost):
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
from neuro_decision.models.dendrogate_torch import DendroGateNetTorch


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
        "DendroGateNet": DendroGateNetTorch(device=device, seed=seed),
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
    model: object, X_tr: np.ndarray, y_tr: np.ndarray, X_te: np.ndarray, y_te: np.ndarray
) -> dict[str, float]:
    t0 = time.perf_counter()
    model.fit(X_tr, y_tr)
    fit_s = time.perf_counter() - t0
    probs = model.predict_proba(X_te)
    probs = np.clip(probs, 1e-7, 1.0)
    probs = probs / probs.sum(axis=1, keepdims=True)
    preds = np.argmax(probs, axis=1)
    acc = float(accuracy_score(y_te, preds))
    ll = float(log_loss(y_te, probs, labels=np.arange(probs.shape[1])))
    metrics = {"acc": acc, "logloss": ll, "fit_s": fit_s}
    if probs.shape[1] == 2:
        metrics["auc"] = float(roc_auc_score(y_te, probs[:, 1]))
    return metrics


def _preprocess_tabular_fold(
    X_tr_df, X_te_df, cat_cols: list[str], num_cols: list[str], keep_num_nans: bool = False
) -> tuple[np.ndarray, np.ndarray]:
    transformers = []
    if num_cols:
        num_step = "passthrough" if keep_num_nans else SimpleImputer(strategy="median")
        transformers.append(("num", num_step, num_cols))
    if cat_cols:
        transformers.append(
            (
                "cat",
                Pipeline(
                    [
                        ("imp", SimpleImputer(strategy="most_frequent")),
                        (
                            "ohe",
                            OneHotEncoder(
                                handle_unknown="ignore",
                                max_categories=32,
                                sparse_output=False,
                            ),
                        ),
                    ]
                ),
                cat_cols,
            )
        )
    ct = ColumnTransformer(transformers, remainder="drop")
    return ct.fit_transform(X_tr_df).astype(np.float32), ct.transform(X_te_df).astype(np.float32)


def run_dry_run(device: str) -> None:
    print(f"=== Dry-Run on 4 Synthetic Stress Tests (device={device}) ===")
    for ds in load_all_benchmarks():
        print(f"\n--- {ds.name} ---")
        for name, model in _build_models(seed=0, device=device).items():
            m = _score_model(model, ds.X_train, ds.y_train, ds.X_test, ds.y_test)
            print(f"{name:<18} acc={m['acc']:.2%}  logloss={m['logloss']:.4f}  fit={m['fit_s']:.2f}s")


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
            for fold, (tr_i, te_i) in enumerate(skf.split(X_df, y)):
                X_tr_imp, X_te_imp = _preprocess_tabular_fold(
                    X_df.iloc[tr_i], X_df.iloc[te_i], cat_cols, num_cols, keep_num_nans=False
                )
                X_tr_raw, X_te_raw = _preprocess_tabular_fold(
                    X_df.iloc[tr_i], X_df.iloc[te_i], cat_cols, num_cols, keep_num_nans=True
                )
                y_tr, y_te = y[tr_i], y[te_i]
                for name, model in _build_models(seed=fold, device=device).items():
                    if name == "DendroGateNet":
                        agg.setdefault(name, []).append(_score_model(model, X_tr_raw, y_tr, X_te_raw, y_te))
                    else:
                        agg.setdefault(name, []).append(_score_model(model, X_tr_imp, y_tr, X_te_imp, y_te))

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
                "n_rows": int(len(X_df)),
                "n_features": int(X_df.shape[1]),
                "n_classes": int(len(np.unique(y))),
                "results": summary,
            }
            with out_path.open("a") as fh:
                fh.write(json.dumps(record) + "\n")

            line_scores = " | ".join(
                f"{name}={vals['acc']:.2%}" for name, vals in summary.items()
            )
            print(
                f"[{idx}/{len(suite.tasks)}] {dataset.name} ({len(X_df)}x{X_df.shape[1]}): {line_scores}"
            )


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark DendroGateNet on Grinsztajn OpenML suites.")
    parser.add_argument("--dry-run", action="store_true", help="Run on 4 synthetic stress tests only.")
    parser.add_argument("--suite", type=int, nargs="+", default=[337], help="OpenML suite IDs (337, 334).")
    parser.add_argument("--folds", type=int, default=3, help="Stratified CV folds.")
    parser.add_argument("--max-rows", type=int, default=20000, help="Row cap per dataset.")
    parser.add_argument("--device", type=str, default=None, help="cuda or cpu (auto by default).")
    parser.add_argument(
        "--out",
        type=Path,
        default=Path("results/grinsztajn_evren.jsonl"),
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
