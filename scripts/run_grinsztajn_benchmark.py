#!/usr/bin/env python3
"""Fair Boss-Fight GPU benchmark runner for GateTabM v0.5 on Grinsztajn (2022) OpenML suites.

Eliminates every methodological confound identified in `research/24-neon-v05-review.md`:
1. Stratified 20k row cap (never unstratified `rng.choice`).
2. Identical outer 3-fold stratified CV AND identical inner 85/15 stratified validation split
   handed to EVERY model (zero training-row asymmetry).
3. Native-categorical early-stopped GBDTs (2000 trees, ES patience 100, locked 4 CPU threads):
   - `CatBoost (Native)` via `prepare_native_catboost_dfs` + `cat_features`
   - `LightGBM (Native)` via `prepare_native_tree_category_dfs` + `category` dtype
   - `XGBoost (Native)` via `prepare_native_tree_category_dfs` + `enable_categorical=True`
4. Historical `RandomForest` (300 trees, 4 CPU threads) on the same 85/15 split.
5. Faithful Vanilla `TabM-mini` (Gorishniy et al., ICLR 2025) on the EXACT same
   `TargetAwareTypedPreprocessor` + `PLR` front-end (+ optional `TabM-mini + KRF` control).
6. `GateTabM v0.5 (Trunk)` (pure parametric) AND `GateTabM v0.5 + KRF` extracted from ONE fit.
7. Dual Raw + Temperature-Calibrated Log-Loss / ECE / Brier for EVERY model, per-fold JSONL
   logging, `fit_s` / `pred_s` / `peak_vram_mb` accounting, and Unique-17 Clean Source Cluster
   paired bootstrap 95% CIs + Wilcoxon/Holm + Friedman omnibus tests.

Usage:
    PYTHONPATH=src python3 scripts/run_grinsztajn_benchmark.py --dry-run
    PYTHONPATH=src python3 scripts/run_grinsztajn_benchmark.py --suite 337 334 --folds 3
"""

from __future__ import annotations

import argparse
import gc
import json
from pathlib import Path
import time
import warnings

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.model_selection import StratifiedKFold, StratifiedShuffleSplit
from sklearn.preprocessing import LabelEncoder, OneHotEncoder

from neuro_decision.datasets import load_all_benchmarks
from neuro_decision.eval_utils import (
    FLAGGED_BENCHMARK_DATASETS,
    aggregate_unique_clusters,
    evaluate_probabilities,
    fit_temperature_on_probs,
    friedman_rank_test,
    source_cluster_name,
    wilcoxon_holm_tests,
)
from neuro_decision.models.gate_tabm import GateTabMClassifier
from neuro_decision.models.preprocessing import (
    normalize_categorical_df,
    prepare_native_catboost_dfs,
    prepare_native_tree_category_dfs,
)
from neuro_decision.models.tabm_mini import VanillaTabMMiniTorch

warnings.filterwarnings("ignore", category=UserWarning)

PRIMARY_BASELINES = [
    "CatBoost (Native)",
    "LightGBM (Native)",
    "XGBoost (Native)",
    "TabM-mini",
]


def _sync_cuda(device: str) -> None:
    if device == "cuda":
        import torch

        if torch.cuda.is_available():
            torch.cuda.synchronize()


def _reset_vram(device: str) -> None:
    if device == "cuda":
        import torch

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()


def _peak_vram_mb(device: str) -> float:
    if device == "cuda":
        import torch

        if torch.cuda.is_available():
            return float(torch.cuda.max_memory_allocated() / 1e6)
    return 0.0


def _stratified_subsample(
    X_df: pd.DataFrame, y: np.ndarray, max_rows: int, seed: int = 42
) -> tuple[pd.DataFrame, np.ndarray]:
    if len(X_df) <= max_rows:
        return X_df.reset_index(drop=True), y
    counts = np.bincount(y)
    if np.all(counts >= 2):
        sss = StratifiedShuffleSplit(n_splits=1, train_size=max_rows, random_state=seed)
        sub, _ = next(sss.split(np.zeros(len(X_df)), y))
    else:
        rng = np.random.default_rng(seed)
        sub = rng.choice(len(X_df), size=max_rows, replace=False)
    return X_df.iloc[sub].reset_index(drop=True), y[sub]


def _split_inner_val(
    y_tr: np.ndarray, val_fraction: float, seed: int
) -> tuple[np.ndarray, np.ndarray]:
    n = len(y_tr)
    counts = np.bincount(y_tr)
    if np.all(counts >= 2) and int(round(n * val_fraction)) >= len(counts):
        sss = StratifiedShuffleSplit(
            n_splits=1, test_size=val_fraction, random_state=seed
        )
        tr_idx, val_idx = next(sss.split(np.zeros(n), y_tr))
        return tr_idx, val_idx
    rng = np.random.default_rng(seed)
    perm = rng.permutation(n)
    n_val = max(int(round(n * val_fraction)), 20)
    return perm[n_val:], perm[:n_val]


def _preprocess_rf_fold(
    X_tr_df: pd.DataFrame,
    X_val_df: pd.DataFrame,
    X_te_df: pd.DataFrame,
    cat_cols: list[str],
    num_cols: list[str],
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    X_tr_n = normalize_categorical_df(X_tr_df, cat_cols)
    X_val_n = normalize_categorical_df(X_val_df, cat_cols)
    X_te_n = normalize_categorical_df(X_te_df, cat_cols)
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
                    handle_unknown="ignore", max_categories=32, sparse_output=False
                ),
                cat_cols,
            )
        )
    ct = ColumnTransformer(transformers, remainder="drop")
    return (
        ct.fit_transform(X_tr_n).astype(np.float32),
        ct.transform(X_val_n).astype(np.float32),
        ct.transform(X_te_n).astype(np.float32),
    )


def run_fair_fold(
    X_tr_in: pd.DataFrame,
    y_tr_in: np.ndarray,
    X_val_in: pd.DataFrame,
    y_val_in: np.ndarray,
    X_te_df: pd.DataFrame,
    y_te: np.ndarray,
    cat_cols: list[str],
    num_cols: list[str],
    n_classes: int,
    seed: int,
    device: str,
    n_threads: int = 4,
    include_tabm_krf: bool = True,
) -> dict[str, dict[str, float]]:
    """Run all Boss-Fight models on the EXACT SAME (tr_in, val_in, te) split."""
    fold_out: dict[str, dict[str, float]] = {}

    # 1) CatBoost (Native categorical, 2000 trees, ES 100, 4 CPU threads)
    try:
        from catboost import CatBoostClassifier

        X_tr_cb, X_val_cb, X_te_cb = prepare_native_catboost_dfs(
            X_tr_in, X_val_in, X_te_df, cat_cols
        )
        cb = CatBoostClassifier(
            iterations=2000,
            learning_rate=0.05,
            depth=6,
            l2_leaf_reg=3.0,
            loss_function="Logloss" if n_classes == 2 else "MultiClass",
            eval_metric="Logloss" if n_classes == 2 else "MultiClass",
            random_seed=seed,
            thread_count=n_threads,
            verbose=0,
        )
        t0 = time.perf_counter()
        cb.fit(
            X_tr_cb,
            y_tr_in,
            cat_features=cat_cols if cat_cols else None,
            eval_set=(X_val_cb, y_val_in),
            early_stopping_rounds=100,
            use_best_model=True,
        )
        fit_s = time.perf_counter() - t0
        p_val_cb = cb.predict_proba(X_val_cb)
        t1 = time.perf_counter()
        p_te_cb = cb.predict_proba(X_te_cb)
        pred_s = time.perf_counter() - t1
        t_cb = fit_temperature_on_probs(y_val_in, p_val_cb)
        m_cb = evaluate_probabilities(y_te, p_te_cb, temp=t_cb)
        m_cb.update(
            {
                "fit_s": float(fit_s),
                "pred_s": float(pred_s),
                "peak_vram_mb": 0.0,
                "best_iter": float(cb.get_best_iteration() or 0),
            }
        )
        fold_out["CatBoost (Native)"] = m_cb
    except ImportError:
        pass

    # 2 & 3) LightGBM (Native) + XGBoost (Native) sharing train-frozen CategoricalDtype
    X_tr_lgb, X_val_lgb, X_te_lgb = prepare_native_tree_category_dfs(
        X_tr_in, X_val_in, X_te_df, cat_cols
    )

    try:
        import lightgbm as lgb
        from lightgbm import LGBMClassifier

        lgbm = LGBMClassifier(
            n_estimators=2000,
            learning_rate=0.05,
            num_leaves=31,
            min_child_samples=20,
            subsample=0.8,
            subsample_freq=1,
            colsample_bytree=0.8,
            random_state=seed,
            n_jobs=n_threads,
            verbose=-1,
        )
        t0 = time.perf_counter()
        lgbm.fit(
            X_tr_lgb,
            y_tr_in,
            eval_set=[(X_val_lgb, y_val_in)],
            categorical_feature=cat_cols if cat_cols else "auto",
            callbacks=[lgb.early_stopping(100, verbose=False)],
        )
        fit_s = time.perf_counter() - t0
        p_val_lgb = lgbm.predict_proba(X_val_lgb)
        t1 = time.perf_counter()
        p_te_lgb = lgbm.predict_proba(X_te_lgb)
        pred_s = time.perf_counter() - t1
        t_lgb = fit_temperature_on_probs(y_val_in, p_val_lgb)
        m_lgb = evaluate_probabilities(y_te, p_te_lgb, temp=t_lgb)
        m_lgb.update(
            {
                "fit_s": float(fit_s),
                "pred_s": float(pred_s),
                "peak_vram_mb": 0.0,
                "best_iter": float(lgbm.best_iteration_ or 2000),
            }
        )
        fold_out["LightGBM (Native)"] = m_lgb
    except ImportError:
        pass

    try:
        from xgboost import XGBClassifier

        xgb = XGBClassifier(
            n_estimators=2000,
            learning_rate=0.05,
            max_depth=6,
            subsample=0.8,
            colsample_bytree=0.8,
            tree_method="hist",
            enable_categorical=True,
            max_cat_to_onehot=4,
            early_stopping_rounds=100,
            eval_metric="logloss" if n_classes == 2 else "mlogloss",
            device="cpu",
            n_jobs=n_threads,
            random_state=seed,
        )
        t0 = time.perf_counter()
        xgb.fit(
            X_tr_lgb,
            y_tr_in,
            eval_set=[(X_val_lgb, y_val_in)],
            verbose=False,
        )
        fit_s = time.perf_counter() - t0
        p_val_xgb = xgb.predict_proba(X_val_lgb)
        t1 = time.perf_counter()
        p_te_xgb = xgb.predict_proba(X_te_lgb)
        pred_s = time.perf_counter() - t1
        t_xgb = fit_temperature_on_probs(y_val_in, p_val_xgb)
        m_xgb = evaluate_probabilities(y_te, p_te_xgb, temp=t_xgb)
        m_xgb.update(
            {
                "fit_s": float(fit_s),
                "pred_s": float(pred_s),
                "peak_vram_mb": 0.0,
                "best_iter": float(getattr(xgb, "best_iteration", 0)),
            }
        )
        fold_out["XGBoost (Native)"] = m_xgb
    except ImportError:
        pass

    # 4) RandomForest historical control (same 85/15 split, OHE + median impute, 4 threads)
    X_tr_rf, X_val_rf, X_te_rf = _preprocess_rf_fold(
        X_tr_in, X_val_in, X_te_df, cat_cols, num_cols
    )
    rf = RandomForestClassifier(n_estimators=300, random_state=seed, n_jobs=n_threads)
    t0 = time.perf_counter()
    rf.fit(X_tr_rf, y_tr_in)
    fit_s = time.perf_counter() - t0
    p_val_rf = rf.predict_proba(X_val_rf)
    t1 = time.perf_counter()
    p_te_rf = rf.predict_proba(X_te_rf)
    pred_s = time.perf_counter() - t1
    t_rf = fit_temperature_on_probs(y_val_in, p_val_rf)
    m_rf = evaluate_probabilities(y_te, p_te_rf, temp=t_rf)
    m_rf.update({"fit_s": float(fit_s), "pred_s": float(pred_s), "peak_vram_mb": 0.0})
    fold_out["RandomForest"] = m_rf

    # 5) Faithful Vanilla TabM-mini (same TargetAwareTypedPreprocessor + PLR + optional KRF)
    _reset_vram(device)
    tabm = VanillaTabMMiniTorch(fit_krf=include_tabm_krf, device=device, seed=seed)
    _sync_cuda(device)
    t0 = time.perf_counter()
    tabm.fit(X_tr_in, y_tr_in, cat_cols=cat_cols, X_val=X_val_in, y_val=y_val_in)
    _sync_cuda(device)
    fit_s = time.perf_counter() - t0
    vram_tabm = _peak_vram_mb(device)

    val_bundle_tm = tabm.predict_proba_bundle(X_val_in)
    _sync_cuda(device)
    t1 = time.perf_counter()
    te_bundle_tm = tabm.predict_proba_bundle(X_te_df)
    _sync_cuda(device)
    pred_s = time.perf_counter() - t1

    t_tm = fit_temperature_on_probs(y_val_in, val_bundle_tm["trunk_raw"])
    m_tm = evaluate_probabilities(y_te, te_bundle_tm["trunk_raw"], temp=t_tm)
    m_tm.update(
        {
            "fit_s": float(fit_s),
            "pred_s": float(pred_s),
            "peak_vram_mb": vram_tabm,
            "best_iter": float(tabm.diagnostics_.get("best_epoch", 0)),
            "n_params": float(tabm.diagnostics_.get("n_params", 0)),
        }
    )
    fold_out["TabM-mini"] = m_tm

    if include_tabm_krf:
        m_tm_krf = evaluate_probabilities(
            y_te,
            te_bundle_tm["krf_raw"],
            temp=tabm.best_temp_,
            probs_cal=te_bundle_tm["krf_cal"],
            use_cal_for_preds=True,
        )
        m_tm_krf.update(
            {
                "fit_s": float(fit_s),
                "pred_s": float(pred_s),
                "peak_vram_mb": vram_tabm,
                "best_iter": float(tabm.diagnostics_.get("best_epoch", 0)),
                "n_params": float(tabm.diagnostics_.get("n_params", 0)),
                "krf_alpha": float(tabm.krf_diagnostics_.get("alpha", 0.0)),
            }
        )
        fold_out["TabM-mini + KRF"] = m_tm_krf

    del tabm
    gc.collect()

    # 6 & 7) GateTabM v0.5 (Trunk) and GateTabM v0.5 + KRF from ONE single fit
    _reset_vram(device)
    gt = GateTabMClassifier(use_krf=True, device=device, seed=seed)
    _sync_cuda(device)
    t0 = time.perf_counter()
    gt.fit(X_tr_in, y_tr_in, cat_cols=cat_cols, X_val=X_val_in, y_val=y_val_in)
    _sync_cuda(device)
    fit_s = time.perf_counter() - t0
    vram_gt = _peak_vram_mb(device)

    val_bundle_gt = gt.predict_proba_bundle(X_val_in)
    _sync_cuda(device)
    t1 = time.perf_counter()
    te_bundle_gt = gt.predict_proba_bundle(X_te_df)
    _sync_cuda(device)
    pred_s = time.perf_counter() - t1

    gd = gt.gate_diagnostics_
    kd = gt.krf_diagnostics_
    shared_gt_diag = {
        "fit_s": float(fit_s),
        "pred_s": float(pred_s),
        "peak_vram_mb": vram_gt,
        "best_iter": float(gd.get("best_epoch", 0)),
        "d_eff": float(gd.get("d_total", 0)),
        "n_params": float(gd.get("n_params", 0)),
        "zero_gates": float(gd.get("n_zero_gates", 0)),
        "aspect_s": float(gd.get("aspect_s", 1.0)),
        "krf_alpha": float(kd.get("alpha", 0.0)),
    }

    t_gt = fit_temperature_on_probs(y_val_in, val_bundle_gt["trunk_raw"])
    m_gt_trunk = evaluate_probabilities(y_te, te_bundle_gt["trunk_raw"], temp=t_gt)
    m_gt_trunk.update(shared_gt_diag)
    fold_out["GateTabM v0.5 (Trunk)"] = m_gt_trunk

    m_gt_krf = evaluate_probabilities(
        y_te,
        te_bundle_gt["krf_raw"],
        temp=gt.best_temp_,
        probs_cal=te_bundle_gt["krf_cal"],
        use_cal_for_preds=True,
    )
    m_gt_krf.update(shared_gt_diag)
    fold_out["GateTabM v0.5 + KRF"] = m_gt_krf

    del gt
    gc.collect()
    return fold_out


def print_bossfight_report(records: list[dict], title: str, unique_clusters: bool = False) -> None:
    if not records:
        return
    model_names = list(records[0]["mean_results"].keys())
    print(f"\n================ {title} ================")

    if unique_clusters:
        acc_c = aggregate_unique_clusters(records, "acc", model_names, exclude_flagged=True)
        auc_c = aggregate_unique_clusters(records, "auc", model_names, exclude_flagged=True)
        llr_c = aggregate_unique_clusters(records, "logloss_raw", model_names, exclude_flagged=True)
        llc_c = aggregate_unique_clusters(records, "logloss_cal", model_names, exclude_flagged=True)
        ecr_c = aggregate_unique_clusters(records, "ece_raw", model_names, exclude_flagged=True)
        ecc_c = aggregate_unique_clusters(records, "ece_cal", model_names, exclude_flagged=True)
        clusters = list(acc_c.keys())
        print(f"Unique Clean Source Clusters: {len(clusters)}")
        acc_mat = np.array([[acc_c[c][m] for m in model_names] for c in clusters])
        auc_mat = np.array([[auc_c[c][m] for m in model_names] for c in clusters])
        llr_mat = np.array([[llr_c[c][m] for m in model_names] for c in clusters])
        llc_mat = np.array([[llc_c[c][m] for m in model_names] for c in clusters])
        ecr_mat = np.array([[ecr_c[c][m] for m in model_names] for c in clusters])
        ecc_mat = np.array([[ecc_c[c][m] for m in model_names] for c in clusters])
    else:
        acc_mat = np.array([[r["mean_results"][m]["acc"] for m in model_names] for r in records])
        auc_mat = np.array([[r["mean_results"][m]["auc"] for m in model_names] for r in records])
        llr_mat = np.array([[r["mean_results"][m]["logloss_raw"] for m in model_names] for r in records])
        llc_mat = np.array([[r["mean_results"][m]["logloss_cal"] for m in model_names] for r in records])
        ecr_mat = np.array([[r["mean_results"][m]["ece_raw"] for m in model_names] for r in records])
        ecc_mat = np.array([[r["mean_results"][m]["ece_cal"] for m in model_names] for r in records])

    # Compute mean ranks by accuracy (1 = best)
    ranks = np.zeros_like(acc_mat)
    for i in range(acc_mat.shape[0]):
        order = np.argsort(-acc_mat[i])
        r_row = np.empty(len(model_names), dtype=np.float64)
        # Tie-aware average ranks
        vals = acc_mat[i]
        for j in range(len(model_names)):
            gt = np.sum(vals > vals[j] + 1e-12)
            eq = np.sum(np.abs(vals - vals[j]) <= 1e-12)
            r_row[j] = gt + 0.5 * (eq + 1.0)
        ranks[i] = r_row

    print(
        f"{'Model':<23} {'Acc':>7} {'AUC':>7} {'LL_raw':>7} {'LL_cal':>7} "
        f"{'ECE_r':>7} {'ECE_c':>7} {'Rank':>6}"
    )
    order = np.argsort(-acc_mat.mean(axis=0))
    for j in order:
        print(
            f"{model_names[j]:<23} {acc_mat[:, j].mean():>6.2%} {np.nanmean(auc_mat[:, j]):>7.4f} "
            f"{llr_mat[:, j].mean():>7.4f} {llc_mat[:, j].mean():>7.4f} "
            f"{ecr_mat[:, j].mean():>7.4f} {ecc_mat[:, j].mean():>7.4f} {ranks[:, j].mean():>6.2f}"
        )

    f_stat, f_p = friedman_rank_test(acc_mat)
    print(f"\nFriedman omnibus test (Acc): chi2={f_stat:.3f}, p={f_p:.4g}")

    for target in ("GateTabM v0.5 + KRF", "GateTabM v0.5 (Trunk)"):
        if target not in model_names:
            continue
        t_idx = model_names.index(target)
        bases = {
            b: acc_mat[:, model_names.index(b)]
            for b in PRIMARY_BASELINES
            if b in model_names
        }
        if not bases:
            continue
        tests = wilcoxon_holm_tests(acc_mat[:, t_idx], bases)
        print(f"\n--- Paired Cluster Stats: {target} vs Primary Bosses (Accuracy) ---")
        for bname, st in tests.items():
            diff = acc_mat[:, t_idx] - bases[bname]
            w = int(np.sum(diff > 0.001))
            t = int(np.sum(np.abs(diff) <= 0.001))
            l = int(np.sum(diff < -0.001))
            print(
                f"  vs {bname:<18}: {w:2d}W/{t:2d}T/{l:2d}L  "
                f"delta={st['mean_delta']:+.2%}  95% CI=[{st['ci95_lo']:+.2%}, {st['ci95_hi']:+.2%}]  "
                f"p_raw={st['p_raw']:.4f}  p_holm={st['p_holm']:.4f}"
            )


def run_dry_run(device: str) -> None:
    print(f"=== Fair Boss-Fight Dry-Run on 4 Synthetic Stress Tests (device={device}) ===")
    for ds in load_all_benchmarks():
        cols = [f"f{i}" for i in range(ds.X_train.shape[1])]
        X_tr_all = pd.DataFrame(ds.X_train, columns=cols)
        X_te_df = pd.DataFrame(ds.X_test, columns=cols)
        tr_in, val_in = _split_inner_val(ds.y_train, val_fraction=0.15, seed=101)
        res = run_fair_fold(
            X_tr_in=X_tr_all.iloc[tr_in],
            y_tr_in=ds.y_train[tr_in],
            X_val_in=X_tr_all.iloc[val_in],
            y_val_in=ds.y_train[val_in],
            X_te_df=X_te_df,
            y_te=ds.y_test,
            cat_cols=[],
            num_cols=cols,
            n_classes=int(len(np.unique(ds.y_train))),
            seed=0,
            device=device,
        )
        print(f"\n--- {ds.name} ---")
        for name, m in res.items():
            extra = ""
            if name.startswith("GateTabM"):
                extra = (
                    f"  z={int(m['zero_gates'])}/{int(m['d_eff'])}"
                    f"  ep={int(m['best_iter'])}  s={m['aspect_s']:.2f}  krf={m['krf_alpha']:.2f}"
                )
            print(
                f"{name:<23} acc={m['acc']:.2%}  ll_r={m['logloss_raw']:.4f}  "
                f"ll_c={m['logloss_cal']:.4f}  ece_c={m['ece_cal']:.4f}  fit={m['fit_s']:.2f}s{extra}"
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
    records: list[dict] = []
    if out_path.exists():
        for line in out_path.read_text().splitlines():
            if not line.strip():
                continue
            rec = json.loads(line)
            records.append(rec)
            completed.add((rec["suite_id"], rec["task_id"]))

    for suite_id in suite_ids:
        suite = openml.study.get_suite(suite_id)
        print(
            f"\n=== OpenML Suite {suite_id} ({len(suite.tasks)} tasks, device={device}) ==="
        )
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
            X_df, y = _stratified_subsample(X_df, y, max_rows=max_rows, seed=42)

            # Sanitize column names to clean ASCII f0..f{d-1} (prevents LGBM/XGB special-char crashes)
            clean_cols = [f"f{i}" for i in range(X_df.shape[1])]
            X_df = X_df.copy()
            X_df.columns = clean_cols
            cat_cols = [c for c, is_cat in zip(clean_cols, cat_mask) if is_cat]
            num_cols = [c for c, is_cat in zip(clean_cols, cat_mask) if not is_cat]
            n_classes = int(len(np.unique(y)))

            skf = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=42)
            fold_results: list[dict[str, dict[str, float]]] = []
            n_tr_in_last, n_val_in_last = 0, 0

            for fold, (tr_i, te_i) in enumerate(skf.split(X_df, y)):
                X_tr_outer = X_df.iloc[tr_i]
                y_tr_outer = y[tr_i]
                tr_in, val_in = _split_inner_val(
                    y_tr_outer, val_fraction=0.15, seed=fold + 101
                )
                n_tr_in_last, n_val_in_last = len(tr_in), len(val_in)
                fold_res = run_fair_fold(
                    X_tr_in=X_tr_outer.iloc[tr_in],
                    y_tr_in=y_tr_outer[tr_in],
                    X_val_in=X_tr_outer.iloc[val_in],
                    y_val_in=y_tr_outer[val_in],
                    X_te_df=X_df.iloc[te_i],
                    y_te=y[te_i],
                    cat_cols=cat_cols,
                    num_cols=num_cols,
                    n_classes=n_classes,
                    seed=fold,
                    device=device,
                )
                fold_results.append(fold_res)

            model_names = list(fold_results[0].keys())
            mean_results = {
                m: {
                    k: float(np.nanmean([f[m][k] for f in fold_results]))
                    for k in fold_results[0][m].keys()
                }
                for m in model_names
            }
            std_results = {
                m: {
                    k: float(np.nanstd([f[m][k] for f in fold_results]))
                    for k in fold_results[0][m].keys()
                }
                for m in model_names
            }

            rec = {
                "suite_id": int(suite_id),
                "task_id": int(task_id),
                "dataset_name": dataset.name,
                "source_cluster": source_cluster_name(dataset.name),
                "flagged_leakage_or_drift": dataset.name in FLAGGED_BENCHMARK_DATASETS,
                "n_rows": int(len(X_df)),
                "n_train_inner": int(n_tr_in_last),
                "n_val_inner": int(n_val_in_last),
                "n_features_raw": int(X_df.shape[1]),
                "n_cat_raw": int(len(cat_cols)),
                "n_classes": n_classes,
                "fold_results": fold_results,
                "mean_results": mean_results,
                "std_results": std_results,
            }
            records.append(rec)
            with out_path.open("a") as fh:
                fh.write(json.dumps(rec) + "\n")

            gt_k = mean_results["GateTabM v0.5 + KRF"]
            scores_str = " | ".join(
                f"{m}={mean_results[m]['acc']:.2%}" for m in model_names
            )
            print(
                f"[{idx}/{len(suite.tasks)}] {dataset.name} ({len(X_df)}x{X_df.shape[1]}, "
                f"cat={len(cat_cols)}): {scores_str} "
                f"[z={gt_k['zero_gates']:.1f}/{gt_k['d_eff']:.0f} s={gt_k['aspect_s']:.2f} "
                f"krf={gt_k['krf_alpha']:.2f}]"
            )

    print_bossfight_report(records, "ALL 23 TASKS", unique_clusters=False)
    clean_recs = [r for r in records if not r["flagged_leakage_or_drift"]]
    print_bossfight_report(clean_recs, "CLEAN 19 TASKS", unique_clusters=False)
    print_bossfight_report(
        records,
        "UNIQUE-17 CLEAN SOURCE CLUSTERS (Primary Statistical Unit)",
        unique_clusters=True,
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Fair Boss-Fight Benchmark for GateTabM v0.5 on Grinsztajn suites."
    )
    parser.add_argument("--dry-run", action="store_true", help="Run on 4 synthetic tasks.")
    parser.add_argument("--suite", type=int, nargs="+", default=[337, 334])
    parser.add_argument("--folds", type=int, default=3)
    parser.add_argument("--max-rows", type=int, default=20000)
    parser.add_argument("--device", type=str, default=None)
    parser.add_argument(
        "--out",
        type=Path,
        default=Path("results/grinsztajn_v05_bossfight.jsonl"),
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
