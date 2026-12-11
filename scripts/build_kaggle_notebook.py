#!/usr/bin/env python3
"""Generate the self-contained Kaggle GPU Fair Boss-Fight notebook for GateTabM v0.5."""

from __future__ import annotations

import ast
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def _strip_local_and_future_imports(src: str) -> str:
    """Strip single-line and multi-line `from neuro_decision...` and `__future__` imports."""
    lines = src.splitlines()
    out: list[str] = []
    skip_parens = False
    for line in lines:
        s = line.strip()
        if skip_parens:
            if ")" in s:
                skip_parens = False
            continue
        if s == "from __future__ import annotations":
            continue
        if s.startswith("from neuro_decision.") or s.startswith("import neuro_decision"):
            if "(" in s and ")" not in s:
                skip_parens = True
            continue
        out.append(line)
    return "\n".join(out).strip() + "\n"


def _make_cell(cell_type: str, text: str) -> dict:
    lines = text.splitlines(keepends=True)
    if cell_type == "markdown":
        return {"cell_type": "markdown", "metadata": {}, "source": lines}
    return {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": lines,
    }


def build_notebook() -> Path:
    prep_src = _strip_local_and_future_imports(
        (ROOT / "src/neuro_decision/models/preprocessing.py").read_text()
    )
    eval_src = _strip_local_and_future_imports(
        (ROOT / "src/neuro_decision/eval_utils.py").read_text()
    )
    krf_src = _strip_local_and_future_imports(
        (ROOT / "src/neuro_decision/models/krf.py").read_text()
    )
    gate_tabm_src = _strip_local_and_future_imports(
        (ROOT / "src/neuro_decision/models/gate_tabm.py").read_text()
    )
    tabm_mini_src = _strip_local_and_future_imports(
        (ROOT / "src/neuro_decision/models/tabm_mini.py").read_text()
    )
    datasets_src = _strip_local_and_future_imports(
        (ROOT / "src/neuro_decision/datasets.py").read_text()
    )

    cell0_md = """# GateTabM v0.5 Fair Boss-Fight Benchmark (Grinsztajn 2022 OpenML Suites 337 & 334)

Self-contained GPU notebook implementing the **hostile-reviewer-proof Fair Boss-Fight Protocol** (`research/24-neon-v05-review.md`):

### Protocol Guarantees (Zero Confounds)
1. **Stratified 20k Row Cap:** Stratified subsampling (`StratifiedShuffleSplit`) instead of unstratified sampling.
2. **Exact Shared `85/15` Inner Split:** Every model — `CatBoost (Native)`, `LightGBM (Native)`, `XGBoost (Native)`, `RandomForest`, faithful `TabM-mini`, and `GateTabM v0.5` — trains strictly on the **exact same 85% inner rows** and early-stops / calibrates on the **exact same 15% inner val rows**.
3. **Native-Categorical Early-Stopped GBDTs:** All three GBDTs use native categoricals (`cat_features` / frozen train-only `CategoricalDtype`), `2000` max trees, `100`-round early stopping, and locked `4` CPU threads.
4. **Faithful Vanilla `TabM-mini` (Gorishniy et al., ICLR 2025):** Receives the **exact same `TargetAwareTypedPreprocessor` + `PLR`** inputs as `GateTabM v0.5` to isolate our architectural deltas cleanly (+ `TabM-mini + KRF` diagnostic control).
5. **Dual Raw + Temperature-Scaled Calibration:** Every single model logs BOTH raw and 1D val-T-scaled Log-Loss, ECE, and Brier.
6. **Three Reporting Views + Formal Inference:** All-23, Clean-19, and **Unique-17 Clean Source Clusters** (merging duplicate `covertype` and `default-credit` views) with 10,000-resample paired bootstrap 95% CIs, Wilcoxon + Holm-Bonferroni tests, and Friedman omnibus test.
"""

    cell1_setup = """!pip install -q openml
import warnings
warnings.filterwarnings("ignore", category=UserWarning)

import gc
import json
import time
from pathlib import Path
import numpy as np
import pandas as pd
import sklearn
import torch

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
print(f"PyTorch {torch.__version__} | sklearn {sklearn.__version__} | pandas {pd.__version__} | Device: {DEVICE}")
if DEVICE == "cuda":
    print("GPU:", torch.cuda.get_device_name(0))
for _pkg in ("openml", "xgboost", "lightgbm", "catboost", "scipy"):
    try:
        _m = __import__(_pkg)
        print(f"  {_pkg}: {getattr(_m, '__version__', 'installed')}")
    except Exception as _e:
        print(f"  {_pkg}: MISSING ({_e})")
"""

    sep = lambda title: f"\n\n# {'=' * 76}\n# {title}\n# {'=' * 76}\n\n"
    cell2_core = (
        "from __future__ import annotations\n\n"
        + prep_src
        + sep("Shared Evaluation, Temperature Scaling & Statistical Inference (eval_utils.py)")
        + eval_src
        + sep("Composable Confidence-Gated KRF Corrector (krf.py)")
        + krf_src
        + sep("GateTabM v0.5 PyTorch Classifier (gate_tabm.py)")
        + gate_tabm_src
        + sep("Faithful Vanilla TabM-mini Baseline (tabm_mini.py)")
        + tabm_mini_src
    )

    cell3_datasets = "from __future__ import annotations\n\n" + datasets_src

    cell4_runner = """# Fair Boss-Fight Fold Runner (Shared 85/15 Split, Native GBDTs, TabM-mini, GateTabM v0.5)
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.model_selection import StratifiedKFold, StratifiedShuffleSplit
from sklearn.preprocessing import LabelEncoder, OneHotEncoder

PRIMARY_BASELINES = [
    "CatBoost (Native)",
    "LightGBM (Native)",
    "XGBoost (Native)",
    "TabM-mini",
]

def _sync_cuda():
    if DEVICE == "cuda" and torch.cuda.is_available():
        torch.cuda.synchronize()

def _reset_vram():
    if DEVICE == "cuda" and torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()

def _peak_vram_mb():
    if DEVICE == "cuda" and torch.cuda.is_available():
        return float(torch.cuda.max_memory_allocated() / 1e6)
    return 0.0

def stratified_subsample(X_df, y, max_rows=20000, seed=42):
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

def split_inner_val(y_tr, val_fraction=0.15, seed=101):
    n = len(y_tr)
    counts = np.bincount(y_tr)
    if np.all(counts >= 2) and int(round(n * val_fraction)) >= len(counts):
        sss = StratifiedShuffleSplit(n_splits=1, test_size=val_fraction, random_state=seed)
        return next(sss.split(np.zeros(n), y_tr))
    rng = np.random.default_rng(seed)
    perm = rng.permutation(n)
    n_val = max(int(round(n * val_fraction)), 20)
    return perm[n_val:], perm[:n_val]

def preprocess_rf_fold(X_tr_df, X_val_df, X_te_df, cat_cols, num_cols):
    X_tr_n = normalize_categorical_df(X_tr_df, cat_cols)
    X_val_n = normalize_categorical_df(X_val_df, cat_cols)
    X_te_n = normalize_categorical_df(X_te_df, cat_cols)
    transformers = []
    if num_cols:
        transformers.append(("num", SimpleImputer(strategy="median", keep_empty_features=True), num_cols))
    if cat_cols:
        transformers.append(
            ("cat", OneHotEncoder(handle_unknown="ignore", max_categories=32, sparse_output=False), cat_cols)
        )
    ct = ColumnTransformer(transformers, remainder="drop")
    return (
        ct.fit_transform(X_tr_n).astype(np.float32),
        ct.transform(X_val_n).astype(np.float32),
        ct.transform(X_te_n).astype(np.float32),
    )

def run_fair_fold(
    X_tr_in, y_tr_in, X_val_in, y_val_in, X_te_df, y_te,
    cat_cols, num_cols, n_classes, seed=0, n_threads=4, include_tabm_krf=True,
):
    fold_out = {}

    # 1) CatBoost (Native)
    from catboost import CatBoostClassifier
    X_tr_cb, X_val_cb, X_te_cb = prepare_native_catboost_dfs(X_tr_in, X_val_in, X_te_df, cat_cols)
    cb = CatBoostClassifier(
        iterations=2000, learning_rate=0.05, depth=6, l2_leaf_reg=3.0,
        loss_function="Logloss" if n_classes == 2 else "MultiClass",
        eval_metric="Logloss" if n_classes == 2 else "MultiClass",
        random_seed=seed, thread_count=n_threads, verbose=0,
    )
    t0 = time.perf_counter()
    cb.fit(
        X_tr_cb, y_tr_in,
        cat_features=cat_cols if cat_cols else None,
        eval_set=(X_val_cb, y_val_in),
        early_stopping_rounds=100, use_best_model=True,
    )
    fit_s = time.perf_counter() - t0
    p_val_cb = cb.predict_proba(X_val_cb)
    t1 = time.perf_counter()
    p_te_cb = cb.predict_proba(X_te_cb)
    pred_s = time.perf_counter() - t1
    t_cb = fit_temperature_on_probs(y_val_in, p_val_cb)
    m_cb = evaluate_probabilities(y_te, p_te_cb, temp=t_cb)
    m_cb.update({"fit_s": float(fit_s), "pred_s": float(pred_s), "peak_vram_mb": 0.0, "best_iter": float(cb.get_best_iteration() or 0)})
    fold_out["CatBoost (Native)"] = m_cb

    # 2 & 3) LightGBM (Native) & XGBoost (Native)
    import lightgbm as lgb
    from lightgbm import LGBMClassifier
    from xgboost import XGBClassifier

    X_tr_lgb, X_val_lgb, X_te_lgb = prepare_native_tree_category_dfs(X_tr_in, X_val_in, X_te_df, cat_cols)
    lgbm = LGBMClassifier(
        n_estimators=2000, learning_rate=0.05, num_leaves=31, min_child_samples=20,
        subsample=0.8, subsample_freq=1, colsample_bytree=0.8,
        random_state=seed, n_jobs=n_threads, verbose=-1,
    )
    t0 = time.perf_counter()
    lgbm.fit(
        X_tr_lgb, y_tr_in,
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
    m_lgb.update({"fit_s": float(fit_s), "pred_s": float(pred_s), "peak_vram_mb": 0.0, "best_iter": float(lgbm.best_iteration_ or 2000)})
    fold_out["LightGBM (Native)"] = m_lgb

    xgb = XGBClassifier(
        n_estimators=2000, learning_rate=0.05, max_depth=6,
        subsample=0.8, colsample_bytree=0.8, tree_method="hist",
        enable_categorical=True, max_cat_to_onehot=4,
        early_stopping_rounds=100,
        eval_metric="logloss" if n_classes == 2 else "mlogloss",
        device="cpu", n_jobs=n_threads, random_state=seed,
    )
    t0 = time.perf_counter()
    xgb.fit(X_tr_lgb, y_tr_in, eval_set=[(X_val_lgb, y_val_in)], verbose=False)
    fit_s = time.perf_counter() - t0
    p_val_xgb = xgb.predict_proba(X_val_lgb)
    t1 = time.perf_counter()
    p_te_xgb = xgb.predict_proba(X_te_lgb)
    pred_s = time.perf_counter() - t1
    t_xgb = fit_temperature_on_probs(y_val_in, p_val_xgb)
    m_xgb = evaluate_probabilities(y_te, p_te_xgb, temp=t_xgb)
    m_xgb.update({"fit_s": float(fit_s), "pred_s": float(pred_s), "peak_vram_mb": 0.0, "best_iter": float(getattr(xgb, "best_iteration", 0))})
    fold_out["XGBoost (Native)"] = m_xgb

    # 4) RandomForest historical control
    X_tr_rf, X_val_rf, X_te_rf = preprocess_rf_fold(X_tr_in, X_val_in, X_te_df, cat_cols, num_cols)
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

    # 5) Faithful Vanilla TabM-mini (+ optional KRF diagnostic control)
    _reset_vram()
    tabm = VanillaTabMMiniTorch(fit_krf=include_tabm_krf, device=DEVICE, seed=seed)
    _sync_cuda()
    t0 = time.perf_counter()
    tabm.fit(X_tr_in, y_tr_in, cat_cols=cat_cols, X_val=X_val_in, y_val=y_val_in)
    _sync_cuda()
    fit_s = time.perf_counter() - t0
    vram_tm = _peak_vram_mb()

    val_b_tm = tabm.predict_proba_bundle(X_val_in)
    _sync_cuda()
    t1 = time.perf_counter()
    te_b_tm = tabm.predict_proba_bundle(X_te_df)
    _sync_cuda()
    pred_s = time.perf_counter() - t1

    t_tm = fit_temperature_on_probs(y_val_in, val_b_tm["trunk_raw"])
    m_tm = evaluate_probabilities(y_te, te_b_tm["trunk_raw"], temp=t_tm)
    m_tm.update({
        "fit_s": float(fit_s), "pred_s": float(pred_s), "peak_vram_mb": vram_tm,
        "best_iter": float(tabm.diagnostics_.get("best_epoch", 0)),
        "n_params": float(tabm.diagnostics_.get("n_params", 0)),
    })
    fold_out["TabM-mini"] = m_tm

    if include_tabm_krf:
        m_tm_krf = evaluate_probabilities(
            y_te, te_b_tm["krf_raw"], temp=tabm.best_temp_,
            probs_cal=te_b_tm["krf_cal"], use_cal_for_preds=True,
        )
        m_tm_krf.update({
            "fit_s": float(fit_s), "pred_s": float(pred_s), "peak_vram_mb": vram_tm,
            "best_iter": float(tabm.diagnostics_.get("best_epoch", 0)),
            "n_params": float(tabm.diagnostics_.get("n_params", 0)),
            "krf_alpha": float(tabm.krf_diagnostics_.get("alpha", 0.0)),
        })
        fold_out["TabM-mini + KRF"] = m_tm_krf

    del tabm
    gc.collect()

    # 6 & 7) GateTabM v0.5 (Trunk) and GateTabM v0.5 + KRF from ONE single fit
    _reset_vram()
    gt = GateTabMClassifier(use_krf=True, device=DEVICE, seed=seed)
    _sync_cuda()
    t0 = time.perf_counter()
    gt.fit(X_tr_in, y_tr_in, cat_cols=cat_cols, X_val=X_val_in, y_val=y_val_in)
    _sync_cuda()
    fit_s = time.perf_counter() - t0
    vram_gt = _peak_vram_mb()

    val_b_gt = gt.predict_proba_bundle(X_val_in)
    _sync_cuda()
    t1 = time.perf_counter()
    te_b_gt = gt.predict_proba_bundle(X_te_df)
    _sync_cuda()
    pred_s = time.perf_counter() - t1

    gd = gt.gate_diagnostics_
    kd = gt.krf_diagnostics_
    shared_gt = {
        "fit_s": float(fit_s), "pred_s": float(pred_s), "peak_vram_mb": vram_gt,
        "best_iter": float(gd.get("best_epoch", 0)),
        "d_eff": float(gd.get("d_total", 0)),
        "n_params": float(gd.get("n_params", 0)),
        "zero_gates": float(gd.get("n_zero_gates", 0)),
        "aspect_s": float(gd.get("aspect_s", 1.0)),
        "krf_alpha": float(kd.get("alpha", 0.0)),
    }

    t_gt = fit_temperature_on_probs(y_val_in, val_b_gt["trunk_raw"])
    m_gt_trunk = evaluate_probabilities(y_te, te_b_gt["trunk_raw"], temp=t_gt)
    m_gt_trunk.update(shared_gt)
    fold_out["GateTabM v0.5 (Trunk)"] = m_gt_trunk

    m_gt_krf = evaluate_probabilities(
        y_te, te_b_gt["krf_raw"], temp=gt.best_temp_,
        probs_cal=te_b_gt["krf_cal"], use_cal_for_preds=True,
    )
    m_gt_krf.update(shared_gt)
    fold_out["GateTabM v0.5 + KRF"] = m_gt_krf

    del gt
    gc.collect()
    return fold_out

print("=== Fair Boss-Fight Synthetic Dry-Run (v0.5) ===")
for ds in load_all_benchmarks():
    cols = [f"f{i}" for i in range(ds.X_train.shape[1])]
    X_tr_all = pd.DataFrame(ds.X_train, columns=cols)
    X_te_df = pd.DataFrame(ds.X_test, columns=cols)
    tr_in, val_in = split_inner_val(ds.y_train, val_fraction=0.15, seed=101)
    res = run_fair_fold(
        X_tr_all.iloc[tr_in], ds.y_train[tr_in],
        X_tr_all.iloc[val_in], ds.y_train[val_in],
        X_te_df, ds.y_test,
        cat_cols=[], num_cols=cols, n_classes=int(len(np.unique(ds.y_train))), seed=0,
    )
    print(f"\\n--- {ds.name} ---")
    for name, m in res.items():
        extra = ""
        if name.startswith("GateTabM"):
            extra = f"  z={int(m['zero_gates'])}/{int(m['d_eff'])}  ep={int(m['best_iter'])}  s={m['aspect_s']:.2f}  krf={m['krf_alpha']:.2f}"
        print(f"{name:<23} acc={m['acc']:.2%}  ll_r={m['logloss_raw']:.4f}  ll_c={m['logloss_cal']:.4f}  ece_c={m['ece_cal']:.4f}  fit={m['fit_s']:.2f}s{extra}")
"""

    cell5_openml = """# Full 23-Dataset Fair Boss-Fight Benchmark (OpenML Suites 337 & 334)
import openml

SUITE_IDS = [337, 334]
N_FOLDS = 3
MAX_ROWS = 20000
OUT_PATH = Path("/kaggle/working/grinsztajn_v05_bossfight.jsonl")
if OUT_PATH.exists():
    OUT_PATH.unlink()

t_run_start = time.perf_counter()
records = []
for suite_id in SUITE_IDS:
    suite = openml.study.get_suite(suite_id)
    print(f"\\n================ OpenML Suite {suite_id} ({len(suite.tasks)} tasks) ================")
    for idx, task_id in enumerate(suite.tasks, start=1):
        task = openml.tasks.get_task(task_id)
        dataset = task.get_dataset()
        X_df, y_ser, cat_mask, attr_names = dataset.get_data(
            target=dataset.default_target_attribute, dataset_format="dataframe"
        )
        y = LabelEncoder().fit_transform(y_ser.to_numpy())
        X_df, y = stratified_subsample(X_df, y, max_rows=MAX_ROWS, seed=42)

        clean_cols = [f"f{i}" for i in range(X_df.shape[1])]
        X_df = X_df.copy()
        X_df.columns = clean_cols
        cat_cols = [c for c, is_cat in zip(clean_cols, cat_mask) if is_cat]
        num_cols = [c for c, is_cat in zip(clean_cols, cat_mask) if not is_cat]
        n_classes = int(len(np.unique(y)))

        skf = StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=42)
        fold_results = []
        n_tr_in_last, n_val_in_last = 0, 0

        for fold, (tr_i, te_i) in enumerate(skf.split(X_df, y)):
            X_tr_outer = X_df.iloc[tr_i]
            y_tr_outer = y[tr_i]
            tr_in, val_in = split_inner_val(y_tr_outer, val_fraction=0.15, seed=fold + 101)
            n_tr_in_last, n_val_in_last = len(tr_in), len(val_in)
            fold_res = run_fair_fold(
                X_tr_outer.iloc[tr_in], y_tr_outer[tr_in],
                X_tr_outer.iloc[val_in], y_tr_outer[val_in],
                X_df.iloc[te_i], y[te_i],
                cat_cols=cat_cols, num_cols=num_cols, n_classes=n_classes, seed=fold,
            )
            fold_results.append(fold_res)

        model_names = list(fold_results[0].keys())
        mean_results = {
            m: {k: float(np.nanmean([f[m][k] for f in fold_results])) for k in fold_results[0][m].keys()}
            for m in model_names
        }
        std_results = {
            m: {k: float(np.nanstd([f[m][k] for f in fold_results])) for k in fold_results[0][m].keys()}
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
        with OUT_PATH.open("a") as fh:
            fh.write(json.dumps(rec) + "\\n")

        gt_k = mean_results["GateTabM v0.5 + KRF"]
        scores_str = " | ".join(f"{m}={mean_results[m]['acc']:.2%}" for m in model_names)
        print(
            f"[{idx}/{len(suite.tasks)}] {dataset.name} ({len(X_df)}x{X_df.shape[1]}, cat={len(cat_cols)}): "
            f"{scores_str} [z={gt_k['zero_gates']:.1f}/{gt_k['d_eff']:.0f} s={gt_k['aspect_s']:.2f} "
            f"ep={gt_k['best_iter']:.0f} krf={gt_k['krf_alpha']:.2f}]"
        )

print(f"\\nTotal 23-dataset Fair Boss-Fight wall time: {time.perf_counter() - t_run_start:.1f}s")
"""

    cell6_summary = """# Statistical Summary: All-23, Clean-19, Suite-337 Clean-14, and Unique-17 Clean Source Clusters
def print_view(recs, title, unique_clusters=False):
    if not recs:
        return
    model_names = list(recs[0]["mean_results"].keys())
    print(f"\\n================ {title} ================")
    if unique_clusters:
        acc_c = aggregate_unique_clusters(recs, "acc", model_names, exclude_flagged=True)
        auc_c = aggregate_unique_clusters(recs, "auc", model_names, exclude_flagged=True)
        llr_c = aggregate_unique_clusters(recs, "logloss_raw", model_names, exclude_flagged=True)
        llc_c = aggregate_unique_clusters(recs, "logloss_cal", model_names, exclude_flagged=True)
        ecr_c = aggregate_unique_clusters(recs, "ece_raw", model_names, exclude_flagged=True)
        ecc_c = aggregate_unique_clusters(recs, "ece_cal", model_names, exclude_flagged=True)
        brc_c = aggregate_unique_clusters(recs, "brier_cal", model_names, exclude_flagged=True)
        fit_c = aggregate_unique_clusters(recs, "fit_s", model_names, exclude_flagged=True)
        prd_c = aggregate_unique_clusters(recs, "pred_s", model_names, exclude_flagged=True)
        vrm_c = aggregate_unique_clusters(recs, "peak_vram_mb", model_names, exclude_flagged=True)
        keys = list(acc_c.keys())
        print(f"Units: {len(keys)} unique clean source clusters")
        M = lambda d: np.array([[d[k][m] for m in model_names] for k in keys])
        acc_mat, auc_mat = M(acc_c), M(auc_c)
        llr_mat, llc_mat = M(llr_c), M(llc_c)
        ecr_mat, ecc_mat = M(ecr_c), M(ecc_c)
        brc_mat = M(brc_c)
        fit_mat, prd_mat, vrm_mat = M(fit_c), M(prd_c), M(vrm_c)
    else:
        print(f"Units: {len(recs)} tasks")
        M = lambda k: np.array([[r["mean_results"][m][k] for m in model_names] for r in recs])
        acc_mat, auc_mat = M("acc"), M("auc")
        llr_mat, llc_mat = M("logloss_raw"), M("logloss_cal")
        ecr_mat, ecc_mat = M("ece_raw"), M("ece_cal")
        brc_mat = M("brier_cal")
        fit_mat, prd_mat, vrm_mat = M("fit_s"), M("pred_s"), M("peak_vram_mb")

    ranks = np.zeros_like(acc_mat)
    for i in range(acc_mat.shape[0]):
        vals = acc_mat[i]
        for j in range(len(model_names)):
            gt = np.sum(vals > vals[j] + 1e-12)
            eq = np.sum(np.abs(vals - vals[j]) <= 1e-12)
            ranks[i, j] = gt + 0.5 * (eq + 1.0)

    print(
        f"{'Model':<23} {'Acc':>7} {'AUC':>7} {'LL_raw':>7} {'LL_cal':>7} "
        f"{'ECE_r':>6} {'ECE_c':>6} {'Brier':>6} {'Rank':>5} {'Fit_s':>6} {'Pred':>6} {'VRAM':>6}"
    )
    for j in np.argsort(-acc_mat.mean(axis=0)):
        print(
            f"{model_names[j]:<23} {acc_mat[:, j].mean():>6.2%} {np.nanmean(auc_mat[:, j]):>7.4f} "
            f"{llr_mat[:, j].mean():>7.4f} {llc_mat[:, j].mean():>7.4f} "
            f"{ecr_mat[:, j].mean():>6.4f} {ecc_mat[:, j].mean():>6.4f} {brc_mat[:, j].mean():>6.4f} "
            f"{ranks[:, j].mean():>5.2f} {fit_mat[:, j].mean():>6.2f} {prd_mat[:, j].mean():>6.3f} "
            f"{vrm_mat[:, j].max():>6.0f}"
        )

    f_stat, f_p = friedman_rank_test(acc_mat)
    print(f"\\nFriedman omnibus test (Acc): chi2={f_stat:.3f}, p={f_p:.4g}")

    for target in ("GateTabM v0.5 + KRF", "GateTabM v0.5 (Trunk)"):
        t_idx = model_names.index(target)
        for metric_name, mat, higher_better in (
            ("Accuracy", acc_mat, True),
            ("ROC-AUC", auc_mat, True),
            ("LogLoss (Cal)", llc_mat, False),
            ("ECE (Cal)", ecc_mat, False),
        ):
            bases = {b: mat[:, model_names.index(b)] for b in PRIMARY_BASELINES if b in model_names}
            tests = wilcoxon_holm_tests(mat[:, t_idx], bases)
            print(f"\\n--- {target} vs Primary Bosses ({metric_name}) ---")
            for bname, st in tests.items():
                diff = mat[:, t_idx] - bases[bname]
                if higher_better:
                    w, t, l = int((diff > 0.001).sum()), int((np.abs(diff) <= 0.001).sum()), int((diff < -0.001).sum())
                else:
                    w, t, l = int((diff < -0.001).sum()), int((np.abs(diff) <= 0.001).sum()), int((diff > 0.001).sum())
                fmt = "{:+.2%}" if metric_name == "Accuracy" else "{:+.4f}"
                print(
                    f"  vs {bname:<18}: {w:2d}W/{t:2d}T/{l:2d}L  "
                    f"delta={fmt.format(st['mean_delta'])}  "
                    f"95% CI=[{fmt.format(st['ci95_lo'])}, {fmt.format(st['ci95_hi'])}]  "
                    f"p_raw={st['p_raw']:.4f}  p_holm={st['p_holm']:.4f}"
                )

print_view(records, "ALL 23 TASKS", unique_clusters=False)
clean_recs = [r for r in records if not r["flagged_leakage_or_drift"]]
print_view(clean_recs, "CLEAN 19 TASKS (excl. electricity & eye_movements)", unique_clusters=False)
s337_clean = [r for r in clean_recs if r["suite_id"] == 337]
print_view(s337_clean, "SUITE 337 CLEAN-14 (Pure Numerical)", unique_clusters=False)
print_view(records, "UNIQUE-17 CLEAN SOURCE CLUSTERS (PRIMARY STATISTICAL UNIT)", unique_clusters=True)
"""

    cells = [
        _make_cell("markdown", cell0_md),
        _make_cell("code", cell1_setup),
        _make_cell("code", cell2_core),
        _make_cell("code", cell3_datasets),
        _make_cell("code", cell4_runner),
        _make_cell("code", cell5_openml),
        _make_cell("code", cell6_summary),
    ]

    # Full Python compile() verification on EVERY code cell (Audit 23 P0-1 permanent guard)
    for i, c in enumerate(cells):
        if c["cell_type"] != "code":
            continue
        code = "".join(c["source"])
        cleaned = "\n".join(
            "" if ln.lstrip().startswith("!") else ln for ln in code.splitlines()
        )
        ast.parse(cleaned, filename=f"bossfight_cell_{i}.py")
        compile(cleaned, f"bossfight_cell_{i}.py", "exec")

    nb = {
        "cells": cells,
        "metadata": {
            "kernelspec": {
                "display_name": "Python 3",
                "language": "python",
                "name": "python3",
            },
            "language_info": {"name": "python", "version": "3.10.12"},
        },
        "nbformat": 4,
        "nbformat_minor": 4,
    }
    out_path = ROOT / "notebooks/grinsztajn_v05_bossfight_kaggle.ipynb"
    out_path.write_text(json.dumps(nb, indent=1) + "\n")
    print(f"Built & compile()-verified {out_path} ({len(cells)} cells, {out_path.stat().st_size} bytes)")
    return out_path


if __name__ == "__main__":
    build_notebook()
