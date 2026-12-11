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

Self-contained GPU notebook implementing the **Audit 24 & 25-verified Fair Boss-Fight Protocol**:

### Protocol Guarantees (Zero Confounds)
1. **Fail-Fast Preflight:** Verifies CUDA GPU, required libraries (`openml`, `catboost`, `lightgbm`, `xgboost`, `scipy`, `sklearn`, `torch`), and OpenML metadata alignment before running any task.
2. **Class-Preserving Stratified 20k Row Cap & Shared `85/15` Inner Split:** Every model — `CatBoost (Native)`, `LightGBM (Native)`, `XGBoost (Native)`, `RandomForest`, literature-default `TabM-mini`, and `GateTabM v0.5` — trains strictly on the **exact same 85% inner rows** and early-stops / calibrates on the **exact same 15% inner val rows**, with probability columns explicitly aligned to global `0..C-1`.
3. **Native-Categorical Early-Stopped GBDTs:** All three GBDTs use native categoricals (`cat_features` / frozen train-only `CategoricalDtype`), `2000` max trees, `100`-round early stopping, and locked `4` CPU threads.
4. **Architecture-Level Neural Comparison:** Faithful literature-default `TabM-mini` (Gorishniy et al., ICLR 2025: `k=32, H=512, L=3`) and adaptive-capacity `GateTabM v0.5` share the identical `TargetAwareTypedPreprocessor` recipe, with per-model parameter counts reported explicitly.
5. **Explicit Validation-Budget Separation:** `GateTabM v0.5 (Trunk)` vs. GBDTs & `TabM-mini` is the strictly equal-validation-budget comparison (early stopping + 7-point 1D temperature only). `GateTabM v0.5 + KRF` and `TabM-mini + KRF` are explicitly labeled as post-hoc KRF-corrected arms (12-point KRF selection grid on `val_in`).
6. **Apples-to-Apples Timing & NaN-Safe Inference:** `fit_s` and `pred_s` include preprocessing for ALL models (tree and neural); `peak_vram_mb` measures end-to-end fit + predict peak VRAM. Summary reports All-23, Clean-19, Suite-337 Clean-14, and **Unique-17 Clean Source Clusters** with metric-specific finite-cluster bootstrap 95% CIs, Wilcoxon + Holm-Bonferroni, and Friedman tests.
"""

    cell1_setup = """# Fail-fast GPU & dependency preflight (Audit 25 P0-3 & P1-7)
import importlib.util
import subprocess
import sys
import warnings

warnings.filterwarnings("ignore", category=UserWarning)

if importlib.util.find_spec("openml") is None:
    subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "openml"])

import gc
import json
import time
from pathlib import Path
import numpy as np
import pandas as pd
import scipy
import sklearn
import torch
import openml
import catboost
import lightgbm as lgb
import xgboost

REQUIRE_CUDA = True
if REQUIRE_CUDA and not torch.cuda.is_available():
    raise RuntimeError("CUDA GPU required for Run 4 Fair Boss-Fight, but torch.cuda.is_available() is False.")

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
assert hasattr(catboost, "CatBoostClassifier")
assert hasattr(lgb, "LGBMClassifier") and hasattr(lgb, "early_stopping")
assert hasattr(xgboost, "XGBClassifier")

print(f"PyTorch {torch.__version__} | sklearn {sklearn.__version__} | pandas {pd.__version__} | Device: {DEVICE}")
if DEVICE == "cuda":
    props = torch.cuda.get_device_properties(0)
    print(f"GPU: {props.name} ({props.total_memory / 1e9:.1f} GB VRAM)")
print(
    f"Libraries OK: openml={openml.__version__} | catboost={catboost.__version__} | "
    f"lightgbm={lgb.__version__} | xgboost={xgboost.__version__} | scipy={scipy.__version__}"
)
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

# Opt-in synthetic dry-run flag (default False so Run 4 spends 100% GPU quota on real tasks; Audit 25 P0-1)
RUN_SYNTHETIC_DRY_RUN = False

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
    n = len(X_df)
    if n <= max_rows:
        return X_df.reset_index(drop=True), y
    uniq, counts = np.unique(y, return_counts=True)
    if len(uniq) > max_rows:
        raise ValueError(f"max_rows={max_rows} smaller than n_classes={len(uniq)}.")
    if np.all(counts >= 2) and max_rows >= len(uniq):
        sss = StratifiedShuffleSplit(n_splits=1, train_size=max_rows, random_state=seed)
        sub, _ = next(sss.split(np.zeros(n), y))
    else:
        rng = np.random.default_rng(seed)
        must_keep = [int(np.flatnonzero(y == c)[0]) for c in uniq]
        keep_set = set(must_keep)
        rest = np.array([i for i in range(n) if i not in keep_set], dtype=np.int64)
        extra = rng.choice(rest, size=max_rows - len(must_keep), replace=False)
        sub = np.concatenate([np.array(must_keep, dtype=np.int64), extra])
        rng.shuffle(sub)
    return X_df.iloc[sub].reset_index(drop=True), y[sub]

def split_inner_val(y_tr, val_fraction=0.15, seed=101):
    n = len(y_tr)
    uniq, counts = np.unique(y_tr, return_counts=True)
    n_val_target = max(int(round(n * val_fraction)), len(uniq))
    if np.all(counts >= 2) and n_val_target <= n - len(uniq):
        sss = StratifiedShuffleSplit(n_splits=1, test_size=val_fraction, random_state=seed)
        return next(sss.split(np.zeros(n), y_tr))
    rng = np.random.default_rng(seed)
    tr_list, val_list = [], []
    for c in uniq:
        idx_c = np.flatnonzero(y_tr == c)
        rng.shuffle(idx_c)
        if len(idx_c) == 1:
            tr_list.append(int(idx_c[0]))
        else:
            nv = max(1, min(len(idx_c) - 1, int(round(len(idx_c) * val_fraction))))
            val_list.extend(idx_c[:nv].tolist())
            tr_list.extend(idx_c[nv:].tolist())
    return np.array(tr_list, dtype=np.int64), np.array(val_list, dtype=np.int64)

def preprocess_rf_fold(X_tr_df, X_val_df, X_te_df, cat_cols, num_cols):
    t0 = time.perf_counter()
    X_tr_n = normalize_categorical_df(X_tr_df, cat_cols)
    X_val_n = normalize_categorical_df(X_val_df, cat_cols)
    transformers = []
    if num_cols:
        transformers.append(("num", SimpleImputer(strategy="median", keep_empty_features=True), num_cols))
    if cat_cols:
        transformers.append(
            ("cat", OneHotEncoder(handle_unknown="ignore", max_categories=32, sparse_output=False), cat_cols)
        )
    ct = ColumnTransformer(transformers, remainder="drop")
    X_tr_arr = ct.fit_transform(X_tr_n).astype(np.float32)
    X_val_arr = ct.transform(X_val_n).astype(np.float32)
    prep_tr_s = time.perf_counter() - t0

    t1 = time.perf_counter()
    X_te_n = normalize_categorical_df(X_te_df, cat_cols)
    X_te_arr = ct.transform(X_te_n).astype(np.float32)
    prep_te_s = time.perf_counter() - t1
    return X_tr_arr, X_val_arr, X_te_arr, prep_tr_s, prep_te_s

def run_fair_fold(
    X_tr_in, y_tr_in, X_val_in, y_val_in, X_te_df, y_te,
    cat_cols, num_cols, n_classes, seed=0, n_threads=4, include_tabm_krf=True,
):
    if len(np.unique(y_tr_in)) < n_classes:
        raise ValueError(f"Inner train split lost class(es): got {len(np.unique(y_tr_in))}/{n_classes}.")
    fold_out = {}

    # 1) CatBoost (Native; end-to-end prep + fit/pred timing)
    from catboost import CatBoostClassifier
    t0 = time.perf_counter()
    X_tr_cb, X_val_cb, _ = prepare_native_catboost_dfs(X_tr_in, X_val_in, X_val_in.iloc[:0], cat_cols)
    cb = CatBoostClassifier(
        iterations=2000, learning_rate=0.05, depth=6, l2_leaf_reg=3.0,
        loss_function="Logloss" if n_classes == 2 else "MultiClass",
        eval_metric="Logloss" if n_classes == 2 else "MultiClass",
        random_seed=seed, thread_count=n_threads, verbose=0,
    )
    cb.fit(
        X_tr_cb, y_tr_in,
        cat_features=cat_cols if cat_cols else None,
        eval_set=(X_val_cb, y_val_in),
        early_stopping_rounds=100, use_best_model=True,
    )
    fit_s = time.perf_counter() - t0
    p_val_cb = align_proba_to_classes(cb.predict_proba(X_val_cb), cb.classes_, n_classes)

    t1 = time.perf_counter()
    _, _, X_te_cb = prepare_native_catboost_dfs(X_tr_in.iloc[:0], X_val_in.iloc[:0], X_te_df, cat_cols)
    p_te_cb = align_proba_to_classes(cb.predict_proba(X_te_cb), cb.classes_, n_classes)
    pred_s = time.perf_counter() - t1
    t_cb = fit_temperature_on_probs(y_val_in, p_val_cb)
    m_cb = evaluate_probabilities(y_te, p_te_cb, temp=t_cb)
    m_cb.update({
        "fit_s": float(fit_s), "pred_s": float(pred_s), "peak_vram_mb": 0.0,
        "best_iter": float(cb.get_best_iteration() or 0), "n_params": float("nan"),
    })
    fold_out["CatBoost (Native)"] = m_cb

    # 2 & 3) LightGBM (Native) & XGBoost (Native)
    from lightgbm import LGBMClassifier
    from xgboost import XGBClassifier

    t_p_tr = time.perf_counter()
    X_tr_lgb, X_val_lgb, _ = prepare_native_tree_category_dfs(X_tr_in, X_val_in, X_val_in.iloc[:0], cat_cols)
    prep_tree_tr_s = time.perf_counter() - t_p_tr

    t_p_te = time.perf_counter()
    _, _, X_te_lgb = prepare_native_tree_category_dfs(X_tr_in, X_val_in.iloc[:0], X_te_df, cat_cols)
    prep_tree_te_s = time.perf_counter() - t_p_te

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
    fit_s = (time.perf_counter() - t0) + prep_tree_tr_s
    p_val_lgb = align_proba_to_classes(lgbm.predict_proba(X_val_lgb), lgbm.classes_, n_classes)
    t1 = time.perf_counter()
    p_te_lgb = align_proba_to_classes(lgbm.predict_proba(X_te_lgb), lgbm.classes_, n_classes)
    pred_s = (time.perf_counter() - t1) + prep_tree_te_s
    t_lgb = fit_temperature_on_probs(y_val_in, p_val_lgb)
    m_lgb = evaluate_probabilities(y_te, p_te_lgb, temp=t_lgb)
    m_lgb.update({
        "fit_s": float(fit_s), "pred_s": float(pred_s), "peak_vram_mb": 0.0,
        "best_iter": float(lgbm.best_iteration_ or 2000), "n_params": float("nan"),
    })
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
    fit_s = (time.perf_counter() - t0) + prep_tree_tr_s
    p_val_xgb = align_proba_to_classes(xgb.predict_proba(X_val_lgb), xgb.classes_, n_classes)
    t1 = time.perf_counter()
    p_te_xgb = align_proba_to_classes(xgb.predict_proba(X_te_lgb), xgb.classes_, n_classes)
    pred_s = (time.perf_counter() - t1) + prep_tree_te_s
    t_xgb = fit_temperature_on_probs(y_val_in, p_val_xgb)
    m_xgb = evaluate_probabilities(y_te, p_te_xgb, temp=t_xgb)
    m_xgb.update({
        "fit_s": float(fit_s), "pred_s": float(pred_s), "peak_vram_mb": 0.0,
        "best_iter": float(getattr(xgb, "best_iteration", 0)), "n_params": float("nan"),
    })
    fold_out["XGBoost (Native)"] = m_xgb

    # 4) RandomForest historical control
    X_tr_rf, X_val_rf, X_te_rf, rf_prep_tr_s, rf_prep_te_s = preprocess_rf_fold(
        X_tr_in, X_val_in, X_te_df, cat_cols, num_cols
    )
    rf = RandomForestClassifier(n_estimators=300, random_state=seed, n_jobs=n_threads)
    t0 = time.perf_counter()
    rf.fit(X_tr_rf, y_tr_in)
    fit_s = (time.perf_counter() - t0) + rf_prep_tr_s
    p_val_rf = align_proba_to_classes(rf.predict_proba(X_val_rf), rf.classes_, n_classes)
    t1 = time.perf_counter()
    p_te_rf = align_proba_to_classes(rf.predict_proba(X_te_rf), rf.classes_, n_classes)
    pred_s = (time.perf_counter() - t1) + rf_prep_te_s
    t_rf = fit_temperature_on_probs(y_val_in, p_val_rf)
    m_rf = evaluate_probabilities(y_te, p_te_rf, temp=t_rf)
    m_rf.update({"fit_s": float(fit_s), "pred_s": float(pred_s), "peak_vram_mb": 0.0, "n_params": float("nan")})
    fold_out["RandomForest"] = m_rf

    # 5) Faithful Vanilla TabM-mini (+ optional KRF diagnostic control)
    _reset_vram()
    tabm = VanillaTabMMiniTorch(fit_krf=include_tabm_krf, device=DEVICE, seed=seed)
    _sync_cuda()
    t0 = time.perf_counter()
    tabm.fit(X_tr_in, y_tr_in, cat_cols=cat_cols, X_val=X_val_in, y_val=y_val_in)
    _sync_cuda()
    fit_s = time.perf_counter() - t0

    val_b_tm = tabm.predict_proba_bundle(X_val_in)
    _sync_cuda()
    t1 = time.perf_counter()
    te_b_tm = tabm.predict_proba_bundle(X_te_df)
    _sync_cuda()
    pred_s = time.perf_counter() - t1
    vram_tm = _peak_vram_mb()

    p_val_tm = align_proba_to_classes(val_b_tm["trunk_raw"], tabm.classes_, n_classes)
    p_te_tm = align_proba_to_classes(te_b_tm["trunk_raw"], tabm.classes_, n_classes)
    t_tm = fit_temperature_on_probs(y_val_in, p_val_tm)
    m_tm = evaluate_probabilities(y_te, p_te_tm, temp=t_tm)
    m_tm.update({
        "fit_s": float(fit_s), "pred_s": float(pred_s), "peak_vram_mb": vram_tm,
        "best_iter": float(tabm.diagnostics_.get("best_epoch", 0)),
        "n_params": float(tabm.diagnostics_.get("n_params", 0)),
    })
    fold_out["TabM-mini"] = m_tm

    if include_tabm_krf:
        p_te_tm_kr = align_proba_to_classes(te_b_tm["krf_raw"], tabm.classes_, n_classes)
        p_te_tm_kc = align_proba_to_classes(te_b_tm["krf_cal"], tabm.classes_, n_classes)
        m_tm_krf = evaluate_probabilities(
            y_te, p_te_tm_kr, temp=tabm.best_temp_,
            probs_cal=p_te_tm_kc, use_cal_for_preds=True,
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

    val_b_gt = gt.predict_proba_bundle(X_val_in)
    _sync_cuda()
    t1 = time.perf_counter()
    te_b_gt = gt.predict_proba_bundle(X_te_df)
    _sync_cuda()
    pred_s = time.perf_counter() - t1
    vram_gt = _peak_vram_mb()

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

    p_val_gt = align_proba_to_classes(val_b_gt["trunk_raw"], gt.classes_, n_classes)
    p_te_gt = align_proba_to_classes(te_b_gt["trunk_raw"], gt.classes_, n_classes)
    t_gt = fit_temperature_on_probs(y_val_in, p_val_gt)
    m_gt_trunk = evaluate_probabilities(y_te, p_te_gt, temp=t_gt)
    m_gt_trunk.update(shared_gt)
    fold_out["GateTabM v0.5 (Trunk)"] = m_gt_trunk

    p_te_gt_kr = align_proba_to_classes(te_b_gt["krf_raw"], gt.classes_, n_classes)
    p_te_gt_kc = align_proba_to_classes(te_b_gt["krf_cal"], gt.classes_, n_classes)
    m_gt_krf = evaluate_probabilities(
        y_te, p_te_gt_kr, temp=gt.best_temp_,
        probs_cal=p_te_gt_kc, use_cal_for_preds=True,
    )
    m_gt_krf.update(shared_gt)
    fold_out["GateTabM v0.5 + KRF"] = m_gt_krf

    del gt
    gc.collect()
    missing_models = [m for m in PRIMARY_BASELINES if m not in fold_out]
    if missing_models:
        raise RuntimeError(f"Fold missing required primary baselines: {missing_models}")
    return fold_out

if RUN_SYNTHETIC_DRY_RUN:
    print("=== Optional Synthetic Dry-Run (v0.5) ===")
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
else:
    print("Fold runner ready (RUN_SYNTHETIC_DRY_RUN=False -> proceeding straight to OpenML Suites 337 & 334).")
"""

    cell5_openml = """# Full 23-Dataset Fair Boss-Fight Benchmark (OpenML Suites 337 & 334)
SUITE_IDS = [337, 334]
N_FOLDS = 3
MAX_ROWS = 20000
RESUME_FROM_EXISTING = True
OUT_PATH = Path("/kaggle/working/grinsztajn_v05_bossfight.jsonl")

completed = set()
records = []
if RESUME_FROM_EXISTING and OUT_PATH.exists():
    for line in OUT_PATH.read_text().splitlines():
        if not line.strip():
            continue
        rec = json.loads(line)
        records.append(rec)
        completed.add((rec["suite_id"], rec["task_id"]))
    print(f"Resuming from {len(records)} already-completed tasks in {OUT_PATH}.")
elif OUT_PATH.exists():
    OUT_PATH.unlink()

t_run_start = time.perf_counter()
for suite_id in SUITE_IDS:
    suite = openml.study.get_suite(suite_id)
    print(f"\\n================ OpenML Suite {suite_id} ({len(suite.tasks)} tasks) ================")
    for idx, task_id in enumerate(suite.tasks, start=1):
        if (suite_id, task_id) in completed:
            print(f"[{idx}/{len(suite.tasks)}] task={task_id} already logged, skipping.")
            continue

        task = openml.tasks.get_task(task_id)
        dataset = task.get_dataset()
        X_df, y_ser, cat_mask, attr_names = dataset.get_data(
            target=dataset.default_target_attribute, dataset_format="dataframe"
        )
        # Explicit OpenML metadata length + column-order verification (Audit 25 P1-5)
        if not (len(cat_mask) == len(attr_names) == X_df.shape[1]):
            raise ValueError(
                f"OpenML metadata mismatch on {dataset.name}: "
                f"cat_mask={len(cat_mask)}, attr_names={len(attr_names)}, cols={X_df.shape[1]}"
            )
        cat_by_name = dict(zip(attr_names, cat_mask))
        if set(X_df.columns) != set(attr_names):
            raise ValueError(f"OpenML column names mismatch attr_names on {dataset.name}.")
        aligned_cat_mask = [bool(cat_by_name[c]) for c in X_df.columns]

        y = LabelEncoder().fit_transform(y_ser.to_numpy())
        X_df, y = stratified_subsample(X_df, y, max_rows=MAX_ROWS, seed=42)
        y = LabelEncoder().fit_transform(y)

        clean_cols = [f"f{i}" for i in range(X_df.shape[1])]
        X_df = X_df.copy()
        X_df.columns = clean_cols
        cat_cols = [c for c, is_cat in zip(clean_cols, aligned_cat_mask) if is_cat]
        num_cols = [c for c, is_cat in zip(clean_cols, aligned_cat_mask) if not is_cat]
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

    cell6_summary = """# NaN-Safe Statistical Summary: All-23, Clean-19, Suite-337 Clean-14, and Unique-17 Clean Source Clusters
def _metric_matrix(recs, metric, model_names, unique_clusters):
    if unique_clusters:
        cl = aggregate_unique_clusters(recs, metric, model_names, exclude_flagged=True)
        keys = sorted(cl.keys())
        if not keys:
            return np.empty((0, len(model_names)), dtype=np.float64), 0
        return np.array([[cl[k][m] for m in model_names] for k in keys], dtype=np.float64), len(keys)
    mat = np.array(
        [[float(r["mean_results"][m].get(metric, float("nan"))) for m in model_names] for r in recs],
        dtype=np.float64,
    )
    return mat, len(recs)

def print_view(recs, title, unique_clusters=False):
    if not recs:
        return
    model_names = list(recs[0]["mean_results"].keys())
    print(f"\\n================ {title} ================")
    acc_mat, n_acc = _metric_matrix(recs, "acc", model_names, unique_clusters)
    auc_mat, n_auc = _metric_matrix(recs, "auc", model_names, unique_clusters)
    llr_mat, _ = _metric_matrix(recs, "logloss_raw", model_names, unique_clusters)
    llc_mat, _ = _metric_matrix(recs, "logloss_cal", model_names, unique_clusters)
    ecr_mat, _ = _metric_matrix(recs, "ece_raw", model_names, unique_clusters)
    ecc_mat, _ = _metric_matrix(recs, "ece_cal", model_names, unique_clusters)
    brc_mat, _ = _metric_matrix(recs, "brier_cal", model_names, unique_clusters)
    fit_mat, _ = _metric_matrix(recs, "fit_s", model_names, unique_clusters)
    prd_mat, _ = _metric_matrix(recs, "pred_s", model_names, unique_clusters)
    vrm_mat, _ = _metric_matrix(recs, "peak_vram_mb", model_names, unique_clusters)
    prm_mat, _ = _metric_matrix(recs, "n_params", model_names, unique_clusters)

    unit_lbl = "unique clean source clusters" if unique_clusters else "tasks"
    print(f"Units: {n_acc} {unit_lbl} (finite AUC units: {n_auc})")
    if n_acc == 0:
        print("No finite units available.")
        return

    ranks = np.zeros_like(acc_mat)
    for i in range(acc_mat.shape[0]):
        vals = acc_mat[i]
        for j in range(len(model_names)):
            gt = np.sum(vals > vals[j] + 1e-12)
            eq = np.sum(np.abs(vals - vals[j]) <= 1e-12)
            ranks[i, j] = gt + 0.5 * (eq + 1.0)

    print(
        f"{'Model':<23} {'Acc':>7} {'AUC':>7} {'LL_raw':>7} {'LL_cal':>7} "
        f"{'ECE_r':>6} {'ECE_c':>6} {'Brier':>6} {'Rank':>5} {'Fit_s':>6} {'Pred':>6} {'VRAM':>5} {'Params':>7}"
    )
    for j in np.argsort(-np.nanmean(acc_mat, axis=0)):
        auc_v = float(np.nanmean(auc_mat[:, j])) if auc_mat.shape[0] > 0 else float("nan")
        prm_v = float(np.nanmean(prm_mat[:, j])) if prm_mat.shape[0] > 0 else float("nan")
        prm_str = f"{prm_v/1e3:>6.0f}k" if np.isfinite(prm_v) else f"{'—':>7}"
        print(
            f"{model_names[j]:<23} {np.nanmean(acc_mat[:, j]):>6.2%} {auc_v:>7.4f} "
            f"{np.nanmean(llr_mat[:, j]):>7.4f} {np.nanmean(llc_mat[:, j]):>7.4f} "
            f"{np.nanmean(ecr_mat[:, j]):>6.4f} {np.nanmean(ecc_mat[:, j]):>6.4f} {np.nanmean(brc_mat[:, j]):>6.4f} "
            f"{ranks[:, j].mean():>5.2f} {np.nanmean(fit_mat[:, j]):>6.2f} {np.nanmean(prd_mat[:, j]):>6.3f} "
            f"{np.nanmax(vrm_mat[:, j]):>5.0f} {prm_str}"
        )

    f_stat, f_p = friedman_rank_test(acc_mat)
    print(f"\\nFriedman omnibus test (Acc): chi2={f_stat:.3f}, p={f_p:.4g}")

    for target, note in (
        ("GateTabM v0.5 (Trunk)", "equal validation budget: ES + 7-pt temp"),
        ("GateTabM v0.5 + KRF", "post-hoc KRF arm; compare with TabM-mini + KRF too"),
    ):
        t_idx = model_names.index(target)
        for metric_name, mat, higher_better in (
            ("Accuracy", acc_mat, True),
            ("ROC-AUC", auc_mat, True),
            ("LogLoss (Cal)", llc_mat, False),
            ("ECE (Cal)", ecc_mat, False),
        ):
            if mat.shape[0] == 0:
                print(f"\\n--- {target} vs Primary Bosses ({metric_name}): unavailable (0 finite units) ---")
                continue
            bases = {b: mat[:, model_names.index(b)] for b in PRIMARY_BASELINES if b in model_names}
            if target.endswith("+ KRF") and "TabM-mini + KRF" in model_names:
                bases["TabM-mini + KRF"] = mat[:, model_names.index("TabM-mini + KRF")]
            tests = wilcoxon_holm_tests(mat[:, t_idx], bases)
            print(f"\\n--- {target} ({note}) — {metric_name} ---")
            for bname, st in tests.items():
                mask = np.isfinite(mat[:, t_idx]) & np.isfinite(bases[bname])
                diff = mat[mask, t_idx] - bases[bname][mask]
                if higher_better:
                    w, t, l = int((diff > 0.001).sum()), int((np.abs(diff) <= 0.001).sum()), int((diff < -0.001).sum())
                else:
                    w, t, l = int((diff < -0.001).sum()), int((np.abs(diff) <= 0.001).sum()), int((diff > 0.001).sum())
                fmt = "{:+.2%}" if metric_name == "Accuracy" else "{:+.4f}"
                print(
                    f"  vs {bname:<18} (n={int(st['n_valid']):2d}): {w:2d}W/{t:2d}T/{l:2d}L  "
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
