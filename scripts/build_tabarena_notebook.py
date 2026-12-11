#!/usr/bin/env python3
"""Generate the self-contained Kaggle GPU BLIND Out-of-Sample benchmark on TabArena-26 (NeurIPS 2025).

Uses the EXACT FROZEN `GateTabM v0.5` code (zero hyperparameter or architecture edits) on
the 26 official TabPFNv2-compatible TabArena-v0.1 classification tasks (Table B.2,
`research/17-paper-positioning-and-protocol.md`):
- FULL ROWS (zero row cap, zero class balancing, natural missingness & multiclass preserved).
- 25 of 26 tasks have ZERO prior overlap with Grinsztajn-23 (only `heloc` overlaps; we report
  both **All-26 TabArena** and **Strictly Blind-25 excl. heloc**!).
- Identical Fair Boss-Fight protocol: shared 85/15 inner split, Native ES CatBoost / LightGBM /
  XGBoost (2000 trees, ES 100, 4 threads), RandomForest, literature-default `TabM-mini` (+ KRF),
  and frozen `GateTabM v0.5` (Trunk & +KRF).
- Logs Accuracy, ROC-AUC, Log-Loss (raw & cal), ECE (raw & cal), Brier, TabArena MNS
  (binary `2*AUC-1`, multiclass `1 - NLL/NLL_prior`), end-to-end timings, VRAM, param counts,
  and 10k paired bootstrap 95% CIs + Wilcoxon/Holm + Friedman omnibus tests.
"""

from __future__ import annotations

import ast
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def _strip_local_and_future_imports(src: str) -> str:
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

    cell0_md = """# GateTabM v0.5 Blind Out-of-Sample Benchmark — TabArena-26 (NeurIPS 2025)

**Zero-Tweak Generalization Test:** Evaluates the **exact frozen `GateTabM v0.5`** codebase (identical defaults to Grinsztajn Run 4, zero edits) on the **26 official TabArena-v0.1 TabPFNv2-compatible classification tasks** (Table B.2, Erickson et al., NeurIPS 2025).

### Scientific Anti-Overfitting Guarantees
1. **Strictly Blind Held-Out Suite:** 25 of 26 tasks have **never** been inspected or used during `v0.1 -> v0.5` development (only `heloc` overlaps with Grinsztajn-23; reported separately as **Strictly Blind-25** and **All-26 TabArena**).
2. **Full Rows & Natural Distributions:** Zero row capping (max $N = 12{,}684$), zero class balancing, natural missingness, and full multiclass labels preserved (6 multiclass tasks up to $C = 8$, plus pure-categorical and wide datasets up to $d = 112$).
3. **Identical Fair Boss-Fight Protocol:** Exact shared `85/15` inner split per outer fold across **Native ES CatBoost / LightGBM / XGBoost** (`2000` trees, ES `100`, `4` CPU threads), **RandomForest**, faithful **Vanilla `TabM-mini`** (`k=32, H=512, L=3`), **`TabM-mini + KRF`**, **`GateTabM v0.5 (Trunk)`** (strictly equal validation budget), and **`GateTabM v0.5 + KRF`**.
4. **TabArena Primary Metric + Full Diagnostics:** Reports **TabArena MNS** (`2*AUC - 1` for binary; `1 - NLL/NLL_prior` for multiclass, both raw and T-calibrated), Accuracy, ROC-AUC, Log-Loss, ECE, Brier, Mean Rank, end-to-end `fit_s`/`pred_s`, VRAM, param counts, and 10k paired bootstrap 95% CIs + Wilcoxon/Holm + Friedman omnibus tests.
"""

    cell1_setup = """# Fail-fast GPU & dependency preflight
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
    raise RuntimeError("CUDA GPU required for TabArena-26 blind benchmark, but CUDA is unavailable.")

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
        + sep("Frozen GateTabM v0.5 PyTorch Classifier (gate_tabm.py)")
        + gate_tabm_src
        + sep("Faithful Vanilla TabM-mini Baseline (tabm_mini.py)")
        + tabm_mini_src
    )

    cell3_runner = """# Fair Boss-Fight Fold Runner (Identical to Grinsztajn Run 4 + TabArena MNS scoring)
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import log_loss as sk_log_loss
from sklearn.model_selection import StratifiedKFold, StratifiedShuffleSplit
from sklearn.preprocessing import LabelEncoder, OneHotEncoder

PRIMARY_BASELINES = [
    "CatBoost (Native)",
    "LightGBM (Native)",
    "XGBoost (Native)",
    "TabM-mini",
]

# Official TabArena-v0.1 TabPFNv2-compatible 26 classification task IDs (Table B.2)
TABARENA_26_TASKS = [
    (363621, "blood-transfusion-service-center"),
    (363629, "diabetes"),
    (363614, "anneal"),
    (363626, "credit-g"),
    (363685, "maternal_health_risk"),
    (363696, "qsar-biodeg"),
    (363707, "website_phishing"),
    (363671, "Fitness_Club"),
    (363711, "MIC"),
    (363682, "Is-this-a-good-customer"),
    (363684, "Marketing_Campaign"),
    (363674, "hazelnut-spread-contaminant-detection"),
    (363700, "seismic-bumps"),
    (363702, "splice"),
    (363704, "students_dropout_and_academic_success"),
    (363623, "churn"),
    (363694, "polish_companies_bankruptcy"),
    (363706, "taiwanese_bankruptcy_prediction"),
    (363689, "NATICUSdroid"),
    (363624, "coil2000_insurance_policies"),
    (363619, "Bank_Customer_Churn"),
    (363676, "heloc"),
    (363712, "jm1"),
    (363632, "E-CommereShippingData"),
    (363691, "online_shoppers_intention"),
    (363681, "in_vehicle_coupon_recommendation"),
]
GRINSZTAJN_OVERLAP = {"heloc"}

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

def attach_mns(metrics, n_classes, prior_nll):
    # Attach TabArena Mean Normalized Score (binary 2*AUC-1; multiclass 1 - NLL/NLL_prior)
    if n_classes == 2:
        auc = metrics.get("auc", float("nan"))
        mns = 2.0 * auc - 1.0 if np.isfinite(auc) else float("nan")
        metrics["mns_raw"] = float(mns)
        metrics["mns_cal"] = float(mns)
    else:
        denom = max(float(prior_nll), 1e-8)
        metrics["mns_raw"] = float(1.0 - metrics["logloss_raw"] / denom)
        metrics["mns_cal"] = float(1.0 - metrics["logloss_cal"] / denom)
    return metrics

def run_fair_fold(
    X_tr_in, y_tr_in, X_val_in, y_val_in, X_te_df, y_te,
    cat_cols, num_cols, n_classes, seed=0, n_threads=4, include_tabm_krf=True,
):
    if len(np.unique(y_tr_in)) < n_classes:
        raise ValueError(f"Inner train split lost class(es): got {len(np.unique(y_tr_in))}/{n_classes}.")

    # Outer-train prior NLL for TabArena multiclass MNS normalization
    counts_tr = np.bincount(y_tr_in, minlength=n_classes).astype(np.float64)
    prior_p = np.clip(counts_tr / max(counts_tr.sum(), 1.0), 1e-7, 1.0)
    prior_p /= prior_p.sum()
    prior_nll = float(sk_log_loss(y_te, np.tile(prior_p, (len(y_te), 1)), labels=np.arange(n_classes)))

    fold_out = {}

    # 1) CatBoost (Native)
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
    m_cb = attach_mns(evaluate_probabilities(y_te, p_te_cb, temp=t_cb), n_classes, prior_nll)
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
    m_lgb = attach_mns(evaluate_probabilities(y_te, p_te_lgb, temp=t_lgb), n_classes, prior_nll)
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
    m_xgb = attach_mns(evaluate_probabilities(y_te, p_te_xgb, temp=t_xgb), n_classes, prior_nll)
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
    m_rf = attach_mns(evaluate_probabilities(y_te, p_te_rf, temp=t_rf), n_classes, prior_nll)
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
    m_tm = attach_mns(evaluate_probabilities(y_te, p_te_tm, temp=t_tm), n_classes, prior_nll)
    m_tm.update({
        "fit_s": float(fit_s), "pred_s": float(pred_s), "peak_vram_mb": vram_tm,
        "best_iter": float(tabm.diagnostics_.get("best_epoch", 0)),
        "n_params": float(tabm.diagnostics_.get("n_params", 0)),
    })
    fold_out["TabM-mini"] = m_tm

    if include_tabm_krf:
        p_te_tm_kr = align_proba_to_classes(te_b_tm["krf_raw"], tabm.classes_, n_classes)
        p_te_tm_kc = align_proba_to_classes(te_b_tm["krf_cal"], tabm.classes_, n_classes)
        m_tm_krf = attach_mns(
            evaluate_probabilities(
                y_te, p_te_tm_kr, temp=tabm.best_temp_,
                probs_cal=p_te_tm_kc, use_cal_for_preds=True,
            ),
            n_classes,
            prior_nll,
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

    # 6 & 7) Frozen GateTabM v0.5 (Trunk) and GateTabM v0.5 + KRF from ONE fit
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
    m_gt_trunk = attach_mns(evaluate_probabilities(y_te, p_te_gt, temp=t_gt), n_classes, prior_nll)
    m_gt_trunk.update(shared_gt)
    fold_out["GateTabM v0.5 (Trunk)"] = m_gt_trunk

    p_te_gt_kr = align_proba_to_classes(te_b_gt["krf_raw"], gt.classes_, n_classes)
    p_te_gt_kc = align_proba_to_classes(te_b_gt["krf_cal"], gt.classes_, n_classes)
    m_gt_krf = attach_mns(
        evaluate_probabilities(
            y_te, p_te_gt_kr, temp=gt.best_temp_,
            probs_cal=p_te_gt_kc, use_cal_for_preds=True,
        ),
        n_classes,
        prior_nll,
    )
    m_gt_krf.update(shared_gt)
    fold_out["GateTabM v0.5 + KRF"] = m_gt_krf

    del gt
    gc.collect()
    missing_models = [m for m in PRIMARY_BASELINES if m not in fold_out]
    if missing_models:
        raise RuntimeError(f"Fold missing required primary baselines: {missing_models}")
    return fold_out
"""

    cell4_tabarena = """# Full-Row Blind Run across ALL 26 Official TabArena-v0.1 Classification Tasks
N_FOLDS = 3
START_IDX = 1
RESUME_FROM_EXISTING = True
OUT_PATH = Path("/kaggle/working/tabarena26_v05_blind.jsonl")

completed = set()
records = []
if RESUME_FROM_EXISTING and OUT_PATH.exists():
    for line in OUT_PATH.read_text().splitlines():
        if not line.strip():
            continue
        rec = json.loads(line)
        records.append(rec)
        completed.add(int(rec["task_id"]))
    print(f"Resuming from {len(records)} already-completed tasks in {OUT_PATH}.")
elif OUT_PATH.exists():
    OUT_PATH.unlink()

t_run_start = time.perf_counter()
print(f"================ TabArena-26 Blind Out-of-Sample Run (Tasks {START_IDX}..26, FULL ROWS, 3 folds) ================")
for idx, (task_id, expected_name) in enumerate(TABARENA_26_TASKS, start=1):
    if idx < START_IDX:
        continue
    if task_id in completed:
        print(f"[{idx}/{len(TABARENA_26_TASKS)}] task={task_id} ({expected_name}) already logged, skipping.")
        continue

    task = openml.tasks.get_task(task_id)
    dataset = task.get_dataset()
    X_df, y_ser, cat_mask, attr_names = dataset.get_data(
        target=dataset.default_target_attribute, dataset_format="dataframe"
    )
    if y_ser.isna().any():
        keep_y = ~y_ser.isna().to_numpy()
        X_df = X_df.loc[keep_y].reset_index(drop=True)
        y_ser = y_ser.loc[keep_y].reset_index(drop=True)
    else:
        X_df = X_df.reset_index(drop=True)

    if not (len(cat_mask) == len(attr_names) == X_df.shape[1]):
        raise ValueError(
            f"OpenML metadata mismatch on {dataset.name}: "
            f"cat_mask={len(cat_mask)}, attr_names={len(attr_names)}, cols={X_df.shape[1]}"
        )
    cat_by_name = dict(zip(attr_names, cat_mask))
    if set(X_df.columns) != set(attr_names):
        raise ValueError(f"OpenML column names mismatch attr_names on {dataset.name}.")
    aligned_cat_mask = [bool(cat_by_name[c]) for c in X_df.columns]

    # Handle OpenML string/date columns marked non-categorical in cat_mask (e.g. Marketing_Campaign Dt_Customer)
    X_df = X_df.copy()
    for col_i, col_name in enumerate(list(X_df.columns)):
        if not aligned_cat_mask[col_i]:
            ser = X_df[col_name]
            if not (pd.api.types.is_numeric_dtype(ser) or pd.api.types.is_bool_dtype(ser)):
                parsed = pd.to_datetime(ser, errors="coerce", format="mixed")
                if parsed.notna().mean() >= 0.5:
                    epoch = pd.Timestamp("1970-01-01")
                    X_df[col_name] = ((parsed - epoch) / pd.Timedelta(days=1)).astype(np.float64)
                else:
                    aligned_cat_mask[col_i] = True

    y = LabelEncoder().fit_transform(y_ser.astype(str).to_numpy())
    clean_cols = [f"f{i}" for i in range(X_df.shape[1])]
    X_df.columns = clean_cols
    cat_cols = [c for c, is_cat in zip(clean_cols, aligned_cat_mask) if is_cat]
    num_cols = [c for c, is_cat in zip(clean_cols, aligned_cat_mask) if not is_cat]
    n_classes = int(len(np.unique(y)))

    min_c = int(np.bincount(y).min())
    folds_eff = min(N_FOLDS, min_c) if min_c >= 2 else 2
    skf = StratifiedKFold(n_splits=folds_eff, shuffle=True, random_state=42)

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
        "benchmark": "TabArena-v0.1-26",
        "task_id": int(task_id),
        "dataset_name": dataset.name,
        "expected_name": expected_name,
        "grinsztajn_overlap": (dataset.name in GRINSZTAJN_OVERLAP) or (expected_name in GRINSZTAJN_OVERLAP),
        "n_rows": int(len(X_df)),
        "n_train_inner": int(n_tr_in_last),
        "n_val_inner": int(n_val_in_last),
        "n_features_raw": int(X_df.shape[1]),
        "n_cat_raw": int(len(cat_cols)),
        "n_classes": n_classes,
        "n_folds": int(folds_eff),
        "fold_results": fold_results,
        "mean_results": mean_results,
        "std_results": std_results,
    }
    records.append(rec)
    with OUT_PATH.open("a") as fh:
        fh.write(json.dumps(rec) + "\\n")

    gt_k = mean_results["GateTabM v0.5 + KRF"]
    scores_str = " | ".join(
        f"{m}={mean_results[m]['mns_cal']:.3f}({mean_results[m]['acc']:.1%})" for m in model_names
    )
    print(
        f"[{idx:2d}/{len(TABARENA_26_TASKS)}] {dataset.name} ({len(X_df)}x{X_df.shape[1]}, "
        f"C={n_classes}, cat={len(cat_cols)}): {scores_str} "
        f"[z={gt_k['zero_gates']:.1f}/{gt_k['d_eff']:.0f} s={gt_k['aspect_s']:.2f} "
        f"ep={gt_k['best_iter']:.0f} krf={gt_k['krf_alpha']:.2f}]"
    )

print(f"\\nTotal TabArena-26 Blind Run wall time: {time.perf_counter() - t_run_start:.1f}s")
"""

    cell5_summary = """# NaN-Safe TabArena-26 & Strictly Blind-25 (excl. heloc) Statistical Report
def _mat(recs, metric, model_names):
    return np.array(
        [[float(r["mean_results"][m].get(metric, float("nan"))) for m in model_names] for r in recs],
        dtype=np.float64,
    )

def print_tabarena_view(recs, title):
    if not recs:
        return
    model_names = list(recs[0]["mean_results"].keys())
    print(f"\\n================ {title} ({len(recs)} datasets) ================")
    mns_r = _mat(recs, "mns_raw", model_names)
    mns_c = _mat(recs, "mns_cal", model_names)
    acc_m = _mat(recs, "acc", model_names)
    auc_m = _mat(recs, "auc", model_names)
    llr_m = _mat(recs, "logloss_raw", model_names)
    llc_m = _mat(recs, "logloss_cal", model_names)
    ecr_m = _mat(recs, "ece_raw", model_names)
    ecc_m = _mat(recs, "ece_cal", model_names)
    fit_m = _mat(recs, "fit_s", model_names)
    vrm_m = _mat(recs, "peak_vram_mb", model_names)
    prm_m = _mat(recs, "n_params", model_names)

    # Mean rank by TabArena primary MNS (calibrated)
    ranks = np.zeros_like(mns_c)
    for i in range(mns_c.shape[0]):
        vals = mns_c[i]
        for j in range(len(model_names)):
            gt = np.sum(vals > vals[j] + 1e-12)
            eq = np.sum(np.abs(vals - vals[j]) <= 1e-12)
            ranks[i, j] = gt + 0.5 * (eq + 1.0)

    print(
        f"{'Model':<23} {'MNS_r':>7} {'MNS_c':>7} {'Acc':>7} {'AUC':>7} "
        f"{'LL_r':>6} {'LL_c':>6} {'ECE_c':>6} {'Rank':>5} {'Fit_s':>6} {'VRAM':>5} {'Params':>7}"
    )
    for j in np.argsort(-np.nanmean(mns_c, axis=0)):
        prm_v = float(np.nanmean(prm_m[:, j]))
        prm_str = f"{prm_v/1e3:>6.0f}k" if np.isfinite(prm_v) else f"{'—':>7}"
        print(
            f"{model_names[j]:<23} {np.nanmean(mns_r[:, j]):>7.4f} {np.nanmean(mns_c[:, j]):>7.4f} "
            f"{np.nanmean(acc_m[:, j]):>6.2%} {np.nanmean(auc_m[:, j]):>7.4f} "
            f"{np.nanmean(llr_m[:, j]):>6.4f} {np.nanmean(llc_m[:, j]):>6.4f} {np.nanmean(ecc_m[:, j]):>6.4f} "
            f"{ranks[:, j].mean():>5.2f} {np.nanmean(fit_m[:, j]):>6.2f} {np.nanmax(vrm_m[:, j]):>5.0f} {prm_str}"
        )

    f_stat, f_p = friedman_rank_test(mns_c)
    print(f"\\nFriedman omnibus test (TabArena MNS_cal): chi2={f_stat:.3f}, p={f_p:.4g}")

    for target, note in (
        ("GateTabM v0.5 (Trunk)", "equal validation budget: ES + 7-pt temp"),
        ("GateTabM v0.5 + KRF", "post-hoc KRF arm; compare with TabM-mini + KRF too"),
    ):
        t_idx = model_names.index(target)
        for metric_name, mat, higher_better in (
            ("TabArena MNS (Cal)", mns_c, True),
            ("Accuracy", acc_m, True),
            ("ROC-AUC", auc_m, True),
            ("LogLoss (Cal)", llc_m, False),
        ):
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

print_tabarena_view(records, "ALL 26 TABARENA-v0.1 CLASSIFICATION TASKS")
blind_25 = [r for r in records if not r["grinsztajn_overlap"]]
print_tabarena_view(blind_25, "STRICTLY BLIND-25 (ZERO GRINSZTAJN OVERLAP — excl. heloc)")
multiclass_recs = [r for r in records if r["n_classes"] > 2]
print_tabarena_view(multiclass_recs, "TABARENA MULTICLASS SUBSET (C > 2)")
"""

    cells = [
        _make_cell("markdown", cell0_md),
        _make_cell("code", cell1_setup),
        _make_cell("code", cell2_core),
        _make_cell("code", cell3_runner),
        _make_cell("code", cell4_tabarena),
        _make_cell("code", cell5_summary),
    ]

    for i, c in enumerate(cells):
        if c["cell_type"] != "code":
            continue
        code = "".join(c["source"])
        cleaned = "\n".join(
            "" if ln.lstrip().startswith("!") else ln for ln in code.splitlines()
        )
        ast.parse(cleaned, filename=f"tabarena26_cell_{i}.py")
        compile(cleaned, f"tabarena26_cell_{i}.py", "exec")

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
    out_path = ROOT / "notebooks/tabarena26_v05_blind_kaggle.ipynb"
    out_path.write_text(json.dumps(nb, indent=1) + "\n")
    print(f"Built & compile()-verified {out_path} ({len(cells)} cells, {out_path.stat().st_size} bytes)")
    return out_path


if __name__ == "__main__":
    build_notebook()
