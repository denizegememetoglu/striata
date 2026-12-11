#!/usr/bin/env python3
"""Generate the self-contained Kaggle GPU benchmark notebook for DendroGateNet v0.4."""

from __future__ import annotations

import ast
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def _strip_local_and_future_imports(src: str) -> str:
    lines = []
    for line in src.splitlines():
        s = line.strip()
        if s.startswith("from neuro_decision.") or s == "from __future__ import annotations":
            continue
        lines.append(line)
    return "\n".join(lines).strip() + "\n"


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
    model_src = _strip_local_and_future_imports(
        (ROOT / "src/neuro_decision/models/dendrogate_v4_torch.py").read_text()
    )
    datasets_src = _strip_local_and_future_imports(
        (ROOT / "src/neuro_decision/datasets.py").read_text()
    )

    cell0_md = """# DendroGateNet v0.4 vs. Tree Ensembles on Grinsztajn (2022) OpenML Benchmarks

Self-contained GPU notebook benchmarking **DendroGateNet v0.4** against RandomForest, HistGBDT, MLP, XGBoost, LightGBM, and CatBoost across all **23 real tabular classification datasets** from OpenML Suites **337** (16 numerical) and **334** (7 mixed categorical + numerical).

> **Protocol note (Audit 23 P1-4 transparency):** Baselines use the same common median-imputed + OHE matrix as Runs 1 & 2 (100% of outer training rows) for strict cross-version apples-to-apples tracking (`v0.2.1 -> v0.3 -> v0.4`), whereas `DendroGateV4` trains on 85% inner train + 15% inner val (for early stopping, temperature, and KRF calibration) with native `TargetAwareTypedPreprocessor` encoding.

### What changed in v0.4 (Audit 13 + v0.3 Forensics + Audit 23 + Waves 3 & 4)
1. **Target-Aware `PLE_t` + Tie-Aware Midranks + OOF Categorical Encoding (`TargetAwareTypedPreprocessor`):** shallow 1D tree cutpoints fitted strictly inside inner-train, smooth `log1p` tail extrapolation, `"__MISSING__"` sentinel, 5-fold cross-fitted Empirical-Bayes OOF target encoding, log-frequency, compact OHE (<=12 levels), and safe pandas `Categorical`/`BooleanDtype`/`pd.NA` normalization.
2. **Coherent Proximal-SGD MCP Global Gate:** `g_global` excluded from AdamW and updated via exact Euclidean Proximal-SGD (`g_init=0.40`, `lam=0.10`, `gamma=6.5`, `integral=24.0`, zero-gradient collapse around epoch ~22). Unmasked `ctx_in` bypass removed (`g_global[j]=0` strictly zeroes feature `j` everywhere).
3. **Direct Gated GAM Skip + True TabM-Mini Rademacher Diversity + Adaptive Capacity:** post-gate linear GAM skip (`skip_W(x_gated)`), `stem_r ~ {-1, +1}`, safe periodic `freqs ~ N(0, 0.08)`, inner-train-only adaptive capacity tiers, and early stopping from **epoch 0** (fixing v0.3's `min_early_epoch=35` trap).
4. **Compact Validation Calibration + Confidence-Gated `Kernel Residual Flow (KRF)` Corrector:** 5-point temperature + 12-point preconditioned sparse LOO KRF boosting (`rho <= 1`, TabTAGE margin gate) with `alpha=0.0` safety floor.
5. **Expanded Reporting:** Accuracy, ROC-AUC, Log-Loss, ECE, restored-checkpoint gate/KRF diagnostics, and both **All-23** and **Clean-19** (excluding TabReD/TabM-flagged `electricity` and `eye_movements`) summaries.
"""

    cell1_setup = """!pip install -q openml
import warnings
warnings.filterwarnings("ignore", category=UserWarning)

import json
import time
import numpy as np
import pandas as pd
import sklearn
import torch

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
print(f"PyTorch {torch.__version__} | sklearn {sklearn.__version__} | pandas {pd.__version__} | Device: {DEVICE}")
if DEVICE == "cuda":
    print("GPU:", torch.cuda.get_device_name(0))
for _pkg in ("openml", "xgboost", "lightgbm", "catboost"):
    try:
        _m = __import__(_pkg)
        print(f"  {_pkg}: {getattr(_m, '__version__', 'installed')}")
    except Exception as _e:
        print(f"  {_pkg}: MISSING ({_e})")
"""

    cell2_model = (
        "from __future__ import annotations\n\n"
        + prep_src
        + "\n\n# "
        + "=" * 76
        + "\n# DendroGateNet v0.4 PyTorch Module\n# "
        + "=" * 76
        + "\n\n"
        + model_src
    )
    cell3_datasets = "from __future__ import annotations\n\n" + datasets_src

    cell4_dry = """# Quick GPU sanity check on the 4 synthetic stress-test tasks (~25s on T4)
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.metrics import accuracy_score, log_loss, roc_auc_score
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

FLAGGED_BENCHMARK_DATASETS = {"electricity", "eye_movements"}

def expected_calibration_error(y_true, probs, n_bins=10):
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

def build_models(seed=0):
    models = {
        "RandomForest": RandomForestClassifier(n_estimators=300, random_state=seed, n_jobs=-1),
        "HistGBDT": HistGradientBoostingClassifier(max_iter=300, random_state=seed),
        "MLP (ReLU)": make_pipeline(
            StandardScaler(),
            MLPClassifier(hidden_layer_sizes=(128, 128), max_iter=200, early_stopping=True, random_state=seed),
        ),
        "DendroGateV4": DendroGateNetV4Torch(device=DEVICE, seed=seed),
    }
    try:
        from xgboost import XGBClassifier
        models["XGBoost"] = XGBClassifier(
            n_estimators=300, learning_rate=0.05, max_depth=6,
            tree_method="hist", device="cuda" if DEVICE == "cuda" else "cpu",
            eval_metric="logloss", random_state=seed, n_jobs=-1,
        )
    except Exception:
        pass
    try:
        from lightgbm import LGBMClassifier
        models["LightGBM"] = LGBMClassifier(
            n_estimators=300, learning_rate=0.05, random_state=seed, n_jobs=-1, verbose=-1
        )
    except Exception:
        pass
    try:
        from catboost import CatBoostClassifier
        models["CatBoost"] = CatBoostClassifier(
            iterations=500, learning_rate=0.05, random_seed=seed, verbose=0
        )
    except Exception:
        pass
    return models

def score_model(model, X_tr, y_tr, X_te, y_te, cat_cols=None):
    t0 = time.perf_counter()
    if isinstance(model, DendroGateNetV4Torch):
        model.fit(X_tr, y_tr, cat_cols=cat_cols)
    else:
        model.fit(X_tr, y_tr)
    fit_s = time.perf_counter() - t0
    probs = model.predict_proba(X_te)
    probs = np.clip(probs, 1e-7, 1.0)
    probs = probs / probs.sum(axis=1, keepdims=True)
    preds = np.argmax(probs, axis=1)
    m = {
        "acc": float(accuracy_score(y_te, preds)),
        "logloss": float(log_loss(y_te, probs, labels=np.arange(probs.shape[1]))),
        "ece": expected_calibration_error(y_te, probs),
        "fit_s": fit_s,
    }
    if probs.shape[1] == 2:
        m["auc"] = float(roc_auc_score(y_te, probs[:, 1]))
    if isinstance(model, DendroGateNetV4Torch):
        gd = model.gate_diagnostics_
        kd = model.krf_diagnostics_
        m["d_eff"] = float(gd.get("d_total", 0))
        m["n_params"] = float(gd.get("n_params", 0))
        m["zero_gates"] = float(gd.get("n_zero_gates", 0))
        m["best_epoch"] = float(gd.get("best_epoch", 0))
        m["krf_alpha"] = float(kd.get("alpha", 0.0))
    return m

print("=== Synthetic Stress-Test Dry Run (v0.4) ===")
for ds in load_all_benchmarks():
    print(f"\\n--- {ds.name} ---")
    for name, mdl in build_models(seed=0).items():
        m = score_model(mdl, ds.X_train, ds.y_train, ds.X_test, ds.y_test)
        extra = ""
        if name == "DendroGateV4":
            extra = (
                f"  zeros={int(m['zero_gates'])}/{int(m['d_eff'])}"
                f"  ep={int(m['best_epoch'])}  krf_a={m['krf_alpha']:.2f}"
            )
        print(
            f"{name:<15} acc={m['acc']:.2%}  ll={m['logloss']:.4f}"
            f"  ece={m['ece']:.4f}  fit={m['fit_s']:.2f}s{extra}"
        )
"""

    cell5_openml = """# Full Grinsztajn et al. (NeurIPS 2022) OpenML classification suites:
# 337 = Numerical classification (16 datasets), 334 = Categorical+Numerical (7 datasets)
import openml
from pathlib import Path
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import LabelEncoder, OneHotEncoder

SUITE_IDS = [337, 334]
N_FOLDS = 3
MAX_ROWS = 20000
OUT_PATH = Path("/kaggle/working/grinsztajn_v04_results.jsonl")
if OUT_PATH.exists():
    OUT_PATH.unlink()

def preprocess_baseline_fold(X_tr_df, X_te_df, cat_cols, num_cols):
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
                OneHotEncoder(handle_unknown="ignore", max_categories=32, sparse_output=False),
                cat_cols,
            )
        )
    ct = ColumnTransformer(transformers, remainder="drop")
    return ct.fit_transform(X_tr_norm).astype(np.float32), ct.transform(X_te_norm).astype(np.float32)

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
        if len(X_df) > MAX_ROWS:
            rng = np.random.default_rng(42)
            sub = rng.choice(len(X_df), size=MAX_ROWS, replace=False)
            X_df = X_df.iloc[sub].reset_index(drop=True)
            y = y[sub]

        cat_cols = [c for c, is_cat in zip(attr_names, cat_mask) if is_cat]
        num_cols = [c for c, is_cat in zip(attr_names, cat_mask) if not is_cat]
        skf = StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=42)

        agg = {}
        d_eff_ohe = 0
        for fold, (tr_i, te_i) in enumerate(skf.split(X_df, y)):
            X_tr_df, X_te_df = X_df.iloc[tr_i], X_df.iloc[te_i]
            X_tr_imp, X_te_imp = preprocess_baseline_fold(X_tr_df, X_te_df, cat_cols, num_cols)
            d_eff_ohe = int(X_tr_imp.shape[1])
            y_tr, y_te = y[tr_i], y[te_i]
            for name, mdl in build_models(seed=fold).items():
                if name == "DendroGateV4":
                    agg.setdefault(name, []).append(
                        score_model(mdl, X_tr_df, y_tr, X_te_df, y_te, cat_cols=cat_cols)
                    )
                else:
                    agg.setdefault(name, []).append(
                        score_model(mdl, X_tr_imp, y_tr, X_te_imp, y_te)
                    )

        summary = {
            name: {k: float(np.mean([f[k] for f in folds])) for k in folds[0].keys()}
            for name, folds in agg.items()
        }
        rec = {
            "suite_id": suite_id,
            "task_id": task_id,
            "dataset": dataset.name,
            "flagged": dataset.name in FLAGGED_BENCHMARK_DATASETS,
            "n_rows": int(len(X_df)),
            "n_features_raw": int(X_df.shape[1]),
            "n_features_ohe": d_eff_ohe,
            "n_classes": int(len(np.unique(y))),
            "results": summary,
        }
        records.append(rec)
        with OUT_PATH.open("a") as fh:
            fh.write(json.dumps(rec) + "\\n")

        scores_str = " | ".join(f"{n}={v['acc']:.2%}" for n, v in summary.items())
        dv4 = summary["DendroGateV4"]
        diag = (
            f"[d={dv4['d_eff']:.0f} p={dv4['n_params']/1e3:.0f}k "
            f"z={dv4['zero_gates']:.1f} ep={dv4['best_epoch']:.0f} krf={dv4['krf_alpha']:.2f}]"
        )
        print(f"[{idx}/{len(suite.tasks)}] {dataset.name} ({len(X_df)}x{X_df.shape[1]}): {scores_str} {diag}")
"""

    cell6_summary = """# Aggregate Leaderboard + Mean Rank + Head-to-Head Win/Tie/Loss (All-23 & Clean-19)
def print_summary(recs, label):
    rows_acc, rows_ll, rows_ece = [], [], []
    for rec in recs:
        r_acc = {"suite": rec["suite_id"], "dataset": rec["dataset"], "flagged": rec["flagged"]}
        r_ll = {"suite": rec["suite_id"], "dataset": rec["dataset"]}
        r_ece = {"suite": rec["suite_id"], "dataset": rec["dataset"]}
        for name, vals in rec["results"].items():
            r_acc[name] = vals["acc"]
            r_ll[name] = vals["logloss"]
            r_ece[name] = vals["ece"]
        rows_acc.append(r_acc)
        rows_ll.append(r_ll)
        rows_ece.append(r_ece)

    df_acc = pd.DataFrame(rows_acc)
    df_ll = pd.DataFrame(rows_ll)
    df_ece = pd.DataFrame(rows_ece)
    model_cols = [c for c in df_acc.columns if c not in ("suite", "dataset", "flagged")]

    print(f"\\n================ {label} ({len(df_acc)} datasets) ================")
    if label == "ALL 23 DATASETS":
        display(df_acc.style.format({c: "{:.2%}" for c in model_cols}).highlight_max(subset=model_cols, axis=1))

    print("\\n--- Mean Accuracy ---")
    print(df_acc[model_cols].mean().sort_values(ascending=False).map(lambda x: f"{x:.2%}"))

    print("\\n--- Mean Log-Loss (lower is better) ---")
    print(df_ll[model_cols].mean().sort_values(ascending=True).map(lambda x: f"{x:.4f}"))

    print("\\n--- Mean ECE (lower is better) ---")
    print(df_ece[model_cols].mean().sort_values(ascending=True).map(lambda x: f"{x:.4f}"))

    print("\\n--- Mean Rank by Accuracy (lower is better) ---")
    ranks = df_acc[model_cols].rank(axis=1, ascending=False)
    print(ranks.mean().sort_values())

    print("\\n--- Head-to-Head vs DendroGateV4 (W / T / L, tie within 0.10%) ---")
    for other in model_cols:
        if other == "DendroGateV4":
            continue
        diff = df_acc["DendroGateV4"] - df_acc[other]
        w = int((diff > 0.001).sum())
        t = int((diff.abs() <= 0.001).sum())
        l = int((diff < -0.001).sum())
        print(f"vs {other:<14}: {w}W / {t}T / {l}L  (mean delta = {diff.mean():+.2%})")

print_summary(records, "ALL 23 DATASETS")
clean_records = [r for r in records if not r["flagged"]]
print_summary(clean_records, "CLEAN 19 DATASETS (excl. TabReD/TabM-flagged electricity & eye_movements)")
"""

    cells = [
        _make_cell("markdown", cell0_md),
        _make_cell("code", cell1_setup),
        _make_cell("code", cell2_model),
        _make_cell("code", cell3_datasets),
        _make_cell("code", cell4_dry),
        _make_cell("code", cell5_openml),
        _make_cell("code", cell6_summary),
    ]

    # Full Python compile() check on every code cell (catches misplaced __future__ etc.)
    for i, c in enumerate(cells):
        if c["cell_type"] != "code":
            continue
        code = "".join(c["source"])
        cleaned = "\n".join(
            "" if ln.lstrip().startswith("!") else ln for ln in code.splitlines()
        )
        ast.parse(cleaned, filename=f"kaggle_cell_{i}.py")
        compile(cleaned, f"kaggle_cell_{i}.py", "exec")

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
    out_path = ROOT / "notebooks/dendrogate_grinsztajn_kaggle.ipynb"
    out_path.write_text(json.dumps(nb, indent=1) + "\n")
    print(f"Built & AST-verified {out_path} ({len(cells)} cells, {out_path.stat().st_size} bytes)")
    return out_path


if __name__ == "__main__":
    build_notebook()
