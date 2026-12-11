#!/usr/bin/env python3
"""Generate the self-contained Kaggle GPU Leave-One-Out causal ablation notebook for v0.4."""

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


def build_ablation_notebook() -> Path:
    prep_src = _strip_local_and_future_imports(
        (ROOT / "src/neuro_decision/models/preprocessing.py").read_text()
    )
    model_src = _strip_local_and_future_imports(
        (ROOT / "src/neuro_decision/models/dendrogate_v4_torch.py").read_text()
    )
    datasets_src = _strip_local_and_future_imports(
        (ROOT / "src/neuro_decision/datasets.py").read_text()
    )

    cell0_md = """# DendroGateNet v0.4 — Leave-One-Out Causal Ablation (GPU T4)

Paired leave-one-component-out causal ablation to identify exactly which v0.4 mechanisms earn their keep and which should be cut ruthlessly in v0.5.

### 8 LOO Arms (7 trained + `- KRF` free eval on Full v0.4)
1. **Full v0.4** (reference)
2. **`- PLE_t`** (uniform quantile bins instead of target-aware 1D tree bins)
3. **`- PLR`** (`use_plr=False`, no periodic embeddings)
4. **`- MCP Gate`** (`g_global=1` fixed buffer, no Proximal-SGD)
5. **`- Diversity`** (`use_diversity=False`, no DNOF `w_div` or TabM Rademacher `stem_r`)
6. **`- Dendritic AND`** (`use_dendritic=False`, 100% smooth SwiGLU)
7. **`- GAM Skip`** (`use_gam_skip=False`, no post-gate linear skip)
8. **`- KRF`** (`apply_krf=False` on the exact same fitted Full v0.4 trunk — 0 extra training cost)

### Archetype Benchmark Panel (3-fold stratified CV, identical splits/seeds across every arm)
- **4 Synthetic Stress Tests** (`axis_noise_trap`, `oblique_xor_noise`, `variable_difficulty_3c`, `monotone_warped_rules`)
- **7 Real OpenML Archetypes** (zero TabReD-flagged leakage tasks):
  - `covertype` (Suite 337) — geometric stronghold
  - `Higgs` (Suite 337) — dense physics interactions
  - `jannis` (Suite 337) — dense 54-feature interactions
  - `california` (Suite 337) — sharp spatial thresholds
  - `Bioresponse` (Suite 337) — wide small-$N$ ($3434\\times419$)
  - `credit` (Suite 337) — noisy additive stronghold
  - `albert` (Suite 334) — mixed categorical + numerical OOF TE test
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
"""

    cell2_model = (
        "from __future__ import annotations\n\n"
        + prep_src
        + "\n\n# "
        + "=" * 76
        + "\n# DendroGateNet v0.4 PyTorch Module (with LOO ablation flags)\n# "
        + "=" * 76
        + "\n\n"
        + model_src
    )
    cell3_datasets = "from __future__ import annotations\n\n" + datasets_src

    cell4_arms = """# Define the 7 trained LOO arms (+ free '- KRF' eval on Full v0.4)
from sklearn.metrics import accuracy_score, log_loss

TRAINED_ARMS = [
    ("Full v0.4", dict()),
    ("- PLE_t", dict(use_ple_t=False)),
    ("- PLR", dict(use_plr=False)),
    ("- MCP Gate", dict(use_mcp_gate=False)),
    ("- Diversity", dict(use_diversity=False)),
    ("- Dendritic AND", dict(use_dendritic=False)),
    ("- GAM Skip", dict(use_gam_skip=False)),
]

def eval_probs(y_te, probs):
    probs = np.clip(probs, 1e-7, 1.0)
    probs = probs / probs.sum(axis=1, keepdims=True)
    preds = np.argmax(probs, axis=1)
    return {
        "acc": float(accuracy_score(y_te, preds)),
        "logloss": float(log_loss(y_te, probs, labels=np.arange(probs.shape[1]))),
    }

def run_arm_fold(kwargs, X_tr, y_tr, X_te, y_te, seed, cat_cols=None, also_eval_no_krf=False):
    mdl = DendroGateNetV4Torch(device=DEVICE, seed=seed, **kwargs)
    t0 = time.perf_counter()
    mdl.fit(X_tr, y_tr, cat_cols=cat_cols)
    fit_s = time.perf_counter() - t0
    m = eval_probs(y_te, mdl.predict_proba(X_te, apply_krf=True))
    m["fit_s"] = fit_s
    m["zeros"] = float(mdl.gate_diagnostics_.get("n_zero_gates", 0))
    m["ep"] = float(mdl.gate_diagnostics_.get("best_epoch", 0))
    m["krf_a"] = float(mdl.krf_diagnostics_.get("alpha", 0.0))
    if also_eval_no_krf:
        m_no_krf = eval_probs(y_te, mdl.predict_proba(X_te, apply_krf=False))
        m_no_krf["fit_s"] = fit_s
        return m, m_no_krf
    return m, None

print("=== 1) Synthetic Stress-Test LOO Ablation (2 seeds) ===")
synth_rows = []
for ds in load_all_benchmarks():
    arm_scores = {}
    for arm_name, kw in TRAINED_ARMS:
        vals_main, vals_nokrf = [], []
        for s in (0, 1):
            m, mnk = run_arm_fold(
                kw, ds.X_train, ds.y_train, ds.X_test, ds.y_test,
                seed=s, also_eval_no_krf=(arm_name == "Full v0.4"),
            )
            vals_main.append(m)
            if mnk is not None:
                vals_nokrf.append(mnk)
        arm_scores[arm_name] = {k: float(np.mean([v[k] for v in vals_main])) for k in ("acc", "logloss", "fit_s")}
        if vals_nokrf:
            arm_scores["- KRF"] = {k: float(np.mean([v[k] for v in vals_nokrf])) for k in ("acc", "logloss", "fit_s")}
    synth_rows.append({"dataset": ds.name, "scores": arm_scores})
    base = arm_scores["Full v0.4"]["acc"]
    parts = [f"{a}={v['acc']:.2%}({v['acc']-base:+.2%})" for a, v in arm_scores.items()]
    print(f"  {ds.name:<24} " + " | ".join(parts))
"""

    cell5_real = """# 2) Real OpenML 7-Archetype Panel LOO Ablation (3-fold stratified CV, 20k row cap)
import openml
from pathlib import Path
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import LabelEncoder

TARGET_PANEL = [
    (337, "covertype"),
    (337, "Higgs"),
    (337, "jannis"),
    (337, "california"),
    (337, "Bioresponse"),
    (337, "credit"),
    (334, "albert"),
]
N_FOLDS = 3
MAX_ROWS = 20000
OUT_PATH = Path("/kaggle/working/v04_loo_ablation.jsonl")
if OUT_PATH.exists():
    OUT_PATH.unlink()

# Resolve task IDs by suite + dataset name cleanly
suite_cache = {sid: openml.study.get_suite(sid).tasks for sid in (337, 334)}
resolved = []
for sid, want_name in TARGET_PANEL:
    found = None
    for tid in suite_cache[sid]:
        task = openml.tasks.get_task(tid)
        ds = task.get_dataset()
        if ds.name == want_name:
            found = (sid, tid, ds)
            break
    if found is None:
        raise RuntimeError(f"Could not locate {want_name} in OpenML suite {sid}")
    resolved.append(found)
print("Resolved 7 archetype tasks:", [(s, tid, ds.name) for s, tid, ds in resolved])

real_rows = []
for idx, (sid, tid, dataset) in enumerate(resolved, start=1):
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
    skf = StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=42)
    splits = list(skf.split(X_df, y))

    arm_agg = {}
    for arm_name, kw in TRAINED_ARMS:
        for fold, (tr_i, te_i) in enumerate(splits):
            m, mnk = run_arm_fold(
                kw,
                X_df.iloc[tr_i],
                y[tr_i],
                X_df.iloc[te_i],
                y[te_i],
                seed=fold,
                cat_cols=cat_cols,
                also_eval_no_krf=(arm_name == "Full v0.4"),
            )
            arm_agg.setdefault(arm_name, []).append(m)
            if mnk is not None:
                arm_agg.setdefault("- KRF", []).append(mnk)

    summary = {
        arm: {k: float(np.mean([f[k] for f in folds])) for k in folds[0].keys()}
        for arm, folds in arm_agg.items()
    }
    rec = {
        "suite_id": sid,
        "task_id": tid,
        "dataset": f"{dataset.name} ({sid})",
        "n_rows": int(len(X_df)),
        "n_features": int(X_df.shape[1]),
        "results": summary,
    }
    real_rows.append(rec)
    with OUT_PATH.open("a") as fh:
        fh.write(json.dumps(rec) + "\\n")

    base = summary["Full v0.4"]["acc"]
    parts = [f"{a}={v['acc']:.2%}({v['acc']-base:+.2%})" for a, v in summary.items()]
    print(f"[{idx}/{len(resolved)}] {rec['dataset']} ({len(X_df)}x{X_df.shape[1]}): " + " | ".join(parts))
"""

    cell6_verdict = """# Final Causal Keep/Cut Scorecard (Negative delta = removing hurt -> KEEP; Positive delta = removing helped -> CUT!)
def report_table(rows, key_field, title):
    arm_order = ["Full v0.4", "- PLE_t", "- PLR", "- MCP Gate", "- Diversity", "- Dendritic AND", "- GAM Skip", "- KRF"]
    acc_data, ll_data = [], []
    for r in rows:
        sc = r[key_field]
        acc_data.append({"dataset": r["dataset"], **{a: sc[a]["acc"] for a in arm_order}})
        ll_data.append({"dataset": r["dataset"], **{a: sc[a]["logloss"] for a in arm_order}})
    df_acc = pd.DataFrame(acc_data).set_index("dataset")
    df_ll = pd.DataFrame(ll_data).set_index("dataset")

    print(f"\\n================ {title} ================")
    display(df_acc.style.format("{:.2%}"))

    base_acc = df_acc["Full v0.4"]
    base_ll = df_ll["Full v0.4"]
    print(f"\\n--- Causal LOO Delta vs Full v0.4 ({title}) ---")
    print(f"{'Arm':<18} {'Mean Acc':>9} {'Delta Acc':>10} {'Delta NLL':>10} {'Hurt/Tie/Help':>15}  Verdict")
    for arm in arm_order:
        if arm == "Full v0.4":
            print(f"{arm:<18} {base_acc.mean():>8.2%} {'base':>10} {'base':>10} {'—':>15}  REF")
            continue
        da = df_acc[arm] - base_acc
        dl = df_ll[arm] - base_ll  # positive delta NLL means removing HURT calibration
        hurt = int((da < -0.001).sum())
        tie = int((da.abs() <= 0.001).sum())
        helped = int((da > 0.001).sum())
        mean_da = float(da.mean())
        verdict = "KEEP (earned keep)" if mean_da < -0.0015 else ("CUT (dead weight!)" if mean_da > 0.001 else "NEUTRAL (check NLL)")
        print(f"{arm:<18} {df_acc[arm].mean():>8.2%} {mean_da:>+9.2%} {float(dl.mean()):>+10.4f} {f'{hurt}H/{tie}T/{helped}W':>15}  {verdict}")

report_table(synth_rows, "scores", "SYNTHETIC 4-TASK LOO ABLATION")
report_table(real_rows, "results", "REAL 7-ARCHETYPE LOO ABLATION")
"""

    cells = [
        _make_cell("markdown", cell0_md),
        _make_cell("code", cell1_setup),
        _make_cell("code", cell2_model),
        _make_cell("code", cell3_datasets),
        _make_cell("code", cell4_arms),
        _make_cell("code", cell5_real),
        _make_cell("code", cell6_verdict),
    ]

    for i, c in enumerate(cells):
        if c["cell_type"] != "code":
            continue
        code = "".join(c["source"])
        cleaned = "\n".join(
            "" if ln.lstrip().startswith("!") else ln for ln in code.splitlines()
        )
        ast.parse(cleaned, filename=f"ablation_cell_{i}.py")
        compile(cleaned, f"ablation_cell_{i}.py", "exec")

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
    out_path = ROOT / "notebooks/dendrogate_v04_ablation_kaggle.ipynb"
    out_path.write_text(json.dumps(nb, indent=1) + "\n")
    print(f"Built & compiled {out_path} ({len(cells)} cells, {out_path.stat().st_size} bytes)")
    return out_path


if __name__ == "__main__":
    build_ablation_notebook()
