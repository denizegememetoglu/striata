#!/usr/bin/env python3
"""Tests for scripts/analyze_runs.py (runnable as a plain script).

Verifies:
  1. Synthetic Run 6a/6b/6c + Run 7 JSONL files matching the real notebook schemas
     recover planted effects (C3/C5/C6 significant, C1/C2/C4 not significant),
     parity pass/fail, seed variability, gate Jaccard (empty=1.0), PM audit,
     exploratory 6-dataset new-seed check, LaTeX booktabs formatting, and PDF figures.
  2. Holm-Bonferroni is applied ONCE across exactly six p-values.
  3. Bootstrap 95% CIs contain the true planted mean differences.
  4. Missing / failed / skipped / disabled cells are audited and never silently
     zero-filled, and datasets are dropped pairwise only when a side is missing.
  5. Reproduction check reads the real results/raw/ JSONL files and
     results/kaggle_v05_tabarena26_blind.md without error and flags deviations > 0.002.
  6. Missing CLI inputs are skipped cleanly without crashing.
"""

from __future__ import annotations

import json
import math
import re
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
SCRIPTS_DIR = ROOT / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import analyze_runs as ar  # noqa: E402

RUN4_RAW = ROOT / "results/raw/run4_grinsztajn_v05_bossfight.jsonl"
RUN5_RAW = ROOT / "results/raw/run5_tabarena26_v05_blind_tasks11-26.jsonl"
RUN5_MD = ROOT / "results/kaggle_v05_tabarena26_blind.md"


def _make_model_entry(
    mns_cal: float,
    acc: float,
    auc: float = 0.85,
    ll_cal: float = 0.35,
    ece_cal: float = 0.02,
    fit_s: float = 2.5,
    n_params: float = float("nan"),
    extra: dict | None = None,
) -> dict:
    d = {
        "status": "ok",
        "acc": float(acc),
        "auc": float(auc),
        "logloss_raw": float(ll_cal + 0.002),
        "logloss_cal": float(ll_cal),
        "ece_raw": float(ece_cal + 0.003),
        "ece_cal": float(ece_cal),
        "brier_raw": 0.16,
        "brier_cal": 0.15,
        "temp_cal": 1.0,
        "mns_raw": float(mns_cal),
        "mns_cal": float(mns_cal),
        "fit_s": float(fit_s),
        "pred_s": 0.05,
        "peak_vram_mb": 120.0 if math.isfinite(n_params) else 0.0,
        "best_iter": 15.0,
        "n_params": float(n_params) if math.isfinite(n_params) else float("nan"),
    }
    if extra:
        d.update(extra)
    return d


def _make_provenance(
    n_raw: int,
    zero_raw_indices: list[int],
    n_real_raw: int | None = None,
) -> dict:
    # 2 engineered cols per raw feature
    eng_to_raw = [r for r in range(n_raw) for _ in range(2)]
    zset = set(zero_raw_indices)
    zero_eng = [i for i, r in enumerate(eng_to_raw) if r in zset]
    prov = {
        "n_gated_cols": len(eng_to_raw),
        "n_exact_zero_gates": len(zero_eng),
        "zero_gate_col_indices": zero_eng,
        "eng_col_to_raw_idx": eng_to_raw,
        "n_raw_features": n_raw,
        "n_raw_features_fully_zeroed": len(zset),
        "fully_zeroed_raw_indices": sorted(zset),
    }
    if n_real_raw is not None:
        real_z = [r for r in sorted(zset) if r < n_real_raw]
        dist_z = [r for r in sorted(zset) if r >= n_real_raw]
        prov.update({
            "n_real_raw_features": n_real_raw,
            "n_distractor_raw_features": n_raw - n_real_raw,
            "n_real_raw_features_fully_zeroed": len(real_z),
            "n_distractor_raw_features_fully_zeroed": len(dist_z),
            "real_raw_fully_zeroed_indices": real_z,
            "distractor_raw_fully_zeroed_indices": dist_z,
        })
    return prov


def _write_jsonl(path: Path, records: list[dict]) -> None:
    with path.open("w", encoding="utf-8") as fh:
        for r in records:
            fh.write(json.dumps(r) + "\n")


def _build_synthetic_suite(tmp: Path) -> tuple[Path, Path, Path, Path, dict]:
    """Generate synthetic 6a, 6b, 6c, 7 JSONL files with known planted effects."""
    rng = np.random.default_rng(12345)
    high_zero_tids = {tid for tid, _, _ in ar.EXPLORATORY_HIGH_ZERO_TASKS}

    # --- 1) Synthetic Run 6a (26 TabArena tasks x 3 folds x 5 repeats) ---
    p6a = tmp / "run6_tabarena26.jsonl"
    recs_6a: list[dict] = []
    # Exact zero-mean symmetric offsets for C1 (GateTabM vs TabM-mini-PM) so true diff == 0
    pm_offsets = np.array([(-1) ** i * 0.004 for i in range(len(ar.TABARENA_26_TASKS))], dtype=np.float64)
    planted_c3 = 0.020
    planted_parity_6a = 0.002  # GateTabM > TabM-mini by +0.002 -> passes > -0.005
    planted_exp_new_seed_delta = 0.015  # on high-zero tasks for repeat > 0

    for idx, (tid, ename) in enumerate(ar.TABARENA_26_TASKS):
        base_mns = 0.55 + 0.014 * idx
        base_acc = 0.72 + 0.007 * idx
        n_raw = 10
        pa = 200_000 + 2_000 * idx
        for fold in range(3):
            for rep in range(5):
                # Deterministic repeat shift so per-dataset repeat SD and suite repeat SD are known
                rep_shift = 0.002 * (rep - 2)
                fold_jitter = 0.001 * (fold - 1)
                gt_mns = base_mns + rep_shift + fold_jitter
                ng_mns = gt_mns - planted_c3
                pm_mns = gt_mns - pm_offsets[idx]
                if tid in high_zero_tids and rep > 0:
                    tm_mns = gt_mns - planted_exp_new_seed_delta
                else:
                    tm_mns = gt_mns - planted_parity_6a

                # Intentional PM ratio violation on exactly 1 cell (idx=0, fold=0, rep=0 -> ratio 1.07)
                pd_ = int(round(pa * 1.07)) if (idx == 0 and fold == 0 and rep == 0) else int(round(pa * 1.01))

                # Known zeroed raw feature sets for Jaccard verification:
                # idx=0: always empty -> Jaccard(empty, empty) == 1.0
                # idx=1: always {0, 1} -> Jaccard == 1.0
                # idx=2: fold 0 -> {0}, fold 1 -> {0, 1}, fold 2 -> {1}
                if idx == 0:
                    z_raw = []
                elif idx == 1:
                    z_raw = [0, 1]
                elif idx == 2:
                    z_raw = [[0], [0, 1], [1]][fold]
                else:
                    z_raw = [0] if (tid in high_zero_tids) else []

                prov_a = _make_provenance(n_raw=n_raw, zero_raw_indices=z_raw)
                prov_b = _make_provenance(n_raw=n_raw, zero_raw_indices=[])

                models = {
                    "GateTabM v0.5 (Trunk)": _make_model_entry(
                        gt_mns, base_acc, auc=(gt_mns + 1.0) / 2.0, fit_s=4.5, n_params=pa,
                        extra={"gate_provenance": prov_a},
                    ),
                    "GateTabM v0.5 + KRF": _make_model_entry(
                        gt_mns + 0.0005, base_acc + 0.0005, auc=(gt_mns + 1.0) / 2.0, fit_s=4.5, n_params=pa,
                        extra={"gate_provenance": prov_a},
                    ),
                    "GateTabM-NoGate (Trunk)": _make_model_entry(
                        ng_mns, base_acc - 0.01, auc=(ng_mns + 1.0) / 2.0, fit_s=4.2, n_params=pa - 20,
                        extra={"gate_provenance": prov_b},
                    ),
                    "GateTabM-NoGate + KRF": _make_model_entry(
                        ng_mns, base_acc - 0.01, auc=(ng_mns + 1.0) / 2.0, fit_s=4.2, n_params=pa - 20,
                        extra={"gate_provenance": prov_b},
                    ),
                    "TabM-mini": _make_model_entry(
                        tm_mns, base_acc - 0.001, auc=(tm_mns + 1.0) / 2.0, fit_s=5.1, n_params=720_000,
                    ),
                    "TabM-mini + KRF": _make_model_entry(
                        tm_mns, base_acc - 0.001, auc=(tm_mns + 1.0) / 2.0, fit_s=5.1, n_params=720_000,
                    ),
                    "TabM-mini-PM": _make_model_entry(
                        pm_mns, base_acc, auc=(pm_mns + 1.0) / 2.0, fit_s=3.9, n_params=pd_,
                        extra={"hidden_dim_pm": 160, "arm_a_n_params": pa, "param_ratio_vs_arm_a": pd_ / pa},
                    ),
                    "TabM-mini-PM + KRF": _make_model_entry(
                        pm_mns, base_acc, auc=(pm_mns + 1.0) / 2.0, fit_s=3.9, n_params=pd_,
                        extra={"hidden_dim_pm": 160, "arm_a_n_params": pa, "param_ratio_vs_arm_a": pd_ / pa},
                    ),
                }
                if rep == 0:
                    models["CatBoost (Native)"] = _make_model_entry(gt_mns + 0.005, base_acc + 0.002, fit_s=6.0)
                    models["LightGBM (Native)"] = _make_model_entry(gt_mns - 0.008, base_acc - 0.003, fit_s=0.4)
                    models["XGBoost (Native)"] = _make_model_entry(gt_mns - 0.005, base_acc - 0.002, fit_s=0.6)
                    models["RandomForest"] = _make_model_entry(gt_mns - 0.030, base_acc - 0.015, fit_s=1.2)

                recs_6a.append({
                    "run": "run6a_tabarena26",
                    "benchmark": "TabArena-v0.1-26",
                    "task_id": tid,
                    "dataset_name": ename,
                    "expected_name": ename,
                    "grinsztajn_overlap": ename == "heloc",
                    "repeat": rep,
                    "fold": fold,
                    "seed": fold + 1000 * rep,
                    "n_rows": 2000,
                    "n_train_inner": 1133,
                    "n_val_inner": 200,
                    "n_test": 667,
                    "n_features_raw": n_raw,
                    "n_cat_raw": 2,
                    "n_classes": 2,
                    "n_folds": 3,
                    "arm_a_n_params": pa,
                    "hidden_dim_pm": 160,
                    "arm_d_n_params": pd_,
                    "unit_wall_s": 12.0,
                    "errors": {},
                    "models": models,
                })
    _write_jsonl(p6a, recs_6a)

    # --- 2) Synthetic Run 6b (23 Grinsztajn tasks from real Run 4 task roster x 3 folds x 3 repeats) ---
    raw4 = [json.loads(ln) for ln in RUN4_RAW.read_text(encoding="utf-8").splitlines() if ln.strip()]
    p6b = tmp / "run6_grinsztajn23.jsonl"
    recs_6b: list[dict] = []
    # Unique-17 clean clusters: C2 (GT vs PM) ~ 0, C4 (GT vs NoGate) ~ 0, Parity (GT vs TabM-mini) = -0.006 (FAIL)
    cluster_sign: dict[str, float] = {}
    for idx, r4 in enumerate(raw4):
        sc = r4["source_cluster"]
        if sc not in cluster_sign:
            cluster_sign[sc] = 1.0 if len(cluster_sign) % 2 == 0 else -1.0

    for idx, r4 in enumerate(raw4):
        suite_id = int(r4["suite_id"])
        tid = int(r4["task_id"])
        dname = str(r4["dataset_name"])
        sc = str(r4["source_cluster"])
        flagged = bool(r4["flagged_leakage_or_drift"])
        base_acc = 0.70 + 0.008 * (idx % 17)
        pa = 450_000
        pd_ = 455_000  # ratio 1.011 <= 1.05
        for fold in range(3):
            for rep in range(3):
                gt_acc = base_acc + 0.001 * (rep - 1) + 0.0005 * (fold - 1)
                pm_acc = gt_acc - 0.002 * cluster_sign[sc]
                ng_acc = gt_acc + 0.0015 * cluster_sign[sc]
                tm_acc = gt_acc + 0.006  # GT is -0.60 pct pts behind TabM-mini -> fails -0.25 pct pts margin
                prov_a = _make_provenance(n_raw=8, zero_raw_indices=[0] if suite_id == 334 else [])
                prov_b = _make_provenance(n_raw=8, zero_raw_indices=[])
                models = {
                    "GateTabM v0.5 (Trunk)": _make_model_entry(
                        2 * 0.85 - 1, gt_acc, auc=0.85, fit_s=10.0, n_params=pa, extra={"gate_provenance": prov_a}
                    ),
                    "GateTabM v0.5 + KRF": _make_model_entry(
                        2 * 0.85 - 1, gt_acc + 0.0005, auc=0.85, fit_s=10.0, n_params=pa, extra={"gate_provenance": prov_a}
                    ),
                    "GateTabM-NoGate (Trunk)": _make_model_entry(
                        2 * 0.85 - 1, ng_acc, auc=0.85, fit_s=9.5, n_params=pa - 16, extra={"gate_provenance": prov_b}
                    ),
                    "GateTabM-NoGate + KRF": _make_model_entry(
                        2 * 0.85 - 1, ng_acc, auc=0.85, fit_s=9.5, n_params=pa - 16, extra={"gate_provenance": prov_b}
                    ),
                    "TabM-mini": _make_model_entry(
                        2 * 0.855 - 1, tm_acc, auc=0.855, fit_s=12.0, n_params=740_000
                    ),
                    "TabM-mini + KRF": _make_model_entry(
                        2 * 0.855 - 1, tm_acc, auc=0.855, fit_s=12.0, n_params=740_000
                    ),
                    "TabM-mini-PM": _make_model_entry(
                        2 * 0.85 - 1, pm_acc, auc=0.85, fit_s=9.0, n_params=pd_,
                        extra={"hidden_dim_pm": 280, "arm_a_n_params": pa, "param_ratio_vs_arm_a": pd_ / pa},
                    ),
                    "TabM-mini-PM + KRF": _make_model_entry(
                        2 * 0.85 - 1, pm_acc, auc=0.85, fit_s=9.0, n_params=pd_,
                        extra={"hidden_dim_pm": 280, "arm_a_n_params": pa, "param_ratio_vs_arm_a": pd_ / pa},
                    ),
                }
                if rep == 0:
                    models["CatBoost (Native)"] = _make_model_entry(0.70, gt_acc + 0.002, fit_s=3.5)
                    models["LightGBM (Native)"] = _make_model_entry(0.69, gt_acc - 0.001, fit_s=0.7)
                    models["XGBoost (Native)"] = _make_model_entry(0.69, gt_acc - 0.002, fit_s=1.0)
                    models["RandomForest"] = _make_model_entry(0.66, gt_acc - 0.012, fit_s=3.8)
                recs_6b.append({
                    "run": "run6b_grinsztajn23",
                    "benchmark": "Grinsztajn-23",
                    "suite_id": suite_id,
                    "task_id": tid,
                    "dataset_name": dname,
                    "source_cluster": sc,
                    "flagged_leakage_or_drift": flagged,
                    "repeat": rep,
                    "fold": fold,
                    "seed": fold + 1000 * rep,
                    "n_rows": 5000,
                    "n_train_inner": 2833,
                    "n_val_inner": 500,
                    "n_test": 1667,
                    "n_features_raw": 8,
                    "n_cat_raw": 0,
                    "n_classes": 2,
                    "n_folds": 3,
                    "arm_a_n_params": pa,
                    "hidden_dim_pm": 280,
                    "arm_d_n_params": pd_,
                    "unit_wall_s": 25.0,
                    "errors": {},
                    "models": models,
                })
    _write_jsonl(p6b, recs_6b)

    # --- 3) Synthetic Run 6c (12 TabArena tasks x ratios {0, 1, 3} x 3 folds x 3 repeats) ---
    p6c = tmp / "run6_distractor.jsonl"
    recs_6c: list[dict] = []
    dist_tasks = ar.TABARENA_26_TASKS[10:22]
    planted_c5 = 0.040  # GateTabM loses -0.01 at r=3, NoGate loses -0.05 -> diff = +0.04
    planted_c6 = 0.030  # GateTabM loses -0.01 at r=3, TabM-mini loses -0.04 -> diff = +0.03
    for idx, (tid, ename) in enumerate(dist_tasks):
        base = 0.72 + 0.012 * idx
        n_real = 10
        for ratio in (0, 1, 3):
            n_dist = ratio * n_real
            n_raw = n_real + n_dist
            # GateTabM zeroes 10% of real (1 of 10) and 80% of distractors
            z_real = [0]
            z_dist = list(range(n_real, n_real + int(round(0.8 * n_dist))))
            prov_a = _make_provenance(n_raw=n_raw, zero_raw_indices=z_real + z_dist, n_real_raw=n_real)
            prov_b = _make_provenance(n_raw=n_raw, zero_raw_indices=[], n_real_raw=n_real)
            for fold in range(3):
                for rep in range(3):
                    eps = float(rng.normal(0.0, 0.0005))
                    # Drops scaled linearly/monotonically with ratio
                    gt_mns = base - (0.003 if ratio == 1 else (0.010 if ratio == 3 else 0.0)) + eps
                    ng_mns = base - (0.020 if ratio == 1 else (0.050 if ratio == 3 else 0.0)) + eps
                    tm_mns = base - (0.015 if ratio == 1 else (0.040 if ratio == 3 else 0.0)) + eps
                    pm_mns = base - (0.018 if ratio == 1 else (0.045 if ratio == 3 else 0.0)) + eps
                    lgb_mns = base - (0.008 if ratio == 1 else (0.020 if ratio == 3 else 0.0)) + eps
                    xgb_mns = base - (0.010 if ratio == 1 else (0.025 if ratio == 3 else 0.0)) + eps
                    pa = 180_000 + 10_000 * ratio
                    pd_ = int(round(pa * 1.02))
                    models = {
                        "GateTabM v0.5 (Trunk)": _make_model_entry(gt_mns, 0.82, n_params=pa, extra={"gate_provenance": prov_a}),
                        "GateTabM v0.5 + KRF": _make_model_entry(gt_mns + 0.0002, 0.82, n_params=pa, extra={"gate_provenance": prov_a}),
                        "GateTabM-NoGate (Trunk)": _make_model_entry(ng_mns, 0.80, n_params=pa - 20, extra={"gate_provenance": prov_b}),
                        "GateTabM-NoGate + KRF": _make_model_entry(ng_mns, 0.80, n_params=pa - 20, extra={"gate_provenance": prov_b}),
                        "TabM-mini": _make_model_entry(tm_mns, 0.80, n_params=720_000),
                        "TabM-mini + KRF": _make_model_entry(tm_mns, 0.80, n_params=720_000),
                        "TabM-mini-PM": _make_model_entry(pm_mns, 0.80, n_params=pd_, extra={"hidden_dim_pm": 150, "arm_a_n_params": pa, "param_ratio_vs_arm_a": pd_ / pa}),
                        "TabM-mini-PM + KRF": _make_model_entry(pm_mns, 0.80, n_params=pd_, extra={"hidden_dim_pm": 150, "arm_a_n_params": pa, "param_ratio_vs_arm_a": pd_ / pa}),
                        "LightGBM (Native)": _make_model_entry(lgb_mns, 0.81),
                        "XGBoost (Native)": _make_model_entry(xgb_mns, 0.81),
                    }
                    recs_6c.append({
                        "run": "run6c_distractor",
                        "benchmark": "TabArena-v0.1-Distractor",
                        "task_id": tid,
                        "dataset_name": ename,
                        "expected_name": ename,
                        "grinsztajn_overlap": ename == "heloc",
                        "ratio": ratio,
                        "n_real_raw_features": n_real,
                        "n_distractor_raw_features": n_dist,
                        "repeat": rep,
                        "fold": fold,
                        "seed": fold + 1000 * rep,
                        "n_rows": 3000,
                        "n_train_inner": 1700,
                        "n_val_inner": 300,
                        "n_test": 1000,
                        "n_features_raw": n_raw,
                        "n_cat_raw": 2,
                        "n_classes": 2,
                        "n_folds": 3,
                        "arm_a_n_params": pa,
                        "hidden_dim_pm": 150,
                        "arm_d_n_params": pd_,
                        "unit_wall_s": 14.0,
                        "errors": {},
                        "models": models,
                    })
    _write_jsonl(p6c, recs_6c)

    # --- 4) Synthetic Run 7 (26 TabArena tasks x 3 folds, with skip/error/disabled statuses) ---
    p7 = tmp / "run7_modern_baselines.jsonl"
    recs_7: list[dict] = []
    for idx, (tid, ename) in enumerate(ar.TABARENA_26_TASKS):
        base_mns = 0.55 + 0.014 * idx
        base_acc = 0.72 + 0.007 * idx
        for fold in range(3):
            fres = {
                "TabPFNv2": (
                    {"status": "skipped", "reason": "n_train_inner exceeds limit"}
                    if idx >= 24
                    else _make_model_entry(base_mns + 0.025, base_acc + 0.01, fit_s=1.8)
                ),
                "RealMLP-TD": (
                    {"status": "error", "error": "RuntimeError: synthetic OOM"}
                    if idx == 8
                    else _make_model_entry(base_mns + 0.018, base_acc + 0.008, fit_s=8.5)
                ),
                "TabM-mini (official)": _make_model_entry(
                    base_mns + 0.006, base_acc + 0.002, fit_s=6.2, n_params=690_000
                ),
                "TabICL": {"status": "disabled", "reason": "import failed"},
            }
            recs_7.append({
                "benchmark": "TabArena-v0.1-26",
                "run": "run7_modern_baselines",
                "task_id": tid,
                "fold": fold,
                "seed": fold,
                "dataset_name": ename,
                "expected_name": ename,
                "grinsztajn_overlap": ename == "heloc",
                "n_rows": 2000,
                "n_train_inner": 1133,
                "n_val_inner": 200,
                "n_test": 667,
                "n_features_raw": 10,
                "n_cat_raw": 2,
                "n_classes": 2,
                "n_folds": 3,
                "prior_nll": 0.69,
                "gpu_name": "Tesla T4",
                "library_versions": {},
                "fold_result": fres,
            })
    _write_jsonl(p7, recs_7)

    truth = {
        "c1": 0.0,
        "c2": 0.0,
        "c3": planted_c3,
        "c4": 0.0,
        "c5": planted_c5,
        "c6": planted_c6,
        "exp_new_seed_delta": planted_exp_new_seed_delta,
    }
    return p6a, p6b, p6c, p7, truth


def test_full_pipeline_planted_effects_and_outputs() -> None:
    with tempfile.TemporaryDirectory() as tmp_s:
        tmp = Path(tmp_s)
        p6a, p6b, p6c, p7, truth = _build_synthetic_suite(tmp)
        out_an = tmp / "analysis"
        out_tex = tmp / "tables"
        out_fig = tmp / "figures"

        # Invoke via CLI subprocess to exercise full CLI parsing
        cmd = [
            sys.executable,
            str(SCRIPTS_DIR / "analyze_runs.py"),
            "--run6a", str(p6a),
            "--run6b", str(p6b),
            "--run6c", str(p6c),
            "--run7", str(p7),
            "--out-analysis-dir", str(out_an),
            "--out-tables-dir", str(out_tex),
            "--out-figures-dir", str(out_fig),
            "--bootstrap-resamples", "10000",
            "--seed", "42",
        ]
        proc = subprocess.run(cmd, capture_output=True, text=True, check=True)
        assert "[analyze_runs] Wrote" in proc.stdout

        # Check all expected output files exist
        summary_json_path = out_an / "summary.json"
        summary_md_path = out_an / "summary.md"
        assert summary_json_path.exists()
        assert summary_md_path.exists()

        expected_tex = [
            "main_tabarena.tex",
            "main_grinsztajn.tex",
            "confirmatory.tex",
            "distractor.tex",
            "reproduction.tex",
            "perdataset_tabarena.tex",
            "perdataset_grinsztajn.tex",
        ]
        for fname in expected_tex:
            fp = out_tex / fname
            assert fp.exists(), f"Missing table {fname}"
            txt = fp.read_text(encoding="utf-8")
            assert "\\begin{tabular}" in txt
            assert "\\toprule" in txt and "\\midrule" in txt and "\\bottomrule" in txt
            assert "\\begin{table}" not in txt, f"{fname} must not wrap in \\begin{{table}}"
            # No unescaped % in LaTeX tables
            assert re.search(r"(?<!\\)%", txt) is None, f"Unescaped % found in {fname}"

        for fig_name in ("distractor.pdf", "pm_scatter.pdf"):
            fp = out_fig / fig_name
            assert fp.exists(), f"Missing figure {fig_name}"
            raw_bytes = fp.read_bytes()
            assert raw_bytes.startswith(b"%PDF-"), f"{fig_name} is not a valid PDF"
            assert len(raw_bytes) > 2000

        # Check summary.md has no bold markers
        md_text = summary_md_path.read_text(encoding="utf-8")
        assert "**" not in md_text, "summary.md must not contain bold (**)"
        assert "## Exploratory Analysis" in md_text

        # Parse summary.json strictly
        summary = json.loads(summary_json_path.read_text(encoding="utf-8"))

        # 1) TabArena-26 (26 tasks) & Blind-25 (25 tasks) include Run 7 models
        assert summary["tabarena26"]["all26"]["n_units"] == 26
        assert summary["tabarena26"]["blind25"]["n_units"] == 25
        ta_models = {r["model"]: r for r in summary["tabarena26"]["all26"]["rows"]}
        assert ta_models["TabPFNv2"]["n_datasets"] == 24
        assert ta_models["RealMLP-TD"]["n_datasets"] == 25
        assert ta_models["TabM-mini (official)"]["n_datasets"] == 26
        assert ta_models["TabICL"]["n_datasets"] == 0
        # Failed/skipped/disabled cells audited in Run 7: 2*3 skipped + 1*3 error + 26*3 disabled = 87
        assert len(summary["failed_or_skipped_cells"]["run7"]) == 87

        # 2) Grinsztajn Unique-17 & All-23
        assert summary["grinsztajn"]["unique17"]["n_units"] == 17
        assert summary["grinsztajn"]["all23"]["n_units"] == 23

        # 3) Confirmatory C1-C6 + single Holm across exactly 6 p-values
        conf = summary["confirmatory"]
        assert conf["holm_family_size"] == 6
        assert len(conf["comparisons"]) == 6
        by_id = {c["id"]: c for c in conf["comparisons"]}

        # Planted effects recovered
        assert by_id["C3"]["significant"] is True
        assert by_id["C5"]["significant"] is True
        assert by_id["C6"]["significant"] is True
        assert by_id["C1"]["significant"] is False
        assert by_id["C2"]["significant"] is False
        assert by_id["C4"]["significant"] is False

        # Independently verify Holm was applied ONCE across all 6 raw p-values
        raw_ps = [c["p_raw"] for c in conf["comparisons"]]
        assert all(p is not None for p in raw_ps)
        order = sorted(range(6), key=lambda i: raw_ps[i])
        expected_holm = [0.0] * 6
        running = 0.0
        for r_i, idx in enumerate(order):
            running = max(running, min(1.0, raw_ps[idx] * (6 - r_i)))
            expected_holm[idx] = running
        for i, c in enumerate(conf["comparisons"]):
            assert abs(c["p_holm"] - expected_holm[i]) < 1e-12, f"Holm mismatch on {c['id']}"

        # Verify bootstrap 95% CIs contain the true planted mean differences
        for cid, key in (("C1", "c1"), ("C2", "c2"), ("C3", "c3"), ("C4", "c4"), ("C5", "c5"), ("C6", "c6")):
            c = by_id[cid]
            tval = truth[key]
            assert c["ci95_lo"] <= tval <= c["ci95_hi"] or abs(c["mean_diff"] - tval) < 1e-3, (
                f"{cid}: CI [{c['ci95_lo']}, {c['ci95_hi']}] missed planted {tval}"
            )
        assert abs(by_id["C3"]["mean_diff"] - truth["c3"]) < 1e-9
        assert abs(by_id["C5"]["mean_diff"] - truth["c5"]) < 5e-3
        assert abs(by_id["C6"]["mean_diff"] - truth["c6"]) < 5e-3

        # 4) Non-inferiority: TabArena passes, Grinsztajn U17 fails -> overall fail
        ni = summary["non_inferiority"]
        assert ni["tabarena26"]["status"] == "pass"
        assert ni["grinsztajn_u17"]["status"] == "fail"
        assert ni["overall_status"] == "fail"

        # 5) Seed variability: repeat shifts were 0.002 * [-2, -1, 0, 1, 2] -> sample SD (ddof=1) = sqrt(0.00001)
        expected_sd = float(np.std([0.002 * (r - 2) for r in range(5)], ddof=1))
        sv_gt = summary["seed_variability"]["tabarena26"]["models"]["GateTabM"]
        assert abs(sv_gt["mean_dataset_repeat_sd"] - expected_sd) < 1e-9
        assert abs(sv_gt["suite_mean_repeat_sd"] - expected_sd) < 1e-9

        # 6) Distractor zeroing shares (GateTabM: 10% real, 80% distractor at r=1,3; NoGate: 0%)
        gz_gt = summary["distractor"]["gate_zeroing"]["GateTabM"]
        assert abs(gz_gt["3"]["mean_real_zeroed_share"] - 0.10) < 1e-9
        assert abs(gz_gt["3"]["mean_distractor_zeroed_share"] - 0.80) < 1e-9
        assert gz_gt["0"]["mean_distractor_zeroed_share"] is None
        gz_ng = summary["distractor"]["gate_zeroing"]["GateTabM-NoGate"]
        assert abs(gz_ng["3"]["mean_distractor_zeroed_share"] - 0.0) < 1e-9

        # 7) Gate behaviour Jaccard (empty-empty == 1.0 on idx=0; exact match == 1.0 on idx=1)
        gb_6a = {d["dataset"]: d for d in summary["gate_behaviour"]["run6a"]["per_dataset"]}
        assert abs(gb_6a["blood-transfusion-service-center"]["mean_pairwise_jaccard"] - 1.0) < 1e-9
        assert abs(gb_6a["diabetes"]["mean_pairwise_jaccard"] - 1.0) < 1e-9
        assert abs(gb_6a["diabetes"]["mean_raw_features_fully_zeroed"] - 2.0) < 1e-9
        assert 0.0 < gb_6a["anneal"]["mean_pairwise_jaccard"] < 1.0

        # 8) Parameter matching audit caught the 1 deliberate 1.07 violation
        pm_6a = summary["param_matching_audit"]["run6a"]
        assert pm_6a["n_above_1_05"] == 1
        assert abs(pm_6a["max"] - 1.07) < 1e-4
        assert summary["param_matching_audit"]["run6b"]["n_above_1_05"] == 0

        # 9) Exploratory 6-dataset new-seed check
        exp_new = summary["exploratory"]["run5_high_zero_six_datasets"]["new_seeds_only_repeat_gt_0"]
        assert exp_new["n_datasets"] == 6
        assert abs(exp_new["mean_gatetabm_minus_tabm_mini"] - truth["exp_new_seed_delta"]) < 1e-9
        assert abs(exp_new["mean_gatetabm_minus_nogate"] - truth["c3"]) < 1e-9

    print("PASS test_full_pipeline_planted_effects_and_outputs")


def test_missing_cells_not_zero_filled_and_dropped_pairwise() -> None:
    """Verify failed/missing cells are reported, never zero-filled, and dropped only pairwise."""
    with tempfile.TemporaryDirectory() as tmp_s:
        tmp = Path(tmp_s)
        p6a = tmp / "run6a_missing.jsonl"
        recs: list[dict] = []
        tasks = ar.TABARENA_26_TASKS[:10]
        for idx, (tid, ename) in enumerate(tasks):
            for fold in range(3):
                for rep in range(2):
                    models = {
                        "GateTabM v0.5 (Trunk)": _make_model_entry(0.80, 0.85, n_params=200_000, extra={"gate_provenance": _make_provenance(6, [])}),
                        "GateTabM v0.5 + KRF": _make_model_entry(0.80, 0.85, n_params=200_000, extra={"gate_provenance": _make_provenance(6, [])}),
                        "GateTabM-NoGate (Trunk)": (
                            {"status": "error", "error_type": "RuntimeError", "error": "injected failure"}
                            if idx == 0
                            else _make_model_entry(0.78, 0.83, n_params=199_980, extra={"gate_provenance": _make_provenance(6, [])})
                        ),
                        "TabM-mini": _make_model_entry(0.79, 0.84, n_params=700_000),
                        "TabM-mini + KRF": _make_model_entry(0.79, 0.84, n_params=700_000),
                        "TabM-mini-PM": (
                            {"status": "error", "error_type": "RuntimeError", "error": "one fold failed"}
                            if (idx == 1 and fold == 2 and rep == 1)
                            else _make_model_entry(0.80, 0.85, n_params=201_000)
                        ),
                    }
                    if rep == 0:
                        for tm in ("CatBoost (Native)", "LightGBM (Native)", "XGBoost (Native)", "RandomForest"):
                            models[tm] = _make_model_entry(0.77, 0.82)
                    recs.append({
                        "run": "run6a_tabarena26",
                        "benchmark": "TabArena-v0.1-26",
                        "task_id": tid,
                        "dataset_name": ename,
                        "expected_name": ename,
                        "grinsztajn_overlap": False,
                        "repeat": rep,
                        "fold": fold,
                        "seed": fold + 1000 * rep,
                        "n_rows": 1000,
                        "n_features_raw": 6,
                        "n_classes": 2,
                        "n_folds": 3,
                        "arm_a_n_params": 200_000,
                        "hidden_dim_pm": 150,
                        "arm_d_n_params": 201_000,
                        "errors": {},
                        "models": models,
                    })
        _write_jsonl(p6a, recs)

        summary = ar.run_analysis(
            run6a_path=p6a,
            run6b_path=None,
            run6c_path=None,
            run7_path=None,
            out_analysis_dir=tmp / "an",
            out_tables_dir=tmp / "tex",
            out_figures_dir=tmp / "fig",
            run4_raw_path=RUN4_RAW,
            run5_raw_path=RUN5_RAW,
            run5_md_path=RUN5_MD,
            bootstrap_resamples=2000,
            seed=42,
        )

        # 6 failed cells for NoGate on idx=0 (3 folds x 2 repeats) + 1 failed cell for PM on idx=1 = 7
        fails = summary["failed_or_skipped_cells"]["run6a"]
        assert len(fails) == 7, f"Expected 7 failed cells, got {len(fails)}"

        # GateTabM-NoGate must NOT be zero-filled on idx=0: mean MNS must be exact 0.78 over 9 datasets
        rows = {r["model"]: r for r in summary["tabarena26"]["all26"]["rows"]}
        assert rows["GateTabM-NoGate"]["n_datasets"] == 9
        assert abs(rows["GateTabM-NoGate"]["mns_cal"] - 0.78) < 1e-12
        # TabM-mini-PM still has 10 valid datasets (average of remaining ok folds on idx=1)
        assert rows["TabM-mini-PM"]["n_datasets"] == 10
        assert abs(rows["TabM-mini-PM"]["mns_cal"] - 0.80) < 1e-12

        # Pairwise dropping: C3 (GateTabM vs NoGate) uses 9 datasets; C1 (GateTabM vs PM) uses 10
        by_id = {c["id"]: c for c in summary["confirmatory"]["comparisons"]}
        assert by_id["C3"]["n_datasets"] == 9
        assert abs(by_id["C3"]["mean_diff"] - 0.02) < 1e-12
        assert by_id["C1"]["n_datasets"] == 10
        assert abs(by_id["C1"]["mean_diff"] - 0.0) < 1e-12

        # LaTeX per-dataset table renders missing cell as --, never 0.0000
        tex = (tmp / "tex/perdataset_tabarena.tex").read_text(encoding="utf-8")
        first_data_line = [ln for ln in tex.splitlines() if "blood-transfusion" in ln][0]
        assert " & -- & " in first_data_line

    print("PASS test_missing_cells_not_zero_filled_and_dropped_pairwise")


def test_reproduction_check_real_files_and_flagging() -> None:
    """Verify reproduction check reads real Run 4/5 raw JSONL & MD table and flags > 0.002."""
    assert RUN4_RAW.exists() and RUN5_RAW.exists() and RUN5_MD.exists()
    md_ref = ar.parse_run5_markdown_table(RUN5_MD)
    assert len(md_ref) == 26, f"Expected 26 tasks parsed from {RUN5_MD}, got {len(md_ref)}"

    raw5_by_tid = {
        int(r["task_id"]): r
        for r in (json.loads(ln) for ln in RUN5_RAW.read_text(encoding="utf-8").splitlines() if ln.strip())
    }
    assert len(raw5_by_tid) == 16
    raw4_recs = [
        json.loads(ln) for ln in RUN4_RAW.read_text(encoding="utf-8").splitlines() if ln.strip()
    ]
    assert len(raw4_recs) == 23

    with tempfile.TemporaryDirectory() as tmp_s:
        tmp = Path(tmp_s)
        p6a = tmp / "run6a_repro.jsonl"
        p6b = tmp / "run6b_repro.jsonl"

        # Build Run 6a repeat 0 matching real Run 5 (raw full precision for 11-26, MD for 1-10)
        # Inject one +0.004 deviation on Marketing_Campaign (363684) for LightGBM
        recs_6a: list[dict] = []
        for tid, ename in ar.TABARENA_26_TASKS:
            models = {}
            for disp in ar.REPRO_MODELS:
                raw_m = ar.DISPLAY_TO_RAW_MODEL[disp]
                if tid in raw5_by_tid:
                    val = float(raw5_by_tid[tid]["mean_results"][raw_m]["mns_cal"])
                else:
                    val = float(md_ref[tid][disp])
                if tid == 363684 and disp == "LightGBM":
                    val += 0.004
                models[raw_m] = _make_model_entry(val, 0.85, n_params=200_000 if "Gate" in disp or "TabM" in disp else float("nan"))
            models["GateTabM-NoGate (Trunk)"] = _make_model_entry(0.7, 0.8, n_params=200_000)
            models["TabM-mini-PM"] = _make_model_entry(0.7, 0.8, n_params=200_000)
            recs_6a.append({
                "run": "run6a_tabarena26",
                "task_id": tid,
                "dataset_name": ename,
                "expected_name": ename,
                "grinsztajn_overlap": ename == "heloc",
                "repeat": 0,
                "fold": 0,
                "seed": 0,
                "arm_a_n_params": 200_000,
                "arm_d_n_params": 200_000,
                "models": models,
            })
        _write_jsonl(p6a, recs_6a)

        # Build Run 6b repeat 0 matching real Run 4 full precision; inject +0.004 on credit (337) for GateTabM
        recs_6b: list[dict] = []
        for r4 in raw4_recs:
            suite_id = int(r4["suite_id"])
            tid = int(r4["task_id"])
            dname = str(r4["dataset_name"])
            models = {}
            for disp in ar.REPRO_MODELS:
                raw_m = ar.DISPLAY_TO_RAW_MODEL[disp]
                val = float(r4["mean_results"][raw_m]["acc"])
                if suite_id == 337 and tid == 361055 and disp == "GateTabM":
                    val += 0.004
                models[raw_m] = _make_model_entry(0.7, val, n_params=400_000 if "Gate" in disp or "TabM" in disp else float("nan"))
            models["GateTabM-NoGate (Trunk)"] = _make_model_entry(0.7, 0.75, n_params=400_000)
            models["TabM-mini-PM"] = _make_model_entry(0.7, 0.75, n_params=400_000)
            recs_6b.append({
                "run": "run6b_grinsztajn23",
                "suite_id": suite_id,
                "task_id": tid,
                "dataset_name": dname,
                "source_cluster": r4["source_cluster"],
                "flagged_leakage_or_drift": r4["flagged_leakage_or_drift"],
                "repeat": 0,
                "fold": 0,
                "seed": 0,
                "arm_a_n_params": 400_000,
                "arm_d_n_params": 400_000,
                "models": models,
            })
        _write_jsonl(p6b, recs_6b)

        summary = ar.run_analysis(
            run6a_path=p6a,
            run6b_path=p6b,
            run6c_path=None,
            run7_path=None,
            out_analysis_dir=tmp / "an",
            out_tables_dir=tmp / "tex",
            out_figures_dir=tmp / "fig",
            run4_raw_path=RUN4_RAW,
            run5_raw_path=RUN5_RAW,
            run5_md_path=RUN5_MD,
            bootstrap_resamples=1000,
            seed=42,
        )

        repro = summary["reproduction"]
        # 6a vs Run 5 MD (all 26 tasks)
        r_md = repro["run6a_vs_run5_md"]
        assert r_md["available"] is True
        for m in ar.REPRO_MODELS:
            st = r_md["models"][m]
            assert st["n_matched"] == 26
            if m == "LightGBM":
                assert st["n_flagged"] == 1
                assert st["flagged"][0]["dataset"] == "Marketing_Campaign"
                assert st["max_abs_dev"] > 0.003
            else:
                assert st["n_flagged"] == 0
                assert st["max_abs_dev"] <= 0.00051

        # 6a vs Run 5 raw (tasks 11-26, full precision)
        r_raw5 = repro["run6a_vs_run5_raw"]
        assert r_raw5["available"] is True
        for m in ar.REPRO_MODELS:
            st = r_raw5["models"][m]
            assert st["n_matched"] == 16
            if m == "LightGBM":
                assert st["n_flagged"] == 1
                assert abs(st["max_abs_dev"] - 0.004) < 1e-12
            else:
                assert st["n_flagged"] == 0
                assert st["max_abs_dev"] < 1e-12

        # 6b vs Run 4 raw (all 23 tasks, full precision)
        r_raw4 = repro["run6b_vs_run4_raw"]
        assert r_raw4["available"] is True
        for m in ar.REPRO_MODELS:
            st = r_raw4["models"][m]
            assert st["n_matched"] == 23
            if m == "GateTabM":
                assert st["n_flagged"] == 1
                assert st["flagged"][0]["dataset"] == "credit (337)"
                assert abs(st["max_abs_dev"] - 0.004) < 1e-12
            else:
                assert st["n_flagged"] == 0
                assert st["max_abs_dev"] < 1e-12

    print("PASS test_reproduction_check_real_files_and_flagging")


def test_missing_inputs_graceful_skip_and_holm_unit() -> None:
    """Verify graceful skipping with no inputs and exact Holm-Bonferroni arithmetic."""
    # Exact 6-test Holm check
    raw = [0.50, 0.40, 0.002, 0.80, 0.005, 0.03]
    adj = ar.holm_bonferroni_adjust(raw, family_size=6)
    # Sorted: 0.002*6=0.012, 0.005*5=0.025, 0.03*4=0.12, 0.40*3=1.0, 0.50*2=1.0, 0.80*1=1.0
    expected = [1.0, 1.0, 0.012, 1.0, 0.025, 0.12]
    for a, e in zip(adj, expected):
        assert abs(a - e) < 1e-12, f"Expected {e}, got {a}"

    # All-zero Wilcoxon returns p=1.0 without error
    _, p0, nz0 = ar.wilcoxon_signed_rank_p(np.zeros(10))
    assert p0 == 1.0 and nz0 == 0

    # No-input CLI invocation succeeds and skips everything cleanly
    with tempfile.TemporaryDirectory() as tmp_s:
        tmp = Path(tmp_s)
        summary = ar.run_analysis(
            run6a_path=None,
            run6b_path=None,
            run6c_path=None,
            run7_path=None,
            out_analysis_dir=tmp / "an",
            out_tables_dir=tmp / "tex",
            out_figures_dir=tmp / "fig",
            run4_raw_path=RUN4_RAW,
            run5_raw_path=RUN5_RAW,
            run5_md_path=RUN5_MD,
        )
        assert summary["tabarena26"]["available"] is False
        assert summary["grinsztajn"]["available"] is False
        assert summary["distractor"]["available"] is False
        assert summary["confirmatory"]["n_available"] == 0
        assert (tmp / "an/summary.json").exists()
        assert (tmp / "an/summary.md").exists()

    print("PASS test_missing_inputs_graceful_skip_and_holm_unit")


def main() -> int:
    test_holm_and_skip = test_missing_inputs_graceful_skip_and_holm_unit
    test_holm_and_skip()
    test_missing_cells_not_zero_filled_and_dropped_pairwise()
    test_reproduction_check_real_files_and_flagging()
    test_full_pipeline_planted_effects_and_outputs()
    print("ALL TESTS PASSED")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
