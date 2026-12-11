#!/usr/bin/env python3
"""Analyze Run 6 and Run 7 Kaggle outputs according to docs/run6_preregistration.md.

Produces:
  - results/analysis/summary.json
  - results/analysis/summary.md
  - paper/tables/{main_tabarena,main_grinsztajn,confirmatory,distractor,reproduction,
                  perdataset_tabarena,perdataset_grinsztajn}.tex
  - paper/figures/{distractor,pm_scatter}.pdf

Any missing input file (--run6a, --run6b, --run6c, --run7) is skipped cleanly and
reported. Analyses outside the preregistered plan are separated under "exploratory".
"""

from __future__ import annotations

import argparse
import itertools
import json
import math
import sys
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import wilcoxon

ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from neuro_decision.eval_utils import (  # noqa: E402
    FLAGGED_BENCHMARK_DATASETS,
    aggregate_unique_clusters,
    friedman_rank_test,
    paired_bootstrap_ci,
    source_cluster_name,
)

# ---------------------------------------------------------------------------
# Canonical task and model registries (derived from scripts/run6_common.py
# and scripts/build_run7_modern_baselines_notebook.py)
# ---------------------------------------------------------------------------

TABARENA_26_TASKS: list[tuple[int, str]] = [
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

TABARENA_TASK_ORDER: dict[int, int] = {tid: idx for idx, (tid, _) in enumerate(TABARENA_26_TASKS)}
TABARENA_ID_TO_NAME: dict[int, str] = {tid: name for tid, name in TABARENA_26_TASKS}
TABARENA_NAME_TO_ID: dict[str, int] = {name: tid for tid, name in TABARENA_26_TASKS}

# Abbreviated names used in results/kaggle_v05_tabarena26_blind.md
MD_SHORT_TO_EXPECTED: dict[str, str] = {
    "blood-transfusion": "blood-transfusion-service-center",
    "hazelnut-spread": "hazelnut-spread-contaminant-detection",
    "students_dropout": "students_dropout_and_academic_success",
    "polish_bankruptcy": "polish_companies_bankruptcy",
    "taiwanese_bankruptcy": "taiwanese_bankruptcy_prediction",
    "coil2000_insurance": "coil2000_insurance_policies",
    "E-CommereShipping": "E-CommereShippingData",
    "online_shoppers": "online_shoppers_intention",
    "in_vehicle_coupon": "in_vehicle_coupon_recommendation",
}

EXPECTED_TO_MD_SHORT: dict[str, str] = {v: k for k, v in MD_SHORT_TO_EXPECTED.items()}

# Six Run 5 datasets with > 25% zeroed engineered columns (exploratory subset)
EXPLORATORY_HIGH_ZERO_TASKS: list[tuple[int, str, str]] = [
    (363624, "coil2000_insurance", "coil2000_insurance_policies"),
    (363632, "E-CommereShipping", "E-CommereShippingData"),
    (363691, "online_shoppers", "online_shoppers_intention"),
    (363671, "Fitness_Club", "Fitness_Club"),
    (363623, "churn", "churn"),
    (363694, "polish_bankruptcy", "polish_companies_bankruptcy"),
]

# Raw JSONL model key -> clean output display name
RAW_TO_DISPLAY_MODEL: dict[str, str] = {
    "GateTabM v0.5 (Trunk)": "GateTabM",
    "GateTabM v0.5 + KRF": "GateTabM + KRF",
    "GateTabM-NoGate (Trunk)": "GateTabM-NoGate",
    "GateTabM-NoGate + KRF": "GateTabM-NoGate + KRF",
    "TabM-mini": "TabM-mini",
    "TabM-mini + KRF": "TabM-mini + KRF",
    "TabM-mini-PM": "TabM-mini-PM",
    "TabM-mini-PM + KRF": "TabM-mini-PM + KRF",
    "CatBoost (Native)": "CatBoost",
    "LightGBM (Native)": "LightGBM",
    "XGBoost (Native)": "XGBoost",
    "RandomForest": "RandomForest",
    "TabPFNv2": "TabPFNv2",
    "RealMLP-TD": "RealMLP-TD",
    "TabM-mini (official)": "TabM-mini (official)",
    "TabICL": "TabICL",
}

DISPLAY_TO_RAW_MODEL: dict[str, str] = {v: k for k, v in RAW_TO_DISPLAY_MODEL.items()}

MAIN_NEURAL_MODELS: list[str] = [
    "GateTabM",
    "GateTabM + KRF",
    "GateTabM-NoGate",
    "TabM-mini",
    "TabM-mini-PM",
]

MAIN_TREE_MODELS: list[str] = [
    "CatBoost",
    "LightGBM",
    "XGBoost",
    "RandomForest",
]

RUN7_MODELS: list[str] = [
    "TabPFNv2",
    "RealMLP-TD",
    "TabM-mini (official)",
    "TabICL",
]

DISTRACTOR_MODELS: list[str] = [
    "GateTabM",
    "GateTabM + KRF",
    "GateTabM-NoGate",
    "TabM-mini",
    "TabM-mini-PM",
    "LightGBM",
    "XGBoost",
]

DISTRACTOR_CURVE_MODELS: list[str] = [
    "GateTabM",
    "GateTabM-NoGate",
    "TabM-mini",
    "TabM-mini-PM",
    "LightGBM",
    "XGBoost",
]

REPRO_MD_COL_TO_DISPLAY: dict[str, str] = {
    "CB (Nat)": "CatBoost",
    "LGB (Nat)": "LightGBM",
    "XGB (Nat)": "XGBoost",
    "RF": "RandomForest",
    "TabM-mini": "TabM-mini",
    "TabM+KRF": "TabM-mini + KRF",
    "GateTabM Tr": "GateTabM",
    "GateTabM+KRF": "GateTabM + KRF",
}

REPRO_MODELS: list[str] = list(REPRO_MD_COL_TO_DISPLAY.values())

METRIC_KEYS: tuple[str, ...] = (
    "mns_cal",
    "mns_raw",
    "acc",
    "auc",
    "logloss_cal",
    "logloss_raw",
    "ece_cal",
    "ece_raw",
    "brier_cal",
    "fit_s",
    "pred_s",
    "n_params",
)

REPRO_FLAG_THRESHOLD = 0.002
ZERO_TOL = 1e-12
PM_RATIO_CAP = 1.05
CONFIRMATORY_FAMILY_SIZE = 6


# ---------------------------------------------------------------------------
# Generic utilities
# ---------------------------------------------------------------------------


def _is_finite(val: Any) -> bool:
    try:
        return math.isfinite(float(val))
    except (TypeError, ValueError):
        return False


def _to_float_or_nan(val: Any) -> float:
    try:
        v = float(val)
        return v if math.isfinite(v) else float("nan")
    except (TypeError, ValueError):
        return float("nan")


def _safe_mean(vals: list[float]) -> float:
    arr = [float(v) for v in vals if _is_finite(v)]
    return float(np.mean(arr)) if arr else float("nan")


def _safe_median(vals: list[float]) -> float:
    arr = [float(v) for v in vals if _is_finite(v)]
    return float(np.median(arr)) if arr else float("nan")


def _safe_std(vals: list[float], ddof: int = 1) -> float:
    arr = [float(v) for v in vals if _is_finite(v)]
    if len(arr) <= ddof:
        return float("nan")
    return float(np.std(arr, ddof=ddof))


def _sanitize_json(obj: Any) -> Any:
    """Recursively convert NaN/Inf to None and numpy scalars to Python types."""
    if isinstance(obj, dict):
        return {str(k): _sanitize_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_sanitize_json(v) for v in obj]
    if isinstance(obj, (np.bool_, bool)):
        return bool(obj)
    if isinstance(obj, (np.integer, int)):
        return int(obj)
    if isinstance(obj, (np.floating, float)):
        v = float(obj)
        return v if math.isfinite(v) else None
    return obj


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as fh:
        for line_no, raw_line in enumerate(fh, start=1):
            s = raw_line.strip()
            if not s:
                continue
            try:
                records.append(json.loads(s))
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSON on line {line_no} of {path}: {exc}") from exc
    return records


def _dedup_records(records: list[dict[str, Any]], key_fn) -> list[dict[str, Any]]:
    """Keep the last record per key (matches resume append semantics)."""
    seen: dict[Any, dict[str, Any]] = {}
    for rec in records:
        seen[key_fn(rec)] = rec
    return list(seen.values())


# ---------------------------------------------------------------------------
# Loading and status auditing
# ---------------------------------------------------------------------------


def load_run6a(path: Path) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    raw = _read_jsonl(path)
    recs = _dedup_records(raw, lambda r: (int(r["task_id"]), int(r["fold"]), int(r["repeat"])))
    failures: list[dict[str, Any]] = []
    expected_neural_raw = [DISPLAY_TO_RAW_MODEL[m] for m in MAIN_NEURAL_MODELS] + ["TabM-mini + KRF"]
    expected_tree_raw = [DISPLAY_TO_RAW_MODEL[m] for m in MAIN_TREE_MODELS]

    for rec in recs:
        models = rec.get("models", {})
        rep = int(rec["repeat"])
        check_raw = list(expected_neural_raw) + (expected_tree_raw if rep == 0 else [])
        for raw_m in check_raw:
            disp = RAW_TO_DISPLAY_MODEL.get(raw_m, raw_m)
            entry = models.get(raw_m)
            if entry is None:
                failures.append({
                    "run": "run6a",
                    "task_id": int(rec["task_id"]),
                    "dataset": rec.get("expected_name") or rec.get("dataset_name"),
                    "fold": int(rec["fold"]),
                    "repeat": rep,
                    "model": disp,
                    "status": "missing",
                    "detail": "model absent from record",
                })
            elif entry.get("status") != "ok":
                failures.append({
                    "run": "run6a",
                    "task_id": int(rec["task_id"]),
                    "dataset": rec.get("expected_name") or rec.get("dataset_name"),
                    "fold": int(rec["fold"]),
                    "repeat": rep,
                    "model": disp,
                    "status": str(entry.get("status", "unknown")),
                    "detail": str(entry.get("error") or entry.get("reason") or ""),
                })
            elif not _is_finite(entry.get("mns_cal")):
                failures.append({
                    "run": "run6a",
                    "task_id": int(rec["task_id"]),
                    "dataset": rec.get("expected_name") or rec.get("dataset_name"),
                    "fold": int(rec["fold"]),
                    "repeat": rep,
                    "model": disp,
                    "status": "non_finite_metric",
                    "detail": "mns_cal is NaN or missing",
                })
    return recs, failures


def load_run6b(path: Path) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    raw = _read_jsonl(path)
    recs = _dedup_records(
        raw,
        lambda r: (int(r["suite_id"]), int(r["task_id"]), int(r["fold"]), int(r["repeat"])),
    )
    failures: list[dict[str, Any]] = []
    expected_neural_raw = [DISPLAY_TO_RAW_MODEL[m] for m in MAIN_NEURAL_MODELS] + ["TabM-mini + KRF"]
    expected_tree_raw = [DISPLAY_TO_RAW_MODEL[m] for m in MAIN_TREE_MODELS]

    for rec in recs:
        models = rec.get("models", {})
        rep = int(rec["repeat"])
        check_raw = list(expected_neural_raw) + (expected_tree_raw if rep == 0 else [])
        for raw_m in check_raw:
            disp = RAW_TO_DISPLAY_MODEL.get(raw_m, raw_m)
            entry = models.get(raw_m)
            if entry is None:
                failures.append({
                    "run": "run6b",
                    "suite_id": int(rec["suite_id"]),
                    "task_id": int(rec["task_id"]),
                    "dataset": rec.get("dataset_name"),
                    "fold": int(rec["fold"]),
                    "repeat": rep,
                    "model": disp,
                    "status": "missing",
                    "detail": "model absent from record",
                })
            elif entry.get("status") != "ok":
                failures.append({
                    "run": "run6b",
                    "suite_id": int(rec["suite_id"]),
                    "task_id": int(rec["task_id"]),
                    "dataset": rec.get("dataset_name"),
                    "fold": int(rec["fold"]),
                    "repeat": rep,
                    "model": disp,
                    "status": str(entry.get("status", "unknown")),
                    "detail": str(entry.get("error") or entry.get("reason") or ""),
                })
            elif not _is_finite(entry.get("acc")):
                failures.append({
                    "run": "run6b",
                    "suite_id": int(rec["suite_id"]),
                    "task_id": int(rec["task_id"]),
                    "dataset": rec.get("dataset_name"),
                    "fold": int(rec["fold"]),
                    "repeat": rep,
                    "model": disp,
                    "status": "non_finite_metric",
                    "detail": "acc is NaN or missing",
                })
    return recs, failures


def load_run6c(path: Path) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    raw = _read_jsonl(path)
    recs = _dedup_records(
        raw,
        lambda r: (int(r["task_id"]), int(r["ratio"]), int(r["fold"]), int(r["repeat"])),
    )
    failures: list[dict[str, Any]] = []
    expected_raw = [DISPLAY_TO_RAW_MODEL[m] for m in DISTRACTOR_MODELS]

    for rec in recs:
        models = rec.get("models", {})
        for raw_m in expected_raw:
            disp = RAW_TO_DISPLAY_MODEL.get(raw_m, raw_m)
            entry = models.get(raw_m)
            if entry is None:
                failures.append({
                    "run": "run6c",
                    "task_id": int(rec["task_id"]),
                    "dataset": rec.get("expected_name") or rec.get("dataset_name"),
                    "ratio": int(rec["ratio"]),
                    "fold": int(rec["fold"]),
                    "repeat": int(rec["repeat"]),
                    "model": disp,
                    "status": "missing",
                    "detail": "model absent from record",
                })
            elif entry.get("status") != "ok":
                failures.append({
                    "run": "run6c",
                    "task_id": int(rec["task_id"]),
                    "dataset": rec.get("expected_name") or rec.get("dataset_name"),
                    "ratio": int(rec["ratio"]),
                    "fold": int(rec["fold"]),
                    "repeat": int(rec["repeat"]),
                    "model": disp,
                    "status": str(entry.get("status", "unknown")),
                    "detail": str(entry.get("error") or entry.get("reason") or ""),
                })
            elif not _is_finite(entry.get("mns_cal")):
                failures.append({
                    "run": "run6c",
                    "task_id": int(rec["task_id"]),
                    "dataset": rec.get("expected_name") or rec.get("dataset_name"),
                    "ratio": int(rec["ratio"]),
                    "fold": int(rec["fold"]),
                    "repeat": int(rec["repeat"]),
                    "model": disp,
                    "status": "non_finite_metric",
                    "detail": "mns_cal is NaN or missing",
                })
    return recs, failures


def load_run7(path: Path) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    raw = _read_jsonl(path)
    recs = _dedup_records(raw, lambda r: (int(r["task_id"]), int(r["fold"])))
    failures: list[dict[str, Any]] = []
    for rec in recs:
        fres = rec.get("fold_result", {})
        for m in RUN7_MODELS:
            entry = fres.get(m)
            if entry is None:
                failures.append({
                    "run": "run7",
                    "task_id": int(rec["task_id"]),
                    "dataset": rec.get("expected_name") or rec.get("dataset_name"),
                    "fold": int(rec["fold"]),
                    "model": m,
                    "status": "missing",
                    "detail": "model absent from fold_result",
                })
            elif entry.get("status") != "ok":
                failures.append({
                    "run": "run7",
                    "task_id": int(rec["task_id"]),
                    "dataset": rec.get("expected_name") or rec.get("dataset_name"),
                    "fold": int(rec["fold"]),
                    "model": m,
                    "status": str(entry.get("status", "unknown")),
                    "detail": str(entry.get("reason") or entry.get("error") or ""),
                })
            elif not _is_finite(entry.get("mns_cal")):
                failures.append({
                    "run": "run7",
                    "task_id": int(rec["task_id"]),
                    "dataset": rec.get("expected_name") or rec.get("dataset_name"),
                    "fold": int(rec["fold"]),
                    "model": m,
                    "status": "non_finite_metric",
                    "detail": "mns_cal is NaN or missing",
                })
    return recs, failures


# ---------------------------------------------------------------------------
# Aggregation: TabArena-26 (6a + 7), Grinsztajn-23 / U17 (6b), Distractor (6c)
# ---------------------------------------------------------------------------


def aggregate_tabarena(
    recs_6a: list[dict[str, Any]] | None,
    recs_7: list[dict[str, Any]] | None,
) -> dict[str, Any]:
    """Aggregate Run 6a and/or Run 7 per (task_id, model), averaging folds then repeats."""
    task_meta: dict[int, dict[str, Any]] = {}
    # cells[(task_id, display_model, repeat)] -> list of ok metric dicts across folds
    cells: dict[tuple[int, str, int], list[dict[str, Any]]] = {}
    present_models_set: set[str] = set()

    if recs_6a:
        for rec in recs_6a:
            tid = int(rec["task_id"])
            ename = str(rec.get("expected_name") or rec.get("dataset_name") or TABARENA_ID_TO_NAME.get(tid, tid))
            dname = str(rec.get("dataset_name") or ename)
            overlap = bool(rec.get("grinsztajn_overlap", ename == "heloc" or dname == "heloc"))
            task_meta.setdefault(tid, {
                "task_id": tid,
                "expected_name": ename,
                "dataset_name": dname,
                "grinsztajn_overlap": overlap,
                "n_rows": rec.get("n_rows"),
                "n_features_raw": rec.get("n_features_raw"),
                "n_classes": rec.get("n_classes"),
            })
            rep = int(rec["repeat"])
            for raw_m, md in rec.get("models", {}).items():
                disp = RAW_TO_DISPLAY_MODEL.get(raw_m, raw_m)
                if disp in MAIN_TREE_MODELS and rep != 0:
                    continue
                if disp in MAIN_NEURAL_MODELS or disp in MAIN_TREE_MODELS:
                    present_models_set.add(disp)
                if md.get("status") == "ok":
                    cells.setdefault((tid, disp, rep), []).append(md)

    if recs_7:
        for rec in recs_7:
            tid = int(rec["task_id"])
            ename = str(rec.get("expected_name") or rec.get("dataset_name") or TABARENA_ID_TO_NAME.get(tid, tid))
            dname = str(rec.get("dataset_name") or ename)
            overlap = bool(rec.get("grinsztajn_overlap", ename == "heloc" or dname == "heloc"))
            task_meta.setdefault(tid, {
                "task_id": tid,
                "expected_name": ename,
                "dataset_name": dname,
                "grinsztajn_overlap": overlap,
                "n_rows": rec.get("n_rows"),
                "n_features_raw": rec.get("n_features_raw"),
                "n_classes": rec.get("n_classes"),
            })
            for m in RUN7_MODELS:
                if m in rec.get("fold_result", {}):
                    present_models_set.add(m)
                    md = rec["fold_result"][m]
                    if md.get("status") == "ok":
                        cells.setdefault((tid, m, 0), []).append(md)

    # Canonical model ordering for TabArena tables
    canonical_order = MAIN_NEURAL_MODELS + MAIN_TREE_MODELS + RUN7_MODELS
    display_models = [m for m in canonical_order if m in present_models_set]
    all_tracked_models = list(dict.fromkeys(display_models + [m for (_, m, _) in cells.keys()]))

    sorted_task_ids = sorted(task_meta.keys(), key=lambda t: (TABARENA_TASK_ORDER.get(t, 999), t))

    # per_repeat[tid][model][rep][metric]
    per_repeat: dict[int, dict[str, dict[int, dict[str, float]]]] = {}
    for (tid, m, rep), md_list in cells.items():
        per_repeat.setdefault(tid, {}).setdefault(m, {})[rep] = {
            k: _safe_mean([_to_float_or_nan(x.get(k)) for x in md_list])
            for k in METRIC_KEYS
        }

    # per_dataset[tid][model][metric] = mean over repeats of per-repeat fold means
    per_dataset: dict[int, dict[str, dict[str, float]]] = {}
    for tid in sorted_task_ids:
        per_dataset[tid] = {}
        for m in all_tracked_models:
            rep_map = per_repeat.get(tid, {}).get(m, {})
            if not rep_map:
                continue
            per_dataset[tid][m] = {
                k: _safe_mean([rep_vals[k] for rep_vals in rep_map.values()])
                for k in METRIC_KEYS
            }

    return {
        "task_ids": sorted_task_ids,
        "task_meta": task_meta,
        "display_models": display_models,
        "per_dataset": per_dataset,
        "per_repeat": per_repeat,
    }


def aggregate_grinsztajn(recs_6b: list[dict[str, Any]]) -> dict[str, Any]:
    """Aggregate Run 6b into All-23 tasks and Unique-17 clean source clusters."""
    task_meta: dict[tuple[int, int], dict[str, Any]] = {}
    # cells[((suite_id, task_id), display_model, repeat)] -> list of ok metric dicts across folds
    cells: dict[tuple[tuple[int, int], str, int], list[dict[str, Any]]] = {}
    present_models_set: set[str] = set()

    for rec in recs_6b:
        tkey = (int(rec["suite_id"]), int(rec["task_id"]))
        dname = str(rec["dataset_name"])
        scluster = str(rec.get("source_cluster") or source_cluster_name(dname))
        flagged = bool(rec.get("flagged_leakage_or_drift", dname in FLAGGED_BENCHMARK_DATASETS))
        task_meta.setdefault(tkey, {
            "suite_id": tkey[0],
            "task_id": tkey[1],
            "dataset_name": dname,
            "source_cluster": scluster,
            "flagged_leakage_or_drift": flagged,
            "n_rows": rec.get("n_rows"),
            "n_features_raw": rec.get("n_features_raw"),
            "n_classes": rec.get("n_classes"),
        })
        rep = int(rec["repeat"])
        for raw_m, md in rec.get("models", {}).items():
            disp = RAW_TO_DISPLAY_MODEL.get(raw_m, raw_m)
            if disp in MAIN_TREE_MODELS and rep != 0:
                continue
            if disp in MAIN_NEURAL_MODELS or disp in MAIN_TREE_MODELS:
                present_models_set.add(disp)
            if md.get("status") == "ok":
                cells.setdefault((tkey, disp, rep), []).append(md)

    canonical_order = MAIN_NEURAL_MODELS + MAIN_TREE_MODELS
    display_models = [m for m in canonical_order if m in present_models_set]
    all_tracked_models = list(dict.fromkeys(display_models + [m for (_, m, _) in cells.keys()]))

    # Stable order: Suite 337 first then Suite 334, sorted by task_id within suite
    sorted_tkeys = sorted(task_meta.keys(), key=lambda x: (0 if x[0] == 337 else 1, x[0], x[1]))

    per_task_repeat: dict[tuple[int, int], dict[str, dict[int, dict[str, float]]]] = {}
    for (tkey, m, rep), md_list in cells.items():
        per_task_repeat.setdefault(tkey, {}).setdefault(m, {})[rep] = {
            k: _safe_mean([_to_float_or_nan(x.get(k)) for x in md_list])
            for k in METRIC_KEYS
        }

    per_task: dict[tuple[int, int], dict[str, dict[str, float]]] = {}
    task_records_for_eval_utils: list[dict[str, Any]] = []
    for tkey in sorted_tkeys:
        per_task[tkey] = {}
        for m in all_tracked_models:
            rep_map = per_task_repeat.get(tkey, {}).get(m, {})
            if not rep_map:
                continue
            per_task[tkey][m] = {
                k: _safe_mean([rep_vals[k] for rep_vals in rep_map.values()])
                for k in METRIC_KEYS
            }
        meta = task_meta[tkey]
        task_records_for_eval_utils.append({
            "suite_id": meta["suite_id"],
            "task_id": meta["task_id"],
            "dataset_name": meta["dataset_name"],
            "source_cluster": meta["source_cluster"],
            "flagged_leakage_or_drift": meta["flagged_leakage_or_drift"],
            "mean_results": per_task[tkey],
        })

    # Unique-17 clean source clusters using eval_utils.aggregate_unique_clusters per model
    # (calling per model avoids dropping a cluster for all models if one model failed).
    clean_clusters = sorted({
        meta["source_cluster"]
        for meta in task_meta.values()
        if not meta["flagged_leakage_or_drift"]
    })
    per_cluster_u17: dict[str, dict[str, dict[str, float]]] = {c: {} for c in clean_clusters}
    for m in all_tracked_models:
        for k in METRIC_KEYS:
            agg_mk = aggregate_unique_clusters(
                task_records_for_eval_utils, metric=k, model_names=[m], exclude_flagged=True
            )
            for cname, mvals in agg_mk.items():
                per_cluster_u17.setdefault(cname, {}).setdefault(m, {})[k] = float(mvals[m])

    # Per-repeat cluster scores for Unique-17 seed variability
    all_repeats = sorted({rep for (_, _, rep) in cells.keys()})
    per_cluster_u17_repeat: dict[str, dict[str, dict[int, float]]] = {c: {} for c in clean_clusters}
    for rep in all_repeats:
        rep_task_recs = []
        for tkey in sorted_tkeys:
            meta = task_meta[tkey]
            mres = {
                m: per_task_repeat[tkey][m][rep]
                for m in all_tracked_models
                if m in per_task_repeat.get(tkey, {}) and rep in per_task_repeat[tkey][m]
            }
            rep_task_recs.append({
                "dataset_name": meta["dataset_name"],
                "source_cluster": meta["source_cluster"],
                "flagged_leakage_or_drift": meta["flagged_leakage_or_drift"],
                "mean_results": mres,
            })
        for m in all_tracked_models:
            agg_rep = aggregate_unique_clusters(
                rep_task_recs, metric="acc", model_names=[m], exclude_flagged=True
            )
            for cname, mvals in agg_rep.items():
                per_cluster_u17_repeat.setdefault(cname, {}).setdefault(m, {})[rep] = float(mvals[m])

    return {
        "task_keys": sorted_tkeys,
        "task_meta": task_meta,
        "clean_clusters": clean_clusters,
        "display_models": display_models,
        "per_task": per_task,
        "per_task_repeat": per_task_repeat,
        "per_cluster_u17": per_cluster_u17,
        "per_cluster_u17_repeat": per_cluster_u17_repeat,
    }


def aggregate_distractor(recs_6c: list[dict[str, Any]]) -> dict[str, Any]:
    """Aggregate Run 6c per (task_id, ratio, model), plus real vs distractor zeroing."""
    task_meta: dict[int, dict[str, Any]] = {}
    ratios_set: set[int] = set()
    # cells[(tid, ratio, disp_model, rep)] -> list of ok dicts
    cells: dict[tuple[int, int, str, int], list[dict[str, Any]]] = {}
    # zeroing[(tid, ratio, disp_model, rep)] -> list of (real_share, dist_share)
    zeroing_cells: dict[tuple[int, int, str, int], list[tuple[float, float]]] = {}
    present_models_set: set[str] = set()

    for rec in recs_6c:
        tid = int(rec["task_id"])
        ratio = int(rec["ratio"])
        rep = int(rec["repeat"])
        ratios_set.add(ratio)
        ename = str(rec.get("expected_name") or rec.get("dataset_name") or TABARENA_ID_TO_NAME.get(tid, tid))
        task_meta.setdefault(tid, {
            "task_id": tid,
            "expected_name": ename,
            "dataset_name": str(rec.get("dataset_name") or ename),
            "n_real_raw_features": int(rec.get("n_real_raw_features", 0)),
        })
        for raw_m, md in rec.get("models", {}).items():
            disp = RAW_TO_DISPLAY_MODEL.get(raw_m, raw_m)
            if disp in DISTRACTOR_MODELS:
                present_models_set.add(disp)
            if md.get("status") != "ok":
                continue
            cells.setdefault((tid, ratio, disp, rep), []).append(md)
            if disp in ("GateTabM", "GateTabM-NoGate"):
                prov = md.get("gate_provenance", {})
                if isinstance(prov, dict) and "error" not in prov:
                    nr = prov.get("n_real_raw_features", rec.get("n_real_raw_features", 0))
                    nd = prov.get("n_distractor_raw_features", rec.get("n_distractor_raw_features", 0))
                    r_share = (
                        float(prov["n_real_raw_features_fully_zeroed"]) / float(nr)
                        if nr and nr > 0 and "n_real_raw_features_fully_zeroed" in prov
                        else float("nan")
                    )
                    d_share = (
                        float(prov["n_distractor_raw_features_fully_zeroed"]) / float(nd)
                        if nd and nd > 0 and "n_distractor_raw_features_fully_zeroed" in prov
                        else float("nan")
                    )
                    zeroing_cells.setdefault((tid, ratio, disp, rep), []).append((r_share, d_share))

    sorted_task_ids = sorted(task_meta.keys(), key=lambda t: (TABARENA_TASK_ORDER.get(t, 999), t))
    sorted_ratios = sorted(ratios_set)
    display_models = [m for m in DISTRACTOR_MODELS if m in present_models_set]

    per_task_ratio: dict[int, dict[int, dict[str, dict[str, float]]]] = {}
    for tid in sorted_task_ids:
        per_task_ratio[tid] = {}
        for ratio in sorted_ratios:
            per_task_ratio[tid][ratio] = {}
            for m in display_models:
                rep_keys = sorted({r for (t, ra, mo, r) in cells if t == tid and ra == ratio and mo == m})
                if not rep_keys:
                    continue
                rep_means = {
                    k: [
                        _safe_mean([_to_float_or_nan(x.get(k)) for x in cells[(tid, ratio, m, rep)]])
                        for rep in rep_keys
                    ]
                    for k in METRIC_KEYS
                }
                per_task_ratio[tid][ratio][m] = {k: _safe_mean(v) for k, v in rep_means.items()}

    # Per-dataset zeroing shares (averaged over folds within repeat, then over repeats)
    per_task_ratio_zeroing: dict[int, dict[int, dict[str, dict[str, float]]]] = {}
    for tid in sorted_task_ids:
        per_task_ratio_zeroing[tid] = {}
        for ratio in sorted_ratios:
            per_task_ratio_zeroing[tid][ratio] = {}
            for m in ("GateTabM", "GateTabM-NoGate"):
                rep_keys = sorted({
                    r for (t, ra, mo, r) in zeroing_cells if t == tid and ra == ratio and mo == m
                })
                if not rep_keys:
                    continue
                real_rep = [
                    _safe_mean([pair[0] for pair in zeroing_cells[(tid, ratio, m, rep)]])
                    for rep in rep_keys
                ]
                dist_rep = [
                    _safe_mean([pair[1] for pair in zeroing_cells[(tid, ratio, m, rep)]])
                    for rep in rep_keys
                ]
                per_task_ratio_zeroing[tid][ratio][m] = {
                    "real_zeroed_share": _safe_mean(real_rep),
                    "distractor_zeroed_share": _safe_mean(dist_rep),
                }

    return {
        "task_ids": sorted_task_ids,
        "task_meta": task_meta,
        "ratios": sorted_ratios,
        "display_models": display_models,
        "per_task_ratio": per_task_ratio,
        "per_task_ratio_zeroing": per_task_ratio_zeroing,
    }


# ---------------------------------------------------------------------------
# Suite summary tables & ranking
# ---------------------------------------------------------------------------


def compute_suite_table(
    unit_ids: list[Any],
    unit_scores: dict[Any, dict[str, dict[str, float]]],
    models: list[str],
    primary_metric: str,
) -> dict[str, Any]:
    """Compute aggregate leaderboard table, ranks on primary metric, and Friedman test."""
    n_units = len(unit_ids)
    n_models = len(models)

    # Primary score matrix (n_units, n_models)
    prim_mat = np.full((n_units, n_models), np.nan, dtype=np.float64)
    for i, uid in enumerate(unit_ids):
        for j, m in enumerate(models):
            val = unit_scores.get(uid, {}).get(m, {}).get(primary_metric, float("nan"))
            if _is_finite(val):
                prim_mat[i, j] = float(val)

    # Average ranks per dataset across finite models (1 = highest primary metric)
    ranks = np.full((n_units, n_models), np.nan, dtype=np.float64)
    for i in range(n_units):
        finite_idx = np.flatnonzero(np.isfinite(prim_mat[i]))
        if len(finite_idx) == 0:
            continue
        vals_f = prim_mat[i, finite_idx]
        for j in finite_idx:
            gt = np.sum(vals_f > prim_mat[i, j] + ZERO_TOL)
            eq = np.sum(np.abs(vals_f - prim_mat[i, j]) <= ZERO_TOL)
            ranks[i, j] = float(gt + 0.5 * (eq + 1.0))

    rows: list[dict[str, Any]] = []
    for j, m in enumerate(models):
        metric_lists: dict[str, list[float]] = {
            k: [
                _to_float_or_nan(unit_scores.get(uid, {}).get(m, {}).get(k))
                for uid in unit_ids
            ]
            for k in ("mns_cal", "acc", "auc", "logloss_cal", "ece_cal", "fit_s", "n_params")
        }
        valid_primary = [v for v in metric_lists[primary_metric] if _is_finite(v)]
        rows.append({
            "model": m,
            "n_datasets": len(valid_primary),
            "n_total_datasets": n_units,
            "mns_cal": _safe_mean(metric_lists["mns_cal"]),
            "acc": _safe_mean(metric_lists["acc"]),
            "auc": _safe_mean(metric_lists["auc"]),
            "logloss_cal": _safe_mean(metric_lists["logloss_cal"]),
            "ece_cal": _safe_mean(metric_lists["ece_cal"]),
            "mean_rank": _safe_mean(ranks[:, j].tolist()),
            "median_fit_s": _safe_median(metric_lists["fit_s"]),
            "mean_n_params": _safe_mean(metric_lists["n_params"]),
            "median_n_params": _safe_median(metric_lists["n_params"]),
        })

    rows.sort(
        key=lambda r: (
            0 if _is_finite(r[primary_metric]) else 1,
            -r[primary_metric] if _is_finite(r[primary_metric]) else 0.0,
            r["model"],
        )
    )

    # Friedman omnibus test across models that have at least one finite value
    active_cols = [j for j in range(n_models) if np.any(np.isfinite(prim_mat[:, j]))]
    if len(active_cols) >= 3:
        sub_mat = prim_mat[:, active_cols]
        n_complete_rows = int(np.sum(np.all(np.isfinite(sub_mat), axis=1)))
        f_stat, f_p = friedman_rank_test(sub_mat)
    else:
        n_complete_rows = 0
        f_stat, f_p = float("nan"), float("nan")

    return {
        "n_units": n_units,
        "primary_metric": primary_metric,
        "rows": rows,
        "friedman": {
            "statistic": f_stat,
            "p_value": f_p,
            "n_models": len(active_cols),
            "n_complete_units": n_complete_rows,
        },
    }


# ---------------------------------------------------------------------------
# Statistical inference: C1-C6 confirmatory tests & parity non-inferiority
# ---------------------------------------------------------------------------


def wilcoxon_signed_rank_p(diff: np.ndarray, zero_tol: float = ZERO_TOL) -> tuple[float, float, int]:
    """Two-sided Wilcoxon signed-rank test (zero_method='wilcox').

    Differences with |d| <= zero_tol are snapped to exact 0.0 so floating-point
    roundoff is treated consistently as a zero-difference and dropped by
    zero_method='wilcox'. Ties among nonzero |d| receive average midranks via
    SciPy's default method='auto'. Returns (statistic, p_value, n_nonzero).
    """
    arr = np.asarray(diff, dtype=np.float64)
    arr = arr[np.isfinite(arr)]
    snapped = np.where(np.abs(arr) <= zero_tol, 0.0, arr)
    n_nonzero = int(np.sum(snapped != 0.0))
    if n_nonzero == 0:
        return 0.0, 1.0, 0
    try:
        res = wilcoxon(snapped, alternative="two-sided", zero_method="wilcox", method="auto")
        p = float(res.pvalue) if _is_finite(res.pvalue) else 1.0
        stat = float(res.statistic) if _is_finite(res.statistic) else float("nan")
        return stat, p, n_nonzero
    except ValueError:
        return float("nan"), 1.0, n_nonzero


def holm_bonferroni_adjust(
    raw_p_values: list[float | None],
    family_size: int | None = None,
) -> list[float | None]:
    """Apply step-down Holm-Bonferroni ONCE across the full confirmatory family.

    If family_size is larger than the number of non-None p-values (e.g., when a
    subset of Run 6 files is missing), missing comparisons are conservatively
    placed at the end of the ranking (multipliers m, m-1, ... for observed tests)
    so observed adjusted p-values remain valid FWER upper bounds for the m-test family.
    """
    n_slots = len(raw_p_values)
    m = family_size if family_size is not None else n_slots
    valid_indices = [i for i, p in enumerate(raw_p_values) if p is not None and _is_finite(p)]
    if not valid_indices:
        return [None] * n_slots

    order = sorted(valid_indices, key=lambda idx: float(raw_p_values[idx]))
    adjusted: list[float | None] = [None] * n_slots
    running_max = 0.0
    for rank_i, idx in enumerate(order):
        mult = max(m - rank_i, 1)
        val = min(1.0, float(raw_p_values[idx]) * mult)
        running_max = max(running_max, val)
        adjusted[idx] = float(running_max)
    return adjusted


def compute_wtl(diff: np.ndarray, tol: float = ZERO_TOL) -> dict[str, int]:
    arr = np.asarray(diff, dtype=np.float64)
    arr = arr[np.isfinite(arr)]
    return {
        "wins": int(np.sum(arr > tol)),
        "ties": int(np.sum(np.abs(arr) <= tol)),
        "losses": int(np.sum(arr < -tol)),
    }


def _paired_comparison_stats(
    comp_id: str,
    suite: str,
    metric: str,
    arm_a: str,
    arm_b: str,
    description: str,
    paired_values: dict[str, tuple[float, float]] | None,
    n_resamples: int,
    seed: int,
) -> dict[str, Any]:
    if paired_values is None:
        return {
            "id": comp_id,
            "suite": suite,
            "metric": metric,
            "arm_a": arm_a,
            "arm_b": arm_b,
            "description": description,
            "available": False,
            "n_datasets": 0,
            "n_nonzero": 0,
            "mean_diff": float("nan"),
            "ci95_lo": float("nan"),
            "ci95_hi": float("nan"),
            "wilcoxon_stat": float("nan"),
            "p_raw": None,
            "p_holm": None,
            "wtl": {"wins": 0, "ties": 0, "losses": 0},
            "wtl_tol_1e3": {"wins": 0, "ties": 0, "losses": 0},
            "ci_excludes_zero": False,
            "significant": False,
        }

    units = sorted(paired_values.keys())
    a_arr = np.array([paired_values[u][0] for u in units], dtype=np.float64)
    b_arr = np.array([paired_values[u][1] for u in units], dtype=np.float64)
    mask = np.isfinite(a_arr) & np.isfinite(b_arr)
    a_v = a_arr[mask]
    b_v = b_arr[mask]
    diff = a_v - b_v
    n_valid = int(len(diff))

    if n_valid == 0:
        return _paired_comparison_stats(
            comp_id, suite, metric, arm_a, arm_b, description, None, n_resamples, seed
        )

    mean_d, ci_lo, ci_hi = paired_bootstrap_ci(
        a_v, b_v, n_resamples=n_resamples, alpha=0.05, seed=seed
    )
    w_stat, p_raw, n_nonzero = wilcoxon_signed_rank_p(diff, zero_tol=ZERO_TOL)
    wtl_exact = compute_wtl(diff, tol=ZERO_TOL)
    wtl_1e3 = compute_wtl(diff, tol=1e-3)
    ci_excl_zero = bool(_is_finite(ci_lo) and _is_finite(ci_hi) and (ci_lo > 0.0 or ci_hi < 0.0))

    return {
        "id": comp_id,
        "suite": suite,
        "metric": metric,
        "arm_a": arm_a,
        "arm_b": arm_b,
        "description": description,
        "available": True,
        "n_datasets": n_valid,
        "n_nonzero": n_nonzero,
        "mean_diff": float(mean_d),
        "ci95_lo": float(ci_lo),
        "ci95_hi": float(ci_hi),
        "wilcoxon_stat": float(w_stat),
        "p_raw": float(p_raw),
        "p_holm": None,  # filled in single family-wide Holm pass
        "wtl": wtl_exact,
        "wtl_tol_1e3": wtl_1e3,
        "ci_excludes_zero": ci_excl_zero,
        "significant": False,  # filled after Holm
    }


def _extract_paired_direct(
    unit_ids: list[Any],
    unit_scores: dict[Any, dict[str, dict[str, float]]],
    arm_a: str,
    arm_b: str,
    metric: str,
    label_fn=str,
) -> dict[str, tuple[float, float]]:
    out: dict[str, tuple[float, float]] = {}
    for uid in unit_ids:
        va = _to_float_or_nan(unit_scores.get(uid, {}).get(arm_a, {}).get(metric))
        vb = _to_float_or_nan(unit_scores.get(uid, {}).get(arm_b, {}).get(metric))
        if _is_finite(va) and _is_finite(vb):
            out[label_fn(uid)] = (va, vb)
    return out


def _extract_paired_distractor_delta(
    dist_agg: dict[str, Any],
    arm_a: str,
    arm_b: str,
    ratio_hi: int = 3,
    ratio_lo: int = 0,
    metric: str = "mns_cal",
) -> dict[str, tuple[float, float]]:
    """Per-dataset (score(r=3) - score(r=0)) for arm_a vs arm_b."""
    out: dict[str, tuple[float, float]] = {}
    ptr = dist_agg["per_task_ratio"]
    for tid in dist_agg["task_ids"]:
        a_hi = _to_float_or_nan(ptr.get(tid, {}).get(ratio_hi, {}).get(arm_a, {}).get(metric))
        a_lo = _to_float_or_nan(ptr.get(tid, {}).get(ratio_lo, {}).get(arm_a, {}).get(metric))
        b_hi = _to_float_or_nan(ptr.get(tid, {}).get(ratio_hi, {}).get(arm_b, {}).get(metric))
        b_lo = _to_float_or_nan(ptr.get(tid, {}).get(ratio_lo, {}).get(arm_b, {}).get(metric))
        if _is_finite(a_hi) and _is_finite(a_lo) and _is_finite(b_hi) and _is_finite(b_lo):
            out[str(tid)] = (a_hi - a_lo, b_hi - b_lo)
    return out


def compute_confirmatory(
    tab_agg: dict[str, Any] | None,
    grin_agg: dict[str, Any] | None,
    dist_agg: dict[str, Any] | None,
    n_resamples: int,
    seed: int,
) -> dict[str, Any]:
    """Compute C1-C6 exactly as in docs/run6_preregistration.md with single Holm across 6."""
    c1_pairs = (
        _extract_paired_direct(tab_agg["task_ids"], tab_agg["per_dataset"], "GateTabM", "TabM-mini-PM", "mns_cal")
        if tab_agg is not None
        else None
    )
    c2_pairs = (
        _extract_paired_direct(grin_agg["clean_clusters"], grin_agg["per_cluster_u17"], "GateTabM", "TabM-mini-PM", "acc")
        if grin_agg is not None
        else None
    )
    c3_pairs = (
        _extract_paired_direct(tab_agg["task_ids"], tab_agg["per_dataset"], "GateTabM", "GateTabM-NoGate", "mns_cal")
        if tab_agg is not None
        else None
    )
    c4_pairs = (
        _extract_paired_direct(grin_agg["clean_clusters"], grin_agg["per_cluster_u17"], "GateTabM", "GateTabM-NoGate", "acc")
        if grin_agg is not None
        else None
    )
    c5_pairs = (
        _extract_paired_distractor_delta(dist_agg, "GateTabM", "GateTabM-NoGate", ratio_hi=3, ratio_lo=0, metric="mns_cal")
        if dist_agg is not None
        else None
    )
    c6_pairs = (
        _extract_paired_distractor_delta(dist_agg, "GateTabM", "TabM-mini", ratio_hi=3, ratio_lo=0, metric="mns_cal")
        if dist_agg is not None
        else None
    )

    specs = [
        ("C1", "TabArena-26", "mns_cal", "GateTabM", "TabM-mini-PM", "GateTabM vs TabM-mini-PM (MNS)", c1_pairs),
        ("C2", "Grinsztajn U17", "acc", "GateTabM", "TabM-mini-PM", "GateTabM vs TabM-mini-PM (Acc)", c2_pairs),
        ("C3", "TabArena-26", "mns_cal", "GateTabM", "GateTabM-NoGate", "GateTabM vs GateTabM-NoGate (MNS)", c3_pairs),
        ("C4", "Grinsztajn U17", "acc", "GateTabM", "GateTabM-NoGate", "GateTabM vs GateTabM-NoGate (Acc)", c4_pairs),
        ("C5", "Distractor r=3 vs r=0", "mns_cal_delta", "GateTabM", "GateTabM-NoGate", "Delta MNS (r=3 minus r=0): GateTabM vs GateTabM-NoGate", c5_pairs),
        ("C6", "Distractor r=3 vs r=0", "mns_cal_delta", "GateTabM", "TabM-mini", "Delta MNS (r=3 minus r=0): GateTabM vs TabM-mini", c6_pairs),
    ]

    comps = [
        _paired_comparison_stats(cid, suite, metric, a, b, desc, pairs, n_resamples=n_resamples, seed=seed)
        for (cid, suite, metric, a, b, desc, pairs) in specs
    ]

    raw_ps = [c["p_raw"] for c in comps]
    adj_ps = holm_bonferroni_adjust(raw_ps, family_size=CONFIRMATORY_FAMILY_SIZE)
    for comp, ph in zip(comps, adj_ps):
        comp["p_holm"] = ph
        comp["significant"] = bool(
            comp["available"]
            and ph is not None
            and _is_finite(ph)
            and ph < 0.05
            and comp["ci_excludes_zero"]
        )

    by_id = {c["id"]: c for c in comps}
    return {
        "holm_family_size": CONFIRMATORY_FAMILY_SIZE,
        "n_available": sum(1 for c in comps if c["available"]),
        "bootstrap_resamples": n_resamples,
        "bootstrap_seed": seed,
        "wilcoxon_note": (
            "Two-sided scipy.stats.wilcoxon(zero_method='wilcox', method='auto'); "
            "differences with |d| <= 1e-12 are snapped to 0.0 and dropped; "
            "all-zero differences return p=1.0; non-zero magnitude ties receive average midranks."
        ),
        "wtl_note": "Primary W/T/L uses exact-sign tolerance 1e-12 (consistent with Wilcoxon zeros); wtl_tol_1e3 also stored.",
        "comparisons": comps,
        "decision_rules": {
            "parameter_efficiency_supported": bool(by_id["C1"]["significant"] and by_id["C2"]["significant"]),
            "gate_changes_score_tabarena_or_grinsztajn": bool(by_id["C3"]["significant"] or by_id["C4"]["significant"]),
            "distractor_robustness_supported": bool(by_id["C5"]["significant"]),
        },
    }


def compute_non_inferiority(
    tab_agg: dict[str, Any] | None,
    grin_agg: dict[str, Any] | None,
    n_resamples: int,
    seed: int,
) -> dict[str, Any]:
    """Preregistered parity statement: GateTabM trunk vs default TabM-mini."""
    out: dict[str, Any] = {}

    if tab_agg is not None:
        pairs = _extract_paired_direct(tab_agg["task_ids"], tab_agg["per_dataset"], "GateTabM", "TabM-mini", "mns_cal")
        units = sorted(pairs.keys())
        a = np.array([pairs[u][0] for u in units], dtype=np.float64)
        b = np.array([pairs[u][1] for u in units], dtype=np.float64)
        mean_d, lo, hi = paired_bootstrap_ci(a, b, n_resamples=n_resamples, alpha=0.05, seed=seed)
        margin = -0.005
        passed = bool(_is_finite(lo) and lo > margin)
        out["tabarena26"] = {
            "available": len(units) > 0,
            "n_datasets": len(units),
            "metric": "mns_cal",
            "margin": margin,
            "mean_diff": mean_d,
            "ci95_lo": lo,
            "ci95_hi": hi,
            "status": "pass" if passed else "fail",
        }
    else:
        out["tabarena26"] = {"available": False, "status": "skipped", "margin": -0.005}

    if grin_agg is not None:
        pairs = _extract_paired_direct(grin_agg["clean_clusters"], grin_agg["per_cluster_u17"], "GateTabM", "TabM-mini", "acc")
        units = sorted(pairs.keys())
        a = np.array([pairs[u][0] for u in units], dtype=np.float64)
        b = np.array([pairs[u][1] for u in units], dtype=np.float64)
        mean_d, lo, hi = paired_bootstrap_ci(a, b, n_resamples=n_resamples, alpha=0.05, seed=seed)
        # -0.25 accuracy percentage points = -0.0025 in [0, 1] accuracy scale
        margin_raw = -0.0025
        passed = bool(_is_finite(lo) and lo > margin_raw)
        out["grinsztajn_u17"] = {
            "available": len(units) > 0,
            "n_datasets": len(units),
            "metric": "acc",
            "margin": margin_raw,
            "margin_pct_pts": -0.25,
            "mean_diff": mean_d,
            "mean_diff_pct_pts": mean_d * 100.0 if _is_finite(mean_d) else float("nan"),
            "ci95_lo": lo,
            "ci95_hi": hi,
            "ci95_lo_pct_pts": lo * 100.0 if _is_finite(lo) else float("nan"),
            "ci95_hi_pct_pts": hi * 100.0 if _is_finite(hi) else float("nan"),
            "status": "pass" if passed else "fail",
        }
    else:
        out["grinsztajn_u17"] = {"available": False, "status": "skipped", "margin": -0.0025, "margin_pct_pts": -0.25}

    if out["tabarena26"]["available"] and out["grinsztajn_u17"]["available"]:
        out["overall_status"] = (
            "pass"
            if out["tabarena26"]["status"] == "pass" and out["grinsztajn_u17"]["status"] == "pass"
            else "fail"
        )
    else:
        out["overall_status"] = "incomplete"

    return out


# ---------------------------------------------------------------------------
# Seed variability
# ---------------------------------------------------------------------------


def _compute_seed_var_for_suite(
    unit_ids: list[Any],
    unit_label_fn,
    per_unit_repeat_primary: dict[Any, dict[str, dict[int, float]]],
    neural_models: list[str],
) -> dict[str, Any]:
    out: dict[str, Any] = {"sd_ddof": 1, "models": {}}
    for m in neural_models:
        all_reps = sorted({
            rep
            for uid in unit_ids
            for rep, val in per_unit_repeat_primary.get(uid, {}).get(m, {}).items()
            if _is_finite(val)
        })
        per_dataset_sd: dict[str, float] = {}
        for uid in unit_ids:
            rep_vals = [
                per_unit_repeat_primary.get(uid, {}).get(m, {}).get(r, float("nan"))
                for r in all_reps
            ]
            sd = _safe_std(rep_vals, ddof=1)
            if _is_finite(sd):
                per_dataset_sd[unit_label_fn(uid)] = sd

        # Common units present across all repeats so suite-level repeat SD is not confounded by missingness
        complete_units = [
            uid
            for uid in unit_ids
            if all_reps
            and all(_is_finite(per_unit_repeat_primary.get(uid, {}).get(m, {}).get(r)) for r in all_reps)
        ]
        suite_mean_per_repeat: dict[str, float] = {}
        for r in all_reps:
            vals_r = [per_unit_repeat_primary[uid][m][r] for uid in complete_units]
            suite_mean_per_repeat[str(r)] = _safe_mean(vals_r)

        suite_sd = _safe_std(list(suite_mean_per_repeat.values()), ddof=1)
        out["models"][m] = {
            "n_repeats": len(all_reps),
            "repeats": all_reps,
            "n_datasets_with_sd": len(per_dataset_sd),
            "mean_dataset_repeat_sd": _safe_mean(list(per_dataset_sd.values())),
            "n_complete_datasets_for_suite_mean": len(complete_units),
            "suite_mean_per_repeat": suite_mean_per_repeat,
            "suite_mean_repeat_sd": suite_sd,
            "per_dataset_repeat_sd": per_dataset_sd,
        }
    return out


def compute_seed_variability(
    tab_agg: dict[str, Any] | None,
    grin_agg: dict[str, Any] | None,
) -> dict[str, Any]:
    out: dict[str, Any] = {}
    if tab_agg is not None:
        # Extract primary metric mns_cal per (tid, model, rep)
        per_unit_rep: dict[int, dict[str, dict[int, float]]] = {}
        for tid in tab_agg["task_ids"]:
            per_unit_rep[tid] = {}
            for m in MAIN_NEURAL_MODELS:
                rmap = tab_agg["per_repeat"].get(tid, {}).get(m, {})
                per_unit_rep[tid][m] = {r: d["mns_cal"] for r, d in rmap.items()}
        out["tabarena26"] = _compute_seed_var_for_suite(
            tab_agg["task_ids"],
            lambda tid: tab_agg["task_meta"][tid]["expected_name"],
            per_unit_rep,
            MAIN_NEURAL_MODELS,
        )
    else:
        out["tabarena26"] = {"available": False}

    if grin_agg is not None:
        out["grinsztajn_u17"] = _compute_seed_var_for_suite(
            grin_agg["clean_clusters"],
            str,
            grin_agg["per_cluster_u17_repeat"],
            MAIN_NEURAL_MODELS,
        )
        per_task_rep_acc: dict[tuple[int, int], dict[str, dict[int, float]]] = {}
        for tkey in grin_agg["task_keys"]:
            per_task_rep_acc[tkey] = {}
            for m in MAIN_NEURAL_MODELS:
                rmap = grin_agg["per_task_repeat"].get(tkey, {}).get(m, {})
                per_task_rep_acc[tkey][m] = {r: d["acc"] for r, d in rmap.items()}
        out["grinsztajn_all23"] = _compute_seed_var_for_suite(
            grin_agg["task_keys"],
            lambda tk: f"{grin_agg['task_meta'][tk]['dataset_name']} ({tk[0]})",
            per_task_rep_acc,
            MAIN_NEURAL_MODELS,
        )
    else:
        out["grinsztajn_u17"] = {"available": False}
        out["grinsztajn_all23"] = {"available": False}
    return out


# ---------------------------------------------------------------------------
# Reproduction check (Run 6a rep 0 vs Run 5 MD & raw; Run 6b rep 0 vs Run 4 raw)
# ---------------------------------------------------------------------------


def parse_run5_markdown_table(md_path: Path) -> dict[int, dict[str, float]]:
    """Parse per-dataset calibrated MNS table from results/kaggle_v05_tabarena26_blind.md.

    Returns {task_id: {display_model: mns_cal_3dec}}.
    """
    lines = md_path.read_text(encoding="utf-8").splitlines()
    header_cols: list[str] | None = None
    out: dict[int, dict[str, float]] = {}

    for line in lines:
        s = line.strip()
        if header_cols is None:
            if s.startswith("|") and "Dataset" in s and "CB (Nat)" in s and "GateTabM Tr" in s:
                header_cols = [c.strip() for c in s.strip("|").split("|")]
            continue
        if not s.startswith("|"):
            break
        parts = [c.strip() for c in s.strip("|").split("|")]
        if all(set(p) <= set("-: ") for p in parts):
            continue
        if len(parts) < len(header_cols):
            continue
        raw_ds = parts[0].strip("`").rstrip("*").strip()
        expected_name = MD_SHORT_TO_EXPECTED.get(raw_ds, raw_ds)
        tid = TABARENA_NAME_TO_ID.get(expected_name)
        if tid is None:
            continue
        row_map: dict[str, float] = {}
        for idx, col in enumerate(header_cols):
            if col in REPRO_MD_COL_TO_DISPLAY:
                disp = REPRO_MD_COL_TO_DISPLAY[col]
                row_map[disp] = _to_float_or_nan(parts[idx])
        out[tid] = row_map
    return out


def _compare_repro_maps(
    run6_map: dict[Any, dict[str, float]],
    ref_map: dict[Any, dict[str, float]],
    label_fn,
    threshold: float = REPRO_FLAG_THRESHOLD,
) -> dict[str, Any]:
    per_model: dict[str, Any] = {}
    any_flagged = False
    for m in REPRO_MODELS:
        devs: list[float] = []
        flagged: list[dict[str, Any]] = []
        for key in sorted(ref_map.keys(), key=lambda x: str(x)):
            v_ref = ref_map[key].get(m, float("nan"))
            v_r6 = run6_map.get(key, {}).get(m, float("nan"))
            if not (_is_finite(v_ref) and _is_finite(v_r6)):
                continue
            abs_d = abs(v_r6 - v_ref)
            devs.append(abs_d)
            if abs_d > threshold:
                any_flagged = True
                flagged.append({
                    "dataset": label_fn(key),
                    "run6_rep0": float(v_r6),
                    "reference": float(v_ref),
                    "abs_dev": float(abs_d),
                })
        per_model[m] = {
            "n_matched": len(devs),
            "max_abs_dev": float(max(devs)) if devs else float("nan"),
            "mean_abs_dev": float(np.mean(devs)) if devs else float("nan"),
            "n_flagged": len(flagged),
            "flagged": flagged,
        }
    return {
        "available": True,
        "flag_threshold": threshold,
        "any_flagged": any_flagged,
        "models": per_model,
    }


def compute_reproduction_checks(
    tab_agg: dict[str, Any] | None,
    grin_agg: dict[str, Any] | None,
    run5_md_path: Path,
    run5_raw_path: Path,
    run4_raw_path: Path,
) -> dict[str, Any]:
    out: dict[str, Any] = {"flag_threshold": REPRO_FLAG_THRESHOLD}

    # Run 6a repeat 0 map: {task_id: {display_model: mns_cal}}
    run6a_rep0: dict[int, dict[str, float]] = {}
    if tab_agg is not None:
        for tid in tab_agg["task_ids"]:
            run6a_rep0[tid] = {}
            for m in REPRO_MODELS:
                rep0_metrics = tab_agg["per_repeat"].get(tid, {}).get(m, {}).get(0)
                if rep0_metrics is not None and _is_finite(rep0_metrics.get("mns_cal")):
                    run6a_rep0[tid][m] = float(rep0_metrics["mns_cal"])

    # 1) Run 6a repeat 0 vs Run 5 markdown table (26 tasks, 3 decimals)
    if tab_agg is not None and run5_md_path.exists():
        ref_md = parse_run5_markdown_table(run5_md_path)
        res = _compare_repro_maps(
            run6a_rep0,
            ref_md,
            label_fn=lambda tid: TABARENA_ID_TO_NAME.get(tid, str(tid)),
        )
        res["reference_path"] = str(run5_md_path)
        res["reference_tasks"] = len(ref_md)
        res["metric"] = "mns_cal"
        res["precision_note"] = "Markdown table values are rounded to 3 decimals (max rounding diff 0.0005)."
        out["run6a_vs_run5_md"] = res
    else:
        out["run6a_vs_run5_md"] = {
            "available": False,
            "reason": "run6a missing" if tab_agg is None else f"missing {run5_md_path}",
        }

    # 2) Run 6a repeat 0 vs Run 5 raw JSONL (tasks 11-26, full precision)
    if tab_agg is not None and run5_raw_path.exists():
        raw5_recs = _read_jsonl(run5_raw_path)
        ref_raw5: dict[int, dict[str, float]] = {}
        for rec in raw5_recs:
            tid = int(rec["task_id"])
            mres = rec.get("mean_results", {})
            ref_raw5[tid] = {}
            for raw_m, md in mres.items():
                disp = RAW_TO_DISPLAY_MODEL.get(raw_m, raw_m)
                if disp in REPRO_MODELS:
                    ref_raw5[tid][disp] = _to_float_or_nan(md.get("mns_cal"))
        res = _compare_repro_maps(
            run6a_rep0,
            ref_raw5,
            label_fn=lambda tid: TABARENA_ID_TO_NAME.get(tid, str(tid)),
        )
        res["reference_path"] = str(run5_raw_path)
        res["reference_tasks"] = len(ref_raw5)
        res["metric"] = "mns_cal"
        out["run6a_vs_run5_raw"] = res
    else:
        out["run6a_vs_run5_raw"] = {
            "available": False,
            "reason": "run6a missing" if tab_agg is None else f"missing {run5_raw_path}",
        }

    # 3) Run 6b repeat 0 vs Run 4 raw JSONL (all 23 tasks, full precision, accuracy)
    if grin_agg is not None and run4_raw_path.exists():
        run6b_rep0: dict[tuple[int, int], dict[str, float]] = {}
        for tkey in grin_agg["task_keys"]:
            run6b_rep0[tkey] = {}
            for m in REPRO_MODELS:
                rep0_metrics = grin_agg["per_task_repeat"].get(tkey, {}).get(m, {}).get(0)
                if rep0_metrics is not None and _is_finite(rep0_metrics.get("acc")):
                    run6b_rep0[tkey][m] = float(rep0_metrics["acc"])

        raw4_recs = _read_jsonl(run4_raw_path)
        ref_raw4: dict[tuple[int, int], dict[str, float]] = {}
        ref_labels: dict[tuple[int, int], str] = {}
        for rec in raw4_recs:
            tkey = (int(rec["suite_id"]), int(rec["task_id"]))
            ref_labels[tkey] = f"{rec['dataset_name']} ({tkey[0]})"
            mres = rec.get("mean_results", {})
            ref_raw4[tkey] = {}
            for raw_m, md in mres.items():
                disp = RAW_TO_DISPLAY_MODEL.get(raw_m, raw_m)
                if disp in REPRO_MODELS:
                    ref_raw4[tkey][disp] = _to_float_or_nan(md.get("acc"))

        res = _compare_repro_maps(
            run6b_rep0,
            ref_raw4,
            label_fn=lambda tk: ref_labels.get(tk, str(tk)),
        )
        res["reference_path"] = str(run4_raw_path)
        res["reference_tasks"] = len(ref_raw4)
        res["metric"] = "acc"
        out["run6b_vs_run4_raw"] = res
    else:
        out["run6b_vs_run4_raw"] = {
            "available": False,
            "reason": "run6b missing" if grin_agg is None else f"missing {run4_raw_path}",
        }

    return out


# ---------------------------------------------------------------------------
# Distractor experiment descriptives
# ---------------------------------------------------------------------------


def _bootstrap_mean_ci(
    vals: np.ndarray, n_resamples: int, seed: int, alpha: float = 0.05
) -> tuple[float, float, float]:
    arr = np.asarray(vals, dtype=np.float64)
    arr = arr[np.isfinite(arr)]
    if len(arr) == 0:
        return float("nan"), float("nan"), float("nan")
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(arr), size=(n_resamples, len(arr)))
    boot = arr[idx].mean(axis=1)
    return float(arr.mean()), float(np.quantile(boot, alpha / 2.0)), float(np.quantile(boot, 1.0 - alpha / 2.0))


def compute_distractor_descriptives(
    dist_agg: dict[str, Any], n_resamples: int, seed: int
) -> dict[str, Any]:
    task_ids = dist_agg["task_ids"]
    ratios = dist_agg["ratios"]
    models = dist_agg["display_models"]
    ptr = dist_agg["per_task_ratio"]
    ptrz = dist_agg["per_task_ratio_zeroing"]

    per_arm: dict[str, Any] = {}
    for m in models:
        by_ratio: dict[str, Any] = {}
        for r in ratios:
            vals = [
                _to_float_or_nan(ptr.get(tid, {}).get(r, {}).get(m, {}).get("mns_cal"))
                for tid in task_ids
            ]
            finite = [v for v in vals if _is_finite(v)]
            mean_v, ci_lo, ci_hi = _bootstrap_mean_ci(np.array(finite), n_resamples=n_resamples, seed=seed)
            by_ratio[str(r)] = {
                "n_datasets": len(finite),
                "mean_mns": mean_v,
                "ci95_lo": ci_lo,
                "ci95_hi": ci_hi,
            }

        changes: dict[str, Any] = {}
        for r_target in ratios:
            if r_target == 0:
                continue
            deltas = []
            for tid in task_ids:
                v_hi = _to_float_or_nan(ptr.get(tid, {}).get(r_target, {}).get(m, {}).get("mns_cal"))
                v_0 = _to_float_or_nan(ptr.get(tid, {}).get(0, {}).get(m, {}).get("mns_cal"))
                if _is_finite(v_hi) and _is_finite(v_0):
                    deltas.append(v_hi - v_0)
            mean_c, ci_lo, ci_hi = _bootstrap_mean_ci(np.array(deltas), n_resamples=n_resamples, seed=seed)
            changes[f"r{r_target}_minus_r0"] = {
                "n_datasets": len(deltas),
                "mean_change": mean_c,
                "ci95_lo": ci_lo,
                "ci95_hi": ci_hi,
            }

        per_arm[m] = {"by_ratio": by_ratio, "changes": changes}

    gate_zeroing: dict[str, Any] = {}
    for m in ("GateTabM", "GateTabM-NoGate"):
        by_ratio_z: dict[str, Any] = {}
        for r in ratios:
            real_vals = [
                _to_float_or_nan(ptrz.get(tid, {}).get(r, {}).get(m, {}).get("real_zeroed_share"))
                for tid in task_ids
            ]
            dist_vals = [
                _to_float_or_nan(ptrz.get(tid, {}).get(r, {}).get(m, {}).get("distractor_zeroed_share"))
                for tid in task_ids
            ]
            real_fin = [v for v in real_vals if _is_finite(v)]
            dist_fin = [v for v in dist_vals if _is_finite(v)]
            by_ratio_z[str(r)] = {
                "n_datasets_real": len(real_fin),
                "mean_real_zeroed_share": _safe_mean(real_fin),
                "n_datasets_distractor": len(dist_fin),
                "mean_distractor_zeroed_share": _safe_mean(dist_fin),
            }
        gate_zeroing[m] = by_ratio_z

    return {
        "n_datasets": len(task_ids),
        "datasets": [dist_agg["task_meta"][tid]["expected_name"] for tid in task_ids],
        "ratios": ratios,
        "per_arm": per_arm,
        "gate_zeroing": gate_zeroing,
    }


# ---------------------------------------------------------------------------
# Gate behaviour descriptives (6a & 6b) + Exploratory subset (6a)
# ---------------------------------------------------------------------------


def _jaccard(a: frozenset[int], b: frozenset[int]) -> float:
    """Jaccard overlap of two sets; Jaccard(empty, empty) = 1.0 by definition."""
    union = a | b
    if not union:
        return 1.0
    return float(len(a & b)) / float(len(union))


def compute_gate_behaviour_for_records(
    recs: list[dict[str, Any]],
    unit_key_fn,
    unit_label_fn,
    sort_key_fn=None,
) -> dict[str, Any]:
    """Per-dataset GateTabM gate sparsity and stability across all (fold, repeat) fits."""
    # grouped[ukey] -> list of (eng_zero_share, n_raw_zeroed, n_raw_features, frozenset(zeroed_raw))
    grouped: dict[Any, list[tuple[float, int, int, frozenset[int]]]] = {}
    labels: dict[Any, str] = {}

    for rec in recs:
        ukey = unit_key_fn(rec)
        labels[ukey] = unit_label_fn(rec)
        gt = rec.get("models", {}).get("GateTabM v0.5 (Trunk)", {})
        if gt.get("status") != "ok":
            continue
        prov = gt.get("gate_provenance", {})
        if not isinstance(prov, dict) or "error" in prov:
            continue
        n_gated = prov.get("n_gated_cols", 0)
        n_zero_eng = prov.get("n_exact_zero_gates", 0)
        n_raw = prov.get("n_raw_features", 0)
        raw_zero_idx = prov.get("fully_zeroed_raw_indices", [])
        if not n_gated:
            continue
        eng_share = float(n_zero_eng) / float(n_gated)
        zset = frozenset(int(i) for i in raw_zero_idx)
        grouped.setdefault(ukey, []).append((eng_share, len(zset), int(n_raw), zset))

    per_dataset: list[dict[str, Any]] = []
    ordered_keys = sorted(labels.keys(), key=sort_key_fn or (lambda x: str(x)))
    for ukey in ordered_keys:
        fits = grouped.get(ukey, [])
        if not fits:
            continue
        eng_shares = [f[0] for f in fits]
        raw_zero_counts = [float(f[1]) for f in fits]
        n_raw_vals = [float(f[2]) for f in fits]
        sets = [f[3] for f in fits]
        if len(sets) >= 2:
            pair_j = [_jaccard(a, b) for a, b in itertools.combinations(sets, 2)]
            mean_jaccard = float(np.mean(pair_j))
        else:
            mean_jaccard = float("nan")
        per_dataset.append({
            "dataset": labels[ukey],
            "n_fits": len(fits),
            "n_raw_features": int(round(float(np.mean(n_raw_vals)))),
            "mean_zero_eng_share": float(np.mean(eng_shares)),
            "mean_raw_features_fully_zeroed": float(np.mean(raw_zero_counts)),
            "mean_pairwise_jaccard": mean_jaccard,
        })

    return {
        "jaccard_empty_definition": "Jaccard(empty, empty) = 1.0",
        "n_datasets": len(per_dataset),
        "suite_mean_zero_eng_share": _safe_mean([d["mean_zero_eng_share"] for d in per_dataset]),
        "suite_mean_raw_features_fully_zeroed": _safe_mean(
            [d["mean_raw_features_fully_zeroed"] for d in per_dataset]
        ),
        "suite_mean_pairwise_jaccard": _safe_mean([d["mean_pairwise_jaccard"] for d in per_dataset]),
        "per_dataset": per_dataset,
    }


def compute_exploratory_high_zero(tab_agg: dict[str, Any] | None) -> dict[str, Any]:
    """Exploratory re-examination of the six Run 5 high-zero datasets on new seeds (repeat > 0)."""
    if tab_agg is None:
        return {"available": False, "label": "exploratory", "reason": "run6a missing"}

    def _summarize_repeats(repeat_pred) -> dict[str, Any]:
        rows = []
        d_vs_tm: list[float] = []
        d_vs_ng: list[float] = []
        for tid, short_name, expected_name in EXPLORATORY_HIGH_ZERO_TASKS:
            if tid not in tab_agg["per_repeat"]:
                continue
            rmap = tab_agg["per_repeat"][tid]

            def _mean_m(mname: str) -> float:
                vals = [
                    d["mns_cal"]
                    for rep, d in rmap.get(mname, {}).items()
                    if repeat_pred(rep) and _is_finite(d.get("mns_cal"))
                ]
                return _safe_mean(vals)

            gt = _mean_m("GateTabM")
            tm = _mean_m("TabM-mini")
            ng = _mean_m("GateTabM-NoGate")
            diff_tm = gt - tm if _is_finite(gt) and _is_finite(tm) else float("nan")
            diff_ng = gt - ng if _is_finite(gt) and _is_finite(ng) else float("nan")
            if _is_finite(diff_tm):
                d_vs_tm.append(diff_tm)
            if _is_finite(diff_ng):
                d_vs_ng.append(diff_ng)
            rows.append({
                "task_id": tid,
                "short_name": short_name,
                "dataset_name": expected_name,
                "gatetabm_mns": gt,
                "tabm_mini_mns": tm,
                "nogate_mns": ng,
                "gatetabm_minus_tabm_mini": diff_tm,
                "gatetabm_minus_nogate": diff_ng,
            })
        return {
            "n_datasets": len(rows),
            "mean_gatetabm_minus_tabm_mini": _safe_mean(d_vs_tm),
            "mean_gatetabm_minus_nogate": _safe_mean(d_vs_ng),
            "per_dataset": rows,
        }

    return {
        "available": True,
        "label": "exploratory (subset selected post-hoc from Run 5; no significance claims)",
        "new_seeds_only_repeat_gt_0": _summarize_repeats(lambda r: r > 0),
        "all_seeds": _summarize_repeats(lambda r: True),
    }


# ---------------------------------------------------------------------------
# Parameter matching audit
# ---------------------------------------------------------------------------


def _audit_pm_records(recs: list[dict[str, Any]], run_label: str) -> dict[str, Any]:
    ratios: list[float] = []
    violations: list[dict[str, Any]] = []
    for rec in recs:
        pa = rec.get("arm_a_n_params")
        pd_ = rec.get("arm_d_n_params")
        if pa is None:
            pa = rec.get("models", {}).get("GateTabM v0.5 (Trunk)", {}).get("n_params")
        if pd_ is None:
            pd_ = rec.get("models", {}).get("TabM-mini-PM", {}).get("n_params")
        if not (_is_finite(pa) and _is_finite(pd_)) or float(pa) <= 0:
            continue
        rat = float(pd_) / float(pa)
        ratios.append(rat)
        if rat > PM_RATIO_CAP + 1e-9:
            violations.append({
                "run": run_label,
                "task_id": int(rec["task_id"]),
                "dataset": rec.get("expected_name") or rec.get("dataset_name"),
                "fold": int(rec["fold"]),
                "repeat": int(rec["repeat"]),
                "ratio": rec.get("ratio"),
                "arm_a_n_params": float(pa),
                "arm_d_n_params": float(pd_),
                "param_ratio": rat,
            })
    return {
        "n_cells": len(ratios),
        "min": float(np.min(ratios)) if ratios else float("nan"),
        "median": float(np.median(ratios)) if ratios else float("nan"),
        "mean": float(np.mean(ratios)) if ratios else float("nan"),
        "max": float(np.max(ratios)) if ratios else float("nan"),
        "n_above_1_05": len(violations),
        "violations": violations,
    }


def compute_param_matching_audit(
    recs_6a: list[dict[str, Any]] | None,
    recs_6b: list[dict[str, Any]] | None,
    recs_6c: list[dict[str, Any]] | None,
) -> dict[str, Any]:
    out: dict[str, Any] = {}
    all_recs: list[dict[str, Any]] = []
    for label, recs in (("run6a", recs_6a), ("run6b", recs_6b), ("run6c", recs_6c)):
        if recs is not None:
            out[label] = _audit_pm_records(recs, label)
            all_recs.extend(recs)
        else:
            out[label] = {"available": False, "n_cells": 0}
    out["overall"] = _audit_pm_records(all_recs, "overall")
    return out


# ---------------------------------------------------------------------------
# Formatting helpers (Markdown & LaTeX)
# ---------------------------------------------------------------------------


def _latex_escape(text: str) -> str:
    return (
        str(text)
        .replace("\\", "\\textbackslash{}")
        .replace("_", "\\_")
        .replace("%", "\\%")
        .replace("&", "\\&")
        .replace("#", "\\#")
    )


def _fmt_float(val: Any, decimals: int, signed: bool = False, dash: str = "--") -> str:
    if not _is_finite(val):
        return dash
    v = float(val)
    if abs(v) < 0.5 * (10.0 ** (-decimals)):
        v = 0.0
    fmt = f"{{:+.{decimals}f}}" if signed else f"{{:.{decimals}f}}"
    return fmt.format(v)


def _fmt_pct(val: Any, decimals: int = 2, signed: bool = False, latex: bool = False, dash: str = "--") -> str:
    if not _is_finite(val):
        return dash
    v = float(val) * 100.0
    if abs(v) < 0.5 * (10.0 ** (-decimals)):
        v = 0.0
    fmt = f"{{:+.{decimals}f}}" if signed else f"{{:.{decimals}f}}"
    suffix = "\\%" if latex else "%"
    return fmt.format(v) + suffix


def _fmt_params_k(val: Any, dash: str = "--") -> str:
    if not _is_finite(val):
        return dash
    return f"{float(val) / 1000.0:.1f}k"


def _fmt_p_sig(val: Any, sig: int = 3, latex: bool = False, dash: str = "--") -> str:
    if not _is_finite(val):
        return dash
    p = float(val)
    if p == 0.0:
        return "$0$" if latex else "0"
    if p < 1e-3:
        s = f"{p:.{sig - 1}e}"
        mant, exp_s = s.split("e")
        exp = int(exp_s)
        if latex:
            return f"${mant} \\times 10^{{{exp}}}$"
        return f"{mant}e{exp:+d}"
    # Format to exactly `sig` significant digits in fixed decimal form
    mag = int(math.floor(math.log10(abs(p))))
    dec = max(0, sig - 1 - mag)
    return f"{p:.{dec}f}"


def _md_table(headers: list[str], rows: list[list[str]], right_align: set[int] | None = None) -> str:
    ra = right_align or set()
    sep = ["---:" if i in ra else "---" for i in range(len(headers))]
    lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join(sep) + " |",
    ]
    for r in rows:
        lines.append("| " + " | ".join(r) + " |")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Summary Markdown writer (plain, compact, no hype, no bold, no emojis)
# ---------------------------------------------------------------------------


def write_summary_md(summary: dict[str, Any], out_path: Path) -> None:
    lines: list[str] = []
    lines.append("# Run 6 and Run 7 Analysis Summary")
    lines.append("")

    meta = summary["metadata"]
    lines.append("## Inputs and Protocol")
    for key in ("run6a", "run6b", "run6c", "run7"):
        info = meta["inputs"][key]
        status = f"loaded ({info['n_records']} records) from {info['path']}" if info["loaded"] else "not provided (skipped)"
        lines.append(f"- {key}: {status}")
    lines.append(
        f"- Bootstrap: {meta['bootstrap_resamples']} resamples, seed={meta['bootstrap_seed']}; "
        f"Holm family size={CONFIRMATORY_FAMILY_SIZE}; seed variability SD uses ddof=1; "
        f"Jaccard(empty, empty)=1.0."
    )
    lines.append("")

    # Failed / skipped cells audit
    lines.append("## Failed or Skipped Cells")
    fc = summary["failed_or_skipped_cells"]
    total_bad = sum(len(v) for v in fc.values())
    if total_bad == 0:
        lines.append("No failed, skipped, disabled, or missing cells recorded in provided inputs.")
    else:
        for run_k, items in fc.items():
            lines.append(f"- {run_k}: {len(items)} non-ok cells")
            for item in items[:50]:
                parts = [f"{k}={v}" for k, v in item.items() if k != "run" and v != ""]
                lines.append("  - " + ", ".join(parts))
            if len(items) > 50:
                lines.append(f"  - ... ({len(items) - 50} additional entries in summary.json)")
    lines.append("")

    # Main TabArena tables
    if summary["tabarena26"]["available"]:
        for key, heading in (("all26", "TabArena-26 (Primary: Calibrated MNS)"), ("blind25", "TabArena Blind-25 (Excluding heloc)")):
            tbl = summary["tabarena26"][key]
            lines.append(f"## {heading}")
            trows = []
            for r in tbl["rows"]:
                trows.append([
                    r["model"],
                    f"{r['n_datasets']}/{r['n_total_datasets']}",
                    _fmt_float(r["mns_cal"], 4, dash="-"),
                    _fmt_pct(r["acc"], 2, dash="-"),
                    _fmt_float(r["auc"], 4, dash="-"),
                    _fmt_float(r["logloss_cal"], 4, dash="-"),
                    _fmt_float(r["ece_cal"], 4, dash="-"),
                    _fmt_float(r["mean_rank"], 2, dash="-"),
                    _fmt_float(r["median_fit_s"], 1, dash="-"),
                    _fmt_params_k(r["mean_n_params"], dash="-"),
                    _fmt_params_k(r["median_n_params"], dash="-"),
                ])
            lines.append(
                _md_table(
                    ["Model", "N", "MNS (cal)", "Acc", "AUC", "LL (cal)", "ECE (cal)", "Rank", "Med Fit (s)", "Mean Params", "Med Params"],
                    trows,
                    right_align={1, 2, 3, 4, 5, 6, 7, 8, 9, 10},
                )
            )
            fr = tbl["friedman"]
            lines.append(
                f"Friedman test (secondary, n_complete={fr['n_complete_units']}, k={fr['n_models']}): "
                f"chi2={_fmt_float(fr['statistic'], 2, dash='-')}, p={_fmt_p_sig(fr['p_value'], 3, dash='-')}"
            )
            lines.append("")
    else:
        lines.append("## TabArena-26")
        lines.append("Skipped (neither --run6a nor --run7 provided).")
        lines.append("")

    # Main Grinsztajn tables
    if summary["grinsztajn"]["available"]:
        for key, heading in (("unique17", "Grinsztajn Unique-17 Clean Source Clusters (Primary: Accuracy)"), ("all23", "Grinsztajn All-23 Tasks (Secondary)")):
            tbl = summary["grinsztajn"][key]
            lines.append(f"## {heading}")
            trows = []
            for r in tbl["rows"]:
                trows.append([
                    r["model"],
                    f"{r['n_datasets']}/{r['n_total_datasets']}",
                    _fmt_pct(r["acc"], 2, dash="-"),
                    _fmt_float(r["auc"], 4, dash="-"),
                    _fmt_float(r["logloss_cal"], 4, dash="-"),
                    _fmt_float(r["ece_cal"], 4, dash="-"),
                    _fmt_float(r["mean_rank"], 2, dash="-"),
                    _fmt_float(r["median_fit_s"], 1, dash="-"),
                    _fmt_params_k(r["mean_n_params"], dash="-"),
                    _fmt_params_k(r["median_n_params"], dash="-"),
                ])
            lines.append(
                _md_table(
                    ["Model", "N", "Acc", "AUC", "LL (cal)", "ECE (cal)", "Rank", "Med Fit (s)", "Mean Params", "Med Params"],
                    trows,
                    right_align={1, 2, 3, 4, 5, 6, 7, 8, 9},
                )
            )
            fr = tbl["friedman"]
            lines.append(
                f"Friedman test (secondary, n_complete={fr['n_complete_units']}, k={fr['n_models']}): "
                f"chi2={_fmt_float(fr['statistic'], 2, dash='-')}, p={_fmt_p_sig(fr['p_value'], 3, dash='-')}"
            )
            lines.append("")
    else:
        lines.append("## Grinsztajn Unique-17 and All-23")
        lines.append("Skipped (--run6b not provided).")
        lines.append("")

    # Confirmatory C1-C6
    lines.append("## Confirmatory Comparisons (C1-C6, Single Holm Across 6)")
    conf = summary["confirmatory"]
    crows = []
    for c in conf["comparisons"]:
        if not c["available"]:
            crows.append([c["id"], c["suite"], f"{c['arm_a']} vs {c['arm_b']}", "0", "-", "-", "-", "-", "-", "skipped"])
            continue
        is_acc = c["metric"] == "acc"
        mean_s = _fmt_pct(c["mean_diff"], 2, signed=True) if is_acc else _fmt_float(c["mean_diff"], 4, signed=True)
        ci_s = (
            f"[{_fmt_pct(c['ci95_lo'], 2, signed=True)}, {_fmt_pct(c['ci95_hi'], 2, signed=True)}]"
            if is_acc
            else f"[{_fmt_float(c['ci95_lo'], 4, signed=True)}, {_fmt_float(c['ci95_hi'], 4, signed=True)}]"
        )
        wtl = c["wtl"]
        wtl_s = f"{wtl['wins']}/{wtl['ties']}/{wtl['losses']}"
        crows.append([
            c["id"],
            c["suite"],
            f"{c['arm_a']} vs {c['arm_b']}",
            str(c["n_datasets"]),
            mean_s,
            ci_s,
            wtl_s,
            _fmt_p_sig(c["p_raw"], 3, dash="-"),
            _fmt_p_sig(c["p_holm"], 3, dash="-"),
            "yes" if c["significant"] else "no",
        ])
    lines.append(
        _md_table(
            ["ID", "Suite", "Comparison", "N", "Mean Diff", "95% CI", "W/T/L", "p (raw)", "p (Holm)", "Significant"],
            crows,
            right_align={3, 4, 7, 8},
        )
    )
    lines.append(f"Wilcoxon handling: {conf['wilcoxon_note']}")
    lines.append("")

    # Non-inferiority (Parity)
    lines.append("## Non-Inferiority (Parity Statement: GateTabM vs TabM-mini)")
    ni = summary["non_inferiority"]
    ni_rows = []
    ta_ni = ni["tabarena26"]
    if ta_ni["available"]:
        ni_rows.append([
            "TabArena-26",
            "MNS (cal)",
            str(ta_ni["n_datasets"]),
            _fmt_float(ta_ni["mean_diff"], 4, signed=True),
            f"[{_fmt_float(ta_ni['ci95_lo'], 4, signed=True)}, {_fmt_float(ta_ni['ci95_hi'], 4, signed=True)}]",
            f"> {ta_ni['margin']:.3f}",
            ta_ni["status"],
        ])
    else:
        ni_rows.append(["TabArena-26", "MNS (cal)", "0", "-", "-", "> -0.005", "skipped"])
    gr_ni = ni["grinsztajn_u17"]
    if gr_ni["available"]:
        ni_rows.append([
            "Grinsztajn U17",
            "Acc (pts)",
            str(gr_ni["n_datasets"]),
            _fmt_pct(gr_ni["mean_diff"], 2, signed=True),
            f"[{_fmt_pct(gr_ni['ci95_lo'], 2, signed=True)}, {_fmt_pct(gr_ni['ci95_hi'], 2, signed=True)}]",
            "> -0.25%",
            gr_ni["status"],
        ])
    else:
        ni_rows.append(["Grinsztajn U17", "Acc (pts)", "0", "-", "-", "> -0.25%", "skipped"])
    lines.append(
        _md_table(["Suite", "Metric", "N", "Mean Diff", "95% CI", "Margin", "Result"], ni_rows, right_align={2, 3})
    )
    lines.append(f"Overall parity status: {ni['overall_status']}")
    lines.append("")

    # Seed variability
    lines.append("## Seed Variability Across Repeats (Sample SD, ddof=1)")
    sv = summary["seed_variability"]
    for suite_key, label, is_acc in (
        ("tabarena26", "TabArena-26 (MNS cal)", False),
        ("grinsztajn_u17", "Grinsztajn U17 (Acc)", True),
    ):
        block = sv[suite_key]
        if block.get("available") is False:
            lines.append(f"- {label}: skipped")
            continue
        lines.append(f"### {label}")
        srows = []
        for m in MAIN_NEURAL_MODELS:
            st = block["models"][m]
            fmt_fn = (lambda v: _fmt_pct(v, 2, dash="-")) if is_acc else (lambda v: _fmt_float(v, 4, dash="-"))
            srows.append([
                m,
                str(st["n_repeats"]),
                str(st["n_datasets_with_sd"]),
                fmt_fn(st["mean_dataset_repeat_sd"]),
                fmt_fn(st["suite_mean_repeat_sd"]),
            ])
        lines.append(
            _md_table(["Model", "Repeats", "N Datasets", "Mean Per-Dataset SD", "Suite-Mean Repeat SD"], srows, right_align={1, 2, 3, 4})
        )
        lines.append("")

    # Reproduction check
    lines.append("## Reproduction Check (Repeat 0 vs Published Run 4 / Run 5)")
    repro = summary["reproduction"]
    for rkey, label in (
        ("run6a_vs_run5_md", "Run 6a Repeat 0 vs Run 5 Markdown Table (All 26 Tasks, 3-dec MNS)"),
        ("run6a_vs_run5_raw", "Run 6a Repeat 0 vs Run 5 Raw JSONL (Tasks 11-26, Full-Precision MNS)"),
        ("run6b_vs_run4_raw", "Run 6b Repeat 0 vs Run 4 Raw JSONL (All 23 Tasks, Full-Precision Acc)"),
    ):
        blk = repro[rkey]
        if not blk.get("available"):
            lines.append(f"- {label}: skipped ({blk.get('reason', 'missing')})")
            continue
        lines.append(f"### {label}")
        rrows = []
        for m in REPRO_MODELS:
            st = blk["models"][m]
            rrows.append([
                m,
                str(st["n_matched"]),
                _fmt_float(st["mean_abs_dev"], 5, dash="-"),
                _fmt_float(st["max_abs_dev"], 5, dash="-"),
                str(st["n_flagged"]),
            ])
        lines.append(
            _md_table(["Model", "Matched", "Mean Abs Dev", "Max Abs Dev", "Flagged (>0.002)"], rrows, right_align={1, 2, 3, 4})
        )
        lines.append("")

    # Distractor experiment descriptives
    lines.append("## Distractor Experiment Descriptives (Run 6c)")
    dist = summary["distractor"]
    if dist.get("available"):
        ratios = dist["ratios"]
        headers = ["Model"] + [f"r={r} MNS" for r in ratios] + ["Change (r=3 - r=0)"]
        drows = []
        for m, st in dist["per_arm"].items():
            row = [m]
            for r in ratios:
                row.append(_fmt_float(st["by_ratio"][str(r)]["mean_mns"], 4, dash="-"))
            chg = st["changes"].get("r3_minus_r0", {}).get("mean_change", float("nan"))
            row.append(_fmt_float(chg, 4, signed=True, dash="-"))
            drows.append(row)
        lines.append(_md_table(headers, drows, right_align=set(range(1, len(headers)))))
        lines.append("")

        zrows = []
        for m in ("GateTabM", "GateTabM-NoGate"):
            for r in ratios:
                zb = dist["gate_zeroing"][m][str(r)]
                zrows.append([
                    m,
                    str(r),
                    _fmt_pct(zb["mean_real_zeroed_share"], 2, dash="-"),
                    _fmt_pct(zb["mean_distractor_zeroed_share"], 2, dash="-"),
                ])
        lines.append(
            _md_table(["Arm", "Ratio", "Real Raw Zeroed", "Distractor Raw Zeroed"], zrows, right_align={1, 2, 3})
        )
        lines.append("")
    else:
        lines.append("Skipped (--run6c not provided).")
        lines.append("")

    # Gate behaviour descriptives
    lines.append("## Gate Behaviour Descriptives (GateTabM, Jaccard(empty, empty) = 1.0)")
    gb = summary["gate_behaviour"]
    for gkey, label in (("run6a", "Run 6a (TabArena-26)"), ("run6b", "Run 6b (Grinsztajn-23)")):
        blk = gb[gkey]
        if not blk.get("available"):
            lines.append(f"- {label}: skipped")
            continue
        lines.append(
            f"### {label} (suite means: zero eng share={_fmt_pct(blk['suite_mean_zero_eng_share'], 2, dash='-')}, "
            f"raw zeroed={_fmt_float(blk['suite_mean_raw_features_fully_zeroed'], 2, dash='-')}, "
            f"Jaccard={_fmt_float(blk['suite_mean_pairwise_jaccard'], 4, dash='-')})"
        )
        grows = []
        for d in blk["per_dataset"]:
            grows.append([
                d["dataset"],
                str(d["n_fits"]),
                str(d["n_raw_features"]),
                _fmt_pct(d["mean_zero_eng_share"], 2, dash="-"),
                _fmt_float(d["mean_raw_features_fully_zeroed"], 2, dash="-"),
                _fmt_float(d["mean_pairwise_jaccard"], 4, dash="-"),
            ])
        lines.append(
            _md_table(
                ["Dataset", "Fits", "Raw d", "Zero Eng Share", "Raw Zeroed", "Mean Jaccard"],
                grows,
                right_align={1, 2, 3, 4, 5},
            )
        )
        lines.append("")

    # Parameter matching audit
    lines.append("## Parameter Matching Audit (Arm D / Arm A Ratio, Cap = 1.05)")
    pm = summary["param_matching_audit"]
    pm_rows = []
    for k in ("run6a", "run6b", "run6c", "overall"):
        blk = pm[k]
        if blk.get("n_cells", 0) == 0:
            pm_rows.append([k, "0", "-", "-", "-", "0"])
            continue
        pm_rows.append([
            k,
            str(blk["n_cells"]),
            _fmt_float(blk["min"], 4, dash="-"),
            _fmt_float(blk["median"], 4, dash="-"),
            _fmt_float(blk["max"], 4, dash="-"),
            str(blk["n_above_1_05"]),
        ])
    lines.append(_md_table(["Scope", "Cells", "Min", "Median", "Max", "Above 1.05"], pm_rows, right_align={1, 2, 3, 4, 5}))
    lines.append("")

    # Exploratory section (clearly separated)
    lines.append("## Exploratory Analysis (Outside Preregistered Confirmatory Plan)")
    exp = summary["exploratory"]["run5_high_zero_six_datasets"]
    if exp.get("available"):
        lines.append(f"Note: {exp['label']}")
        for sub_k, sub_label in (
            ("new_seeds_only_repeat_gt_0", "Six Run 5 High-Zero Datasets on New Seeds (repeat > 0)"),
            ("all_seeds", "Six Run 5 High-Zero Datasets on All Seeds (repeat >= 0)"),
        ):
            sb = exp[sub_k]
            lines.append(f"### {sub_label}")
            erows = []
            for d in sb["per_dataset"]:
                erows.append([
                    d["short_name"],
                    _fmt_float(d["gatetabm_mns"], 4, dash="-"),
                    _fmt_float(d["tabm_mini_mns"], 4, dash="-"),
                    _fmt_float(d["nogate_mns"], 4, dash="-"),
                    _fmt_float(d["gatetabm_minus_tabm_mini"], 4, signed=True, dash="-"),
                    _fmt_float(d["gatetabm_minus_nogate"], 4, signed=True, dash="-"),
                ])
            erows.append([
                "Mean",
                "-",
                "-",
                "-",
                _fmt_float(sb["mean_gatetabm_minus_tabm_mini"], 4, signed=True, dash="-"),
                _fmt_float(sb["mean_gatetabm_minus_nogate"], 4, signed=True, dash="-"),
            ])
            lines.append(
                _md_table(
                    ["Dataset", "GateTabM", "TabM-mini", "NoGate", "GT - TabM-mini", "GT - NoGate"],
                    erows,
                    right_align={1, 2, 3, 4, 5},
                )
            )
            lines.append("")
    else:
        lines.append("Skipped (--run6a not provided).")
        lines.append("")

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(lines).rstrip() + "\n", encoding="utf-8")


# ---------------------------------------------------------------------------
# Booktabs LaTeX table writers (tabular only, no \begin{table} wrapper)
# ---------------------------------------------------------------------------


def _build_tabular(col_spec: str, header: list[str], body_rows: list[list[str]], extra_midrules: set[int] | None = None) -> str:
    mids = extra_midrules or set()
    out = [
        f"\\begin{{tabular}}{{{col_spec}}}",
        "\\toprule",
        " & ".join(header) + " \\\\",
        "\\midrule",
    ]
    for i, row in enumerate(body_rows):
        if i in mids:
            out.append("\\midrule")
        out.append(" & ".join(row) + " \\\\")
    out.append("\\bottomrule")
    out.append("\\end{tabular}")
    return "\n".join(out) + "\n"


def write_latex_tables(
    summary: dict[str, Any],
    tab_agg: dict[str, Any] | None,
    grin_agg: dict[str, Any] | None,
    out_dir: Path,
) -> list[str]:
    out_dir.mkdir(parents=True, exist_ok=True)
    written: list[str] = []

    # 1. main_tabarena.tex
    if summary["tabarena26"]["available"]:
        all26_rows = summary["tabarena26"]["all26"]["rows"]
        blind_map = {r["model"]: r for r in summary["tabarena26"]["blind25"]["rows"]}
        header = [
            "Model",
            "MNS",
            "Blind-25",
            "Acc",
            "AUC",
            "LL",
            "ECE",
            "Rank",
            "Fit (s)",
            "Params (mean/med)",
        ]
        body = []
        for r in all26_rows:
            br = blind_map.get(r["model"], {})
            pm_mean = _fmt_params_k(r["mean_n_params"])
            pm_med = _fmt_params_k(r["median_n_params"])
            pm_str = f"{pm_mean} / {pm_med}" if pm_mean != "--" else "--"
            body.append([
                _latex_escape(r["model"]),
                _fmt_float(r["mns_cal"], 4),
                _fmt_float(br.get("mns_cal"), 4),
                _fmt_pct(r["acc"], 2, latex=True),
                _fmt_float(r["auc"], 4),
                _fmt_float(r["logloss_cal"], 4),
                _fmt_float(r["ece_cal"], 4),
                _fmt_float(r["mean_rank"], 2),
                _fmt_float(r["median_fit_s"], 1),
                pm_str,
            ])
        p = out_dir / "main_tabarena.tex"
        p.write_text(_build_tabular("lrrrrrrrrr", header, body), encoding="utf-8")
        written.append(str(p))

    # 2. main_grinsztajn.tex
    if summary["grinsztajn"]["available"]:
        u17_rows = summary["grinsztajn"]["unique17"]["rows"]
        a23_map = {r["model"]: r for r in summary["grinsztajn"]["all23"]["rows"]}
        header = [
            "Model",
            "Acc U17",
            "Acc All-23",
            "AUC",
            "LL",
            "ECE",
            "Rank",
            "Fit (s)",
            "Params (mean/med)",
        ]
        body = []
        for r in u17_rows:
            ar = a23_map.get(r["model"], {})
            pm_mean = _fmt_params_k(r["mean_n_params"])
            pm_med = _fmt_params_k(r["median_n_params"])
            pm_str = f"{pm_mean} / {pm_med}" if pm_mean != "--" else "--"
            body.append([
                _latex_escape(r["model"]),
                _fmt_pct(r["acc"], 2, latex=True),
                _fmt_pct(ar.get("acc"), 2, latex=True),
                _fmt_float(r["auc"], 4),
                _fmt_float(r["logloss_cal"], 4),
                _fmt_float(r["ece_cal"], 4),
                _fmt_float(r["mean_rank"], 2),
                _fmt_float(r["median_fit_s"], 1),
                pm_str,
            ])
        p = out_dir / "main_grinsztajn.tex"
        p.write_text(_build_tabular("lrrrrrrrr", header, body), encoding="utf-8")
        written.append(str(p))

    # 3. confirmatory.tex
    if summary["confirmatory"]["n_available"] > 0:
        header = ["ID", "Suite", "Comparison", "$N$", "Mean diff", "95\\% CI", "W/T/L", "$p_{\\mathrm{raw}}$", "$p_{\\mathrm{Holm}}$", "Sig."]
        body = []
        for c in summary["confirmatory"]["comparisons"]:
            if not c["available"]:
                body.append([c["id"], _latex_escape(c["suite"]), _latex_escape(f"{c['arm_a']} vs {c['arm_b']}"), "0", "--", "--", "--", "--", "--", "--"])
                continue
            is_acc = c["metric"] == "acc"
            mean_s = _fmt_pct(c["mean_diff"], 2, signed=True, latex=True) if is_acc else _fmt_float(c["mean_diff"], 4, signed=True)
            ci_s = (
                f"[{_fmt_pct(c['ci95_lo'], 2, signed=True, latex=True)}, {_fmt_pct(c['ci95_hi'], 2, signed=True, latex=True)}]"
                if is_acc
                else f"[{_fmt_float(c['ci95_lo'], 4, signed=True)}, {_fmt_float(c['ci95_hi'], 4, signed=True)}]"
            )
            wtl = c["wtl"]
            body.append([
                c["id"],
                _latex_escape(c["suite"]),
                _latex_escape(f"{c['arm_a']} vs {c['arm_b']}"),
                str(c["n_datasets"]),
                mean_s,
                ci_s,
                f"{wtl['wins']}/{wtl['ties']}/{wtl['losses']}",
                _fmt_p_sig(c["p_raw"], 3, latex=True),
                _fmt_p_sig(c["p_holm"], 3, latex=True),
                "Yes" if c["significant"] else "No",
            ])
        p = out_dir / "confirmatory.tex"
        p.write_text(_build_tabular("lllrrrcrrl", header, body), encoding="utf-8")
        written.append(str(p))

    # 4. distractor.tex
    if summary["distractor"].get("available"):
        dist = summary["distractor"]
        ratios = dist["ratios"]
        header = (
            ["Model"]
            + [f"$r={r}$ MNS" for r in ratios]
            + ["$\\Delta_{3-0}$", "Real zeroed ($r=3$)", "Dist. zeroed ($r=3$)"]
        )
        body = []
        for m, st in dist["per_arm"].items():
            row = [_latex_escape(m)]
            for r in ratios:
                row.append(_fmt_float(st["by_ratio"][str(r)]["mean_mns"], 4))
            chg = st["changes"].get("r3_minus_r0", {}).get("mean_change", float("nan"))
            row.append(_fmt_float(chg, 4, signed=True))
            if m in dist["gate_zeroing"] and "3" in dist["gate_zeroing"][m]:
                zb = dist["gate_zeroing"][m]["3"]
                row.append(_fmt_pct(zb["mean_real_zeroed_share"], 2, latex=True))
                row.append(_fmt_pct(zb["mean_distractor_zeroed_share"], 2, latex=True))
            else:
                row.append("--")
                row.append("--")
            body.append(row)
        p = out_dir / "distractor.tex"
        col_spec = "l" + "r" * (len(ratios) + 3)
        p.write_text(_build_tabular(col_spec, header, body), encoding="utf-8")
        written.append(str(p))

    # 5. reproduction.tex
    repro = summary["reproduction"]
    if any(repro[k].get("available") for k in ("run6a_vs_run5_md", "run6a_vs_run5_raw", "run6b_vs_run4_raw")):
        header = [
            "Model",
            "6a vs R5 MD (max / mean)",
            "6a vs R5 raw (max / mean)",
            "6b vs R4 raw (max / mean)",
            "Flags ($>0.002$)",
        ]
        body = []
        for m in REPRO_MODELS:
            cells = [_latex_escape(m)]
            total_flags = 0
            for rk in ("run6a_vs_run5_md", "run6a_vs_run5_raw", "run6b_vs_run4_raw"):
                blk = repro[rk]
                if blk.get("available"):
                    st = blk["models"][m]
                    if st["n_matched"] > 0:
                        cells.append(f"{_fmt_float(st['max_abs_dev'], 4)} / {_fmt_float(st['mean_abs_dev'], 4)}")
                    else:
                        cells.append("--")
                    total_flags += int(st["n_flagged"])
                else:
                    cells.append("--")
            cells.append(str(total_flags))
            body.append(cells)
        p = out_dir / "reproduction.tex"
        p.write_text(_build_tabular("lrrrr", header, body), encoding="utf-8")
        written.append(str(p))

    # 6. perdataset_tabarena.tex
    if tab_agg is not None and tab_agg["display_models"]:
        models = tab_agg["display_models"]
        header = ["Dataset"] + [_latex_escape(m) for m in models]
        body = []
        for tid in tab_agg["task_ids"]:
            meta = tab_agg["task_meta"][tid]
            dlabel = EXPECTED_TO_MD_SHORT.get(meta["expected_name"], meta["expected_name"])
            if meta["grinsztajn_overlap"]:
                dlabel += "*"
            row = [_latex_escape(dlabel)]
            for m in models:
                val = tab_agg["per_dataset"].get(tid, {}).get(m, {}).get("mns_cal", float("nan"))
                row.append(_fmt_float(val, 4))
            body.append(row)
        mean_idx = len(body)
        mean_row = ["Mean (All-26)"]
        all26_map = {r["model"]: r["mns_cal"] for r in summary["tabarena26"]["all26"]["rows"]}
        for m in models:
            mean_row.append(_fmt_float(all26_map.get(m, float("nan")), 4))
        body.append(mean_row)
        p = out_dir / "perdataset_tabarena.tex"
        p.write_text(
            _build_tabular("l" + "r" * len(models), header, body, extra_midrules={mean_idx}),
            encoding="utf-8",
        )
        written.append(str(p))

    # 7. perdataset_grinsztajn.tex
    if grin_agg is not None and grin_agg["display_models"]:
        models = grin_agg["display_models"]
        header = ["Dataset (Suite)"] + [_latex_escape(m) for m in models]
        body = []
        for tkey in grin_agg["task_keys"]:
            meta = grin_agg["task_meta"][tkey]
            star = "*" if meta["flagged_leakage_or_drift"] else ""
            dlabel = f"{meta['dataset_name']}{star} ({meta['suite_id']})"
            row = [_latex_escape(dlabel)]
            for m in models:
                val = grin_agg["per_task"].get(tkey, {}).get(m, {}).get("acc", float("nan"))
                row.append(_fmt_pct(val, 2, latex=True))
            body.append(row)
        mean_idx = len(body)
        u17_map = {r["model"]: r["acc"] for r in summary["grinsztajn"]["unique17"]["rows"]}
        a23_map = {r["model"]: r["acc"] for r in summary["grinsztajn"]["all23"]["rows"]}
        body.append(["Mean (Unique-17)"] + [_fmt_pct(u17_map.get(m, float("nan")), 2, latex=True) for m in models])
        body.append(["Mean (All-23)"] + [_fmt_pct(a23_map.get(m, float("nan")), 2, latex=True) for m in models])
        p = out_dir / "perdataset_grinsztajn.tex"
        p.write_text(
            _build_tabular("l" + "r" * len(models), header, body, extra_midrules={mean_idx}),
            encoding="utf-8",
        )
        written.append(str(p))

    return written


# ---------------------------------------------------------------------------
# Vector PDF figures (single-column width ~3.3 in, colorblind-safe, no titles)
# ---------------------------------------------------------------------------

# Okabe-Ito colorblind-safe palette
OKABE_ITO: dict[str, tuple[str, str, str]] = {
    "GateTabM": ("#0072B2", "o", "-"),
    "GateTabM-NoGate": ("#D55E00", "s", "--"),
    "TabM-mini": ("#009E73", "^", "-."),
    "TabM-mini-PM": ("#CC79A7", "D", ":"),
    "LightGBM": ("#E69F00", "v", "-"),
    "XGBoost": ("#56B4E9", "P", "--"),
}


def write_figures(
    summary: dict[str, Any],
    tab_agg: dict[str, Any] | None,
    out_dir: Path,
) -> list[str]:
    out_dir.mkdir(parents=True, exist_ok=True)
    written: list[str] = []

    plt.rcParams.update({
        "font.size": 8,
        "axes.labelsize": 8,
        "xtick.labelsize": 7,
        "ytick.labelsize": 7,
        "legend.fontsize": 6.5,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    })

    # Figure 1: distractor.pdf
    if summary["distractor"].get("available"):
        dist = summary["distractor"]
        ratios = dist["ratios"]
        fig, ax = plt.subplots(figsize=(3.35, 2.45))
        for m in DISTRACTOR_CURVE_MODELS:
            if m not in dist["per_arm"]:
                continue
            color, marker, ls = OKABE_ITO.get(m, ("#000000", "o", "-"))
            xs, ys, los, his = [], [], [], []
            for r in ratios:
                st = dist["per_arm"][m]["by_ratio"].get(str(r), {})
                if _is_finite(st.get("mean_mns")):
                    xs.append(r)
                    ys.append(float(st["mean_mns"]))
                    los.append(float(st["ci95_lo"]) if _is_finite(st.get("ci95_lo")) else float(st["mean_mns"]))
                    his.append(float(st["ci95_hi"]) if _is_finite(st.get("ci95_hi")) else float(st["mean_mns"]))
            if not xs:
                continue
            ax.plot(xs, ys, label=m, color=color, marker=marker, linestyle=ls, linewidth=1.3, markersize=3.8)
            ax.fill_between(xs, los, his, color=color, alpha=0.14, linewidth=0)

        ax.set_xticks(ratios)
        ax.set_xlabel("Distractor-to-real feature ratio (multiple of raw $d$)")
        ax.set_ylabel("Calibrated MNS (unitless)")
        ax.grid(True, linestyle=":", linewidth=0.5, alpha=0.5)
        ax.legend(frameon=False, ncol=2, loc="best", handlelength=2.0, columnspacing=0.9)
        fig.tight_layout(pad=0.35)
        p = out_dir / "distractor.pdf"
        fig.savefig(p, format="pdf", bbox_inches="tight")
        plt.close(fig)
        written.append(str(p))

    # Figure 2: pm_scatter.pdf (per-dataset GateTabM vs TabM-mini-PM MNS, y=x line)
    if tab_agg is not None:
        xs_pm, ys_gt = [], []
        for tid in tab_agg["task_ids"]:
            x = _to_float_or_nan(tab_agg["per_dataset"].get(tid, {}).get("TabM-mini-PM", {}).get("mns_cal"))
            y = _to_float_or_nan(tab_agg["per_dataset"].get(tid, {}).get("GateTabM", {}).get("mns_cal"))
            if _is_finite(x) and _is_finite(y):
                xs_pm.append(x)
                ys_gt.append(y)
        if xs_pm:
            fig, ax = plt.subplots(figsize=(3.3, 3.0))
            lo = min(min(xs_pm), min(ys_gt))
            hi = max(max(xs_pm), max(ys_gt))
            span = max(hi - lo, 0.05)
            pad = 0.06 * span
            lim_lo, lim_hi = lo - pad, hi + pad
            ax.plot([lim_lo, lim_hi], [lim_lo, lim_hi], linestyle="--", color="#555555", linewidth=0.9, label="$y = x$")
            ax.scatter(
                xs_pm,
                ys_gt,
                s=22,
                color="#0072B2",
                edgecolors="white",
                linewidths=0.4,
                alpha=0.9,
                zorder=3,
                label=f"TabArena datasets ($n={len(xs_pm)}$)",
            )
            ax.set_xlim(lim_lo, lim_hi)
            ax.set_ylim(lim_lo, lim_hi)
            ax.set_aspect("equal", adjustable="box")
            ax.set_xlabel("TabM-mini-PM calibrated MNS (unitless)")
            ax.set_ylabel("GateTabM calibrated MNS (unitless)")
            ax.grid(True, linestyle=":", linewidth=0.5, alpha=0.5)
            ax.legend(frameon=False, loc="lower right")
            fig.tight_layout(pad=0.35)
            p = out_dir / "pm_scatter.pdf"
            fig.savefig(p, format="pdf", bbox_inches="tight")
            plt.close(fig)
            written.append(str(p))

    return written


# ---------------------------------------------------------------------------
# Main analysis orchestration & CLI
# ---------------------------------------------------------------------------


def run_analysis(
    run6a_path: Path | None,
    run6b_path: Path | None,
    run6c_path: Path | None,
    run7_path: Path | None,
    out_analysis_dir: Path,
    out_tables_dir: Path,
    out_figures_dir: Path,
    run4_raw_path: Path,
    run5_raw_path: Path,
    run5_md_path: Path,
    bootstrap_resamples: int = 10000,
    seed: int = 42,
) -> dict[str, Any]:
    recs_6a = recs_6b = recs_6c = recs_7 = None
    failures: dict[str, list[dict[str, Any]]] = {"run6a": [], "run6b": [], "run6c": [], "run7": []}
    inputs_meta: dict[str, dict[str, Any]] = {}

    for key, path, loader in (
        ("run6a", run6a_path, load_run6a),
        ("run6b", run6b_path, load_run6b),
        ("run6c", run6c_path, load_run6c),
        ("run7", run7_path, load_run7),
    ):
        if path is not None and path.exists():
            recs, fails = loader(path)
            failures[key] = fails
            inputs_meta[key] = {"loaded": True, "path": str(path), "n_records": len(recs)}
            if key == "run6a":
                recs_6a = recs
            elif key == "run6b":
                recs_6b = recs
            elif key == "run6c":
                recs_6c = recs
            elif key == "run7":
                recs_7 = recs
        else:
            reason = "not provided" if path is None else f"file not found: {path}"
            print(f"[analyze_runs] Skipping {key}: {reason}")
            inputs_meta[key] = {"loaded": False, "path": str(path) if path else None, "n_records": 0, "reason": reason}

    # Aggregations
    tab_agg = aggregate_tabarena(recs_6a, recs_7) if (recs_6a is not None or recs_7 is not None) else None
    grin_agg = aggregate_grinsztajn(recs_6b) if recs_6b is not None else None
    dist_agg = aggregate_distractor(recs_6c) if recs_6c is not None else None

    # Main tables
    if tab_agg is not None:
        blind_ids = [tid for tid in tab_agg["task_ids"] if not tab_agg["task_meta"][tid]["grinsztajn_overlap"]]
        tabarena_section = {
            "available": True,
            "all26": compute_suite_table(tab_agg["task_ids"], tab_agg["per_dataset"], tab_agg["display_models"], "mns_cal"),
            "blind25": compute_suite_table(blind_ids, tab_agg["per_dataset"], tab_agg["display_models"], "mns_cal"),
            "per_dataset": {
                tab_agg["task_meta"][tid]["expected_name"]: {
                    m: tab_agg["per_dataset"][tid][m]
                    for m in tab_agg["display_models"]
                    if m in tab_agg["per_dataset"].get(tid, {})
                }
                for tid in tab_agg["task_ids"]
            },
        }
    else:
        tabarena_section = {"available": False}

    if grin_agg is not None:
        grinsztajn_section = {
            "available": True,
            "unique17": compute_suite_table(
                grin_agg["clean_clusters"], grin_agg["per_cluster_u17"], grin_agg["display_models"], "acc"
            ),
            "all23": compute_suite_table(
                grin_agg["task_keys"], grin_agg["per_task"], grin_agg["display_models"], "acc"
            ),
            "per_cluster_u17": {
                c: {
                    m: grin_agg["per_cluster_u17"][c][m]
                    for m in grin_agg["display_models"]
                    if m in grin_agg["per_cluster_u17"].get(c, {})
                }
                for c in grin_agg["clean_clusters"]
            },
            "per_task_all23": {
                f"{grin_agg['task_meta'][tk]['dataset_name']} ({tk[0]})": {
                    m: grin_agg["per_task"][tk][m]
                    for m in grin_agg["display_models"]
                    if m in grin_agg["per_task"].get(tk, {})
                }
                for tk in grin_agg["task_keys"]
            },
        }
    else:
        grinsztajn_section = {"available": False}

    # Confirmatory C1-C6 (note: C1/C3 require Run 6a neural arms, not Run 7 alone)
    tab_agg_6a_only = aggregate_tabarena(recs_6a, None) if recs_6a is not None else None
    confirmatory = compute_confirmatory(
        tab_agg_6a_only, grin_agg, dist_agg, n_resamples=bootstrap_resamples, seed=seed
    )
    non_inferiority = compute_non_inferiority(
        tab_agg_6a_only, grin_agg, n_resamples=bootstrap_resamples, seed=seed
    )
    seed_variability = compute_seed_variability(tab_agg_6a_only, grin_agg)
    reproduction = compute_reproduction_checks(
        tab_agg_6a_only, grin_agg, run5_md_path=run5_md_path, run5_raw_path=run5_raw_path, run4_raw_path=run4_raw_path
    )
    distractor_section = (
        {"available": True, **compute_distractor_descriptives(dist_agg, n_resamples=bootstrap_resamples, seed=seed)}
        if dist_agg is not None
        else {"available": False}
    )

    gate_behaviour = {
        "run6a": (
            {
                "available": True,
                **compute_gate_behaviour_for_records(
                    recs_6a,
                    unit_key_fn=lambda r: int(r["task_id"]),
                    unit_label_fn=lambda r: str(r.get("expected_name") or r.get("dataset_name")),
                    sort_key_fn=lambda tid: (TABARENA_TASK_ORDER.get(tid, 999), tid),
                ),
            }
            if recs_6a is not None
            else {"available": False}
        ),
        "run6b": (
            {
                "available": True,
                **compute_gate_behaviour_for_records(
                    recs_6b,
                    unit_key_fn=lambda r: (int(r["suite_id"]), int(r["task_id"])),
                    unit_label_fn=lambda r: f"{r['dataset_name']} ({r['suite_id']})",
                    sort_key_fn=lambda tk: (0 if tk[0] == 337 else 1, tk[0], tk[1]),
                ),
            }
            if recs_6b is not None
            else {"available": False}
        ),
    }

    param_audit = compute_param_matching_audit(recs_6a, recs_6b, recs_6c)
    exploratory = {
        "run5_high_zero_six_datasets": compute_exploratory_high_zero(tab_agg_6a_only),
    }

    summary: dict[str, Any] = {
        "metadata": {
            "inputs": inputs_meta,
            "bootstrap_resamples": bootstrap_resamples,
            "bootstrap_seed": seed,
            "holm_family_size": CONFIRMATORY_FAMILY_SIZE,
            "seed_variability_sd_ddof": 1,
            "jaccard_empty_sets_value": 1.0,
            "reproduction_flag_threshold": REPRO_FLAG_THRESHOLD,
        },
        "failed_or_skipped_cells": failures,
        "tabarena26": tabarena_section,
        "grinsztajn": grinsztajn_section,
        "confirmatory": confirmatory,
        "non_inferiority": non_inferiority,
        "seed_variability": seed_variability,
        "reproduction": reproduction,
        "distractor": distractor_section,
        "gate_behaviour": gate_behaviour,
        "param_matching_audit": param_audit,
        "exploratory": exploratory,
    }

    # Write outputs
    out_analysis_dir.mkdir(parents=True, exist_ok=True)
    json_path = out_analysis_dir / "summary.json"
    json_path.write_text(
        json.dumps(_sanitize_json(summary), indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )

    md_path = out_analysis_dir / "summary.md"
    write_summary_md(summary, md_path)

    tex_files = write_latex_tables(summary, tab_agg, grin_agg, out_tables_dir)
    fig_files = write_figures(summary, tab_agg_6a_only, out_figures_dir)

    print(f"[analyze_runs] Wrote {json_path}, {md_path}, {len(tex_files)} LaTeX tables, {len(fig_files)} figures.")
    return summary


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Analyze Run 6 and Run 7 JSONL outputs per docs/run6_preregistration.md.")
    p.add_argument("--run6a", type=Path, default=None, help="Path to Run 6a (TabArena-26) JSONL.")
    p.add_argument("--run6b", type=Path, default=None, help="Path to Run 6b (Grinsztajn-23) JSONL.")
    p.add_argument("--run6c", type=Path, default=None, help="Path to Run 6c (Distractor) JSONL.")
    p.add_argument("--run7", type=Path, default=None, help="Path to Run 7 (Modern Baselines) JSONL.")
    p.add_argument("--out-analysis-dir", type=Path, default=ROOT / "results/analysis", help="Output dir for summary.json and summary.md.")
    p.add_argument("--out-tables-dir", type=Path, default=ROOT / "paper/tables", help="Output dir for LaTeX booktabs tables.")
    p.add_argument("--out-figures-dir", type=Path, default=ROOT / "paper/figures", help="Output dir for vector PDF figures.")
    p.add_argument("--run4-raw", type=Path, default=ROOT / "results/raw/run4_grinsztajn_v05_bossfight.jsonl")
    p.add_argument("--run5-raw", type=Path, default=ROOT / "results/raw/run5_tabarena26_v05_blind_tasks11-26.jsonl")
    p.add_argument("--run5-md", type=Path, default=ROOT / "results/kaggle_v05_tabarena26_blind.md")
    p.add_argument("--bootstrap-resamples", type=int, default=10000)
    p.add_argument("--seed", type=int, default=42)
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    run_analysis(
        run6a_path=args.run6a,
        run6b_path=args.run6b,
        run6c_path=args.run6c,
        run7_path=args.run7,
        out_analysis_dir=args.out_analysis_dir,
        out_tables_dir=args.out_tables_dir,
        out_figures_dir=args.out_figures_dir,
        run4_raw_path=args.run4_raw,
        run5_raw_path=args.run5_raw,
        run5_md_path=args.run5_md,
        bootstrap_resamples=args.bootstrap_resamples,
        seed=args.seed,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
