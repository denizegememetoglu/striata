"""Shared notebook-builder helpers and inlined Run 6 runner code.

Used by:
  - scripts/build_run6_tabarena_notebook.py   (Notebook 6a: TabArena-26 controls)
  - scripts/build_run6_grinsztajn_notebook.py (Notebook 6b: Grinsztajn-23 controls)
  - scripts/build_run6_distractor_notebook.py (Notebook 6c: Distractor injection)

Leaves existing Run 4/5 builders untouched while reusing their exact data loading,
splitting, metric, and GBDT/neural evaluation logic.
"""

from __future__ import annotations

import ast
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

MODEL_SOURCE_FILES = [
    ("preprocessing.py", "src/neuro_decision/models/preprocessing.py"),
    ("eval_utils.py", "src/neuro_decision/eval_utils.py"),
    ("krf.py", "src/neuro_decision/models/krf.py"),
    ("gate_tabm.py", "src/neuro_decision/models/gate_tabm.py"),
    ("tabm_mini.py", "src/neuro_decision/models/tabm_mini.py"),
]


def strip_local_and_future_imports(src: str) -> str:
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


def make_cell(cell_type: str, text: str) -> dict:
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


def load_core_sources_and_hashes() -> tuple[str, dict[str, str]]:
    """Load and concatenate the frozen model sources and compute exact SHA256 hashes."""
    stripped: dict[str, str] = {}
    hashes: dict[str, str] = {}
    for label, rel_path in MODEL_SOURCE_FILES:
        raw_text = (ROOT / rel_path).read_text()
        clean_text = strip_local_and_future_imports(raw_text)
        stripped[label] = clean_text
        hashes[label] = hashlib.sha256(clean_text.encode("utf-8")).hexdigest()

    sep = lambda title: f"\n\n# {'=' * 76}\n# {title}\n# {'=' * 76}\n\n"
    core_code = (
        "from __future__ import annotations\n\n"
        + stripped["preprocessing.py"]
        + sep("Shared Evaluation, Temperature Scaling & Statistical Inference (eval_utils.py)")
        + stripped["eval_utils.py"]
        + sep("Composable Confidence-Gated KRF Corrector (krf.py)")
        + stripped["krf.py"]
        + sep("Frozen GateTabM v0.5 PyTorch Classifier (gate_tabm.py)")
        + stripped["gate_tabm.py"]
        + sep("Faithful Vanilla TabM-mini Baseline (tabm_mini.py)")
        + stripped["tabm_mini.py"]
    )
    hashes["inlined_core_combined"] = hashlib.sha256(core_code.encode("utf-8")).hexdigest()
    return core_code, hashes


def build_setup_cell(run_label: str, hashes: dict[str, str]) -> str:
    """First code cell: preflight, library versions, GPU info, and frozen-model SHA256."""
    hashes_json = json.dumps(hashes, indent=2)
    return f"""# Fail-fast GPU & dependency preflight + frozen model source provenance ({run_label})
import importlib.util
import os
import platform
import subprocess
import sys
import warnings

warnings.filterwarnings("ignore", category=UserWarning)

if importlib.util.find_spec("openml") is None:
    subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "openml"])

import gc
import hashlib
import json
import time
import traceback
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

REQUIRE_CUDA = os.environ.get("RUN6_ALLOW_CPU", "0") != "1"
if REQUIRE_CUDA and not torch.cuda.is_available():
    raise RuntimeError("CUDA GPU required for {run_label}, but torch.cuda.is_available() is False.")

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
assert hasattr(catboost, "CatBoostClassifier")
assert hasattr(lgb, "LGBMClassifier") and hasattr(lgb, "early_stopping")
assert hasattr(xgboost, "XGBClassifier")

MODEL_SOURCE_SHA256 = {hashes_json}

print(f"=== {run_label} Preflight ===")
print(
    f"Python {{platform.python_version()}} | PyTorch {{torch.__version__}} | "
    f"numpy {{np.__version__}} | pandas {{pd.__version__}} | scipy {{scipy.__version__}} | "
    f"sklearn {{sklearn.__version__}} | Device: {{DEVICE}}"
)
if DEVICE == "cuda":
    props = torch.cuda.get_device_properties(0)
    print(f"GPU: {{props.name}} ({{props.total_memory / 1e9:.1f}} GB VRAM)")
print(
    f"Libraries OK: openml={{openml.__version__}} | catboost={{catboost.__version__}} | "
    f"lightgbm={{lgb.__version__}} | xgboost={{xgboost.__version__}}"
)
print("Inlined model source SHA256:")
for _src_name, _src_hash in MODEL_SOURCE_SHA256.items():
    print(f"  {{_src_name:<24}} {{_src_hash}}")
"""


def build_shared_runner_cell() -> str:
    """Shared Run 6 runner cell: loaders, splits, PM search, distractors, and run_run6_fold."""
    return '''# Run 6 Shared Control-Experiment Harness (Arms A-D, Tree Baselines, PM Width Search, Distractors, Provenance)
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import log_loss as sk_log_loss
from sklearn.model_selection import StratifiedKFold, StratifiedShuffleSplit
from sklearn.preprocessing import LabelEncoder, OneHotEncoder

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


def _sync_cuda(device: str | None = None):
    dev = DEVICE if device is None else device
    if dev == "cuda" and torch.cuda.is_available():
        torch.cuda.synchronize()


def _reset_vram(device: str | None = None):
    dev = DEVICE if device is None else device
    if dev == "cuda" and torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()


def _peak_vram_mb(device: str | None = None) -> float:
    dev = DEVICE if device is None else device
    if dev == "cuda" and torch.cuda.is_available():
        return float(torch.cuda.max_memory_allocated() / 1e6)
    return 0.0


def format_eta(elapsed_s: float, done_count: int, total_remaining_from_start: int) -> str:
    if done_count <= 0:
        return "estimating..."
    rate = elapsed_s / float(done_count)
    rem = max(total_remaining_from_start - done_count, 0)
    eta_s = rate * rem
    h, rem_s = divmod(int(round(eta_s)), 3600)
    m, s = divmod(rem_s, 60)
    return f"{h:02d}:{m:02d}:{s:02d}"


def append_jsonl_record(out_path: Path, rec: dict) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("a") as fh:
        fh.write(json.dumps(rec) + "\\n")
        fh.flush()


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


def attach_mns(metrics, n_classes, prior_nll):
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


def load_tabarena_task_df(task_id: int):
    """Exact Run 5 OpenML loader for TabArena-26 (including date-string parsing)."""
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
    return dataset.name, X_df, y, aligned_cat_mask, cat_cols, num_cols, n_classes


def load_grinsztajn_task_df(task_id: int, max_rows: int = 20000):
    """Exact Run 4 OpenML loader & stratified 20k subsampler for Grinsztajn-23."""
    task = openml.tasks.get_task(task_id)
    dataset = task.get_dataset()
    X_df, y_ser, cat_mask, attr_names = dataset.get_data(
        target=dataset.default_target_attribute, dataset_format="dataframe"
    )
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
    X_df, y = stratified_subsample(X_df, y, max_rows=max_rows, seed=42)
    y = LabelEncoder().fit_transform(y)

    clean_cols = [f"f{i}" for i in range(X_df.shape[1])]
    X_df = X_df.copy()
    X_df.columns = clean_cols
    cat_cols = [c for c, is_cat in zip(clean_cols, aligned_cat_mask) if is_cat]
    num_cols = [c for c, is_cat in zip(clean_cols, aligned_cat_mask) if not is_cat]
    n_classes = int(len(np.unique(y)))
    return dataset.name, X_df, y, aligned_cat_mask, cat_cols, num_cols, n_classes


def select_tabm_pm_hidden_dim(
    target_params: int,
    d_cont: int,
    d_compact: int,
    n_bins: int,
    n_classes: int,
    k_members: int = 32,
    n_layers: int = 3,
    use_plr: bool = True,
    max_over_frac: float = 0.05,
    min_h: int = 1,
    max_h: int = 4096,
) -> tuple[int, int]:
    """Integer search for TabM-mini hidden_dim matching target_params without exceeding +max_over_frac.

    Builds temporary CPU `_VanillaTabMMiniModule` objects, counts with the shared
    `count_trainable_params` helper, and discards immediately (zero throwaway fits).
    """
    feat_emb = 4 if d_cont > 80 else (8 if d_cont > 25 else 16)
    n_freq = (4 if d_cont > 80 else 8) if use_plr else 0
    cache: dict[int, int] = {}

    def _count_h(h: int) -> int:
        if h not in cache:
            with torch.random.fork_rng(devices=[]):
                mod = _VanillaTabMMiniModule(
                    d_cont=d_cont,
                    d_compact=d_compact,
                    n_bins=n_bins,
                    n_classes=n_classes,
                    feat_emb=feat_emb,
                    n_freq=n_freq,
                    k_members=k_members,
                    hidden_dim=int(h),
                    n_layers=n_layers,
                )
                cache[h] = int(count_trainable_params(mod))
                del mod
        return cache[h]

    cap_params = target_params * (1.0 + float(max_over_frac))
    p_min = _count_h(min_h)
    if p_min >= target_params:
        return int(min_h), int(p_min)

    hi = max(min_h + 1, 64)
    while _count_h(hi) < target_params and hi < max_h:
        hi = min(hi * 2, max_h)

    lo = min_h
    r_hi = hi
    while lo < r_hi:
        mid = (lo + r_hi + 1) // 2
        if _count_h(mid) <= target_params:
            lo = mid
        else:
            r_hi = mid - 1

    candidates = [lo]
    if lo + 1 <= max_h:
        candidates.append(lo + 1)
    if lo - 1 >= min_h:
        candidates.append(lo - 1)

    valid = [(h, _count_h(h)) for h in sorted(set(candidates)) if _count_h(h) <= cap_params]
    if valid:
        best_h, best_p = min(valid, key=lambda hp: (abs(hp[1] - target_params), hp[1], hp[0]))
        return int(best_h), int(best_p)
    return int(lo), int(_count_h(lo))


def build_distractor_pool(
    X_df: pd.DataFrame,
    aligned_cat_mask: list[bool],
    task_id: int,
    max_ratio: float = 3.0,
) -> tuple[list[pd.Series], list[bool], list[int]]:
    """Pre-generate row-permuted distractor columns so smaller ratios are prefixes of larger ratios."""
    d = X_df.shape[1]
    n_rows = len(X_df)
    max_k = int(round(max_ratio * d))
    rng = np.random.default_rng(10_000 + int(task_id))
    src_indices = rng.integers(0, d, size=max_k)
    series_list: list[pd.Series] = []
    cat_flags: list[bool] = []
    src_list: list[int] = []
    for j in range(max_k):
        src_i = int(src_indices[j])
        perm = rng.permutation(n_rows)
        col_perm = X_df.iloc[:, src_i].iloc[perm].reset_index(drop=True)
        series_list.append(col_perm)
        cat_flags.append(bool(aligned_cat_mask[src_i]))
        src_list.append(src_i)
    return series_list, cat_flags, src_list


def apply_distractor_ratio(
    X_df: pd.DataFrame,
    aligned_cat_mask: list[bool],
    distractor_pool: tuple[list[pd.Series], list[bool], list[int]],
    ratio: int | float,
):
    """Append round(ratio * d) prefix distractors keeping exact source dtypes & categorical flags."""
    d = X_df.shape[1]
    n_dist = int(round(float(ratio) * d))
    base_df = X_df.reset_index(drop=True)
    if n_dist <= 0:
        aug_df = base_df.copy()
        aug_cat_mask = list(aligned_cat_mask)
    else:
        series_list, cat_flags, _ = distractor_pool
        if n_dist > len(series_list):
            raise ValueError(f"Requested {n_dist} distractors > pool size {len(series_list)}.")
        dist_dict = {f"f{d + j}": series_list[j] for j in range(n_dist)}
        dist_df = pd.DataFrame(dist_dict)
        aug_df = pd.concat([base_df, dist_df], axis=1)
        aug_cat_mask = list(aligned_cat_mask) + list(cat_flags[:n_dist])
    cols = list(aug_df.columns)
    cat_cols = [c for c, is_cat in zip(cols, aug_cat_mask) if is_cat]
    num_cols = [c for c, is_cat in zip(cols, aug_cat_mask) if not is_cat]
    return aug_df, aug_cat_mask, cat_cols, num_cols, d, n_dist


def augment_provenance_for_distractors(prov: dict, n_real_raw: int) -> dict:
    """Attach real vs distractor zeroed raw-feature counts to a gate provenance dict."""
    out = dict(prov)
    n_raw = int(out["n_raw_features"])
    n_dist = max(n_raw - int(n_real_raw), 0)
    fully_zeroed = [int(i) for i in out["fully_zeroed_raw_indices"]]
    real_zeroed = [i for i in fully_zeroed if i < n_real_raw]
    dist_zeroed = [i for i in fully_zeroed if i >= n_real_raw]
    out["n_real_raw_features"] = int(n_real_raw)
    out["n_distractor_raw_features"] = int(n_dist)
    out["n_real_raw_features_fully_zeroed"] = int(len(real_zeroed))
    out["n_distractor_raw_features_fully_zeroed"] = int(len(dist_zeroed))
    out["real_raw_fully_zeroed_indices"] = real_zeroed
    out["distractor_raw_fully_zeroed_indices"] = dist_zeroed
    return out


def _err_entry(exc: Exception) -> dict:
    return {
        "status": "error",
        "error_type": type(exc).__name__,
        "error": str(exc),
    }


def _to_plain_diag(d: dict) -> dict:
    out = {}
    for k, v in d.items():
        if isinstance(v, (np.integer, int)):
            out[k] = int(v)
        elif isinstance(v, (np.floating, float)):
            out[k] = float(v)
        elif isinstance(v, (np.bool_, bool)):
            out[k] = bool(v)
        else:
            out[k] = v
    return out


def run_run6_fold(
    X_tr_in,
    y_tr_in,
    X_val_in,
    y_val_in,
    X_te_df,
    y_te,
    cat_cols,
    num_cols,
    n_classes: int,
    seed: int = 0,
    include_trees: tuple[str, ...] | list[str] = ("catboost", "lightgbm", "xgboost", "rf"),
    n_threads: int = 4,
    n_real_raw_features: int | None = None,
    neural_epochs: int | None = None,
    neural_patience: int | None = None,
    device: str | None = None,
):
    """Run one (task, fold, repeat) with requested tree baselines + neural arms A, B, C, D.

    Every arm is error-isolated so a single failure is recorded as an error entry and the run continues.
    Arm A is fitted before Arm D so Arm D matches Arm A's trainable parameter count on the same fold.
    """
    if len(np.unique(y_tr_in)) < n_classes:
        raise ValueError(
            f"Inner train split lost class(es): got {len(np.unique(y_tr_in))}/{n_classes}."
        )

    dev = DEVICE if device is None else device
    tree_set = set(include_trees)

    counts_tr = np.bincount(y_tr_in, minlength=n_classes).astype(np.float64)
    prior_p = np.clip(counts_tr / max(counts_tr.sum(), 1.0), 1e-7, 1.0)
    prior_p /= prior_p.sum()
    prior_nll = float(
        sk_log_loss(y_te, np.tile(prior_p, (len(y_te), 1)), labels=np.arange(n_classes))
    )

    fold_out: dict[str, dict] = {}
    errors: dict[str, str] = {}

    # ---------------- Tree Baselines (identical to Run 4/5) ----------------
    if "catboost" in tree_set:
        try:
            from catboost import CatBoostClassifier

            t0 = time.perf_counter()
            X_tr_cb, X_val_cb, _ = prepare_native_catboost_dfs(
                X_tr_in, X_val_in, X_val_in.iloc[:0], cat_cols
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
            cb.fit(
                X_tr_cb,
                y_tr_in,
                cat_features=cat_cols if cat_cols else None,
                eval_set=(X_val_cb, y_val_in),
                early_stopping_rounds=100,
                use_best_model=True,
            )
            fit_s = time.perf_counter() - t0
            p_val_cb = align_proba_to_classes(cb.predict_proba(X_val_cb), cb.classes_, n_classes)

            t1 = time.perf_counter()
            _, _, X_te_cb = prepare_native_catboost_dfs(
                X_tr_in.iloc[:0], X_val_in.iloc[:0], X_te_df, cat_cols
            )
            p_te_cb = align_proba_to_classes(cb.predict_proba(X_te_cb), cb.classes_, n_classes)
            pred_s = time.perf_counter() - t1
            t_cb = fit_temperature_on_probs(y_val_in, p_val_cb)
            m_cb = attach_mns(evaluate_probabilities(y_te, p_te_cb, temp=t_cb), n_classes, prior_nll)
            m_cb.update({
                "status": "ok",
                "fit_s": float(fit_s),
                "pred_s": float(pred_s),
                "peak_vram_mb": 0.0,
                "best_iter": float(cb.get_best_iteration() or 0),
                "n_params": float("nan"),
            })
            fold_out["CatBoost (Native)"] = m_cb
        except Exception as exc:
            fold_out["CatBoost (Native)"] = _err_entry(exc)
            errors["CatBoost (Native)"] = f"{type(exc).__name__}: {exc}"
            print(f"  [WARN] CatBoost (Native) failed (seed={seed}): {exc}")

    if "lightgbm" in tree_set or "xgboost" in tree_set:
        tree_prep_ok = True
        tree_prep_exc = None
        X_tr_lgb = X_val_lgb = X_te_lgb = None
        prep_tree_tr_s = prep_tree_te_s = 0.0
        try:
            t_p_tr = time.perf_counter()
            X_tr_lgb, X_val_lgb, _ = prepare_native_tree_category_dfs(
                X_tr_in, X_val_in, X_val_in.iloc[:0], cat_cols
            )
            prep_tree_tr_s = time.perf_counter() - t_p_tr

            t_p_te = time.perf_counter()
            _, _, X_te_lgb = prepare_native_tree_category_dfs(
                X_tr_in, X_val_in.iloc[:0], X_te_df, cat_cols
            )
            prep_tree_te_s = time.perf_counter() - t_p_te
        except Exception as exc:
            tree_prep_ok = False
            tree_prep_exc = exc

        if "lightgbm" in tree_set:
            if not tree_prep_ok:
                fold_out["LightGBM (Native)"] = _err_entry(tree_prep_exc)
                errors["LightGBM (Native)"] = f"{type(tree_prep_exc).__name__}: {tree_prep_exc}"
            else:
                try:
                    import lightgbm as _lgb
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
                        callbacks=[_lgb.early_stopping(100, verbose=False)],
                    )
                    fit_s = (time.perf_counter() - t0) + prep_tree_tr_s
                    p_val_lgb = align_proba_to_classes(
                        lgbm.predict_proba(X_val_lgb), lgbm.classes_, n_classes
                    )
                    t1 = time.perf_counter()
                    p_te_lgb = align_proba_to_classes(
                        lgbm.predict_proba(X_te_lgb), lgbm.classes_, n_classes
                    )
                    pred_s = (time.perf_counter() - t1) + prep_tree_te_s
                    t_lgb = fit_temperature_on_probs(y_val_in, p_val_lgb)
                    m_lgb = attach_mns(
                        evaluate_probabilities(y_te, p_te_lgb, temp=t_lgb), n_classes, prior_nll
                    )
                    m_lgb.update({
                        "status": "ok",
                        "fit_s": float(fit_s),
                        "pred_s": float(pred_s),
                        "peak_vram_mb": 0.0,
                        "best_iter": float(lgbm.best_iteration_ or 2000),
                        "n_params": float("nan"),
                    })
                    fold_out["LightGBM (Native)"] = m_lgb
                except Exception as exc:
                    fold_out["LightGBM (Native)"] = _err_entry(exc)
                    errors["LightGBM (Native)"] = f"{type(exc).__name__}: {exc}"
                    print(f"  [WARN] LightGBM (Native) failed (seed={seed}): {exc}")

        if "xgboost" in tree_set:
            if not tree_prep_ok:
                fold_out["XGBoost (Native)"] = _err_entry(tree_prep_exc)
                errors["XGBoost (Native)"] = f"{type(tree_prep_exc).__name__}: {tree_prep_exc}"
            else:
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
                    xgb.fit(X_tr_lgb, y_tr_in, eval_set=[(X_val_lgb, y_val_in)], verbose=False)
                    fit_s = (time.perf_counter() - t0) + prep_tree_tr_s
                    p_val_xgb = align_proba_to_classes(
                        xgb.predict_proba(X_val_lgb), xgb.classes_, n_classes
                    )
                    t1 = time.perf_counter()
                    p_te_xgb = align_proba_to_classes(
                        xgb.predict_proba(X_te_lgb), xgb.classes_, n_classes
                    )
                    pred_s = (time.perf_counter() - t1) + prep_tree_te_s
                    t_xgb = fit_temperature_on_probs(y_val_in, p_val_xgb)
                    m_xgb = attach_mns(
                        evaluate_probabilities(y_te, p_te_xgb, temp=t_xgb), n_classes, prior_nll
                    )
                    m_xgb.update({
                        "status": "ok",
                        "fit_s": float(fit_s),
                        "pred_s": float(pred_s),
                        "peak_vram_mb": 0.0,
                        "best_iter": float(getattr(xgb, "best_iteration", 0)),
                        "n_params": float("nan"),
                    })
                    fold_out["XGBoost (Native)"] = m_xgb
                except Exception as exc:
                    fold_out["XGBoost (Native)"] = _err_entry(exc)
                    errors["XGBoost (Native)"] = f"{type(exc).__name__}: {exc}"
                    print(f"  [WARN] XGBoost (Native) failed (seed={seed}): {exc}")

    if "rf" in tree_set:
        try:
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
            m_rf.update({
                "status": "ok",
                "fit_s": float(fit_s),
                "pred_s": float(pred_s),
                "peak_vram_mb": 0.0,
                "n_params": float("nan"),
            })
            fold_out["RandomForest"] = m_rf
        except Exception as exc:
            fold_out["RandomForest"] = _err_entry(exc)
            errors["RandomForest"] = f"{type(exc).__name__}: {exc}"
            print(f"  [WARN] RandomForest failed (seed={seed}): {exc}")

    neural_extra_kwargs = {}
    if neural_epochs is not None:
        neural_extra_kwargs["epochs"] = int(neural_epochs)
    if neural_patience is not None:
        neural_extra_kwargs["patience"] = int(neural_patience)

    # ---------------- Arm A: Frozen GateTabM v0.5 (Trunk & +KRF) ----------------
    arm_a_n_params: int | None = None
    d_cont_a: int | None = None
    d_compact_a: int | None = None
    n_bins_a: int | None = None
    try:
        _reset_vram(dev)
        gt = GateTabMClassifier(use_krf=True, device=dev, seed=seed, **neural_extra_kwargs)
        _sync_cuda(dev)
        t0 = time.perf_counter()
        gt.fit(X_tr_in, y_tr_in, cat_cols=cat_cols, X_val=X_val_in, y_val=y_val_in)
        _sync_cuda(dev)
        fit_s = time.perf_counter() - t0

        val_b_gt = gt.predict_proba_bundle(X_val_in)
        _sync_cuda(dev)
        t1 = time.perf_counter()
        te_b_gt = gt.predict_proba_bundle(X_te_df)
        _sync_cuda(dev)
        pred_s = time.perf_counter() - t1
        vram_gt = _peak_vram_mb(dev)

        arm_a_n_params = int(count_trainable_params(gt.modules_[0]))
        d_cont_a = int(gt.preps_[0].d_cont_)
        d_compact_a = int(gt.preps_[0].d_compact_)
        n_bins_a = int(gt.capacities_[0]["n_bins"])

        gd = _to_plain_diag(gt.gate_diagnostics_)
        kd = _to_plain_diag(gt.krf_diagnostics_)
        prov = dict(gt.gate_provenance_)
        if n_real_raw_features is not None:
            prov = augment_provenance_for_distractors(prov, n_real_raw_features)

        shared_gt = {
            "status": "ok",
            "fit_s": float(fit_s),
            "pred_s": float(pred_s),
            "peak_vram_mb": float(vram_gt),
            "best_iter": float(gd.get("best_epoch", 0)),
            "d_eff": float(gd.get("d_total", 0)),
            "n_params": float(arm_a_n_params),
            "zero_gates": float(gd.get("n_zero_gates", 0)),
            "aspect_s": float(gd.get("aspect_s", 1.0)),
            "krf_alpha": float(kd.get("alpha", 0.0)),
            "gate_diagnostics": gd,
            "gate_provenance": prov,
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
                y_te,
                p_te_gt_kr,
                temp=gt.best_temp_,
                probs_cal=p_te_gt_kc,
                use_cal_for_preds=True,
            ),
            n_classes,
            prior_nll,
        )
        m_gt_krf.update(shared_gt)
        fold_out["GateTabM v0.5 + KRF"] = m_gt_krf
        del gt
    except Exception as exc:
        err = _err_entry(exc)
        fold_out["GateTabM v0.5 (Trunk)"] = dict(err)
        fold_out["GateTabM v0.5 + KRF"] = dict(err)
        errors["GateTabM v0.5"] = f"{type(exc).__name__}: {exc}"
        print(f"  [WARN] Arm A (GateTabM) failed (seed={seed}): {exc}")
    finally:
        gc.collect()
        if dev == "cuda" and torch.cuda.is_available():
            torch.cuda.empty_cache()

    # ---------------- Arm B: GateTabM-NoGate (use_mcp_gate=False) ----------------
    try:
        _reset_vram(dev)
        gt_ng = GateTabMClassifier(
            use_mcp_gate=False, use_krf=True, device=dev, seed=seed, **neural_extra_kwargs
        )
        _sync_cuda(dev)
        t0 = time.perf_counter()
        gt_ng.fit(X_tr_in, y_tr_in, cat_cols=cat_cols, X_val=X_val_in, y_val=y_val_in)
        _sync_cuda(dev)
        fit_s = time.perf_counter() - t0

        val_b_ng = gt_ng.predict_proba_bundle(X_val_in)
        _sync_cuda(dev)
        t1 = time.perf_counter()
        te_b_ng = gt_ng.predict_proba_bundle(X_te_df)
        _sync_cuda(dev)
        pred_s = time.perf_counter() - t1
        vram_ng = _peak_vram_mb(dev)

        arm_b_n_params = int(count_trainable_params(gt_ng.modules_[0]))
        gd_ng = _to_plain_diag(gt_ng.gate_diagnostics_)
        kd_ng = _to_plain_diag(gt_ng.krf_diagnostics_)
        prov_ng = dict(gt_ng.gate_provenance_)
        if n_real_raw_features is not None:
            prov_ng = augment_provenance_for_distractors(prov_ng, n_real_raw_features)

        shared_ng = {
            "status": "ok",
            "fit_s": float(fit_s),
            "pred_s": float(pred_s),
            "peak_vram_mb": float(vram_ng),
            "best_iter": float(gd_ng.get("best_epoch", 0)),
            "d_eff": float(gd_ng.get("d_total", 0)),
            "n_params": float(arm_b_n_params),
            "zero_gates": float(gd_ng.get("n_zero_gates", 0)),
            "aspect_s": float(gd_ng.get("aspect_s", 1.0)),
            "krf_alpha": float(kd_ng.get("alpha", 0.0)),
            "gate_diagnostics": gd_ng,
            "gate_provenance": prov_ng,
        }

        p_val_ng = align_proba_to_classes(val_b_ng["trunk_raw"], gt_ng.classes_, n_classes)
        p_te_ng = align_proba_to_classes(te_b_ng["trunk_raw"], gt_ng.classes_, n_classes)
        t_ng = fit_temperature_on_probs(y_val_in, p_val_ng)
        m_ng_trunk = attach_mns(evaluate_probabilities(y_te, p_te_ng, temp=t_ng), n_classes, prior_nll)
        m_ng_trunk.update(shared_ng)
        fold_out["GateTabM-NoGate (Trunk)"] = m_ng_trunk

        p_te_ng_kr = align_proba_to_classes(te_b_ng["krf_raw"], gt_ng.classes_, n_classes)
        p_te_ng_kc = align_proba_to_classes(te_b_ng["krf_cal"], gt_ng.classes_, n_classes)
        m_ng_krf = attach_mns(
            evaluate_probabilities(
                y_te,
                p_te_ng_kr,
                temp=gt_ng.best_temp_,
                probs_cal=p_te_ng_kc,
                use_cal_for_preds=True,
            ),
            n_classes,
            prior_nll,
        )
        m_ng_krf.update(shared_ng)
        fold_out["GateTabM-NoGate + KRF"] = m_ng_krf
        del gt_ng
    except Exception as exc:
        err = _err_entry(exc)
        fold_out["GateTabM-NoGate (Trunk)"] = dict(err)
        fold_out["GateTabM-NoGate + KRF"] = dict(err)
        errors["GateTabM-NoGate"] = f"{type(exc).__name__}: {exc}"
        print(f"  [WARN] Arm B (GateTabM-NoGate) failed (seed={seed}): {exc}")
    finally:
        gc.collect()
        if dev == "cuda" and torch.cuda.is_available():
            torch.cuda.empty_cache()

    # ---------------- Arm C: TabM-mini (defaults k=32, H=512, L=3) ----------------
    try:
        _reset_vram(dev)
        tabm = VanillaTabMMiniTorch(fit_krf=True, device=dev, seed=seed, **neural_extra_kwargs)
        _sync_cuda(dev)
        t0 = time.perf_counter()
        tabm.fit(X_tr_in, y_tr_in, cat_cols=cat_cols, X_val=X_val_in, y_val=y_val_in)
        _sync_cuda(dev)
        fit_s = time.perf_counter() - t0

        val_b_tm = tabm.predict_proba_bundle(X_val_in)
        _sync_cuda(dev)
        t1 = time.perf_counter()
        te_b_tm = tabm.predict_proba_bundle(X_te_df)
        _sync_cuda(dev)
        pred_s = time.perf_counter() - t1
        vram_tm = _peak_vram_mb(dev)

        arm_c_n_params = int(count_trainable_params(tabm.module_))
        p_val_tm = align_proba_to_classes(val_b_tm["trunk_raw"], tabm.classes_, n_classes)
        p_te_tm = align_proba_to_classes(te_b_tm["trunk_raw"], tabm.classes_, n_classes)
        t_tm = fit_temperature_on_probs(y_val_in, p_val_tm)
        m_tm = attach_mns(evaluate_probabilities(y_te, p_te_tm, temp=t_tm), n_classes, prior_nll)
        m_tm.update({
            "status": "ok",
            "fit_s": float(fit_s),
            "pred_s": float(pred_s),
            "peak_vram_mb": float(vram_tm),
            "best_iter": float(tabm.diagnostics_.get("best_epoch", 0)),
            "n_params": float(arm_c_n_params),
        })
        fold_out["TabM-mini"] = m_tm

        p_te_tm_kr = align_proba_to_classes(te_b_tm["krf_raw"], tabm.classes_, n_classes)
        p_te_tm_kc = align_proba_to_classes(te_b_tm["krf_cal"], tabm.classes_, n_classes)
        m_tm_krf = attach_mns(
            evaluate_probabilities(
                y_te,
                p_te_tm_kr,
                temp=tabm.best_temp_,
                probs_cal=p_te_tm_kc,
                use_cal_for_preds=True,
            ),
            n_classes,
            prior_nll,
        )
        m_tm_krf.update({
            "status": "ok",
            "fit_s": float(fit_s),
            "pred_s": float(pred_s),
            "peak_vram_mb": float(vram_tm),
            "best_iter": float(tabm.diagnostics_.get("best_epoch", 0)),
            "n_params": float(arm_c_n_params),
            "krf_alpha": float(tabm.krf_diagnostics_.get("alpha", 0.0)),
        })
        fold_out["TabM-mini + KRF"] = m_tm_krf
        del tabm
    except Exception as exc:
        err = _err_entry(exc)
        fold_out["TabM-mini"] = dict(err)
        fold_out["TabM-mini + KRF"] = dict(err)
        errors["TabM-mini"] = f"{type(exc).__name__}: {exc}"
        print(f"  [WARN] Arm C (TabM-mini) failed (seed={seed}): {exc}")
    finally:
        gc.collect()
        if dev == "cuda" and torch.cuda.is_available():
            torch.cuda.empty_cache()

    # ---------------- Arm D: TabM-mini-PM (parameter-matched to Arm A) ----------------
    hidden_dim_pm: int | None = None
    arm_d_n_params: int | None = None
    try:
        # Fallback parameter count only if Arm A failed above
        if arm_a_n_params is None or d_cont_a is None or d_compact_a is None or n_bins_a is None:
            n_tr_fb = len(X_tr_in)
            n_bins_a = select_n_bins(n_tr_fb, X_tr_in.shape[1])
            prep_fb = TargetAwareTypedPreprocessor(n_bins=n_bins_a, use_ple_t=True, seed=seed)
            rg_fb, _, comp_fb = prep_fb.fit_transform(X_tr_in, y_tr_in, cat_cols=cat_cols)
            d_cont_a, d_compact_a = int(rg_fb.shape[1]), int(comp_fb.shape[1])
            cap_fb = select_adaptive_capacity_v5(
                n_tr=n_tr_fb, d_cont=d_cont_a, d_compact=d_compact_a, n_bins=n_bins_a, use_plr=True
            )
            with torch.random.fork_rng(devices=[]):
                mod_fb = _GateTabMModule(
                    d_cont=d_cont_a,
                    d_compact=d_compact_a,
                    n_bins=int(cap_fb["n_bins"]),
                    n_classes=n_classes,
                    feat_emb=int(cap_fb["feat_emb"]),
                    n_members=int(cap_fb["n_members"]),
                    hidden_dim=int(cap_fb["hidden_dim"]),
                    n_layers=int(cap_fb["n_layers"]),
                    n_freq=int(cap_fb["n_freq"]),
                    dropout=float(cap_fb["dropout"]),
                    feat_dropout=float(cap_fb["feat_dropout"]),
                )
                arm_a_n_params = int(count_trainable_params(mod_fb))
                del mod_fb

        hidden_dim_pm, _ = select_tabm_pm_hidden_dim(
            target_params=arm_a_n_params,
            d_cont=d_cont_a,
            d_compact=d_compact_a,
            n_bins=n_bins_a,
            n_classes=n_classes,
            k_members=32,
            n_layers=3,
            use_plr=True,
            max_over_frac=0.05,
        )

        _reset_vram(dev)
        tabm_pm = VanillaTabMMiniTorch(
            k_members=32,
            hidden_dim=hidden_dim_pm,
            n_layers=3,
            fit_krf=True,
            device=dev,
            seed=seed,
            **neural_extra_kwargs,
        )
        _sync_cuda(dev)
        t0 = time.perf_counter()
        tabm_pm.fit(X_tr_in, y_tr_in, cat_cols=cat_cols, X_val=X_val_in, y_val=y_val_in)
        _sync_cuda(dev)
        fit_s = time.perf_counter() - t0

        val_b_pm = tabm_pm.predict_proba_bundle(X_val_in)
        _sync_cuda(dev)
        t1 = time.perf_counter()
        te_b_pm = tabm_pm.predict_proba_bundle(X_te_df)
        _sync_cuda(dev)
        pred_s = time.perf_counter() - t1
        vram_pm = _peak_vram_mb(dev)

        arm_d_n_params = int(count_trainable_params(tabm_pm.module_))
        pm_shared = {
            "status": "ok",
            "fit_s": float(fit_s),
            "pred_s": float(pred_s),
            "peak_vram_mb": float(vram_pm),
            "best_iter": float(tabm_pm.diagnostics_.get("best_epoch", 0)),
            "n_params": float(arm_d_n_params),
            "hidden_dim_pm": int(hidden_dim_pm),
            "arm_a_n_params": int(arm_a_n_params),
            "param_ratio_vs_arm_a": float(arm_d_n_params / max(arm_a_n_params, 1)),
        }

        p_val_pm = align_proba_to_classes(val_b_pm["trunk_raw"], tabm_pm.classes_, n_classes)
        p_te_pm = align_proba_to_classes(te_b_pm["trunk_raw"], tabm_pm.classes_, n_classes)
        t_pm = fit_temperature_on_probs(y_val_in, p_val_pm)
        m_pm = attach_mns(evaluate_probabilities(y_te, p_te_pm, temp=t_pm), n_classes, prior_nll)
        m_pm.update(pm_shared)
        fold_out["TabM-mini-PM"] = m_pm

        p_te_pm_kr = align_proba_to_classes(te_b_pm["krf_raw"], tabm_pm.classes_, n_classes)
        p_te_pm_kc = align_proba_to_classes(te_b_pm["krf_cal"], tabm_pm.classes_, n_classes)
        m_pm_krf = attach_mns(
            evaluate_probabilities(
                y_te,
                p_te_pm_kr,
                temp=tabm_pm.best_temp_,
                probs_cal=p_te_pm_kc,
                use_cal_for_preds=True,
            ),
            n_classes,
            prior_nll,
        )
        m_pm_krf.update(pm_shared)
        m_pm_krf["krf_alpha"] = float(tabm_pm.krf_diagnostics_.get("alpha", 0.0))
        fold_out["TabM-mini-PM + KRF"] = m_pm_krf
        del tabm_pm
    except Exception as exc:
        err = _err_entry(exc)
        fold_out["TabM-mini-PM"] = dict(err)
        fold_out["TabM-mini-PM + KRF"] = dict(err)
        errors["TabM-mini-PM"] = f"{type(exc).__name__}: {exc}"
        print(f"  [WARN] Arm D (TabM-mini-PM) failed (seed={seed}): {exc}")
    finally:
        gc.collect()
        if dev == "cuda" and torch.cuda.is_available():
            torch.cuda.empty_cache()

    fold_meta = {
        "arm_a_n_params": int(arm_a_n_params) if arm_a_n_params is not None else None,
        "hidden_dim_pm": int(hidden_dim_pm) if hidden_dim_pm is not None else None,
        "arm_d_n_params": int(arm_d_n_params) if arm_d_n_params is not None else None,
        "errors": errors,
    }
    return fold_out, fold_meta
'''


def compile_and_write_notebook(cells: list[dict], out_path: Path, tag: str) -> Path:
    """AST-parse and compile()-verify every code cell, then write valid nbformat v4 ipynb."""
    for i, c in enumerate(cells):
        if c["cell_type"] != "code":
            continue
        code = "".join(c["source"])
        cleaned = "\n".join(
            "" if ln.lstrip().startswith("!") else ln for ln in code.splitlines()
        )
        ast.parse(cleaned, filename=f"{tag}_cell_{i}.py")
        compile(cleaned, f"{tag}_cell_{i}.py", "exec")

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
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(nb, indent=1) + "\n")
    print(f"Built & compile()-verified {out_path} ({len(cells)} cells, {out_path.stat().st_size} bytes)")
    return out_path
