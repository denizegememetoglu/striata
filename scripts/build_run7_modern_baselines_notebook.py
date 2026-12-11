#!/usr/bin/env python3
"""Generate the self-contained Kaggle GPU Run 7 Modern Baselines notebook on TabArena-26.

Evaluates four canonical modern tabular baselines on the EXACT Run 5 TabArena-26
protocol (same 26 OpenML tasks, OpenML date-string parsing, 3 stratified outer folds,
shared 85/15 inner-train/validation split, seeds `seed=fold`, temperature scaling on
the shared validation split, and identical evaluation metrics inlined from
`src/neuro_decision/eval_utils.py`):

1. `TabPFNv2` (`tabpfn==10.3.0`, explicit `ModelVersion.V2` ungated checkpoint
   `tabpfn-v2-classifier-finetuned-zk73skhh.ckpt`, content-identical alias of
   `tabpfn-v2-classifier-v2_default.ckpt` from `Prior-Labs/TabPFN-v2-clf`).
2. `RealMLP-TD` (`pytabkit==1.8.0`, `RealMLP_TD_Classifier`, `n_cv=1, n_refit=0`,
   using the shared 15% validation split via `X_val`/`y_val`).
3. `TabM-mini (official)` (`tabm==0.0.3` + `rtdl-num-embeddings==0.0.12`, official
   `TabM.make(arch_type="tabm-mini", ...)` with QuantileTransformer(normal),
   PiecewiseLinearEmbeddings(version="B"), one-hot categoricals, AdamW, and official
   independent k-member cross-entropy training loop).
4. `TabICL` (`tabicl==2.2.1`, optional fail-soft, `TabICLClassifier`, default
   TabICLv2 checkpoint `tabicl-classifier-v2-20260212.ckpt` from `jingang/TabICL`).

Writes and flushes one JSONL record per `(task_id, fold)` to
`/kaggle/working/run7_modern_baselines.jsonl` with full resume support.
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
    eval_src = _strip_local_and_future_imports(
        (ROOT / "src/neuro_decision/eval_utils.py").read_text()
    )

    cell0_md = """# Run 7: Modern Tabular Baselines on TabArena-26 (Kaggle GPU)

Companion benchmark to **Run 5 (`tabarena26_v05_blind_kaggle.ipynb`)** reusing the **exact** 26 TabArena-v0.1 classification tasks, OpenML date-string parsing, 3 stratified outer folds (`StratifiedKFold(random_state=42)`), shared 85/15 inner-train/validation split (`split_inner_val(..., seed=fold + 101)`), seeds (`seed=fold`), temperature calibration (`DEFAULT_TEMP_GRID`), and evaluation metrics (`eval_utils.py` + TabArena MNS).

### Canonical Modern Baselines
1. **`TabPFNv2`** (`tabpfn==10.3.0`): `TabPFNClassifier.create_default_for_version(ModelVersion.V2, ...)` — loads the ungated TabPFN v2 checkpoint (`Prior-Labs/TabPFN-v2-clf`, `tabpfn-v2-classifier-finetuned-zk73skhh.ckpt`, content-identical alias of `tabpfn-v2-classifier-v2_default.ckpt`; Prior Labs License `priorlabs-1-1`, no HuggingFace login required). Fit strictly on 85% inner-train rows; temperature-calibrated on the shared 15% validation split. Respects v2 pretraining limits (`N <= 10,000`, `d <= 500`, `C <= 10`).
2. **`RealMLP-TD`** (`pytabkit==1.8.0`): `RealMLP_TD_Classifier(n_cv=1, n_refit=0)` — tuned defaults from Holzmüller et al. (NeurIPS 2024), explicitly passed the shared 15% validation split via `fit(..., X_val=X_val, y_val=y_val, cat_col_names=cat_cols)` and post-hoc temperature-calibrated on that same validation split.
3. **`TabM-mini (official)`** (`tabm==0.0.3` + `rtdl-num-embeddings==0.0.12`): Official Yandex Research `TabM.make(arch_type="tabm-mini", ...)` following `yandex-research/tabm/blob/main/example.ipynb` (median-imputed + `QuantileTransformer(output_distribution="normal")` numerics, `PiecewiseLinearEmbeddings(version="B", n_bins=48, d_embedding=16)`, one-hot encoded categoricals, AdamW `lr=2e-3, wd=3e-4`, `grad_clip=1.0`, independent `k=32` cross-entropy loss, validation NLL early stopping `patience=16`, and post-hoc temperature calibration).
4. **`TabICL`** (`tabicl==2.2.1`, optional fail-soft): `TabICLClassifier` — default TabICLv2 checkpoint (`jingang/TabICL/tabicl-classifier-v2-20260212.ckpt`, BSD-3-Clause, ungated). Fit strictly on 85% inner-train rows; temperature-calibrated on the shared 15% validation split.

Output is appended and flushed after **every `(task_id, fold)`** to `/kaggle/working/run7_modern_baselines.jsonl` with automatic resume on restart, using Run 5-compatible metric keys for direct merging on `(task_id, fold)`.
"""

    cell1_setup = """# Cell 1: Pinned Fail-Soft Package Installation & GPU Preflight
import importlib
import importlib.metadata
import importlib.util
import subprocess
import sys
import warnings

warnings.filterwarnings("ignore", category=UserWarning)

# Pinned package specs verified against PyPI (2026-12)
PINNED_SPECS = {
    "openml": ["openml"],
    "TabPFNv2": ["tabpfn==10.3.0"],
    "RealMLP-TD": ["pytabkit==1.8.0"],
    "TabM-mini (official)": ["tabm==0.0.3", "rtdl-num-embeddings==0.0.12"],
    "TabICL": ["tabicl==2.2.1"],
}

INSTALL_ERRORS = {}


def _pip_install_fail_soft(label, specs):
    cmd = [sys.executable, "-m", "pip", "install", "-q", *specs]
    print(f"[install] {label}: {' '.join(specs)}")
    proc = subprocess.run(cmd, capture_output=True, text=True)
    if proc.returncode != 0:
        msg = (proc.stderr or proc.stdout or f"exit code {proc.returncode}").strip()
        INSTALL_ERRORS[label] = msg[-600:]
        print(f"  [WARN] {label} install failed (fail-soft, continuing): {INSTALL_ERRORS[label]}")
        return False
    return True


if importlib.util.find_spec("openml") is None:
    if not _pip_install_fail_soft("openml", PINNED_SPECS["openml"]):
        raise RuntimeError(f"openml is required but failed to install: {INSTALL_ERRORS.get('openml')}")

for _label in ("TabPFNv2", "RealMLP-TD", "TabM-mini (official)", "TabICL"):
    _pip_install_fail_soft(_label, PINNED_SPECS[_label])

importlib.invalidate_caches()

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

REQUIRE_CUDA = True
if REQUIRE_CUDA and not torch.cuda.is_available():
    raise RuntimeError("CUDA GPU required for Run 7 TabArena-26 benchmark, but CUDA is unavailable.")

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
GPU_NAME = torch.cuda.get_device_name(0) if DEVICE == "cuda" else "cpu"

print(f"PyTorch {torch.__version__} | sklearn {sklearn.__version__} | pandas {pd.__version__} | Device: {DEVICE}")
if DEVICE == "cuda":
    props = torch.cuda.get_device_properties(0)
    print(f"GPU: {props.name} ({props.total_memory / 1e9:.1f} GB VRAM, cc={props.major}.{props.minor})")


def _pkg_ver(dist_name):
    try:
        return importlib.metadata.version(dist_name)
    except importlib.metadata.PackageNotFoundError:
        return None


LIBRARY_VERSIONS = {
    "python": sys.version.split()[0],
    "torch": torch.__version__,
    "numpy": np.__version__,
    "pandas": pd.__version__,
    "scipy": scipy.__version__,
    "scikit-learn": sklearn.__version__,
    "openml": getattr(openml, "__version__", _pkg_ver("openml")),
    "tabpfn": _pkg_ver("tabpfn"),
    "pytabkit": _pkg_ver("pytabkit"),
    "tabm": _pkg_ver("tabm"),
    "rtdl-num-embeddings": _pkg_ver("rtdl-num-embeddings"),
    "tabicl": _pkg_ver("tabicl"),
}
print("Library versions:", json.dumps(LIBRARY_VERSIONS, indent=2))
"""

    cell2_eval = (
        "from __future__ import annotations\n\n"
        "# ============================================================================\n"
        "# Shared Evaluation, Temperature Scaling & Statistical Inference (eval_utils.py)\n"
        "# ============================================================================\n\n"
        + eval_src
    )

    cell3_runner = """# Cell 3: Run 5 Data/Split Helpers + Canonical Modern Baselines Fold Runner
import gc
import importlib.metadata
import math
import random
import time
import traceback
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from sklearn.metrics import log_loss as sk_log_loss
from sklearn.model_selection import StratifiedKFold, StratifiedShuffleSplit
from sklearn.preprocessing import LabelEncoder, OrdinalEncoder, QuantileTransformer

MODEL_NAMES = [
    "TabPFNv2",
    "RealMLP-TD",
    "TabM-mini (official)",
    "TabICL",
]

# Official TabArena-v0.1 TabPFNv2-compatible 26 classification task IDs (Table B.2)
# Exact list and order from Run 5 (scripts/build_tabarena_notebook.py)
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

# Documented model pretraining / operational limits (verified from upstream source)
TABPFN_V2_MAX_SAMPLES = 10_000
TABPFN_V2_MAX_SAMPLES_CPU = 1_000
TABPFN_V2_MAX_FEATURES = 500
TABPFN_V2_MAX_CLASSES = 10
TABPFN_V2_CHECKPOINT = (
    "Prior-Labs/TabPFN-v2-clf/tabpfn-v2-classifier-finetuned-zk73skhh.ckpt "
    "(ModelVersion.V2; alias of tabpfn-v2-classifier-v2_default.ckpt)"
)

TABICL_MAX_SAMPLES = 100_000
TABICL_MAX_FEATURES = 2_000
TABICL_DEFAULT_CHECKPOINT = "jingang/TabICL/tabicl-classifier-v2-20260212.ckpt"


def _dist_version(dist_name):
    try:
        return importlib.metadata.version(dist_name)
    except importlib.metadata.PackageNotFoundError:
        return None


def _sync_cuda(device):
    if str(device).startswith("cuda") and torch.cuda.is_available():
        torch.cuda.synchronize()


def _reset_vram(device):
    if str(device).startswith("cuda") and torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()


def _peak_vram_mb(device):
    if str(device).startswith("cuda") and torch.cuda.is_available():
        return float(torch.cuda.max_memory_allocated() / 1e6)
    return 0.0


def _cleanup_cuda(device):
    gc.collect()
    if str(device).startswith("cuda") and torch.cuda.is_available():
        torch.cuda.empty_cache()


# Exact Run 5 split_inner_val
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


# Exact Run 5 attach_mns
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


# Exact Run 5 OpenML dataframe sanitization (including date-string parsing)
def prepare_openml_dataframe(X_df, y_ser, cat_mask, attr_names, dataset_name=""):
    if y_ser.isna().any():
        keep_y = ~y_ser.isna().to_numpy()
        X_df = X_df.loc[keep_y].reset_index(drop=True)
        y_ser = y_ser.loc[keep_y].reset_index(drop=True)
    else:
        X_df = X_df.reset_index(drop=True)

    if not (len(cat_mask) == len(attr_names) == X_df.shape[1]):
        raise ValueError(
            f"OpenML metadata mismatch on {dataset_name}: "
            f"cat_mask={len(cat_mask)}, attr_names={len(attr_names)}, cols={X_df.shape[1]}"
        )
    cat_by_name = dict(zip(attr_names, cat_mask))
    if set(X_df.columns) != set(attr_names):
        raise ValueError(f"OpenML column names mismatch attr_names on {dataset_name}.")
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
    return X_df, y, cat_cols, num_cols, n_classes


def detect_model_availability(install_errors=None):
    # Probe imports once per run; failed imports disable that model for the entire run.
    install_errors = install_errors or {}
    disabled = {}
    versions = {}

    # 1) TabPFNv2
    try:
        import tabpfn
        from tabpfn import TabPFNClassifier
        from tabpfn.constants import ModelVersion

        assert hasattr(TabPFNClassifier, "create_default_for_version")
        assert hasattr(ModelVersion, "V2")
        versions["TabPFNv2"] = f"tabpfn=={_dist_version('tabpfn') or getattr(tabpfn, '__version__', 'unknown')}"
    except Exception as exc:
        err = install_errors.get("TabPFNv2")
        disabled["TabPFNv2"] = f"import failed ({type(exc).__name__}: {exc})" + (f" | install: {err}" if err else "")
        versions["TabPFNv2"] = None

    # 2) RealMLP-TD
    try:
        import pytabkit
        from pytabkit import RealMLP_TD_Classifier

        assert RealMLP_TD_Classifier is not None
        versions["RealMLP-TD"] = f"pytabkit=={_dist_version('pytabkit') or getattr(pytabkit, '__version__', 'unknown')}"
    except Exception as exc:
        err = install_errors.get("RealMLP-TD")
        disabled["RealMLP-TD"] = f"import failed ({type(exc).__name__}: {exc})" + (f" | install: {err}" if err else "")
        versions["RealMLP-TD"] = None

    # 3) Official TabM-mini
    try:
        import tabm
        import rtdl_num_embeddings

        assert hasattr(tabm, "TabM") and hasattr(tabm.TabM, "make")
        assert hasattr(rtdl_num_embeddings, "PiecewiseLinearEmbeddings")
        assert hasattr(rtdl_num_embeddings, "compute_bins")
        v_tm = _dist_version("tabm") or getattr(tabm, "__version__", "unknown")
        v_rne = _dist_version("rtdl-num-embeddings") or getattr(rtdl_num_embeddings, "__version__", "unknown")
        versions["TabM-mini (official)"] = f"tabm=={v_tm}, rtdl-num-embeddings=={v_rne}"
    except Exception as exc:
        err = install_errors.get("TabM-mini (official)")
        disabled["TabM-mini (official)"] = (
            f"import failed ({type(exc).__name__}: {exc})" + (f" | install: {err}" if err else "")
        )
        versions["TabM-mini (official)"] = None

    # 4) Optional TabICL
    try:
        import tabicl
        from tabicl import TabICLClassifier

        assert TabICLClassifier is not None
        versions["TabICL"] = f"tabicl=={_dist_version('tabicl') or getattr(tabicl, '__version__', 'unknown')}"
    except Exception as exc:
        err = install_errors.get("TabICL")
        disabled["TabICL"] = f"import failed ({type(exc).__name__}: {exc})" + (f" | install: {err}" if err else "")
        versions["TabICL"] = None

    return disabled, versions


def _sanitize_df_preserve_missing(df, cat_cols, num_cols):
    # Convert pandas nullable dtypes to clean float64 (numerics) and object/str+NaN (categoricals).
    out = pd.DataFrame(index=df.index)
    for col in df.columns:
        ser = df[col]
        if col in cat_cols:
            arr = ser.astype(object).to_numpy(copy=True)
            mask = pd.isna(ser).to_numpy()
            cleaned = np.empty(len(arr), dtype=object)
            for i in range(len(arr)):
                cleaned[i] = np.nan if mask[i] else str(arr[i])
            out[col] = pd.Series(cleaned, index=df.index, dtype=object)
        else:
            vals = pd.to_numeric(ser, errors="coerce").to_numpy(dtype=np.float64, copy=True)
            vals[~np.isfinite(vals)] = np.nan
            out[col] = vals
    return out


def _prepare_realmlp_dfs(X_tr_df, X_val_df, X_te_df, cat_cols, num_cols):
    # Minimal fold-local NaN handling required by PyTabKit (raises on continuous NaNs).
    tr_out = pd.DataFrame(index=X_tr_df.index)
    val_out = pd.DataFrame(index=X_val_df.index)
    te_out = pd.DataFrame(index=X_te_df.index)

    for col in X_tr_df.columns:
        if col in cat_cols:
            for src, dst in ((X_tr_df, tr_out), (X_val_df, val_out), (X_te_df, te_out)):
                ser = src[col]
                mask = pd.isna(ser).to_numpy()
                vals = ser.astype(object).to_numpy(copy=True)
                cleaned = ["__MISSING__" if mask[i] else str(vals[i]) for i in range(len(vals))]
                dst[col] = pd.Series(cleaned, index=src.index, dtype="category")
        else:
            tr_v = pd.to_numeric(X_tr_df[col], errors="coerce").to_numpy(dtype=np.float64, copy=True)
            tr_v[~np.isfinite(tr_v)] = np.nan
            med = float(np.nanmedian(tr_v)) if np.any(np.isfinite(tr_v)) else 0.0
            if not np.isfinite(med):
                med = 0.0
            for src, dst in ((X_tr_df, tr_out), (X_val_df, val_out), (X_te_df, te_out)):
                v = pd.to_numeric(src[col], errors="coerce").to_numpy(dtype=np.float64, copy=True)
                v[~np.isfinite(v)] = med
                dst[col] = v.astype(np.float32)

    return tr_out, val_out, te_out


def _run_tabpfn_v2(
    X_tr_in, y_tr_in, X_val_in, y_val_in, X_te_df, y_te,
    cat_cols, num_cols, n_classes, prior_nll, device, seed, lib_ver,
):
    n_tr, n_feat = X_tr_in.shape
    used_gpu = str(device).startswith("cuda")
    if n_tr > TABPFN_V2_MAX_SAMPLES:
        return {
            "status": "skipped",
            "reason": f"n_train_inner={n_tr} exceeds TabPFN v2 limit ({TABPFN_V2_MAX_SAMPLES})",
            "library_version": lib_ver,
            "checkpoint": TABPFN_V2_CHECKPOINT,
            "used_gpu": False,
        }
    if not used_gpu and n_tr > TABPFN_V2_MAX_SAMPLES_CPU:
        return {
            "status": "skipped",
            "reason": f"n_train_inner={n_tr} exceeds TabPFN v2 CPU limit ({TABPFN_V2_MAX_SAMPLES_CPU})",
            "library_version": lib_ver,
            "checkpoint": TABPFN_V2_CHECKPOINT,
            "used_gpu": False,
        }
    if n_feat > TABPFN_V2_MAX_FEATURES:
        return {
            "status": "skipped",
            "reason": f"n_features={n_feat} exceeds TabPFN v2 limit ({TABPFN_V2_MAX_FEATURES})",
            "library_version": lib_ver,
            "checkpoint": TABPFN_V2_CHECKPOINT,
            "used_gpu": False,
        }
    if n_classes > TABPFN_V2_MAX_CLASSES:
        return {
            "status": "skipped",
            "reason": f"n_classes={n_classes} exceeds TabPFN v2 limit ({TABPFN_V2_MAX_CLASSES})",
            "library_version": lib_ver,
            "checkpoint": TABPFN_V2_CHECKPOINT,
            "used_gpu": False,
        }

    from tabpfn import TabPFNClassifier
    from tabpfn.constants import ModelVersion

    _reset_vram(device)
    t0 = time.perf_counter()
    X_tr_p = _sanitize_df_preserve_missing(X_tr_in, cat_cols, num_cols)
    X_val_p = _sanitize_df_preserve_missing(X_val_in, cat_cols, num_cols)
    cat_idx = [X_tr_p.columns.get_loc(c) for c in cat_cols] if cat_cols else None

    clf = TabPFNClassifier.create_default_for_version(
        ModelVersion.V2,
        device=device,
        random_state=seed,
        ignore_pretraining_limits=False,
        categorical_features_indices=cat_idx,
    )
    _sync_cuda(device)
    clf.fit(X_tr_p, y_tr_in)
    _sync_cuda(device)
    fit_s = time.perf_counter() - t0

    p_val = align_proba_to_classes(clf.predict_proba(X_val_p), clf.classes_, n_classes)

    t1 = time.perf_counter()
    X_te_p = _sanitize_df_preserve_missing(X_te_df, cat_cols, num_cols)
    _sync_cuda(device)
    p_te = align_proba_to_classes(clf.predict_proba(X_te_p), clf.classes_, n_classes)
    _sync_cuda(device)
    pred_s = time.perf_counter() - t1
    vram_mb = _peak_vram_mb(device)

    t_cal = fit_temperature_on_probs(y_val_in, p_val)
    metrics = attach_mns(evaluate_probabilities(y_te, p_te, temp=t_cal), n_classes, prior_nll)
    metrics.update({
        "status": "ok",
        "fit_s": float(fit_s),
        "pred_s": float(pred_s),
        "peak_vram_mb": float(vram_mb),
        "best_iter": float("nan"),
        "n_params": float("nan"),
        "library_version": lib_ver,
        "checkpoint": TABPFN_V2_CHECKPOINT,
        "used_gpu": bool(used_gpu),
        "device": str(device),
        "validation_mode": "fit_on_85pct_inner_train_only; val_used_for_temp_calibration",
        "calibration_mode": "temp_scale_7pt_on_shared_val",
    })
    del clf
    return metrics


def _run_realmlp_td(
    X_tr_in, y_tr_in, X_val_in, y_val_in, X_te_df, y_te,
    cat_cols, num_cols, n_classes, prior_nll, device, seed, lib_ver,
    n_epochs_override=None,
):
    from pytabkit import RealMLP_TD_Classifier

    used_gpu = str(device).startswith("cuda")
    _reset_vram(device)
    t0 = time.perf_counter()
    X_tr_p, X_val_p, _ = _prepare_realmlp_dfs(X_tr_in, X_val_in, X_val_in.iloc[:0], cat_cols, num_cols)

    kwargs = {
        "device": device,
        "random_state": seed,
        "n_cv": 1,
        "n_refit": 0,
        "verbosity": 0,
    }
    if n_epochs_override is not None:
        kwargs["n_epochs"] = int(n_epochs_override)

    clf = RealMLP_TD_Classifier(**kwargs)
    _sync_cuda(device)
    clf.fit(
        X_tr_p,
        y_tr_in,
        X_val=X_val_p,
        y_val=y_val_in,
        cat_col_names=list(cat_cols) if cat_cols else None,
    )
    _sync_cuda(device)
    fit_s = time.perf_counter() - t0

    p_val = align_proba_to_classes(clf.predict_proba(X_val_p), clf.classes_, n_classes)

    t1 = time.perf_counter()
    _, _, X_te_p = _prepare_realmlp_dfs(X_tr_in, X_val_in.iloc[:0], X_te_df, cat_cols, num_cols)
    _sync_cuda(device)
    p_te = align_proba_to_classes(clf.predict_proba(X_te_p), clf.classes_, n_classes)
    _sync_cuda(device)
    pred_s = time.perf_counter() - t1
    vram_mb = _peak_vram_mb(device)

    t_cal = fit_temperature_on_probs(y_val_in, p_val)
    metrics = attach_mns(evaluate_probabilities(y_te, p_te, temp=t_cal), n_classes, prior_nll)
    metrics.update({
        "status": "ok",
        "fit_s": float(fit_s),
        "pred_s": float(pred_s),
        "peak_vram_mb": float(vram_mb),
        "best_iter": float("nan"),
        "n_params": float("nan"),
        "library_version": lib_ver,
        "checkpoint": "trained-from-scratch (RealMLP_TD_CLASS, n_cv=1, n_refit=0)",
        "used_gpu": bool(used_gpu),
        "device": str(device),
        "validation_mode": "shared_15pct_val_passed_via_X_val_y_val",
        "calibration_mode": "temp_scale_7pt_on_shared_val",
    })
    del clf
    return metrics


def _prepare_official_tabm_arrays(X_tr_df, X_val_df, X_te_df, cat_cols, num_cols, seed):
    # Official TabM preprocessing following yandex-research/tabm/blob/main/example.ipynb:
    # - Numerics: fold-local median imputation -> drop constant columns ->
    #   QuantileTransformer(output_distribution='normal', subsample=10**9) fit on
    #   train + Normal(0, 1e-5) noise -> re-drop any post-transform constant columns.
    # - Categoricals: fold-local OrdinalEncoder with an explicit extra bucket for
    #   unseen val/test categories; passed as int64 indices + cat_cardinalities so
    #   tabm.TabM applies its built-in one-hot encoding.
    x_num_tr = x_num_val = x_num_te = None
    if num_cols:
        tr_cols, val_cols, te_cols = [], [], []
        for col in num_cols:
            tr_v = pd.to_numeric(X_tr_df[col], errors="coerce").to_numpy(dtype=np.float64, copy=True)
            tr_v[~np.isfinite(tr_v)] = np.nan
            if not np.any(np.isfinite(tr_v)):
                continue
            med = float(np.nanmedian(tr_v))
            tr_v[~np.isfinite(tr_v)] = med
            if np.max(tr_v) <= np.min(tr_v):
                continue

            val_v = pd.to_numeric(X_val_df[col], errors="coerce").to_numpy(dtype=np.float64, copy=True)
            val_v[~np.isfinite(val_v)] = med
            te_v = pd.to_numeric(X_te_df[col], errors="coerce").to_numpy(dtype=np.float64, copy=True)
            te_v[~np.isfinite(te_v)] = med

            tr_cols.append(tr_v.astype(np.float32))
            val_cols.append(val_v.astype(np.float32))
            te_cols.append(te_v.astype(np.float32))

        if tr_cols:
            tr_arr = np.column_stack(tr_cols).astype(np.float32)
            val_arr = np.column_stack(val_cols).astype(np.float32)
            te_arr = np.column_stack(te_cols).astype(np.float32)

            rng = np.random.default_rng(seed)
            noise = rng.normal(0.0, 1e-5, tr_arr.shape).astype(np.float32)
            n_quantiles = max(min(len(tr_arr) // 30, 1000), 10)
            n_quantiles = min(n_quantiles, len(tr_arr))
            qt = QuantileTransformer(
                n_quantiles=n_quantiles,
                output_distribution="normal",
                subsample=10**9,
                random_state=seed,
            ).fit(tr_arr + noise)

            tr_qt = np.nan_to_num(qt.transform(tr_arr), nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)
            val_qt = np.nan_to_num(qt.transform(val_arr), nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)
            te_qt = np.nan_to_num(qt.transform(te_arr), nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)

            # Guarantee >= 2 distinct finite values per column for rtdl_num_embeddings.compute_bins
            keep_nonconst = tr_qt.max(axis=0) > tr_qt.min(axis=0)
            if np.any(keep_nonconst):
                x_num_tr = np.ascontiguousarray(tr_qt[:, keep_nonconst], dtype=np.float32)
                x_num_val = np.ascontiguousarray(val_qt[:, keep_nonconst], dtype=np.float32)
                x_num_te = np.ascontiguousarray(te_qt[:, keep_nonconst], dtype=np.float32)

    x_cat_tr = x_cat_val = x_cat_te = None
    cat_cardinalities = []
    if cat_cols:
        def _cat_str_matrix(df):
            cols = []
            for col in cat_cols:
                ser = df[col]
                mask = pd.isna(ser).to_numpy()
                vals = ser.astype(object).to_numpy(copy=True)
                cols.append(["__MISSING__" if mask[i] else str(vals[i]) for i in range(len(vals))])
            return np.column_stack(cols)

        tr_s = _cat_str_matrix(X_tr_df)
        val_s = _cat_str_matrix(X_val_df)
        te_s = _cat_str_matrix(X_te_df)

        enc = OrdinalEncoder(
            handle_unknown="use_encoded_value",
            unknown_value=-1,
            dtype=np.int64,
        )
        x_cat_tr = enc.fit_transform(tr_s).astype(np.int64)
        x_cat_val = enc.transform(val_s).astype(np.int64)
        x_cat_te = enc.transform(te_s).astype(np.int64)

        for j, cats in enumerate(enc.categories_):
            c_j = int(len(cats))
            # Reserve index c_j for unseen categories in val/test
            x_cat_val[x_cat_val[:, j] < 0, j] = c_j
            x_cat_te[x_cat_te[:, j] < 0, j] = c_j
            cat_cardinalities.append(c_j + 1)

    return x_num_tr, x_num_val, x_num_te, x_cat_tr, x_cat_val, x_cat_te, cat_cardinalities


def _run_tabm_mini_official(
    X_tr_in, y_tr_in, X_val_in, y_val_in, X_te_df, y_te,
    cat_cols, num_cols, n_classes, prior_nll, device, seed, lib_ver,
    max_epochs=200, patience=16, batch_size=256,
):
    import rtdl_num_embeddings
    import tabm

    used_gpu = str(device).startswith("cuda")
    torch_device = torch.device(device)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if used_gpu:
        torch.cuda.manual_seed_all(seed)

    _reset_vram(device)
    t0 = time.perf_counter()
    x_num_tr, x_num_val, x_num_te, x_cat_tr, x_cat_val, x_cat_te, cat_cardinalities = (
        _prepare_official_tabm_arrays(X_tr_in, X_val_in, X_te_df, cat_cols, num_cols, seed=seed)
    )
    n_num_features = 0 if x_num_tr is None else int(x_num_tr.shape[1])
    if n_num_features == 0 and not cat_cardinalities:
        return {
            "status": "skipped",
            "reason": "no non-constant numerical or categorical features after fold-local preprocessing",
            "library_version": lib_ver,
            "checkpoint": "trained-from-scratch (TabM.make arch_type=tabm-mini + PLE-B)",
            "used_gpu": False,
        }

    num_embeddings = None
    n_bins_used = 0
    if n_num_features > 0 and len(x_num_tr) > 2:
        n_bins_used = min(48, len(x_num_tr) - 1)
        bins = rtdl_num_embeddings.compute_bins(
            torch.as_tensor(x_num_tr, dtype=torch.float32),
            n_bins=n_bins_used,
        )
        num_embeddings = rtdl_num_embeddings.PiecewiseLinearEmbeddings(
            bins=bins,
            d_embedding=16,
            activation=False,
            version="B",
        )

    model = tabm.TabM.make(
        arch_type="tabm-mini",
        n_num_features=n_num_features,
        cat_cardinalities=cat_cardinalities,
        d_out=n_classes,
        num_embeddings=num_embeddings,
    ).to(torch_device)
    n_params = int(sum(p.numel() for p in model.parameters()))

    optimizer = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=3e-4)
    grad_clip = 1.0

    t_num_tr = torch.as_tensor(x_num_tr, dtype=torch.float32, device=torch_device) if x_num_tr is not None else None
    t_cat_tr = torch.as_tensor(x_cat_tr, dtype=torch.long, device=torch_device) if x_cat_tr is not None else None
    t_y_tr = torch.as_tensor(y_tr_in, dtype=torch.long, device=torch_device)

    t_num_val = torch.as_tensor(x_num_val, dtype=torch.float32, device=torch_device) if x_num_val is not None else None
    t_cat_val = torch.as_tensor(x_cat_val, dtype=torch.long, device=torch_device) if x_cat_val is not None else None

    @torch.inference_mode()
    def _predict_probs(t_num, t_cat, n_rows, eval_bs=4096):
        model.eval()
        chunks = []
        for start in range(0, n_rows, eval_bs):
            sl = slice(start, start + eval_bs)
            xn = t_num[sl] if t_num is not None else None
            xc = t_cat[sl] if t_cat is not None else None
            logits = model(xn, xc).float()  # (B, k, C)
            probs = F.softmax(logits, dim=-1).mean(dim=1)  # (B, C)
            chunks.append(probs.cpu().numpy())
        return normalize_probs(np.concatenate(chunks, axis=0))

    train_size = len(y_tr_in)
    bs = min(batch_size, train_size)
    best_val_loss = math.inf
    best_epoch = 0
    best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    remaining_patience = patience

    _sync_cuda(device)
    for epoch in range(max_epochs):
        model.train()
        batches = torch.randperm(train_size, device=torch_device).split(bs)
        for batch_idx in batches:
            optimizer.zero_grad(set_to_none=True)
            xn = t_num_tr[batch_idx] if t_num_tr is not None else None
            xc = t_cat_tr[batch_idx] if t_cat_tr is not None else None
            y_pred = model(xn, xc).float()  # (B, k, C)
            # Official TabM loss: train all k submodels independently (never average before loss)
            loss = F.cross_entropy(
                y_pred.flatten(0, 1),
                t_y_tr[batch_idx].repeat_interleave(model.k),
            )
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
            optimizer.step()

        p_val_ep = _predict_probs(t_num_val, t_cat_val, len(y_val_in))
        val_loss = float(sk_log_loss(y_val_in, p_val_ep, labels=np.arange(n_classes)))
        if val_loss < best_val_loss - 1e-5:
            best_val_loss = val_loss
            best_epoch = epoch
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            remaining_patience = patience
        else:
            remaining_patience -= 1
            if remaining_patience < 0:
                break

    model.load_state_dict({k: v.to(torch_device) for k, v in best_state.items()})
    _sync_cuda(device)
    fit_s = time.perf_counter() - t0

    p_val = _predict_probs(t_num_val, t_cat_val, len(y_val_in))

    t1 = time.perf_counter()
    t_num_te = torch.as_tensor(x_num_te, dtype=torch.float32, device=torch_device) if x_num_te is not None else None
    t_cat_te = torch.as_tensor(x_cat_te, dtype=torch.long, device=torch_device) if x_cat_te is not None else None
    _sync_cuda(device)
    p_te = _predict_probs(t_num_te, t_cat_te, len(y_te))
    _sync_cuda(device)
    pred_s = time.perf_counter() - t1
    vram_mb = _peak_vram_mb(device)

    t_cal = fit_temperature_on_probs(y_val_in, p_val)
    metrics = attach_mns(evaluate_probabilities(y_te, p_te, temp=t_cal), n_classes, prior_nll)
    emb_desc = f"PLE-B(n_bins={n_bins_used},d_emb=16)" if num_embeddings is not None else "no-num-emb"
    metrics.update({
        "status": "ok",
        "fit_s": float(fit_s),
        "pred_s": float(pred_s),
        "peak_vram_mb": float(vram_mb),
        "best_iter": float(best_epoch),
        "n_params": float(n_params),
        "library_version": lib_ver,
        "checkpoint": f"trained-from-scratch (TabM.make arch_type=tabm-mini, k={model.k}, {emb_desc})",
        "used_gpu": bool(used_gpu),
        "device": str(device),
        "validation_mode": f"shared_15pct_val_early_stopping(val_nll, patience={patience}, max_epochs={max_epochs})",
        "calibration_mode": "temp_scale_7pt_on_shared_val",
    })
    del model, optimizer, t_num_tr, t_cat_tr, t_y_tr, t_num_val, t_cat_val, t_num_te, t_cat_te
    return metrics


def _run_tabicl(
    X_tr_in, y_tr_in, X_val_in, y_val_in, X_te_df, y_te,
    cat_cols, num_cols, n_classes, prior_nll, device, seed, lib_ver,
):
    n_tr, n_feat = X_tr_in.shape
    used_gpu = str(device).startswith("cuda")
    if n_tr > TABICL_MAX_SAMPLES:
        return {
            "status": "skipped",
            "reason": f"n_train_inner={n_tr} exceeds TabICL recommended limit ({TABICL_MAX_SAMPLES})",
            "library_version": lib_ver,
            "checkpoint": TABICL_DEFAULT_CHECKPOINT,
            "used_gpu": False,
        }
    if n_feat > TABICL_MAX_FEATURES:
        return {
            "status": "skipped",
            "reason": f"n_features={n_feat} exceeds TabICL recommended limit ({TABICL_MAX_FEATURES})",
            "library_version": lib_ver,
            "checkpoint": TABICL_DEFAULT_CHECKPOINT,
            "used_gpu": False,
        }

    from tabicl import TabICLClassifier

    _reset_vram(device)
    t0 = time.perf_counter()
    X_tr_p = _sanitize_df_preserve_missing(X_tr_in, cat_cols, num_cols)
    X_val_p = _sanitize_df_preserve_missing(X_val_in, cat_cols, num_cols)

    clf = TabICLClassifier(
        device=device,
        random_state=seed,
        verbose=False,
    )
    ckpt_name = f"jingang/TabICL/{getattr(clf, 'checkpoint_version', 'tabicl-classifier-v2-20260212.ckpt')}"
    _sync_cuda(device)
    clf.fit(X_tr_p, y_tr_in)
    _sync_cuda(device)
    fit_s = time.perf_counter() - t0

    p_val = align_proba_to_classes(clf.predict_proba(X_val_p), clf.classes_, n_classes)

    t1 = time.perf_counter()
    X_te_p = _sanitize_df_preserve_missing(X_te_df, cat_cols, num_cols)
    _sync_cuda(device)
    p_te = align_proba_to_classes(clf.predict_proba(X_te_p), clf.classes_, n_classes)
    _sync_cuda(device)
    pred_s = time.perf_counter() - t1
    vram_mb = _peak_vram_mb(device)

    t_cal = fit_temperature_on_probs(y_val_in, p_val)
    metrics = attach_mns(evaluate_probabilities(y_te, p_te, temp=t_cal), n_classes, prior_nll)
    metrics.update({
        "status": "ok",
        "fit_s": float(fit_s),
        "pred_s": float(pred_s),
        "peak_vram_mb": float(vram_mb),
        "best_iter": float("nan"),
        "n_params": float("nan"),
        "library_version": lib_ver,
        "checkpoint": ckpt_name,
        "used_gpu": bool(used_gpu),
        "device": str(device),
        "validation_mode": "fit_on_85pct_inner_train_only; val_used_for_temp_calibration",
        "calibration_mode": "temp_scale_7pt_on_shared_val",
    })
    del clf
    return metrics


def run_modern_baselines_fold(
    X_tr_in, y_tr_in, X_val_in, y_val_in, X_te_df, y_te,
    cat_cols, num_cols, n_classes, seed=0, device=None,
    disabled_models=None, model_versions=None, models_to_run=None,
    tabm_max_epochs=200, tabm_patience=16, realmlp_n_epochs=None,
):
    # Run all enabled Run 7 modern baselines fail-soft on one (task, fold) split.
    if len(np.unique(y_tr_in)) < n_classes:
        raise ValueError(f"Inner train split lost class(es): got {len(np.unique(y_tr_in))}/{n_classes}.")

    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"
    if disabled_models is None or model_versions is None:
        det_dis, det_ver = detect_model_availability()
        if disabled_models is None:
            disabled_models = det_dis
        if model_versions is None:
            model_versions = det_ver

    # Outer-train (inner-train) prior NLL for TabArena multiclass MNS normalization (exact Run 5)
    counts_tr = np.bincount(y_tr_in, minlength=n_classes).astype(np.float64)
    prior_p = np.clip(counts_tr / max(counts_tr.sum(), 1.0), 1e-7, 1.0)
    prior_p /= prior_p.sum()
    prior_nll = float(sk_log_loss(y_te, np.tile(prior_p, (len(y_te), 1)), labels=np.arange(n_classes)))

    target_models = list(MODEL_NAMES) if models_to_run is None else list(models_to_run)
    fold_out = {}

    dispatch = {
        "TabPFNv2": lambda: _run_tabpfn_v2(
            X_tr_in, y_tr_in, X_val_in, y_val_in, X_te_df, y_te,
            cat_cols, num_cols, n_classes, prior_nll, device, seed, model_versions.get("TabPFNv2"),
        ),
        "RealMLP-TD": lambda: _run_realmlp_td(
            X_tr_in, y_tr_in, X_val_in, y_val_in, X_te_df, y_te,
            cat_cols, num_cols, n_classes, prior_nll, device, seed, model_versions.get("RealMLP-TD"),
            n_epochs_override=realmlp_n_epochs,
        ),
        "TabM-mini (official)": lambda: _run_tabm_mini_official(
            X_tr_in, y_tr_in, X_val_in, y_val_in, X_te_df, y_te,
            cat_cols, num_cols, n_classes, prior_nll, device, seed, model_versions.get("TabM-mini (official)"),
            max_epochs=tabm_max_epochs, patience=tabm_patience,
        ),
        "TabICL": lambda: _run_tabicl(
            X_tr_in, y_tr_in, X_val_in, y_val_in, X_te_df, y_te,
            cat_cols, num_cols, n_classes, prior_nll, device, seed, model_versions.get("TabICL"),
        ),
    }

    for mname in target_models:
        if mname in disabled_models:
            fold_out[mname] = {
                "status": "disabled",
                "reason": disabled_models[mname],
                "library_version": model_versions.get(mname),
                "checkpoint": None,
                "used_gpu": False,
                "device": str(device),
            }
            continue

        try:
            res = dispatch[mname]()
            fold_out[mname] = res
        except Exception as exc:
            fold_out[mname] = {
                "status": "error",
                "error": f"{type(exc).__name__}: {exc}",
                "traceback": traceback.format_exc()[-1200:],
                "library_version": model_versions.get(mname),
                "checkpoint": None,
                "used_gpu": bool(str(device).startswith("cuda")),
                "device": str(device),
            }
        finally:
            _cleanup_cuda(device)

    return fold_out, prior_nll
"""

    cell4_tabarena = """# Cell 4: Full-Row Run 7 across ALL 26 TabArena-v0.1 Classification Tasks (Per-(Task,Fold) Flush + Resume + ETA)
N_FOLDS = 3
START_IDX = 1
RESUME_FROM_EXISTING = True
OUT_PATH = Path("/kaggle/working/run7_modern_baselines.jsonl")

DISABLED_MODELS, MODEL_VERSIONS = detect_model_availability(INSTALL_ERRORS)
print("=== Model Availability ===")
for _m in MODEL_NAMES:
    if _m in DISABLED_MODELS:
        print(f"  [DISABLED] {_m:<22}: {DISABLED_MODELS[_m]}")
    else:
        print(f"  [ENABLED ] {_m:<22}: {MODEL_VERSIONS[_m]}")

completed_keys = set()
fold_records = []
if RESUME_FROM_EXISTING and OUT_PATH.exists():
    for line in OUT_PATH.read_text().splitlines():
        if not line.strip():
            continue
        rec = json.loads(line)
        fold_records.append(rec)
        completed_keys.add((int(rec["task_id"]), int(rec["fold"])))
    print(f"Resuming from {len(fold_records)} already-completed (task, fold) records in {OUT_PATH}.")
elif OUT_PATH.exists():
    OUT_PATH.unlink()

total_target_folds = len(TABARENA_26_TASKS) * N_FOLDS
done_this_session = 0
t_run_start = time.perf_counter()

print(
    f"\\n================ Run 7 Modern Baselines — TabArena-26 "
    f"(Tasks {START_IDX}..{len(TABARENA_26_TASKS)}, FULL ROWS, {N_FOLDS} folds, device={DEVICE}) ================"
)

for idx, (task_id, expected_name) in enumerate(TABARENA_26_TASKS, start=1):
    if idx < START_IDX:
        continue

    if all((int(task_id), f) in completed_keys for f in range(N_FOLDS)):
        print(f"[{idx:2d}/{len(TABARENA_26_TASKS)}] task={task_id} ({expected_name}) all {N_FOLDS} folds logged, skipping.")
        continue

    task = openml.tasks.get_task(task_id)
    dataset = task.get_dataset()
    X_raw, y_raw, cat_mask, attr_names = dataset.get_data(
        target=dataset.default_target_attribute, dataset_format="dataframe"
    )
    X_df, y, cat_cols, num_cols, n_classes = prepare_openml_dataframe(
        X_raw, y_raw, cat_mask, attr_names, dataset_name=dataset.name
    )

    min_c = int(np.bincount(y).min())
    folds_eff = min(N_FOLDS, min_c) if min_c >= 2 else 2
    skf = StratifiedKFold(n_splits=folds_eff, shuffle=True, random_state=42)

    for fold, (tr_i, te_i) in enumerate(skf.split(X_df, y)):
        if (int(task_id), int(fold)) in completed_keys:
            print(f"  [{idx:2d}/{len(TABARENA_26_TASKS)}] {dataset.name} fold {fold}/{folds_eff - 1} already logged, skipping.")
            continue

        t_fold_start = time.perf_counter()
        X_tr_outer = X_df.iloc[tr_i]
        y_tr_outer = y[tr_i]
        tr_in, val_in = split_inner_val(y_tr_outer, val_fraction=0.15, seed=fold + 101)

        fold_res, prior_nll = run_modern_baselines_fold(
            X_tr_outer.iloc[tr_in], y_tr_outer[tr_in],
            X_tr_outer.iloc[val_in], y_tr_outer[val_in],
            X_df.iloc[te_i], y[te_i],
            cat_cols=cat_cols,
            num_cols=num_cols,
            n_classes=n_classes,
            seed=fold,
            device=DEVICE,
            disabled_models=DISABLED_MODELS,
            model_versions=MODEL_VERSIONS,
        )

        rec = {
            "benchmark": "TabArena-v0.1-26",
            "run": "run7_modern_baselines",
            "task_id": int(task_id),
            "fold": int(fold),
            "seed": int(fold),
            "dataset_name": dataset.name,
            "expected_name": expected_name,
            "grinsztajn_overlap": (dataset.name in GRINSZTAJN_OVERLAP) or (expected_name in GRINSZTAJN_OVERLAP),
            "n_rows": int(len(X_df)),
            "n_train_inner": int(len(tr_in)),
            "n_val_inner": int(len(val_in)),
            "n_test": int(len(te_i)),
            "n_features_raw": int(X_df.shape[1]),
            "n_cat_raw": int(len(cat_cols)),
            "n_classes": n_classes,
            "n_folds": int(folds_eff),
            "prior_nll": float(prior_nll),
            "gpu_name": GPU_NAME,
            "library_versions": dict(LIBRARY_VERSIONS),
            "fold_result": fold_res,
        }
        fold_records.append(rec)
        completed_keys.add((int(task_id), int(fold)))
        with OUT_PATH.open("a") as fh:
            fh.write(json.dumps(rec) + "\\n")
            fh.flush()

        done_this_session += 1
        fold_s = time.perf_counter() - t_fold_start
        elapsed_s = time.perf_counter() - t_run_start
        remaining_folds = max(0, total_target_folds - len(completed_keys))
        eta_min = (remaining_folds * (elapsed_s / max(done_this_session, 1))) / 60.0

        parts = []
        for m in MODEL_NAMES:
            r = fold_res.get(m, {})
            st = r.get("status", "missing")
            if st == "ok":
                parts.append(f"{m}={r['mns_cal']:.3f}({r['acc']:.1%},{r['fit_s']:.1f}s)")
            elif st == "skipped":
                parts.append(f"{m}=SKIP")
            elif st == "disabled":
                parts.append(f"{m}=OFF")
            else:
                parts.append(f"{m}=ERR({r.get('error', '')[:40]})")

        print(
            f"[{idx:2d}/{len(TABARENA_26_TASKS)} f{fold}] {dataset.name} "
            f"({len(X_df)}x{X_df.shape[1]}, C={n_classes}, cat={len(cat_cols)}) "
            f"fold={fold_s:.1f}s | done={len(completed_keys)}/{total_target_folds} "
            f"elapsed={elapsed_s/60:.1f}m ETA={eta_min:.1f}m | " + " | ".join(parts),
            flush=True,
        )

print(f"\\nTotal Run 7 wall time: {(time.perf_counter() - t_run_start)/60:.2f} min ({len(completed_keys)} fold records)")
"""

    cell5_summary = """# Cell 5: Per-Task Aggregation, Status Audit & Run 5-Compatible Leaderboards
METRIC_KEYS = [
    "acc", "auc", "logloss_raw", "logloss_cal", "ece_raw", "ece_cal",
    "brier_raw", "brier_cal", "temp_cal", "mns_raw", "mns_cal",
    "fit_s", "pred_s", "peak_vram_mb", "best_iter", "n_params",
]


def aggregate_fold_records(recs):
    by_task = {}
    for r in recs:
        by_task.setdefault(int(r["task_id"]), []).append(r)

    task_recs = []
    for task_id, flist in sorted(by_task.items(), key=lambda kv: [t[0] for t in TABARENA_26_TASKS].index(kv[0]) if kv[0] in [t[0] for t in TABARENA_26_TASKS] else 999):
        flist = sorted(flist, key=lambda x: int(x["fold"]))
        first = flist[0]
        mean_results = {}
        std_results = {}
        for m in MODEL_NAMES:
            ok_entries = [f["fold_result"][m] for f in flist if m in f["fold_result"] and f["fold_result"][m].get("status") == "ok"]
            if ok_entries:
                mean_results[m] = {
                    k: float(np.nanmean([float(e.get(k, float("nan"))) for e in ok_entries]))
                    for k in METRIC_KEYS
                }
                std_results[m] = {
                    k: float(np.nanstd([float(e.get(k, float("nan"))) for e in ok_entries]))
                    for k in METRIC_KEYS
                }
            else:
                mean_results[m] = {k: float("nan") for k in METRIC_KEYS}
                std_results[m] = {k: float("nan") for k in METRIC_KEYS}
        task_recs.append({
            "benchmark": first["benchmark"],
            "task_id": int(task_id),
            "dataset_name": first["dataset_name"],
            "expected_name": first["expected_name"],
            "grinsztajn_overlap": bool(first["grinsztajn_overlap"]),
            "n_rows": int(first["n_rows"]),
            "n_features_raw": int(first["n_features_raw"]),
            "n_cat_raw": int(first["n_cat_raw"]),
            "n_classes": int(first["n_classes"]),
            "n_folds_logged": len(flist),
            "mean_results": mean_results,
            "std_results": std_results,
        })
    return task_recs


print("=== Status Audit Across All Logged (task, fold) Records ===")
for m in MODEL_NAMES:
    counts = {"ok": 0, "skipped": 0, "error": 0, "disabled": 0}
    sample_msg = None
    sample_ckpt = None
    gpu_true = 0
    for r in fold_records:
        e = r["fold_result"].get(m, {})
        st = e.get("status", "missing")
        counts[st] = counts.get(st, 0) + 1
        if st == "ok":
            sample_ckpt = sample_ckpt or e.get("checkpoint")
            if e.get("used_gpu"):
                gpu_true += 1
        elif sample_msg is None:
            sample_msg = e.get("reason") or e.get("error")
    print(
        f"  {m:<22} ok={counts['ok']:2d} skip={counts['skipped']:2d} "
        f"err={counts['error']:2d} off={counts['disabled']:2d} gpu={gpu_true:2d} "
        f"| ckpt={sample_ckpt or 'n/a'}"
    )
    if sample_msg:
        print(f"    sample note: {sample_msg[:180]}")


def _mat(recs, metric, model_names):
    return np.array(
        [[float(r["mean_results"][m].get(metric, float("nan"))) for m in model_names] for r in recs],
        dtype=np.float64,
    )


def print_run7_view(recs, title):
    if not recs:
        return
    print(f"\\n================ {title} ({len(recs)} datasets) ================")
    mns_r = _mat(recs, "mns_raw", MODEL_NAMES)
    mns_c = _mat(recs, "mns_cal", MODEL_NAMES)
    acc_m = _mat(recs, "acc", MODEL_NAMES)
    auc_m = _mat(recs, "auc", MODEL_NAMES)
    llr_m = _mat(recs, "logloss_raw", MODEL_NAMES)
    llc_m = _mat(recs, "logloss_cal", MODEL_NAMES)
    ecc_m = _mat(recs, "ece_cal", MODEL_NAMES)
    fit_m = _mat(recs, "fit_s", MODEL_NAMES)
    prd_m = _mat(recs, "pred_s", MODEL_NAMES)
    vrm_m = _mat(recs, "peak_vram_mb", MODEL_NAMES)
    prm_m = _mat(recs, "n_params", MODEL_NAMES)

    print(
        f"{'Model':<23} {'Valid':>5} {'MNS_r':>7} {'MNS_c':>7} {'Acc':>7} {'AUC':>7} "
        f"{'LL_r':>6} {'LL_c':>6} {'ECE_c':>6} {'Fit_s':>6} {'Prd_s':>6} {'VRAM':>5} {'Params':>7}"
    )
    order = np.argsort([-np.nanmean(mns_c[:, j]) if np.any(np.isfinite(mns_c[:, j])) else 1e9 for j in range(len(MODEL_NAMES))])
    for j in order:
        n_ok = int(np.isfinite(mns_c[:, j]).sum())
        if n_ok == 0:
            print(f"{MODEL_NAMES[j]:<23} {0:>5d}  (no completed datasets)")
            continue
        prm_v = float(np.nanmean(prm_m[:, j])) if np.any(np.isfinite(prm_m[:, j])) else float("nan")
        prm_str = f"{prm_v/1e3:>6.0f}k" if np.isfinite(prm_v) else f"{'-':>7}"
        print(
            f"{MODEL_NAMES[j]:<23} {n_ok:>5d} {np.nanmean(mns_r[:, j]):>7.4f} {np.nanmean(mns_c[:, j]):>7.4f} "
            f"{np.nanmean(acc_m[:, j]):>6.2%} {np.nanmean(auc_m[:, j]):>7.4f} "
            f"{np.nanmean(llr_m[:, j]):>6.4f} {np.nanmean(llc_m[:, j]):>6.4f} {np.nanmean(ecc_m[:, j]):>6.4f} "
            f"{np.nanmean(fit_m[:, j]):>6.2f} {np.nanmean(prd_m[:, j]):>6.2f} "
            f"{np.nanmax(vrm_m[:, j]):>5.0f} {prm_str}"
        )


task_records = aggregate_fold_records(fold_records)
print_run7_view(task_records, "RUN 7 — ALL TABARENA-v0.1 CLASSIFICATION TASKS")
print_run7_view([r for r in task_records if not r["grinsztajn_overlap"]], "RUN 7 — STRICTLY BLIND-25 (excl. heloc)")
print_run7_view([r for r in task_records if r["n_classes"] > 2], "RUN 7 — MULTICLASS SUBSET (C > 2)")
print(f"\\nSaved per-(task, fold) JSONL to: {OUT_PATH}")
print("Merge with Run 5 (tabarena26_v05_blind.jsonl) on (task_id, fold) -> fold_result[model_name].")
"""

    cells = [
        _make_cell("markdown", cell0_md),
        _make_cell("code", cell1_setup),
        _make_cell("code", cell2_eval),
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
        ast.parse(cleaned, filename=f"run7_modern_baselines_cell_{i}.py")
        compile(cleaned, f"run7_modern_baselines_cell_{i}.py", "exec")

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
    out_path = ROOT / "notebooks/run7_modern_baselines_kaggle.ipynb"
    out_path.write_text(json.dumps(nb, indent=1) + "\n")
    print(f"Built & compile()-verified {out_path} ({len(cells)} cells, {out_path.stat().st_size} bytes)")
    return out_path


if __name__ == "__main__":
    build_notebook()
