"""Shared evaluation metrics, calibration, clustering, and inferential stats.

Single source of truth for scripts and Kaggle notebooks so metric definitions,
temperature scaling, Unique-17 source clustering, paired bootstrap 95% CIs,
Wilcoxon + Holm-Bonferroni tests, and Friedman tests never drift.
"""

from __future__ import annotations

import numpy as np
from scipy.stats import friedmanchisquare, wilcoxon
from sklearn.metrics import accuracy_score, log_loss, roc_auc_score

FLAGGED_BENCHMARK_DATASETS = {"electricity", "eye_movements"}

DEFAULT_TEMP_GRID = (0.75, 0.85, 0.92, 1.0, 1.10, 1.25, 1.45)


def source_cluster_name(dataset_name: str) -> str:
    """Canonical source dataset cluster (merges Suite 337/334 duplicate views)."""
    name = str(dataset_name).strip()
    if name in ("default-of-credit-card-clients", "default-credit"):
        return "default-credit"
    return name


def align_proba_to_classes(
    probs: np.ndarray,
    model_classes: np.ndarray | list[int],
    n_classes: int,
) -> np.ndarray:
    """Align any classifier's predict_proba columns onto global classes 0..n_classes-1."""
    p = np.asarray(probs, dtype=np.float64)
    if p.ndim == 1:
        p = np.column_stack([1.0 - p, p])
    cls = np.asarray(model_classes, dtype=np.int64)
    if len(cls) == n_classes and np.array_equal(cls, np.arange(n_classes, dtype=np.int64)):
        return normalize_probs(p)
    out = np.full((p.shape[0], n_classes), 1e-7, dtype=np.float64)
    for col_i, c_id in enumerate(cls):
        if 0 <= c_id < n_classes:
            out[:, int(c_id)] = p[:, col_i]
    return normalize_probs(out)


def normalize_probs(probs: np.ndarray) -> np.ndarray:
    p = np.asarray(probs, dtype=np.float64)
    p = np.clip(p, 1e-7, 1.0)
    return p / p.sum(axis=1, keepdims=True)


def expected_calibration_error(
    y_true: np.ndarray, probs: np.ndarray, n_bins: int = 10
) -> float:
    p = normalize_probs(probs)
    conf = np.max(p, axis=1)
    preds = np.argmax(p, axis=1)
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


def brier_score(y_true: np.ndarray, probs: np.ndarray) -> float:
    p = normalize_probs(probs)
    n_classes = p.shape[1]
    y_oh = np.eye(n_classes, dtype=np.float64)[y_true]
    return float(np.mean(np.sum((p - y_oh) ** 2, axis=1)))


def apply_temperature_to_probs(probs: np.ndarray, temp: float) -> np.ndarray:
    """Post-hoc temperature scaling applied to log-probabilities for ANY classifier."""
    p = normalize_probs(probs)
    scaled = np.log(p) / max(float(temp), 1e-3)
    scaled = scaled - np.max(scaled, axis=1, keepdims=True)
    exp_s = np.exp(scaled)
    return normalize_probs(exp_s / np.sum(exp_s, axis=1, keepdims=True))


def fit_temperature_on_probs(
    y_val: np.ndarray,
    probs_val: np.ndarray,
    temp_grid: tuple[float, ...] = DEFAULT_TEMP_GRID,
) -> float:
    """Select scalar temperature minimizing validation log-loss (1D grid)."""
    p_val = normalize_probs(probs_val)
    n_classes = p_val.shape[1]
    labels = np.arange(n_classes)
    best_t = 1.0
    best_ll = float("inf")
    for t in temp_grid:
        pt = apply_temperature_to_probs(p_val, t)
        ll = float(log_loss(y_val, pt, labels=labels))
        if ll < best_ll:
            best_ll = ll
            best_t = float(t)
    return best_t


def evaluate_probabilities(
    y_true: np.ndarray,
    probs_raw: np.ndarray,
    temp: float | None = None,
    probs_cal: np.ndarray | None = None,
    use_cal_for_preds: bool = False,
) -> dict[str, float]:
    """Compute raw and temperature-calibrated metrics identically for every model."""
    p_raw = normalize_probs(probs_raw)
    n_classes = p_raw.shape[1]
    if n_classes < 2:
        raise ValueError("Classification evaluation requires at least 2 classes.")
    labels = np.arange(n_classes)

    if probs_cal is not None:
        p_cal = normalize_probs(probs_cal)
        temp_val = float(temp) if temp is not None else 1.0
    elif temp is not None:
        p_cal = apply_temperature_to_probs(p_raw, temp)
        temp_val = float(temp)
    else:
        p_cal = p_raw
        temp_val = 1.0

    p_eval = p_cal if use_cal_for_preds else p_raw
    preds = np.argmax(p_eval, axis=1)

    metrics: dict[str, float] = {
        "acc": float(accuracy_score(y_true, preds)),
        "logloss_raw": float(log_loss(y_true, p_raw, labels=labels)),
        "ece_raw": expected_calibration_error(y_true, p_raw),
        "brier_raw": brier_score(y_true, p_raw),
        "temp_cal": temp_val,
        "logloss_cal": float(log_loss(y_true, p_cal, labels=labels)),
        "ece_cal": expected_calibration_error(y_true, p_cal),
        "brier_cal": brier_score(y_true, p_cal),
    }
    if n_classes == 2:
        try:
            metrics["auc"] = float(roc_auc_score(y_true, p_eval[:, 1]))
        except ValueError:
            metrics["auc"] = float("nan")
    else:
        try:
            metrics["auc"] = float(
                roc_auc_score(y_true, p_eval, multi_class="ovr", average="macro")
            )
        except ValueError:
            metrics["auc"] = float("nan")
    return metrics


def aggregate_unique_clusters(
    records: list[dict],
    metric: str,
    model_names: list[str],
    exclude_flagged: bool = True,
) -> dict[str, dict[str, float]]:
    """Aggregate task records into unique source-dataset clusters before inference.

    Prevents duplicate views (e.g., covertype 337 & 334, default-credit 337 & 334)
    from double-counting in mean deltas and significance tests.
    """
    grouped: dict[str, dict[str, list[float]]] = {}
    for rec in records:
        if exclude_flagged and rec.get("flagged_leakage_or_drift", rec.get("flagged", False)):
            continue
        cname = rec.get("source_cluster") or source_cluster_name(
            rec.get("dataset_name", rec.get("dataset", ""))
        )
        res = rec.get("mean_results", rec.get("results", {}))
        for m in model_names:
            if m in res and metric in res[m]:
                val = float(res[m][metric])
                if np.isfinite(val):
                    grouped.setdefault(cname, {}).setdefault(m, []).append(val)

    out: dict[str, dict[str, float]] = {}
    for cname, mdict in sorted(grouped.items()):
        if all(m in mdict for m in model_names):
            out[cname] = {m: float(np.mean(mdict[m])) for m in model_names}
    return out


def paired_bootstrap_ci(
    a: np.ndarray,
    b: np.ndarray,
    n_resamples: int = 10000,
    alpha: float = 0.05,
    seed: int = 42,
) -> tuple[float, float, float]:
    """Paired cluster bootstrap mean difference (a - b) and (1 - alpha) percentile CI."""
    arr_a = np.asarray(a, dtype=np.float64)
    arr_b = np.asarray(b, dtype=np.float64)
    mask = np.isfinite(arr_a) & np.isfinite(arr_b)
    diff = arr_a[mask] - arr_b[mask]
    n = len(diff)
    if n == 0:
        return float("nan"), float("nan"), float("nan")
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_resamples, n))
    boot_means = diff[idx].mean(axis=1)
    lo = float(np.quantile(boot_means, alpha / 2.0))
    hi = float(np.quantile(boot_means, 1.0 - alpha / 2.0))
    return float(diff.mean()), lo, hi


def wilcoxon_holm_tests(
    target_scores: np.ndarray,
    baselines: dict[str, np.ndarray],
) -> dict[str, dict[str, float]]:
    """Two-sided paired Wilcoxon signed-rank tests with Holm-Bonferroni correction."""
    t_arr = np.asarray(target_scores, dtype=np.float64)
    names = list(baselines.keys())
    raw_p: list[float] = []
    n_valids: list[int] = []
    for name in names:
        b_arr = np.asarray(baselines[name], dtype=np.float64)
        mask = np.isfinite(t_arr) & np.isfinite(b_arr)
        diff = t_arr[mask] - b_arr[mask]
        n_valids.append(int(mask.sum()))
        if len(diff) == 0 or np.all(np.abs(diff) < 1e-12):
            raw_p.append(1.0)
        else:
            try:
                _, p = wilcoxon(diff, alternative="two-sided", zero_method="wilcox")
                raw_p.append(float(p) if np.isfinite(p) else 1.0)
            except ValueError:
                raw_p.append(1.0)

    # Holm-Bonferroni step-down adjustment
    m = len(names)
    order = np.argsort(raw_p)
    adj_p = np.ones(m, dtype=np.float64)
    running_max = 0.0
    for rank_i, idx in enumerate(order):
        val = min(1.0, raw_p[idx] * (m - rank_i))
        running_max = max(running_max, val)
        adj_p[idx] = running_max

    out: dict[str, dict[str, float]] = {}
    for i, name in enumerate(names):
        mean_d, ci_lo, ci_hi = paired_bootstrap_ci(t_arr, baselines[name])
        out[name] = {
            "n_valid": float(n_valids[i]),
            "mean_delta": mean_d,
            "ci95_lo": ci_lo,
            "ci95_hi": ci_hi,
            "p_raw": float(raw_p[i]),
            "p_holm": float(adj_p[i]),
        }
    return out


def friedman_rank_test(score_matrix: np.ndarray) -> tuple[float, float]:
    """Friedman omnibus test over finite rows of shape (n_clusters, n_models)."""
    mat = np.asarray(score_matrix, dtype=np.float64)
    if mat.ndim != 2 or mat.shape[1] < 3:
        return float("nan"), float("nan")
    mat = mat[np.all(np.isfinite(mat), axis=1)]
    if mat.shape[0] < 3:
        return float("nan"), float("nan")
    try:
        stat, p = friedmanchisquare(*[mat[:, j] for j in range(mat.shape[1])])
        return float(stat), float(p)
    except ValueError:
        return float("nan"), float("nan")
