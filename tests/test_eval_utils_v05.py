"""Unit tests for shared evaluation metrics, calibration, clustering, and inference (`eval_utils.py`)."""

from __future__ import annotations

import numpy as np

from neuro_decision.eval_utils import (
    aggregate_unique_clusters,
    align_proba_to_classes,
    apply_temperature_to_probs,
    evaluate_probabilities,
    fit_temperature_on_probs,
    friedman_rank_test,
    paired_bootstrap_ci,
    source_cluster_name,
    wilcoxon_holm_tests,
)


def test_temperature_scaling_improves_overconfident_probs() -> None:
    rng = np.random.default_rng(0)
    n = 600
    logits = rng.normal(0.0, 1.2, size=(n, 2))
    true_p = np.exp(logits - logits.max(axis=1, keepdims=True))
    true_p /= true_p.sum(axis=1, keepdims=True)
    y = (rng.uniform(size=n) < true_p[:, 1]).astype(np.int64)

    # Artificially overconfident probabilities (temperature 0.5 applied)
    overconf = apply_temperature_to_probs(true_p, 0.5)
    t_fit = fit_temperature_on_probs(y[:300], overconf[:300])
    assert t_fit > 1.0, f"Expected T > 1.0 for overconfident probs, got {t_fit}"

    m = evaluate_probabilities(y[300:], overconf[300:], temp=t_fit)
    assert m["logloss_cal"] < m["logloss_raw"]
    assert m["ece_cal"] < m["ece_raw"]
    assert 0.0 <= m["acc"] <= 1.0
    assert 0.0 <= m["auc"] <= 1.0


def test_unique_cluster_aggregation_merges_duplicates() -> None:
    assert source_cluster_name("default-of-credit-card-clients") == "default-credit"
    assert source_cluster_name("covertype") == "covertype"

    records = [
        {
            "dataset_name": "covertype",
            "suite_id": 337,
            "flagged_leakage_or_drift": False,
            "mean_results": {"A": {"acc": 0.85}, "B": {"acc": 0.81}},
        },
        {
            "dataset_name": "covertype",
            "suite_id": 334,
            "flagged_leakage_or_drift": False,
            "mean_results": {"A": {"acc": 0.89}, "B": {"acc": 0.83}},
        },
        {
            "dataset_name": "default-of-credit-card-clients",
            "suite_id": 337,
            "flagged_leakage_or_drift": False,
            "mean_results": {"A": {"acc": 0.72}, "B": {"acc": 0.71}},
        },
        {
            "dataset_name": "default-of-credit-card-clients",
            "suite_id": 334,
            "flagged_leakage_or_drift": False,
            "mean_results": {"A": {"acc": 0.74}, "B": {"acc": 0.73}},
        },
        {
            "dataset_name": "electricity",
            "suite_id": 337,
            "flagged_leakage_or_drift": True,
            "mean_results": {"A": {"acc": 0.82}, "B": {"acc": 0.90}},
        },
        {
            "dataset_name": "Higgs",
            "suite_id": 337,
            "flagged_leakage_or_drift": False,
            "mean_results": {"A": {"acc": 0.71}, "B": {"acc": 0.71}},
        },
    ]
    clusters = aggregate_unique_clusters(records, "acc", ["A", "B"], exclude_flagged=True)
    assert set(clusters.keys()) == {"covertype", "default-credit", "Higgs"}
    assert np.isclose(clusters["covertype"]["A"], 0.87)
    assert np.isclose(clusters["default-credit"]["B"], 0.72)


def test_bootstrap_wilcoxon_holm_and_friedman() -> None:
    a = np.array([0.82, 0.75, 0.91, 0.84, 0.78, 0.86, 0.79, 0.88, 0.83, 0.80])
    b = a - 0.02
    c = a - 0.005

    mean_d, lo, hi = paired_bootstrap_ci(a, b, n_resamples=2000, seed=0)
    assert np.isclose(mean_d, 0.02)
    assert lo > 0.0 and hi > 0.0

    res = wilcoxon_holm_tests(a, {"B": b, "C": c})
    assert res["B"]["p_raw"] < 0.01
    assert res["B"]["p_holm"] >= res["B"]["p_raw"]
    assert res["C"]["p_holm"] >= res["C"]["p_raw"]

    stat, p_f = friedman_rank_test(np.column_stack([a, b, c]))
    assert np.isfinite(stat) and p_f < 0.01


def test_audit25_class_alignment_and_nan_safety() -> None:
    # P0-4: noncontiguous/missing model classes aligned to global 0..n_classes-1
    p_sub = np.array([[0.8, 0.2], [0.1, 0.9]])
    aligned = align_proba_to_classes(p_sub, np.array([0, 2]), n_classes=3)
    assert aligned.shape == (2, 3)
    assert aligned[0, 0] > 0.75 and aligned[0, 1] < 1e-5 and aligned[0, 2] > 0.15
    assert np.allclose(aligned.sum(axis=1), 1.0)

    # P0-5: NaNs in paired arrays do NOT produce NaN p-values or crash bootstrap/Friedman
    a_nan = np.array([0.82, np.nan, 0.91, 0.84, 0.78, 0.86, 0.79, 0.88])
    b_nan = np.array([0.80, 0.75, 0.89, 0.82, 0.76, 0.84, 0.77, 0.86])
    res = wilcoxon_holm_tests(a_nan, {"B": b_nan})
    assert int(res["B"]["n_valid"]) == 7
    assert np.isfinite(res["B"]["p_raw"]) and np.isfinite(res["B"]["ci95_lo"])

    stat, p_f = friedman_rank_test(np.column_stack([a_nan, b_nan, b_nan - 0.01]))
    assert np.isfinite(stat) and np.isfinite(p_f)


if __name__ == "__main__":
    test_temperature_scaling_improves_overconfident_probs()
    test_unique_cluster_aggregation_merges_duplicates()
    test_bootstrap_wilcoxon_holm_and_friedman()
    test_audit25_class_alignment_and_nan_safety()
    print("ALL eval_utils v0.5 TESTS PASSED!")
