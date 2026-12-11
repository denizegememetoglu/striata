"""Verification Step 3: CPU smoke tests for all three Run 6 notebooks (6a, 6b, 6c).

Executes the REAL compiled notebook code cells (preflight, inlined core, shared
runner, and per-task runner) from each generated .ipynb on a tiny synthetic
mixed-type dataset (with categoricals and missing values) for 2 repeats (2 epochs),
writes JSONL, verifies resume skips completed entries, checks Arm D parameter
matching tolerance, gate provenance consistency, distractor prefix & real-vs-distractor
zeroing accounting, and per-arm error isolation.
"""

from __future__ import annotations

import json
import os
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
NB_6A = ROOT / "notebooks/run6_tabarena26_controls_kaggle.ipynb"
NB_6B = ROOT / "notebooks/run6_grinsztajn_controls_kaggle.ipynb"
NB_6C = ROOT / "notebooks/run6_distractor_kaggle.ipynb"


def _exec_notebook_cells(nb_path: Path) -> dict:
    """Execute cells 1..4 of a Run 6 notebook on CPU with RUN6_SKIP_MAIN=1."""
    os.environ["RUN6_ALLOW_CPU"] = "1"
    os.environ["RUN6_SKIP_MAIN"] = "1"
    nb = json.loads(nb_path.read_text())
    ns: dict = {}
    code_cells = [c for c in nb["cells"] if c["cell_type"] == "code"]
    assert len(code_cells) >= 4, f"Expected >=4 code cells in {nb_path}"
    for idx, cell in enumerate(code_cells[:4]):
        src = "".join(cell["source"])
        exec(compile(src, f"{nb_path.name}#code_cell_{idx}", "exec"), ns)
    assert "MODEL_SOURCE_SHA256" in ns
    assert "run_run6_fold" in ns
    return ns


def _make_tiny_mixed_df(seed: int = 42, n_rows: int = 120):
    rng = np.random.default_rng(seed)
    x0 = rng.normal(size=n_rows)
    x1 = rng.normal(size=n_rows)
    x1[rng.random(n_rows) < 0.12] = np.nan
    x2 = rng.integers(0, 2, size=n_rows).astype(np.float64)
    x3 = rng.normal(size=n_rows)
    c0 = pd.Categorical(rng.choice(["alpha", "beta", "gamma", "delta"], size=n_rows))
    c1 = rng.choice(["low", "high"], size=n_rows)

    score = 1.3 * x0 - 0.8 * np.nan_to_num(x1, nan=0.0) + 0.6 * x2 + (c1 == "high") * 0.9
    y = (score + rng.normal(scale=0.6, size=n_rows) > 0.2).astype(np.int64)

    X_df = pd.DataFrame({"f0": x0, "f1": x1, "f2": x2, "f3": x3, "f4": c0, "f5": c1})
    aligned_cat_mask = [False, False, False, False, True, True]
    cat_cols = ["f4", "f5"]
    num_cols = ["f0", "f1", "f2", "f3"]
    return X_df, y, aligned_cat_mask, cat_cols, num_cols, 2


def _assert_provenance_valid(prov: dict, n_raw_expected: int, n_real_expected: int | None = None):
    n_gated = prov["n_gated_cols"]
    mapping = prov["eng_col_to_raw_idx"]
    assert len(mapping) == n_gated, f"len(mapping)={len(mapping)} != n_gated={n_gated}"
    assert prov["n_raw_features"] == n_raw_expected
    assert all(0 <= r < n_raw_expected for r in mapping)
    assert set(mapping) == set(range(n_raw_expected)), "Mapping must cover every raw feature"
    assert prov["n_exact_zero_gates"] == len(prov["zero_gate_col_indices"]) <= n_gated
    assert prov["n_raw_features_fully_zeroed"] == len(prov["fully_zeroed_raw_indices"]) <= n_raw_expected
    if n_real_expected is not None:
        assert prov["n_real_raw_features"] == n_real_expected
        assert prov["n_distractor_raw_features"] == n_raw_expected - n_real_expected
        assert (
            prov["n_real_raw_features_fully_zeroed"]
            + prov["n_distractor_raw_features_fully_zeroed"]
            == prov["n_raw_features_fully_zeroed"]
        )


def _assert_pm_tolerance(rec: dict):
    pa = rec["arm_a_n_params"]
    pd_ = rec["arm_d_n_params"]
    h_pm = rec["hidden_dim_pm"]
    assert pa is not None and pd_ is not None and h_pm is not None and h_pm >= 1
    ratio = pd_ / pa
    assert ratio <= 1.05 + 1e-9, f"Arm D exceeded +5% cap: {pd_} vs {pa} (ratio={ratio:.4f})"
    assert rec["models"]["TabM-mini-PM"]["hidden_dim_pm"] == h_pm
    assert int(rec["models"]["TabM-mini-PM"]["n_params"]) == pd_
    assert int(rec["models"]["GateTabM v0.5 (Trunk)"]["n_params"]) == pa
    return pa, pd_, h_pm, ratio


def test_smoke_notebook_6a():
    ns = _exec_notebook_cells(NB_6A)
    X_df, y, _, cat_cols, num_cols, n_classes = _make_tiny_mixed_df(seed=11)

    with tempfile.TemporaryDirectory() as tmp:
        out_path = Path(tmp) / "smoke_6a.jsonl"
        completed, records = set(), []
        state = {"t_start": 0.0, "done": 0, "to_run": 4}

        new1 = ns["run_tabarena_task_folds"](
            task_id=999001,
            expected_name="synth_6a",
            dataset_name="synth_6a",
            X_df=X_df,
            y=y,
            cat_cols=cat_cols,
            num_cols=num_cols,
            n_classes=n_classes,
            repeats=[0, 1],
            n_folds=2,
            out_path=out_path,
            completed=completed,
            records=records,
            session_state=state,
            neural_epochs=2,
            neural_patience=2,
            device="cpu",
        )
        assert len(new1) == 4
        lines_1 = [json.loads(ln) for ln in out_path.read_text().splitlines() if ln.strip()]
        assert len(lines_1) == 4

        # Exercise resume from disk
        comp2, recs2 = ns["load_completed_run6a"](out_path)
        assert len(comp2) == 4
        new2 = ns["run_tabarena_task_folds"](
            task_id=999001,
            expected_name="synth_6a",
            dataset_name="synth_6a",
            X_df=X_df,
            y=y,
            cat_cols=cat_cols,
            num_cols=num_cols,
            n_classes=n_classes,
            repeats=[0, 1],
            n_folds=2,
            out_path=out_path,
            completed=comp2,
            records=recs2,
            session_state={"t_start": 0.0, "done": 0, "to_run": 1},
            neural_epochs=2,
            neural_patience=2,
            device="cpu",
        )
        assert len(new2) == 0, "Resume must skip all already-logged lines"
        assert len(out_path.read_text().splitlines()) == 4

        ratios = []
        for rec in lines_1:
            assert rec["errors"] == {}
            assert rec["seed"] == rec["fold"] + 1000 * rec["repeat"]
            models = rec["models"]
            if rec["repeat"] == 0:
                for tm in ("CatBoost (Native)", "LightGBM (Native)", "XGBoost (Native)", "RandomForest"):
                    assert tm in models and models[tm]["status"] == "ok"
            else:
                for tm in ("CatBoost (Native)", "LightGBM (Native)", "XGBoost (Native)", "RandomForest"):
                    assert tm not in models
            for nm in (
                "GateTabM v0.5 (Trunk)",
                "GateTabM v0.5 + KRF",
                "GateTabM-NoGate (Trunk)",
                "GateTabM-NoGate + KRF",
                "TabM-mini",
                "TabM-mini + KRF",
                "TabM-mini-PM",
                "TabM-mini-PM + KRF",
            ):
                assert nm in models and models[nm]["status"] == "ok"
                for req_k in ("acc", "auc", "logloss_raw", "logloss_cal", "ece_cal", "brier_cal", "mns_raw", "mns_cal", "fit_s", "pred_s", "peak_vram_mb", "n_params"):
                    assert req_k in models[nm]
            pa, pd_, h_pm, rat = _assert_pm_tolerance(rec)
            ratios.append((pa, pd_, h_pm, rat))
            _assert_provenance_valid(models["GateTabM v0.5 (Trunk)"]["gate_provenance"], X_df.shape[1])
            ng_prov = models["GateTabM-NoGate (Trunk)"]["gate_provenance"]
            _assert_provenance_valid(ng_prov, X_df.shape[1])
            assert ng_prov["n_exact_zero_gates"] == 0
            assert ng_prov["n_raw_features_fully_zeroed"] == 0

    print(f"PASS smoke_6a: 4 records written, resume skipped 4/4, PM sample={ratios[0]}")


def test_smoke_notebook_6b():
    ns = _exec_notebook_cells(NB_6B)
    X_df, y, _, cat_cols, num_cols, n_classes = _make_tiny_mixed_df(seed=22)

    with tempfile.TemporaryDirectory() as tmp:
        out_path = Path(tmp) / "smoke_6b.jsonl"
        completed, records = set(), []
        state = {"t_start": 0.0, "done": 0, "to_run": 4}

        new1 = ns["run_grinsztajn_task_folds"](
            suite_id=334,
            task_id=999002,
            dataset_name="synth_6b",
            X_df=X_df,
            y=y,
            cat_cols=cat_cols,
            num_cols=num_cols,
            n_classes=n_classes,
            repeats=[0, 1],
            n_folds=2,
            out_path=out_path,
            completed=completed,
            records=records,
            session_state=state,
            neural_epochs=2,
            neural_patience=2,
            device="cpu",
        )
        assert len(new1) == 4
        comp2, recs2 = ns["load_completed_run6b"](out_path)
        new2 = ns["run_grinsztajn_task_folds"](
            suite_id=334,
            task_id=999002,
            dataset_name="synth_6b",
            X_df=X_df,
            y=y,
            cat_cols=cat_cols,
            num_cols=num_cols,
            n_classes=n_classes,
            repeats=[0, 1],
            n_folds=2,
            out_path=out_path,
            completed=comp2,
            records=recs2,
            session_state={"t_start": 0.0, "done": 0, "to_run": 1},
            neural_epochs=2,
            neural_patience=2,
            device="cpu",
        )
        assert len(new2) == 0
        lines = [json.loads(ln) for ln in out_path.read_text().splitlines() if ln.strip()]
        assert len(lines) == 4
        for rec in lines:
            assert rec["suite_id"] == 334
            assert rec["errors"] == {}
            _assert_pm_tolerance(rec)
            _assert_provenance_valid(rec["models"]["GateTabM v0.5 (Trunk)"]["gate_provenance"], X_df.shape[1])

    print("PASS smoke_6b: 4 records written, resume skipped 4/4")


def test_smoke_notebook_6c_and_provenance_and_error_isolation():
    ns = _exec_notebook_cells(NB_6C)
    X_df, y, aligned_cat_mask, _, _, n_classes = _make_tiny_mixed_df(seed=33)
    d_real = X_df.shape[1]

    # Verify r=1 distractors are an exact prefix of r=3 distractors with preserved dtypes & cat flags
    pool = ns["build_distractor_pool"](X_df, aligned_cat_mask, task_id=363623, max_ratio=3)
    X_r1, mask_r1, _, _, d1, nd1 = ns["apply_distractor_ratio"](X_df, aligned_cat_mask, pool, ratio=1)
    X_r3, mask_r3, _, _, d3, nd3 = ns["apply_distractor_ratio"](X_df, aligned_cat_mask, pool, ratio=3)
    assert d1 == d3 == d_real and nd1 == d_real and nd3 == 3 * d_real
    assert mask_r1 == mask_r3[: 2 * d_real]
    for col in X_r1.columns:
        assert str(X_r1[col].dtype) == str(X_r3[col].dtype)
        s1 = X_r1[col].astype(object).fillna("__NA__").to_numpy()
        s3 = X_r3[col].astype(object).fillna("__NA__").to_numpy()
        assert np.array_equal(s1, s3), f"Prefix mismatch on column {col}"

    with tempfile.TemporaryDirectory() as tmp:
        out_path = Path(tmp) / "smoke_6c.jsonl"
        completed, records = set(), []
        state = {"t_start": 0.0, "done": 0, "to_run": 8}

        new1 = ns["run_distractor_task_grid"](
            task_id=363623,
            expected_name="synth_6c",
            dataset_name="synth_6c",
            X_df=X_df,
            y=y,
            aligned_cat_mask=aligned_cat_mask,
            n_classes=n_classes,
            ratios=[0, 1],
            repeats=[0, 1],
            n_folds=2,
            out_path=out_path,
            completed=completed,
            records=records,
            session_state=state,
            neural_epochs=2,
            neural_patience=2,
            device="cpu",
        )
        assert len(new1) == 8
        comp2, recs2 = ns["load_completed_run6c"](out_path)
        new2 = ns["run_distractor_task_grid"](
            task_id=363623,
            expected_name="synth_6c",
            dataset_name="synth_6c",
            X_df=X_df,
            y=y,
            aligned_cat_mask=aligned_cat_mask,
            n_classes=n_classes,
            ratios=[0, 1],
            repeats=[0, 1],
            n_folds=2,
            out_path=out_path,
            completed=comp2,
            records=recs2,
            session_state={"t_start": 0.0, "done": 0, "to_run": 1},
            neural_epochs=2,
            neural_patience=2,
            device="cpu",
        )
        assert len(new2) == 0
        lines = [json.loads(ln) for ln in out_path.read_text().splitlines() if ln.strip()]
        assert len(lines) == 8
        pm_stats = []
        for rec in lines:
            assert rec["errors"] == {}
            r = rec["ratio"]
            expected_raw = d_real + int(round(r * d_real))
            assert rec["n_features_raw"] == expected_raw
            assert rec["n_real_raw_features"] == d_real
            assert rec["n_distractor_raw_features"] == int(round(r * d_real))
            for tree_m in ("LightGBM (Native)", "XGBoost (Native)"):
                assert tree_m in rec["models"] and rec["models"][tree_m]["status"] == "ok"
            assert "CatBoost (Native)" not in rec["models"]
            pm_stats.append(_assert_pm_tolerance(rec))
            _assert_provenance_valid(
                rec["models"]["GateTabM v0.5 (Trunk)"]["gate_provenance"],
                n_raw_expected=expected_raw,
                n_real_expected=d_real,
            )

    # Explicitly test partial vs full raw-feature zeroing logic in build_gate_provenance
    prep = ns["TargetAwareTypedPreprocessor"](n_bins=4, seed=0)
    rg, _, comp = prep.fit_transform(X_r1, y, cat_cols=[c for c, m in zip(X_r1.columns, mask_r1) if m])
    mod = ns["_GateTabMModule"](
        d_cont=rg.shape[1], d_compact=comp.shape[1], n_bins=4, n_classes=2, hidden_dim=16, n_layers=1, n_members=2
    )
    eng_map = prep.gated_col_to_raw_idx_
    # Pick raw feature 1 (continuous with NaNs -> 2 engineered cols: cont + missingness) and a distractor feature
    raw_1_cols = [i for i, r in enumerate(eng_map) if r == 1]
    dist_raw = d_real  # first distractor raw feature
    dist_cols = [i for i, r in enumerate(eng_map) if r == dist_raw]
    assert len(raw_1_cols) >= 2 and len(dist_cols) >= 1
    with ns["torch"].no_grad():
        mod.g_global.fill_(0.5)
        mod.g_global[raw_1_cols[0]] = 0.0  # partial zeroing -> NOT fully zeroed
        for e in dist_cols:
            mod.g_global[e] = 0.0  # full zeroing of distractor raw feature
    prov_synth = ns["augment_provenance_for_distractors"](ns["build_gate_provenance"](prep, mod), d_real)
    assert 1 not in prov_synth["fully_zeroed_raw_indices"]
    assert dist_raw in prov_synth["fully_zeroed_raw_indices"]
    assert prov_synth["n_real_raw_features_fully_zeroed"] == 0
    assert prov_synth["n_distractor_raw_features_fully_zeroed"] == 1

    # Test per-arm error isolation: break LightGBM temporarily and confirm other arms still succeed
    orig_prep_tree = ns["prepare_native_tree_category_dfs"]
    def _boom(*args, **kwargs):
        raise RuntimeError("injected_tree_prep_failure")
    ns["prepare_native_tree_category_dfs"] = _boom
    try:
        cat_cols_0 = [c for c, m in zip(X_df.columns, aligned_cat_mask) if m]
        num_cols_0 = [c for c, m in zip(X_df.columns, aligned_cat_mask) if not m]
        m_out, meta = ns["run_run6_fold"](
            X_df.iloc[:80], y[:80], X_df.iloc[80:100], y[80:100], X_df.iloc[100:], y[100:],
            cat_cols=cat_cols_0, num_cols=num_cols_0, n_classes=2, seed=0,
            include_trees=("lightgbm",), neural_epochs=2, neural_patience=2, device="cpu",
        )
        assert m_out["LightGBM (Native)"]["status"] == "error"
        assert "injected_tree_prep_failure" in meta["errors"]["LightGBM (Native)"]
        assert m_out["GateTabM v0.5 (Trunk)"]["status"] == "ok"
        assert m_out["TabM-mini-PM"]["status"] == "ok"
    finally:
        ns["prepare_native_tree_category_dfs"] = orig_prep_tree

    print(
        f"PASS smoke_6c: 8 records written, resume skipped 8/8, prefix verified, "
        f"PM sample={pm_stats[-1]}, partial-vs-full zeroing & error isolation verified"
    )


if __name__ == "__main__":
    test_smoke_notebook_6a()
    test_smoke_notebook_6b()
    test_smoke_notebook_6c_and_provenance_and_error_isolation()
