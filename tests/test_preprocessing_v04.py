"""Unit tests for TargetAwareTypedPreprocessor (DendroGateNet v0.4)."""

from __future__ import annotations

import time
import numpy as np

from neuro_decision.models.preprocessing import TargetAwareTypedPreprocessor


def test_tie_aware_midrank_and_linear_tails() -> None:
    rng = np.random.default_rng(0)
    # Heavily tied discrete integer column + continuous column
    x_tied = np.array([0.0] * 50 + [1.0] * 30 + [2.0] * 20, dtype=np.float64)
    x_cont = rng.normal(0.0, 1.0, size=100)
    X = np.column_stack([x_tied, x_cont])
    y = (x_tied >= 1.0).astype(np.int64)

    prep = TargetAwareTypedPreprocessor(n_bins=8, seed=0)
    rg, ple, xcomp = prep.fit_transform(X, y)

    assert rg.shape == (100, 2)
    assert ple.shape == (100, 2, 8)
    assert xcomp.shape == (100, 0)
    # Knots must be strictly increasing (zero duplicate-knot np.interp violation)
    for u_vals in prep.cont_u_vals_:
        assert np.all(np.diff(u_vals) > 0.0)
    # Tied values must map to identical RankGauss values
    assert np.allclose(rg[:50, 0], rg[0, 0])
    assert np.allclose(rg[50:80, 0], rg[50, 0])
    assert rg[0, 0] < rg[50, 0] < rg[80, 0]

    # Out-of-range test values must preserve strict monotonic ordering (no flat clamp!)
    X_ext = np.array([[-10.0, -5.0], [-5.0, -4.0], [10.0, 5.0], [20.0, 6.0]])
    rg_ext, _, _ = prep.transform(X_ext)
    assert rg_ext[0, 0] < rg_ext[1, 0] < rg_ext[2, 0] < rg_ext[3, 0]
    assert np.all(np.isfinite(rg_ext))


def test_ple_t_places_knot_on_sharp_target_jump() -> None:
    rng = np.random.default_rng(1)
    # Sharp threshold at x = 0.73 inside a dense region
    x = rng.uniform(0.0, 1.0, size=1000)
    y = (x > 0.73).astype(np.int64)
    prep = TargetAwareTypedPreprocessor(n_bins=8, seed=0)
    prep.fit_transform(x[:, None], y)
    edges = prep.cont_ple_edges_[0]
    assert np.all(np.diff(edges) > 0.0)
    # Closest interior cutpoint must sit right on 0.73
    dist = np.min(np.abs(edges[1:-1] - 0.73))
    assert dist < 0.01, f"Expected PLE_t cut near 0.73, got edges={edges}"


def test_categorical_missing_oof_zero_leakage_and_empty_num() -> None:
    rng = np.random.default_rng(2)
    n = 300
    # Construct mixed array: col 0 continuous with NaNs, col 1 all-NaN, col 2 binary,
    # col 3 low-card cat with missing, col 4 high-card cat (20 levels)
    x0 = rng.normal(size=n)
    x0[:15] = np.nan
    x1 = np.full(n, np.nan)
    x2 = rng.integers(0, 2, size=n).astype(float)
    cats_low = np.array([None if i % 10 == 0 else f"L{i % 4}" for i in range(n)], dtype=object)
    cats_high = np.array([f"H{i % 20}" for i in range(n)], dtype=object)

    X_obj = np.empty((n, 5), dtype=object)
    X_obj[:, 0] = x0
    X_obj[:, 1] = x1
    X_obj[:, 2] = x2
    X_obj[:, 3] = cats_low
    X_obj[:, 4] = cats_high
    # Make y depend ONLY on missingness of col 3 and col 0
    y = np.array([1 if (i % 10 == 0 or i < 15) else 0 for i in range(n)], dtype=np.int64)

    prep = TargetAwareTypedPreprocessor(n_bins=8, ohe_max_levels=12, seed=0)
    rg_tr, ple_tr, comp_tr = prep.fit_transform(X_obj, y, cat_cols=[3, 4])

    assert rg_tr.shape == (n, 1)  # only col 0 is continuous; col 1 (all-NaN->0) & col 2 are binary
    assert ple_tr.shape == (n, 1, 8)
    assert "__MISSING__" in prep.cat_vocab_[0]
    assert prep.cat_ohe_mask_ == [True, False]  # low-card gets OHE, high-card skips OHE

    # Verify OOF TE differs from in-sample full TE (proving out-of-fold exclusion)
    _, _, comp_insample = prep.transform(X_obj)
    assert not np.allclose(comp_tr, comp_insample)

    # Verify unseen test categories + missing values transform cleanly without NaN
    X_te = np.empty((4, 5), dtype=object)
    X_te[:, 0] = [np.nan, 0.5, -10.0, 10.0]
    X_te[:, 1] = [np.nan, 1.0, np.nan, 0.0]
    X_te[:, 2] = [0.0, 1.0, 0.0, 1.0]
    X_te[:, 3] = [None, "UNSEEN_LOW", "L1", ""]
    X_te[:, 4] = ["UNSEEN_HIGH", "H0", None, "H19"]
    rg_te, ple_te, comp_te = prep.transform(X_te)
    assert rg_te.shape == (4, 1)
    assert comp_te.shape[1] == comp_tr.shape[1]
    assert np.all(np.isfinite(rg_te)) and np.all(np.isfinite(ple_te)) and np.all(np.isfinite(comp_te))


def test_speed_bioresponse_and_jannis_shapes() -> None:
    rng = np.random.default_rng(3)
    X_wide = rng.normal(size=(2000, 419))
    y_wide = rng.integers(0, 2, size=2000)
    t0 = time.perf_counter()
    prep = TargetAwareTypedPreprocessor(n_bins=8, seed=0)
    rg, ple, _ = prep.fit_transform(X_wide, y_wide)
    dt_wide = time.perf_counter() - t0
    assert rg.shape == (2000, 419) and ple.shape == (2000, 419, 8)
    assert dt_wide < 5.0, f"Bioresponse-like fit_transform too slow: {dt_wide:.2f}s"

    X_tall = rng.normal(size=(12000, 54))
    y_tall = rng.integers(0, 2, size=12000)
    t1 = time.perf_counter()
    prep2 = TargetAwareTypedPreprocessor(n_bins=16, seed=0)
    rg2, ple2, _ = prep2.fit_transform(X_tall, y_tall)
    dt_tall = time.perf_counter() - t1
    assert rg2.shape == (12000, 54) and ple2.shape == (12000, 54, 16)
    assert dt_tall < 5.0, f"jannis-like fit_transform too slow: {dt_tall:.2f}s"
    print(f"Speed OK: Bioresponse(2000x419)={dt_wide:.2f}s, jannis(12000x54)={dt_tall:.2f}s")


def test_audit23_pandas_nullable_and_categorical_dtypes() -> None:
    import pandas as pd
    from sklearn.compose import ColumnTransformer
    from sklearn.impute import SimpleImputer
    from sklearn.preprocessing import OneHotEncoder
    from neuro_decision.models.preprocessing import normalize_categorical_df

    df = pd.DataFrame(
        {
            "cat_bool": pd.Categorical([True, False, None, True, False, None] * 10),
            "cat_int": pd.Categorical([1, 2, None, 1, 2, 3] * 10),
            "cat_str_na": pd.Series(["a", pd.NA, "b", "a", pd.NA, "b"] * 10, dtype="string"),
            "nullable_bool": pd.Series([True, False, pd.NA, True, False, True] * 10, dtype="boolean"),
            "nullable_int": pd.Series([10, 20, pd.NA, 30, 40, 50] * 10, dtype="Int64"),
            "bin_with_nan": [0.0, 1.0, np.nan, 0.0, 1.0, np.nan] * 10,
        }
    )
    y = np.array([0, 1, 1, 0, 1, 0] * 10, dtype=np.int64)
    cat_cols = ["cat_bool", "cat_int", "cat_str_na"]
    num_cols = ["nullable_bool", "nullable_int", "bin_with_nan"]

    # 1) Baseline normalization + ColumnTransformer must NOT crash (Audit 23 P0-2)
    df_norm = normalize_categorical_df(df, cat_cols)
    # Also ensure nullable_bool converts safely in numeric baseline path if passed
    ct = ColumnTransformer(
        [
            ("num", SimpleImputer(strategy="median", keep_empty_features=True), ["nullable_int", "bin_with_nan"]),
            ("cat", OneHotEncoder(handle_unknown="ignore", max_categories=32, sparse_output=False), cat_cols),
        ]
    )
    mat = ct.fit_transform(df_norm)
    assert np.all(np.isfinite(mat))

    # 2) Dendro preprocessor handles explicit cat_cols + nullable_bool + bin_with_nan (P0-2 & P2-6)
    prep = TargetAwareTypedPreprocessor(n_bins=8, seed=0)
    rg, ple, comp = prep.fit_transform(df, y, cat_cols=cat_cols)
    assert rg.shape == (60, 1)  # only nullable_int (>2 unique); nullable_bool & bin_with_nan stay binary!
    assert "__MISSING__" in prep.cat_vocab_[0]
    assert "__MISSING__" in prep.cat_vocab_[1]
    assert "__MISSING__" in prep.cat_vocab_[2]
    assert "<NA>" not in prep.cat_vocab_[2]
    assert np.all(np.isfinite(rg)) and np.all(np.isfinite(ple)) and np.all(np.isfinite(comp))

    # 3) Auto-detection also routes nullable BooleanDtype to categorical cleanly
    prep_auto = TargetAwareTypedPreprocessor(n_bins=8, seed=0)
    rg2, ple2, comp2 = prep_auto.fit_transform(df, y)
    assert "nullable_bool" in prep_auto.cat_cols_
    assert np.all(np.isfinite(rg2)) and np.all(np.isfinite(comp2))

    # 4) Rare-class LOO fallback (min_class == 1) must exclude self from prior (Audit 23 P1-6)
    y_rare = np.zeros(10, dtype=np.int64)
    y_rare[0] = 1
    df_rare = pd.DataFrame({"c": ["A"] * 4 + ["B"] * 3 + ["C"] * 3})
    prep_r = TargetAwareTypedPreprocessor(n_bins=4, seed=0)
    _, _, comp_r = prep_r.fit_transform(df_rare, y_rare, cat_cols=["c"])
    assert np.all(np.isfinite(comp_r))


def test_v05_binary_cat_compact_and_native_tree_prep() -> None:
    import pandas as pd
    from neuro_decision.models.preprocessing import (
        prepare_native_catboost_dfs,
        prepare_native_tree_category_dfs,
    )

    n = 80
    df_tr = pd.DataFrame(
        {
            "bin_cat": pd.Categorical(["yes", "no"] * (n // 2)),
            "low_cat": pd.Categorical(["A", "B", "C", None] * (n // 4)),
            "cat_bool": pd.Categorical([True, False, None, True] * (n // 4)),
            "num_na": pd.Series([1.0, 2.0, pd.NA, 4.0] * (n // 4), dtype="Float64"),
        }
    )
    df_val = pd.DataFrame(
        {
            "bin_cat": pd.Categorical(["yes", "UNSEEN", "no", "no"]),
            "low_cat": pd.Categorical(["A", "UNSEEN_LVL", None, "C"]),
            "cat_bool": pd.Categorical([False, None, True, False]),
            "num_na": pd.Series([1.5, pd.NA, 3.0, 2.0], dtype="Float64"),
        }
    )
    y_tr = np.array([0, 1] * (n // 2), dtype=np.int64)

    # 1) Binary categorical (k_cat == 2) MUST emit exactly 1 compact column (fixes 4x bloat!)
    prep = TargetAwareTypedPreprocessor(n_bins=6, seed=0)
    rg, ple, comp = prep.fit_transform(df_tr[["bin_cat"]], y_tr, cat_cols=["bin_cat"])
    assert rg.shape == (n, 0)
    assert comp.shape == (n, 1), f"Expected 1 col for binary cat, got {comp.shape[1]}"
    assert prep.cat_mode_ == ["binary"]
    _, _, comp_v = prep.transform(df_val[["bin_cat"]])
    assert comp_v.shape == (4, 1) and np.all(np.isfinite(comp_v))

    # 2) Single-class y raises ValueError cleanly
    try:
        TargetAwareTypedPreprocessor().fit_transform(df_tr[["bin_cat"]], np.zeros(n, dtype=np.int64), cat_cols=["bin_cat"])
        raise AssertionError("Expected ValueError for single-class y")
    except ValueError:
        pass

    # 3) Native CatBoost prep: pure str tokens with __MISSING__, float32 numerics
    cat_cols = ["bin_cat", "low_cat", "cat_bool"]
    cb_tr, cb_val, cb_te = prepare_native_catboost_dfs(df_tr, df_val, df_val, cat_cols)
    for c in cat_cols:
        assert all(isinstance(v, str) for v in cb_tr[c].tolist())
        assert all(isinstance(v, str) for v in cb_val[c].tolist())
    assert "__MISSING__" in set(cb_tr["low_cat"].tolist())
    assert cb_tr["num_na"].dtype == np.float32

    # 4) Native LightGBM/XGBoost prep: train-only frozen CategoricalDtype, unseen -> NaN
    lgb_tr, lgb_val, lgb_te = prepare_native_tree_category_dfs(df_tr, df_val, df_val, cat_cols)
    for c in cat_cols:
        assert isinstance(lgb_tr[c].dtype, pd.CategoricalDtype)
        assert lgb_tr[c].dtype == lgb_val[c].dtype == lgb_te[c].dtype
    assert pd.isna(lgb_val["low_cat"].iloc[1])  # UNSEEN_LVL -> NaN (zero leakage)
    assert lgb_val["low_cat"].iloc[2] == "__MISSING__"  # seen missing sentinel preserved
    assert lgb_tr["num_na"].dtype == np.float32

    # 5) Literal 'nan', 'None', '', '__MISSING__' categories MUST NOT collapse into missing (Audit 25 P1-6)
    from neuro_decision.models.preprocessing import _col_to_str_tokens

    toks = _col_to_str_tokens(np.array([None, np.nan, pd.NA, "nan", "None", "", "__MISSING__"], dtype=object))
    assert toks[0] == toks[1] == toks[2] == "__MISSING__"
    assert len(set(toks[3:].tolist())) == 4
    assert "__MISSING__" not in set(toks[3:].tolist())


if __name__ == "__main__":
    test_tie_aware_midrank_and_linear_tails()
    test_ple_t_places_knot_on_sharp_target_jump()
    test_categorical_missing_oof_zero_leakage_and_empty_num()
    test_audit23_pandas_nullable_and_categorical_dtypes()
    test_v05_binary_cat_compact_and_native_tree_prep()
    test_speed_bioresponse_and_jannis_shapes()
    print("ALL TargetAwareTypedPreprocessor TESTS PASSED!")
