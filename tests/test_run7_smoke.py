"""CPU smoke tests for Run 7 Modern Baselines notebook (`notebooks/run7_modern_baselines_kaggle.ipynb`).

Runs the REAL per-fold function (`run_modern_baselines_fold`) loaded directly from the
generated notebook on tiny binary and 3-class tables with numeric NaNs and a categorical
column (including missing and unseen test categories).

Models whose packages are not installed locally (`tabm`, `rtdl_num_embeddings`, `tabicl`)
are verified to disable cleanly (`status == 'disabled'`); `TabM-mini (official)`'s
preprocessing helper (`_prepare_official_tabm_arrays`) is also exercised directly.

Runnable with either `.venv/bin/python tests/test_run7_smoke.py` or `pytest`.
"""

from __future__ import annotations

import ast
import json
import math
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
NB_PATH = ROOT / "notebooks" / "run7_modern_baselines_kaggle.ipynb"

REQUIRED_METRIC_KEYS = {
    "acc",
    "auc",
    "logloss_raw",
    "logloss_cal",
    "ece_raw",
    "ece_cal",
    "brier_raw",
    "brier_cal",
    "temp_cal",
    "mns_raw",
    "mns_cal",
    "fit_s",
    "pred_s",
    "peak_vram_mb",
    "best_iter",
    "n_params",
    "library_version",
    "checkpoint",
    "used_gpu",
    "device",
    "validation_mode",
    "calibration_mode",
}


def _load_notebook_namespace() -> dict:
    nb = json.loads(NB_PATH.read_text())
    code_cells = [c for c in nb["cells"] if c["cell_type"] == "code"]
    # Cell 0=setup(install+CUDA), Cell 1=eval_utils, Cell 2=runner, Cell 3=loop, Cell 4=summary
    ns: dict = {}
    for idx in (1, 2):
        src = "".join(code_cells[idx]["source"])
        exec(compile(src, f"run7_code_cell_{idx}.py", "exec"), ns)
    return ns


def _make_tiny_table(n_rows: int, n_classes: int, seed: int):
    rng = np.random.default_rng(seed)
    y = np.arange(n_rows) % n_classes
    rng.shuffle(y)

    # Informative numerical features with mild class separation + injected NaNs
    x0 = rng.normal(loc=y * 1.2, scale=1.0, size=n_rows)
    x1 = rng.normal(loc=-y * 0.8, scale=1.0, size=n_rows)
    x2 = rng.uniform(-2.0, 2.0, size=n_rows) + 0.5 * y
    x3 = np.full(n_rows, 7.0)  # Constant numeric column to test robustness
    x0[rng.random(n_rows) < 0.05] = np.nan
    x1[rng.random(n_rows) < 0.05] = np.nan

    # One categorical column correlated with class + missing values
    cats = np.array(["cat_a", "cat_b", "cat_c", "cat_d"], dtype=object)
    cat_idx = (y + rng.integers(0, 2, size=n_rows)) % len(cats)
    cat_col = cats[cat_idx].astype(object)
    cat_col[rng.random(n_rows) < 0.05] = np.nan

    df = pd.DataFrame(
        {
            "f0": x0,
            "f1": x1,
            "f2": x2,
            "f3": x3,
            "f4": pd.Series(cat_col, dtype=object),
        }
    )
    return df, y.astype(np.int64), ["f4"], ["f0", "f1", "f2", "f3"]


class TestRun7NotebookSmoke(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        assert NB_PATH.exists(), f"Missing notebook at {NB_PATH}; run builder first."
        cls.nb = json.loads(NB_PATH.read_text())
        cls.ns = _load_notebook_namespace()
        cls.disabled_models, cls.model_versions = cls.ns["detect_model_availability"]()
        print("\n[smoke] Detected model availability:")
        for m in cls.ns["MODEL_NAMES"]:
            if m in cls.disabled_models:
                print(f"  [DISABLED] {m}: {cls.disabled_models[m]}")
            else:
                print(f"  [ENABLED ] {m}: {cls.model_versions[m]}")

    def test_all_notebook_cells_compile(self):
        code_cells = [c for c in self.nb["cells"] if c["cell_type"] == "code"]
        self.assertEqual(len(code_cells), 5)
        for i, cell in enumerate(code_cells):
            src = "".join(cell["source"])
            ast.parse(src, filename=f"cell_{i}.py")
            compile(src, f"cell_{i}.py", "exec")
        self.assertEqual(len(self.ns["TABARENA_26_TASKS"]), 26)
        self.assertEqual(
            self.ns["MODEL_NAMES"],
            ["TabPFNv2", "RealMLP-TD", "TabM-mini (official)", "TabICL"],
        )

    def test_openml_date_string_parsing(self):
        df = pd.DataFrame(
            {
                "num_col": [1.0, 2.0, 3.0, 4.0],
                "Dt_Customer": ["04-09-2012", "08-03-2014", "21-08-2013", "10-02-2014"],
                "cat_col": ["a", "b", "a", None],
            }
        )
        y_ser = pd.Series(["yes", "no", "yes", None])
        X_clean, y_enc, cat_cols, num_cols, n_classes = self.ns["prepare_openml_dataframe"](
            df, y_ser, [False, False, True], list(df.columns), dataset_name="synthetic_dates"
        )
        self.assertEqual(len(X_clean), 3)
        self.assertEqual(n_classes, 2)
        self.assertEqual(num_cols, ["f0", "f1"])
        self.assertEqual(cat_cols, ["f2"])
        self.assertTrue(np.all(np.isfinite(X_clean["f1"].to_numpy())))

    def test_official_tabm_preprocessing_edge_cases(self):
        prep = self.ns["_prepare_official_tabm_arrays"]
        df, _, cat_cols, num_cols = _make_tiny_table(n_rows=120, n_classes=3, seed=7)
        X_tr, X_val, X_te = df.iloc[:70].copy(), df.iloc[70:90].copy(), df.iloc[90:].copy()
        # Inject unseen category in test
        X_te.iloc[0, X_te.columns.get_loc("f4")] = "brand_new_unseen_cat"

        # Mixed numeric (with NaN + constant f3) + categorical
        xn_tr, xn_val, xn_te, xc_tr, xc_val, xc_te, cards = prep(
            X_tr, X_val, X_te, cat_cols, num_cols, seed=0
        )
        self.assertEqual(xn_tr.shape[1], 3)  # Constant f3 dropped
        self.assertTrue(np.all(np.isfinite(xn_tr)) and np.all(np.isfinite(xn_te)))
        self.assertTrue(np.all(xn_tr.max(axis=0) > xn_tr.min(axis=0)))
        self.assertEqual(len(cards), 1)
        self.assertTrue(0 <= xc_te.min() and xc_te.max() < cards[0])

        # Pure categorical (n_num_features == 0)
        xn_tr0, _, _, xc_tr0, _, _, cards0 = prep(
            X_tr[cat_cols], X_val[cat_cols], X_te[cat_cols], cat_cols, [], seed=0
        )
        self.assertIsNone(xn_tr0)
        self.assertEqual(xc_tr0.shape, (len(X_tr), 1))
        self.assertEqual(len(cards0), 1)

        # Pure numerical (cat_cardinalities == [])
        xn_tr1, _, _, xc_tr1, _, _, cards1 = prep(
            X_tr[num_cols], X_val[num_cols], X_te[num_cols], [], num_cols, seed=0
        )
        self.assertEqual(xn_tr1.shape[1], 3)
        self.assertIsNone(xc_tr1)
        self.assertEqual(cards1, [])

    def test_tabpfn_limit_skip_does_not_subsample(self):
        if "TabPFNv2" in self.disabled_models:
            self.skipTest(f"TabPFNv2 unavailable locally: {self.disabled_models['TabPFNv2']}")
        # 11 classes exceeds TabPFN v2 documented MAX_NUMBER_OF_CLASSES=10 -> must return skipped
        df, y, cat_cols, num_cols = _make_tiny_table(n_rows=110, n_classes=11, seed=11)
        fold_out, _ = self.ns["run_modern_baselines_fold"](
            df.iloc[:66], y[:66],
            df.iloc[66:88], y[66:88],
            df.iloc[88:], y[88:],
            cat_cols=cat_cols,
            num_cols=num_cols,
            n_classes=11,
            seed=0,
            device="cpu",
            disabled_models=self.disabled_models,
            model_versions=self.model_versions,
            models_to_run=["TabPFNv2"],
        )
        self.assertEqual(fold_out["TabPFNv2"]["status"], "skipped")
        self.assertIn("10", fold_out["TabPFNv2"]["reason"])

    def _assert_fold_run(self, n_rows: int, n_classes: int, seed: int):
        df, y, cat_cols, num_cols = _make_tiny_table(n_rows=n_rows, n_classes=n_classes, seed=seed)
        # Split into outer train (70%) and test (30%), then Run 5's exact split_inner_val (85/15)
        n_tr_outer = int(round(0.7 * n_rows))
        X_tr_outer, y_tr_outer = df.iloc[:n_tr_outer].reset_index(drop=True), y[:n_tr_outer]
        X_te_df, y_te = df.iloc[n_tr_outer:].reset_index(drop=True), y[n_tr_outer:]
        # Inject an unseen category into test to verify robustness
        X_te_df.iloc[0, X_te_df.columns.get_loc("f4")] = "unseen_test_level"

        tr_in, val_in = self.ns["split_inner_val"](y_tr_outer, val_fraction=0.15, seed=seed + 101)
        fold_out, prior_nll = self.ns["run_modern_baselines_fold"](
            X_tr_outer.iloc[tr_in], y_tr_outer[tr_in],
            X_tr_outer.iloc[val_in], y_tr_outer[val_in],
            X_te_df, y_te,
            cat_cols=cat_cols,
            num_cols=num_cols,
            n_classes=n_classes,
            seed=seed,
            device="cpu",
            disabled_models=self.disabled_models,
            model_versions=self.model_versions,
        )

        # Round-trip JSONL serialization check
        raw_line = json.dumps({"task_id": 999, "fold": 0, "fold_result": fold_out})
        parsed = json.loads(raw_line)["fold_result"]
        self.assertEqual(set(parsed.keys()), set(self.ns["MODEL_NAMES"]))

        ran_any = False
        for mname in self.ns["MODEL_NAMES"]:
            entry = fold_out[mname]
            if mname in self.disabled_models:
                self.assertEqual(entry["status"], "disabled")
                continue

            self.assertEqual(
                entry["status"],
                "ok",
                msg=f"{mname} failed on {n_classes}-class smoke test: {entry}",
            )
            ran_any = True
            self.assertTrue(REQUIRED_METRIC_KEYS.issubset(entry.keys()))
            for k in (
                "acc",
                "auc",
                "logloss_raw",
                "logloss_cal",
                "ece_raw",
                "ece_cal",
                "brier_raw",
                "brier_cal",
                "temp_cal",
                "mns_raw",
                "mns_cal",
                "fit_s",
                "pred_s",
            ):
                self.assertTrue(math.isfinite(entry[k]), f"{mname}.{k}={entry[k]} not finite")
            self.assertGreater(entry["fit_s"], 0.0)
            self.assertGreater(entry["pred_s"], 0.0)
            self.assertFalse(entry["used_gpu"])
            self.assertTrue(entry["library_version"])
            self.assertTrue(entry["checkpoint"])

            if n_classes == 2:
                self.assertAlmostEqual(entry["mns_raw"], 2.0 * entry["auc"] - 1.0, places=6)
                self.assertAlmostEqual(entry["mns_cal"], 2.0 * entry["auc"] - 1.0, places=6)
            else:
                self.assertAlmostEqual(entry["mns_raw"], 1.0 - entry["logloss_raw"] / prior_nll, places=6)
                self.assertAlmostEqual(entry["mns_cal"], 1.0 - entry["logloss_cal"] / prior_nll, places=6)

            print(
                f"  [smoke C={n_classes}] {mname:<20} acc={entry['acc']:.3f} auc={entry['auc']:.3f} "
                f"mns_cal={entry['mns_cal']:.3f} ll_cal={entry['logloss_cal']:.3f} "
                f"fit={entry['fit_s']:.2f}s pred={entry['pred_s']:.2f}s ckpt={entry['checkpoint']}"
            )

        self.assertTrue(ran_any, "Expected at least one enabled model to run in local smoke test.")

    def test_binary_fold_smoke_cpu(self):
        self._assert_fold_run(n_rows=180, n_classes=2, seed=0)

    def test_multiclass_3class_fold_smoke_cpu(self):
        self._assert_fold_run(n_rows=210, n_classes=3, seed=1)


if __name__ == "__main__":
    unittest.main(verbosity=2)
