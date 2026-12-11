"""Verification Step 2: Frozen-behaviour check against git HEAD without git stash.

Loads the committed HEAD versions of preprocessing.py, krf.py, gate_tabm.py, and
tabm_mini.py via `git show HEAD:<path>` into an isolated module namespace and
verifies bit-identical predictions with default arguments for both
GateTabMClassifier and VanillaTabMMiniTorch on a mixed numeric+categorical
synthetic dataset with a fixed seed.
"""

from __future__ import annotations

import subprocess
import sys
import types
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))


def _load_head_namespace():
    """Load HEAD versions of neuro_decision.models.* into an isolated package namespace."""
    pkg = types.ModuleType("_head_neuro_decision")
    pkg.__path__ = []
    models_pkg = types.ModuleType("_head_neuro_decision.models")
    models_pkg.__path__ = []
    sys.modules["_head_neuro_decision"] = pkg
    sys.modules["_head_neuro_decision.models"] = models_pkg

    files = [
        ("_head_neuro_decision.models.preprocessing", "src/neuro_decision/models/preprocessing.py"),
        ("_head_neuro_decision.models.krf", "src/neuro_decision/models/krf.py"),
        ("_head_neuro_decision.models.gate_tabm", "src/neuro_decision/models/gate_tabm.py"),
        ("_head_neuro_decision.models.tabm_mini", "src/neuro_decision/models/tabm_mini.py"),
    ]
    loaded = {}
    for mod_name, git_path in files:
        src = subprocess.check_output(
            ["git", "show", f"HEAD:{git_path}"], cwd=ROOT, text=True
        )
        src_isolated = src.replace("from neuro_decision.", "from _head_neuro_decision.")
        src_isolated = src_isolated.replace("import neuro_decision.", "import _head_neuro_decision.")
        mod = types.ModuleType(mod_name)
        mod.__file__ = f"HEAD:{git_path}"
        sys.modules[mod_name] = mod
        exec(compile(src_isolated, f"HEAD:{git_path}", "exec"), mod.__dict__)
        loaded[mod_name] = mod
    return loaded


def _make_synthetic_mixed_dataset(seed: int = 123, n_rows: int = 180):
    rng = np.random.default_rng(seed)
    x0 = rng.normal(size=n_rows)
    x1 = rng.normal(size=n_rows)
    x1[rng.random(n_rows) < 0.1] = np.nan  # continuous with missingness
    x2 = rng.integers(0, 2, size=n_rows).astype(np.float64)  # binary numeric
    c0 = rng.choice(["yes", "no"], size=n_rows)  # binary cat
    c1 = rng.choice(["red", "green", "blue", "gold", None], size=n_rows, p=[0.25, 0.25, 0.2, 0.2, 0.1])
    c2 = rng.choice([f"grp_{i}" for i in range(16)], size=n_rows)  # high-card cat

    logits = 1.4 * x0 - 0.9 * np.nan_to_num(x1, nan=0.0) + 0.8 * x2 + (c0 == "yes") * 0.7
    logits += np.where(c1 == "red", 0.6, -0.2)
    probs = 1.0 / (1.0 + np.exp(-logits))
    y = (rng.random(n_rows) < probs).astype(np.int64)

    df = pd.DataFrame({"f0": x0, "f1": x1, "f2": x2, "f3": c0, "f4": c1, "f5": c2})
    cat_cols = ["f3", "f4", "f5"]
    return df, y, cat_cols


def test_frozen_behavior_bit_identical():
    head_mods = _load_head_namespace()
    OldGateTabM = head_mods["_head_neuro_decision.models.gate_tabm"].GateTabMClassifier
    OldTabMMini = head_mods["_head_neuro_decision.models.tabm_mini"].VanillaTabMMiniTorch

    from neuro_decision.models.gate_tabm import GateTabMClassifier as NewGateTabM
    from neuro_decision.models.tabm_mini import VanillaTabMMiniTorch as NewTabMMini

    X_df, y, cat_cols = _make_synthetic_mixed_dataset(seed=123, n_rows=180)
    X_tr, y_tr = X_df.iloc[:110].reset_index(drop=True), y[:110]
    X_val, y_val = X_df.iloc[110:145].reset_index(drop=True), y[110:145]
    X_te = X_df.iloc[145:].reset_index(drop=True)

    # 1) GateTabMClassifier with exact default arguments (only device="cpu" and fixed seed)
    old_gt = OldGateTabM(device="cpu", seed=7)
    old_gt.fit(X_tr, y_tr, cat_cols=cat_cols, X_val=X_val, y_val=y_val)
    old_gt_bundle = old_gt.predict_proba_bundle(X_te)

    new_gt = NewGateTabM(device="cpu", seed=7)
    new_gt.fit(X_tr, y_tr, cat_cols=cat_cols, X_val=X_val, y_val=y_val)
    new_gt_bundle = new_gt.predict_proba_bundle(X_te)

    gt_max_diffs = {}
    for key in ("trunk_raw", "trunk_cal", "krf_raw", "krf_cal"):
        diff = float(np.max(np.abs(old_gt_bundle[key] - new_gt_bundle[key])))
        gt_max_diffs[key] = diff
        assert np.array_equal(old_gt_bundle[key], new_gt_bundle[key]), (
            f"GateTabM {key} drifted! max_abs_diff={diff}"
        )
    assert old_gt.best_temp_ == new_gt.best_temp_
    assert old_gt.best_epoch_ == new_gt.best_epoch_
    assert old_gt.gate_diagnostics_ == new_gt.gate_diagnostics_

    # Verify new additive provenance attribute is populated cleanly
    prov = new_gt.gate_provenance_
    assert prov["n_gated_cols"] == new_gt.gate_diagnostics_["d_total"]
    assert len(prov["eng_col_to_raw_idx"]) == prov["n_gated_cols"]
    assert prov["n_raw_features"] == X_df.shape[1]

    # 2) VanillaTabMMiniTorch with exact default arguments (only device="cpu" and fixed seed)
    old_tm = OldTabMMini(device="cpu", seed=7)
    old_tm.fit(X_tr, y_tr, cat_cols=cat_cols, X_val=X_val, y_val=y_val)
    old_tm_bundle = old_tm.predict_proba_bundle(X_te)

    new_tm = NewTabMMini(device="cpu", seed=7)
    new_tm.fit(X_tr, y_tr, cat_cols=cat_cols, X_val=X_val, y_val=y_val)
    new_tm_bundle = new_tm.predict_proba_bundle(X_te)

    tm_max_diffs = {}
    for key in ("trunk_raw", "trunk_cal", "krf_raw", "krf_cal"):
        diff = float(np.max(np.abs(old_tm_bundle[key] - new_tm_bundle[key])))
        tm_max_diffs[key] = diff
        assert np.array_equal(old_tm_bundle[key], new_tm_bundle[key]), (
            f"TabM-mini {key} drifted! max_abs_diff={diff}"
        )
    assert old_tm.best_temp_ == new_tm.best_temp_
    assert old_tm.best_epoch_ == new_tm.best_epoch_
    assert old_tm.diagnostics_ == new_tm.diagnostics_

    print(
        f"PASS frozen_behavior: GateTabM max_diffs={gt_max_diffs} "
        f"(best_epoch={new_gt.best_epoch_}, best_temp={new_gt.best_temp_}, "
        f"d_total={prov['n_gated_cols']}, n_raw={prov['n_raw_features']}) | "
        f"TabM-mini max_diffs={tm_max_diffs} (best_epoch={new_tm.best_epoch_})"
    )


if __name__ == "__main__":
    test_frozen_behavior_bit_identical()
