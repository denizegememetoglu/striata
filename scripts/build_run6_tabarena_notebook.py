#!/usr/bin/env python3
"""Build Notebook 6a: TabArena-26 multi-seed + parameter-matched + NoGate control experiments.

Output notebook: notebooks/run6_tabarena26_controls_kaggle.ipynb
Output JSONL on Kaggle: /kaggle/working/run6_tabarena26.jsonl
"""

from __future__ import annotations

from pathlib import Path
import sys

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from run6_common import (
    ROOT,
    build_setup_cell,
    build_shared_runner_cell,
    compile_and_write_notebook,
    load_core_sources_and_hashes,
    make_cell,
)


def build_notebook() -> Path:
    core_code, hashes = load_core_sources_and_hashes()

    cell0_md = """# Run 6a: TabArena-26 Control Experiments (Multi-Seed, Parameter-Matched TabM-mini, NoGate Ablation)

Self-contained Kaggle GPU T4 notebook supplying the controlled comparisons on **all 26 official TabArena-v0.1 classification tasks** using the **frozen `GateTabM v0.5`** architecture:

1. **Identical Run 5 Protocol:** Exact same OpenML task list (`TABARENA_26_TASKS`), date-string parsing, full rows, 3 stratified outer folds (`random_state=42`), and shared 85/15 inner validation split (`seed=fold+101`).
2. **4 Neural Arms on Every `(task, fold, S)` for `S in {0, 1, 2, 3, 4}` (`seed = fold + 1000 * S`):**
   - **Arm A (`GateTabM`)**: Frozen v0.5 defaults (Trunk & `+KRF` from one fit) + full gate diagnostics & raw-feature provenance.
   - **Arm B (`GateTabM-NoGate`)**: `use_mcp_gate=False` (Trunk & `+KRF`).
   - **Arm C (`TabM-mini`)**: Literature defaults (`k=32, H=512, L=3`, base & `+KRF`).
   - **Arm D (`TabM-mini-PM`)**: `k=32, L=3` with `hidden_dim` selected per `(task, fold)` by integer search to match Arm A's trainable parameter count (shared counter) without exceeding it by more than 5%.
3. **Full Run 5 Tree Roster at `S = 0`:** Native ES `CatBoost`, `LightGBM`, `XGBoost`, and `RandomForest` (reproducing Run 5 seeds exactly at `S = 0`).
4. **Immediate Per-Fold JSONL & Resume:** Writes one JSONL line per `(task_id, fold, repeat)` to `/kaggle/working/run6_tabarena26.jsonl` with immediate flush and automatic resume.
"""

    cell1_setup = build_setup_cell("Run 6a (TabArena-26 Controls)", hashes)
    cell2_core = core_code
    cell3_runner = build_shared_runner_cell()

    cell4_main = """# Run 6a Execution Loop: TabArena-26 x 3 folds x 5 repeats (S=0..4)
N_FOLDS = 3
START_IDX = 1
REPEATS = [0, 1, 2, 3, 4]
RESUME_FROM_EXISTING = True
OUT_PATH = Path("/kaggle/working/run6_tabarena26.jsonl")
RUN_MAIN_BENCHMARK = os.environ.get("RUN6_SKIP_MAIN", "0") != "1"


def load_completed_run6a(out_path: Path):
    completed = set()
    records = []
    if out_path.exists():
        for line in out_path.read_text().splitlines():
            if not line.strip():
                continue
            rec = json.loads(line)
            records.append(rec)
            completed.add((int(rec["task_id"]), int(rec["fold"]), int(rec["repeat"])))
    return completed, records


def run_tabarena_task_folds(
    task_id: int,
    expected_name: str,
    dataset_name: str,
    X_df: pd.DataFrame,
    y: np.ndarray,
    cat_cols: list[str],
    num_cols: list[str],
    n_classes: int,
    repeats: list[int],
    n_folds: int,
    out_path: Path,
    completed: set,
    records: list[dict],
    session_state: dict,
    neural_epochs: int | None = None,
    neural_patience: int | None = None,
    device: str | None = None,
):
    min_c = int(np.bincount(y).min())
    folds_eff = min(n_folds, min_c) if min_c >= 2 else 2
    skf = StratifiedKFold(n_splits=folds_eff, shuffle=True, random_state=42)
    splits = list(skf.split(X_df, y))
    new_records = []

    for fold, (tr_i, te_i) in enumerate(splits):
        X_tr_outer = X_df.iloc[tr_i]
        y_tr_outer = y[tr_i]
        tr_in, val_in = split_inner_val(y_tr_outer, val_fraction=0.15, seed=fold + 101)
        X_tr_in = X_tr_outer.iloc[tr_in]
        y_tr_in = y_tr_outer[tr_in]
        X_val_in = X_tr_outer.iloc[val_in]
        y_val_in = y_tr_outer[val_in]
        X_te_df = X_df.iloc[te_i]
        y_te = y[te_i]

        for rep in repeats:
            key = (int(task_id), int(fold), int(rep))
            if key in completed:
                continue

            seed = int(fold + 1000 * rep)
            include_trees = ("catboost", "lightgbm", "xgboost", "rf") if rep == 0 else ()
            t_unit = time.perf_counter()
            models_out, fold_meta = run_run6_fold(
                X_tr_in=X_tr_in,
                y_tr_in=y_tr_in,
                X_val_in=X_val_in,
                y_val_in=y_val_in,
                X_te_df=X_te_df,
                y_te=y_te,
                cat_cols=cat_cols,
                num_cols=num_cols,
                n_classes=n_classes,
                seed=seed,
                include_trees=include_trees,
                neural_epochs=neural_epochs,
                neural_patience=neural_patience,
                device=device,
            )
            unit_s = time.perf_counter() - t_unit

            rec = {
                "run": "run6a_tabarena26",
                "benchmark": "TabArena-v0.1-26",
                "task_id": int(task_id),
                "dataset_name": str(dataset_name),
                "expected_name": str(expected_name),
                "grinsztajn_overlap": (dataset_name in GRINSZTAJN_OVERLAP)
                or (expected_name in GRINSZTAJN_OVERLAP),
                "repeat": int(rep),
                "fold": int(fold),
                "seed": int(seed),
                "n_rows": int(len(X_df)),
                "n_train_inner": int(len(tr_in)),
                "n_val_inner": int(len(val_in)),
                "n_test": int(len(te_i)),
                "n_features_raw": int(X_df.shape[1]),
                "n_cat_raw": int(len(cat_cols)),
                "n_classes": int(n_classes),
                "n_folds": int(folds_eff),
                "arm_a_n_params": fold_meta["arm_a_n_params"],
                "hidden_dim_pm": fold_meta["hidden_dim_pm"],
                "arm_d_n_params": fold_meta["arm_d_n_params"],
                "unit_wall_s": float(unit_s),
                "errors": fold_meta["errors"],
                "models": models_out,
            }
            append_jsonl_record(out_path, rec)
            completed.add(key)
            records.append(rec)
            new_records.append(rec)

            session_state["done"] += 1
            elapsed = time.perf_counter() - session_state["t_start"]
            eta_str = format_eta(elapsed, session_state["done"], session_state["to_run"])
            gt_m = models_out.get("GateTabM v0.5 + KRF", {})
            ng_m = models_out.get("GateTabM-NoGate + KRF", {})
            tm_m = models_out.get("TabM-mini", {})
            pm_m = models_out.get("TabM-mini-PM", {})
            prov = gt_m.get("gate_provenance", {})
            print(
                f"[{session_state['done']:3d}/{session_state['to_run']}] "
                f"{dataset_name} f={fold} S={rep} (seed={seed}) | "
                f"GT={gt_m.get('mns_cal', float('nan')):.3f} "
                f"NG={ng_m.get('mns_cal', float('nan')):.3f} "
                f"TM={tm_m.get('mns_cal', float('nan')):.3f} "
                f"PM(H={fold_meta['hidden_dim_pm']})={pm_m.get('mns_cal', float('nan')):.3f} | "
                f"P(A/D)={fold_meta['arm_a_n_params']}/{fold_meta['arm_d_n_params']} "
                f"z_raw={prov.get('n_raw_features_fully_zeroed', '-')}/{prov.get('n_raw_features', '-')} "
                f"t={unit_s:.1f}s ETA={eta_str}"
            )
    return new_records


if RUN_MAIN_BENCHMARK:
    if RESUME_FROM_EXISTING and OUT_PATH.exists():
        completed, records = load_completed_run6a(OUT_PATH)
        print(f"Resuming from {len(records)} already-completed (task, fold, S) records in {OUT_PATH}.")
    else:
        if OUT_PATH.exists():
            OUT_PATH.unlink()
        completed, records = set(), []

    active_tasks = [
        (idx, tid, ename)
        for idx, (tid, ename) in enumerate(TABARENA_26_TASKS, start=1)
        if idx >= START_IDX
    ]
    total_expected = len(active_tasks) * N_FOLDS * len(REPEATS)
    already_done = sum(
        1
        for _, tid, _ in active_tasks
        for f in range(N_FOLDS)
        for r in REPEATS
        if (tid, f, r) in completed
    )
    session_state = {
        "t_start": time.perf_counter(),
        "done": 0,
        "to_run": max(total_expected - already_done, 1),
    }

    print(
        f"================ Run 6a: TabArena-26 Controls (Tasks {START_IDX}..26, "
        f"folds={N_FOLDS}, repeats={REPEATS}, remaining~{total_expected - already_done}) ================"
    )
    for idx, task_id, expected_name in active_tasks:
        if all((task_id, f, r) in completed for f in range(N_FOLDS) for r in REPEATS):
            print(f"[{idx:2d}/{len(TABARENA_26_TASKS)}] task={task_id} ({expected_name}) complete, skipping.")
            continue
        try:
            dataset_name, X_df, y, _, cat_cols, num_cols, n_classes = load_tabarena_task_df(task_id)
        except Exception as exc:
            print(f"[ERROR] Failed loading task {task_id} ({expected_name}): {exc}")
            continue

        run_tabarena_task_folds(
            task_id=task_id,
            expected_name=expected_name,
            dataset_name=dataset_name,
            X_df=X_df,
            y=y,
            cat_cols=cat_cols,
            num_cols=num_cols,
            n_classes=n_classes,
            repeats=REPEATS,
            n_folds=N_FOLDS,
            out_path=OUT_PATH,
            completed=completed,
            records=records,
            session_state=session_state,
        )

    print(f"\\nTotal Run 6a wall time: {time.perf_counter() - session_state['t_start']:.1f}s | Records: {len(records)}")
"""

    cell5_summary = """# Run 6a Summary: Multi-Seed Control Leaderboard (All-26 & Blind-25)
def summarize_run6a(out_path: Path):
    if not out_path.exists():
        print(f"No output file yet at {out_path}")
        return
    recs = [json.loads(ln) for ln in out_path.read_text().splitlines() if ln.strip()]
    if not recs:
        print("No records found.")
        return

    neural_models = [
        "GateTabM v0.5 (Trunk)",
        "GateTabM v0.5 + KRF",
        "GateTabM-NoGate (Trunk)",
        "GateTabM-NoGate + KRF",
        "TabM-mini",
        "TabM-mini + KRF",
        "TabM-mini-PM",
        "TabM-mini-PM + KRF",
    ]
    tree_models = ["CatBoost (Native)", "LightGBM (Native)", "XGBoost (Native)", "RandomForest"]

    for title, subset in (
        ("ALL-26 TABARENA (NEURAL ARMS ACROSS ALL REPEATS)", recs),
        ("STRICTLY BLIND-25 (excl. heloc)", [r for r in recs if not r.get("grinsztajn_overlap", False)]),
    ):
        print(f"\\n================ {title} ({len(subset)} fold-repeat lines) ================")
        print(f"{'Model':<26} {'MNS_cal':>8} {'Acc':>8} {'AUC':>8} {'LL_cal':>8} {'ECE_c':>7} {'Params':>9} {'N_ok':>6}")
        for m in neural_models + tree_models:
            # First average per (task_id, repeat), then across tasks/repeats
            by_tr = {}
            for r in subset:
                md = r.get("models", {}).get(m)
                if md and md.get("status") == "ok":
                    by_tr.setdefault((r["task_id"], r["repeat"]), []).append(md)
            if not by_tr:
                continue
            vals = lambda k: [float(np.nanmean([x.get(k, float("nan")) for x in lst])) for lst in by_tr.values()]
            p_mean = float(np.nanmean(vals("n_params")))
            p_str = f"{p_mean/1e3:>8.1f}k" if np.isfinite(p_mean) else f"{'-':>9}"
            print(
                f"{m:<26} {np.nanmean(vals('mns_cal')):>8.4f} {np.nanmean(vals('acc')):>7.2%} "
                f"{np.nanmean(vals('auc')):>8.4f} {np.nanmean(vals('logloss_cal')):>8.4f} "
                f"{np.nanmean(vals('ece_cal')):>7.4f} {p_str} {len(by_tr):>6d}"
            )

    ratios = [
        r["arm_d_n_params"] / r["arm_a_n_params"]
        for r in recs
        if r.get("arm_a_n_params") and r.get("arm_d_n_params")
    ]
    if ratios:
        print(
            f"\\nArm D / Arm A param ratio: mean={np.mean(ratios):.4f}, "
            f"min={np.min(ratios):.4f}, max={np.max(ratios):.4f} (cap=1.0500)"
        )
    err_lines = sum(1 for r in recs if r.get("errors"))
    print(f"Records with any arm error: {err_lines}/{len(recs)}")


if RUN_MAIN_BENCHMARK:
    summarize_run6a(OUT_PATH)
"""

    cells = [
        make_cell("markdown", cell0_md),
        make_cell("code", cell1_setup),
        make_cell("code", cell2_core),
        make_cell("code", cell3_runner),
        make_cell("code", cell4_main),
        make_cell("code", cell5_summary),
    ]
    out_path = ROOT / "notebooks/run6_tabarena26_controls_kaggle.ipynb"
    return compile_and_write_notebook(cells, out_path, tag="run6a_tabarena26")


if __name__ == "__main__":
    build_notebook()
