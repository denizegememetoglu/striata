#!/usr/bin/env python3
"""Build Notebook 6c: TabArena distractor-injection causal gate stress test.

Output notebook: notebooks/run6_distractor_kaggle.ipynb
Output JSONL on Kaggle: /kaggle/working/run6_distractor.jsonl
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

    cell0_md = """# Run 6c: Distractor Injection Experiment (Causal MCP Gate Verification)

Self-contained Kaggle GPU T4 notebook testing whether `GateTabM v0.5`'s Prox-SGD MCP gate causally identifies and zeros uninformative distractor features while preserving real features and predictive accuracy:

1. **Programmatic Dataset Selection:** Selects every TabArena-26 task with **`N >= 2000` rows and `d <= 40` raw features** directly in code and prints the selected list.
2. **Prefix-Consistent Realistic Distractors (`r in {0, 1, 3}`):** Appends `round(r * d)` row-permuted copies of real columns drawn uniformly with replacement (`np.random.default_rng(10_000 + openml_task_id)`, independent permutation per distractor), preserving source dtype and categorical flag, before any outer/inner splitting. Draw order is fixed so `r = 1` distractors are an exact prefix of `r = 3`.
3. **Full Arm Roster on Every `(task, ratio, fold, S)` (`S in {0, 1, 2}`, 3 outer folds):**
   - Neural arms **A (`GateTabM`)**, **B (`GateTabM-NoGate`)**, **C (`TabM-mini`)**, **D (`TabM-mini-PM`)** (both base/Trunk and `+KRF`), plus native **`LightGBM`** and **`XGBoost`**.
4. **Real vs. Distractor Gate Provenance:** Logs exact zeroed engineered columns, engineered-to-raw mapping, total zeroed raw features, and separate counts/indices of **fully zeroed real raw features** vs **fully zeroed distractor raw features**.
5. **Immediate Per-Fold JSONL & Resume:** Writes one JSONL line per `(task_id, ratio, fold, repeat)` to `/kaggle/working/run6_distractor.jsonl` with immediate flush and automatic resume.
"""

    cell1_setup = build_setup_cell("Run 6c (Distractor Injection)", hashes)
    cell2_core = core_code
    cell3_runner = build_shared_runner_cell()

    cell4_main = """# Run 6c Execution Loop: Selected TabArena Tasks (N>=2000, d<=40) x r in {0,1,3} x 3 folds x 3 repeats
MIN_ROWS_SELECT = 2000
MAX_RAW_FEATURES_SELECT = 40
RATIOS = [0, 1, 3]
N_FOLDS = 3
REPEATS = [0, 1, 2]
RESUME_FROM_EXISTING = True
OUT_PATH = Path("/kaggle/working/run6_distractor.jsonl")
RUN_MAIN_BENCHMARK = os.environ.get("RUN6_SKIP_MAIN", "0") != "1"


def load_completed_run6c(out_path: Path):
    completed = set()
    records = []
    if out_path.exists():
        for line in out_path.read_text().splitlines():
            if not line.strip():
                continue
            rec = json.loads(line)
            records.append(rec)
            completed.add(
                (int(rec["task_id"]), int(rec["ratio"]), int(rec["fold"]), int(rec["repeat"]))
            )
    return completed, records


def run_distractor_task_grid(
    task_id: int,
    expected_name: str,
    dataset_name: str,
    X_df: pd.DataFrame,
    y: np.ndarray,
    aligned_cat_mask: list[bool],
    n_classes: int,
    ratios: list[int],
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
    distractor_pool = build_distractor_pool(
        X_df=X_df,
        aligned_cat_mask=aligned_cat_mask,
        task_id=task_id,
        max_ratio=max(ratios),
    )
    new_records = []

    for ratio in ratios:
        X_aug, _, cat_cols, num_cols, n_real_raw, n_dist_raw = apply_distractor_ratio(
            X_df=X_df,
            aligned_cat_mask=aligned_cat_mask,
            distractor_pool=distractor_pool,
            ratio=ratio,
        )
        # Split strictly AFTER distractor injection; random_state=42 ensures identical row splits across r
        skf = StratifiedKFold(n_splits=folds_eff, shuffle=True, random_state=42)
        splits = list(skf.split(X_aug, y))

        for fold, (tr_i, te_i) in enumerate(splits):
            X_tr_outer = X_aug.iloc[tr_i]
            y_tr_outer = y[tr_i]
            tr_in, val_in = split_inner_val(y_tr_outer, val_fraction=0.15, seed=fold + 101)
            X_tr_in = X_tr_outer.iloc[tr_in]
            y_tr_in = y_tr_outer[tr_in]
            X_val_in = X_tr_outer.iloc[val_in]
            y_val_in = y_tr_outer[val_in]
            X_te_df = X_aug.iloc[te_i]
            y_te = y[te_i]

            for rep in repeats:
                key = (int(task_id), int(ratio), int(fold), int(rep))
                if key in completed:
                    continue

                seed = int(fold + 1000 * rep)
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
                    include_trees=("lightgbm", "xgboost"),
                    n_real_raw_features=n_real_raw,
                    neural_epochs=neural_epochs,
                    neural_patience=neural_patience,
                    device=device,
                )
                unit_s = time.perf_counter() - t_unit

                rec = {
                    "run": "run6c_distractor",
                    "benchmark": "TabArena-v0.1-Distractor",
                    "task_id": int(task_id),
                    "dataset_name": str(dataset_name),
                    "expected_name": str(expected_name),
                    "grinsztajn_overlap": (dataset_name in GRINSZTAJN_OVERLAP)
                    or (expected_name in GRINSZTAJN_OVERLAP),
                    "ratio": int(ratio),
                    "n_real_raw_features": int(n_real_raw),
                    "n_distractor_raw_features": int(n_dist_raw),
                    "repeat": int(rep),
                    "fold": int(fold),
                    "seed": int(seed),
                    "n_rows": int(len(X_aug)),
                    "n_train_inner": int(len(tr_in)),
                    "n_val_inner": int(len(val_in)),
                    "n_test": int(len(te_i)),
                    "n_features_raw": int(X_aug.shape[1]),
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
                    f"{dataset_name} r={ratio} f={fold} S={rep} | "
                    f"GT={gt_m.get('mns_cal', float('nan')):.3f} "
                    f"NG={ng_m.get('mns_cal', float('nan')):.3f} "
                    f"TM={tm_m.get('mns_cal', float('nan')):.3f} "
                    f"PM(H={fold_meta['hidden_dim_pm']})={pm_m.get('mns_cal', float('nan')):.3f} | "
                    f"z_real={prov.get('n_real_raw_features_fully_zeroed', '-')}/{n_real_raw} "
                    f"z_dist={prov.get('n_distractor_raw_features_fully_zeroed', '-')}/{n_dist_raw} "
                    f"t={unit_s:.1f}s ETA={eta_str}"
                )
    return new_records


if RUN_MAIN_BENCHMARK:
    if RESUME_FROM_EXISTING and OUT_PATH.exists():
        completed, records = load_completed_run6c(OUT_PATH)
        print(f"Resuming from {len(records)} already-completed (task, ratio, fold, S) records in {OUT_PATH}.")
    else:
        if OUT_PATH.exists():
            OUT_PATH.unlink()
        completed, records = set(), []

    print(
        f"Scanning TabArena-26 for tasks with N >= {MIN_ROWS_SELECT} and d <= {MAX_RAW_FEATURES_SELECT}..."
    )
    selected_tasks = []
    for task_id, expected_name in TABARENA_26_TASKS:
        try:
            dataset_name, X_df, y, aligned_cat_mask, cat_cols, num_cols, n_classes = (
                load_tabarena_task_df(task_id)
            )
        except Exception as exc:
            print(f"  [ERROR] Failed loading task {task_id} ({expected_name}): {exc}")
            continue
        if len(X_df) >= MIN_ROWS_SELECT and X_df.shape[1] <= MAX_RAW_FEATURES_SELECT:
            selected_tasks.append(
                (task_id, expected_name, dataset_name, X_df, y, aligned_cat_mask, len(cat_cols), n_classes)
            )

    print(f"\\nSelected {len(selected_tasks)} TabArena-26 tasks (N >= {MIN_ROWS_SELECT}, d <= {MAX_RAW_FEATURES_SELECT}):")
    for i, (tid, ename, dname, xdf, _, _, ncat, nc) in enumerate(selected_tasks, start=1):
        print(f"  {i:2d}. task_id={tid}  {dname:<40} N={len(xdf):5d}  d={xdf.shape[1]:2d}  cat={ncat:2d}  C={nc}")

    total_expected = len(selected_tasks) * len(RATIOS) * N_FOLDS * len(REPEATS)
    already_done = sum(
        1
        for (tid, *_rest) in selected_tasks
        for r in RATIOS
        for f in range(N_FOLDS)
        for rep in REPEATS
        if (tid, int(r), f, rep) in completed
    )
    session_state = {
        "t_start": time.perf_counter(),
        "done": 0,
        "to_run": max(total_expected - already_done, 1),
    }

    print(
        f"\\n================ Run 6c: Distractor Injection ({len(selected_tasks)} tasks, "
        f"ratios={RATIOS}, folds={N_FOLDS}, repeats={REPEATS}, remaining~{total_expected - already_done}) ================"
    )
    for task_id, expected_name, dataset_name, X_df, y, aligned_cat_mask, _, n_classes in selected_tasks:
        if all(
            (task_id, int(r), f, rep) in completed
            for r in RATIOS
            for f in range(N_FOLDS)
            for rep in REPEATS
        ):
            print(f"task={task_id} ({dataset_name}) all ratios/folds/repeats complete, skipping.")
            continue
        run_distractor_task_grid(
            task_id=task_id,
            expected_name=expected_name,
            dataset_name=dataset_name,
            X_df=X_df,
            y=y,
            aligned_cat_mask=aligned_cat_mask,
            n_classes=n_classes,
            ratios=RATIOS,
            repeats=REPEATS,
            n_folds=N_FOLDS,
            out_path=OUT_PATH,
            completed=completed,
            records=records,
            session_state=session_state,
        )

    print(f"\\nTotal Run 6c wall time: {time.perf_counter() - session_state['t_start']:.1f}s | Records: {len(records)}")
"""

    cell5_summary = """# Run 6c Summary: Performance vs Distractor Ratio & Gate Selectivity (Real vs Distractor Zeroing)
def summarize_run6c(out_path: Path):
    if not out_path.exists():
        print(f"No output file yet at {out_path}")
        return
    recs = [json.loads(ln) for ln in out_path.read_text().splitlines() if ln.strip()]
    if not recs:
        print("No records found.")
        return

    models_order = [
        "GateTabM v0.5 (Trunk)",
        "GateTabM v0.5 + KRF",
        "GateTabM-NoGate (Trunk)",
        "GateTabM-NoGate + KRF",
        "TabM-mini",
        "TabM-mini + KRF",
        "TabM-mini-PM",
        "TabM-mini-PM + KRF",
        "LightGBM (Native)",
        "XGBoost (Native)",
    ]

    for ratio in sorted({int(r["ratio"]) for r in recs}):
        sub = [r for r in recs if int(r["ratio"]) == ratio]
        print(f"\\n================ DISTRACTOR RATIO r = {ratio} ({len(sub)} fold-repeat lines) ================")
        print(f"{'Model':<26} {'MNS_cal':>8} {'Acc':>8} {'AUC':>8} {'LL_cal':>8} {'Params':>9}")
        for m in models_order:
            grouped = {}
            for r in sub:
                md = r.get("models", {}).get(m)
                if md and md.get("status") == "ok":
                    grouped.setdefault((r["task_id"], r["repeat"]), []).append(md)
            if not grouped:
                continue
            vals = lambda k: [float(np.nanmean([x.get(k, float("nan")) for x in lst])) for lst in grouped.values()]
            p_mean = float(np.nanmean(vals("n_params")))
            p_str = f"{p_mean/1e3:>8.1f}k" if np.isfinite(p_mean) else f"{'-':>9}"
            print(
                f"{m:<26} {np.nanmean(vals('mns_cal')):>8.4f} {np.nanmean(vals('acc')):>7.2%} "
                f"{np.nanmean(vals('auc')):>8.4f} {np.nanmean(vals('logloss_cal')):>8.4f} {p_str}"
            )

        # GateTabM real vs distractor zeroing rates
        real_fracs, dist_fracs = [], []
        for r in sub:
            gt = r.get("models", {}).get("GateTabM v0.5 (Trunk)", {})
            if gt.get("status") != "ok":
                continue
            prov = gt.get("gate_provenance", {})
            nr = prov.get("n_real_raw_features", 0)
            nd = prov.get("n_distractor_raw_features", 0)
            if nr > 0:
                real_fracs.append(prov.get("n_real_raw_features_fully_zeroed", 0) / nr)
            if nd > 0:
                dist_fracs.append(prov.get("n_distractor_raw_features_fully_zeroed", 0) / nd)
        if real_fracs:
            dist_str = f"{np.mean(dist_fracs):.1%}" if dist_fracs else "n/a"
            print(
                f"  GateTabM fully-zeroed raw feature rate (r={ratio}): "
                f"real={np.mean(real_fracs):.1%} | distractor={dist_str}"
            )

    err_lines = sum(1 for r in recs if r.get("errors"))
    print(f"\\nRecords with any arm error: {err_lines}/{len(recs)}")


if RUN_MAIN_BENCHMARK:
    summarize_run6c(OUT_PATH)
"""

    cells = [
        make_cell("markdown", cell0_md),
        make_cell("code", cell1_setup),
        make_cell("code", cell2_core),
        make_cell("code", cell3_runner),
        make_cell("code", cell4_main),
        make_cell("code", cell5_summary),
    ]
    out_path = ROOT / "notebooks/run6_distractor_kaggle.ipynb"
    return compile_and_write_notebook(cells, out_path, tag="run6c_distractor")


if __name__ == "__main__":
    build_notebook()
