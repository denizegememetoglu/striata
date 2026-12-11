# GateTabM v0.5 and Kaggle Run 4 Pre-Ship Audit

**Audited revision:** `36293e278168c6e2b828e3316c3de8880e862379`
**Verdict: FIX-BEFORE-SHIP**
**Findings:** 5 P0, 7 P1, 3 P2

## Scope and verification

The checked-out `HEAD` matches commit `36293e2`; the audited source and notebook files had no pre-existing local edits. This report is the only file written for the audit.

`torch`, `catboost`, `lightgbm`, `xgboost`, and `openml` are absent locally. No package was installed, no model or Kaggle cell was executed, and Kaggle was not accessed. In-memory `ast.parse` and `compile` passed on all seven requested Python files and all six notebook code cells after stripping the notebook shell command. Local NumPy/pandas/sklearn reproductions passed for `k_cat == 1/2`, one-class target rejection, unseen native categories, and string-only CatBoost tokens. Reproductions also confirmed NaN propagation in Wilcoxon output and a `KeyError` in the unique-cluster report when one metric lacks a cluster. Torch behavior and Kaggle library-version compatibility remain statically reviewed only.

OpenML study metadata returned 16 tasks for suite 337 and 7 for suite 334. Dataset names checked against each study's data IDs:

- **337:** `credit`, `electricity`, `covertype`, `pol`, `house_16H`, `MagicTelescope`, `bank-marketing`, `MiniBooNE`, `Higgs`, `eye_movements`, `Diabetes130US`, `jannis`, `default-of-credit-card-clients`, `Bioresponse`, `california`, `heloc`.
- **334:** `electricity`, `eye_movements`, `covertype`, `albert`, `default-of-credit-card-clients`, `road-safety`, `compas-two-years`.

All repeated names canonicalize consistently: `covertype`, `electricity`, and `eye_movements` match directly; `default-of-credit-card-clients` maps to `default-credit`. Excluding the two flagged sources (`electricity`, `eye_movements`) leaves 19 task views and 17 unique clean source clusters as advertised. Sources: [OpenML suite 337](https://www.openml.org/api/v1/json/study/337), [OpenML suite 334](https://www.openml.org/api/v1/json/study/334).

## P0 Findings (Must-Fix Crashers / NaNs / Leakage / Silent Wrong Results)

### P0-1. The generated notebook runs four full synthetic folds before Run 4

**Location:** `scripts/build_kaggle_notebook.py:372-390`; generated notebook cell 4, source lines 3106-3123.
**Trigger:** Execute cell 4 with the required libraries installed. Its top-level loop calls `run_fair_fold` for all four `load_all_benchmarks()` datasets before cell 5 starts the 23 OpenML tasks. Each fold fits TabM-mini and GateTabM, with KRF enabled. This is real extra GPU work, not a compile-only smoke test.
**Minimal fix:** Remove this top-level loop from the Kaggle runner or put it behind an opt-in flag that defaults off; keep the synthetic smoke run in a separate, explicitly selected run.

### P0-2. OOF KRF validation embeddings leak validation labels through trained models

**Location:** `src/neuro_decision/models/gate_tabm.py:771-796`, especially `773-774`, and `900-911`.
**Trigger:** In `n_inner_folds > 1`, KRF validation uses `z_full = _extract_ensemble_embeddings(X)`. That method concatenates embeddings from every fold model. Rows in the final held-out fold were used to train the other `K-1` models, so their labels have influenced `z_full[va_last]`; KRF then selects beta/tau/alpha on those rows at `790-796`. This is leakage in the supported OOF bagging API. The Kaggle notebook's explicit `(X_val, y_val)` path does not enter this branch.
**Minimal fix:** Disable KRF fitting in the OOF path until its validation embeddings come from a fully training-disjoint model, or implement nested cross-fitting for the KRF selection split. Do not describe the current KRF validation as OOF-clean.

### P0-3. The standalone benchmark silently omits required GBDT baselines

**Location:** `scripts/run_grinsztajn_benchmark.py:222-223`, `270-271`, `314-315`.
**Trigger:** ImportError for CatBoost, LightGBM, or XGBoost is swallowed with `pass`. `model_names` is later inferred from the models that happened to run, so the report can be labeled as the Fair Boss-Fight while one or more primary baselines are absent. These packages are also absent on the audited ThinkPad.
**Minimal fix:** Add a startup dependency preflight for the full required roster and fail before dataset fitting; assert every fold contains every required baseline. Reserve optional imports for baselines explicitly marked optional.

### P0-4. Rare-class fallbacks can invalidate labels and probability-column meanings

**Location:** `scripts/run_grinsztajn_benchmark.py:96-108`, `111-125`, `589-600`, `325-330`; notebook equivalents at `build_kaggle_notebook.py:149-170`, `413-423`, `270-283`.
**Trigger:** When a class has fewer than two rows, subsampling and inner splitting fall back to unstratified random selection. A class can disappear from the sampled/training rows. The global label IDs are not re-encoded after subsampling, and validation classes absent from training are rejected by GateTabM/TabM. Separately, `RandomForest.predict_proba` columns follow `rf.classes_`, but evaluation assumes columns are always `0..n_classes-1`; missing or noncontiguous training classes can cause a crash or silently score the wrong class.
**Minimal fix:** Preserve every class through subsampling and require each train split to contain every class; if a task cannot support that split, fail/mark it invalid. Re-encode each fitted fold locally and expand every model's probabilities into a fixed global class order using that estimator's `classes_`.

### P0-5. A missing-class AUC can crash the Unique-17 summary

**Location:** `src/neuro_decision/eval_utils.py:125-133`, `137-166`; `scripts/run_grinsztajn_benchmark.py:444-458`; `scripts/build_kaggle_notebook.py:488-505`.
**Trigger:** A one-class binary test fold yields AUC `NaN` (the local sklearn reproduction emits `UndefinedMetricWarning` and returns NaN); multiclass AUC is also set to NaN when a class is absent. `aggregate_unique_clusters` then omits that metric's cluster, but both summary implementations take cluster keys from accuracy and index every other metric with those keys. The reproduced case raises `KeyError`. Partial NaNs also pass into Wilcoxon and bootstrap calculations, producing NaN p-values/CIs.
**Minimal fix:** Construct a separate common finite-cluster set for each metric and report its `n`; run paired tests/bootstrap only on finite paired observations. If no valid pairs remain, print an explicit unavailable result rather than indexing or testing NaNs.

## P1 Findings (Fairness Confounds / Math Flaws / Edge-Case Bugs)

### P1-1. Aspect scaling puts initialized gates outside the MCP penalty's active region

**Location:** `src/neuro_decision/models/gate_tabm.py:81-84`, `485-486`; MCP proximal map at `47-68`.
With `r=n_tr/d_total <= 25`, `s=sqrt(r/25)`. Defaults give the MCP flat cutoff `gamma * lambda_eff = 6.5 * 0.10 * s = 0.65s`, while `g_init_eff = 1 - 0.6s`. The initial gate is above the flat cutoff whenever `s < 0.8`, i.e. `r < 16`: at `r=4`, `g_init_eff=0.76` vs cutoff `0.26`; at `r=9`, `0.64` vs `0.39`. The proximal operator is identity in that region, so MCP supplies no shrinkage until task gradients first push gates below the cutoff. This works against the stated stronger low-`n/d` attenuation; it is not necessarily permanent deadlock.
**Fix:** Re-derive/document the intended initialization and enforce `g_init_eff <= mcp_gamma * mcp_lam_eff` when MCP should act from initialization (with a margin), or explicitly report that MCP is inactive for those ratios.

### P1-2. KRF gets extra validation-set model selection

**Location:** `src/neuro_decision/models/gate_tabm.py:601-619`, `852-897`; `src/neuro_decision/models/krf.py:187-211`; runner `scripts/run_grinsztajn_benchmark.py:329-366`.
The same 15% validation split selects the neural best epoch, temperature from seven candidates, and KRF settings from 12 `(beta, tau, alpha)` combinations. GBDTs and the trunk baselines use that split for early stopping plus temperature only. The +KRF arms therefore receive a larger validation search budget and can overfit the small validation set.
**Fix:** Use a separate inner selection split/nested procedure for KRF, or label +KRF as a tuned diagnostic arm and avoid treating its direct comparison as equal-budget confirmation.

### P1-3. TabM-mini and GateTabM do not have a matched capacity or identical PLR front end

**Location:** `src/neuro_decision/models/tabm_mini.py:131-151`, `263-291`; Gate capacity at `gate_tabm.py:87-154`.
Assuming Bioresponse (`3434 x 419`) contributes 419 continuous features and the inner training fold has about 1,945 rows, static shape counts give GateTabM `H=128, L=2, M=12, n_freq=1`, about **381,754 parameters**; TabM-mini uses `H=512, L=3, M=32, n_freq=4`, about **1,502,244 parameters**. Different binary/compact feature composition changes these counts. Both receive the same preprocessor recipe, but their learned embedding widths/frequencies differ; the notebook's “exact same ... PLR inputs” wording is too strong. TabM-mini has about 3.9x the parameters here, while GateTabM receives its own adaptive regularization and GAM skip.
**Fix:** Keep the literature-default baseline if that is the intent, but report per-model parameter counts and embedding settings in the result table and describe the comparison as architecture-level. Add a matched-capacity sensitivity if claiming isolated component effects.

### P1-4. Fit and prediction timing boundaries are not comparable

**Location:** `scripts/run_grinsztajn_benchmark.py:183-197`, `226-247`, `318-349`; neural calls at `338-342` and `331-342`.
CatBoost/LightGBM/XGBoost and RF preprocessing occurs before `t0`; their test preprocessing also occurs before the prediction timer. TabM-mini/GateTabM fit their preprocessor inside `fit()` and transform test rows inside `predict_proba_bundle()`, within the timed regions. Reported `fit_s`/`pred_s` therefore charge preprocessing to the neural models but not the tree models.
**Fix:** Time preprocessing separately for all models or include it for all models, and name the reported fields accordingly.

### P1-5. OpenML feature metadata is zipped without a length check

**Location:** `scripts/run_grinsztajn_benchmark.py:586-598`; `scripts/build_kaggle_notebook.py:410-421`; generated notebook cell 5, source lines 3150-3161.
`cat_mask` is zipped with `clean_cols`, and `attr_names` is unused. A length/order mismatch silently truncates `cat_cols`/`num_cols`; the typed preprocessor can then treat omitted categorical features as numeric, while RF's `ColumnTransformer(remainder="drop")` drops them.
**Fix:** Assert `len(cat_mask) == len(attr_names) == X_df.shape[1]`, then align the mask to `X_df.columns` before renaming.

### P1-6. Categorical values that look like missing tokens are collapsed

**Location:** `src/neuro_decision/models/preprocessing.py:58-65`.
Literal categories `""`, `"nan"`, `"NaN"`, `"None"`, `"<NA>"`, and `"NaT"` are converted to `"__MISSING__"`; a literal `"__MISSING__"` also collides with the sentinel. This silently merges distinct levels if any dataset uses them.
**Fix:** Use a reserved typed sentinel or an escaping scheme that preserves legitimate string levels; verify the sentinel is not a training category before using it in native trees.

### P1-7. Notebook setup does not fail fast on GPU, package, version, or network prerequisites

**Location:** `scripts/build_kaggle_notebook.py:80-103`, `392-410`; generated notebook cell 1 and cell 5.
Setup prints missing-package notices but does not stop; cell 4 imports CatBoost/LightGBM/XGBoost directly. It falls back to CPU if CUDA is unavailable, despite the planned T4 run. Cell 1 also runs `pip install openml`, and cell 5 needs OpenML internet access. No required package/version or T4 check is enforced, so an unavailable GPU, offline kernel, or incompatible preinstalled API fails late or runs far more slowly than budgeted.
**Fix:** Add a preflight that asserts the required libraries and compatible APIs, `torch.cuda.is_available()`, and the expected GPU before any synthetic or benchmark fit. Make the OpenML network requirement explicit and avoid an unpinned runtime install.

## P2 Findings (Minor Polish / Non-Blocking Notes)

- `tabm_mini.py:76-78` correctly implements one trainable layer-0 Rademacher adapter; the shared 3-layer, width-512 ReLU trunk, member heads, per-member CE, and requested AdamW defaults are present. The official [TabM paper](https://arxiv.org/abs/2410.24210) and [implementation](https://github.com/yandex-research/tabm) discuss initialization choices that depend on whether feature embeddings precede the backbone; document the always-Rademacher choice as intentional for this custom PLE/PLR front end.
- Binary categorical transforms map unseen tokens to the reference/negative indicator value (`preprocessing.py:590-595`). This is deterministic and does not leak, but it conflates OOV with one known level; a separate OOV/missing policy would make the semantics clearer.
- KRF's default paths correctly clip `top_k` to the available non-self bank size and the default float32 model tensors share a device. The public helpers do not validate `eta in (0, 1]`, positive `top_k`/`max_bank`, or positive `chunk_size`; invalid custom settings can break the stability/resource claims (`krf.py:26-50`, `54-82`, `88-107`).

Static Bioresponse memory sizing is not an obvious T4 16 GB blocker: the 3434 x 419 x 8 PLE tensor is about 43.8 MiB, and the model parameter counts above are small relative to VRAM. This is a shape-based estimate, not a measured peak. The generated notebook's logged `peak_vram_mb` is captured after fit and before timed prediction, so it should be labeled training peak if presented as a complete model peak.

## Cell-by-Cell Kaggle Notebook Execution Trace Check (cell 1 -> cell 6)

Cell 0 is markdown. Each of the six code cells passes isolated AST/compile after blanking the IPython `!pip` line. **This is not a runtime-clean execution claim:** model cells could not be run locally because the listed packages are absent, and no Kaggle session was used.

| Cell | Static trace and result |
|---|---|
| **1: setup** | Compiles. Sets global `DEVICE` and prints versions, but does not assert required packages/GPU. `!pip install -q openml` runs a network package install if the cell executes. |
| **2: embedded core** | Compiles (2,616 source lines). Local/future imports are stripped; the leading future import is restored. `DEFAULT_TEMP_GRID` appears in eval utilities and GateTabM with the same values. Actual PyTorch imports/definitions cannot be runtime-checked locally. |
| **3: datasets** | Compiles (166 lines); defines the four synthetic datasets consumed unconditionally by cell 4. No standalone side effect. |
| **4: fold runner** | Compiles (269 lines). CatBoost `cat_features` and `eval_set`, LightGBM categorical dtype/`callbacks=[early_stopping(...)]`, and XGBoost `enable_categorical=True`, CPU device, and binary `logloss`/multiclass `mlogloss` are structurally paired with the data. Required model imports are unguarded. **P0:** after defining the runner, top-level code executes four synthetic `run_fair_fold` calls before the actual benchmark. |
| **5: OpenML benchmark** | Compiles (87 lines). Fetches suites and tasks online, maps the 23 names listed above, performs 3-fold outer and shared inner splits, and writes JSONL. `cat_mask`/`attr_names` lengths are unchecked; the existing output is unlinked at cell start, so reruns do not resume prior records. `y_val` missing a class is supported by full-width log-loss labels when training still has all classes; a class absent from training is not safe. |
| **6: summary** | Compiles (89 lines). Accuracy ranking and duplicate-source aggregation are structurally present. A metric-specific NaN cluster can make the Unique-17 metric matrix construction raise `KeyError`; partial NaNs also make paired tests/bootstrap return unusable NaNs. |

### Fairness and API checks that passed statically

- Native CatBoost input uses string categorical tokens and passes feature names plus validation `eval_set`; native LightGBM/XGBoost receive train-frozen pandas category dtypes, with unseen levels mapped to missing. The LightGBM early-stopping callback and XGBoost multiclass `mlogloss` selection are present.
- Temperature fitting uses the full probability-column label range, so validation folds missing a class do not by themselves truncate the probability shape. The unresolved edge is a class absent from training and RF's unaligned `classes_` output.
- `chunked_topk_cosine` handles `n_tr <= top_k` by reducing `k_eff` and excluding the diagonal; KRF supports multiclass score vectors. `d_cont == 0` and `d_compact == 0` each have valid one-sided branches, and both zero are rejected. `skip_W` receives its own weight-decay group, and cosine LR updates every optimizer group.
- `predict_proba_bundle` chunks network forwards at 2,048 rows and KRF similarity at 1,024 query rows. Static tensor sizes suggest T4 feasibility for this suite; no actual VRAM or runtime measurement was possible.

