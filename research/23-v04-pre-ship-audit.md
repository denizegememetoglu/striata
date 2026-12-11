# DendroGateNet v0.4 pre-ship audit

**Verdict: FIX BEFORE KAGGLE**

Read-only audit of the five requested files and the v0.3 audit. No source, notebook, or training job was changed or run. Small local checks used pandas 2.3.3, scikit-learn 1.9.1, NumPy, and SciPy; PyTorch is unavailable here.

## Executive verdict

Two P0 items block Version 3:

1. The generated notebook's cell 2 is byte-for-byte synchronized with the builder and source files, but it does not compile as a Python cell. The builder's ast.parse check misses the misplaced future import.
2. Baseline categorical imputation is not safe for all pandas categorical values OpenML can return. Missing numeric or boolean categories make the declared string fill fail; nullable BooleanDtype also crashes the Dendro preprocessor.

The MCP update is a valid Euclidean MCP proximal step, and the KRF spectral-radius bound is supportable. The claims around the gate's practical sparsity, KRF probability values, and validation-tuned calibration are still too strong. Findings and exact patch specifications follow.

## P0 Blockers

### P0-1. Kaggle notebook cell 2 raises SyntaxError before the benchmark runs

The builder concatenates all of preprocessing.py and then all of dendrogate_v4_torch.py into one code cell (build_kaggle_notebook.py:35–74). Both sources contain from __future__ import annotations. In the generated cell, the model source's future import occurs after the complete preprocessor definition. Python rejects that placement.

I reconstructed and compared all seven notebook cells against the builder inputs: cells 0–6 are exactly synchronized and in the intended order. The builder's ast.parse check at lines 344–352 reports cell 2 as parseable, but compiling it as Python fails at cell 2, source line 575: “from __future__ imports must occur at the beginning of the file.” Kaggle executes the cell, so this is a hard stop before OpenML runs. The standalone notebook's !pip install -q openml is valid in IPython and is not the cause.

**Surgical patch:** In the builder, keep at most one future import at the beginning of the combined cell, and strip the model source's duplicate future import before concatenation. Change the cell validation at lines 344–352 from parse-only to compile(cleaned, filename, "exec") (after handling the IPython magic). Rebuild the notebook, then compile all code cells and re-run the exact source-to-cell comparison.

### P0-2. OpenML categorical and nullable boolean dtypes can crash preprocessing

OpenML's ARFF parser constructs nominal features as pandas categoricals. Its current parser also maps two-level True/False nominal features to boolean categories; see the [OpenML parser](https://github.com/openml/openml-python/blob/main/openml/datasets/dataset.py#L3014-L3037) and [_unpack_categories](https://github.com/openml/openml-python/blob/main/openml/datasets/dataset.py#L3344-L3372).

The baseline path at run_grinsztajn_evren.py:152–189 sends raw categorical columns to SimpleImputer(strategy="constant", fill_value="__MISSING__"). A read-only reproduction with pandas categorical values [True, missing, False] and [1, missing, 2] raises ValueError: the string sentinel cannot be cast to the inferred float dtype. String-valued categoricals pass this check, so the failure depends on the actual category levels and missingness in the returned fold. This is exactly the dtype combination the suite loader can produce; the code currently has no preflight or normalization.

There is a second Dendro-only crash. TargetAwareTypedPreprocessor._split_input auto-detects "bool" but not pandas nullable "boolean" (preprocessing.py:132–177). A BooleanDtype column containing pd.NA is sent through np.asarray(..., dtype=np.float64) and raises TypeError. Nullable Int64 with missing values and object numeric columns with None converted successfully in the same local check.

The missing-value helper is also incomplete: _is_missing_scalar compares a value with itself (preprocessing.py:30–41). For pd.NA, the comparison raises an ambiguous-truth error, is caught, and returns false. _col_to_str_tokens then emits the literal token "<NA>", not "__MISSING__" (preprocessing.py:44–52). A pandas StringDtype categorical with pd.NA also makes the baseline SimpleImputer raise TypeError in the local check.

**Surgical patch:** Before either path imputes, convert every declared categorical column to a homogeneous object/string representation and replace scalar missing values with the sentinel explicitly. Do this before SimpleImputer and OneHotEncoder so integer/bool category values cannot be mixed with the string sentinel. In the Dendro numeric path, use a nullable-aware conversion to float with pd.NA mapped to np.nan, or route nullable booleans through the categorical path. Replace _is_missing_scalar with a scalar-safe missing check that recognizes pd.NA/NaT. Add a small read-only preflight over the actual OpenML fold dtypes and missing counts before launching the Kaggle benchmark.

## P1 High-Leverage Improvements

### P1-1. MCP math is correct, but the selected checkpoint often stops before the gate can sparsify

The loss is a mean over members and rows:

\[
L=\frac{1}{MB}\sum_{m=1}^{M}\sum_{b=1}^{B}\ell_{mb}.
\]

For a shared gate \(g_j\),

\[
\frac{\partial L}{\partial g_j}
=\frac{1}{M}\sum_{m=1}^{M}\frac{1}{B}\sum_{b=1}^{B}
\frac{\partial \ell_{mb}}{\partial g_j}.
\]

There is no extra \(1/M\) attenuation when member gradients align: the sum across members cancels the mean's \(1/M\). Opposing member gradients can cancel, and independent noise averages down. The concern is the measured gradient relative to the MCP slope, not a missing factor in the implementation.

For the supplied \(\lambda=0.08\), \(\gamma=8.5\), the MCP flat point is \(0.68\). In the active region, the penalty slope is \(\lambda-g/\gamma\), which is about \(0.02706\) at \(g=0.45\). If the loss gradient is \(q=\partial L/\partial g\), the gate initially shrinks when \(q \ge -0.02706\), and grows when \(q < -0.02706\). A sustained supporting gradient stronger than this initial slope can carry a nonzero gate through \(0.68\), because the MCP slope decreases to zero as \(g\) approaches the flat point. Once a gate reaches exact zero, however, the proximal threshold makes zero absorbing unless \(q < -0.08\). This is a hysteresis gap: a modest signal can preserve or grow a nonzero gate but cannot reactivate a gate already zeroed. The per-gate gradient clamp at ±2 does not change these thresholds for ordinary gradients.

The schedule sets \(\sum\eta_g\approx16\) only if all 120 epochs run. Under zero loss gradient, the exact MCP recurrence reaches zero around epoch 40. If training stops after 23 epochs, the final gate is still about \(0.231\). More consequentially, early stopping restores the best validation checkpoint: if epoch 3 remains best and patience expires, the restored gate is about \(0.428\), not zero. The schedule therefore does not deliver the advertised exact-zero distractor behavior for an early selected checkpoint.

| Inner-train size | Tier / batch | Steps per epoch | Initial \(\eta_g\) per batch | Zero-gradient gate after 23 epochs | First zero-gradient zero |
|---:|---:|---:|---:|---:|---:|
| Bioresponse, 1,945 | 0 / 128 | 16 | 0.015873 | 0.230806 | about epoch 40 |
| compas, 2,814 | 0 / 128 | 22 | 0.011544 | 0.230880 | about epoch 40 |
| electricity, 11,333 | 2 / 256 | 45 | 0.005644 | 0.230982 | about epoch 40 |
| Higgs, 11,333 | 2 / 256 | 45 | 0.005644 | 0.230982 | about epoch 40 |
| albert, 11,333 | 2 / 256 | 45 | 0.005644 | 0.230982 | about epoch 40 |

These are schedule-only recurrences; they assume a zero data gradient and do not predict the trained gate values.

**Surgical patch:** At dendrogate_v4_torch.py:490–554, log unclipped and clipped gate-gradient quantiles and gate trajectories before each proximal step. At lines 561–603, retain the trajectory corresponding to the selected checkpoint and report its cumulative \(\sum\eta_g\). Before shipping the sparsity claim, calibrate \(\lambda\) and the integrated step budget against those gradients and the early-stop horizon, and state the minimum gradient required to reactivate a zero. Do not call the selected gates sparse unless the restored state verifies it.

### P1-2. Temperature, epoch, and KRF settings are selected on one small validation split

The same val_idx selects the best epoch (up to 117 evaluations, dendrogate_v4_torch.py:561–588), temperature (9 candidates, lines 617–628), and KRF configuration (3 betas × 4 taus × 5 alphas = **60**, lines 687–712). For Bioresponse, that validation fold is about 340 rows. The prompt's 72-point count does not match the checked code; the current grid has 60 combinations. alpha=0 is not a grid value, although initializing best_nll from trunk NLL and requiring an improvement does provide a no-KRF fallback.

This is not outer-test leakage, but repeated selection on one small validation set can overfit calibration and confidence gating, then understate its benefit.

**Surgical patch:** Separate epoch stopping from calibration, for example with a dedicated calibration split, or use a predeclared low-dimensional KRF configuration. If retaining the grid, report the candidate count and compare selected calibration against an untouched calibration fold or cross-fitted predictions. Keep the outer test fold out of every choice.

### P1-3. KRF's spectral-radius claim is defensible; its coefficient matrix is not probability-bounded

The scatter_add_ at lines 321–326 is the adjoint \(A^\top R\): each row of \(A\) contains softmax weights over its top-k neighbors, and the scatter accumulates each weighted residual into the corresponding bank rows. The adjoint indexing is correct.

The distinction in the spectral claim matters. \(A\) is row-stochastic, but \(D_c^{-1}A^\top\) is generally only row-substochastic: its row \(j\) sums to \(c_j/\max(1,c_j)\le1\). Nevertheless, with \(D_c=\operatorname{diag}(\max(1,A^\top\mathbf{1}))\), the matrix \(D_c^{-1}A^\top A\) is similar to \(D_c^{-1/2}A^\top A D_c^{-1/2}\). By Jensen's inequality, \(A^\top A\preceq D_c\), so its eigenvalues are real and in \([0,1]\). Thus the stated spectral-radius bound is true; it does not follow merely from calling both factors stochastic.

The bound does not keep \(C\) in the probability simplex. A small synthetic row-stochastic \(A\), initialized with one-hot \(C\), produced entries from \(-0.312\) to \(1.370\) after three updates. Validation and prediction clamp the weighted result and renormalize it (lines 696–708, 749–764), so returned rows are valid probabilities, but these operations do not make the stored \(C\) probabilistic or eliminate clipping bias.

**Surgical patch:** Decide whether \(C\) represents probabilities or unconstrained residual scores. For probabilities, project or parameterize each row on the simplex during the update and recheck the convergence argument. For scores, name and document it as such and use one explicit score-to-probability mapping. Record the pre-clamp minimum/maximum and fraction of negative or above-one entries per fit.

### P1-4. The baseline comparison gives Dendro fewer training rows and weaker categorical handling

Each baseline is fit on the entire outer training fold (run_grinsztajn_evren.py:255–273). Dendro first reserves 15% of that fold for early stopping and calibration (dendrogate_v4_torch.py:427–474) and does not refit on those rows. This means Dendro trains on about 85% of baseline training rows.

All baselines receive the same median-imputed/OHE matrix, including CatBoost and LightGBM (run_grinsztajn_evren.py:152–189). That is a controlled common-matrix comparison, but not a comparison against their usual native categorical input; Dendro also receives OOF target encodings and frequency features unavailable to the baseline matrix. Results should not be presented as fully tuned/native tree-ensemble parity.

**Surgical patch:** Give every model the same outer-training information budget and declare whether the target is a common-preprocessed-matrix comparison or a native-input comparison. For native-input baselines, pass raw categorical columns with their categorical metadata; for common-matrix results, say so in the notebook title/summary and report each model's effective training rows.

### P1-5. Numeric discrete/nominal columns still receive invented ordinal geometry

For suite 337, cat_cols is empty for numerical features. Auto-detection treats numeric DataFrame columns as numeric (preprocessing.py:132–147), then every column with more than two imputed values gets RankGauss, target-aware PLE ramps, and periodic features (lines 300–327). A numeric-coded nominal feature with three or more values therefore gets an ordering and threshold structure it may not have. Tie-aware midranks fixed duplicate knots from v0.3, but do not fix the semantic type assumption.

**Surgical patch:** Use OpenML feature metadata to separate true numeric/ordinal columns from nominal-coded numeric columns, and pass the nominal names to the categorical encoder. Log the resulting type counts per fold. If metadata cannot distinguish ordinal from nominal, mark the assumption and include a sensitivity run.

### P1-6. The rare-class OOF fallback leaks each row through the prior

When min_class < 2, oof_splits is empty (preprocessing.py:356–364) and the code falls back to leave-one-out category counts (lines 407–413). The category sum excludes the row, but the smoothing prior self.cat_priors_ was computed from all rows at lines 341–345 and includes that row's label. Thus this fallback is not strictly OOF. It is a small effect for large folds, but it violates the stated zero-target-leakage guarantee for the exact rare-class edge that activates the fallback.

**Surgical patch:** In the fallback, compute the smoothed prior excluding each row, or build a fold-specific prior from the rows used for that row's encoding. Add a diagnostic for the minimum class count and which encoding path was used.

## P2 Minor Polish / Diagnostics

1. run_grinsztajn_evren.py:243–252 samples up to 20,000 rows uniformly before StratifiedKFold. A rare class can be reduced below the requested fold count; there is no class-count preflight. The fallback inner split in fit is also unstratified when any class has fewer than two examples (dendrogate_v4_torch.py:427–440). Add an explicit class-count check and either stratified sampling or a clear skip.
2. Single-class data are not a supported scoring case: the model can construct one output class, but _score_model calls log_loss with a one-label set and may call binary AUC (run_grinsztajn_evren.py:131–140). The specified benchmark tasks are classification tasks with multiple classes, but add a clear error rather than an obscure metric failure. The requested multiclass path itself is structurally supported; KRF uses top-two margins and the output head has \(C\) classes.
3. The two zero-width cases are handled separately: all-compact data avoid continuous embedding parameters, and all-continuous data avoid compact concatenation. A truly zero-column input still reaches torch.cat([]) at dendrogate_v4_torch.py:233–252; reject it early.
4. The notebook is source-synchronized, has seven cells in correct order, and its normal cell dependencies are present: cell 2 defines the preprocessor/model, cell 3 the synthetic datasets, cell 4 metrics/model factories, cell 5 OpenML records, cell 6 summaries. display is available in Kaggle IPython. Remaining execution polish: cell 1 installs unpinned openml; optional baseline import failures are silently swallowed in the notebook version; cell 5 appends to a result file without resume/deduplication. Keep a package/version manifest, print the models actually available, and make notebook reruns idempotent.
5. select_adaptive_capacity first receives raw width only to choose preliminary n_bins, then overwrites that field with the preliminary value after final post-preprocessing selection (dendrogate_v4_torch.py:448–461). For these capped suites the row-count branches dominate and this does not change the listed tier, but it is not a general post-preprocessing capacity rule. Select n_bins from the fitted type counts too, or document this deliberate exception.
6. For binary numeric columns with missing values, median imputation can introduce a third value of 0.5 and send the column through the continuous path (preprocessing.py:286–309). Preserve the binary type before imputation or explicitly document this encoding choice.

Edge checks that passed: the model branches support d_cont = 0 when compact inputs exist and d_compact = 0 when continuous inputs exist; KRF caps k at n_bank − 1 and is disabled below 32 rows; val_fraction = 0 skips validation and KRF.

## Exact parameter/FLOP table

The parameter count follows the current module in dendrogate_v4_torch.py:182–219. Let \(d_c=d_{\text{cont}}\), \(d_k=d_{\text{compact}}\), \(d=d_c+d_k\), \(I=d_c e+d_k\), \(r=1+n_b+2n_f\), \(H=\text{hidden\_dim}\), \(L=\text{n\_layers}\), \(M=\text{n\_members}\), and \(C=\text{n\_classes}\). Then:

\[
P=d_c(n_f+re+e)+(M+1)d+(M+H)I+2MH+L(3H^2+5MH+2H)+2H+HC+MC.
\]

Dense matrix multiply FLOPs per row are:

\[
F_{\text{dense}}=2d_c r e+2MHI+6MLH^2+2MHC.
\]

This counts the feature einsum, shared stem applied to all members, three dense projections per residual block/member, and member heads. It excludes elementwise work, normalization, nonlinearities, preprocessing, and KRF. FLOPs count multiply and add as two operations.

The requested \(N_{\text{tr}}\) values select tier 0 for Bioresponse/compas and tier 2 for electricity/Higgs/albert. Post-preprocessing widths vary by fold because numeric binary/missing flags and observed categorical cardinalities vary. Thus the table gives exact code-derived values for stated widths and exact formulas/ranges where \(d_k\) is fold-dependent; the source logs only \(d_{\text{total}}\), so a single fixed compas/albert scalar cannot be claimed without the actual fold widths. For benchmark raw dimensions, see the [Grinsztajn classification benchmark table](https://proceedings.neurips.cc/paper_files/paper/2024/file/2ee1c87245956e3eaa71aaba5f5753eb-Paper-Conference.pdf#page=52).

| Dataset | Assumed post-prep widths \((d_c,d_k)\) | Tier \((e,n_b,n_f,H,L,M)\) | \(I\) | Parameters | Dense FLOPs/row | Inner rows; parameters/row |
|---|---:|---:|---:|---:|---:|---:|
| Bioresponse | \((419,0)\) | \((4,8,4,128,2,12)\) | 1,676 | 389,715 | 7.571 M | 1,945; 200.4 |
| compas | \((3,q)\), \(q=16\)–112* | \((12,8,4,128,2,12)\) | \(36+q\) | \(123{,}523+153q\) = 125,971–140,659 | \(2{,}477{,}256+3{,}072q\) = 2.526–2.821 M | 2,814; 44.7–50.0 |
| electricity | \((7,0)\) | \((16,16,8,256,3,16)\) | 112 | 696,495 | 19.816 M | 11,333; 61.5 |
| Higgs | \((24,0)\) | \((16,16,8,256,3,16)\) | 384 | 780,152 | 22.062 M | 11,333; 68.9 |
| albert | \((21,q)\), \(q=20\)–140* | \((16,16,8,256,3,16)\) | \(336+q\) | \(765{,}389+289q\) = 771,169–805,849 | \(21{,}665{,}440+8{,}192q\) = 21.829–22.812 M | 11,333; 68.0–71.1 |

\* For compas, \(q\) is the sum across eight categorical fields: each contributes two base channels (target encoding plus frequency), and contributes \(k_i\) OHE columns when its training-fold cardinality \(k_i\) is 2–12. The range assumes three continuous columns, no extra numeric binary/missing channels, and 1–12 observed levels per categorical feature. For albert, the range assumes 21 continuous and 10 categorical columns; each categorical contributes two base channels and up to 12 OHE columns. A fold with numeric binary/missing columns changes these values. The benchmark appendix lists compas as 3 numerical plus 8 categorical features; the table's \(q\) remains data/fold dependent.

## Surgical patch checklist

| Priority | Exact location | Patch |
|---|---|---|
| P0-1 | scripts/build_kaggle_notebook.py:35–74, 344–352; notebook cell 2 | Remove the concatenated duplicate future import; validate with compile, rebuild, and compare all seven cells exactly. |
| P0-2 | preprocessing.py:30–52, 132–177; run_grinsztajn_evren.py:152–189; notebook cell 5 equivalent at builder lines 196–214 | Normalize categorical values and missingness before imputation/encoding; convert nullable booleans safely and test actual OpenML fold dtypes. |
| P1-1 | dendrogate_v4_torch.py:47–65, 490–554, 561–603 | Calibrate MCP thresholds and cumulative step budget against clipped/unclipped gradient diagnostics and the restored early-stop checkpoint. |
| P1-2 | dendrogate_v4_torch.py:605–642, 680–712 | Reduce or cross-fit calibration choices; keep epoch selection, temperature, and KRF selection from reusing one small validation set. |
| P1-3 | dendrogate_v4_torch.py:304–328, 672–718, 749–764 | Define whether \(C\) is simplex probability or residual score; enforce or map that meaning explicitly and record bounds. |
| P1-4 | run_grinsztajn_evren.py:152–189, 255–273; dendrogate_v4_torch.py:427–474 | Equalize or disclose training-row budgets; label the common OHE comparison and add native categorical baselines if claiming best-practice tree comparisons. |
| P1-5 | preprocessing.py:132–147, 300–327 | Use OpenML feature metadata to avoid applying ordinal RankGauss/PLE geometry to numeric-coded nominal columns. |
| P1-6 | preprocessing.py:341–345, 407–414 | Exclude the current row from the prior in the rare-class LOO fallback. |
