# DendroGateNet v0.3: Pre-Run Mathematical and Implementation Audit

## Verdict

The shipped v0.3 code is materially more expressive than v0.2.1, but three headline claims do not match its implementation: MCP sparsity is applied with the wrong geometry for Adam, the row-conditional gate can read features that the global gate suppresses, and the purported DTSemNet head has no tree incidence structure. The most serious statistical risk is the fixed 16-member, 256-wide, three-block trunk on the small tables: the number of trainable parameters is hundreds of times the inner-training row count on Bioresponse and Compas, even though members share most trunk weights.

This is a source audit and forecast, not a v0.3 benchmark result. The code inspected is [dendrogate_torch.py](../src/neuro_decision/models/dendrogate_torch.py), the runner is [run_grinsztajn_evren.py](../scripts/run_grinsztajn_evren.py), and the reference scores are [Kaggle Run 1](../results/kaggle_v021_grinsztajn_23.md). No model run was performed for this audit.

## 1. Exact math and code audit

### 1.1 AdamW followed by Euclidean MCP proximal mapping

For the nonnegative global gate $g_j$, the MCP penalty is

\[
R(g)=
\begin{cases}
\lambda g-g^2/(2\gamma), & 0\le g\le \gamma\lambda,\\
\gamma\lambda^2/2, & g>\gamma\lambda.
\end{cases}
\]

The code first updates `g_global` through AdamW, then calls `_mcp_prox_inplace` with the scalar gate learning rate. With 
$q_{t,j}=\hat m_{t,j}/(\sqrt{\hat v_{t,j}}+\epsilon)$, its actual update is

\[
z_{t,j}=g_{t,j}-\eta_t q_{t,j},\qquad
g_{t+1,j}=\Pi_{[0,1]}\!\left(\operatorname{prox}^{\rm Euclid}_{\eta_t R}(z_{t,j})\right).
\]

That is the exact code-level update: Adam's momentum and coordinatewise adaptive scaling propose $z_t$, and a scalar Euclidean MCP map is then applied. It is not plain proximal SGD, and it is not the proximal step for Adam's diagonal metric. For a positive proposal $z$, the map is zero for $z\le\eta\lambda$, equals $(z-\eta\lambda)/(1-\eta/\gamma)$ for $\eta\lambda<z\le\gamma\lambda$, and equals $z$ above $\gamma\lambda$. A metric-consistent Adam proximal step would use an effective coordinate step $\eta_{t,j}=\eta_t/(\sqrt{\hat v_{t,j}}+\epsilon)$, giving coordinatewise thresholds $\eta_{t,j}\lambda$ and denominator $1-\eta_{t,j}/\gamma$. The source instead uses the same scalar $\eta_t$ for every coordinate after Adam has scaled them differently. The relevant code is [the MCP map](../src/neuro_decision/models/dendrogate_torch.py#L179) and [the AdamW step and prox call](../src/neuro_decision/models/dendrogate_torch.py#L521).

With the defaults, $\lambda=0.06$, $\gamma=14$, and $\gamma\lambda=0.84$. `g_global` starts at 0.75. The gate-group learning rate starts at 0.0045 and ends at 0.00036, so the exact-zero threshold $\eta\lambda$ is only 0.00027 at the start and 0.0000216 at the end. More subtly, in the MCP concave region and with no data-gradient update, the recurrence is

\[
g_{t+1}=\frac{g_t-\eta_t\lambda}{1-\eta_t/\gamma},\qquad
g_{t+1}-g_t\simeq-\eta_t(\lambda-g_t/\gamma).
\]

At the initialization 0.75, the shrinkage slope is only $0.06-0.75/14=0.00643$, about 10.7% of $\lambda$. Repeated prox steps reach zero only when approximately

\[
\sum_t\eta_t \gtrsim \gamma\log\frac{0.84}{0.84-0.75}=31.3.
\]

At 140 epochs, a 20k-row task has roughly 45 minibatches per epoch after the runner's outer fold and the model's internal validation split. Even if it completes every epoch, the cosine schedule sums to only about 15.3 gate-learning-rate units; the zero-gradient recurrence leaves a gate near 0.57. For Bioresponse, Compas, and eye_movements, the corresponding full-run totals are about 2.7, 3.7, and 5.8, leaving gates near 0.73, 0.72, and 0.70. Early stopping reduces these totals further. These are regularizer-only calculations; data gradients can move gates in either direction.

Adam makes that qualification decisive. Its normalized update $q_{t,j}$ can be order one even when the raw feature gradient is small, while the MCP slope at the initial gate is only 0.00643. At an exact zero, a gate is reactivated whenever an outward Adam direction satisfies $|q_{t,j}|>\lambda=0.06$; the optimizer's moment state is not reset when the parameter is clamped to zero. Thus exact zeros are neither guaranteed nor necessarily absorbing. The current operation is a heuristic composite, not reliable distractor selection. It can shrink, stall, drift, and revive gates according to minibatch momentum.

**Surgical correction:** choose one optimizer geometry. The smallest auditable change is to exclude `g_global` from AdamW and do a true proximal-SGD update $g^+=\Pi_{[0,1]}\operatorname{prox}_{\eta R}(g-\eta\nabla L)$, with $\lambda$ recalibrated on inner training/validation data because SGD gradients have a different scale. If Adam must be retained, implement a diagonal-metric proximal step from the Adam state and use coordinatewise effective steps. Log per-epoch gate quantiles, zero counts, and zero-to-nonzero transitions. Do not describe the present update as an “exact zero-bias” optimizer for Adam.

### 1.2 Conditional-gate leakage around the global mask

The forward pass constructs `x_unmasked`, feeds it into `ctx_in`, and computes `g_cond` before multiplying by `g_global`. Only afterward is the feature representation multiplied by global, conditional, and member gates. Therefore the global gate masks the feature's direct value path but does not mask its path into the context network. If `g_global[j]` reaches zero, feature $j$ can still change every conditional gate that `ctx_out` predicts. This bypass is explicit in [the conditional gate path](../src/neuro_decision/models/dendrogate_torch.py#L376).

On Bioresponse, assuming its 419 numerical columns have more than two distinct values, the adaptive feature width is 4, so `in_dim=419×4=1,676`; the rank is 24. `ctx_in` and `ctx_out` alone contain 50,723 trainable parameters, before the trunk. Roughly 400 irrelevant columns can therefore enter the learned context summary while the model decides which other columns to open. Low rank limits output rank; it does not prevent the context net from fitting training-specific correlations among distractors. The zero initialization of `ctx_out` makes the initial conditional gate equal to one, but it does not remove the bypass once `ctx_out` learns.

**Clean fix:** train the static selector first, derive a hard feature mask from inner-training data, freeze that mask, and build `x_context` only from selected feature groups. Apply the same mask at inference. Merely detaching `g_global` is not a fix: the excluded raw values would still affect the forward context. Until the hard-mask path is implemented and ablated, the minimal safe v0.3.1 choice is `g_cond=1`.

### 1.3 The head is not DTSemNet and cannot represent its exact tree semantics

The actual head creates $J=32$ affine split values, concatenates $\operatorname{ReLU}(a_i)$ and $\operatorname{ReLU}(-a_i)$, then applies a **trainable** `Linear(64, 32)`, a temperature softmax, and a trainable `Linear(32, n_classes)`. This is a shallow ReLU-to-softmax mixture head; `path_scores` learns arbitrary combinations of split half-spaces. There is no fixed binary-tree incidence matrix, no defined left/right descendant relation, and no hard leaf selection. Finite-temperature softmax mixes all 32 latent outputs. The head is then added to trunk logits, which would also destroy exact-tree prediction semantics even if its internal route were exact. The mismatch is visible in [the head implementation](../src/neuro_decision/models/dendrogate_torch.py#L248).

For a real binary tree with internal nodes $i=1,\dots,J$, define

\[
a_i(x)=w_i^\top x+b_i,\quad u_i=\operatorname{ReLU}(a_i),\quad v_i=\operatorname{ReLU}(-a_i).
\]

For each leaf $\ell$, the fixed incidence coefficients are

\[
\delta^{\top}_{i\ell}=0\text{ if }\ell\text{ is a left descendant of }i,\text{ else }1,
\quad
\delta^{\perp}_{i\ell}=0\text{ if }\ell\text{ is a right descendant of }i,\text{ else }1.
\]

If $\ell$ is not below node $i$, both coefficients are one. The leaf score is

\[
s_\ell(x)=\sum_{i=1}^{J}\left(\delta^{\top}_{i\ell}u_i(x)+\delta^{\perp}_{i\ell}v_i(x)\right),
\qquad \ell^*(x)=\arg\max_\ell s_\ell(x).
\]

Only the split weights and biases are trainable; $\delta^\top,\delta^\perp$ are fixed buffers generated from a declared topology. The selected leaf includes the positive half-space activation for each decision on its path; every different leaf omits at least one such positive term, so its score is strictly lower away from a split boundary. For classification with leaf labels $\Theta_\ell$, class scores can be $z_c=\max_{\ell:\Theta_\ell=c}s_\ell$; their argmax preserves the tree's class prediction. This is the DTSemNet construction described in [Panda, Genest & Easwaran, JMLR 2026](https://jmlr.org/papers/v27/25-2047.html) and the [paper PDF](https://perso.crans.org/genest/PGE26.pdf).

There is also a topology count error: a proper full binary tree with 32 leaves has 31 internal nodes. A complete depth-5 tree is $J=31,L=32$; a full tree with $J=32$ has $L=33$. The shipped $J=L=32$ is not a full binary tree. For v0.3.1, either replace this module with the fixed-incidence construction and correct the node/leaf count, or remove it and rename it a “soft ReLU residual head.” If retaining its logits as an additive trunk residual, do not claim the *combined classifier* is an exact tree.

### 1.4 Capacity, overfitting risk, compute, and VRAM

For the requested binary tasks, let `$c=d_{cont}$` and `$b=d_{bin}$` (including one-hot columns and learned missingness flags). Set `$e=16$` when `$c\le40`, `$e=8$` when `$40<c\le150`, and `$e=4$` when `$c>150`; then set `$I=ce+b$`, `$d=c+b$`, and `$r=\min(24,\max(8,d))$`. With the shipped defaults `$M=16,H=256,L=3,n_{freq}=8,n_{bins}=16,J=L_{leaf}=32,C=2$`, the exact parameter count implied by the module is

\[
N_\theta=c(8+34e)+(288+r)I+(18+r)d+652{,}419+r.
\]

This includes the encoder, all three shared residual blocks, member-specific vectors, context gate, and the *current* soft tree head. It assumes no extra missingness flags beyond `$b$`. The table's “inner train” column follows the runner's 3-fold split and the model's 15% internal validation split; counts are approximate where fractional splits occur.

| Dataset | (c,b) assumption | (e,I,d,r) | Parameters | Dense matmul FLOPs / row | Inner-train rows; parameters / row |
|---|---:|---:|---:|---:|---:|
| electricity 337 (20k×7) | 7, 0 | 16, 112, 7, 8 | 689,625 | 20.0M | 11,333; 61 |
| Higgs (20k×24) | 24, 0 | 16, 384, 24, 24 | 786,507 | 22.5M | 11,333; 69 |
| albert (20k×31 raw + OHE) | 21, 20–140 | 16, 356–476, 41–161, 24 | 776,829–819,309 | 22.3–23.4M | 11,333; 69–72 |
| Bioresponse (3434×419) | 419, 0 | **4**, 1,676, 419, 24 | 1,253,289 | 34.6M | 1,945; **644** |

For a full albert table with 21 numeric plus 10 categorical columns and at most 14 levels per category, OHE can produce at most 140 binary columns. The 20-column lower bound applies only if every categorical field retains at least two observed levels in the fold; the actual fold width may be smaller. The runner logs raw `X_df.shape[1]`, not this post-OHE width, so it does not record the actual `$b$`. The dataset type counts are reported in the [Grinsztajn benchmark data table](https://proceedings.neurips.cc/paper_files/paper/2024/file/2ee1c87245956e3eaa71aaba5f5753eb-Paper-Conference.pdf#page=52). Bioresponse is **not** using `feat_emb=16`; because `$c=419$`, it uses 4. Its overfitting risk remains high because the fixed trunk and heads still total 1.25M parameters for about 1,945 training rows.

Dense matmul FLOPs above count multiply-add as two FLOPs and exclude activations, normalization, dropout, softmax, and preprocessing. They use the actual vectorized member dimension: the 16 members repeat trunk and tree computations even though most weights are shared. The fixed residual trunk alone is about 640k parameters and dominates every small-input case. Thus 7-feature electricity still carries about 20M dense FLOPs per row and 690k parameters. This is architectural overbuild, even where `$N=20{,}000$`.

Parameter/row ratios are risk indicators, not a proof that the model will overfit. The small-`$N$` cases are especially weak: if Compas has 3 numeric plus 8 binary categorical fields, OHE gives `$c=3,b\approx16$`, about 674k parameters for about 2,814 inner-training rows (240 parameters/row). For numerical eye_movements 337, `$c=20,b=0$` gives about 763k parameters for about 4,311 rows (177/row). The 334 eye_movements version has categorical columns, so its exact count depends on the unreported OHE width. Dropout 0.15 and AdamW decay 0.001 are regularizers, but they do not make the members independent or replace capacity selection. Early stopping uses the internal validation set but does not refit on those rows.

Memory is not the leading T4 risk, but the high-dimensional case is not free. FP32 parameters, gradients, and two Adam moments require roughly 16 bytes per parameter: about 10.5 MiB for electricity, 12.0 MiB for Higgs, 11.9–12.5 MiB for albert, and 19.1 MiB for Bioresponse, before temporary optimizer buffers. The preprocessed train-plus-validation tensors held on device are approximately 6.1, 20.8, 19.2–25.3, and 62.2 MiB, respectively. At batch 256, Bioresponse's `x_gated` alone is about 26.2 MiB and `G` about 6.6 MiB; each `$M\times B\times H$` activation is 4 MiB per tensor and autograd retains multiple block intermediates. Exact peak VRAM requires a profile; the source does not report one. The main concern is statistical capacity and excess compute, not a demonstrated out-of-memory failure.

### 1.5 Categorical, discrete, tie, and missing-value behavior

- `TypedRankGaussPLEPreprocessor` classifies only columns with at most two imputed training values as binary. An integer feature with 3–10 values is sent through RankGauss + 16 PLE ramps + periodic embeddings. That is appropriate only if its numeric order is meaningful; a numeric-coded nominal feature gets an invented order. The preprocessor has no ordinal/nominal metadata.
- For discrete columns, `np.quantile` creates repeated `q_vals_` knots. `np.interp` requires increasing `xp`; NumPy documents non-increasing interpolation results as meaningless. The code has no tie-aware midrank rule, so tied levels do not receive a principled empirical-CDF midpoint. Use $u(x)=\{\#(X<x)+0.5\#(X=x)\}/n$ for observed values, or use explicit ordinal/category encoders from metadata. NumPy's constraint is in the [official `interp` docs](https://numpy.org/doc/stable/reference/generated/numpy.interp.html).
- Test values below or above the fitted training range are clamped by `np.interp` to $u=0$ or $u=1$. RankGauss then clips, but all out-of-range values share saturated PLE/rank encodings. This is weak extrapolation behavior.
- Direct model use with numeric NaNs does preserve numeric missingness: the preprocessor finds missing columns before median imputation and appends flags. But a categorical missing value is not preserved in the OpenML “raw” path: `keep_num_nans=True` only bypasses the numerical imputer; the categorical pipeline still runs `SimpleImputer(strategy="most_frequent")` before OHE. OHE dummies themselves are created after that imputer and normally contain no NaNs. Missing category state is therefore erased, and unknown test categories with `handle_unknown="ignore"` become all-zero OHE vectors.
- The CatBoost/other-model matrix (`keep_num_nans=False`) uses `SimpleImputer(strategy="median")` on numeric columns, whose current default drops all-empty training columns. The Dendro matrix passes those numeric columns through and its own preprocessor retains them as imputed constants plus missing flags. Thus the two model paths can have different effective feature sets. The category branch may also drop an all-empty source category before OHE. Set `keep_empty_features=True` where consistent dimensions are required and add missing-category indicators/sentinels explicitly. See [scikit-learn's imputation guide](https://scikit-learn.org/stable/modules/impute.html#keeping-the-number-of-features-constant) and [OneHotEncoder docs](https://scikit-learn.org/stable/modules/generated/sklearn.preprocessing.OneHotEncoder.html).
- The runner's `n_features` report is the raw DataFrame width, not post-OHE `$d_{eff}$`. Record `d_cont`, `d_bin`, missing counts, and OHE categories per fold before interpreting the model-size or runtime results.

## 2. Pre-run predictions for the 23 datasets

The forecast below is **absolute accuracy-point change from v0.2.1 Run 1**, not a confidence interval or a promised result. “Likely still behind” compares with the best of CatBoost and LightGBM in that table. Predictions follow the observed baseline gaps and the code changes: more depth and less feature starvation should help dense tasks; compact OHE and finer PLE should help some mixed/high-threshold tasks; the leakage and small-`$N$` risks limit the gains.

**Reproducibility caveat:** the current runner imports `DendroGateNetTorch`, and that compatibility alias now points to `DendroGateNetV3Torch` ([alias](../src/neuro_decision/models/dendrogate_torch.py#L682)). The v0.2.1 Run 1 table is historical; rerunning this checkout does not recreate that baseline. Pin the old implementation/commit for a paired comparison.

| Suite | Dataset | Forecast vs v0.2.1 | Forecast vs CatBoost/LightGBM | Main reason |
|---:|---|---:|---|---|
| 334 | compas-two-years | 0 to +1 pp | likely retains its small lead; overfit risk | v0.2.1 already led both boosters; extra capacity has little headroom |
| 337 | credit | 0 to +1 pp | likely tie/near-tie | already within 0.2 pp of CatBoost |
| 337 | Diabetes130US | 0 to +1 pp | likely tie/near-tie | already within 0.3 pp of CatBoost; seven-feature table does not need this trunk |
| 334 | covertype | +2 to +4 pp | could catch or pass LightGBM | binary OHE is no longer expanded through all 9 legacy channels; strong encoding correction |
| 337 | covertype | 0 to +2 pp | likely remains near the current tie | current gap is tiny; this suite's numerical encoding is already compact |
| 337 | default-credit | 0 to +1 pp | likely near-tie | little headroom and no clear v0.2.1 failure mode the new head targets |
| 337 | MiniBooNE | 0 to +1 pp | likely remains slightly behind | v0.2.1 was already close; extra nonlinear capacity may not beat boosted thresholds |
| 337 | pol | 0 to +1 pp | likely remains behind by about 0.5–1 pp | near-ceiling accuracy; little room for a 2–5 point jump |
| 334 | default-credit | 0 to +1 pp | likely remains slightly behind | OHE/type cleanup may help, but v0.2.1 gap was already under 1 pp |
| 334 | road-safety | +1 to +2 pp | likely still trails slightly | compact categorical representation helps; irregular category/threshold interactions remain |
| 337 | bank-marketing | 0 to +1.5 pp | likely still trails | small sample and irregular threshold risk |
| 337 | MagicTelescope | 0 to +1.5 pp | likely still trails by around 0.5–1.5 pp | smooth feature maps help, but threshold ensemble bias remains stronger |
| 337 | california | 0 to +2 pp | likely still trails by 0–2 pp | 16-bin PLE may help; nonlinear local thresholds still favor boosters |
| 337 | heloc | +1 to +2 pp | likely still trails | small sample, 22 features, and uncertain gate selection |
| 337 | Bioresponse | +2 to +4 pp | likely still trails by roughly 0–2.5 pp | bottleneck compresses 419 features and deeper interactions help; MCP sparsity is too weak to trust and context leaks noise |
| 337 | house_16H | +1 to +3 pp | may close most of the gap, could remain slightly behind | more depth and finer numerical basis directly target the prior weakness |
| 334 | electricity | +2 to +4 pp | likely still trails by 0–2 pp | finer PLE/periodic maps and compact categorical column; 334 baseline gap is large |
| 337 | electricity | +2 to +4 pp | likely still trails LightGBM and may narrowly miss CatBoost | fine thresholds are the best targeted change, but Run 1 gap is 3.3–4.4 pp |
| 334 | albert | +2 to +4 pp | likely still trails slightly | compact OHE avoids the v0.2.1 dummy expansion; 10 categorical fields and high effective width remain difficult |
| 334 | eye_movements | +2 to +4 pp | likely still trails by about 1–3 pp | fine PLE targets thresholds; 7.6k rows make the 16×256×3 trunk high variance |
| 337 | jannis | +2 to +4 pp | likely still trails by about 1–4 pp | depth addresses the shallow bottleneck, but the global gate is not robust distractor selection |
| 337 | Higgs | +2 to +4 pp | likely still trails by about 1–4 pp | the strongest dense-signal case for added depth; v0.2.1 gap was 5.6 pp |
| 337 | eye_movements | +2 to +4 pp | likely still trails by about 2–4 pp | finer ramps may help, but this was the largest Run 1 gap and `$N=7.6k$` is small for this model |

The most plausible 2–5 pp improvers are **334 covertype, both electricity tasks, albert, Bioresponse, house_16H, both eye_movements tasks, jannis, and Higgs**. I would not predict a broad CatBoost/LightGBM win from those gains: the largest starting gaps are also where the remaining inductive-bias and capacity risks are strongest. The old table reports only one three-fold mean and no uncertainty intervals, so close rankings are especially fragile. The [original Grinsztajn benchmark](https://papers.neurips.cc/paper_files/paper/2022/file/0378c7692da36807bdec87ab043cdadc-Paper-Datasets_and_Benchmarks.pdf) also used extensive tuning; this runner uses three stratified folds and mostly fixed baseline settings, so conclusions apply to this protocol, not to the full benchmark leaderboard.

## 3. Ranked v0.3.1 fixes

1. **Make gate optimization coherent.** Use proximal SGD for `g_global` with λ calibrated for raw gradients, or implement the coordinatewise Adam-metric MCP step. Keep the gate out of AdamW if using proximal SGD. Add diagnostics for gate trajectories and reactivation. This directly addresses the claim that noisy features become exact zero.
2. **Close the context bypass.** Remove `ctx_in(x_unmasked)` or feed it only a frozen, hard-selected feature subset created from inner-training data. Do not use `detach()` as a substitute for masking. Keep `g_cond=1` as the minimal control until this path proves useful.
3. **Fix or remove the false tree head.** For an exact tree, register a fixed `$2J\times L$` incidence matrix and select `$J=31,L=32$` for depth five; train only oblique split hyperplanes and route/class outputs using the DTSemNet argmax/max-pool semantics. If it remains a soft residual, rename it and remove “approximation-free” claims. A trunk-plus-tree logit sum is not an exact tree classifier.
4. **Reduce capacity on small tables.** Before claiming a fix on Bioresponse, Compas, or eye_movements, compare a prespecified smaller `$M,H,L$` regime (for example `$M=8,H=128,L=1$`) against the shipped defaults on the same folds. Do not choose the regime from the outer test fold.
5. **Make feature types and the benchmark matrix explicit.** Use tie-aware empirical midranks or declared ordinal/category encoders, preserve category-missing indicators, set explicit empty-column behavior, and log post-OHE dimensions. This also makes the reported FLOPs reproducible.

## 4. Five-way ablation to identify what earned its keep

Use the same preprocessing, outer folds, internal validation split, seeds, epoch budget, optimizer schedule, and scoring code for every arm. Remove disabled modules from the optimizer rather than leaving unused trainable parameters. The comparison is paired per dataset; report accuracy, log loss, fit time, peak VRAM, and (where applicable) gate zero/reactivation counts.

| Arm | Difference from shipped v0.3 | Isolated question |
|---|---|---|
| A. Full v0.3 | None | Reference performance of the submitted composition |
| B. No MCP global gate | Set `$g_{global}=1$`; remove its parameter/prox update | Does global feature selection help under the actual AdamW baseline? |
| C. No conditional gate | Set `$g_{cond}=1$`; remove `ctx_in/ctx_out` | Does row-conditional gating help after measuring its distractor bypass? |
| D. No DNOF member gates | Set `$d_m=1$`; remove `w_div` | Do per-member feature multipliers improve the ensemble? |
| E. No tree residual head | Set `logits_tree=0`; remove `tree_head` | Does the current ReLU-softmax head help at all? |

This leave-one-component-out design estimates each mechanism's marginal contribution inside the shipped model. It does not establish that the components combine additively; report paired differences and do not tune each arm on the same outer test results. For v0.3.1, rerun the five arms after fixes 1–3 before claiming the corrected mechanisms helped.

## Top five concrete flaws and three immediate fixes

1. AdamW's adaptive update is followed by a scalar Euclidean MCP prox; the initial gate is so close to the MCP flat point that regularization alone cannot zero it within the 140-epoch schedule, and Adam moments can revive zeros.
2. `ctx_in` sees all pre-gate features, so a globally suppressed distractor still controls other row-conditional gates.
3. The “DTSemNet” head uses learned path scores and softmax, not fixed tree incidence; `$J=L=32$` is also the wrong count for a full binary tree.
4. Bioresponse fits 1.25M parameters on about 1,945 inner-training rows; Compas and eye_movements are also several hundred thousand parameters on only a few thousand rows.
5. Discrete ties violate `np.interp`'s increasing-knot precondition; categorical missingness is mode-imputed away, and the runner reports raw width instead of post-OHE width.

Immediate fixes: **(1)** replace the Adam-plus-Euclidean-prox hybrid with a declared proximal-SGD or metric-aware Adam update; **(2)** remove the conditional gate's access to unselected columns; **(3)** replace the fake tree head with a fixed-incidence topology or disable it and relabel it honestly.
