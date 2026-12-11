# Ruthless Mathematical Audit of DendroGateNet v0.2.1 and Three v0.3 Blueprints

## Executive verdict

The reported `axis_noise_trap` result is 90.92% versus 97.50% for `HistGBDT`: a 6.58 percentage-point accuracy gap, or 9.08% versus 2.50% error. DendroGateNet makes about 3.63 times as many errors on this task. This is not a small residual difference.

The architecture is a useful feature-gated smooth basis model, but the current evidence does not establish a broadly superior tabular learner. Its key limitations are a shallow order-2 conjunction basis, dense feature mixing, input-independent gates, and an evaluation suite designed around distributions that RankGauss handles unusually well. The benchmark provenance also mixes two materially different implementations.

## 1. Exact model and the `axis_noise_trap` post-mortem

### 1.1 Equations implemented by the Torch model

For feature $j$, the Torch preprocessor estimates the training-fold empirical CDF $\hat F_j$ and interpolates the value to rank $u_j$. It uses $\epsilon=0.5/256$ for the RankGauss channel and produces

\[
\phi_j(x_j)=\left[\Phi^{-1}(\operatorname{clip}(u_j,\epsilon,1-\epsilon)),\;\operatorname{clip}(8u_j-b,0,1)_{b=0}^{7}\right]\in\mathbb R^9.
\]

Thus $P=B+1=9$ channels per feature and $D=dP$ flattened inputs. The feature gate is global across examples; the member gate is also global across examples:

\[
g_j=\sigma(w_{g,j}/\tau_g),\qquad d_{mj}=2\sigma(v_{mj}),\qquad G_{mj}=g_jd_{mj}.
\]

The global gate satisfies $0<g_j<1$, but the effective member gate satisfies $0<G_{mj}<2$. The per-member factor can amplify an input; it is not a pure inhibitory mask.

For member $m$, example $x_n$, and branch $r$,

\[
a^{(k)}_{mnr}=\sum_{j=1}^{d}\sum_{p=1}^{P} G_{mj}\phi_{jp}(x_n)U^{(k)}_{jp,r}+c^{(k)}_{mr},\quad k\in\{1,2\},
\]
\[
p^{(k)}_{mnr}=\sigma(a^{(k)}_{mnr}/\tau_c),\qquad h_{mnr}=s_{mr}p^{(1)}_{mnr}p^{(2)}_{mnr},
\]
\[
\ell_{mnc}=b_{mc}+\sum_{r=1}^{R}h_{mnr}W_{rc},\qquad
p(y_n=c\mid x_n)=\frac1M\sum_{m=1}^{M}\operatorname{softmax}(\ell_{mn})_c.
\]

This is a shared-core ensemble: $U_1,U_2$ and $W$ are common to all members. Members differ through feature multipliers, branch biases/scales, and output biases, so “TabM” should not be read as eight independently parameterized networks.

The Torch objective is average cross-entropy over all members and examples, plus
\[
\lambda_g\,\operatorname{mean}(g)+\lambda_U\left[\operatorname{mean}\sqrt{U_1^2+\epsilon}+\operatorname{mean}\sqrt{U_2^2+\epsilon}\right],
\]
with AdamW weight decay. The branch penalty is elementwise smooth-ℓ1; it is not group sparsity over features or branches.

### 1.2 Why the XOR rule is a poor fit for one order-2 layer

Write the three rules in the synthetic generator as threshold indicators:

\[
A=I(x_1>0.35)I(x_2<0.25),\quad
B=I(x_3<-0.45)I(x_4>-0.10),\quad
C=I(x_1<-0.8)I(x_3>0.6).
\]

Before the independent 3% label flips, the label is $(A\mathbin{XOR}B)\mathbin{OR}C$. Here $A\cap C=\varnothing$ because their $x_1$ conditions conflict, and $B\cap C=\varnothing$ because their $x_3$ conditions conflict. Therefore

\[
y=A+B-2AB+C,
\]
\[
AB=I(x_1>0.35)I(x_2<0.25)I(x_3<-0.45)I(x_4>-0.10).
\]

The XOR correction is a four-literal conjunction. In the near-hard sigmoid limit, a current branch is only
\[
h_r\simeq I(H_{r1}(x)>0)I(H_{r2}(x)>0),
\]
which supplies two half-space tests before the linear readout. The readout can add or subtract branch activations, but it cannot multiply an $A$-branch by a $B$-branch to create $AB$. The natural exact decomposition needs positive terms for $A,B,C$ and a negative term for $AB$; that last term needs four axis predicates. The current model must approximate this cancellation indirectly with several order-2 oblique regions, which is statistically and optimization-wise wasteful on an axis-rule task.

This is an inductive-bias argument, not an impossibility theorem. With enough branches and suitable parameters, sums of smooth products can approximate a more complicated boundary. The 64-branch Torch model has approximation capacity. The failure is that it has no explicit degree-4 or DNF structure, and training must discover a distributed approximation from noisy gradients and distractors. More branches alone increase the search space and do not guarantee the right cancellation.

### 1.3 Dense $U_1,U_2$ versus feature-axis structure

The gate multiplies all $P$ channels belonging to a feature by the same $G_{mj}$, but each column of $U_1,U_2\in\mathbb R^{D\times R}$ then mixes all $dP$ channels. Consequently:

- the feature gate is structured, while the actual branch projections are fully dense;
- the loss does not tell a branch to use a small number of feature axes;
- a threshold on one feature competes with arbitrary mixtures of all features and their PLE ramps;
- a single noise feature can perturb every branch preactivation through $U_1,U_2$.

This flexibility is useful for oblique rules, but it is a poor prior for a task whose target is an axis-aligned DNF. An explicit per-feature literal or group-sparse projection would encode that prior. Current elementwise ℓ1 can shrink individual coefficients, but does not select a feature group coherently.

### 1.4 Model size and inference cost

Let $D=dP$. The Torch parameter count, excluding preprocessing statistics and optimizer state, is

\[
N_{\theta}=2DR+3MR+MC+d+Md+RC.
\]

With the Torch defaults $P=9,R=64,M=8,C=2$:

| Effective features (d) | Flattened width (D) | Parameters | Dense-layer forward FLOPs per row* |
|---:|---:|---:|---:|
| 34 | 306 | 41,154 | 628,736 |
| 100 | 900 | 117,780 | 1,845,248 |
| 1,000 | 9,000 | 1,162,680 | 18,434,048 |

\(*\) Counts multiply-add as 2 FLOPs, including both $D\times R$ projections for each member and the $R\times C$ readout. It excludes sigmoid, softmax, gate elementwise operations, preprocessing, and memory traffic. In general the leading terms are $2dPR$ parameters and $4MdPR$ forward FLOPs per row. At $d=1{,}000$, the trainable dense projections alone have 1.152 million parameters, even before gate and readout parameters. With one-hot encoding, use post-encoding $d_{\mathrm{eff}}$, not raw table column count.

### 1.5 The reported synthetic score is not the Torch model score

`benchmark.py` imports the NumPy `DendroGateNet`, whose defaults are (B=6,M=4,R=40); its 34-feature synthetic input has (D=238) and 19,778 parameters. The OpenML runner imports `DendroGateNetTorch`, whose defaults are (B=8,M=8,R=64). Those are different models with different width, ensemble size, and optimizer/preprocessing behavior. The README says the table is a two-seed mean, but the checked-in synthetic harness constructs `DendroGateNet(seed=0)` once per dataset. The 91.48% headline therefore needs a reproducible run manifest: exact implementation, commit, seeds, and split seeds. Until then it should not be treated as a validated Torch or multi-seed estimate.

## 2. Vulnerabilities on OpenML suites 337 and 334

The runner labels suite 337 as numerical classification (16 tasks) and suite 334 as mixed numerical/categorical classification (7 tasks), matching the two relevant Grinsztajn suite descriptions. They are 23 classification tasks, not the full 45-dataset Grinsztajn benchmark. See the [OpenML suite 337 page](https://www.openml.org/search?id=337&type=study), [OpenML suite 334 page](https://www.openml.org/search?id=334&type=study), and [Grinsztajn et al. NeurIPS paper](https://papers.neurips.cc/paper_files/paper/2022/file/0378c7692da36807bdec87ab043cdadc-Paper-Datasets_and_Benchmarks.pdf).

### Static relevance and conditional rules

$g_j$ and $d_{mj}$ do not depend on $x$. If feature A matters only for rows with feature B above a threshold, the model cannot turn A off in irrelevant rows at the gate. A later branch can sometimes encode the condition, but that asks the shallow dense projections to discover the interaction while A's activation still enters every branch. This is a real weakness for context-dependent relevance, even if the network can approximate some such functions.

### Gate shrinkage and collinearity

The implemented gate penalty is λ times the **mean** gate, $\lambda d^{-1}\sum_j g_j$, not λ times an unnormalized sum. It is convex in $g$, but its composition with sigmoid parameters is not a convex optimization problem. It continuously shrinks every gate and has no exact zeros. For fixed λ, the nominal cost of keeping $k$ features open scales as $k/d$; in high dimensions the penalty per retained feature gets diluted. Correlated informative columns create many near-equivalent solutions, so finite-sample gradients, initialization, and fold variation can choose one proxy arbitrarily and suppress another. The selected feature can then fail under distribution shift. This penalty is not a stable causal feature selector.

### High dimension and small (N)

The flattening width is $D=d_{\mathrm{eff}}(B+1)$. At Torch defaults, $d_{\mathrm{eff}}=1{,}000$ gives $D=9{,}000$, 1.16M total parameters and about 18.4M dense-forward FLOPs per row. Increasing $R$ or $M$ compounds the cost. If $N\ll N_\theta$, AdamW, eight shared-core members trained on the same labels, and a flexible dense projection are a high-variance combination; early stopping does not replace capacity control or repeated validation.

The runner records `n_features` before encoding, but turns categoricals into dense one-hot columns with up to 32 categories each. Therefore its logged feature count understates the model's actual (d_{\mathrm{eff}}), sometimes substantially. Each resulting dummy is then expanded into nine channels by the model preprocessor. Dense one-hot arrays also spend memory before the network is reached.

### Missing values and categorical/discrete features

The Torch preprocessor itself can append numeric missingness flags, but the OpenML runner first median-imputes numeric values and most-frequent-imputes categoricals. That removes missingness indicators before DendroGateNet sees the data. Direct use with NaNs does add flags, but the same binary flag is repeated across all (P) channels, giving redundant inputs. Entirely missing columns and missingness informative about the label need explicit handling.

The runner's one-hot encoding avoids treating nominal category IDs as ordered, but `handle_unknown="ignore"` maps unseen categories to all-zero dummy vectors; rare categories may be grouped by `max_categories=32`. No learned category embedding or native category split is used. For numerical columns with many ties, repeated quantiles make the interpolation grid non-strict; tied ordinal/discrete values do not have a principled mid-rank treatment. The RankGauss scalar and PLE ramps can collapse many values or create an arbitrary order for codes. At either training-range extreme, `np.interp` clamps to (u=0) or (1), so all larger test-time values share saturated encodings.

### Class imbalance and model selection

Training uses unweighted cross-entropy. The primary reported metric is accuracy, and the runner reports binary AUC only for two-class tasks. Neither checks minority recall, macro performance, PR-AUC, or calibration. Outer folds are stratified, but DendroGateNet's internal early-stopping split is a plain random permutation, not stratified. Rare classes can be underrepresented or absent in that validation sample. A high accuracy can therefore coexist with a useless minority-class decision rule.

### No error-correction stage or local memory

The model makes one forward pass into a linear class readout. It has no stagewise residual fitting, no correction block conditioned on the previous error, and no nearest-exemplar memory. Thus it cannot cheaply add another local correction after the global rule bank misses a small irregular pocket. A deeper or wider dense layer could fit the pocket, but that is not the same inductive bias as residual correction or local retrieval.

### Benchmark protocol risks

The runner optionally subsamples every table to 20,000 rows **before** cross-validation. This is a convenient cap, not a standard benchmark split, and can omit rare groups or classes. It uses three fixed stratified folds, one seed per fold, and largely default baselines; this is not the hyperparameter-search protocol of the original benchmark. Report full-task and capped results separately, preserve official task preprocessing/splits where required, and log post-encoding (d_{\mathrm{eff}}), missing rates, category counts, class counts, and the exact fitted settings.

## 3. Why the four synthetic tasks flatter the model

1. **The input marginals are unusually favorable.** Three tasks begin with standard Gaussian latent features. The fourth applies monotone transforms to Gaussian latents. RankGauss is explicitly designed to turn these inputs back into approximately Gaussian ranks, so the experiment mostly validates a known favorable case.
2. **The rules match hand-designed smooth neural primitives.** Targets are low-dimensional thresholds, oblique products, or score comparisons with only 2–3% independent label flips. They do not resemble the mixture of missingness, categories, ties, rare levels, and noisy local exceptions in real tables.
3. **Distractors are too clean.** Noise columns are independent of both signal and each other. There are no correlated proxies, duplicated columns, train-only spurious correlations, adversarial distractors, or group-specific shortcuts.
4. **The benchmark is low-dimensional after signal selection.** Only 4–5 of 24–34 columns matter. It never probes (d=100), (1{,}000), or (10{,}000), despite the model's (dP R) scaling.
5. **No context-dependent feature relevance or severe imbalance is tested.** The suite does not ask whether the model can open a feature only in a region, preserve rare-class recall, or calibrate its outputs.
6. **No distribution shift, unseen category, missingness mechanism, or extrapolation is present.** Random train/test splits are IID. The rank map saturates outside its fitted range, but the tasks do not stress that behavior.
7. **Uncertainty and selection bias are underreported.** Four tasks and two reported seeds give no confidence intervals. The v0.2 ablations and v0.2.1 choices were made on the same small task suite, so successive selection can overfit the benchmark even without test leakage.

### Adversarial tests required before another architecture claim

- Conditional relevance: (y=I(B>0)I(A>0)+I(B\le0)I(C>0)), with many distractors; vary whether the switch is sharp or noisy.
- Correlated informative features and redundant proxies, including train/test changes in which proxy remains predictive.
- Train-only spurious distractors whose association reverses or disappears at test time; duplicate and near-duplicate columns.
- (d\in\{34,100,1{,}000,10{,}000\}) at fixed (N), then (N\in\{500,2{,}000,20{,}000\}) at fixed (d); report accuracy, parameter count, peak memory, fit time, and per-row latency.
- Tied ordinal features and categorical cardinalities {2, 10, 100, 1,000}, including rare and unseen levels.
- MCAR, MAR, and MNAR missingness, informative missing flags, and fully missing-at-train / observed-at-test columns.
- Class ratios 1:10 and 1:100 with minority pockets; report balanced accuracy, macro-F1, PR-AUC, log-loss, and calibration alongside accuracy.
- Local irregular pockets such as $y=I(x_1>0)\mathbin{\mathrm{XOR}}I((x_2-1)^2+(x_3-1)^2<0.25)$, heavy-tailed features, and test values outside the training quantile range.
- Run at least 10 generated seeds per synthetic task and publish paired confidence intervals. Keep a final stress-test set untouched while choosing architectures.

## 4. Three mutually distinct v0.3 blueprints

Use $d=d_{\mathrm{eff}}$, $P=B+1$, $D=dP$, $R$ branches, $M$ members, and $C$ classes. Count a multiply-add as 2 FLOPs. FLOP totals below exclude transcendental activations, softmax, top-$K$ selection, preprocessing, and memory traffic unless stated. Each experiment changes only the named mechanism.

### Blueprint A — Axis-literal order-4 DNF head

**Question:** Does an explicit axis-aligned four-literal basis solve the known XOR overlap failure with less dense mixing?

Use the existing fold-fitted RankGauss scalar $z_j=\phi_{j,0}(x_j)$. This hypothesis intentionally uses that scalar channel as the coordinate for threshold literals; it drops the other PLE ramps from this head. For each branch $r$ and factor $k\in\{1,2,3,4\}$, learn a distribution over a null literal and the $d$ feature axes:

\[
\pi_{rk}=\operatorname{softmax}(\alpha_{rk}/\tau_s)\in\Delta^d,
\]
\[
q_{mrkj}(x)=\sigma\!\left(\frac{a_{rkj}G_{mj}z_j-t_{rkj}}{\tau_c}\right),\qquad
q_{mrk}(x)=\pi_{rk,0}+\sum_{j=1}^{d}\pi_{rk,j}q_{mrkj}(x),
\]
\[
h_{mr}(x)=\prod_{k=1}^{4}q_{mrk}(x),\qquad
\ell_{mc}(x)=b_{mc}+\sum_{r=1}^{R}s_{mr}W_{rc}h_{mr}(x).
\]

At low $\tau_s$, each factor selects one axis literal or the null literal 1. The target has a direct four-term decomposition: $A+B+C-2AB$. $A,B,C$ use two literals each plus two nulls; $AB$ uses four literals. This head can express that DNF cancellation directly. It enforces an axis prior and four-way conjunction in the same targeted replacement; it does not claim to be a general oblique head. Train with annealed selector temperature and keep the original feature gates, member count, optimizer, and outer splits.

Trainable parameter count is
\[
N_A=RQ(3d+1)+d+Md+MR+RC+MC,\qquad Q=4.
\]

The terms are selector logits $RQ(d+1)$, per-axis threshold and slope $2RQd$, global/member gates, member branch scales, shared readout, and member biases. For $d=34,R=64,M=8,C=2$, this is **27,330** trainable parameters. At $d=1{,}000$, it is **777,912**, assuming the same $R,M,C$; the count does not multiply by $P$, because this head reads only the RankGauss scalar.

With relaxed dense selectors, per-row inference evaluates $MRQd$ candidate sigmoids. Precomputing the static products $a_{rkj}G_{mj}$, candidate affine scores cost about $2MRQd$ FLOPs and weighted mixtures another $2MRQd$. Products and readout add $3MR+MR+2MRC$ FLOPs. At $d=34$, this is 69,632 candidate sigmoids and about **282,624 ordinary FLOPs**. At $d=1{,}000$, the dense soft mixture evaluates 2,048,000 candidate sigmoids and costs about **8.20M ordinary FLOPs** per row. After selector probabilities have hardened, gather only the chosen axis literal per factor; inference then needs $MRQ$ affine scores and sigmoids, plus $O(MRQ+MRC)$ ordinary FLOPs. Report both soft and hardened latency, and measure the train/eval selector gap.

**Pre-registered test:** Compare the v0.2.1 NumPy model and this head on the same 10 paired synthetic seeds and test splits; also compare against `HistGBDT`. Primary endpoint: paired accuracy gain on `axis_noise_trap`. Success requires mean gain at least 4.0 percentage points with a paired 95% bootstrap interval above zero, and mean accuracy at least 96.0%. Guardrail: no more than 1.5 points loss in the mean of the other three tasks. Do not tune on the final seeds. This tests the targeted axis-DNF hypothesis; it does not establish performance on mixed categorical tables.

### Blueprint B — Low-rank sample-conditional Go/NoGo gate

**Question:** Does allowing a feature gate to depend on the current row help where feature relevance changes by context?

Keep the current RankGauss-PLE encoder and all branch/readout equations. Replace the static $g_j=\sigma(w_{g,j}/\tau_g)$ with a low-rank conditional gate. For $\phi(x)$ flattened to $D$, rank $q$:

\[
c(x)=V^T\phi(x)\in\mathbb R^q,\qquad V\in\mathbb R^{D\times q},
\]
\[
g_j(x)=\sigma\!\left(\frac{a_j+A_j^Tc(x)}{\tau_g}\right),\qquad A\in\mathbb R^{d\times q},
\]
\[
G_{mj}(x)=g_j(x)\,2\sigma(v_{mj}).
\]

The conditional feature group is still shared across its $P$ channels. The base intercept $a_j$ retains globally useful features; $A_j^Tc(x)$ can open or suppress feature $j$ according to context. Use the same gate penalty averaged over examples, $\lambda_g\mathbb E_x[d^{-1}\sum_jg_j(x)]$, and the same branch model. This is a low-rank gate, not a second unrestricted dense network.

Relative to the current model, $a$ replaces $w_g$ at equal size. The exact parameter increment is
\[
\Delta N_B=q(D+d).
\]

For $q=8$, $d=34,D=306$ adds **2,720** parameters; $d=1{,}000,D=9{,}000$ adds **80,000**. The added projection/gate affine work is $2q(D+d)$ FLOPs per row, plus $d$ sigmoid evaluations. At $d=1{,}000,q=8$, that is 160,000 ordinary FLOPs, small beside the baseline's 18.4M dense FLOPs.

**Pre-registered test:** Add one conditional-relevance generator with $y=I(B>0)I(A>0)+I(B\le0)I(C>0)$, 30 independent distractors, and 10 fixed paired seeds. Compare conditional versus static gates with identical $R,M$, training budget, and data splits; tune no architecture choice on those final seeds. Primary success: at least 3.0 points higher mean accuracy or 0.03 lower mean log-loss, with paired 95% interval excluding zero. Guardrail: on the existing four-task suite, mean accuracy loss must be under 1 point; on suites 337/334, report paired task-level log-loss and require median degradation no worse than 0.01. This isolates sample-conditional relevance rather than adding deeper branches.

### Blueprint C — Out-of-fold local residual memory

**Question:** Do a small number of nearby training examples correct local errors left by the global rule model?

Freeze the fitted DendroGateNet base model. Let $\phi(x)$ be its encoded input. Learn a retrieval projection $P_r\in\mathbb R^{q\times D}$, with $q=16$, and normalize
\[
k_i=\frac{P_r\phi(x_i)}{\|P_r\phi(x_i)\|_2},\qquad q(x)=\frac{P_r\phi(x)}{\|P_r\phi(x)\|_2}.
\]

For each outer-training row, obtain a base probability vector $p_i^{\mathrm{OOF}}$ from a base model that did not train on row $i$, and store residual $e_i=\operatorname{onehot}(y_i)-p_i^{\mathrm{OOF}}$. For query $x$, retrieve the top $K$ cosine-similar keys and set
\[
\alpha_i(x)=\operatorname{softmax}_{i\in\operatorname{TopK}}(q(x)^Tk_i/\tau_r),\qquad
\ell'(x)=\ell_0(x)+\rho R_c\sum_{i\in\operatorname{TopK}}\alpha_i(x)e_i,
\]
where $R_c\in\mathbb R^{C\times C}$, $\rho$ is a scalar correction scale, and $\ell_0$ is the frozen base logit. The final prediction is $\operatorname{softmax}(\ell')$. The residual memory corrects the global model locally; OOF residuals prevent each stored label from appearing as an artificially large in-sample error.

Fit the retrieval parameters without using an outer-test row. For every outer-training row $i$, retain its cross-fitted base logit $\ell_i^{\mathrm{OOF}}$ and residual $e_i$. During retrieval-head fitting, query row $i$ against keys from rows $j\ne i$ only:
\[
\tilde\ell_i=\ell_i^{\mathrm{OOF}}+\rho R_c\sum_{j\in\operatorname{TopK}(i),\,j\ne i}\alpha_{ij}e_j,\qquad
\min_{P_r,R_c,\rho,\tau_r}\frac1{N_{tr}}\sum_i-\log\operatorname{softmax}(\tilde\ell_i)_{y_i}
+\lambda_P\|P_r\|_F^2+\lambda_R\|R_c\|_F^2.
\]
Use five-fold out-of-fold base predictions and fix $\lambda_P=\lambda_R=10^{-4}$ before the benchmark. At outer-test inference, use the base model fitted on all outer-training rows and the full outer-training OOF residual memory. This makes the retrieval head's training objective explicit and prevents a row from retrieving its own label.

For trainable $P_r,R_c,\rho,\tau_r$, the added parameter count is
\[
\Delta N_C=qD+C^2+2.
\]
The $N_{mem}(q+C)$ stored key/residual values are memory, not trainable parameters. Per query, additional ordinary FLOPs are approximately
\[
2Dq+2N_{mem}q+2KC+2C^2,
\]
plus normalization, top-$K$, softmax, and memory traffic. With $D=9{,}000,q=16,N_{mem}=20{,}000,K=32,C=2$, this is about **928,136 FLOPs** per query and **1.44 MB** for float32 keys/residuals. Fitting the OOF residual memory costs several base fits; report that training cost separately. Do not train the retrieval projection on outer-test labels.

**Pre-registered test:** Keep the base model frozen and compare $\rho=0$ against the retrieval correction using the same outer folds. Use $q=16,K=32$; train $P_r,R_c,\rho,\tau_r$ with the specified cross-fitted objective and use inner validation only for early stopping. Include the pocket task $y=I(x_1>0)\mathbin{\mathrm{XOR}}I((x_2-1)^2+(x_3-1)^2<0.25)$ with 10,000 rows, 30 independent Gaussian distractors, and 2% label flips. On that task and suites 337/334, success requires median task-level log-loss improvement of at least 0.01 and improvement on at least 14 of the 23 OpenML tasks, while mean accuracy is no more than 0.5 points worse. Report per-row latency and memory; if retrieval exceeds 2x base inference latency on these capped tasks, it fails the deployment constraint even if accuracy improves. This is a local residual add-on, distinct from changing the global gate or conjunction order.

## 5. Recommended order of experiments

1. Re-run and publish the exact NumPy and Torch baselines with 10 paired synthetic seeds, exact split seeds, and score intervals; resolve the current implementation/default mismatch first.
2. Test Blueprint A first on the known axis-DNF failure. It is the most direct falsifiable response to the observed 6.58-point gap.
3. Test Blueprint B separately on conditional relevance and the same OpenML folds. It has a small and analytically bounded parameter/FLOP increment.
4. Test Blueprint C last. It adds a useful but materially different memory and cross-fitting cost; keep it off unless the global model shows local residual structure.

Do not combine these mechanisms until their individual contrasts show which failure mode each one fixes.
