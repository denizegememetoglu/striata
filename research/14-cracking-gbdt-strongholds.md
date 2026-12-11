# Cracking the GBDT strongholds: four archetypes, four GPU-native fixes

## Executive diagnosis

The local benchmark is a 3-win / 2-tie / 18-loss result against CatBoost. The largest listed losses include eye_movements at −5.71 percentage points, electricity at −3.13/−3.32 pp across two variants, Higgs at −5.60 pp, jannis at −5.58 pp, and Bioresponse at −2.57 pp. The run uses three stratified folds and a 20,000-row cap; see the [benchmark report](/home/dege/Workspace/dev/neuro-decision/results/kaggle_v021_grinsztajn_23.md).

There is a benchmark-validity issue before there is an architecture diagnosis. TabReD explicitly lists both electricity and eye_movements among datasets with leakage. It also notes that electricity has strong temporal dependence and that random splits are commonly used despite that dependence. The TabM paper subsequently excludes electricity, alongside other datasets with incorrect splits and/or leakage. TabReD’s main text does not identify the exact mechanism for eye_movements, so this report treats grouping, near-duplicates, and target-bearing features as audit hypotheses, not established causes. Historical IID scores on these datasets cannot establish that PLE-T, TabR, or any other model closes a clean generalization gap. [TabReD](https://arxiv.org/html/2406.19380v4) [TabM](https://proceedings.iclr.cc/paper_files/paper/2025/file/c1ba41c694834aeef91ae161711d4939-Paper-Conference.pdf)

A second provenance limit matters. The benchmark report describes v0.2.1 as an eight-bin PLE model with a convex L1 gate. The inspected [current model file](/home/dege/Workspace/dev/neuro-decision/src/neuro_decision/models/dendrogate_torch.py) also contains later typed PLE/PLR, residual, and MCP components. Its class named DTSemNet currently scores leaves through a learned linear path-score layer and a softmax mixture; that is not the exact fixed-path DTSemNet construction in the paper. The current file alone cannot prove exactly which implementation produced the older benchmark numbers. I keep local benchmark evidence separate from published results and proposed mechanisms below.

## 1. High-frequency local discontinuities: electricity, eye_movements, California

### Why trees get the useful boundary cheaply

A depth-\(D\) axis-aligned tree predicts a constant value per leaf. For binary classification, a node chooses a feature \(j\) and threshold \(c\), then sends \(x_j\le c\) left and \(x_j>c\) right. Greedy impurity reduction directly searches thresholds where labels separate. A short path therefore creates a sharp jump with no penalty for a discontinuous target. An ensemble adds local rectangles while retaining the ability to move each threshold to a data-supported boundary.

A neural model with a global smoothness or weight-decay bias instead has to discover both the relevant feature and the narrow interval where its effect changes. It may average over the two sides of a jump. The mismatch is an optimization and inductive-bias problem; a sufficiently wide ReLU network can approximate many such functions, so it is not an impossibility theorem against MLPs.

### Uniform-quantile PLE and target-aware PLE

For numerical feature \(j\), uniform-quantile PLE sets edges from the training fold’s empirical quantiles:
\[
b_{jt}=Q_{t/T}\bigl(\{x_{ij}:i\in\mathcal T\}\bigr),\qquad t=0,\ldots,T.
\]
For interval \(B_{jt}=[b_{j,t-1},b_{jt}]\), one PLE coordinate is zero to the left, one to the right, and ramps linearly inside its interval:
\[
e_{jt}(x)=
\begin{cases}
0,&x\le b_{j,t-1},\\
(x-b_{j,t-1})/(b_{jt}-b_{j,t-1}),&b_{j,t-1}<x<b_{jt},\\
1,&x\ge b_{jt}.
\end{cases}
\]
The embedding is \(e_j(x)=(e_{j1},\ldots,e_{jT})\), followed by a learned projection. This is a continuous piecewise-linear encoding. Equal-mass bins allocate resolution according to feature density, not label changes. If the useful split \(\tau\) falls inside a broad bin, no PLE coordinate has a knot at \(\tau\); a linear projection cannot place a sharp change there. A deeper nonlinear head can learn it indirectly, but must synthesize the boundary from the available features.

Target-aware PLE, denoted PLE_t by Gorishniy et al., fits a shallow one-feature decision tree on each numerical feature and uses its leaf intervals as the PLE bins. At a candidate threshold \(c\), choose the split maximizing training-fold impurity gain:
\[
c^*=\arg\max_{c\in C_j}
\left[I(Y_{\mathcal T})-
\frac{n_L}{n}I(Y_L)-\frac{n_R}{n}I(Y_R)\right].
\]
For regression, replace class impurity with within-child squared error reduction. Recurse until leaf-count, minimum-leaf, or minimum-gain limits stop growth. The learned intervals place representational capacity where a feature alone predicts a target change. The paper explicitly describes target-aware binning as one-feature tree fitting and separately defines its quantile alternative. PLE_t still linearly interpolates; it makes a useful knot available but does not itself create a discontinuous step. [On Embeddings for Numerical Features](https://papers.neurips.cc/paper_files/paper/2022/file/9e9f0ffc3d836836ca96cbf8fe14b105-Paper-Conference.pdf)

The supervised transformer must be fitted inside each outer training fold. For fold \(k\), estimate edges and any tree hyperparameters from \(\mathcal T_k\) and \(y_{\mathcal T_k}\); transform validation rows using those frozen edges. Never fit the tree using outer validation/test labels, even to choose “better” knots. Fitting PLE_t on the training labels and then training the downstream model on that representation is ordinary supervised model fitting; control its capacity with shallow trees and minimum-leaf constraints. Use cross-fitting or ordered estimation for target-statistic encodings and stacked predictions, where a training row’s own label would otherwise enter its numeric feature. Nested validation is required if the same validation score selects bin count, leaf count, periodic bandwidth, model width, or retrieval \(k\). For temporal deployment, both tree-fitting data and validation order must respect time. Feature scaling, missing-value statistics, and category maps also belong inside the fold.

### PLR, periodic features, and learnable knots

Periodic embeddings efficiently encode repeated smooth patterns:
\[
p_j(x_j)=
[\sin(2\pi c_{j1}\tilde x_j),\ldots,\sin(2\pi c_{jK}\tilde x_j),
 \cos(2\pi c_{j1}\tilde x_j),\ldots,\cos(2\pi c_{jK}\tilde x_j)],
\]
where \(\tilde x_j\) is normalized using training-fold statistics and frequencies \(c_{jk}\) are trainable, initialized from a scale-controlled normal distribution. PLR is a small ReLU-linear head over this periodic representation. The source paper tunes frequency count and initialization scale on validation data. Periodic bases can represent repeated oscillations with fewer units than a generic MLP; they are not automatically ideal for isolated jumps, because a sharp square-wave-like boundary requires many harmonics and can ring.

A useful proposed hybrid is a supervised PLE_t basis plus PLR, not a claim that the original PLR paper jointly learns PLE knot positions. If moving knots end-to-end is tested, constrain them to remain ordered. For \(R\) knots on \([a_j,b_j]\), one parameterization is
\[
\kappa_{jr}=a_j+(b_j-a_j)
\frac{\sum_{s\le r}\operatorname{softplus}(\delta_{js})}
     {\sum_{s=1}^{R+1}\operatorname{softplus}(\delta_{js})}.
\]
Initialize from fold-fitted PLE_t edges, penalize displacement from those initial edges, and enforce a minimum gap. This avoids crossed knots and prevents a small fold from sending many knots to one sample. It is a proposed trainable-knot operator, not a published result.

TabM is a plausible PLE_t/PLR backbone because it parallelizes diverse MLP heads without a full independent model per head. For member \(m\), its BatchEnsemble linear layer is
\[
h^{(m)}_{\ell+1}
=\sigma\!\left(s^{(m)}_\ell\odot
W_\ell(r^{(m)}_\ell\odot h^{(m)}_\ell)+b^{(m)}_\ell\right).
\]
Most weights are shared; small member-specific vectors \(r,s,b\) create different implicit submodels. This gives a GPU-friendly ensemble and reduces the variance of a single global boundary. TabM’s own benchmark reports competitive results on Higgs Small, jannis, and MiniBooNE, but its protocols and row counts differ from the local 20k-capped run. It excluded electricity for the leakage/split concerns above. These results motivate an ablation; they do not show that TabM will fix eye_movements or clean electricity.

### Label-aware local retrieval: TabR, ModernNCA, and an OOF residual

Global decision boundaries can be wasteful if two nearby feature vectors have different labels from the rest of the space. A label-aware neighborhood model estimates a local posterior directly. For query batch \(Q=\phi(X_q)\) and candidate bank \(K=\phi(X_{\mathcal T})\), GPU matrix multiplication gives squared distances
\[
D=\|Q\|^2_{\rm row}+\|K\|^2_{\rm row}{}^\top-2QK^\top.
\]
Mask self-matches during training, retain top-\(k\) candidates, and compute
\[
a_{ni}=\operatorname{softmax}_{i\in\mathcal N_k(n)}(-D_{ni}/\tau),
\qquad
\hat p(y=c\mid x_n)=\sum_i a_{ni}\mathbf1[y_i=c].
\]
The pairwise distance kernel is GPU-native. Chunk candidate rows to bound temporary memory; do not build all \(N^2\) differentiable distances if the full matrix and its gradient exceed memory.

ModernNCA learns \(\phi_\theta\) so a soft nearest-neighbor classifier predicts the labels of training examples. With weights \(a_{ni}\), its NCA objective is
\[
\mathcal L_{NCA}=-\frac1N\sum_n
\log\sum_{i\ne n:y_i=y_n}a_{ni},
\]
which rewards probability mass on same-class neighbors. TabR adds label embeddings and a learned correction from query-key difference:
\[
k=W_K(\tilde x),\quad k_i=W_K(\tilde x_i),\quad
s_i=-\|k-k_i\|^2,\quad
v_i=W_Y(y_i)+T(k-k_i).
\]
Top-\(k\) softmax weights aggregate values \(v_i\). TabR explicitly excludes a query from its own context by default. The retrieval component is not universally beneficial, according to the TabR paper. [TabR](https://proceedings.iclr.cc/paper_files/paper/2024/file/4ef594af0d9a519db8fb292452c461fa-Paper-Conference.pdf) [ModernNCA](https://proceedings.iclr.cc/paper_files/paper/2025/file/ecd294194d5155432aab533f7ce0f6fe-Paper-Conference.pdf)

An inexpensive DendroGate experiment is a residual retrieval head. Train a base predictor \(f\), create out-of-fold residuals \(r_i=y_i-\hat f_{-fold(i)}(x_i)\) for training rows, and retrieve residuals:
\[
\hat y(x)=f(x)+\sum_{i\in\mathcal N_k(x)}a_i(x)r_i.
\]
The validation query retrieves only training-fold rows and their OOF residuals. The validation labels never enter its bank. This tests whether neighbor structure contains errors left by a global model. Also report top-\(k\) label purity / residual correlation against a random-neighbor null. A low local signal is a reason to stop retrieval. For eye_movements, any apparent gain is suspect until duplicate, session, and split leakage are audited. For electricity, the first comparison should be chronology-preserving, not random stratification.

### Exact trees on GPU: incidence, DTSemNet, and GRANDE

For a fixed tree structure, a true binary incidence matrix is
\[
A_{n\ell}=\prod_{q\in\operatorname{path}(\ell)}
\mathbf1[\text{row }n\text{ takes leaf }\ell\text{’s branch at }q].
\]
Then \(A\) has exactly one 1 per row and predictions are \(F=AV\), where \(V\) stores leaf values or logits. Batched comparisons, path masks, and a reduction implement this exactly on a GPU and preserve the tree’s piecewise-constant regions. But the derivative of a hard indicator with respect to a threshold is zero almost everywhere. “Exact forward” alone does not give useful split gradients.

DTSemNet’s paper supplies a different exact-classification construction. For oblique node margin \(g_q(x)=w_q^\top x+b_q\), form \(u_q=\operatorname{ReLU}(g_q)\), \(v_q=\operatorname{ReLU}(-g_q)\). A fixed tree-path matrix assigns the oriented margin to each leaf:
\[
z_\ell(x)=\sum_q\bigl[
\delta^{R}_{q\ell}u_q+\delta^{L}_{q\ell}v_q
\bigr].
\]
The argmax leaf is semantically the same leaf that the hard tree routes to, while ReLU carries gradients through margins. The paper’s regression treatment uses annealed Top-k to handle the more difficult joint optimization of thresholds and leaf regressors; do not describe a generic softmax over all leaves as exact piecewise-constant routing. [DTSemNet](https://jmlr.org/papers/v27/25-2047.html)

GRANDE uses hard axis-aligned splits in its forward computation and a straight-through estimator in backward propagation. That is a useful GPU-native compromise: exact hard decisions at inference, biased surrogate gradients while training. It is not the true derivative of hard routing. The inspected DendroGate class called DTSemNet is closer to a learned smooth mixture of leaf scores than either an incidence-matrix tree or the paper’s exact DTSemNet. A clean benchmark should compare: hard incidence with externally optimized thresholds; DTSemNet’s oriented-margin classification form; GRANDE-style STE; and the existing soft leaf mixture. [GRANDE](https://proceedings.iclr.cc/paper_files/paper/2024/file/109cf25cbc36037deecdbeabfa199956-Paper-Conference.pdf)

## 2. Dense interaction surfaces: Higgs, jannis, MiniBooNE, house_16H

A deep boosted ensemble can express interactions by growing paths: a child split conditions on its ancestors. But to approximate a smooth diagonal surface in \(d\) dimensions, an axis-aligned forest can require many rectangles and repeated feature splits. A regularized neural interaction block can model a continuous response with fewer shared parameters. This is the plausible reason a neural model can win on dense numeric event-feature tables; it is a hypothesis about these datasets, not proof that every named feature has a known physical interaction.

A GPU-friendly low-rank second-order feature is
\[
q(x)=\sum_{r=1}^{R}(u_r^\top x)(v_r^\top x)
=x^\top UV^\top x,\qquad R\ll d.
\]
It captures cross-feature products without allocating a full \(d\times d\) matrix. A gated residual block can learn such interactions implicitly:
\[
h_{\ell+1}=h_\ell+
W_o\left[(W_vh_\ell)\odot
\operatorname{SiLU}(W_gh_\ell)\right].
\]
Residual depth keeps gradients and a linear path alive; the multiplicative gate creates interactions. Normalize and dropout the trunk, cap its width, and tune depth/weight decay against the same fold budget as CatBoost.

TabM adds \(K\) implicit heads through rank-one BatchEnsemble adapters, so heads can specialize to different interactions while sharing most of the compute. In the TabM paper’s protocol, its ensemble accuracy is 0.7409 on Higgs Small versus CatBoost’s 0.7273, 0.8102 on jannis versus 0.8009, and 0.9501 on MiniBooNE versus 0.9459. These are useful demonstrations that dense numerical tables do not inherently belong to trees. They are not direct replications of the local 20k-capped three-fold results. [TabM results and method](https://proceedings.iclr.cc/paper_files/paper/2025/file/c1ba41c694834aeef91ae161711d4939-Paper-Conference.pdf)

The DendroGate failure modes named in the local report are consistent with suppressing a dense signal too early. For nonnegative gates \(g_j\), convex L1 adds \(\lambda\sum_j g_j\), whose constant derivative \(\lambda\) can shrink every weak-but-complementary feature throughout training. MCP instead uses
\[
p_{\lambda,\gamma}(g)=
\begin{cases}
\lambda g-g^2/(2\gamma),&0\le g\le\gamma\lambda,\\
\gamma\lambda^2/2,&g>\gamma\lambda,
\end{cases}
\]
so the penalty derivative decreases from \(\lambda\) to zero. It encourages small gates to disappear without permanently shrinking large useful gates. If a sigmoid gate is \(g=\sigma(a/T)\), then
\[
\frac{\partial g}{\partial a}=\frac{g(1-g)}{T}.
\]
Driving \(T\) too low too early saturates \(g\) near 0/1, making \(g(1-g)\) tiny and starving its gate logits of gradient. Keep a temperature floor, monitor gate entropy and active-feature count, and do not combine aggressive L1 with early hard saturation. The current model code’s MCP component is coordinate-wise; it should not be described as Group MCP.

## 3. Wide, small-sample tables: Bioresponse and related tasks

Bioresponse in this benchmark is \(N=3434,d=419\), so \(N/d\approx8.2\). It is high-dimensional relative to its sample count, but it is not strict \(d>N\) HDLSS. The −2.57 pp result is compatible with variance from many weak, redundant, or noisy columns; it does not establish that the model needs an HDLSS architecture.

| Operator | Mathematical form | Useful property | Main failure mode / test |
|---|---|---|---|
| Low-rank bottleneck | \(Z=(X-\mu)U,\ U\in\mathbb R^{d\times r}, r\ll d\) | Bounds downstream dimension and parameter count; batch GEMM is efficient | Unsupervised PCA can discard sparse target signal; choose \(r\) inside training folds and compare supervised/unsupervised initialization |
| DNOF-style conditional subspace | \(g(x)=\operatorname{ReLU}(W_gx+b_g)\); \(z_t(x)=\tanh(W_t[x;g(x)]+b_t)\); \(m_t(x)=\mathbf1[j\in\operatorname{topk}|z_t(x)|]\); \(x_t=x\odot m_t(x)\) | Different trees see different, input-conditioned feature subsets; a shared oblique tree limits parameter growth | The top-k mask is discrete; selector-gradient handling needs inspection. The Dec. 9, 2026 preprint reports other HDLSS tasks, not Bioresponse. Treat as a fresh candidate, not evidence for this exact dataset. [DNOF](https://arxiv.org/abs/2612.14618) |
| GOTabPFN-style graph ordering + compression | Estimate a feature graph, find an ordering \(\Pi\) that keeps high-weight related pairs near each other, then pool contiguous segments \(S_t\): \(z_t=g_\theta(\psi(x^\Pi_{S_t}))\) | Reduces feature tokens while retaining local feature blocks; avoids arbitrary column grouping | It is not ordinary feature ranking and is not guaranteed to preserve target information. Fit graph/order/compression on each training fold only; validate stability across folds. [GOTabPFN](https://arxiv.org/abs/2606.05441) |
| Group-IHT | \(w^{(t+1)}=H_{s,\mathrm{group}}(w^{(t)}-\eta\nabla L)\), retaining the \(s\) largest group norms | Direct sparse selection when feature groups are known or built from training-only correlation | Hard selection is unstable among correlated predictors and can remove complementary columns; track fold selection frequency |
| MCP gate penalty | \(\sum_jp_{\lambda,\gamma}(|g_j|)\) | Continuous shrinkage with less bias on large gates than L1 | Tune \(\lambda,\gamma\) by nested validation and inspect active count; per-feature MCP is not group sparsity |

The four approaches solve different problems. A global low-rank map regularizes by compression; DNOF selects a different subspace per row/tree; GOTabPFN makes a structured compressed representation for a TabPFN-style predictor; Group-IHT/MCP select variables. Do not stack all four at once. On Bioresponse, first compare (i) no selector, (ii) a regularized bottleneck, (iii) stable group-IHT/MCP. Only add a row-conditioned selector if folds show that different regions genuinely rely on different features. For the 419 columns, report both accuracy and a probability metric, plus per-fold active-feature and selection-stability summaries.

## 4. Mixed categorical, skewed, imbalanced tables: albert, road-safety, compas

A top-32 one-hot cap compresses the long tail by mapping rare or unseen values to an “other” bucket. That can erase a category whose count is small but whose outcome rate differs. Full one-hot preserves identity but grows \(d_{\rm eff}=\sum_j|\mathcal C_j|\), creates sparse matrices, and gives rare levels very few gradient updates. Native embeddings keep a fixed width per categorical column:
\[
e_j(c)\in\mathbb R^q,\qquad q\ll|\mathcal C_j|.
\]
They can share statistical strength through regularization, but rare-category embeddings are also noisy if learned without shrinkage.

A useful fold-fitted prior is a smoothed target statistic:
\[
\operatorname{TE}(c)=
\frac{\sum_{i:c_i=c}y_i+\alpha\mu}{n_c+\alpha},
\qquad
\operatorname{freq}(c)=\log(1+n_c).
\]
For multiclass, use a smoothed vector of class rates. Blend the learned embedding toward a shared unknown/rare token according to \(\rho_c=n_c/(n_c+\alpha)\):
\[
\tilde e(c)=\rho_c e(c)+(1-\rho_c)e_{\rm pooled}.
\]
Training rows must not encode their own target. Use ordered prefix statistics or out-of-fold target encoding inside each training split; validation/test encodings use only that split’s training rows. CatBoost’s ordered target statistics were specifically designed to avoid target leakage from naive category means. [CatBoost](https://papers.nips.cc/paper/2018/file/14491b756b3a51daac41c24863285549-Paper.pdf)

For imbalanced tasks, maintain stratification where the task is IID and report ROC-AUC/PR-AUC or log loss alongside accuracy. For road-safety, validate time/region/group separation if deployment requires it. The local benchmark already has DendroGate ahead of CatBoost on compas by about 0.89 pp; retain it as a regression guard and avoid assuming every categorical table needs a larger embedding model.

## 4-Archetype Diagnostic Playbook

| Order | Dataset archetype | Minimal high-value experiment | Decision signal |
|---|---|---|---|
| 0 | All | Reproduce CatBoost and DendroGate on the identical saved folds, seed, preprocessing, metric, and row cap. Keep the two electricity and two eye_movements variants separate. | If the old delta is not reproducible, fix the benchmark before model tuning. |
| 1 | electricity | Use chronological/block splits from the original time/order metadata; compare against IID folds only as a leakage diagnostic. Then fit shallow per-feature PLE_t inside each training window and test TabM-PLR, TabM-PLE_t, and their concatenation. | A gain that vanishes under chronology was split leakage, not a model win. |
| 2 | eye_movements | Audit duplicate/conflicting rows and any subject/session/group or sequence identifiers; evaluate group-held-out splits when metadata permits. Do not infer an exact leak mechanism from TabReD’s flag alone. On clean folds compare PLE_t+TabM with a TabR residual head and report local neighbor label purity. | Add retrieval only if same-fold-neighbor purity and held-out accuracy both improve. |
| 3 | California / local-step controls | Use California Housing as a continuous-regression contrast, not as proof of the electricity/eye_movements mechanism. Compare quantile PLE, PLE_t, PLR, and PLE_t+PLR on a fixed split after checking for spatial or temporal grouping. | PLE_t should help most when useful univariate split points are stable across folds; periodic gains should align with repeated smooth patterns. |
| 4 | Higgs / jannis / MiniBooNE / house_16H | Compare a 3-layer residual SwiGLU trunk with rank-\(R\) interactions, \(K\)-member TabM, and current tree/leaf heads. Sweep gate penalty and a nonzero temperature floor; log gate entropy and active count. | Neural gains should be stable across seeds and survive tuning on the same fold budget as CatBoost. |
| 5 | Bioresponse | Test regularized low-rank bottleneck against fold-stable Group-IHT/MCP; only then add input-conditioned top-k subspaces. | Prefer the simpler selector unless row-conditioned feature use improves paired-fold scores and selection stability. |
| 6 | albert / road-safety / compas | Compare top-32 one-hot to native embeddings plus frequency and cross-fitted target-statistic priors. Keep compas as a no-regression control. | Rare-level recall and probability metrics should improve without inflating fold variance. |

### Highest-impact changes for electricity and eye_movements

1. **Repair the evaluation split first.** Electricity needs chronology-preserving evaluation; eye_movements needs a duplicate/group/feature-leakage audit and group-aware folds where justified. Published benchmark analysis flags both datasets, and TabM excludes electricity. A random-CV “win” cannot answer the clean-generalization question.

2. **After clean splits, run one controlled feature-and-retrieval ablation.** Use fold-fitted shallow PLE_t plus PLR in a modest TabM residual trunk, then add TabR-style top-\(k\) retrieval only as an OOF residual correction. Compare each component against CatBoost on paired folds and identical tuning budgets. This combines target-aligned local resolution with a direct test of label-aware neighborhood signal. It is the strongest mechanistic candidate, not a guaranteed CatBoost win; the published TabR electricity result belongs to a benchmark protocol later flagged for leakage.

## References

- Gorishniy, Rubachev, and Babenko. 2022. [On Embeddings for Numerical Features in Tabular Deep Learning](https://papers.neurips.cc/paper_files/paper/2022/file/9e9f0ffc3d836836ca96cbf8fe14b105-Paper-Conference.pdf).
- Grinsztajn, Oyallon, and Varoquaux. 2022. [Why do tree-based models still outperform deep learning on typical tabular data?](https://papers.neurips.cc/paper_files/paper/2022/file/0378c7692da36807bdec87ab043cdadc-Paper-Datasets_and_Benchmarks.pdf).
- Rubachev et al. 2025. [TabReD: Analyzing Pitfalls and Filling the Gaps in Tabular Deep Learning Benchmarks](https://arxiv.org/html/2406.19380v4).
- Gorishniy, Kotelnikov, and Babenko. 2025. [TabM: Advancing Tabular Deep Learning with Parameter-Efficient Ensembling](https://proceedings.iclr.cc/paper_files/paper/2025/file/c1ba41c694834aeef91ae161711d4939-Paper-Conference.pdf).
- Gorishniy et al. 2024. [TabR: Tabular Deep Learning Meets Nearest Neighbors](https://proceedings.iclr.cc/paper_files/paper/2024/file/4ef594af0d9a519db8fb292452c461fa-Paper-Conference.pdf).
- Ye et al. 2025. [Modern Neighborhood Components Analysis: A Deep Tabular Baseline Two Decades Later](https://proceedings.iclr.cc/paper_files/paper/2025/file/ecd294194d5155432aab533f7ce0f6fe-Paper-Conference.pdf).
- Panda, Genest, and Easwaran. 2026. [Approximation-Free Differentiable Oblique Decision Trees](https://jmlr.org/papers/v27/25-2047.html).
- Marton et al. 2024. [GRANDE: Gradient-Based Decision Tree Ensembles](https://proceedings.iclr.cc/paper_files/paper/2024/file/109cf25cbc36037deecdbeabfa199956-Paper-Conference.pdf).
- Lin et al. 2026. [DNOF: Diverse Neural Oblique Forest for High Dimensional, Low Sample Size Tabular Learning](https://arxiv.org/abs/2612.14618). Fresh arXiv preprint posted Dec. 9, 2026; not evidence on Bioresponse.
- Habib et al. 2026. [GOTabPFN: From Feature Ordering to Compact Tokenization for Tabular Foundation Models on High-Dimensional Data](https://arxiv.org/abs/2606.05441).
- Prokhorenkova et al. 2018. [CatBoost: Unbiased Boosting with Categorical Features](https://papers.nips.cc/paper/2018/file/14491b756b3a51daac41c24863285549-Paper.pdf).

