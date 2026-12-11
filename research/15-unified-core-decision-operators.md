# Three Unified Core Decision Operators

## Scope and the unavoidable representation choice

The target is a single reusable decision primitive, not a claim that one scalar can synthesize a useful representation from nothing. Each exact reduction below fixes an appropriate feature map, atom bank, or memory bank, then changes one scalar limit. A tree needs split hyperplanes; exemplar retrieval needs stored keys and values; bilinear functions need pair features. Those are information-bearing parameters, not extra decision operators.

Write \(x\in\mathbb R^d\), labels as vectors in \(\mathbb R^C\), and \(\phi(x)\) for a typed feature map. For continuous columns, a population-CDF or empirical-rank transform makes the representation invariant to strictly increasing marginal transformations, up to finite-sample ties. Binary/categorical indicators and missingness flags remain separate coordinates. This is the same important separation used by the v0.3 preprocessor; no downstream operator alone can provide arbitrary monotone invariance on raw values.

The three candidates put the unification in different places:

1. **Thermodynamic Atom Router (TAR):** one Gibbs distribution over rule, exemplar, and interaction atoms, iterated as a recurrent state map.
2. **Fenchel Sparse Decision Router (FSDR):** one regularized simplex map whose geometry changes continuously from softmax to exact sparse support.
3. **Kernel Residual Flow (KRF):** one normalized similarity operator whose stored values are refined by a convergent residual update.

All limits below are exact under their stated bank and rank conditions. The bilinear reductions use a scalar-normalized first-order limit, stated explicitly; that normalization is determined by the same temperature and is not an extra learned module. A limiting statement is not a claim that finite temperature reproduces the limiting model exactly.

---

## 1. Thermodynamic Atom Router (TAR)

### Core equations

Let each bank row \(r\) be a decision atom with key \(k_r\), recurrent value \(u_r\), output value \(v_r\), and optional memberships in oblique paths. Let \(P^+,P^-\in\{0,1\}^{R\times J}\) encode positive and negative path literals, and \(a_j(x)=w_j^\top\phi(x)-\theta_j\) be the \(J\) split margins. The same bank may contain path atoms, exemplar atoms (zero path memberships), or bilinear atoms.

\[
g_\lambda(x)=\operatorname{MCPprox}_{\lambda,\gamma}(u(x)),\qquad q(x)=\operatorname{lift}(\phi(x)\odot g_\lambda(x))
\tag{1}
\]

\[
s^{(t)}(x)=Kq(x)+Bh_t+b+P^+\log\sigma(a(x)/\tau_p)+P^-\log\sigma(-a(x)/\tau_p)
\tag{2}
\]

\[
p^{(t)}(x)=\operatorname{softmax}(s^{(t)}(x)/\tau_a),\qquad h_{t+1}=(1-\eta\rho)h_t+\eta U^\top p^{(t)}(x)
\tag{3}
\]

\[
f_T(x)=W_0q(x)+W_hh_T+V^\top p^{(T)}(x)
\tag{4}
\]

Here \(K,B,U,V\) are ordinary learned matrices. \(\log\sigma\) makes conjunctions additive in log space, so a long path does not underflow as a product would. A fixed number \(T\) of recurrent steps is used for training and batched inference.

### Exact reductions and conditions

**Oblique tree.** Keep one atom per leaf, set its key and recurrent terms to zero, and encode the leaf's signed split path in \(P^+,P^-\). As \(\tau_p=\tau_a\to0\), a path whose every signed margin is positive has score tending to zero; every incompatible path has score tending to \(-\infty\). Away from split boundaries there is one compatible leaf, hence \(p\to e_{\ell(x)}\), and (4) equals that leaf's value. At a split boundary the result depends on the tree's tie convention; use a fixed infinitesimal threshold offset to encode that convention. The tree is exact in the limit, not for a finite temperature.

**Smooth residual bilinear network.** Disable path terms and let the post-gate lift include the \(r\) pair features \(z_i(x)=(a_i^\top\phi(x))(b_i^\top\phi(x))\). Give the bank two atoms per interaction with scores \(s_{i,+}=z_i\), \(s_{i,-}=-z_i\), and values \(v_{i,+}=\frac R2 We_i\), \(v_{i,-}=-\frac R2 We_i\), where \(R=2r\). For any fixed score vector,

\[
\lim_{\tau_a\to\infty}\tau_a\left(V^\top\operatorname{softmax}(s/\tau_a)-\bar v\right)=\frac1R\sum_{r=1}^R(s_r-\bar s)v_r=\sum_{i=1}^r z_iWe_i.
\]

Thus the limiting output is exactly \(W((Aq)\odot(Bq))\); the skip term \(W_0q\) gives the residual form. This is an exact high-temperature limit after the stated output rescaling. At finite high temperature it is a controlled first-order approximation.

**Modern Hopfield / nearest exemplar.** Set \(P^\pm=0\), \(B=0\), let rows of \(K\) be stored patterns, and let rows of \(V\) be their labels or values. Then \(V^\top\operatorname{softmax}(Kq/\tau_a)\) is exactly the modern Hopfield retrieval map with inverse temperature \(1/\tau_a\). As \(\tau_a\to0\), a unique maximum-similarity key wins, giving exact nearest-exemplar retrieval. Dot-product nearest-neighbor equivalence requires equal-norm keys (or a distance score instead of a dot product).

**Zero-bias, row-conditional distractor rejection.** For nonnegative utility \(u_j(x)\), the MCP proximal gate is

\[
\operatorname{MCPprox}_{\lambda,\gamma}(u)=
\begin{cases}0,&u\le\lambda,\\(u-\lambda)/(1-1/\gamma),&\lambda<u\le\gamma\lambda,\\u,&u>\gamma\lambda.\end{cases}
\]

With \(u_j(x)=c_j+a_j^\top\phi(x)\), a distractor whose utility stays below \(\lambda\) is exactly removed for that row; an informative feature above \(\gamma\lambda\) is passed without direct shrinkage. If all later interactions are computed from \(q\), the prediction is invariant to those zero-gated coordinates. This is a conditional guarantee: learning must separate signal and distractor utilities, and a feature lift must not mix a distractor into another coordinate before the gate.

### Gradients and optimization

For \(p=\operatorname{softmax}(s/\tau_a)\), the exact Jacobian is

\[
\frac{\partial p}{\partial s}=\frac1{\tau_a}(\operatorname{diag}p-pp^\top),\qquad
\frac{\partial\log\sigma(\epsilon a/\tau_p)}{\partial a}=\frac{\epsilon}{\tau_p}\sigma(-\epsilon a/\tau_p).
\]

For the direct atom readout \(V^\top p\), \(\nabla_s L=\tau_a^{-1}(\operatorname{diag}p-pp^\top)V\nabla_fL\). The full recurrent gradient adds the exact chain-rule products through earlier \(h_t\) states. The MCP gate derivative is zero in its dead zone, \((1-1/\gamma)^{-1}\) in its transition band, and one in its unbiased active region. The dead-zone derivative means a gate initialized at exact zero cannot recover through ordinary backpropagation; use a continuous utility parameter, delayed proximal projection, or warm-start support exploration.

For the recurrent map in (3), the Jacobian norm is bounded by

\[
\|D_hF\|\le |1-\eta\rho|+\frac{\eta\|U\|_2\|B\|_2}{2\tau_a}.
\]

If this bound is below one, each input has a unique attracting fixed point. Sharper temperatures can violate the condition and create multiple attractors, which may be useful for hard routing but removes the global convergence guarantee. Keep temperatures warm during early training, anneal only after keys separate, normalize keys, and retain the direct residual path. At \(\tau_a\to0\), saturated softmax gradients vanish away from boundaries; at \(\tau_a\to\infty\), gradients are \(O(1/\tau_a)\), so the bilinear limit must rescale values and should be treated as an analysis limit rather than a default training temperature.

### GPU compilation

For batch \(B\), post-lift input width \(D\), hidden width \(H\), split count \(J\), and atom count \(R\), compute \(QK^\top\) as \([B,D]\times[D,R]\), \(hB^\top\) as \([B,H]\times[H,R]\), and path scores as \([B,J]\times[J,R]\). A rank-\(r\) interaction lift adds two dense projections \([B,d]\times[d,r]\) and an elementwise product. Then compute softmax and \(pU,pV\) as dense batched matrix products. The score cost is \(O(BR(D+H+J))\); the recurrent value and output products add \(O(BTRH)\). Activation memory is \(O(B(R+D+H+J))\), plus bank storage \(O(R(D+H+J))\). Path signs and MCP cases can be represented with dense masks and elementwise selects. Use fixed \(T\), not data-dependent host branching; all rows follow the same graph. Matmuls map to current GPU tensor-core kernels. Softmax, sigmoid, reductions, and comparisons use ordinary GPU kernels, so “100% tensor-core arithmetic” would be an inaccurate claim.

---

## 2. Fenchel Sparse Decision Router (FSDR)

### Core equations

This candidate replaces Gibbs entropy with one convex-geometry family. For \(\alpha\in[1,2]\), define

\[
\Omega_1(p)=\sum_r p_r\log p_r,\qquad \Omega_\alpha(p)=\frac{\sum_r p_r^\alpha-1}{\alpha(\alpha-1)}\quad(\alpha>1).
\tag{5}
\]

\[
\mathcal R_{\alpha,\tau}(s)=\arg\max_{p\in\Delta_R}\{s^\top p-\tau\Omega_\alpha(p)\}
\tag{6}
\]

\[
m(x)=\mathbf1[\mathcal R_{2,\lambda}(u(x))>0],\qquad q(x)=\operatorname{lift}(\phi(x)\odot m(x))
\tag{7}
\]

\[
p^{(t)}=\mathcal R_{\alpha,\tau}(Kq+Bh_t+b+\text{path scores}),\quad h_{t+1}=(1-\eta\rho)h_t+\eta U^\top p^{(t)},\quad f_T=W_0q+W_hh_T+V^\top p^{(T)}.
\tag{8}
\]

Equation (6) is one map applied to different candidate sets. At \(\alpha=1\) it is softmax; at \(\alpha=2\) it is sparsemax. Equation (7) uses only the support of sparsemax as a row-conditional feature mask, so selected feature values pass through unchanged. This distinction gives exact zero-bias support selection, at the cost of a nondifferentiable support boundary.

### Exact reductions and conditions

**Oblique tree and nearest exemplar.** For any fixed \(\alpha\), \(\tau\to0\) makes (6) converge to a point mass on the unique maximum-score atom. Using signed oblique path scores therefore gives the same hard-leaf theorem as TAR. Using stored exemplar keys gives the nearest key; with equal-norm keys and \(\alpha=1\), finite \(\tau\) is exactly the modern Hopfield predictor.

**Smooth residual bilinear network.** In the full-support regime at high temperature, KKT expansion around the uniform point gives

\[
p_r=\frac1R+\frac{s_r-\bar s}{\tau R^{2-\alpha}}+O(\tau^{-2}),\qquad
\lim_{\tau\to\infty}\tau R^{2-\alpha}(V^\top p-\bar v)=\sum_r(s_r-\bar s)v_r.
\]

Pair scores \(s_{i,\pm}=\pm z_i\) and values \(v_{i,\pm}=\pm\frac12 We_i\) recover any rank-\(r\) bilinear residual exactly in that limit. The expansion requires \(\tau\) large enough that every action remains active.

**Exact sparse feature routing.** At \(\alpha=2\), (6) is \(\operatorname{sparsemax}(u/\lambda)\). Coordinates below its row-specific support threshold are exactly zero; (7) turns that support into a binary mask, leaving every selected raw feature unchanged. Include a null/abstain feature with fixed zero utility so the simplex need not select a distractor when no real feature is informative. If informative features rank above distractors in each context, the classifier is exactly distractor-invariant. The utility separation assumption is necessary. Unlike MCP, this support map does not provide a broad flat region of learned nonzero gate magnitudes; the no-shrinkage property here comes from masking by support rather than from a smooth proximal gate.

### Gradients and optimization

On a fixed active set \(S\), the Jacobian of (6) has the exact form

\[
J_{\alpha,\tau}=\frac1\tau\left(D-D\mathbf1\frac{\mathbf1^\top D}{\mathbf1^\top D\mathbf1}\right),\qquad D=\operatorname{diag}(p_r^{2-\alpha})_{r\in S}.
\]

At \(\alpha=1\), this is \(\tau^{-1}(\operatorname{diag}p-pp^\top)\); at \(\alpha=2\), it is \(\tau^{-1}(I-\mathbf1\mathbf1^\top/|S|)\). The map is continuous and piecewise differentiable, but the support mask (7) has zero derivative almost everywhere. Train with \(p\) as a soft feature multiplier or start at \(\alpha=1\), then anneal toward \(\alpha=2\) and harden only for inference. This is a real optimization cost, not a detail to hide.

The recurrent contraction bound is the TAR bound with \(J_{\alpha,\tau}\)'s operator norm substituted for \(1/(2\tau)\). Check it numerically or constrain \(\|U\|\|B\|\) for a fixed-point guarantee. Active-set changes can produce abrupt gradients; temperature continuation, centered utilities, and nonsymmetric initialization reduce uniform-support collapse. They do not guarantee a global optimum for the jointly learned keys.

### GPU compilation

Score and value products have the same dense layouts as TAR and dominate at \(O(BR(D+H))\) FLOPs. At \(\alpha=1\), use a row-wise softmax. At \(\alpha=2\), sparsemax needs a row threshold (usually sorting plus prefix sums); for \(1<\alpha<2\), solve the scalar KKT normalization with a fixed number of vectorized bisection steps. These are branch-free GPU reductions but are not tensor-core matmuls. Keep the resulting probabilities dense, including exact zeros, for the value GEMM; do not compact active rows into ragged lists. The total is \(O(BR(D+H)+BR\log R)\) with sorting, or \(O(BR(D+H)+LBR)\) for \(L\) fixed bisection rounds. Fixed iteration counts avoid divergent branching. This candidate meets dense batched execution, but has the largest non-matmul routing overhead of the three.

---

## 3. Kernel Residual Flow (KRF)

### Core equations

KRF uses one similarity matrix both as local memory and as a residual-correction operator. Let \(\psi\) be a rank-invariant, typed embedding with an optional low-rank interaction lift; for bilinear tests, \(\psi(x)=[q(x);(Aq(x))\odot(Bq(x))]\). Let \(Z\in\mathbb R^{M\times D_\psi}\) contain memory embeddings and \(Y\in\mathbb R^{M\times C}\) their training targets.

\[
\psi(x)=\operatorname{lift}(\phi(x)\odot g_\lambda(x)),\qquad K_{ij}=\exp(\beta z_i^\top z_j),\qquad A_{ij}=\frac{\mathbf1[i\ne j]K_{ij}}{\sum_{k\ne i}K_{ik}}
\tag{9}
\]

\[
a_\beta(x)=\operatorname{softmax}(\beta Z\psi(x)),\qquad C_{t+1}=C_t+\eta A^\top(Y-AC_t)
\tag{10}
\]

\[
f_T(x)=a_\beta(x)^\top C_T,\qquad r_t=Y-AC_t.
\tag{11}
\]

For training-row refinement, \(A\) is leave-one-out as in (9); for an independent prototype bank, use ordinary row normalization. Initialize \(C_0=Y\) to start from the associative-memory predictor, or \(C_0=0\) to start from a zero function. The only iterative state is the value table \(C_t\); each update is gradient descent on the single convex objective \(\frac12\|AC-Y\|_F^2\). For memory retrieval, equal-norm embeddings make dot-product and nearest-Euclidean-neighbor rankings identical.

### Exact reductions and conditions

**Modern Hopfield / nearest exemplar.** With \(T=0\) and \(C_0=Y\), (11) is exactly \(\operatorname{softmax}(\beta Z\psi(x))^\top Y\), the modern Hopfield predictor. As \(\beta\to\infty\), a unique maximum-dot-product memory wins, giving exact nearest-exemplar prediction. For Euclidean nearest-neighbor equivalence, normalize all stored and query embeddings to equal norm.

**Hard oblique tree.** Let \(\psi(x)=e_{\ell(x)}\), the one-hot code of the leaf selected by the oblique path indicators, and keep one memory prototype per leaf. Then \(a_\beta(x)\to e_{\ell(x)}\) as \(\beta\to\infty\), so (11) returns that leaf's value exactly. With examples rather than leaf prototypes, it returns the within-leaf average; equality to a tree requires one prototype per leaf or constant target values within each leaf. Rank-based \(\phi\) makes those oblique partitions invariant to strictly increasing marginal transformations.

**Smooth residual bilinear network.** Use the interaction lift \(\psi(x)=[q;(Aq)\odot(Bq)]\). For \(M\) memories, write \(s_i(x)=\psi(x)^\top z_i\) and \(\bar s=M^{-1}\sum_i s_i\). As \(\beta\to0\),

\[
a_i(x)=\frac1M+\frac{\beta}{M}(s_i(x)-\bar s)+O(\beta^2),\qquad
\lim_{\beta\to0}\frac{M}{\beta}(f_0(x)-\bar c)=\psi(x)^\top\sum_i z_i(c_i-\bar c),
\]

where \(f_0=a_\beta^\top C_0\) and \(\bar c=M^{-1}\sum_i c_i\). If the centered memory embeddings \((I-\mathbf1\mathbf1^\top/M)Z\) span the requested lifted interaction subspace, choose values so the right-hand coefficient is the target matrix. The limit is an exact smooth bilinear residual map; finite small \(\beta\) adds higher-order terms.

**Zero-bias distractor rejection.** Apply the same MCP gate before the interaction lift. Below-threshold contextual distractors become exactly zero, and above-flat-region informative features pass without direct shrinkage. If the lift follows gating, all kernel scores are then independent of rejected coordinates. The guarantee fails if distractors enter the gate utility or transformed features through uncontrolled correlations; test correlated proxies separately.

### Gradients and convergence

For attention weights, \(\nabla_{\psi}a_i=\beta a_i(z_i-\sum_j a_jz_j)\), and \(\partial a_i/\partial\beta=a_i(s_i-\sum_j a_js_j)\). The memory-value gradient is the ordinary matrix derivative of (11); gradients through \(\psi\) then follow from the feature lift and gate. The same MCP dead-zone caveat as TAR applies.

The training update has a clean global result. Its residual obeys

\[
r_{t+1}=(I-\eta AA^\top)r_t.
\]

For \(0<\eta<2/\|A\|_2^2\), gradient descent converges to a least-squares solution; if \(A\) is rank deficient, coefficients need not be unique but fitted predictions converge to the projection onto \(\operatorname{col}(A)\). There are no nonconvex saddle points in this value-fitting subproblem. This guarantee says nothing about jointly learning \(Z\), gates, or the embedding; freeze or alternate the embedding if a theorem-level training guarantee is desired. Early stopping at step \(T\) is an explicit scalar regularizer and should be selected on validation data.

### GPU compilation

For \(N\) training rows, form \(Z Z^\top\) as \([N,D_\psi]\times[D_\psi,N]\), normalize its rows, and perform each correction as \(AC\) followed by \(A^\top R\). These are dense matrix multiplications; inference computes \([B,D_\psi]\times[D_\psi,M]\), a row normalization, and \([B,M]\times[M,C]\). Costs are \(O(N^2D_\psi+TN^2C)\) to form and refine the full memory, \(O(BMD_\psi+BMC)\) per query batch, and \(O(N^2+MD_\psi+MC)\) storage. Tiling avoids materializing all query-memory scores at once, but exact full-memory training remains quadratic in \(N\). A landmark bank of size \(M\) reduces cost but changes the exact-reduction conditions. Fixed \(T\), dense masks, and fixed-size banks give no divergent control flow. Normalization and exponentials use GPU reduction kernels; the heavy products map to tensor cores.

---

## Head-to-head experiment: falsifiable and budget matched

### Hypotheses to register before running

- TAR should match or beat the v0.3 trunk on smooth bilinear tasks and beat CatBoost on local rare pockets if the key bank preserves those pockets.
- FSDR should reduce distractor sensitivity as irrelevant columns increase, but may lose when the correct feature support changes abruptly or its support gradient dies early.
- KRF should be competitive on small and medium tables with strong local structure, then lose predictably as full-memory \(N^2\) cost dominates.
- CatBoost should remain strongest on sharp axis-aligned threshold tasks; v0.3 may remain strongest where broad smooth interactions matter. If all three new operators fail their named synthetic regimes, the unification hypothesis is falsified rather than rescued by extra modules.

### Data and protocol

1. Reuse the same fixed OpenML/Kaggle split list used for the current v0.3 evaluation, with ten paired seeds. Add preregistered synthetic generators for monotone reparameterized thresholds, oblique partitions, `axis_noise_trap`, smooth bilinear interactions, row-conditional relevance, correlated proxies, rare local pockets, \(d=1000\), and 1:100 class imbalance.
2. Fit all preprocessing statistics on each training fold only. CatBoost receives the corresponding raw typed columns; the neural operators receive the same typed rank/PLE representation. Keep missingness flags and categorical handling consistent with the existing audit.
3. For each neural model, report paired budget points at 0.25x, 1x, and 4x the trainable-parameter and forward-FLOP budget of the default v0.3 configuration (16 members, width 256, three residual blocks, 32 oblique splits and 32 leaves). Count multiply-adds at batch size 1 and 256 with the same profiler and dtype. Report bank memory entries and bytes separately; they are not trainable-parameter equivalents.
4. CatBoost has no directly comparable trainable-parameter count. Put it on the same inference-FLOP/latency and model-storage Pareto frontier by sweeping depth, iterations, and leaf count; do not invent a parameter-count match. Publish the whole frontier instead of selecting a favorable single point.
5. For any training-time exemplar bank, use leave-one-out attention or out-of-fold memory values when computing a row's training prediction. Never let a row retrieve its own label. Fix data splits, preprocessing, stopping rules, and search budgets before seeing the test metrics.

### Outcomes and decision rule

Report mean and 95% paired-seed intervals for log loss, balanced accuracy, AUROC/AUPRC where relevant, calibration error, and risk-coverage versus measured inference FLOPs. Report peak memory, model bytes, and batch-1/batch-256 latency. Use paired bootstrap intervals across dataset-seed pairs; publish per-dataset outcomes to expose reversals hidden by an average. A candidate advances only if it improves its preregistered target regime at matched inference cost without a statistically supported regression in overall log loss. Report training cost separately, especially KRF's quadratic memory construction.

The decisive ablations are scalar sweeps through each claimed limit: TAR temperature, FSDR order/support temperature, and KRF inverse temperature plus residual step count. Plot both task metric and gradient norm/support size. A hard-limit accuracy gain accompanied by zero useful training gradients is evidence against practical learnability, even if the reduction theorem is correct.

## Recommendation

Prototype **KRF first**. Its prediction primitive is one normalized similarity map, its refinement is exact gradient descent on a convex quadratic once the embedding is fixed, and its memory, tree, and bilinear limits have short proofs. Keep the embedding frozen for the first test; that isolates the operator from representation learning. Its obvious risk is quadratic full-memory cost, which the budgeted experiment will reveal immediately.

## Provenance and caveats

This note builds on the cross-domain synthesis in `research/12-grand-cross-domain-catalog.md`, especially its RankGauss/PLE invariance, MCP gating, Hopfield memory, DTSemNet path semantics, and error-driven refinement sections. The baseline shape and typed input behavior are taken from `src/neuro_decision/models/dendrogate_torch.py`. No benchmark results are claimed here. Every tree theorem assumes supplied split hyperplanes; every memory theorem assumes an explicit stored bank; the smooth bilinear reductions are limits or require a low-rank interaction lift. Those are the main assumptions to test, not footnotes to hide.
