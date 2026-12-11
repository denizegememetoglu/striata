# Decision geometry: mathematical mechanisms for structured decisions

## Scope and working hypothesis

Tabular data are heterogeneous: columns have unlike scales, semantics, missingness, and noise, and useful targets often depend on a few irregular conditional rules. A dense network must learn which coordinates matter, their scales, and the shape of the response together. A tree can test a coordinate, ignore most others, and create a discontinuity in one greedy step. This is an inductive-bias and optimization gap, not a representational impossibility theorem: ReLU networks can represent piecewise-constant classifiers, and trees can represent oblique rules with sufficient structure. The benchmark analysis by [Grinsztajn, Oyallon & Varoquaux (NeurIPS 2022)](https://arxiv.org/abs/2207.08815) identifies robustness to uninformative features, orientation preservation, and irregular functions as useful design targets.

The proposals below are mathematical mechanisms with plausible implementation paths, not claims of expected benchmark wins. Complexity statements assume batch size $B$, input dimension $d$, hidden width $h$, and omit backward-pass constants unless material.

## 1. Spectral bias, NTK dynamics, and irrelevant coordinates

### Formulation

For squared-loss gradient flow in the infinite-width NTK regime, predictions on training inputs approximately evolve as

$$
\dot f_t(X)=-\Theta(X,X)(f_t(X)-y),\qquad
f_t(X)-y=\sum_i e^{-\lambda_i t}\langle u_i,y\rangle u_i,
$$

where $\Theta u_i=\lambda_i u_i$. Modes aligned with large kernel eigenvalues are fit first. For translation-invariant kernels, Fourier modes diagonalize the integral operator; for standard smooth networks, high-frequency components tend to have smaller eigenvalues / slower learning rates. Finite ReLU networks are piecewise affine and can make sharp boundaries, but optimization and finite sample evidence can still favor low-frequency structure. Fourier-feature mappings change the induced kernel spectrum; they do not automatically identify which tabular features are meaningful.

An axis-aligned threshold label $y=\mathbf 1[x_j>t]$ has a jump discontinuity. A checkerboard or conjunction of narrow intervals has substantial high-frequency content, while a smooth MLP often spends sample/optimization budget fitting broad trends first. With distractors $z\in\mathbb R^q$ independent of $(x_j,y)$, a dense first layer $W[x;z]$ receives random gradient and activation contributions from all $q$ coordinates. A scale-aware penalty or explicit sparse gate instead estimates a support $S$ and computes on $x_S$:

$$
\tilde x=g\odot x,\quad g_j\in[0,1],\qquad
\min_{\theta,g}\;\widehat R(f_\theta(\tilde x),y)+\lambda_1\|g\|_1+\lambda_2\|g\|_0\;\text{(relaxed)}.
$$

The $\ell_1$ term alone is not feature selection under correlated columns; group penalties, stability selection, or hard-concrete / top-$k$ gates can be more appropriate. Trees gain a related immunity from greedy feature-wise split selection, though they can select noise spuriously when $d$ is huge or $n$ is tiny.

### Geometry, implementation, and limits

Thresholds are invariant to any strictly increasing transform of one feature: $x_j>t$ is equivalent to $\phi(x_j)>\phi(t)$. Euclidean MLP geometry is not invariant to such reparameterizations unless features are normalized or the architecture uses rank/quantile transforms. An oblique rule $\mathbf 1[w^Tx>0]$ remains a hard boundary but is not axis-aligned; sparse $w$ limits distractor exposure. A useful GPU path is a gate followed by batched GEMM projections, then hard-forward / soft-backward or temperature-annealed routing. Dense cost is $O(Bdh)$; a genuinely sparse gate reduces arithmetic only if sparsity is exploited by the kernel, otherwise it mostly changes statistical bias. Fourier features cost $O(Bdm)$ for $m$ frequencies and can worsen noise sensitivity by adding high-frequency capacity indiscriminately.

**Trap:** spectral bias is a training-dynamics description, not a universal explanation for every tabular gap. Axis-aligned tree thresholds are themselves discontinuous but may need many leaves for diagonal boundaries. Soft routing at fixed temperature can blur the very jump one wants; annealing too early yields dead experts and poor gradients. Check robustness under added independent columns and monotone feature warps separately.

**References:** [Rahaman et al., “On the Spectral Bias of Neural Networks,” ICML 2019](https://proceedings.mlr.press/v97/rahaman19a.html); [Jacot, Gabriel & Hongler, “Neural Tangent Kernel,” NeurIPS 2018](https://arxiv.org/abs/1806.07572); [Tancik et al., “Fourier Features Let Networks Learn High Frequency Functions,” NeurIPS 2020](https://arxiv.org/abs/2006.10739); [Grinsztajn et al. 2022](https://arxiv.org/abs/2207.08815).

## 2. Tropical algebra and decision geometry

### Formulation

The max-plus semiring is $(\mathbb R\cup\{-\infty\},\oplus,\otimes)$, where $a\oplus b=\max(a,b)$ and $a\otimes b=a+b$. A tropical polynomial is a maximum of affine forms,

$$
P(x)=\bigoplus_{k=1}^{K}(a_k^Tx+b_k)=\max_k(a_k^Tx+b_k).
$$

A difference $F(x)=P(x)-Q(x)$ of two convex piecewise-linear tropical polynomials is a tropical rational function. A binary classifier $\operatorname{sign}F(x)$ therefore partitions space by competing polyhedral pieces. ReLU is $\max(0,z)$, so ReLU networks are naturally described by compositions of max-plus operations and affine maps; a ReLU network is representable as a tropical rational function. A hard tree leaf is a conjunction of half-space tests, and its class score is a sum of leaf indicators. Such a score is piecewise constant and hence piecewise affine, but a conventional tree is not simply one tropical polynomial: its gating products / path logic matter.

Decision primitives follow directly:

* **Oblique prototype competition:** $s(x)=\max_k(a_k^Tx+b_k)$ gives a piecewise-linear score and chooses among $K$ linear experts.
* **Polyhedral margin:** $F(x)=\max_{k\in A}(a_k^Tx+b_k)-\max_{j\in B}(c_j^Tx+d_j)$ separates two unions of affine regimes.
* **Conjunction from min-plus:** $r(x)=\min_i(u_i^Tx+c_i)$ is positive exactly when every affine margin is positive; smooth $\min$ yields a differentiable soft-AND.

The log-sum-exp (LSE) dequantization provides a smooth max:

$$
\operatorname{smax}_\tau(z_1,\ldots,z_K)=\tau\log\sum_k e^{z_k/\tau},\qquad
\max_k z_k\leq\operatorname{smax}_\tau(z)\leq\max_k z_k+\tau\log K.
$$

As $\tau\downarrow0$, this converges to max; its gradient is a softmax responsibility. Use sparse affine forms $a_k$ (few nonzero coordinates) to combine arbitrary oblique geometry with feature-wise distractor immunity.

### Computation, invariances, and limits

Computing $K$ affine scores is a batched GEMM, $O(BKd)$ dense and $O(BKs)$ for sparse support size $s$. Max/min reductions are GPU-friendly; LSE adds exponentials and reductions but fuses well. This exposes an interpretable finite set of competing rules and creates sharp boundaries as temperature falls. It handles diagonal boundaries in one projection, unlike axis-aligned trees, and local max competition can model irregular piece changes with fewer terms than a global smooth MLP.

Max-plus form does not itself imply good sample efficiency: $K$ can be large, feature scale sets the geometry, and learning discrete winning regions is nonconvex. LSE smooths boundaries and may average rules near ties; low temperature produces saturation and weak gradients for nonwinning terms. Tropical rational classifiers can have many linear regions and are not automatically monotone or robust. Monotonicity needs constraints such as signed slopes and monotone compositions. Tree-like exact routing is obtained only with explicit conjunction / path construction, not from an arbitrary ReLU net’s tropical representation.

**References:** [Zhang et al., “Tropical Geometry of Deep Neural Networks,” ICML 2018](https://proceedings.mlr.press/v80/zhang18i.html); [Liu & Marcolli, “A Tropical Approach to Neural Networks with Piecewise Linear Activations”](https://arxiv.org/abs/1805.08749).

## 3. Tensor networks and multiplicative interaction algebras

### Formulation

Many decisions are sparse conjunctions: a label changes only when several conditions jointly hold. Trees encode a depth-$k$ conjunction with a path, but represent many overlapping interactions awkwardly. Polynomial feature expansion makes this explicit but enumerating all degree-$k$ monomials costs $\binom{d+k-1}{k}$ (or $O(d^k)$ ordered products).

For features $\phi_i(x_i)\in\mathbb R^p$, a degree-$k$ interaction score can be written as a contraction against a coefficient tensor $W\in\mathbb R^{p\times\cdots\times p}$:

$$
f_k(x)=\sum_{i_1,\ldots,i_k}W_{i_1\cdots i_k}\prod_{t=1}^k\phi_{i_t}(x_{i_t}).
$$

Low-rank tensorization avoids storing all coefficients. CP uses $W\approx\sum_{r=1}^R\lambda_r\,a_r^{(1)}\otimes\cdots\otimes a_r^{(k)}$, costing $O(kRp)$ parameters. Tucker uses a small core with factor matrices; Tensor-Train / MPS uses cores $G^{(t)}_{\alpha_{t-1},i_t,\alpha_t}$ and

$$
W_{i_1\cdots i_k}=\sum_{\alpha_1,\ldots,\alpha_{k-1}}G^{(1)}_{1,i_1,\alpha_1}\cdots G^{(k)}_{\alpha_{k-1},i_k,1}.
$$

With uniform rank $r$ and feature dimension $p$, TT parameters are $O(kpr^2)$ and contraction is typically $O(kpr^2)$ per example (contraction order and whether all $p$ basis values are evaluated matter). Rank is the interaction-capacity bottleneck.

For sparse categorical/binary crosses, factorization machines are the degree-2 case:

$$
f(x)=w_0+w^Tx+\sum_{i<j}\langle v_i,v_j\rangle x_ix_j,
$$

with an $O(dr)$ identity reducing the pair sum to $\frac12\sum_{q=1}^r[(\sum_i v_{iq}x_i)^2-\sum_i(v_{iq}x_i)^2]$. Higher-order polynomial networks, Hadamard products, and bilinear blocks extend this algebra. For example, $h=\bigodot_{t=1}^k(A_tx)$ computes rank-one multiplicative features; summing $R$ such channels gives a CP-like factorization. A conjunctive rule can be approximated using products of bounded gates, $c(x)=\prod_{i\in S}\sigma((u_i^Tx_i-t_i)/\tau)$.

### Decision fit, GPU path, traps

Tensorized crosses express sparse high-order interactions without a depth-$k$ sequential router. They are useful when a few combinations matter, including oblique latent factors or categorical crosses; they can improve sample efficiency by sharing factors across many combinations. Batched linear maps and Hadamard reductions are GPU-friendly (roughly $O(Bkpr^2)$ for TT feature contractions, $O(Bdr)$ for FM), unlike materializing $d^k$ crosses. Tensor rank and sparsity regularization provide explicit capacity controls.

This does not produce exact branch immunity by default: dense factor vectors can still mix distractors, so add sparse/group-regularized factors or gated coordinates. Products have vanishing gradients when factors are near zero and exploding scale when unnormalized; sigmoid conjunctions saturate at low temperature. CP can be ill-conditioned/non-identifiable, Tucker can have a large core, and TT expressivity depends strongly on feature ordering. Pair interactions do not equal arbitrary trees; low rank may underfit parity-like rules, while high rank loses the computational and statistical advantage. Monotone decisions require sign/shape constraints on the factors and final map.

**References:** [Rendle, “Factorization Machines,” ICDM 2010](https://doi.org/10.1109/ICDM.2010.127); [Oseledets, “Tensor-Train Decomposition,” SIAM J. Sci. Comput. 2011](https://doi.org/10.1137/090752286); [Kolda & Bader, “Tensor Decompositions and Applications,” SIAM Review 2009](https://doi.org/10.1137/07070111X); [Wang et al., “Deep & Cross Network for Ad Click Predictions,” KDD 2017](https://arxiv.org/abs/1708.05123).

## 4. Information geometry, Wasserstein risk, splines / RKHS, and amortized Bayes

These are related through the choice of geometry and prior over functions, but they solve distinct problems: information geometry conditions parameter updates; Wasserstein geometry specifies which input-distribution shifts count as costly; spline/RKHS maps encode local smoothness; PFNs amortize inference under a task prior.

### Information geometry and invariance

For model distribution $p_\theta(y\mid x)$, the Fisher metric is

$$
F(\theta)=\mathbb E_{x,y\sim p_\theta}[\nabla_\theta\log p_\theta\nabla_\theta\log p_\theta^T],\qquad
\theta_{t+1}=\theta_t-\eta(F+\lambda I)^{-1}\nabla_\theta\mathcal L.
$$

The natural gradient is invariant to smooth reparameterizations of the same statistical model (with an exact metric and corresponding transform). It addresses ill-conditioning, not feature relevance: it cannot make an irrelevant coordinate harmless by itself. A practical diagonal/block Fisher or K-FAC approximation costs less than dense $O(P^3)$ inversion but is approximate and may be noisy at small $n$. It can be combined with sparse gates and sharp experts; batch gradient/Fisher accumulation maps to reductions and matrix products.

For tabular columns, a more direct invariance is rank encoding $u_j=\widehat F_j(x_j)$ or monotone splines. Trees are invariant to strictly monotone univariate transformations at the split level; Euclidean MLPs are not. Quantile maps stabilize scale and outliers while preserving order, but ties, discrete variables, and distribution shift complicate the empirical CDF. This is a high-value baseline transform before adding new architectures.

### Wasserstein / optimal-transport decision robustness

Let empirical distribution $\widehat P_n$ and ground cost $c(x,x')$ define a Wasserstein ball $\mathcal B_\epsilon=\{Q:W_c(Q,\widehat P_n)\leq\epsilon\}$. Distributionally robust training solves

$$
\min_\theta\sup_{Q\in\mathcal B_\epsilon}\mathbb E_Q[\ell(f_\theta(X),Y)].
$$

For norm cost $c(x,x')=\|x-x'\|$, a dual form for suitable losses penalizes input sensitivity; for a linear score and Lipschitz loss this yields a term proportional to $\epsilon\|w\|_*$. An anisotropic weighted cost $\|D(x-x')\|$ expresses which feature changes are plausible or decision-relevant. This turns domain shift into explicit geometry rather than isotropic Euclidean noise and can improve boundary margins under local perturbations.

Mini-batch adversarial inner maximization / dual norm penalties are GPU-batched. Exact OT over arbitrary empirical measures may require costly optimization and pairwise $O(B^2)$ distances; entropic Sinkhorn has dense pairwise cost and regularization bias. The ground metric is a modeling choice: wrong units or cost can encode nonsensical perturbations, and Wasserstein robustness can sacrifice nominal accuracy or fail under label/semantic changes. It does not guarantee immunity to independent distractor columns unless the cost/gating encodes that structure.

### Splines, RKHS maps, and KAN

A sparse additive-plus-interaction expansion is

$$
f(x)=\beta_0+\sum_j s_j(x_j)+\sum_{(j,k)\in E}s_{jk}(x_j,x_k),
$$

where each $s$ may lie in an RKHS with norm penalty $\lambda\|s\|_{\mathcal H}^2$, or a spline basis $s_j(x)=\sum_{m=1}^M c_{jm}B_m(x)$. Local B-spline basis support yields local adaptation and shape constraints (monotone coefficients under appropriate bases/constraints). This captures irregular one-dimensional thresholds while retaining smooth interpolation between knots. KANs replace scalar edge weights with learned univariate functions, commonly splines: $h_j^{(\ell+1)}=\sum_i\phi_{ji}^{(\ell)}(h_i^{(\ell)})$. The Kolmogorov-Arnold representation theorem motivates this form but does not imply a small, stable, sample-efficient network for real data.

Basis evaluation is $O(BdM)$ and then dense linear algebra; local support reduces active basis evaluations, although irregular gathers can reduce GPU efficiency. Additive models are highly interpretable and sample-efficient when low-order structure is true; pair terms cost $O(B|E|M^2)$ if naively tensorized. KAN edge splines can be parameter-heavy and slower than GEMM-dominated MLPs; many edges obscure interpretation. RKHS smoothness can blur jumps and high-frequency categories. Include explicit step/hinge or categorical embeddings when discontinuity is expected, and compare with boosted stumps/splines.

### Amortized Bayesian inference (PFN / TabPFN)

For task prior $p(\mathcal D,\theta)=p(\mathcal D\mid\theta)p(\theta)$, the posterior predictive is

$$
p(y_*\mid x_*,\mathcal D)=\int p(y_*\mid x_*,\theta)p(\theta\mid\mathcal D)\,d\theta.
$$

A prior-data fitted network trains parameters $\psi$ over synthetic tasks to approximate the mapping $(\mathcal D,x_*)\mapsto p(y_*\mid x_*,\mathcal D)$; inference amortizes Bayesian computation into one forward pass. This can be sample-efficient because the prior supplies useful task structure and predictions condition on all observed rows, rather than learning every task from scratch. [TabPFN v2](https://www.nature.com/articles/s41586-024-08328-6) reports strong small-tabular-data performance; it is evidence for the prior + inference-algorithm route, not proof that a universal prior fits arbitrary structured decisions.

For attention over $n$ training rows, typical self-attention costs $O(n^2h)$ compute and memory $O(n^2)$ per layer (implementation variants alter memory). GPU matmuls are excellent, but context length is a hard scaling boundary. Prior misspecification can dominate; synthetic-task distribution, feature count, class count, row count, and preprocessing define the transfer envelope. Distribution shift, rare decision rules, leakage-like task construction, and calibration require explicit tests. PFN is most attractive when many related small tasks recur and inference-time adaptation is valuable; it is not a free improvement over trees for a single modest table.

**References:** [Amari, “Natural Gradient Works Efficiently in Learning,” Neural Computation 1998](https://doi.org/10.1162/089976698300017746); [Kuhn et al., “Wasserstein Distributionally Robust Optimization,” 2019](https://doi.org/10.1287/educ.2019.0198); [Wahba, *Spline Models for Observational Data*, SIAM 1990](https://doi.org/10.1137/1.9781611970128); [Liu et al., “KAN: Kolmogorov-Arnold Networks,” ICLR 2025](https://arxiv.org/abs/2404.19756); [Müller et al., “Transformers Can Do Bayesian Inference,” ICLR 2022](https://arxiv.org/abs/2112.10510); [Hollmann et al., “Accurate predictions on small data with a tabular foundation model,” Nature 2025](https://doi.org/10.1038/s41586-024-08328-6).

## Synthesis: what trees are buying

Tree ensembles combine adaptive coordinate-wise invariance, sparse conditional computation, and a piecewise-constant prior with stagewise error correction. The most promising neural alternatives should preserve those properties explicitly: spend computation only on selected coordinates, permit hard local decisions, and add oblique geometry and shared high-order factors where axis-aligned partitions waste leaves. GPU use alone is not an advantage if training statistics are weak or dense mixing exposes every sample to every distractor. Candidate claims should be tested on matched synthetic mechanisms (axis threshold, sparse oblique threshold, conjunction, irrelevant columns, monotone warps, and mixed difficulty), then on real data with equal tuning budgets.

## Top 3 Concrete Candidate Formulas to Prototype in neuro-decision

### 1. Sparse gated tropical margin (first priority)

Let $g_j\in[0,1]$ gate distractors and let $a_k$ be sparse oblique experts. Define two tropical polynomials and a smooth rational margin:

$$
z=g\odot x,\qquad
F_\tau(x)=\tau\log\sum_{k=1}^{K_+}e^{(a_k^Tz+b_k)/\tau}
-\tau\log\sum_{j=1}^{K_-}e^{(c_j^Tz+d_j)/\tau},
$$

$$
\mathcal L=\operatorname{BCE}(\sigma(F_\tau),y)+\lambda_g\|g\|_1+\lambda_a\sum_k\|a_k\|_1.
$$

Anneal $\tau$ from smooth to sharp; compare $K_+=K_-=1$ (single oblique boundary), multi-piece tropical model, and the existing SG-LCA. This tests whether sparse oblique piecewise-linear geometry gives tree-like noise immunity with fewer partitions on rotated rules.

### 2. Low-rank conjunction / cross head

Given gated scalar margins $q_{ir}(x)=\sigma((u_{ir}^T(g\odot x)-t_{ir})/\tau)$, form $R$ rank-one interaction channels and a residual linear score:

$$
F(x)=w^T(g\odot x)+\sum_{r=1}^{R}\alpha_r\prod_{i=1}^{k}q_{ir}(x),\qquad
\mathcal L=\operatorname{BCE}(\sigma(F),y)+\lambda_g\|g\|_1+\lambda_u\sum_{ir}\|u_{ir}\|_1.
$$

This directly targets sparse $k$-way conjunctions; batched factor evaluation plus products costs $O(BRkd)$ dense (less with sparse supports), instead of enumerating $O(d^k)$ crosses or growing a deep tree. Test parity and conjunction separately because low-rank products may fit one and fail the other.

### 3. Quantile-spline monotone-or-step feature front end

Transform each numeric column by an empirical CDF / quantile map $u_j=\widehat F_j(x_j)$, then learn a local basis and sparse interactions:

$$
\phi_j(x_j)=[B_1(u_j),\ldots,B_M(u_j),\mathbf1(u_j>\kappa_1),\ldots,\mathbf1(u_j>\kappa_L)],
\quad
F(x)=\beta_0+\sum_j\beta_j^T\phi_j(x_j)+\sum_{(j,k)\in E}\phi_j(x_j)^TA_{jk}\phi_k(x_k).
$$

Use low-rank $A_{jk}=U_{jk}V_{jk}^T$ and constrain spline/step coefficients for known monotone directions. The quantile map tests monotone-warp invariance; hinge/step channels retain discontinuities that smooth splines alone suppress. Basis evaluation and contractions batch naturally, though large $M$, edge set $E$, and irregular spline gathers can dominate.

**Recommended first experiment:** implement formula 1 as a vectorized head and compare it against axis-aligned trees, sparse oblique trees, and MLP on controlled tasks with increasing distractor count and rotated boundaries. Report accuracy, calibration, support recovery, seed variance, latency, and sensitivity to monotone coordinate warps; no single aggregate score distinguishes the mechanisms.
