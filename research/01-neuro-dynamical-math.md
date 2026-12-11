# Neuroscience and dynamical-systems mathematics for structured decisions

## Scope and design premise

Tree ensembles remain strong on medium-sized tabular data because a split creates a sharp, local, axis-aligned partition, ignores features that do not improve the current objective, and adds a new weak learner to correct the current residual. These are useful inductive biases when data are noisy, heterogeneous, and limited. Their costs are axis-aligned fragmentation, greedy feature interactions, and a fixed inference path per tree. A vanilla MLP/Transformer instead applies smooth, dense mixing with a fixed number of layers/steps. It can represent oblique interactions, but must learn to suppress irrelevant columns and cannot spend extra inference computation selectively unless its architecture is made recurrent or conditional.

The proposals below combine (i) sparse or sharp conditional computation, (ii) recurrent evidence refinement, and (iii) bounded fast state updates. Their neuroscience analogies motivate useful equations; they do not imply that the machine model is biologically faithful.

Notation: batch size $B$, feature width $d$, hidden width $h$, number of actions/classes $C$, number of candidate branches/experts $K$, and deliberation horizon $T$. Dense GEMM means conventional GPU matrix multiplication; elementwise gates and reductions are usually memory-bandwidth-bound.

## 1. Accumulation, neural ODEs, and equilibrium inference

### 1.1 Drift-diffusion and leaky competing accumulators

For two hypotheses, the drift-diffusion model is the stochastic process
\[
 d\ell_t = \nu(x)\,dt + \sigma\,dW_t, \qquad \ell_0=0,
\]
with absorbing bounds $+A$ and $-A$. The sign of the first bound reached selects the choice, and the hitting time is a confidence-dependent compute budget. A multiclass leaky competing accumulator (LCA) can be written
\[
 da_t = \left[e_\theta(x)-\lambda a_t-\beta\bigl(\mathbf 1\mathbf 1^\top-I\bigr)\phi(a_t)\right]dt + \Sigma^{1/2}dW_t,
\qquad a_t\leftarrow\phi(a_t),
\]
where $e_\theta(x)\in\mathbb R^C$ is instantaneous evidence, $\lambda>0$ leaks stale activation, $\beta\ge0$ implements lateral inhibition, and $\phi$ may be ReLU/softplus. A discrete implementation is
\[
 a^{t+1}=\phi\!\left((1-\lambda\Delta t)a^t+\Delta t\,e_\theta(x,a^t)-\Delta t\,\beta\,[\mathbf1\mathbf1^\top-I]\phi(a^t)\right).
\]
Stop at the first $t$ with $a_{(1)}^t-a_{(2)}^t\ge\tau$ (or a calibrated posterior/utility criterion); return the incumbent otherwise at $T_{\max}$. Use a learned value-of-computation head if further steps cost more than their expected risk reduction.

**Failure addressed.** Fixed-depth MLPs spend the same compute on easy and borderline decisions; static trees do too. LCA gives ambiguous rows more refinement and exposes a measurable stopping time. Competition can sharpen a close class margin. With a shared feature encoder and evidence head, it also permits repeated cheap decisions after one expensive representation pass.

**GPU form and cost.** Compute $E=XW_e+b$ once ($O(Bdh)$ or $O(BdC)$). Each recurrent update then costs $O(BC)$ for diagonal leak plus rank-one global inhibition, or $O(BC^2)$ for full pairwise inhibition. A hidden recurrent map $Uh$ adds $O(Bh^2)$ per step, total $O(BT(h^2+C))$. Batched fixed-step unrolling has regular GEMMs and is easiest to train; active early exit saves inference work but incurs divergence/compaction overhead on GPUs. Bucket rows by remaining steps or use a fixed small number of steps when batch throughput dominates latency.

**Instability and mitigation.** Strong inhibition or a large step size can cause oscillation, dead accumulators, or winner lock-in; weak inhibition yields diffuse ties. Constrain leak and inhibition positive with softplus, bound recurrent spectral norm, use residual/ODE step sizes satisfying a stability margin, normalize evidence scale, and anneal the stopping threshold only after calibration. Train with stochastic or randomized truncation to avoid a train/inference mismatch. Early exit must be calibrated on held-out data and reported with both accuracy-risk and cost; a raw top-two logit gap is not automatically a calibrated confidence.

### 1.2 Neural ODE and DEQ as deliberative computation

A continuous-depth residual model evolves a state by
\[
 \dot z(t)=f_\theta(z(t),x,t),\quad z(0)=z_0(x),\quad \hat y=g_\theta(z(t_1),x).
\]
Adaptive ODE solvers allocate steps according to local truncation error. A finite-step version makes the compute explicit and trainable. A DEQ instead solves
\[
 z^*=F_\theta(z^*,x), \qquad r(z)=F_\theta(z,x)-z=0,
\]
using a root finder, and differentiates implicitly:
\[
 \frac{\partial z^*}{\partial\theta}=(I-J_F)^{-1}\,\frac{\partial F}{\partial\theta},\qquad
 (I-J_F^\top) v=\nabla_{z^*}\mathcal L.
\]
A DEQ is an infinite weight-tied depth limit only when the fixed point exists and the solver reaches it. LCA is a task-specific dynamical system with a decision threshold; ODE/DEQ is a broader way to parameterize or solve iterative inference.

**Failure addressed.** Static feed-forward models lack adaptive refinement; DEQ/ODE allows extra state updates for hard cases without adding a deep stack of distinct parameters. Recurrent state can integrate evidence, uncertainty, and candidate utilities over deliberation.

**GPU form and cost.** Each vector field/equilibrium evaluation is GEMMs, e.g. $O(Bh^2+Bdh)$. If solver uses $S$ evaluations, forward cost is $O(SB(h^2+dh))$. DEQ backward solves a linear system iteratively, with each Jacobian-vector product implemented by autodiff; cost is $O(Q)$ vector-Jacobian products for $Q$ iterations and constant activation memory in equilibrium depth. Fixed-point evaluation is parallel over rows; iterations are sequential per row/batch. Adaptive solvers can reduce average work but harm batching if rows need different step counts.

**Instability and mitigation.** Non-contractive $F$ can diverge or converge slowly; implicit gradients become ill-conditioned near eigenvalue 1. Use spectral/Jacobian regularization, damping $z\leftarrow(1-\rho)z+\rho F(z,x)$, bounded solver iterations, and a fallback finite-step unroll. Check the residual norm and gradient linear-solve residual, not just the prediction loss. For Neural ODEs, adaptive solvers can take many tiny steps or yield inaccurate adjoint gradients; use bounded tolerances, direct differentiation through a fixed solver when necessary, and compare gradients on short runs. DEQ stabilization: Bai, Koltun & Kolter, “Stabilizing Equilibrium Models by Jacobian Regularization” (ICML 2021).

**Primary references.** Usher & McClelland, “The Time Course of Perceptual Choice: The Leaky, Competing Accumulator Model,” *Psychological Review* 108(3), 550–592 (2001), doi:10.1037/0033-295X.108.3.550. Ratcliff, “A Theory of Memory Retrieval,” *Psychological Review* 85(2), 59–108 (1978), doi:10.1037/0033-295X.85.2.59. Chen et al., “Neural Ordinary Differential Equations,” NeurIPS (2018), arXiv:1806.07366. Bai, Kolter & Koltun, “Deep Equilibrium Models,” NeurIPS (2019), arXiv:1909.01377.

## 2. Predictive coding, free energy, boosting, and proximal unrolling

### 2.1 Predictive-coding energy and local error dynamics

Let latent states $z_0=x,z_1,\dots,z_L$ form a generative hierarchy, with top-down prediction $\hat z_\ell=g_\ell(z_{\ell+1})$ and precision matrix $\Pi_\ell\succeq0$. A Gaussian negative log-joint (up to constants) is
\[
 E(z_{1:L};x,y)=\frac12\sum_{\ell=0}^{L-1}\varepsilon_\ell^\top\Pi_\ell\varepsilon_\ell+\mathcal L_y(y,q(z_L)),\qquad
 \varepsilon_\ell=z_\ell-g_\ell(z_{\ell+1}).
\]
For a variational model, the variational free energy is $\mathcal F[q]=\mathbb E_q[-\log p(x,z)]+\mathbb E_q[\log q(z)]$; with fixed Gaussian covariances and optimizing means, its data-fit terms reduce to precision-weighted squared prediction errors (plus priors/entropy terms). Gradient inference is
\[
 z^{t+1}=z^t-\eta\nabla_z E(z^t;x,y).
\]
The error signal passed through a generative edge is precision-weighted and Jacobian-transformed, e.g. $\nabla_{z_{\ell+1}}E\supset -J_{g_\ell}^\top\Pi_\ell\varepsilon_\ell$. This is not generally just an unweighted residual sent upward.

### 2.2 What is exact about the relationship to GBDT?

Gradient boosting constructs a function in stages. At stage $m$, compute pseudo-residuals
\[
 r_i^{(m)}=-\left.\frac{\partial\ell(y_i,F(x_i))}{\partial F(x_i)}\right|_{F=F_{m-1}},
 \quad h_m\approx\arg\min_{h\in\mathcal H}\sum_i(r_i^{(m)}-h(x_i))^2,
 \quad F_m=F_{m-1}+\nu\rho_m h_m.
\]
For squared error $\ell=\tfrac12(y-F)^2$, $r=y-F$ exactly. Trees are weak learners that approximate the function-space negative-gradient direction; their sequential corrections make boosting a form of greedy functional gradient descent.

The common mathematical core is **error-driven optimization**, not an identity between the algorithms. In the special linear-Gaussian case, the predictive-coding output error is $y-F(x)$ and therefore equals the squared-loss boosting residual. In general, PC updates latent causes by gradients of a generative energy; GBDT updates an additive predictor by the loss gradient in function space, and each tree adds a piecewise-constant correction. PC's errors can be locally propagated through a model Jacobian, while a fitted tree performs a global data-dependent partition. Calling all PC updates “boosting” would therefore overstate the equivalence.

**Failure addressed.** A vanilla residual MLP can propagate activations without measuring whether a layer's current prediction is wrong. PC-style updates provide an explicit, precision-weighted error state and a route to update only the latent variables implicated by surprise. Relative to GBDT, smooth parameter updates need not be tied to axis-aligned partitions; against vanilla nets, the energy offers an interpretable iterative inference objective and uncertainty/precision weighting.

**GPU form and cost.** For latent width $h$, a predictive pass and gradient pass use dense matrix multiplies; $T$ unrolled state updates cost roughly $O(TB\sum_\ell h_\ell h_{\ell+1})$ plus output/loss terms. Sparse/diagonal precision is elementwise. Full precision matrices cost $O(B\sum h_\ell^2)$ and should be avoided unless covariance structure warrants it. The supervised gradient pass can be fused as ordinary autodiff; explicit local errors can be retained for diagnostics or truncated/local training.

### 2.3 Proximal-gradient unrolling

For parameters or latent codes with smooth data-fit $f(u)$ and structured penalty $R(u)$, proximal gradient is
\[
 u^{t+1}=\operatorname{prox}_{\eta R}\bigl(u^t-\eta\nabla f(u^t)\bigr),\qquad
 \operatorname{prox}_{\eta R}(v)=\arg\min_u\left[R(u)+\frac{\|u-v\|^2}{2\eta}\right].
\]
ISTA for sparse coding $\min_z\tfrac12\|x-Dz\|_2^2+\lambda\|z\|_1$ gives
\[
 z^{t+1}=\mathcal S_{\eta\lambda}\left(z^t+\eta D^\top(x-Dz^t)\right),
\]
where $\mathcal S$ is elementwise soft-thresholding. Unrolling $T$ steps makes a depth-$T$ network; LISTA learns the linear maps/thresholds to approximate the optimizer in fewer steps. This is an exact algorithmic relation for fixed ISTA parameters and an optimization-motivated learned model when parameters are free. It is not an exact equivalence to boosting.

**GPU form / cost.** For batch $B$, input dimension $d$, sparse-code width $k$, each step is GEMMs $D z$ and $D^\top r$: $O(Bdk)$, for $O(TBdk)$. A learned unrolled model has regular, predictable kernels and can batch all rows. Structured sparsity penalties use group shrinkage reductions. In contrast to a recurrent equilibrium, unrolling gives bounded latency and straightforward differentiation, at the price of $O(T)$ activation storage unless checkpointed.

**Instability and mitigation.** Excessive learning rates make inference diverge; inaccurate precision scales misweight errors; free per-layer unrolling can overfit and lose convergence guarantees. Set steps from a Lipschitz bound or learn positive bounded steps, normalize/whiten features, use damping, regularize precision, and evaluate both validation loss and inference residual. For classification, calibrate the output separately. Avoid using target labels to define test-time self-supervised residuals unless the deployment protocol provides legitimate labels.

**Primary references.** Rao & Ballard, “Predictive coding in the visual cortex,” *Nature Neuroscience* 2, 79–87 (1999), doi:10.1038/4580. Friston, “Predictive coding under the free-energy principle,” *Philosophical Transactions of the Royal Society B* 364, 1211–1221 (2009), doi:10.1098/rstb.2008.0300. Friedman, “Greedy Function Approximation: A Gradient Boosting Machine,” *Annals of Statistics* 29(5), 1189–1232 (2001), doi:10.1214/aos/1013203451. Mason et al., “Boosting Algorithms as Gradient Descent,” NeurIPS (2000). Gregor & LeCun, “Learning Fast Approximations of Sparse Coding,” ICML (2010).

## 3. Dendritic computation and sharp conjunctions without branches

### 3.1 Branch subunits as a depth-two network

A pyramidal-cell-inspired model divides inputs into branches, computes a nonlinear subunit on each branch, then pools branch outputs at a soma:
\[
 h_k=\phi\!\left(\sum_{i=1}^d A_{ki}x_i+c_k\right),\qquad
 s=\psi\!\left(\sum_{k=1}^K v_k h_k+b\right).
\]
A branch may include a threshold-like nonlinearity to represent local NMDA/Ca spikes. This is a simple two-layer MLP with a useful structural bias: each branch detects a local conjunction and the soma combines branch evidence. A polynomial/bilinear variant explicitly models pair interactions:
\[
 h_k=\phi\!\left(a_k^\top x + x^\top Q_k x+c_k\right),
\]
where low-rank $Q_k=U_kV_k^\top$ retains pairwise conjunctions without a full $d\times d$ parameter matrix.

### 3.2 Sharp axis-aligned and mixed conjunction example

For $A(x)=(x_i>a)$ and $B(x)=(x_j<b)$, approximate the two indicators with steep sigmoids:
\[
 p_A=\sigma((x_i-a)/\tau),\qquad p_B=\sigma((b-x_j)/\tau),\qquad
 c_{ij}(x)=p_Ap_B.
\]
Then $c_{ij}\to\mathbf1[x_i>a\;\land\;x_j<b]$ pointwise away from the boundaries as $\tau\to0^+$. A differentiable AND with normalized logit is alternatively
\[
 c_{ij}=\sigma\!\left(\kappa\,[\min((x_i-a)/s_i,(b-x_j)/s_j)]\right),
\]
with smooth-min replacing $\min$ if required. The product is easy to implement and gives a principled soft conjunction; it is not exactly Boolean at finite temperature. To learn thresholds, use $a_j=w^a_j$ or threshold banks $a_{ir}$ and $b_{js}$ with learned scale/temperature. Feature standardization makes temperatures interpretable.

A complete bank over all ordered feature pairs has $O(Bd^2)$ elementwise candidate activations and is prohibitive for very wide tables, though it involves no control-flow branching. Use a learned sparse pair list of size $K$ (cost $O(BK)$ after gathering), blockwise candidate generation, or low-rank/bilinear sketching ($O(Bdr)$) followed by a small branch bank. Dense threshold banks can use GEMMs: $P^+=\sigma((X-A)/\tau)$ and $P^-=\sigma((B-X)/\tau)$ cost $O(BdR)$ each; selected products then use broadcast/gather. A general branch layer costs $O(Bdh+BKh)$, and low-rank quadratic features cost $O(Bdr+BK r)$, depending on parameterization. All are GPU-friendly dense or batched tensor operations; no branch divergence is needed.

**Failure addressed.** Trees represent a condition like $(x_i>a)\land(x_j<b)$ exactly, but deeper oblique/compositional regions may require many axis-aligned leaves. Standard MLPs can represent conjunctions but sigmoid/ReLU smoothness and gradient sharing can blur narrow threshold regions, especially with scarce samples. Branch-specific thresholds plus a steep gate provide a compact compositional feature while allowing the next layer to combine such features obliquely.

**Instability and mitigation.** Sending $\tau$ too low early saturates sigmoid gradients; sending it too high washes out sharpness. Start moderate and anneal only after thresholds become useful; retain a temperature floor, use straight-through hard gates only as an explicit ablation, and regularize threshold scales. Pair enumeration creates combinatorial overfitting and leakage risk in tiny $N$ data; select interactions inside each training fold, use group sparsity/low-rank factors, and compare to tree depth/leaf budgets. Bilinear terms can explode under raw feature scale; standardize, clip or normalize factors, and use weight decay.

**Primary references.** Poirazi, Brannon & Mel, “Pyramidal Neuron as Two-Layer Neural Network,” *Neuron* 37(6), 989–999 (2003), doi:10.1016/S0896-6273(03)00149-1. Gidon et al., “Dendritic action potentials and computation in human layer 2/3 cortical neurons,” *Science* 367(6473), 83–87 (2020), doi:10.1126/science.aax6239. The sigmoid-product conjunction above is a proposed differentiable engineering relaxation, not a formula claimed by those neuroscience papers.

## 4. Go/NoGo gating, inhibition, gain, and fast plasticity

### 4.1 Opponent gating and gain control

Let a context projection $q=Ux$ drive separate Go and NoGo channels:
\[
 g=\sigma((W_Gq+b_G)/\tau_g),\qquad n=\sigma((W_Nq+b_N)/\tau_n),\qquad
 m=\operatorname{clip}(g-\alpha n,0,1),\qquad \tilde x=m\odot x.
\]
For hard feature selection one can use a hard-concrete gate with $\mathbb E\|m\|_0$ penalty; for action/branch selection use $\pi=\operatorname{softmax}((u_G-u_N+q)/\tau_a)$ and either a mixture $\sum_k\pi_k f_k(\tilde x)$ or sparse top-$k$ routing. A simple lateral-inhibition circuit is
\[
 r^{t+1}=\phi\bigl(e(x)-\lambda r^t-\beta(\mathbf1\mathbf1^\top-I)r^t\bigr),
\]
whereas neuromodulatory gain is a positive scalar/vector $\gamma(x,c)=\operatorname{softplus}(w_\gamma^\top c+b)$ applied as $e'=\gamma e$. Gain controls evidence sensitivity or decision temperature; it should not be conflated with a learned feature mask.

**Why.** Greedy trees can entirely ignore useless columns; ordinary dense layers mix every column into every unit. Explicit inhibitory feature masks suppress distractors before expensive mixing. Opponent Go/NoGo channels can represent positive evidence and veto evidence separately, enabling context-dependent costs and reversal. Lateral inhibition sharpens competition; gain can shift speed/accuracy or risk sensitivity. This yields a flexible oblique analogue of conditional tree routing.

**GPU form / cost.** Gates use GEMMs $XU^\top$ ($O(Bdq)$), then $O(Bd)$ elementwise mask, followed by expert projection ($O(Bdh)$). $K$ dense experts cost $O(BKdh)$; sparse top-$k$ has nominal $O(Bkdh)$ arithmetic but gather/scatter and load imbalance can erase the gain. Dense soft mixtures are generally fastest for small $K$. For $C$ candidates, uniform inhibition is an $O(BC)$ reduction plus broadcast rather than an $O(BC^2)$ matrix. All gates and gains batch naturally.

**Instability and mitigation.** Hard gates create high-variance gradients or dead features; saturation locks the gate before evidence is useful. Use temperature schedules, expected-$L_0$ or group sparsity with modest coefficient, gate warm-up, and a nonzero residual/unmasked path. Prevent scale degeneracy between gain and evidence weights with normalization or bounded gain. Route balance penalties can stop expert collapse, but forced uniformity can hurt naturally imbalanced data; report utilization and calibration. Treat dopamine as a computational analogy (opponent pathway learning and gain modulation), not a literal explanation of an ANN gate.

### 4.2 Fast synaptic plasticity as a temporary associative state

Given key $k_t\in\mathbb R^{d_k}$ and target/value $v_t\in\mathbb R^{d_v}$, let a fast matrix $M_t\in\mathbb R^{d_v\times d_k}$ predict $\hat v_t=M_{t-1}k_t$. One online gradient step on $\tfrac12\|M k_t-v_t\|^2$ gives the DeltaNet rule
\[
 M_t=\rho_t M_{t-1}+\eta_t(v_t-M_{t-1}k_t)k_t^\top.
\]
This is exactly a rank-one gradient update when $\rho_t=1$; decay adds forgetting. Retrieval is $M_tq$. Hebbian $M_t=M_{t-1}+\eta v_tk_t^\top$ stores associations but does not correct interference; Oja's scalar update $w\leftarrow w+\eta y(x-yw)$ adds stabilizing normalization and converges to a principal-component direction under its assumptions.

For a context with many row pairs, stack $K=[k_1,\dots,k_b]$ and $V=[v_1,\dots,v_b]$. A first-order batched delta update at fixed old state is
\[
 M'=\rho M+\eta(V-MK)K^\top,
\]
which uses GEMMs $MK$ and $(V-MK)K^\top$. This batch update is not identical to processing a sequence of exact online updates, because later residuals depend on earlier within-chunk updates. DeltaNet's chunkwise algorithm accounts for that dependency with a triangular within-chunk interaction and can parallelize it using matrix products; recurrence over chunks remains sequential. TTT instead makes a hidden state a learnable model updated by a self-supervised objective. Titans generalizes to a neural memory updated by gradient descent with momentum/forgetting; for linear associative memory its inner loss is $\ell(M;k,v)=\tfrac12\|Mk-v\|^2$, with a momentum surprise state such as
\[
 S_t=\eta_tS_{t-1}-\theta_t\nabla_M\ell(M_{t-1};k_t,v_t),\qquad M_t=(1-\alpha_t)M_{t-1}+S_t.
\]
Chunk-level gradient reuse/parallelization trades exact within-chunk online adaptation for dense tensor operations.

**Failure addressed.** Static model weights cannot write row-specific context into a temporary state, so they struggle with rapid regime changes, repeated entity-specific rules, and in-context associations. Fast weights provide temporary, queryable memory while the slow weights keep the global model. This is useful for sequential tabular data (events per account/device/time) and decision episodes; ordinary IID rows with no deployment-time context may gain nothing.

**GPU form / cost.** For a single online key, update costs $O(d_vd_k)$ and retrieval costs $O(d_vd_k)$; state size is $O(d_vd_k)$. A chunk of $b$ keys uses GEMMs $MK$ and residual outer products, about $O(d_vd_kb)$ plus the within-chunk interaction cost (typically $O(b^2d_k)$ or $O(b^2d_v)$ depending on orientation). Dense chunks increase arithmetic intensity and map well to tensor cores; memory matrix should be low-rank/factored if widths are large. Titans-style MLP memory costs the usual forward/backward GEMMs per inner step and is more expressive but costlier than a linear DeltaNet state.

**Instability and mitigation.** Repeated correlated keys overwrite or interfere; unbounded Hebbian growth drifts; online labels can leak target information; adaptation can catastrophically forget or exploit distribution shift. Use bounded learning rates, decay/forget gates, normalized keys, gradient clipping, rank/capacity limits, and an explicit reset policy per independent episode. For supervised adaptation, update only from labels legitimately available at that time. Train the outer model over sampled sequences and adaptation episodes, then report prequential evaluation and compare against no-update and nearest-neighbor/memorization baselines. Titans notes that chunking evaluates gradients from the chunk-boundary state, so it is approximate to exact token-by-token updates; measure this approximation on short sequences before scaling.

**Primary references.** Frank, “Dynamic Dopamine Modulation in the Basal Ganglia,” *Journal of Cognitive Neuroscience* 17(1), 51–72 (2005), doi:10.1162/0898929052880093. Oja, “A Simplified Neuron Model as a Principal Component Analyzer,” *Journal of Mathematical Biology* 15, 267–273 (1982), doi:10.1007/BF00275687. Schlag, Irie & Schmidhuber, “Linear Transformers Are Secretly Fast Weight Programmers,” ICML (2021). Yang et al., “Parallelizing Linear Transformers with the Delta Rule over Sequence Length,” NeurIPS (2024), arXiv:2406.06484. Sun et al., “Learning to (Learn at Test Time): RNNs with Expressive Hidden States,” arXiv:2407.04620 (2024). Behrouz, Zhong & Mirrokni, “Titans: Learning to Memorize at Test Time,” NeurIPS (2025), arXiv:2501.00663.

## Top 3 Concrete Candidate Formulas to Prototype in neuro-decision

Ranking is an expected signal-to-noise judgment for small/medium tabular decision benchmarks, not a claim of established superiority. “Signal” means a controlled inductive bias tied to a known benchmark failure mode; “noise” includes extra optimization, calibration, and hyperparameter burden.

1. **Sparse Go/NoGo gate + dendritic threshold-pair bank + small oblique experts.**
   \[
   m=\operatorname{HardConcrete}(\alpha_G-\alpha_N),\quad
   c_k=\sigma((x_{i_k}-a_k)/\tau)\,\sigma((b_k-x_{j_k})/\tau),\quad
   f(x)=\sum_{k=1}^K c_k\,\mathrm{MLP}_k(m\odot x).
   \]
   Add a modest expected-$L_0$ penalty for $m$, group sparsity for pair bank, and a smooth temperature floor. This directly tests noise suppression and sharp depth-two interactions while preserving oblique experts. Compare with RF/GBDT, MLP, gate-only, conjunction-only, and parameter-matched controls; select pairs only inside training folds.

2. **Evidence head + LCA with calibrated adaptive stopping.**
   \[
   a^{t+1}=\phi((1-\lambda)a^t+e_\theta(x)-\beta(\mathbf1\mathbf1^\top-I)a^t),\quad
   t^*=\min\{t:a^t_{(1)}-a^t_{(2)}\ge\tau\}.
   \]
   First test fixed $T$ for accuracy/optimization, then enable stopping and report risk-cost curves. It has strong signal on mixed-difficulty tasks but needs careful calibration and GPU batching to show wall-clock benefit.

3. **Chunked DeltaNet contextual memory for grouped/sequential rows.**
   \[
   M'=\rho M+\eta(V-MK)K^\top,\qquad \hat v(q)=M'q,
   \]
   trained across episodes with reset and no target leakage. Test only where input ordering/context has meaning. It may help regime shifts and repeated entities, but on shuffled IID tabular benchmarks the memory may add variance and no signal.
