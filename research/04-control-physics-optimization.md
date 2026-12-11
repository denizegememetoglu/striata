# Control theory, statistical physics, and optimization formulations for decision-making

This note treats a decision as inference and control over a structured set of hypotheses, actions, or latent states. The useful imports are not metaphors alone: each gives a concrete objective, update rule, and computational trade-off. Equations below use $x\in\mathbb R^d$ for observed tabular input, $s_t$ for a hidden sequential state, $a\in\mathcal A$ for an action, $y$ for a target, and $h$ for a hypothesis or latent decision state. A GPU implementation should preserve the matrix-heavy parts as batched dense operations; iterative depth and memory movement, rather than arithmetic throughput alone, often determine latency.

## 1. Statistical physics and energy-based deliberation

### 1.1 Dense associative memories as hypothesis retrieval

Let $(M=[m_1,\ldots,m_N]\in\mathbb R^{d\times N})$ be learned prototypes, stored examples, or action-conditioned templates. A continuous modern Hopfield energy for query/state $(q\in\mathbb R^d)$ is

\[
E(q;x)=\frac12\|q\|_2^2-\frac1\beta\log\sum_{i=1}^N\exp\!\big(\beta m_i^\top q + b_i(x)\big),\qquad
p_i(q,x)=\operatorname{softmax}_i(\beta m_i^\top q+b_i(x)).
\]

Its gradient is $(\nabla_q E=q-Mp)$, so the fixed-point update $(q\leftarrow Mp)$ retrieves a similarity-weighted combination of memories. For tabular decisions, construct $(q_0=\phi(x))$, then retrieve candidate prototypes $(m_i)$ that encode class-conditional exemplars, rule fragments, or action outcomes. For a sequential agent, let $(b_i(x,s_t))$ condition retrieval on the current observation and belief; the retrieved context can augment the policy/value head. This is a differentiable content-addressable memory and a specific form of attention, not an automatic decision rule. Krotov–Hopfield dense associative memories use higher-order interactions; the continuous exponential case analyzed by Ramsauer et al. has an attention-equivalent update and fixed points that include mixtures as well as single memories. [Krotov & Hopfield (2016)](https://proceedings.neurips.cc/paper/2016/hash/eaae339c4d89fc102edd9dbdb6a28915-Abstract.html), [Ramsauer et al. (2021)](https://openreview.net/forum?id=5pnOBa5z9r).

**GPU path.** Compute all similarities with a batched GEMM $(M^\top Q)$, scale and softmax along the memory axis, then another GEMM (MP). Fuse masking, bias, temperature scaling, and softmax where practical; tile memories if $N$ is too large. For small $N,d$, kernel launch and iterative synchronization can cost more than the matrix products. Avoid materializing full $N\times B$ attention intermediates when memory is tight. A fixed number of refinement steps gives predictable latency; confidence-based stopping adds variable batch utilization and requires bucketing/compaction to retain GPU efficiency.

**Caveats.** Similarity retrieval is sensitive to feature scaling, memory duplication, and temperature. Exponential capacity statements depend on assumptions about memory geometry and retrieval basin; they do not imply robust storage of arbitrary noisy tabular records. Prototype collapse and stale retrieval memories need explicit regularization or refresh. A memory bank should be compared against ordinary attention and nearest-neighbor retrieval under the same compute budget.

### 1.2 Ising/Potts landscapes and competing hypotheses

A discrete structured hypothesis can be represented by spins. For binary decisions $(s_i\in\{-1,+1\})$, use the Ising energy

\[
E(s\mid x)=-\sum_i h_i(x)s_i-\frac12\sum_{i\ne j}J_{ij}s_is_j.
\]

For categorical variables $(z_i\in\{1,\ldots,K\})$, a Potts form is

\[
E(z\mid x)=-\sum_i h_i(z_i;x)-\sum_{(i,j)\in\mathcal E}J_{ij}\,\mathbf 1[z_i=z_j].
\]

Here $(h_i)$ scores local evidence and $(J_{ij})$ couples decisions, such as mutually compatible labels, features, or sub-actions. The Gibbs distribution $(p(z\mid x)=Z(x)^{-1}e^{-E(z\mid x)/T})$ gives a probabilistic ensemble over candidate assignments. Frustrated couplings create multiple local minima, a useful representation of ambiguity or incompatible evidence. In tabular classification, spins may encode labels or sparse feature-selection states; in sequential control they may encode a short-horizon action sequence, with pairwise factors representing transition feasibility and reward. For many classes, a factor graph or low-rank pairwise coupling is preferable to a fully connected dense spin glass.

**GPU path.** Relax discrete variables to logits/probabilities and evaluate pairwise terms as batched matrix products, e.g. $(z^\top Jz)$. Use low-rank $(J=UV^\top)$, sparse neighborhood interactions, or block structure to avoid $(O(n^2))$ work. Parallel tempering and multiple replicas map naturally to batch dimensions; local random updates do not map as efficiently as synchronous mean-field iterations. Use dense matrix operations for each replica and keep RNG/state updates fused where possible.

**Caveats.** Low temperature sharpens choices but can freeze into poor local minima; high temperature can average incompatible solutions. Mean-field relaxations can blur discrete constraints, while exact MAP inference is intractable for general couplings. The model must encode meaningful couplings: calling a network a spin glass does not by itself improve decisions.

### 1.3 Langevin sampling, diffusion, and annealing as deliberation

Given a differentiable hypothesis energy $(E_\theta(h;x))$, overdamped Langevin dynamics are

\[
h_{k+1}=h_k-\eta_k\nabla_h E_\theta(h_k;x)+\sqrt{2\eta_kT_k}\,\epsilon_k,
\qquad \epsilon_k\sim\mathcal N(0,I).
\]

At constant $(T)$, under appropriate regularity and discretization limits, this samples a Boltzmann distribution proportional to $(e^{-E/T})$; decreasing $(T_k)$ is simulated annealing, which can shift mass toward low-energy hypotheses. Map $h$ to class logits, action sequences, or latent evidence allocations. On a hard case, spend more steps exploring candidate hypotheses; stop when posterior mass concentrates, energy improvements vanish, or the action margin crosses a calibrated threshold. This offers a principled compute-versus-uncertainty knob for sequential decisions. Discrete choices need a continuous relaxation, categorical transition kernel, or Gumbel/softmax parameterization.

**GPU path.** Run many independent chains in parallel and make the score/gradient network a batched GEMM workload. Use a small fixed number of denoising/refinement steps, shared noise schedules, and mixed precision for the network while retaining stable accumulation for energies. For tabular tasks, local latent dimension should be small; sampling all raw feature dimensions is wasteful. Adaptive chain stopping should operate by batch compaction or difficulty buckets.

**Caveats.** Finite-step Langevin is generally biased; tuning step size and temperature matters. Annealing does not guarantee a global optimum at practical budgets, and noise can worsen a calibrated action. Deliberation steps are only justified if additional inference improves held-out risk or selective prediction, compared with a deterministic model at matched FLOPs/latency.

### 1.4 Energy models and JEPA-style latent scoring

An energy-based conditional decision model assigns a scalar $(E_\theta(x,h))$ and predicts with

\[
p_\theta(h\mid x)=\frac{e^{-E_\theta(x,h)/T}}{\sum_{h'}e^{-E_\theta(x,h')/T}},\qquad
\hat h=\arg\min_h E_\theta(x,h).
\]

For a continuous latent plan $(z_{1:H})$, an energy may combine latent prediction error and task cost:

\[
E(x,z_{1:H},a_{1:H})=\sum_{t=1}^H\|g_\theta(x,z_{<t},a_{<t})-z_t\|^2_{\Sigma^{-1}}+\lambda\sum_{t=1}^H c(z_t,a_t).
\]

A JEPA-like predictor compares context and target embeddings, $(E_{\rm pred}=\|p_\theta(\phi(o_{\le t}),a_{t:t+H})-\operatorname{sg}(\phi(o_{t+H}))\|^2)$, where `sg` denotes stop-gradient. For tabular data, predict latent task-relevant factors or next-state embeddings, then minimize expected task energy over candidate actions. Sequentially, optimize a latent trajectory under predicted transitions and costs, execute the first action, observe, and replan. JEPA is a representation prediction architecture; its prediction error is not automatically a calibrated likelihood or a complete planning objective. [LeCun (2022)](https://openreview.net/forum?id=BZ5a1r-kVsf), [Assran et al. (2023)](https://arxiv.org/abs/2301.08243).

**GPU path.** Train the context/target encoders and predictor with large batched GEMMs; stop-gradient target encoders and EMA updates are standard ways to stabilize target representations. During inference, batch candidate action sequences or latent optimizations across examples and evaluate all candidates in parallel. Use short horizons, warm starts from the previous plan, and low-dimensional latent states. Contrastive negatives can be expensive; non-contrastive JEPA-style losses require variance/covariance or architectural controls to prevent collapse.

**Caveats.** Latent prediction can ignore details that matter to the reward, constraints, or rare hazards. Representation collapse, model bias, and planning exploits are central risks. Include task-relevant outcome prediction, constraint penalties, uncertainty estimates, and out-of-distribution checks; validate imagined rollouts against observed transitions.

## 2. Thermodynamics, information costs, and belief-state control

### 2.1 Ortega–Braun bounded rationality and KL policies

Let $(q_0(a\mid s))$ be a prior/habit policy and (U(s,a)) expected utility. Choosing a distribution $(q)$ by

\[
q^*(\cdot\mid s)=\arg\max_q\left\{\mathbb E_{a\sim q}[U(s,a)]-\tau D_{\rm KL}(q(\cdot\mid s)\|q_0(\cdot\mid s))\right\}
\]

gives

\[
q^*(a\mid s)=\frac{q_0(a\mid s)e^{U(s,a)/\tau}}{\sum_{a'}q_0(a'\mid s)e^{U(s,a')/\tau}}.
\]

The KL term prices policy change/information acquisition; $\tau$ sets bounded rationality, and the zero-cost limit recovers greedy utility maximization. This is the variational free-energy/thermodynamic decision formulation of Ortega and Braun. In tabular prediction, let $(a)$ be a class or abstain decision and $(U)$ be negative loss; the prior can encode a conservative default and KL controls deviation. In sequential control, regularize a policy against a baseline at each state or against the previous policy to bound update size. [Ortega & Braun (2013)](https://arxiv.org/abs/1204.6481), [Geist, Scherrer & Pietquin (2019)](https://proceedings.mlr.press/v97/geist19a.html).

Rate-distortion gives a related information budget:

\[
\min_{q(a\mid x)}\mathbb E[d(X,A)]+\beta^{-1}I(X;A),
\]

which trades task distortion against bits spent making actions depend on inputs. With a reference action distribution, replace mutual information by expected KL to a prior. This yields a useful feature-compression interpretation: preserve distinctions that change the optimal action and discard nuisance variation. It does not imply that a learned representation is causally invariant.

**GPU path.** With finite action sets, compute all utilities as a matrix, then apply log-sum-exp/softmax; normalize in FP32 under mixed precision. For KL-constrained policy iteration, optimize the dual temperature with a scalar/batched root search or learned multiplier. Continuous actions require Gaussian or other tractable policy families and closed-form KLs.

**Caveats.** KL direction matters, support mismatch can make $(D_{KL}(q\|q_0)=\infty)$, and the chosen prior affects the answer. A single temperature can under-regularize some states and over-regularize others; state-dependent budgets require calibration. Entropy maximization alone is not a model of all computational costs.

### 2.2 POMDP beliefs, active inference, and Kalman filtering

In a POMDP, the belief $(b_t(s)=P(s_t=s\mid o_{1:t},a_{1:t-1}))$ is a sufficient information state. After action $(a_t)$ and observation $(o_{t+1})$, Bayes filtering gives

\[
\bar b_{t+1}(s')=\sum_s P(s'\mid s,a_t)b_t(s),\qquad
b_{t+1}(s')=\frac{P(o_{t+1}\mid s')\bar b_{t+1}(s')}{\sum_uP(o_{t+1}\mid u)\bar b_{t+1}(u)}.
\]

The belief MDP policy chooses actions from $(b_t)$. Active inference adds policy selection by expected free energy, often written $(q(\pi)\propto p(\pi)e^{-\gamma G(\pi)})$, where $(G)$ combines preference fulfilment and epistemic value (expected information gain). For linear-Gaussian state space models, the belief update is the Kalman predict/update recursion:

\[
\hat s^-_{t+1}=A\hat s_t+Ba_t,\quad P^-_{t+1}=AP_tA^\top+Q,\quad
K=P^-C^\top(CP^-C^\top+R)^{-1},
\]
\[
\hat s_{t+1}=\hat s^-+K(o-C\hat s^-),\qquad P_{t+1}=(I-KC)P^-.
\]

Thus a sequential decision is an explicit transition of a compact belief state, not merely a recurrent hidden vector. For tabular data, this machinery applies when observations arrive over time or inputs are missing/noisy; for tasks with one fully observed row, the value is limited unless uncertainty is modeled. [Friston, Samothrakis & Montague (2012)](https://doi.org/10.1007/s00422-012-0512-8), [Kaelbling, Littman & Cassandra (1998)](https://doi.org/10.1016/S0004-3702(98)00023-X).

**GPU path.** For discrete states/actions, batch transition and observation tensor contractions; use log-space normalization. For a shared linear-Gaussian model, batched GEMMs form covariances and gains; exploit diagonal/low-rank covariance and parallelize over independent episodes. The state dimension should stay modest because dense covariance updates are cubic in dimension.

**Caveats.** Exact beliefs grow exponentially with history/state size; particle filters or learned compressed beliefs introduce approximation. Active inference’s expected-free-energy decomposition and preferences are modeling choices, not uniquely dictated by Bayesian filtering. Kalman filtering is exact only for linear dynamics with Gaussian noise. Avoid treating confidence in an incorrect model as epistemic certainty.

## 3. Optimization layers, unrolling, and sparse distractor rejection

### 3.1 Differentiable convex layers and implicit differentiation

A constrained decision layer can solve a parameterized quadratic program:

\[
z^*(x)=\arg\min_z\;\frac12z^\top Q(x)z+c(x)^\top z
\quad\text{s.t. }A(x)z=b(x),\;G(x)z\le h(x).
\]

At a regular solution, differentiate the KKT system rather than unrolling every solver iteration. For equality constraints, stationarity and feasibility are

\[
Qz+c+A^\top\nu=0,\qquad Az-b=0,
\]

and their differential is a linear system in $((dz,d\nu))$, which yields the Jacobian-vector product for backpropagation. Inequalities add active-set/complementarity terms. This gives a clean way to enforce budget, capacity, monotonicity, or safety constraints in a decision head. OptNet demonstrates batched QP layers and KKT-based differentiation. [Amos & Kolter (2017)](https://proceedings.mlr.press/v70/amos17a.html).

**GPU path.** Use batched factorization/linear solves for many small problems; exploit shared $(Q,A,G)$, fixed sparsity patterns, and warm starts. GPU acceleration is strongest when batches are large and dimensions modest. If the QP is large/sparse, a CPU sparse solver or structured GPU solver may outperform dense batching.

**Caveats.** Differentiability can fail or become ill-conditioned at active-set changes, non-unique solutions, or degenerate constraints. Regularize $(Q\succ0)$, scale constraints, and monitor primal/dual residuals. Solver tolerances affect gradients; implicit differentiation does not make the forward optimization cheap.

### 3.2 Proximal and ADMM unrolling

For $(F(z)=f(z)+g(z))$, a proximal-gradient step is

\[
z^{k+1}=\operatorname{prox}_{\eta g}(z^k-\eta\nabla f(z^k)),\qquad
\operatorname{prox}_{\eta g}(v)=\arg\min_z\left[g(z)+\frac{1}{2\eta}\|z-v\|^2\right].
\]

For Lasso $(\frac12\|Dz-x\|_2^2+\lambda\|z\|_1)$, this becomes ISTA:

\[
z^{k+1}=\mathcal S_{\eta\lambda}\big(z^k+\eta D^\top(x-Dz^k)\big),
\]

where $(\mathcal S_\theta(u)=\operatorname{sign}(u)\max(|u|-\theta,0))$. LISTA replaces tied analytic transforms with learned matrices/thresholds over a finite unrolling depth:

\[
z^{k+1}=\mathcal S_{\theta_k}(W_e x+S_kz^k).
\]

ADMM splits $(f(z)+g(w))$ subject to $(z=w)$, with updates

\[
z^{k+1}=\arg\min_z f(z)+\frac\rho2\|z-w^k+u^k\|^2,\quad
w^{k+1}=\operatorname{prox}_{g/\rho}(z^{k+1}+u^k),\quad
u^{k+1}=u^k+z^{k+1}-w^{k+1}.
\]

Map this to decisions by using sparse latent factors $(z)$ to explain a row or evidence vector and a downstream action head $(a=\pi(z))$. In sequence tasks, each step can infer a sparse innovation or residual from new evidence. Unrolled depth is an explicit compute budget; recurrent weights or early stopping can reduce parameters.

**Principled distractor defense.** Let $(x=Dz+\epsilon)$, with a dictionary whose columns include task-relevant factors and distractor atoms. L1 inference solves

\[
z^*(x)=\arg\min_z\frac12\|x-Dz\|_2^2+\lambda\|z\|_1.
\]

The sparsity penalty makes the representation pay for activating each explanatory factor; a discriminative variant adds $(\ell(y,Wz))$, group sparsity for feature families, or a gate on raw columns. This offers an explicit mechanism to suppress irrelevant distractors before the decision head. It is a mathematical defense under assumptions about a sparse, identifiable dictionary and signal/noise geometry, not a blanket guarantee: correlated or adversarial distractors can steal code mass, and L1 sparsity is not the same as selecting causally irrelevant raw features. Compare with the project’s Go/NoGo gate and tree baselines on controlled distractor interventions. Gregor and LeCun introduced LISTA as a learned fixed-depth approximation to sparse coding. [Gregor & LeCun (2010)](https://icml.cc/2010/papers/449.pdf), [Boyd et al. (2011), ADMM](https://stanford.edu/~boyd/papers/admm_distr_stats.html).

**GPU path.** Each unrolled layer is GEMM plus elementwise shrinkage, ideal for dense GPUs. Use batched $(D^\top x)$, tie matrices where possible, fuse shrinkage and residual updates, and use structured/low-rank dictionaries. Although exact zeros are conceptually sparse, irregular sparse kernels can be slower than dense GEMM at moderate sparsity; exploit sparsity only when hardware and dimensions justify it. Train with fixed depth and benchmark actual end-to-end latency.

**Caveats.** ISTA convergence depends on step size $(\eta\le1/\|D^\top D\|_2)$; learned LISTA weights may no longer correspond to a convergent optimizer. Unrolling stores activations proportional to depth during training. Sparse coding may sacrifice predictive information when reconstruction loss is misaligned with target loss; use task supervision and test feature ablations.

## 4. Online learning, boosting, and equilibrium ensembles

### 4.1 Hedge / multiplicative weights as adaptive expert selection

For expert policies $(i=1,\ldots,K)$ with round loss $(\ell_{t,i}\in[0,1])$, maintain log weights and update

\[
w_{t,i}=\frac{\exp(-\eta L_{t-1,i})}{\sum_j\exp(-\eta L_{t-1,j})},\qquad
L_{t,i}=L_{t-1,i}+\ell_{t,i}.
\]

Equivalently $(W_{t+1,i}=W_{t,i}e^{-\eta\ell_{t,i}})$; prediction is the mixture $(\sum_iw_{t,i}p_i(\cdot\mid x_t))$. With appropriate $(\eta\)$, regret against the best fixed expert is $(O(\sqrt{T\log K}))$ for bounded losses. Use RF/GBDT/MLP, sparse-latent, or deliberative experts as the ensemble; online loss updates let the mixture track drift without retraining all components. In sequential control, experts can be policies, with feedback-weighted updates when losses are observed. The classic Freund–Schapire work connects decision-theoretic online learning and boosting. [Freund & Schapire (1997)](https://doi.org/10.1006/jcss.1997.1504).

**GPU path.** The update itself is tiny: vectorized log-weight addition, log-sum-exp normalization, and batched expert predictions. Expert forward passes are the dominant cost; compute all expert logits together where architectures permit, and only evaluate a subset if the gating policy preserves a safe fallback.

**Caveats.** Full-information Hedge assumes each expert’s loss is observed; bandit feedback needs importance-weighted estimates and higher variance. Nonstationary drift favors discounted or fixed-share weights, but weakens the basic static-comparator guarantee. Mixtures can be poorly calibrated even when their aggregate loss is low.

### 4.2 Online convex optimization and min-max ensembles

In OCO, at round $(t)$ choose $(w_t\in\mathcal W)$, observe convex loss $(\ell_t)$, then update. Projected gradient descent is

\[
w_{t+1}=\Pi_{\mathcal W}(w_t-\eta\nabla\ell_t(w_t)),\qquad
R_T=\sum_{t=1}^T\ell_t(w_t)-\min_{w\in\mathcal W}\sum_{t=1}^T\ell_t(w).
\]

For bounded diameter $(D)$ and gradients $(G)$, suitable $(\eta\)$ yields $(R_T=O(DG\sqrt T))$. An adversarially robust ensemble can be written as a zero-sum game between a model mixture $(w\in\Delta_K)$ and a reweighting/adversary $(q\in\mathcal Q)$:

\[
\min_{w\in\Delta_K}\max_{q\in\mathcal Q}\;\mathbb E_{(x,y)\sim q}\left[\sum_iw_i\ell_i(x,y)\right]
+\lambda D_{\rm KL}(q\|q_0)+\rho D_{\rm KL}(w\|w_0).
\]

The $(q)$-player emphasizes hard or shifted examples; $(w)$ selects a robust ensemble, and KL penalties prevent arbitrary concentration. Alternating mirror descent or exponentiated-gradient updates yields an approximate saddle point under convex-concave losses. This links boosting’s repeated reweighting of difficult examples to distributionally robust training, but the adversary must be constrained so it cannot focus on impossible/noisy labels. For online decision streams, update experts’ mixture and a bounded context-specific adversary using revealed losses; report regret and worst-group risk, not only average accuracy.

**GPU path.** Batch expert losses as a $(B\times K)$ matrix and update mixture/adversary logits with reductions and softmax. The inner maximization over a simple simplex often has a closed form or a few mirror steps. Keep all experts’ outputs in one tensor to exploit GEMM throughput; avoid Python-level iteration over examples. For large datasets, stream minibatch sufficient statistics and update online weights between batches.

**Caveats.** Convexity applies to mixture weights over fixed expert predictions, not generally to jointly trained deep experts. Saddle-point convergence depends on feedback, step-size, and bounded losses. Hard-example reweighting can overfit annotation noise or rare outliers. A robust game is only as meaningful as its allowed shift set $(\mathcal Q\)$.

## Top 3 Cross-Disciplinary Hybrid Formulas to Prototype in neuro-decision

1. **Sparse belief-state energy deliberator (sequential distractor suppression + adaptive compute).** Maintain a compact belief $b_t$, infer a sparse evidence code $z_t$, retrieve candidate outcomes from a modern Hopfield memory, then refine candidate-action energies with a small number of Langevin/gradient steps:
   \[
   z_t=\operatorname{LISTA}(x_t,b_t),\quad
   b_{t+1}=\operatorname{BayesFilter}(b_t,a_t,x_{t+1}),\quad
   E_t(a)=E_\theta(z_t,b_t,a)-\tau\log q_0(a\mid b_t),\quad
   q_t(a)\propto e^{-E_t(a)/\tau}.
   \]
   **Why first:** it directly combines the repo’s gated feature and LCA hypotheses with explicit uncertainty, memory, and variable-depth inference. Measure accuracy, calibration, distractor sensitivity, and mean FLOPs/steps on mixed-difficulty sequential tasks.

2. **Differentiable constrained sparse decision layer (sparse coding + OptNet).** Infer a task-supervised sparse code, then solve a small constrained action allocation problem:
   \[
   z^*(x)=\arg\min_z\ell_y(Wz)+\lambda_1\|z\|_1+\lambda_g\sum_{G\in\mathcal G}\|z_G\|_2,\qquad
   a^*(z)=\arg\min_{a\in\mathcal C(x)}\frac12a^\top Q(z)a+c(z)^\top a.
   \]
   Differentiate through sparse inference by a fixed LISTA unroll and through the QP by KKT implicit differentiation. **Why second:** the feature code addresses distractors while the optimization layer guarantees declared action constraints. First test on small tabular resource/budget tasks; compare against a gate plus unconstrained MLP and exact solver.

3. **KL-regularized Hedge over mechanistic experts (adaptation + robust mixture).** Let a bounded adversary emphasize a controlled set of distractor or shifted examples, and update expert weights online:
   \[
   w_{t+1}=\arg\min_{w\in\Delta_K}\left\{\eta\,\ell_t(w)+D_{\rm KL}(w\|w_t)\right\},\qquad
   q_{t+1}=\arg\max_{q\in\mathcal Q}\left\{\mathbb E_q[\ell(w_{t+1})]-\lambda D_{\rm KL}(q\|q_0)\right\}.
   \]
   Experts: SG-LCA, tree ensemble, sparse LISTA head, and a memory-augmented model. **Why third:** minimal architectural risk and a fast test of whether heterogeneous decision primitives complement each other under shift. Track regret, worst-group loss, calibration, and expert utilization; compare against static stacking.

## References

- Amos, B. & Kolter, J. Z. (2017). “OptNet: Differentiable Optimization as a Layer in Neural Networks.” *ICML*, PMLR 70, 136–145. https://proceedings.mlr.press/v70/amos17a.html
- Assran, M. et al. (2023). “Self-Supervised Learning from Images with a Joint-Embedding Predictive Architecture.” *CVPR*. https://arxiv.org/abs/2301.08243
- Boyd, S., Parikh, N., Chu, E., Peleato, B. & Eckstein, J. (2011). “Distributed Optimization and Statistical Learning via the Alternating Direction Method of Multipliers.” *Foundations and Trends in Machine Learning*, 3(1), 1–122. https://doi.org/10.1561/2200000016
- Friston, K., Samothrakis, S. & Montague, R. (2012). “Active inference and agency: optimal control without cost functions.” *Biological Cybernetics*, 106, 523–541. https://doi.org/10.1007/s00422-012-0512-8
- Freund, Y. & Schapire, R. E. (1997). “A Decision-Theoretic Generalization of On-Line Learning and an Application to Boosting.” *Journal of Computer and System Sciences*, 55(1), 119–139. https://doi.org/10.1006/jcss.1997.1504
- Geist, M., Scherrer, B. & Pietquin, O. (2019). “A Theory of Regularized Markov Decision Processes.” *ICML*, PMLR 97, 2160–2169. https://proceedings.mlr.press/v97/geist19a.html
- Gregor, K. & LeCun, Y. (2010). “Learning Fast Approximations of Sparse Coding.” *ICML*, 399–406. https://icml.cc/2010/papers/449.pdf
- Kaelbling, L. P., Littman, M. L. & Cassandra, A. R. (1998). “Planning and acting in partially observable stochastic domains.” *Artificial Intelligence*, 101(1–2), 99–134. https://doi.org/10.1016/S0004-3702(98)00023-X
- Krotov, D. & Hopfield, J. J. (2016). “Dense Associative Memory for Pattern Recognition.” *NeurIPS*, 29. https://proceedings.neurips.cc/paper/2016/hash/eaae339c4d89fc102edd9dbdb6a28915-Abstract.html
- LeCun, Y. (2022). “A Path Towards Autonomous Machine Intelligence.” OpenReview position paper. https://openreview.net/forum?id=BZ5a1r-kVsf
- Ortega, P. A. & Braun, D. A. (2013). “Thermodynamics as a theory of decision-making with information-processing costs.” *Proceedings of the Royal Society A*, 469, 20120683. https://doi.org/10.1098/rspa.2012.0683
- Ramsauer, H. et al. (2021). “Hopfield Networks is All You Need.” *ICLR*. https://openreview.net/forum?id=5pnOBa5z9r
- Shalev-Shwartz, S. (2012). “Online Learning and Online Convex Optimization.” *Foundations and Trends in Machine Learning*, 4(2), 107–194. https://doi.org/10.1561/2200000018
