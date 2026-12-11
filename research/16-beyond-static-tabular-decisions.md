# Beyond Static Tabular Decisions: Sequential, Streaming, Active, and Post-Transformer Architectures

## Scope and recommendation

This note specifies three testable proposals, not established results. Each combines existing mathematical primitives into a new decision architecture; the combination itself needs ablation and prior-art review before any novelty claim. The premise extends the project thesis: a frozen tree or neural predictor sees one row at a time, while many real decisions arrive as a changing stream, require paid observations, or benefit from spending variable compute.

| Track | Proposed architecture | Main falsifiable claim |
|---|---|---|
| A | **FastDendroStream** | Post-prediction fast weights, integral bias correction, and Hedge pooling recover more quickly after drift than a frozen tree or DendroGateNet. |
| B | **Costed-Query DendroLCA** | A KL-regularized policy can jointly choose which feature to buy, how long to deliberate, and whether to abstain, improving the accuracy-cost frontier. |
| C | **Gated Dendritic-Associative Decision Block (GDADB)** | A fixed-size associative state, surprise-triggered depth, sparse bilinear gates, and a priced verification cascade can match a dense Transformer block on sequential decisions with lower average compute. |

The first proof of concept should be **Track A on the public INSECTS Abrupt-Imbalanced stream**, replicated on Electricity. It directly tests the project's claim about static models under real ordered shifts, has known change locations for INSECTS, and needs only a compact state update per example. That recommendation is an inference from task fit and public stream design, not a measured result.

## A. Streaming and concept-drift tabular decisions

### A.1 FastDendroStream: one causal update loop

Let $x_t$ be the current row, $y_t\in\{1,\dots,C\}$ its label, and $e_{y_t}$ its one-hot vector. The model state before the current label is revealed is
\[
\mathcal S_{t^-}=\{\theta_0,b_{t^-},M_{t^-},S_{t^-},w_{t^-},D_{t^-}\},
\]
where θ₀ is a DendroGateNet (or other slow tabular model) trained only on an initial warm-up prefix, $b$ is an adaptive class-logit baseline, $M$ is a fast associative matrix, $S$ is its momentum, $w$ are expert weights, and $D$ is a drift detector. Initialize $b_0=M_0=S_0=0$ and $w_0=\pi=(1/3,1/3,1/3)$; fix all rates, bounds, and half-lives using only warm-up validation. During the scored suffix, freeze θ₀.

Use a frozen representation $h_t=\phi_{\theta_0}(x_t)$, base logits $z_t^0=f_{\theta_0}(x_t)$, and a normalized key $k_t=W_kh_t/(\|W_kh_t\|_2+\epsilon)$. Form three experts from the state available before $y_t$:
\[
p_t^{(0)}=\operatorname{softmax}(z_t^0),\quad
p_t^{(I)}=\operatorname{softmax}(z_t^0+b_{t^-}),\quad
p_t^{(F)}=\operatorname{softmax}(z_t^0+b_{t^-}+\alpha M_{t^-}k_t).
\]
The emitted probability is the **arithmetic** pool
\[
p_t=\sum_{e\in\{0,I,F\}}w_{e,t^-}p_t^{(e)},\qquad \sum_e w_{e,t^-}=1.
\]
The integral-only and fast-memory experts are kept separate so Hedge can downweight either component when it harms the current regime.

**Strict prequential order (no label leakage):**

```mermaid
flowchart LR
  X[observe x_t] --> P[compute all p_t^(e) from S_(t-)]
  P --> O[emit and log p_t]
  O --> Y[reveal y_t]
  Y --> U[update b, M, S, w, and drift detector]
  U --> N[use updated state only for t+1]
```

Neither preprocessing nor tuning may use the scored suffix. Fit imputers, category maps, normalizers, and probability calibration on the warm-up prefix only. An online unsupervised normalizer may consume the current $x_t$, but only after the current prediction if the protocol requires a strictly prior feature transform. Never shuffle examples. If labels arrive late, log $x_t$'s key, prediction, and expert probabilities at emission; apply the update only when that label arrives. Never revise the already-scored prediction.

After the label arrives, compute the pre-update prediction residual
\[
e_t=e_{y_t}-p_t.
\]
The chemotaxis-inspired integral controller updates the class bias by
\[
b_{t+1}=\Pi_{\mathcal B}\!\left(\lambda_{b,t} b_t+\eta_b e_t\right),\quad
\mathcal B=\{b:\mathbf 1^\top b=0,\ \|b\|_\infty\le B\}.
\]
The zero-sum constraint removes the softmax-invariant common offset; clipping is anti-windup. With stable unsaturated dynamics, the controller can remove persistent calibration/prior residuals, but it does **not** guarantee perfect adaptation for an arbitrary learned classifier or a rapidly changing concept. The biological source establishes integral feedback as a robust mechanism under its model assumptions, not this classifier's performance [4].

For the fast weights, predict first using $M_{t^-}$. After feedback, let the memory target be $e_t$, its current retrieval be $\hat e_t=M_{t^-}k_t$, and the Delta-rule innovation be $r_t=e_t-\hat e_t$. The normalized rank-one update is
\[
G_t=\mu S_{t^-}+\eta_t\frac{r_tk_t^\top}{\epsilon+\|k_t\|_2^2},\qquad
S_t=G_t,\qquad
M_t=\Pi_{\|M\|_F\le M_{\max}}\!\left(\gamma_tM_{t^-}+G_t\right).
\]
With $\mu=0,\gamma_t=1$, this reduces to the ordinary one-step DeltaNet update on a squared associative-memory loss. Nonzero momentum and learned write/forget gates are the Titans-style extension. A safe initial choice is $\eta_t=\eta_0$, $\gamma_t=2^{-\Delta t/H_M}$ for a pre-registered half-life $H_M$, and clipped $\eta_t\|r_t\|$. A label-dependent surprise/write gate may use $e_t$ **only in this post-label update**. DeltaNet's exact chunk algorithm must preserve the within-chunk causal dependency; applying all chunk labels to a state frozen at chunk start is a different delayed-update algorithm and should be named as such [1–3].

Use full-information fractional Kelly/Hedge to pool the experts. After observing $y_t$, update
\[
\widetilde w_{e,t+1}=\frac{w_{e,t^-}\,[p_t^{(e)}(y_t)+\epsilon]^{\eta_K}}
 {\sum_jw_{j,t^-}[p_t^{(j)}(y_t)+\epsilon]^{\eta_K}},\qquad
w_{e,t+1}=(1-\rho)\widetilde w_{e,t+1}+\rho\pi_e.
\]
Here $\eta_K=1$ is full log-wealth/Kelly updating; $0<\eta_K<1$ is fractional Kelly, and fixed-share $\rho>0$ allows recovery after drift. The loss observed for each expert is exactly its **pre-update** log loss $-\log p_t^{(e)}(y_t)$, not a probability recomputed after learning $y_t$ [5].

### A.2 Forgetting, resets, and drift alarms

- **Ordinary forgetting:** decay $M$ by elapsed time via $\gamma_t=2^{-\Delta t/H_M}$ and set $\lambda_{b,t}=2^{-\Delta t/H_b}$ in the integral update. Cap $\|M\|_F$, clip residuals, and keep $b$ bounded. Missed labels cause time decay only; they cause no gradient, integral, or Hedge update.
- **Alarm reset:** after each label compute prequential loss $\ell_t=-\log(p_t(y_t)+\epsilon)$, running mean $\bar\ell_t=t^{-1}\sum_{s=1}^t\ell_s$, Page–Hinkley sum $q_t=q_{t-1}+\ell_t-\bar\ell_t-\delta_{PH}$, and minimum $m_t=\min(m_{t-1},q_t)$, initialized with $q_0=m_0=0$. Trigger only when $q_t-m_t>h_{PH}$. Then reset $M_{t+1}=S_{t+1}=0$, $b_{t+1}=0$, $w_{t+1}=\pi$, and detector sum/minimum to zero; keep the slow model $\theta_0$. Fix $\delta_{PH}$ and $h_{PH}$ on warm-up/validation data. Since the alarm uses $y_t$, it affects time $t+1$ onward only. Report no-detector and detector results.
- **Independent entity/episode:** reset (M,S) at a documented entity boundary if rows should not share labels or context. Keep stream-level (b,w) only when the deployment contract says class calibration and expert quality persist across entities.
- **Delayed labels:** maintain a pending queue. On label release, update from the saved prediction and key; do not backfill earlier predictions. Evaluate immediate-label and fixed-delay settings separately.
- **Chunking:** process each row causally inside a block. A triangular within-chunk scan can implement the exact dependency in parallel, as in DeltaNet. Report chunk size and verify that the block scan matches a token-by-token reference on a short artificial stream. For a simple T4 prototype, a short sequential scan is acceptable; the state is only $C\times d_k$.

### A.3 Public benchmark suite and protocol

| Stream | Public scale | Order and purpose |
|---|---:|---|
| Electricity / ELEC | 45,312 rows, binary | Retain the published market sequence. A common stream benchmark; its label is price direction relative to a moving average [6]. |
| Airlines | 539,383 rows, binary | Flight-delay prediction in the commonly used MOA ordering. This export has no reliable timestamp for a genuine chronological split, so treat it as an ordered benchmark proxy and pin the exact export/order [6, 22]. |
| INSECTS Abrupt-Imbalanced | 355,275 rows, 33 features, 6 classes | Public sensor-derived stream with abrupt changes reported at 83,859; 128,651; 182,320; 242,883; and 268,380 [7]. |
| Rialto | 82,250 rows, 27 features, 10 classes | Ordered webcam-derived building identification near the Rialto Bridge [8]. |
| Covertype | 581,012 rows, 54 features, 7 classes | Geographic cover labels; useful as a scale/ordering stress test, **not a genuine time-stamped stream**. Keep canonical row order and report it as an ordered proxy. An elevation-sorted version creates a controlled spatial class shift and must be labelled semi-synthetic [6, 9]. |

The source papers caution that real streams differ in order, drift type, label delays, and even whether a genuine timestamp exists [7, 8, 22]. Of these examples, use Electricity, INSECTS, and Rialto for source-ordered stream claims; standard Airlines and Covertype are ordered proxies, not timestamped chronology. Pin dataset version, row order, and any filtering in the experiment manifest. The records are small enough for a one-pass compact-model pilot on one T4; the $<20$-minute target is a **budget to measure**, not a runtime already demonstrated here. Avoid hyperparameter search: use the warm-up prefix for fitting and validation, then score the remaining stream once.

**Primary comparisons:** frozen RF, frozen GBDT, frozen DendroGateNet; online Hoeffding Tree and Adaptive Random Forest; DendroGateNet plus each one-component ablation; full FastDendroStream. Use the same warm-up labels and same evaluation suffix. On Electricity and INSECTS report three seeds; run one ordered pass per seed. For the larger Airlines and Covertype streams, report at least one complete pass before spending time on additional seeds.

Report prequential accuracy and balanced accuracy in fixed windows, cumulative log loss/Brier score, recovery steps after known INSECTS change points, false alarms and detection delay, average update latency, and peak fast-state bytes. Also report a no-drift stationary control. A gain over the frozen model alone is insufficient: compare to online tree baselines and isolate the value of fast weights, integral bias, and fixed-share pooling.

## B. Active feature acquisition and selective abstention

### B.1 Costed-Query DendroLCA

For an example with full but initially hidden feature groups $x_1,\dots,x_d$, the agent sees only history $h_t=(S_t,x_{S_t},u_t)$, where $S_t$ is the acquired set and $u_t$ is the LCA evidence state. Available actions are an unqueried group $j\notin S_t$, one LCA continue step, a class decision $c\in\{1,\dots,C\}$, or abstention $\perp$. After a query, update $S_t$ and the evidence state from the newly revealed $x_j$ only; denote this transition by $\mathcal Q_j(h,x_j)$. Every query has explicit acquisition cost $c_j\ge0$, every extra deliberation step costs $c_{\mathrm{step}}>0$, and abstention has a declared review/defer cost $C_\perp\ge0$. Express misclassification, acquisition, compute, and defer costs in common units or publish their conversion weights.

Let $R(c\mid h)=\mathbb E[\ell(c,Y)\mid h]$ be posterior decision risk and $V(h)$ the minimum remaining expected total cost. For query $j$,
\[
Q(h,j)=c_j+c_{\mathrm{step}}+\mathbb E_{X_j\mid h}[V(\mathcal Q_j(h,X_j))],\qquad
Q(h,\mathrm{continue})=c_{\mathrm{step}}+V(\mathcal T(h)),
\]
while $Q(h,c)=R(c\mid h)$ and $Q(h,\perp)=C_\perp$. Here $\mathcal T(h)$ advances the LCA state once using only already acquired evidence. The rationally bounded policy is
\[
V(h)=\min_{\pi(\cdot\mid h)}\left\{
\sum_{a\in\mathcal A(h)}\pi(a\mid h)Q(h,a)
+\lambda\,D_{\mathrm{KL}}\!\left(\pi(\cdot\mid h)\|\pi_0(\cdot\mid h)\right)\right\},
\]
with exact solution
\[
\pi(a\mid h)=\frac{\pi_0(a\mid h)e^{-Q(h,a)/\lambda}}
 {\sum_{a'}\pi_0(a'\mid h)e^{-Q(h,a')/\lambda}}.
\]
This puts monetary, time, or compute prices in $Q$ and information-processing cost in $\lambda$. Sims rational inattention uses $I(H;A)=\mathbb E_H D_{\mathrm{KL}}(\pi(\cdot\mid H)\|\bar\pi)$, where the reference $\bar\pi(a)=\mathbb E_H[\pi(a\mid H)]$ is the policy's endogenous marginal action distribution. Ortega–Braun bounded rationality allows a general reference policy $\pi_0(a\mid h)$. Recover the Sims form by setting $\pi_0=\bar\pi$ with this marginal consistency; do not add a second copy of the same information penalty without an explicit ablation [10–12].

The deliberation state is a nonnegative leaky competing accumulator:
\[
u_{c,k+1}=\left[u_{c,k}+\Delta\left(g_c(h_k)-\lambda_u u_{c,k}
-\kappa_u\sum_{c'\ne c}u_{c',k}\right)\right]_+,
\]
where $g_c$ is evidence from currently acquired features only. A calibrated binary SPRT subproblem can stop at
\[
L_k=\sum_{i=1}^k\log\frac{p(o_i\mid H_1)}{p(o_i\mid H_0)},\quad
A=\log\frac{1-\beta}{\alpha},\quad B=\log\frac{\beta}{1-\alpha};
\]
accept $H_1$ if $L_k\ge A$, accept $H_0$ if $L_k\le B$, otherwise buy another feature or deliberate again. Wald's nominal error bounds assume a valid likelihood model and suitable evidence increments. Learned evidence from correlated features generally violates the simple-i.i.d. premise, so calibrate the stop boundary on a separate validation split and report empirical errors rather than claiming the nominal guarantees [13, 14]. A maximum depth $K_{\max}$ forces a terminal decision or abstention.

For the terminal class-vs-abstain competition, set $q_c(h)=-R(c\mid h)$ and $q_\perp=-C_\perp$. The competitive-binding form is
\[
\theta_c(h)=\frac{e^{q_c(h)/T}}
 {e^{q_\perp/T}+\sum_j e^{q_j(h)/T}},\qquad
\theta_\perp(h)=\frac{e^{q_\perp/T}}
 {e^{q_\perp/T}+\sum_j e^{q_j(h)/T}}.
\]
The denominator is the binding partition function; $\theta_\perp$ is the explicit empty/abstain occupancy. The temperature $T$ is calibrated, not presented as a biological constant. At inference, choose the class with minimum posterior risk only when its occupancy clears the validation threshold and its expected risk beats $C_\perp$; otherwise defer. Train a sparse group-query policy and classifier jointly using sampled feature masks and the total-cost objective above. The query policy must never read an unacquired value.

### B.2 Benchmarks and evaluation

- **AFABench CUBE and AFAContext:** public synthetic tests of instance-specific and non-myopic acquisition; AFAContext makes a low-value-looking context query reveal which later feature group is useful [15].
- **AFABench Diabetes, PhysioNet, and MiniBooNE:** public real/synthetic-scale AFA comparisons. Use the benchmark's shared-classifier setting as the main fair comparison, then its jointly trained setting as a secondary result [15].
- **Pima Diabetes, Ionosphere, and Wisconsin Diagnostic Breast Cancer:** small, established feature-acquisition tasks [16]. Their standard tables do not encode monetary acquisition prices; publish the assumed cost vector and repeat with uniform and several seeded heterogeneous cost schedules. Do not call synthetic prices clinical costs.

Compare full-feature DendroGateNet, fixed Top-$k$ feature ranking, random acquisition, greedy value-of-information, AFABench policies, and confidence-only abstention (maximum softmax, temperature-scaled confidence, and a learned abstain head). The full-feature model is an accuracy oracle, not a cost-matched competitor.

Report the **accuracy-versus-average-feature-cost Pareto curve**, cost per feature group, mean query count, mean deliberation depth, and calibration. Also report risk–coverage curves
\[
\mathrm{coverage}(\tau)=\frac1N\sum_i\mathbf1[s_i\ge\tau],\qquad
\mathrm{risk}(\tau)=\frac{\sum_i\mathbf1[s_i\ge\tau]\ell(\hat y_i,y_i)}
 {\sum_i\mathbf1[s_i\ge\tau]},
\]
where $s_i$ is the validated accept score. Give risk at fixed coverages (e.g. 50%, 80%, 90%), cost at fixed accuracy, and an area metric such as AURC/AUGRC with its definition. Report per-class coverage and balanced selective error under imbalance. All cost/temperature/stop thresholds are selected on validation only; test labels are used once for reporting. Report at least five seeds for the tiny synthetic CUBE/AFAContext tasks and three for each real dataset.

## C. Post-Transformer decision block for sequential control and reasoning

### C.1 Gated Dendritic-Associative Decision Block (GDADB)

GDADB is a candidate replacement for one dense-attention-plus-FFN block in a small sequential controller. It keeps a bounded fast state instead of retaining every past key/value. Let $z_t=E(o_t)$ encode the current observation and $M_{t^-}\in\mathbb R^{d_v\times d_k}$ be the state written through the previous transition. Before the current action/output, retrieve
\[
k_t=\mathrm{norm}(W_kz_t),\quad q_t=W_qz_t,\quad m_t=M_{t^-}q_t.
\]
A cheap predictor forms $\hat z_t=P m_t+P_c c_t$ from prior memory and known task context. Surprise is the precision-weighted prediction error
\[
\delta_t=z_t-\hat z_t,\qquad
s_t=\frac{1}{2d_z}\delta_t^\top\Omega_t\delta_t,
\]
where $\Omega_t\succeq0$ is a bounded learned precision matrix or diagonal precision. Set $h_t^0=\mathrm{Stem}(z_t,m_t,c_t)$ and let $h_t$ be the final routed representation. A cheap stem always runs. For deeper residual blocks $F_k$,
\[
h_t^{k+1}=h_t^k+g_{k,t}F_k(h_t^k),\qquad
g_{k,t}=\mathbf1[s_t\ge\tau_k]\quad\text{at inference},
\]
with increasing thresholds $\tau_1<\tau_2<\dots$. Train with a hard-concrete/straight-through gate and a compute penalty $\lambda_C\sum_k c_kg_{k,t}$. Thus low-surprise inputs exit after the cheap path; high-surprise inputs purchase more depth. The predictor must be cheaper than the depth it gates, or the routing cannot save compute.

The sparse dendritic-bilinear action head computes contextual conjunctions
\[
d_{i,t}=(u_i^\top h_t)(v_i^\top m_t),\quad
g_{i,t}=\operatorname{HardConcrete}(d_{i,t}),\quad
\ell_{a,t}=w_a^\top h_t+\sum_{i=1}^{P}g_{i,t}\,v_{ia}\,h_t^\top A_i m_t.
\]
Use an expected-ℓ0 penalty or a top-$K$ branch budget to keep the number of active dendrites $P_t=\sum_i g_{i,t}$ explicit. These state-conditioned bilinear branches add crisp local interactions without requiring one dense attention matrix over the complete history.

The kinetic-proofreading-inspired verifier checks only the top action candidates and adds priced evidence in stages. For candidate $a$ and check $j$,
\[
v_{a,j}=\sigma\!\left(\frac{w_{a,j}^\top[h_t;m_t]-\vartheta_{a,j}}{T_j}\right),\qquad
\log q_{a,J}=\ell_{a,t}+\kappa\sum_{j=1}^{J}\log(v_{a,j}+\epsilon).
\]
Accumulate in log space; reject a candidate early if its partial score falls below the current best action by margin $m$, accept if it clears a calibrated margin, and otherwise run the next check up to $J_{\max}$. Every executed check costs $c_{\mathrm{verify}}$. The multiplicative survival score is a computational analogue of a proofreading cascade, not a claim that a neural network implements a biochemical reaction. The underlying kinetic proofreading literature explicitly trades error reduction against time/energy [17].

The memory is written **after** the current output/action and after the observation/reward feedback is available. For a supervised sequence, use the current token target $v_t^{\mathrm{mem}}$ after emitting the current prediction; for control, construct $v_t^{\mathrm{mem}}=W_v[z_t,a_t,r_t,z_{t+1}]$ after the transition. Then
\[
\Delta_t=v_t^{\mathrm{mem}}-M_{t^-}k_t,\quad
S_t=\mu S_{t^-}+\eta\frac{\Delta_tk_t^\top}{\epsilon+\|k_t\|^2},\quad
M_t=\Pi_{\|M\|_F\le M_{\max}}(\gamma M_{t^-}+S_t).
\]
Consequently, $y_t$, reward $r_t$, or $z_{t+1}$ cannot influence the action already emitted at time $t$. Between episodes, reset $(M,S)$; within an episode use a registered decay half-life. The fast state costs $O(d_vd_k)$ memory and each read/write is $O(d_vd_k)$; this is bounded in sequence length but is not automatically cheaper than a Transformer at small contexts.

For control, train an actor–critic objective with an explicit compute charge,
\[
\max_\pi\;\mathbb E_\pi\!\left[\sum_t\gamma^tr_t-\lambda_C\sum_t
\left(c_0+\sum_kc_kg_{k,t}+c_{\mathrm{branch}}P_t+c_{\mathrm{verify}}n_{\mathrm{verify},t}\right)\right].
\]
For supervised algorithmic tasks, replace return by task loss and retain the same measured compute penalty. Compare parameter-matched dense Transformer blocks, FFN-only blocks, GRU/LSTM, DeltaNet, and a full GDADB ablation suite. Report return/accuracy, compute per step, average active depth, number of verification checks, memory bytes, and performance after controlled shifts. A high final score without lower measured compute is not evidence for adaptive compute.

### C.2 Small, high-signal benchmark plan

| Benchmark | Exact pilot task | Primary signal / budget target |
|---|---|---|
| **Vectorized switching-rule POMDP (new, deterministic generator)** | At each step draw $x_t\sim\mathcal N(0,I_{16})$. Each seeded regime has a $4\times16$ matrix with entries $\mathcal N(0,1/16)$; regimes cycle in a seeded random order every 512 steps. Reveal a cue on 1 in 4 steps; it names the current regime with probability 0.8, otherwise names one of the other three uniformly. After action $a_t$, draw reward $r_t\sim\mathrm{Bernoulli}(\sigma(w_{m_t,a_t}^{\top}x_t))$. Train 200k transitions; evaluate 50k held-out transitions across 3 seeds. | Regret in the first 64 steps after a switch, cumulative reward, and updates needed to recover. Vectorize 32 environments; this is the primary sub-20-minute T4 target. |
| **Associative key–value recall (new, controlled reasoning)** | Generate sequences with 32 possible keys and 32 values; train on 32–64 key/value writes followed by one query; test at length 128 and 256 with fresh random mappings. Score exact retrieved value. | Separates fast associative state from static FFN and dense-attention context. Use 20k training sequences and one held-out length sweep; log token/second and memory bytes. |
| **MinAtar Breakout or Freeway** | One 10×10 game, partial observation from the current frame and no frame stack in the memory ablation; compare the recurrent block to its parameter-matched feedforward/Transformer controls. | Use 250k transitions for a time-boxed smoke run, then 1M only if the measured T4 runtime stays below 20 minutes. MinAtar was designed as a lower-cost behavioral RL testbed [18]. |
| **BabyAI GoToLocal** | Grounded instruction following with partial local grid observations; train on the standard level and evaluate held-out layouts/instruction variants. | Success rate, steps, and compute per episode. BabyAI was designed to measure instruction-following sample efficiency [19]. |
| **Craftax-Classic (optional scale-up)** | One JAX PPO run with the GDADB recurrent policy, fixed seed, and a 1–2M interaction cap; report compilation separately. | Long-horizon memory/control check. The paper reports a billion-interaction PPO run in about 51 minutes on one GPU, but that is not a T4 timing guarantee [20]. |

Use the synthetic POMDP and recall task to test mechanisms quickly, then one MinAtar/BabyAI task for an external environment check. Include three fixed seeds for the pilot, no broad search, and a strict 20-minute wall-clock cap per benchmark run; if the environment or JAX compile exceeds it, report the observed time and reduce the interaction cap before drawing any speed conclusion. Kaggle's current notebook documentation lists T4×2 as an available accelerator option; pin the experiment to one T4 device and do not use the second GPU. Availability and quotas can change [21].

## Single-T4 Feasibility Matrix

Scores are planning judgments, not empirical measurements. Novelty ranks the proposed integration, not the individual known components. The two ease columns separate the static project baselines from the strongest domain-specific baselines.

| Track | Scientific novelty | Ease vs static project baseline | Ease vs domain benchmark baselines | One-T4 budget rank | Estimated budget | Main risk |
|---|---:|---:|---:|---:|---|---|
| **A — FastDendroStream** | 4/5 | 4/5 | 2/5 | 2 | Low; one compact prequential pass over streams up to about 0.6M rows; 20-minute target must be profiled | May not beat Adaptive Random Forest; no single benchmark exposes every drift type. |
| **B — Costed-Query DendroLCA** | 4/5 | 3/5 | 3/5 | 1 | Very low; small tabular/AFA datasets and shallow query horizons | Synthetic costs or poor calibration can manufacture a favorable accuracy-cost curve. |
| **C — GDADB** | 5/5 | 2/5 | 2/5 | 3 | Low for synthetic tasks; low-to-medium for MinAtar/BabyAI/Craftax pilots | RL variance, optimization confounds, and routing overhead can erase compute savings. |

**Priority:** run Track A first. INSECTS Abrupt-Imbalanced supplies multiple reported shift points and class imbalance; Electricity gives a familiar independent stream. Keep the causal order, emit-before-label protocol, and online tree baselines fixed. If FastDendroStream improves post-shift log loss/recovery without a loss of stationary performance or a latency penalty, that is the clearest one-T4 evidence that this project needs a sequential decision track alongside DendroGateNet.

## References

1. Schlag, I., Irie, K., & Schmidhuber, J. (2021). “Linear Transformers Are Secretly Fast Weight Programmers.” ICML. [PMLR](https://proceedings.mlr.press/v139/schlag21a.html).
2. Yang, S. et al. (2024). “Parallelizing Linear Transformers with the Delta Rule over Sequence Length.” NeurIPS. [Paper](https://proceedings.neurips.cc/paper_files/paper/2024/hash/d13a3eae72366e61dfdc7eea82eeb685-Abstract-Conference.html).
3. Behrouz, A., Zhong, P., & Mirrokni, V. (2025). “Titans: Learning to Memorize at Test Time.” NeurIPS. [arXiv:2501.00663](https://arxiv.org/abs/2501.00663).
4. Yi, T.-M., Huang, Y., Simon, M. I., & Doyle, J. (2000). “Robust Perfect Adaptation in Bacterial Chemotaxis through Integral Feedback Control.” PNAS. [doi:10.1073/pnas.97.9.4649](https://doi.org/10.1073/pnas.97.9.4649).
5. Freund, Y., & Schapire, R. E. (1997). “A Decision-Theoretic Generalization of On-Line Learning and an Application to Boosting.” JCSS. [doi:10.1006/jcss.1997.1504](https://doi.org/10.1006/jcss.1997.1504); Kelly, J. L. (1956). “A New Interpretation of Information Rate.” [doi:10.1002/j.1538-7305.1956.tb03809.x](https://doi.org/10.1002/j.1538-7305.1956.tb03809.x).
6. Waikato MOA. [Public stream dataset catalogue](https://moa.cms.waikato.ac.nz/datasets/).
7. Souza, V. M. A. et al. (2020). “Challenges in Benchmarking Stream Learning Algorithms with Real-World Data.” *Data Mining and Knowledge Discovery*. [arXiv:2005.00113](https://arxiv.org/abs/2005.00113); [USP Data Stream Repository](https://sites.google.com/view/uspdsprepository).
8. Cerqueira, V. et al. (2022). “Unsupervised Concept Drift Detection.” *Machine Learning*. [Paper](https://doi.org/10.1007/s10994-022-06188-7).
9. Blackard, J. A. (1998). Forest CoverType. UCI Machine Learning Repository. [Dataset](https://archive.ics.uci.edu/dataset/31/covertype).
10. Sims, C. A. (2003). “Implications of Rational Inattention.” *Journal of Monetary Economics*. [doi:10.1016/S0304-3932(03)00029-1](https://doi.org/10.1016/S0304-3932(03)00029-1).
11. Matějka, F., & McKay, A. (2015). “Rational Inattention to Discrete Choices: A New Foundation for the Multinomial Logit Model.” *American Economic Review*. [doi:10.1257/aer.20130047](https://doi.org/10.1257/aer.20130047).
12. Ortega, P. A. et al. (2015). “Information-Theoretic Bounded Rationality.” [arXiv:1512.06789](https://arxiv.org/abs/1512.06789).
13. Usher, M., & McClelland, J. L. (2001). “The Time Course of Perceptual Choice: The Leaky, Competing Accumulator Model.” *Psychological Review*. [PubMed](https://pubmed.ncbi.nlm.nih.gov/11488378/).
14. Wald, A. (1945). “Sequential Tests of Statistical Hypotheses.” *Annals of Mathematical Statistics*. [doi:10.1214/aoms/1177731118](https://doi.org/10.1214/aoms/1177731118).
15. Schütz, V. et al. (2025). “AFABench: A Generic Framework for Benchmarking Active Feature Acquisition.” [arXiv:2508.14734](https://arxiv.org/abs/2508.14734); [benchmark code](https://github.com/Linusaronsson/AFA-Benchmark).
16. Ji, S., & Carin, L. (2007). “Cost-Sensitive Feature Acquisition and Classification.” *Pattern Recognition, 40*(5), 1474–1485. [doi:10.1016/j.patcog.2006.11.008](https://doi.org/10.1016/j.patcog.2006.11.008).
17. Hopfield, J. J. (1974). “Kinetic Proofreading: A New Mechanism for Reducing Errors in Biosynthetic Processes Requiring High Specificity.” PNAS. [doi:10.1073/pnas.71.10.4135](https://doi.org/10.1073/pnas.71.10.4135).
18. Young, K., & Tian, T. (2019). “MinAtar: An Atari-Inspired Testbed for Thorough and Reproducible Reinforcement Learning Experiments.” [arXiv:1903.03176](https://arxiv.org/abs/1903.03176).
19. Hui, D. Y.-T. et al. (2020). “BabyAI 1.1.” [arXiv:2007.12770](https://arxiv.org/abs/2007.12770).
20. Matthews, M. et al. (2024). “Craftax: A Lightning-Fast Benchmark for Open-Ended Reinforcement Learning.” ICML. [arXiv:2402.16801](https://arxiv.org/abs/2402.16801).
21. Kaggle. [Notebook documentation](https://www.kaggle.com/docs/notebooks); [T4 availability announcement](https://www.kaggle.com/discussions/product-announcements/735239).
22. Rubachev, I. et al. (2025). “TabRED: Analyzing Pitfalls and Filling the Gaps in Tabular Deep Learning Benchmarks.” ICLR. [Paper](https://openreview.net/pdf/ad23977de2a4f6ec3e8d6837ed58d29c4ab4b55e.pdf).
