# Master Synthesis: Cross-Disciplinary Mathematical Formulations for Decision-Making

This document synthesizes four independent research investigations across neuroscience & dynamical systems, pure mathematics & decision geometry, empirical tabular/sequence SOTA, and statistical physics/control/optimization:

1. [01-neuro-dynamical-math.md](01-neuro-dynamical-math.md) — LCA / DEQ deliberation, predictive coding vs. GBDT, dendritic conjunctions, Go/NoGo gating, DeltaNet / TTT / Titans fast weights.
2. [02-decision-geometry-math.md](02-decision-geometry-math.md) — NTK spectral bias, tropical (max-plus / min-plus) decision geometry, low-rank tensor/conjunction algebras, Fisher/Wasserstein geometry, splines/KAN, amortized Bayes (TabPFN).
3. [03-sota-tabular-decision-survey.md](03-sota-tabular-decision-survey.md) — Empirical reality check across Grinsztajn (45) and TabArena (51): PLE/periodic embeddings, TabM, RealMLP, TabR/ModernNCA, TabPFN v2, TabICL, JEPA, and overhyped dead ends.
4. [04-control-physics-optimization.md](04-control-physics-optimization.md) — Modern Hopfield / Ising-Potts / Langevin energy deliberation, Ortega–Braun bounded rationality, POMDP/Active Inference, OptNet implicit QP layers, LISTA sparse coding, Hedge / OCO min-max ensembles.

---

## 1. The Core Convergence: Why Trees Still Win — and What Actually Closes the Gap

All four angles converged independently on **five mathematical failure modes** of standard dense neural nets / transformers — and crucially, all five have **dense-matmul, GPU-friendly solutions** on current hardware:

| Failure Mode of Vanilla MLPs / Transformers | What RF / GBDT Buys Automatically | Cross-Disciplinary Mathematical Remedy | GPU Compilation Path |
| --- | --- | --- | --- |
| **1. Scale & spectral bias** (smooth low-frequency fit first, sensitive to monotone warps) | Exact invariance to strictly increasing feature transforms + instant sharp step splits | Empirical quantile/rank maps + **Piecewise Linear Embeddings (PLE)** or periodic scalar bases (Swarms 2 & 3) | $O(BdM)$ basis evaluation + batched GEMM |
| **2. Distractor mixing** (irrelevant columns inject variance into every dense neuron) | Greedy split selection completely ignores useless columns | **Basal Ganglia Go/NoGo sparse gate** ($\ell_1 / L_0$-relaxed) or **LISTA sparse-coding unrolling** (Swarms 1, 2, 4) | Elementwise mask / soft-thresholding + GEMMs |
| **3. Logical conjunctions (`AND` / oblique regions)** | Depth-$k$ tree path naturally forms exact conjunctions (at the cost of jagged oblique boundaries) | **Dendritic sigmoid-product conjunctions** $\prod_i \sigma((u_i^\top \tilde{x}-t_i)/\tau)$ and **Sparse Tropical Rational Margins** $\operatorname{smax}_\tau - \operatorname{smax}_\tau$ (Swarms 1 & 2) | 100% dense GEMMs + elementwise products / log-sum-exp, zero branching |
| **4. Variance & local boundary sharpness** | Bagging/boosting over hundreds of local constant leaves | **TabM rank-1 BatchEnsemble** modulation + **Modern Hopfield / TabR label-aware neighbor retrieval** (Swarms 3 & 4) | Shared-trunk batched GEMM + tiled similarity GEMM |
| **5. Static single-pass inference & frozen weights** | Fixed path per tree (trees fail here too!) | **Calibrated LCA / energy deliberation**, **Ortega–Braun KL cost**, **chunked DeltaNet/Titans fast weights**, **JEPA latent outcome energy** (Swarms 1, 3, 4) | Fixed/bucketed loops & chunked dual-form GEMMs |

### Deep Unifications Discovered Across Fields

1. **TabR / ModernNCA $\leftrightarrow$ Modern Hopfield Associative Memory:** Label-informed local neighborhood retrieval in a learned metric space (Swarm 3) is mathematically the same mechanism as continuous Modern Hopfield energy descent $q \leftarrow M\operatorname{softmax}(\beta M^\top q)$ (Swarm 4). Attention across *columns* mixes distractors; attention across *stored exemplars/prototypes* buys tree-like local sharpness!
2. **Dendritic AND-Gates $\leftrightarrow$ Low-Rank Tensor Conjunctions $\leftrightarrow$ Min-Plus Tropical Algebra:** What Swarm 1 derived from pyramidal neuron dendritic spikes ($\prod_i \sigma((x_i-a_i)/\tau)$) and what Swarm 2 derived from CP tensor factorization and min-plus tropical geometry ($\min_i(u_i^\top x + c_i)$) are dual relaxations of the exact same primitive: **branch-free, oblique depth-$k$ conjunctions**. This directly explains why our v0.1 `SG-LCA` beat RF/HistGBDT on `oblique_xor_noise` (78.5%) and `variable_difficulty_3c` (97.7%), yet lost to HistGBDT on `axis_noise_trap` (79.0% vs. 97.5%): v0.1 had only one gating layer and could not form clean depth-2 conjunctions.
3. **Predictive Coding $\leftrightarrow$ GBDT Residual Boosting $\leftrightarrow$ Proximal/LISTA Unrolling:** All three are error-driven iterative refinement, but with an important distinction (Swarm 1): GBDT descends loss in *function space* via greedy data-dependent partitions, whereas predictive coding and LISTA descend an *energy* in latent state space. Unifying them requires explicit precision weighting and non-smooth proximal shrinkage, not naive residual skips.
4. **Ortega–Braun Thermodynamics $\leftrightarrow$ Hedge/OCO $\leftrightarrow$ Calibrated Early Exit:** Bounded-rationality KL regularization $\max_q \mathbb{E}_q[U] - \tau D_{\mathrm{KL}}(q \| q_0)$ gives a principled way to price deliberation steps, abstention, and distributionally robust expert mixtures.

---

## 2. Critical Regime Split (Dead Ends to Avoid)

Swarm 3's empirical audit gives two hard guardrails for `neuro-decision`:

1. **Do NOT bolt recurrence, JEPA, test-time weight updates, or Langevin loops onto static IID tabular rows without a measured compute-accuracy win.** Those primitives earn their keep on *sequential, grouped, partially observable, or mixed-difficulty* decisions — not shuffled single-row tables.
2. **Do NOT assume "differentiable tree" or "Transformer" badges beat GBDT.** NODE and TabNet underperformed on independent large benchmarks; the empirically proven tabular neural levers are **PLE/periodic numerical bases + strong regularization/gating + parameter-efficient ensembling (TabM) + local retrieval (TabR) + synthetic-prior ICL (TabPFN v2 / TabICL for small $N$)**.

---

## 3. Prioritized Experimental Roadmap for `neuro-decision`

Ordered strictly by expected signal-to-noise ratio and low compute budget (runnable on CPU for synthetic stress tests and free Kaggle T4/P100 GPUs for the 45-dataset Grinsztajn / 51-dataset TabArena suites):

### Stage 1 (v0.2 — High-Priority Tabular Challenger): `PLE-DendroTropical`
Directly fixes the exact failure mode of v0.1 `SG-LCA` on `axis_noise_trap` by combining the top-ranked formulas from Swarms 1, 2, and 3:

1. **Front-end (Monotone invariance + spectral bias fix):** Empirical quantile transform + Piecewise Linear Embedding $\phi(x)$.
2. **Inhibitory Support Gate (Distractor defense + DNOF diversity):** Global annealed Go/NoGo feature mask $g = \sigma(w_g / \tau_g)$ with $\ell_1$ penalty combined with DNOF-inspired member-specific diverse feature gates $d_m \in (0, 2)^d$, $\tilde{z}^{(m)} = (g \odot d_m) \odot \phi(x)$.
3. **Conjunction + Oblique Polyhedral Core:** Combine low-rank dendritic conjunction channels and a sparse tropical rational margin:
   $$F(x) = \underbrace{\sum_{r=1}^{R} \alpha_r \prod_{i=1}^{k} \sigma\!\left(\frac{u_{ir}^\top \tilde{z} - t_{ir}}{\tau}\right)}_{\text{low-rank oblique/axis conjunctions}} + \underbrace{\tau \log \sum_{a=1}^{K_+} e^{(w_a^+{}^\top \tilde{z} + b_a^+)/\tau} - \tau \log \sum_{b=1}^{K_-} e^{(w_b^-{}^\top \tilde{z} + b_b^-)/\tau}}_{\text{sparse tropical rational margin}}$$
4. **Variance Control:** TabM-style rank-1 BatchEnsemble modulation across $M \in \{8, 16\}$ parallel heads.

**Success criterion:** Beat or match `HistGBDT` on `axis_noise_trap` while retaining v0.1 wins on `oblique_xor_noise` and `variable_difficulty_3c`, then benchmark on the 45 Grinsztajn OpenML datasets against `XGBoost`, `CatBoost`, `LightGBM`, `RandomForest`, `RealMLP`, and `TabM`.

### Stage 2 (v0.3 — Nonparametric-Parametric Local Sharpness): `Hopfield-TabR Head`
Attach a bounded Modern Hopfield / TabR label-aware prototype retrieval residual over the gated representation $\tilde{z}$:
$$q = P\tilde{z}, \qquad p = \operatorname{softmax}(\beta M^\top q), \qquad \Delta y = V_{\text{label}} p$$
Test whether local exemplar retrieval rescues rare irregular pockets where global parametric rules underfit.

### Stage 3 (v0.4 — Calibrated Deliberation & Selective Decisions): `Calibrated SG-LCA + Ortega–Braun Abstention`
Attach Usher–McClelland LCA dynamics with **held-out calibrated** stopping thresholds and an explicit abstain/deliberate cost $\tau D_{\mathrm{KL}}(q \| q_0)$. Evaluate strictly via **risk-coverage curves** and **accuracy vs. measured step/FLOP budgets** on mixed-difficulty tasks.

### Stage 4 (v0.5 — Sequential, Shifting-Regime & Action-Conditioned Decisions): `Chunked DeltaNet + Sparse Belief Energy`
Move beyond static IID tables to event-stream / regime-shift / partial-observability decision benchmarks:
- **Chunked DeltaNet / Titans fast weights** $M' = \rho M + \eta (V - MK)K^\top$ for per-entity or per-regime online adaptation (strictly prequential evaluation, zero label leakage).
- **Sparse belief-state energy deliberator** (`LISTA` sparse innovation + compact belief filter + JEPA-style latent outcome energy) for sequential control under nuisance observations.
