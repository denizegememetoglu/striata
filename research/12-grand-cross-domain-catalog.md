# Grand Cross-Domain Formulation Catalog (11-Agent Synthesis)

This catalog integrates **all 11 research investigations** across Wave 1 (`01`–`04`) and Wave 2 (`05`–`11`), spanning human neuroscience, non-human biology, molecular/chemical circuits, pure algebra/geometry/logic, economics/mechanism design, quantum/wavelet/sparse signal processing, frontier 2025–2027 literature, and a ruthless mathematical audit of our own `DendroGateNet` v0.2.1.

## Complete Research Index

| # | File | Domain | Strongest Concrete Primitive(s) Extracted |
| --- | --- | --- | --- |
| 00 | [00-master-synthesis.md](00-master-synthesis.md) | Wave 1 synthesis | Initial 5-pillar map + `PLE-DendroTropical` -> `DendroGateNet` v0.2.1 |
| 01 | [01-neuro-dynamical-math.md](01-neuro-dynamical-math.md) | Human neuro & dynamical systems | Go/NoGo gating, dendritic `p1*p2`, LCA/DEQ deliberation, chunked DeltaNet/Titans |
| 02 | [02-decision-geometry-math.md](02-decision-geometry-math.md) | Pure math & decision geometry | NTK spectral bias, tropical max-plus/min-plus, low-rank tensor crosses, quantile splines, TabPFN |
| 03 | [03-sota-tabular-decision-survey.md](03-sota-tabular-decision-survey.md) | Empirical SOTA audit | PLE/periodic bases, TabM BatchEnsemble, RealMLP, TabR/ModernNCA, TabPFN v2, TabICL, DNOF |
| 04 | [04-control-physics-optimization.md](04-control-physics-optimization.md) | Physics, control & optimization | Modern Hopfield retrieval, Ortega–Braun KL rationality, LISTA sparse coding, OptNet QP, Hedge OCO |
| 05 | [05-nonhuman-bio-decisions.md](05-nonhuman-bio-decisions.md) | Non-human biology | Fly sparse expansion + k-WTA LSH, immune negative-selection receptor residual, *Physarum* conductance, bee quorum, chemotaxis integral control |
| 06 | [06-biochem-gene-reaction-networks.md](06-biochem-gene-reaction-networks.md) | Molecular & chemical circuits | Log-space kinetic proofreading $\sum \log\sigma(s_j/\tau_j)$, log-space MWC allosteric switch, competitive receptor occupancy (built-in abstain state) |
| 07 | [07-category-algebra-sheaf-logic.md](07-category-algebra-sheaf-logic.md) | Higher algebra, logic & geometry | Generated log-space t-norms $\log T_q$, crisp Boolean rules, support-capped FCA bitset head, typed cellular sheaves, hyperbolic/ultrametric geometry, ICP/IRM |
| 08 | [08-econ-market-social-choice-math.md](08-econ-market-social-choice-math.md) | Economics, markets & social choice | Sims/Matějka–McKay contextual rational-inattention query gate, dual shadow-price routing, Kelly/Bregman/Condorcet pooling, Wald SPRT / Bellman stopping |
| 09 | [09-quantum-wave-signal-geometry.md](09-quantum-wave-signal-geometry.md) | Quantum, wavelets & sparse recovery | Closed-form SCAD/MCP proximal zero-bias gates, Group-IHT, low-rank Born-rule POVM head, Haar dyadic wavelets vs. PLE, AKOrN Kuramoto phase binding |
| 10 | [10-ruthless-critique-and-v03-blueprints.md](10-ruthless-critique-and-v03-blueprints.md) | Adversarial math audit of v0.2.1 | Exact proof of `axis_noise_trap` degree-4 gap, real OpenML runner bugs, 3 pre-registered surgical v0.3 blueprints |
| 11 | [11-frontier-2025-2026-paper-hunt.md](11-frontier-2025-2026-paper-hunt.md) | Verified 2025–2027 paper hunt | 12 newly verified papers: DNOF (AAAI 2027), DTSemNet (JMLR 2026), GOTabPFN & TabICLv2 (ICML 2026), TabSwift, FTFM, InducedTFMs, TabDPT & TANDEM (NeurIPS 2025) |

---

## Cross-Domain Mathematical Unifications (Beyond Human Neuroscience)

When you strip away domain metaphors across all 11 notes, **six deep mathematical equivalences** govern machine decision-making:

### 1. Sharp High-Order Conjunctions Without Tree Branching
- **Biochemistry (`06`)**: Kinetic proofreading cascade $\log A_c(x) = \sum_{j=1}^k \log\sigma(s_{j,c}(x)/\tau_j)$ amplifies discrimination exponentially without product underflow.
- **Many-Valued Logic (`07`)**: Additive-generator log-space t-norms $\log T_q = -\big(\sum_i (-\log p_i)^q\big)^{1/q}$ interpolate smoothly from Product ($q=1$) to Gödel Minimum ($q \to \infty$).
- **Frontier Trees (`11`)**: `DTSemNet` (JMLR 2026) proves exact hard oblique tree path semantics using only `ReLU(a)` and `ReLU(-a)` plus a linear leaf score $L'_\ell(x) = \sum_j (\delta^\top_{j\ell}\operatorname{ReLU}(a_j) + \delta^\bot_{j\ell}\operatorname{ReLU}(-a_j))$.
- **Audit Diagnosis (`10`)**: Proves algebraically why our v0.2.1 order-2 `p1 * p2` trailed HistGBDT on `axis_noise_trap` (`90.92%` vs. `97.50%`): `y = A + B - 2AB + C` requires an explicit **order-4 axis conjunction** (`AB`).

### 2. Zero-Bias + Context-Dependent Feature Selection
- **Sparse Signal Processing (`09`)**: Convex $\ell_1$ gate penalties continuously shrink informative features (explaining why `g_inf` fell to `0.34` at `gate_l1=0.14`). **MCP proximal updates** and **Group-IHT** drive distractors to exact `0` with **zero direct shrinkage** on active features.
- **Economics (`08`) & Frontier Oblique Forests (`11`) & Critique (`10`)**: Our v0.2.1 gate `G_mj = g_j * 2*sigmoid(v_mj)` is **static across rows**. **Sims/Matějka–McKay Rational Inattention**, **DNOF's row-conditioned TopK selector**, and **Blueprint B's low-rank conditional gate** $g_j(x) = \sigma((a_j + A_j^\top V^\top \phi(x))/\tau_g)$ all solve the exact same gap: letting feature relevance depend on context!

### 3. Local Pocket Memory & Rare-Class Boundary Carving
- **Immunology (`05`)**: Negative-selected local receptor banks explicitly delete receptors overlapping normal/self examples while cloning around rare positive pockets.
- **Statistical Physics (`04`) & Empirical SOTA (`03`)**: Continuous Modern Hopfield retrieval $\equiv$ TabR label-aware neighbor attention.
- **Audit Blueprint C (`10`)**: Out-of-fold local residual memory $\ell'(x) = \ell_0(x) + \rho R_c \sum_{i \in \text{TopK}} \alpha_i(x) e_i$ (cross-fitted so rows never retrieve their own label!).
- **Insect Olfaction (`05`)**: Fly sparse random expansion + k-WTA LSH after Go/NoGo gating gives ultra-fast sparse local pocket codes without maintaining an $O(N)$ retrieval bank.

### 4. Representation Geometry for Heterogeneous Columns
- **Signal Processing (`09`) & SOTA (`03`)**: RankGauss $\Phi^{-1}(u_j)$ + PLE handles monotone invariance and Gaussian linearity, while **sparse Haar dyadic detail channels** match exact dyadic tree thresholds; **cellular sheaves (`07`)** handle typed heterogeneous columns without collapsing them into a single uniform Euclidean space; **GOTabPFN (`11`)** handles $d \gg 1000$ via graph-ordered block compression.
- **Audit Bugfix (`10`)**: Binary OHE dummy columns should **NOT** be expanded into 9 PLE channels — only continuous numerical columns should go through RankGauss+PLE, while categoricals/binaries stay compact (cutting wide-$d$ parameter blowup dramatically!), and missingness flags must be preserved *before* imputation!

### 5. Ensemble Aggregation & Resource-Budgeted Routing
- **Economics (`08`)**: Uniform probability averaging (TabM) vs. **log/Bregman opinion pools** vs. **Kelly wealth-weighted** vs. **Condorcet/Borda** robust aggregation; **dual shadow-price routing** $z_{nr} = \mathbf{1}[v_{nr} - \lambda_n c_r - \mu_r > 0]$ replaces hacky MoE load-balancing penalties.
- **Biochemistry (`06`)**: Competitive receptor occupancy $\theta_i = \frac{x_i/K_i}{1 + \sum_j x_j/K_j}$ naturally introduces a normalized **empty/abstain state** $\theta_\emptyset = \frac{1}{1 + \sum_j x_j/K_j}$.

### 6. Adaptive Compute & Sequential State (Strictly Non-IID Regime)
- **Frontier (`11`) + Neuro (`01`) + Econ (`08`) + Non-Human Bio (`05`)**: `TabSwift` per-row exit heads, calibrated Usher–McClelland LCA, honeybee stop-signal quorum, Wald SPRT / Bellman VoI stopping, bacterial chemotaxis integral-feedback drift adaptation, and chunked `DeltaNet`/`Titans` fast weights. **Rule:** evaluate strictly on mixed-difficulty (risk-coverage / FLOPs) or genuinely sequential/shifting-regime tasks, never blindly on shuffled IID rows.

---

## Strict Pre-Registered Engineering Sequence (After Kaggle OpenML Results Land)

1. **Fix 3 Real Bugs in `DendroGateNetTorch` + OpenML Runner (from Audit `10`):**
   - Separate continuous vs. binary/categorical channels so binary OHE dummies don't explode by $9\times$ in PLE.
   - Preserve NaN missingness flags *before* median imputation.
   - Stratify the internal early-stopping validation split (prevents missing rare classes on imbalanced OpenML tables).
2. **Test Surgical Upgrade #1 — Non-Convex Zero-Bias Gate (`MCP prox` / `Group-IHT`, from `09`) vs. Convex $\ell_1$.**
3. **Test Surgical Upgrade #2 — Exact Sharp Conjunction Core (compare `Blueprint A` Order-4 Axis DNF vs. `DTSemNet` ReLU-pair exact tree head vs. log-space Kinetic Proofreading $\sum \log\sigma$, from `06`, `10`, `11`).**
4. **Test Surgical Upgrade #3 — Low-Rank Row-Conditional Feature Gate (`Blueprint B` / DNOF / Rational Inattention, from `08`, `10`, `11`) on conditional-relevance + OpenML benchmarks.**
5. **Test Surgical Upgrade #4 — Out-of-Fold Local Residual Memory (`Blueprint C` / Hopfield-TabR / Negative-Selected Receptors, from `04`, `05`, `10`) on rare-pocket & OpenML residual errors.**
6. **Expand Synthetic Suite (from `10`)**: Add 10-seed paired CIs, conditional-relevance, correlated proxies, wide-$d$ ($d=1000$), heavy-tailed non-Gaussian marginals, and 1:100 imbalance.
