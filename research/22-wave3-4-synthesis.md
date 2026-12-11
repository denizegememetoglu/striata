# Wave 3 & 4 Synthesis: Audit Fixes, Unified Operators, and Silicon-Inspired Decision Primitives

This document synthesizes the nine deep-dive research and audit notes from **Wave 3** (`13`–`17`, tabular gaps, unified math, beyond-tabular tracks, publication protocol) and **Wave 4** (`18`–`21`, computer architecture, hardware caches, logic/RAM networks, speculative execution, and coding theory) into a concrete engineering roadmap for **DendroGateNet v0.4** and beyond.

---

## 1. Non-Negotiable Fixes Caught in the v0.3 Audit ([Note 13](13-v03-ruthless-audit.md))

Before adding new mechanisms, five concrete flaws in shipped `v0.3` must be fixed:

1. **Coherent non-convex gate optimization (MCP / sparsity):**
   - *Flaw in v0.3:* `g_global` is updated by AdamW followed by a scalar Euclidean MCP prox, initialized at `0.75` (too close to the flat point $\gamma\lambda = 0.84$, leaving only $10.7\%$ of the shrinkage slope; cosine $\sum\eta_t$ is far below the $31.3$ needed to zero a noise column, and Adam moments revive exact zeros).
   - *Fix for v0.4:* Separate `g_global` from AdamW and optimize it with **true proximal-SGD** (or metric-consistent diagonal prox / calibrated group-IHT) with $\lambda,\gamma$ and initialization calibrated so zero-gradient distractors reliably collapse to exact $0$ inside the training budget; log per-epoch zero counts and zero-to-nonzero transitions.
2. **Eliminate conditional-gate distractor bypass:**
   - *Flaw in v0.3:* `ctx_in(x_unmasked)` reads raw features *before* `g_global` suppresses distractors ($50{,}723$ parameters on `Bioresponse` alone).
   - *Fix for v0.4:* Either disable `g_cond` (`g_cond=1`) by default or feed `ctx_in` strictly from globally masked / hard-selected features only.
3. **Honest exact-incidence tree head or cleaner residual head:**
   - *Flaw in v0.3:* `_DTSemNetResidualHead` used trainable `Linear(64, 32)` + softmax with mismatched $J=L=32$ instead of fixed binary tree incidence matrices $(\delta^\top, \delta^\perp)$ with $J=31, L=32$.
   - *Fix for v0.4:* Either implement exact fixed-incidence DTSemNet ($J=31, L=32$ fixed buffers) or replace it with a genuinely distinct, mathematically justified residual head (e.g., **Kernel Residual Flow / KRF** or **Confidence-Gated OOF Statistical Corrector**).
4. **Adaptive capacity sizing from inner-train $(N_{\text{train}}, d_{\text{eff}})$:**
   - *Flaw in v0.3:* Fixed $M=16, H=256, L=3$ yields $1.25\text{M}$ params for $1{,}945$ rows on `Bioresponse` ($644$ params/row) and $690\text{k}$ params for 7-feature `electricity`.
   - *Fix for v0.4:* Select compact $(M, H, L)$ tiers deterministically from inner-training shape $(N_{\text{train}}, d_{\text{eff}})$ only (never outer test fold), paired with stronger dropout/weight-decay on small-$N$ or wide-$d$ regimes.
5. **Preprocessor & benchmark hygiene:**
   - Tie-aware empirical midranks $u(x)=\{\#(X<x)+0.5\#(X=x)\}/n$ instead of repeated knots in `np.interp`.
   - Explicit `"__MISSING__"` sentinel for categorical NaNs (do not mode-impute missingness away) and `keep_empty_features=True`.
   - Log exact post-OHE `d_cont`, `d_bin`, and total `d_eff` per fold.

---

## 2. Highest-Leverage Mathematical Upgrades for Tabular v0.4 ([Notes 14, 15, 18, 20](14-cracking-gbdt-strongholds.md))

| Mechanism | Source | Core Equation | Why It Targets Remaining GBDT Strongholds |
|---|---|---|---|
| **Target-Aware `PLE_t` + PLR** | [Note 14](14-cracking-gbdt-strongholds.md) | Fold-fitted shallow 1D decision-tree cutpoints $b_{j,1}<\dots<b_{j,T}$ per continuous column, fused with RankGauss + periodic embeddings | Fixes the uniform-quantile blindness of `v0.2.1/v0.3` on sharp threshold landscapes (`house_16H`, `california`, `Higgs`, `jannis`) without data leakage (fitted strictly inside inner train). |
| **Shrunk Native Categorical Embeddings + Out-of-Fold Target Stats** | [Note 14](14-cracking-gbdt-strongholds.md) | Empirical-Bayes smoothed OOF target encoding $\hat\mu_c = \frac{n_c\bar y_c + m\bar y}{n_c + m}$ plus compact learned embeddings | Replaces 32-level OHE truncation on mixed/high-cardinality tables (`albert`, `road-safety`, `covertype`). |
| **Kernel Residual Flow (`KRF`)** | [Note 15](15-unified-core-decision-operators.md) | $a_\beta(x)=\operatorname{softmax}(\beta Z\psi(x))$, $C_{t+1}=C_t+\eta A^\top(Y-AC_t)$, $f_T(x)=a_\beta(x)^\top C_T$ | Unifies GBDT functional residual boosting with Modern Hopfield / TabR retrieval into a single globally convergent convex operator with exact tree, Hopfield, and bilinear limits. |
| **Residual `TabTAGE` + Confidence-Gated OOF Corrector** | [Note 18](18-cpu-branch-predictors-tage-perceptron.md) | $s_{\text{final}}(x)=s_T(x)+\sigma\big((\tau-|s_T(x)|)/T\big)\,r_{\text{OOF}}(x)$ | Mirrors Seznec's TAGE-SC-L silicon branch predictor: a sparse tagged/oblivious hierarchy handles sharp rule paths, while a calibrated OOF corrector only intervenes when the primary margin $|s_T(x)|<\tau$. |
| **Differentiable Oblivious LUT / Quantile-Bit DLGN** | [Note 20](20-sketches-bloom-logic-ram-nets.md) | $p(a\mid u)=\prod_{j=1}^n u_j^{a_j}(1-u_j)^{1-a_j}$, $\tilde M_{c,r}(u)=\sum_a p(a\mid u)v_{c,r,a}$ | Establishes exact address-to-output equivalence between CatBoost depth-$L$ oblivious trees, WiSARD RAM discriminators, and differentiable LUT heads. |

---

## 3. Systems, Silicon, and Beyond-Tabular Primitives (Tracks A–C, [Notes 16, 19, 21](16-beyond-static-tabular-decisions.md))

When moving beyond static single-row tables, Waves 3 & 4 converge on a clean **silicon-inspired decision hierarchy**:

- **Track A — `FastDendroStream` (First Post-Tabular Pilot, [Note 16](16-beyond-static-tabular-decisions.md)):**
  - Frozen `DendroGateNet` slow stem $\theta_0$ + chemotaxis-style integral logit bias $b_t$ + DeltaNet/Titans fast associative memory $M_t$ + fixed-share fractional Kelly/Hedge expert pooling, governed by strict emit-before-label prequential order and Page-Hinkley/ADWIN drift alarms.
  - Pair with **utility-aware slot eviction** ([Note 19](19-cache-hierarchy-tlb-virtual-memory.md)): overwrite fast-memory slot iff $J_{\text{new}} > \min_i J_i + \lambda_{\text{write}}$ (S3-FIFO/ARC anti-thrashing).
  - *Pilot benchmark:* **INSECTS Abrupt-Imbalanced** (5 known shift points) + **Electricity** (chronological stream, never shuffled).
- **Track B — `Costed-Query DendroLCA` + Risk-Certified AMAT Cache ([Notes 16, 19](19-cache-hierarchy-tlb-virtual-memory.md)):**
  - Jointly prices feature acquisition $c_j$, deliberation step $c_{\text{step}}$, and abstention $C_\perp$ under a single KL-regularized bounded-rationality policy.
  - Maps onto a 3-tier L1/L2/L3 cache hierarchy minimizing AMAT $C(x)=c_1+(1-h_1)[c_2+(1-h_2)c_3]$ with Binomial-UCB certified fast-path hits.
- **Track C — `GDADB` + Speculative Rollback + Device-Profiled GPU Compaction ([Notes 16, 21](21-speculative-ooo-scheduling-ecc.md)):**
  - Bounded fast associative state + surprise-gated residual depth + sparse dendritic-bilinear head + kinetic-proofreading verifier.
  - Exact speculative sampling ($\mathbb E[T_{\text{exact}}] = t_d + t_v + \operatorname{TV}(P_x,Q_x)t_r$) and explicit device-specific GPU compaction break-even ($T_{h,\text{early}} < T_{h,\text{full}}$) — acknowledging that masked early exits without physical row compaction save zero dense-GEMM wall time.
  - **ECOC + Sparse LDPC-BP** ([Note 21](21-speculative-ooo-scheduling-ecc.md)) for redundant-branch fault tolerance ($t_{\max}=\lfloor(d_{\min}-1)/2\rfloor$) and sparse parity-check field denoising.

---

## 4. Publication-Grade Evaluation Bar ([Note 17](17-paper-positioning-and-protocol.md))

- **Audit benchmark hygiene:** `electricity` (time-ordered drift) and `eye_movements` (random-split leakage flagged by TabR/TabReD) must be tagged separately from i.i.d. tabular claims.
- **Primary benchmark (18–25 T4 hours):** **26 TabArena-v0.1 TabPFNv2-compatible classification tasks** (exact OpenML task IDs in [Note 17](17-paper-positioning-and-protocol.md)), official 3 outer folds, no row cap, matched 20-trial HPO, reporting ROC-AUC (binary) / Log-Loss (multiclass), ECE, inference latency, paired 95% bootstrap CIs, and Friedman + Holm-adjusted Wilcoxon tests.
- **Minimum claim bar:** $\ge +0.02$ mean normalized score vs CatBoost/TabM, paired 95% CI strictly above $0$, Holm-adjusted $p < 0.05$, and $\ge 60\%$ task win rate without calibration or latency regression.
