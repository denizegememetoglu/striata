# Comprehensive Pre-Cleanup & v0.5 Architecture Review (`neuro-decision`)

- **Author:** Deniz Ege Memetoğlu (`denizegememetoglu@gmail.com`)
- **Scope:** Read-only full-project audit of `neuro-decision` (commit `1955371`) covering v0.2.1–v0.4 Kaggle results, the 8-arm LOO causal ablation, core preprocessing/model code, benchmark scripts, notebook builders, tests, and packaging — prior to repo cleanup, `v0.5` implementation, and the Kaggle Run 4 fair boss-fight benchmark.
- **Overall Verdict:** **REAL BREAKTHROUGH SIGNAL, NOT YET PUBLICATION-SAFE.** `v0.4` genuinely crossed parity with strong GBDTs on pure-numerical tabular regimes (Suite 337) and fixed every `v0.3` engineering defect. However, the headline "#1 overall across all 23 tasks" claim will NOT survive a hostile NeurIPS/ICLR reviewer until four confounds are eliminated: (1) double-counting `covertype` accounts for **>100%** of the mean accuracy lead over CatBoost, (2) Suite 334 GBDTs were handicapped by `OHE(max_categories=32)` and uncalibrated fixed iterations, (3) there is no **Vanilla `TabM-mini`** baseline to isolate our novel gain over Gorishniy et al. (ICLR 2025), and (4) the `v0.4` LOO ablation proves `Dendritic AND` is dead weight — making the name `DendroGateNet` scientifically inaccurate for `v0.5`.

---

## 1. Brutal Scientific Reality Check on v0.4's `#1` Claim

### 1.1 What Is Genuinely Rock-Solid Right Now

Even under the harshest scrutiny, five empirical findings from Kaggle Runs 1–3 and the 8-arm LOO ablation are **real, reproducible, and non-trivial**:

1. **Pure-Numerical Competitiveness With Zero Categorical Advantage (Suite 337):**
   - Suite 337 has **zero categorical columns** (`cat_cols == []`), so `TargetAwareTypedPreprocessor`'s OOF target encoding and log-frequency features do nothing there.
   - Yet across the **14 Clean Suite 337 tasks** (excluding TabReD/TabM-flagged `electricity` and `eye_movements`), `v0.4` beats or ties CatBoost on **9 of 14 tasks (`6W / 3T / 5L`, mean $\Delta = +0.20\%$)** despite training on **15% fewer rows** (`85%` inner train vs. `100%` outer train for CatBoost):
     - Clear wins: `covertype (337)` (`+4.67%`), `heloc` (`+0.89%`), `default-credit (337)` (`+0.82%`), `credit` (`+0.41%`), `jannis` (`+0.25%`), `Diabetes130US` (`+0.23%`).
     - Ties / parity on former neural graveyards: `Higgs` (`+0.08%`, up from `-5.60%` in v0.2.1!), `house_16H` (`+0.04%`, up from `-2.85%`), `MiniBooNE` (`+0.00%`, up from `-0.55%`).
2. **Real, Verified Exact-Zero Prox-SGD MCP Sparsity (Not Cosmetic):**
   - Unlike `v0.3` (where AdamW momentum kept noise gates stuck at `0.74–0.84`), `v0.4`'s AdamW-free Euclidean Proximal-SGD MCP gate drove **exact zeros** on both synthetic stress tests (`23/34` on `axis_noise_trap`, `15/29` on `oblique_xor_noise`, `15/25` on `variable_difficulty_3c`, `16/29` on `monotone_warped_rules`) and real mixed/redundant tables (`123.7/175` on `covertype (334)`, `21.7/35` on `compas`, `5.0/41` on `road-safety`, `4.0/26` on `pol`).
   - Crucially, the LOO ablation proved MCP is **causally helpful on real tables too**, not just synthetics: removing `- MCP Gate` hurt **5 of 6 non-Bioresponse real archetypes** (`covertype -0.67%`, `jannis -0.33%`, `Higgs -0.29%`, `albert -0.25%`, `california -0.17%`; mean `-0.29%`, `0` wins for removal) AND collapsed synthetic accuracy by **`-3.85%`** (`4H / 0T / 0W`).
3. **Complete Elimination of `v0.3`'s Noisy-Table Overfitting Catastrophe:**
   - Moving early stopping from `min_early_epoch = 35` to `0`, reducing PLR init from `0.50` to `0.08`, cutting unmasked `ctx_in`, and introducing inner-train adaptive capacity tiers turned every `v0.3` crash (`credit -6.46%`, `default-credit -6.70%`, `heloc -6.68%`, `albert -6.57%`) into `#1` or parity results (`+0.41%`, `+0.82%`, `+0.89%`, `-0.22%`).
4. **Geometric / Oblique Stronghold Dominance (`covertype` + `oblique_xor_noise`):**
   - `covertype (337)` (`85.29%` vs. CatBoost `80.62%`, RF `83.15%`, LightGBM `81.20%`) and `covertype (334)` (`89.32%` vs. CatBoost `83.95%`, RF `85.92%`, LightGBM `84.40%`) represent massive `+2.1%` to `+5.4%` margins over every tree ensemble on a canonical geometric table, mirrored by `oblique_xor_noise` (`89.67%` vs. CatBoost `79.00%`).
5. **Clean LOO Verification of `PLE_t` and `KRF` Zero-Regression Behavior:**
   - Neither `PLE_t` (`4H / 3T / 0W` real, `-0.13%`) nor `KRF` (`2H / 5T / 0W` real, `-0.09%`, ~0.2s cost) regressed a single real dataset in the 7-archetype ablation.

---

### 1.2 What a Hostile Reviewer Will Immediately Attack (and They Would Be Right)

| # | Attack Vector | Exact Quantitative / Code Evidence | Severity |
| --- | --- | --- | --- |
| **1** | **Double-counted `covertype` drives >100% of the mean accuracy lead** | `v0.4` leads CatBoost by `+0.19%` on All-23 (sum `+4.37%`) and `+0.50%` on Clean-19 (sum `+9.50%`). **One single source dataset (`covertype`) is counted twice**: `covertype (334)` (`+5.37%`) + `covertype (337)` (`+4.67%`) = **`+10.04%`**. Excluding `covertype`, `v0.4`'s mean $\Delta$ vs. CatBoost is **`-0.27%`** on the other 21 tasks and **`-0.03%`** on the other 17 Clean tasks (sum `-0.45%`, dragged by `Bioresponse -2.80%`; `+0.15%` excluding both `covertype` and `Bioresponse`). Clustering duplicate views (`covertype`, `default-credit`) into **17 unique Clean sources** yields **`8W / 3T / 6L`** — strong parity/slight edge, NOT a dominant sweep. | **CRITICAL** |
| **2** | **Suite 334 GBDTs were crippled with `OHE(max_categories=32)` while `v0.4` received OOF TE + log-freq** | In `scripts/run_grinsztajn_evren.py:155-184` and `build_kaggle_notebook.py:218-235`, CatBoost, LightGBM, and XGBoost never see `cat_features` or `category` dtypes; they receive median-imputed + truncated 32-level OHE matrices. Meanwhile, `v0.4` wins `4W / 0T / 1L` on Clean Suite 334 (`covertype`, `default-credit`, `compas`, `road-safety`, losing only `albert -0.22%`) with 5-fold Empirical-Bayes OOF TE + log-freq + OHE. | **CRITICAL** |
| **3** | **Missing Vanilla `TabM-mini` baseline + confounded `- Diversity` ablation** | `v0.4`'s #1 causal driver in LOO was `- Diversity` (`-0.95%` real, `7H/0T/0W`), which simultaneously disabled **both** Gorishniy et al.'s (ICLR 2025) TabM Rademacher `stem_r` **and** DNOF's `w_div` (`dendrogate_v4_torch.py:222-228`). Worse, `v0.4` already uses full BatchEnsemble adapters `(r_m, s_m, b_m)` in every block, and `v0.5` cuts `Dendritic AND` to 100% SwiGLU. Without a **Vanilla `TabM-mini`** baseline on identical preprocessed inputs, we cannot tell whether our novel stack beats plain TabM by `+0.6%` or `+0.0%`. | **CRITICAL** |
| **4** | **Calibration/Log-Loss/ECE win is confounded by early stopping & temperature scaling** | `v0.4` uses inner-val early stopping + 5-point temperature scaling (`best_temp_`) + validation-gated KRF (`dendrogate_v4_torch.py:694-716`). Baselines ran fixed iterations (`LightGBM 300`, `XGBoost 300`, `CatBoost 500`) with **zero early stopping** and **zero temperature scaling**. On noisy datasets (`credit`, `heloc`, `albert`, `Diabetes130US`), fixed-iteration GBDTs visibly overfit probabilities (LightGBM ECE `0.0259`, HistGBDT `0.0359`). We must compare **both raw and T-scaled** probabilities against **early-stopped 1000–2000-tree GBDTs**. | **HIGH** |
| **5** | **No statistical inference & discarded per-fold records** | `run_grinsztajn_evren.py:270-276` writes only 3-fold averages to JSONL and discards individual fold scores. There are zero paired bootstrap 95% CIs, zero Wilcoxon/Holm $p$-values, no ROC-AUC summary table (even though `auc` was computed), and only 1 seed per fold (3 folds total). | **HIGH** |
| **6** | **Asymmetric training-row budget (`85%` vs. `100%`)** | Baselines train on 100% of each outer-training fold; `v0.4` trains on 85% and holds out 15% for ES/temp/KRF without refit. This actually *hurts* `v0.4` on high-signal tasks (`california`, `pol`, `Bioresponse`) while giving it ES/calibration advantages on noisy tasks. Both sides must share the **exact same 85/15 inner split**. | **MEDIUM-HIGH** |
| **7** | **Unstratified 20k row cap + single-val reuse (Audit 23 P1-2 & P2-1 still open)** | `run_grinsztajn_evren.py:238-242` uses unstratified `rng.choice(len(X_df), 20000)` before `StratifiedKFold`, and `dendrogate_v4_torch.py` reuses the same small `val_idx` (`~340` rows on `Bioresponse`) for up to 120 epoch checks + 5 temperatures + 12 KRF configs. Also note: 20k capping is acceptable for an iterative Kaggle T4 dev benchmark if disclosed honestly, but full-row TabArena-26 (per `research/17-paper-positioning-and-protocol.md`) is mandatory before any publication claim. | **MEDIUM** |
| **8** | **Hidden code bug: `preprocessing.py:483` expands every 2-level categorical into 4 collinear columns** | For `k_cat == 2` (`2 <= k_cat <= ohe_max_levels`), `TargetAwareTypedPreprocessor` emits **1 OOF TE + 1 log-freq + 2 OHE columns = 4 perfectly redundant columns** per binary categorical! That bloated `covertype (334)` from 54 raw features to `d=175` (forcing MCP to zero `123.7` redundant copies), `compas` from `11` to `35`, and `albert` from `31` to `103` (contributing to `albert`'s `ep=4` early-stop overfit). | **MEDIUM (Code Bug)** |

---

## 2. Exact `v0.5` Architecture Review & Simplification Critique

### 2.1 Validation of Every LOO Cut / Keep Decision

Reviewing `results/kaggle_v04_loo_ablation.md` (8 arms × 7 real archetypes + 4 synthetics):

| Component | Real 7-Task $\Delta$ (No-Bio 6-Task $\Delta$) | Synth 4-Task $\Delta$ | Audit Verdict for **v0.5** | Nuance / Action |
| --- | ---: | ---: | --- | --- |
| **`Dendritic AND`** (`sigma(u/tau)*sigma(v/tau)`) | **`+0.19%`** (`+0.03%`), NLL `-0.0023` | `-0.54%` | **CUT — 100% CONFIRMED** | Removing it improved real Acc AND real NLL (`covertype +0.48%`, `Bioresponse +1.19%`) and eliminates the entire `tau_c` annealing schedule and `best_tau_c_` state. Synthetic `-0.54%` does not justify hurting real tables. Replace with 100% `SwiGLU` (`F.silu(u) * v`). |
| **`DNOF w_div` + `TabM Rademacher`** | **`-0.95%`** (`-1.06%`), `7H/0T/0W` | **`-1.23%`** (`4H/0T/0W`) | **KEEP — AND DISENTANGLE IN RUN 4** | Undisputed #1 driver (`11/11` hurt when removed). **However**, Run 4 MUST separately compare against Vanilla `TabM-mini` (Rademacher only, no `w_div`) so we measure `w_div`'s marginal contribution cleanly! Also audit whether hidden-layer `(r_m, s_m)` BatchEnsemble adapters beat simpler `TabM-mini` input-only `stem_r` (follow-up micro-ablation). |
| **`Prox-SGD MCP Gate`** | `-0.10%` (**`-0.29%`** No-Bio, `5H/1T/0W`) | **`-3.85%`** (`4H/0T/0W`) | **KEEP — FIX WIDE-`d` OVER-DAMPING** | Real MVP #2. On `Bioresponse` (`3434×419`), `z=0.0` at `ep=14` proves MCP hurt `+1.05%` NOT because it zeroed informative features, but because starting at `g_init=0.40` with fixed `lam=0.10` uniformly shrank all 419 weak features before early stopping could finish! Fix via continuous $n_{\text{tr}}/d$ scaling (see §2.2). |
| **`PLE_t` + Midranks + OOF TE** | **`-0.13%`** (`-0.14%`), `4H/3T/0W` | **`-0.37%`** (`3H/1T/0W`) | **KEEP — FIX `k_cat==2` BLOAT** | Zero regressions across all 11 datasets. Fix `preprocessing.py:483` so 2-level categoricals emit 1 standardized indicator instead of 4 collinear columns (`TE + freq + 2 OHE`), and fix `select_adaptive_capacity` so `n_bins` is consistent post-preprocessing (Audit 23 P2-5). |
| **`KRF`** (Confidence-Gated LOO Boost) | **`-0.09%`** (`-0.10%`), `2H/5T/0W` | `-0.06%` | **KEEP — FACTOR OUT AS WRAPPER** | Zero real regressions, ~0.2s cost, `+0.44%` on `covertype`. Factor cleanly into `KRFCorrector` (§2.4) and ALWAYS report both trunk-only and `+KRF` metrics. |
| **`GAM Skip`** (`skip_W(x_gated)`) | `+0.02%` (**`-0.13%`** No-Bio, `4H/2T/0W`) | `-0.06%` | **KEEP — ADD DROPOUT + SCALED L2** | Helped 4 of 6 non-Bioresponse real tasks (`covertype`, `Higgs`, `jannis`, `credit`), hurt `Bioresponse` by `-0.96%` because `x_gated` (`in_dim = 1,676 ≈ n_tr = 1,945`) entered `skip_W` with **zero dropout** and minimal weight decay, causing linear interpolation/memorization by epoch 14! |
| **`PLR`** (Periodic Embeddings) | `+0.09%` (**`-0.17%`** No-Bio) | **`-0.63%`** (`3H/1T/0W`) | **KEEP — REPLACE CLIFF WITH SMOOTH SCALING** | Strong on dense physical/geometric tables (`Higgs -0.52%`, `covertype -0.39%`, `jannis -0.31%`), disastrous on `Bioresponse` (`+1.63%` when removed) because `419 × 8 = 3,352` random sinusoids memorize `1,945` rows. See §2.2 for a principled non-hack fix. |

---

### 2.2 Fixing `Bioresponse` (`3434×419`): Hard Regime Cutoffs vs. Principled Continuous Mechanisms

**Critique of the naive LOO proposal (`results/kaggle_v04_loo_ablation.md:59-62`):**
The LOO summary proposed three hard `if`-statement cutoffs:
- `if d_cont > 60 or ratio < 25: disable PLR`
- `if d_total > 100 and ratio < 25: disable GAM Skip`
- `if d_total > 100 and ratio < 25: g_init = 0.60, mcp_lam = 0.05`

**Why a reviewer will reject those hard cutoffs:** Across all 23 Grinsztajn tasks, `Bioresponse` (`d=419, ratio=4.6`) is literally the **only** dataset satisfying `d_cont > 60` and `ratio < 25`! Three separate `if`-statements firing exclusively on `Bioresponse` look like `if dataset == "Bioresponse"` in disguise — textbook post-hoc benchmark overfitting.

**What actually broke on `Bioresponse` (one unified root cause):**
When the dimensionless sample-to-feature ratio $r = n_{\text{tr}} / d_{\text{total}}$ approaches $O(1\text{–}10)$ (interpolation regime: $n_{\text{tr}} = 1{,}945$, `in_dim` $= 1{,}676$), three failure modes trigger simultaneously:
1. **Basis explosion:** $d_{\text{cont}} \cdot (2 n_f)$ random periodic channels flood the linear input space with high-variance oscillators.
2. **Unregularized skip memorization:** `skip_W(x_gated)` maps `1,676` undropped nonlinear features straight to logits, memorizing training rows in `<15` epochs.
3. **Premature MCP uniform damping:** With `419` correlated weak features, per-feature gradients scale as $O(1/\sqrt{d})$; starting at `g_init=0.40` with full `mcp_lam=0.10` damps every feature toward `~0.20` before early stopping fires at `ep=14`, achieving zero sparsity (`z=0.0`) while starving signal.

**Cleaner, Principled Continuous Mechanism (Zero Dataset-Specific Cliffs):**
Govern wide/low-$r$ regularization through a **single dimensionless aspect-ratio pressure term** derived strictly from inner-train $(n_{\text{tr}}, d_{\text{total}})$:
$$s(n_{\text{tr}}, d_{\text{total}}) = \min\!\left(1.0,\; \sqrt{\frac{n_{\text{tr}}}{25 \cdot \max(d_{\text{total}}, 1)}}\right) \in (0, 1].$$

Check how $s$ behaves naturally across regimes without any cliff:
- `Higgs` ($r=472$), `jannis` ($r=210$), `covertype 337` ($r=1133$), `covertype 334` ($r=65$ — even higher after `k_cat==2` fix!), `axis_noise_trap` ($r=35$): **$s = 1.00$** (zero change to every winning task!).
- Moderate wide tables ($r = 16$): $s = 0.80$.
- `Bioresponse` ($r = 4.64$): **$s = 0.43$**.

Apply four smooth, theoretically standard controls driven by $s$ (no `d > 60` / `d > 100` cliff rules):
1. **Column-wise Feature Dropout (`FeatureDropout`) on `x_gated` (analogous to RF's `colsample`):**
   - Drop entire features (per member, per sample) with rate $p_{\text{feat}} = 0.30 \cdot (1 - s)$ (so `0.0` when $r \ge 25$, `~0.17` on `Bioresponse`, up to `0.30` in extreme HDLSS $d \ge n$).
   - **Always** apply `Dropout(dropout)` to `x_gated` before `skip_W` on ALL datasets (this is simply fixing a missing regularizer, not a regime hack!).
2. **Scaled L2 Weight Decay on `skip_W`:**
   - Put `skip_W` in an AdamW param group with `weight_decay = wd * max(1.0, in_dim / (0.08 * n_tr))` (automatically increases ridge penalty on the linear skip whenever `in_dim` approaches `n_tr` — exact ridge-regression theory!).
3. **Continuous Periodic Frequency Budget + Zero-Safe PLR Amplitude Scaling:**
   - Set `n_freq = int(round(base_n_freq * (s ** 2)))` (gives `8` when $r \ge 25$, smoothly shrinks to `1` or `0` when $r \ll 25$; if `n_freq == 0`, `use_plr` naturally turns off without an arbitrary `d_cont > 60` switch!) **OR** keep a learnable scalar/per-feature residual gate `plr_scale` initialized at `0.1 * s` with L2 decay so periodic channels only activate when gradient evidence supports them. Even cleaner: `n_freq = int(round(base_n_freq * (s ** 2)))` naturally drops to `0` at $r \le 3$ and `1` at $r = 4.6$, cutting `Bioresponse` periodic channels by 75–100% smoothly!
4. **Smooth MCP Attenuation Under Low $n/d$:**
   - Set `mcp_lam_eff = mcp_lam * s` and `g_init_eff = 1.0 - (1.0 - g_init) * s` (when $s=1.0$, `g_init=0.40, lam=0.10` unchanged; on `Bioresponse` $s=0.43$, `g_init=0.74, lam=0.043` — preventing premature damping of 419 weak features before epoch 14!).

> **Honesty Disclosure Requirement:** Even though $s = \min(1, \sqrt{n_{\text{tr}}/(25 d)})$ is far cleaner and more general than three hard `if`-statements, it was still motivated after observing `Bioresponse` in Run 3 / LOO. Therefore, report `Bioresponse` improvements on Grinsztajn as **post-ablation exploratory** and validate generalization out-of-sample on an untouched high-$d$ benchmark (e.g., TabArena-26's wide tasks or DNOF's HDLSS suite).

---

### 2.3 Naming Honesty

Once `Dendritic AND` (`sigmoid(u/tau) * sigmoid(v/tau)`) is deleted and replaced by 100% `SwiGLU`, **there are zero dendritic computations in the model**. Calling `v0.5` `DendroGateNetV5` would be scientifically misleading and invite instant reviewer hostility.

**Recommended Naming & Framing for `v0.5`:**
- **Primary Architecture Name:** **`GateTabM`** (core parametric model in `src/neuro_decision/models/gate_tabm.py`, class `GateTabMClassifier` / `GateTabMTorch`).
- **Composable Retrieval Wrapper:** **`KRFCorrector`** (`src/neuro_decision/models/krf.py`), giving **`GateTabM + KRF`** when combined.
- **Why `GateTabM` is the strongest name:**
  1. **Intellectual honesty:** Explicitly credits `TabM` (Gorishniy et al., ICLR 2025) as the BatchEnsemble/Rademacher backbone instead of obscuring it under a biological metaphor.
  2. **Precise novelty framing:** Highlights exactly what is new over Vanilla TabM: (a) **AdamW-free Proximal-SGD MCP global feature gate** (Striatal Go/NoGo sparsity), (b) **DNOF per-member diverse feature gates** (`w_div`), (c) **Target-aware `PLE_t` + regularized post-gate GAM skip**, and (d) **composable confidence-gated `Kernel Residual Flow (KRF)`**.
  3. **Transparent lineage:** Archive `v0.1`–`v0.4` (`StriatalGatedLCA`, `PLEDendroTropical`, `DendroGateNet`, `DendroGateNetV3Torch`, `DendroGateNetV4Torch`) cleanly under `src/neuro_decision/legacy/` and document in `README.md` that *"DendroGateNet v0.4's causal ablation showed Dendritic AND hurt real-table accuracy (`+0.19%` when cut to SwiGLU), so v0.5 prunes it and renames the surviving architecture `GateTabM`."* Reviewers respect ruthless self-pruning far more than clinging to a legacy name.

---

### 2.4 Factoring `KRF` as a Composable Post-Hoc Wrapper

**Verdict:** **Factor `KRFCorrector` out into `src/neuro_decision/models/krf.py`**, while keeping a clean high-level convenience flag `use_krf: bool = True` (default on) on `GateTabMClassifier` so end-users keep the zero-regression `+0.09%` boost out of the box.

**Why factoring is strictly better:**
1. **Unconfounded benchmarking for free:** Any benchmark script can call `model.predict_proba(X_te, apply_krf=False)` AND `model.predict_proba(X_te, apply_krf=True)` on the exact same fitted trunk, logging **both `GateTabM (Trunk)` and `GateTabM + KRF`** at zero extra training cost.
2. **Cross-model scientific test:** Because `KRFCorrector` takes only `(z_tr, y_tr, z_val, p_val, y_val)` and queries `(z_q, p_q)`, we can also apply `KRFCorrector` to **Vanilla `TabM-mini`** (`TabM-mini + KRF`) as a diagnostic control to prove whether KRF is a general-purpose post-hoc tabular booster!
3. **Fixes Audit 23 P1-3 cleanly:** Document `krf_C_` explicitly as an unconstrained preconditioned residual score matrix (`C_{t+1} = C_t + eta D_c^{-1} A^T (Y - A C_t)`, eigenvalues of $D_c^{-1}A^\top A$ in $[0, 1]$ by Jensen's inequality $A^\top A \preceq D_c$), mapped to probabilities at query time via clamp-and-renormalize, and log `c_min`, `c_max`, and fraction of out-of-simplex entries.
4. **Pure-parametric deployment option:** Users who want strictly $O(1)$-memory parametric inference without storing a `12,000 × H` embedding bank can simply set `use_krf=False` (or omit the wrapper).

---

### 2.5 Recovering the 15% Inner-Val Rows on Kaggle T4: Verdict

Let's compare the three inner-split strategies quantitatively on Kaggle T4 (`23 datasets × 3 outer folds = 69 outer fits`, single `GateTabM` fit $\approx 15\text{–}18\text{s}$ avg):

| Strategy | Effective Train Rows | Calibration Val Size | T4 Time (69 fits, 1 GPU) | Fairness / Confound Verdict |
| --- | --- | --- | --- | --- |
| **A. Matched `85/15` split (`n_inner_folds=1`)** | 85% (for **ALL** models!) | 15% (`~340` rows on Bioresponse) | **~18–22 min** | **PRIMARY BOSS-FIGHT DEFAULT.** Give CatBoost, LightGBM, XGBoost, Vanilla TabM-mini, and GateTabM the **exact same 85/15 split** for ES + calibration. Zero training-row asymmetry, zero bagging confound! |
| **B. Inner 3-fold OOF Bagging (`n_inner_folds=3`)** | 100% (each row in 2/3 models) | **100% OOF** (`2,289` rows on Bioresponse — completely kills Audit 23 P1-2!) | ~55–65 min (~30 min on `T4 x2` parallel) | **OPTIONAL API MODE (`n_inner_folds=3`) — SEPARATE TRACK ONLY.** Adds ~`+0.3–0.6%` accuracy and solves small-val calibration overfitting, **BUT** must NEVER be compared against unbagged single GBDTs/TabM; compare only against 3-fold bagged baselines (TabArena style). |
| **C. 85/15 ES + 100% Refit (`refit_full=True`)** | 100% | 15% (frozen temp/KRF hparams) | ~36–42 min | **NOT RECOMMENDED FOR RUN 4.** `best_epoch` selected on 85% rows is slightly miscalibrated for 100% rows on noisy tables (`credit`, `albert` where `ep=4–8`), and requires 2× compute without giving OOF calibration. |

**Decision:** Implement `n_inner_folds: int = 1` as default (matched `85/15` across every model in Run 4), AND support `n_inner_folds > 1` cleanly in `GateTabMClassifier` so we can run a fair bagged track later on TabArena-26.

---

## 3. Exact Fair Boss-Fight Benchmark Spec (for `v0.5` Kaggle Run 4)

The goal of Kaggle Run 4 is to eliminate **every single methodological attack from §1.2** in one ~45–60 minute Kaggle T4 run across all 23 Grinsztajn tasks (Suites 337 & 334).

### 3.1 Shared Fair Protocol (Every Model Plays by Identical Rules)

1. **Stratified 20k Subsampling (Fixes Audit 23 P2-1):** When `len(X_df) > MAX_ROWS` (`20,000`), subsample with `StratifiedShuffleSplit(n_splits=1, train_size=MAX_ROWS, random_state=42)` (fallback to uniform only if any class has `< 2` rows), never unstratified `rng.choice`.
2. **Identical Outer 3-Fold Splits + Identical Inner `85/15` Validation Split:**
   - Outer split: `StratifiedKFold(n_splits=3, shuffle=True, random_state=42)` (matching Runs 1–3 for historical continuity).
   - Inner split (computed **once per outer fold** and handed identically to **EVERY** model): `StratifiedShuffleSplit(n_splits=1, test_size=0.15, random_state=fold + 101)` yielding `(tr_in_idx, val_in_idx)`.
   - Every model — `CatBoost (Native)`, `LightGBM (Native)`, `XGBoost (Native)`, `Vanilla TabM-mini`, and `GateTabM v0.5` — trains strictly on `tr_in_idx` (85%) and uses `val_in_idx` (15%) for early stopping and optional temperature calibration!
3. **Dual Probability Evaluation (Raw vs. Temperature-Scaled):**
   - For **every** model (including all three GBDTs!), log BOTH raw test probabilities AND post-hoc temperature-scaled probabilities (1D scalar $T \in \{0.75, 0.85, 0.92, 1.0, 1.10, 1.25, 1.45\}$ minimizing `val_in` log-loss over `log(clip(p, 1e-7, 1)) / T` via softmax). This permanently ends any "calibration advantage" critique!
4. **Full Model Roster for Run 4 (8 Models — Clean 4-Tier Comparison):**
   - **Native Early-Stopped GBDTs (Primary Tree Bosses):**
     1. `CatBoost (Native)` — native `cat_features`, 2000 trees, ES patience 100
     2. `LightGBM (Native)` — native `category` dtype, 2000 trees, ES patience 100
     3. `XGBoost (Native)` — native `enable_categorical=True`, `hist`, 2000 trees, ES patience 100
   - **Historical Tree Control (Inexpensive, ~15s total):**
     4. `RandomForest` (300 trees, 100% outer-train OHE, for continuity with Runs 1–3)
   - **SOTA Neural Baseline (Primary Neural Boss):**
     5. `TabM-mini (Same Prep)` — faithful Gorishniy et al. (ICLR 2025) on the **exact same `TargetAwareTypedPreprocessor` + PLR inputs**!
   - **Our `v0.5` Models:**
     6. `GateTabM v0.5 (Trunk)` — pure parametric trunk (`apply_krf=False`, zero extra train cost!)
     7. `GateTabM v0.5 + KRF` — with composable `KRFCorrector` (`apply_krf=True`)
   - *(Optional Diagnostic Control, ~0.2s extra cost:)* `TabM-mini + KRF` — applying the exact same `KRFCorrector` to `TabM-mini`'s penultimate pooled representation!

---

### 3.2 Crash-Proof Code Design: Native-Categorical CatBoost, LightGBM & XGBoost

Every OpenML edge case from Audit 23 P0-2 (`pd.Categorical(bool/int)`, `BooleanDtype`, `Int64`, `StringDtype`, `pd.NA`, `None`, `np.nan`, unseen test categories) is eliminated by two small, zero-leakage preparation functions:

```python
import numpy as np
import pandas as pd
from neuro_decision.models.preprocessing import _col_to_float64, _col_to_str_tokens


def prepare_native_catboost_dfs(
    X_tr: pd.DataFrame,
    X_val: pd.DataFrame,
    X_te: pd.DataFrame,
    cat_cols: list[str],
    num_cols: list[str],
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Crash-proof CatBoost DataFrames: pure Python str tokens (no NaN/None/bool) for cats,
    nullable-safe float32 (native NaN preserved) for numerics."""
    out = []
    for df in (X_tr, X_val, X_te):
        cols = {}
        for c in df.columns:
            arr = df[c].to_numpy(dtype=object)
            if c in cat_cols:
                # Pure str tokens with "__MISSING__" sentinel -> CatBoost never sees float/NaN/bool
                cols[c] = pd.Series(_col_to_str_tokens(arr), index=df.index, dtype=object)
            else:
                cols[c] = pd.Series(_col_to_float64(arr).astype(np.float32), index=df.index)
        out.append(pd.DataFrame(cols, index=df.index))
    return out[0], out[1], out[2]


def prepare_native_tree_category_dfs(
    X_tr: pd.DataFrame,
    X_val: pd.DataFrame,
    X_te: pd.DataFrame,
    cat_cols: list[str],
    num_cols: list[str],
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Crash-proof LightGBM & XGBoost native-categorical DataFrames.
    Fits frozen CategoricalDtype strictly on X_tr; unseen val/test levels become NaN (natively routed)."""
    cat_dtypes: dict[str, pd.CategoricalDtype] = {}
    tr_str_cache: dict[str, np.ndarray] = {}
    for c in cat_cols:
        toks = _col_to_str_tokens(X_tr[c].to_numpy(dtype=object))
        tr_str_cache[c] = toks
        # Frozen train-only vocabulary (zero test/val leakage, identical codes across splits)
        vocab = sorted(set(toks.tolist()))
        cat_dtypes[c] = pd.CategoricalDtype(categories=vocab, ordered=False)

    out = []
    for split_i, df in enumerate((X_tr, X_val, X_te)):
        cols = {}
        for c in df.columns:
            if c in cat_cols:
                toks = tr_str_cache[c] if split_i == 0 else _col_to_str_tokens(df[c].to_numpy(dtype=object))
                cols[c] = pd.Categorical(toks, dtype=cat_dtypes[c])
            else:
                cols[c] = _col_to_float64(df[c].to_numpy(dtype=object)).astype(np.float32)
        out.append(pd.DataFrame(cols, index=df.index))
    return out[0], out[1], out[2]
```

**Locked Model Instantiations (4 CPU threads for all GBDTs so wall-clock timings are honest):**
- **CatBoost (Native):**
  ```python
  CatBoostClassifier(
      iterations=2000,
      learning_rate=0.05,
      depth=6,
      l2_leaf_reg=3.0,
      loss_function="Logloss" if n_classes == 2 else "MultiClass",
      eval_metric="Logloss" if n_classes == 2 else "MultiClass",
      random_seed=seed,
      thread_count=4,
      verbose=0,
  ).fit(
      X_tr_cb, y_tr_in,
      cat_features=cat_cols if cat_cols else None,
      eval_set=(X_val_cb, y_val_in),
      early_stopping_rounds=100,
      use_best_model=True,
  )
  ```
- **LightGBM (Native):**
  ```python
  import lightgbm as lgb
  LGBMClassifier(
      n_estimators=2000,
      learning_rate=0.05,
      num_leaves=31,
      min_child_samples=20,
      subsample=0.8,
      subsample_freq=1,
      colsample_bytree=0.8,
      random_state=seed,
      n_jobs=4,
      verbose=-1,
  ).fit(
      X_tr_lgb, y_tr_in,
      eval_set=[(X_val_lgb, y_val_in)],
      categorical_feature=cat_cols if cat_cols else "auto",
      callbacks=[lgb.early_stopping(100, verbose=False)],
  )
  ```
- **XGBoost (Native):**
  ```python
  XGBClassifier(
      n_estimators=2000,
      learning_rate=0.05,
      max_depth=6,
      subsample=0.8,
      colsample_bytree=0.8,
      tree_method="hist",
      enable_categorical=True,
      max_cat_to_onehot=4,
      early_stopping_rounds=100,
      eval_metric="logloss" if n_classes == 2 else "mlogloss",
      device="cpu",  # matched 4-thread CPU with CB/LGB (no CPU-vs-GPU timing confound)
      n_jobs=4,
      random_state=seed,
  ).fit(
      X_tr_lgb, y_tr_in,
      eval_set=[(X_val_lgb, y_val_in)],
      verbose=False,
  )
  ```

---

### 3.3 Exact Faithful Code Design: Vanilla `TabM-mini` (Gorishniy et al., ICLR 2025)

To make the neural comparison **hostile-reviewer-proof**, `VanillaTabMMiniTorch` receives the **exact same `TargetAwareTypedPreprocessor` (`PLE_t + RankGauss + OOF TE`) and `PLR` feature embeddings** as `GateTabM v0.5`, isolating the exact marginal gain of our architectural contributions (`Prox-SGD MCP` + `DNOF w_div` + `Pre-LN SwiGLU` + `GAM Skip` + `KRF`).

Key fidelity checks against Gorishniy et al. (ICLR 2025, §3.2):
1. **Single first-layer Rademacher multiplicative adapter `r_0 ~ Uniform({-1, +1})`** of shape `(k, in_dim)` (`k = 32` default; `tabm_mini` does NOT put `r_l, s_l` adapters on hidden layers).
2. **Standard shared `L = 3` MLP trunk (`Linear -> ReLU -> Dropout`, width `H = 512`)** with shared weights and biases across all `k` ensemble members.
3. **Independent per-member linear prediction heads** `W_head: (k, H, C)` and `b_head: (k, C)`.
4. **Independent per-member cross-entropy training loss** (NEVER average logits before loss!), averaged over `k × B`.
5. **AdamW** (`lr = 2e-3`, `weight_decay = 3e-4`, `dropout = 0.1`, `batch_size = 256`, `epochs = 120`, `patience = 20` on the exact same `val_in` split — matching Gorishniy's published TabM-mini recipe!).

```python
class _VanillaTabMMiniModule(nn.Module):
    """Faithful TabM-mini (Gorishniy et al., ICLR 2025) with matched PLE/PLR front-end."""

    def __init__(
        self,
        d_cont: int,
        d_compact: int,
        n_bins: int,
        n_classes: int,
        feat_emb: int = 16,
        n_freq: int = 8,
        k_members: int = 32,
        hidden_dim: int = 512,
        n_layers: int = 3,
        dropout: float = 0.10,
        freq_init_std: float = 0.08,
    ) -> None:
        super().__init__()
        self.d_cont = d_cont
        self.d_compact = d_compact
        self.feat_emb = feat_emb
        self.k_members = k_members
        self.use_plr = n_freq > 0

        if d_cont > 0:
            if self.use_plr:
                self.freqs = nn.Parameter(torch.randn(d_cont, n_freq) * freq_init_std)
                raw_ch = 1 + n_bins + 2 * n_freq
            else:
                self.freqs = None
                raw_ch = 1 + n_bins
            self.feat_W = nn.Parameter(
                torch.randn(d_cont, raw_ch, feat_emb) * math.sqrt(2.0 / raw_ch)
            )
            self.feat_b = nn.Parameter(torch.zeros(d_cont, feat_emb))

        in_dim = d_cont * feat_emb + d_compact
        # TabM-mini signature: ONE Rademacher {-1, +1} adapter at layer 0 ONLY
        r0 = torch.randint(0, 2, (k_members, in_dim)).float() * 2.0 - 1.0
        self.r0 = nn.Parameter(r0)

        # Shared MLP backbone across all k members (exact TabM-mini)
        layers: list[nn.Module] = []
        cur = in_dim
        for _ in range(n_layers):
            layers.append(nn.Linear(cur, hidden_dim))
            layers.append(nn.ReLU())
            layers.append(nn.Dropout(dropout))
            cur = hidden_dim
        self.backbone = nn.Sequential(*layers)

        # Per-member linear output heads: (k, H, C) and (k, C)
        self.head_W = nn.Parameter(
            torch.randn(k_members, hidden_dim, n_classes) * math.sqrt(1.0 / hidden_dim)
        )
        self.head_b = nn.Parameter(torch.zeros(k_members, n_classes))

    def forward(
        self, x_rg: torch.Tensor, x_ple: torch.Tensor, x_compact: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        n = x_rg.shape[0]
        parts: list[torch.Tensor] = []
        if self.d_cont > 0:
            if self.freqs is not None:
                ang = 2.0 * math.pi * x_rg.unsqueeze(-1) * self.freqs.unsqueeze(0)
                raw = torch.cat([x_rg.unsqueeze(-1), x_ple, torch.sin(ang), torch.cos(ang)], dim=-1)
            else:
                raw = torch.cat([x_rg.unsqueeze(-1), x_ple], dim=-1)
            cont_emb = F.silu(torch.einsum("ndc,dce->nde", raw, self.feat_W) + self.feat_b.unsqueeze(0))
            parts.append(cont_emb.reshape(n, self.d_cont * self.feat_emb))
        if self.d_compact > 0:
            parts.append(x_compact)
        x = torch.cat(parts, dim=-1)  # (N, in_dim)

        # Apply Rademacher input adapter -> (k, N, in_dim)
        xk = x.unsqueeze(0) * self.r0.unsqueeze(1)
        h = self.backbone(xk)  # (k, N, H)
        logits = torch.einsum("knh,khc->knc", h, self.head_W) + self.head_b.unsqueeze(1)
        h_pool = F.normalize(h.mean(dim=0), p=2, dim=-1)
        return logits, h_pool
```

*(Note on `TabM-mini` capacity on `Bioresponse`: check VRAM for `k=32, B=256, H=512` — `(32, 256, 512)` float32 is only `16 MB`, totally safe on a 16 GB T4! Also pass the exact same `n_bins` and `feat_emb` from `GateTabM`'s preprocessor, or keep `feat_emb=16` on small-$d$ and `4` on `d_cont > 80` so `TabM-mini` doesn't blow up to 10M params on `Bioresponse`.)*

---

### 3.4 Statistical Reporting & Logging Upgrades for Run 4

1. **Per-Fold JSONL Schema (Never Discard Folds Again):**
   Each task record stores:
   - Metadata: `suite_id`, `task_id`, `dataset`, `source_cluster` (e.g., `"covertype"`, `"default-credit"`, `"electricity"`, `"eye_movements"` so duplicate views are grouped cleanly), `flagged_leakage_or_drift`, `n_rows`, `n_train_inner`, `n_val_inner`, `n_features_raw`, `n_cat_raw`, `n_classes`.
   - `fold_results`: list of length `N_FOLDS`, each mapping `model_name -> {acc, auc, logloss_raw, ece_raw, brier_raw, logloss_cal, ece_cal, brier_cal, fit_s, pred_s, peak_vram_mb, best_iter_or_epoch, n_params, ...}`.
   - `mean_results` & `std_results`: computed over `fold_results`.
2. **Three Aggregation Views (Zero Ambiguity):**
   - **All-23** (cross-run tracking vs. v0.2.1 / v0.3 / v0.4)
   - **Clean-19** (excluding `electricity` and `eye_movements`)
   - **Unique-17 Clean Source Clusters (Primary Statistical Unit):** averages `(covertype 337, covertype 334)` into 1 cluster and `(default-credit 337, default-credit 334)` into 1 cluster before computing means, ranks, and hypothesis tests!
3. **Mandatory Inferential Tests on Unique-17 Clean Sources (and Suite 337 Clean-14):**
   - **Paired Bootstrap 95% CIs (`B = 10,000` cluster resamples)** for `GateTabM v0.5 (+KRF)` and `GateTabM v0.5 (Trunk)` vs. `CatBoost (Native)`, `LightGBM (Native)`, `XGBoost (Native)`, and `TabM-mini` on Accuracy, ROC-AUC, Log-Loss (raw & T-scaled), and ECE (raw & T-scaled).
   - **Two-Sided Paired Wilcoxon Signed-Rank Test + Holm-Bonferroni correction** across the 4 primary baselines.
   - **Friedman Omnibus Test** on mean ranks across models.
4. **Runtime & VRAM Accounting:**
   - Reset `torch.cuda.reset_peak_memory_stats()` before each neural fit and log `peak_vram_mb = torch.cuda.max_memory_allocated() / 1e6`.
   - Log `fit_s` and `pred_s` (with `torch.cuda.synchronize()` for GPU models) separately for every model; lock all CPU GBDTs to `4` threads so wall-clock comparisons are transparent.

---

## 4. Repo Cleanup & Packaging Blueprint

The repo is currently clean on `git status`, but has accumulated three layers of prototype drift (`v0.1`–`v0.4` side-by-side, stale `pyproject.toml`, stale `README.md`, `evren`-named script, copy-pasted metric/preprocessing logic across scripts and notebook builders, and missing `v0.4`/`v0.5` unit tests).

### 4.1 Exact File-by-File Cleanup Plan

| Path | Action | Exact Details |
| --- | --- | --- |
| `src/neuro_decision/legacy/` *(new)* | **MOVE / ARCHIVE** | Move `lca_gated.py` (v0.1), `ple_dendrotropical.py` (v0.2/v0.2.1), `dendrogate_torch.py` (v0.2.1/v0.3), and `dendrogate_v4_torch.py` (v0.4) into `src/neuro_decision/legacy/` (with `legacy/__init__.py`). Keep thin backward-compatible re-export shims if desired, OR update `benchmark.py` / `ablation.py` imports so all existing synthetic scripts and gradient tests keep passing 100%. |
| `src/neuro_decision/models/preprocessing.py` | **KEEP & FIX** | Fix `k_cat == 2` 4× collinear bloat (§1.2 #8), add `prepare_native_catboost_dfs` and `prepare_native_tree_category_dfs` (§3.2), and enforce `n_classes >= 2` validation. |
| `src/neuro_decision/models/krf.py` *(new)* | **CREATE** | Standalone composable `KRFCorrector` class + `_chunked_topk_cosine` + `_fit_preconditioned_krf_values` with explicit score-vs-probability docstring and out-of-simplex diagnostics (Audit 23 P1-3). |
| `src/neuro_decision/models/gate_tabm.py` *(new)* | **CREATE** | Clean **`v0.5` `GateTabMClassifier`** (100% SwiGLU, zero `tau_c`, continuous $s(n,d)$ regularization, feature dropout + dropped/ridge-scaled GAM skip, AdamW-free Prox-SGD MCP, DNOF `w_div` + Rademacher `stem_r`, composable `KRFCorrector`, optional `n_inner_folds` bagging). |
| `src/neuro_decision/models/tabm_mini.py` *(new)* | **CREATE** | Faithful **Vanilla `TabM-mini`** (Gorishniy et al., ICLR 2025) baseline sharing `TargetAwareTypedPreprocessor` + `PLR` (§3.3). |
| `src/neuro_decision/eval_utils.py` *(new)* | **CREATE** | Single source of truth for metrics (`acc`, `auc`, `logloss`, `ece`, `brier`), temperature scaling for arbitrary models, paired bootstrap 95% CIs, Wilcoxon + Holm-Bonferroni tests, and Unique-17 source clustering — eliminating copy-paste drift between scripts and notebook builders. |
| `src/neuro_decision/__init__.py` & `models/__init__.py` | **UPDATE** | Export `GateTabMClassifier`, `KRFCorrector`, `TargetAwareTypedPreprocessor`, `VanillaTabMMiniTorch` cleanly alongside legacy imports. |
| `scripts/run_grinsztajn_evren.py` | **RENAME & UPGRADE** | Rename to `scripts/run_grinsztajn_benchmark.py`. Upgrade to the Run 4 Boss-Fight protocol (matched 85/15 split, native CB/LGB/XGB, Vanilla TabM-mini, GateTabM trunk & +KRF, per-fold JSONL, bootstrap CIs). |
| `scripts/build_kaggle_notebook.py` | **UPDATE** | Rebuild `notebooks/grinsztajn_bossfight_kaggle.ipynb` (or update `dendrogate_grinsztajn_kaggle.ipynb` -> cleanly named `grinsztajn_v05_bossfight_kaggle.ipynb`) from `preprocessing.py`, `krf.py`, `gate_tabm.py`, `tabm_mini.py`, and `eval_utils.py` with full `compile()` verification. |
| `scripts/build_ablation_notebook.py` & `notebooks/dendrogate_v04_ablation_kaggle.ipynb` | **KEEP (ARCHIVE TAG)** | Keep intact as reproducible record of the completed v0.4 LOO ablation (or move into `notebooks/archive/` once v0.5 notebook is built). |
| `pyproject.toml` | **UPDATE** | Bump `version = "0.5.0"`; add `scipy>=1.11` to core `dependencies`; rename optional extra `evren` -> `benchmark` (plus `torch` and `dev = ["pytest>=8.0"]`); keep author strictly `Deniz Ege Memetoğlu <denizegememetoglu@gmail.com>`. |
| `tests/` | **EXPAND** | Keep `test_lca_gradients.py`, `test_ple_dendrotropical_gradients.py`, `test_preprocessing_v04.py` (update for `k_cat==2` fix + native CB/LGB prep tests), and add `tests/test_gate_tabm_v05.py` (testing `GateTabMClassifier`, `KRFCorrector`, `VanillaTabMMiniTorch`, exact-zero MCP collapse on synthetic noise, `d_cont=0` / `d_compact=0` edges, and `eval_utils` bootstrap CIs). Make all runnable via `pytest`. |
| `README.md` | **REWRITE SUMMARY TABLES** | Promote the **v0.4 23-dataset leaderboard** (All-23 & Clean-19), the **v0.4 8-arm LOO causal scorecard**, and the **v0.4 -> v0.5 (`GateTabM`) pruning story** to the top of `README.md` (moving the old v0.2 synthetic tables below as historical lineage), with a clear Run 4 Fair Boss-Fight section ready to fill once Kaggle Run 4 finishes. |
| `research/` & `results/` | **KEEP CLEAN** | Do NOT delete any `research/00`–`24` or `results/kaggle_v0*` files — the chronological audit trail is a major strength of the repo. Add a concise `results/README.md` index table summarizing Runs 1–4. |

---

## 5. Final Go / No-Go Checklist (Ordered Execution Plan)

Execute strictly in this order — do not launch Kaggle Run 4 until items 1–6 pass locally:

1. **Repo Cleanup & Packaging First (1 commit):**
   - Archive `v0.1`–`v0.4` into `src/neuro_decision/legacy/`, update `pyproject.toml` (`v0.5.0`, add `scipy`, `benchmark`/`dev` extras), rename `scripts/run_grinsztajn_evren.py` -> `scripts/run_grinsztajn_benchmark.py`, and verify all existing tests (`test_lca_gradients.py`, `test_ple_dendrotropical_gradients.py`, `test_preprocessing_v04.py`) still pass.
2. **Fix `preprocessing.py` & Add Native-Tree Helpers:**
   - Fix `k_cat == 2` 4× collinear bloat (`k_cat == 2` emits 1 standardized binary column; `TE + freq + OHE` only for `k_cat >= 3`).
   - Add `prepare_native_catboost_dfs` and `prepare_native_tree_category_dfs` with strict train-only `CategoricalDtype` and zero-NaN string tokens.
   - Add unit tests covering `pd.Categorical(bool/int)`, `BooleanDtype`, `Int64`, `StringDtype`, `pd.NA`, unseen test categories, and binary-categorical column counts.
3. **Implement Modular `v0.5` Core (`krf.py`, `gate_tabm.py`, `tabm_mini.py`, `eval_utils.py`):**
   - `krf.py`: standalone `KRFCorrector` with `c_min`/`c_max`/out-of-simplex diagnostics.
   - `gate_tabm.py`: `GateTabMClassifier` — 100% SwiGLU (zero `Dendritic AND`, zero `tau_c`), continuous $s(n_{\text{tr}}, d_{\text{total}})$ regularization (feature dropout, dropped + ridge-scaled `GAM Skip`, smooth `n_freq` and `MCP` scaling), AdamW-free Prox-SGD MCP, DNOF `w_div` + Rademacher `stem_r`, composable `KRFCorrector`, optional `n_inner_folds` bagging.
   - `tabm_mini.py`: faithful Gorishniy et al. (ICLR 2025) `VanillaTabMMiniTorch` on identical `TargetAwareTypedPreprocessor` + `PLR` inputs.
   - `eval_utils.py`: shared metrics (Acc, ROC-AUC, raw & T-scaled Log-Loss/ECE/Brier), Unique-17 source clustering, 10,000-resample paired bootstrap 95% CIs, Wilcoxon + Holm-Bonferroni, Friedman rank test.
4. **Local Verification & Dry-Run Preflight (GO/NO-GO GATE 1):**
   - Run `pytest` on all unit tests (including `GateTabM` / `TabM-mini` / `KRFCorrector` / native CB & LGB prep).
   - Run synthetic dry-run locally: verify `GateTabM v0.5` achieves exact-zero MCP sparsity on `axis_noise_trap` / `oblique_xor_noise`, beats `TabM-mini` cleanly on synthetic distractor traps, and runs zero-crash through native CatBoost/LightGBM/XGBoost paths.
   - Run a fast read-only OpenML dtype preflight (or 1-fold smoke check on `albert`, `compas`, `covertype (334)`, `Bioresponse`) confirming zero pandas/CatBoost/LightGBM dtype crashes.
5. **Build & Compile-Verify Kaggle Run 4 Boss-Fight Notebook (GO/NO-GO GATE 2):**
   - Rebuild Kaggle notebook via `scripts/build_kaggle_notebook.py` with `compile()` check on every code cell, per-fold JSONL logging, GPU VRAM + synchronized latency logging, and automated All-23 / Clean-19 / Unique-17 + bootstrap CI summary cell.
6. **Launch Kaggle Run 4 (`GPU T4`) & Evaluate Against Strict Success Bars:**
   - **GO bar for `v0.5` (`GateTabM`) as a genuine novel contribution over `TabM-mini`:**
     - `GateTabM v0.5 (+KRF)` beats **Vanilla `TabM-mini`** on **Unique-17 Clean Sources** with positive paired bootstrap mean $\Delta$ (both Accuracy and Log-Loss/ROC-AUC) AND beats or ties **Native CatBoost & Native LightGBM** on Unique-17 Clean Sources (without relying solely on `covertype`!).
     - Both raw and T-scaled Log-Loss/ECE remain competitive with (or better than) T-scaled Native CatBoost.
   - **If `GateTabM` ties `TabM-mini` within $\pm 0.1\%$ on real tables:** pivot cleanly to **Angle B** (`research/17-paper-positioning-and-protocol.md`) — high-distractor / sparse-gating / HDLSS regime (`MCP + DNOF`) rather than claiming a general-purpose TabM replacement.
7. **Post-Run-4 Documentation & TabArena-26 Next Step:**
   - Log Run 4 results in `results/kaggle_v05_bossfight_23.md`, update `README.md` with honest Run 4 tables + CIs, and (if GO bar passes) execute the locked **26-task TabArena-v0.1** protocol (`research/17-paper-positioning-and-protocol.md`) with zero row caps and matched 20-trial HPO.
