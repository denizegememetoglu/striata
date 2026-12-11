# neuro-decision

Principled, causally-pruned neural decision-making architectures for tabular and structured data — built through iterative mathematical research, ruthless adversarial auditing, and empirical leave-one-out pruning on the Grinsztajn et al. (NeurIPS 2022) OpenML benchmarks.

## Headline Trajectory (`v0.2.1 -> v0.4 -> v0.5 GateTabM`)

After 24 research & adversarial audit reports ([research/](research/)) and 3 full Kaggle GPU runs across all 23 Grinsztajn classification tasks (Suites 337 & 334), **`DendroGateNet v0.4`** reached `#1` overall across Accuracy, Log-Loss, ECE, and Mean Rank on both All-23 and Clean-19 tasks ([kaggle_v04_grinsztajn_23.md](results/kaggle_v04_grinsztajn_23.md)).

An 8-arm parallel Leave-One-Out (LOO) causal ablation on Kaggle GPU ([kaggle_v04_loo_ablation.md](results/kaggle_v04_loo_ablation.md)) then proved that **`Dendritic AND` was dead weight on real tables** (cutting it to 100% `SwiGLU` *improved* both accuracy by `+0.19%` and NLL by `-0.0023`), while **`DNOF + Rademacher` diversity (`-0.95%`), `Prox-SGD MCP` sparsity (`-0.29%` non-HDLSS / `-3.85%` synth), `PLE_t` (`-0.13%`), and `KRF` (`-0.09%`)** all earned their keep.

In **`v0.5`**, we prune `Dendritic AND`, rename the surviving architecture honestly to **`GateTabM`** (`GateTabMClassifier`) + composable **`KRFCorrector`**, fix wide-table regularization via a single smooth aspect-ratio pressure term $s(n_{\text{tr}}, d) = \min(1, \sqrt{n_{\text{tr}} / (25 d)})$, fix a hidden 4× collinear binary-categorical bloat bug in `preprocessing.py`, and upgrade our Kaggle Run 4 benchmark to an unconfounded **Fair Boss-Fight Protocol** against **Native-Categorical Early-Stopped CatBoost, LightGBM, XGBoost, and faithful Vanilla `TabM-mini`** on identical 85/15 inner splits and **Unique-17 Clean Source Clusters** ([24-neon-v05-review.md](research/24-neon-v05-review.md)).

---

## Kaggle Run 3 Leaderboard (`v0.4`, 23 Grinsztajn OpenML Tasks)

> **Transparency note:** Run 3 compared `DendroGateV4` against fixed-iteration OHE baselines for strict cross-version tracking (`v0.2.1 -> v0.3 -> v0.4`), and double-counted `covertype` across Suites 337 & 334. Run 4 (`GateTabM v0.5`) removes all four confounds (native-categorical ES GBDTs, shared 85/15 split, faithful Vanilla `TabM-mini`, dual raw/T-scaled calibration, and Unique-17 cluster bootstrap CIs).

### Clean-19 Tasks (excluding TabReD/TabM-flagged `electricity` & `eye_movements`)

| Model | Mean Acc | Mean Log-Loss | Mean ECE | Mean Rank | H2H vs `DendroGateV4` |
| --- | ---: | ---: | ---: | ---: | --- |
| **`DendroGateV4` (v0.4)** | **79.07%** | **0.4235** | **0.0149** | **2.11** | — |
| CatBoost (OHE, 500) | 78.57% | 0.4335 | 0.0168 | 2.53 | 10W / 3T / 6L (`+0.50%`) |
| LightGBM (OHE, 300) | 78.34% | 0.4396 | 0.0259 | 3.74 | 14W / 3T / 2L (`+0.73%`) |
| XGBoost (OHE, 300) | 78.26% | 0.4375 | 0.0216 | 3.63 | 12W / 5T / 2L (`+0.81%`) |
| HistGBDT | 78.22% | 0.4494 | 0.0359 | 4.47 | 14W / 2T / 3L (`+0.85%`) |
| RandomForest | 77.93% | 0.4494 | 0.0273 | 4.53 | 17W / 1T / 1L (`+1.14%`) |
| MLP (ReLU) | 77.06% | 0.4539 | 0.0255 | 7.00 | 18W / 0T / 1L (`+2.01%`) |

Full per-dataset tables and Run 1–3 progression live in [results/README.md](results/README.md) and [results/kaggle_v04_grinsztajn_23.md](results/kaggle_v04_grinsztajn_23.md).

---

## v0.4 Parallel 8-Arm Leave-One-Out Causal Scorecard

Negative $\Delta$ means removing that component **hurt** accuracy (earned its keep); positive $\Delta$ means removing it **helped** (dead weight cut in v0.5).

| Ablated Component | Real 7-Task $\Delta$ (No-Bio 6-Task) | Synth 4-Task $\Delta$ | v0.5 Action |
| --- | ---: | ---: | --- |
| **`- Diversity` (`DNOF + Rademacher`)** | **`-0.95%`** (`-1.06%`, `7H/0T/0W`) | **`-1.23%`** (`4H/0T/0W`) | **KEEP** (disentangled vs `TabM-mini` in Run 4) |
| **`- PLE_t`** | **`-0.13%`** (`-0.14%`, `4H/3T/0W`) | **`-0.37%`** | **KEEP** (+ fixed `k_cat==2` 1-col binary encoding) |
| **`- MCP Gate` (Prox-SGD)** | `-0.10%` (**`-0.29%`**, `5H/1T/0W`) | **`-3.85%`** (`4H/0T/0W`) | **KEEP** (+ smooth $s(n,d)$ low-$n/d$ attenuation) |
| **`- KRF` (Confidence-Gated)** | **`-0.09%`** (`-0.10%`, `2H/5T/0W`) | `-0.06%` | **KEEP** (factored into composable `KRFCorrector`) |
| **`- GAM Skip`** | `+0.02%` (`-0.13%`, `4H/2T/0W`) | `-0.06%` | **KEEP** (+ `Dropout` + ridge-scaled L2 on `skip_W`) |
| **`- PLR` (Periodic)** | `+0.09%` (`-0.17%`) | **`-0.63%`** | **KEEP** (+ smooth `n_freq = round(base * s^2)`) |
| **`- Dendritic AND` -> 100% SwiGLU** | **`+0.19%`** (NLL **`-0.0023`**) | `-0.54%` | **CUT** (pruned; renamed to `GateTabM`) |

---

## Architecture (`v0.5 GateTabM + KRF`)

1. **`TargetAwareTypedPreprocessor`** ([preprocessing.py](src/neuro_decision/models/preprocessing.py)): tie-aware empirical midranks + RankGauss with smooth `log1p` tail extrapolation, fold-fitted shallow 1D tree `PLE_t`, explicit `"__MISSING__"` sentinel, 1-column standardized binary categoricals, 5-fold cross-fitted Empirical-Bayes OOF target encoding + smoothed log-frequency + compact OHE (`3 <= k <= 12`).
2. **Smooth Aspect-Ratio Regularization** ([gate_tabm.py](src/neuro_decision/models/gate_tabm.py)): single inner-train scalar $s = \min(1, \sqrt{n_{\text{tr}} / (25 d_{\text{total}})})$ driving feature dropout $p_{\text{feat}} = 0.30(1-s)$, periodic budget $n_f = \operatorname{round}(n_{f,0} s^2)$, and MCP relaxation ($\lambda_{\text{eff}} = \lambda s$, $g_{0,\text{eff}} = 1 - (1-g_0)s$), plus `Dropout` and ridge-scaled L2 on `skip_W`.
3. **AdamW-Free Euclidean Proximal-SGD MCP Global Gate:** exact-zero feature suppression without AdamW momentum corruption.
4. **DNOF Diverse Feature Gates (`w_div`) + TabM Rademacher Adapter (`stem_r`) + Pre-LN Residual SwiGLU BatchEnsemble Trunk:** independent per-member cross-entropy training.
5. **Composable `KRFCorrector`** ([krf.py](src/neuro_decision/models/krf.py)): preconditioned sparse LOO Kernel Residual Flow ($C_{t+1} = C_t + \eta D_c^{-1} A^\top (Y - AC_t)$, $\rho \le 1$) with TabTAGE margin confidence gate — decoupled so both `GateTabM (Trunk)` and `GateTabM + KRF` are evaluated from one fit, and also attachable to `VanillaTabMMiniTorch` ([tabm_mini.py](src/neuro_decision/models/tabm_mini.py)).

---

## Quick Start

```bash
# Local CPU unit tests (preprocessing, eval_utils, legacy gradient checks)
PYTHONPATH=src python3 tests/test_preprocessing_v04.py
PYTHONPATH=src python3 tests/test_eval_utils_v05.py
PYTHONPATH=src python3 tests/test_lca_gradients.py
PYTHONPATH=src python3 tests/test_ple_dendrotropical_gradients.py

# Rebuild & compile()-verify the Kaggle Run 4 Fair Boss-Fight notebook
PYTHONPATH=src python3 scripts/build_kaggle_notebook.py

# Run Fair Boss-Fight benchmark on GPU (requires torch + openml + xgboost/lightgbm/catboost)
PYTHONPATH=src python3 scripts/run_grinsztajn_benchmark.py --dry-run
PYTHONPATH=src python3 scripts/run_grinsztajn_benchmark.py --suite 337 334 --folds 3
```

---

## Repository Layout

```text
src/neuro_decision/
  models/
    preprocessing.py       # TargetAwareTypedPreprocessor + native CatBoost/LGBM/XGB prep helpers
    gate_tabm.py           # v0.5 GateTabMClassifier (100% SwiGLU, Prox-SGD MCP, smooth s(n,d))
    krf.py                 # Standalone composable KRFCorrector
    tabm_mini.py           # Faithful Vanilla TabM-mini (Gorishniy et al., ICLR 2025)
    baselines.py           # Local CPU RF / HistGBDT / MLP baselines
  legacy/
    lca_gated.py           # v0.1 StriatalGatedLCA (NumPy)
    ple_dendrotropical.py  # v0.2 / v0.2.1 DendroGateNet (NumPy + ablation flags)
    dendrogate_torch.py    # v0.2.1 / v0.3 PyTorch prototypes
    dendrogate_v4_torch.py # v0.4 DendroGateNetV4Torch (Kaggle Run 3 & LOO baseline)
  eval_utils.py            # Shared metrics, temperature scaling, Unique-17 clustering, bootstrap/Wilcoxon/Holm
  datasets.py              # 4 synthetic stress-test tasks
  benchmark.py             # Local CPU synthetic benchmark harness
  ablation.py              # Local CPU v0.2 LOO ablation harness
scripts/
  run_grinsztajn_benchmark.py # Fair Boss-Fight GPU benchmark runner (Run 4 protocol)
  build_kaggle_notebook.py    # Builds & compile()-verifies notebooks/grinsztajn_v05_bossfight_kaggle.ipynb
  build_ablation_notebook.py  # Historical v0.4 LOO ablation notebook builder
notebooks/
  grinsztajn_v05_bossfight_kaggle.ipynb  # Kaggle Run 4 Fair Boss-Fight notebook (v0.5)
  dendrogate_grinsztajn_kaggle.ipynb     # Historical Kaggle Run 3 notebook (v0.4)
  dendrogate_v04_ablation_kaggle.ipynb   # Historical Kaggle 8-arm LOO ablation notebook (v0.4)
research/                  # Chronological 25-report math, cross-domain, & adversarial audit trail
results/                   # Index (results/README.md) + full Kaggle Runs 1-4 & LOO logs
tests/                     # Gradient, preprocessor, and statistical inference unit tests
```

## Historical Synthetic Lineage (`v0.1 -> v0.2.1`)

Early CPU synthetic benchmarks (4 stress-test tasks with 20–30 distractor features) established the core Go/NoGo sparsity and RankGauss+PLE principles: `MLP (ReLU) 71.25%` -> `SG-LCA v0.1 83.96%` -> `RandomForest 84.17%` -> `HistGBDT 89.96%` -> `PLE-DendroTrop v0.2 90.38%` -> `DendroGateNet v0.2.1 91.48%`.
