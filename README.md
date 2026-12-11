# striata

Neural decision-making architectures for tabular data (`GateTabM`, Prox-SGD MCP feature gating, and composable Kernel Residual Flow), developed through iterative ablation and benchmarking on the Grinsztajn et al. (NeurIPS 2022) OpenML suites and TabArena-v0.1 (NeurIPS 2025).

## Overview

Across 25 research and audit notes ([research/](research/)) and three Kaggle GPU runs on the 23 Grinsztajn classification tasks (Suites 337 and 334), `DendroGateNet v0.4` finished first across accuracy, log-loss, ECE, and mean rank on both the full 23-task set and the 19 clean tasks ([kaggle_v04_grinsztajn_23.md](results/kaggle_v04_grinsztajn_23.md)).

An 8-arm leave-one-out ablation on Kaggle GPU ([kaggle_v04_loo_ablation.md](results/kaggle_v04_loo_ablation.md)) then showed that the dendritic AND units hurt real-table performance. Replacing them with plain `SwiGLU` raised real-table accuracy by `+0.19%` and lowered NLL by `0.0023`. In the same ablation, `DNOF + Rademacher` ensemble diversity (`-0.95%` when removed), `Prox-SGD MCP` feature sparsity (`-0.29%` on non-HDLSS real tasks, `-3.85%` on synthetic traps), `PLE_t` binning (`-0.13%`), and `KRF` neighbor correction (`-0.09%`) each contributed measurable gains.

In `v0.5`, the dendritic AND branch is removed and the surviving model is renamed `GateTabM` (`GateTabMClassifier`) with a standalone `KRFCorrector`. Three engineering issues found during review ([24-neon-v05-review.md](research/24-neon-v05-review.md), [25-v05-pre-ship-audit.md](research/25-v05-pre-ship-audit.md)) are also addressed: wide-table regularization is controlled by one smooth aspect-ratio scalar $s(n_{\text{tr}}, d) = \min(1, \sqrt{n_{\text{tr}} / (25 d)})$, binary categoricals no longer expand into four collinear columns in `preprocessing.py`, and the Run 4 benchmark replaces OHE fixed-iteration baselines with native-categorical early-stopped GBDTs and vanilla `TabM-mini` on shared 85/15 inner splits. A frozen blind test (Run 5) evaluates the exact same `v0.5` defaults on 26 TabArena-v0.1 tasks (25 with no overlap with Grinsztajn).

## Kaggle Run 3 results (v0.4, Grinsztajn 23 tasks)

Run 3 compared `DendroGateV4` against fixed-iteration OHE baselines to keep cross-version numbers comparable from `v0.2.1` through `v0.4`. That setup also counted `covertype` twice across Suites 337 and 334. Run 4 removes those confounds with native-categorical early-stopped GBDTs, shared 85/15 inner splits, vanilla `TabM-mini`, both raw and temperature-scaled calibration metrics, and Unique-17 source-cluster bootstrap CIs.

### Clean 19 tasks (excluding electricity and eye_movements)

| Model | Mean Acc | Mean Log-Loss | Mean ECE | Mean Rank | H2H vs `DendroGateV4` |
| --- | ---: | ---: | ---: | ---: | --- |
| `DendroGateV4` (v0.4) | 79.07% | 0.4235 | 0.0149 | 2.11 | - |
| CatBoost (OHE, 500) | 78.57% | 0.4335 | 0.0168 | 2.53 | 10W / 3T / 6L (`+0.50%`) |
| LightGBM (OHE, 300) | 78.34% | 0.4396 | 0.0259 | 3.74 | 14W / 3T / 2L (`+0.73%`) |
| XGBoost (OHE, 300) | 78.26% | 0.4375 | 0.0216 | 3.63 | 12W / 5T / 2L (`+0.81%`) |
| HistGBDT | 78.22% | 0.4494 | 0.0359 | 4.47 | 14W / 2T / 3L (`+0.85%`) |
| RandomForest | 77.93% | 0.4494 | 0.0273 | 4.53 | 17W / 1T / 1L (`+1.14%`) |
| MLP (ReLU) | 77.06% | 0.4539 | 0.0255 | 7.00 | 18W / 0T / 1L (`+2.01%`) |

Per-dataset tables and earlier run logs are in [results/README.md](results/README.md) and [results/kaggle_v04_grinsztajn_23.md](results/kaggle_v04_grinsztajn_23.md).

## v0.4 leave-one-out ablation

Negative $\Delta$ means removing the component lowered accuracy; positive $\Delta$ means removing it helped.

| Ablated component | Real 7-task $\Delta$ (no-Bio 6-task) | Synth 4-task $\Delta$ | v0.5 decision |
| --- | ---: | ---: | --- |
| `- Diversity` (`DNOF + Rademacher`) | `-0.95%` (`-1.06%`, `7H/0T/0W`) | `-1.23%` (`4H/0T/0W`) | Keep (isolated against `TabM-mini` in Run 4) |
| `- PLE_t` | `-0.13%` (`-0.14%`, `4H/3T/0W`) | `-0.37%` | Keep (with 1-col binary cat fix) |
| `- MCP Gate` (Prox-SGD) | `-0.10%` (`-0.29%`, `5H/1T/0W`) | `-3.85%` (`4H/0T/0W`) | Keep (with smooth $s(n,d)$ attenuation) |
| `- KRF` (Confidence-Gated) | `-0.09%` (`-0.10%`, `2H/5T/0W`) | `-0.06%` | Keep (extracted into `KRFCorrector`) |
| `- GAM Skip` | `+0.02%` (`-0.13%`, `4H/2T/0W`) | `-0.06%` | Keep (with dropout and ridge-scaled L2) |
| `- PLR` (Periodic) | `+0.09%` (`-0.17%`) | `-0.63%` | Keep (with `n_freq = round(base * s^2)`) |
| `- Dendritic AND` (100% SwiGLU) | `+0.19%` (NLL `-0.0023`) | `-0.54%` | Cut (pruned; renamed to `GateTabM`) |

## GateTabM v0.5 architecture

`TargetAwareTypedPreprocessor` ([preprocessing.py](src/neuro_decision/models/preprocessing.py)) builds tie-aware empirical midranks and RankGauss features with `log1p` tail extrapolation, fits shallow 1D tree cutpoints (`PLE_t`) inside inner training folds, maps missing categoricals to an explicit sentinel without collapsing literal string values, encodes binary categoricals as a single standardized column, and applies 5-fold Empirical-Bayes OOF target encoding, smoothed log-frequency, and compact OHE (`3 <= k <= 12`).

Wide-table regularization in [gate_tabm.py](src/neuro_decision/models/gate_tabm.py) uses one inner-train aspect ratio $s = \min(1, \sqrt{n_{\text{tr}} / (25 d_{\text{total}})})$ to scale column-wise feature dropout $p_{\text{feat}} = 0.30(1-s)$, periodic frequency count $n_f = \operatorname{round}(n_{f,0} s^2)$, and MCP shrinkage ($\lambda_{\text{eff}} = \lambda s$ with anchored flat cutoff via $\gamma_{\text{eff}} = \gamma / \max(s, 0.25)$). The post-gate GAM skip (`skip_W`) always receives dropout and ridge-scaled weight decay.

Global feature gating (`g_global`) stays outside AdamW and updates with exact Euclidean Proximal-SGD MCP so irrelevant columns reach exact zero without AdamW momentum interference. Per-member diversity comes from DNOF feature gates (`w_div`) paired with a TabM layer-0 Rademacher adapter (`stem_r`) feeding a Pre-LN Residual SwiGLU BatchEnsemble trunk trained with independent per-member cross-entropy.

`KRFCorrector` ([krf.py](src/neuro_decision/models/krf.py)) implements preconditioned sparse LOO Kernel Residual Flow ($C_{t+1} = C_t + \eta D_c^{-1} A^\top (Y - AC_t)$, $\rho \le 1$) behind a margin confidence gate. Because it is decoupled from the trunk, one training run yields both pure parametric `GateTabM (Trunk)` and `GateTabM + KRF`, and the same corrector attaches to `VanillaTabMMiniTorch` ([tabm_mini.py](src/neuro_decision/models/tabm_mini.py)) as a matched control.

## Quick start

```bash
# Local CPU unit tests (preprocessing, eval_utils, legacy gradient checks)
PYTHONPATH=src python3 tests/test_preprocessing_v04.py
PYTHONPATH=src python3 tests/test_eval_utils_v05.py
PYTHONPATH=src python3 tests/test_lca_gradients.py
PYTHONPATH=src python3 tests/test_ple_dendrotropical_gradients.py

# Rebuild and compile()-verify Kaggle notebooks
PYTHONPATH=src python3 scripts/build_kaggle_notebook.py
PYTHONPATH=src python3 scripts/build_tabarena_notebook.py

# Run Fair Boss-Fight benchmark on GPU (requires torch, openml, xgboost, lightgbm, catboost)
PYTHONPATH=src python3 scripts/run_grinsztajn_benchmark.py --dry-run
PYTHONPATH=src python3 scripts/run_grinsztajn_benchmark.py --suite 337 334 --folds 3
```

## Repository layout

```text
src/neuro_decision/
  models/
    preprocessing.py       # TargetAwareTypedPreprocessor and native CatBoost/LGBM/XGB prep helpers
    gate_tabm.py           # v0.5 GateTabMClassifier (SwiGLU, Prox-SGD MCP, smooth s(n,d))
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
  build_tabarena_notebook.py  # Builds & compile()-verifies notebooks/tabarena26_v05_blind_kaggle.ipynb
  build_ablation_notebook.py  # Historical v0.4 LOO ablation notebook builder
notebooks/
  grinsztajn_v05_bossfight_kaggle.ipynb  # Kaggle Run 4 Fair Boss-Fight notebook (v0.5)
  tabarena26_v05_blind_kaggle.ipynb      # Kaggle Run 5 Blind TabArena-26 notebook (v0.5 frozen)
  dendrogate_grinsztajn_kaggle.ipynb     # Historical Kaggle Run 3 notebook (v0.4)
  dendrogate_v04_ablation_kaggle.ipynb   # Historical Kaggle 8-arm LOO ablation notebook (v0.4)
research/                  # 25 research notes and pre-ship code audits
results/                   # Index (results/README.md) and Kaggle run reports
tests/                     # Gradient, preprocessor, and statistical inference unit tests
```

## Early synthetic benchmarks (v0.1 to v0.2.1)

Initial CPU runs on four synthetic tasks with 20 to 30 distractor columns tracked early prototype progress: `MLP (ReLU) 71.25%`, `SG-LCA v0.1 83.96%`, `RandomForest 84.17%`, `HistGBDT 89.96%`, `PLE-DendroTrop v0.2 90.38%`, and `DendroGateNet v0.2.1 91.48%`.
