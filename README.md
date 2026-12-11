# striata

Neural decision-making architectures for tabular data (`GateTabM`, Prox-SGD MCP feature gating, and composable Kernel Residual Flow), evaluated across 49 real tabular classification datasets from Grinsztajn et al. (NeurIPS 2022) and TabArena-v0.1 (NeurIPS 2025).

## Summary of results

`GateTabM v0.5` grew out of iterative ablation and pre-ship code audits across 25 research notes ([research/](research/)). An 8-arm leave-one-out ablation on `v0.4` ([kaggle_v04_loo_ablation.md](results/kaggle_v04_loo_ablation.md)) showed that the dendritic AND units hurt real-table accuracy (`+0.19%` and `-0.0023` NLL when replaced with plain `SwiGLU`), while `DNOF + Rademacher` ensemble diversity (`-0.95%`), `Prox-SGD MCP` sparsity (`-0.29%` non-HDLSS, `-3.85%` synthetic traps), `PLE_t` (`-0.13%`), and `KRF` (`-0.09%`) all contributed.

In `v0.5`, the dendritic branch is removed and the surviving architecture (`GateTabM` + `KRFCorrector`) is evaluated under an unconfounded protocol against native-categorical early-stopped CatBoost, LightGBM, XGBoost (2000 trees, ES 100, 4 CPU threads), RandomForest, and faithful vanilla `TabM-mini` (Gorishniy et al., ICLR 2025) on identical 85/15 inner splits and identical temperature calibration. To test against benchmark overfitting, the exact frozen `v0.5` codebase was then evaluated with zero changes on all 26 official TabArena-v0.1 TabPFNv2-compatible classification tasks (25 with no overlap with Grinsztajn, full rows, up to 8 classes).

## Run 5: Blind out-of-sample benchmark (TabArena-26, full rows)

Zero-tweak frozen `GateTabM v0.5` on 26 TabArena-v0.1 tasks ([kaggle_v05_tabarena26_blind.md](results/kaggle_v05_tabarena26_blind.md)). Primary metric is TabArena Mean Normalized Score (`MNS`: `2*AUC - 1` binary, `1 - NLL/NLL_prior` multiclass).

| Model | MNS (cal) | Acc | AUC | LL (cal) | ECE (cal) | Mean rank | Fit (s) | Mean params |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `CatBoost (Native)` | 0.6785 | 85.86% | 0.8667 | 0.3274 | 0.0229 | 3.81 | 35.8 | - |
| `GateTabM v0.5 + KRF` | 0.6726 | 85.83% | 0.8646 | 0.3322 | 0.0223 | 3.73 | 4.9 | 210k |
| `TabM-mini + KRF` | 0.6726 | 85.71% | 0.8646 | 0.3325 | 0.0236 | 3.65 | 4.9 | 726k |
| `TabM-mini` | 0.6726 | 85.71% | 0.8646 | 0.3328 | 0.0233 | 3.81 | 4.9 | 726k |
| `GateTabM v0.5 (Trunk)` | 0.6721 | 85.79% | 0.8644 | 0.3331 | 0.0229 | 3.88 | 4.9 | 210k |
| `XGBoost (Native)` | 0.6657 | 85.68% | 0.8600 | 0.3323 | 0.0232 | 5.42 | 0.6 | - |
| `LightGBM (Native)` | 0.6625 | 85.75% | 0.8584 | 0.3343 | 0.0233 | 5.23 | 0.4 | - |
| `RandomForest` | 0.6431 | 85.36% | 0.8522 | 0.3551 | 0.0335 | 6.46 | 1.3 | - |

On ROC-AUC, `GateTabM + KRF` beat native LightGBM (`+0.0062`, `17W/5T/4L`, `p_holm = 0.0147`, 95% CI `[+0.0010, +0.0110]`) and native XGBoost (`+0.0046`, `16W/3T/7L`, `p_holm = 0.0442`), and equal-budget `GateTabM (Trunk)` beat native LightGBM (`+0.0060`, `p_holm = 0.0375`). The LightGBM ROC-AUC win also holds on Strictly Blind-25 (`p_holm = 0.0230`). `GateTabM` matched `TabM-mini` with 3.5x fewer parameters (`210k` vs `726k`), achieved the lowest overall ECE (`0.0223`), beat `TabM-mini` across every metric on the 6 multiclass tasks (`+0.65%` accuracy, `183k` vs `837k` params), and zeroed uninformative columns on unseen sparse tables (`coil2000_insurance`: `68/120` zeroed, `+0.034` MNS over `TabM-mini`; `E-CommereShipping`: `19/24` zeroed, first overall; `churn`: `10/24` zeroed, first overall).

## Run 4: Fair Boss-Fight benchmark (Grinsztajn Unique-17 clean clusters)

Same shared 85/15 protocol across all 23 Grinsztajn tasks, aggregated into 17 unique clean source clusters (`covertype` and `default-credit` merged; `electricity` and `eye_movements` excluded; [kaggle_v05_grinsztajn_bossfight.md](results/kaggle_v05_grinsztajn_bossfight.md)).

| Model | Acc | AUC | LL (cal) | ECE (cal) | Mean rank | Fit (s) | Mean params |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `TabM-mini + KRF` | 78.97% | 0.8557 | 0.4228 | 0.0136 | 2.97 | 15.0 | 742k |
| `GateTabM v0.5 + KRF` | 78.95% | 0.8555 | 0.4236 | 0.0152 | 4.06 | 14.5 | 492k |
| `TabM-mini` | 78.93% | 0.8556 | 0.4235 | 0.0145 | 3.44 | 15.0 | 742k |
| `CatBoost (Native)` | 78.92% | 0.8541 | 0.4263 | 0.0145 | 3.24 | 3.9 | - |
| `GateTabM v0.5 (Trunk)` | 78.84% | 0.8553 | 0.4241 | 0.0150 | 4.76 | 14.5 | 492k |
| `LightGBM (Native)` | 78.78% | 0.8528 | 0.4278 | 0.0154 | 4.53 | 0.7 | - |
| `XGBoost (Native)` | 78.74% | 0.8525 | 0.4286 | 0.0139 | 5.47 | 1.1 | - |
| `RandomForest` | 77.80% | 0.8408 | 0.4497 | 0.0264 | 7.53 | 3.9 | - |

On Clean-19 tasks, `GateTabM v0.5 + KRF` finished first in accuracy (`79.00%`) and ROC-AUC (`0.8565`). On Unique-17, the top four models landed in statistical parity (`p_holm = 1.0`). `KRFCorrector` improved both `GateTabM` (`+0.11%` Acc) and vanilla `TabM-mini` (`+0.04%` Acc, rank `3.44` to `2.97`, best ECE `0.0136`). Full history across Runs 1 to 5 and the v0.4 LOO ablation is indexed in [results/README.md](results/README.md).

## GateTabM v0.5 architecture

`TargetAwareTypedPreprocessor` ([preprocessing.py](src/neuro_decision/models/preprocessing.py)) builds tie-aware empirical midranks and RankGauss features with `log1p` tail extrapolation, fits shallow 1D tree cutpoints (`PLE_t`) inside inner training folds, maps missing categoricals to an explicit sentinel without collapsing literal string values, encodes binary categoricals as a single standardized column, and applies 5-fold Empirical-Bayes OOF target encoding, smoothed log-frequency, and compact OHE (`3 <= k <= 12`).

Wide-table regularization in [gate_tabm.py](src/neuro_decision/models/gate_tabm.py) uses one inner-train aspect ratio $s = \min(1, \sqrt{n_{\text{tr}} / (25 d_{\text{total}})})$ to scale column-wise feature dropout $p_{\text{feat}} = 0.30(1-s)$, periodic frequency count $n_f = \operatorname{round}(n_{f,0} s^2)$, and MCP shrinkage ($\lambda_{\text{eff}} = \lambda s$ with anchored flat cutoff via $\gamma_{\text{eff}} = \gamma / \max(s, 0.25)$). The post-gate GAM skip (`skip_W`) always receives dropout and ridge-scaled weight decay.

Global feature gating (`g_global`) stays outside AdamW and updates with exact Euclidean Proximal-SGD MCP so irrelevant columns reach exact zero without AdamW momentum interference. Per-member diversity comes from DNOF feature gates (`w_div`) paired with a TabM layer-0 Rademacher adapter (`stem_r`) feeding a Pre-LN Residual SwiGLU BatchEnsemble trunk trained with independent per-member cross-entropy.

`KRFCorrector` ([krf.py](src/neuro_decision/models/krf.py)) implements preconditioned sparse LOO Kernel Residual Flow ($C_{t+1} = C_t + \eta D_c^{-1} A^\top (Y - AC_t)$, $\rho \le 1$) behind a margin confidence gate. Because it is decoupled from the trunk, one fit yields both `GateTabM (Trunk)` and `GateTabM + KRF`, and the same corrector attaches to `VanillaTabMMiniTorch` ([tabm_mini.py](src/neuro_decision/models/tabm_mini.py)) as a matched control.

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
results/                   # Index (results/README.md) and Kaggle Runs 1-5 reports
tests/                     # Gradient, preprocessor, and statistical inference unit tests
```
