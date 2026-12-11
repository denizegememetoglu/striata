# GateTabM

GateTabM is a TabM-style MLP ensemble whose input columns pass through a global gate trained with proximal steps on the minimax concave penalty, so uninformative columns can reach exactly zero. This repository contains the code, the benchmark notebooks and the result logs.

## Current status

On Grinsztajn-23, the development suite, and TabArena-26, which contains 25 datasets not used during development, GateTabM ties our TabM-mini and is not significantly different from native CatBoost on the primary metric, with fewer trunk parameters. Our TabM-mini is a reimplementation that uses this repository's preprocessing. Control experiments (Run 6: size-matched TabM-mini, gate-off ablation, five seeds, and distractor columns) and reference models (Run 7: TabPFN v2, RealMLP-TD, the authors' TabM-mini, and TabICL) are running. The analysis plan is fixed in advance in [docs/run6_preregistration.md](docs/run6_preregistration.md).

## Results

| Run | Report |
| --- | --- |
| Run 1 (v0.2.1) on Grinsztajn-23 | [Report](results/kaggle_v021_grinsztajn_23.md) |
| Run 2 (v0.3) on Grinsztajn-23 | [Report](results/kaggle_v03_grinsztajn_23.md) |
| Run 3 (v0.4) on Grinsztajn-23 | [Report](results/kaggle_v04_grinsztajn_23.md) |
| v0.4 leave-one-out ablation | [Report](results/kaggle_v04_loo_ablation.md) |
| Run 4 (v0.5 on Grinsztajn-23) | [Report](results/kaggle_v05_grinsztajn_bossfight.md) |
| Run 5 (frozen v0.5 on TabArena-26) | [Report](results/kaggle_v05_tabarena26_blind.md) |

### Run 5 aggregate metrics

| Model | MNS (cal) | Acc | AUC | LL (cal) | ECE (cal) | Mean rank | Fit (s) | Mean params |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| CatBoost (Native) | 0.6785 | 85.86% | 0.8667 | 0.3274 | 0.0229 | 3.81 | 35.8 | - |
| GateTabM v0.5 + KRF | 0.6726 | 85.83% | 0.8646 | 0.3322 | 0.0223 | 3.73 | 4.9 | 210k |
| TabM-mini + KRF | 0.6726 | 85.71% | 0.8646 | 0.3325 | 0.0236 | 3.65 | 4.9 | 726k |
| TabM-mini | 0.6726 | 85.71% | 0.8646 | 0.3328 | 0.0233 | 3.81 | 4.9 | 726k |
| GateTabM v0.5 (Trunk) | 0.6721 | 85.79% | 0.8644 | 0.3331 | 0.0229 | 3.88 | 4.9 | 210k |
| XGBoost (Native) | 0.6657 | 85.68% | 0.8600 | 0.3323 | 0.0232 | 5.42 | 0.6 | - |
| LightGBM (Native) | 0.6625 | 85.75% | 0.8584 | 0.3343 | 0.0233 | 5.23 | 0.4 | - |
| RandomForest | 0.6431 | 85.36% | 0.8522 | 0.3551 | 0.0335 | 6.46 | 1.3 | - |

### Run 4 aggregate metrics

| Model | Acc | AUC | LL (cal) | ECE (cal) | Mean rank | Fit (s) | Mean params |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| TabM-mini + KRF | 78.97% | 0.8557 | 0.4228 | 0.0136 | 2.97 | 15.0 | 742k |
| GateTabM v0.5 + KRF | 78.95% | 0.8555 | 0.4236 | 0.0152 | 4.06 | 14.5 | 492k |
| TabM-mini | 78.93% | 0.8556 | 0.4235 | 0.0145 | 3.44 | 15.0 | 742k |
| CatBoost (Native) | 78.92% | 0.8541 | 0.4263 | 0.0145 | 3.24 | 3.9 | - |
| GateTabM v0.5 (Trunk) | 78.84% | 0.8553 | 0.4241 | 0.0150 | 4.76 | 14.5 | 492k |
| LightGBM (Native) | 78.78% | 0.8528 | 0.4278 | 0.0154 | 4.53 | 0.7 | - |
| XGBoost (Native) | 78.74% | 0.8525 | 0.4286 | 0.0139 | 5.47 | 1.1 | - |
| RandomForest | 77.80% | 0.8408 | 0.4497 | 0.0264 | 7.53 | 3.9 | - |

## Reproducing

Create the environment and install the CPU dependencies listed in `pyproject.toml`:

```bash
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python numpy scipy scikit-learn pandas openml xgboost lightgbm catboost pytest
uv pip install --python .venv/bin/python --index-url https://download.pytorch.org/whl/cpu torch
```

Run the CPU tests with:

```bash
PYTHONPATH=src .venv/bin/python tests/test_eval_utils_v05.py
PYTHONPATH=src .venv/bin/python tests/test_lca_gradients.py
PYTHONPATH=src .venv/bin/python tests/test_ple_dendrotropical_gradients.py
PYTHONPATH=src .venv/bin/python tests/test_preprocessing_v04.py
PYTHONPATH=src .venv/bin/python tests/test_run6_frozen_behavior.py
PYTHONPATH=src .venv/bin/python tests/test_run6_smoke.py
PYTHONPATH=src .venv/bin/python tests/test_run7_smoke.py
```

Build the notebooks with the scripts in `scripts/`:

```bash
PYTHONPATH=src .venv/bin/python scripts/build_ablation_notebook.py
PYTHONPATH=src .venv/bin/python scripts/build_kaggle_notebook.py
PYTHONPATH=src .venv/bin/python scripts/build_run6_distractor_notebook.py
PYTHONPATH=src .venv/bin/python scripts/build_run6_grinsztajn_notebook.py
PYTHONPATH=src .venv/bin/python scripts/build_run6_tabarena_notebook.py
PYTHONPATH=src .venv/bin/python scripts/build_run7_modern_baselines_notebook.py
PYTHONPATH=src .venv/bin/python scripts/build_tabarena_notebook.py
```

Benchmark notebooks run on a Kaggle T4 GPU with internet enabled.

## Repository layout

```text
src/neuro_decision/   model code, preprocessing and evaluation utilities
scripts/              notebook builders and the Grinsztajn benchmark runner
notebooks/            Kaggle notebooks for every run
tests/                CPU tests
results/              run reports; results/raw holds the per-task records
docs/                 analysis plan for Runs 6 and 7
```

## Development history

v0.1 was a NumPy prototype with a striatum-inspired input gate and leaky competing accumulators, tested on synthetic tasks only. v0.2 switched to piecewise-linear embeddings and dendritic units, and v0.2.1 is the version in [Run 1](results/kaggle_v021_grinsztajn_23.md). v0.3 added periodic embeddings and the MCP gate and overfit several noisy tables ([Run 2](results/kaggle_v03_grinsztajn_23.md)). v0.4 rewrote the preprocessing and had the highest mean accuracy in [Run 3](results/kaggle_v04_grinsztajn_23.md), against one-hot GBDTs with a fixed number of trees. Its [leave-one-out ablation](results/kaggle_v04_loo_ablation.md) showed that the dendritic units hurt, so v0.5 replaced them with SwiGLU, moved KRF into a separate corrector and tied wide-table regularisation to one aspect-ratio scalar. [Run 4](results/kaggle_v05_grinsztajn_bossfight.md) compared v0.5 with native-categorical, early-stopped GBDTs on the development suite, and [Run 5](results/kaggle_v05_tabarena26_blind.md) ran it frozen on TabArena-26.

Design notes from development are kept on the `notes` branch.
