# Kaggle Run 4 results: GateTabM v0.5 Fair Boss-Fight (Grinsztajn 23 tasks)

Completed on Kaggle GPU T4 with zero errors (`gatetabm-v05-bossfight-benchmark` v1, 23 OpenML tasks across Suites 337 and 334, 3 stratified outer folds, shared 85/15 inner splits).

## Protocol summary

Every primary model trained on the exact same 85% inner rows and early-stopped and temperature-calibrated (7-point grid) on the exact same 15% inner validation rows. Native-categorical CatBoost, LightGBM, and XGBoost ran up to 2000 trees with 100-round early stopping and 4 CPU threads. `TabM-mini` (Gorishniy et al., ICLR 2025; `k=32, H=512, L=3`) and `GateTabM v0.5` shared the identical `TargetAwareTypedPreprocessor` recipe. Both `GateTabM (Trunk)` and `GateTabM + KRF` (and matched `TabM-mini + KRF`) were extracted from single fits. Fit and prediction timings include preprocessing for all models.

## Aggregate leaderboards

### Unique-17 clean source clusters (primary statistical unit)

Duplicate views (`covertype` 337/334 and `default-credit` 337/334) are averaged into single clusters before computing means, ranks, and significance tests. `electricity` and `eye_movements` are excluded.

| Model | Acc | AUC | LL (raw) | LL (cal) | ECE (raw) | ECE (cal) | Mean rank | Fit (s) | Mean params |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `TabM-mini + KRF` | 78.97% | 0.8557 | 0.4240 | 0.4228 | 0.0161 | 0.0136 | 2.97 | 15.0 | 742k |
| `GateTabM v0.5 + KRF` | 78.95% | 0.8555 | 0.4245 | 0.4236 | 0.0171 | 0.0152 | 4.06 | 14.5 | 492k |
| `TabM-mini` | 78.93% | 0.8556 | 0.4246 | 0.4235 | 0.0169 | 0.0145 | 3.44 | 15.0 | 742k |
| `CatBoost (Native)` | 78.92% | 0.8541 | 0.4261 | 0.4263 | 0.0124 | 0.0145 | 3.24 | 3.9 | - |
| `GateTabM v0.5 (Trunk)` | 78.84% | 0.8553 | 0.4249 | 0.4241 | 0.0166 | 0.0150 | 4.76 | 14.5 | 492k |
| `LightGBM (Native)` | 78.78% | 0.8528 | 0.4282 | 0.4278 | 0.0157 | 0.0154 | 4.53 | 0.7 | - |
| `XGBoost (Native)` | 78.74% | 0.8525 | 0.4287 | 0.4286 | 0.0139 | 0.0139 | 5.47 | 1.1 | - |
| `RandomForest` | 77.80% | 0.8408 | 0.4648 | 0.4497 | 0.0488 | 0.0264 | 7.53 | 3.9 | - |

Friedman omnibus test (Accuracy): $\chi^2 = 43.85$, $p = 2.28 \times 10^{-7}$.

### Clean-19 tasks (excluding electricity and eye_movements)

| Model | Acc | AUC | LL (raw) | LL (cal) | ECE (cal) | Mean rank | Mean params |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `GateTabM v0.5 + KRF` | 79.00% | 0.8565 | 0.4252 | 0.4241 | 0.0150 | 3.95 | 492k |
| `TabM-mini + KRF` | 78.99% | 0.8564 | 0.4255 | 0.4241 | 0.0137 | 2.97 | 742k |
| `TabM-mini` | 78.96% | 0.8563 | 0.4261 | 0.4248 | 0.0147 | 3.45 | 742k |
| `GateTabM v0.5 (Trunk)` | 78.89% | 0.8562 | 0.4256 | 0.4247 | 0.0149 | 4.63 | 492k |
| `CatBoost (Native)` | 78.82% | 0.8537 | 0.4294 | 0.4297 | 0.0145 | 3.47 | - |
| `LightGBM (Native)` | 78.69% | 0.8526 | 0.4315 | 0.4310 | 0.0151 | 4.58 | - |
| `XGBoost (Native)` | 78.63% | 0.8522 | 0.4321 | 0.4320 | 0.0139 | 5.53 | - |
| `RandomForest` | 77.75% | 0.8410 | 0.4663 | 0.4518 | 0.0257 | 7.42 | - |

### All-23 tasks

| Model | Acc | AUC | LL (raw) | LL (cal) | ECE (cal) | Mean rank |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `CatBoost (Native)` | 78.20% | 0.8475 | 0.4359 | 0.4361 | 0.0143 | 3.22 |
| `LightGBM (Native)` | 78.13% | 0.8463 | 0.4372 | 0.4367 | 0.0150 | 4.22 |
| `XGBoost (Native)` | 78.10% | 0.8466 | 0.4368 | 0.4366 | 0.0140 | 4.96 |
| `GateTabM v0.5 + KRF` | 78.08% | 0.8470 | 0.4384 | 0.4362 | 0.0163 | 4.13 |
| `GateTabM v0.5 (Trunk)` | 77.94% | 0.8466 | 0.4388 | 0.4370 | 0.0162 | 4.78 |
| `TabM-mini + KRF` | 77.92% | 0.8451 | 0.4392 | 0.4374 | 0.0136 | 3.67 |
| `TabM-mini` | 77.88% | 0.8447 | 0.4399 | 0.4381 | 0.0144 | 4.24 |
| `RandomForest` | 77.20% | 0.8358 | 0.4697 | 0.4565 | 0.0239 | 6.78 |

## Paired cluster inference (Unique-17, 10,000 bootstrap resamples)

| Comparison | Metric | W / T / L | Mean delta | 95% CI | p (raw) | p (Holm) |
| --- | --- | --- | ---: | --- | ---: | ---: |
| `GateTabM + KRF` vs `CatBoost (Native)` | Acc | 6W / 2T / 9L | `+0.03%` | `[-0.32%, +0.48%]` | 0.6112 | 1.0000 |
| `GateTabM + KRF` vs `LightGBM (Native)` | Acc | 7W / 5T / 5L | `+0.17%` | `[-0.16%, +0.61%]` | 0.5477 | 1.0000 |
| `GateTabM + KRF` vs `XGBoost (Native)` | Acc | 10W / 1T / 6L | `+0.21%` | `[-0.16%, +0.68%]` | 0.3060 | 1.0000 |
| `GateTabM + KRF` vs `TabM-mini` | Acc | 6W / 4T / 7L | `+0.02%` | `[-0.14%, +0.19%]` | 0.8536 | 1.0000 |
| `GateTabM + KRF` vs `TabM-mini + KRF` | Acc | 6W / 2T / 9L | `-0.02%` | `[-0.18%, +0.14%]` | 0.6441 | 1.0000 |
| `GateTabM + KRF` vs `XGBoost (Native)` | AUC | 11W / 3T / 3L | `+0.0030` | `[-0.0005, +0.0070]` | 0.0505 | 0.2527 |
| `GateTabM + KRF` vs `LightGBM (Native)` | AUC | 11W / 2T / 4L | `+0.0026` | `[-0.0003, +0.0062]` | 0.0984 | 0.3935 |
| `GateTabM + KRF` vs `CatBoost (Native)` | LL (cal) | 7W / 4T / 6L | `-0.0028` | `[-0.0111, +0.0038]` | 0.8536 | 0.8536 |
| `GateTabM (Trunk)` vs `TabM-mini` | Acc | 4W / 5T / 8L | `-0.08%` | `[-0.20%, +0.03%]` | 0.2247 | 0.8987 |

## Per-dataset accuracy table

Flagged drift/leakage tasks are marked with `*`.

| Dataset (Suite) | CB (Nat) | LGB (Nat) | XGB (Nat) | RF | TabM-mini | TabM+KRF | GateTabM Tr | GateTabM+KRF | Zero gates | s(n,d) | KRF alpha |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `credit` (337) | 77.80% | 77.72% | 77.67% | 77.01% | 77.98% | 77.98% | 77.83% | 77.83% | 0/10 | 1.00 | 0.00 |
| `electricity*` (337) | 86.55% | 86.16% | 86.41% | 85.23% | 83.00% | 83.00% | 83.08% | 83.28% | 0/7 | 1.00 | 0.21 |
| `covertype` (337) | 82.11% | 82.13% | 82.25% | 82.49% | 84.69% | 84.71% | 84.89% | 85.28% | 0/10 | 1.00 | 0.17 |
| `pol` (337) | 98.72% | 98.65% | 98.44% | 98.21% | 98.66% | 98.67% | 98.39% | 98.57% | 0/26 | 1.00 | 0.25 |
| `house_16H` (337) | 88.43% | 88.36% | 88.21% | 87.92% | 88.32% | 88.35% | 88.51% | 88.59% | 0/16 | 1.00 | 0.08 |
| `MagicTelescope` (337) | 86.14% | 86.00% | 85.77% | 85.53% | 86.22% | 86.21% | 86.27% | 86.33% | 0/10 | 1.00 | 0.08 |
| `bank-marketing` (337) | 80.52% | 80.57% | 80.48% | 79.81% | 79.90% | 79.87% | 80.20% | 80.26% | 0/7 | 1.00 | 0.04 |
| `MiniBooNE` (337) | 93.54% | 93.45% | 93.36% | 92.29% | 93.61% | 93.58% | 93.77% | 93.76% | 0/50 | 1.00 | 0.17 |
| `Higgs` (337) | 70.61% | 70.47% | 70.58% | 70.04% | 70.60% | 70.76% | 70.38% | 70.43% | 0/24 | 1.00 | 0.04 |
| `eye_movements*` (337) | 63.10% | 63.22% | 63.08% | 63.47% | 60.90% | 61.08% | 61.87% | 62.47% | 0/20 | 1.00 | 0.17 |
| `Diabetes130US` (337) | 60.64% | 60.54% | 60.67% | 56.82% | 60.76% | 60.70% | 60.53% | 60.53% | 0/7 | 1.00 | 0.00 |
| `jannis` (337) | 78.18% | 78.14% | 77.96% | 77.35% | 78.42% | 78.56% | 78.14% | 78.16% | 0/54 | 1.00 | 0.08 |
| `default-credit` (337) | 71.65% | 71.86% | 71.32% | 70.52% | 71.83% | 71.52% | 71.71% | 71.50% | 0/20 | 1.00 | 0.21 |
| `Bioresponse` (337) | 77.69% | 77.29% | 78.28% | 78.10% | 76.47% | 76.67% | 76.41% | 77.32% | 0/419 | 0.43 | 0.21 |
| `california` (337) | 90.68% | 90.48% | 90.46% | 89.24% | 89.19% | 89.35% | 89.12% | 89.24% | 0/8 | 1.00 | 0.17 |
| `heloc` (337) | 71.76% | 71.54% | 71.59% | 71.30% | 72.17% | 72.21% | 72.05% | 72.03% | 1/22 | 1.00 | 0.08 |
| `electricity*` (334) | 87.67% | 89.00% | 89.17% | 86.83% | 85.42% | 85.45% | 85.62% | 86.00% | 1/16 | 1.00 | 0.25 |
| `eye_movements*` (334) | 63.77% | 63.43% | 63.62% | 62.83% | 61.59% | 61.65% | 63.10% | 63.09% | 0/23 | 1.00 | 0.04 |
| `covertype` (334) | 86.49% | 86.28% | 85.94% | 85.45% | 88.76% | 88.77% | 89.23% | 89.45% | 27/54 | 1.00 | 0.16 |
| `albert` (334) | 65.32% | 65.19% | 65.01% | 64.91% | 65.08% | 65.11% | 65.03% | 65.00% | 0/101 | 1.00 | 0.04 |
| `default-credit` (334) | 71.73% | 71.65% | 71.47% | 70.84% | 71.77% | 71.88% | 71.44% | 71.54% | 0/21 | 1.00 | 0.21 |
| `road-safety` (334) | 77.64% | 77.51% | 77.24% | 76.39% | 77.98% | 78.03% | 77.88% | 77.97% | 0/32 | 1.00 | 0.04 |
| `compas-two-years` (334) | 67.94% | 67.32% | 67.30% | 62.99% | 67.84% | 67.92% | 67.16% | 67.18% | 6/11 | 1.00 | 0.12 |

## Takeaways

These replace the first version of this section, which overstated the result. Grinsztajn-23 was the development suite for v0.1 to v0.5, so every number here is in-sample with respect to the design decisions; Run 5 is the out-of-sample test.

1. On Unique-17 accuracy all neural arms and the three native GBDTs lie within `0.25` points of each other (`78.74%` to `78.97%`). No paired comparison involving `GateTabM` is significant (`p_holm >= 0.25`). RandomForest trails by about one point. On All-23, which keeps `electricity` and `eye_movements`, the GBDTs rank first.
2. KRF raised Unique-17 accuracy by `0.11` points for `GateTabM` and `0.04` for `TabM-mini`. These changes are smaller than the fold-to-fold spread and were not tested. KRF picks its weights on the validation split, so it gets extra selection.
3. `GateTabM v0.5` ties `TabM-mini` with 34% fewer trunk parameters (`492k` vs `742k`). It is ahead on `covertype` (337/334, `27/54` gates zeroed on 334), `house_16H`, `MagicTelescope` and `MiniBooNE`. `Bioresponse` rose from `74.95%` (v0.4) to `77.32%`, but that change was made on this suite after seeing v0.4 results.
4. `TabM-mini` has the better mean rank (`3.44` vs `4.76`) and is ahead on higher-capacity tasks (`jannis`, `Higgs`, `compas`, `pol`), which suggests `GateTabM`'s narrower default widths (`H=128..256`, `M=12..16`) cost accuracy there.
