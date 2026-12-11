# Kaggle GPU Run 2: DendroGateNet v0.3 on Grinsztajn (2022) OpenML Suites 337 & 334

- **Hardware:** Kaggle Tesla T4 (`GPU T4 x2`), total runtime `2743.9s` (45m 44s)
- **Protocol:** 3-fold stratified CV, 20,000-row cap, 23 datasets (Suite 337: 16 numerical + Suite 334: 7 mixed)

## Overall Leaderboard (23 Datasets, 3-Fold Mean Accuracy)

| Model | Mean Acc | Median Acc | Mean Rank |
| --- | ---: | ---: | ---: |
| LightGBM | **77.90%** | 77.87% | 2.87 |
| CatBoost | 77.89% | 77.96% | **2.52** |
| HistGBDT | 77.83% | 77.70% | 3.39 |
| XGBoost | 77.78% | **78.01%** | 3.48 |
| RandomForest | 77.45% | 77.20% | 4.04 |
| *DendroGateNet v0.2.1 (Run 1)* | *75.93%* | *—* | *—* |
| MLP (ReLU) | 75.63% | 75.24% | 5.43 |
| **DendroGateNet v0.3** | **74.16%** | **73.62%** | **6.26** |

## Head-to-Head vs. DendroGateNet v0.3 (23 Datasets, eps=0.1%)

| Baseline | W / T / L (DendroGateV3) | Mean Acc Delta |
| --- | --- | ---: |
| MLP (ReLU) | 7W / 0T / 16L | -1.47% |
| RandomForest | 2W / 0T / 21L | -3.29% |
| XGBoost | 2W / 0T / 21L | -3.62% |
| HistGBDT | 2W / 0T / 21L | -3.67% |
| CatBoost | 2W / 0T / 21L | -3.73% |
| LightGBM | 2W / 0T / 21L | -3.74% |

## Synthetic Dry-Run Comparison (with Gate Diagnostics)

| Dataset | v0.2.1 (2-seed) | **v0.3** | CatBoost | v0.3 Gates (`g_inf` / `g_noise`) |
| --- | ---: | ---: | ---: | --- |
| `axis_noise_trap` | 90.92% | 90.67% | 97.83% | `0.88 / 0.75` *(noise never shrunk!)* |
| `oblique_xor_noise` | **86.08%** | 72.67% | 79.00% | `0.92 / 0.84` *(noise climbed to flat zone!)* |
| `variable_difficulty_3c` | **94.75%** | 92.00% | 91.83% | `0.87 / 0.74` |
| `monotone_warped_rules` | **94.17%** | 89.83% | 91.50% | `0.92 / 0.76` |

## Per-Dataset Breakdown: v0.2.1 vs. v0.3 vs. CatBoost

| Suite | Dataset | Shape | v0.2.1 | **v0.3** | Δ (v0.3 − v0.2.1) | CatBoost | Δ vs CatBoost |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| 334 | `covertype` | 20000×54 | 83.95% | **86.03%** | **+2.08%** | 83.95% | **+2.08%** *(**#1 overall**)* |
| 337 | `covertype` | 20000×10 | 80.54% | **82.41%** | **+1.87%** | 80.62% | **+1.79%** *(**#2 overall**)* |
| 337 | `eye_movements`* | 7608×20 | 57.64% | 59.20% | **+1.56%** | 63.35% | -4.15% |
| 334 | `electricity`* | 20000×8 | 83.46% | 84.43% | **+0.97%** | 86.59% | -2.16% |
| 337 | `jannis` | 20000×54 | 72.66% | 73.62% | **+0.96%** | 78.24% | -4.62% |
| 337 | `electricity`* | 20000×7 | 81.56% | 81.82% | **+0.26%** | 84.88% | -3.06% |
| 337 | `house_16H` | 13488×16 | 85.71% | 85.85% | **+0.14%** | 88.56% | -2.71% |
| 337 | `pol` | 10082×26 | 97.97% | 98.10% | **+0.13%** | 98.68% | -0.58% |
| 334 | `eye_movements`* | 7608×23 | 59.41% | 59.44% | +0.03% | 63.83% | -4.39% |
| 337 | `Higgs` | 20000×24 | 65.87% | 65.89% | +0.02% | 71.47% | -5.58% |
| 337 | `MiniBooNE` | 20000×50 | 93.14% | 92.26% | -0.88% | 93.69% | -1.43% |
| 337 | `california` | 20000×8 | 89.00% | 87.49% | -1.51% | 90.86% | -3.37% |
| 334 | `road-safety` | 20000×32 | 76.29% | 74.65% | -1.64% | 77.20% | -2.55% |
| 337 | `MagicTelescope` | 13376×10 | 84.80% | 82.90% | -1.90% | 86.38% | -3.48% |
| 337 | `Bioresponse` | 3434×419 | 75.39% | 73.24% | -2.15% | 77.96% | -4.72% |
| 334 | `albert` | 20000×31 | 62.52% | 59.45% | -3.07% | 66.02% | -6.57% |
| 337 | `heloc` | 10000×22 | 69.35% | 64.78% | -4.57% | 71.46% | -6.68% |
| 337 | `bank-marketing` | 10578×7 | 79.57% | 74.69% | -4.88% | 80.55% | -5.86% |
| 337 | `Diabetes130US` | 20000×7 | 60.64% | 55.73% | -4.91% | 60.41% | -4.68% |
| 334 | `compas-two-years` | 4966×11 | 67.72% | 62.79% | -4.93% | 66.83% | -4.04% |
| 334 | `default-credit` | 13272×21 | 70.34% | 65.35% | -4.99% | 71.19% | -5.84% |
| 337 | `default-credit` | 13272×20 | 70.93% | 64.40% | -6.53% | 71.10% | -6.70% |
| 337 | `credit` | 16714×10 | 77.77% | 71.16% | -6.61% | 77.62% | -6.46% |

*\* Flagged by TabReD (ICLR 2025) / TabM (ICLR 2025) for temporal dependence (`electricity`) or random-split leakage (`eye_movements`).*

## Forensic Diagnosis: Why v0.3 Split Sharply into Big Wins (`covertype +2.1%`) vs. Severe Overfitting (`credit -6.6%`)

1. **`min_early_epoch = 35` Overfitting Trap (Primary Cause of the `-4.5%` to `-6.6%` Crashes):**
   - Low-Bayes-accuracy / noisy tables (`credit`, `default-credit`, `heloc`, `bank-marketing`, `Diabetes130US`, `compas`, `albert`, `Bioresponse`) peak in validation NLL around epochs 8–20 under `lr=3e-3` and `690k–1.25M` parameters. Refusing to record `best_state` until epoch 35 forced every noisy table to restore an already heavily overfit checkpoint.
   - By contrast, on high-signal geometric `covertype (334 & 337)` where deep training does not overfit before epoch 35, v0.3 surged **`+2.08%` / `+1.87%`**, finishing **#1 overall** on `covertype (334)` (`86.03%` vs CatBoost `83.95%`, LightGBM `84.40%`, RF `85.92%`) and beating CatBoost/XGBoost/LightGBM/HistGBDT on `covertype (337)`.
2. **High-Frequency Periodic Ringing (`freqs ~ N(0, 0.50)`):** `2*pi*0.5*x` injected violent random oscillations at epoch 0, helping the model memorize noisy training rows on `credit`/`california`/`Bioresponse`.
3. **Audit 13 Confirmed to Two Decimal Places (`g_noise = 0.74–0.84`):** AdamW momentum + Euclidean MCP prox initialized at `0.75` (near flat point `0.84`) never shrank a single distractor to zero — on `oblique_xor_noise`, noise gates literally climbed to `0.84` and crashed accuracy from `86.08%` to `72.67%`.
4. **Unmasked `ctx_in` Leakage + Fake Tree Head + Fixed Overbuilt Capacity (`690k–1.25M` params).**
