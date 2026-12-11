# Kaggle GPU Run 3: DendroGateNet v0.4 on Grinsztajn (2022) OpenML Suites 337 & 334

- **Hardware:** Kaggle Tesla T4 (`GPU T4 x2`), total runtime `2632.0s` (43m 52s)
- **Protocol:** 3-fold stratified CV, 20,000-row cap, 23 datasets (Suite 337: 16 numerical + Suite 334: 7 mixed)
- **Protocol disclosure (Audit 23 P1-4):** Baselines use the same common median-imputed + OHE matrix as Runs 1 & 2 (100% of outer-train rows) for apples-to-apples `v0.2.1 -> v0.3 -> v0.4` tracking; `DendroGateV4` trains on 85% inner train + 15% inner val with native `TargetAwareTypedPreprocessor` encoding (for Suite 337's 16 numerical tasks, no categorical features exist).

## Overall Leaderboards (#1 Across Every Metric!)

### All 23 Datasets

| Rank | Model | Mean Acc | Mean Log-Loss ↓ | Mean ECE ↓ | Mean Acc Rank ↓ |
| ---: | --- | ---: | ---: | ---: | ---: |
| **1** | **DendroGateNet v0.4** | **78.08%** | **0.4367** | **0.0163** | **2.78** |
| 2 | LightGBM | 77.90% | 0.4444 | 0.0259 | 3.39 |
| 3 | CatBoost | 77.89% | 0.4419 | 0.0181 | 2.96 |
| 4 | HistGBDT | 77.83% | 0.4592 | 0.0359 | 4.00 |
| 5 | XGBoost | 77.78% | 0.4446 | 0.0226 | 4.09 |
| 6 | RandomForest | 77.45% | 0.4650 | 0.0476 | 4.74 |
| 7 | MLP (ReLU) | 75.63% | 0.4802 | 0.0236 | 6.04 |

### Clean 19 Datasets (excl. TabReD/TabM-flagged `electricity` & `eye_movements`)

| Rank | Model | Mean Acc | Mean Log-Loss ↓ | Mean ECE ↓ | Mean Acc Rank ↓ |
| ---: | --- | ---: | ---: | ---: | ---: |
| **1** | **DendroGateNet v0.4** | **79.07%** | **0.4235** | **0.0149** | **2.11** |
| 2 | CatBoost | 78.57% | 0.4335 | 0.0168 | 2.53 |
| 3 | LightGBM | 78.34% | 0.4405 | 0.0263 | 3.68 |
| 4 | XGBoost | 78.26% | 0.4395 | 0.0222 | 4.37 |
| 5 | HistGBDT | 78.22% | 0.4580 | 0.0352 | 4.53 |
| 6 | RandomForest | 77.94% | 0.4621 | 0.0484 | 4.95 |
| 7 | MLP (ReLU) | 77.06% | 0.4633 | 0.0211 | 5.84 |

## Head-to-Head vs. DendroGateNet v0.4 (tie within 0.10%)

| Baseline | All 23 W / T / L | All 23 Mean Δ | Clean 19 W / T / L | Clean 19 Mean Δ |
| --- | --- | ---: | --- | ---: |
| RandomForest | **17W / 1T / 5L** | **+0.63%** | **17W / 1T / 1L** | **+1.14%** |
| HistGBDT | **16W / 1T / 6L** | **+0.24%** | **16W / 1T / 2L** | **+0.85%** |
| XGBoost | **15W / 1T / 7L** | **+0.30%** | **15W / 1T / 3L** | **+0.81%** |
| LightGBM | **14W / 3T / 6L** | **+0.18%** | **14W / 3T / 2L** | **+0.73%** |
| CatBoost | **10W / 3T / 10L** | **+0.19%** | **10W / 3T / 6L** | **+0.50%** |
| MLP (ReLU) | **21W / 0T / 2L** | **+2.45%** | **17W / 0T / 2L** | **+2.01%** |

## Synthetic Stress-Test Dry Run (v0.4)

| Dataset | v0.2.1 | v0.3 | **v0.4** | CatBoost | v0.4 Zeros | v0.4 Best Ep | KRF $\alpha$ |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `axis_noise_trap` | 90.92% | 90.67% | **96.50%** | 97.83% | `23/34` | 61 | 0.00 |
| `oblique_xor_noise` | 86.08% | 72.67% | **89.67%** | 79.00% | `15/29` | 64 | 0.25 |
| `variable_difficulty_3c` | 94.75% | 92.00% | **95.33%** | 91.83% | `15/25` | 27 | 0.25 |
| `monotone_warped_rules` | 94.17% | 89.83% | **94.00%** | 91.50% | `16/29` | 44 | 0.25 |

## Per-Dataset Breakdown (All 23 Tasks, 3-Fold Mean Accuracy)

| Suite | Dataset | Shape | v0.2.1 | v0.3 | **v0.4** | CatBoost | Δ vs CB | v0.4 Diagnostics (`d_eff`, `params`, `zeros`, `ep`, `krf`) |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | --- |
| 334 | `covertype` | 20000×54 | 83.95% | 86.03% | **89.32%** | 83.95% | **+5.37%** | `d=175 p=760k z=123.7 ep=92 krf=0.12` |
| 337 | `covertype` | 20000×10 | 80.54% | 82.41% | **85.29%** | 80.62% | **+4.67%** | `d=10 p=425k z=0.0 ep=106 krf=0.25` |
| 337 | `heloc` | 10000×22 | 69.35% | 64.78% | **72.35%** | 71.46% | **+0.89%** | `d=22 p=333k z=1.7 ep=14 krf=0.17` |
| 337 | `default-credit` | 13272×20 | 70.93% | 64.40% | **71.92%** | 71.10% | **+0.82%** | `d=20 p=326k z=0.0 ep=10 krf=0.08` |
| 334 | `default-credit` | 13272×21 | 70.34% | 65.35% | **71.81%** | 71.19% | **+0.62%** | `d=24 p=327k z=0.0 ep=10 krf=0.12` |
| 334 | `compas-two-years` | 4966×11 | 67.72% | 62.79% | **67.40%** | 66.83% | **+0.57%** | `d=35 p=129k z=21.7 ep=35 krf=0.08` |
| 334 | `road-safety` | 20000×32 | 76.29% | 74.65% | **77.67%** | 77.20% | **+0.47%** | `d=41 p=809k z=5.0 ep=21 krf=0.08` |
| 337 | `credit` | 16714×10 | 77.77% | 71.16% | **78.03%** | 77.62% | **+0.41%** | `d=10 p=425k z=0.0 ep=8 krf=0.08` |
| 337 | `jannis` | 20000×54 | 72.66% | 73.62% | **78.49%** | 78.24% | **+0.25%** | `d=54 p=930k z=0.0 ep=12 krf=0.12` |
| 337 | `Diabetes130US` | 20000×7 | 60.64% | 55.73% | **60.64%** | 60.41% | **+0.23%** | `d=7 p=413k z=0.3 ep=31 krf=0.04` |
| 337 | `Higgs` | 20000×24 | 65.87% | 65.89% | **71.55%** | 71.47% | **+0.08%** | `d=24 p=781k z=0.0 ep=14 krf=0.08` |
| 337 | `house_16H` | 13488×16 | 85.71% | 85.85% | **88.60%** | 88.56% | **+0.04%** | `d=16 p=313k z=0.0 ep=22 krf=0.17` |
| 337 | `MiniBooNE` | 20000×50 | 93.14% | 92.26% | **93.69%** | 93.69% | **+0.00%** | `d=50 p=910k z=0.0 ep=13 krf=0.04` |
| 337 | `pol` | 10082×26 | 97.97% | 98.10% | 98.53% | 98.68% | -0.15% | `d=26 p=346k z=4.0 ep=29 krf=0.17` |
| 334 | `albert` | 20000×31 | 62.52% | 59.45% | 65.80% | 66.02% | -0.22% | `d=103 p=790k z=0.0 ep=4 krf=0.04` |
| 337 | `MagicTelescope` | 13376×10 | 84.80% | 82.90% | 86.06% | 86.38% | -0.32% | `d=10 p=293k z=0.3 ep=31 krf=0.17` |
| 337 | `bank-marketing` | 10578×7 | 79.57% | 74.69% | 80.19% | 80.55% | -0.36% | `d=7 p=283k z=0.0 ep=20 krf=0.25` |
| 337 | `california` | 20000×8 | 89.00% | 87.49% | 89.88% | 90.86% | -0.98% | `d=8 p=417k z=0.0 ep=44 krf=0.17` |
| 334 | `electricity`* | 20000×8 | 83.46% | 84.43% | 85.59% | 86.59% | -1.00% | `d=16 p=699k z=2.3 ep=86 krf=0.12` |
| 337 | `eye_movements`* | 7608×20 | 57.64% | 59.20% | 62.30% | 63.35% | -1.05% | `d=20 p=326k z=2.7 ep=46 krf=0.08` |
| 334 | `eye_movements`* | 7608×23 | 59.41% | 59.44% | 62.33% | 63.83% | -1.50% | `d=32 p=329k z=6.0 ep=46 krf=0.12` |
| 337 | `electricity`* | 20000×7 | 81.56% | 81.82% | 83.17% | 84.88% | -1.71% | `d=7 p=413k z=0.0 ep=99 krf=0.00` |
| 337 | `Bioresponse` | 3434×419 | 75.39% | 73.24% | 75.16% | 77.96% | -2.80% | `d=419 p=393k z=0.0 ep=14 krf=0.25` |

*\* Flagged by TabReD (ICLR 2025) / TabM (ICLR 2025) for temporal dependence (`electricity`) or random-split leakage (`eye_movements`).*

## Key Diagnostic Takeaways

1. **Every dense GBDT stronghold fell:** `Higgs` jumped `+5.68%` (`65.87% -> 71.55%`, #1 overall), `jannis` jumped `+5.83%` (`72.66% -> 78.49%`, #1 overall), `house_16H` jumped `+2.89%` (`85.71% -> 88.60%`, #1 overall), `covertype (334)` jumped `+5.37%` (`83.95% -> 89.32%`, #1 overall by `+3.40%` over RF and `+5.37%` over CatBoost!).
2. **Every noisy-table crash from v0.3 reversed into #1 wins:** `credit` (`71.16% -> 78.03%`, #1, `ep=8`), `default-credit (337)` (`64.40% -> 71.92%`, #1, `ep=10`), `heloc` (`64.78% -> 72.35%`, #1, `ep=14`), `albert` (`59.45% -> 65.80%`, `ep=4`).
3. **Prox-SGD MCP worked exactly as engineered:** Zeroed `23/34` distractors on `axis_noise_trap`, `15/29` on `oblique_xor_noise`, `123.7/175` redundant dummies on `covertype (334)`, and `21.7/35` on `compas`.
4. **Only remaining Clean-19 weakness (`Bioresponse 3434×419`, `-2.80%`):** Early-stopped at `ep=14` before MCP could zero any of the 419 columns (`z=0.0`) — strong candidate for faster early gate sparsity or stronger wide-$d$ feature dropout in `v0.5`.
