# Run 2 (v0.3) on Grinsztajn-23

Run 2 evaluated DendroGateNet v0.3 on 23 Grinsztajn OpenML tasks using a Kaggle T4, 3-fold stratified cross-validation, a 20,000-row cap, and the baselines shown in the tables. The GBDT baselines in this run used one-hot encoding and a fixed number of trees. Run 4 replaced them with native-categorical early-stopped versions, so read the rankings here in that context.

| Model | Mean Acc | Median Acc | Mean Rank |
| --- | ---: | ---: | ---: |
| LightGBM | 77.90% | 77.87% | 2.87 |
| CatBoost | 77.89% | 77.96% | 2.52 |
| HistGBDT | 77.83% | 77.70% | 3.39 |
| XGBoost | 77.78% | 78.01% | 3.48 |
| RandomForest | 77.45% | 77.20% | 4.04 |
| *DendroGateNet v0.2.1 (Run 1)* | *75.93%* | *-* | *-* |
| MLP (ReLU) | 75.63% | 75.24% | 5.43 |
| DendroGateNet v0.3 | 74.16% | 73.62% | 6.26 |

| Baseline | W / T / L (DendroGateV3) | Mean Acc Delta |
| --- | --- | ---: |
| MLP (ReLU) | 7W / 0T / 16L | -1.47% |
| RandomForest | 2W / 0T / 21L | -3.29% |
| XGBoost | 2W / 0T / 21L | -3.62% |
| HistGBDT | 2W / 0T / 21L | -3.67% |
| CatBoost | 2W / 0T / 21L | -3.73% |
| LightGBM | 2W / 0T / 21L | -3.74% |

| Dataset | v0.2.1 (2-seed) | v0.3 | CatBoost | v0.3 Gates (`g_inf` / `g_noise`) |
| --- | ---: | ---: | ---: | --- |
| `axis_noise_trap` | 90.92% | 90.67% | 97.83% | `0.88 / 0.75` *(noise gate remained high)* |
| `oblique_xor_noise` | 86.08% | 72.67% | 79.00% | `0.92 / 0.84` *(noise gate moved to the flat zone)* |
| `variable_difficulty_3c` | 94.75% | 92.00% | 91.83% | `0.87 / 0.74` |
| `monotone_warped_rules` | 94.17% | 89.83% | 91.50% | `0.92 / 0.76` |

| Suite | Dataset | Shape | v0.2.1 | v0.3 | Δ (v0.3 − v0.2.1) | CatBoost | Δ vs CatBoost |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| 334 | `covertype` | 20000×54 | 83.95% | 86.03% | +2.08% | 83.95% | +2.08% *(rank 1 overall)* |
| 337 | `covertype` | 20000×10 | 80.54% | 82.41% | +1.87% | 80.62% | +1.79% *(rank 2 overall)* |
| 337 | `eye_movements`* | 7608×20 | 57.64% | 59.20% | +1.56% | 63.35% | -4.15% |
| 334 | `electricity`* | 20000×8 | 83.46% | 84.43% | +0.97% | 86.59% | -2.16% |
| 337 | `jannis` | 20000×54 | 72.66% | 73.62% | +0.96% | 78.24% | -4.62% |
| 337 | `electricity`* | 20000×7 | 81.56% | 81.82% | +0.26% | 84.88% | -3.06% |
| 337 | `house_16H` | 13488×16 | 85.71% | 85.85% | +0.14% | 88.56% | -2.71% |
| 337 | `pol` | 10082×26 | 97.97% | 98.10% | +0.13% | 98.68% | -0.58% |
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

## Notes

- The aggregate accuracy was lower than in Run 1.
- This run exposed overfitting and gate-update problems that later versions addressed.
