# Kaggle GPU Run 1: DendroGateNet v0.2.1 on Grinsztajn (2022) OpenML Suites 337 & 334

- **Hardware:** Kaggle Tesla T4 (`GPU T4 x2`), total runtime `1819.2s` (30m 19s)
- **Protocol:** 3-fold stratified CV, 20,000-row cap, 23 datasets (Suite 337: 16 numerical + Suite 334: 7 mixed)

## Head-to-Head vs. DendroGateNet v0.2.1 (23 Datasets, eps=0.1%)

| Baseline | W / T / L (DendroGateNet) | Mean Acc Delta |
| --- | --- | ---: |
| MLP (ReLU) | **11W / 4T / 8L** | **+0.29%** |
| RandomForest | 5W / 0T / 18L | -1.53% |
| XGBoost | 5W / 0T / 18L | -1.85% |
| HistGBDT | 3W / 2T / 18L | -1.91% |
| CatBoost | 3W / 2T / 18L | -1.96% |
| LightGBM | 3W / 1T / 19L | -1.97% |

## Per-Dataset Breakdown (3-Fold Mean Test Accuracy)

| Suite | Dataset | Shape | RF | HistGBDT | MLP | **DendroGateNet v0.2.1** | XGBoost | LightGBM | CatBoost | Δ vs CatBoost |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 337 | `credit` | 16714×10 | 77.20% | 77.70% | 75.24% | **77.77%** | 77.50% | 77.28% | 77.62% | **+0.15%** |
| 334 | `compas-two-years` | 4966×11 | 62.55% | 64.46% | 67.30% | **67.72%** | 66.45% | 65.40% | 66.83% | **+0.89%** |
| 337 | `Diabetes130US` | 20000×7 | 56.02% | 60.34% | 60.76% | **60.64%** | 59.39% | 59.10% | 60.41% | **+0.23%** |
| 334 | `covertype` | 20000×54 | 85.92% | 85.36% | 83.94% | 83.95% | 83.19% | 84.40% | 83.95% | +0.00% |
| 337 | `covertype` | 20000×10 | 83.15% | 81.52% | 79.97% | 80.54% | 80.75% | 81.20% | 80.62% | -0.08% |
| 337 | `default-credit` | 13272×20 | 70.28% | 70.03% | 71.02% | 70.93% | 70.80% | 71.01% | 71.10% | -0.17% |
| 337 | `MiniBooNE` | 20000×50 | 92.64% | 93.31% | 92.07% | 93.14% | 93.52% | 93.49% | 93.69% | -0.55% |
| 337 | `pol` | 10082×26 | 98.22% | 98.59% | 98.29% | 97.97% | 98.45% | 98.57% | 98.68% | -0.71% |
| 334 | `default-credit` | 13272×21 | 70.78% | 70.27% | 69.80% | 70.34% | 70.86% | 71.07% | 71.19% | -0.85% |
| 334 | `road-safety` | 20000×32 | 76.77% | 76.85% | 75.12% | 76.29% | 76.67% | 77.31% | 77.20% | -0.91% |
| 337 | `bank-marketing` | 10578×7 | 79.85% | 79.77% | 78.55% | 79.57% | 80.41% | 80.08% | 80.55% | -0.98% |
| 337 | `MagicTelescope` | 13376×10 | 85.92% | 85.89% | 84.72% | 84.80% | 85.93% | 86.09% | 86.38% | -1.58% |
| 337 | `california` | 20000×8 | 89.60% | 90.46% | 87.88% | 89.00% | 90.69% | 90.73% | 90.86% | -1.86% |
| 337 | `heloc` | 10000×22 | 71.67% | 70.65% | 71.51% | 69.35% | 71.17% | 71.48% | 71.46% | -2.11% |
| 337 | `Bioresponse` | 3434×419 | 78.74% | 78.36% | 75.63% | 75.39% | 78.19% | 77.87% | 77.96% | -2.57% |
| 337 | `house_16H` | 13488×16 | 88.07% | 88.19% | 86.63% | 85.71% | 88.38% | 88.35% | 88.56% | -2.85% |
| 334 | `electricity` | 20000×8 | 87.26% | 88.43% | 79.87% | 83.46% | 87.40% | 87.92% | 86.59% | -3.13% |
| 337 | `electricity` | 20000×7 | 85.73% | 86.09% | 78.68% | 81.56% | 85.14% | 85.95% | 84.88% | -3.32% |
| 334 | `albert` | 20000×31 | 65.71% | 65.59% | 63.56% | 62.52% | 65.44% | 65.84% | 66.02% | -3.50% |
| 334 | `eye_movements` | 7608×23 | 64.20% | 65.06% | 59.15% | 59.41% | 64.97% | 64.39% | 63.83% | -4.42% |
| 337 | `jannis` | 20000×54 | 77.17% | 77.68% | 74.64% | 72.66% | 78.01% | 77.90% | 78.24% | -5.58% |
| 337 | `Higgs` | 20000×24 | 70.53% | 71.17% | 67.55% | 65.87% | 71.13% | 71.35% | 71.47% | -5.60% |
| 337 | `eye_movements` | 7608×20 | 63.38% | 64.39% | 57.64% | 57.64% | 64.42% | 64.83% | 63.35% | -5.71% |

## Forensic Diagnosis (Root Causes of the `-1.96%` Gap)

1. **Capacity / Depth-1 Bottleneck + Convex $\ell_1$ Starvation (`Higgs -5.6%`, `jannis -5.6%`, `albert -3.5%`, `house_16H -2.9%`, `heloc -2.1%`):** Even a plain 2-layer `(128, 128)` ReLU MLP beat v0.2.1 on all 5 of these dense datasets because v0.2.1 has only ONE layer of 64 sharp-annealed sigmoid products AND convex $\ell_1$ gate shrinkage (`gate_l1=0.08`) that starves informative features when most columns carry signal.
2. **Coarse 8-bin PLE Blurring High-Frequency Thresholds (`eye_movements -5.7%`, `electricity -3.3%`):** Both MLP and v0.2.1 struggled where fine local intervals matter; Gorishniy's learned Periodic + fine PLE (`PLR`, 24-32 bins) directly fixes this.
3. **Audit 10 Bugs Active During This Run:** Binary OHE dummies were expanded 9× in PLE (`albert`, `covertype`), median imputation stripped NaN missingness flags before reaching `DendroGateNet`, and early-stopping validation was unstratified.
