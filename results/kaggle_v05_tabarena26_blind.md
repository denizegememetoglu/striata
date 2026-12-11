# Kaggle Run 5 results: GateTabM v0.5 blind out-of-sample benchmark (TabArena-26)

Completed on Kaggle GPU T4 using the exact frozen `GateTabM v0.5` codebase with zero model or hyperparameter edits (`gatetabm-v05-tabarena26-blind`, v1 tasks 1 to 10 + v2 tasks 11 to 26 after adding OpenML date-string parsing for `Marketing_Campaign`). All 26 official TabPFNv2-compatible TabArena-v0.1 classification tasks (Erickson et al., NeurIPS 2025, Table B.2) ran on full rows with natural class prevalence, natural missingness, and full multiclass labels (up to 8 classes).

Twenty-five of the 26 tasks have zero overlap with Grinsztajn-23 (only `heloc` overlaps). Both All-26 and Strictly Blind-25 (excluding `heloc`) are reported below.

## Aggregate leaderboards

Primary TabArena metric is Mean Normalized Score (`MNS`): `2 * ROC-AUC - 1` for binary tasks and `1 - NLL / NLL_prior` for multiclass tasks.

### All 26 TabArena-v0.1 classification tasks

| Model | MNS (raw) | MNS (cal) | Acc | AUC | LL (raw) | LL (cal) | ECE (cal) | Mean rank | Fit (s) | Mean params |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `CatBoost (Native)` | 0.6791 | 0.6785 | 85.86% | 0.8667 | 0.3268 | 0.3274 | 0.0229 | 3.81 | 35.8 | - |
| `GateTabM v0.5 + KRF` | 0.6729 | 0.6726 | 85.83% | 0.8646 | 0.3330 | 0.3322 | 0.0223 | 3.73 | 4.9 | 210k |
| `TabM-mini + KRF` | 0.6724 | 0.6726 | 85.71% | 0.8646 | 0.3342 | 0.3325 | 0.0236 | 3.65 | 4.9 | 726k |
| `TabM-mini` | 0.6718 | 0.6726 | 85.71% | 0.8646 | 0.3351 | 0.3328 | 0.0233 | 3.81 | 4.9 | 726k |
| `GateTabM v0.5 (Trunk)` | 0.6723 | 0.6721 | 85.79% | 0.8644 | 0.3338 | 0.3331 | 0.0229 | 3.88 | 4.9 | 210k |
| `XGBoost (Native)` | 0.6656 | 0.6657 | 85.68% | 0.8600 | 0.3327 | 0.3323 | 0.0232 | 5.42 | 0.6 | - |
| `LightGBM (Native)` | 0.6631 | 0.6625 | 85.75% | 0.8584 | 0.3342 | 0.3343 | 0.0233 | 5.23 | 0.4 | - |
| `RandomForest` | 0.6390 | 0.6431 | 85.36% | 0.8522 | 0.3652 | 0.3551 | 0.0335 | 6.46 | 1.3 | - |

Friedman omnibus test (`MNS_cal`): $\chi^2 = 34.14$, $p = 1.62 \times 10^{-5}$.

### Strictly Blind-25 (zero Grinsztajn overlap, excluding heloc)

| Model | MNS (raw) | MNS (cal) | Acc | AUC | LL (cal) | ECE (cal) | Mean rank | Mean params |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `CatBoost (Native)` | 0.6826 | 0.6820 | 86.41% | 0.8695 | 0.3186 | 0.0232 | 3.84 | - |
| `TabM-mini` | 0.6751 | 0.6759 | 86.24% | 0.8674 | 0.3241 | 0.0237 | 3.76 | 725k |
| `TabM-mini + KRF` | 0.6757 | 0.6759 | 86.24% | 0.8674 | 0.3239 | 0.0240 | 3.64 | 725k |
| `GateTabM v0.5 + KRF` | 0.6761 | 0.6757 | 86.36% | 0.8673 | 0.3236 | 0.0227 | 3.80 | 205k |
| `GateTabM v0.5 (Trunk)` | 0.6755 | 0.6752 | 86.32% | 0.8671 | 0.3245 | 0.0233 | 4.00 | 205k |
| `XGBoost (Native)` | 0.6689 | 0.6690 | 86.23% | 0.8627 | 0.3236 | 0.0236 | 5.36 | - |
| `LightGBM (Native)` | 0.6662 | 0.6656 | 86.29% | 0.8611 | 0.3257 | 0.0238 | 5.20 | - |
| `RandomForest` | 0.6415 | 0.6457 | 85.89% | 0.8547 | 0.3470 | 0.0341 | 6.40 | - |

### Multiclass subset (6 tasks, 3 to 8 classes)

| Model | MNS (cal) | Acc | AUC | LL (cal) | ECE (cal) | Mean rank | Mean params |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `CatBoost (Native)` | 0.6449 | 88.13% | 0.9414 | 0.3259 | 0.0245 | 2.83 | - |
| `XGBoost (Native)` | 0.6445 | 88.62% | 0.9398 | 0.3241 | 0.0286 | 3.50 | - |
| `LightGBM (Native)` | 0.6304 | 88.26% | 0.9330 | 0.3364 | 0.0251 | 3.83 | - |
| `GateTabM v0.5 + KRF` | 0.6218 | 87.53% | 0.9338 | 0.3478 | 0.0246 | 4.67 | 183k |
| `GateTabM v0.5 (Trunk)` | 0.6216 | 87.53% | 0.9337 | 0.3480 | 0.0263 | 4.67 | 183k |
| `TabM-mini` | 0.6165 | 86.88% | 0.9309 | 0.3537 | 0.0309 | 5.33 | 837k |
| `TabM-mini + KRF` | 0.6145 | 86.83% | 0.9302 | 0.3553 | 0.0320 | 5.33 | 837k |
| `RandomForest` | 0.6102 | 88.60% | 0.9379 | 0.3561 | 0.0523 | 5.83 | - |

## Paired statistical tests (10,000 bootstrap resamples, Wilcoxon + Holm)

| Suite | Comparison | Metric | W / T / L | Mean delta | 95% CI | p (raw) | p (Holm) |
| --- | --- | --- | --- | ---: | --- | ---: | ---: |
| All-26 | `GateTabM + KRF` vs `LightGBM (Native)` | ROC-AUC | 17W / 5T / 4L | `+0.0062` | `[+0.0010, +0.0110]` | 0.0029 | **0.0147** |
| All-26 | `GateTabM + KRF` vs `XGBoost (Native)` | ROC-AUC | 16W / 3T / 7L | `+0.0046` | `[-0.0012, +0.0098]` | 0.0110 | **0.0442** |
| All-26 | `GateTabM (Trunk)` vs `LightGBM (Native)` | ROC-AUC | 17W / 5T / 4L | `+0.0060` | `[+0.0007, +0.0109]` | 0.0094 | **0.0375** |
| Blind-25 | `GateTabM + KRF` vs `LightGBM (Native)` | ROC-AUC | 16W / 5T / 4L | `+0.0063` | `[+0.0010, +0.0113]` | 0.0046 | **0.0230** |
| All-26 | `GateTabM + KRF` vs `LightGBM (Native)` | MNS (cal) | 17W / 2T / 7L | `+0.0101` | `[-0.0012, +0.0203]` | 0.0163 | 0.0817 |
| All-26 | `GateTabM + KRF` vs `XGBoost (Native)` | MNS (cal) | 17W / 3T / 6L | `+0.0068` | `[-0.0073, +0.0186]` | 0.0254 | 0.1014 |
| All-26 | `GateTabM + KRF` vs `CatBoost (Native)` | MNS (cal) | 12W / 3T / 11L | `-0.0059` | `[-0.0162, +0.0029]` | 0.6348 | 1.0000 |
| All-26 | `GateTabM + KRF` vs `TabM-mini` | MNS (cal) | 11W / 3T / 12L | `-0.0001` | `[-0.0071, +0.0061]` | 0.8809 | 1.0000 |
| All-26 | `GateTabM + KRF` vs `TabM-mini` | Acc | 14W / 5T / 7L | `+0.12%` | `[-0.17%, +0.43%]` | 0.2528 | 0.9890 |

## Per-dataset MNS (calibrated) table

Grinsztajn overlap is marked with `*`.

| Dataset | Shape (C, cat) | CB (Nat) | LGB (Nat) | XGB (Nat) | RF | TabM-mini | TabM+KRF | GateTabM Tr | GateTabM+KRF | Zero gates | s(n,d) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `blood-transfusion` | 748x4 (2, 0) | 0.484 | 0.479 | 0.416 | 0.354 | 0.490 | 0.492 | 0.487 | 0.489 | 0/4 | 1.00 |
| `diabetes` | 768x8 (2, 0) | 0.634 | 0.634 | 0.619 | 0.628 | 0.649 | 0.649 | 0.647 | 0.647 | 0/8 | 1.00 |
| `anneal` | 898x38 (5, 32) | 0.951 | 0.918 | 0.947 | 0.954 | 0.897 | 0.883 | 0.888 | 0.884 | 1/127 | 0.40 |
| `credit-g` | 1000x20 (2, 13) | 0.549 | 0.536 | 0.539 | 0.559 | 0.566 | 0.564 | 0.560 | 0.555 | 0/81 | 0.53 |
| `maternal_health_risk` | 1014x6 (3, 0) | 0.540 | 0.534 | 0.564 | 0.558 | 0.441 | 0.442 | 0.458 | 0.456 | 0/6 | 1.00 |
| `qsar-biodeg` | 1054x41 (2, 5) | 0.849 | 0.834 | 0.848 | 0.853 | 0.855 | 0.853 | 0.858 | 0.857 | 5/57 | 0.65 |
| `website_phishing` | 1353x9 (3, 9) | 0.685 | 0.703 | 0.705 | 0.677 | 0.696 | 0.696 | 0.726 | 0.730 | 1/51 | 0.78 |
| `Fitness_Club` | 1500x6 (2, 3) | 0.616 | 0.580 | 0.578 | 0.544 | 0.617 | 0.619 | 0.622 | 0.622 | 11/22 | 1.00 |
| `MIC` | 1699x111 (8, 94) | 0.356 | 0.288 | 0.316 | 0.260 | 0.343 | 0.343 | 0.332 | 0.332 | 0/1156 | 0.18 |
| `Is-this-a-good-customer` | 1723x13 (2, 8) | 0.429 | 0.317 | 0.363 | 0.373 | 0.452 | 0.455 | 0.387 | 0.388 | 3/35 | 1.00 |
| `Marketing_Campaign` | 2240x25 (2, 8) | 0.802 | 0.788 | 0.789 | 0.766 | 0.812 | 0.811 | 0.809 | 0.810 | 4/40 | 1.00 |
| `hazelnut-spread` | 2400x30 (2, 0) | 0.943 | 0.948 | 0.947 | 0.909 | 0.959 | 0.959 | 0.942 | 0.944 | 0/30 | 1.00 |
| `seismic-bumps` | 2584x15 (2, 4) | 0.552 | 0.494 | 0.535 | 0.495 | 0.545 | 0.546 | 0.543 | 0.543 | 0/23 | 1.00 |
| `splice` | 3190x60 (3, 60) | 0.888 | 0.887 | 0.895 | 0.780 | 0.876 | 0.876 | 0.883 | 0.885 | 0/513 | 0.38 |
| `students_dropout` | 4424x36 (3, 17) | 0.450 | 0.452 | 0.441 | 0.432 | 0.446 | 0.446 | 0.442 | 0.443 | 9/69 | 1.00 |
| `churn` | 5000x19 (2, 4) | 0.850 | 0.833 | 0.817 | 0.834 | 0.842 | 0.842 | 0.847 | 0.851 | 10/24 | 1.00 |
| `polish_bankruptcy` | 5910x64 (2, 0) | 0.912 | 0.908 | 0.912 | 0.812 | 0.913 | 0.913 | 0.913 | 0.913 | 30/113 | 1.00 |
| `taiwanese_bankruptcy` | 6819x94 (2, 0) | 0.883 | 0.885 | 0.878 | 0.883 | 0.882 | 0.882 | 0.884 | 0.884 | 0/94 | 1.00 |
| `NATICUSdroid` | 7491x86 (2, 86) | 0.970 | 0.971 | 0.970 | 0.954 | 0.972 | 0.971 | 0.969 | 0.969 | 0/86 | 1.00 |
| `coil2000_insurance` | 9822x85 (2, 5) | 0.498 | 0.467 | 0.445 | 0.385 | 0.455 | 0.457 | 0.489 | 0.489 | 68/120 | 1.00 |
| `Bank_Customer_Churn` | 10000x10 (2, 4) | 0.737 | 0.722 | 0.722 | 0.694 | 0.736 | 0.736 | 0.734 | 0.733 | 0/14 | 1.00 |
| `heloc*` | 10459x23 (2, 0) | 0.591 | 0.585 | 0.585 | 0.576 | 0.590 | 0.590 | 0.594 | 0.594 | 0/23 | 1.00 |
| `jm1` | 10885x21 (2, 0) | 0.473 | 0.474 | 0.481 | 0.484 | 0.459 | 0.466 | 0.456 | 0.466 | 0/26 | 1.00 |
| `E-CommereShipping` | 10999x10 (2, 4) | 0.484 | 0.470 | 0.472 | 0.475 | 0.475 | 0.475 | 0.486 | 0.483 | 19/24 | 1.00 |
| `online_shoppers` | 12330x17 (2, 6) | 0.863 | 0.865 | 0.864 | 0.846 | 0.864 | 0.864 | 0.865 | 0.865 | 42/57 | 1.00 |
| `in_vehicle_coupon` | 12684x24 (2, 22) | 0.654 | 0.653 | 0.663 | 0.633 | 0.655 | 0.655 | 0.653 | 0.654 | 0/118 | 1.00 |

## Takeaways

These replace the first version of this section, which overstated the result.

1. On the primary metric (calibrated MNS) native CatBoost is highest (`0.6785`). `GateTabM` (+KRF `0.6726`, Trunk `0.6721`) and `TabM-mini` (`0.6726`) tie with each other, and neither differs significantly from CatBoost (`p_holm = 1.0`). The frozen v0.5 defaults held up on 25 unseen datasets but did not beat the strongest baseline.
2. Against LightGBM and XGBoost, `GateTabM + KRF` has higher calibrated MNS (`+0.0101`, `+0.0068`), but neither difference survives Holm (`p_holm = 0.082`, `0.101`). The ROC-AUC differences do pass Holm (`0.0147`, `0.0442`). AUC is a secondary metric, MNS equals `2*AUC - 1` on the 20 binary tasks, the Holm family here covers only the baselines within one metric, and the bootstrap interval against XGBoost contains zero. `TabM-mini` has the same mean AUC (`0.8646`), so the AUC gap is not specific to `GateTabM`. No significant win is claimed.
3. `GateTabM` matches `TabM-mini` on MNS with about 3.5x fewer trunk parameters (`210k` vs `726k` on average). Whether a `TabM-mini` of the same size also matches is open and is tested in Run 6. On the six multiclass tasks `GateTabM` is ahead of `TabM-mini` (`0.6218` vs `0.6165`) and behind all three GBDTs.
4. The MCP gate zeroes more than a quarter of the engineered columns on six datasets (`coil2000_insurance` 68/120, `E-CommereShipping` 19/24, `online_shoppers` 42/57, `Fitness_Club` 11/22, `churn` 10/24, `polish_bankruptcy` 30/113). On these six, `GateTabM (Trunk)` is level with or above `TabM-mini` (mean `+0.009` MNS). The subset was picked after seeing the results and this run has no gate-off control, so the observation is exploratory. Run 6 adds the ablation. `GateTabM` also loses clearly on some datasets, for example `Is-this-a-good-customer` (`0.387` vs `0.452`) and `hazelnut-spread` (`0.942` vs `0.959`).
5. KRF changed calibrated MNS by `+0.0005` for `GateTabM` and `0.0000` for `TabM-mini`, and lowered `TabM-mini`'s multiclass score. KRF also picks its mixing weights on the validation split that early stopping and calibration already use, which gives it extra selection. We treat it as having no measurable effect.
6. Mean fit times are not a speed comparison: CatBoost's mean (`35.8 s`) is dominated by `MIC`, the neural models ran on a T4 GPU and the GBDTs on four CPU threads.
