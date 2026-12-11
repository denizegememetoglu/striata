# Run 6 and Run 7: analysis plan fixed before the runs

Written and committed before any Run 6 or Run 7 result existed. The commit date of this file is the evidence. Anything analysed outside this plan is reported as exploratory.

## Why these runs exist

Runs 4 and 5 showed that `GateTabM v0.5` ties our `TabM-mini` reimplementation and native CatBoost on the primary metric of both suites, with roughly 3.5 times fewer parameters on TabArena-26, and that its MCP gate zeroes many columns on some datasets. Three things are open:

1. A `TabM-mini` shrunk to the same parameter count may tie as well. Then the parameter saving says nothing about the architecture.
2. No ablation on the blind suite shows that the gate changes the score. The datasets with many zeroed gates were picked after seeing Run 5.
3. Every number so far comes from one model seed.

## Arms

| Arm | Definition |
| --- | --- |
| `GateTabM` | Frozen v0.5 defaults. Trunk and +KRF outputs from one fit. |
| `GateTabM-NoGate` | Same code with `use_mcp_gate=False`. |
| `TabM-mini` | Our reimplementation, `k=32`, width 512, 3 layers. |
| `TabM-mini-PM` | Same, width chosen per dataset and fold so the parameter count is as close as possible to `GateTabM` on that fold and at most 5% above it. |

Outer folds and inner 85/15 splits are those of Runs 4 and 5. The model seed is `fold + 1000 * S`. TabArena-26 uses `S = 0..4`, Grinsztajn-23 uses `S = 0..2`. `S = 0` repeats the Run 4 and Run 5 seeds, so it doubles as a reproduction check; we report the largest absolute deviation from the published tables.

## Unit, metrics, tests

The unit of analysis is the dataset. Scores are averaged over folds and seeds first. On Grinsztajn the unit is the Unique-17 clean source cluster used in Run 4.

Primary metric: calibrated mean normalized score (MNS) on TabArena-26, accuracy on Grinsztajn Unique-17. Everything else (AUC, log-loss, ECE, rank, All-23, Blind-25) is secondary and reported without significance claims.

For each comparison we report the mean paired difference, its 95% percentile bootstrap interval over datasets (10,000 resamples), and a two-sided Wilcoxon signed-rank p-value. A difference is called significant only if the Holm-adjusted p is below 0.05 and the interval excludes zero. Holm is applied once, across the six confirmatory comparisons below.

## Confirmatory comparisons

Trunk outputs are used, because KRF attaches to every arm in the same way and had no measurable effect in Run 5.

| ID | Suite | Comparison | Question |
| --- | --- | --- | --- |
| C1 | TabArena-26 | `GateTabM` vs `TabM-mini-PM` | Does a size-matched TabM-mini tie? |
| C2 | Grinsztajn U17 | `GateTabM` vs `TabM-mini-PM` | Same. |
| C3 | TabArena-26 | `GateTabM` vs `GateTabM-NoGate` | Does the gate change the score? |
| C4 | Grinsztajn U17 | `GateTabM` vs `GateTabM-NoGate` | Same. |
| C5 | Distractor, ratio 3 | `GateTabM` vs `GateTabM-NoGate`, score change from ratio 0 | Does the gate reduce the damage from uninformative columns? |
| C6 | Distractor, ratio 3 | `GateTabM` vs `TabM-mini`, score change from ratio 0 | Is `GateTabM` more robust than TabM-mini? |

How each outcome will be read:

- C1 or C2 not significant: the parameter-efficiency claim is dropped. The paper then says a narrow TabM-mini is enough at this data scale.
- C3 and C4 not significant: the gate is described as a feature-selection mechanism that costs nothing, not as a source of accuracy.
- C5 not significant: the robustness claim is dropped.

## Parity statement

"Matches TabM-mini" is claimed only as non-inferiority of `GateTabM` (Trunk) against default `TabM-mini`: the lower end of the 95% interval of the mean difference must lie above -0.005 MNS on TabArena-26 and above -0.25 accuracy points on Grinsztajn U17.

## Distractor experiment

Datasets are all TabArena-26 tasks with at least 2000 rows and at most 40 raw features, chosen by that rule and not by earlier results. Distractors are row-permuted copies of real columns, appended before splitting, at 0, 1 and 3 times the raw feature count. Besides C5 and C6 we report, without tests, the share of distractor features and of real features whose gates are all exactly zero, and LightGBM and XGBoost under the same injection.

## Gate behaviour (descriptive)

Per dataset: share of engineered columns with an exactly zero gate, number of raw features removed entirely, and the Jaccard overlap of the removed set across folds and seeds. The Run 5 observation that `GateTabM` did at least as well as `TabM-mini` on the six datasets with more than a quarter of columns zeroed is re-examined on the new seeds and labelled exploratory, since that subset was chosen after the fact.

## Run 7 (reference baselines)

TabPFN v2, RealMLP with tuned defaults, and TabM-mini from the authors' package run on the TabArena-26 folds with the same inner split and calibration. No hypothesis is attached. These models are expected to lead on this suite, which was built around TabPFN's size limits, and the paper will show them in the main table whatever the outcome.

## Fixed limits of scope

No hyperparameter search for any model: this is a default-against-default comparison and is described that way. Classification only. Timings are end-to-end on different hardware (GPU for neural models, four CPU threads for trees) and are reported as medians without speed claims.
