# Results index

Benchmark and ablation reports in the order the runs were made. Runs 1 to 3 compared against one-hot encoded GBDTs with a fixed number of trees. From Run 4 on, the GBDTs use native categorical handling and early stopping on a validation split shared by all models, which made them clearly stronger.

| Run | Model | Suite and baselines | Main result | Report |
| --- | --- | --- | --- | --- |
| Run 1 | DendroGateNet v0.2.1 | Grinsztajn-23, one-hot fixed-iteration GBDTs | All-23 accuracy 75.93%, 0.88 points above the MLP; GBDTs ahead on Higgs and house_16H | [report](kaggle_v021_grinsztajn_23.md) |
| Run 2 | DendroGateNet v0.3 | Grinsztajn-23, same baselines | All-23 accuracy 74.16%; best model on covertype (334) at 86.03%, overfitting on noisy tables | [report](kaggle_v03_grinsztajn_23.md) |
| Run 3 | DendroGateNet v0.4 | Grinsztajn-23, same baselines | All-23 accuracy 78.08% and Clean-19 accuracy 79.07%, the highest means in that run | [report](kaggle_v04_grinsztajn_23.md) |
| Ablation | v0.4, eight arms | 7 real and 4 synthetic tasks | Replacing dendritic AND units with SwiGLU raised real-task accuracy by 0.19 points and lowered NLL by 0.0023; removing per-member diversity cost 0.95 points | [report](kaggle_v04_loo_ablation.md) |
| Run 4 | GateTabM v0.5 | Grinsztajn-23, native early-stopped GBDTs, TabM-mini, shared 85/15 split | Unique-17 accuracy 78.95%, against 78.97% for TabM-mini + KRF and 78.92% for CatBoost, with no significant differences; 34% fewer trunk parameters than TabM-mini | [report](kaggle_v05_grinsztajn_bossfight.md) |
| Run 5 | GateTabM v0.5, frozen | TabArena-26 (25 datasets unseen in development), same baselines | Calibrated MNS 0.6726, tied with TabM-mini; CatBoost 0.6785, not significantly different; 210k against 726k trunk parameters | [report](kaggle_v05_tabarena26_blind.md) |
