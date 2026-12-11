# Benchmark results index

Log of GPU benchmark and ablation runs on the Grinsztajn et al. (NeurIPS 2022) OpenML classification suites (Suite 337: 16 numerical tasks; Suite 334: 7 mixed tasks) and TabArena-v0.1 (NeurIPS 2025).

| Run | Model / study | Protocol | All-23 Acc | Clean-19 Acc | Outcome | Report |
| --- | --- | --- | ---: | ---: | --- | --- |
| Run 1 | `DendroGateNet` v0.2.1 | OHE baselines (fixed iter) | 75.93% | - | Beat MLP (`+0.88%`) and RF on geometric tasks; trailed GBDTs on high-signal numericals (`Higgs`, `house_16H`) | [kaggle_v021_grinsztajn_23.md](kaggle_v021_grinsztajn_23.md) |
| Run 2 | `DendroGateNet` v0.3 | OHE baselines (fixed iter) | 74.16% | - | Finished first on `covertype (334)` (`86.03%`); overfit noisy tables due to `min_early_epoch=35`, `freqs std=0.50`, and AdamW+MCP interaction | [kaggle_v03_grinsztajn_23.md](kaggle_v03_grinsztajn_23.md) |
| Run 3 | `DendroGateNet` v0.4 | OHE baselines (fixed iter) | 78.08% (#1) | 79.07% (#1) | First across Acc, Log-Loss (`0.4235`), ECE (`0.0149`), and Rank (`2.11`); verified exact-zero Prox-SGD MCP sparsity | [kaggle_v04_grinsztajn_23.md](kaggle_v04_grinsztajn_23.md) |
| Ablation | v0.4 parallel 8-arm LOO | 4 synth + 7 real archetypes | - | - | Cutting `Dendritic AND` to SwiGLU improved real Acc (`+0.19%`) and NLL (`-0.0023`); `DNOF+TabM` (`-0.95%`), `MCP` (`-0.29%` non-HDLSS), `PLE_t` (`-0.13%`), and `KRF` (`-0.09%`) all contributed | [kaggle_v04_loo_ablation.md](kaggle_v04_loo_ablation.md) |
| Run 4 | `GateTabM` v0.5 (+ KRF) | Fair Boss-Fight (Grinsztajn-23): native ES GBDTs, shared `85/15` split, Vanilla `TabM-mini`, dual raw/cal, Unique-17 cluster CIs | 78.08% | 79.00% (#1) | Clean-19 #1 (`79.00%`, AUC `0.8565`); Unique-17 parity with `TabM-mini + KRF` (`78.95%` vs `78.97%`, 34% fewer params) and ahead of native CatBoost (`78.92%`), LightGBM (`78.78%`), XGBoost (`78.74%`) | [kaggle_v05_grinsztajn_bossfight.md](kaggle_v05_grinsztajn_bossfight.md) |
| Run 5 | `GateTabM` v0.5 (frozen blind) | Blind out-of-sample (TabArena-26, full rows): zero-tweak frozen code on 26 TabArena-v0.1 tasks (25 zero-overlap), TabArena MNS, Acc, AUC, calibration | Running | Running | Queued on Kaggle T4 (`gatetabm-v05-tabarena26-blind`) | Pending |
