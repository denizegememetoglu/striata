# Benchmark Results Index

Chronological log of all GPU benchmark and causal ablation runs on the Grinsztajn et al. (NeurIPS 2022) OpenML classification suites (Suite 337: 16 numerical tasks; Suite 334: 7 mixed categorical + numerical tasks).

| Run | Model / Study | Protocol | All-23 Acc | Clean-19 Acc | Key Outcome | Report |
| --- | --- | --- | ---: | ---: | --- | --- |
| **Run 1** | `DendroGateNet` v0.2.1 | OHE baselines (fixed iter) | 75.93% | — | Beat MLP (`+0.88%`) & RF on geometric tasks; trailed GBDTs on high-signal numericals (`Higgs`, `house_16H`) | [kaggle_v021_grinsztajn_23.md](kaggle_v021_grinsztajn_23.md) |
| **Run 2** | `DendroGateNet` v0.3 | OHE baselines (fixed iter) | 74.16% | — | Won `covertype (334)` `#1` (`86.03%`), crashed on noisy tables due to `min_early_epoch=35`, `freqs std=0.50`, and AdamW+MCP bug | [kaggle_v03_grinsztajn_23.md](kaggle_v03_grinsztajn_23.md) |
| **Run 3** | `DendroGateNet` v0.4 | OHE baselines (fixed iter) | **78.08%** (`#1`) | **79.07%** (`#1`) | `#1` across Acc, Log-Loss (`0.4235`), ECE (`0.0149`), and Rank (`2.11`); verified exact-zero Prox-SGD MCP sparsity | [kaggle_v04_grinsztajn_23.md](kaggle_v04_grinsztajn_23.md) |
| **Ablation** | v0.4 Parallel 8-Arm LOO | 4 synth + 7 real archetypes | — | — | Proved `Dendritic AND` hurt real tables (`+0.19%` when cut to SwiGLU); verified `DNOF+TabM` (`-0.95%`), `MCP` (`-0.29%` non-HDLSS), `PLE_t` (`-0.13%`), `KRF` (`-0.09%`) | [kaggle_v04_loo_ablation.md](kaggle_v04_loo_ablation.md) |
| **Run 4** | **`GateTabM` v0.5 (+ KRF)** | **Fair Boss-Fight (Grinsztajn-23):** Native ES GBDTs, shared `85/15` split, Vanilla `TabM-mini`, dual raw/cal, Unique-17 cluster CIs | *Running* | *Running* | Pushed to Kaggle T4 (`gatetabm-v05-bossfight-benchmark`) after Audit 25 P0/P1 fixes | *Pending* |
| **Run 5** | **`GateTabM` v0.5 (Frozen Blind)** | **Blind Out-of-Sample (TabArena-26, FULL ROWS):** Zero-tweak frozen code on 26 official TabArena-v0.1 tasks (25 zero-overlap), TabArena MNS + Acc + AUC + Cal | *Running* | *Running* | Pushed to Kaggle T4 (`gatetabm-v05-tabarena26-blind`) — true out-of-sample generalization test | *Pending* |
