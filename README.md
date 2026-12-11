# neuro-decision

Neuroscience-grounded mathematical formulations for machine decision-making — exploring why tree ensembles (RF / GBDT) still dominate structured decisions, why vanilla transformers waste compute on static forward passes, and what better decision primitives look like.

## The Core Problem

Modern ML is oddly split between two incomplete paradigms:

| Paradigm | What it gets right | What it misses |
| --- | --- | --- |
| **Trees (RF / GBDT)** | Sharp discontinuous boundaries, hard conditional routing, immunity to uninformative distractor features, sequential residual correction | Axis-aligned splits struggle on oblique/compositional geometry, static single-pass inference, no working memory or iterative deliberation |
| **Neural / Transformers** | Compositional representations, oblique geometry, associative lookup (modern Hopfield-like attention) | Smooth spectral bias, dense mixing of noisy features, fixed compute per sample/token, frozen weights at inference |

Biological decision-making does not look like either of these in isolation. It combines **inhibitory feature gating** (suppressing noise before it enters computation), **iterative evidence accumulation** (spending more time on ambiguous inputs and exiting early on easy ones), **error-driven hierarchical routing** (passing surprise rather than redundant activations), and **fast contextual plasticity**.

## Four Formulations Under Investigation

Full mathematical derivations live in [docs/formulations.md](docs/formulations.md):

1. **Basal Ganglia Go/NoGo Gating** — sparse inhibitory feature selection + sharp conditional routing over oblique projections (tree-like noise immunity without axis-aligned brittleness).
2. **Leaky Competing Accumulators (LCA / Drift-Diffusion)** — recurrent evidence accumulation with lateral inhibition and thresholded early exit (adaptive compute per decision).
3. **Predictive Coding Residual Routing** — unifies GBDT residual boosting with cortical predictive coding by propagating precision-weighted prediction errors.
4. **Fast Contextual Weights** — local online/in-context weight modulation (delta-rule / Hebbian updates) rather than static inference weights.

## Implemented Prototypes

- **v0.1 — `StriatalGatedLCA`** ([lca_gated.py](src/neuro_decision/models/lca_gated.py)): Go/NoGo feature gate + sharp oblique projections + top-down predictive-error Leaky Competing Accumulator with margin early exit.
- **v0.2 — `PLEDendroTropical`** ([ple_dendrotropical.py](src/neuro_decision/models/ple_dendrotropical.py)): Quantile PLE + Go/NoGo + DNOF diverse gates + dendritic conjunctions + tropical margin + TabM BatchEnsemble (with full ablation flags).
- **v0.2.1 — `DendroGateNet`** ([ple_dendrotropical.py](src/neuro_decision/models/ple_dendrotropical.py), PyTorch GPU port in [dendrogate_torch.py](src/neuro_decision/models/dendrogate_torch.py)): Ablation-pruned winner — **RankGauss $\Phi^{-1}(u)$ + PLE** front-end + Go/NoGo sparse gate + DNOF per-member diverse gates + dendritic AND-conjunctions + TabM BatchEnsemble + plain linear readout (tropical head dropped).
- **v0.3 — `DendroGateNetV3Torch`** ([dendrogate_torch.py](src/neuro_decision/models/dendrogate_torch.py)): Typed continuous/binary preprocessor, RankGauss + 16-bin PLE + PLR periodic embeddings, global/conditional/DNOF gates, 3-layer Pre-LN Residual Dendritic-TabM trunk, and parallel ReLU-softmax residual head (audited in [13-v03-ruthless-audit.md](research/13-v03-ruthless-audit.md); Kaggle Run 2 results in [kaggle_v03_grinsztajn_23.md](results/kaggle_v03_grinsztajn_23.md)).
- **v0.4 — `DendroGateNetV4Torch`** ([dendrogate_v4_torch.py](src/neuro_decision/models/dendrogate_v4_torch.py), [preprocessing.py](src/neuro_decision/models/preprocessing.py)): Target-aware 1D tree `PLE_t` + tie-aware midranks + `log1p` tails + 5-fold OOF categorical target encoding, true Proximal-SGD MCP global gate (AdamW-free, `ctx_in` cut), post-gate additive GAM linear skip, TabM-mini Rademacher diversity, inner-train adaptive capacity tiers, epoch-0 early stopping, and validation-calibrated confidence-gated `Kernel Residual Flow (KRF)` (pre-ship audited in [23-v04-pre-ship-audit.md](research/23-v04-pre-ship-audit.md)).

## Quick Start

```bash
# Local CPU synthetic suite & gradient verification
PYTHONPATH=src python3 -m neuro_decision.benchmark
PYTHONPATH=src python3 -m neuro_decision.ablation
PYTHONPATH=src python3 tests/test_lca_gradients.py
PYTHONPATH=src python3 tests/test_ple_dendrotropical_gradients.py

# Evren / GPU OpenML Grinsztajn benchmark (requires torch + openml + optional xgb/lgbm/catboost)
PYTHONPATH=src python3 scripts/run_grinsztajn_evren.py --dry-run
PYTHONPATH=src python3 scripts/run_grinsztajn_evren.py --suite 337 334 --folds 3
```

## Synthetic Stress-Test Results (Untuned)

| Dataset | RandomForest | HistGBDT | MLP (ReLU) | SG-LCA (v0.1) | PLE-DendroTrop (v0.2, 2-seed) | **DendroGateNet (v0.2.1, 2-seed)** |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `axis_noise_trap` (30 distractors) | 91.67% | **97.50%** | 68.83% | 79.00% | 91.50% | 90.92% |
| `oblique_xor_noise` (25 distractors) | 69.83% | 78.00% | 57.00% | 78.50% | 82.83% | **86.08%** |
| `variable_difficulty_3c` (20 distractors) | 85.67% | 92.00% | 88.17% | **97.67%** | 94.25% | 94.75% |
| `monotone_warped_rules` (exp/sinh/x^3 + 25 distractors) | 89.50% | 92.33% | 71.00% | 80.67% | 92.92% | **94.17%** |
| **Mean (4 tasks)** | 84.17% | 89.96% | 71.25% | 83.96% | 90.38% | **91.48%** |

## Leave-One-Out Causal Ablation (v0.2, 2-Seed Mean)

Negative $\Delta$ means removing that component **hurt** accuracy (i.e., the component earned its keep).

| Variant | `axis_noise_trap` | `oblique_xor` | `var_diff_3c` | `monotone_warped` | Mean | Mean $\Delta$ |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| **Full v0.2** | 91.50% | 82.83% | 94.25% | 92.92% | 90.38% | base |
| `- Go/NoGo gate` | 89.17% (-2.33%) | 77.08% (-5.75%) | 91.50% (-2.75%) | 90.08% (-2.83%) | 86.96% | **-3.42%** |
| `- DNOF div gate` | 91.17% (-0.33%) | 81.33% (-1.50%) | 93.08% (-1.17%) | 92.92% (+0.00%) | 89.62% | **-0.75%** |
| `- Dendritic AND` | 92.00% (+0.50%) | 82.75% (-0.08%) | 93.42% (-0.83%) | 90.83% (-2.08%) | 89.75% | **-0.63%** |
| `- Quantile PLE` | 88.50% (-3.00%) | 85.83% (+3.00%) | 96.67% (+2.42%) | 89.58% (-3.33%) | 90.15% | -0.23% *(bimodal!)* |
| `- TabM (M=1)` | 91.92% (+0.42%) | 82.33% (-0.50%) | 94.25% (+0.00%) | 92.25% (-0.67%) | 90.19% | -0.19% |
| `- Tropical head` | 91.42% (-0.08%) | 84.33% (+1.50%) | 92.83% (-1.42%) | 94.00% (+1.08%) | **90.65%** | **+0.27%** *(cut!)* |

**Key causal findings:**
1. **Go/NoGo sparse gate (`-3.42%`)** is the single biggest driver across every task.
2. **DNOF per-member diverse gating (`-0.75%`)** and **Dendritic AND (`-0.63%`, `-2.08%` on warped conjunctions)** both contribute real signal.
3. **Quantile PLE is sharply bimodal:** `+3.00% / +3.33%` on discontinuous/warped rules, but `-3.00% / -2.42%` on linear-oblique Gaussian tasks because uniform CDF rank $u_j$ warps Gaussian linearity. Replacing centered $2u_j-1$ with **RankGauss $\Phi^{-1}(u_j)$ + PLE** should capture both regimes simultaneously.
4. **Tropical head (`+0.27%` when removed)** did not pull its weight — replace with a plain linear readout.

## Layout

```text
docs/
  formulations.md          # Core mathematical definitions & open hypotheses
research/
  00-master-synthesis.md              # Wave 1 synthesis & initial 4-stage roadmap
  01-neuro-dynamical-math.md          # Human neuro & dynamical systems
  02-decision-geometry-math.md        # Spectral bias, tropical, tensors, splines, PFNs
  03-sota-tabular-decision-survey.md  # Empirical tabular & sequence SOTA audit + DNOF
  04-control-physics-optimization.md  # Hopfield, Ortega-Braun, OptNet, LISTA, Hedge
  05-nonhuman-bio-decisions.md        # Slime mold, fly LSH, bee quorum, immune, chemotaxis
  06-biochem-gene-reaction-networks.md # Kinetic proofreading, MWC allostery, Hill GRNs, CRNs
  07-category-algebra-sheaf-logic.md  # t-norms, cellular sheaves, hyperbolic/ultrametric, FCA, ICP
  08-econ-market-social-choice-math.md # Rational inattention, markets, auctions, Condorcet, SPRT
  09-quantum-wave-signal-geometry.md  # Born POVM, SCAD/MCP/Group-IHT, wavelets, Kuramoto
  10-ruthless-critique-and-v03-blueprints.md # Mathematical audit of v0.2.1 & 3 v0.3 blueprints
  11-frontier-2025-2026-paper-hunt.md # 12 verified 2025-2027 frontier papers (DNOF, DTSemNet, ...)
  12-grand-cross-domain-catalog.md    # Grand 11-agent cross-domain synthesis & next sequence
  13-v03-ruthless-audit.md            # Pre-run math & code audit of v0.3 + ranked fixes
  14-cracking-gbdt-strongholds.md     # Target-aware PLE_t, native cat encoding, TabReD leakage audit
  15-unified-core-decision-operators.md # Kernel Residual Flow (KRF) & unified decision operators
  16-beyond-static-tabular-decisions.md # FastDendroStream, Costed-Query DendroLCA, GDADB tracks
  17-paper-positioning-and-protocol.md  # TabArena-26 publication protocol & statistical bars
  18-cpu-branch-predictors-tage-perceptron.md # TabTAGE & confidence-gated OOF statistical corrector
  19-cache-hierarchy-tlb-virtual-memory.md # Risk-certified AMAT L1/L2/L3 cache & S3-FIFO/ARC eviction
  20-sketches-bloom-logic-ram-nets.md # Quantile-bit DLGN, WiSARD/oblivious LUTs, CountSketch, LBF
  21-speculative-ooo-scheduling-ecc.md # Speculative rollback, GPU compaction break-even, ECOC/LDPC
  22-wave3-4-synthesis.md             # Wave 3 & 4 synthesis -> v0.4 blueprint & tracks A-C
  23-v04-pre-ship-audit.md            # Pre-ship ruthless audit of v0.4 (P0/P1/P2 fixes applied)
results/
  kaggle_v021_grinsztajn_23.md        # Kaggle Run 1 (v0.2.1, 23 datasets)
  kaggle_v03_grinsztajn_23.md         # Kaggle Run 2 (v0.3, 23 datasets + forensics)
  kaggle_v04_grinsztajn_23.md         # Kaggle Run 3 (v0.4, 23 datasets — #1 overall across all metrics!)
  kaggle_v04_loo_ablation.md          # Kaggle LOO Causal Ablation (8 arms x 11 tasks -> v0.5 prune)
src/neuro_decision/
  datasets.py              # Stress-test decision tasks (noise traps, oblique manifolds, mixed difficulty)
  models/
    lca_gated.py           # v0.1 Striatal-Gated Leaky Competing Accumulator (pure NumPy)
    ple_dendrotropical.py  # v0.2 & v0.2.1 DendroGateNet (pure NumPy + ablation flags)
    preprocessing.py       # v0.4 TargetAwareTypedPreprocessor (PLE_t, midranks, OOF TE)
    dendrogate_torch.py    # v0.2.1 & v0.3 PyTorch GPU models (re-exports v0.4)
    dendrogate_v4_torch.py # v0.4 PyTorch GPU model (Prox-SGD MCP, GAM skip, TabM, KRF)
    baselines.py           # RF / GBDT / MLP baselines
  benchmark.py             # Side-by-side synthetic benchmark harness
  ablation.py              # Parallel leave-one-out causal ablation
notebooks/
  dendrogate_grinsztajn_kaggle.ipynb  # Self-contained Kaggle GPU 23-dataset benchmark (v0.4)
  dendrogate_v04_ablation_kaggle.ipynb # Parallel Kaggle GPU 8-arm LOO causal ablation (v0.4)
scripts/
  run_grinsztajn_evren.py  # Resumable OpenML Grinsztajn GPU benchmark runner
  build_kaggle_notebook.py # Rebuilds & compile()-verifies main Kaggle benchmark notebook
  build_ablation_notebook.py # Rebuilds & compile()-verifies LOO ablation notebook
tests/
  test_lca_gradients.py
  test_ple_dendrotropical_gradients.py
  test_preprocessing_v04.py
```
