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
- **v0.2 — `PLEDendroTropical`** ([ple_dendrotropical.py](src/neuro_decision/models/ple_dendrotropical.py)): Empirical Quantile PLE front-end + global Go/NoGo + DNOF-inspired member-specific diverse feature gates + annealed dendritic sigmoid-product conjunctions + Sparse Tropical Rational Margin + TabM rank-1 BatchEnsemble.

## Quick Start

```bash
PYTHONPATH=src python3 -m neuro_decision.benchmark
PYTHONPATH=src python3 tests/test_lca_gradients.py
PYTHONPATH=src python3 tests/test_ple_dendrotropical_gradients.py
```

## Synthetic Stress-Test Results (Seed 0, Untuned)

| Dataset | RandomForest | HistGBDT | MLP (ReLU) | SG-LCA (v0.1) | PLE-DendroTrop (v0.2) |
| --- | ---: | ---: | ---: | ---: | ---: |
| `axis_noise_trap` (30 distractors) | 91.67% | **97.50%** | 68.83% | 79.00% | 91.00% |
| `oblique_xor_noise` (25 distractors) | 69.83% | 78.00% | 57.00% | 78.50% | **82.50%** |
| `variable_difficulty_3c` (20 distractors) | 85.67% | 92.00% | 88.17% | **97.67%** | 92.50% |
| `monotone_warped_rules` (exp/sinh/x^3 + 25 distractors) | 89.50% | 92.33% | 71.00% | 80.67% | **93.83%** |
| **Mean (4 tasks)** | 84.17% | **89.96%** | 71.25% | 83.96% | **89.96%** |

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
  00-master-synthesis.md   # Cross-disciplinary synthesis & 4-stage roadmap
  01-neuro-dynamical-math.md
  02-decision-geometry-math.md
  03-sota-tabular-decision-survey.md
  04-control-physics-optimization.md
src/neuro_decision/
  datasets.py              # Stress-test decision tasks (noise traps, oblique manifolds, mixed difficulty)
  models/
    lca_gated.py           # v0.1 Striatal-Gated Leaky Competing Accumulator (pure NumPy)
    ple_dendrotropical.py  # v0.2 Quantile-PLE + Go/NoGo/DNOF + Dendritic + Tropical + BatchEnsemble
    baselines.py           # RF / GBDT / MLP baselines
  benchmark.py             # Side-by-side benchmark harness
tests/
  test_lca_gradients.py
  test_ple_dendrotropical_gradients.py
```
