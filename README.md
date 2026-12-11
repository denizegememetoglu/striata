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

## Implemented Prototype

`src/neuro_decision/models/lca_gated.py` implements **SG-LCA (Striatal-Gated Leaky Competing Accumulator)** in pure NumPy:
- Learnable inhibitory feature gate with sparsity regularization to shut down distractor columns.
- Sharp oblique evidence projections with temperature-controlled non-smoothness.
- Multi-step Leaky Competing Accumulator deliberation with lateral inhibition and margin-based early exit.

## Quick Start

```bash
PYTHONPATH=src python3 -m neuro_decision.benchmark
PYTHONPATH=src python3 tests/test_lca_gradients.py
```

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
    lca_gated.py           # Striatal-Gated Leaky Competing Accumulator (pure NumPy)
    baselines.py           # RF / GBDT / MLP baselines (scikit-learn + pure-NumPy fallback)
  benchmark.py             # Side-by-side benchmark harness
tests/
  test_lca_gradients.py    # Finite-difference BPTT gradient verification
```
