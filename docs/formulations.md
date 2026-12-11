# Mathematical Formulations for Neuro-Inspired Decision-Making

This document collects candidate mathematical primitives aimed at bridging the gap between tree ensembles (sharp sparse conditional routing + residual correction) and neural architectures (compositional oblique geometry + adaptive dynamics).

---

## 1. Basal Ganglia Go/NoGo Gating (Inhibitory Feature & Circuit Suppression)

**Why RF beats MLPs on noisy tabular data:** A decision tree ignores uninformative features completely via greedy split selection, while a standard dense layer $Wx + b$ mixes noise dimensions linearly into every hidden unit.

**Formulation:** Introduce an explicit learned inhibitory gate $g \in [0, 1]^d$ driven by competing direct (Go) and indirect (NoGo) pathways, with a hard-concrete / sparse sigmoid relaxation:

$$g = \text{clip}\!\left(\sigma\!\left(\frac{\alpha_{\text{go}} - \alpha_{\text{nogo}}}{\tau_g}\right) \cdot (\zeta - \gamma) + \gamma,\; 0,\; 1\right)$$

with masked input $\tilde{x} = g \odot x$ and sparsity penalty $\mathcal{L}_{\text{gate}} = \lambda_g \|g\|_1$.

For conditional routing (analogous to tree paths, but oblique), a bank of $K$ sharp oblique hyperplanes gates local evidence experts:

$$r_k(\tilde{x}) = \sigma\!\left(\frac{u_k^\top \tilde{x} + c_k}{\tau_r}\right), \qquad \tau_r \to 0^+$$

As $\tau_r$ anneals downward, $r_k(\tilde{x})$ approaches step-function routing over arbitrary oblique subspaces, breaking the smooth spectral bias of standard ReLU/GELU networks.

---

## 2. Leaky Competing Accumulators (LCA) for Adaptive Deliberation

**Why single-pass inference is wasteful:** Both trees and vanilla neural nets allocate identical computational depth to trivial and borderline decisions. Biological perceptual and value-based decisions accumulate noisy evidence over internal steps until a margin threshold is reached (Drift-Diffusion / Usher-McClelland LCA).

**Formulation:** Given per-class instantaneous evidence $e(x) \in \mathbb{R}^C$ (optionally refined by recurrent context $h^{(t-1)}$), class accumulators $a^{(t)} \in \mathbb{R}_{\ge 0}^C$ evolve for $t = 1, \dots, T_{\max}$:

$$a_c^{(t)} = \phi\!\left((1 - \lambda)\, a_c^{(t-1)} + \eta\, e_c^{(t)}(x, a^{(t-1)}) - \beta \sum_{j \neq c} a_j^{(t-1)}\right)$$

where:
- $\lambda \in (0, 1)$ is the leak rate (forgetting stale evidence),
- $\beta \ge 0$ is lateral inhibition between competing hypotheses (winner-take-all sharpening),
- $\phi(\cdot)$ is a saturating/rectifying nonlinearity (e.g., $\text{softplus}$ or $\text{ReLU}$).

**Early-exit decision rule:** At step $t$, define the top-2 confidence margin $m^{(t)} = a_{(1)}^{(t)} - a_{(2)}^{(t)}$. Deliberation halts at the first $t^*$ where $m^{(t^*)} \ge \theta$, yielding both a decision $\hat{y} = \arg\max_c a_c^{(t^*)}$ and an interpretable deliberation cost $t^*$.

---

## 3. Predictive Coding Residual Routing (Unifying GBDT and Cortical PC)

**Observation:** Gradient Boosted Decision Trees fit each stage $f_m$ to the negative gradient (prediction error) of the previous ensemble:

$$r_i^{(m)} = -\frac{\partial \mathcal{L}(y_i, F^{(m-1)}(x_i))}{\partial F^{(m-1)}(x_i)}$$

Cortical predictive coding performs a remarkably similar operation **online across layers**: top-down predictions $\hat{z}_\ell = g_\ell(z_{\ell+1})$ cancel out bottom-up activity so only precision-weighted prediction error $\varepsilon_\ell = \Pi_\ell (z_\ell - \hat{z}_\ell)$ propagates upward.

**Candidate hybrid:** Replace static residual connections $z_{\ell+1} = z_\ell + f_\ell(z_\ell)$ with an energy-minimizing state update:

$$E(z_1, \dots, z_L) = \frac{1}{2} \sum_{\ell=0}^{L-1} \left\| \Pi_\ell^{1/2}\!\left(z_\ell - g_\ell(z_{\ell+1})\right) \right\|_2^2$$

$$z_\ell^{(t+1)} = z_\ell^{(t)} - \alpha \frac{\partial E}{\partial z_\ell}$$

Layers only expend dynamic updates where prediction error $\varepsilon_\ell$ is non-zero.

---

## 4. Contextual Fast Weights (Online Rule Adaptation)

**Motivation:** Static weights $W$ force a single global decision surface to handle shifting contexts. Fast associative weights update a lightweight state matrix $S_t \in \mathbb{R}^{d_v \times d_k}$ during inference via a local delta rule:

$$S_t = \gamma_t S_{t-1} + \eta_t \left(v_t - S_{t-1} k_t\right) k_t^\top$$

This is mathematically equivalent to one step of online gradient descent on the local retrieval error $\frac{1}{2}\|S k_t - v_t\|_2^2$ — capturing fast synaptic plasticity while remaining parallelizable via chunked matrix multiplications.

---

## Open Experimental Questions

1. Does **Go/NoGo feature gating + sharp oblique routing** beat Random Forest and GBDT on synthetic high-noise oblique decision manifolds where trees need excessive depth and MLPs fail?
2. Does **LCA lateral inhibition + margin early-exit** preserve accuracy while cutting average inference steps on mixed-difficulty datasets?
3. Can **online predictive coding residual blocks** match GBDT sample efficiency on small-to-medium tabular datasets ($N \in [500, 10000]$)?
