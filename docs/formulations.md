# Mathematical formulations for neuro-inspired decision-making

Candidate primitives aimed at combining tree-like sparse conditional routing and residual error correction with oblique neural geometry and adaptive inference depth.

## 1. Basal ganglia Go/NoGo gating

A decision tree ignores uninformative features through greedy split selection, while a standard dense layer $Wx + b$ mixes noise dimensions linearly into every hidden unit.

To replicate feature suppression in a differentiable model, we add a learned inhibitory gate $g \in [0, 1]^d$ driven by competing direct (Go) and indirect (NoGo) pathways with a hard-concrete relaxation:

$$g = \text{clip}\!\left(\sigma\!\left(\frac{\alpha_{\text{go}} - \alpha_{\text{nogo}}}{\tau_g}\right) \cdot (\zeta - \gamma) + \gamma,\; 0,\; 1\right)$$

with masked input $\tilde{x} = g \odot x$ and sparsity penalty $\mathcal{L}_{\text{gate}} = \lambda_g \|g\|_1$.

For conditional routing over oblique subspaces, a bank of $K$ sharp hyperplanes gates local evidence experts:

$$r_k(\tilde{x}) = \sigma\!\left(\frac{u_k^\top \tilde{x} + c_k}{\tau_r}\right), \qquad \tau_r \to 0^+$$

As $\tau_r$ anneals downward, $r_k(\tilde{x})$ approaches step-function routing over arbitrary oblique planes, countering the smooth spectral bias of standard ReLU and GELU networks.

## 2. Leaky competing accumulators (LCA)

Trees and standard neural nets spend the same compute depth on easy and borderline inputs. Biological perceptual and value decisions accumulate noisy evidence over internal steps until a margin threshold is crossed (Drift-Diffusion / Usher-McClelland LCA).

Given per-class instantaneous evidence $e(x) \in \mathbb{R}^C$ (optionally refined by recurrent state $h^{(t-1)}$), class accumulators $a^{(t)} \in \mathbb{R}_{\ge 0}^C$ evolve for $t = 1, \dots, T_{\max}$:

$$a_c^{(t)} = \phi\!\left((1 - \lambda)\, a_c^{(t-1)} + \eta\, e_c^{(t)}(x, a^{(t-1)}) - \beta \sum_{j \neq c} a_j^{(t-1)}\right)$$

Here $\lambda \in (0, 1)$ is the leak rate that decays stale evidence, $\beta \ge 0$ controls lateral inhibition between competing classes, and $\phi(\cdot)$ is a rectifying nonlinearity such as `softplus` or `ReLU`.

At step $t$, the top-2 confidence margin is $m^{(t)} = a_{(1)}^{(t)} - a_{(2)}^{(t)}$. Deliberation stops at the first $t^*$ with $m^{(t^*)} \ge \theta$, returning both the prediction $\hat{y} = \arg\max_c a_c^{(t^*)}$ and the step count $t^*$.

## 3. Predictive coding residual routing

Gradient Boosted Decision Trees fit each stage $f_m$ to the negative gradient of the previous ensemble:

$$r_i^{(m)} = -\frac{\partial \mathcal{L}(y_i, F^{(m-1)}(x_i))}{\partial F^{(m-1)}(x_i)}$$

Cortical predictive coding performs a related error-passing update across layers. Top-down predictions $\hat{z}_\ell = g_\ell(z_{\ell+1})$ cancel bottom-up activity so only precision-weighted prediction error $\varepsilon_\ell = \Pi_\ell (z_\ell - \hat{z}_\ell)$ propagates upward.

Replacing static residuals $z_{\ell+1} = z_\ell + f_\ell(z_\ell)$ with an energy-minimizing state update gives:

$$E(z_1, \dots, z_L) = \frac{1}{2} \sum_{\ell=0}^{L-1} \left\| \Pi_\ell^{1/2}\!\left(z_\ell - g_\ell(z_{\ell+1})\right) \right\|_2^2$$

$$z_\ell^{(t+1)} = z_\ell^{(t)} - \alpha \frac{\partial E}{\partial z_\ell}$$

Layers only update states where the prediction error $\varepsilon_\ell$ is non-zero.

## 4. Contextual fast weights

Static weights $W$ force one global surface to handle shifting contexts. Fast associative weights instead update a lightweight state matrix $S_t \in \mathbb{R}^{d_v \times d_k}$ during inference via a local delta rule:

$$S_t = \gamma_t S_{t-1} + \eta_t \left(v_t - S_{t-1} k_t\right) k_t^\top$$

This equals one step of online gradient descent on the local retrieval error $\frac{1}{2}\|S k_t - v_t\|_2^2$, giving fast synaptic adaptation while staying parallelizable through chunked matrix multiplications.

## Open experimental questions

1. Does Go/NoGo feature gating with sharp oblique routing beat Random Forest and GBDT on synthetic high-noise oblique manifolds where trees need high depth and MLPs fail?
2. Does LCA lateral inhibition with margin early exit preserve accuracy while lowering average inference steps on mixed-difficulty data?
3. Can online predictive coding residual blocks match GBDT sample efficiency on small-to-medium tabular datasets ($N \in [500, 10000]$)?
