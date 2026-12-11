# Quantum, Wavelet, and Sparse Geometry for DendroGateNet

## Scope and current model

DendroGateNet v0.2.1 maps each numerical feature through a training-fold empirical CDF, then concatenates a RankGauss scalar with piecewise-linear encoding (PLE) ramps. The PyTorch model applies a global feature gate \(g_j=\sigma(w_{g,j}/\tau_g)\), member-specific diversity gates \(d_{mj}\), two oblique sigmoid projections, their product \(h=p_1p_2\), and a linear class readout. In symbols, with \(P\) encoded channels per feature and \(R\) branches,

$$
z^{(m)}=\operatorname{vec}\!\left[x_{\mathrm{enc}}\odot(g\odot d_m)\right],\qquad
h^{(m)}_r=\sigma\!\left(\frac{z^{(m)\top}u_{1r}+c_{1mr}}{\tau_c}\right)
            \sigma\!\left(\frac{z^{(m)\top}u_{2r}+c_{2mr}}{\tau_c}\right),
\qquad
\ell^{(m)}=h^{(m)}W+b_m .
$$

This is the implemented path in [dendrogate_torch.py](../src/neuro_decision/models/dendrogate_torch.py). The current gate penalty is \(\lambda_g\,d^{-1}\sum_j g_j\), so it continuously pushes every gate down. The reported v0.2 observation \(g_{\mathrm{inf}}\approx0.34\) at \(\texttt{gate\_l1}=0.14\) is treated here as an experiment supplied with the research brief; it is not re-estimated in this note.

The proposals below use classical tensor and signal-processing operations on GPUs. “Quantum-inspired” describes the probability geometry, not a claim of quantum hardware or quantum speedup. The engineering target is to retain DendroGateNet's dense batched linear algebra, while introducing sparsity or structure only where it earns its cost.

## 1. Born-rule decision geometry

### State, measurement, and exact low-rank computation

Let a sample \(x\) map to a normalized complex state \(\psi(x)\in\mathbb C^n\), or to a rank-\(r\) factor \(\Psi(x)\in\mathbb C^{n\times r}\). Define

$$
\rho(x)=\psi(x)\psi(x)^\dagger,\quad \|\psi(x)\|_2=1,
\qquad\text{or}\qquad
\rho(x)=\Psi(x)\Psi(x)^\dagger,\quad \|\Psi(x)\|_F^2=1.
$$

Then \(\rho\succeq0\) and \(\operatorname{Tr}\rho=1\). A class measurement is a POVM \(\{M_c\}_{c=1}^{C}\) satisfying \(M_c\succeq0\) and \(\sum_c M_c=I\). Projective measurements are the special case \(M_c=\Pi_c\), where \(\Pi_c^2=\Pi_c=\Pi_c^\dagger\) and \(\Pi_c\Pi_k=0\) for \(c\ne k\). The Born probability is

$$
P(c\mid x)=\operatorname{Tr}(\rho(x)M_c).
$$

Factor each effect as \(M_c=A_c^\dagger A_c\), where \(A_c\in\mathbb C^{q_c\times n}\). No density matrix needs to be formed:

$$
P(c\mid x)=\|A_c\psi(x)\|_2^2
\quad\text{(pure state)},\qquad
P(c\mid x)=\|A_c\Psi(x)\|_F^2
\quad\text{(rank-}r\text{ state)}.
$$

The POVM constraint is equivalent to the stacked operator \(A=[A_1^\top,\ldots,A_C^\top]^\top\) being an isometry, \(A^\dagger A=I\). This makes \(\sum_c P(c\mid x)=1\) exact. One practical parameterization is to keep \(A\) column-orthonormal (for example by QR or a small polar retraction after an optimizer step) and divide its rows into class blocks. A less constrained alternative \(B_c\) can be normalized by \(S=\sum_c B_c^\dagger B_c\), \(A_c=B_cS^{-1/2}\), but recomputing a dense matrix inverse square root every update costs \(O(n^3)\); it is only attractive for a small latent state.

For a batch of \(B\) examples, a dense state-by-measurement projection costs \(O(Bn^2)\) per class and should be avoided. With \(q=\sum_cq_c\) stacked measurement rows and rank \(r\), compute \(Y=A\Psi\) by batched complex GEMM, then sum squared magnitudes within each class block. The cost is \(O(Bqnr)\) complex multiply-accumulates and storage \(O(Bnr+Bqr)\), versus \(O(Bn^2)\) storage to materialize \(\rho\). The pure-state case is \(r=1\). On hardware without efficient complex GEMM, write \(A=A_R+iA_I\), \(\Psi=\Psi_R+i\Psi_I\) and use real matrix products:
\((A_R\Psi_R-A_I\Psi_I)+i(A_R\Psi_I+A_I\Psi_R)\). This is four real GEMMs for the complex multiply plus elementwise squared magnitudes and reductions.

A DendroGateNet adapter can map the \(R\) branch activations, or a smaller learned projection of them, to amplitudes and phases:
\(\psi=\operatorname{normalize}(a\odot e^{i\phi})\), with \(a,\phi\) computed from \(h\) and optionally the original RankGauss channels. A mixed state can preserve several competing latent hypotheses in the columns of \(\Psi\) instead of collapsing to one vector. Keep \(n\) small; the front-end already expands each input feature into \(P\) channels, so using \(n=dP\) would discard the low-rank advantage.

### Interference and difference from linear logits

Writing \(\psi=\sum_i a_i|i\rangle\) gives

$$
P(c\mid x)=
\sum_i |a_i|^2(M_c)_{ii}
+2\sum_{i<j}\operatorname{Re}\!\left[a_i^*(M_c)_{ij}a_j\right].
$$

The second term is interference between latent paths. For a two-component state measured by the projection \(|+\rangle\langle+|\), where \(|+\rangle=(|1\rangle+|2\rangle)/\sqrt2\),

$$
P(+\mid\psi)=\tfrac12|a_1+a_2|^2
=\tfrac12(|a_1|^2+|a_2|^2)+\operatorname{Re}(a_1^*a_2).
$$

The corresponding incoherent mixture has no cross term. A phase change can therefore reinforce or cancel class evidence, including creating an exact zero probability.

A linear-logit softmax instead has \(\log(P_c/P_k)=\ell_c-\ell_k\), an affine score difference in its input representation. Born probabilities are normalized nonnegative quadratic forms in normalized amplitudes. They encode phase-sensitive pair interactions and can have zeros and destructive cancellation; they are invariant to a common global phase. A real-valued implementation is a constrained quadratic classifier after doubling real and imaginary coordinates. Softmax can represent rich nonlinear decision surfaces with a larger network, so the distinction is an inductive bias and normalization geometry, not an expressivity theorem that Born classifiers always win.

For decision cognition, Busemeyer and Bruza describe probability amplitudes, interference, and order/context effects; González et al.'s supervised learning with quantum measurements estimates a joint density matrix and predicts by input-conditioned measurement. The compact Born head above is a discriminative proposal inspired by that formalism, not a reproduction of their full estimator. [Busemeyer & Bruza, *Quantum Models of Cognition and Decision*](https://doi.org/10.1017/CBO9780511997716); [González, Vargas-Calderón & Vinck-Posada, “Supervised Learning with Quantum Measurements”](https://doi.org/10.7566/JPSJ.90.044002); [González et al., “Learning with Density Matrices and Random Features”](https://arxiv.org/abs/2102.04394).

**When it fits.** It is a testable class head when evidence can arrive through competing latent routes, when structured decisions have ambiguous alternatives, or when a sequential decision genuinely changes context after an observation. For static IID rows, phases may simply add parameters and probability calibration work. Keep the latent dimension small and compare against the same DendroGateNet with an equal-width linear or quadratic head.

## 2. Folded-concave gates and exact group sparsity

### SCAD and MCP: sparse near zero, flat for large gates

For nonnegative gate magnitude \(t=|g_j|\), SCAD with tuning \(\lambda>0\) and \(a>2\) has penalty

$$
p_{\lambda,a}^{\mathrm{SCAD}}(t)=
\begin{cases}
\lambda t,&0\le t\le\lambda,\\
\dfrac{-t^2+2a\lambda t-\lambda^2}{2(a-1)},&\lambda<t\le a\lambda,\\
\dfrac{(a+1)\lambda^2}{2},&t>a\lambda,
\end{cases}
$$

and derivative

$$
(p_{\lambda,a}^{\mathrm{SCAD}})'(t)=
\begin{cases}
\lambda,&0<t\le\lambda,\\
\dfrac{a\lambda-t}{a-1},&\lambda<t\le a\lambda,\\
0,&t>a\lambda.
\end{cases}
$$

MCP with concavity parameter \(\gamma>0\) is

$$
p_{\lambda,\gamma}^{\mathrm{MCP}}(t)=
\begin{cases}
\lambda t-\dfrac{t^2}{2\gamma},&0\le t\le\gamma\lambda,\\
\dfrac{\gamma\lambda^2}{2},&t>\gamma\lambda,
\end{cases}
\qquad
(p_{\lambda,\gamma}^{\mathrm{MCP}})'(t)=\left(\lambda-\frac{t}{\gamma}\right)_+ .
$$

Unlike \(\lambda|g_j|\), both penalties stop applying direct shrinkage above a finite magnitude. In the orthogonal one-coordinate problem, their thresholding estimators equal the unpenalized estimate for large coefficients. “Zero bias” is therefore precise for that active large-signal regime, not a universal promise for a correlated, nonlinear neural network.

To obtain exact zeros during neural training, apply a proximal step to the gate values themselves rather than merely adding \(p(g)\) to the loss and taking an ordinary Adam step. For the scalar surrogate
\(\min_{0\le v\le1}\frac{1}{2\eta}(v-z)^2+p_\lambda(|v|)\), the unconstrained positive-coordinate SCAD map, for \(0<\eta<a-1\), is

$$
\operatorname{prox}_{\eta p^{\mathrm{SCAD}}}(z)=
\begin{cases}
0,&|z|\le\eta\lambda,\\
\operatorname{sgn}(z)(|z|-\eta\lambda),
 &\eta\lambda<|z|\le(1+\eta)\lambda,\\
\operatorname{sgn}(z)\dfrac{(a-1)|z|-\eta a\lambda}{a-1-\eta},
 &(1+\eta)\lambda<|z|\le a\lambda,\\
z,&|z|>a\lambda .
\end{cases}
$$

For MCP, when \(0<\eta<\gamma\),

$$
\operatorname{prox}_{\eta p^{\mathrm{MCP}}}(z)=
\begin{cases}
0,&|z|\le\eta\lambda,\\
\operatorname{sgn}(z)\dfrac{|z|-\eta\lambda}{1-\eta/\gamma},
 &\eta\lambda<|z|\le\gamma\lambda,\\
z,&|z|>\gamma\lambda .
\end{cases}
$$

Clamp the result to \([0,1]\) for DendroGateNet gates. Here \(z=g_t-\eta\nabla_g L\), followed by the prox map. When gates are parameterized only as \(g=\sigma(w/\tau)\), no finite \(w\) yields \(g=0\); exact zero requires a direct gate parameter with projection/prox, or a discrete/stretched gate. To ensure the SCAD/MCP flat region is reachable under \(g\le1\), choose \(a\lambda<1\) for SCAD and \(\gamma\lambda<1\) for MCP.

In the v0.2.1 forward path, \(g_j\) multiplies all \(P\) channels of feature \(j\) and all member gates \(d_{mj}\). A direct prox on \(g\) therefore removes an original column coherently while leaving learned oblique projections and dendritic products intact. Each optimizer step adds \(O(d)\) scalar prox work after the existing GEMMs. The principal risks are local minima, correlated columns splitting or swapping gate mass, tuning \(\lambda,a,\gamma\), and optimizer mismatch if Adam's coordinatewise preconditioner is ignored by the proximal geometry. Fan and Li introduced SCAD for sparse, continuous and nearly unbiased large estimates; Zhang introduced MCP and the MC+ path. [Fan & Li (2001)](https://doi.org/10.1198/016214501753382273); [Zhang (2010)](https://doi.org/10.1214/09-AOS729).

### Hard-Concrete \(L_0\): stochastic binary feature masks

For feature \(j\), sample \(u_j\sim\operatorname{Uniform}(0,1)\) and define

$$
s_j=\sigma\!\left(\frac{\log u_j-\log(1-u_j)+\log\alpha_j}{\beta}\right),
\qquad
z_j=\min\{1,\max\{0,s_j(\zeta-\gamma_0)+\gamma_0\}\},
$$

where \(\beta>0,\ \gamma_0<0,\ \zeta>1\). The expected nonzero count is available in closed form:

$$
\mathbb E\|z\|_0=\sum_j
\sigma\!\left(\log\alpha_j-\beta\log\frac{-\gamma_0}{\zeta}\right).
$$

Train with \(L_{\mathrm{task}}+\lambda_0\mathbb E\|z\|_0\), sharing each \(z_j\) across all PLE channels and members. The reparameterized sample can be exactly 0 or 1, so it permits exact feature dropout while retaining gradient-based training. At inference, use the deterministic expected gate or threshold it once on validation data. The training estimate is stochastic; a thresholded final model is not identical to the expected-gate model.

Sampling is elementwise \(O(Bd)\), and applying the gates is \(O(BdP)\) memory traffic before the unchanged branch GEMMs. Exact zeros do not automatically accelerate dense GEMMs: inference must gather retained input columns or use a structured sparse kernel to turn selection into compute savings. Compared with SCAD/MCP this method directly prices active gate count, but brings sampling noise and an additional temperature/threshold decision. [Louizos, Welling & Kingma (2018)](https://openreview.net/forum?id=H1Y8hhg0b).

### Group-Sparse Iterative Hard Thresholding (IHT)

Let \(\mathcal G\) partition gate coordinates into structural groups; one group should correspond to one original input feature and all its tied representation channels or member-specific copies. Given a budget \(s\) active groups, solve

$$
\min_{\theta,g}L_{\mathrm{task}}(\theta,g)
\quad\text{subject to}\quad
\#\{G\in\mathcal G:\|g_G\|_2>0\}\le s .
$$

A group-IHT step is

$$
v_t=g_t-\eta\nabla_g L_{\mathrm{task}}(\theta_t,g_t),
\qquad
g_{t+1}=H_s^{\mathcal G}(v_t),
$$

where \(H_s^{\mathcal G}\) keeps the \(s\) groups with largest \(\|v_G\|_2\) and sets every other group exactly to zero. For one scalar global gate per feature, this reduces to retaining the \(s\) largest \(|v_j|\). Unlike a shrinkage penalty, projection leaves retained coordinates at their gradient-step values, so it adds no direct penalty bias to an active gate. It does impose a hard budget and does not establish that the chosen support is statistically unbiased.

For DendroGateNet, support selection should operate on the global feature gates before they fan out into \(P\) channels and \(M\) members. If gate groups overlap, exact projection can itself become combinatorial; start with disjoint feature groups. The forward/backward cost is the existing network cost, plus group norms and top-\(s\) selection, about \(O(d\log d)\) for sorting (or GPU top-k). A fixed support budget is easy to audit, but selecting \(s\) requires validation and can hurt when useful features are redundant. [Blumensath & Davies (2009)](https://doi.org/10.1016/j.acha.2009.04.002) analyze IHT for sparse recovery; [Chonavel, Aïssa-El-Bey & Hajji (2023)](https://doi.org/10.1016/j.sigpro.2023.109182) give a group hard-thresholding algorithm for block-sparse recovery.

**Interpretation for the observed gate shrinkage.** SCAD/MCP reduce the large-gate derivative; group-IHT produces exact zeros with unshrunk retained gates; Hard-Concrete learns a stochastic active set. None can guarantee that a learned gate corresponds to causal relevance under collinearity or train/test shift. A small controlled ablation should compare gate support, retained predictive performance, calibration, and actual post-pruning latency. Until feature gathering is implemented, report parameter sparsity and inference time separately.

## 3. Multiscale bases: trees, PLE, polynomials, and scattering

### What RankGauss + PLE already represents

For feature \(x_j\), let \(u_j=\widehat F_j(x_j)\) be the empirical training CDF value. DendroGateNet adds a clipped inverse-normal channel and \(B\) ramps

$$
r_j=\Phi^{-1}(\operatorname{clip}(u_j,\epsilon,1-\epsilon)),
\qquad
e_{jk}=\operatorname{clip}(B u_j-k,0,1),\quad k=0,\ldots,B-1.
$$

The scalar \(r_j\) can preserve useful linear/oblique geometry when marginal ranks are approximately Gaussian; the ramp bank gives local intervals and nonlinear marginal shape. PLE's original tabular formulation uses an ordered bin representation with one interpolating component per bin. The present implementation uses equal-width bins in rank \(u\), so its encoding is a specific quantile-coordinate PLE. Its GPU stage is cheap after preprocessing: construct \(O(B_{\mathrm{batch}}dB)\) channel values, then the existing projections are GEMMs of cost \(O(B_{\mathrm{batch}}dBR)\) per member. Empirical-CDF fitting and per-column interpolation are preprocessing, not dense GPU matmul. [Gorishniy, Rubachev & Babenko (2022)](https://arxiv.org/abs/2203.05556).

### Haar and Daubechies wavelets: dyadic details and local smoothness

On \([0,1]\), dyadic Haar scaling and detail functions can be written

$$
\phi_{j,k}(u)=2^{j/2}\mathbf 1_{[k2^{-j},(k+1)2^{-j})}(u),
$$

$$
\psi_{j,k}(u)=2^{j/2}\left(
\mathbf 1_{[k2^{-j},(k+\frac12)2^{-j})}(u)
-\mathbf 1_{[(k+\frac12)2^{-j},(k+1)2^{-j})}(u)
\right).
$$

A function resolved to depth \(J\) has expansion
\(f(u)=\sum_k a_{J_0,k}\phi_{J_0,k}+
\sum_{j=J_0}^{J-1}\sum_k d_{j,k}\psi_{j,k}\).
The span is exactly the piecewise-constant functions on dyadic bins at level \(J\). A Haar detail is a difference of two neighboring child-bin indicators; together with scaling functions, these are a multiscale basis for dyadic threshold partitions. This is the precise sense in which Haar connects to decision trees. It is not itself a multivariate tree: independent per-feature Haar channels do not create conditional paths or oblique splits. DendroGateNet's product branches can combine features after encoding.

Haar gives sharp jumps and localized changes but has no smoothness within a bin. Daubechies wavelets replace the discontinuous two-tap Haar filters with compactly supported orthogonal filters having selectable vanishing moments. A wavelet with \(m\) vanishing moments annihilates polynomials of degree below \(m\) in its detail coefficients, concentrating smooth trends in coarse scales and discontinuities in fine-scale details. For ordered samples \(a_j\), a discrete wavelet transform computes
\(a_{j+1,k}=\sum_n h[n-2k]a_{j,n}\) and
\(d_{j+1,k}=\sum_n q[n-2k]a_{j,n}\), using low-pass \(h\) and high-pass \(q\) filters. A fixed filter bank is \(O(B_{\mathrm{batch}}L)\) overall across decimated levels for fixed filter width and sequence length \(L\); use GPU conv1d or fused strided filters. For scalar tabular features, a dense bank of all wavelets through depth \(J\) has \(O(2^J)\) channels per feature and costs \(O(B_{\mathrm{batch}}d2^J)\) to evaluate. A path-sparse lookup can identify only the active dyadic interval at each level in \(O(B_{\mathrm{batch}}dJ)\), but creates sparse scatter/gather work instead of a simple dense GEMM. A temporal wavelet transform across rows is invalid unless those rows are a real ordered sequence. [Mallat (1989)](https://doi.org/10.1109/34.192463); [Daubechies (1988)](https://doi.org/10.1002/cpa.3160410705).

In this model, Haar channels are most promising as sparse residual features for threshold-like marginal rules or as a sequence front-end when each sample contains a genuine time series. For ordinary tabular rows, compare them against PLE using the same bin budget: PLE interpolates continuously across bin edges; Haar gives exact piecewise constants and sharper discontinuities.

### Chebyshev and Legendre polynomials: global smooth oblique trends

Rescale a feature or a learned projection to \(t\in[-1,1]\). The Chebyshev basis obeys

$$
T_0(t)=1,\quad T_1(t)=t,\quad
T_{k+1}(t)=2tT_k(t)-T_{k-1}(t),
$$

and is orthogonal under weight \(w(t)=(1-t^2)^{-1/2}\). The Legendre basis is orthogonal under uniform weight on \([-1,1]\):

$$
P_0(t)=1,\quad P_1(t)=t,\quad
(k+1)P_{k+1}(t)=(2k+1)tP_k(t)-kP_{k-1}(t).
$$

A smooth decision score can use
\(f(x)=\sum_{k=0}^{K}\alpha_kT_k(w^\top\tilde z+b)\), or a per-feature bank \([T_0(t_j),\ldots,T_K(t_j)]\) before DendroGateNet's oblique projections. The recurrence costs \(O(B_{\mathrm{batch}}dK)\) scalar operations; the resulting bank is consumed by a GEMM of cost \(O(B_{\mathrm{batch}}dK R)\). The recurrence has limited sequential depth in polynomial order; a fused recurrence kernel or Clenshaw evaluation avoids materializing every intermediate for a single output. Orthogonal scaling reduces some conditioning problems versus raw monomials, but global polynomials can still oscillate near jumps (Gibbs behavior), depend on the input interval, and extrapolate badly beyond it. RankGauss can stabilize marginal scale, but a fixed rank transform may warp truly linear Gaussian directions; preserving both \(r_j\) and local PLE channels is safer.

Thus Chebyshev/Legendre channels are a compact candidate for smooth warped or oblique effects, where low-degree global structure is attractive. They do not replace feature gating, and a polynomial bank over every feature may create many dense interactions. For historical primary sources on these polynomial families, see [Chebyshev's original work](https://doi.org/10.3931/e-rara-120037) and [Legendre's original memoir](https://csclub.uwaterloo.ca/~pbarfuss/LegendrePolys.pdf).

### Scattering and a local spline-wavelet hybrid

For a meaningful one-dimensional or multichannel sequence \(s(t)\), let \(\psi_\lambda\) be wavelet filters and \(\phi_J\) a low-pass averaging filter. The scattering cascade is

$$
U[\varnothing]s=s,\qquad
U[p+\lambda]s=\left|U[p]s * \psi_\lambda\right|,
\qquad
S_J[p]s=U[p]s * \phi_J .
$$

Wavelet modulus paths retain local high-frequency structure while pooling gives translation stability. Mallat's scattering construction is Lipschitz-stable to small deformations and captures higher-order statistics, properties useful for waveforms, sensor streams, and ordered event histories. It is usually the wrong invariant for an unordered static row: translating columns changes feature meaning, and there is no valid convolutional axis unless order has domain meaning. A truncated order-\(m\) cascade over \(Q\) scales has approximately \(O(B_{\mathrm{batch}}L\sum_{r=1}^{m}Q^r)\) filter operations before path pruning and pooling; fixed wavelet convolutions map well to GPU conv kernels but increase activations and latency. [Mallat (2012)](https://doi.org/10.1002/cpa.21413).

A compact hybrid for mixed smooth and jagged scalar structure uses a channel map

$$
\varphi_j(u_j)=
\left[
\{T_k(2u_j-1)\}_{k=0}^{K},\
\{\operatorname{clip}(Bu_j-k,0,1)\}_{k=0}^{B-1},\
\{\psi_{sk}(u_j)\}_{s\le S,\ 0\le k<2^s}
\right],\qquad
f_j(u_j)=\alpha_j^\top T+\beta_j^\top\operatorname{PLE}(u_j)+
\sum_{s=0}^{S}\sum_{k=0}^{2^s-1}d_{jsk}\psi_{sk}(u_j).
$$

Use low \(K\), a few dyadic levels, and sparse \(d_{jsk}\); then concatenate \(\varphi_j(u_j)\) with the RankGauss channel and feed the resulting feature groups through the existing global gate, DNOF member gates, and dendritic products. The coefficients \(\alpha,\beta,d\) may be explicit additive readout weights or absorbed into learned projections; do not count both representations as fixed features and as extra unconstrained weights without checking redundancy. The PLE ramps already provide a local linear spline basis; the hybrid should be justified only if the wavelet details reduce the number of bins or improve sharp rule recovery at equal compute. A dense tensor has \(K+1+B+(2^{S+1}-1)\) channels per feature and raises projection cost linearly to \(O(B_{\mathrm{batch}}d(K+B+2^S)R)\), so do not stack every representation by default.

| Basis | Geometry and strong regime | Main risk | DendroGateNet fit |
|---|---|---|---|
| RankGauss + PLE | Rank-invariant marginal shape, local ramps plus scalar oblique signal | Quantile maps and bin count; does not guarantee oblique linearity after arbitrary marginal transforms | Current v0.2.1 front-end and default baseline |
| Haar | Exact dyadic piecewise constants and sharp local thresholds | Axis-aligned, discontinuous, no conditional paths alone | Sparse detail channels before gated oblique/conjunction core |
| Daubechies | Multiscale smooth trends plus localized detail; temporal signals | Longer filters and boundary handling; sequence axis must be real | Fixed temporal front-end for sequential structured decisions |
| Chebyshev / Legendre | Compact global smooth curves and low-degree interactions | Oscillation near jumps; global support and interval sensitivity | Small low-order bank alongside RankGauss |
| Scattering | Stable local time-shift/deformation features for sequences | Invariance discards absolute timing; many channels and filter steps | Upstream sequence encoder, then gate and branch core |
| Spline + sparse wavelet | Smooth local interpolation plus explicit jump residuals | More channels and a sparsity hyperparameter | Candidate if PLE's sharp-rule bias or bin budget is limiting |

**Regime choice.** For static tables, first preserve RankGauss + PLE and add at most a sparse Haar detail bank or low-order polynomial channel in a controlled ablation. For sequential decisions, apply causal multiresolution filters to the time axis, pass coarse and detail channels to the global gate, and let branch products form cross-sensor conjunctions. Avoid computing a DWT across dataset rows, which would couple unrelated examples and leak ordering artifacts.

## 4. Phase-coupled oscillators and complex feature binding

### Complex form of Kuramoto synchronization

Represent oscillator \(i\) by \(z_i=e^{i\theta_i}\), with natural frequency \(\omega_i\) and real coupling \(K_{ij}\). Since
\(\operatorname{Im}(z_i^*z_j)=\sin(\theta_j-\theta_i)\), the Kuramoto system

$$
\dot\theta_i=\omega_i+\sum_jK_{ij}\sin(\theta_j-\theta_i)
$$

has the exact complex-matrix form

$$
\dot\theta_i=\omega_i+
\operatorname{Im}\!\left[z_i^*(Kz)_i\right],
\qquad
z_i(t+\Delta t)=
\exp\!\left(i\Delta t\left[\omega_i+
\operatorname{Im}(z_i^*\odot Kz)_i\right]\right)z_i(t).
$$

The second line is an explicit Euler phase increment expressed on the unit circle; normalize numerical states if needed. Positive coupling tends to align phases; negative coupling tends to anti-align them. A cluster's coherence is measured by its order parameter
\(R_G=\left|\sum_{i\in G}a_i z_i\right|/\sum_{i\in G}a_i\).
Large \(R_G\) indicates coherent binding, while competing frequency groups can remain distinct.

This gives a candidate dynamic feature-binding mechanism: assign phases to DendroGateNet branch activations or to sensor/event tokens, use learned couplings to synchronize related evidence, and read out phase-invariant magnitudes/coherence. For structured rows, oscillators can represent features, rules, candidate actions, or competing hypotheses. For event streams, each new observation can alter the conditional input at every step, letting ambiguous decisions receive extra synchronization steps. A phase is not itself a calibrated probability; use a separate calibrated readout, or explicitly interpret squared amplitude as a Born measurement.

For batch size \(B\), \(N\) oscillators and \(T\) steps, dense coupling costs \(O(BTN^2)\) elementwise pair interactions, implemented as a GEMM \(ZK^\top\) plus elementwise complex products/reductions. A rank-\(r\) coupling \(K=UV^\top\) reduces this to \(O(BTNr)\); sparse neighborhood coupling costs \(O(BT|E|)\). Shared fixed coupling makes batch computation straightforward. Learned input-dependent all-pairs coupling restores \(N^2\) cost and should be avoided at large \(N\).

Miyato et al.'s Artificial Kuramoto Oscillatory Neurons (AKOrN) extend scalar phase oscillators to vector states on a sphere with conditional stimuli. Their update is

$$
\Delta x_i^{(t)}
=\Omega_i x_i^{(t)}
+\operatorname{Proj}_{x_i^{(t)}}\!\left(c_i+\sum_jJ_{ij}x_j^{(t)}\right),
\qquad
x_i^{(t+1)}=\Pi\!\left(x_i^{(t)}+\eta\Delta x_i^{(t)}\right),
$$

where \(\operatorname{Proj}_{x}(v)=v-\langle v,x\rangle x\) projects onto the sphere's tangent space and \(\Pi(v)=v/\|v\|_2\). For a 2D state and scalar \(J_{ij}I\), this reduces to the phase interaction \(J_{ij}\sin(\theta_j-\theta_i)\). Their learned conditional stimuli are a natural analogue of incoming evidence, and their readout can pool rotationally invariant norms. A Lyapunov energy is guaranteed only under restrictive symmetric-coupling and shared-frequency assumptions; generic learned asymmetric couplings need not converge. [Kuramoto (1975)](https://doi.org/10.1007/BFb0013365); [Miyato et al. (2025), “Artificial Kuramoto Oscillatory Neurons”](https://arxiv.org/abs/2410.13821).

**DendroGateNet integration and caveats.** Insert a small \(T\)-step oscillator block after branch activations \(h=p_1p_2\), with \(h\)-dependent \(c_i\), then use coherence/norm features in place of or as a residual to the current linear readout. Alternatively bind event-level features before the dendritic branches. This adds sequential depth, state memory, and phase-sensitive interactions that the current one-pass MLP lacks, but increases activation memory during backpropagation and can be sensitive to step size, frequency scale, and initial phase. Static IID tables are unlikely to justify recurrent steps absent a mixed-difficulty or structured-decision win. Start with \(N\le R\), low-rank/sparse \(K\), and a fixed small \(T\); compare at matched FLOPs and calibration.

## Top 3 Concrete Formulas to Prototype

1. **Global feature Group-IHT on the existing gates**
   $$
   v=g_t-\eta\nabla_g L_{\mathrm{CE}},\qquad
   g_{t+1}=H_s(v),\qquad
   \tilde z^{(m)}_{j,:}=x_{\mathrm{enc},j,:}\,(g_jd_{mj}).
   $$
   This is the shortest path to exact distractor-column zeros and directly tests whether learned feature support helps v0.2.1. Retained gates receive no direct shrinkage; choose \(s\) on validation data.

2. **MCP proximal gates as the soft-budget alternative**
   $$
   \min_{g\in[0,1]^d}L_{\mathrm{CE}}(g)+\sum_jp_{\lambda,\gamma}^{\mathrm{MCP}}(g_j),
   \qquad z=g_t-\eta\nabla_gL_{\mathrm{CE}},\qquad
   g_{t+1}=\operatorname{clip}_{[0,1]}
   \left[\operatorname{prox}_{\eta p_{\lambda,\gamma}^{\mathrm{MCP}}}(z)\right].
   $$
   This is proximal gradient descent on the displayed objective: the gradient step uses task loss only and the prox applies the penalty once. It gives thresholded zeros and a flat large-gate region without fixing the support count. Check the proximal map and explicit gate parameterization together; sigmoid-only gates cannot become exactly zero.

3. **RankGauss–PLE with sparse Haar detail residual**
   $$
   \varphi_j(x_j)=
   \left[\Phi^{-1}(u_j),\
   \{\operatorname{clip}(Bu_j-k,0,1)\}_{k=0}^{B-1},\
   \{\psi_{sk}(u_j)\}_{s\le S,k}\right],
   $$
   $$
   f_j(u_j)=\sum_{k=0}^{K}\alpha_{jk}T_k(2u_j-1)
   +\sum_{k=0}^{B-1}\beta_{jk}\operatorname{clip}(Bu_j-k,0,1)
   +\sum_{s,k}d_{jsk}\psi_{sk}(u_j),
   \qquad
   \tilde z^{(m)}_j=\varphi_j(x_j)\,(g_jd_{mj}).
   $$
   This keeps the existing oblique/smooth path and adds a budgeted sharp-detail path. Make \(d_{jsk}\) sparse or gate the wavelet channels as one feature group, and compare at equal total projection width; use this only if the local step geometry improves enough to pay for added channels.

## Primary references

- Busemeyer, J. R. & Bruza, P. D. (2012). *Quantum Models of Cognition and Decision*. [Cambridge University Press](https://doi.org/10.1017/CBO9780511997716).
- González, F. A., Vargas-Calderón, V. & Vinck-Posada, H. (2021). “Classification with Quantum Measurements” [preprint title: “Supervised Learning with Quantum Measurements”]. *Journal of the Physical Society of Japan*, 90, 044002. [DOI](https://doi.org/10.7566/JPSJ.90.044002); [preprint](https://arxiv.org/abs/2004.01227).
- González, F. A. et al. (2022). “Learning with Density Matrices and Random Features.” [arXiv:2102.04394](https://arxiv.org/abs/2102.04394).
- Fan, J. & Li, R. (2001). “Variable Selection via Nonconcave Penalized Likelihood and Its Oracle Properties.” *JASA*, 96(456), 1348–1360. [DOI](https://doi.org/10.1198/016214501753382273).
- Zhang, C.-H. (2010). “Nearly unbiased variable selection under minimax concave penalty.” *Annals of Statistics*, 38(2), 894–942. [DOI](https://doi.org/10.1214/09-AOS729).
- Louizos, C., Welling, M. & Kingma, D. P. (2018). “Learning Sparse Neural Networks through \(L_0\) Regularization.” [ICLR paper](https://openreview.net/forum?id=H1Y8hhg0b).
- Blumensath, T. & Davies, M. E. (2009). “Iterative Hard Thresholding for Compressed Sensing.” *Applied and Computational Harmonic Analysis*, 27(3), 265–274. [DOI](https://doi.org/10.1016/j.acha.2009.04.002).
- Chonavel, T., Aïssa-El-Bey, A. & Hajji, Z. (2023). “Iterative descent group hard thresholding algorithms for block sparsity.” *Signal Processing*, 212, 109182. [DOI](https://doi.org/10.1016/j.sigpro.2023.109182).
- Mallat, S. (1989). “A Theory for Multiresolution Signal Decomposition: The Wavelet Representation.” *IEEE TPAMI*, 11(7), 674–693. [DOI](https://doi.org/10.1109/34.192463).
- Daubechies, I. (1988). “Orthonormal Bases of Compactly Supported Wavelets.” *Communications on Pure and Applied Mathematics*, 41(7), 909–996. [DOI](https://doi.org/10.1002/cpa.3160410705).
- Mallat, S. (2012). “Group Invariant Scattering.” *Communications on Pure and Applied Mathematics*, 65(10), 1331–1398. [DOI](https://doi.org/10.1002/cpa.21413).
- Gorishniy, Y., Rubachev, I. & Babenko, A. (2022). “On Embeddings for Numerical Features in Tabular Deep Learning.” [arXiv:2203.05556](https://arxiv.org/abs/2203.05556).
- Chebyshev, P. L. (1853/1854). *Théorie des mécanismes connus sous le nom de parallélogrammes*. [Digitized original, ETH Library](https://doi.org/10.3931/e-rara-120037).
- Legendre, A.-M. (1785). “Recherches sur l'attraction des sphéroïdes homogènes.” *Mémoires de Mathématique et de Physique*, 10, 411–435. [Digitized original](https://csclub.uwaterloo.ca/~pbarfuss/LegendrePolys.pdf).
- Kuramoto, Y. (1975). “Self-entrainment of a population of coupled non-linear oscillators.” *Lecture Notes in Physics*, 39, 420–422. [DOI](https://doi.org/10.1007/BFb0013365).
- Miyato, T., Löwe, S., Geiger, A. & Welling, M. (2025). “Artificial Kuramoto Oscillatory Neurons.” [arXiv:2410.13821](https://arxiv.org/abs/2410.13821).
