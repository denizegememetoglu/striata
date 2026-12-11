# Molecular, Chemical & Gene-Regulatory Decision Circuits

## Scope and comparison target

This note translates biochemical decision mechanisms into trainable, branch-free tensor operations. The proposed ML analogues are mathematical hypotheses; the cited biology does not establish that they improve tabular or sequence benchmarks. The project’s v0.2.1 `DendroGateNet` reference is RankGauss + PLE features, an annealed global Go/NoGo feature gate, per-member diversity gates, two learned sigmoid projections whose product is the dendritic conjunction `p1 * p2`, TabM-style members, and a linear readout. The two-conjunction equations below match the PyTorch implementation; molecular switches are alternative or additive cores, not descriptions of existing code.

Let `B` be batch size, `d` feature count, `R` branches, `M` ensemble members, and `T` unrolled time steps. Dense projections and elementwise operations compile to standard batched GEMMs, broadcasts, reductions, and pointwise GPU kernels.

## 1. Kinetic proofreading: sequential verification with a cost

Hopfield and Ninio showed how a driven, delayed reaction pathway can amplify substrate discrimination beyond equilibrium binding alone. In a simplified chain, a bound candidate passes `k` checkpoints; at checkpoint `j`, it either advances with rate `k_p,j` or dissociates with substrate-dependent rate `k_off,j,s`. The probability of passing a checkpoint is

\[
q_{j,s}=\frac{k_{p,j}}{k_{p,j}+k_{\mathrm{off},j,s}},\qquad
Q_s=\prod_{j=1}^{k}q_{j,s},\qquad s\in\{\mathrm{right},\mathrm{wrong}\}.
\]

Thus the wrong-to-right accepted-product ratio is multiplied by

\[
\frac{Q_{\mathrm{wrong}}}{Q_{\mathrm{right}}}
=\prod_{j=1}^{k}\frac{q_{j,\mathrm{wrong}}}{q_{j,\mathrm{right}}}.
\]

If every checkpoint has the same relative pass ratio `f < 1`, this becomes `f^k`. This is an idealized factorization: actual proofreading depends on the kinetic network, reversibility, substrate rebinding, and energy-consuming drive; the exponent is not a free accuracy gain. Irreversible progression consumes time/chemical free energy and usually lowers total yield. [Hopfield 1974](https://doi.org/10.1073/pnas.71.10.4135); [Ninio 1975](https://doi.org/10.1016/S0300-9084(75)80139-8)

### ML analogue: a learned rejection/verification cascade

For candidate class `c`, let verifier `j` emit a pass probability `a_j(x)=σ(s_j(x)/τ_j)`. The soft acceptance and its stable log form are

\[
A_c(x)=\prod_{j=1}^{k}a_{j,c}(x),\qquad
\log A_c(x)=\sum_{j=1}^{k}\log\sigma(s_{j,c}(x)/\tau_j).
\]

For hard cascades, define `q_{j,y}=P(pass stage j | passed stages 1,…,j−1, class y)`. The chain rule gives `TPR=∏j q_{j,+}` and `FPR=∏j q_{j,−}` without an independence assumption; hence `FPR/TPR=∏j(q_{j,−}/q_{j,+})`. Each useful verifier must have `q_{j,−}/q_{j,+}<1`. This is the exact condition under which sequential filtering sharpens class discrimination, at a recall and compute cost. For sequential data, a verifier may use accumulated evidence `h_j=GRU(h_{j−1},x_j)` or a causal state-space update before its gate; early stopping is optional, not part of the fixed-depth identity.

If verifier observations `g_j` are conditionally independent given the class, the exact posterior update is

\[
\operatorname{logit}P(y=1\mid g_{1:k})=\operatorname{logit}\pi+\sum_j\log\frac{P(g_j\mid y=1)}{P(g_j\mid y=0)}.
\]

For pass events this adds `log(q_{j,+}/q_{j,−})` per stage. Complementary informative checks therefore sharpen posterior odds over using any one check alone. This does **not** prove superiority over an unrestricted single-pass network, which can represent the same function; the testable claim is better performance under constrained verifier width, noisy labels, or a fixed inference budget.

**Against standard ML and DendroGateNet.** A standard MLP makes one dense score; a boosted tree adds staged corrections but its stage selection is usually residual-fitting, not “all checkpoints must pass.” DendroGateNet has one two-factor conjunction, `p1*p2`, after sparse feature gating. It suppresses a branch when either learned half-space is low, but it has no repeated candidate verification, calibrated rejection cascade, or explicit yield/coverage objective. A proofreading head would add `k>2` gates or apply successive gates to a candidate representation; it should preserve RankGauss-PLE and Go/NoGo initially to isolate the mechanism.

**GPU / pitfalls.** Use `[B,R,k]` logits from batched GEMMs, then `logsigmoid` and a sum across `k`; train with a classification loss plus a held-out coverage constraint or recall penalty. Fixed-depth evaluation stays branch-free. Dynamic sample compaction saves work only when enough rows exit early to offset synchronization and packing costs. Direct products can underflow and produce vanishing gradients; log-space avoids underflow but does not remove saturation. Too many stages compound false negatives, overfit near-margin labels, and can learn duplicate checks. Report FPR at fixed TPR/coverage, calibration, latency, and energy/FLOPs, not accuracy alone.

## 2. Allosteric cooperativity: MWC and KNF switches

For an MWC protein with concerted T/R conformations, `L` is the unliganded T-to-R statistical-weight ratio; ligand `i` has concentration `x_i`, `n_i` binding sites, and dissociation constants `K_R,i` and `K_T,i`. Under independent binding conditional on conformation,

\[
Z_R=\prod_i(1+x_i/K_{R,i})^{n_i},\quad
Z_T=L\prod_i(1+x_i/K_{T,i})^{n_i},\quad
P_R=\frac{Z_R}{Z_R+Z_T}.
\]

Equivalently,

\[
P_R=\sigma(\eta),\qquad
\eta=-\log L+\sum_i n_i\left[\log(1+x_i/K_{R,i})-\log(1+x_i/K_{T,i})\right].
\]

This is an exact rational, saturating multi-input switch. Its shared latent conformation couples ligand responses even though the log-odds is additive in transformed ligand concentrations. In this base model there are no direct ligand-ligand interactions within a conformation. [Monod, Wyman & Changeux 1965](https://doi.org/10.1016/S0022-2836(65)80285-6)

KNF instead allows binding to induce local conformational changes, so mixed subunit conformations are possible. A general finite-state partition-function representation is

\[
Z(x)=\sum_{s\in\{T,R\}^{n}}e^{-\beta E_s}\prod_{i=1}^{n}(1+x_i/K_{s_i,i}),\qquad
P_{\mathrm{active}}(x)=\frac{\sum_s\mathbf{1}[s\in\mathcal A]e^{-\beta E_s}\prod_i(1+x_i/K_{s_i,i})}{Z(x)}.
\]

Here `s` indexes subunit conformations and `𝒜` is the explicitly chosen active-state set. This is a general statistical-mechanical parameterization of sequential/mixed-state allostery, not a unique KNF dose-response formula: the allowed transitions, energies, and ligand affinities must be specified. Koshland, Némethy & Filmer emphasized that a binding curve alone may not identify a unique mechanism. [KNF 1966](https://doi.org/10.1021/bi00865a047)

**ML analogue.** MWC generalizes a sigmoid gate from an affine score to a sigmoid of learned saturating evidence:

\[
\eta(x)=b+\sum_i w_i\log(1+\operatorname{softplus}(v_i^\top\phi(x))/K_i),\qquad p_{\rm allost}(x)=\sigma(\eta(x)).
\]

Use separate R/T affinities for signed evidence, or a positive evidence map for ligand concentrations. This gives smooth saturation and shared cooperative switching. In contrast, `p1*p2=σ(a_1/τ)σ(a_2/τ)` is a product of two learned oblique half-space gates over RankGauss-PLE features. MWC is logistic over log-saturating inputs; DendroGateNet is a two-condition conjunction. Either can be sharper depending on parameters; neither uniformly subsumes the other at fixed width. A KNF-style mixed-state switch is a small latent-state energy model and can express richer state interactions, with cost growing as `2^n` unless structure is exploited.

**GPU / pitfalls.** Compute the MWC `η` expression directly with `log1p(x/K)` and `log L`, then apply sigmoid; parameterize `K=softplus(κ)+ε`, clamp concentrations to nonnegative values, and use `logsumexp` for KNF state weights. Broadcast over `[B, ligands]`; KNF sums over a small state axis. Exact enumeration becomes expensive for many sites. Avoid treating standardized negative-valued columns as physical concentrations without a learned positive mapping. Affinities and `L` can be weakly identifiable; large `n_i` or a sharp learned scale saturates gradients. The MWC base model’s conditional independence is a modeling assumption, not a universal binding law.

## 3. Gene-regulatory logic: Hill switches, feed-forward loops, toggles

The Hill activation and repression functions are

\[
H_n(x;K)=\frac{x^n}{K^n+x^n}=\sigma\!\left(n[\log x-\log K]\right),\qquad
H_n^{\rm rep}(x;K)=\frac{K^n}{K^n+x^n}.
\]

The Hill coefficient `n` controls steepness; it need not equal a literal count of binding sites. A multi-input AND-like gate is `∏i H_{n_i}(x_i;K_i)`. [Hill 1910](https://doi.org/10.1113/jphysiol.1910.sp001386)

**Direct comparison to annealed `p1*p2`.** Both are products of sigmoid-like terms. For positive scalar input, a Hill term is exactly a sigmoid applied to log concentration, `n(log x−log K)`. DendroGateNet applies sigmoids to learned affine projections of PLE features, `a_j=(zU_j+c_j)/τ_c`, then multiplies two terms. Hill gates therefore supply a biologically motivated log-dose geometry and tunable steepness; DendroGateNet supplies oblique feature conjunctions and an annealed temperature. The product means “all conditions pass,” not a probability normalized against alternatives. Hill gates can replace each `p_j` or form wider `∏i H_i` conjunctions, but raw concentration scales and zeros need explicit handling.

### Feed-forward loops: persistence and fold-change response

A coherent type-1 feed-forward loop (FFL) has input `x` activating both `y` and target `z`, with `y` also activating `z`. With an AND-like promoter and first-order relaxation, a compact model is

\[
\tau_y\dot y=H_a(x;K_x)-y,\qquad
\tau_z\dot z=H_b(x;K_x)H_c(y;K_y)-z.
\]

The delayed `y` branch makes target activation require persistent input in the appropriate sign configuration. In an incoherent FFL, `x` activates target production directly and also induces a repressor `r`; one representative form is

\[
\tau_a\dot a=H_a(x)-a,\quad \tau_r\dot r=H_r(x)-r,\quad
\tau_z\dot z=\frac{H_z(a)}{1+(r/K_r)^m}-z.
\]

The direct and delayed opposing paths can create transient pulses. Specific incoherent FFL parameterizations can also yield fold-change detection (FCD), where the response depends on input fold-change rather than absolute concentration; FCD is not guaranteed by every IFFL. [Mangan, Zaslaver & Alon 2003](https://doi.org/10.1016/j.jmb.2003.09.049); [Goentoro et al. 2009](https://doi.org/10.1016/j.molcel.2009.11.018)

**ML comparison and implementation.** A static MLP or current `p1*p2` has no persistence memory or adaptation to baseline. For event streams, unroll the low-dimensional ODEs for `T` fixed steps, or use exact exponential updates for each first-order filter; then read out `z_t`, pulse area, or a learned time pooling. Tensor shapes `[B,T,H]` use dense per-step operations. This adds state and temporal computation, useful only when ordering/duration or baseline changes matter. Too-long time constants delay useful decisions, too-short constants erase persistence, and FCD can discard absolute level that the task needs. Backpropagation through long unrolls is memory-heavy; coarse integration can distort thresholds.

### Bistable toggle switch: decision memory with hysteresis

Two mutually repressing genes can form a bistable toggle. A standard nondimensional Hill model is

\[
\dot x=\alpha_{x0}+\frac{\alpha_x}{1+(y/K_y)^n}-\delta_xx,\qquad
\dot y=\alpha_{y0}+\frac{\alpha_y}{1+(x/K_x)^m}-\delta_yy.
\]

For suitable parameters, nullclines intersect at two stable fixed points separated by an unstable one; a transient input can switch the state, which then persists after the pulse. This was engineered as a synthetic bistable gene network. [Gardner, Cantor & Collins 2000](https://doi.org/10.1038/35002131)

**ML comparison / GPU / pitfalls.** A toggle is recurrent latent memory with hysteresis, unlike DendroGateNet’s deterministic feed-forward map and ensemble variance. It may help a sequential classifier maintain a regime or decision under noisy observations; it is usually needless for IID rows. Use fixed-step batched ODE unrolling, softplus-constrained rates, and explicit initial-state or burn-in policy. Multiple attractors create initialization dependence, difficult gradients near separatrices, and train/test state leakage risk. Monitor convergence and state reset rules; do not call bistability “confidence.”

## 4. Chemical reaction networks: mass action, saturation, competition

For reaction `r`, let `α_ir` and `β_ir` be reactant/product stoichiometries, `S` the stoichiometric matrix, and `x_i≥0` concentrations. Reversible mass-action kinetics give

\[
v_r(x)=k_r^+\prod_i x_i^{\alpha_{ir}}-k_r^-\prod_i x_i^{\beta_{ir}},\qquad
\dot x=S v(x).
\]

Integer stoichiometries make `v` polynomial. A conservation vector `c` satisfying `c^T S=0` gives `c^T x(t)=c^T x(0)`, so limited pools couple otherwise separate reactions. The Michaelis–Menten quasi-steady-state reduction gives

\[
v(S)=\frac{V_{\max}S}{K_m+S},\qquad
v(S,I)=\frac{V_{\max}S}{K_m(1+I/K_i)+S}
\]

for one competitive inhibitor `I` (under the corresponding rapid-equilibrium / quasi-steady-state assumptions). [Michaelis & Menten 1913](https://www.chem.uwec.edu/Chem352_Resources/pages/readings/media/Michaelis_%26_Menton_1913.pdf); [Cheng & Prusoff 1973](https://doi.org/10.1016/0006-2952(73)90196-2)

For mutually exclusive binding of ligands `L_i` to one limited receptor pool `R_T`, mass action yields

\[
R+L_i\rightleftharpoons RL_i,\qquad
\theta_i=\frac{[L_i]/K_i}{1+\sum_j[L_j]/K_j},\qquad
\theta_{\emptyset}=\frac{1}{1+\sum_j[L_j]/K_j}.
\]

These occupancies are automatically normalized and mutually exclusive. Algebraically, they equal a softmax over logits `log([L_i]/K_i)` plus an empty-state logit of zero. Thus “no explicit softmax” means the normalization comes from the binding partition function; mathematically it is the same normalized exponential family. Michaelis–Menten saturation is a one-substrate version of limited-capacity normalization.

**ML comparison.** DendroGateNet’s Go/NoGo gate learns independent feature suppressions `g_i=σ(w_i/τ_g)`; its `p1*p2` combines branch conditions. Neither enforces a shared feature or expert budget. A competitive occupancy layer can make rival evidence channels share capacity, while a saturating response prevents arbitrarily large activations. This can replace softmax in a mechanistic model, but it cannot generally normalize arbitrary negative logits without mapping them to positive pseudo-concentrations. It may suppress two genuinely co-occurring signals by construction.

**GPU / pitfalls.** Fixed reaction systems map to `x.pow(stoich)`, batched products, `S @ v`, and fixed-step RK updates; use stoichiometric matrix multiplication across the batch. Use `log(x+ε)`/log-domain products for large stoichiometries, or positive state parameterizations for concentrations. Explicit Euler can create negative concentrations or drift from conserved totals; small stiff timescales demand many steps, and unconstrained learned rates can make integration unstable. Prefer conservation-aware coordinates, positive-preserving updates, and solver/step-size ablations. Fit parameters in physical or consistently normalized units. The binding denominator is stable via `logsumexp` when concentrations span large ranges.

## Top 3 Molecular/Chemical Decision Formulas to Prototype

Ranked by expected impact for noisy tabular and sequential decisions (a research prioritization, not measured performance):

1. **Proofreading cascade with a coverage target:** `log A_c(x)=Σ_j logsigmoid(s_{j,c}(x)/τ_j)`. It directly tests multiplicative false-accept suppression; report FPR at matched TPR and compute.
2. **MWC log-partition gate over RankGauss-PLE:** `p=σ(−log L+Σ_i n_i[log1p(x_i/K_Ri)−log1p(x_i/K_Ti)])`. It gives stable, saturating multi-feature switching with dense GPU ops.
3. **Competitive occupancy gate for rival branches:** `θ_i=(x_i/K_i)/(1+Σ_j x_j/K_j)`. It adds resource competition / mutual exclusion absent from independent Go/NoGo gates.

The toggle and feed-forward ODEs are the more promising choices when the benchmark genuinely contains temporal persistence, regime memory, or baseline adaptation; they rank below the static formulas for IID tables because they add state and solver cost.

## Primary references

1. Hopfield JJ. Kinetic proofreading: a new mechanism for reducing errors in biosynthetic processes requiring high specificity. *PNAS* 71 (1974): 4135–4139. [doi:10.1073/pnas.71.10.4135](https://doi.org/10.1073/pnas.71.10.4135)
2. Ninio J. Kinetic amplification of enzyme discrimination. *Biochimie* 57 (1975): 587–595. [doi:10.1016/S0300-9084(75)80139-8](https://doi.org/10.1016/S0300-9084(75)80139-8)
3. Monod J, Wyman J, Changeux JP. On the nature of allosteric transitions: a plausible model. *J Mol Biol* 12 (1965): 88–118. [doi:10.1016/S0022-2836(65)80285-6](https://doi.org/10.1016/S0022-2836(65)80285-6)
4. Koshland DE Jr, Némethy G, Filmer D. Comparison of experimental binding data and theoretical models in proteins containing subunits. *Biochemistry* 5 (1966): 365–385. [doi:10.1021/bi00865a047](https://doi.org/10.1021/bi00865a047)
5. Hill AV. The possible effects of the aggregation of the molecules of hæmoglobin on its dissociation curves. *J Physiol* 40 (1910): iv–vii. [doi:10.1113/jphysiol.1910.sp001386](https://doi.org/10.1113/jphysiol.1910.sp001386)
6. Mangan S, Zaslaver A, Alon U. The coherent feedforward loop serves as a sign-sensitive delay element in transcription networks. *J Mol Biol* 334 (2003): 197–204. [doi:10.1016/j.jmb.2003.09.049](https://doi.org/10.1016/j.jmb.2003.09.049)
7. Mangan S, Alon U. Structure and function of the feed-forward loop network motif. *PNAS* 100 (2003): 11980–11985. [doi:10.1073/pnas.2133841100](https://doi.org/10.1073/pnas.2133841100)
8. Goentoro L, Shoval O, Kirschner MW, Alon U. The incoherent feedforward loop can provide fold-change detection in gene regulation. *Mol Cell* 36 (2009): 894–899. [doi:10.1016/j.molcel.2009.11.018](https://doi.org/10.1016/j.molcel.2009.11.018)
9. Gardner TS, Cantor CR, Collins JJ. Construction of a genetic toggle switch in *Escherichia coli*. *Nature* 403 (2000): 339–342. [doi:10.1038/35002131](https://doi.org/10.1038/35002131)
10. Michaelis L, Menten ML. Die Kinetik der Invertinwirkung. *Biochemische Zeitschrift* 49 (1913): 333–369. [Original-paper scan/translation](https://www.chem.uwec.edu/Chem352_Resources/pages/readings/media/Michaelis_%26_Menton_1913.pdf)
11. Cheng Y, Prusoff WH. Relationship between the inhibition constant (Kᵢ) and the concentration of inhibitor which causes 50 per cent inhibition (I₅₀) of an enzymatic reaction. *Biochem Pharmacol* 22 (1973): 3099–3108. [doi:10.1016/0006-2952(73)90196-2](https://doi.org/10.1016/0006-2952(73)90196-2)
