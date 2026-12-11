# Economics, Markets, and Social Choice as Decision Math

## Scope and architecture anchor

This note translates established results in information economics, market aggregation, mechanism design, social choice, and sequential testing into testable extensions for structured and sequential ML. The equations below are exact under their stated assumptions; the DendroGateNet adaptations are research proposals, not claims of measured gains.

The current v0.2.1 path is

\[
x \xrightarrow{\text{RankGauss + PLE}} \phi(x)
\xrightarrow{\text{global gate }g_j=\sigma(w_{g,j}/\tau_g)}
z^{(m)}=(g\odot d_m)\odot\phi(x)
\xrightarrow{U_1,U_2,\;\sigma,\;\text{product}}
h^{(m)}
\xrightarrow{W_{\rm lin}} \ell^{(m)}.
\]

Here \(d_{mj}=2\sigma(w_{{\rm div},mj})\); the two sigmoid branch responses are multiplied, each member is trained with cross-entropy, and prediction probabilities are the arithmetic mean
\[
p_{\rm DG}(y\mid x)=\frac1M\sum_{m=1}^M\operatorname{softmax}(\ell^{(m)}(x))_y.
\]
Thus the existing Go/NoGo parameter \(g_j\) is global across rows, while \(d_{mj}\) varies by member but not by sample. With batch size \(N\), encoded width \(D=dP\) (\(P\) PLE channels per feature), \(R\) branches, \(M\) members, and \(K\) classes, the dominant forward work is approximately \(2MNDR+MNRK\) multiply-adds, compiled as batched dense matrix multiplications plus sigmoid/product/reduction kernels.

---

## 1. Rational inattention: make feature acquisition depend on observed context

Sims models a finite information-processing capacity; Matějka and McKay show that, with Shannon mutual-information costs and discrete choices, the optimal choice rule is a generalized logit.

Let \(X\) be a payoff-relevant state, \(A\) a discrete action, and \(\pi(a\mid x)\) a stochastic decision rule. The agent solves
\[
\max_{\pi}\;
\mathbb E[u(A,X)]-\lambda I(X;A),
\qquad
I(X;A)=\sum_{x,a}p(x)\pi(a\mid x)
\log\frac{\pi(a\mid x)}{p(a)}.
\]
The first-order condition, together with the marginal-consistency condition, gives
\[
\boxed{
\pi(a\mid x)=
\frac{p(a)\exp(u(a,x)/\lambda)}
{\sum_b p(b)\exp(u(b,x)/\lambda)}
},
\qquad
p(a)=\sum_x p(x)\pi(a\mid x).
\]
The prior is endogenous: this is a fixed point, not an ordinary softmax with a freely chosen intercept. As \(\lambda\to0\), probability concentrates on utility-maximizing actions; as \(\lambda\to\infty\), choices approach the unconditional prior.

### Exact feature-query interpretation

At an acquisition step, let \(C\) be a cheap context already observed for this row, such as metadata or a small always-on feature block. Let alternatives \(s\in\mathcal S\) be “stop”, “query feature group 1”, …, or a small set of admissible feature bundles. Define
\[
v_s(c)=
\underbrace{R(c)-\mathbb E_{X_s\mid c}[R(c,X_s)]}_{\text{expected Bayes-risk reduction}}
-c_s,
\]
where \(R(c)\) is current Bayes risk and \(c_s\) is the acquisition/compute cost. Applying the same rational-inattention problem to the context and query action,
\[
\max_{q(s\mid c)}
\mathbb E[v_S(C)]-\lambda I(C;S),
\]
gives the exact context-dependent query law
\[
\boxed{
q(s\mid c)=
\frac{q(s)\exp(v_s(c)/\lambda)}
{\sum_{r\in\mathcal S}q(r)\exp(v_r(c)/\lambda)}
},
\qquad q(s)=\mathbb E_C[q(s\mid C)].
\]
This is the clean route from a static global feature gate to a sample-adaptive one: compute a context from information already available, score the expected value of each next feature query, and use the generalized logit to choose which query to make. After observing that feature, update the context and repeat. If the menu consists of full masks \(s\subseteq\{1,\ldots,d\}\), the equation is exact but has up to \(2^d\) actions. A practical exact small-menu version queries one group at a time; a factorized sigmoid gate or top-k mask is an approximation unless its separability assumptions are enforced.

For DendroGateNet, replace the scalar \(g_j\) by a contextual gate \(g_j(c_n)\), and retain member diversity:
\[
G_{mnj}=g_j(c_n)d_{mj},\qquad
z^{(m)}_{n}=G_{mn}\odot\phi(x_n).
\]
The value head can predict \(v_s(c_n)\) from cheap context features. Crucially, an unobserved feature cannot be used to decide whether to acquire itself. Conditioning the gate on the complete row is a useful conditional-computation heuristic, but it is not an information-acquisition model and does not save sensor/feature-computation cost if the full row was already read.

**GPU path and cost.** A context/value GEMM produces \(V\in\mathbb R^{N\times |\mathcal S|}\) at \(O(ND_c|\mathcal S|)\); a log-sum-exp or softmax and marginal reductions cost \(O(N|\mathcal S|)\). The existing DendroGateNet GEMMs remain unchanged for selected features. Actual inference savings require grouped feature loading and sparse/bucketed execution; multiplying already materialized dense tensors by near-zero gates saves no GEMM FLOPs. Full subset enumeration is exponential; one-query menus, small bundles, or an approximate factorized gate keep the action dimension manageable.

**Caveats.** The value estimates can be wrong under shift, and misspecified costs can make the gate systematically over-acquire or under-acquire. Mutual information charges dependence between context and query choice, not raw FLOPs; hardware latency, memory access, and sensor costs need explicit prices. The generalized logit is stochastic. Replacing it with argmax at inference changes the decision rule and may reduce its exploration or calibration properties. A learned context must not leak label information.

---

## 2. Prediction markets, Kelly weights, proper scores, and Bregman pools

### Probability averaging versus wealth-weighted aggregation

The current DendroGateNet prediction is the uniform linear pool
\[
p_{\rm lin}(y\mid x)=\frac1M\sum_m p_m(y\mid x),
\qquad p_m=\operatorname{softmax}(\ell_m).
\]
This is simple, bounded, permutation-invariant, and is exactly the pooling rule implemented by averaging member probabilities.

With expert weights \(\pi_{m,t}\), a prequential Kelly/Bayesian mixture is
\[
p_t(y\mid x)=\sum_m\pi_{m,t}p_{m,t}(y\mid x),\qquad
\boxed{
\pi_{m,t+1}=
\frac{\pi_{m,t}p_{m,t}(y_t\mid x_t)}
{\sum_j\pi_{j,t}p_{j,t}(y_t\mid x_t)}
}.
\]
The update multiplies each expert’s relative wealth by its realized probability and renormalizes. It is the Bayesian posterior update over fixed expert identities under log loss, and the associated log score is \(\log p_t(y_t\mid x_t)\). For offline tabular training, weights can instead be estimated on a disjoint calibration fold by minimizing log loss; they must not be tuned on the evaluation labels.

A logarithmic opinion pool uses a different geometry:
\[
\boxed{
p_{\log}(y\mid x)=
\frac{\prod_m(p_m(y\mid x)+\epsilon)^{\alpha_m}}
{\sum_k\prod_m(p_m(k\mid x)+\epsilon)^{\alpha_m}}
=
\operatorname{softmax}_y\left(
\sum_m\alpha_m\log(p_m(y\mid x)+\epsilon)
\right).
}
\]
This is geometric averaging: an expert assigning near-zero probability can strongly suppress a class. When member logits are normalized log probabilities, weighted-logit averaging followed by softmax is the same rule up to class-independent constants. It is not the arithmetic mean currently used in v0.2.1.

### Proper scores and Bregman-optimal aggregation

For a strictly convex potential \(\Phi\), define
\[
D_\Phi(p,q)=\Phi(p)-\Phi(q)-\langle\nabla\Phi(q),p-q\rangle.
\]
The two orientations yield different barycenters:
\[
\arg\min_{q\in\Delta_K}\sum_m\alpha_mD_\Phi(p_m,q)
=\sum_m\alpha_mp_m,
\]
\[
\arg\min_{q\in\Delta_K}\sum_m\alpha_mD_\Phi(q,p_m)
=(\nabla\Phi)^{-1}\left(\sum_m\alpha_m\nabla\Phi(p_m)\right),
\]
with the appropriate simplex normalization in the second expression. For negative entropy \(\Phi(p)=\sum_kp_k\log p_k\), the second barycenter is the logarithmic opinion pool. Log loss has regret \(D_{\rm KL}(p\Vert q)\); the multiclass Brier score has squared-error regret \(\|p-q\|_2^2\). Proper scores make forecasts truthful in expectation when the evaluation distribution is the forecaster’s true belief; they do not guarantee that a learned member is calibrated.

Hanson’s logarithmic market scoring rule (LMSR) supplies a differentiable market-price map over outcome claims:
\[
C(\mathbf q)=b\log\sum_{k=1}^K e^{q_k/b},\qquad
\boxed{p_k=\frac{\partial C}{\partial q_k}
=\operatorname{softmax}(\mathbf q/b)_k}.
\]
A trade \(\Delta\mathbf q\) costs \(C(\mathbf q+\Delta\mathbf q)-C(\mathbf q)\); the log score determines the realized payoff. LMSR is a price mechanism, not itself an expert-pooling rule. In an ML analogue, one can treat calibrated member evidence as trades and read the equilibrium class prices from the softmax, but this requires defining a scale for evidence and a risk budget. Kelly weighting, linear/log pooling, and LMSR answer related but distinct questions.

**GPU path and cost.** Pooling an existing \([M,N,K]\) probability tensor costs \(O(MNK)\) reductions. The log pool adds \(O(MNK)\) log/exp operations and a classwise log-sum-exp. LMSR is one log-sum-exp/softmax per row, \(O(NK)\), after evidence is accumulated. Kelly updates cost \(O(MK)\) per labeled row (or \(O(MNK)\) per batch). These aggregation steps follow the DendroGateNet batched GEMMs and need no new dense expert forward pass.

**Caveats.** Uniform probability averaging is robust to a single member’s bounded probability change (each member has weight \(1/M\)); it can still fail when errors are highly correlated. Log pools and averaged raw logits can become overconfident and are sensitive to severe miscalibration; clip probabilities and calibrate temperature on held-out data. Wealth weights can chase noise, especially on small or shifting validation streams. LMSR’s scale \(b\) controls price sensitivity and worst-case market-maker loss; it has no automatic interpretation as a neural-network temperature. Do not claim one pooling geometry dominates without proper-score and calibration evaluation.

---

## 3. Mechanism design: price scarce routes instead of adding a balance penalty

Let \(r\) index candidate experts, feature groups, or compute branches. For row \(n\), let \(v_{nr}\) be the predicted value of assigning route \(r\), and \(c_r\) its compute cost. A budgeted allocation is
\[
\max_{z_{nr}\in\{0,1\}}
\sum_{n,r}v_{nr}z_{nr}
\quad\text{s.t.}\quad
\sum_r c_rz_{nr}\le B_n,
\qquad
\sum_nz_{nr}\le C_r.
\]
The first constraint caps per-row compute; the second is a batch capacity for expert \(r\). Introduce nonnegative shadow prices \(\lambda_n\) and \(\mu_r\). The Lagrangian is
\[
\mathcal L=
\sum_{n,r}(v_{nr}-\lambda_nc_r-\mu_r)z_{nr}
+\sum_n\lambda_nB_n+\sum_r\mu_rC_r,
\]
so the relaxed separable routing decision is
\[
\boxed{z_{nr}=\mathbf 1[v_{nr}-\lambda_nc_r-\mu_r>0]}.
\]
Prices can be updated by projected dual ascent:
\[
\lambda_n\leftarrow[\lambda_n+\eta(\sum_rc_rz_{nr}-B_n)]_+,
\qquad
\mu_r\leftarrow[\mu_r+\eta(\sum_nz_{nr}-C_r)]_+.
\]
For equal-cost top-k routing this reduces to choosing the top-k values; for unequal costs it is a dual-priced approximation to a knapsack problem. A posted price is the special case where \(\lambda\) or \(\mu\) is fixed by the system operator.

VCG gives a truthful payment when bidders have private values and the mechanism chooses the welfare-maximizing feasible allocation. For route bidder \(i\), the Clarke pivot payment is the externality
\[
p_i^{\rm VCG}
=
\max_{z\in\mathcal F_{-i}}\sum_{j\ne i}v_jz_j
-
\sum_{j\ne i}v_jz_j^*.
\]
In a learned MoE, experts usually are not strategic agents submitting private bids, so VCG truthfulness is not the main benefit. Its useful analogy is to charge a route for the scarce compute it consumes. A dual-price router can enforce a real budget or capacity without an auxiliary load-balancing loss.

For DendroGateNet, a contextual value head can score whether querying feature group \(r\) or evaluating member \(m\) is expected to reduce risk. Batch capacity prices \(\mu_r\) can limit expensive branches; per-row prices \(\lambda_n\) can stop low-value work. The current member diversity gates \(d_{mj}\) remain useful as candidate specialization, while the allocation makes actual compute conditional.

**GPU path and cost.** A score GEMM from context embeddings to \(R\) routes costs \(O(ND_cR)\). Capacity enforcement needs top-k/threshold reductions and segmented counts, typically \(O(NR)\), followed by dispatch/gather and selected-expert GEMMs. Dense evaluation of every expert still costs its full \(O(NR\cdot\text{expert FLOPs})\); a price mask saves compute only with sparse dispatch or grouped execution. Prices can be broadcast and updated with reductions; no expensive auction solver is required for equal-cost top-k routing.

**Caveats.** A capacity constraint prevents unbounded traffic to one expert, but does not ensure useful specialization or better accuracy. If one expert truly dominates, concentrating work there may be optimal; artificial balance would reduce welfare. Dual prices can oscillate and require step-size control. Integer knapsack allocation is not exactly solved by the per-route threshold when costs differ. VCG assumes strategic agents, private values, and welfare-maximizing allocation; copying its payment formula into ordinary SGD does not automatically provide incentive compatibility.

---

## 4. Social choice and aggregation geometry

Let member \(m\) give class probabilities \(p_m\), with reliability weights \(w_m\ge0\), \(\sum_mw_m=1\).

**Probability pooling (linear pool):**
\[
P_k=\sum_mw_mp_{mk}.
\]
It preserves the probability simplex and matches DendroGateNet when \(w_m=1/M\). It is cardinal: probabilities’ magnitudes matter.

**Logit pooling (logarithmic pool):**
\[
L_k=\sum_mw_m\log(p_{mk}+\epsilon),\qquad
Q_k=\frac{e^{L_k}}{\sum_je^{L_j}}.
\]
It aggregates log evidence and corresponds to the reverse-orientation KL/Bregman centroid. A single member’s extreme confidence can move it sharply unless logits/probabilities are calibrated or clipped.

**Pairwise Condorcet margins:**
\[
D_{ab}=\sum_mw_m(p_{ma}-p_{mb}),\qquad D_{ab}=-D_{ba}.
\]
A Condorcet class satisfies \(D_{ab}>0\) for every \(b\ne a\). With ranking-only members, replace the probability margin by
\[
D_{ab}=\sum_mw_m
\left(\mathbf1[a\succ_m b]-\mathbf1[b\succ_m a]\right).
\]
This discards arbitrary logit scale and is bounded per member. It can nevertheless produce cycles such as \(a\succ b\), \(b\succ c\), \(c\succ a\).

Two cycle-handling alternatives are:
\[
\text{Borda}(a)=\sum_mw_m(K-\operatorname{rank}_m(a)),
\]
and the Kemeny ranking
\[
\pi^*=\arg\max_{\pi}\sum_{a\prec_\pi b}D_{ab}.
\]
Borda is a simple rank consensus and can pick a winner even in a Condorcet cycle. Kemeny finds the ranking with maximum total pairwise support, but exact optimization is NP-hard as the number of classes grows.

**Blackwell informativeness.** A signal \(X\) is at least as informative as \(Z\) if \(Z\) can be generated by garbling \(X\):
\[
P(z\mid\theta)=\sum_x P(z\mid x)P(x\mid\theta).
\]
Then \(X\) weakly improves expected utility for every decision problem and prior. This is stronger and more decision-relevant than saying one representation has larger mutual information or lower entropy. For feature acquisition, it says a feature block is redundant when its signal is only a stochastic post-processing of already observed features. It does not order arbitrary trained classifiers unless their outputs are modeled as experiments conditional on the latent state.

**Adversarial noise, heavy tails, and miscalibration.** Linear pooling bounds one member’s coordinate-wise influence by its weight because each probability lies in \([0,1]\), but correlated wrong experts remain wrong. Rank-based pairwise votes bound each member’s margin contribution and are insensitive to extreme score scales; they also discard useful confidence and can cycle. Logit pooling can be sharp when members are calibrated and complementary, but is vulnerable to one overconfident member. For heavy-tailed member scores, compare clipped logits, trimmed/median pairwise margins, and probability pools with held-out reliability weights. None is universally robust; tune with adversarial/member-corruption stress tests and report proper scores, calibration, and accuracy separately.

**GPU path and cost.** Probability and logit pooling are \(O(MNK)\) reductions after the usual DendroGateNet GEMMs. Probability pairwise margins require \(O(MNK^2)\) pair comparisons, which can be tiled over class pairs to bound memory. Borda needs ranking/sort operations \(O(MNK\log K)\). Kemeny requires a combinatorial search (at least exponential in \(K\) in general) and is practical only for small label sets; its pairwise score matrix itself is cheap to form. The reductions and pairwise kernels are GPU-parallel, though they are not all GEMMs.

---

## 5. Wald tests, optimal stopping, value of information, and Gittins indices

### SPRT: accumulate evidence until a boundary is crossed

For two hypotheses \(H_0,H_1\) and conditionally independent observations \(Y_t\), the cumulative log-likelihood ratio is
\[
S_t=\sum_{i=1}^t\log\frac{p(Y_i\mid H_1)}{p(Y_i\mid H_0)}.
\]
With target type-I and type-II errors \(\alpha,\beta\), Wald’s SPRT uses approximate boundaries
\[
A=\log\frac{1-\beta}{\alpha},\qquad
B=\log\frac{\beta}{1-\alpha},
\]
accepting \(H_1\) if \(S_t\ge A\), accepting \(H_0\) if \(S_t\le B\), and acquiring another observation otherwise. Wald and Wolfowitz establish the sample-size optimality of the SPRT for the simple-hypothesis setting at matched error constraints. The displayed thresholds are approximations because finite-sample likelihood-ratio overshoot means both error probabilities need not equal their nominal targets exactly.

### Exact decision-theoretic stopping rule

For a multiclass posterior belief \(b\), let
\[
R(b)=\min_a\sum_y b_y\,\ell(a,y)
\]
be the minimum current decision risk. Querying feature group \(j\) costs \(c_j\) and yields observation \(o\), updating the belief to \(b_{j,o}\). With a finite query horizon, the exact Bellman equation is
\[
V_t(b)=\min\left\{
R(b),\;
\min_j\left[c_j+\mathbb E_{o\mid b,j}V_{t+1}(b_{j,o})\right]
\right\},
\qquad V_T(b)=R(b).
\]
Therefore the exact stop condition is
\[
\boxed{
\text{stop iff }R(b)\le
\min_j\left[c_j+\mathbb E_{o\mid b,j}V_{t+1}(b_{j,o})\right].
}
\]
The one-step value of information is
\[
\operatorname{VoI}_j(b)=
R(b)-\mathbb E_{o\mid b,j}R(b_{j,o})-c_j.
\]
If no later queries are permitted, acquire \(j\) exactly when \(\operatorname{VoI}_j(b)>0\). With multiple future queries, greedy one-step VoI is generally not exact; the Bellman value is.

### Gittins index: exact only for the rested-bandit assumptions

For independent, rested arms with discounted reward and discount \(\gamma\in(0,1)\), an arm-state index can be written
\[
G_j(s)=
\sup_{\tau\ge1}
\frac{
\mathbb E_s[\sum_{t=0}^{\tau-1}\gamma^t r_{j,t}]
}{
\mathbb E_s[\sum_{t=0}^{\tau-1}\gamma^t]
}.
\]
The optimal discounted allocation selects the arm with the largest index (including a retirement/stop option). This is a powerful route to exact feature-query priorities only when acquisition streams have the indexability assumptions: independent arms, rested state when not selected, and separable rewards. Correlated tabular features and shared classification loss usually violate those assumptions, so a generic “Gittins feature score” is a heuristic unless the model is constructed to satisfy them.

### DendroGateNet / LCA connection

DendroGateNet is currently a one-pass full-row predictor; it does not implement sequential stopping. A sequential extension can group PLE features by acquisition cost, reveal one group per step, update partial branch pre-activations, then update class log-odds or an LCA state. Stop using the Bellman risk rule (or a calibrated SPRT boundary for a binary subproblem). A cheap partial context can also drive the rational-inattention query law in Section 1.

For a group \(G_t\), cache its contribution to branch sums:
\[
a^{(r)}_{t}=\sum_{j\in G_t}\phi_j(x_j)U^{(r)}_j,
\qquad
a^{(r)}_{1:t}=a^{(r)}_{1:t-1}+a^{(r)}_t,
\]
then evaluate the partial dendritic/product and readout features. The full model’s shared, batched GEMMs still compile well; each acquired group adds about \(O(MN|G_t|PR)\) arithmetic plus an \(O(NK)\) stop check. With variable exit times, bucket rows by active step or compact active rows. If the full dense pass is run before checking the boundary, early stopping saves no compute.

**Caveats.** SPRT assumes known likelihoods, a specified hypothesis pair, and an observation model whose evidence increments are valid; correlated features invalidate naive additive log-likelihoods. Bellman optimality requires correct transition/value models and can be expensive over large belief spaces. Estimated VoI can be noisy and biased by label leakage. Calibrate thresholds on held-out data and measure actual latency/FLOPs and risk-coverage, not only accuracy.

---

## Primary references

1. Christopher A. Sims (2003), “Implications of Rational Inattention,” *Journal of Monetary Economics* 50(3), 665–690. [DOI](https://doi.org/10.1016/S0304-3932(03)00029-1)
2. Filip Matějka and Alisdair McKay (2015), “Rational Inattention to Discrete Choices: A New Foundation for the Multinomial Logit Model,” *American Economic Review* 105(1), 272–298. [DOI](https://doi.org/10.1257/aer.20130047)
3. Robin Hanson (2007), “Logarithmic Market Scoring Rules for Modular Combinatorial Information Aggregation,” *Journal of Prediction Markets* 1(1), 3–15. [DOI](https://doi.org/10.5750/jpm.v1i1.417)
4. J. L. Kelly Jr. (1956), “A New Interpretation of Information Rate,” *Bell System Technical Journal* 35(4), 917–926. [DOI](https://doi.org/10.1002/j.1538-7305.1956.tb03809.x)
5. Leonard J. Savage (1971), “Elicitation of Personal Probabilities and Expectations,” *Journal of the American Statistical Association* 66(336), 783–801. [DOI](https://doi.org/10.1080/01621459.1971.10482346)
6. L. M. Bregman (1967), “A Relaxation Method of Finding a Common Point of Convex Sets and its Application to the Solution of Problems in Convex Programming,” *USSR Computational Mathematics and Mathematical Physics* 7(3), 200–217. [DOI](https://doi.org/10.1016/0041-5553(67)90040-7)
7. William Vickrey (1961), “Counterspeculation, Auctions, and Competitive Sealed Tenders,” *The Journal of Finance* 16(1), 8–37. [DOI](https://doi.org/10.1111/j.1540-6261.1961.tb02789.x)
8. Edward H. Clarke (1971), “Multipart Pricing of Public Goods,” *Public Choice* 11(1), 17–33. [DOI](https://doi.org/10.1007/BF01726210)
9. Theodore Groves (1973), “Incentives in Teams,” *Econometrica* 41(4), 617–631. [DOI](https://doi.org/10.2307/1914085)
10. David Blackwell (1951), “Comparison of Experiments,” *Proceedings of the Second Berkeley Symposium on Mathematical Statistics and Probability*, 93–102. [DOI](https://doi.org/10.1525/9780520411586-009)
11. H. Peyton Young (1974), “An Axiomatization of Borda’s Rule,” *Journal of Economic Theory* 9(1), 43–52. [DOI](https://doi.org/10.1016/0022-0531(74)90073-8)
12. H. P. Young and A. Levenglick (1978), “A Consistent Extension of Condorcet’s Election Principle,” *SIAM Journal on Applied Mathematics* 35(2), 285–300. [DOI](https://doi.org/10.1137/0135023)
13. Abraham Wald (1945), “Sequential Tests of Statistical Hypotheses,” *The Annals of Mathematical Statistics* 16(2), 117–186. [DOI](https://doi.org/10.1214/aoms/1177731118)
14. Abraham Wald and Jacob Wolfowitz (1948), “Optimum Character of the Sequential Probability Ratio Test,” *The Annals of Mathematical Statistics* 19(3), 326–339. [DOI](https://doi.org/10.1214/aoms/1177730197)
15. J. C. Gittins (1979), “Bandit Processes and Dynamic Allocation Indices,” *Journal of the Royal Statistical Society: Series B* 41(2), 148–164. [DOI](https://doi.org/10.1111/j.2517-6161.1979.tb01068.x)

---

## Top 3 Economics-Derived Decision Formulas to Prototype

1. **Contextual rational-inattention query gate**
   \[
   q(s\mid c)=\frac{q(s)e^{\operatorname{VoI}_s(c)/\lambda}}
   {\sum_rq(r)e^{\operatorname{VoI}_r(c)/\lambda}},
   \qquad
   G_{mnj}=d_{mj}\sum_{s:j\in s}q(s\mid c_n).
   \]
   Prototype on a small set of feature groups with an always-on context; compare against static \(g_j\) at matched measured FLOPs.

2. **Dual-priced sparse routing**
   \[
   z_{nr}=\mathbf1[v_{nr}-\lambda_nc_r-\mu_r>0],
   \qquad
   \mu_r\leftarrow[\mu_r+\eta(\operatorname{load}_r-C_r)]_+.
   \]
   Enforce actual per-batch expert/feature capacity and compare risk versus latency against an auxiliary balance penalty.

3. **Bayes-risk stopping**
   \[
   \text{stop iff }R(b)\le\min_j\{c_j+\mathbb E_{o\mid b,j}V(b_{j,o})\}.
   \]
   Add grouped-feature incremental evaluation and report risk-coverage plus realized compute on mixed-difficulty rows.
