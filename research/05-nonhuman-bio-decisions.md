# Non-Human Biological Decision Mechanisms: Exact Operators for ML

## Scope and evidence boundary

The project’s v0.2.1 `DendroGateNet` averages 91.48% across the four reported synthetic stress tests, above HistGBDT’s 89.96%; on `axis_noise_trap`, it scores 90.92% against HistGBDT’s 97.50%. The open failure is a sharp, axis-aligned conjunction under distractor noise. Those are the README’s reported two-seed results, not evidence for any mechanism proposed below.

I separate (i) equations used in published biological or mathematical models, from (ii) ML operators proposed here. The proposed operators are hypotheses. They have not been implemented or benchmarked in this repository. “GPU-friendly” means expressible as dense/batched tensor kernels, not necessarily cheaper than a tree model. Complexity uses batch size `B`, graph vertices `V`, edges `E`, features `d`, expanded units `M`, ensemble members `R`, classes `C`, and recurrent/solver steps `T`.

## 1. *Physarum polycephalum*: adaptive conductance and route selection

### Published dynamics

In Tero et al.’s transport-network model, each tube is an edge `e=(i,j)` with length `L_e` and conductance `D_e`. Laminar flow gives

\[
Q_{ij}=\frac{D_{ij}}{L_{ij}}(p_i-p_j), \qquad
\sum_j Q_{ij}=b_i,
\]

where the source and sink have opposite demand and internal nodes conserve flow. The Science 2010 network model updates conductance as

\[
\dot D_e=f(|Q_e|)-D_e, \qquad
f(q)=\frac{q^{\kappa}}{1+q^{\kappa}}.
\]

The saturating reinforcement `f` and unit decay rate are the published model’s choice; `\dot D=f(|Q|)-\lambda D` is the useful rescaled generalization, not a verbatim universal biological law. In a different, analytically tractable shortest-path model, Bonifaci, Mehlhorn, and Varma use unit source flow and

\[
\dot D_e=|Q_e|-D_e.
\]

They prove convergence to the unique shortest source–sink path for their model when the shortest path is unique. Do not transfer that theorem automatically to Tero’s saturating rule, arbitrary learning objectives, or a changing graph. [Tero et al., *Science* (2010)](https://doi.org/10.1126/science.1177894); [Bonifaci et al., *J. Theor. Biol.* (2012)](https://doi.org/10.1016/j.jtbi.2012.06.017); [full mathematical paper](https://arxiv.org/abs/1106.0423).

### ML translation: a conductance-gated feature/expert graph

Let a fixed candidate graph connect feature groups to intermediate experts and experts to output classes. Write its incidence matrix as `A\in\mathbb R^{V\times E}` and edge conductances as `D_e\ge D_{\min}>0`. For a training row or minibatch, create source/sink demands `b(x,y)` from active feature groups and the supervised target expert/class. Solve the weighted graph Laplacian system

\[
L(D)p=b,\qquad L(D)=A\,\operatorname{diag}(D_e/L_e)A^\top,
\qquad Q=\operatorname{diag}(D_e/L_e)A^\top p.
\]

Aggregate task-relevant traffic across a minibatch and update shared conductances with the exact exponential step for frozen flow:

\[
\bar q_e=\frac1B\sum_{n=1}^B|Q_{ne}|,\qquad
D_e^{t+1}=e^{-\lambda\Delta}D_e^t+
\frac{f(\bar q_e)}{\lambda}(1-e^{-\lambda\Delta}).
\]

For row-specific or sequential routing, retain `D_{ne}` instead of averaging. At inference, normalize flow into each expert/class to form mixture weights, or use `g_e=\sigma((\log D_e-\theta_e)/T_g)` as a smooth edge gate. Low-use edges decay toward the floor; repeatedly useful routes strengthen. A path can then encode a conditional feature bundle and expert sequence, complementing DendroGateNet’s mostly factorized feature gate and learned dendritic conjunction channels.

This is most plausible as a training-time or stream-state routing operator. It does not, by itself, make an axis-aligned AND rule: the graph’s candidate edges and demand construction must expose the relevant feature interactions. A label-dependent sink is legal only during training; inference must use class-agnostic routing or compute competing class routes without label leakage.

### GPU cost

For a dense graph and `B` separate right-hand sides, direct batched Laplacian solves cost `O(BV^3)` time and `O(BV^2)` memory. For a sparse fixed graph, `T_cg` conjugate-gradient iterations cost `O(B T_cg E)` time and `O(B(V+E))` memory, followed by `O(BE)` flow and conductance updates. If each of `C` class sinks is solved separately, multiply solve work by `C`. Keep the graph small or reuse factorizations when `D` is frozen. Sparse edge indices avoid materializing a dense `V×V` matrix. Hard edge deletion is discontinuous; a positive floor or sigmoid gate preserves gradients.

### Failure modes

- Congestion, redundant routes, and noise can reinforce the wrong paths; reinforcement is not equivalent to supervised feature selection.
- The update has state and solver cost that a static tabular row does not need. It is better motivated for sequential, grouped, or changing-regime decisions.
- The proven shortest-path result is narrow. Multiple equal shortest paths, non-unique optima, finite steps, noisy demands, or altered reinforcement rules can change the limit.
- `D` is conductance in a physical flow model. Calling it “feature importance” does not make the learned graph physically grounded.

## 2. Fly mushroom bodies: sparse expansion, k-WTA, and locality-sensitive codes

### Biological/computational mechanism

Dasgupta, Stevens, and Navlakha describe a fruit-fly olfactory pipeline: projection neurons normalize odor responses; sparse binary random projections expand roughly 50 input channels to about 2,000 Kenyon cells; feedback inhibition leaves roughly the top 5% active. They analyze the resulting sparse tag as a locality-sensitive hash (LSH) and report nearest-neighbor retrieval experiments. The LSH analysis is about similarity-preserving codes; it is not a biological claim that the fly explicitly computes a classifier. [Dasgupta et al., *Science* (2017)](https://doi.org/10.1126/science.aam9868).

### Exact operator and why locality can emerge

For normalized input `x\in\mathbb R^d`, let `S_j\subset\{1,\ldots,d\}` be a random sparse subset of size `s` for expanded unit `j`. Then

\[
z_j(x)=\sum_{i\in S_j}x_i,\quad j=1,\ldots,M,
\qquad
h_j(x)=\mathbf 1\{z_j(x)\text{ is among the top }k\},
\qquad k=\rho M.
\]

Equivalently, `z=xA` for a sparse binary matrix `A`; division by `\sqrt{s}` is an optional variance normalization for an ML implementation, not part of the biological sum. Similar inputs tend to perturb the random subset sums less than dissimilar inputs; the top-ranked units therefore have a greater chance of overlapping. Under the paper’s random-projection/tag construction, collision or tag overlap is more likely for nearby points than for distant points: that is the LSH property. Expansion supplies many candidate local projections; k-WTA turns their rank ordering into a sparse, discontinuous code with an approximately fixed activity budget. A learned readout or prototype head can associate a rare combination of winners with a rare class or pocket. The code does not prove that every rare pocket will get a dedicated unit: relevant coordinates must survive normalization and the random subsets, and the learner must observe enough positive examples.

For tabular input, a conservative hybrid is

\[
\tilde x=\operatorname{GoNoGo}(\operatorname{RankGauss}(x)),\quad
z=\operatorname{ReLU}(\tilde x A),\quad
h=\operatorname{TopKMask}(z,k),\quad
\ell_c=w_c^\top h+b_c.
\]

`RankGauss + Go/NoGo` preserves DendroGateNet’s monotone-scale normalization and empirically valuable distractor gate; fly-style expansion and k-WTA add a local code. A radial/prototype residual can make pocket matching explicit:

\[
\ell_c=w_c^\top h+b_c+\sum_{r\in\mathcal R_c}\alpha_r
\exp\!\left[-\frac{\|h-h_r\|_2^2}{2\sigma_r^2}\right].
\]

Compared with PLE, this does not allocate learned knots separately along each scalar coordinate. Compared with DendroGateNet’s dendritic AND, it searches a randomized overcomplete code and obtains hard rank-based sparsity. It may improve local discontinuity handling but lacks a guarantee for sharp axis-aligned conjunctions; the controlled comparison must retain the same parameter and operation budget.

### GPU cost

With `s` nonzeros per expanded unit, projection costs `O(BMs)` additions/multiply-adds and sparse storage costs `O(Ms)`. Dense projection costs `O(BdM)` and stores `O(dM)`. Exact top-k selection is typically `O(BM log k)` comparison work (kernel implementations vary); storing scores/masks costs `O(BM)`. The readout costs `O(BMC)`. For training, hard top-k passes gradients through selected values but not through rank changes; use a soft-threshold/sparsemax surrogate or straight-through estimator if smoother gate learning is needed. A fixed random `A` avoids learning/storing a dense projection.

### Failure modes and biological caveat

- The 2017 algorithmic abstraction treats APL inhibition as population-wide WTA. Later imaging work found spatially localized APL activity and inhibition in adult *Drosophila* mushroom bodies, so a single global threshold is not an exact circuit description. [Amin et al., *eLife* (2020)](https://doi.org/10.7554/eLife.56954).
- Random expansion can spread distractor noise as well as useful signals. Keep a learned or domain-justified pre-gate, and report sensitivity to distractor count and projection sparsity.
- k-WTA introduces rank discontinuities and ties; it can be unstable near the kth boundary and may discard several weak but jointly useful features.
- The paper’s nearest-neighbor tests do not establish gains on tabular classification, especially on `axis_noise_trap` or with imbalanced labels.

## 3. Honeybee/ant quorum: stop-signal cross-inhibition and a quorum-gated ensemble

### Evidence and scope

In honeybee nest-site choice, scouts advertise sites and send inhibitory stop signals to scouts dancing for competing sites. Seeley et al. report evidence for cross-inhibition and analyze how it can resolve deadlock when sites are similarly attractive. Ant nest emigration adds a quorum threshold that changes when a site is considered sufficiently supported; Marshall et al. model the speed/accuracy cost of decentralized assessment. These are collective choice dynamics, not proof that voting always beats an average of calibrated predictors. [Seeley et al., *Science* (2012)](https://doi.org/10.1126/science.1210361); [Marshall et al., *J. R. Soc. Interface* (2006)](https://doi.org/10.1098/rsif.2005.0075); [Pratt et al., *Behavioral Ecology and Sociobiology* (2002)](https://doi.org/10.1007/s00265-002-0487-x).

### Proposed quorum-gated accumulator

Interpret ensemble members as scouts and classes as competing sites. Member `m` emits soft support

\[
r_{mc}=\operatorname{softmax}(\ell_m/T_v)_c,
\qquad
q_c^{(t)}=\sum_{m\in\mathcal B_t}w_m r_{mc},\quad
Q_c^{(t)}=\sum_{s\le t}q_c^{(s)},
\]

where `\mathcal B_t` is the next batch of experts evaluated. Convert support to a smooth quorum signal and accumulate class evidence with cross-inhibition:

\[
g_c^{(t)}=\sigma\!\left(\frac{Q_c^{(t)}-\theta_c}{T_q}\right),
\qquad
u_c^{(t+1)}=\left[\rho\nu_c^{(t)}+e_c^{(t)}-\beta\sum_{j\ne c}g_j^{(t)}\right]_+,
\]

\[
e_c^{(t)}=\sum_{m\in\mathcal B_t}w_m\left[\ell_{mc}-\log\sum_{j\ne c}e^{\ell_{mj}}\right].
\]

At evaluation, stop when `max_c Q_c^{(t)}\ge \theta_Q` and the top accumulator margin `\nu_{(1)}-\nu_{(2)}\ge\delta`; return `softmax(\nu/T_o)`. If no quorum is reached, evaluate another expert block or abstain. In training, use the soft `g_c` and a held-out calibrated `\theta_Q,\delta`; hard stopping is an evaluation-time policy. This differs from TabM/RF’s fixed full ensemble average by explicitly charging computation for unresolved conflict and suppressing competing hypotheses.

A safe non-sequential ablation can evaluate all members once, compute weighted supports `q_c=\sum_m w_m r_{mc}`, and apply one cross-inhibition step. It gives up adaptive compute but isolates the effect of the competition rule.

### GPU cost

Computing all member logits costs the base ensemble cost, typically `O(BR C)` once hidden representations are available. Support/evidence aggregation costs `O(BRC)`. With `T` sequential blocks and already-available logits, accumulator updates cost `O(BTC)`; on-demand expert evaluation costs the sum of evaluated experts, ideally fewer than `R`. Training soft gates is dense and vectorizable. Hard early exit creates row-wise divergence; use fixed blocks, batch-level stopping, or buckets by confidence to preserve GPU efficiency.

### Failure modes

- Correlated or miscalibrated members can create a false quorum; expert weights and thresholds need held-out calibration.
- If experts are conditionally independent and calibrated, probability averaging can be statistically well-founded. Cross-inhibition can discard valid minority evidence and reduce accuracy.
- Quorum thresholds trade speed for accuracy. The output should be evaluated with risk–coverage and measured FLOPs/latency, not accuracy alone.
- Bee stop signals target dancing scouts and ants use encounter/recruitment dynamics; the equations above are an engineering abstraction, not a literal neural ensemble in an insect.

## 4. Adaptive immunity: negative selection, clonal expansion, and affinity maturation

### Biological mechanism

The relevant mechanisms occur at different stages and in different lymphocyte populations. T-cell clones reactive to self can be eliminated during thymic selection; autoreactive B-cell deletion has also been demonstrated in mouse models. In germinal centers, B-cell receptors diversify by somatic hypermutation and higher-affinity variants are selected over rounds of response. [Kappler et al., *Cell* (1987)](https://doi.org/10.1016/0092-8674(87)90568-X); [Nemazee and Bürki, *PNAS* (1989)](https://doi.org/10.1073/pnas.86.20.8039); [Berek et al., *Cell* (1991)](https://doi.org/10.1016/0092-8674(91)90289-B).

### Proposed receptor bank for rare classes/anomaly decisions

Let `S={x_i^-}` be trusted normal/self examples and `P={x_i^+}` be rare target examples. Receptor `r` stores prototype `\mu_r` and a sparse or learned metric projection `R_r`. Define a smooth affinity

\[
a_r(x)=\exp\!\left[-\frac{\|R_r(x-\mu_r)\|_2^2}{2\sigma_r^2}\right].
\]

Negative selection removes receptors matching self; a differentiable survival weight is

\[
v_r=\sigma\!\left(\frac{\theta_s-\max_{x\in S}a_r(x)}{\tau_s}\right).
\]

Clonal expansion favors receptors matching rare targets while penalizing self matches:

\[
A_r=\frac1{|P|}\sum_{x\in P}a_r(x)
-\lambda_s\max_{x\in S}a_r(x),\qquad
\pi_r^{(t+1)}=\frac{\pi_r^{(t)}e^{\eta A_r}}{\sum_j\pi_j^{(t)}e^{\eta A_j}}.
\]

Affinity maturation proposes local variants `\mu'_r=\mu_r+\epsilon_r`, `\epsilon_r\sim\mathcal N(0,\Sigma_r)`, and keeps or weights them by `A'_r` (e.g. Metropolis acceptance `min(1,e^{(A'_r-A_r)/T_m})`, or differentiable soft selection via `\pi`). The final rare-class score is

\[
s(x)=\sum_r\pi_r v_r a_r(x),\qquad \hat y=\mathbf1\{s(x)>\theta_y\}.
\]

This makes a union of local receptor neighborhoods, explicitly rejecting regions covered by self examples. With class labels, use separate target banks and a classwise calibrated threshold. Against DendroGateNet, this is a local-memory residual for rare pockets; Go/NoGo remains the global distractor defense, while the receptor bank specializes around support examples. Unlike the current global learned conjunction channels, it can spend capacity only near rare positive examples.

### GPU cost

For `K` receptors and dense `d`-dimensional features, affinity evaluation costs `O(BKd)` time and `O(BK)` activation memory; storing prototypes costs `O(Kd)`. Sparse projections with `s` selected coordinates reduce this to `O(BKs)` plus `O(Ks)` index/storage. Scoring self examples costs `O(|S|Kd)` once per training refresh, and target affinity costs `O(|P|Kd)`. Clonal resampling is `O(K)` weights plus `O(Kd)` mutations. The inference path is a batched distance matrix plus exp/reduction and is GPU-friendly; exact deletion/resampling happens between training rounds.

### Failure modes

- In high dimensions, distances concentrate; an unregularized full-dimensional metric can make every affinity nearly zero. Sparse/shared projections, robust scaling, dimension control, and threshold calibration are required.
- “Self” must cover the normal distribution. Missing normal subgroups become false alarms; label noise can delete useful receptors.
- With very few rare positives, clonal search can memorize them. Evaluate strictly with temporal/grouped splits when examples share entities and use precision–recall or risk–coverage, not accuracy alone.
- Negative selection and affinity maturation are distinct biological processes. Their composition here is an algorithmic design, not a claim that one natural cell population performs both stages in this exact way.

## 5. Chemotaxis adaptation and cephalopod distributed control

### 5a. Bacterial chemotaxis: integral feedback

Barkai and Leibler’s *E. coli* chemotaxis model explains robust adaptation through receptor modification. Yi et al. identify the integral-control structure and show the assumptions required for exact adaptation; violations produce near-perfect rather than exact adaptation. For normalized output error `y=a-a^*`, the reduced control law is

\[
\dot m=-k_I(a-a^*),\qquad a=F(u+m),\qquad k_I>0.
\]

Here `u` is ligand drive and `m` is a slow internal receptor-modification state. If the closed loop is stable and `m` is not saturated, equilibrium requires `\dot m=0`, hence `a=a^*` independent of a constant input offset `u`. The full biochemical model has additional assumptions; the reduced equation states the control principle, not all CheR/CheB kinetics. [Barkai and Leibler, *Nature* (1997)](https://doi.org/10.1038/43199); [Yi et al., *PNAS* (2000)](https://doi.org/10.1073/pnas.97.9.4649).

For positive sequential sensor features, one ML implementation uses log input so multiplicative background scale becomes an additive offset:

\[
u_t=\log(|x_t|+\epsilon),\quad a_t=\sigma(w^\top u_t+b_t),\quad
b_{t+1}=b_t+\eta(a^*-a_t).
\]

At a stable unsaturated equilibrium, a constant shift in `u_t` is canceled by the learned state `b_t`; a persistent multiplicative scale factor on raw `x` becomes such a shift after `log`. This gives a gate or latent channel stable activity under changing background. It is useful for streaming sensors, repeated measurements, and regime drift. It is inappropriate to adapt independently on a one-row IID table, and it can erase a real persistent class signal if that signal is treated as nuisance. Use context-specific states, reset/slowdown rules, or label-conditioned targets when task semantics require persistent offsets.

**GPU cost:** for `d` channels and `B` streams, the update costs `O(Bd)` per time step and `O(Bd)` state; a `T`-step scan costs `O(BTd)`. `b`, `a`, and `u` are ordinary batched tensors. Training through long scans may use truncated backpropagation or a custom scan kernel. The main limitation is temporal dependence: one state per IID row has no scientific interpretation.

### 5b. Octopus arm ganglia: local autonomy with low-bandwidth coordination

Sumbre et al. evoked arm-extension motor programs in octopus arms disconnected from the brain, with kinematics resembling normal extension. This supports peripheral motor-program autonomy, not the stronger claim that each arm makes all task-level decisions independently. Later ultrastructure found repeated ganglia and local nerve pathways along the arm. [Sumbre et al., *Science* (2001)](https://doi.org/10.1126/science.1060976); [Neacsu & Crook, *Current Biology* (2024)](https://doi.org/10.1016/j.cub.2024.09.007).

A conservative computational analogue is a hierarchy of local experts `r=1,…,R` with private state `h_r` and a compact global context `c`:

\[
h_{r,t+1}=F_r(x_{r,t},h_{r,t},c_t),\qquad
m_{r,t}=P_r h_{r,t}\in\mathbb R^q,\quad q\ll\dim(h_r),
\]

\[
c_{t+1}=G\!\left(c_t,\sum_{r=1}^R\alpha_r m_{r,t}\right),\qquad
\alpha_r=\operatorname{softmax}_r(g(c_t,m_{r,t})),
\]

\[
\hat y_t=H\!\left(c_t,\{h_{r,t}\}_{r\in\mathcal A_t}\right),
\]

where `\mathcal A_t` is the subset of locals that need central review. For tabular decisions, `r` can index feature groups or domain-specific experts; for sequences, each local handles a sensor/entity/segment while the central module arbitrates conflicts and requests extra evidence. This differs from a single dense feature mixer and from DendroGateNet’s global Go/NoGo mask: local models can retain context-specific state, and the central channel only sees compressed messages. The analogy suggests a communication bottleneck and autonomy prior, not biological weights or a proven inference rule.

**GPU cost:** with local hidden width `h`, local dense transitions cost `O(BR h^2)` per time step, central fusion costs `O(BRqg)` for central width `g`, and total sequence work is `O(BT(Rh^2+Rqg))`. Local branches can run as one batched tensor over `B×R`. Sparse local communication over `E_g` edges costs `O(BE_g h)` instead of all-to-all `O(BR^2h)`. Memory is `O(BR h+Bg)` state. Communication is cheaper only if `q\ll h` or `E_g\ll R^2`; small `R` may make a centralized layer faster.

**Failure modes:** local partitions may hide cross-group interactions and duplicate work; central fusion can become a bottleneck; shared labels and synchronization need explicit handling. The octopus evidence does not establish this exact state-space model or a low-bandwidth communication protocol. For the project's IID synthetic tests, recurrent state is unwarranted unless the benchmark explicitly introduces grouped or sequential evidence.

## Top 3 Concrete Non-Human Bio Formulas to Test Next

These are falsifiable hypotheses, not predicted results. Keep all splits, seeds, and operation budgets fixed against the current `DendroGateNet` and HistGBDT baselines.

1. **Fly expansion + top-k after existing distractor gate**
   \[
   z=\operatorname{ReLU}(\operatorname{RankGauss}(x)\odot g\; A),\qquad
   h=\operatorname{TopKMask}(z,k),\qquad
   \ell_c=w_c^\top h+b_c.
   \]
   Test `M/d\in\{4,10,20\}`, projection fan-in `s\in\{4,8,16\}`, and `k/M=0.05`. Prediction: at matched projection FLOPs, expanded top-k should beat the no-expansion and random-k controls on rare-pocket nearest-neighbor recall; failure to improve either recall or `axis_noise_trap` accuracy rejects the proposed tabular benefit. Keep a no-pre-gate ablation to detect noise amplification.

2. **Negative-selected local receptor residual**
   \[
   s(x)=\sum_r\pi_r\,\sigma\!\left(\frac{\theta_s-\max_{x^-\in S}a_r(x^-)}{\tau_s}\right)
   \exp\!\left[-\frac{\|R_r(x-\mu_r)\|^2}{2\sigma_r^2}\right],\qquad
   \hat y=\mathbf1\{s(x)>\theta_y\}.
   \]
   Add the score as a small residual to the DendroGateNet readout. Prediction: at a fixed 5% false-positive rate, it should raise recall on rare irregular pockets over the global readout; if not, the local receptor bank adds no useful support beyond learned conjunctions. Report minority-class PR-AUC and calibration across held-out groups.

3. **Flow-reinforced feature/expert paths**
   \[
   L(D)p=b(x,y),\quad Q=\operatorname{diag}(D/L)A^\top p,\quad
   D_e^{t+1}=e^{-\lambda\Delta}D_e^t+
   \frac{f(\frac1B\sum_n|Q_{ne}|)}{\lambda}(1-e^{-\lambda\Delta}).
   \]
   Prediction: on structured/grouped inputs with repeated feature-to-expert routes, this should reduce the number of active edges at equal validation loss versus unconstrained dense routing; on shuffled IID rows, it may fail to repay solve cost. Reject it if pruning does not improve held-out loss/FLOPs or if route support is unstable across seeds.

## Primary references

1. Tero, A. et al. “Rules for Biologically Inspired Adaptive Network Design.” *Science* 327, 439–442 (2010). [doi:10.1126/science.1177894](https://doi.org/10.1126/science.1177894).
2. Bonifaci, V., Mehlhorn, K., & Varma, G. “Physarum Can Compute Shortest Paths.” *Journal of Theoretical Biology* 309, 121–133 (2012). [doi:10.1016/j.jtbi.2012.06.017](https://doi.org/10.1016/j.jtbi.2012.06.017). [Open proof](https://arxiv.org/abs/1106.0423).
3. Dasgupta, S., Stevens, C. F., & Navlakha, S. “A neural algorithm for a fundamental computing problem.” *Science* 358, 793–796 (2017). [doi:10.1126/science.aam9868](https://doi.org/10.1126/science.aam9868).
4. Amin, H. et al. “Localized inhibition in the *Drosophila* mushroom body.” *eLife* 9:e56954 (2020). [doi:10.7554/eLife.56954](https://doi.org/10.7554/eLife.56954).
5. Seeley, T. D. et al. “Stop signals provide cross inhibition in collective decision-making by honeybee swarms.” *Science* 335, 108–111 (2012). [doi:10.1126/science.1210361](https://doi.org/10.1126/science.1210361).
6. Marshall, J. A. R., Dornhaus, A., Franks, N. R., & Kovacs, T. “Noise, cost and speed-accuracy trade-offs: decision-making in a decentralized system.” *Journal of the Royal Society Interface* 3, 243–254 (2006). [doi:10.1098/rsif.2005.0075](https://doi.org/10.1098/rsif.2005.0075).
7. Pratt, S. C., Mallon, E. B., Sumpter, D. J. T., & Franks, N. R. “Quorum sensing, recruitment, and collective decision-making during colony emigration by the ant *Leptothorax albipennis*.” *Behavioral Ecology and Sociobiology* 52, 117–127 (2002). [doi:10.1007/s00265-002-0487-x](https://doi.org/10.1007/s00265-002-0487-x).
8. Kappler, J. W., Roehm, N., & Marrack, P. “T cell tolerance by clonal elimination in the thymus.” *Cell* 49, 273–280 (1987). [doi:10.1016/0092-8674(87)90568-X](https://doi.org/10.1016/0092-8674(87)90568-X).
9. Nemazee, D. & Bürki, K. “Clonal deletion of autoreactive B lymphocytes in bone marrow chimeras.” *PNAS* 86, 8039–8043 (1989). [doi:10.1073/pnas.86.20.8039](https://doi.org/10.1073/pnas.86.20.8039).
10. Berek, C., Berger, A., & Apel, M. “Maturation of the immune response in germinal centers.” *Cell* 67, 1121–1129 (1991). [doi:10.1016/0092-8674(91)90289-B](https://doi.org/10.1016/0092-8674(91)90289-B).
11. Barkai, N. & Leibler, S. “Robustness in simple biochemical networks.” *Nature* 387, 913–917 (1997). [doi:10.1038/43199](https://doi.org/10.1038/43199).
12. Yi, T.-M., Huang, Y., Simon, M. I., & Doyle, J. “Robust perfect adaptation in bacterial chemotaxis through integral feedback control.” *PNAS* 97, 4649–4653 (2000). [doi:10.1073/pnas.97.9.4649](https://doi.org/10.1073/pnas.97.9.4649).
13. Sumbre, G. et al. “Control of octopus arm extension by a peripheral motor program.” *Science* 293, 1845–1848 (2001). [doi:10.1126/science.1060976](https://doi.org/10.1126/science.1060976).
14. Neacsu, D. & Crook, R. J. “Repeating ultrastructural motifs provide insight into the organization of the octopus arm nervous system.” *Current Biology* 34, 4767–4773.e2 (2024). [doi:10.1016/j.cub.2024.09.007](https://doi.org/10.1016/j.cub.2024.09.007).
