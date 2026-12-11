# Higher Algebra, Sheaves, Logic, and Non-Euclidean Decision Spaces

This note tests five mathematical lenses against the actual tabular problem in this repository. The computational path for each is explicit; the transfer claims are separated from results already established in graph, logic, or causal-inference papers.

## 1. Many-valued logic: differentiable conjunctions

### Definition and the v0.2.1 baseline

A t-norm is an associative, commutative, coordinatewise nondecreasing operation \(T:[0,1]^2\to[0,1]\) with \(T(p,1)=p\). It is a fuzzy conjunction. Its \(k\)-ary extension is independent of parenthesization. The dual disjunction is \(S(a,b)=1-T(1-a,1-b)\). The standard families and additive-generator view are surveyed by [Klement, Mesiar, and Pap (2000)](https://www.kybernetika.cz/content/2000/3/363/paper.pdf) and [Klement, Mesiar, and Pap (2004)](https://doi.org/10.1016/j.fss.2003.06.007).

In v0.2.1, two branch logits are converted to \(p_i=\sigma(a_i/\tau_c)\), then combined as \(h=s\,p_1p_2\). The two \(a_i\) values are dense affine projections of the gated, flattened RankGauss+PLE representation. Thus the implemented conjunction is a product t-norm over **two branch memberships**; it is not yet a conjunction over \(k\) independently learned feature tests. If \(p_i=\sigma(z_i/\tau)\), then

\[
T_\Pi(p_1,\ldots,p_k)=\prod_{i=1}^k p_i,\qquad
\frac{\partial T_\Pi}{\partial z_j}
=\left(\prod_{i\ne j}p_i\right)\frac{p_j(1-p_j)}{\tau}.
\]

If all memberships are at most \(\rho<1\), this derivative is at most \(\rho^{k-1}/(4\tau)\). The signal can therefore shrink exponentially as arity grows. There is no mathematical cliff at \(k=3\): for \(p_i=1/2,\tau=1\), the derivative is \(1/16\) at \(k=3\), and then decays geometrically. Small temperatures add the separate sigmoid-saturation factor \(p_j(1-p_j)/\tau\). The present two-input product does not itself establish a deep-conjunction gradient failure.

### Taxonomy and gradient trade-offs

For \(p_i\in[0,1]\), the common \(k\)-ary definitions and useful gradient facts are:

| Conjunction | \(k\)-ary definition | Gradient behavior |
| --- | --- | --- |
| Product | \(T_\Pi=\prod_i p_i\) | \(\partial T/\partial p_j=\prod_{i\ne j}p_i\); smooth, but attenuates exponentially when many predicates are below one. |
| Gödel / minimum | \(T_G=\min_i p_i\) | Piecewise linear. Away from ties, only the unique minimum receives gradient; other predicates receive zero. At ties use a subgradient. |
| Łukasiewicz | \(T_L=\max(0,\sum_i p_i-k+1)\) | Gradient is 1 in \(p\)-space when the sum is above \(k-1\), and 0 in the dead region below it; nondifferentiable at the hinge. At large \(k\), the active region can be small. |
| Hamacher | \(T_{H,\gamma}(x,y)=\dfrac{xy}{\gamma+(1-\gamma)(x+y-xy)}\), \(\gamma\ge0\) | Smooth off the defined \((0,0)\) limit. \(\gamma=1\) is product; \(\gamma=0\) is the Hamacher product. Its binary partial \(\partial_x T=y[\gamma+(1-\gamma)y]/D^2\), \(D=\gamma+(1-\gamma)(x+y-xy)\). Compose this binary operator \(k-1\) times; gradients still depend on the full chain. |
| Dombi | \(T_{D,\lambda}(x,y)=\left[1+\left(\left(\frac{1-x}{x}\right)^\lambda+\left(\frac{1-y}{y}\right)^\lambda\right)^{1/\lambda}\right]^{-1}\), \(\lambda>0\) | Strictly parameterized smooth conjunction on the interior; \(\lambda=1\) equals Hamacher \(\gamma=0\), \(\lambda\to\infty\) approaches min, and \(\lambda\to0^+\) approaches drastic conjunction. Use endpoint limits for \(x,y\in\{0,1\}\). |
| Frank | \(T_{F,s}(x,y)=\log_s\!\left(1+\dfrac{(s^x-1)(s^y-1)}{s-1}\right)\), \(s>0,\ s\ne1\) | Smooth in the interior; \(s\to0\) gives min, \(s=1\) product, \(s\to\infty\) Łukasiewicz. For \(q=1+(s^x-1)(s^y-1)/(s-1)\), \(\partial_xT=s^x(s^y-1)/((s-1)q)\). |

The parameter families interpolate conjunction semantics; they do not remove the sigmoid chain rule. Minimum's sparse gradient can train only the currently weakest condition. Łukasiewicz avoids product attenuation only while active, then has an exact zero-gradient region. Dombi and Frank offer tunable shapes, but no family uniformly dominates product for all membership configurations.

A useful generated family works in log space. Let \(a_i=-\log(\max(p_i,\epsilon))\), \(q>0\), and \(A=\sum_i a_i^q\). Then

\[
T_q(p_1,\ldots,p_k)=\exp(-A^{1/q}),\qquad
\log T_q=-\left(\sum_i(-\log p_i)^q\right)^{1/q}.
\]

It is the additive-generator t-norm for \(f(p)=(-\log p)^q\); \(q=1\) is product and \(q\to\infty\) approaches min. Its probability-output derivative is

\[
\frac{\partial T_q}{\partial p_j}
=T_q\,A^{1/q-1}\frac{(-\log p_j)^{q-1}}{p_j}.
\]

Using \(\log T_q\) directly as a score removes the multiplicative \(T_q\) factor from that score's derivative, which can help optimization. It changes the scale and semantics of the head, however, and exact zeros need clipping or a separate boundary rule.

### Boolean sharpness and the axis-noise diagnosis

Every t-norm agrees with Boolean AND on crisp inputs: \(T(b_1,\ldots,b_k)=\bigwedge_i b_i\) for \(b_i\in\{0,1\}\). Exact sharpness comes from hard predicates such as \(b_i=\mathbf 1[u_i^\top z-t_i\ge0]\), not from choosing Frank over product. At inference these predicates give true step boundaries and exact conjunctions. Their ordinary gradients are zero almost everywhere; a practical relaxation anneals sigmoid temperature and then hardens, or uses a straight-through estimator with a known forward/backward mismatch.

The repository's *axis_noise_trap* label is \((A\mathbin{\mathrm{xor}}B)\mathbin{\mathrm{or}}C\), where each of \(A,B,C\) is a pair of axis-aligned threshold tests over four informative columns and there are 30 Gaussian distractors. The reported v0.2.1 score is 90.92%, versus 97.50% for HistGBDT. A crisp rule bank can represent the target exactly (apart from the injected label flips): \(A=(x_0>0.35)\land(x_1<0.25)\), \(B=(x_2<-0.45)\land(x_3>-0.10)\), \(C=(x_0<-0.8)\land(x_2>0.6)\), then \((A\land\neg B)\lor(\neg A\land B)\lor C\). But swapping the t-norm alone cannot guarantee that the model discovers those four columns. The current dense oblique projections and learned sparse gate must still find the right tests and suppress distractors. This is an architecture-and-optimization hypothesis, not a measured fix.

**GPU path and cost.** Keep the existing batched projection: for \(M\) members, batch \(B\), encoded width \(D=d_{\rm eff}P\), and \(R\) branches, compute \(ZU_1\) and \(ZU_2\), sigmoid, then replace the pointwise product with the chosen elementwise t-norm. The projection cost is \(O(MBDR)\); the conjunction costs \(O(MBRk)\) for arity \(k\), with no data-dependent branching. A hard rule bank uses the same GEMMs for oblique predicates plus threshold/Boolean kernels. It is still vectorizable, but hard thresholds are not differentiable. Current total projection cost is unchanged by a t-norm swap.

**Trap.** Do not attribute all six-plus points to fuzzy AND. The ablation says removing the dendritic conjunction slightly improved *axis_noise_trap*; the system also has a high-dimensional PLE basis, gate optimization, branch learning, and finite-sample variance. Compare the gate, threshold sharpness, and predicate bank separately.

## 2. Cellular sheaves for heterogeneous tabular features

### Mathematical object and proposed adaptation

A cellular sheaf \(\mathcal F\) on a graph assigns a vector space (stalk) \(\mathcal F(v)\) to each vertex and \(\mathcal F(e)\) to each edge, plus a linear restriction map \(A_{v\preceq e}:\mathcal F(v)\to\mathcal F(e)\) for every incidence. For an oriented edge \(e=(u,v)\), the coboundary of a 0-cochain \(h=(h_v)_v\) is

\[
(\delta^0 h)_e=A_{v\preceq e}h_v-A_{u\preceq e}h_u,\qquad
L_{\mathcal F}=(\delta^0)^\ast\delta^0,\qquad
\dot h=-L_{\mathcal F}h.
\]

Unlike a graph Laplacian that compares same-coordinate vectors directly, \(L_{\mathcal F}\) compares their projections into an edge-specific space. This is the mechanism behind [Hansen and Ghrist's cellular-sheaf Laplacians](https://doi.org/10.1007/s41468-019-00038-7). [Bodnar et al., Neural Sheaf Diffusion (NeurIPS 2022)](https://papers.neurips.cc/paper_files/paper/2022/file/75c45fca2aa416ada062b26cc4fb7641-Paper-Conference.pdf) learn such restriction maps for graph signals and study heterophily and oversmoothing. Those experiments are on graph learning; they do not establish a win on ordinary feature tables.

For one table row, make each column or typed feature group a vertex. Encode numeric values, categorical values, and missingness into their own stalks, e.g. \(h_j=\phi_j(x_j)\in\mathbb R^{q_j}\). Connect only domain-meaningful or training-fold-learned interactions. For edge \(e=(u,v)\), project both stalks into \(\mathbb R^{q_e}\). A one-step update is

\[
h^{(t+1)}=h^{(t)}-\eta\,\delta^{0\ast}\delta^0 h^{(t)},\qquad
z=\operatorname{concat}_{v} h_v^{(T)},\qquad
\hat y=\operatorname{MLP}(z).
\]

With trainable maps, the residual compares transformed meanings instead of asserting that two feature vectors should become equal. This could preserve heterophilic relations and mixed feature types that uniform Euclidean smoothing erases. It addresses dense all-to-all feature mixing by making interaction support explicit; it does not make an unknown feature graph correct.

**GPU path and cost.** Batch rows as \(H_v\in\mathbb R^{B\times q_v}\). Per edge, use batched GEMMs \(R_e=H_vA_{v\preceq e}^{\top}-H_uA_{u\preceq e}^{\top}\), followed by adjoint GEMMs and sparse scatter-add to the incident vertices. For \(T\) diffusion steps, cost is

\[
O\!\left(TB\sum_{e=(u,v)}(q_vq_e+q_uq_e)\right)
\]

multiply-adds, plus the vertex encoders and sparse gathers. Map storage is \(O(\sum_{e=(u,v)}(q_vq_e+q_uq_e))\). Low-rank maps \(A=UV^\top\) replace each \(q_vq_e\) product with \(r(q_v+q_e)\). Avoid constructing a dense block Laplacian; apply \(\delta\) and \(\delta^\ast\) as sparse incidence operations.

**Trap.** A table has no canonical feature graph. An arbitrary learned graph can encode leakage or merely rediscover dense attention; a weak edge objective can collapse maps toward zero. Fix the graph from domain semantics or select it inside each training fold, regularize map norms/ranks, and compare against no diffusion and ordinary interaction layers. Heterogeneous stalk dimensions add bookkeeping and parameter cost.

## 3. Ultrametric and hyperbolic decision geometry

### Tree-induced ultrametrics

An ultrametric strengthens the triangle inequality:

\[
d(x,z)\le\max\{d(x,y),d(y,z)\}.
\]

A rooted clustering tree with nondecreasing node heights \(h\) from leaves toward the root induces the cophenetic distance \(d_T(x,y)=h(\operatorname{LCA}(x,y))\), with \(d_T(x,x)=0\). This is an ultrametric; equivalently, \(d_T\le t\) partitions points into nested clusters. See the definition and tree construction in [Roy and Pokutta (JMLR 2017)](https://jmlr.csail.mit.edu/papers/v18/17-081.html). A classifier's ordinary root-to-leaf path length is **not** automatically an ultrametric; the cophenetic heights must be monotone. If multiple observations occupy one leaf, this is a pseudometric on observations until they are separated or given within-leaf distances.

This geometry represents nested neighborhoods and sharp regime membership directly. A tree-prototype classifier can use \(s_k(x)=-\beta d_T(x,c_k)^2+b_k\) and a softmax over prototypes. A differentiable tree can instead predict conditional branch probabilities \(q_v(x)=\sigma((u_v^\top z-t_v)/\tau)\); a leaf probability is the product of branch probabilities along its path. Tree routing gives exact local partitions at hard inference, while soft routing makes all examples contribute gradients.

### Hyperbolic embedding and prototype routing

For curvature \(-c<0\), Poincaré-ball points satisfy \(c\|u\|^2<1\), and their distance is

\[
d_{\mathbb B}^c(u,v)=\frac{1}{\sqrt c}\operatorname{arcosh}\!\left(
1+\frac{2c\|u-v\|^2}{(1-c\|u\|^2)(1-c\|v\|^2)}
\right).
\]

A linear feature map \(a=Wz+b\) can be mapped to the ball by \(\exp_0^c(a)=\tanh(\sqrt c\|a\|)a/(\sqrt c\|a\|)\), with the continuous zero-norm limit. For class or rule prototypes \(m_k\), use logits \(\ell_k=-\beta d_{\mathbb B}^c(\exp_0^c(a),m_k)^2+b_k\). To route a hierarchy node toward child \(L\), one option is \(q_{v,L}(x)=\sigma((d(x,m_{v,R})^2-d(x,m_{v,L})^2)/\tau)\); recursively multiplying conditional probabilities gives leaf masses. The Lorentz model instead uses \(\langle X,Y\rangle_L=-X_0Y_0+\sum_{i>0}X_iY_i\), \(\langle X,X\rangle_L=-1/c\), and \(d_L(X,Y)=c^{-1/2}\operatorname{arcosh}(-c\langle X,Y\rangle_L)\). [Nickel and Kiela (2017)](https://arxiv.org/abs/1705.08039) show parsimonious Poincaré embeddings for latent hierarchies; their [Lorentz-model follow-up (ICML 2018)](https://proceedings.mlr.press/v80/nickel18a.html) reports more efficient optimization for their taxonomy task.

Hyperbolic volume grows exponentially with radius, matching the growth of branching trees. [Sarkar (2011)](https://www.pure.ed.ac.uk/ws/portalfiles/portal/18015898/Sarkar_2011_Low_Distortion_Delaunay_Embedding_of_Trees_in_Hyperbolic_Plane.pdf) gives a low-distortion construction for weighted trees in the hyperbolic plane. This does **not** prove that hyperbolic geometry is universally lower-distortion than every Euclidean embedding; the advantage is most plausible for genuinely hierarchical data and fixed low dimension. Tabular rows often have no known hierarchy.

**Failure mode addressed.** Flat Euclidean prototype heads allocate capacity to many sibling clusters and can blur nested rare subpopulations. Tree routing preserves nested conditional decisions; hyperbolic prototypes can represent many hierarchical leaves with radial depth. Neither fixes spurious feature selection or gives GBDT's exact threshold selection for free.

**GPU path and cost.** Map \(Z\in\mathbb R^{B\times D}\) to \(A=ZW\) in \(O(BDH)\), project to the ball, then calculate distances to \(K\) prototypes using squared norms and a GEMM for \(AM^\top\), costing \(O(BKH)\) plus elementwise norms, divisions, and \(\operatorname{arcosh}\). Lorentz scoring is a dot-product GEMM plus lift and \(\operatorname{arcosh}\). A \(K\)-prototype layer is branch-free; evaluating all internal tree nodes costs \(O(BNH)\), whereas hard active-path routing costs \(O(BLH)\) for depth \(L\) but needs data-dependent gathers and can diverge across GPU lanes. Soft routing all leaves is \(O(BNH)\) or \(O(BK)\) when node scores are precomputed. An ultrametric lookup over \(K\) fixed prototypes costs \(O(BK)\) after leaf assignment, but the hard assignment itself is discrete.

**Trap.** Poincaré points near the boundary cause poor conditioning; clamp norms below \(1/\sqrt c\), monitor distance precision, and consider the Lorentz parameterization. A learned metric is not evidence that the data have a useful hierarchy. Compare against Euclidean prototypes at matched dimension, parameter count, and inference cost.

## 4. Formal Concept Analysis and closed decision rules

### Galois connection and concept lattice

A formal context is \(K=(G,M,I)\): objects \(G\) (training rows), attributes \(M\) (e.g. discretized feature intervals and class labels), and incidence \(gIm\). Define antitone derivations

\[
A'=\{m\in M:\forall g\in A,\ gIm\},\qquad
B'=\{g\in G:\forall m\in B,\ gIm\}.
\]

They form a Galois connection; \(A''\) and \(B''\) are closure operators. A formal concept is a pair \((A,B)\) with \(A'=B\) and \(B'=A\). Concepts ordered by extent inclusion (equivalently reverse intent inclusion) form a complete lattice. These are the core constructions in [Ganter and Wille, Formal Concept Analysis: Mathematical Foundations (1999)](https://doi.org/10.1007/978-3-642-59830-2).

For a tabular classifier, create Boolean attributes such as \(m_{j,t}=\mathbf 1[x_j\le t]\), interval bins, categorical levels, and a decision attribute \(y=c\). A closed intent \(B\) is a maximal condition set shared by its extent \(A\). If label attribute \(c\in B\), the concept yields a rule \(B_{\rm cond}\Rightarrow c\); with noisy labels store empirical support and confidence rather than treating it as a logical implication. At prediction, retrieve concepts whose condition intent is contained in the row's attribute set and rank by calibrated confidence, support, or specificity. Overlapping closed rules can express combinations that a greedy tree would have to commit to in a single partition.

**Failure mode addressed.** Greedy trees may miss a useful closed conjunction because an early split has weak marginal gain. Dense networks may blur the exact conjunction or duplicate equivalent rules. Closure merges attribute sets with identical extents and makes rule subsumption explicit. It is a candidate rule head, not a universal replacement for trees.

**GPU path and cost.** Once a bounded candidate set of \(K\) intents is enumerated, store row attributes \(X\in\{0,1\}^{B\times m}\) and candidate attributes \(C\in\{0,1\}^{K\times m}\). Dense support matching uses \(XC^\top\) and checks whether the overlap equals each candidate's cardinality: \(O(BKm)\) multiply-adds. Bit-packed attributes use wordwise AND and popcount at about \(O(BK\lceil m/w\rceil)\) machine-word operations, with class counts accumulated by segmented reductions. Rule prediction is a matrix/bitset operation; concept-lattice construction is a separate mining step.

**Trap.** The number of formal concepts can be exponential in \(\min(|G|,|M|)\). Exact enumeration does not become a small matmul merely because inference can be vectorized. Discretization choices control semantics and rule count; many thresholds create redundant attributes. Mine closed intents with minimum support, cap the candidate lattice, and report the cap.

## 5. Causal invariance versus sparse distractor gating

### Sparsity selects; invariance tests mechanisms

A Go/NoGo gate learns \(g_j\in[0,1]\) with a risk objective such as

\[
\min_{\theta,g}\ \widehat R(\theta;g\odot X)+\lambda\|g\|_1.
\]

This favors a sparse predictor in the observed training distribution. It does not distinguish a causal feature from a spurious feature that is predictive in every observed row.

Invariant Causal Prediction (ICP) uses multiple environments \(e\in\mathcal E\). For a candidate parent set \(S\), the structural claim is that the conditional law \(P_e(Y\mid X_S)\) is invariant across environments. ICP tests candidate sets and returns the intersection of accepted sets; under the paper's structural assumptions, the causal parent set has a finite-sample coverage guarantee. See [Peters, Bühlmann, and Meinshausen (JRSS B 2016)](https://people.math.ethz.ch/~peterbu/Files/Manuscripts/invariant-causal-prediction.pdf). In regression form, a common model is \(Y=X_S^\top\beta+\varepsilon\) with the residual mechanism for \(Y\mid X_S\) stable across \(e\).

Invariant Risk Minimization (IRM) seeks a representation \(\Phi\) for which the same classifier is optimal in each environment:

\[
\min_{\Phi,w}\sum_{e\in\mathcal E_{\rm tr}}R^e(w\circ\Phi)
\quad\text{s.t.}\quad
w\in\arg\min_{\bar w}R^e(\bar w\circ\Phi)\ \ \forall e.
\]

The common IRMv1 relaxation is

\[
\min_{\Phi}\sum_e R^e(1\cdot\Phi)
+\lambda\sum_e\left\|
\left.\nabla_w R^e(w\cdot\Phi)\right|_{w=1}
\right\|_2^2.
\]

The gate penalty asks “how many observed predictors are used?”; the invariance constraint asks “does one predictor mechanism remain optimal across environments?” These are distinct. Combine them only when the environment splits represent meaningful interventions, sites, time periods, or acquisition regimes. Invariant risk can improve shift robustness only under suitable environment coverage and modeling assumptions; invariance is not causal identification by itself. [IRM's original formulation](https://arxiv.org/abs/1907.02893) and [later analysis of its risks](https://arxiv.org/abs/2010.05761) make this an active methodological question.

**Failure mode addressed.** A sparse gate can suppress random distractors yet retain a shortcut correlated with the label in the training split. Environment-wise invariance penalizes reliance on features whose predictive relationship changes under environment shift. Conversely, if no meaningful environments or shifts exist, it adds an unidentifiable regularizer and does not explain the present IID *axis_noise_trap* gap.

**GPU path and cost.** Group each minibatch by environment and run shared \(\Phi\) and classifier GEMMs; compute per-environment risks and their gradient penalties. For \(E\) environments, batch size \(B\), hidden width \(H\), and input width \(D\), the forward cost remains the base \(O(BDH)\), plus per-environment reductions. IRMv1 requires differentiating each environment risk with respect to the scalar classifier weight and backpropagating its squared gradient, so it needs higher-order autograd (or equivalent Hessian-vector products); do not describe it as a plain extra matmul. Memory and cost grow with the retained higher-order graph. ICP is a statistical testing/model-selection procedure over candidate subsets, generally combinatorial and not an end-to-end GPU layer.

**Trap.** Environments must be defined before tuning and remain separated from test data. Arbitrary random splits can make false invariance look real; too few or too-similar environments do not expose shortcuts. IRMv1 can optimize a surrogate without satisfying the original constrained problem, and invariant predictors can still be noncausal if the environments fail to perturb the relevant confounding structure.

## Top 3 Pure-Math Decision Formulations to Test Next

1. **Crisp-limit logical branch bank.** On *axis_noise_trap*, compare the existing two-dense-branch product with four gated axis thresholds, a soft-to-hard schedule, and explicit \((A\land\neg B)\lor(\neg A\land B)\lor C\). Keep the Go/NoGo gate as a separate factor so the test can say whether the gain comes from sharpness or feature selection.
2. **Support-capped FCA rule head.** Discretize training-fold columns into a small interval vocabulary, enumerate frequent closed intents, and add calibrated rules over the neural logits. This tests non-greedy conjunction discovery while keeping lattice growth observable and bounded.
3. **Typed sheaf interaction layer, only with a defensible feature graph.** Start from a small domain-defined graph and low-rank restriction maps; compare against a matched-budget dense interaction layer. Reserve hyperbolic/ultrametric prototypes for a dataset with an explicit or independently validated hierarchy, and causal invariance for real environment shifts.

## Primary references

- Erich Peter Klement, Radko Mesiar, and Endre Pap. “Generated Triangular Norms.” *Kybernetika* 36(3), 2000, 363–377. [Paper](https://www.kybernetika.cz/content/2000/3/363/paper.pdf).
- Erich Peter Klement, Radko Mesiar, and Endre Pap. “Triangular norms. Position paper II: General constructions and parameterized families.” *Fuzzy Sets and Systems* 145, 2004, 411–438. [DOI](https://doi.org/10.1016/S0165-0114(03)00327-0).
- Jakob Hansen and Robert Ghrist. “Toward a Spectral Theory of Cellular Sheaves.” *Journal of Applied and Computational Topology* 3, 2019, 315–358. [DOI](https://doi.org/10.1007/s41468-019-00038-7).
- Cristian Bodnar et al. “Neural Sheaf Diffusion: A Topological Perspective on Heterophily and Oversmoothing in GNNs.” *NeurIPS 2022*. [Proceedings paper](https://papers.neurips.cc/paper_files/paper/2022/file/75c45fca2aa416ada062b26cc4fb7641-Paper-Conference.pdf).
- Aurko Roy and Sebastian Pokutta. “Hierarchical Clustering via Spreading Metrics.” *Journal of Machine Learning Research* 18, 2017, 1–35. [Paper](https://jmlr.csail.mit.edu/papers/v18/17-081.html).
- Maximilian Nickel and Douwe Kiela. “Poincaré Embeddings for Learning Hierarchical Representations.” *NeurIPS 2017*. [arXiv](https://arxiv.org/abs/1705.08039).
- Maximillian Nickel and Douwe Kiela. “Learning Continuous Hierarchies in the Lorentz Model of Hyperbolic Geometry.” *ICML 2018*. [PMLR](https://proceedings.mlr.press/v80/nickel18a.html).
- Rik Sarkar. “Low Distortion Delaunay Embedding of Trees in Hyperbolic Plane.” *Graph Drawing 2011*. [Paper](https://www.pure.ed.ac.uk/ws/portalfiles/portal/18015898/Sarkar_2011_Low_Distortion_Delaunay_Embedding_of_Trees_in_Hyperbolic_Plane.pdf).
- Bernhard Ganter and Rudolf Wille. *Formal Concept Analysis: Mathematical Foundations.* Springer, 1999. [DOI](https://doi.org/10.1007/978-3-642-59830-2).
- Jonas Peters, Peter Bühlmann, and Nicolai Meinshausen. “Causal inference by using invariant prediction: identification and confidence intervals.” *JRSS B* 78(5), 2016, 947–1012. [Paper](https://people.math.ethz.ch/~peterbu/Files/Manuscripts/invariant-causal-prediction.pdf).
- Martin Arjovsky, Léon Bottou, Ishaan Gulrajani, and David Lopez-Paz. “Invariant Risk Minimization.” 2019. [arXiv](https://arxiv.org/abs/1907.02893).
- Jonathan Rosenfeld, Amir Rosenfeld, Yonatan Belinkov, and Nir Shavit. “The Risks of Invariant Risk Minimization.” *ICLR 2021*. [arXiv](https://arxiv.org/abs/2010.05761).
