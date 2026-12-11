# Speculative Execution, GPU Scheduling, and Error-Correcting Decisions

## Scope and claim discipline

This note asks whether three established tools can be turned into decision mechanisms: speculative execution with rollback, variable-work scheduling, and decoding over redundant codes or factor graphs. The mathematical identities below are exact under their stated assumptions. The proposed integration with `DendroGateNet`, LCA, PonderNet, and tabular data is a hypothesis to test, not a result already demonstrated by the cited systems papers.

One important boundary: a nonzero discrepancy threshold that skips the verifier cannot, by itself, preserve the verifier's full output distribution exactly. Exact sampling and calibrated fast-path risk control are therefore given as separate operating modes. Similarly, no universal batch-size or early-exit cutoff can be named for a T4, A100, or CPU without timing the actual model, kernels, precision, and queue policy. The exact device-specific break-even conditions are derived below.

## 1. Speculative decision cascades and rollback

### 1.1 Transactional decision path

Let $x$ be an input, $\mathcal A$ a finite action or class set, $P_x(a)$ the declared target decision distribution, and $Q_x(a)$ a cheap proposal. A practical cascade is:

```text
x -> draft q -> provisional action / trajectory -> parallel verifier p
                                      |                         |
                                      +-- accept and commit ----+
                                      +-- reject, resample residual, squash descendants
```

The draft could be a shallow tree, LUT, linear head, or a small `DendroGateNet` head. The verifier could be the full `DendroGateNet`, a deep ensemble, or a normalized energy model. For a batch, score every candidate against the verifier in one batched pass. Keep candidate state and any dependent work provisional until verification commits it. This mirrors Tomasulo-style issue of ready work and the reorder-buffer requirement that architectural state commit in order; rollback discards speculative descendants after the first invalid dependency. It is most useful for sequential decisions or action plans. A one-shot class prediction has nothing to reorder, so its analogue is simply “draft, verify, keep or replace.”

### 1.2 Exact speculative sampling

For one decision, draw $a\sim Q_x$, then accept it with probability

\[
\alpha_x(a)=\min\!\left(1,\frac{P_x(a)}{Q_x(a)}\right).
\]

If rejected, sample from the normalized residual

\[
R_x(a)=\frac{[P_x(a)-Q_x(a)]_+}{Z_x},\qquad
Z_x=\sum_b[P_x(b)-Q_x(b)]_+=\operatorname{TV}(P_x,Q_x),
\]

where \(\operatorname{TV}(P,Q)=\tfrac12\sum_a|P(a)-Q(a)|\). The acceptance probability is

\[
\Pr(\mathrm{accept}\mid x)=\sum_a\min(P_x(a),Q_x(a))=1-\operatorname{TV}(P_x,Q_x).
\]

The output law is exactly the target:

\[
Q_x(a)\alpha_x(a)+Z_xR_x(a)
=\min(P_x(a),Q_x(a))+[P_x(a)-Q_x(a)]_+
=P_x(a).
\]

This is the modified rejection-sampling construction used by speculative decoding; the target and draft need the same action support, or the residual must explicitly include target-only actions. With verifier time \(t_v\), draft time \(t_d\), and residual-sampling/rollback time \(t_r\), exact expected latency for one row is

\[
\boxed{\mathbb E[T_{\rm exact}\mid x]=t_d(x)+t_v(x)+\operatorname{TV}(P_x,Q_x)t_r(x).}
\]

The exactness does not require a well-calibrated draft. A poor draft only increases the residual probability and can erase the speed benefit. Conversely, high agreement improves speed but does not make the target verifier unnecessary in this exact mode.

For an autoregressive trajectory with $k$ draft steps, let \(\alpha_j=1-\operatorname{TV}(P_j,Q_j)\) at the realized prefix before step $j$. Sequential exact verification accepts a draft prefix until its first rejection, then draws the residual token and discards the later draft suffix. With a bonus target token on complete acceptance, the expected number of committed tokens in a round is

\[
\mathbb E[N_k]=1+\sum_{i=1}^{k}\prod_{j=1}^{i}\alpha_j.
\]

If verification scores the whole block in parallel, the exact expected latency per committed token is

\[
\frac{t_d(k)+t_v(k+1)+\sum_{i=1}^{k}
  \left(\prod_{j<i}\alpha_j\right)(1-\alpha_i)t_{r,i}}
 {1+\sum_{i=1}^{k}\prod_{j=1}^{i}\alpha_j},
\]

where \(t_{r,i}\) is the cost of replacing the first rejected token at position $i$. This formula assumes the draft and target distributions are evaluated at the same accepted prefix. It is a sequential analogue, not a claim that a tabular classifier automatically benefits from token-style speculation.

### 1.3 Calibrated screening: bounded risk, not exact preservation

To avoid running the heavy verifier on every row, let a cheap screen emit discrepancy score \(D(x)\) and threshold \(\tau\). Use \(Q_x\) directly when \(D(x)\le\tau\); for \(D(x)>\tau\), run the exact speculative rule above. The per-input output law is then

\[
\widetilde P_x=
\begin{cases}
Q_x,&D(x)\le\tau,\\
P_x,&D(x)>\tau,
\end{cases}
\qquad
\operatorname{TV}(\widetilde P_x,P_x)
=\mathbf1[D(x)\le\tau]\operatorname{TV}(Q_x,P_x).
\]

Thus a certificate \(\sup_{x:D(x)\le\tau}\operatorname{TV}(P_x,Q_x)\le\epsilon\) gives a worst-case \(\epsilon\) distribution error on the fast region. More commonly, calibrate a *marginal* guarantee: choose \(\tau\) on a tuning split; on a separate iid audit split, evaluate \(d_i=\operatorname{TV}(P_{x_i},Q_{x_i})\) for the accepted rows. For $m$ accepted audit rows,

\[
U_\delta=\min\!\left(1,\bar d+\sqrt{\frac{\log(1/\delta)}{2m}}\right)
\]

is a one-sided Hoeffding upper bound on \(\mathbb E[d\mid D\le\tau]\) with confidence at least \(1-\delta\), under iid calibration and deployment from the same distribution. If \(\rho=\Pr(D\le\tau)\), then the expected output-law deviation is at most \(\rho U_\delta\); for any loss \(\ell\in[0,1]\), the absolute change in expected loss relative to target sampling is at most the same quantity. This is a distribution-level, population guarantee, not a per-row certificate. Calibrating verifier disagreement instead of TV bounds disagreement with that verifier, not error against ground truth. Distribution shift invalidates the stated guarantee.

Let \(p_H=\Pr(D>\tau)\) and \(r_H=\mathbb E[\operatorname{TV}(P_x,Q_x)\mid D>\tau]\). If probe cost is \(t_s\) and stage times are fixed, the threshold cascade has

\[
\mathbb E[T_\tau]=t_d+t_s+p_Ht_v+p_Hr_Ht_r,
\]

with single-row latency distribution

\[
\Pr(T=t_d+t_s)=1-p_H,\quad
\Pr(T=t_d+t_s+t_v)=p_H(1-r_H),\quad
\Pr(T=t_d+t_s+t_v+t_r)=p_Hr_H.
\]

For batched execution, replace fixed verifier and rollback costs by profiled cost curves \(G_v(n)\), \(G_r(n)\). If \(N_H\) rows trip the screen and \(N_R\le N_H\) are rejected after exact verification, the batch makespan is

\[
T_B=t_d(B)+t_s(B)+\mathbf1[N_H>0]G_v(N_H)+\mathbf1[N_R>0]G_r(N_R).
\]

Its expectation and full latency distribution follow exactly by summing this expression over the joint count law of \((N_H,N_R)\) (binomial/multinomial for iid equal-rate rows; Poisson-binomial when row risks differ). The rowwise mean above is not a substitute for batch makespan: one difficult row can keep a batch alive.

**Exactness boundary.** A nonzero \(\tau\) that simply accepts $Q_x$ on the low-discrepancy path gives a risk-controlled approximation, not exact distribution preservation. Exact preservation with verifier skipping requires an exact certificate that \(P_x=Q_x\) throughout that fast region, or must still execute the acceptance/residual correction there. A deterministic threshold on a noisy estimated discrepancy is not the rejection-sampling coin and cannot be advertised as exact.

### 1.4 Structural relation to kinetic proofreading

For a candidate substrate \(s\in\{+, -\}\), let \(q_{j,s}=\Pr(\text{pass stage }j\mid\text{all prior stages passed},s)\). The chain rule gives

\[
Q_s=\prod_{j=1}^{k}q_{j,s},\qquad
\frac{Q_-}{Q_+}=\prod_{j=1}^{k}\frac{q_{j,-}}{q_{j,+}}.
\]

This is the exact stage-probability isomorphism to the kinetic proofreading cascade in [Note 06](06-biochem-gene-reaction-networks.md): every useful checkpoint has \(q_{j,-}/q_{j,+}<1\), sharpening the wrong/right accepted-product ratio while reducing yield and spending time. In the biochemical model, each stage’s pass rate can be written \(k_{p,j}/(k_{p,j}+k_{\mathrm{off},j,s})\); the cascade uses driven, delayed reactions and is not free discrimination.

The analogy has a strict limit. A pass-only classifier cascade behaves like proofreading and can reject true examples. Exact speculative sampling instead restores rejected probability mass with \(R_x\), so its final output law remains \(P_x\). The common structure is sequential checkpoints, conditional pass probabilities, and a cost for reaching later stages; residual resampling has no literal ATP or molecular counterpart. Use log probabilities, \(\log Q_s=\sum_j\log q_{j,s}\), as Note 06 recommends, to avoid numerical underflow.

## 2. GPU-efficient variable-compute decisions

### 2.1 Work, warps, and the straggler law

Let row $i$ exit after \(K_i\in\{1,\ldots,D\}\) stages. Define \(s_j=\Pr(K_i\ge j)\), the survival probability into stage $j$, and \(n_j=\sum_{i=1}^B\mathbf1[K_i\ge j]\). The theoretical per-row work is \(\sum_iK_i\), but ordinary dense batched GPU kernels still evaluate all $B$ rows unless the implementation removes inactive rows or the kernel can avoid their work.

When one row maps to one lane and branches are data-dependent, a warp executes a stage while any lane in that warp needs it. For warp width $W$, iid depths with CDF $F_K$, and per-stage warp cost $c_j$,

\[
\Pr(\max_{i\le W}K_i\ge j)=1-F_K(j-1)^W,
\quad
\mathbb E[T_{\rm warp}]=L+\sum_{j=1}^{D}c_j[1-F_K(j-1)^W].
\]

With constant stage cost $c$, this is \(L+c\,\mathbb E[\max_iK_i]\), where \(\mathbb E[\max_iK_i]=\sum_j[1-F_K(j-1)^W]\), not \(cW\mathbb E[K]\). CUDA documents 32-lane warps and masked execution for divergent branches. This formula applies to lane-wise branch kernels; it does **not** model the common case where each layer is a dense GEMM over all rows. In that case, masking output writes alone usually leaves the matrix work at $B$.

### 2.2 Exact compaction break-even and minimum fill

For device \(h\in\{\mathrm{T4},\mathrm{A100},\mathrm{CPU}\}\), measure:

- \(L_{h,j}\): launch or scheduling cost for stage $j$;
- \(G_{h,j}(n)\): stage service time at active batch size $n$, excluding launch and data movement;
- \(C_{h,j}(B,n)\): gather/compact/scatter, synchronization, and state-copy cost;
- \(C_{h,\mathrm{probe}}(B)\): exit-score or discrepancy-screen cost.

For a realized depth vector and compacted active counts $n_j$,

\[
T_{h,\mathrm{early}}=
C_{h,\mathrm{probe}}(B)+
\sum_{j=1}^{D}\mathbf1[n_j>0]\{L_{h,j}+G_{h,j}(n_j)+C_{h,j}(B,n_j)\},
\]

while a full-depth implementation costs its *measured* \(T_{h,\mathrm{full}}(B,D)\), including the actual fused/unfused kernel plan. Early exit is a wall-clock win on device $h$ if and only if

\[
\boxed{T_{h,\mathrm{early}}<T_{h,\mathrm{full}}.}
\]

For iid rows, \(n_j\sim\mathrm{Binomial}(B,s_j)\), so the exact expected compacted time is

\[
\mathbb E[T_{h,\mathrm{early}}]=C_{h,\mathrm{probe}}(B)+
\sum_{j=1}^{D}\left[(1-(1-s_j)^B)L_{h,j}
+\sum_{n=1}^{B}\binom Bn s_j^n(1-s_j)^{B-n}G_{h,j}(n)
+\mathbb E C_{h,j}(B,n_j)\right].
\]

This assumes each stage’s compacted active count is available; actual exit-depth dependence makes the counts nested, but the expectation of each stage cost still uses its marginal distribution. With no compaction, the active tensor remains size $B$, so set \(G_{h,j}(n_j)=G_{h,j}(B)\): early-exit masks then save no dense-GEMM work and can only add probe/branch overhead.

For a single tail of $r$ remaining layers after a split, compaction from $B$ rows to $n=\phi B$ is worthwhile exactly when

\[
G_{h,\mathrm{tail}}(B)-G_{h,\mathrm{tail}}(n)
>C_{h,\mathrm{compact}}(B,n)+L_{h,\mathrm{extra}}.
\]

That is the measured break-even condition. Define \(B_{\mathrm{sat},h}(\eta)\) as the smallest active batch that meets the application’s chosen throughput floor \(\eta\) on device $h$. A bucket is usefully filled only if

\[
\phi\ge\phi_{\min,h}=B_{\mathrm{sat},h}(\eta)/B.
\]

In the explicitly approximate linear service regime \(G_{h,\mathrm{tail}}(n)=r a_h n\), the two conditions combine to

\[
\boxed{\phi_{\min,h}\le\phi<1-\frac{C_{h,\mathrm{compact}}+L_{h,\mathrm{extra}}}{r a_hB}.}
\]

If this interval is empty, compaction cannot both meet the throughput floor and beat the full batch in that regime. Real GPU timings are nonlinear near saturation and launch-bound sizes, so use measured \(G_h(n)\) rather than extrapolating the linear approximation.

There is no defensible universal numeric \(\phi_{\min}\), exit fraction, or FLOP-to-latency conversion for “T4” or “A100.” The exact rule is to profile each device separately at the actual model width, precision, batch size, and kernel fusion. A T4-specific gain is \(T_{\mathrm{T4,early}}<T_{\mathrm{T4,full}}\); an A100-specific gain is the same inequality with A100’s own cost curves. An accelerator beats a CPU baseline only if \(T_{\mathrm{GPU,early}}<T_{\mathrm{CPU,chosen}}\), under the same task, batch, precision, and latency accounting. None of these inequalities is established numerically here. For CPU worker pools, coarse row tasks and work stealing reduce core idling; Blumofe–Leiserson’s \(T_1/P+O(T_\infty)\) result assumes fully strict computations and is a scheduling bound, not a hardware benchmark.

### 2.3 Bucketing, MLFQ, and continuous batching

Depth bucketing moves rows with similar predicted \(K_i\) together, reducing warp maxima and preventing easy rows from dragging difficult rows through every stage. If bucket $b$ has $n_b$ rows and depth $d_b$, its measured cost is \(T_h(n_b,d_b)\). Sorting/histogramming is beneficial only when

\[
C_{h,\mathrm{bucket}}(B)+\sum_bT_h(n_b,d_b)<T_{h,\mathrm{full}}(B,D).
\]

A practical MLFQ policy has “likely easy,” “uncertain,” and “hard” queues. Start every row in the cheap queue; if its exit test fails, promote it and resume its saved state at the next stage. Age queued hard rows so short-job preference cannot starve them. On CPU, workers steal coarse row chunks from nonempty queues. On GPU, compact or sort only at stage boundaries and execute one regular batch per active depth bucket. The prediction used for queue assignment affects efficiency; correctness still depends on the verifier or the separately calibrated exit rule.

For online requests arriving as a Poisson process at rate \(\lambda\), a micro-batcher that starts a timer at the first arrival, waits at most \(\Delta\), and caps batches at $B$ has

\[
B_\Delta=\min(B,1+N_\Delta),\quad N_\Delta\sim\mathrm{Poisson}(\lambda\Delta),
\]
\[
\mathbb E[B_\Delta]=1+\sum_{k=1}^{B-1}\Pr(N_\Delta\ge k),\quad
\mathbb E[W_{\mathrm{fill}}]=\int_0^\Delta e^{-\lambda t}
\sum_{k=0}^{B-2}\frac{(\lambda t)^k}{k!}\,dt.
\]

Choose the smallest Δ for which \(\mathbb E[B_\Delta]/B\ge\phi_{\min,h}\), subject to the latency budget on \(\mathbb E[W_{\mathrm{fill}}]\). If no such Δ meets the budget, micro-batching cannot satisfy both throughput and latency targets at that arrival rate. For stateful decisions, use iteration-level/continuous batching: after each step remove exited rows and refill empty slots from the waiting queue instead of holding finished rows until the deepest trajectory ends. With active count $A_t$, exit count $E_t$, and arrivals admitted $J_t$,

\[
A_{t+1}=A_t-E_t+J_t,\qquad
0\le J_t\le\min(Q_t,B-A_t+E_t),
\]

where $Q_t$ is queued work. If the queue is empty, underfilled steps are unavoidable; do not wait indefinitely merely to fill the GPU. ORCA’s iteration-level scheduling and ED-Batch’s learned batching policies support the systems premise that dynamic graphs and variable-length work need scheduler-aware batching. They do not establish a particular T4/A100 cutoff for these decision models.

## 3. Error-correcting output codes and sparse belief propagation

### 3.1 ECOC: margin against failed branches

Assign each class $c\in\{1,\dots,C\}$ a codeword \(\mathbf c_c\in\{-1,+1\}^L\), chosen to maximize minimum Hamming distance

\[
d_{\min}=\min_{c\ne c'}d_H(\mathbf c_c,\mathbf c_{c'}).
\]

Train $L$ binary heads (for this project, shallow trees, LUTs, or dendritic heads) to predict the code bits. With hard bit outputs \(\hat{\mathbf c}\), decode by nearest codeword:

\[
\hat y=\arg\min_c d_H(\hat{\mathbf c},\mathbf c_c),\qquad
t_{\max}=\left\lfloor\frac{d_{\min}-1}{2}\right\rfloor.
\]

The coding-theory guarantee is deterministic: any pattern of at most \(t_{\max}\) flipped output bits is decoded to the true codeword. It does not assume independent failures. A *probability* improvement from redundancy does need a noise model; under iid bit flips of rate $p<1/2$, the probability of exceeding the guaranteed radius is \(\Pr[\mathrm{Binomial}(L,p)>t_{\max}]\). Correlated branch failures, class-dependent bit difficulty, or a poorly spaced learned code can remove much of the benefit. A soft decoder can use \(\arg\max_c\sum_{\ell=1}^{L}\log\sigma(c_{c\ell}z_\ell)\) for bit logits $z_\ell$, with conditional bit independence as its probabilistic assumption.

ECOC changes the output representation, not the evidence model. It is a low-cost first robustness experiment for noisy branch heads; it does not denoise arbitrary input columns unless the code bits themselves are trained to capture redundancy in those columns.

### 3.2 LDPC-style factor graphs for corrupted rows

For a row with latent/discretized fields \(z_i\) and noisy observations \(o_i\), encode local evidence and cross-field consistency as

\[
P(\mathbf z\mid\mathbf o)\propto
\prod_i\psi_i(z_i;o_i)\prod_{a\in\mathcal F}\varphi_a(\mathbf z_{N(a)}).
\]

An observed but noisy field has likelihood \(\psi_i\); a missing field has a flat observation likelihood, \(\psi_i(z_i)=1\), and must be reconstructed from priors and neighboring constraints. Factors should represent known domain rules, fold-local learned dependencies, checksums, or repeated/relational structure. With no redundancy or prior structure, corrupted values are not identifiable from one row; BP cannot invent the missing information.

For a binary parity-check system $H\mathbf z=\mathbf b\pmod2$, the syndrome of observed row \(\mathbf o\) is \(\mathbf s=H\mathbf o\oplus\mathbf b\). Decoding seeks a likely error vector \(\mathbf e\) satisfying \(H\mathbf e=\mathbf s\), then \(\hat{\mathbf z}=\mathbf o\oplus\hat{\mathbf e}\). Given independent bit-error probabilities \(p_i\), maximum a posteriori syndrome decoding is the weighted constraint problem

\[
\hat{\mathbf e}=\arg\min_{\mathbf e:H\mathbf e=\mathbf s}
\sum_i e_i\log\frac{1-p_i}{p_i}.
\]

Belief propagation approximates the posterior by sparse message passing. For binary parity checks with LLR convention \(L=\log\frac{P(z=0)}{P(z=1)}\), sum-product updates are

\[
L_{i\to a}^{(t)}=L_i^{\mathrm{obs}}+\sum_{b\in N(i)\setminus a}L_{b\to i}^{(t-1)},
\]
\[
L_{a\to i}^{(t)}=2\operatorname{atanh}\!\left[
(-1)^{b_a}\prod_{j\in N(a)\setminus i}\tanh\!\left(\frac{L_{j\to a}^{(t)}}2\right)\right].
\]

The min-sum approximation replaces the check message magnitude by \(\min_{j\ne i}|L_{j\to a}|\) and its sign by the parity-adjusted product of incoming signs. Missing cells begin with zero observation LLR; high-confidence observations have larger magnitude. A sparse graph with edge count \(|E|\) costs $O(T|E|)$ per $T$ iterations for bounded-degree parity checks and keeps state on edges, not all feature-feature pairs. General categorical factors need their own low-arity sum-product update; fully connected/high-arity factors can erase the sparsity advantage.

### 3.3 Relation to Ising/Potts mean field and predictive coding

For binary pairwise hypotheses, an Ising energy from [Note 04](04-control-physics-optimization.md) is

\[
E(\mathbf s\mid x)=-\sum_i h_i(x)s_i-
\frac12\sum_{i\ne j}J_{ij}s_is_j,
\qquad s_i\in\{-1,+1\}.
\]

Its factorized mean-field update is \(m_i\leftarrow\tanh((h_i+\sum_jJ_{ij}m_j)/T)\); Potts mean field uses a softmax over label-state fields plus expected couplings. Mean field stores one marginal per node and ignores posterior correlations. BP stores edge messages, is exact on cycle-free factor graphs, and can represent the local dependence induced by a parity/check factor. On loopy graphs BP may oscillate or converge to a poor fixed point; damping, schedule, and held-out calibration matter. If the Ising/Potts graph is dense, mean-field matrix multiplies may run faster than irregular edge-wise BP on a GPU. If the consistency graph is sparse, BP is $O(|E|)$ per iteration and avoids dense attention.

Predictive coding in [Note 01](01-neuro-dynamical-math.md) updates latent causes from precision-weighted prediction residuals. A linear-Gaussian instance has energy

\[
E(\mathbf z)=\tfrac12(\mathbf o-A\mathbf z)^\top\Pi(\mathbf o-A\mathbf z)
+\tfrac12\mathbf z^\top\Lambda\mathbf z,
\quad
\mathbf z^{t+1}=\mathbf z^t+\eta[A^\top\Pi(\mathbf o-A\mathbf z^t)-\Lambda\mathbf z^t].
\]

This performs deterministic energy/MAP-style optimization through residuals. Sum-product BP passes likelihood messages and targets marginals; they are not generally the same algorithm. Their fixed points can agree in special convergent Gaussian/linear cases, but parity constraints, multimodal posteriors, or non-Gaussian factors break that shortcut. Prototype sparse BP when explicit symbolic consistency checks exist; use predictive-coding updates for continuous differentiable generative constraints; compare both with Note 04’s mean field at matched iterations, wall time, and corruption levels.

## Primary references

1. Tomasulo, R. M. “An Efficient Algorithm for Exploiting Multiple Arithmetic Units.” *IBM Journal of Research and Development* 11(1), 25–33 (1967). [DOI: 10.1147/rd.111.0025](https://doi.org/10.1147/rd.111.0025).
2. Smith, J. E., and A. R. Pleszkun. “Implementation of Precise Interrupts in Pipelined Processors.” *Proceedings of the 12th Annual International Symposium on Computer Architecture*, 36–44 (1985). [DOI: 10.1145/327070.327125](https://doi.org/10.1145/327070.327125).
3. Leviathan, Y., M. Kalman, and Y. Matias. “Fast Inference from Transformers via Speculative Decoding.” *Proceedings of ICML 2023*, PMLR 202, 19274–19286. [PMLR paper](https://proceedings.mlr.press/v202/leviathan23a.html).
4. Chen, C., S. Borgeaud, G. Irving, J.-B. Lespiau, L. Sifre, and J. Jumper. “Accelerating Large Language Model Decoding with Speculative Sampling.” arXiv:2302.01318 (2023). [arXiv](https://arxiv.org/abs/2302.01318).
5. Hopfield, J. J. “Kinetic Proofreading: A New Mechanism for Reducing Errors in Biosynthetic Processes Requiring High Specificity.” *PNAS* 71(10), 4135–4139 (1974). [DOI: 10.1073/pnas.71.10.4135](https://doi.org/10.1073/pnas.71.10.4135).
6. Ninio, J. “Kinetic Amplification of Enzyme Discrimination.” *Biochimie* 57, 587–595 (1975). [DOI: 10.1016/S0300-9084(75)80139-8](https://doi.org/10.1016/S0300-9084(75)80139-8).
7. Banino, A., J. Balaguer, and C. Blundell. “PonderNet: Learning to Ponder.” arXiv:2107.05407 (2021). [arXiv](https://arxiv.org/abs/2107.05407).
8. Liu, S.-Y., and H.-J. Ye. “TabSwift: An Efficient Tabular Foundation Model with Row-Wise Attention.” arXiv:2606.07345 (2026). [arXiv](https://arxiv.org/abs/2606.07345).
9. Yu, G.-I., J. S. Jeong, G.-W. Kim, S. Kim, and B.-G. Chun. “Orca: A Distributed Serving System for Transformer-Based Generative Models.” *16th USENIX OSDI* (2022). [USENIX paper page](https://www.usenix.org/conference/osdi22/presentation/yu).
10. Chen, S., P. P. Fegade, T. Chen, P. Gibbons, and T. Mowry. “ED-Batch: Efficient Automatic Batching of Dynamic Neural Networks via Learned Finite State Machines.” *Proceedings of ICML 2023*, PMLR 202, 4514–4528. [PMLR paper](https://proceedings.mlr.press/v202/chen23g.html).
11. Blumofe, R. D., and C. E. Leiserson. “Scheduling Multithreaded Computations by Work Stealing.” *Journal of the ACM* 46(5), 720–748 (1999). [DOI: 10.1145/324133.324234](https://doi.org/10.1145/324133.324234).
12. NVIDIA. *CUDA C++ Programming Guide*, “Warps and SIMT” (accessed 2026-12-11). [Official documentation](https://docs.nvidia.com/cuda/archive/13.1.1/cuda-programming-guide/01-introduction/programming-model.html).
13. Gallager, R. G. “Low-Density Parity-Check Codes.” *IRE Transactions on Information Theory* 8(1), 21–28 (1962). [DOI: 10.1109/TIT.1962.1057683](https://doi.org/10.1109/TIT.1962.1057683).
14. Tanner, R. M. “A Recursive Approach to Low Complexity Codes.” *IEEE Transactions on Information Theory* 27(5), 533–547 (1981). [DOI: 10.1109/TIT.1981.1056404](https://doi.org/10.1109/TIT.1981.1056404).
15. Kschischang, F. R., B. J. Frey, and H.-A. Loeliger. “Factor Graphs and the Sum-Product Algorithm.” *IEEE Transactions on Information Theory* 47(2), 498–519 (2001). [DOI: 10.1109/18.910572](https://doi.org/10.1109/18.910572).
16. Dietterich, T. G., and G. Bakiri. “Solving Multiclass Learning Problems via Error-Correcting Output Codes.” *Journal of Artificial Intelligence Research* 2, 263–286 (1995). [DOI: 10.1613/jair.105](https://doi.org/10.1613/jair.105).
17. Rao, R. P. N., and D. H. Ballard. “Predictive Coding in the Visual Cortex: A Functional Interpretation of Some Extra-Classical Receptive-Field Effects.” *Nature Neuroscience* 2, 79–87 (1999). [DOI: 10.1038/4580](https://doi.org/10.1038/4580).

## Top 3 Systems/Coding-Theory Decision Formulas to Prototype

1. **Risk-controlled speculation with exact high-risk correction**

   \[
   \widetilde P_x=\mathbf1[D(x)\le\tau]Q_x+\mathbf1[D(x)>\tau]P_x,
   \qquad
   \mathbb E[T_\tau]=t_d+t_s+p_Ht_v+p_Hr_Ht_r.
   \]

   On the high route, sample exactly with \(\alpha(a)=\min(1,P(a)/Q(a))\) and residual \(R(a)=[P(a)-Q(a)]_+/\operatorname{TV}(P,Q)\). **Falsifiable prediction:** at a fixed audit-set risk bound, latency falls as the fast-region rate grows only if the verifier/rollback terms saved exceed screen cost; the output-law deviation on the fast region tracks its measured TV bound. If any accepted input has \(P_x\ne Q_x\), its output law differs from the target there; without an equality certificate, exactness is unestablished.

2. **Device-specific early-exit break-even**

   \[
   C_{h,\mathrm{probe}}(B)+\sum_j\mathbf1[n_j>0]
   [L_{h,j}+G_{h,j}(n_j)+C_{h,j}(B,n_j)]
   <T_{h,\mathrm{full}}(B,D),\quad
   h\in\{\mathrm{T4},\mathrm{A100},\mathrm{CPU}\}.
   \]

   Measure every term at matched precision and batch shape. **Falsifiable prediction:** masked early exits without physical row/warp compaction will not reduce dense-GEMM service time; bucketed/compacted exits improve latency only above the measured fill floor and when saved tail service exceeds packing, launch, and wait costs. Report T4, A100, and CPU results separately; no numeric cutoff is inferred from FLOPs alone.

3. **ECOC plus sparse syndrome decoding**

   \[
   t_{\max}=\left\lfloor\frac{d_{\min}-1}{2}\right\rfloor,
   \qquad
   \hat{\mathbf e}=\arg\min_{\mathbf e:H\mathbf e=\mathbf s}
   \sum_i e_i\log\frac{1-p_i}{p_i},
   \qquad
   L_{a\to i}=2\operatorname{atanh}\!\left[(-1)^{b_a}\prod_{j\ne i}\tanh(L_{j\to a}/2)\right].
   \]

   Use the first term to correct bounded output-bit failures and the latter two to denoise fields only where sparse consistency constraints or repeated information exist. **Falsifiable prediction:** with valid codewords, ECOC decodes every pattern of at most \(t_{\max}\) bit flips correctly; beyond that radius it gives no guarantee. BP should reduce field error when the observation likelihoods and sparse factors match the corruption/redundancy structure. On randomly corrupted rows with no injected redundancy, it should not reliably reconstruct the missing truth.
