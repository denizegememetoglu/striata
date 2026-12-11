# CPU Cache Hierarchy, TLB, Prefetching, and Virtual Memory as Multi-Tier Decision Memory

## Scope

This note turns hardware cache policies into proposed ML mechanisms. The equations below are derived design hypotheses, not results established by the cited systems or ML papers. Cache replacement results do not by themselves establish that an ML fast-weight policy will improve predictive risk.

The hardware names are analogies. The proposed L1 “TLB” stores compact decision keys and outputs; it does **not** translate virtual addresses. All three tiers must be measured on the target workload because batching, queueing, and hardware cache state can change their effective costs.

## 1. Multi-tier associative decision hierarchy

### 1.1 Proposed mapping

| Tier | Decision role | Candidate implementation | Return condition |
|---|---|---|---|
| **L1 / TLB analogue** | Tiny, high-hit-rate decision cache | Exact signature lookup, a small prototype/k-NN table, or modern Hopfield-style associative retrieval | Key matches and the prediction passes the calibrated risk gate |
| **L2 rule cache** | Medium-cost, structured generalization | DendroGateNet: sparse feature gating, diverse oblique gates, dendritic conjunctions, and a compact TabM-style readout | The L2 prediction passes its own calibrated risk gate |
| **L3 + RAM exemplar store** | Expensive fallback | Deep ensemble/trunk plus a large retrieval bank; TabR-style neighbors or an out-of-fold residual bank | Always returns, optionally using retrieved residuals |

Modern Hopfield attention supplies an associative retrieval primitive, while TabR is a published retrieval-augmented tabular model with a k-NN-like component ([Modern Hopfield Networks and Attention](https://proceedings.neurips.cc/paper_files/paper/2020/file/da4902cb0bc38210839714ebdcf0efc3-Paper.pdf), [TabR, ICLR 2024](https://proceedings.iclr.cc/paper_files/paper/2024/hash/4ef594af0d9a519db8fb292452c461fa-Abstract-Conference.html)). Here they serve as implementation candidates, not as evidence for the complete hierarchy.

The L1 key should include the context that determines whether a cached answer remains valid: for example, a quantized feature signature, a regime/version key, and an explicit missingness pattern. A hash match alone is insufficient; verify the stored signature or calibrate collisions as misses. At L3, residual exemplars must be generated out-of-fold: a training row must never retrieve its own target. One possible final logit is
\[
\ell_3'(x)=\ell_{\mathrm{trunk}}(x)+\rho\sum_{i\in\mathrm{TopK}(x)}\alpha_i(x)e_i^{\mathrm{OOF}}.
\]

### 1.2 AMAT-style expected cost

Let \(c_1,c_2,c_3\) be *incremental* costs: L1 lookup and gate, L2 evaluation and gate when reached, and the L3 fallback when reached. Define \(h_1(x)\) as the probability that L1 accepts and terminates for query \(x\); define \(h_2(x)\) conditional on L1 missing. Then the per-query expected cost is
\[
\boxed{\mathrm{Cost}(x)=c_1+(1-h_1(x))\big(c_2+(1-h_2(x))c_3\big).}
\]
For a deterministic serving gate, each \(h_\ell(x)\in\{0,1\}\). For randomized lookup or batching, it can be a conditional probability. The population form is
\[
\mathbb E[\mathrm{Cost}]
=c_1+(1-\bar h_1)\left(c_2+(1-\bar h_2)c_3\right),
\quad
\bar h_1=\Pr(A_1),\quad
\bar h_2=\Pr(A_2\mid A_1^c).
\]
The conditional definition matters: using an unconditional L2 hit rate in this expression is generally wrong.

### 1.3 Exact operational gate from held-out risk

A confidence score alone is not a risk guarantee. Use a frozen predictor, a separate probability-calibration split, and a further independent risk-calibration split, conditional on the route:

1. Fit a score-to-correctness calibrator \(q_\ell(x)\) on examples that would reach tier \(\ell\). Freeze the score buckets and the gate threshold before risk calibration.
2. For each fixed gate cell \(b\) (including score range, candidate/match type, and any class or regime stratum), count \(n_{\ell b}\) held-out predictions that the frozen gate would accept and \(e_{\ell b}\) errors among them. A one-sided exact binomial upper confidence limit is
\[
U_{\ell b}
=
\begin{cases}
\mathrm{Beta}^{-1}(1-\alpha',\ e_{\ell b}+1,\ n_{\ell b}-e_{\ell b}), & e_{\ell b}<n_{\ell b},\\
1, & e_{\ell b}=n_{\ell b}.
\end{cases}
\]
For \(K\) simultaneously checked cells, use at least \(\alpha'=\alpha/K\) (and include class/regime cells in \(K\)). Require a minimum cell size; an undersized cell is a miss.
3. With a candidate prediction \(\hat y_\ell(x)\), bucket \(b_\ell(x)\), and target selective error \(\delta_\ell\), use the gate
\[
\boxed{
h_\ell(x)=
\mathbf 1\!\left[
\mathrm{candidate}_\ell(x)
\land q_\ell(x)\ge 1-\delta_\ell
\land U_{\ell,b_\ell(x)}\le\delta_\ell
\right].
}
\]
A failed check routes down. Apply the L2 check only among L1 misses. This is an exact gate **under the stated score cells and calibration protocol**, not a finite-sample pointwise guarantee for every possible \(x\); exchangeability and an independent risk-calibration split are assumptions. Recalibrate after material model, cache-content, or regime changes. The final L3 predictor needs its own held-out risk estimate.

Let \(p_1=\Pr(A_1)\), \(p_2=\Pr(A_1^c,A_2)\), and \(p_3=\Pr(A_1^c,A_2^c)\). A convenient risk budget is
\[
p_1\delta_1+p_2\delta_2+p_3\delta_3\le\epsilon,
\qquad
\widehat R_{\mathrm{system}}^{\mathrm{UCB}}\le\epsilon,
\]
where the second constraint is measured on a separate held-out end-to-end set. The operational design problem is therefore
\[
\min_{\theta,\tau}\ \mathbb E[\mathrm{Cost}(X)]
\quad\text{s.t.}\quad
\widehat R_{\mathrm{system}}^{\mathrm{UCB}}\le\epsilon,\ \widehat R_{\ell}^{\mathrm{UCB}}\le\delta_\ell,\ \mathrm{ECE}_{\ell,\mathrm{accepted}}\le\eta_\ell,\ \mathrm{memory}\le B.
\]
Report coverage/hit rates and risk separately per route; pooled calibration can hide an unsafe cache pocket.

### 1.4 Relation to adaptive computation

| Method | Adaptive choice | Main distinction from this hierarchy |
|---|---|---|
| ACT | Learns how many recurrent steps to take ([Graves, 2016](https://arxiv.org/abs/1603.08983)) | Halts iterative computation; it does not require a persistent associative cache or cache replacement |
| PonderNet | Learns a halting distribution over computation steps ([Banino et al., 2021](https://arxiv.org/abs/2107.05407)) | Probabilistic step halting; not a risk-certified content-hit gate |
| TabSwift | Per-query, layer-wise early exit in a tabular foundation model ([Liu & Ye, 2026](https://arxiv.org/abs/2606.07345)) | Closest early-exit comparison; exits by layer reliability, while the proposal adds persistent L1/L2 content caches, eviction, and prefetching |
| Proposed | Accept a calibrated answer or route to a more expensive tier | Combines conditional compute with retrieval, risk constraints, capacity management, and temporal preloading |

These approaches are compatible: a TabSwift-like or ACT-like computation can be the L2 or L3 fallback.

## 2. Eviction policies as finite-capacity fast-weight laws

### 2.1 Avoid a false common denominator

Use \(M_t=\rho M_{t-1}+\eta_t k_tv_t^\top\) as a simple scalar-decay ablation: every stored direction receives the same retention factor. It is a useful failure baseline for rare-rule retention, not a faithful description of every named architecture.

The premise that DeltaNet, Titans, and Mamba-2 all apply the same blind scalar exponential decay is too broad. Linear attention can accumulate additive fast weights; the delta rule makes targeted error-correcting updates ([Schlag et al., 2021](https://proceedings.mlr.press/v139/schlag21a/schlag21a.pdf), [DeltaNet parallelization, 2024](https://arxiv.org/abs/2406.06484)). Mamba-2 is built from input-selective state-space dynamics ([Dao & Gu, ICML 2024](https://proceedings.mlr.press/v235/dao24a.html)). Titans explicitly studies surprise-driven test-time memory updates and adaptive forgetting ([Behrouz et al., NeurIPS 2025](https://proceedings.neurips.cc/paper_files/paper/2025/file/a4ca07aa108036f80cbb5b82285fd4b1-Paper-Conference.pdf)). These are not one shared eviction algorithm. The gap addressed here is narrower: **a bounded set of decision memories needs an explicit, testable policy for which slots to retain**.

### 2.2 Slot utility and overwrite rule

For each of \(K\) slots, store key \(k_i\), value/residual \(v_i\), last-use time \(t_i\), frequency state \(f_i\), and utility state. Use context-conditioned future demand and measured loss relief:
\[
r_i(t)=e^{-(t-t_i)/\tau_r},\qquad
f_i(t)=\sum_{u\le t}\mathbf 1[i\text{ retrieved at }u]e^{-(t-u)/\tau_f},
\]
\[
\hat g_i(t)=
\left[
\mathbb E_{(x,y)\sim\mathrm{future\ holdout}}
\left[\ell(\hat y_{-i}(x),y)-\ell(\hat y_{+i}(x),y)\mid i\text{ matches }x\right]
\right]_+.
\]
Here \(\hat y_{-i}\) is the prediction with slot \(i\) masked and \(\hat y_{+i}\) includes it; estimate the difference on cross-fitted or delayed labeled queries. The demand forecast \(\hat p_i(t+k\mid c_t)\) is the predicted probability that a future query in context \(c_t\) will match slot \(i\). Define write-time surprise as \(s_i=\min(s_{\max},[-\log p_\theta(y_i\mid x_i)-q_{0.95}]_+)\), where \(q_{0.95}\) is a training-only 95th percentile of NLL. Define drift penalty as \(d_i(t)=[\widehat L_i^{\mathrm{recent}}(t)-\widehat L_i^{\mathrm{stable}}]_+\). For horizon \(H\), define
\[
V_i(t;H)=\sum_{k=1}^{H}\gamma^{k-1}
\hat p_i(t+k\mid c_t)\hat g_i(t+k)
\]
and a cache score
\[
\boxed{
J_i(t)=V_i(t;H)+\lambda_r r_i(t)+\lambda_f\log(1+f_i(t))
+\lambda_s s_i\hat g_i(t)-\lambda_d d_i(t).
}
\]
The surprise term is multiplied by measured usefulness: a noisy one-off can be surprising without earning long-term protection. High-cost classes or safety-critical errors can be represented by a prespecified weighted loss inside \(\hat g_i\). A rare rule can survive with low \(f_i\) when its future probability times its loss relief is high.

For a new labeled example, compute the analogous \(J_{\mathrm{new}}\). When full, choose \(i^*=\arg\min_i J_i\) and overwrite iff
\[
\boxed{J_{\mathrm{new}}>J_{i^*}+\lambda_{\mathrm{write}}.}
\]
Otherwise retain all slots. Keep new candidates in a small probationary queue until reuse or delayed prediction gain confirms utility; this is the S3-FIFO lesson against one-hit cache pollution, not a claim that S3-FIFO itself is a neural-memory algorithm. S3-FIFO uses a small queue to filter one-hit objects before they enter its main FIFO queue ([Yang et al., SOSP 2023](https://dl.acm.org/doi/10.1145/3600006.3613147)).

ARC supplies an online recency/frequency controller. Its resident lists are \(T_1\) (recent-only entries) and \(T_2\) (repeated-use entries), while ghost lists keep identities of recently evicted objects. Its target \(p\) shifts toward recency after a recent-list ghost hit and toward frequency after a frequent-list ghost hit. The original update is
\[
p\leftarrow\min\left(K,p+\max(1,|B_2|/|B_1|)\right)\ (B_1\text{ hit}),
\qquad
p\leftarrow\max\left(0,p-\max(1,|B_1|/|B_2|)\right)\ (B_2\text{ hit}),
\]
where \(B_1,B_2\) are the ghost lists. On a full-cache miss, ARC evicts the least-recent entry of \(T_1\) when \(|T_1|>p\) (or when the request is in \(B_2\) and \(|T_1|=p\)); otherwise it evicts the least-recent entry of \(T_2\). LRU evicts by oldest access; LFU evicts by lowest count. LRU tracks locality but can discard a rare, useful rule; LFU can protect obsolete hot rules after drift. Map \(p/K\) to the neural recency weight and \(1-p/K\) to the frequency weight, while keeping \(V_i\) as the dominant task-utility term. ARC's original policy adapts the recency/frequency balance online ([Megiddo & Modha, FAST 2003](https://www.usenix.org/legacy/event/fast03/tech/full_papers/megiddo/megiddo.pdf)). Belady's MIN is an offline future-knowledge oracle; Hawkeye learns from past Belady decisions to predict future cache friendliness ([Belady, 1966](https://doi.org/10.1147/SJ.52.0078), [Jain & Lin, ISCA 2016](https://www.cs.utexas.edu/~lin/papers/isca16.pdf)). The ML analogue is to learn slot value from delayed counterfactual loss, not to assume the future is known.

For differentiable training, soften the victim choice:
\[
\pi_i=\frac{e^{-J_i/T_e}}{\sum_j e^{-J_j/T_e}},\qquad
g_{\mathrm{write}}=\sigma\!\left(\frac{J_{\mathrm{new}}-\min_iJ_i-\lambda_{\mathrm{write}}}{T_w}\right),
\]
\[
M'=(1-g_{\mathrm{write}})M+
g_{\mathrm{write}}\sum_i\pi_i\,\mathrm{Replace}_i(M,k_{\mathrm{new}},v_{\mathrm{new}}).
\]
Here \(\mathrm{Replace}_i\) copies the fixed-size memory tensor and changes only slot \(i\). This is a smooth training surrogate, not a literal discrete cache. At inference use the hard overwrite rule above. Store out-of-fold residuals or examples only after their labels are available; updating memory with a target before prediction would leak the answer.

### 2.3 Drift and validation

Use a context key so the same rule can recur under a previously seen regime. Increase \(d_i\) when a slot's recent loss rises against its stable-context baseline, then down-rank it; do not globally erase every slot after a regime change. Measure rare-rule regret and common-rule accuracy separately. Every accepted slot update can alter the gate's error distribution, so recalibrate the serving gate on fresh held-out or delayed labeled data.

## 3. Hardware prefetching as anticipatory feature/expert loading

Let \(z_t\) be the feature group, expert, embedding block, or exemplar page used at decision \(t\). Estimate
\[
p_j(t)=\Pr(z_{t+1}=j\mid z_{\le t},\mathrm{context}_t).
\]
A stride model uses \(z_{t+1}\approx z_t+\hat d_t\); a Markov model estimates \(P_{ij}=\Pr(z_{t+1}=j\mid z_t=i)\); a correlated temporal model conditions on the recent route/feature trajectory as well. Markov prefetching and stream buffers are established hardware mechanisms ([Joseph & Grunwald, “Prefetching using Markov Predictors,” 1997](https://course.ece.cmu.edu/~ece447/s15/lib/exe/fetch.php?media=joseph_grunwald_-_1997_-_prefetching_using_markov_predictors.pdf), [Jouppi, ISCA 1990](https://www.cs.cmu.edu/afs/cs/academic/class/15740-s18/www/papers/jouppi90.pdf)).

For candidate item \(j\), let \(L_j\) be its uncached load latency, \(\Delta_t\) the lead time before it is needed, \(b_j\) its bytes, and \(Q_j\) its pollution/eviction cost if unused. If prefetch starts now, the remaining stall on use is \([L_j-\Delta_t]_+\); expected latency saved is \(p_j\min(L_j,\Delta_t)\). Choose prefetch bits \(a_j\in\{0,1\}\) by
\[
\boxed{
\max_{a_j}\sum_j a_j
\left[p_j\min(L_j,\Delta_t)-\lambda_b b_j-\lambda_q(1-p_j)Q_j\right]
\quad\mathrm{s.t.}\quad
\sum_j a_jb_j\le B_{\mathrm{prefetch}}.
}
\]
This is a bandwidth-limited knapsack rule. Prefetch the next likely feature block or expert weights into the nearest usable cache only when the expected hidden stall exceeds transfer and pollution costs. The analogy has value for genuinely sequential or streaming decisions; random IID row order offers no reliable next-route signal and can turn prefetching into wasted bandwidth.

## 4. Operational intensity and cache-line-aware tabular operators

The Roofline bound is
\[
P\le\min(P_{\mathrm{peak}},\ BW\times I),\qquad
I=\frac{\mathrm{operations}}{\mathrm{bytes\ transferred}},
\]
with machine balance \(P_{\mathrm{peak}}/BW\). The original Roofline model is for floating-point performance; tree comparisons are better reported as operations/byte plus latency and branch-miss counters ([Williams, Waterman & Patterson, 2009](https://escholarship.org/uc/item/5tz795vq)).

For \(T\) trees of average traversed depth \(D\), there are about \(TD\) threshold decisions per row. If random paths cause one 64-byte line fill per visited node, a rough cold-model intensity is
\[
I_{\mathrm{tree}}\approx\frac{TD\ \mathrm{comparisons}}{64TD\ \mathrm{bytes}}
=\frac{1}{64}\ \mathrm{comparison/byte}.
\]
If the implementation counts \(f_c\) floating-point operations per visited node, then its FLOP intensity is \(I^{\mathrm{FLOP}}_{\mathrm{tree}}=f_cTD/(64N_{\mathrm{miss\ lines}}+B_{\mathrm{feature}}+B_{\mathrm{other}})\). Comparisons and branch instructions are generally not counted as FLOPs, so report their operation/byte intensity separately. More generally, use measured cache-line fills:
\[
I_{\mathrm{tree}}=
\frac{N_{\mathrm{comparisons}}}
{64N_{\mathrm{miss\ lines}}+B_{\mathrm{feature}}+B_{\mathrm{other}}}.
\]
This predicts a memory-latency/bandwidth problem when model nodes exceed cache and traversals are irregular. It is conditional: compact trees that remain in cache, batched path reuse, or parallel tree layouts can move the bottleneck. Branch dependence may dominate even when DRAM bandwidth is not saturated.

For a dense MLP with batch \(B\), layer widths \(d_{\ell-1},d_\ell\), and element size \(s\), a first-order estimate is
\[
F\approx2B\sum_\ell d_{\ell-1}d_\ell,
\qquad
Bytes\approx s\sum_\ell
\left(d_{\ell-1}d_\ell+B(d_{\ell-1}+d_\ell)\right),
\qquad I_{\mathrm{MLP}}=F/Bytes.
\]
For one float32 layer with \(B=256,d_{in}=64,d_{out}=256\), this gives 8,388,608 FLOPs / 393,216 bytes = **21.3 FLOPs/byte**, assuming each weight is read once for the batch. A GPU kernel is compute-bound only if its measured intensity exceeds that device's machine balance and launch/occupancy limits do not dominate. Small batches can still be weight- or launch-bound. TabM's parameter-efficient ensemble computes several MLP-like predictions with shared parameters, which can increase useful arithmetic per weight byte relative to separate model launches; the actual balance depends on implementation ([Gorishniy et al., ICLR 2025](https://openreview.net/pdf/bebc365e6ad7a313ae48f559c61d88dcf595c492.pdf)).

**Layout rules to test:**

- Make the cache-line size \(C\) an architecture parameter; align array bases and padded strides to \(C\). For a 64-byte line, one line holds 16 float32 values.
- Use column-major/SoA blocks for feature-wise threshold and PLE scans; use contiguous row-major batches for dense MLP/GEMM. Do not force one layout onto both operators.
- Pack compact tree-node metadata contiguously and measure lines fetched per decision. Group rows by rule/gate signature where that does not change predictions, reducing divergent gathers.
- On GPUs, coalesce feature/embedding loads and tile dense layers for reuse; use conditional gathers only after a compact gate. Report bytes moved, cache hit rates, achieved FLOPs, branch misses, and end-to-end latency together.

## Top 3 Memory-Hierarchy Decision Formulas to Prototype

1. **Risk-certified AMAT route**
\[
C(x)=c_1+(1-h_1(x))[c_2+(1-h_2(x))c_3],\quad
h_\ell(x)=\mathbf1[q_\ell(x)\ge1-\delta_\ell\land U_{\ell,b(x)}\le\delta_\ell].
\]
**Prediction:** on fixed held-out risk, measured mean cost should agree with the conditional-hit expression; compared with always running L3, saved compute is \(h_1(c_2+c_3)+(1-h_1)h_2c_3\). If measured savings do not appear, batching/queueing or the gate's conditional hit estimates are wrong.

2. **Utility-aware finite-capacity replacement**
\[
i^*=\arg\min_i J_i,\qquad
\mathrm{overwrite}\iff J_{new}>J_{i^*}+\lambda_{write},\quad
J_i=\sum_{k=1}^H\gamma^{k-1}\hat p_{i,k}\hat g_{i,k}
+\lambda_f\log(1+f_i)+\lambda_s s_i\hat g_i-\lambda_d d_i.
\]
**Prediction:** on a preregistered stream with rare high-cost rules and bursts of one-off noise, at equal slot count this should reduce rare-rule cumulative regret by at least 20% versus LRU and scalar-decay baselines, with no more than a 2% drop in common-regime accuracy. Failure would reject the proposed utility estimator or its admission rule.

3. **Latency-aware prefetch admission**
\[
V_j=p_j\min(L_j,\Delta_t)-\lambda_b b_j-\lambda_q(1-p_j)Q_j;
\qquad
\max_{a_j}\sum_j a_jV_j\quad\mathrm{s.t.}\quad\sum_j a_jb_j\le B_{prefetch}.
\]
**Prediction:** on sequential workloads where route prefetch precision is at least 0.8 and lead time covers the load, p95 decision latency should fall by at least 10% with bandwidth overhead at most 5%. On shuffled IID rows, the predictor should fail this criterion and be disabled.

## References

- [ARC: A Self-Tuning, Low Overhead Replacement Cache](https://www.usenix.org/legacy/event/fast03/tech/full_papers/megiddo/megiddo.pdf), Megiddo & Modha, FAST 2003.
- [A Study of Replacement Algorithms for a Virtual-Storage Computer](https://doi.org/10.1147/SJ.52.0078), Belady, 1966.
- [Back to the Future: Leveraging Belady's Algorithm for Improved Cache Replacement](https://www.cs.utexas.edu/~lin/papers/isca16.pdf), Jain & Lin, ISCA 2016.
- [FIFO Queues Are All You Need for Cache Eviction](https://dl.acm.org/doi/10.1145/3600006.3613147), Yang et al., SOSP 2023.
- [Prefetching using Markov Predictors](https://course.ece.cmu.edu/~ece447/s15/lib/exe/fetch.php?media=joseph_grunwald_-_1997_-_prefetching_using_markov_predictors.pdf), Joseph & Grunwald, 1997.
- [Improving Direct-Mapped Cache Performance by the Addition of a Small Fully-Associative Cache and Prefetch Buffers](https://www.cs.cmu.edu/afs/cs/academic/class/15740-s18/www/papers/jouppi90.pdf), Jouppi, ISCA 1990.
- [Roofline: An Insightful Visual Performance Model for Floating-Point Programs and Multicore Architectures](https://escholarship.org/uc/item/5tz795vq), Williams, Waterman & Patterson, 2009.
- [Adaptive Computation Time for Recurrent Neural Networks](https://arxiv.org/abs/1603.08983), Graves, 2016; [PonderNet: Learning to Ponder](https://arxiv.org/abs/2107.05407), Banino et al., 2021.
- [TabSwift: An Efficient Tabular Foundation Model with Row-Wise Attention](https://arxiv.org/abs/2606.07345), Liu & Ye, 2026; [TabR: Tabular Deep Learning Meets Nearest Neighbors](https://proceedings.iclr.cc/paper_files/paper/2024/hash/4ef594af0d9a519db8fb292452c461fa-Abstract-Conference.html), Gorishniy et al., ICLR 2024; [TabM](https://openreview.net/pdf/bebc365e6ad7a313ae48f559c61d88dcf595c492.pdf), Gorishniy et al., ICLR 2025.
- [Modern Hopfield Networks and Attention for Immune Repertoire Classification](https://proceedings.neurips.cc/paper_files/paper/2020/file/da4902cb0bc38210839714ebdcf0efc3-Paper.pdf), Widrich et al., NeurIPS 2020.
- [Linear Transformers Are Secretly Fast Weight Programmers](https://proceedings.mlr.press/v139/schlag21a/schlag21a.pdf), Schlag et al., 2021; [Parallelizing Linear Transformers with the Delta Rule over Sequence Length](https://arxiv.org/abs/2406.06484), 2024.
- [Transformers are SSMs](https://proceedings.mlr.press/v235/dao24a.html), Dao & Gu, ICML 2024; [Titans: Learning to Memorize at Test Time](https://proceedings.neurips.cc/paper_files/paper/2025/file/a4ca07aa108036f80cbb5b82285fd4b1-Paper-Conference.pdf), Behrouz et al., NeurIPS 2025.
