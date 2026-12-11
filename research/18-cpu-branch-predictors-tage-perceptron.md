# CPU Branch Predictors as Machine Decision Algorithms

## Scope and evidence

This note separates established branch-predictor mechanisms from proposed tabular adaptations. TAGE is an online, hashed, multi-history lookup system designed for a stream of program-counter/outcome pairs. TabTAGE below is a research proposal for unordered tabular rows; its feature-order tables are not a feature of the original CPU algorithm.

The principal sources are Seznec and Michaud's TAGE paper, Seznec's 2011 TAGE and side-predictor work, Jiménez and Lin's perceptron predictor, Tarjan and Skadron's hashed perceptron, and Seznec's TAGE-SC-L papers. The equations below state the algorithms and then mark where a proposed operator changes them.

## 1. TAGE as a variable-order online decision rule

### 1.1 State and geometric histories

Let $y_t\in\{-1,+1\}$ be the resolved outcome of branch $t$, $p_t$ its program counter, and $H_t=(y_{t-1},y_{t-2},\ldots)$ the global branch history. TAGE has a tagless base table $T_0$, conventionally a PC-indexed bimodal table of 2-bit saturating counters, and $M$ tagged tables $T_1,\ldots,T_M$.

For table $i\geq1$, use a history length $L_i$ from a geometric sequence and compute an index and a partial tag from the PC and a folded representation of the first $L_i$ history outcomes:

\[
I_i=H_i^{\mathrm{idx}}(p_t,H_t[0:L_i])\bmod N_i,
\qquad
G_i=H_i^{\mathrm{tag}}(p_t,H_t[0:L_i])\bmod 2^{b_i}.
\]

The index and tag hashes need not be identical. Entry $T_i[I_i]$ contains a signed prediction counter $c_i$, stored tag $g_i$, and usefulness state $u_i$. A table hits only when $g_i=G_i$. Partial tags make the structure small, but a collision can still look like a real hit.

The usual shorthand is $L_i=\lfloor L_1\alpha^{i-1}\rfloor$. The 2006 paper's actual integer rule is nearest-integer rounding, $L_i=\lfloor L_1\alpha^{i-1}+0.5\rfloor$, and it states that the exact integer rounding is not important. For example, its 8-component sequence is $(5,9,15,25,44,76,130)$ for $T_1\ldots T_7$. The floor form is a valid implementation choice, but should not be attributed as the paper's exact rule. [Seznec & Michaud, 2006](https://jilp.org/vol8/v8paper1.pdf)

### 1.2 Provider, alternate, and prediction

Let $\mathcal H=\{i:g_i=G_i\}$ be the set of tagged hits. Include the base table at level zero so the provider is defined even when no tagged table hits:

\[
p=\max(\mathcal H\cup\{0\}),\qquad
\mathrm{altpred}=
\begin{cases}
\mathrm{sign}(c_{\max(\mathcal H\setminus\{p\})}), & |\mathcal H|>1,\\
\mathrm{sign}(c_0), & |\mathcal H|\leq1.
\end{cases}
\]

If there is no tagged hit, $T_0$ supplies the prediction. Otherwise, the longest matching table normally supplies it. Thus TAGE backs off from a long, specific context to a shorter matching context, then to the base predictor.

**altpred** is not always used whenever the provider is weak. In Seznec's 2011 version, a weak provider counter can defer to **altpred**, with a small PC-indexed **USE_ALT_ON_NA** counter learning whether this choice helps. In the 2006 version, the reported implementation uses **altpred** as a simple optimization for a newly allocated weak entry and monitors that behavior. This is a versioned chooser policy, not a universal rule that every TAGE instance applies. For a 3-bit signed-counter encoding, $c\in[-4,3]$; the sign supplies direction and values adjacent to zero represent weak predictions. [Seznec, 2011](https://doi.org/10.1145/2155620.2155635)

### 1.3 Online counter and allocation updates

For a tagged provider, a compact abstract counter update is

\[
c_p\leftarrow\operatorname{clip}_{[-4,3]}(c_p+y_t).
\]

The base table's 2-bit counter increments on taken and decrements on not-taken, with saturation. Implementations encode counter states in bits; this signed notation exposes the update mathematically.

In the 2006 update policy, usefulness changes when provider and alternate disagree. If the final prediction agrees with the outcome, increment $u_p$; otherwise decrement it, saturating to the counter range. The 2-bit $u$ states are also aged by periodically clearing their most-significant bits and then their least-significant bits. In that paper's simulation this staggered reset occurs every 256K branches. Later TAGE variants use other reset schemes and may use one usefulness bit instead of two.

On a misprediction, update the provider counter and consider allocating a longer-history table. The 2006 policy allocates at most one eligible entry: prefer a longer table with $u=0$; choose among eligible tables with a bias toward the shorter candidate to reduce ping-pong replacement. Initialize the new entry with a weak counter pointing toward the actual outcome and $u=0$. If no longer entry is eligible, decrement the candidate usefulness counters so they can eventually be replaced. Larger later TAGE variants may allocate multiple entries on a miss, so allocation count is a configuration choice. These mechanisms give TAGE online adaptation: counters shift with outcomes, new long-context entries are created after errors, and aging frees stale contexts. They do not guarantee rapid adaptation under arbitrary drift. [Seznec & Michaud, 2006](https://jilp.org/vol8/v8paper1.pdf); [Seznec, 2011](https://www.cs.cmu.edu/~18742/papers/Seznec2011.pdf)

The core operator can be summarized as variable-order expert selection:

\[
\hat y_t=\hat y_p,\qquad
p=\max\{i:\text{table }T_i\text{ matches the current context}\},
\]

with a learned fallback to the next shorter matching context when the provider is weak. Unlike a sum of all history-table votes, a specific matching context can replace the default or a shorter context.

## 2. Differentiable Tabular TAGE (TabTAGE)

### 2.1 From history prefixes to feature signatures

For a tabular row $x\in\mathbb R^d$, first create atoms $a_j(x)$: for example, quantile/PLE bin indicators for continuous columns and categorical codes for discrete columns. Choose sparse feature subsets $S_{i,r}\subseteq\{1,\ldots,d\}$ at interaction degrees $q_i\in\{1,2,4,8\}$. A signature might be the tuple of bin IDs on a selected subset,

\[
\sigma_{i,r}(x)=(a_j(x):j\in S_{i,r}),\qquad |S_{i,r}|=q_i,
\]

or a learned quantized code. Each level hashes its signature into an index and a partial tag, and stores an output $z_i$ plus usefulness state. The base $z_0(x)$ can be an intercept, a bias table, or a simple additive predictor. The $1/2/4/8$ degrees and feature subsets are design choices; CPU TAGE uses temporal branch histories, not combinations of tabular columns.

For binary classification, $z_i$ can be a signed margin/counter. For regression, $z_i\in\mathbb R$ is a local prediction. Separate hashes reduce accidental identity between different feature contexts; a tag of $b_i$ bits still has an approximate $2^{-b_i}$ false-match probability under a uniform-hash assumption, conditional on reaching the same index.

### 2.2 Hard and differentiable hierarchical override

Let $m_i(x)\in\{0,1\}$ indicate an exact tag hit and $c_i(x)\in\{0,1\}$ indicate that the entry is confident enough to replace its alternate. Starting from $q_0=z_0(x)$, process levels from broad to specific:

\[
q_i(x)=q_{i-1}(x)+m_i(x)c_i(x)\bigl(z_i(x)-q_{i-1}(x)\bigr),
\qquad i=1,\ldots,M.
\]

When the gates are binary, a confident matching table replaces the previous prediction; a miss or weak entry falls back to the previous level. The final output $q_M$ therefore uses the longest confident match. The previous $q_{i-1}$ is the hierarchical **altpred**.

For a differentiable training relaxation, replace the hard gates with

\[
m_i(x)=\sigma\!\left(\frac{s_i(x)-\tau_i}{T_m}\right),\qquad
c_i(x)=\sigma\!\left(\frac{|z_i(x)|-\gamma_i}{T_c}\right),\qquad
r_i=m_ic_i,
\]

and use $q_i=(1-r_i)q_{i-1}+r_i z_i$. Here $s_i$ is a tag-similarity score, $T_m,T_c>0$ are temperatures, and $\gamma_i$ is a confidence threshold. As temperatures approach zero, the operator approaches hard hierarchical selection. Hard hash/index operations themselves have no useful gradient; trainable hash codes need a straight-through estimator, a Gumbel/soft-code relaxation, or a differentiable candidate lookup. At inference, the codes and tables can be quantized and the lookups made integer-valued.

This is an override operator, not a sum of all table outputs. It can express exact finite interaction rules when the signature contains the needed feature states, matching tags do not collide, and the most-specific matching rule has a well-defined target. For example, with binary atoms $A,B\in\{0,1\}$, a joint table keyed by all four states $(A,B)\in\{00,01,10,11\}$ can output the exact XOR label:

\[
z_{AB}(A,B)=
\begin{cases}
+1,&A\ne B,\\
-1,&A=B.
\end{cases}
\]

If this pair table is a confident hit, it overrides coarser $A$-only or $B$-only predictions. The exactness is due to the pair signature storing the joint truth table, not because a binary conjunction $A\land B$ alone represents XOR. General DNF rules are exact when their literals/states are encoded, the signatures cover the clauses and exceptions, and conflicting overlapping clauses have an explicit precedence or are represented in a joint table. Longest-match routing alone does not resolve arbitrary overlapping, contradictory DNF terms.

### 2.3 The axis_noise_trap example and a necessary correction

Assume $A,B,C\in\{0,1\}$ and interpret the requested expression as a numeric score:

\[
f(A,B,C)=A+B-2AB+C=(A\oplus B)+C.
\]

The exact decomposition is a broad/additive score plus a pair interaction:

\[
f_0(A,B,C)=A+B+C,\qquad
\rho_{AB}(A,B)=-2AB,\qquad
f=f_0+\rho_{AB}.
\]

A strict provider-wins override table keyed only by $(A,B)$ cannot output the full score for both $C=0$ and $C=1$; it must either output a residual added to $f_0$, or include $C$ in its signature. In the requested $1/2/4/8$ interaction-degree convention, $AB$ is degree 2, not degree 4. A fourth table $T_4$ could hold a pair key because table number and feature-interaction degree are independent labels, but calling $AB$ a fourth-order conjunction would be mathematically inaccurate.

Thus a **residual TabTAGE** can fit this equation exactly with a pair residual $-2AB$, while a **hard override TabTAGE** can fit the binary XOR truth table exactly when its pair entry stores the full target for every pair state. These are related but distinct operators. The repository's axis_noise_trap score makes the pair interaction a high-value falsifiable target; the particular $+C$ term must remain in the baseline or the table key.

### 2.4 Sharp local pockets and current evidence

A high-order signature can identify a small region such as “feature 2 in bin 3 AND feature 7 in bin 1 AND feature 9 in category k.” Inside that region, a confident entry can override a broad prediction; outside it, the model falls back. That gives a plausible mechanism for sharp local pockets, including fine-threshold behavior on **electricity** and **eye_movements**, but it only helps when the bins/subsets align with the pocket and enough samples train the entry. Empty or colliding high-order entries can instead create noisy overrides.

The current Kaggle report shows substantial gaps to CatBoost on both **electricity** variants (−3.13 and −3.32 percentage points) and both **eye_movements** variants (−4.42 and −5.71 points). Those results are a reason to test targeted local tables, not evidence that TabTAGE has already fixed the tasks. See [the run report](../results/kaggle_v021_grinsztajn_23.md).

## 3. Perceptron and hashed-perceptron predictors

### 3.1 Integer online perceptron

Encode the history as $x_0=1$ for the bias and $x_i\in\{-1,+1\}$ for $i=1,\ldots,h$. Given integer weights $w_i$, compute

\[
a=w_0+\sum_{i=1}^{h}w_ix_i,\qquad
\hat y=
\begin{cases}
+1,&a\geq0,\\
-1,&a<0.
\end{cases}
\]

For resolved target $y\in\{-1,+1\}$, train only on a mistake or a low-margin prediction:

\[
\text{if }\hat y\ne y\;\text{or}\;|a|\leq\theta,
\quad w_i\leftarrow w_i+yx_i\quad(i=0,\ldots,h).
\]

Since $x_0=1$, the bias receives $w_0\leftarrow w_0+y$. Jiménez and Lin use signed integer weights and report an empirically tuned threshold $\theta=\lfloor1.93h+14\rfloor$ on their SPEC 2000 design sweep. The paper's rule is additive; finite hardware uses a bounded representation, so a saturating implementation is $w_i\leftarrow\operatorname{clip}_{[-W,W]}(w_i+yx_i)$. The formula for $\theta$ is an empirical setting, not a universal constant. A standard perceptron learns a linear separator and cannot represent XOR without extra features or a nonlinear component. [Jiménez & Lin, HPCA 2001](https://www.cs.utexas.edu/~lin/papers/hpca01.pdf)

### 3.2 Hashed weight sharing

A conventional PC-specific perceptron stores roughly $(h+1)$ weights per static branch, $O(B_{\mathrm{static}}h)$ weights. Tarjan and Skadron decouple history length from unique per-branch weights by hashing different path/history segments into reusable weight tables. For their multiple-index mapping with $h$ tables and $n$ weights per table, one example is

\[
j_0=p_t\bmod n,\qquad
j_i=(s_{i-1}(H_t)\oplus p_t)\bmod n,\qquad
a=W_{0,j_0}+\sum_{i=1}^{h}W_{i,j_i}.
\]

Here $s_i$ is a history segment. In this mapping the input vector is omitted, so the selected weights are summed as unit-input terms. Train the selected entries when the prediction is wrong or $|a|\leq\theta_h$, adding $+1$ for taken and $-1$ for not-taken with saturating arithmetic. Their hashed mapping uses $\theta_h=\lfloor1.93h+h/2\rfloor$; this differs from Jiménez and Lin's earlier empirical threshold. Multiple contexts now share a weight, reducing per-branch state but introducing aliasing and destructive interference. For fixed $(h,n)$, storage is $O(hn)$, independent of the number of static branches, while lookups/additions remain $O(h)$. The paper describes this weight sharing and segment hashing as enabling a fixed-size implementation, not as eliminating the memory/aliasing trade-off. [Tarjan & Skadron, TACO 2005](https://www.cs.virginia.edu/~skadron/Papers/taco_bpred_sep05.pdf)

### 3.3 Relation to linear gates, Hedge, and fast weights

| Operator | State/update | Decision geometry |
|---|---|---|
| Linear gate | $s=b+w^\top\phi(x)$; gradient or delta update | One hyperplane in the chosen feature space |
| Thresholded perceptron | Integer $w$; add $yx$ only on error/low margin | Same linear boundary, with online confidence-triggered updates |
| Hashed perceptron | Shared integer tables $W_{i,j_i}$; update selected cells | Additive vote over hashed contexts; aliases can add useful sharing or harmful interference |
| Hedge / weighted experts | $q_k\leftarrow q_k e^{-\eta\ell_k}/Z$ | Mixture over supplied experts; multiplicative expert selection, not a feature hyperplane |
| Fast-weight memory | $M_t=\lambda M_{t-1}+\eta v_tk_t^\top$, retrieve $M_tq_t$ | Input-keyed associative memory; rank-one state update rather than a small indexed counter update |

The perceptron is closest to a linear gate but updates only after an error or insufficient margin and uses bounded integer arithmetic. Hedge updates mixture weights over a fixed expert pool; it does not construct conjunction features by itself. Fast-weight rules write an input-dependent association into matrix state, which is richer than a scalar counter table and can cost more state and memory traffic. These contrasts are algorithmic; they do not imply a universal accuracy or speed ordering. See [Littlestone & Warmuth, 1994](https://homepages.math.uic.edu/~lreyzin/papers/littlestone94.pdf) and [Schlag et al., ICML 2021](https://proceedings.mlr.press/v139/schlag21a.html).

## 4. Statistical correctors and loop predictors

### 4.1 Statistical Corrector (SC)

TAGE is strong when a branch outcome correlates with long global history, but a branch may instead have a statistical bias not well explained by that path. The Statistical Corrector (SC) adds small tables indexed by bias, branch address, global/local history, path, and TAGE prediction/confidence. In the 2011 construction, centered table outputs $2c+1$ are summed with a scaled TAGE-provider vote:

\[
S_{SC}=\sum_{r,i}(2c_{r,i}+1)+8(2c_p+1),\qquad
\hat y_{SC}=\operatorname{sign}(S_{SC}).
\]

The exact table set and coefficient are version-specific. A dynamic threshold decides whether to reverse TAGE: if SC disagrees with TAGE and $|S_{SC}|$ exceeds the learned threshold, select SC; otherwise retain TAGE. TAGE-SC-L later uses multi-GEHL tables and a chooser based on both TAGE confidence and SC margin. This is selective correction: high-confidence TAGE predictions usually need stronger SC evidence to be changed, but “flip only low-confidence predictions” is an oversimplification of the published chooser rules. [Seznec, 2011](https://www.cs.cmu.edu/~18742/papers/Seznec2011.pdf); [Seznec, 2016](https://jilp.org/cbp2016/paper/AndreSeznecLimited.pdf)

This is a useful silicon analogue for an out-of-fold (OOF) corrector because both can retain a main predictor and learn when auxiliary evidence should change it. It is not literally GBDT residual boosting: SC combines several concurrently indexed votes and a confidence threshold, whereas boosting fits a sequence of residual models. A tabular OOF analogue can use

\[
s_{\mathrm{final}}(x)=s_T(x)+g(x)\,r_{\mathrm{OOF}}(x),
\]

where $s_T$ is the main model's logit, $r_{\mathrm{OOF}}$ is trained only against out-of-fold predictions, and $g(x)$ shrinks or gates the correction using the main margin and auxiliary evidence. This equation is a proposed tabular formulation, not the SC hardware equation.

### 4.2 Loop predictor

A loop predictor tracks a branch's repeated iteration count and predicts the loop-exit direction when the count appears stable with high confidence. It addresses loop exits that global history may miss when control flow inside the loop body is irregular. Seznec's 2011 description records iteration counts, a partial tag, confidence, and replacement age; TAGE-SC-L implementations can use very small loop tables (8 entries for an 8-KB design and 32 for a 64-KB design in the 2016 paper). The mechanism is specialized for regular trip counts; it is not a general feature-locality model. [Seznec, 2011](https://www.cs.cmu.edu/~18742/papers/Seznec2011.pdf); [Seznec, 2016](https://jilp.org/cbp2016/paper/AndreSeznecLimited.pdf)

## 5. GPU compilation and CPU bit-packed execution

Let $B$ be batch size, $M$ the number of levels, $K_i$ the entries in table $i$, and $R_i$ the number of signatures evaluated per example at that level.

* **Hard indexed lookup:** precompute each signature, then gather one entry from each table. Cost is $O(B\sum_i R_i)$ hash/index operations and $O(B\sum_i R_i)$ gathered entries; with one signature per level this is $O(BM)$. Table storage is $O(\sum_iK_i)$.
* **Signature construction:** if each signature uses $q_i$ selected atoms, direct construction adds $O(B\sum_iR_iq_i)$. Enumerating all $q$-feature subsets of $d$ columns is combinatorial, $\binom dq$, so subset selection, sparse gates, or a small candidate list is required.
* **Dense differentiable lookup:** scoring every row against every entry costs approximately $O(B\sum_iK_i d_i)$ operations and $O(B\sum_iK_i)$ score storage, where $d_i$ is code width. This removes discrete hashing but can overwhelm the sparse lookup; it is mainly plausible for small tables, training batches, or restricted candidates.

For binary classes, a packed state budget is approximately

\[
\mathrm{bits}=2N_0+\sum_{i=1}^{M}K_i(b_i+b_c+b_u)+\mathrm{history/state\ bits},
\]

with a 2-bit base counter, a $b_i$-bit tag, $b_c$-bit counter, and $b_u$-bit usefulness state. The original TAGE paper describes parallel component reads, parallel tag comparisons, and a final priority selection; the path is hash/index, SRAM access, then tag/selection logic. This is how a hardware predictor can deliver a decision in a processor cycle using small integer state. [Seznec & Michaud, 2006](https://jilp.org/vol8/v8paper1.pdf)

That circuit result does **not** establish sub-microsecond latency for a software implementation over ordinary CPU RAM. Silicon uses on-chip SRAM structures and parallel access; host code may incur random cache misses, serial instruction overhead, allocator/runtime costs, or GPU launch overhead. A compact integer implementation can plausibly be very fast when tables remain in cache, but the latency claim needs a measured benchmark with model size, batch size, cold/warm cache policy, and p50/p99 timing. There is no measured TabTAGE latency in this note.

## 6. Caveats and testable limits

1. **Hash collisions and aliasing:** partial tags reduce false hits but do not remove them. More table levels and higher degrees increase state pressure and collision risk.
2. **Feature order and subset selection:** PC plus recent-to-old history has a natural order; columns in a table do not. TabTAGE needs a learned or specified feature order, sparse subset selection, or multiple candidate signatures.
3. **High-order sample scarcity:** a degree-$q$ cell can be empty or contain few examples, especially when $d$ is large and $N$ is modest. Usefulness/age gating and fallback help but do not create evidence.
4. **Calibration:** saturating counters and margins are confidence proxies, not calibrated probabilities. Calibrate logits on held-out or OOF predictions before using confidence gates for probability decisions.
5. **Task mismatch:** CPU branch prediction is a sequential online stream; standard benchmark rows are usually independent and sampled from a fixed split. The online/non-stationary advantage only matters when the deployment stream actually drifts or arrives sequentially.
6. **No automatic local-pocket win:** the current **electricity** and **eye_movements** gaps show that the proposed tables must beat existing tree baselines empirically, under matched tuning and parameter budgets.

## Top 3 Branch-Predictor-Derived ML Formulations to Prototype

### 1. Residual TabTAGE for exact sparse interactions

Keep the broad predictor for main effects and add gated sparse interaction residuals:

\[
f(x)=f_0(x)+\sum_{i,r}m_{i,r}(x)\,\rho_{i,r}(x),
\qquad
m_{i,r}=\sigma\!\left(\frac{s_{i,r}(x)-\tau_{i,r}}{T}\right).
\]

For the stated stress rule, set $f_0=A+B+C$ and $\rho_{AB}=-2AB$; this represents $A+B-2AB+C$ exactly when the signature is collision-free. **Falsifiable prediction:** at equal parameter budget, this model should reduce error on **axis_noise_trap** relative to a main-effects-only gate, and the gain should disappear when the $AB$ signature is shuffled or replaced with a random pair.

### 2. Confidence-gated OOF Statistical Corrector

Fit the correction on OOF logits and let it act most when the main model is uncertain:

\[
s_{\mathrm{final}}(x)=s_T(x)+
\sigma\!\left(\frac{\tau-|s_T(x)|}{T}\right)\,r_{\mathrm{OOF}}(x).
\]

**Falsifiable prediction:** compared with the same corrector without the margin gate, it should improve held-out log loss/calibration while changing fewer high-margin decisions; it should also improve on an ungated OOF residual model if TAGE-like confidence selection is valuable for this dataset.

### 3. Hashed online perceptron over selected feature groups

For selected groups $S_i$, quantize each group signature and share bounded integer weights across hashed contexts:

\[
a(x)=b+\sum_{i=1}^{h}W_{i,\,H_i(\sigma_i(x))},\qquad
\hat y=\operatorname{sign}(a),
\]

\[
W_{i,j}\leftarrow\operatorname{clip}_{[-W,W]}\bigl(W_{i,j}+y\bigr)
\quad\text{if }\hat y\ne y\text{ or }|a|\leq\theta.
\]

**Falsifiable prediction:** at matched memory, hashing should reduce parameter count versus one weight vector per feature group, while its accuracy penalty should rise as hash-table size shrinks; it should help most on streams with repeated contexts and online drift.

## References

1. André Seznec and Pierre Michaud. “A case for (partially) TAgged GEometric history length branch prediction.” *Journal of Instruction-Level Parallelism* 8, 2006, 1–23. [Paper PDF](https://jilp.org/vol8/v8paper1.pdf).
2. André Seznec. “A New Case for the TAGE Branch Predictor.” *MICRO 2011*, 117–127. DOI: [10.1145/2155620.2155635](https://doi.org/10.1145/2155620.2155635). [Author's paper PDF](https://www.cs.cmu.edu/~18742/papers/Seznec2011.pdf).
3. Daniel A. Jiménez and Calvin Lin. “Dynamic Branch Prediction with Perceptrons.” *HPCA-7*, 2001, 197–206. DOI: [10.1109/HPCA.2001.903263](https://doi.org/10.1109/HPCA.2001.903263). [Author's paper PDF](https://www.cs.utexas.edu/~lin/papers/hpca01.pdf).
4. David Tarjan and Kevin Skadron. “Merging Path and Gshare Indexing in Perceptron Branch Prediction.” *ACM Transactions on Architecture and Code Optimization* 2(3), 2005, 280–300. [Paper PDF](https://www.cs.virginia.edu/~skadron/Papers/taco_bpred_sep05.pdf).
5. André Seznec. “TAGE-SC-L Branch Predictors.” *Championship Branch Prediction*, 2014. [Paper PDF](https://jilp.org/cbp2014/paper/AndreSeznec.pdf).
6. André Seznec. “TAGE-SC-L Branch Predictors Again.” *Championship Branch Prediction 5*, 2016. [Paper PDF](https://jilp.org/cbp2016/paper/AndreSeznecLimited.pdf).
7. Nick Littlestone and Manfred K. Warmuth. “The Weighted Majority Algorithm.” *Information and Computation* 108(2), 1994, 212–261. DOI: [10.1006/inco.1994.1009](https://doi.org/10.1006/inco.1994.1009). [Paper PDF](https://homepages.math.uic.edu/~lreyzin/papers/littlestone94.pdf).
8. Imanol Schlag, Kazuki Irie, and Jürgen Schmidhuber. “Linear Transformers Are Secretly Fast Weight Programmers.” *ICML / Proceedings of Machine Learning Research* 139, 2021, 9355–9366. [Paper page](https://proceedings.mlr.press/v139/schlag21a.html).
