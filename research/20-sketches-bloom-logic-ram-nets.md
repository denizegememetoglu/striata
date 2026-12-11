# Probabilistic Sketches, Weightless RAM Nets, and Differentiable Logic

## Scope and source corrections

This note turns three hardware-friendly model families into testable tabular decision primitives. It separates exact representational facts from empirical hypotheses: none of the cited papers establishes a sub-microsecond result on `axis_noise_trap`, `electricity`, or `eye_movements`.

Two attribution details matter. Aleksander and Stonham's 1979 paper is a RAM-based pattern-recognition precursor; BTHOWeN describes WiSARD as a 1984 model. Thus “WiSARD, 1979” is a lineage label, not a precise publication date for the WiSARD device ([1979 paper](https://doi.org/10.1049/ij-cdt:19790009), [BTHOWeN paper](https://arxiv.org/abs/2203.01479)). BTHOWeN was presented at PACT 2022, not ISCA ([PACT paper, DOI 10.1145/3559009.3569680](https://doi.org/10.1145/3559009.3569680)). Kraska et al. introduced learned indexes, including learned Bloom filters, at SIGMOD 2018; the clean false-positive model and guarantee analysis below comes from Mitzenmacher's NeurIPS 2018 paper ([Kraska et al.](https://doi.org/10.1145/3183713.3196909), [Mitzenmacher](https://proceedings.neurips.cc/paper_files/paper/2018/file/0f49c89d1e7298bb9930789c8ed59d48-Paper.pdf)).

## 1. Differentiable Logic Gate Networks

### Exact gate parameterization

A binary two-input gate is one of the \(2^4=16\) possible truth tables \(g=(g_{00},g_{01},g_{10},g_{11})\in\{0,1\}^4\). The set includes constants, \(A,B,\neg A,\neg B\), AND, OR, XOR, XNOR, NAND, NOR, implications, and the two directed conjunctions \(A\land\neg B\) and \(\neg A\land B\). Petersen et al. assign each neuron 16 trainable logits \(\theta_g\), then set

\[
\pi_g=\frac{\exp(\theta_g)}{\sum_{h\in\{0,1\}^4}\exp(\theta_h)},\qquad \pi\in\Delta^{15}.
\]

For relaxed inputs \(a,b\in[0,1]\), each truth table uses the independent-Bernoulli multilinear extension

\[
f_g(a,b)=g_{00}(1-a)(1-b)+g_{01}(1-a)b+g_{10}a(1-b)+g_{11}ab,
\]

and the differentiable neuron is

\[
\tilde f(a,b)=\sum_{g=1}^{16}\pi_g f_g(a,b).
\]

This is the paper's real-valued probabilistic logic: for example, AND is \(ab\), XOR is \(a+b-2ab\), OR is \(a+b-ab\), and NAND is \(1-ab\). At inference, choose \(g^*=\arg\max_g\pi_g\). With Boolean inputs, the hardened neuron returns exactly the selected truth-table bit. The network's pairwise wiring is sampled once and fixed; training learns gate choice, not the connections. Its output neurons are grouped by class and summed, equivalent to bit-count evidence after hardening. These details and the full 16-gate table are in [Deep Differentiable Logic Gate Networks, NeurIPS 2022](https://proceedings.neurips.cc/paper_files/paper/2022/file/0d3496dd0cec77a999c98d35003203ca-Paper-Conference.pdf).

### Quantile bits for tabular inputs

For numeric column \(x_j\), choose training-fold quantiles \(q_{j,1}<\dots<q_{j,B-1}\), and encode

\[
z_{j,t}=\mathbf 1[x_j\ge q_{j,t}],\quad t=1,\dots,B-1.
\]

These are ordered threshold bits, not independent one-hot bins. Keep categorical columns as compact category codes or explicit indicators; do not expand every binary/category indicator into a full numeric PLE channel. Missingness gets its own bit before imputation. With this front end, the requested synthetic rule is exactly representable:

\[
u=A\oplus B,\qquad y=u\lor C.
\]

It takes two hardened gates and no smooth activation. In polynomial notation on Boolean inputs, \(u=A+B-2AB\) and \(y=u+C-uC\). If \(A,B,C\) are threshold predicates on continuous columns, this is exact for the quantized predicates; it is not exact for a target that depends on within-bin values.

For `electricity` and `eye_movements`, this front end is a hypothesis, not a reported result. It can expose threshold-local conjunctions while avoiding a smooth basis in the hardened decision circuit. But the training relaxation remains continuous and polynomial, the thresholds discard within-bin detail, and a fixed random graph may never connect the useful predicates. Dataset handling changes the experiment: ELEC2/`electricity` is time-ordered, and Gama et al. explicitly evaluate drift detection on it, so a random split tests a different claim from sequential deployment. Keep the standard benchmark split and a chronological/prequential drift test separate; fixed quantile cuts should be compared with rolling recalibration ([Gama et al., SBIA 2004](https://sweet.ua.pt/gladys/Papers/GamaMedasCastilloRodriguesSBIA04.pdf)). `eye_movements` has 7,608 examples in the Grinsztajn suite, but feature count depends on the benchmark view. TabR's ICLR 2024 appendix says it excluded this dataset because it contains leakage; audit the exact version/split before interpreting scores, and do not assume the cited appendix identifies the leakage mechanism ([Grinsztajn et al., NeurIPS 2022 benchmark supplement](https://proceedings.neurips.cc/paper_files/paper/2022/file/0378c7692da36807bdec87ab043cdadc-Supplemental-Datasets_and_Benchmarks.pdf), [Gorishniy et al., ICLR 2024](https://arxiv.org/abs/2307.14338)). On both datasets compare against HistGBDT/CatBoost and the existing PLE models using identical, leak-safe splits and seeds.

### What “pure bitwise” and “fast” actually mean

After thresholding, the hardened logic body consists of Boolean operations such as `AND`, `OR`, `XOR`, and `NOT`, so those operations map naturally to CPU bitwise instructions and FPGA logic. The numeric front end still needs comparisons; hashing, memory traffic, and class aggregation also remain in the cost. The 2022 paper reports more than one million MNIST images per second on one CPU core at over 97.5% accuracy, which is a throughput result on its image model, not a tabular per-request latency guarantee. The NeurIPS 2024 convolutional extension adds logic-tree convolutions, OR pooling, and residual initialization; it reports 86.29% CIFAR-10 accuracy with 61 million gates, not tabular evidence ([NeurIPS 2024 paper](https://proceedings.neurips.cc/paper_files/paper/2024/file/db988b089d8d97d0f159c15ed0be6a71-Paper-Conference.pdf)).

For \(G\) hardened gates, single-row logic work is \(O(G)\). With bit-sliced batches, each machine word carries several rows and one bitwise instruction evaluates that gate across the word. Measure preprocessing, p50/p99 latency, and throughput separately; “sub-microsecond” should remain a target to test, not a claim to copy from MNIST throughput.

### Optimization traps

- **Fixed sparse wiring:** useful inputs can fail to meet in the random graph. For the XOR-then-OR rule, ensure the architecture has a connected two-gate path from \(A,B,C\), or compare several independently sampled wirings. Increasing depth alone does not repair missing connectivity.
- **Relaxation saturation:** derivatives of gates such as \(ab\) and \(a+b-ab\) become small near saturated inputs. Products of these derivatives can make deep circuits hard to train. Track gradient norms by depth, gate entropy, and the accuracy gap after hardening; try shallow circuits, residual/skip paths, temperature schedules, or auxiliary losses.
- **Noisy-table memorization:** many quantile bits and high-order gates create a large rule family. Limit thresholds and depth, regularize gate entropy or active interactions, and use held-out folds for thresholds and early stopping. Avoid selecting thresholds on the test fold.
- **“Zero spectral bias” is too broad:** the hardened model is discrete and has no smooth activation at inference, but the relaxed training objective is not free of optimization bias, and the architecture can still underfit or overfit.

## 2. Weightless RAM discriminators, WiSARD, BTHOWeN, and ULEEN

### RAM lookup and bleaching equations

Given binary input bits \(z\in\{0,1\}^P\), a fixed tuple map \(T_r=(i_{r,1},\dots,i_{r,n})\) forms address

\[
a_r(z)=\sum_{j=1}^{n}2^{j-1}z_{i_{r,j}}\in\{0,\dots,2^n-1\}.
\]

A basic WiSARD discriminator for class \(c\) stores a bit table \(M_{c,r}[a]\). Training a class-\(c\) example sets the addressed cell to one in every RAM node of discriminator \(c\). At inference,

\[
S_c(z)=\sum_{r=1}^{R}M_{c,r}[a_r(z)],\qquad \hat c=\arg\max_c S_c(z).
\]

This is a collection of small arbitrary Boolean lookup tables, not a weighted perceptron. A full table needs \(2^n\) bits per RAM node, so plain WiSARD uses \(C R 2^n\) bits for \(C\) classes and \(R\) tuples; memory grows exponentially with tuple size. The RAM-address and popcount description is documented in [BTHOWeN's WiSARD background](https://arxiv.org/abs/2203.01479).

With counts \(N_{c,r}[a]\), bleaching thresholds evidence:

\[
S_c(b;z)=\sum_r\mathbf 1[N_{c,r}[a_r(z)]\ge b].
\]

Increase \(b\) when class scores tie, stopping at a unique winner or a defined abstain/prior fallback. BTHOWeN uses counting Bloom filters to support thresholding with less state: for a key \(a\), query the minimum of its \(k\) counters and activate it only if that minimum is at least \(b\). Its “minimum-counter” update increments only the currently smallest counters, preserving the no-false-negative count lower bound for previously inserted keys. Training selects \(b\) on validation data and can then binarize the counters. BTHOWeN's numeric encoder is Gaussian thermometer encoding: for a \(t\)-bit input, training-set Gaussian quantiles create \(t+1\) equal-probability regions. This is related to quantile thresholding, not the same threshold placement or data distribution assumption ([BTHOWeN, PACT 2022](https://doi.org/10.1145/3559009.3569680)). ULEEN later adds multi-pass feedback learning, ensembles, and RAM-node pruning, with an FPGA implementation ([ULEEN, ACM TACO 2023](https://doi.org/10.1145/3629522)).

### Thermometer bits, PLE, oblivious trees, and lookup heads

For boundaries \(b_0<\dots<b_T\), a pure thermometer code is

\[
t_j(x)=\mathbf 1[x\ge b_j],\quad j=1,\dots,T-1.
\]

It gives an exact bin identity using ordered bits. PLE is a continuous extension, not an identical encoding. If \(x\in[b_{r-1},b_r)\), its vector has ones for bins before \(r\), one fractional coordinate \(\lambda=(x-b_{r-1})/(b_r-b_{r-1})\), and zeros after \(r\):

\[
\operatorname{PLE}(x)=(\underbrace{1,\dots,1}_{r-1},\lambda,0,\dots,0).
\]

Thus thermometer coding is the exact binary, threshold-only cousin; PLE preserves the within-bin position. A linear head on PLE yields a continuous piecewise-linear univariate function. A lookup on the bin ID yields a piecewise-constant function. A multi-feature lookup with the PLE fractions used for corner interpolation yields a piecewise multi-affine function. The encoding formula and quantile binning are given by [Gorishniy et al., NeurIPS 2022](https://proceedings.neurips.cc/paper_files/paper/2022/file/9e9f0ffc3d836836ca96cbf8fe14b105-Paper-Conference.pdf).

For a depth-\(L\) oblivious decision tree, the same split is used at every node of each level. Let its Boolean outcomes be \(s_\ell(x)=\mathbf1[x_{j_\ell}\ge t_\ell]\). Its leaf index and prediction are

\[
q(x)=\sum_{\ell=0}^{L-1}2^\ell s_\ell(x),\qquad F(x)=v_{q(x)}.
\]

That is exactly a \(2^L\)-entry lookup table addressed by split bits. CatBoost describes these symmetric/oblivious trees as using the same splitting criterion across a level ([CatBoost, NeurIPS 2018](https://proceedings.neurips.cc/paper_files/paper/2018/file/14491b756b3a51daac41c24863285549-Paper.pdf)). WiSARD's tuple LUT, an oblivious tree leaf table, and a threshold-bin lookup head therefore share an exact *address-to-output* form when they use the same finite Boolean predicates. They are not identical learning algorithms: WiSARD uses fixed tuple wiring and memory writes; CatBoost greedily fits splits and leaf values; PLE adds continuous interpolation. A full table over every cross-feature bin tuple may also be exponentially larger than an ensemble of shallow trees.

### Differentiable LUT head

For an \(n\)-bit tuple with relaxed address bits \(u_j\in[0,1]\), define the product Bernoulli probability of address \(a\):

\[
p(a\mid u)=\prod_{j=1}^{n}u_j^{a_j}(1-u_j)^{1-a_j}.
\]

With learned relaxed table values \(v_{c,r,a}\in[0,1]\), a differentiable RAM output and discriminator score are

\[
\tilde M_{c,r}(u)=\sum_{a\in\{0,1\}^n}p(a\mid u)v_{c,r,a},\qquad
\tilde S_c(u)=\sum_{r=1}^{R}\tilde M_{c,r}(u).
\]

For hard bits \(u\in\{0,1\}^n\), exactly one address has probability one, so this reduces to a true table lookup. GPU training can batch tuple gathers and evaluate the \(2^n\)-address soft sum for small \(n\) (e.g., 4–8), with cross-entropy and Adam; hard inference uses one address per tuple, adds class evidence, and uses integer popcount/argmax. The soft sum is exponentially expensive in \(n\), so keep tuples small. Threshold cuts can be fixed from each training fold; learning cut positions needs a separate surrogate and hardening-gap test.

## 3. Count-Min, CountSketch, feature hashing, and learned Bloom filters

### High-order conjunction vocabulary

Let there be \(P\) encoded atoms after numeric binning and categorical coding. An order-\(r\) conjunction key can be \(\tau=(S,a)\), where \(S\subseteq[P]\), \(|S|=r\), and \(a\) selects one bin/category value for each chosen feature. Its indicator is

\[
\phi_\tau(x)=\prod_{j\in S}\mathbf1[b_j(x_j)=a_j].
\]

If each feature has at most \(Q\) values, the order-\(r\) vocabulary has at most \(\binom{P}{r}Q^r\) keys, approximately \((PQ)^r/r!\); for signed Boolean literals it is \(\binom{P}{r}2^r\). Orders three and four therefore create a large interaction space without storing it explicitly. A row activates one value pattern for each chosen feature subset, but enumerating every subset still costs \(\binom{P}{r}\). Use a fixed sampled tuple family of size \(s\) per row if bounded update and inference time is required.

### Count-Min: one-sided nonnegative support counts

For frequency vector \(f\ge0\), a Count-Min table has width \(w=\lceil e/\varepsilon\rceil\), depth \(k=\lceil\ln(1/\delta)\rceil\), pairwise-independent row hashes \(h_j\), and \(wk\) counters:

\[
C[j,h_j(\tau)]\mathrel{+}=\Delta_\tau,\qquad
\hat f_\tau=\min_{j\le k}C[j,h_j(\tau)].
\]

For nonnegative updates, the point-query guarantee is

\[
f_\tau\le\hat f_\tau\le f_\tau+\varepsilon\|f\|_1
\quad\text{with probability at least }1-\delta.
\]

The minimum limits upward collision error; it does **not** cancel signed collisions. The canonical width/depth and bound are from [Cormode and Muthukrishnan, Journal of Algorithms 2005](https://www.cs.ox.ac.uk/people/graham.cormode/pubs/html/CormodeMuthukrishnan04CMJalg.html). For \(C\) classes or separate orders, use \(O(Cwk)\) counters; for a fixed class count this remains independent of the full \(\binom{P}{r}Q^r\) vocabulary size.

### CountSketch: signed collision cancellation and median

For signed residual or contrast counts, use independent bucket hashes \(h_j\) and Rademacher sign hashes \(s_j(\tau)\):

\[
C[j,h_j(\tau)]\mathrel{+}=s_j(\tau)\Delta_\tau,\qquad
\hat f_\tau=\operatorname{median}_{j\le k}\{s_j(\tau)C[j,h_j(\tau)]\}.
\]

For a single row, the estimator is unbiased and, with uniform width-\(w\) buckets and independent signs,

\[
\mathbb E[\hat f^{(j)}_\tau]=f_\tau,\qquad
\operatorname{Var}(\hat f^{(j)}_\tau)=\frac{\|f_{-\tau}\|_2^2}{w}.
\]

Chebyshev gives row failure probability at most \(1/(w\varepsilon^2)\) for error threshold \(\varepsilon\|f_{-\tau}\|_2\). Thus one valid conservative sizing is \(w=\lceil4/\varepsilon^2\rceil\), \(k=\lceil8\ln(1/\delta)\rceil\): each row is bad with probability at most \(1/4\), and Hoeffding's bound on the median gives

\[
\Pr\{|\hat f_\tau-f_\tau|>\varepsilon\|f_{-\tau}\|_2\}\le e^{-k/8}\le\delta.
\]

This is a simple derived point-query bound, not a claim that these are the tightest constants in the original frequent-items paper. The general memory is \(wk=O(\varepsilon^{-2}\ln(1/\delta))\) counters. The median rejects outlier rows; random signs cancel collisions in expectation. These mechanisms and the median estimator trace to [Charikar, Chen, and Farach-Colton](https://doi.org/10.1016/S0304-3975(03)00400-6).

### Feature hashing and Fly LSH are related, but not the same sketch

For an explicit high-order feature vector \(\phi(x)\), signed feature hashing maps it to \(m\) buckets:

\[
\psi_b(x)=\sum_{\tau:h(\tau)=b}\xi(\tau)\phi_\tau(x),\qquad \xi(\tau)\in\{-1,+1\}.
\]

Under the paper's random-hash assumptions, the hashed inner product is unbiased, \(\mathbb E\langle\psi(x),\psi(x')\rangle=\langle\phi(x),\phi(x')\rangle\); its variance scales as \(1/m\) times the feature cross-terms. This is the memory-saving link to [Weinberger et al., ICML 2009](https://alex.smola.org/papers/2009/Weinbergeretal09.pdf). CountSketch estimates per-key signed frequencies by a median of rows; feature hashing compresses a vector/kernel map with one signed map. They should not be conflated.

The fly-inspired method is another separate idea: sparse random expansion followed by winner-take-all (WTA) yields a sparse tag whose overlap can preserve similarity. Dasgupta, Stevens, and Navlakha connect this construction to locality-sensitive hashing ([Science 2017](https://doi.org/10.1126/science.aam9868)). It is a candidate code for retrieving nearby residual examples or novelty neighbors, not a replacement for Count-Min's one-sided count guarantee or CountSketch's point estimator.

### Learned Bloom Filter as a rejection gate

For a finite positive-key set \(K\), let a learned oracle \(f(x)\) accept if \(f(x)\ge\tau\). Insert into backup Bloom filter \(B\) every positive key the oracle would reject:

\[
K_{\mathrm{miss}}=\{x\in K:f(x)<\tau\},\qquad
\operatorname{query}(x)=\mathbf1[f(x)\ge\tau]\lor B(x).
\]

Every stored key has no false negative: it is either accepted by the oracle or stored in \(B\). For a negative query distribution \(\mathcal D\), let \(\alpha=\Pr_{x\sim\mathcal D}[f(x)\ge\tau]\), and let \(\beta\) be the backup filter's false-positive rate among oracle-rejected queries. Then

\[
\operatorname{FPR}_{\mathcal D}=\alpha+(1-\alpha)\beta.
\]

For \(m\) backup bits, \(n_b=|K_{\mathrm{miss}}|\) inserted keys, and \(k_B\) hashes, the standard approximation is \(\beta\approx(1-e^{-k_B n_b/m})^{k_B}\), minimized near \(k_B=(m/n_b)\ln2\). See [Mitzenmacher's formal learned-filter model](https://proceedings.neurips.cc/paper_files/paper/2018/file/0f49c89d1e7298bb9930789c8ed59d48-Paper.pdf).

For imbalanced tabular classification, this can be a low-cost *candidate/rejection* front end when the oracle and backup filter are compact and positive examples can be represented as stable keys, such as selected category-bin conjunctions. Measure end-to-end latency including the oracle and backup lookup. It can skip an expensive downstream model for definitely absent keys. It does not guarantee recall for unseen positive examples in an open-world classification task; the zero-false-negative property applies only to the inserted finite key set. For a live decision system, reserve an uncertain/unknown route or use a validation-calibrated model threshold rather than treating every negative Bloom query as a universally safe negative label.

## 4. Ternary gates and SIMD popcount

For ternary gate weights \(g_j\in\{-1,0,+1\}\), \(\log_2 3\approx1.585\) is the information needed per uniformly distributed trit. A simple fixed-width representation still needs two bits per trit; 1.585 bits is an entropy/storage lower bound, not a direct CPU encoding. Ternary feature selection has an exact integer implementation. Let \(x_j\in\{0,1\}\) and pack the positive and negative feature masks as \(P=(\mathbf1[g_j=+1])_j\) and \(N=(\mathbf1[g_j=-1])_j\). Then

\[
s(x)=\sum_j g_jx_j=\operatorname{popcount}(X\land P)-\operatorname{popcount}(X\land N).
\]

Here \(g=0\) inhibits/omits a feature, \(+1\) includes it, and \(-1\) subtracts it. For an exact conjunctive branch with positive literals and negated literals, set \(A=P\lor N\). Its match test is

\[
\operatorname{match}(X,g)\iff (X\land A)=P,
\]

which includes \(x_j\) for \(g_j=+1\), includes \(\neg x_j\) for \(g_j=-1\), and ignores \(g_j=0\). In a bit-sliced batch, Boolean gates operate a word at a time; class or branch evidence uses popcount. RAM-address extraction and random memory access can dominate, so compare bitwise gates and LUTs at equal memory and batch size. BTHOWeN's class responses also reduce to popcount over RAM/filter responses ([paper](https://arxiv.org/abs/2203.01479)).

## Top 3 Sketch / Logic / LUT Decision Formulas to Prototype

### 1. Quantile-threshold DLGN for exact compositional rules

\[
z_{j,t}=\mathbf1[x_j\ge Q_j(t/B)],\quad
\tilde f_i(a,b)=\sum_{g=1}^{16}\operatorname{softmax}(\theta_i)_g f_g(a,b),\quad
u=A\oplus B,\ y=u\lor C.
\]

**GPU training:** fix quantile cuts per training fold; batch the 16 relaxed gates per neuron, optimize with cross-entropy/Adam, monitor gate entropy and hardening gap. **CPU inference:** threshold comparisons then \(G\) hardened Boolean ops per row; bit-sliced batches apply one word op to multiple rows. The paper's MNIST throughput is a reference point only, not a tabular timing prediction. **Falsifiable prediction:** if wiring contains the required two-gate path and labels are exactly this rule, 10 independent seeds should reach at least 99% test accuracy on `axis_noise_trap`; failure isolates optimization or data-encoding problems rather than a representation gap.

### 2. PLE-conditioned differentiable RAM lookup

\[
p(a\mid u)=\prod_{j=1}^{n}u_j^{a_j}(1-u_j)^{1-a_j},\quad
\tilde M_{c,r}(u)=\sum_{a\in\{0,1\}^n}p(a\mid u)v_{c,r,a},\quad
S_c=\sum_r\tilde M_{c,r}.
\]

**GPU training:** use \(n\le8\) initially, evaluate soft table probabilities in batches, and optimize table logits plus optional readout. **CPU inference:** one address lookup per tuple, integer accumulation/popcount, and an argmax; full-table memory is \(C R 2^n\) bits before compression. **Falsifiable prediction:** for a fixed threshold/oblivious-tree partition, a full leaf LUT must reproduce the tree's scores exactly on every partition cell. A mismatch means the predicate or address mapping is wrong. On noisy tabular data, predictive superiority over CatBoost is an open experiment, not implied by this equality.

### 3. Hashed order-3/4 evidence with CountSketch and a learned filter

\[
C[j,h_j(\tau)]\mathrel{+}=s_j(\tau)\Delta_\tau,\quad
\hat f_\tau=\operatorname{median}_{j\le k}s_j(\tau)C[j,h_j(\tau)],\quad
\Pr(|\hat f_\tau-f_\tau|>\varepsilon\|f_{-\tau}\|_2)\le\delta
\]

with \(w=\lceil4/\varepsilon^2\rceil\), \(k=\lceil8\ln(1/\delta)\rceil\) under the assumptions above. Pair it with

\[
\operatorname{LBF}(x)=\mathbf1[f(x)\ge\tau]\lor B(x),\qquad
\operatorname{FPR}_{\mathcal D}=\alpha+(1-\alpha)\beta.
\]

Use Count-Min instead for nonnegative support counts when a one-sided upper estimate is useful. **GPU training:** generate a fixed sample of tuple keys per row, use scatter-add/count updates or optimize a linear readout over signed hashed features; keep table width fixed while increasing the candidate interaction universe. **CPU inference:** hash \(s\) selected keys, gather \(k\) counters per query, take a median; cost is \(O(sk)\) gathers and memory is \(O(Cwk)\), independent of the full \(\binom{P}{r}Q^r\) vocabulary. The LBF adds one compact oracle threshold and a backup-filter lookup only on rejected keys. **Falsifiable predictions:** empirical point-query coverage on a fixed synthetic stream should satisfy the stated \((\varepsilon,\delta)\) bound across independent seeds; retain the sketch on `electricity`/`eye_movements` only if it improves PR-AUC at equal model bytes and meets the same preregistered recall floor as the PLE baseline (macro one-vs-rest PR-AUC for `eye_movements`). For a finite stored-positive key set, the learned filter plus backup must return no false negatives; measure FPR separately on a held-out query distribution.
