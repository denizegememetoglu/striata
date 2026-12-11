# Frontier paper hunt: tabular and structured decision mechanisms (2025–2027)

**Search cutoff:** 11 December 2026. Twelve recent papers/preprints below were checked against their primary arXiv, JMLR, PMLR, NeurIPS, or OpenReview pages. Equations use the authors' operators with notation lightly normalized for readability. “Beats” reports each paper's own stated evaluation; it is not a claim of universal superiority.

## Curated discovery catalog

### 1. DNOF: Diverse Neural Oblique Forest for High Dimensional, Low Sample Size Tabular Learning

**Authors:** Zhikai Lin, Zhaohong Huang, Yong Xu, Yong Chen, Kunhong Liu. **2026 preprint; accepted for AAAI 2027** (as stated in the arXiv comments). [arXiv:2612.14618](https://arxiv.org/abs/2612.14618)

**Novel operator.** A shared oblique scorer sees a learned representation, then each tree/member creates an input-dependent top-\(k\) feature mask:

\[
g(x)=\operatorname{ReLU}(W_gx+b_g),\qquad
z_i(x)=\tanh\!\left(W_{s_i}[x;g(x)]+b_{s_i}\right),
\]
\[
I_i(x)=\operatorname{TopK}_k(|z_i(x)|),\qquad k=\lfloor rd\rfloor,\qquad
m_{ij}(x)=\mathbf 1[j\in I_i(x)],\qquad
f(x)=\sum_i\alpha_i\,T(x\odot m_i(x);\Theta).
\]

**Regime and evidence.** HDLSS tabular classification, especially biomedical datasets: 32 public datasets, 856–54,621 features and 50–1,545 samples, evaluated with repeated 5-fold CV and macro-F1. The paper compares against tree ensembles, oblique forests, neural tabular models, and TabPFN-v3/TabICL references; it reports the best average rank, with TabPFN-v3 second. The evidence is focused on small-sample, very-wide data and does not establish a win on large production tables or calibrated probabilities. Its discrete top-\(k\) selector and noise-assisted training also make optimization details consequential.

**Against DendroGateNet v0.2.1.** This is the sharpest direct gap: the checked implementation's global gate \(g_j\) and member scale \(2\sigma(w_{div,mj})\) are learned parameters independent of the current row. DNOF selects features as a function of \(x\), so it can route different rows through different oblique subspaces. DendroGateNet's PLE and pairwise soft conjunction remain complementary downstream structure.

### 2. Approximation-Free Differentiable Oblique Decision Trees (DTSemNet)

**Authors:** Subrat Prasad Panda, Blaise Genest, Arvind Easwaran. **JMLR 27(125), 2026.** [JMLR paper](https://jmlr.org/papers/v27/25-2047.html) · [arXiv:2605.07837](https://arxiv.org/abs/2605.07837)

**Novel operator.** It encodes each oblique split into positive and negative ReLU parts, so a linear leaf score preserves the hard tree's argmax semantics:

\[
a_j(x)=A_j^\top x+b_j,\quad t_j(x)=\operatorname{ReLU}(a_j(x)),\quad
u_j(x)=\operatorname{ReLU}(-a_j(x)),
\]
\[
L'_\ell(x)=\sum_j\left(\delta^\top_{j\ell}t_j(x)+
\delta^\bot_{j\ell}u_j(x)\right),\qquad
\arg\max_\ell L'_{\ell}(x)=T(x).
\]
For differentiable top-(k) prediction it uses \(S_k(z)=\operatorname{softmax}_\tau(z^{(k)})\), then \(\hat y=S_k(z)^\top R(x)\), annealing toward hard selection.

**Regime and evidence.** Differentiable oblique trees for classification, regression, and reinforcement-learning tasks; regression includes a high-dimensional PDBBind dataset (2,052 features). Comparisons include CART, TAO, DGT-Linear, and straight-through/top-(k\) variants. The benchmark suite is useful for tree behavior but is not a broad, tuned GBDT bake-off; chosen tree heights also affect outcomes.

**Against DendroGateNet.** DendroGateNet multiplies two smooth sigmoid predicates, which is a soft conjunction, not an explicit path through a hard tree. DTSemNet offers a route to sharp, interpretable oblique path decisions with a precise hard-tree limit. It may give up DendroGateNet's parallel branch ensemble and requires testing for optimization stability.

### 3. GOTabPFN: From Feature Ordering to Compact Tokenization for Tabular Foundation Models on High-Dimensional Data

**Authors:** Al Zadid Sultan Bin Habib, Md Younus Ahamed, Prashnna Kumar Gyawali, Gianfranco Doretto, Donald Adjeroh. **ICML 2026, PMLR 306.** [PMLR paper](https://proceedings.mlr.press/v306/habib26a.html) · [arXiv:2606.05441](https://arxiv.org/abs/2606.05441)

**Novel operator.** Build feature graphs, order each cluster by weighted minimum linear arrangement, aggregate cluster ranks into one ordering, then compress contiguous feature blocks into meta-features:

\[
D_{G_c}(\pi)=\sum_{(i,j)\in E_c}w^{(c)}_{ij}|\pi(i)-\pi(j)|,
\qquad \pi_c^*=\arg\min_\pi D_{G_c}(\pi).
\]

The ordered columns are segmented and compressed (PCA or neural sufficient-component compression) before a frozen TabPFN-2.5 model. The key idea is a graph-derived column order that makes compact tokenization meaningful.

**Regime and evidence.** High-dimensional, low-sample tabular learning under tight token budgets. It reports accuracy/stability gains over tabular baselines and feature-reduction alternatives on its evaluated suites. Since the backbone is frozen and graph construction plus compression choices matter, results do not show that the representation transfers to every task. Compression can erase rare feature conjunctions.

**Against DendroGateNet.** DendroGateNet gates columns but does not encode feature neighborhoods or reduce wide input dimensionality. GOTabPFN suggests a preprocessing or auxiliary ordering path for wide-(d) cases; preserve raw columns for conjunction branches and check all graph fitting occurs within each training fold.

### 4. DynaTab: Dynamic Feature Ordering as Neural Rewiring for High-Dimensional Tabular Data

**Authors:** Al Zadid Sultan Bin Habib, Gianfranco Doretto, Donald A. Adjeroh. **2026 preprint; accepted to the AAAI 2026 NeuroAI workshop proceedings (workshop, not main-track AAAI).** [arXiv:2605.03430](https://arxiv.org/abs/2605.03430)

**Novel operators.** A graph ordering uses the same local-dispersion objective, then a positional importance gate scales ordered feature embeddings:

\[
D(\pi)=\sum_{(u,v)}w_{uv}|\pi(u)-\pi(v)|,
\qquad X^{(f)}_{PIGL}=\sigma(W_g\gamma_f+b_g)\odot X^{(f)}_{OPE}.
\]

The ordered attention is window-masked:
\[
A=\operatorname{softmax}\!\left(QK^\top/\sqrt{d_k}+M_{SW}\right)V,
\]
where the mask restricts attention to allowed predecessors/window neighbors.

**Regime and evidence.** The paper evaluates 36 real datasets across five sample/feature regimes and compares with 45 baselines, reporting gains on its aggregate evaluation. This is a workshop paper with a multi-stage ordering/embedding/attention pipeline; its results do not isolate whether graph ordering, positional gates, or the downstream model accounts for the gains.

**Against DendroGateNet.** Adds an explicit feature-neighborhood bias absent from DendroGateNet. It could help when correlated columns have meaningful local structure, but ordering arbitrary tabular columns can impose a brittle prior and its attention machinery is not a drop-in replacement for the current PLE branches.

### 5. TabSwift: An Efficient Tabular Foundation Model with Row-Wise Attention

**Authors:** Si-Yang Liu, Han-Jia Ye. **2026 arXiv preprint.** [arXiv:2606.07345](https://arxiv.org/abs/2606.07345)

**Novel operators.** Feature-wise gating modulates row-wise attention, and a per-query exit head can stop computation after an intermediate layer:

\[
\widetilde O^h=\sigma(XW_g^h+b_g^h)\odot
\left[\operatorname{softmax}(Q^hK^{h\top}/\sqrt{d_h})V^h\right].
\]

For query \(t\), layer \(e\) predicts from \(z_t^{(e)}\) and estimates whether to exit using a learned score on \([z_t^{(e)};r^{(e)}]\), where \(r^{(e)}\) summarizes the context rows. A query exits when the sigmoid score crosses its threshold.

**Regime and evidence.** Tabular in-context classification and regression, evaluated on TALENT (300 datasets). The paper compares with CatBoost and tabular foundation models including TabPFNv2 and TabICL, reporting competitive predictive quality and lower inference cost. Caveats: this is a pretrained foundation model; row attention remains quadratic in context size, and ensemble counts differ in some runtime comparisons. It is not evidence that early exit improves a task-trained model without reliability training.

**Against DendroGateNet.** DendroGateNet computes every member and branch for every row. A learned per-row exit or branch-group budget would add sample-conditional compute, which its static gates do not provide. This is the clearest mechanism source for an accuracy-latency experiment, though the ICL exit score must be adapted to supervised branch groups.

### 6. Early Stopping Tabular In-Context Learning

**Authors:** Jaris Küken, Lennart Purucker, Frank Hutter. **2025 preprint; ICML 2025 Foundations for Structured Data workshop.** [arXiv:2506.21387](https://arxiv.org/abs/2506.21387)

**Novel operator.** Attach a pretrained decoder to each transformer layer and stop once mean query predictive entropy falls below a threshold:

\[
\bar H_\ell=\frac{1}{|Q|}\sum_{q\in Q}
\left[-\sum_c p_{\ell,q}(c)\log p_{\ell,q}(c)\right],
\qquad \text{stop at first }\ell\text{ with }\bar H_\ell<\tau.
\]

**Regime and evidence.** Tabular ICL classification, with 34 small binary tasks (up to 500 examples) plus larger tasks. It reports speedups up to 1.3× on small and 2.2× on larger tasks, with a small accuracy trade-off. The stopping decision averages the test batch, so it is not truly per-example; thresholds are tuned and the paper is workshop-level.

**Against DendroGateNet.** No analogous depth or compute stopping exists in v0.2.1. Entropy can be a cheap first prototype for stopping between branch groups, but its batch coupling is undesirable when rows have different difficulty. TabSwift provides the more granular follow-up.

### 7. TabICLv2: A Better, Faster, Scalable, and Open Tabular Foundation Model

**Authors:** Jingang Qu, David Holzmüller, Gaël Varoquaux, Marine Le Morvan. **ICML 2026, PMLR 306.** [PMLR paper](https://proceedings.mlr.press/v306/qu26a.html) · [arXiv:2602.11139](https://arxiv.org/abs/2602.11139)

**Novel operator.** Query-Aware Scaled Softmax (QASSMax) scales query attention using a learned function of dataset size and query representation:

\[
\widetilde q_{hi}=q_{hi}\,\operatorname{MLP}_{base}(\log n)_{hi}
\left[1+\tanh\!\left(\operatorname{MLP}_{gate}(q_h)_i\right)\right],
\]

then uses \(\widetilde q\) in attention. The work also uses a 999-quantile pinball-loss regression head.

**Regime and evidence.** Medium/large-table ICL, including scaling toward one million rows under the paper's GPU memory budget. Evaluated on TabArena and TALENT; it reports strong untuned performance and comparisons with TabPFN-2.5, TabICL, and tuned/ensembled baselines. These are foundation-model comparisons with substantial pretraining and specific benchmark snapshots; QASSMax itself is not a standalone tabular classifier or a calibration guarantee.

**Against DendroGateNet.** The current model has no support-set attention, so QASSMax is not directly transplantable. Its useful broader lesson is query-adaptive computation/scaling; quantile prediction could be considered if DendroGateNet later needs predictive intervals, with calibration measured separately.

### 8. InducedTFMs: A Family of Sub-Quadratic Tabular Foundation Models Using Induced Attention

**Authors:** Salome Gobbi, Nicolas Atienza, Nicola Cancedda, Michael Arbel. **2026 arXiv preprint.** [arXiv:2611.32504](https://arxiv.org/abs/2611.32504)

**Novel operator.** A fixed bank of inducing vectors mediates attention between rows/features instead of all-pairs attention:

\[
\widetilde I=\operatorname{MAB}(I,X),\qquad
X_{out}=\operatorname{MAB}(X,\widetilde I),
\]

applied along row and feature axes. With fixed inducing count \(K\), per-layer interactions scale as \(O(KRC)\) for \(R\) rows and \(C\) columns.

**Regime and evidence.** Large-table ICL and long/narrow datasets. The paper compares matched-budget models on TabArena and a larger benchmark, reports wins over same-order kernel-linear attention on 35/38 datasets, and speedups up to 30× at 640k rows against TabICLv2 on narrow tables (with a separate 216× grid comparison against TabPFNv2). The authors note the speed advantage depends on table shape; some results use synthetic scaling grids and H100 timing. It is a 2026 preprint, not yet a stable universal result.

**Against DendroGateNet.** DendroGateNet is a per-dataset predictor, not an ICL model over hundreds of thousands of context rows, so this solves a different scaling problem. Relevant only if the project expands to retrieval/context conditioning.

### 9. FTFM: Factorized Tabular Foundation Models

**Author:** Josif Grabocka. **2026 arXiv preprint.** [arXiv:2610.25558](https://arxiv.org/abs/2610.25558)

**Novel operator.** Keep cell-level states and update each cell from row and column latents:

\[
U_i=SA_{row}(Z_{i,:}),\quad V_j=SA_{col}(Z_{1:N_{tr},j}),\quad
Z_{ij}^{\ell+1}=Z_{ij}^{\ell}+g(U_i^\ell,V_j^\ell),
\]
\[
g(u,v)=\operatorname{MLP}([u\odot v;u;v]).
\]

Its ICL readout retrieves labels by train/query row attention, averaged across heads:
\[
\hat y^{te}=H^{-1}\sum_h\operatorname{softmax}
\left(\frac{(U^{te}W_q^h)(U^{tr}W_k^h)^\top}{\sqrt{d_h}}\right)y^{tr}.
\]

**Regime and evidence.** High-scale tabular ICL classification, evaluated on TabArena (38 datasets) and BeyondArena (98 datasets), with comparisons to TabICLv2, TabPFN-3, and EXAONE. It reports top-tier results, but is a large (121.6M parameter) model with an eight-perturbation ensemble in reported settings; training used substantial GPU time, and row complexity remains quadratic. This is an early preprint and classification-focused.

**Against DendroGateNet.** Cell-state retention and support-row retrieval are absent from v0.2.1. These are a different modeling regime, potentially useful for tiny-sample ICL, but not a lightweight local modification to its PLE forest.

### 10. TabICL: A Tabular Foundation Model for In-Context Learning on Large Data

**Authors:** Jingang Qu, David Holzmüller, Gaël Varoquaux, Marine Le Morvan. **ICML 2025, PMLR 267.** [PMLR paper](https://proceedings.mlr.press/v267/qu25d.html)

**Novel operator.** Compress each feature's support examples into a column embedding, form fixed-width row embeddings, then perform ICL over rows and labels:

\[
C_j=\operatorname{SetTrf}_{col}\big(\{e(x_{ij},y_i)\}_{i\in tr}\big),\qquad
r_i=\operatorname{TF}_{row}([CLS;C_{i,1},\ldots,C_{i,d}]),
\]
\[
\hat y_q=\operatorname{TF}_{ICL}(r_{tr},y_{tr},r_q).
\]

The column-to-row compression is the key design for keeping representation width bounded as table size grows.

**Regime and evidence.** Large-table classification; synthetic pretraining scales to 60k rows and inference handles up to 500k in the paper's setup. On 200 TALENT classification datasets it reports performance on par with TabPFNv2, up to 10× faster inference, and advantages on a subset of datasets above 10k rows versus CatBoost. This is a classification paper; throughput and quality depend on the reported inference and ensemble protocols, and synthetic pretraining is central.

**Against DendroGateNet.** DendroGateNet trains on the task dataset and does not use support rows as context. TabICL is a substantially different foundation-model option for label-scarce datasets, not a new gate to add to the current network.

### 11. TabDPT: Scaling Tabular Foundation Models on Real Data

**Authors:** Junwei Ma, Valentin Thomas, Rasa Hosseinzadeh, Alex Labach, Jesse C. Cresswell, Keyvan Golestan, Guangwei Yu, Anthony L. Caterini, Maks Volkovs. **NeurIPS 2025.** [NeurIPS paper and DOI 10.52202/085713-5748](https://proceedings.neurips.cc/paper_files/paper/2025/hash/fc0e3f908a2116ba529ad0a1530a3675-Abstract-Conference.html) · [PDF](https://proceedings.neurips.cc/paper_files/paper/2025/file/fc0e3f908a2116ba529ad0a1530a3675-Paper-Conference.pdf)

**Novel formulation.** Rather than a new inference operator, TabDPT trains on real tables with randomly selected target columns and retrieves similar context rows:

\[
c\sim\operatorname{Uniform}([F]),\qquad
C_q=\operatorname{TopK}_{i\ne q}\,\operatorname{sim}(x_{i,\setminus c},x_{q,\setminus c}),
\]
\[
\mathcal L_{ICL}=\mathbb E\left[\ell\left(f_\theta(X_{ctx},y_{ctx};X_q),y_q\right)\right],
\]

with columns shuffled/dropped during training. The self-supervised target is a held-out column on real data.

**Regime and evidence.** Classification and regression; evaluations include CTR23 regression and CC18 classification. The paper reports scaling-law behavior and strong performance without task-specific fine-tuning. The new contribution is chiefly a real-data pretraining and retrieval recipe, so it depends on corpus coverage, retrieval quality, and table-column semantics; it does not establish that its inference architecture alone dominates.

**Against DendroGateNet.** No direct replacement. It suggests using cross-column self-supervision and row retrieval to pretrain representations when enough real tables exist, but DendroGateNet currently has neither a corpus nor ICL objective.

### 12. Hybrid Autoencoders for Tabular Data: Leveraging Model-Based Augmentation in Low-Label Settings (TANDEM)

**Authors:** Erel Naor, Ofir Lindenbaum. **NeurIPS 2025.** [NeurIPS paper PDF](https://papers.neurips.cc/paper_files/paper/2025/file/8895d183c0b50b72ae669d3c990f037b-Paper-Conference.pdf) · [OpenReview](https://openreview.net/forum?id=l5N0P1UJKP)

**Novel operator.** A learned, noisy feature-wise gate augments inputs; a tree encoder and neural encoder share a decoder during training:

\[
g(x)=\operatorname{clip}(0.5+\mu(x)+\epsilon,0,1),\quad
\epsilon\sim\mathcal N(0,\sigma^2),\quad \widetilde x=x\odot g(x),
\]
\[
\widetilde x^{OSDT}=x\odot g^{OSDT}(x),\qquad
\mathcal L=\mathcal L_{recon}+\lambda_a\mathcal L_{align}+\lambda_{LRS}\mathcal L_{cosine}.
\]

The tree is a training-time teacher; the deployed representation is neural.

**Regime and evidence.** Low-label classification with 50–1,000 labels, compared with MLP, TabNet/TabM/TabPFN, boosted trees, and self-supervised approaches. Reported gains are on datasets with at least 2,500 samples per class, then label counts are subsampled; this does not establish behavior on naturally tiny or HDLSS datasets. It also does not isolate the tree's contribution from the augmentation and alignment objective.

**Against DendroGateNet.** Unlike v0.2.1's static feature gate, TANDEM's input gate depends on the row and is trained through a reconstruction/alignment objective. Its low-label augmentation objective is a plausible pretraining extension; the teacher-student autoencoder is more machinery than needed for an initial gate ablation.

## Cluster map

| Frontier cluster | Papers | New inductive bias |
|---|---|---|
| Oblique forests and exact neural trees | DNOF; DTSemNet; TANDEM | Row-conditioned feature subspaces, hard path semantics, or a tree teacher for learned representations |
| Feature graph ordering and sparse/dynamic routing | GOTabPFN; DynaTab; DNOF; TANDEM | Use feature relationships and row-conditioned selection to decide which columns interact |
| Tabular ICL and foundation-model scaling | TabICL; TabICLv2; TabDPT; FTFM; InducedTFMs | Compress columns, retrieve or attend over support rows, and train across datasets |
| Adaptive compute and post-layer decisions | TabSwift; Early Stopping Tabular ICL; TabICLv2 | Stop per query or scale attention based on query/context state |

The papers split into two distinct directions: better decisions inside one task model (DNOF, DTSemNet, TANDEM, TabSwift-style exits) and pretrained in-context predictors that treat the training table as support data. The latter are not direct architectural baselines for DendroGateNet unless the project adopts ICL.

## What remains missing in DendroGateNet v0.2.1

The implementation uses \(G_{mj}=g_j\cdot 2\sigma(w_{div,mj})\): a global feature gate times a learned member-specific scale, with neither term conditioned on input \(x\). A branch then computes \(h=(\sigma(a_1/\tau_c)\sigma(a_2/\tau_c))s_m\). Thus the model already has smooth pairwise conjunctions and diverse static members, but not per-row routing, a hard tree path, or adaptive evaluation. The current code evaluates all branches and has no explicit calibration head or calibration results. README synthetic tests also show a substantial miss on `axis_noise_trap` versus HistGBDT (90.92% vs 97.50%), so sharp axis-aligned conjunctions remain a concrete failure case rather than a solved property.

## Top 3 newly discovered mechanisms worth testing

### 1. DNOF-style input-conditioned top-\(k\) member selector

Replace or augment static member scales with a small selector on the row and its gated representation:

\[
z_m(x)=\tanh\!\left(W_m[x;g(x)]+b_m\right),\qquad
m_{mj}(x)=\mathbf 1\left[j\in\operatorname{TopK}(|z_m(x)|)\right].
\]

Apply \(m_m(x)\) to member feature inputs before its existing PLE/conjunction branches. This is non-redundant with v0.2.1 because its \(G_{mj}\) never changes with the row. It directly tests conditional routing and diverse subspaces. Compare hard top-\(k\)/noise-assisted and continuous sparse gates; report accuracy, selector sparsity, stability, and calibration, since discrete masks can make optimization brittle.

### 2. DTSemNet hard-path route for sharp conjunctions

Add a small exact-tree path head beside the current smooth conjunction head:

\[
a_j(x)=A_j^\top x+b_j,\quad
t_j=\operatorname{ReLU}(a_j),\quad u_j=\operatorname{ReLU}(-a_j),\quad
L_\ell(x)=\sum_j(\delta^\top_{j\ell}t_j+\delta^\bot_{j\ell}u_j).
\]

This gives a hard oblique decision path with an explicit leaf score, which the existing product of two sigmoids does not provide. Keep the existing branch ensemble as a control and specifically retest `axis_noise_trap`; this mechanism could improve sharp decisions but may lose smooth optimization and ensemble diversity.

### 3. TabSwift-style per-row early exit between branch groups

Partition branches into ordered groups. After each group, predict from the accumulated representation and estimate whether further computation can change the decision:

\[
s_t^{(e)}=\sigma\!\left(h_{exit}([z_t^{(e)};r^{(e)}])\right),\qquad
\text{exit row }t\text{ at the first }e\text{ with }s_t^{(e)}>\tau.
\]

Train the exit score on held-out correctness or the residual loss of the full model, and report a risk/latency curve. This adds per-row adaptive compute; no gate in v0.2.1 can stop branch evaluation. Start with grouped early exit rather than batch-mean entropy so one difficult row does not force every row to pay the full cost.

**Next runner-up:** GOTabPFN's graph-based ordering and compact contiguous-block projection is the strongest wide-\(d\) option. It is worth a separate ablation only with fold-local graph construction and a raw-feature bypass, since compression could destroy precisely the rare conjunctions the forest is meant to learn.

## Primary-source index

All twelve entries link directly to the verified paper, proceedings, or author-hosted preprint page. Venue wording above distinguishes main proceedings, workshops, and preprints as recorded at the search cutoff.
