# Paper positioning and compute-budgeted benchmark protocol

**Decision.** For the first publication-grade comparison under a 15–30 Kaggle T4-session-hour budget, use the **26 classification tasks in TabArena-v0.1's official TabPFNv2-compatible subset**. The published subset has 33 tasks total; seven are regression, leaving 26 classification tasks. TabArena reports the subset as at most 10,000 training rows, 500 features, and 10 classes. Freeze the OpenML task IDs below from TabArena's Table B.2 and use the first official 3-fold repeat for the outer test folds. This is a deliberately scoped small/medium-data result, not a reproduction of the complete TabArena leaderboard. [TabArena, NeurIPS 2025](https://proceedings.neurips.cc/paper_files/paper/2025/file/1697e3fb412da11dc9488249f9e7bbc9-Paper-Datasets_and_Benchmarks_Track.pdf)

The full TabArena protocol uses 200 sampled configurations, 8-fold inner CV, and 9 or 30 outer splits per dataset. The paper reports about 15 wall-clock years of total experiment compute. Reproducing that protocol is outside this Kaggle budget. The proposed version uses 20 configurations, a single inner validation split, and three official outer folds; report it as a new budgeted evaluation using TabArena's curated tasks, never as the official TabArena score. [TabArena evaluation protocol](https://proceedings.neurips.cc/paper_files/paper/2025/file/1697e3fb412da11dc9488249f9e7bbc9-Paper-Datasets_and_Benchmarks_Track.pdf#page=6)

## 1. Benchmark choice and what each suite supports

| Benchmark | Exact scope and curation | Strength | Limitation for this project | Feasibility decision |
| --- | --- | --- | --- | --- |
| **Grinsztajn et al. (NeurIPS 2022)** | 45 unique source datasets across numeric/mixed classification and regression settings. Its classification tracks are 16 numeric + 7 mixed OpenML tasks (suites 337 + 334). The original medium-data protocol truncates training data to 10,000 rows, removes missing rows, binarizes multiclass labels to the two largest classes, balances those classes, and removes high-cardinality categories. It used roughly 400 random-search configurations and 15 search-order shuffles. | The most direct historical tree-versus-neural reference and a useful stress-analysis design. Its inclusion criteria explicitly target heterogeneous, IID, real-world tables. [Paper](https://papers.neurips.cc/paper_files/paper/2022/file/0378c7692da36807bdec87ab043cdadc-Paper-Datasets_and_Benchmarks.pdf) | Its original preprocessing does not test natural class imbalance, missingness, or full multiclass behavior. The 23 classification task variants include alternate feature views of the same raw sources, so they are not 23 independent data origins. | Keep all 23 registered classification task variants as a **secondary full-row audit**. Reload the minimally processed source table, retain all rows and classes, and do not reuse the paper's class balancing or row cap. This is a new protocol over the benchmark's task family, not a numerical reproduction of the paper. Cluster alternate views by source dataset for inference. |
| **OpenML-CC18** | 72 verified classification tasks; typically 500–100,000 rows, at most 5,000 one-hot features, and 10-fold CV-compatible. Its curation excludes class prevalence ratios at or below 0.05, time/group tasks, sparse/text data, many subsets, and some trivially easy tasks. [OpenML suite documentation](https://docs.openml.org/benchmark/) | A familiar, standardized classification reference with official task definitions and splits. | Its balance filter makes it a poor sole benchmark for severe imbalance; it is not curated specifically for current tabular neural methods. | Use its full 72 tasks for a later broad default-only audit if compute allows. Do not use it as the imbalance evidence. |
| **TALENT** | A broad benchmark/toolbox of 300 classification and regression tasks and 32 methods. The paper appendix reports 101 binary, 80 multiclass, and 119 regression tasks; the current repository README advertises a changed 120/80/100 composition. Pin the exact release/manifest before any run. [Paper](https://arxiv.org/abs/2407.00956), [official repository](https://github.com/LAMDA-Tabular/TALENT) | Broadest coverage of task types, sizes, and domains; useful for independent robustness checks and reproducing method-specific comparisons. | 300 tasks are too many for matched tuning across the full mandatory baseline matrix in 15–30 hours. Release and split drift makes an unpinned “TALENT-300” claim ambiguous. | Do not run all 300 in this first budget. Consider its published 45-task TALENT-Tiny as a later replication; pin a commit and publish its exact task list and splits. |
| **TabArena (NeurIPS 2025)** | 51 manually curated, deduplicated IID predictive tasks selected from 1,053 datasets. Its official TabPFNv2-compatible subset is 33 tasks; 26 of those are classification. The paper reports split-level predictions, timings, hardware, and an Elo leaderboard. [Paper](https://proceedings.neurips.cc/paper_files/paper/2025/file/1697e3fb412da11dc9488249f9e7bbc9-Paper-Datasets_and_Benchmarks_Track.pdf) | Strongest current, manually curated reference among these four for an IID tabular paper; includes current baselines and explicitly defines compatible model subsets. | The complete official repeated-split and HPO design is far beyond the Kaggle budget. The 26-task compatible classification slice is concentrated on small/medium data. | **Primary:** use all 26 compatible classification tasks with a locked, reduced protocol described below. **Do not** call the reduced run full TabArena reproduction or generalize its result to all tabular data. |

The exact primary task IDs are OpenML task IDs in parentheses in the published TabArena Table B.2. Freeze this complete list before examining any test result:

| OpenML task ID | Dataset |
| ---: | --- |
| 363621 | blood-transfusion-service-center |
| 363629 | diabetes |
| 363614 | anneal |
| 363626 | credit-g |
| 363685 | maternal_health_risk |
| 363696 | qsar-biodeg |
| 363707 | website_phishing |
| 363671 | Fitness_Club |
| 363711 | MIC |
| 363682 | Is-this-a-good-customer |
| 363684 | Marketing_Campaign |
| 363674 | hazelnut-spread-contaminant-detection |
| 363700 | seismic-bumps |
| 363702 | splice |
| 363704 | students_dropout_and_academic_success |
| 363623 | churn |
| 363694 | polish_companies_bankruptcy |
| 363706 | taiwanese_bankruptcy_prediction |
| 363689 | NATICUSdroid |
| 363624 | coil2000_insurance_policies |
| 363619 | Bank_Customer_Churn |
| 363676 | heloc |
| 363712 | jm1 |
| 363632 | E-CommereShippingData |
| 363691 | online_shoppers_intention |
| 363681 | in_vehicle_coupon_recommendation |

These tasks are the small/medium, IID, TabPFNv2-compatible classification slice, not a representative sample of every row-count or dimensionality regime. The TabArena paper itself reports 33 compatible tasks using the ≤10,000-training-row, ≤500-feature, ≤10-class rule; the 26-task classification list above removes regression tasks from that official slice.

## 2. Fair comparison protocol

### Data and splits

1. Pin the TabArena-v0.1/OpenML task version, raw dataset version, all 26 task IDs, and the exact published first-repetition 3-fold split indices. Publish SHA-256 hashes for downloaded raw tables and split files. No task may be dropped after viewing model results.
2. Load the complete rows and original target labels for each task. **No row cap, no pre-CV subsampling, no balancing, no upsampling, and no undersampling.** If a source has duplicate records, keep them unless the pinned dataset definition removes them; disclose any pre-existing removal. Preserve its natural binary/multiclass prevalence.
3. The outer folds are class-stratified and identical for every model. Inside each outer-training fold, reserve the same stratified 20% validation partition for HPO/early stopping. All preprocessing, category vocabularies, imputers, scalers, feature selection, calibration, and thresholds are fitted using only that fold's training/validation data. Refit the selected configuration on the whole outer-training fold, then evaluate once on its untouched test fold.
4. Use three outer folds from the first TabArena repeat as the compute-bounded evaluation. This yields three paired test predictions per task. Average metrics within a task before across-task inference; do not treat folds as independent datasets. Record any class too rare for 3-fold stratification before training. If a fold cannot contain every class, use a predeclared 2-fold split for that task for **all** models and mark it; do not silently drop the class or task.
5. Default results and tuned results are separate tables. For every tunable model, use the same 20-trial budget per task and outer fold, including its default configuration as trial 1 and 19 seeded random configurations from the original model search space. Fix the sampler seed and draw all configurations before opening outer-test predictions. Use the same inner validation split and primary metric to select every model. Refit the selected configuration on the outer-training rows. TabPFNv2 is reported as its official default-only baseline; do not claim equal HPO for a pretrained, in-context model or tune it on test folds.
6. No probability calibration or decision threshold is selected on test data. The main table uses uncalibrated probabilities and default class decisions. If temperature scaling, a binary threshold, class weights, or resampling is added, fit/choose it using inner-training validation only and report it as a distinct secondary pipeline. The primary comparison uses no class reweighting; this prevents a hidden model-specific imbalance intervention.
7. Keep the benchmark IID. Grouped or time-ordered data require their proper group/time split and belong in a separately declared drift or deployment study, not random CV.

### Metrics and aggregation

For each task, report the following:

- **Primary task score:** binary ROC-AUC for binary classification and multiclass negative log-likelihood/log-loss for multiclass classification. This follows TabArena's task-specific primary metric.
- **Required complementary scores:** accuracy, macro-F1, balanced accuracy, binary ROC-AUC, and multiclass macro one-vs-rest ROC-AUC where defined. Report log-loss/NLL for every classification task, including binary.
- **Calibration:** top-label expected calibration error (ECE) with 15 equal-frequency bins, plus classwise ECE for multiclass. Report the binning rule and raw probabilities. Also report Brier score as a proper-score cross-check. Do not interpret ECE alone as a calibrated-probability guarantee.
- **Dataset-level aggregation:** report mean rank and a critical-difference diagram; report TabArena-style Elo computed from binary ROC-AUC and multiclass log-loss; report win/tie/loss with a fixed tie tolerance declared before the run. Also report mean normalized score (MNS): binary (2,mathrm{AUC}-1); multiclass (1-mathrm{NLL}_{model}/mathrm{NLL}_{train prior}), where the prior is estimated from the outer-training fold. Do not clip negative MNS values. Average first over folds, then equally over unique source datasets.
- **Cost:** fit time, total HPO time, refit time, prediction time, and peak GPU memory. Measure inference latency for batch size 1 and a fixed batch of 1,024 rows, with warm-up and GPU synchronization; report per-row median and p95. Report CPU thread count, device, and data preprocessing time so T4-only speedups are not implied by a CPU/GPU mismatch.

For binary classification, retain the original positive label and prevalence. For multiclass tasks, preserve all labels and compute macro metrics over all classes. If a metric is undefined because a test fold lacks a class, apply the same predeclared fold repair to every model or mark the metric unavailable for that fold; never collapse the task to binary.

### Statistical significance

- Treat the **unique source dataset** as the unit of generalization. For duplicate dataset views, average within a source cluster or report the views separately as a sensitivity check; never count the same underlying source twice in the main sample size.
- Run a Friedman omnibus test on per-dataset primary-score ranks across models. If significant at two-sided (alpha=0.05), show the Nemenyi all-pairs post-hoc critical-difference diagram.
- For the planned DendroGateNet-vs-baseline comparisons, run paired two-sided Wilcoxon signed-rank tests on per-dataset primary scores and apply Holm–Bonferroni across all named baselines. Report raw and adjusted (p)-values and effect sizes. Demšar recommends Friedman/post-hoc tests for multiple classifiers across datasets and Wilcoxon for paired model comparisons. [Demšar (2006)](https://jmlr.org/papers/v7/demsar06a.html); [Holm (1979)](https://www.ime.usp.br/~abe/lista/pdf4R8xPVzCnX.pdf)
- Give paired 95% bootstrap confidence intervals from 10,000 resamples of unique datasets (resample source clusters, preserving each method's paired result). For within-task metric uncertainty, additionally bootstrap paired test rows with stratification by class. Do not use fold-level (p)-values or treat test rows as independent evidence for cross-dataset superiority. TabArena also reports bootstrap intervals for its leaderboard. [TabArena evaluation](https://proceedings.neurips.cc/paper_files/paper/2025/file/1697e3fb412da11dc9488249f9e7bbc9-Paper-Datasets_and_Benchmarks_Track.pdf#page=6)

## 3. Mandatory baseline matrix

Run all general baselines on the same 26 primary tasks, same rows, and same outer splits. Use pinned official implementations and versions. GBDTs may run on Kaggle CPU with a fixed four-thread cap; use the two T4s for the neural models. This follows the practical division in prior tabular comparisons and avoids making a GPU-specific tree implementation an accidental confound. Record both hardware and wall-clock time. Use no model-specific row cap or test-time transduction.

| Baseline | Where required | Lightweight locked starting configuration |
| --- | --- | --- |
| **CatBoost** | All 26; G45 audit | CPU, iterations=1000, depth=6, learning_rate=0.05, l2_leaf_reg=3, task loss Logloss/MultiClass, early stopping patience 100. Pass categorical columns natively. |
| **LightGBM** | All 26; G45 audit | CPU, 4 threads, n_estimators=1000, num_leaves=31, learning_rate=0.05, min_child_samples=20, feature_fraction=0.9, bagging_fraction=0.9, early stopping 100. Use native categorical handling where valid; otherwise fit a train-only encoder. |
| **XGBoost** | All 26; G45 audit | CPU hist, 4 threads, n_estimators=1000, max_depth=6, learning_rate=0.05, subsample=0.8, colsample_bytree=0.8, min_child_weight=1, reg_lambda=1, early stopping 100. |
| **RealMLP** | All 26; G45 audit | Official RealMLP-TD classifier and preprocessing/default recipe, one estimator, fixed seed, 100-epoch ceiling and patience 10 if supported. Do not substitute a generic MLP. [NeurIPS 2024 paper](https://proceedings.neurips.cc/paper_files/paper/2024/file/2ee1c87245956e3eaa71aaba5f5753eb-Paper-Conference.pdf) |
| **TabM** | All 26; G45 audit | Official TabM, k=32, 3 blocks, width 512, dropout 0.1, AdamW learning rate 0.002 and weight decay 0.0003; batch size 256, 100-epoch ceiling, patience 10. Pin the official implementation because paper defaults/search spaces can change. [ICLR 2025 paper and code](https://proceedings.iclr.cc/paper_files/paper/2025/hash/c1ba41c694834aeef91ae161711d4939-Abstract-Conference.html) |
| **TabR** | All 26; G45 audit | Official inductive TabR implementation; fixed context m=96, batch size 256, maximum 50 epochs, patience 8. Use the official lightweight TabR-S only if the full model fails the pilot; label TabR-S separately and do not present it as full TabR. [ICLR 2024 paper](https://proceedings.iclr.cc/paper_files/paper/2024/file/4ef594af0d9a519db8fb292452c461fa-Paper-Conference.pdf) |
| **ModernNCA** | All 26; default and matched 20-trial tracks | Official implementation with stochastic-neighbor sampling; at most 2 residual/MLP blocks, candidate-sampling rate in the paper's search range, batch size 256, 100-epoch ceiling, patience 10. Do not use transductive test neighbors. [ICLR 2025 paper](https://proceedings.iclr.cc/paper_files/paper/2025/file/ecd294194d5155432aab533f7ce0f6fe-Paper-Conference.pdf) |
| **TabPFN v2** | All 26 TabArena-compatible classification tasks; other tasks only when eligibility holds | Official pretrained v2 checkpoint and official default ensemble settings; no HPO. Verify the outer-training fold remains <=10,000 rows, <=500 features, and <=10 classes. Log fit/context-preparation and inference time separately. [Nature paper](https://www.nature.com/articles/s41586-024-08328-6) |
| **DNOF** | Only on the predeclared HDLSS supplement | Official implementation and the exact 32 HDLSS datasets in its appendix: 31 d>n tasks plus the reported high-dimensional CNAE-9 task. Use 10 trees, tree height 3, feature-selection ratio 0.8, and gating noise 0.1 as the locked lightweight setting; run the same folds for every comparator. Do not use it to rank models on low-dimensional TabArena tasks. [DNOF, arXiv:2612.14618](https://arxiv.org/abs/2612.14618) |

**Matched search space:** The 20-trial track includes each method's locked default plus 19 random draws from its published search space. Use the authors' spaces for RealMLP, TabM, TabR, and ModernNCA, and compact, predeclared ranges for the GBDTs: CatBoost depth {4,6,8}, learning rate [0.02,0.15], L2 leaf penalty [1,10]; LightGBM leaves {15,31,63}, minimum leaf rows {10,20,50}, learning rate [0.02,0.15]; XGBoost depth [3,8], minimum child weight [0.5,10], learning rate [0.02,0.15], and row/column subsample [0.7,1]. Use log-uniform sampling for positive scale parameters and uniform sampling for bounded rates. Use the same trial count, validation rows, stopping policy, and selection metric for every tuned model. Report TabPFNv2 separately as default-only.

The project already includes RandomForest and HistGBDT in its Kaggle run; retain both as inexpensive historical controls, but they do not replace the required baselines above.

## 4. Paper positioning and go/no-go bars

These thresholds are internal go/no-go rules for choosing a paper story, not a guarantee of acceptance at ICML/NeurIPS/ICLR. Any claim must survive corrected inference and be scoped to the evaluated data regime.

### Angle A — Unified neuro-geometric tabular architecture

**Claim:** a single architecture combines sparse gates, learned feature geometry, conjunctions, and ensemble diversity and is competitive on ordinary IID tabular tasks.

**Minimum bar:** on the TabArena-26 primary suite, compare against CatBoost, LightGBM, XGBoost, RealMLP, TabM, TabR, and ModernNCA with both default and matched-HPO tracks. Require (i) MNS improvement of at least 0.02 over the strongest individual baseline, (ii) the paired 95% CI for that improvement excludes zero, (iii) Holm-adjusted p<0.05, (iv) wins on at least 60% of unique source-dataset clusters, and (v) no material calibration or latency regression hidden by accuracy alone. The complete Grinsztajn classification audit is the independent fixed-default check; require the effect to have the same direction and no material regression there. Include component ablations on the primary folds.

**Pivot:** if the result is statistical parity within +/-0.01 MNS and no distinct cost advantage, do not sell a new general architecture. Pivot to the sharply identified regime in Angle B. If performance is non-inferior and at least 25% cheaper in measured inference latency or feature/compute use, pivot to Angle C.

### Angle B — Diagnose and solve one tree-versus-neural regime

**Claim:** choose one mechanism before the confirmatory run, such as conditional distractor suppression in HDLSS data, high-order conjunctions, or monotone-transform robustness. Do not bundle conjunctions, HDLSS, invariance, and streaming into one paper without separate hypotheses and datasets.

**Minimum bar:** predefine the regime using data properties or a generative mechanism before results; include at least 10 independently seeded controlled generators and the full relevant public real-data slice (for HDLSS, the published DNOF 32-task suite). Compare DendroGateNet against DNOF, the GBDTs, TabM, RealMLP, and the strongest retrieval baseline on identical splits. Require an adjusted paired result whose 95% CI excludes zero, wins on at least 60% of unique real task clusters, and an ablation that removes most of the gain when the hypothesized component is disabled. A synthetic-only advantage is not enough.

**Pivot:** if the mechanism appears only on hand-designed synthetic tasks, or the real-regime interaction vanishes after Holm correction, return to the general benchmark result without a mechanism claim. If the real data show consistent regime-specific advantage but no broad gain, keep Angle B and narrow the paper to that regime.

### Angle C — Cost-aware and adaptive decision-making

**Claim:** LCA, proofreading, rational inattention, or adaptive feature gating improves the decision available under a real feature-acquisition or inference-compute budget.

**Minimum bar:** define feature costs or per-example compute budgets before evaluation; test at least three budget levels on at least five real datasets plus controlled cases; log actual accessed features, model steps/FLOPs, wall-clock latency, accuracy, log-loss, and risk-coverage. Plot the Pareto frontier. Require either at least 25% lower measured cost at accuracy within 1 percentage point of the best fixed model, or a statistically supported accuracy gain at the same cost. Compare against budget-matched early exit and feature-selection baselines.

**Pivot:** if reported savings are only theoretical FLOPs and do not reduce measured latency/feature acquisition, or utility gains depend on test-tuned thresholds, do not claim cost-aware decision-making. Return to Angle A or B.

## 5. Compute plan: 18–25 T4-session hours

The current Kaggle v0.2.1 run is a **pilot only**: 23 classification task variants, 3-fold CV, a 20,000-row cap, one configuration per model, and accuracy-only reporting. It records DendroGateNet at -1.96 accuracy points versus CatBoost on average, and behind LightGBM/XGBoost as well. Its own diagnosis flags binary dummy expansion through PLE, lost missingness flags, and an unstratified early-stopping split. Those results are useful for debugging and task scheduling; they do not establish superiority or full-data performance. [Current run record](../results/kaggle_v021_grinsztajn_23.md)

| Stage | Budget | Work and exit criterion |
| --- | ---: | --- |
| 1. Freeze protocol | 0.75–1.0 h | Write the immutable dataset/task manifest, OpenML versions, hashes, class counts, fold IDs, seeds, primary metric, search spaces, and model/version pins. Confirm the 26-task list and 23-task G45 audit list before looking at scores. |
| 2. Repair and smoke-check the candidate | 1.5–2.0 h | Before the publication run, fix and document the three v0.2.1 issues identified in the run record: retain missingness indicators before imputation, keep binary/categorical channels out of continuous PLE expansion, and stratify inner validation. Verify multiclass output dimensions, class ordering, probabilities, and loss on a few locked folds. Keep v0.2.1 immutable as the historical pilot. |
| 3. Blind runtime pilot | 1.0–1.5 h | Use four tasks chosen only by metadata to cover binary, multiclass, categorical-heavy, and near-10k-row cases. Run default fits and the first three pre-generated trials for each model. Estimate complete wall time from measured per-model costs, without opening outer-test scores. The pilot can change only the predeclared uniform trial budget or hardware schedule, never task inclusion or model-specific trial counts. |
| 4. Primary matched benchmark | 10–14 h | Run all 26 TabArena classification tasks, three official outer folds, all rows, all required general baselines, and 20 configurations per tunable model. Use one fixed inner validation partition per outer fold; refit the selected configuration on all outer-training rows. TabPFN v2 uses official defaults. Save per-fold probabilities and logs as each job completes. |
| 5. External Grinsztajn audit | 1.5–2.0 h | Run the full 23 classification task variants from OpenML suites 334 and 337 with full rows/original classes and the same default configurations and 3-fold paired splits. This is a secondary fixed-config check; cluster duplicate raw sources in the analysis. Do not reuse the current 20k-capped scores as final results. |
| 6. HDLSS DNOF supplement | 1.5–2.0 h | Run DNOF and the candidate plus CatBoost, LightGBM, XGBoost, RealMLP, TabM, and TabR/ModernNCA on the published DNOF 32-task set with identical 3-fold splits and locked default settings. Label this default-only regime supplement; a DNOF superiority claim requires a later matched-HPO run on the same entire task set. |
| 7. Analysis and artifact audit | 1.5–2.5 h | Produce metrics, MNS/Elo/ranks, critical-difference plot, corrected tests, paired CIs, win/loss, calibration, and latency tables from saved predictions. Verify each task/model/fold is present, no capped rows were used, no outer-test tuning occurred, and the saved task/split hashes match the manifest. Record actual Kaggle runtime and hardware. |

If the blind pilot projects the primary run above 14 hours, resume the identical frozen run in the next weekly Kaggle allocation; do not drop expensive datasets or methods. If a uniform reduction from 20 trials is necessary to fit one allocation, make and log that decision before opening test scores, and apply the same count to every tunable model. A partial suite is not presented as a complete benchmark.

### Reproducible artifact contents

The publication package should contain:

- Exact OpenML task IDs, dataset versions, raw-data hashes, class counts, task types, feature metadata, and exclusion log (ideally empty).
- Fold indices and HPO validation indices for every task; seeds and sampler seed.
- Pinned source commit/version for the candidate and each baseline, Kaggle image/library versions, T4 model, CPU thread counts, and elapsed time.
- Every HPO configuration and inner-validation score, selected configuration, refit checkpoint, and untouched outer-fold class-probability predictions.
- Fold-level and dataset-aggregated metric tables; calibrated and uncalibrated predictions if calibration is evaluated; timing/memory records.
- One command or notebook entry point that rebuilds tables and figures from saved predictions without retraining.

## References

- Grinsztajn, Oyallon, and Varoquaux. [Why do tree-based models still outperform deep learning on typical tabular data? NeurIPS 2022](https://proceedings.neurips.cc/paper_files/paper/2022/file/0378c7692da36807bdec87ab043cdadc-Paper-Datasets_and_Benchmarks.pdf).
- Bischl et al. [OpenML Benchmarking Suites](https://arxiv.org/abs/1708.03731); [OpenML-CC18 documentation](https://docs.openml.org/benchmark/).
- Ye et al. [A Closer Look at Deep Learning Methods on Tabular Datasets / TALENT](https://arxiv.org/abs/2407.00956); [official TALENT repository](https://github.com/LAMDA-Tabular/TALENT).
- Erickson et al. [TabArena: A Living Benchmark for Machine Learning on Tabular Data, NeurIPS 2025](https://proceedings.neurips.cc/paper_files/paper/2025/file/1697e3fb412da11dc9488249f9e7bbc9-Paper-Datasets_and_Benchmarks_Track.pdf).
- Hollmann et al. [Accurate predictions on small data with a tabular foundation model, Nature 2025](https://www.nature.com/articles/s41586-024-08328-6).
- Gorishniy et al. [TabM, ICLR 2025](https://proceedings.iclr.cc/paper_files/paper/2025/file/c1ba41c694834aeef91ae161711d4939-Paper-Conference.pdf); Gorishniy et al. [TabR, ICLR 2024](https://proceedings.iclr.cc/paper_files/paper/2024/file/4ef594af0d9a519db8fb292452c461fa-Paper-Conference.pdf).
- Holzmüller et al. [Better by Default / RealMLP, NeurIPS 2024](https://proceedings.neurips.cc/paper_files/paper/2024/file/2ee1c87245956e3eaa71aaba5f5753eb-Paper-Conference.pdf).
- Ye, Yin, Zhan, and Chao. [ModernNCA, ICLR 2025](https://proceedings.iclr.cc/paper_files/paper/2025/file/ecd294194d5155432aab533f7ce0f6fe-Paper-Conference.pdf).
- Lin et al. [DNOF: Diverse Neural Oblique Forest for High Dimensional, Low Sample Size Tabular Learning](https://arxiv.org/abs/2612.14618), arXiv 2612.14618, posted 2026-12-09; the paper reports acceptance to AAAI 2027.
- Demšar. [Statistical Comparisons of Classifiers over Multiple Data Sets](https://jmlr.org/papers/v7/demsar06a.html), JMLR 2006. Holm. [A Simple Sequentially Rejective Multiple Test Procedure](https://www.ime.usp.br/~abe/lista/pdf4R8xPVzCnX.pdf), 1979.
