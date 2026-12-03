# Adaptive Neural Transformations for Self-Supervised Time-Series Anomaly Detection Using NeuTraL-AD

**M.Tech Major Project Final Technical Report**  
**Candidate:** A. Subash (`25ECM1R10`)  
**Under the Guidance of:** G. Srinivas Sagar, Assistant Professor  
**Department:** Department of Electronics and Communication Engineering, RGUKT Basar  
**Academic Year:** 2026–2027  
**Repository:** https://github.com/Subash1607/SSLADWNT

---

## Abstract

Self-supervised anomaly detection via Neural Transformation Learning (NeuTraL-AD) learns a fixed set of $K$ neural transformations jointly with an encoder under Deterministic Contrastive Loss (DCL). However, assigning equal weight ($1/K$) to all $K$ transformations treats informative and uninformative transformations identically. Across the 6-class NATOPS multivariate time-series benchmark, per-transformation AUROC exhibits a mean within-class standard deviation of $0.083$ (spanning $0.63$ to $0.92$ on Class 1), demonstrating substantial transformation heterogeneity.

This thesis investigates adaptive transformation weighting and pruning for NeuTraL-AD through two iterative designs:
1. **v1 — Learnable `TransformationScorer` (`adapt_mode='learned'`):** A differentiable bilinear-interaction MLP predicting per-sample Softmax weights trained jointly with DCL. Empirical and mathematical analysis revealed an intrinsic sign error in the objective ($\partial \mathcal{L}/\partial w_k \propto \ell_k > 0$), causing gradient descent to downweight high-divergence transformations and underperform the baseline ($0.9439$ vs. $0.9465$ AUROC on Seed 41).
2. **v2 — Adaptive Reliability Weighting (`ARW`, `adapt_mode='reliability'`):** A parameter-free, label-free extension (`ReliabilityTracker` + `AdaptiveDCL`) that detaches weights from the contrastive gradient and estimates per-transformation reliability from an exponential moving average of normal-training-data coefficient of variation ($\text{std}_k / |\text{mean}_k|$), with $K$-scaled weighting that preserves exact equivalence to the baseline when uniform.

Under a corrected strict final-epoch evaluation protocol (removing test-set epoch selection present in the original codebase) across 3 random seeds ($41, 42, 43$) and all 6 NATOPS classes ($18$ class$\times$seed pairs), **ARW (`cv`, $\tau_w=1.0$, floor $0.05$) achieves $0.9474 \pm 0.0542$ AUROC and $0.9891 \pm 0.0111$ AP versus $0.9457 \pm 0.0545$ AUROC and $0.9886 \pm 0.0113$ AP for the uniform baseline**, outperforming the baseline at every seed ($+0.19, +0.20, +0.15$ pt; improved on $10/18$ pairs, Wilcoxon $p=0.187$ for AUROC and $p=0.088$ for AP). Transformation pruning shows that keeping $m=8$ of $11$ transformations ($27\%$ reduction) preserves full accuracy ($0.9486$ vs. $0.9484$ AUROC). Diagnostic correlation analysis (Spearman $\rho = +0.15$ between reliability weight and realized per-transformation AUROC) explains why gains are modest and why sharpening ($\tau_w = 0.25$) degrades accuracy by $6$ points, motivating future disagreement-based priors.

---

## Chapter 1: Introduction

### 1.1 Background & Motivation
Multivariate time-series anomaly detection (TSAD) monitors multi-channel telemetry such as aircraft handling gestures, turbine sensors, and medical signals. Because abnormal trajectories are rare and diverse, supervised learning fails on unseen anomaly modes. Self-supervised learning (SSL) trains solely on normal samples using transformation-based pretext tasks.

### 1.2 Base Framework: NeuTraL-AD
NeuTraL-AD (Qiu et al., ICML 2021/2022) replaces domain-specific handcrafted augmentations with $K$ learned residual neural transformations $T_1, \dots, T_K$ and trains an encoder jointly with Deterministic Contrastive Loss (DCL). Every transformation's contrastive divergence $\ell_k$ is summed equally in both training loss and anomaly scoring:
$$\mathcal{S}(x) = \sum_{k=1}^{K} \ell_k(x)$$

### 1.3 Problem Statement & Contributions
Not all learned transformations contribute equally. On NATOPS ($K=11$), individual transformation AUROC varies widely (standard deviation $0.083$ across transformations; $0.63\text{--}0.92$ on Class 1), and keeping the single oracle-best transformation achieves $0.9481$ AUROC versus $0.9484$ for all $11$.

**Contributions of this project:**
1. **Reproducibility & Protocol Audit:** Reproduced the 6-class NATOPS baseline (`BASELINE.md`), resolved NumPy/trainer bugs, and identified/fixed a test-set epoch-selection protocol leak in the original harness (`experiments/run_experiment.py`).
2. **Failure-Mode Discovery in Learnable Weighting (v1):** Implemented `TransformationScorer` (`models/AdaptiveModule.py`) and proved why directly optimizing $L = \sum_k w_k \ell_k$ exhibits a gradient sign error.
3. **Adaptive Reliability Weighting (v2, ARW):** Designed and implemented `ReliabilityTracker` and `AdaptiveDCL` (`models/Losses.py`) using detached, scale-free EMA statistics (`cv = std / |mean|`), temperature scaling, weight flooring, and warm-up.
4. **Statistical & Ablation Evaluation:** Conducted 3-seed paired evaluation with Wilcoxon signed-rank tests (`experiments/aggregate.py`), $\tau_w$ sharpening ablations, transformation pruning ($m=1\dots 11$), and proxy-utility correlation diagnostics (`docs/IMPROVEMENTS.md`).

---

## Chapter 2: Literature Review

- **One-Class & Hypersphere Methods:** OC-SVM (Schölkopf et al., 2001) and Deep SVDD (Ruff et al., ICML 2018) bound normal embeddings in a hypersphere, risking representation collapse without careful regularization.
- **Handcrafted Transformation SSL:** Geometric AD (Golan & El-Yaniv, 2018; GOAD) relies on image rotations/flips unsuitable for continuous multivariate sensor trajectories.
- **Neural Transformation Learning (NeuTraL-AD):** Learns $K$ data-adaptive transformations end-to-end with DCL, avoiding large negative-sampling batches. However, fixed-$K$ uniform aggregation remains an open limitation addressed in this work.

---

## Chapter 3: Methodology — From v1 Scorer to v2 Adaptive Reliability Weighting

### 3.1 v1 Attempt & Mathematical Sign Error (`TransformationScorer`)
In v1 (`models/AdaptiveModule.py`), `TransformationScorer` concatenates anchor and transformed embeddings $[z_0 \parallel z_k \parallel (z_0 \odot z_k)] \in \mathbb{R}^{3 d_z}$ ($192$-d for $d_z=64$), passes them through `Linear(192→32) → LayerNorm → GELU → Linear(32→1)`, and applies Softmax to yield $w_k$. When trained by minimizing $\mathcal{L} = \sum_k w_k \ell_k$:
$$\frac{\partial \mathcal{L}}{\partial w_k} \propto \ell_k > 0$$
Gradient descent strictly **decreases** the weight of high-divergence transformations and shifts probability mass onto transformations closest to the identity map. Empirically, learned weights stayed near uniform ($H \approx 2.32$ out of $\ln 11 = 2.398$) and underperformed the baseline ($0.9439$ vs. $0.9465$ AUROC, $-0.0026$). Adding distillation/entropy regularizers does not remove the underlying objective sign issue.

### 3.2 v2 Proposed Method: Adaptive Reliability Weighting (ARW)
ARW (`ReliabilityTracker` + `AdaptiveDCL`) resolves this with two structural principles:

1. **Detached Weights:** Weights are detached from the contrastive objective (`learned.detach()` / buffer statistics), preventing DCL from collapsing weights onto trivial transformations.
2. **Label-Free Normal-Data Reliability Prior:** During training on normal batches only, `ReliabilityTracker` maintains exponential moving averages (momentum $0.9$) of the first and second moments of per-transformation DCL divergence $\ell_k$:
   $$\text{mean}_k, \text{sq\_mean}_k \leftarrow \text{EMA}(\ell_k, \ell_k^2), \qquad \text{std}_k = \sqrt{\max(\text{sq\_mean}_k - \text{mean}_k^2, 10^{-8})}$$
   Using the scale-free **coefficient of variation (`cv`, default)**:
   $$\text{stat}_k = \frac{\text{std}_k}{|\text{mean}_k|}$$
   Normalized weights with temperature $\tau_w$ and floor $f = 0.05$:
   $$w_k^{\text{raw}} = \frac{\text{stat}_k^{1/\tau_w}}{\sum_{j=1}^K \text{stat}_j^{1/\tau_w}}, \qquad w_k = (1 - f) w_k^{\text{raw}} + \frac{f}{K}$$
   *Justification of `cv`:* A transformation whose divergence is large but constant on normal data shifts all anomaly scores by a constant bias and adds zero discriminative signal. High `std / |mean|` indicates sample-dependent structural sensitivity normalized for output scale.

3. **Zero-Regression Baseline Equivalence & Warm-Up:**
   $$\mathcal{S}_{\text{ARW}}(x) = K \sum_{k=1}^K w_k \ell_k(x)$$
   During warm-up (`warmup_epochs = 5`), uniform weights $w_k = 1/K$ are used while EMA statistics accumulate, yielding exact mathematical equality to original DCL (verified in `test_adaptive_v2.py` to $<10^{-6}$).

4. **Top-$m$ Transformation Pruning & Diversity Helper:**
   `select_top_transformations` and `AdaptiveDCL.anomaly_score(..., keep=order[:m])` restrict inference scoring to the $m$ highest-reliability transformations while renormalizing weights over the kept subset.

---

## Chapter 4: Implementation & Verification

### 4.1 Codebase Architecture
| Module / Script | Role |
| :--- | :--- |
| `models/AdaptiveModule.py` | `TransformationScorer` (v1), `ReliabilityTracker` (v2 ARW), `weights_entropy`, `view_diversity_penalty`, `select_top_transformations` |
| `models/Losses.py` | `DCL` (baseline) and `AdaptiveDCL` (`per_transform_loss`, `anomaly_score`, warm-up, detached weighting) + `build_loss()` |
| `models/NeutralAD.py` | `SeqNeutralAD` supporting `adapt_mode` (`reliability` / `learned`) and `forward_parts()` |
| `models/NeutralAD_trainer.py` | Epoch training loop, `weight_history`, `detect_outliers(..., keep=...)`, `per_transform_scores()` |
| `experiments/run_experiment.py` | Strict final-epoch runner writing per-`(tag, class, seed)` JSON with pruning curve & per-transform AUROC |
| `experiments/aggregate.py` | Generates `runs.csv`, `summary.csv`, `comparison.json`, `report.md` with Wilcoxon signed-rank p-values |
| `colab/00_all_in_one.ipynb` | Resumable, Drive-backed end-to-end T4 GPU notebook (`01`–`05` modular notebooks also provided) |

### 4.2 Automated Test Verification (All Passed Locally)
- `test_adaptive_v2.py`: **13 / 13 tests PASS** (uniform-weight equivalence to DCL loss/eval, gradient detachment from contrastive loss, distillation gradient check, `cv` vs `std` behavior, end-to-end NATOPS training + pruning path).
- `colab_sanity_check.py`: **9 / 9 checks PASS** (config loading, shapes, Softmax sum, baseline equivalence, gradient flow, mini loops).
- `test_transformation_scorer.py`: **3 / 3 suites PASS** ($K \in \{5, 11, 15\}$ and integration).
- `test_pipeline_integration.py`: **PASS** (baseline, adaptive, and gradient verification on NATOPS Class 0).

---

## Chapter 5: Experimental Results & Scientific Analysis

### 5.1 Experimental Setup & Protocol Correction
- **Dataset:** NATOPS (`DATA/natops/`): $180$ train + $180$ test sequences, $24$ channels, $51$ timesteps, $6$ classes ($30$ train samples/class in One-vs-Rest).
- **Hyperparameters:** $K=11$, `mul` transformations ($5$ layers), 6-layer `SeqEncoder` ($d_z=64$), Adam (`lr=1e-3`, `l2=1e-5`), `loss_temp=0.1`, $100$ epochs.
- **Protocol Correction:** The original repo (`Launch_Exps.py`) evaluates every epoch on the test set (`load_data` sets `val = test`) and reports the metrics from the best training-loss epoch while retaining final-epoch weights. Switching to `--eval-every 0` (strict final-epoch evaluation, no test-set epoch selection) eliminates selection bias and accelerates training $5.3\times$ ($0.7\text{ s}$ vs. $3.7\text{ s}$ per epoch).

### 5.2 Overall & Per-Class Comparison (Strict Final-Epoch Protocol, 3 Seeds: 41/42/43)

| Method | Seeds | AUROC | AP | F1 |
| :--- | :---: | :---: | :---: | :---: |
| Baseline (Uniform $K=11$) | 3 | $0.9457 \pm 0.0545$ | $0.9886 \pm 0.0113$ | $\mathbf{0.9548 \pm 0.0400}$ |
| **ARW (`cv`, $\tau_w=1.0$, floor $0.05$)** | **3** | **$\mathbf{0.9474 \pm 0.0542}$** | **$\mathbf{0.9891 \pm 0.0111}$** | $0.9530 \pm 0.0417$ |
| ARW (`std`, $\tau_w=1.0$, floor $0.05$) | 1 (s41) | $0.9471 \pm 0.0571$ | $0.9892 \pm 0.0115$ | $0.9544 \pm 0.0470$ |
| v1 Learnable Scorer (`learned`) | 1 (s41) | $0.9439 \pm 0.0565$ | $0.9883 \pm 0.0119$ | $0.9511 \pm 0.0414$ |

Per-seed mean AUROC: Baseline $= 0.9465 / 0.9427 / 0.9478$ vs. ARW `cv` $= 0.9484 / 0.9447 / 0.9493$ (ARW ahead at all 3 seeds by $+0.19, +0.20, +0.15$ pt).

**Per-Class AUROC (3-Seed Mean):**

| Class | 1 | 2 | 3 | 4 | 5 | 6 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Baseline | $0.9275$ | $0.8612$ | $0.8954$ | $1.0000$ | $0.9970$ | $0.9929$ |
| ARW `cv` | $0.9207$ | **$0.8644$** | **$0.9024$** | $0.9999$ | **$0.9999$** | **$0.9973$** |
| $\Delta$ | $-0.0068$ | $+0.0032$ | $+0.0070$ | $-0.0001$ | $+0.0029$ | $+0.0044$ |

*(Figure: `docs/figures/fig1_per_class_auroc_3seed.png`, `docs/figures/fig3_method_comparison.png`)*

### 5.3 Paired Statistical Significance (Wilcoxon Signed-Rank, $n=18$ pairs)
- **AUROC:** $\Delta = +0.0018$, improved in $10/18$ pairs, $p = 0.187$ (not statistically significant at $\alpha=0.05$).
- **AP:** $\Delta = +0.0005$, improved in $10/18$ pairs, $p = 0.088$.
- **F1:** $\Delta = -0.0019$, improved in $3/18$ pairs, $p = 0.227$.

### 5.4 Transformation Pruning & $\tau_w$ Sharpening Ablations
- **Pruning ($m = 1 \dots 11$, Seed 41):** `m = 8` achieves **$0.9486$** AUROC versus **$0.9484$** at $m=11$ ($\approx 27\%$ fewer transformations at scoring time without accuracy loss; `docs/figures/fig2_pruning_curve.png`).
- **Sharpening Ablation (Classes 2–3, Seed 41):** $\tau_w = 1.0 \to 0.8861$ (Eff. $K=11$); $\tau_w = 0.5 \to 0.8763$ (Eff. $K=3$); $\tau_w = 0.25 \to 0.8148$ (Eff. $K=1$, $-6$ pt collapse; `docs/figures/fig4_tau_sharpening_ablation.png`).
- **Root-Cause Diagnostic:** Spearman rank correlation between learned/ARW weights and realized per-transformation AUROC is weak ($+0.15$ for ARW `cv`, $+0.07$ for v1 `learned`, $-0.06$ for ARW `std`), proving that single-transformation normal-data divergence statistics alone cannot reliably identify the oracle-best transformation.

---

## Chapter 6: Threats to Validity, Conclusion & Future Scope

### 6.1 Threats to Validity
1. Inherited `load_data` sets `validation = test`; addressed by enforcing the strict final-epoch protocol (`--eval-every 0`).
2. Seed variance on challenging classes (Classes 2–3) is $1\text{--}3$ pt, exceeding the $0.18$ pt effect size.
3. Results are evaluated on NATOPS ($30$ normal training sequences per class); multi-dataset validation remains future work.

### 6.2 Conclusion & Future Work
We demonstrated that fixed-$K$ NeuTraL-AD relies on heterogeneous transformations ($0.63\text{--}0.92$ AUROC range), identified and proved why naive end-to-end learnable weighting (v1) suffers from a gradient sign defect, and introduced Adaptive Reliability Weighting (v2 ARW) which matches or slightly edges the baseline across all 3 seeds ($+0.18$ pt AUROC, $10/18$ pairs) with exact baseline safety and $27\%$ pruning tolerance ($m=8/11$).

**Future Work:** Replace magnitude-based normal-data priors with **inter-transformation consensus disagreement** weighting (transformations that disagree with consensus carry unique structural information without requiring anomaly labels), and scale multi-seed runs across `epilepsy`, `arabic_digits`, and `racket_sports`.
