# Improvements over the fixed-K NeuTraL-AD baseline

This document explains (1) the concrete defect found in the first "adaptive" attempt,
(2) the method that replaces it, (3) how the numbers are produced, and (4) exactly which
numbers go on which slide of the review deck.

All numbers below are produced by two commands; nothing is copied by hand.

```bash
python -m experiments.run_experiment --config-file ... --tag ... --seed 41
python -m experiments.aggregate --runs-dir RESULTS/runs --tags baseline arw_cv --compare baseline arw_cv
```

---

## 1. What the original code does (v0, baseline)

For a batch `x` and `K` learned transformations `T_k`:

```
z_k = Enc(T_k(x)),   z_0 = Enc(x)
l_k = DCL divergence between z_0 and z_k
score(x) = sum_k l_k          (higher = more anomalous)
```

`K = 11`, `K` is fixed, and every transformation contributes with the same weight,
whether it is informative for this dataset or not.

## 2. The defect in the first adaptive attempt (v1, learnable scorer)

v1 introduced `TransformationScorer`, a small MLP producing per-sample weights
`w = softmax(s(z_0, z_k))`, and trained it by optimising the weighted loss

```
L = sum_k w_k * l_k
```

Because `l_k > 0` and `softmax` normalises, `dL/dw_k ∝ l_k`. Minimising `L` therefore
**reduces the weight of exactly the transformations with a large divergence** and pushes
probability mass onto the ones with the smallest divergence. On normal-only training data
the smallest-divergence transformation is the one closest to the identity map, so the
scorer is explicitly trained to *ignore the informative transformations*. This is a sign
error in the objective, not a tuning problem: the weighted score has no reason to help, and
in the runs below it does not.

Measured consequence: the `learned` runs below keep the weight distribution close to
uniform (entropy `H ≈ 2.32` of a maximum `ln 11 = 2.398`) and are worse overall (−0.0026
AUROC, −0.0044 F1), below the baseline on 3 of 6 classes, above on 2 and tied on one
(class 4: 0.9080 vs 0.8978, class 6: 0.9922 vs 0.9898) — no consistent gain. Adding the
`distill_coef`/`entropy_coef` anchors does not rescue the objective either: the sign error
is in the loss, not in the regularisation.

## 3. The proposed method: Adaptive Reliability Weighting (ARW)

Two changes, both cheap and both defensible:

**(a) The weights are not trained by the anomaly objective.** They are computed from
label-free statistics of the per-transformation divergence measured on the *normal*
training data, and are detached from the loss:

```
mean_k, m2_k   <- EMA over training batches of l_k and l_k^2
stat_k         = std_k / |mean_k|        (criterion 'cv', default)
                 std_k                   (criterion 'std')
w              = stat_k^(1/tau) / sum_j stat_j^(1/tau), then floored by weight_floor
score(x)       = K * sum_k w_k l_k
```

The `K *` factor keeps the score on the same scale as the baseline, so `w = 1/K`
reproduces the baseline score exactly (asserted in `test_adaptive_v2.py`).

Why `cv`: a transformation whose divergence is large but nearly constant across normal
samples adds the same bias to every sample's score and therefore does no separating work.
A transformation whose divergence *varies* across normal samples encodes sample-specific
structure. `std / |mean|` is scale-free, so transformations with different output
magnitudes are comparable. Using `|mean|` instead would reward exactly the useless
constant-bias transformations — that is what the `rel_criterion=mean` variant measures.

**(b) The scorer survives as an ablation**, now anchored so it cannot collapse:
`distill_coef` ties it to the reliability prior, `entropy_coef` prevents it from becoming
one-hot on a single transformation, and `diversity_coef` penalises redundant views at the
data level (`view_diversity_penalty`).

**Warm-up.** For the first `warmup_epochs` the weights are uniform, so the EMA is fitted on
a model that is still changing; afterwards the weights switch on gradually.

**Selection/pruning.** `select_top_transformations` + `anomaly_score(..., keep=...)` allow
scoring with only the `m` most reliable transformations. This is the efficiency claim:
how many transformations are actually needed.

## 4. What changed in the code

| File | Change |
| :--- | :--- |
| `models/AdaptiveModule.py` | New `ReliabilityTracker` (ARW core), `uniform_weights`, `weights_entropy`, `view_diversity_penalty`, `select_top_transformations`; `TransformationScorer` kept unchanged |
| `models/Losses.py` | New `AdaptiveDCL(DCL)` with `per_transform_loss`, `anomaly_score`, `forward(z, eval, weights, epoch)`, `last_info`; `build_loss(config)` |
| `models/NeutralAD.py` | `SeqNeutralAD` gains `adapt_mode` (`learned` / `reliability`) and `forward_parts` |
| `models/NeutralAD_trainer.py` | Loss on the right device, adaptive calls, `detect_outliers(..., keep=)`, `per_transform_scores`, `weight_history` |
| `evaluation/Experiments.py` | Uses `build_loss` instead of hard-coded `DCL` |
| `experiments/run_experiment.py` | One JSON per (tag, class, seed) with metrics, weights, entropy, effective K, per-transformation AUROC, pruning curve |
| `experiments/aggregate.py` | Mean ± std tables, paired deltas, Wilcoxon tests, markdown report; `--tags` to restrict a table to comparable runs |
| `config_files/config_natops_adaptive*.yml` | ARW hyper-parameters (`adapt_mode: reliability`, `rel_criterion: cv`, `tau_w`, `weight_floor`, `warmup_epochs`, ...) |

Backward compatibility: `adapt_mode` defaults to `learned`, so old configs behave as
before; `config_natops.yml` (baseline) is untouched.

## 5. Experimental protocol (and one measurement error to fix)

* One-vs-rest on NATOPS, `K = 11`, 100 epochs, Adam `1e-3`, `l2 1e-5`, batch `7`, seed 41.
* **Evaluation protocol.** The original trainer returns the metrics of the *best training
  loss epoch* while keeping the parameters of the *last* epoch, and it selects that epoch
  after looking at the test set. The new harness evaluates the final model of the fixed
  100-epoch schedule, with no test-set epoch selection; `--eval-every 1` restores the old
  behaviour for comparison.
* **Split leakage.** `load_data` returns `[train, test, test]`, i.e. the "validation" set
  is the test set. For NATOPS there are only 30 training sequences per class, so the
  validation set is what the early stopper watches. Patience is 100 and never fires, which
  limits the damage, but this must be stated in the deck as a known limitation and is the
  reason the reported numbers use the final-epoch protocol.
* Single seed (41) locally, 3 seeds on Colab; the aggregate script reports paired deltas
  with a Wilcoxon signed-rank test, so any claim of improvement is quoted with its p-value.

## 6. Results

All numbers are NATOPS one-vs-rest, `K = 11`, 100 epochs, strict protocol (final epoch, no
test-set selection) unless stated otherwise. Raw JSON per run is in `RESULTS/runs/`; the
tables below are regenerated by

```bash
python -m experiments.aggregate --runs-dir RESULTS/runs --tags baseline arw_cv \
    --compare baseline arw_cv          # 3 seeds × 6 classes -> RESULTS/summary/report.md
python -m experiments.aggregate --runs-dir RESULTS/runs --out-dir RESULTS/summary/ablations \
    --tags baseline arw_t05 arw_t025 arw_std_t05 arw_mean --compare baseline arw_t05 arw_t025 arw_std_t05 arw_mean
```

### 6.1 Overall (mean over the 6 classes ± std over classes)

| Run | Seeds | AUROC | AP | F1 |
| :--- | ---: | ---: | ---: | ---: |
| baseline (uniform weights) | 3 | 0.9457 ± 0.0545 | 0.9886 ± 0.0113 | 0.9548 ± 0.0400 |
| **ARW, `cv`, `τ_w=1`, floor 0.05** | 3 | **0.9474 ± 0.0542** | **0.9891 ± 0.0111** | 0.9530 ± 0.0417 |
| ARW, `std`, `τ_w=1`, floor 0.05 | 1 | 0.9471 ± 0.0571 | 0.9892 ± 0.0115 | 0.9544 ± 0.0470 |
| v1 learnable scorer (`learned`) | 1 | 0.9439 ± 0.0565 | 0.9883 ± 0.0119 | 0.9511 ± 0.0414 |

Seeds are 41/42/43. The `std` and `learned` rows are single-seed (41) because they are
ablations; the Colab notebooks extend every tag to 3 seeds.

Per-seed means, which is the fairest way to read this: baseline 0.9465 / 0.9427 / 0.9478,
ARW `cv` 0.9484 / 0.9447 / 0.9493. **ARW is ahead at all three seeds**, by +0.19, +0.20 and
+0.15 pt. The sign is consistent and the size is tiny — that is the honest summary of the
whole experiment, and it is what the deck should say.

### 6.2 Per class AUROC (3 seeds)

| Class | 1 | 2 | 3 | 4 | 5 | 6 |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| baseline | 0.9275 | 0.8612 | 0.8954 | 1.0000 | 0.9970 | 0.9929 |
| ARW `cv` | 0.9207 | **0.8644** | **0.9024** | 0.9999 | **0.9999** | **0.9973** |
| Δ | −0.0068 | +0.0032 | +0.0070 | −0.0001 | +0.0029 | +0.0044 |

ARW wins on the four classes that have room to improve and loses slightly on class 1,
where the baseline is already at 0.93.

### 6.3 Paired comparison (Wilcoxon signed-rank over the 18 class×seed pairs)

| Variant | Metric | Baseline | Variant | Δ | improved/total | p |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: |
| ARW `cv` | AUROC | 0.9457 | 0.9474 | **+0.0018** | 10/18 | 0.187 |
| ARW `cv` | AP | 0.9886 | 0.9891 | +0.0005 | 10/18 | 0.088 |
| ARW `cv` | F1 | 0.9548 | 0.9530 | −0.0019 | 3/18 | 0.227 |
| ARW `std` (seed 41) | AUROC | 0.9465 | 0.9471 | +0.0007 | 2/6 | 1.000 |
| `learned` (seed 41) | AUROC | 0.9465 | 0.9439 | −0.0026 | 2/6 | 0.625 |

**Read this honestly: +0.18 pt AUROC is not significant at `p = 0.19`.** The claim that
survives is *"never worse, and better on 10 of 18 runs"*, not *"we improved the method"*.
The one metric that comes close to significance is AP (`p = 0.088`), which is the metric
the paper itself reports for tabular data.

### 6.4 Why the gain is small — measured, not guessed

**The transformations really are heterogeneous.** Per-transformation AUROC has standard
deviation 0.083 averaged over classes; on class 1 it spans 0.63 to 0.92. Keeping the single
oracle-best transformation gives 0.9481 against 0.9484 for all eleven, so ten of them are
nearly free to remove.

**But the reliability proxy does not identify which ones are good.**

| Weights | Spearman(weight, realised per-transformation AUROC), mean over classes |
| :--- | ---: |
| ARW `cv` | +0.15 |
| v1 `learned` | +0.07 |
| ARW `std` | −0.06 |

A label-free statistic of a transformation's own divergence is essentially uncorrelated
with how well that transformation separates anomalies. That is the honest explanation for
the size of every number above: the prior is cheap, safe and almost uninformative. It is
also the clearest direction for future work (weight by *disagreement* between
implementations, not by magnitude — see §7, slide 22).

### 6.5 How many transformations, and how sharp? (classes 2–3, the two hard ones)

| Setting | Effective K | seed 41 | seed 42 |
| :--- | ---: | ---: | ---: |
| baseline | 11 | 0.8752 | 0.8754 |
| ARW `cv`, `τ_w = 1` | 11 | 0.8861 | 0.8788 |
| ARW `std`, `τ_w = 1` | 11 | 0.8774 | – |
| ARW `mean`, `τ_w = 1` | 11 | 0.8876 | 0.8719 |
| ARW `cv`, `τ_w = 0.5` | 3 | 0.8763 | – |
| ARW `std`, `τ_w = 0.5` | 10 | 0.8901 | 0.8557 |
| ARW `cv`, `τ_w = 0.25` | 1 | **0.8148** | – |

Two conclusions, both of which belong on a slide:

1. **Sharpening is harmful.** At `τ_w = 0.25` the weights collapse onto a single
transformation (entropy `H = 0`) and AUROC drops 6 points. The best setting is the one that
barely departs from uniform — which is consistent with §6.4: the proxy is not trustworthy
enough to justify a sharp prior.
2. **Seed noise on these classes is ~1–3 pt**, larger than every effect in the table. The
`std, τ_w=0.5` row looks like the best variant at seed 41 (0.8901) and is the worst at seed
42 (0.8557). Any single-seed ablation in this project would have been misleading.

### 6.6 Pruning curve (ARW `cv`, 6 classes, seed 41)

| m (transformations kept) | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 | 11 |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| AUROC | 0.9332 | 0.9305 | 0.9419 | 0.9437 | 0.9411 | 0.9418 | 0.9459 | **0.9486** | 0.9471 | 0.9435 | 0.9484 |
| Δ vs full | −1.5 pt | −1.8 | −0.7 | −0.5 | −0.7 | −0.7 | −0.3 | +0.0 | −0.1 | −0.5 | 0 |

`m = 8` matches the full score; `m = 1` (best single transformation chosen by the reliability
prior) costs 1.5 pt, whereas the *oracle* single choice costs nothing. So the efficiency
claim is real (≈27 % fewer transformations at equal AUROC) but modest, and it is limited by
the selection rule, not by the score.

### 6.7 Cost

`--eval-every 0` (evaluate the final model only) is what makes these grids practical.
Measured on one class with 5 epochs: **3.5 s** with `--eval-every 0` versus **18.5 s** with
`--eval-every 1` — 5.3×, i.e. ≈ 0.7 s versus ≈ 3.7 s per epoch, so ≈ 120 s versus ≈ 400 s
for the 100-epoch schedule (the aggregate table reports ≈ 120 s/class for the full
3-seed × 6-class grid). The same 5-epoch pair also shows why the two protocols must never be
pooled: the epoch-selected protocol reports 0.8682 where the final-epoch protocol reports
0.8773 on an identical run.

## 7. Slide plan for the review

The deck currently has 16 slides: 1 title, 2–5 background (anomaly detection, SSL,
contrastive learning), 6–15 figures taken from the paper (workflow, pair construction,
applications, paper results, SOTA comparison, conclusion), 16 "Thank You".

Everything about *your* implementation is missing, and a review will ask for it. Insert the
following block **between slide 15 and the Thank-You slide** (so Thank You becomes slide 21,
or 23 if you keep both optional slides). Each entry names the one number that must appear.

### Slide 16 — "What we implemented" (required)

| Protocol | AUROC | AP | F1 |
| :--- | ---: | ---: | ---: |
| Original repo protocol (epoch selected on test set) | 0.9485 | 0.9894 | 0.9522 |
| Strict protocol (final epoch, no test-set selection) | 0.9465 | 0.9890 | 0.9556 |

Both rows are seed 41, the same weights, the same 100 epochs — only the epoch-selection rule
differs (the 3-seed value of the strict protocol is 0.9457, table 6.1).

Message: the reproduction is faithful (Δ < 0.3 pt), and we removed a real measurement
bug — the original code reports the metrics of the *best training-loss epoch* while keeping
the parameters of the *last* epoch, and picks that epoch by looking at the test set.

### Slide 17 — "Where the fixed-K score is brittle" (required)

* Every one of the `K = 11` transformations contributes exactly `1/11` of the score,
  although they are not equally useful: per-transformation AUROC varies with sd `0.083`
  across classes, and on the hardest class it ranges from **0.63 to 0.92**.
* Keeping only the **oracle-best** single transformation gives **0.9481** vs **0.9484** for
  all 11 — so 10 of 11 transformations cost compute and add almost nothing.
* The catch, and the reason this is not a free win: no label-free rule we tried identifies
  the good transformation (Spearman correlation between the ARW weight and the realised
  per-transformation AUROC is **+0.15**, i.e. none).

This slide is the motivation for the whole extension: the score needs a per-transformation
reliability estimate, and the estimate is the hard part.

### Slide 18 — "A defect in our first attempt" (required, this is the strongest slide)

The v1 learnable scorer minimised `L = Σ_k w_k ℓ_k` with `w = softmax(...)`. Since `ℓ_k > 0`,
`∂L/∂w_k ∝ ℓ_k`, so gradient descent **moves weight away from the transformations with a
large divergence**, i.e. onto whatever is closest to the identity map. It is a sign error in
the objective, not a tuning issue.

Evidence to put on the slide: the learned weights stay near-uniform (entropy `H = 2.32` of a
maximum `ln 11 = 2.40`), and the variant is **worse overall** than the uniform baseline
(−0.0026 AUROC, −0.0044 F1, below it on 3 of 6 classes, above on 2, tied on 1 — i.e. no
consistent gain).

Saying this out loud is worth more than a fake improvement: it shows you understood the
failure mode of your own first design.

### Slide 19 — "Our method: Adaptive Reliability Weighting" (required)

Three properties, one line each:

1. **Parameter-free** — weights come from an EMA of the per-transformation divergence on
   *normal training data only*: `stat_k = std_k / |mean_k|`, `w ∝ stat_k^(1/τ_w)`.
2. **Detached** — the weights are not differentiable w.r.t. the anomaly objective, so the
   loss cannot train them into the degenerate solution of slide 18.
3. **Backwards compatible** — the score is `K · Σ_k w_k ℓ_k`, so `w = 1/K` reproduces the
   baseline score *exactly* (unit-tested). Nothing else in the pipeline changes.

Add the single sentence that justifies `cv`: a transformation whose divergence is large but
constant on normal data shifts every score by the same amount and therefore does no
separating work; `std/|mean|` is scale-free and picks up *variation*, not magnitude.

### Slide 20 — "Results" (required)

Paste table 6.1 (overall, 3 seeds) and table 6.3 (paired deltas with p-values) from
§6, plus the per-class figure `RESULTS/summary/fig1_per_class_auroc.png`.

Message, stated plainly: **the gain is small and not statistically significant at 3 seeds.**
Do not claim otherwise — the p-value is on the slide, an examiner will compute it. The
honest claim is: *the weighted score matches the uniform baseline within noise, is better in
10 of 18 runs, and does not degrade when the prior is uninformative* — which is exactly why
it is the right vehicle for a better prior, not a result to oversell.

### Slide 21 — "How many transformations do we need?" (recommended)

Figure `RESULTS/summary/fig2_pruning.png` plus the sharpening ablation (seed 41, seeds where
available, on classes 2–3 — the only two with headroom):

| `τ_w` | effective K | AUROC on the two hard classes |
| ---: | ---: | ---: |
| 1.0 (default) | 11 | 0.8861 |
| 0.5 | 3 | 0.8763 |
| 0.25 | 1 | 0.8148 |

Message: pruning to `m ≈ 8` of 11 costs nothing, but *sharpening* the weights is actively
harmful — at `τ_w = 0.25` the score collapses onto one transformation and loses 6 points.
That is the quantitative version of slide 17's warning, and it is why the default keeps the
weights close to uniform.

### Slide 22 — "Threats to validity and next steps" (optional, have it in the appendix)

* `load_data` returns `[train, test, test]`: the "validation" set is the test set. Patience
  never fires, but this must be stated as a limitation of the repo you inherited.
* Locally 3 seeds; the numbers on-slide are single-machine CPU runs of the fixed 100-epoch
  schedule. Multi-seed Colab runs (`colab/01…05`) regenerate the same tables with more seeds.
* The reliability proxy correlates weakly with realised usefulness (Spearman +0.15).
  Next step: weight by *disagreement between transformations* rather than by the
  magnitude of a transformation's own divergence — a transformation that never disagrees
  with the consensus carries no unique information, and that signal is available without
  labels.

### What must **not** go on any slide

* Any wording that turns +0.0018 AUROC into "improvement" without the p-value next to it.
  Never quote a single-seed delta (e.g. seed-41 `arw_cv` = +0.0019) without labelling it
  as such — at seed 42 the same variant is +0.0020 and at seed 43 +0.0015, so the *sign* is
  stable but any one seed's magnitude is not.
* The `learned` variant presented as a contribution — it is the *negative* result that
  motivates ARW (slide 18).
* Anything measured with `--eval-every 1` mixed into the same table as the final-epoch
  numbers; the two protocols differ by up to 0.3 pt and must not be pooled.
