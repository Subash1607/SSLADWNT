# Colab notebook kit

Everything needed to produce the review numbers on a free Colab GPU (no local GPU
required). The notebooks live inside the git repository so that a single
`git clone` in Colab gives you the code, the data (`DATA/natops/`) and these notebooks.

## Use `00_all_in_one.ipynb`

**One file, one `Run all`.** It contains the whole pipeline — setup, tests, baseline,
ARW, ablations, tables, figures — and is resumable and Drive-backed. ~65–85 min on a T4.
Start there; you do not need to open the numbered notebooks.

| Notebook | Purpose | Runtime (T4) |
| :--- | :--- | ---: |
| **`00_all_in_one.ipynb`** | **Everything below, in one file** | **~65–85 min** |
| `01_setup_and_verify.ipynb` | Clone, install, run all tests, smoke-test the runner | ~2 min |
| `02_baseline_natops.ipynb` | Baseline NeuTraL-AD, 6 classes × 3 seeds | ~10–15 min |
| `03_adaptive_natops.ipynb` | **Proposed ARW method** + criterion/scorer ablations, plots | ~30–45 min |
| `04_ablations.ipynb` | Hyper-parameter ablations + the v1-scorer collapse measurement | ~40 min |
| `05_aggregate_results.ipynb` | Final tables, figures, CSV export — no training | ~1 min |

The numbered notebooks remain for running one part at a time; they do the same work
and are superseded by `00_all_in_one.ipynb` (which also fixes the `tau_w` sweep to use
NATOPS classes 2–3, i.e. 0-based indices 1 and 2).

## How to start

1. Open <https://colab.research.google.com>, `File → Upload notebook`, pick
   `colab/00_all_in_one.ipynb`.
2. `Runtime → Change runtime type → T4 GPU`.
3. `Runtime → Run all`. The first cell clones
   `https://github.com/Subash1607/SSLADWNT.git` into `/content/SSLADWNT` (or pulls), and
   the next cell checks that the clone actually contains the ARW code (`models/AdaptiveModule.py`,
   `experiments/run_experiment.py`, …) — if the repository is behind your working tree,
   that cell prints `MISSING` and stops you before any GPU time is wasted.
4. Set `USE_DRIVE = True` in the Drive cell so results survive a disconnect.
5. Training cells are resumable: a (tag, class, seed) that already has a JSON file is
   skipped, so after a disconnect just `Run all` again.

## Where the results are

Each run writes one JSON file:

```
RESULTS/runs/<tag>__c<class>__s<seed>.json
```

with `metrics` (AUROC/AP/F1 plus the epoch-selected values), `adaptive`
(per-transformation weights, entropy, effective K, per-transformation AUROC, pruning
curve) and `meta` (params, time, device). `experiments.aggregate` turns those into:

```
RESULTS/summary/runs.csv            one row per (tag, class, seed)
RESULTS/summary/summary.csv         mean/std per (tag, class) and OVERALL
RESULTS/summary/comparison.json     paired deltas + Wilcoxon p-values
RESULTS/summary/report.md           markdown tables to paste into the deck
```

Notebook `05` / the end of `00_all_in_one` then adds the deck assets on top of those files:

```
RESULTS/summary/ppt_overall.csv     the one-row-per-method table
RESULTS/summary/slide_numbers.md    copy-paste values for slides 16-22
RESULTS/summary/fig1_per_class_auroc.png
RESULTS/summary/fig2_pruning.png
RESULTS/summary/ablations/          ablation tables (report.md, sharpening.csv)
```

## Manual (non-notebook) usage

The whole kit is a thin wrapper around two module entry points, which also work in a
plain Colab cell or a terminal:

```bash
python -m experiments.run_experiment \
    --config-file config_files/config_natops_adaptive_gpu.yml \
    --dataset-name natops --tag arw_cv --seed 41 \
    --classes 0 1 2 3 4 5 --device cuda \
    --set adapt_mode=reliability rel_criterion=cv

python -m experiments.aggregate --runs-dir RESULTS/runs \
    --compare baseline arw_cv arw_std learned
```

Useful overrides: `adapt_mode=learned|reliability`, `rel_criterion=cv|std|mean`,
`tau_w`, `weight_floor`, `warmup_epochs`, `distill_coef`, `entropy_coef`,
`diversity_coef`, `num_trans`, `training_epochs` (or `--epochs N`).

## GPU notes

- The model is small (~4.2 M parameters) and NATOPS has 30 training sequences per class,
  so the GPU is idle most of the time; the runs are short, not heavy. A T4 is plenty.
- `OMP_NUM_THREADS` tuning is irrelevant here — the bottleneck is the number of
  optimizer steps, not tensor maths.
- Free Colab disconnects after idle periods; the Drive backup cell at the end of each
  notebook plus the resume logic makes this harmless.

## Troubleshooting

| Symptom | Fix |
| :--- | :--- |
| `no GPU` warning | Runtime → Change runtime type → T4 GPU |
| Clone fails / private repo | Upload a zip of the project to Drive, unzip to `/content`, set `PROJECT_DIR` |
| `torchvision` import error | `pip install torchvision` (only needed for the image datasets, not NATOPS) |
| A tag missing from the comparison | Run notebook `02` first, or drop it from the `--compare` list |
| Results vanish after disconnect | Re-run the training cell; finished runs are skipped. Enable the Drive backup |
