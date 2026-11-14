"""Aggregate per-run JSON results into tables, statistics and a markdown report.

Reads every `*.json` produced by `experiments.run_experiment`, groups by tag, and writes:

    RESULTS/summary/runs.csv             one row per (tag, class, seed)
    RESULTS/summary/summary.csv          mean/std per (tag, class) and overall
    RESULTS/summary/comparison.json      pairwise comparisons incl. Wilcoxon p-values
    RESULTS/summary/report.md            ready-to-paste markdown tables

Usage:
    python -m experiments.aggregate --runs-dir RESULTS/runs
    python -m experiments.aggregate --runs-dir RESULTS/runs --compare baseline arw_cv arw_std
"""

import argparse
import glob
import json
import os

import numpy as np
import pandas as pd

from utils import compute_pre_recall_f1  # re-exported for run_experiment

METRICS = ('auroc', 'ap', 'f1')


def load_runs(runs_dir):
    paths = sorted(glob.glob(os.path.join(runs_dir, '**', '*.json'), recursive=True))
    records = []
    for path in paths:
        with open(path) as fp:
            data = json.load(fp)
        if 'metrics' not in data or 'meta' not in data:
            continue
        meta, metrics = data['meta'], data['metrics']
        adaptive = data.get('adaptive') or {}
        pruning = adaptive.get('pruning') or {}
        # AUROC when keeping the top-m transformations (m = 5 by default if available)
        pruned5 = None
        if pruning.get('m'):
            if 5 in pruning['m']:
                pruned5 = pruning['auroc'][pruning['m'].index(5)]
            else:
                pruned5 = pruning['auroc'][-1]
        records.append({
            'tag': meta.get('tag'),
            'class': meta.get('class'),
            'seed': meta.get('seed'),
            'device': meta.get('device'),
            'epochs': meta.get('epochs'),
            'num_params': meta.get('num_params'),
            'train_time_sec': meta.get('train_time_sec'),
            'auroc': metrics.get('auroc'),
            'ap': metrics.get('ap'),
            'f1': metrics.get('f1'),
            'auroc_selected_epoch': metrics.get('auroc_selected_epoch'),
            'adapt_mode': (data.get('config') or {}).get('adapt_mode'),
            'criterion': adaptive.get('criterion'),
            'num_trans': (data.get('config') or {}).get('num_trans'),
            'weight_entropy': adaptive.get('weight_entropy'),
            'effective_k': adaptive.get('effective_k'),
            'best_single_auroc': (adaptive.get('best_single_transform') or {}).get('auroc'),
            'pruned5_auroc': pruned5,
            'path': path,
        })
    return pd.DataFrame(records)


def summarise(df):
    """Mean/std per (tag, class) plus an OVERALL row per tag."""
    rows = []
    for tag, g in df.groupby('tag'):
        for cls, gc in g.groupby('class'):
            row = {'tag': tag, 'class': int(cls), 'n_seeds': len(gc)}
            for m in METRICS:
                row[f'{m}_mean'] = gc[m].mean()
                row[f'{m}_std'] = gc[m].std(ddof=0)
            for extra in ('effective_k', 'weight_entropy', 'num_trans',
                          'best_single_auroc', 'pruned5_auroc', 'num_params',
                          'train_time_sec'):
                if extra in gc:
                    row[extra] = gc[extra].mean()
            rows.append(row)

        # overall: mean over all (class, seed) pairs
        row = {'tag': tag, 'class': 'OVERALL', 'n_seeds': g['seed'].nunique()}
        for m in METRICS:
            per_class = g.groupby('class')[m].mean()
            row[f'{m}_mean'] = per_class.mean()
            row[f'{m}_std'] = per_class.std(ddof=0)
            row[f'{m}_seed_std'] = g[m].std(ddof=0)
        for extra in ('effective_k', 'weight_entropy', 'num_trans',
                      'best_single_auroc', 'pruned5_auroc', 'num_params',
                      'train_time_sec'):
            if extra in g:
                row[extra] = g[extra].mean()
        rows.append(row)
    return pd.DataFrame(rows)


def compare(df, baseline_tag, other_tag):
    """Paired comparison over (class, seed) for every metric."""
    base = df[df.tag == baseline_tag].set_index(['class', 'seed'])
    other = df[df.tag == other_tag].set_index(['class', 'seed'])
    common = base.index.intersection(other.index).sort_values()
    out = {'baseline': baseline_tag, 'vs': other_tag, 'n_pairs': int(len(common)),
           'metrics': {}}
    if len(common) == 0:
        return out

    for m in METRICS:
        b = base.loc[common, m].to_numpy(dtype=float)
        a = other.loc[common, m].to_numpy(dtype=float)
        delta = a - b
        entry = {
            'baseline_mean': float(np.mean(b)),
            'other_mean': float(np.mean(a)),
            'delta_mean': float(np.mean(delta)),
            'delta_std': float(np.std(delta)),
            'n_improved': int(np.sum(delta > 1e-9)),
            'n_worse': int(np.sum(delta < -1e-9)),
        }
        if len(common) >= 5:
            try:
                from scipy.stats import wilcoxon
                stat, p = wilcoxon(a, b)
                entry['wilcoxon_stat'] = float(stat)
                entry['wilcoxon_p'] = float(p)
            except Exception as exc:  # too many ties / scipy missing
                entry['wilcoxon_error'] = str(exc)
        out['metrics'][m] = entry

    # per-class deltas (mean over seeds)
    per_class = {}
    for cls in sorted(df['class'].unique()):
        b = df[(df.tag == baseline_tag) & (df['class'] == cls)][METRICS[0]].mean()
        a = df[(df.tag == other_tag) & (df['class'] == cls)][METRICS[0]].mean()
        if pd.notna(b) and pd.notna(a):
            per_class[str(int(cls))] = {'baseline': float(b), 'other': float(a),
                                        'delta': float(a - b)}
    out['per_class_auroc'] = per_class
    return out


def to_markdown(summary, comparisons):
    lines = []
    lines.append('# NeuTraL-AD extension — result summary\n')
    overall = summary[summary['class'] == 'OVERALL']
    lines.append('## Overall (mean over classes ± std over classes)\n')
    lines.append('| Run | Classes | AUROC | AP | F1 | Effective K | Params | Time/class (s) |')
    lines.append('| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |')
    n_classes = summary[summary['class'] != 'OVERALL'].groupby('tag')['class'].nunique()
    for _, r in overall.iterrows():
        lines.append('| {tag} | {nc} | {a:.4f} ± {asd:.4f} | {p:.4f} ± {psd:.4f} | {f:.4f} ± {fsd:.4f} '
                     '| {k} | {prm} | {t} |'.format(
                         tag=r['tag'], nc=n_classes.get(r['tag'], 0),
                         a=r.get('auroc_mean', float('nan')), asd=r.get('auroc_std', float('nan')),
                         p=r.get('ap_mean', float('nan')), psd=r.get('ap_std', float('nan')),
                         f=r.get('f1_mean', float('nan')), fsd=r.get('f1_std', float('nan')),
                         k=int(r['effective_k']) if pd.notna(r.get('effective_k')) else '-',
                         prm=int(r['num_params']) if pd.notna(r.get('num_params')) else '-',
                         t=f"{r['train_time_sec']:.1f}" if pd.notna(r.get('train_time_sec')) else '-'))
    lines.append('')

    lines.append('## Per class AUROC\n')
    tags = list(summary['tag'].unique())
    header = '| Class | ' + ' | '.join(tags) + ' |'
    lines.append(header)
    lines.append('| :--- | ' + ' | '.join(['---:'] * len(tags)) + ' |')
    classes = [c for c in summary['class'].unique() if c != 'OVERALL']
    for cls in sorted(classes, key=lambda c: int(c)):
        cells = []
        for tag in tags:
            r = summary[(summary['tag'] == tag) & (summary['class'] == cls)]
            cells.append(f"{r['auroc_mean'].iloc[0]:.4f}" if len(r) else '-')
        lines.append(f'| {int(cls) + 1} | ' + ' | '.join(cells) + ' |')
    lines.append('')

    if comparisons:
        lines.append('## Paired comparisons (Wilcoxon signed-rank over class×seed)\n')
        lines.append('| Baseline | Variant | Metric | Baseline | Variant | Δ | improved/total | p |')
        lines.append('| :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: |')
        for cmp in comparisons:
            for m, e in cmp['metrics'].items():
                p = e.get('wilcoxon_p')
                lines.append('| {} | {} | {} | {:.4f} | {:.4f} | {:+.4f} | {}/{} | {} |'.format(
                    cmp['baseline'], cmp['vs'], m.upper(),
                    e['baseline_mean'], e['other_mean'], e['delta_mean'],
                    e['n_improved'], cmp['n_pairs'],
                    f'{p:.4f}' if p is not None else 'n/a'))
        lines.append('')
    return '\n'.join(lines)


def main(argv=None):
    parser = argparse.ArgumentParser(description='Aggregate NeuTraL-AD run results')
    parser.add_argument('--runs-dir', default='RESULTS/runs')
    parser.add_argument('--out-dir', default='RESULTS/summary')
    parser.add_argument('--tags', nargs='*', default=None,
                        help='Only include these run tags (default: all)')
    parser.add_argument('--compare', nargs='*', default=None,
                        help='Tags to compare; the first one is the baseline')
    parser.add_argument('--allow-missing', action='store_true',
                        help='Do not fail when some tags have no data')
    args = parser.parse_args(argv)

    df = load_runs(args.runs_dir)
    if df.empty:
        raise SystemExit(f'No run JSON files found under {args.runs_dir}')
    if args.tags:
        df = df[df.tag.isin(args.tags)]
        if df.empty:
            raise SystemExit(f'None of the tags {args.tags} have results in {args.runs_dir}')

    os.makedirs(args.out_dir, exist_ok=True)
    df.to_csv(os.path.join(args.out_dir, 'runs.csv'), index=False)

    summary = summarise(df)
    summary.to_csv(os.path.join(args.out_dir, 'summary.csv'), index=False)

    comparisons = []
    if args.compare:
        if len(args.compare) < 2:
            raise SystemExit('--compare needs a baseline tag and at least one variant')
        base = args.compare[0]
        for tag in args.compare[1:]:
            if tag not in set(df.tag):
                msg = f"tag '{tag}' has no results in {args.runs_dir}"
                if args.allow_missing:
                    print(f'[aggregate] warning: {msg}')
                    continue
                raise SystemExit(msg)
            comparisons.append(compare(df, base, tag))

    report = to_markdown(summary, comparisons)
    with open(os.path.join(args.out_dir, 'report.md'), 'w') as fp:
        fp.write(report + '\n')
    with open(os.path.join(args.out_dir, 'comparison.json'), 'w') as fp:
        json.dump(comparisons, fp, indent=2)

    print(report)
    print(f"\n[aggregate] wrote {args.out_dir}/runs.csv, summary.csv, comparison.json, report.md")


if __name__ == '__main__':
    main()
