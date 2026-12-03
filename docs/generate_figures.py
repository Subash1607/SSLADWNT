"""Generate publication-ready figures from verified 3-seed NATOPS metrics in docs/IMPROVEMENTS.md."""

import os
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

plt.rcParams.update({
    'font.size': 10,
    'axes.titlesize': 12,
    'axes.titleweight': 'bold',
    'axes.labelsize': 10.5,
    'figure.dpi': 150,
    'savefig.dpi': 300,
    'axes.grid': True,
    'grid.alpha': 0.3,
})

OUT_DIR = os.path.join('docs', 'figures')


def make_fig1():
    classes = ['Class 1', 'Class 2', 'Class 3', 'Class 4', 'Class 5', 'Class 6']
    baseline = [0.9275, 0.8612, 0.8954, 1.0000, 0.9970, 0.9929]
    arw_cv = [0.9207, 0.8644, 0.9024, 0.9999, 0.9999, 0.9973]

    x = np.arange(len(classes))
    w = 0.36
    fig, ax = plt.subplots(figsize=(9.5, 4.4))
    b1 = ax.bar(x - w/2, baseline, w, label='Baseline (Uniform K=11, 3 seeds)', color='#1E3A8A')
    b2 = ax.bar(x + w/2, arw_cv, w, label='ARW cv (tau_w=1.0, floor=0.05, 3 seeds)', color='#0EA5E9')

    for bar in list(b1) + list(b2):
        h = bar.get_height()
        ax.text(bar.get_x() + bar.get_width()/2, h + 0.004, f'{h:.4f}',
                ha='center', va='bottom', fontsize=7.5, rotation=90)

    ax.set_xticks(x)
    ax.set_xticklabels(classes)
    ax.set_ylim(0.80, 1.06)
    ax.set_ylabel('AUROC')
    ax.set_title('NATOPS Per-Class AUROC: Baseline vs ARW (3-Seed Mean, Strict Final-Epoch Protocol)')
    ax.legend(loc='upper left', fontsize=9)
    plt.tight_layout()
    p = os.path.join(OUT_DIR, 'fig1_per_class_auroc_3seed.png')
    plt.savefig(p, bbox_inches='tight')
    plt.close(fig)
    print('Saved', p)


def make_fig2():
    m = np.arange(1, 12)
    auroc = [0.9332, 0.9305, 0.9419, 0.9437, 0.9411, 0.9418, 0.9459, 0.9486, 0.9471, 0.9435, 0.9484]

    fig, ax = plt.subplots(figsize=(8.2, 4.2))
    ax.plot(m, auroc, marker='o', linewidth=2.2, color='#0EA5E9', label='ARW Top-m Transformations (Seed 41)')
    ax.axhline(0.9484, color='#1E3A8A', linestyle='--', linewidth=1.2, label='Full K=11 (0.9484)')
    ax.axhline(0.9481, color='#10B981', linestyle=':', linewidth=1.5, label='Oracle Best Single Transform (0.9481)')

    for mi, ai in zip(m, auroc):
        if mi in (1, 2, 8, 11):
            ax.annotate(f'{ai:.4f}', (mi, ai), textcoords='offset points', xytext=(0, 8),
                        ha='center', fontsize=8.5, fontweight='bold' if mi == 8 else 'normal')

    ax.set_xticks(m)
    ax.set_xlabel('Number of Retained Transformations (m of K=11)')
    ax.set_ylabel('Mean AUROC (6 Classes)')
    ax.set_ylim(0.924, 0.954)
    ax.set_title('Transformation Pruning Curve (ARW cv, Seed 41): m=8 Matches Full K=11')
    ax.legend(loc='lower right', fontsize=8.5)
    plt.tight_layout()
    p = os.path.join(OUT_DIR, 'fig2_pruning_curve.png')
    plt.savefig(p, bbox_inches='tight')
    plt.close(fig)
    print('Saved', p)


def make_fig3():
    methods = ['Baseline\n(3 seeds)', 'ARW cv\n(3 seeds)', 'ARW std\n(seed 41)', 'v1 Learned\n(seed 41)']
    auroc = [0.9457, 0.9474, 0.9471, 0.9439]
    ap = [0.9886, 0.9891, 0.9892, 0.9883]
    f1 = [0.9548, 0.9530, 0.9544, 0.9511]

    x = np.arange(len(methods))
    w = 0.25
    fig, ax = plt.subplots(figsize=(8.8, 4.3))
    b1 = ax.bar(x - w, auroc, w, label='AUROC', color='#1E3A8A')
    b2 = ax.bar(x, ap, w, label='AP', color='#0EA5E9')
    b3 = ax.bar(x + w, f1, w, label='F1', color='#10B981')

    for bar in list(b1) + list(b2) + list(b3):
        h = bar.get_height()
        ax.text(bar.get_x() + bar.get_width()/2, h + 0.002, f'{h:.4f}',
                ha='center', va='bottom', fontsize=7, rotation=90)

    ax.set_xticks(x)
    ax.set_xticklabels(methods)
    ax.set_ylim(0.92, 1.015)
    ax.set_ylabel('Score')
    ax.set_title('Overall NATOPS Metrics: Baseline vs ARW (v2) vs v1 Learned Scorer')
    ax.legend(loc='lower right')
    plt.tight_layout()
    p = os.path.join(OUT_DIR, 'fig3_method_comparison.png')
    plt.savefig(p, bbox_inches='tight')
    plt.close(fig)
    print('Saved', p)


def make_fig4():
    settings = ['tau_w = 1.0\n(Eff. K = 11)', 'tau_w = 0.5\n(Eff. K = 3)', 'tau_w = 0.25\n(Eff. K = 1)']
    vals = [0.8861, 0.8763, 0.8148]
    colors = ['#0EA5E9', '#F59E0B', '#E11D48']

    fig, ax = plt.subplots(figsize=(7.2, 4.0))
    bars = ax.bar(settings, vals, width=0.5, color=colors)
    ax.axhline(0.8752, color='#1E3A8A', linestyle='--', linewidth=1.2, label='Baseline Hard Classes (0.8752)')
    for bar in bars:
        h = bar.get_height()
        ax.text(bar.get_x() + bar.get_width()/2, h + 0.003, f'{h:.4f}', ha='center', va='bottom', fontsize=9.5, fontweight='bold')

    ax.set_ylim(0.78, 0.91)
    ax.set_ylabel('Mean AUROC (Classes 2 & 3)')
    ax.set_title('Sharpening Ablation (tau_w) on Challenging Classes (Seed 41)')
    ax.legend(loc='upper right')
    plt.tight_layout()
    p = os.path.join(OUT_DIR, 'fig4_tau_sharpening_ablation.png')
    plt.savefig(p, bbox_inches='tight')
    plt.close(fig)
    print('Saved', p)


if __name__ == '__main__':
    os.makedirs(OUT_DIR, exist_ok=True)
    make_fig1()
    make_fig2()
    make_fig3()
    make_fig4()
