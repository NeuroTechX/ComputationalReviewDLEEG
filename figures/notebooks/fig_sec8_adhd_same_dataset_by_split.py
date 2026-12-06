"""
# One public paediatric ADHD dataset: reported results by split protocol

Data: `../data/fig_sec8_adhd_same_dataset_by_split_data.csv`, from cluster_08 figure_data `c08-adhd-nasrabadi-by-split`
(evidence version e97e3589) plus the within-paper arms stated in the same papers' verbatim sentences.
All entries use the Nasrabadi paediatric ADHD dataset (61 ADHD / 60 control).

Panel 1: subject-disjoint results, one sub-axis per metric (accuracy, balanced accuracy, F1); the Amini2025adhdeepnet value is drawn hollow
as an unverified outlier. Panel 2: within-paper leakage contrasts on the same dataset. The Geethapriya2026subject PSD-SVM segment-wise
value (90.0) is derived from the same sentence (65.6% after a 24.4-point drop). The scoring unit (subject, epoch, window) is printed on every point.
No pooled statistic is computed.
"""

import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)) if '__file__' in globals() else os.getcwd())
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from shared_style import COLORS, SPLIT_COLORS, METRIC_MARKERS, apply_style_print, save_figure, add_panel_label
apply_style_print()

df = pd.read_csv('../data/fig_sec8_adhd_same_dataset_by_split_data.csv')
print('rows:', len(df), '| panel 1:', int((df['panel'] == 1).sum()), '| panel 2:', int((df['panel'] == 2).sum()))
print(df[['panel', 'cite_key', 'arm', 'metric', 'value', 'scoring_unit']].to_string(index=False))

fig = plt.figure(figsize=(7.2, 6.4))
gs = fig.add_gridspec(2, 1, height_ratios=[1.0, 1.25], hspace=0.55)
ga = gs[0].subgridspec(3, 1, hspace=1.1)
p1 = df[df['panel'] == 1]
specs = [('accuracy', 'accuracy (%)', (0, 100), 50), ('balanced accuracy', 'balanced accuracy (%)', (0, 100), 50),
         ('F1', 'F1 (0\u20131 scale)', (0, 1), None)]
for i, (met, xlab, xlim, chance) in enumerate(specs):
    ax = fig.add_subplot(ga[i])
    sub = p1[p1['metric'] == met].reset_index(drop=True)
    for j, r in sub.iterrows():
        col = SPLIT_COLORS['cross-subject']
        hollow = r['marker_style'] == 'hollow_unverified'
        ax.scatter(r['value'], 0, marker=METRIC_MARKERS[met], s=45, facecolors='none' if hollow else col,
                   edgecolors=COLORS['unverified'] if hollow else col, linewidths=1.3, zorder=3)
        txt = f"{r['label']}: {r['value']:g}" + (' (unverified)' if hollow else '') + f"  [unit: {str(r['scoring_unit']).split(' (')[0]}]"
        ax.annotate(txt, (r['value'], 0), xytext=(0, 6 + 10 * j), textcoords='offset points', fontsize=6.5,
                    ha='right' if r['value'] > 0.85 * xlim[1] else 'center', va='bottom')
    if chance is not None:
        ax.axvline(chance, ls='--', color=COLORS['chance_line'], lw=0.8)
    ax.set_xlim(*xlim); ax.set_ylim(-0.6, 2.4); ax.set_yticks([])
    ax.spines['left'].set_visible(False)
    ax.set_xlabel(xlab, fontsize=8, labelpad=1)
    if i == 0:
        ax.set_title('a   subject-disjoint results, one axis per metric', loc='left', fontsize=9, fontweight='bold', pad=10)

ax2 = fig.add_subplot(gs[1])
p2 = df[df['panel'] == 2]
rows = ['aggul', 'gee_svm', 'gee_cnn', 'mafi']
ylabels = []
for y, pid in enumerate(rows[::-1]):
    sub = p2[p2['pair_id'] == pid]
    met = sub['metric'].iloc[0]
    mk = METRIC_MARKERS[met]
    vals = []
    for _, r in sub.iterrows():
        if r['marker_style'] == 'annotation':
            ax2.scatter(r['value'], y, marker='x', s=24, color=COLORS['gray_700'], zorder=4)
            ax2.annotate(f"x = subject-based {r['value']:.2f}% [unit: subject; subject-disjointness not established]",
                         (r['value'], y), xytext=(0, -11), textcoords='offset points', fontsize=6.3, ha='right',
                         color=COLORS['gray_700'])
            continue
        col = SPLIT_COLORS['pooled'] if r['split'] == 'pooled' else SPLIT_COLORS['cross-subject']
        filled = r['marker_style'] == 'filled'
        ax2.scatter(r['value'], y, marker=mk, s=45, facecolors=col if filled else 'none', edgecolors=col, linewidths=1.3, zorder=3)
        up = r['split'] == 'pooled'
        ax2.annotate(f"{r['value']:g} [{r['scoring_unit']}]", (r['value'], y), xytext=(0, 7 if up else -11),
                     textcoords='offset points', fontsize=6.3, ha='center')
        vals.append(r['value'])
    if len(vals) == 2:
        ax2.plot(vals, [y, y], color=COLORS['connector'], lw=1.0, zorder=1)
    MODEL = {'aggul': 'Random Forest audit', 'gee_svm': 'PSD-SVM', 'gee_cnn': 'CNN', 'mafi': '4D CNN'}
    model = MODEL[pid]
    ylabels.append((y, f"{sub['label'].iloc[0]}\n{model}; {met}"))
ax2.set_yticks([y for y, _ in ylabels]); ax2.set_yticklabels([t for _, t in ylabels], fontsize=7)
ax2.tick_params(axis='y', length=0)
ax2.axvline(50, ls='--', color=COLORS['chance_line'], lw=0.8)
ax2.set_xlim(40, 102); ax2.set_ylim(-0.8, len(rows) - 0.4)
ax2.spines['left'].set_visible(False)
ax2.set_xlabel('reported value (%)')
ax2.set_title('b   within-paper leakage contrast on the same dataset', loc='left', fontsize=9, fontweight='bold', pad=8)
handles = [Line2D([], [], marker='o', ls='', mfc='none', mec=SPLIT_COLORS['pooled'], label='pooled (epoch/window) split'),
           Line2D([], [], marker='o', ls='', mfc=SPLIT_COLORS['cross-subject'], mec=SPLIT_COLORS['cross-subject'], label='subject-disjoint split'),
           Line2D([], [], marker='o', ls='', mfc='none', mec=COLORS['unverified'], label='unverified outlier'),
           Line2D([], [], marker='o', ls='', mfc='k', mec='k', label='accuracy'),
           Line2D([], [], marker='^', ls='', mfc='k', mec='k', label='balanced accuracy'),
           Line2D([], [], marker='D', ls='', mfc='k', mec='k', label='F1')]
fig.legend(handles=handles, loc='lower center', ncol=3, frameon=False, bbox_to_anchor=(0.5, -0.06), fontsize=7.5)
save_figure(fig, '../fig_sec8_adhd_same_dataset_by_split.png')
print('saved ../fig_sec8_adhd_same_dataset_by_split.png')
