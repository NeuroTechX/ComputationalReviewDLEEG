"""
# Same-paper leakage gap: lenient versus subject-disjoint arms within each paper

Data: `../data/fig_sec8_same_paper_leakage_gap_data.csv`, built from the 21 within-paper pairs of cluster_08 figure_data
`c08-same-paper-leakage-gap` (evidence version e97e3589); Booth2026benchmarking contributes one pair to each of panels A and B.
Each row keeps the verbatim source sentence(s) for both arms. Rows with `plot == False` are listed but not drawn
(the lenient-arm value is not traceable to a verbatim sentence). For Pandilova2026participant the FACED valence pair is drawn,
because both of its values sit in one verbatim sentence.

Panels: A = leaky pooled/window split vs subject-disjoint split (gap measures leakage);
B = within-subject or personalised vs cross-subject (gap measures inter-subject variability; Chen2021ms is cross-session vs cross-subject);
C = cross-subject arm that fine-tunes on the target subject. Pairs are never pooled or averaged across papers.
"""

import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)) if '__file__' in globals() else os.getcwd())
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from shared_style import COLORS, SPLIT_COLORS, METRIC_MARKERS, apply_style_print, save_figure, add_panel_label
apply_style_print()

df = pd.read_csv('../data/fig_sec8_same_paper_leakage_gap_data.csv')
print('pairs listed:', len(df), '| drawn:', int(df['plot'].sum()))
print(df.loc[~df['plot'], ['cite_key', 'exclusion_reason']].to_string(index=False))
d = df[df['plot']].copy()
d['gap_points'] = d['lenient_value'] - (d['strict_value_lo'] + d['strict_value_hi']) / 2
print(d.groupby('panel')['gap_points'].apply(lambda s: (s > 0).sum()).rename('pairs with lower strict arm').to_dict())
print(d.groupby('panel').size().rename('pairs drawn').to_dict())

MULTIMODAL = {'Bhatti2025clare', 'Wang2026eegb', 'Booth2026benchmarking'}
NON_DL = {'Aggul2026window', 'Pandilova2026participant', 'Chen2023large', 'Booth2026benchmarking'}
TITLES = {'A': 'A  leaky pooled/window split vs subject-disjoint split',
          'B': 'B  within-subject / personalised vs cross-subject',
          'C': 'C  cross-subject arm fine-tuned on the target subject'}
order = {p: d[d['panel'] == p].sort_values('lenient_value', ascending=True) for p in ['A', 'B', 'C']}
heights = [len(order[p]) + 0.8 for p in ['A', 'B', 'C']]
fig, axes = plt.subplots(3, 1, figsize=(7.2, 8.4), sharex=True, gridspec_kw={'height_ratios': heights, 'hspace': 0.28})
for ax, p in zip(axes, ['A', 'B', 'C']):
    sub = order[p]
    for y, (_, r) in enumerate(sub.iterrows()):
        mk = METRIC_MARKERS[r['metric']]
        lcol = SPLIT_COLORS['within-subject'] if r['lenient_split'].startswith('within') else SPLIT_COLORS['pooled']
        scol = SPLIT_COLORS['cross-subject']
        lo, hi = r['strict_value_lo'], r['strict_value_hi']
        ax.plot([r['lenient_value'], (lo + hi) / 2], [y, y], color=COLORS['connector'], lw=1.0, zorder=1)
        if hi > lo:
            ax.plot([lo, hi], [y, y], color=scol, lw=3.0, solid_capstyle='butt', zorder=2)
        ax.scatter(r['lenient_value'], y, marker=mk, s=30, facecolors='none', edgecolors=lcol, linewidths=1.2, zorder=3)
        ax.scatter((lo + hi) / 2 if hi == lo else lo, y, marker=mk, s=30, facecolors=scol, edgecolors=scol, zorder=3)
        if hi > lo:
            ax.scatter(hi, y, marker=mk, s=30, facecolors=scol, edgecolors=scol, zorder=3)
        if pd.notna(r['chance_pct']):
            ax.plot([r['chance_pct']] * 2, [y - 0.32, y + 0.32], color=COLORS['chance_line'], lw=1.2, zorder=1)
        lab = r['label']
        if r['unlabelled_table_row']:
            lab += ' \u2020'
        if r['cite_key'] in MULTIMODAL:
            lab += ' \u2021'
        if r['cite_key'] in NON_DL:
            lab += ' *'
        ax.text(-1.5, y, lab, ha='right', va='center', fontsize=7.5)
        ax.text(101.5, y, r['contrast'], ha='left', va='center', fontsize=6.5, color=COLORS['gray_700'])
    ax.set_ylim(-0.7, len(sub) - 0.3)
    ax.set_yticks([])
    ax.spines['left'].set_visible(False)
    ax.set_xlim(0, 100)
    ax.set_title(TITLES[p], loc='left', fontsize=9, fontweight='bold')
axes[-1].set_xlabel('reported value, % (proportions shown \u00d7100; metric by marker shape)')
handles = [Line2D([], [], marker='o', ls='', mfc='none', mec=SPLIT_COLORS['pooled'], label='lenient arm: pooled/window'),
           Line2D([], [], marker='o', ls='', mfc='none', mec=SPLIT_COLORS['within-subject'], label='lenient arm: within-subject'),
           Line2D([], [], marker='o', ls='', mfc=SPLIT_COLORS['cross-subject'], mec=SPLIT_COLORS['cross-subject'], label='subject-disjoint arm'),
           Line2D([], [], marker='o', ls='', mfc='k', mec='k', label='accuracy'),
           Line2D([], [], marker='^', ls='', mfc='k', mec='k', label='balanced accuracy'),
           Line2D([], [], marker='s', ls='', mfc='k', mec='k', label='AUC'),
           Line2D([], [], marker='|', ls='', color=COLORS['chance_line'], markersize=9, label='chance for that row')]
fig.legend(handles=handles, loc='lower center', ncol=4, frameon=False, bbox_to_anchor=(0.5, -0.045), fontsize=7.5)
fig.text(0.01, -0.07, '\u2020 arm values from an unlabelled table row   \u2021 not EEG-only   * not a deep-learning model', fontsize=7)
save_figure(fig, '../fig_sec8_same_paper_leakage_gap.png')
print('saved ../fig_sec8_same_paper_leakage_gap.png')
