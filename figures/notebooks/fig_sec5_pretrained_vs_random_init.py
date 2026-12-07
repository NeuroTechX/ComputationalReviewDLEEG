# %% [markdown]
# # Pretrained versus from-scratch contrasts, split by question
# Data: section 5 figure table `fig:sec5-pretrained-vs-random-init` (15 rows).
# Panel a: same architecture, pretrained vs randomly initialised (numeric pairs only).
# Panel b: foundation model vs a different architecture (paired table, not a pretraining effect).
# Panel c: direction-of-effect only (no plottable numeric pair).
# Not plotted: Ogg2025eeg (p-values only), Sirca2026accuracy (3.4 is a parameter count),
# Wang2026neurduo (values not recoverable from the source sentence) and Shama2026eeg
# (attribution-localisation accuracy in simulation, not a pretraining contrast).
# Every entry is a within-paper contrast under that paper's own author-defined protocol;
# values are not averaged or ranked across papers.

# %%
import os, sys
sys.path.insert(0, os.getcwd()); sys.path.insert(0, '../scripts')
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from shared_style import COLORS, SPLIT_COLOR_KEY, apply_style, apply_compact_style, save_figure, add_panel_label

apply_style(); apply_compact_style()
df = pd.read_csv('../data/fig_sec5_pretrained_vs_random_init_data.csv')
print('rows total:', len(df))
print('rows by panel:', df.panel.value_counts().to_dict())
print('not plotted:', df.loc[df.panel == 'not_plotted', 'cite_key'].tolist())

# %%
LABELS = {'Zhou2025csbrain': 'Zhou et al. 2025', 'Hwang2026b': 'Hwang et al. 2026', 'Cui2024neuro': 'Cui et al. 2024', 'Liu2026hybra': 'Liu et al. 2026', 'Jiang2021self': 'Jiang et al. 2021', 'Thapa2026multimodal': 'Thapa et al. 2026', 'Zhou2025pretraining': 'Zhou et al. 2025', 'Ogg2025eeg': 'Ogg et al. 2025', 'Sirca2026accuracy': 'Širca et al. 2026', 'Zhang2026eegc': 'Zhang et al. 2026', 'Gnassounou2025leveraging': 'Gnassounou et al. 2025', 'Darankoum2026specmoe': 'Darankoum et al. 2026', 'Shama2026eeg': 'Shama et al. 2026', 'Wu2025large': 'Wu et al. 2025', 'Wang2026neurduo': 'Wang et al. 2026'}  # author-year labels
A = df[df.panel == 'A'].copy().sort_values('cite_key')   # alphabetical: no ranking by effect
B = df[df.panel == 'B'].copy().sort_values('cite_key')
C = df[df.panel == 'C'].copy().sort_values('cite_key')

def split_color(s):
    return COLORS[SPLIT_COLOR_KEY.get(s, 'unclear')]

import textwrap
fig = plt.figure(figsize=(7.2, 8.6))
ax = fig.add_axes([0.40, 0.56, 0.57, 0.38])
ypos = np.arange(len(A))[::-1]
for y, (_, r) in zip(ypos, A.iterrows()):
    col = split_color(r.split_protocol_class)
    flag = ' [best-case selection]' if r.phase_row_status == 'flag_only' else ''
    label = f"{LABELS.get(r.cite_key, r.cite_key)}{flag}\n{r.metric_label}"
    if r.scale == 'delta':
        ax.text(0.02, y, textwrap.fill(f"random init lowers BAcc by {r.delta_1:g} points ({r.delta_1_label}) and "
                         f"{r.delta_2:g} points ({r.delta_2_label}); absolute values not in the source sentence", 70),
                va='center', fontsize=7, color=COLORS['gray_700'])
    else:
        s0, p0 = float(r.scratch_value), float(r.pretrained_value)
        ax.plot([s0, p0], [y, y], color=col, lw=1.5, zorder=1)
        if pd.notna(r.chance) and str(r.chance) != '':
            ax.plot([float(r.chance)] * 2, [y - 0.3, y + 0.3], color=COLORS['gray_900'], lw=1.1, zorder=1)
        ax.scatter([s0], [y], s=34, facecolor='white', edgecolor=col, lw=1.3, zorder=2)
        ax.scatter([p0], [y], s=34, facecolor=col, edgecolor=col, lw=1.3, zorder=3)
        ax.text(max(s0, p0) + 0.015, y, f"{s0:g} \u2192 {p0:g}" + (' (%/100)' if r.scale == '%/100' else ''),
                va='center', fontsize=7, color=COLORS['gray_900'])
    ax.text(-0.02, y, label, ha='right', va='center', fontsize=7, transform=ax.get_yaxis_transform())
ax.set_yticks([]); ax.set_ylim(-0.6, len(A) - 0.4)
ax.set_xlim(0, 1.12)
ax.set_xlabel('Reported value (0\u20131 scale; percentages divided by 100)')
ax.set_title('Same architecture: random initialisation (open) vs pretrained (filled)', fontsize=9, loc='left', pad=22)
fig.text(0.01, 0.955, 'a', fontsize=11, fontweight='bold')
leg = [Line2D([], [], marker='o', ls='', color=COLORS['split_cross'], label='cross-subject'),
       Line2D([], [], marker='o', ls='', color=COLORS['split_within'], label='within-subject'),
       Line2D([], [], marker='o', ls='', color=COLORS['split_unclear'], label='split not stated'),
       Line2D([], [], marker='o', ls='', mfc='white', color=COLORS['gray_700'], label='random init / scratch'),
       Line2D([], [], marker='o', ls='', color=COLORS['gray_700'], label='pretrained'),
       Line2D([], [], marker='|', ls='', ms=8, mew=1.1, color=COLORS['gray_900'], label='chance (where defined)')]
ax.legend(handles=leg, loc='lower left', bbox_to_anchor=(-0.02, 1.0), ncol=6, fontsize=6.3, frameon=False,
          handletextpad=0.2, columnspacing=0.8)
print('panel a rows:', A.cite_key.tolist())
gains = []
for _, r in A.iterrows():
    if r.scale == 'delta':
        gains += [r.delta_1, r.delta_2]
    else:
        gains.append(100 * (float(r.pretrained_value) - float(r.scratch_value)))
print('panel a: pretrained minus scratch (points, per row/arm):', [round(g, 2) for g in gains],
      '| negative:', sum(g < 0 for g in gains))

def text_table(axt, header, rows, xs, wraps, title, letter, ytop=0.86, line_h=0.085):
    axt.axis('off'); axt.set_xlim(0, 1); axt.set_ylim(0, 1)
    axt.set_title(title, fontsize=9, loc='left')
    for x, h in zip(xs, header):
        axt.text(x, ytop, h, fontsize=7, fontweight='bold', va='top')
    axt.plot([0, 1], [ytop - 0.07, ytop - 0.07], color=COLORS['gray_300'], lw=0.8)
    y = ytop - 0.1
    for row in rows:
        cells = [textwrap.fill(str(c), w) for c, w in zip(row, wraps)]
        nl = max(c.count('\n') + 1 for c in cells)
        for x, c in zip(xs, cells):
            axt.text(x, y, c, fontsize=6.8, va='top')
        y -= nl * line_h + 0.03
        axt.plot([0, 1], [y + 0.015, y + 0.015], color=COLORS['gray_100'], lw=0.6)
    fig.text(0.01, axt.get_position().y1 + 0.005, letter, fontsize=11, fontweight='bold')

rowsB = []
for _, r in B.iterrows():
    if r.cite_key == 'Zhang2026eegc':
        comp = f"{r.comparator_label} {r.comparator_value:g}; {r.comparator_label_2} {r.comparator_value_2:g}"
        direc = 'foundation model below both supervised models'
        fmv = f"{r.fm_value:g}"
    elif r.cite_key == 'Gnassounou2025leveraging':
        comp = f"{r.comparator_label} {r.comparator_value:g}%"
        direc = 'generic model above the EEG-specific foundation model'
        fmv = f"{r.fm_value:g}%"
    else:
        comp = r.comparator_label
        direc = 'foundation model above the supervised model'
        fmv = f"{r.fm_value:g}"
    rowsB.append([LABELS.get(r.cite_key, r.cite_key), r.metric_label, f"{r.fm_label}: {fmv}", comp, direc, r.split_protocol_class])
axb = fig.add_axes([0.03, 0.23, 0.94, 0.24])
text_table(axb, ['Paper', 'Metric', 'Pretrained model', 'Comparator', 'Direction', 'Split'], rowsB,
           [0.0, 0.2, 0.35, 0.55, 0.77, 0.93], [20, 18, 24, 27, 21, 9],
           'Foundation model vs a different architecture (not a pretraining effect)', 'b', line_h=0.075)

rowsC = [[LABELS.get(r.cite_key, r.cite_key), r.metric_label, r.direction_text, r.split_protocol_class, r.evaluation_protocol_class]
         for _, r in C.iterrows()]
axc = fig.add_axes([0.03, 0.03, 0.94, 0.17])
text_table(axc, ['Paper', 'Metric', 'Direction of effect (no numeric pair)', 'Split', 'Evaluation'], rowsC,
           [0.0, 0.2, 0.42, 0.77, 0.87], [20, 26, 46, 9, 16], 'Direction only, or external evidence (the challenge ranking is not a within-paper contrast)', 'c', line_h=0.11)

# %%
save_figure(fig, '../fig_sec5_pretrained_vs_random_init.png')
print('saved ../fig_sec5_pretrained_vs_random_init.png')
