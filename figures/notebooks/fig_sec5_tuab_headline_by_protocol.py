# %% [markdown]
# # Headline TUAB abnormal-EEG numbers, by split-protocol confidence
# Data: section 5 figure table `fig:sec5-tuab-headline-by-protocol` (8 rows from two blocks).
# Two rows are duplicates of Jiang2024large and Doner2025luna (same DOI, different capitalisation) and are
# not plotted. All values are rescaled to 0-1. Panel a: single-model balanced accuracy (window/crop- or
# segment-level as reported). Panel b: Gemein2020machine's recording-level plain-accuracy range over many
# decoders, a different metric drawn on its own axis. No mean, median or regression is computed.
# All rows carry author-defined evaluation protocols (hollow-circle convention; fill encodes split confidence).

# %%
import os, sys
sys.path.insert(0, os.getcwd()); sys.path.insert(0, '../scripts')
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from shared_style import COLORS, SPLIT_COLOR_KEY, apply_style, apply_compact_style, save_figure

apply_style(); apply_compact_style()
df = pd.read_csv('../data/fig_sec5_tuab_headline_by_protocol_data.csv')
print('rows total:', len(df))
print('excluded duplicates:', df.loc[df.panel == 'excluded_duplicate', 'cite_key'].tolist())
A = df[df.panel == 'A'].copy()
B = df[df.panel == 'B'].copy()
print('panel a rows:', len(A), '| panel b rows:', len(B))
assert A.cite_key.is_unique

# %%
LABELS = {'Jiang2024large': 'Jiang et al. 2024', 'Chen2025uni': 'Chen et al. 2025', 'Tegon2025femba': 'Tegon et al. 2025', 'Doner2025luna': 'Döner et al. 2025', 'Gemein2020machine': 'Gemein et al. 2020', 'Wang2024cbramod': 'Wang et al. 2024'}  # author-year labels
A = A.sort_values('cite_key')
fig, (ax, axb) = plt.subplots(2, 1, figsize=(6.0, 4.8), gridspec_kw={'height_ratios': [5, 1.2], 'hspace': 1.05},
                              sharex=True)
for y, (_, r) in enumerate(A.iterrows()):
    col = COLORS[SPLIT_COLOR_KEY.get(r.split_protocol_class, 'split_unclear')]
    stated = r.split_confidence != 'split not stated'
    ax.scatter(r.value_0_1, y, s=46, marker='o', facecolor=col if stated else 'white', edgecolor=col, lw=1.4, zorder=3)
    star = '*' if r.text_access != 'fulltext' else ''
    shown = str(r.reported_value).replace('+/-', '\u00b1')
    ax.text(r.value_0_1 + 0.002, y + 0.22, f"{shown}{star}", fontsize=7, color=COLORS['gray_900'])
ax.set_yticks(range(len(A)))
ax.set_yticklabels([f"{LABELS.get(k, k)}{'*' if t != 'fulltext' else ''}\n[unit: {u}]" for k, t, u in zip(A.cite_key, A.text_access, A.eval_unit)], fontsize=7.5)
ax.tick_params(labelbottom=True)  # panel (a) keeps its own tick labels
ax.set_ylim(-0.6, len(A) - 0.3)
ax.set_title('Single-model balanced accuracy on TUAB (as reported, rescaled to 0\u20131)', fontsize=9, loc='left')
ax.text(-0.25, 1.04, 'a', transform=ax.transAxes, fontsize=11, fontweight='bold')
leg = [Line2D([], [], marker='o', ls='', mfc=COLORS['split_multiple'], mec=COLORS['split_multiple'],
              label='dataset train/test split stated; training subjects split 80/20 (class: multiple)'),
       Line2D([], [], marker='o', ls='', mfc=COLORS['split_unclear'], mec=COLORS['split_unclear'],
              label='official split stated, subject separation not stated'),
       Line2D([], [], marker='o', ls='', mfc='white', mec=COLORS['split_unclear'], label='split not stated')]
ax.legend(handles=leg, loc='lower left', bbox_to_anchor=(0.0, -0.42), fontsize=6.5, frameon=False, ncol=1)

for _, r in B.iterrows():
    axb.axvspan(r.band_low, r.band_high, ymin=0.25, ymax=0.75, color=COLORS['gray_300'])
    axb.text((r.band_low + r.band_high) / 2, 0.5, f"{LABELS.get(r.cite_key, r.cite_key)}: {r.reported_value}% accuracy (recordings)",
             ha='center', va='center', fontsize=7, transform=axb.get_xaxis_transform())
axb.set_yticks([])
axb.spines['left'].set_visible(False)
axb.set_title('Different metric: recording-level plain accuracy range across decoders', fontsize=9, loc='left')
axb.text(-0.25, 1.25, 'b', transform=axb.transAxes, fontsize=11, fontweight='bold')
axb.set_xlim(0.76, 0.87)
axb.set_xlabel('Value (0\u20131 scale)')
axb.text(1.0, -1.25, '* value from the paper\'s abstract', transform=axb.transAxes, ha='right', fontsize=6.5,
         color=COLORS['gray_500'])
print(A[['cite_key', 'value_0_1', 'split_confidence']].to_string(index=False))

# %%
save_figure(fig, '../fig_sec5_tuab_headline_by_protocol.png')
print('saved ../fig_sec5_tuab_headline_by_protocol.png')
