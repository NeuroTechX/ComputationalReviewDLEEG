# %% [markdown]
# # Reporting of artefact handling and raw-signal input: 2010-2018 baseline vs 2019-2026 corpus
# Data: `fig_sec3_preprocessing_reporting_then_now_data.csv`. Baseline rows (era 2010-2018) are aggregate counts from the
# dl-eeg-review coding of 156 papers (Roy et al. 2019). Corpus rows (era 2019-2026) are one record per DOI.
# Rows marked `excluded_from_plot` (44 preprint duplicates of published works, 5 off-scope records) are removed before
# any share is computed. The two eras use different coding instruments and are shown side by side, never differenced.

# %%
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from shared_style import COLORS, ERA_COLORS, FONT_PT, WIDTH_IN, apply_style_print, save_figure
apply_style_print()
d = pd.read_csv('../data/fig_sec3_preprocessing_reporting_then_now_data.csv')
base = d[d.era == '2010-2018']
fw_all = d[d.era == '2019-2026']
fw = fw_all[fw_all.audit_row_status != 'excluded_from_plot']
print('baseline aggregate rows:', len(base), '| corpus rows before exclusions:', len(fw_all), '| after:', len(fw))
print('flag_only rows retained:', (fw.audit_row_status == 'flag_only').sum())

# %%
b_art = base[base.instrument.str.startswith('dl-eeg-review Artefact')].set_index('category').n
b_feat = base[base.instrument.str.startswith('dl-eeg-review Features')].set_index('category').n
art = {'2010-2018': {'stated': b_art['Yes'], 'not stated': b_art['No'] + b_art['N/M']},
       '2019-2026': {'stated': (fw.artefact_status == 'artefact_handling_stated').sum(),
                     'not stated': fw.artefact_status.isin(['artefact_handling_not_mentioned', 'preprocessing_not_stated']).sum()}}
raw_fw = {'raw input': (fw.raw_input == True).sum(), 'no raw input': (fw.raw_input == False).sum()}
for e, v in art.items():
    tot = sum(v.values()); print(e, {k: f'{x} ({100 * x / tot:.1f}%)' for k, x in v.items()})
print('baseline input categories:', b_feat.to_dict(), '| total', b_feat.sum())
print('corpus raw input:', raw_fw, f"share {raw_fw['raw input'] / sum(raw_fw.values()):.3f}")
by = fw.groupby('coding_cluster').agg(n=('doi', 'size'),
                                       art=('artefact_status', lambda s: (s == 'artefact_handling_stated').mean()),
                                       raw=('raw_input', lambda s: (s == True).mean()))
by.index = [c.replace('cluster_', 'subset ') for c in by.index]
print(by.round(3).to_string())

# %%
fig = plt.figure(figsize=(WIDTH_IN['double_column'], 7.6))
gs = fig.add_gridspec(3, 1, height_ratios=[1, 1.15, 1.5], hspace=0.75)
axA, axB, axC = fig.add_subplot(gs[0]), fig.add_subplot(gs[1]), fig.add_subplot(gs[2])

def hbar(ax, y, parts, colors, min_w=0.2):
    left = 0
    tot = sum(v for _, v in parts)
    for (lab, v), c in zip(parts, colors):
        w = v / tot
        ax.barh(y, w, left=left, color=c, edgecolor=COLORS['gray_700'], lw=0.6, height=0.6)
        if w >= min_w:
            dark = c in (ERA_COLORS['2010-2018'],)
            ax.text(left + w / 2, y, f'{lab}\n{int(v)} ({100 * w:.1f}%)', ha='center', va='center',
                    fontsize=FONT_PT['annotation'], color='white' if dark else COLORS['gray_900'])
        left += w

# panel a: artefact handling stated vs not stated
na = {e: int(sum(v.values())) for e, v in art.items()}
for y, e in [(1, '2010-2018'), (0, '2019-2026')]:
    v = art[e]
    hbar(axA, y, [('stated', v['stated']), ('not stated', v['not stated'])],
         [ERA_COLORS[e], COLORS['category_fill_4']], min_w=0.1)
axA.set_yticks([1, 0]); axA.set_yticklabels([f"2010-2018\nbaseline\n(n = {na['2010-2018']})", f"2019-2026\ncorpus\n(n = {na['2019-2026']})"])
axA.set_xlim(0, 1); axA.set_xlabel('share of coded rows (baseline) / records (corpus)')
axA.set_title('a  Artefact handling', loc='left', fontsize=FONT_PT['title'], fontweight='bold')

# panel b: input representation
bparts = [('Raw EEG', b_feat['Raw EEG']), ('Frequency-domain', b_feat['Frequency-domain']), ('Other', b_feat['Other']),
          ('Combination', b_feat['Combination']), ('N/M', b_feat['N/M'])]
hbar(axB, 1, bparts, [ERA_COLORS['2010-2018'], COLORS['category_fill_1'], COLORS['category_fill_2'],
                      COLORS['category_fill_3'], COLORS['category_fill_4']])
nb_tot = int(b_feat.sum())
small = ', '.join(f"{k} {int(b_feat[k])} ({100 * b_feat[k] / nb_tot:.1f}%)" for k in ['Other', 'Combination', 'N/M'])
axB.text(1.0, 1.38, 'baseline right-hand segments: ' + small, ha='right', va='bottom', fontsize=FONT_PT['annotation'], color=COLORS['gray_700'])
nf = int(sum(raw_fw.values()))
hbar(axB, 0, [('raw input', raw_fw['raw input']), ('no raw input', raw_fw['no raw input'])],
     [ERA_COLORS['2019-2026'], COLORS['category_fill_1']])
axB.text(1.0, -0.36, 'corpus coding is a binary raw-input flag', ha='right', va='top', fontsize=FONT_PT['annotation'], color=COLORS['gray_700'])
axB.set_yticks([1, 0]); axB.set_yticklabels([f'2010-2018\nbaseline\n(n = {nb_tot})', f'2019-2026\ncorpus\n(n = {nf})'])
axB.set_xlim(0, 1); axB.set_ylim(-0.8, 1.75); axB.set_xlabel('share of coded rows (baseline) / records (corpus)')
axB.set_title('b  Input representation', loc='left', fontsize=FONT_PT['title'], fontweight='bold')

# panel c: corpus shares by topical coding subset (no era-level pooling across subsets drawn)
x = np.arange(len(by))
axC.plot(x - 0.12, by.art, ls='', marker='o', color=ERA_COLORS['2019-2026'], mec=COLORS['gray_700'], label='artefact handling stated')
axC.plot(x + 0.12, by.raw, ls='', marker='s', color=COLORS['split_within_subject'], mec=COLORS['gray_700'], label='raw input')
axC.set_xticks(x); axC.set_xticklabels([f"{i.split()[1]}\nn={int(n)}" for i, n in zip(by.index, by.n)])
axC.set_xlabel('topical coding subset (records per subset)')
axC.set_ylim(0, 0.6); axC.set_ylabel('share of records in subset')
axC.legend(loc='upper left', frameon=False, ncol=2)
axC.set_title('c  2019-2026 corpus only: share by topical coding subset', loc='left', fontsize=FONT_PT['title'], fontweight='bold')

# %%
save_figure(fig, '../fig_sec3_preprocessing_reporting_then_now.png')
print('saved ../fig_sec3_preprocessing_reporting_then_now.png')
