# %% [markdown]
# # Five-point foundation-model scrutiny checklist, by coding batch
# Data: section 5 figure table `fig:sec5-fm-scrutiny-checklist-heatmap` (72 papers, two coding batches:
# 35 papers coded on retrieved text, metric field 'fm_scrutiny_checklist (5 items)'; 37 papers coded by targeted
# full-text search, metric field 'fm_scrutiny_checklist verdicts'). No performance numbers are plotted.
# Batches are NOT merged (their 'reported' rates differ markedly). Intracranial/mixed-modality models
# (Brant, BrainBERT, DIVER-1, Shen2026benchmark, MOSAIC) are hatched 'xx'; the two abstract-coded papers
# (Zhang2023brant, Tai2026pretrained) are hatched '..'. Concordance with the corpus-wide checklist table is
# computed from the supplied paired verdicts (71 of 72 papers matched).

# %%
import os, sys
sys.path.insert(0, os.getcwd()); sys.path.insert(0, '../scripts')
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from shared_style import COLORS, apply_style, apply_compact_style, save_figure, add_panel_label, HATCHES

apply_style(); apply_compact_style()
DATA = '../data/fig_sec5_fm_checklist_by_batch_data.csv'
CONC = '../data/fig_sec5_fm_checklist_concordance_data.csv'
df = pd.read_csv(DATA)
cc = pd.read_csv(CONC)
for i in df.index[df['corrected_verdict'].notna()]:  # verified per-paper corrections (original in original_verdict)
    df.at[i, df.at[i, 'corrected_item']] = df.at[i, 'corrected_verdict']
cc.loc[cc['corrected_verdict'].notna(), 'verdict_this_table'] = cc['corrected_verdict']
print('rows (papers):', len(df), '| by batch:', df.groupby('batch').size().to_dict())
print('rows excluded from plot: 0 (all 72 rows usable; 4 flag-only modality rows are hatched)')
print('concordance rows:', len(cc), 'papers matched:', cc.cite_key.nunique())

# %%
ITEMS = ['random_init_control', 'subject_identity_confound', 'split_protocol_match',
         'baseline_artifact_availability', 'release_status']
LABELS = ['Random-init control', 'Subject-identity confound', 'Split-protocol match',
          'Baseline artefact availability', 'Release status']
VERDICTS = ['reported', 'not_reported', 'contradicted']
VCOL = {'reported': COLORS['verdict_reported'], 'not_reported': COLORS['verdict_not_reported'],
        'contradicted': COLORS['verdict_contradicted']}
VHATCH = {'reported': '', 'not_reported': HATCHES['not_reported'], 'contradicted': ''}

def stratum(r):
    if r['text_access'] != 'fulltext':
        return 'abstract'
    if r['modality'] == 'intracranial/mixed':
        return 'intracranial'
    return 'scalp'

df['stratum'] = df.apply(stratum, axis=1)
batches = sorted(df.batch.unique())
counts = {}
for b in batches:
    g = df[df.batch == b]
    for it in ITEMS:
        for v in VERDICTS:
            for s in ['scalp', 'intracranial', 'abstract']:
                counts[(b, it, v, s)] = int(((g[it] == v) & (g.stratum == s)).sum())
summary = pd.DataFrame([{'batch': b, 'item': it, 'verdict': v,
                         'n': sum(counts[(b, it, v, s)] for s in ['scalp', 'intracranial', 'abstract'])}
                        for b in batches for it in ITEMS for v in VERDICTS])
print(summary.pivot_table(index=['batch', 'item'], columns='verdict', values='n').to_string())

# %%
fig = plt.figure(figsize=(7.2, 7.0))
gs = fig.add_gridspec(2, 2, height_ratios=[1.0, 0.62], hspace=0.85, wspace=0.08)
axes = [fig.add_subplot(gs[0, 0]), fig.add_subplot(gs[0, 1])]
for pi, (ax, b) in enumerate(zip(axes, batches)):
    g = df[df.batch == b]
    n = len(g)
    y = np.arange(len(ITEMS))[::-1]
    for yi, it in zip(y, ITEMS):
        left = 0
        for v in VERDICTS:
            for s in ['scalp', 'intracranial', 'abstract']:
                c = counts[(b, it, v, s)]
                if c == 0:
                    continue
                hatch = VHATCH[v]
                if s == 'intracranial':
                    hatch = HATCHES['intracranial']
                elif s == 'abstract':
                    hatch = HATCHES['abstract_only']
                ax.barh(yi, c, left=left, color=VCOL[v], hatch=hatch, edgecolor='white' if hatch == '' else '#555555',
                        linewidth=0.4, height=0.7)
                left += c
            tot = sum(counts[(b, it, v, s)] for s in ['scalp', 'intracranial', 'abstract'])
            if v == 'reported' and tot > 0:
                ax.text(tot / 2, yi, str(tot), ha='center', va='center', fontsize=7, color='white', fontweight='bold')
            if v == 'contradicted' and tot > 0:
                ax.text(left + 0.4, yi, f'x{tot}', ha='left', va='center', fontsize=7, color=COLORS['verdict_contradicted'])
    ax.set_xlim(0, max(len(df[df.batch == bb]) for bb in batches) + 3)
    ax.set_yticks(y)
    ax.set_yticklabels(LABELS if pi == 0 else [])
    ax.set_xlabel('Papers (count)')
    short = 'Coded on retrieved text' if b.startswith('A') else 'Coded by targeted full-text search'
    ax.set_title(f'{short}\n(n = {n} papers)', fontsize=9)
    add_panel_label(ax, 'ab'[pi], x=-0.03 if pi else -0.02, y=1.16, fontsize=11)

handles = [Patch(facecolor=VCOL['reported'], label='reported'),
           Patch(facecolor=VCOL['not_reported'], hatch=HATCHES['not_reported'], edgecolor='#555555', label='not reported'),
           Patch(facecolor=VCOL['contradicted'], label='contradicted (x = count)'),
           Patch(facecolor='white', hatch=HATCHES['intracranial'], edgecolor='#555555', label='intracranial / mixed-modality model'),
           Patch(facecolor='white', hatch=HATCHES['abstract_only'], edgecolor='#555555', label='coded from abstract only')]
fig.legend(handles=handles, loc='upper center', bbox_to_anchor=(0.5, 0.405), ncol=3, frameon=False, fontsize=7)

# concordance table (panel c)
axc = fig.add_subplot(gs[1, :]); axc.axis('off')
cc['disagree'] = cc.verdict_this_table != cc.verdict_corpus_table
rows = []
for it, lab in zip(ITEMS, LABELS):
    r = [lab]
    for b in batches:
        g = cc[(cc.batch == b) & (cc.item == it)]
        r.append(f'{int(g.disagree.sum())} / {len(g)}')
    g = cc[cc.item == it]
    r.append(f'{int(g.disagree.sum())} / {len(g)}')
    rows.append(r)
tot = ['All items'] + [f"{int(cc[cc.batch == b].disagree.sum())} / {len(cc[cc.batch == b])}" for b in batches] + \
      [f'{int(cc.disagree.sum())} / {len(cc)}']
rows.append(tot)
tab = axc.table(cellText=rows, colLabels=['Checklist item', 'Batch a', 'Batch b', 'Both batches'],
                loc='center', cellLoc='center', colLoc='center')
tab.auto_set_font_size(False); tab.set_fontsize(7.5); tab.scale(1, 1.25)
for (ri, ci), cell in tab.get_celld().items():
    cell.set_width(0.34 if ci == 0 else 0.2)
for (ri, ci), cell in tab.get_celld().items():
    cell.set_edgecolor(COLORS['gray_300'])
    if ri == 0 or ri == len(rows):
        cell.set_text_props(fontweight='bold')
axc.set_title('Item-verdicts differing from the corpus-wide checklist table (disagreements / paired verdicts, '
              f'{cc.cite_key.nunique()} papers)', fontsize=8.5)
add_panel_label(axc, 'c', x=-0.02, y=1.22, fontsize=11)
print('total disagreements:', int(cc.disagree.sum()), 'of', len(cc))

# %%
save_figure(fig, '../fig_sec5_fm_scrutiny_checklist_heatmap.png')
print('saved ../fig_sec5_fm_scrutiny_checklist_heatmap.png')
