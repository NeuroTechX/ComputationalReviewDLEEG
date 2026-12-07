# %% [markdown]
# # fig_sec10_model_inspection_then_now
# Two separate panels, one per coding instrument, each with its own denominator and legend.
# Panel A: 2010-2018 baseline (human coding of the papers reviewed by Roy et al. 2019; "Model inspection (clean)").
# Panel B: 2019-2026 interpretability evidence corpus (physiology correspondence of interpretability results).
# Categories are not aligned across instruments; shares are reported within each panel only; no cross-era difference.
# Data: `../data/fig_sec10_model_inspection_then_now_data.csv`.

# %%
import sys
sys.path.insert(0, '.')
import pandas as pd
import matplotlib.pyplot as plt
from shared_style import (COLORS, ERA_COLORS, INSPECTION_BASELINE_COLORS, INSPECTION_CORPUS_COLORS,
                          apply_style_print, save_figure)
apply_style_print()
df = pd.read_csv('../data/fig_sec10_model_inspection_then_now_data.csv', keep_default_na=False)
print(df[['era', 'category', 'n', 'denominator']].to_string(index=False))
for era, g in df.groupby('era'):
    assert g.n.sum() == g.denominator.iloc[0], era
    print(era, 'sum of categories =', g.n.sum(), '= denominator')

# %%
fig, (axA, axB) = plt.subplots(2, 1, figsize=(6.8, 4.6), gridspec_kw=dict(height_ratios=[1, 1.5], hspace=0.95))

def draw(ax, sub, order, colors, labels, title, edge):
    sub = sub.set_index('category').loc[order].reset_index()
    den = sub.denominator.iloc[0]
    ys = range(len(sub))
    for y, (_, r) in zip(ys, sub.iterrows()):
        ax.barh(y, r.n, color=colors[r.category], edgecolor=edge, lw=0.8,
                hatch='//' if r.category in ('no_inspection', 'None', 'not_assessed') else None)
        ax.text(r.n + den * 0.01, y, f'{r.n} of {den} ({100 * r.n / den:.1f}%)', va='center', fontsize=8)
    ax.set_yticks(list(ys)); ax.set_yticklabels([labels[c] for c in sub.category], fontsize=8)
    ax.invert_yaxis()
    ax.set_xlim(0, den)
    ax.set_xlabel(f"{'coded rows' if den == 156 else 'papers'} (denominator {den})")
    ax.set_title(title, loc='left', fontsize=9, fontweight='bold')

draw(axA, df[df.era == '2010-2018'], ['no_inspection', 'some_inspection'], INSPECTION_BASELINE_COLORS,
     {'no_inspection': 'no model inspection', 'some_inspection': 'some model inspection'},
     'A  2010-2018 baseline: was any model inspection reported?\n    (human coding, field-wide review corpus, n = 156 coded rows)',
     ERA_COLORS['2010-2018 baseline (dl-eeg-review coding)'])
draw(axB, df[df.era == '2019-2026'], ['None', 'not_assessed', 'partially', 'matches_known_physiology', 'yes'],
     INSPECTION_CORPUS_COLORS,
     {'None': 'no value coded (empty field)', 'not_assessed': 'not assessed', 'partially': 'partially',
      'matches_known_physiology': 'matches known physiology', 'yes': 'yes (label as coded)'},
     'B  2019-2026 interpretability corpus: did results correspond to known physiology?\n'
     '    (extracted coding, interpretability papers only, not field-wide, n = 182)',
     ERA_COLORS['2019-2026 evidence corpus'])

# %%
save_figure(fig, '../fig_sec10_model_inspection_then_now.png')
print('saved ../fig_sec10_model_inspection_then_now.png')
