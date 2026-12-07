# # fig_sec2_split_protocol_prevalence
# Prevalence of split-protocol codings in three separate instruments: (a) 2019-2026 split-protocol class (test-set subject disjointness; paper-level extraction, n = 1948); (b) 2010-2018 Intra/Inter-subject coding (training population, n = 156); (c) 2010-2018 cross-validation scheme (n = 156).
# Data: `fig_sec2_split_protocol_prevalence_data.csv` (evidence-database figure_data `fig:sec2-split-protocol-prevalence`; baseline rows from the dl-eeg-review data_items.csv coding).
# The panels have independent category axes; 'Inter' is not equivalent to 'cross-subject'; no cross-era difference is computed. Panel colours mark era only.

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from shared_style import COLORS, apply_style, save_figure
apply_style()
DATA = '../data/fig_sec2_split_protocol_prevalence_data.csv'
df = pd.read_csv(DATA)
print('rows in data file:', len(df))
print(df.groupby('panel').agg(categories=('category', 'count'), n_total=('n', 'sum'), denominator=('denominator', 'first')))

# Panel C: the seven single-paper multi-label CV codings are collapsed into one category (counts unchanged)
agg = (df.groupby(['panel', 'era', 'plot_category'], as_index=False)
         .agg(n=('n', 'sum'), denominator=('denominator', 'first')))
agg['share'] = agg.n / agg.denominator
assert (agg.groupby('panel').n.sum() == agg.groupby('panel').denominator.first()).all()
print(agg.sort_values(['panel', 'n'], ascending=[True, False]).to_string(index=False))

era_color = {'2019-2026': COLORS['era_current'], '2010-2018': COLORS['era_baseline']}
titles = {'A': 'a  2019-2026 evidence corpus:\n    split-protocol class of the test set',
          'B': 'b  2010-2018 baseline: Intra/Inter-subject\n    (training-population coding)',
          'C': 'c  2010-2018 baseline:\n    cross-validation scheme'}
fig, axes = plt.subplots(1, 3, figsize=(17, 6.8), gridspec_kw={'width_ratios': [1, 0.8, 1.15], 'wspace': 0.75})
for ax, (key, sub) in zip(axes, agg.groupby(agg.panel.str[0])):
    sub = sub.sort_values('n')
    era = sub.era.iloc[0]; den = int(sub.denominator.iloc[0])
    ax.barh(sub.plot_category, sub.share * 100, color=era_color[era], edgecolor='black', lw=0.6)
    for y, (s, n) in enumerate(zip(sub.share, sub.n)):
        ax.text(s * 100 + 1, y, f"{n} ({s * 100:.1f}%)", va='center', fontsize=10)
    ax.set_xlim(0, max(sub.share) * 100 * 1.45)
    ax.set_xlabel(f'Share of coded records (%), n = {den}')
    ax.set_title(titles[key], loc='left', fontsize=12)
    ax.tick_params(axis='y', labelsize=10.5)

save_figure(fig, '../fig_sec2_split_protocol_prevalence.png')
print('saved ../fig_sec2_split_protocol_prevalence.png')
