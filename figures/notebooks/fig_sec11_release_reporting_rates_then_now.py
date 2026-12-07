# %% [markdown]
# # Release and reporting rates: 2010-2018 baseline and 2019-2026 evidence corpus
# Data: figure table `fig:sec11-release-reporting-rates-then-now` (18 rows). Baseline rows are the
# dl-eeg-review human coding of 156 rows; 2019-2026 rows come from paper records (n=1948, one count per DOI);
# fm_release_status uses the FM-applicable subset (n=595). Three panels, each with its own denominator and
# instrument; no cross-panel differences are drawn. Licence rows are not plotted (field coded in only two
# topical subcorpora, so no valid share can be computed). The baseline statistical-analysis item is split as recounted
# from the dl-eeg-review data items: test named 27, 'No' 125, blank or not mentioned 4.

# %%
import sys
sys.path.insert(0, '.')
import pandas as pd
import matplotlib.pyplot as plt
from shared_style import ERA_COLORS, VERDICT_COLORS, VERDICT_HATCH, COLORS, apply_style_print, save_figure, add_panel_label
apply_style_print()
df = pd.read_csv('../data/fig_sec11_release_reporting_rates_then_now_data.csv')
print('rows loaded:', len(df))

# %%
plotted = df[df['item'] != 'licence'].copy()
print('rows after dropping licence rows:', len(plotted), '| licence rows held for caption only:', int((df['item'] == 'licence').sum()))
POS = {'Yes', 'Yes (test named)', 'yes', 'reported'}
NEG = {'No', 'no', 'not_reported'}
def cat_kind(c):
    if c in POS: return 'reported'
    if c in NEG: return 'not_reported'
    if c == 'contradicted': return 'contradicted'
    return 'unclear'
plotted['kind'] = plotted['category'].map(cat_kind)
panels = [
    ('A', 'Baseline corpus 2010-2018\n(dl-eeg-review, human-coded, n = 156)', ['baseline_code_available', 'baseline_statistical_testing'], ERA_COLORS['baseline_2010_2018']),
    ('B', 'Evidence corpus 2019-2026\n(paper records, n = 1948)', ['code_public', 'weights_public'], ERA_COLORS['corpus_2019_2026']),
    ('C', 'FM-applicable subset 2019-2026\n(checklist item, n = 595)', ['fm_release_status'], ERA_COLORS['corpus_2019_2026']),
]
NICE = {'baseline_code_available': 'Code available', 'baseline_statistical_testing': 'Statistical analysis\nof performance',
        'code_public': 'Code public', 'weights_public': 'Weights public', 'fm_release_status': 'Release status\n(weights/code/licence)'}
for p in panels:
    sub = plotted[plotted['item'].isin(p[2])]
    print(p[0], sub.groupby(['item', 'kind'])['n'].sum().to_dict())

# %%
fig, axes = plt.subplots(3, 1, figsize=(7.2, 6.6), gridspec_kw={'height_ratios': [2, 2, 1.2], 'hspace': 1.35})
order = ['reported', 'not_reported', 'contradicted', 'unclear']
for ax, (letter, title, items, col) in zip(axes, panels):
    for yi, item in enumerate(items):
        sub = plotted[plotted['item'] == item]
        denom = int(sub['denominator'].iloc[0])
        left = 0.0
        for kind in order:
            n = int(sub.loc[sub['kind'] == kind, 'n'].sum())
            if n == 0:
                continue
            w = n / denom
            face = col if kind == 'reported' else VERDICT_COLORS[kind]
            ax.barh(yi, w, left=left, color=face, hatch=VERDICT_HATCH[kind], edgecolor=COLORS['gray_700'], linewidth=0.5, height=0.62)
            if w > 0.06:
                ax.text(left + w / 2, yi, f'{n}', ha='center', va='center', fontsize=7,
                        color='white' if kind == 'reported' and col == ERA_COLORS['baseline_2010_2018'] else COLORS['gray_900'],
                        bbox=None if kind == 'reported' else dict(facecolor='white', edgecolor='none', pad=1.0))
            left += w
        yes = int(sub.loc[sub['kind'] == 'reported', 'n'].sum())
        ax.text(1.01, yi, f'{yes}/{denom}', va='center', fontsize=7, color=COLORS['gray_900'])
    ax.set_yticks(range(len(items)))
    ax.set_yticklabels([NICE[i] for i in items])
    ax.set_xlim(0, 1)
    ax.invert_yaxis()
    ax.set_title(title, loc='left', fontsize=9)
    ax.set_xlabel('Share of coded rows in this panel')
    add_panel_label(ax, letter, x=-0.27, y=1.35, fontsize=11)
from matplotlib.patches import Patch
handles = [Patch(facecolor=ERA_COLORS['baseline_2010_2018'], edgecolor=COLORS['gray_700'], label='yes / reported (baseline)'),
           Patch(facecolor=ERA_COLORS['corpus_2019_2026'], edgecolor=COLORS['gray_700'], label='yes / reported (2019-2026)'),
           Patch(facecolor=VERDICT_COLORS['not_reported'], hatch='//', edgecolor=COLORS['gray_700'], label='no / not reported'),
           Patch(facecolor=VERDICT_COLORS['contradicted'], hatch='xx', edgecolor=COLORS['gray_700'], label='contradicted'),
           Patch(facecolor=VERDICT_COLORS['unclear'], hatch=VERDICT_HATCH['unclear'], edgecolor=COLORS['gray_700'], label='unclear / n/a / blank or not mentioned')]
fig.legend(handles=handles, loc='lower center', ncol=3, fontsize=7, bbox_to_anchor=(0.5, -0.06), frameon=False)

# %%
save_figure(fig, '../fig_sec11_release_reporting_rates_then_now.png')
print('saved ../fig_sec11_release_reporting_rates_then_now.png')
