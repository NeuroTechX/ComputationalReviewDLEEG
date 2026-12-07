# %% [markdown]
# # Release and reporting rates from independent literature audits (table-form figure)
# Data: figure table `fig:sec11-literature-audit-rates` (10 rows from two audit tables; one further row on a
# quarantined DOI had already been removed upstream). One row per audit, grouped by theme. Each row states the
# quantity in words, the value as reported, its denominator and unit, the domain and whether the value is primary.
# No common scale, polarity recoding or pooled estimate is drawn. Rows flagged `excluded_from_plot` are not drawn;
# rows flagged `flag_only` are drawn with a caveat mark.

# %%
import sys
sys.path.insert(0, '.')
import textwrap
import pandas as pd
import matplotlib.pyplot as plt
from shared_style import SCOPE_COLORS, COLORS, apply_style_print, save_figure
apply_style_print()
df = pd.read_csv('../data/fig_sec11_literature_audit_rates_data.csv')
print('rows loaded:', len(df))

# %%
excluded = df[df['audit_row_status'] == 'excluded_from_plot']
tab = df[df['audit_row_status'] != 'excluded_from_plot'].copy()
print('rows excluded from plot:', list(excluded['cite_key']))
print('rows drawn:', len(tab), '| flag_only:', list(tab.loc[tab['audit_row_status'] == 'flag_only', 'cite_key']))
theme_order = ['a. Code, data and outcome sharing', 'b. Evaluation leakage', 'c. Reporting and documentation', 'd. Baseline strength']
tab['theme'] = pd.Categorical(tab['theme'], theme_order, ordered=True)
tab = tab.sort_values(['theme', 'label'])
def mark(r):
    m = r['label']
    if r['scope'] == 'non-EEG':
        m += ' \u2020'
    if r['audit_row_status'] == 'flag_only':
        m += ' *'
    return m
tab['audit'] = tab.apply(mark, axis=1)

# %%
cols = ['audit', 'quantity_words', 'value_as_reported', 'denominator_unit', 'domain', 'source_type']
heads = ['Audit', 'Quantity (audit definition)', 'Value as reported', 'Denominator', 'Domain', 'Source']
wrap = [15, 30, 15, 13, 17, 13]
xpos = [0.0, 0.145, 0.445, 0.6, 0.735, 0.885]
line_h = 0.024
fig, ax = plt.subplots(figsize=(8.8, 7.4))
ax.axis('off')
ax.set_xlim(0, 1); ax.set_ylim(0, 1)
y = 0.98
ax.add_patch(plt.Rectangle((0, y - line_h * 1.4), 1.0, line_h * 1.4, color=COLORS['gray_700'], lw=0))
for x, h in zip(xpos, heads):
    ax.text(x + 0.005, y - line_h * 0.7, h, fontsize=7, weight='bold', color='white', va='center')
y -= line_h * 1.6
for th in theme_order:
    sub = tab[tab['theme'] == th]
    if sub.empty:
        continue
    ax.add_patch(plt.Rectangle((0, y - line_h * 1.1), 1.0, line_h * 1.1, color=COLORS['gray_100'], lw=0))
    ax.text(0.005, y - line_h * 0.55, th, fontsize=7.5, weight='bold', va='center', color=COLORS['gray_900'])
    y -= line_h * 1.3
    for _, r in sub.iterrows():
        cells = [textwrap.wrap(str(r[c]), w) for c, w in zip(cols, wrap)]
        n = max(len(c) for c in cells)
        col = SCOPE_COLORS['non-EEG'] if r['scope'] == 'non-EEG' else COLORS['gray_900']
        for x, lines in zip(xpos, cells):
            ax.text(x + 0.005, y - 0.004, '\n'.join(lines), fontsize=7, va='top', color=col, linespacing=1.25)
        y -= line_h * n + 0.012
        ax.plot([0, 1], [y + 0.005, y + 0.005], color=COLORS['gray_300'], lw=0.4)
ax.text(0.0, y - 0.01, '\u2020 non-EEG audit (grey, context only).  * value carries a caveat (see caption).\n'
        'No common scale or pooled value: quantities differ in definition, polarity and unit of n.', fontsize=7,
        color=COLORS['gray_700'], va='top')
print('table rows drawn:', len(tab))

# %%
save_figure(fig, '../fig_sec11_literature_audit_rates.png')
print('saved ../fig_sec11_literature_audit_rates.png')
