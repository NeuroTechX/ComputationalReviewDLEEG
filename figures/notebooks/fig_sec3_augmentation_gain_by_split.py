# %% [markdown]
# # Reported augmentation gains, faceted by split protocol
# Data: `fig_sec3_augmentation_gain_by_split_data.csv` — one line per plotted gain with its verbatim source sentence(s).
# Every row is converted to a gain (augmented minus comparator) before plotting. Paired rows are differences of the two
# reported arms; "up to" rows are the source's stated maximum; Yue et al. rows are the stated range across four models.
# No mean, median or regression is computed across rows or across split protocols.

# %%
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from shared_style import COLORS, SPLIT_COLORS, FONT_PT, WIDTH_IN, apply_style_print, save_figure
apply_style_print()
df = pd.read_csv('../data/fig_sec3_augmentation_gain_by_split_data.csv')
print('rows:', len(df), '| studies:', df.cite_key.nunique())
print(df.groupby('panel', sort=False).study_label.count().to_string())

# %%
panels = ['within-subject', 'cross-subject', 'cross-subject AUROC', 'unclear / segment-level']
titles = {'within-subject': 'within-subject split (accuracy gain as stated by source)',
          'cross-subject': 'cross-subject (subject-disjoint) split (balanced-accuracy points)',
          'cross-subject AUROC': 'cross-subject (subject-disjoint) split (AUROC units)',
          'unclear / segment-level': 'unclear or segment-level split (gain as stated: points or %, not specified)'}
marker = {'up to (maximum)': '^', 'paired arms (best condition)': 'o', 'paired arms (learned vs fixed)': 'o',
          'paired arms (mean)': 'o'}
counts = [max(1, (df.panel == p).sum()) for p in panels]
print(dict(zip(panels, counts)))

# %%
fig, axes = plt.subplots(len(panels), 1, figsize=(WIDTH_IN['double_column'], 0.42 * sum(counts) + 2.4),
                         gridspec_kw={'height_ratios': [c + 0.9 for c in counts]})
for ax, p in zip(axes, panels):
    sub = df[df.panel == p].sort_values('order').reset_index(drop=True)
    auroc = p.endswith('AUROC')
    for i, r in sub.iterrows():
        y = len(sub) - 1 - i
        col = SPLIT_COLORS[r.split_protocol]
        if pd.notna(r.gain_low):
            ax.plot([r.gain_low, r.gain_high], [y, y], color=col, lw=2.2, solid_capstyle='butt')
            ax.plot([r.gain_low, r.gain_high], [y, y], ls='', marker='|', ms=9, mew=2, color=col)
            txt = f'{r.gain_low:g} to {r.gain_high:g}'
            xt = r.gain_high
        else:
            unspec = 'not stated' in str(r.unit)  # absolute vs relative unknown: hollow marker, not on the points scale
            ax.plot(r.gain, y, ls='', marker=marker[r.statistic], ms=7, color=('white' if unspec else col), mec=col, mew=1.4)
            txt = f'{r.gain:+.3f}' if auroc else (f'{r.gain:+.2f}' if r.statistic.startswith('paired') else f'{r.gain:+g}')
            xt = r.gain
        flag = ' \u2020' if r.row_status == 'flag_only' else ''
        ax.text(xt, y + 0.05, f'  {txt}; {r.statistic}', va='center', ha='left', fontsize=FONT_PT['annotation'],
                color=COLORS['gray_900'])
        ax.text(-0.02, y, r.study_label + flag, transform=ax.get_yaxis_transform(), ha='right', va='center',
                fontsize=FONT_PT['annotation'])
    ax.axvline(0, color=COLORS['gray_500'], lw=0.8)
    ax.set_ylim(-0.7, len(sub) - 0.3)
    ax.set_yticks([])
    ax.spines['left'].set_visible(False)
    if auroc:
        ax.set_xlim(-0.01, 0.06)
        ax.set_xlabel('gain in AUROC (augmented minus real-only)', fontsize=FONT_PT['axis_label'])
    else:
        ax.set_xlim(-2, 46)
        ax.set_xlabel('reported gain' + (' (balanced-accuracy points)' if p == 'cross-subject' else ' (as stated)'), fontsize=FONT_PT['axis_label'])
    ax.set_title(titles[p], loc='left', fontsize=FONT_PT['title'], color=SPLIT_COLORS['cross-subject' if 'cross' in p else
                 ('within-subject' if p == 'within-subject' else 'unclear')])
handles = [Line2D([], [], marker='o', ls='', color=COLORS['gray_700'], label='paired arms: difference of two reported values'),
           Line2D([], [], marker='^', ls='', color=COLORS['gray_700'], label="'up to' maximum stated by the source (points)"),
           Line2D([], [], marker='^', ls='', mfc='white', mec=COLORS['gray_700'], mew=1.4, label="'up to' maximum in %, absolute or relative not stated"),
           Line2D([], [], marker='|', ms=9, mew=2, ls='-', lw=2.2, color=COLORS['gray_700'], label='range of model-averaged gains across four models'),
           Line2D([], [], ls='', marker='$\u2020$', color=COLORS['gray_900'], label='row carries a caveat (see caption)')]
fig.legend(handles=handles, loc='lower center', ncol=2, frameon=False, bbox_to_anchor=(0.55, 0.0), fontsize=FONT_PT['annotation'])
fig.tight_layout(rect=(0.2, 0.07, 1, 1), h_pad=1.0)

# %%
save_figure(fig, '../fig_sec3_augmentation_gain_by_split.png')
print('saved ../fig_sec3_augmentation_gain_by_split.png')
