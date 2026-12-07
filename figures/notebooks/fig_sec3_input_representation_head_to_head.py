# %% [markdown]
# # Within-paper input-representation contrasts (section: input representations and preprocessing)
# Data: `fig_sec3_input_representation_head_to_head_data.csv` — one line per plotted arm, each with its verbatim
# value_source_sentence. Only rows that report a matched contrast inside one paper under one protocol are plotted.
# Li2018deep (single-lead ECG) is excluded; single-value rows are reported in a text table in the section.
# No value is pooled, averaged or compared across papers.

# %%
import pandas as pd
import matplotlib.pyplot as plt
from shared_style import COLORS, SPLIT_COLORS, EVAL_MARKERS, FONT_PT, WIDTH_IN, apply_style_print, save_figure
apply_style_print()
df = pd.read_csv('../data/fig_sec3_input_representation_head_to_head_data.csv', dtype={'value_str': str})
print('rows (arms):', len(df), '| studies:', df.cite_key.nunique())
print(df.groupby('cite_key').row_status.first().to_string())

# %%
studies = df.sort_values('order').drop_duplicates('cite_key')[['order', 'cite_key', 'study_label', 'unit', 'chance',
                                                            'chance_note', 'split_protocol', 'evaluation_protocol',
                                                            'row_status', 'contrast_type']].reset_index(drop=True)
print(studies[['study_label', 'split_protocol', 'evaluation_protocol', 'row_status']].to_string())

# %%
n = len(studies)
fig, axes = plt.subplots(n, 1, figsize=(WIDTH_IN['double_column'], 1.15 * n + 0.7))
for ax, (_, s) in zip(axes, studies.iterrows()):
    arms = df[df.cite_key == s.cite_key].sort_values('value')
    col = SPLIT_COLORS[s.split_protocol]
    mk, filled = EVAL_MARKERS[s.evaluation_protocol]
    lo, hi = arms.value.min(), arms.value.max()
    pct = s.unit.startswith('accuracy')
    xmin, xmax, ticks = (0, 112, range(0, 101, 20)) if pct else (0.40, 0.72, [0.40, 0.45, 0.50, 0.55, 0.60, 0.65, 0.70])
    ax.plot([lo, hi], [0, 0], color=col, lw=1.5, zorder=1)
    for _, a in arms.iterrows():
        ax.scatter(a.value, 0, s=40, marker=mk, facecolor=col if filled else 'white', edgecolor=col, lw=1.4, zorder=3)
    top = arms.iloc[-1]; rest = arms.iloc[:-1]
    left_txt = f"{rest.arm.iloc[0]}: " + ' | '.join(rest.value_str)
    ax.text(lo - 0.012 * (xmax - xmin), 0, left_txt, ha='right', va='center', fontsize=FONT_PT['annotation'])
    ax.text(hi + 0.012 * (xmax - xmin), 0, f'{top.arm}: {top.value_str}', ha='left', va='center', fontsize=FONT_PT['annotation'])
    if pd.notna(s.chance):
        ax.plot([s.chance, s.chance], [-1.7, -0.35], color=COLORS['chance_line'], ls=':', lw=1.0, zorder=0)
        ax.text(s.chance, -1.65, f' chance {s.chance:g}%', fontsize=FONT_PT['annotation'], color=COLORS['chance_line'],
                ha='left', va='bottom')
    ax.set_xlim(xmin, xmax); ax.set_xticks(list(ticks))
    ax.set_ylim(-1.7, 1); ax.set_yticks([]); ax.spines['left'].set_visible(False)
    flag = ' \u2020' if s.row_status == 'flag_only' else ''
    unit_note = '' if pd.notna(s.chance) else f'; chance: {s.chance_note}'
    ax.set_title(f'{s.study_label}{flag}: {s.contrast_type}\n'
                 f'split: {s.split_protocol}; evaluation: {s.evaluation_protocol}; '
                 f'within-paper difference {hi - lo:+.3g} {"pp" if pct else "score units"}',
                 loc='left', fontsize=FONT_PT['annotation'], pad=2)
    ax.set_xlabel(s.unit + unit_note, fontsize=FONT_PT['annotation'], labelpad=1)
from matplotlib.lines import Line2D
handles = [Line2D([], [], marker='o', ls='', markerfacecolor='white', markeredgecolor=SPLIT_COLORS[k], markeredgewidth=1.4,
                  label=f'split: {k}') for k in ['within-subject', 'cross-subject', 'unclear']]
handles += [Line2D([], [], marker='o', ls='', markerfacecolor='white', markeredgecolor=COLORS['gray_700'], label='author-defined evaluation'),
            Line2D([], [], marker='v', ls='', markerfacecolor=COLORS['gray_700'], markeredgecolor=COLORS['gray_700'], label='named benchmark (EEG-Bench)'),
            Line2D([], [], ls=':', color=COLORS['chance_line'], label='chance level'),
            Line2D([], [], ls='', marker='$\u2020$', color=COLORS['gray_900'], label='row carries a caveat (see caption)')]
fig.legend(handles=handles, loc='lower center', ncol=4, frameon=False, bbox_to_anchor=(0.5, 0.0), fontsize=FONT_PT['annotation'])
fig.tight_layout(rect=(0, 0.07, 1, 1), h_pad=0.6)

# %%
save_figure(fig, '../fig_sec3_input_representation_head_to_head.png')
print('saved ../fig_sec3_input_representation_head_to_head.png')
