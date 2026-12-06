# Figure: motor-imagery headline numbers by split and evaluation protocol (section: brain-computer interfaces)
# Data: figure_data_sec7-mi-numbers-moabb-vs-author-defined.csv (rows copied from the evidence database,
# figure_data comparison fig:sec7-mi-numbers-moabb-vs-author-defined, with verbatim value_source_sentence per row).
import pandas as pd
import matplotlib.pyplot as plt
from shared_style import COLORS, SPLIT_COLORS, EVAL_MARKERS, FONT_PT, WIDTH_IN, apply_style_print, save_figure, add_panel_label
apply_style_print()
df = pd.read_csv('../data/figure_data_sec7-mi-numbers-moabb-vs-author-defined.csv')
print('rows loaded:', len(df))
print('rows excluded_from_plot:', int((df['audit_row_status'] == 'excluded_from_plot').sum()))
df = df[df['audit_row_status'] != 'excluded_from_plot']
print('rows after exclusions:', len(df), '| flag_only rows:', int((df['audit_row_status'] == 'flag_only').sum()))

# %%
# Panels: A = BCI IV-2a 4-class accuracy, within-subject or unclear split; B = BCI IV-2a cross-subject accuracy;
# C = rows that cannot share an accuracy axis (AUC, imagined speech, proportion scale), reported as text.
A = df[df['panel'] == 'A'].reset_index(drop=True)
B = df[df['panel'] == 'B'].reset_index(drop=True)
C = df[df['panel'] == 'C'].reset_index(drop=True)
print(A[['label', 'value_plotted', 'split_protocol']].to_string(index=False))
print(B[['label', 'value_plotted', 'class_count']].to_string(index=False))

# %%
import textwrap
from matplotlib.lines import Line2D
fig = plt.figure(figsize=(WIDTH_IN['double_column'], 4.3))
gs = fig.add_gridspec(2, 2, width_ratios=[1.35, 1], height_ratios=[1, 1], hspace=0.7, wspace=0.15)
axA = fig.add_subplot(gs[0, 0]); axB = fig.add_subplot(gs[1, 0], sharex=axA); axC = fig.add_subplot(gs[:, 1])

def draw(ax, sub, title, extra):
    n = len(sub)
    for j, (_, r) in enumerate(sub.iterrows()):
        y = n - 1 - j
        marker, filled = EVAL_MARKERS[r['evaluation_protocol_plotted']]
        col = SPLIT_COLORS[r['split_protocol']]
        if pd.notna(r['chance_pct']) and str(r['chance_pct']) != '':
            ch = float(r['chance_pct'])
            ax.vlines(ch, y - 0.3, y + 0.3, color=COLORS['chance_line'], lw=1.4, zorder=2)
        ax.plot(r['value_plotted'], y, marker=marker, ms=7, mec=col, mew=1.6,
                mfc=col if filled else 'white', ls='none', zorder=3)
        if r['audit_row_status'] == 'flag_only':
            ax.plot(r['value_plotted'], y, marker='x', ms=9, color=COLORS['flag_marker'], mew=1.4, zorder=4)
        ax.text(r['value_plotted'] + 2.5, y, f"{r['value_plotted']:g}%  {extra.get(r['cite_key'], '')}",
                va='center', fontsize=FONT_PT['annotation'] - 0.5, color=COLORS['gray_900'])
    ax.set_yticks(range(n)); ax.set_yticklabels(list(sub['label'])[::-1])
    ax.set_ylim(-0.6, n - 0.4); ax.set_xlim(0, 160); ax.set_xticks([0, 25, 50, 75, 100])
    ax.set_title(title, fontsize=FONT_PT['title'], loc='left')

draw(axA, A, 'BCI IV-2a 4-class: within-subject / unclear',
     {'Ari2023input': 'split unclear', 'Ozkahraman2024performance': 'peak test acc., +3 EOG'})
draw(axB, B, 'BCI IV-2a, cross-subject LOSO\n(class count varies; see ticks)',
     {'Gong2026foundation': '4-class, transductive', 'Sagayaraju2026overcoming': '2-class',
      'Ceperkovic2025zero': '2-class (left vs right)'})
axB.set_xlabel('Reported accuracy (%)')
plt.setp(axA.get_xticklabels(), visible=True)

axC.axis('off')
axC.set_title('    Not on an accuracy axis', fontsize=FONT_PT['title'], loc='left')
blocks = []
for _, r in C.iterrows():
    body = textwrap.fill(r['note'], 44, initial_indent='  ', subsequent_indent='  ')
    tag = textwrap.fill(f"split: {r['split_protocol']}; evaluation: {r['evaluation_protocol_plotted']}", 44,
                        initial_indent='  ', subsequent_indent='  ')
    blocks.append(f"{r['label']}\n{body}\n{tag}")
axC.text(0.02, 0.97, '\n\n'.join(blocks), va='top', ha='left', fontsize=FONT_PT['annotation'] - 0.5,
         transform=axC.transAxes, bbox=dict(boxstyle='round,pad=0.5', fc=COLORS['text_box_fill'], ec=COLORS['gray_300']))

handles = [Line2D([], [], marker='o', ls='none', mec=SPLIT_COLORS[s], mfc='white', mew=1.6, label=s)
           for s in ['within-subject', 'unclear', 'cross-subject']]
handles += [Line2D([], [], marker='o', ls='none', mec='k', mfc='white', label='hollow = author-defined protocol'),
            Line2D([], [], marker='x', ls='none', color=COLORS['flag_marker'], label='flagged value'),
            Line2D([], [], marker='|', ls='none', ms=10, mew=1.4, color=COLORS['chance_line'], label='chance for that row')]
fig.legend(handles=handles, loc='upper center', ncol=3, bbox_to_anchor=(0.5, 0.02), frameon=False)
for a, l in zip([axA, axB, axC], 'ABC'):
    add_panel_label(a, l, x=0.0 if a is axC else -0.42, y=1.045 if a is axC else 1.2, fontsize=FONT_PT['panel_letter'])

# %%
save_figure(fig, '../fig_sec7_mi_numbers_moabb_vs_author_defined.png')
print('saved ../fig_sec7_mi_numbers_moabb_vs_author_defined.png')
