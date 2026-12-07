# Figure: THINGS-EEG 200-way zero-shot Top-1 retrieval, within-subject vs cross-subject (section: brain-computer interfaces)
# Data: figure_data_sec7-things-eeg-within-vs-cross-subject.csv (rows copied from the evidence-database comparison
# fig:sec7-things-eeg-within-vs-cross-subject; sources things-eeg-within-subject-top1 and things-eeg-cross-subject-top1).
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.patches import ConnectionPatch
from matplotlib.lines import Line2D
from shared_style import COLORS, SPLIT_COLORS, EVAL_MARKERS, FONT_PT, WIDTH_IN, apply_style_print, save_figure, add_panel_label
apply_style_print()
df = pd.read_csv('../data/figure_data_sec7-things-eeg-within-vs-cross-subject.csv')
print('rows loaded:', len(df))
print('rows excluded_from_plot:', int((df['audit_row_status'] == 'excluded_from_plot').sum()))
df = df[df['audit_row_status'] != 'excluded_from_plot']
print('rows after exclusions:', len(df), '| flag_only rows:', int((df['audit_row_status'] == 'flag_only').sum()))

# %%
# Panel A: within-subject Top-1; Panel B: cross-subject / LOSO Top-1. Tang2026aligning goes to a footnote
# because its headline number does not state Top-1 vs Top-5. No pooled statistic is computed.
axis_rows = df[df['plot_mode'] == 'axis']
footnote = df[df['plot_mode'] == 'footnote']
order = ['Gao2026neuroscience', 'Yadav2026brain', 'Liu2026fsdbn', 'Huang2026sattc']
A = axis_rows[axis_rows['panel'] == 'A_within'].set_index('cite_key')
B = axis_rows[axis_rows['panel'] == 'B_cross'].set_index('cite_key')
labels = {r['cite_key']: r['label'] for _, r in df.iterrows()}
print(A['value_plotted'].to_dict()); print(B['value_plotted'].to_dict()); print('footnote:', footnote[['label', 'value_as_reported']].values.tolist())

# %%
fig, (axA, axB) = plt.subplots(1, 2, figsize=(WIDTH_IN['double_column'], 3.3), gridspec_kw={'wspace': 0.35}, sharey=True)
xpos = {k: i for i, k in enumerate(order)}
def draw(ax, sub, split):
    col = SPLIT_COLORS[split]; marker, filled = EVAL_MARKERS['author-defined/none']
    for k, r in sub.iterrows():
        x = xpos[k]
        ax.plot(x, r['value_plotted'], marker=marker, ms=7, mec=col, mew=1.6, mfc='white', ls='none', zorder=3)
        if r['audit_row_status'] == 'flag_only':
            ax.plot(x, r['value_plotted'], marker='x', ms=9, color=COLORS['flag_marker'], mew=1.4, zorder=4)
        if k == 'Huang2026sattc':
            ax.plot(x, r['value_plotted'], marker='o', ms=12, mec=col, mfc='none', mew=0.8, ls='none', zorder=2)
        ax.annotate(f"{r['value_plotted']:.1f}%", (x, r['value_plotted']), xytext=(0, 8), textcoords='offset points',
                    ha='center', fontsize=FONT_PT['annotation'])
    ax.axhline(0.5, color=COLORS['chance_line'], lw=1, ls='--', zorder=1)
    ax.set_xticks(range(len(order))); ax.set_xticklabels([labels[k].replace(' et al.', '\net al.').replace(' and ', '\nand ').replace(' 2026',
            '\n2026') for k in order], fontsize=FONT_PT['tick'] - 0.5)
    ax.set_xlim(-0.5, len(order) - 0.5)
draw(axA, A, 'within-subject'); draw(axB, B, 'cross-subject')
for a in (axA, axB): a.patch.set_alpha(0)
axA.set_ylim(0, 80)  # common y-axis for both panels; no cross-panel connectors
axB.tick_params(labelleft=True)
axA.text(-0.45, 1.5, 'chance 0.5%', ha='left', fontsize=FONT_PT['annotation'] - 1, color=COLORS['chance_line'])
axB.text(-0.45, 1.5, 'chance 0.5%', ha='left', fontsize=FONT_PT['annotation'] - 1, color=COLORS['chance_line'])
axA.set_ylabel('Top-1 accuracy (%), 200-way zero-shot')
axA.set_title('Within-subject', fontsize=FONT_PT['title'], loc='left')
axB.set_title('Cross-subject (LOSO or subject-independent)', fontsize=FONT_PT['title'], loc='left')
axA.text(xpos['Huang2026sattc'], 4, 'no within-subject\nvalue reported', ha='center', fontsize=FONT_PT['annotation'] - 1, color=COLORS['gray_500'])
axB.annotate('test-time calibration\nof frozen encoders', (xpos['Huang2026sattc'], B.loc['Huang2026sattc', 'value_plotted']),
             xytext=(0, 22), textcoords='offset points', ha='center', fontsize=FONT_PT['annotation'] - 1, color=COLORS['gray_700'])
# no connectors across panels: each paper's drop is read from the common y-axis
for t in footnote.itertuples():
    fig.text(0.01, -0.1, f"Not plotted: {t.label} reports {t.value_as_reported} headline zero-shot accuracy, metric level unstated (Top-1 vs Top-5).",
             fontsize=FONT_PT['annotation'] - 0.5, color=COLORS['gray_700'])
handles = [Line2D([], [], marker='o', ls='none', mec=SPLIT_COLORS['within-subject'], mfc='white', mew=1.6, label='within-subject'),
           Line2D([], [], marker='o', ls='none', mec=SPLIT_COLORS['cross-subject'], mfc='white', mew=1.6, label='cross-subject (LOSO or subject-independent)'),
           Line2D([], [], marker='x', ls='none', color=COLORS['flag_marker'], label='flagged split label'),
           Line2D([], [], color=COLORS['chance_line'], ls='--', label='chance')]
fig.legend(handles=handles, loc='upper center', ncol=4, bbox_to_anchor=(0.5, -0.13), frameon=False)
add_panel_label(axA, 'A', x=-0.12, y=1.1, fontsize=FONT_PT['panel_letter'])
add_panel_label(axB, 'B', x=-0.12, y=1.1, fontsize=FONT_PT['panel_letter'])

# %%
save_figure(fig, '../fig_sec7_things_eeg_within_vs_cross_subject.png')
print('saved ../fig_sec7_things_eeg_within_vs_cross_subject.png')
