# %% [markdown]
# # Compact CNN baselines versus newer architectures, separated by split protocol
# Values are as reported in each source paper (value_source_sentence column of the data file).
# Panel a: BCI IV-2a 4-class motor imagery, cross-subject. Panel b: BCI IV-2a, split protocol not stated.
# Panel c: other-paradigm cross-subject rows, shown as a table because task, chance level, population or modality differ.
# Two rows (an average rank and a literature-characterised range) are not accuracies and are reported in text only.
# No mean, median or regression is computed across papers or protocols.

# %%
import sys; sys.path.insert(0, '.')  # shared_style.py sits next to this notebook
import pandas as pd
import matplotlib.pyplot as plt
from shared_style import COLORS, SPLIT_COLORS, apply_style, add_panel_label
apply_style()
DATA = '../data/fig_sec4_eegnet_baseline_protocol_matching_data.csv'
d = pd.read_csv(DATA)
print('rows total:', len(d))
print(d.groupby(['panel', 'row_status']).size())
plotted = d[d.panel.isin(['A', 'B'])]
print('rows drawn on an accuracy axis:', len(plotted), '| table rows:', int((d.panel == 'C').sum()),
      '| text-only rows (not plotted):', int((d.panel == 'text_only').sum()))

# %%
def dot_panel(ax, sub, split_key, title):
    # one row per (study, model); models from the same paper are joined by a grey line
    sub = sub.copy(); sub['value'] = sub['value'].astype(float)
    ylabels, pos, y = [], [], 0.0
    for st in list(dict.fromkeys(sub['study'])):
        rows = sub[sub.study == st]
        ys = []
        for _, r in rows.iterrows():
            baseline = r['role'].startswith('compact CNN')
            ax.scatter(r['value'], y, s=70, marker='o', zorder=3, linewidths=1.6,
                       facecolor='white', edgecolor=SPLIT_COLORS[split_key])
            if baseline:
                ax.scatter(r['value'], y, s=14, marker='o', zorder=4, color=SPLIT_COLORS[split_key])
            flag = '*' if r['row_status'] in ('flag_only', 'corrected') else ''
            ax.annotate(f"{r['value']:g}{flag}", (r['value'], y), xytext=(8, 0),
                        textcoords='offset points', va='center', fontsize=8.5)
            ylabels.append(f"{st}: {r['model']}"); pos.append(y); ys.append(y); y += 1
        if len(ys) > 1:
            ax.plot(rows['value'].tolist(), ys, color=COLORS['gray_300'], lw=1.2, zorder=1)
        y += 0.5
    ax.set_yticks(pos); ax.set_yticklabels(ylabels, fontsize=9)
    ax.axvline(25, color=COLORS['gray_500'], ls='--', lw=1)
    ax.text(25.6, pos[-1] + 0.5, 'chance (25%)', fontsize=8, color=COLORS['gray_500'], va='center')
    ax.set_ylim(pos[-1] + 0.9, -0.6)
    ax.set_xlim(20, 82); ax.set_xlabel('reported accuracy (%)', fontsize=10)
    ax.set_title(title, fontsize=10.5, color=SPLIT_COLORS[split_key])

fig = plt.figure(figsize=(12, 6.2))
gs = fig.add_gridspec(2, 2, height_ratios=[1, 0.85], hspace=0.5, wspace=0.85)
axA = fig.add_subplot(gs[0, 0]); axB = fig.add_subplot(gs[0, 1]); axC = fig.add_subplot(gs[1, :])
dot_panel(axA, d[d.panel == 'A'], 'cross-subject', 'BCI IV-2a, 4-class MI: cross-subject')
dot_panel(axB, d[d.panel == 'B'], 'unclear', 'BCI IV-2a, 4-class MI: split not stated')
axA.text(0.12, 0.30, 'AMEEGNet within-subject\naccuracy 81.17 not drawn\n(different split)', transform=axA.transAxes,
         ha='left', fontsize=8, color=COLORS['gray_700'])

# Panel c: table of other-paradigm cross-subject rows
axC.axis('off')
tab = d[d.panel == 'C'][['study', 'model', 'task', 'chance_level', 'population', 'modality', 'metric', 'value', 'notes']]
tab.columns = ['study', 'model', 'task', 'chance', 'population', 'modality', 'metric', 'value', 'note']
t = axC.table(cellText=tab.values, colLabels=tab.columns, loc='center', cellLoc='left', colLoc='left')
t.auto_set_font_size(False); t.set_fontsize(7.5); t.scale(1, 1.55)
t.auto_set_column_width(col=list(range(tab.shape[1])))
for (r_, c_), cell in t.get_celld().items():
    cell.set_edgecolor(COLORS['gray_300'])
    if r_ == 0:
        cell.set_text_props(weight='bold'); cell.set_facecolor(COLORS['gray_100'])
axC.set_title('Other paradigms, cross-subject (author-defined protocols): not placed on an accuracy axis',
              fontsize=10.5, color=SPLIT_COLORS['cross-subject'])
for ax, lab in [(axA, 'a'), (axB, 'b'), (axC, 'c')]:
    add_panel_label(ax, lab, x=0.0 if ax is axC else -0.62, y=1.12, fontsize=12)
fig.text(0.01, 0.03, 'Open circles: author-defined evaluation protocols. Filled centre: compact-CNN (EEGNet) baseline. '
         '* row flagged or split corrected (see caption).', fontsize=8, color=COLORS['gray_700'])

# %%
fig.savefig('../fig_sec4_eegnet_baseline_protocol_matching.png', dpi=300, bbox_inches='tight', facecolor='white', pad_inches=0.3)
fig
