# %% [markdown]
# # Within-paper pairs of split protocols (section 1)
# Data: `../data/fig_sec1_paired_split_protocol_inflation_data.csv` (both arms of each pair, read from each row's
# reported value text), `../data/fig_sec1_paired_split_protocol_inflation_tableC.csv` (panel C) and
# `../data/fig_sec1_paired_split_protocol_inflation_excluded.csv` (rows not plotted, with reason).
# Values stay on each paper's own metric (proportions; percentages divided by 100). Nothing is pooled or averaged
# across papers. Colour = split protocol; hollow circle = author-defined evaluation protocol (all rows).

# %%
import sys
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
sys.path.insert(0, '.')
from shared_style import COLORS, apply_style, save_figure, add_panel_label
apply_style()
d = pd.read_csv('../data/fig_sec1_paired_split_protocol_inflation_data.csv')
tc = pd.read_csv('../data/fig_sec1_paired_split_protocol_inflation_tableC.csv')
ex = pd.read_csv('../data/fig_sec1_paired_split_protocol_inflation_excluded.csv')
print('arm rows loaded:', len(d), '| papers plotted:', d.cite_key.nunique(), '| table rows:', len(tc), '| papers excluded:', len(ex))
print(ex[['cite_key', 'reason']].to_string(index=False))
print('evaluation protocol classes:', sorted(d.evaluation_protocol_class.unique()))
print('flag_only rows (plotted with caveat):', sorted(d[d.audit_row_status == 'flag_only'].cite_key.unique()))

# %%
split_col = {'pooled': COLORS['split_pooled'], 'within-subject': COLORS['split_within_subject'],
             'cross-subject': COLORS['split_cross_subject']}
labels = d.groupby('cite_key').study_label.first().to_dict()  # from the author-name table

def draw_panel(ax, sub):
    groups = list(dict.fromkeys(zip(sub.cite_key, sub.sub_pair.fillna(''))))
    yt, yl = [], []
    for k, (ck, sp) in enumerate(groups[::-1]):
        y = k
        g = sub[(sub.cite_key == ck) & (sub.sub_pair.fillna('') == sp)]
        xs = []
        for j, (_, r) in enumerate(g.iterrows()):
            c = split_col[r.split_class]
            off = 0.0 if len(g) == 2 else (-0.12 + 0.12 * j)
            yy = y + off
            if not np.isnan(r.range_lo):
                ax.plot([r.range_lo, r.range_hi], [yy, yy], color=c, linewidth=4, alpha=0.55, solid_capstyle='butt')
                xm = r.point if not np.isnan(r.point) else (r.range_lo + r.range_hi) / 2
            else:
                xm = r.point
            if not np.isnan(r.point):
                ax.plot(r.point, yy, marker='o', markersize=8, markerfacecolor='white', markeredgecolor=c,
                        markeredgewidth=1.0 if r.quoted_arm else 2.0, linestyle='none', alpha=0.6 if r.quoted_arm else 1)
            xs.append(xm)
            lab = r.arm
            ax.annotate(lab, (xm, yy), textcoords='offset points', xytext=(0, 7 if j % 2 == 0 else -13), ha='center',
                        fontsize=8, color=COLORS['gray_700'])
        ax.plot([min(xs), max(xs)], [y, y], color=COLORS['gray_300'], linewidth=1, zorder=0)
        ch = g.chance.dropna()
        if len(ch):
            ax.plot([ch.iloc[0]] * 2, [y - 0.3, y + 0.3], color=COLORS['gray_900'], linewidth=1.2)
        metric = g.metric.iloc[0]
        yt.append(y); yl.append(f'{labels[ck]}\n{metric}')
    ax.set_yticks(yt); ax.set_yticklabels(yl, fontsize=9)
    ax.set_xlim(0, 1.05); ax.set_ylim(-0.7, len(groups) - 0.3)
    ax.set_xlabel("Reported value on the paper's own metric (proportion)")

fig = plt.figure(figsize=(14, 12))
gs = fig.add_gridspec(3, 1, height_ratios=[3.3, 1.3, 0.9], hspace=0.42)
axA = fig.add_subplot(gs[0]); axB = fig.add_subplot(gs[1]); axC = fig.add_subplot(gs[2])
draw_panel(axA, d[d.panel == 'A'])
axA.set_title('A  Pooled, epoch, segment or window-level split against a subject-disjoint split, same data', loc='left', fontsize=12)
draw_panel(axB, d[d.panel == 'B'])
axB.set_title('B  Within-subject against cross-subject evaluation, same data', loc='left', fontsize=12)
from matplotlib.lines import Line2D
h = [Line2D([], [], marker='o', markerfacecolor='white', markeredgecolor=split_col[s], markeredgewidth=2, linestyle='none',
            label=s + (' (pooled, epoch, segment or window)' if s == 'pooled' else '')) for s in split_col]
h += [Line2D([], [], color=COLORS['gray_900'], linewidth=1.2, label='chance level (binary or balanced classes)'),
      Line2D([], [], color=COLORS['gray_500'], linewidth=4, alpha=0.55, label='reported range or 95% CI')]
axA.legend(handles=h, loc='upper left', fontsize=9, title='split protocol (all: author-defined evaluation)', title_fontsize=9)
axC.axis('off')
rows = [[r.study_label, r.task, f'{r.value_all_pct:.2f}%', f'{r.value_validity1_pct:.2f}%', r.note]
        for _, r in tc.iterrows()]
t = axC.table(cellText=rows, colLabels=['Study', 'Task', 'Mean accuracy,\nall reviewed studies',
              'Mean accuracy, Validity 1\n(subject-independent) studies', 'Note'],
              colWidths=[0.16, 0.12, 0.22, 0.3, 0.2], loc='upper center', cellLoc='left')
t.auto_set_font_size(False); t.set_fontsize(9.5)
for (i, j), c in t.get_celld().items():
    c.set_edgecolor(COLORS['gray_300']); c.set_height(0.40 if i == 0 else 0.26)
    if i == 0:
        c.set_facecolor(COLORS['table_header']); c.get_text().set_fontweight('bold')
axC.set_title('C  Not a same-data split manipulation: cross-study means by validity tier of a scoping review', loc='left', fontsize=12)
fig.text(0.01, 0.06, '* value reported in the paper\'s abstract. The epoch-level arm of the AD vs HC federated study is a reported range (89-97%); its FedProx subject-level value carries ±14.3%.\n† preprint value: Lin et al. 2026 is an arXiv preprint; the Li and Tao 2026 values are from the first arXiv version (the published version reports LOSO only). No chance tick for sleep staging (imbalanced classes).',
         fontsize=9, color=COLORS['gray_700'])

# %%
save_figure(fig, '../fig_sec1_paired_split_protocol_inflation.png')
print('saved ../fig_sec1_paired_split_protocol_inflation.png')
