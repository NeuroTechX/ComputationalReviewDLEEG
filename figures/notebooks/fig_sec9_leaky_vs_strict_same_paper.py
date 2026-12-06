# %% [markdown]
# # Paired leaky vs strict evaluation within each paper (section: transfer and generalisation)
# Source: cluster_09 figure_data `leaky-vs-strict-split-same-paper-frame5` and
# `leakage-gap-pooled-vs-subject-disjoint-frame2` (7 rows, none excluded under the quarantine rule).
# Every plotted value is copied from the row's `value` / comparator field and checked against the
# verbatim source sentence in `fig_sec9_leaky_vs_strict_same_paper_source_rows.csv`.
# No value is pooled across papers. Flag-only rows: Ugail2026quantifying and Zhou2026preventing
# (sample-size field refers to a different cohort; n is not plotted) and Sibisanu2026high
# (leaky value is a range over 14 models; drawn as an interval).

# %%
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from shared_style import COLORS, SPLIT_COLORS, apply_style_print, save_figure, add_panel_label

apply_style_print()
LABELS = {'Ugail2026quantifying': 'Ugail et al. 2026', 'Aggul2026window': 'Aggul 2026', 'Geethapriya2026subject': 'Geethapriya and Pattabiraman 2026', 'Sibisanu2026high': 'Sibisanu et al. 2026', 'Duarte2026disentangling': 'Duarte et al. 2026', 'Wang2024causes': 'Wang et al. 2024', 'Zhou2026preventing': 'Zhou et al. 2026'}  # author-year labels
src = pd.read_csv('../data/fig_sec9_leaky_vs_strict_same_paper_source_rows.csv')
tab = pd.read_csv('../data/fig_sec9_leaky_vs_strict_same_paper_plot_table.csv', dtype={'value_str': str})
print('source rows:', len(src), '| excluded rows: 0 | plotted values:', len(tab))
print('row status:', src['audit_row_status'].fillna('clean').value_counts().to_dict())
# check every plotted, non-derived value occurs in its source text
for _, r in tab.iterrows():
    s = src[src.cite_key == r.cite_key]
    txt = ' '.join(s['value'].astype(str)) + ' ' + ' '.join(s['value_source_sentence']) + ' ' + ' '.join(s['extra_fields_json'].fillna(''))
    assert str(r.value_str) in txt, (r.cite_key, r.value_str)
print('all plotted values found verbatim in source rows')

# %%
LEAKY = SPLIT_COLORS['pooled']
STRICT = SPLIT_COLORS['cross-subject']
fig = plt.figure(figsize=(7.2, 6.0))
gs = fig.add_gridspec(2, 3, height_ratios=[1.1, 1], hspace=1.0, wspace=0.8)

def dumbbell(ax, rows, xlabel, xlim):
    labels = []
    for y, (key, g) in enumerate(rows):
        g = g.set_index('arm')
        if 'strict_low' in g.index:  # both arms reported as ranges over models: draw two offset bars, no connector
            lo, hi = g.loc['leaky_low', 'value'], g.loc['leaky_high', 'value']
            slo, shi = g.loc['strict_low', 'value'], g.loc['strict_high', 'value']
            ax.plot([lo, hi], [y + 0.16, y + 0.16], color=LEAKY, lw=3.2, solid_capstyle='butt', zorder=2, alpha=0.85)
            ax.plot([slo, shi], [y - 0.16, y - 0.16], color=STRICT, lw=3.2, solid_capstyle='butt', zorder=2, alpha=0.85)
            ax.annotate(f"{g.loc['leaky_low','value_str']}–{g.loc['leaky_high','value_str']}", ((lo+hi)/2, y + 0.16), xytext=(0, 5), textcoords='offset points', ha='center', fontsize=7, color=LEAKY)
            ax.annotate(f"{g.loc['strict_low','value_str']}–{g.loc['strict_high','value_str']}", (slo, y - 0.16), xytext=(-4, 0), textcoords='offset points', ha='right', va='center', fontsize=7, color=STRICT)
            ax.text(xlim[0], y + 0.42, LABELS.get(key, key), fontsize=7, ha='left', va='bottom', color=COLORS['gray_700'])
            continue
        st = g.loc['strict', 'value']
        if 'leaky' in g.index:
            lk = g.loc['leaky', 'value']
            ax.plot([st, lk], [y, y], color=COLORS['slope_gray'], lw=1.0, zorder=1)
            ax.scatter([lk], [y], s=34, facecolor='white', edgecolor=LEAKY, lw=1.6, zorder=3)
            ax.annotate(f"{g.loc['leaky','value_str']}", (lk, y), xytext=(0, 6), textcoords='offset points', ha='center', fontsize=7, color=LEAKY)
        else:
            lo, hi = g.loc['leaky_low', 'value'], g.loc['leaky_high', 'value']
            ax.plot([st, lo], [y, y], color=COLORS['slope_gray'], lw=1.0, zorder=1)
            ax.plot([lo, hi], [y, y], color=LEAKY, lw=3.2, solid_capstyle='butt', zorder=2, alpha=0.85)
            ax.annotate(f"{g.loc['leaky_low','value_str']}–{g.loc['leaky_high','value_str']}", ((lo+hi)/2, y), xytext=(0, 6), textcoords='offset points', ha='center', fontsize=7, color=LEAKY)
        ax.scatter([st], [y], s=34, facecolor='white', edgecolor=STRICT, lw=1.6, zorder=3)
        ax.annotate(f"{g.loc['strict','value_str']}", (st, y), xytext=(0, -11), textcoords='offset points', ha='center', fontsize=7, color=STRICT)
        lab = LABELS.get(key, key) + ('\u2020' if key == 'Geethapriya2026subject' else '')
        ax.text(xlim[0], y + 0.42, lab, fontsize=7, ha='left', va='bottom', color=COLORS['gray_700'])
    ax.set_yticks([])
    ax.spines['left'].set_visible(False)
    ax.set_ylim(-0.6, len(rows) - 0.05)
    ax.set_xlim(*xlim)
    ax.set_xlabel(xlabel)

axA1 = fig.add_subplot(gs[0, 0]); axA2 = fig.add_subplot(gs[0, 1]); axA3 = fig.add_subplot(gs[0, 2])
dumbbell(axA1, list(tab[tab.panel == 'A_AUC'].groupby('cite_key')), 'AUC (subject level)', (0.9, 1.02))
barows = [(k, tab[(tab.panel == 'A_BA') & (tab.cite_key == k)]) for k in ['Aggul2026window', 'Sibisanu2026high']]
dumbbell(axA2, barows, 'Balanced accuracy (%)', (50, 100))
accrows = [(k, tab[(tab.panel == 'A_ACC') & (tab.cite_key == k)]) for k in ['Geethapriya2026subject']]
dumbbell(axA3, accrows, 'Accuracy (%)', (50, 100))
axA1.set_title('AUC', fontsize=9); axA2.set_title('Balanced accuracy', fontsize=9); axA3.set_title('Accuracy', fontsize=9)
add_panel_label(axA1, 'A', x=-0.08, y=1.22, fontsize=11)

# Panel B: deltas only (own metric per paper)
axB1 = fig.add_subplot(gs[1, 0]); axB2 = fig.add_subplot(gs[1, 1])
d = tab[(tab.panel == 'B_delta') & (tab.cite_key == 'Duarte2026disentangling')]
axB1.barh([0], d['value'], color=SPLIT_COLORS['multiple/paired'], height=0.35)
axB1.set_ylim(-0.8, 0.8)
axB1.set_yticks([]); axB1.set_title(LABELS['Duarte2026disentangling'], fontsize=8)
axB1.set_xlim(0, 10); axB1.set_xlabel('Accuracy decrease, intra- to\ninter-subject (pp)', fontsize=8)
axB1.annotate(d['value_str'].iloc[0], (d['value'].iloc[0], 0), xytext=(3, 0), textcoords='offset points', va='center', fontsize=7)
w = tab[(tab.panel == 'B_delta') & (tab.cite_key == 'Wang2024causes')]
axB2.barh([0, 1], w['value'], color=SPLIT_COLORS['multiple/paired'], height=0.45)
axB2.set_yticks([0, 1]); axB2.set_yticklabels(['SCPS', 'MCPS'], fontsize=7)
axB2.set_xlim(0, 40); axB2.set_xlabel('F1 decrease, subject-dependent\nto subject-independent (F1 points)', fontsize=8)
axB2.set_title(LABELS['Wang2024causes'], fontsize=8)
for y, (v, s) in enumerate(zip(w['value'], w['value_str'])):
    axB2.annotate(s, (v, y), xytext=(3, 0), textcoords='offset points', va='center', fontsize=7)
add_panel_label(axB1, 'B', x=-0.08, y=1.3, fontsize=11)

# Panel C: different leakage mechanism, both arms on an independent test cohort
axC = fig.add_subplot(gs[1, 2])
z = tab[tab.panel == 'C_stage'].set_index('arm')
xs = [0, 1]; vals = [z.loc['strict_isolation', 'value'], z.loc['leaky_between_stages', 'value']]
axC.plot(xs, vals, color=COLORS['slope_gray'], lw=1.0)
axC.scatter([0], [vals[0]], s=34, facecolor='white', edgecolor=STRICT, lw=1.6, zorder=3)
axC.scatter([1], [vals[1]], s=34, facecolor='white', edgecolor=LEAKY, lw=1.6, zorder=3)
for x, v, s in zip(xs, vals, [z.loc['strict_isolation', 'value_str'], z.loc['leaky_between_stages', 'value_str']]):
    axC.annotate(s, (x, v), xytext=(7, 0), textcoords='offset points', va='center', fontsize=7)
axC.set_xticks(xs); axC.set_xticklabels(['isolated\nstages', 'overlapping\nstages'], fontsize=7)
axC.set_xlim(-0.4, 1.6); axC.set_ylim(0, 1)
axC.set_ylabel('Sensitivity at 99% spec.\n(independent test cohort)', fontsize=8)
axC.set_title(LABELS['Zhou2026preventing'], fontsize=8)
add_panel_label(axC, 'C', x=-0.6, y=1.3, fontsize=11)

handles = [Line2D([], [], marker='o', ls='', mfc='white', mec=LEAKY, mew=1.6, label='leaky arm (segment / random-window split)'),
           Line2D([], [], color=LEAKY, lw=3.2, label='leaky range over models'),
           Line2D([], [], color=STRICT, lw=3.2, label='subject-disjoint range over models'),
           Line2D([], [], marker='o', ls='', mfc='white', mec=STRICT, mew=1.6, label='subject-disjoint arm'),
           Line2D([], [], color=SPLIT_COLORS['multiple/paired'], lw=5, label='reported decrease (delta only)')]
fig.legend(handles=handles, loc='lower center', ncol=2, frameon=False, bbox_to_anchor=(0.5, -0.11), fontsize=7)
fig.text(0.5, -0.15, 'Hollow markers: author-defined evaluation protocols.  \u2020 same 121-child ADHD cohort as Aggul 2026.', ha='center', fontsize=7, color=COLORS['gray_500'])

# %%
save_figure(fig, '../fig_sec9_leaky_vs_strict_same_paper.png')
print('saved ../fig_sec9_leaky_vs_strict_same_paper.png')
