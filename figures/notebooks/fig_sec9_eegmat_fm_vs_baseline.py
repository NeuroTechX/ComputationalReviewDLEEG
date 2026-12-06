# %% [markdown]
# # One backbone, two datasets, several protocols: EEGMAT and BCI Competition IV-2a
# Source: cluster_09 figure_data `eegmat-mentalarith-fm-vs-baseline-by-protocol-frame5` (4 rows; 1 row
# excluded under the quarantine rule and not present in the source table) and
# `bcic-iv-2a-by-protocol-non-poolable` (4 rows). Values come from the row `value` / comparator fields.
# Deng2026deft fractions are rescaled to % (x 100). No mean or regression is computed across rows.
# Flag-only rows kept with caveats: Wu2025adabrain (88.89% may be a claimed value), Deng2026deft
# (same paper on two datasets, shown in separate panels), Gong2026foundation and Wu2025brain
# (full-model values taken from ablation sentences).

# %%
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from shared_style import COLORS, SPLIT_COLORS, apply_style_print, save_figure, add_panel_label

apply_style_print()
LABELS = {'Wu2025adabrain': 'Wu et al. 2025', 'Deng2026deft': 'Deng et al. 2026', 'Sibisanu2026high': 'Sibisanu et al. 2026', 'Gong2026foundation': 'Gong et al. 2026', 'Li2026multi': 'Li et al. 2026', 'Wu2025brain': 'Wu et al. 2025'}  # author-year labels
src = pd.read_csv('../data/fig_sec9_eegmat_fm_vs_baseline_source_rows.csv')
tab = pd.read_csv('../data/fig_sec9_eegmat_fm_vs_baseline_plot_table.csv', dtype={'value_str': str})
print('source rows:', len(src), '(+1 row excluded under quarantine rule upstream) | plotted values:', len(tab))
print('row status:', src['audit_row_status'].fillna('clean').value_counts().to_dict())
for _, r in tab.iterrows():
    s = src[src.cite_key == r.cite_key]
    txt = ' '.join(s['value'].astype(str)) + ' ' + ' '.join(s['value_source_sentence']) + ' ' + ' '.join(s['extra_fields_json'].fillna(''))
    probe = r.value_str if isinstance(r.value_str, str) else r.derived_from.split(' ')[0]
    assert probe in txt, (r.cite_key, probe)
print('all plotted values (or their unscaled fractions) found in source rows')

# %%
MK = {'% balanced accuracy': 'o', '% accuracy': 's'}
fig = plt.figure(figsize=(7.2, 5.4))
gs = fig.add_gridspec(3, 1, height_ratios=[5, 3.4, 1.3], hspace=0.75)

def hdraw(ax, rows, colors=None, ys=None):
    ys = list(range(len(rows)))[::-1] if ys is None else ys
    labels = []
    for y, (_, r) in zip(ys, rows.iterrows()):
        c = (colors or {}).get(r.label, SPLIT_COLORS['cross-subject'])
        txt = r.value_str if isinstance(r.value_str, str) else f"{r.value:.2f}"
        if isinstance(r.value_str, str) and '–' in r.value_str:  # reported range over models: draw an interval
            lo, hi = [float(v) for v in r.value_str.split('–')]
            ax.plot([lo, hi], [y, y], color=c, lw=3.2, solid_capstyle='butt', zorder=2, alpha=0.85)
            ax.annotate(txt + '%', (hi, y), xytext=(7, 0), textcoords='offset points', va='center', fontsize=7)
            labels.append(f"{LABELS.get(r.cite_key, r.cite_key)}: {r.label}")
            continue
        ax.scatter([r.value], [y], marker=MK[r.unit], s=46, facecolor='white', edgecolor=c, lw=1.7, zorder=3)
        dag = '*' if r.audit_row_status == 'flag_only' else ''
        ax.annotate(txt + dag, (r.value, y), xytext=(7, 0), textcoords='offset points', va='center', fontsize=7)
        labels.append(f"{LABELS.get(r.cite_key, r.cite_key)}: {r.label}")
    ax.set_yticks(ys); ax.set_yticklabels(labels, fontsize=7)
    ax.set_xlim(0, 100); ax.set_ylim(min(ys) - 0.7, max(ys) + 0.7)

ax1 = fig.add_subplot(gs[0])
e = tab[tab.panel == 'EEGMAT'].reset_index(drop=True)
order = [e.index[(e.cite_key == 'Wu2025adabrain') & (e.arm == 'FM')][0], e.index[(e.cite_key == 'Wu2025adabrain') & (e.arm == 'baseline')][0],
         e.index[e.label == 'CBraMod + DEFT adapter'][0], e.index[e.label == 'CBraMod + attention-control adapter'][0],
         e.index[e.cite_key == 'Sibisanu2026high'][0]]
hdraw(ax1, e.loc[order])
ax1.axvline(50, color=COLORS['chance_line'], lw=0.9, ls=':'); ax1.text(50.8, -0.6, 'chance 50%', fontsize=6.5, color=COLORS['chance_line'])
ax1.set_title('EEGMAT mental arithmetic, cross-subject splits (author-defined, cohorts differ)', fontsize=9, loc='left')
add_panel_label(ax1, 'A', x=-0.02, y=1.16, fontsize=11)

ax2 = fig.add_subplot(gs[1])
b = tab[tab.panel.isin(['BCIC4class_cross', 'BCIC4class_within'])]
cross = b[b.panel == 'BCIC4class_cross']; within = b[b.panel == 'BCIC4class_within']
rows = pd.concat([cross, within])
hdraw(ax2, rows, colors={within.label.iloc[0]: SPLIT_COLORS['within-subject']}, ys=[3.0, 2.0, 0.0])
ax2.axhline(1.0, color=COLORS['gray_300'], lw=1.0, ls='--')
ax2.text(99, 1.15, 'above: cross-subject   below: within-subject cross-session (not comparable)', ha='right', va='bottom', fontsize=6.5, color=COLORS['gray_500'])
ax2.axvline(25, color=COLORS['chance_line'], lw=0.9, ls=':'); ax2.text(25.8, -0.6, 'chance 25%', fontsize=6.5, color=COLORS['chance_line'])
ax2.set_title('BCI Competition IV-2a, 4-class motor imagery', fontsize=9, loc='left')
add_panel_label(ax2, 'B', x=-0.02, y=1.25, fontsize=11)

ax3 = fig.add_subplot(gs[2])
hdraw(ax3, tab[tab.panel == 'BCIC_binary'])
ax3.axvline(50, color=COLORS['chance_line'], lw=0.9, ls=':'); ax3.text(50.8, -0.6, 'chance 50%', fontsize=6.5, color=COLORS['chance_line'])
ax3.set_title('BCI Competition IV-2a, binary left/right motor imagery, cross-subject', fontsize=9, loc='left')
ax3.set_xlabel('Reported score (%)')
add_panel_label(ax3, 'C', x=-0.02, y=1.7, fontsize=11)

handles = [Line2D([], [], marker='o', ls='', mfc='white', mec=COLORS['gray_700'], mew=1.6, label='balanced accuracy'),
           Line2D([], [], marker='s', ls='', mfc='white', mec=COLORS['gray_700'], mew=1.6, label='plain accuracy'),
           Line2D([], [], color=SPLIT_COLORS['cross-subject'], lw=3.2, label='balanced-accuracy range over models'),
           Line2D([], [], marker='o', ls='', mfc='white', mec=SPLIT_COLORS['cross-subject'], mew=1.6, label='cross-subject split'),
           Line2D([], [], marker='o', ls='', mfc='white', mec=SPLIT_COLORS['within-subject'], mew=1.6, label='within-subject split')]
fig.legend(handles=handles, loc='lower center', ncol=3, frameon=False, bbox_to_anchor=(0.5, -0.06), fontsize=7)
fig.text(0.5, -0.11, 'Hollow markers: author-defined evaluation protocols.  * row carries a data-quality flag (see caption).', ha='center', fontsize=7, color=COLORS['gray_500'])

# %%
save_figure(fig, '../fig_sec9_eegmat_fm_vs_baseline.png')
print('saved ../fig_sec9_eegmat_fm_vs_baseline.png')
