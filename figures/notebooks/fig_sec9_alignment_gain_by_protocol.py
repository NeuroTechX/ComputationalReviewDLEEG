# %% [markdown]
# # Gains of alignment and adaptation over each paper's own unadapted reference, by transfer setting
# Source: cluster_09 figure_data `alignment-gain-over-no-alignment-by-protocol-frame2` (7 rows) and
# `adaptation-gain-over-unadapted-reference-frame3` (6 rows); no row excluded under the quarantine rule.
# Values are copied from the row `value` / comparator fields. Derived quantities (stated in the
# `derived_from` column): Apicella2022effects gain = 74.71 - 52.96; Xu2020cross Cho2017 decreases signed
# negative ("suffered a little decrease ... 4% / 8%"); Ozturk2026leveraging and Xu2026maximizing fractions x 100.
# Split classes corrected: Xu2020cross and G2026multi are cross-dataset; Ozturk2026leveraging and
# Xu2026maximizing are within-subject (target fine-tuning). Nothing is pooled across papers or panels.

# %%
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from shared_style import COLORS, SPLIT_COLORS, apply_style_print, save_figure, add_panel_label

apply_style_print()
src = pd.read_csv('../data/fig_sec9_alignment_gain_by_protocol_source_rows.csv')
tab = pd.read_csv('../data/fig_sec9_alignment_gain_by_protocol_plot_table.csv', dtype={'value_str': str, 'derived_from': str})
print('source rows:', len(src), '| excluded rows: 0 | plotted/tabulated values:', len(tab))
print('row status:', src['audit_row_status'].fillna('clean').value_counts().to_dict())
for _, r in tab.iterrows():
    s = src[src.cite_key == r.cite_key]
    txt = ' '.join(s['value'].astype(str)) + ' ' + ' '.join(s['value_source_sentence']) + ' ' + ' '.join(s['extra_fields_json'].fillna(''))
    if isinstance(r.value_str, str):
        assert r.value_str in txt, (r.cite_key, r.value_str)
print('all non-derived values found verbatim in source rows')
SPLIT_OVERRIDE = {'Xu2020cross': 'cross-dataset', 'G2026multi': 'cross-dataset'}  # now also the CSV tag
LABELS = {'Ahmed2026transfer': 'Ahmed et al. 2026', 'Bakas2023latent': 'Bakas et al. 2023', 'Apicella2022effects': 'Apicella et al. 2022', 'Zhang2026memory': 'Zhang et al. 2026', 'Xu2020cross': 'Xu et al. 2020', 'G2026multi': 'G and K 2026', 'Ozturk2026leveraging': 'Öztürk and Göksel Duru 2026', 'Xu2026maximizing': 'Xu and Yu 2026', 'Chen2026hstta': 'Chen et al. 2026', 'Yadav2026structured': 'Yadav et al. 2026', 'He2020transfer': 'He and Wu 2020', 'Zhuo2024riemannian': 'Zhuo et al. 2024', 'Bakas2022team': 'Bakas et al. 2022'}  # author-year labels

# %%
fig = plt.figure(figsize=(7.4, 7.6))
gs = fig.add_gridspec(3, 3, height_ratios=[1.25, 1.0, 0.9], hspace=0.9, wspace=1.45, width_ratios=[1, 1, 1.15])
CS, CD, WS = SPLIT_COLORS['cross-subject'], SPLIT_COLORS['cross-dataset'], SPLIT_COLORS['within-subject']

def short(lbl):
    return lbl.split(': ', 1)

# A: cross-subject alignment gains (pp accuracy)
axA = fig.add_subplot(gs[0, 0])
a = tab[tab.panel == 'A_cross_subject']
keys = ['Ahmed2026transfer', 'Bakas2023latent', 'Apicella2022effects', 'Zhang2026memory']
for y, k in enumerate(keys[::-1]):
    g = a[a.cite_key == k].set_index('arm')
    if 'gain_low' in g.index:
        axA.plot([g.loc['gain_low', 'value'], g.loc['gain_high', 'value']], [y, y], color=CS, lw=3.5, solid_capstyle='butt')
        axA.annotate('about 3–8', (g.loc['gain_high', 'value'], y), xytext=(4, 0), textcoords='offset points', va='center', fontsize=7)
    else:
        v = g.loc['gain', 'value']; lab = g.loc['gain', 'value_str'] if isinstance(g.loc['gain', 'value_str'], str) else f'{v:.2f}'
        axA.plot([0, v], [y, y], color=COLORS['slope_gray'], lw=1.0)
        axA.scatter([v], [y], s=36, facecolor='white', edgecolor=CS, lw=1.6, zorder=3)
        axA.annotate('+' + lab + ('\u2021' if k == 'Ahmed2026transfer' else ''), (v, y), xytext=(5, 0), textcoords='offset points', va='center', fontsize=7)
axA.set_yticks(range(len(keys))); axA.set_yticklabels([LABELS[k] for k in keys[::-1]], fontsize=7)
axA.axvline(0, color=COLORS['gray_500'], lw=0.8)
axA.set_xlim(-2, 34); axA.set_xlabel('Gain over no alignment /\nunadapted model (pp accuracy)', fontsize=8)
axA.set_title('Cross-subject, single dataset', fontsize=8.5, color=CS)
add_panel_label(axA, 'A', x=-0.05, y=1.2, fontsize=11)

# B: cross-dataset
axB = fig.add_subplot(gs[0, 1])
b = tab[tab.panel == 'B_cross_dataset'].reset_index(drop=True)
for y, (_, r) in enumerate(list(b.iterrows())[::-1]):
    axB.plot([0, r.value], [y, y], color=COLORS['slope_gray'], lw=1.0)
    axB.scatter([r.value], [y], s=36, facecolor='white', edgecolor=CD, lw=1.6, zorder=3)
    txt = (r.value_str if isinstance(r.value_str, str) else f'{r.value:.0f}')
    axB.annotate(('+' + txt) if r.value > 0 else '\u2212' + txt.lstrip('-'), (r.value, y), xytext=(5 if r.value > 0 else -5, 0),
            textcoords='offset points', va='center', ha='left' if r.value > 0 else 'right', fontsize=7)
axB.set_yticks(range(len(b))); axB.set_yticklabels([short(l)[1].replace('CNBCI2019004', 'CNBCI').replace(', ', '\n') for l in b.label][::-1], fontsize=7)
axB.axvline(0, color=COLORS['gray_500'], lw=0.8)
axB.set_xlim(-14, 28); axB.set_xlabel('Accuracy change with online\npre-alignment (pp)', fontsize=8)
axB.set_title(LABELS['Xu2020cross'] + ' (cross-dataset)', fontsize=8.5, color=CD)
add_panel_label(axB, 'B', x=-0.05, y=1.2, fontsize=11)

axB2 = fig.add_subplot(gs[0, 2])
gg = tab[tab.panel == 'B_gap'].set_index('arm')
axB2.plot([0, 1], [gg.loc['before', 'value'], gg.loc['after', 'value']], color=COLORS['slope_gray'], lw=1.0)
for x, arm in [(0, 'before'), (1, 'after')]:
    axB2.scatter([x], [gg.loc[arm, 'value']], s=36, facecolor='white', edgecolor=CD, lw=1.6, zorder=3)
    axB2.annotate(gg.loc[arm, 'value_str'], (x, gg.loc[arm, 'value']), xytext=(6, 0), textcoords='offset points', va='center', fontsize=7)
axB2.set_xticks([0, 1]); axB2.set_xticklabels(['zero-shot', 'MSDG-FT\n(50 samples)'], fontsize=7)
axB2.set_xlim(-0.4, 1.6); axB2.set_ylim(0, 40)
axB2.set_ylabel('Within- minus cross-domain\naccuracy gap (pp)', fontsize=8)
axB2.set_title(LABELS['G2026multi'] + ' (cross-dataset)', fontsize=8.5, color=CD)

def prepost(ax, d, keys, color, ylabel, ylim, narrow=False, marker='o'):
    for i, k in enumerate(keys):
        g = d[d.cite_key == k].set_index('arm')
        x0, x1 = i * 1.0 - 0.18, i * 1.0 + 0.18
        y0, y1 = g.loc['before', 'value'], g.loc['after', 'value']
        ax.plot([x0, x1], [y0, y1], color=COLORS['slope_gray'], lw=1.0)
        ax.scatter([x0, x1], [y0, y1], s=36, marker=marker, facecolor=['white', color], edgecolor=color, lw=1.6, zorder=3)
        for x, yv, arm in [(x0, y0, 'before'), (x1, y1, 'after')]:
            lab = g.loc[arm, 'value_str'] if isinstance(g.loc[arm, 'value_str'], str) else f'{yv:.2f}'.rstrip('0').rstrip('.')
            ax.annotate(lab, (x, yv), xytext=(-6 if arm == 'before' else 6, 0), textcoords='offset points', va='center', ha='right' if arm == 'before' else 'left', fontsize=7)
    ax.set_xticks(range(len(keys))); ax.set_xticklabels([LABELS[k].replace(' et al. ', '\net al.\n') if narrow else LABELS[k] for k in keys], fontsize=6 if narrow else 7)
    if narrow:
        ax.set_xlim(-0.75, len(keys) - 0.25)
    if not narrow:
        ax.set_xlim(-0.7, len(keys) - 0.3)
    ax.set_ylim(*ylim); ax.set_ylabel(ylabel, fontsize=8)

axC = fig.add_subplot(gs[1, 0:2])
prepost(axC, tab[tab.panel == 'C_within'], ['Ozturk2026leveraging', 'Xu2026maximizing'], WS, 'Accuracy (%; axis starts at 50)', (50, 95))
axC.set_title('Within-subject transfer (source pretraining, target fine-tuning)', fontsize=8.5, color=WS, loc='right')
add_panel_label(axC, 'C', x=-0.06, y=1.32, fontsize=11)

axD = fig.add_subplot(gs[1, 2])
prepost(axD, tab[tab.panel == 'D_things'], ['Chen2026hstta', 'Yadav2026structured'], CS, 'Top-1, 200-way (%)', (0, 70), narrow=True, marker='D')
axD.set_title('THINGS-EEG2 retrieval,\nlabel-free / transductive', fontsize=8.5, color=CS)
add_panel_label(axD, 'D', x=-0.25, y=1.25, fontsize=11)

# E: text-only rows
axE = fig.add_subplot(gs[2, :]); axE.axis('off')
e = tab[tab.panel == 'E_table']
he = e[e.cite_key == 'He2020transfer'].iloc[0]
zh = e[e.cite_key == 'Zhuo2024riemannian'].set_index('label')
bk = e[e.cite_key == 'Bakas2022team'].set_index('arm')
rows = [[LABELS['He2020transfer'], 'cross-subject\n(LOSO)', 'author-defined', f"EA-CSP-LDA beat CSP-LDA on\n{he.value_str} of 16 subjects (MI datasets)", 'count of subjects'],
        [LABELS['Zhuo2024riemannian'], 'unclear', 'author-defined',
                f"RPA-LEM vs no transfer: {zh.iloc[0].value_str}% (high-\nquality subjects), {zh.iloc[1].value_str}% (low-quality)", 'relative rate;\nsubgroups'],
        [LABELS['Bakas2022team'], 'cross-subject', 'BEETL 2021\n(CV score)',
                f"6-class sleep UAR {bk.loc['before','value_str']}% to\n{bk.loc['after','value_str']}% with statistical alignment", 'UAR; not a\nleaderboard score']]
t = axE.table(cellText=rows, colLabels=['Paper', 'Split', 'Evaluation', 'Reported result', 'Why not plotted'], loc='center', cellLoc='left', colLoc='left',
              colWidths=[0.2, 0.13, 0.14, 0.37, 0.16], bbox=[0.0, 0.0, 1.0, 0.86])
t.auto_set_font_size(False); t.set_fontsize(6.8)
for (i, j), c in t.get_celld().items():
    c.set_edgecolor(COLORS['gray_300'])
    if i == 0: c.set_text_props(fontweight='bold')
axE.text(0.0, 0.93, 'Reported but not plotted (incompatible quantity)', fontsize=8.5, transform=axE.transAxes)
add_panel_label(axE, 'E', x=-0.02, y=1.02, fontsize=11)

handles = [Line2D([], [], marker='o', ls='', mfc='white', mec=CS, mew=1.6, label='cross-subject'),
           Line2D([], [], marker='o', ls='', mfc='white', mec=CD, mew=1.6, label='cross-dataset'),
           Line2D([], [], marker='o', ls='', mfc='white', mec=WS, mew=1.6, label='within-subject'),
           Line2D([], [], marker='o', ls='', mfc=COLORS['gray_500'], mec=COLORS['gray_500'], label='filled = after adaptation (C, D)'),
           Line2D([], [], marker='D', ls='', mfc='white', mec=CS, mew=1.6, label='transductive / test-time adaptation (D)')]
fig.legend(handles=handles, loc='lower center', ncol=3, frameon=False, bbox_to_anchor=(0.5, -0.01), fontsize=7)
fig.text(0.5, -0.045, 'Hollow markers: author-defined evaluation protocols.  \u2021 oracle-tuned upper bound.', ha='center', fontsize=7, color=COLORS['gray_500'])

# %%
save_figure(fig, '../fig_sec9_alignment_gain_by_protocol.png')
print('saved ../fig_sec9_alignment_gain_by_protocol.png')
