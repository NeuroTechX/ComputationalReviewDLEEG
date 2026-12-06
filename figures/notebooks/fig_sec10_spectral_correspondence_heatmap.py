# %% [markdown]
# # fig_sec10_spectral_correspondence_heatmap
# Table-form figure, no numeric axis. Panel A lists which band each study's attribution implicates,
# grouped by task, with the evidence type behind the claim and the split protocol; a boxed sub-table
# holds the two confound audits. Panel B is an ordinal table of attribution-method faithfulness.
# Data: `../data/fig_sec10_spectral_correspondence_heatmap_data.csv`.
# Row handling: the MayorTorres2023evaluation ROAR row is marked excluded_from_plot (its numeric value is a
# removal threshold, not a result) and is not drawn. Lawhern2018eegnet is not a band finding and appears as a footnote only.
# Bindra2026spectral and Lawhern2018eegnet rows are flagged (dataset label / n) and are caveated in-figure.

# %%
import sys
sys.path.insert(0, '.')
import textwrap
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from shared_style import (COLORS, SPLIT_COLORS, SPLIT_MARKERS, JUDGEMENT_COLORS,
                          EVIDENCE_CLASS_COLORS, apply_style_print, save_figure)
apply_style_print()
df = pd.read_csv('../data/fig_sec10_spectral_correspondence_heatmap_data.csv')
A = df[df.panel == 'A'].copy()
B = df[df.panel == 'B'].copy()
print('panel A rows:', len(A), '| panel B cells:', len(B))
B_drawn = B[B.audit_row_status.fillna('') != 'excluded_from_plot']
print('panel B cells excluded_from_plot:', len(B) - len(B_drawn), B.loc[B.audit_row_status == 'excluded_from_plot', 'cite_key'].unique().tolist())

# %%
EV_LABEL = {'visual_or_descriptive': 'visual / descriptive',
            'perturbation_or_band_ablation': 'perturbation / band ablation',
            'reference_validation': 'reference agreement'}
fig = plt.figure(figsize=(7.6, 9.8))
axA = fig.add_axes([0.02, 0.36, 0.96, 0.62]); axA.axis('off')
axA.set_xlim(0, 1); axA.set_ylim(0, 1); axA.set_autoscale_on(False)
cols = [('study', 0.00, 0.17), ('task', 0.17, 0.16), ('attribution method', 0.33, 0.20),
        ('band named', 0.53, 0.22), ('evidence type', 0.75, 0.15), ('split', 0.90, 0.10)]
y = 0.97
axA.text(0.0, 1.0, 'A  Band implicated by attribution (one row per study; no shared scale)', fontsize=9.5,
         fontweight='bold', va='bottom')
for name, x0, w in cols:
    axA.text(x0 + 0.005, y, name, fontsize=8, fontweight='bold', va='top')
axA.axhline(y - 0.022, color='black', lw=0.6)
y -= 0.035
rowh = 0.052
groups = ['motor', 'sleep', 'resting clinical/demographic', 'other', 'confound control']
for g in groups:
    sub = A[A.group == g]
    if g == 'confound control':
        y -= 0.012
        top = y + 0.004
    axA.text(0.0, y, g if g != 'confound control' else 'confound controls (audits of band attributions; read as caveats on the rows above)',
             fontsize=8, fontstyle='italic', color=COLORS['gray_700'], va='top')
    y -= 0.026
    for _, r in sub.iterrows():
        flag = ' *' if str(r.audit_row_status) == 'flag_only' else ''
        vals = [r.label + flag, r.task, r.attribution_method, r.band_named]
        nl = 1
        for (name, x0, w), v in zip(cols[:4], vals):
            txt = textwrap.fill(str(v), int(w * 108))
            nl = max(nl, txt.count('\n') + 1)
            axA.text(x0 + 0.005, y, txt, fontsize=7.6, va='top')
        x0, w = cols[4][1], cols[4][2]
        axA.add_patch(Rectangle((x0, y - 0.036), w - 0.01, 0.036, color=EVIDENCE_CLASS_COLORS[r.evidence_class]))
        axA.text(x0 + 0.005, y - 0.002, textwrap.fill(EV_LABEL[r.evidence_class], 17), fontsize=6.9, va='top')
        s = r.split_protocol_class
        axA.plot(cols[5][1] + 0.015, y - 0.012, marker=SPLIT_MARKERS[s], color=SPLIT_COLORS[s], markeredgecolor='black',
                 markeredgewidth=0.5, markersize=6, clip_on=False)
        axA.text(cols[5][1] + 0.03, y - 0.004, textwrap.fill(s, 9), fontsize=7, va='top')
        y -= max(rowh, 0.019 * nl + 0.016)
    if g == 'confound control':
        axA.add_patch(Rectangle((-0.005, y + 0.006), 1.0, top - y, fill=False, lw=0.9, ec=COLORS['gray_700'], clip_on=False))
foot = A[A.group == 'footnote'].iloc[0]
axA.text(0.0, y - 0.012, f'Footnote: {foot.label} * reports spatial-filter agreement with FBCSP (not a band finding); not drawn as a row.\n'
         '* flagged row: Bindra and Panwar 2026 dataset label (TUAB vs sleep-wake) unverified; Lawhern et al. 2018 n refers to a different dataset.',
         fontsize=7.2, va='top', color=COLORS['gray_700'])

# %%
axB = fig.add_axes([0.3, 0.09, 0.55, 0.2])
studies = ['Cui2023best', 'Apicella2022application', 'SujathaRavindran2023empirical']
methods = ['DeepLIFT', 'LRP', 'Integrated gradients', 'Gradient x input', 'Saliency', 'Guided backprop', 'Deconvolution']
for i, k in enumerate(studies):
    for j, m in enumerate(methods):
        r = B_drawn[(B_drawn.cite_key == k) & (B_drawn.method == m)].iloc[0]
        jd = r.judgement
        key = 'more' if jd.startswith('more') else ('less' if jd.startswith('less') else 'not tested')
        axB.add_patch(Rectangle((j, i), 0.96, 0.92, color=JUDGEMENT_COLORS[key]))
        glyph = {'more': '+', 'less': 'x', 'not tested': '–'}[key]
        extra = jd[jd.find('(') + 1:jd.find(')')] if '(' in jd else ''
        axB.text(j + 0.48, i + 0.42, glyph + ('\n' + textwrap.fill(extra.replace('randomisation', 'random- isation'), 8) if extra else ''), ha='center', va='center',
                 fontsize=8 if not extra else 6.8, color='white' if key != 'not tested' else COLORS['gray_500'], fontweight='bold')
axB.set_xlim(0, len(methods)); axB.set_ylim(len(studies), 0)
axB.set_xticks([j + 0.48 for j in range(len(methods))]); axB.set_xticklabels(methods, rotation=35, ha='right', fontsize=8)
axB.set_yticks([i + 0.46 for i in range(len(studies))])
ylabels = []
for k in studies:
    r = B_drawn[B_drawn.cite_key == k].iloc[0]
    ylabels.append(f'{r.label}\n{textwrap.fill(r.test_type, 30)}\n[{r.data_type}; {r.split_protocol_class}]')
axB.set_yticklabels(ylabels, fontsize=7)
for sp in axB.spines.values(): sp.set_visible(False)
axB.tick_params(length=0)
axB.set_title('B  Attribution-method faithfulness (ordinal; + more reliable, x less reliable, – not tested)', fontsize=9.5,
              fontweight='bold', loc='center', x=0.25)
fig.text(0.02, -0.035, 'Not drawn in B: Mayor Torres et al. 2023 (ROAR) row excluded; its numeric field is a removal threshold, not a result.',
         fontsize=7.2, color=COLORS['gray_700'])

# %%
save_figure(fig, '../fig_sec10_spectral_correspondence_heatmap.png')
print('saved ../fig_sec10_spectral_correspondence_heatmap.png')
