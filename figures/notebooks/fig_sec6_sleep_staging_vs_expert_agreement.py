# %% [markdown]
# # Automated sleep staging against expert scoring, split by metric
# Data: package figure_data entry `fig:sec6-sleep-staging-vs-expert-agreement` (cluster_06 figure_data automated-staging-versus-expert-agreement-frame5
# and cluster_01 figure_data automated-sleep-staging-vs-human-agreement). Restructured per figure audit: one panel per metric
# (Cohen's kappa; macro-F1; accuracy), split protocol by colour and marker, human references where the source reports them,
# Jung et al. REM detection as a text note, the second-hand commentary value omitted. No pooling across rows or panels.
# Amendment: AbouJaoude2020expert is plotted as cross-subject (holdout), following the package protocol_tags;
# the corresponding figure-audit caveat was amended accordingly.

# %%
import sys; sys.path.insert(0, '.')
import textwrap
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from shared_style import COLORS, apply_style_print, save_figure, SPLIT_COLORS, SPLIT_MARKERS, REFERENCE_COLORS, DOUBLE_COLUMN_IN, add_panel_label
apply_style_print()
src = pd.read_csv('../data/fig_sec6_sleep_staging_vs_expert_agreement_source_rows.csv')
pts = pd.read_csv('../data/fig_sec6_sleep_staging_vs_expert_agreement_data.csv')
print('source rows in figure_data entry:', len(src), '| audit status:', src['audit_row_status'].fillna('ok').value_counts().to_dict())
print('plot points:', len(pts), '| by panel:', pts['panel'].value_counts().to_dict())
print('amended rows:', pts.loc[pts['protocol_amendment'].fillna('').ne(''), ['cite_key', 'arm', 'split_protocol_class']].values.tolist())

# %%
omitted = pts[pts['panel'].eq('omitted')]
for _, r in omitted.iterrows():
    print('omitted:', r['cite_key'], '-', r['note'])
note = pts[pts['panel'].eq('note')].iloc[0]
panels = {'A': ("Cohen's kappa (5-stage unless noted)", (0, 1.0)),
          'B': ('macro-F1 (%)', (0, 100)),
          'C': ('accuracy (%)', (0, 100))}

def lab(r):
    return r['label'] + ('*' if r['abstract_only'] else '')

# %%
fig, axes = plt.subplots(3, 1, figsize=(DOUBLE_COLUMN_IN, 10.0), gridspec_kw={'height_ratios': [7, 4, 7], 'hspace': 0.55})
for ax, (p, (xlabel, xlim)) in zip(axes, panels.items()):
    d = pts[pts['panel'].eq(p)].reset_index(drop=True)
    ylabels = []
    for i, r in d.iterrows():
        y = len(d) - 1 - i
        ylabels.append((y, textwrap.fill(f"{lab(r)}: {r['arm']}", 62)))
        if r['kind'] in ('model', 'model_alt'):
            filled = r['kind'] == 'model'
            col = SPLIT_COLORS[r['split_protocol_class']]
            ax.scatter([r['value']], [y], s=40, marker=SPLIT_MARKERS[r['split_protocol_class']],
                       facecolor=col if filled else 'white', edgecolor=col if not filled else 'black', linewidth=1.0, zorder=3)
            ax.annotate(f"{r['value']:g}", (r['value'], y), xytext=(6, -3), textcoords='offset points', fontsize=8)
        elif r['kind'] == 'human':
            err = 0.11 if str(r['note']).strip() == '± 0.11' else None
            ax.errorbar([r['value']], [y], xerr=err, fmt='D', mfc='white', mec=REFERENCE_COLORS['human_reference'],
                        ecolor=REFERENCE_COLORS['human_reference'], ms=5, capsize=2, zorder=3)
            ax.annotate(f"{r['value']:g}" + (f" {r['note']}" if err else ''), (r['value'], y), xytext=(0, 5), textcoords='offset points', fontsize=8, ha='center',
                        color=REFERENCE_COLORS['human_reference'])
        elif r['kind'] in ('human_range', 'interval', 'source_interval'):
            lo_s, hi_s = str(r['note']).split('-'); lo, hi = float(lo_s), float(hi_s)
            col = REFERENCE_COLORS['human_reference'] if r['kind'] == 'human_range' else (
                REFERENCE_COLORS['source_reported'] if r['kind'] == 'source_interval' else SPLIT_COLORS[r['split_protocol_class']])
            ax.plot([lo, hi], [y, y], color=col, lw=3, alpha=0.55, solid_capstyle='butt', zorder=2)
            ax.annotate(f"{lo_s}–{hi_s}", (hi, y), xytext=(6, -3), textcoords='offset points', fontsize=8, color=col)
    ax.set_yticks([y for y, _ in ylabels]); ax.set_yticklabels([t for _, t in ylabels], fontsize=7.5)
    ax.set_ylim(-0.7, len(d) - 0.3)
    ax.set_xlim(*xlim); ax.set_xlabel(xlabel)
    ax.grid(axis='x', color=COLORS['gray_100'], lw=0.6); ax.set_axisbelow(True)
for ax, letter in zip(axes, 'abc'):
    add_panel_label(ax, letter, x=-1.02, y=1.12, fontsize=11)

# %%
handles = [Line2D([], [], marker=SPLIT_MARKERS[k], color='w', markerfacecolor=SPLIT_COLORS[k], markeredgecolor='black', markersize=6, label=l)
           for k, l in [('cross-subject', 'subject-disjoint or external'), ('unclear', 'split not stated')]]
handles += [Line2D([], [], marker='o', color='w', markerfacecolor='white', markeredgecolor=COLORS['gray_700'], markersize=6, label='second arm, same paper (different task, protocol or model)'),
            Line2D([], [], marker='D', color='w', markerfacecolor='white', markeredgecolor=REFERENCE_COLORS['human_reference'], markersize=5, label='human scorer reference reported by the source'),
            Line2D([], [], color=REFERENCE_COLORS['interval'], lw=3, label='range reported by the source (not a point)')]
fig.legend(handles=handles, loc='upper center', bbox_to_anchor=(0.45, 1.02), ncol=2, frameon=False, fontsize=7.5)
fig.text(0.0, -0.01, textwrap.fill('Not on these axes: ' + note['label'] + ' — binary REM detection AUROC by patient group (' +
         note['arm'].split(': ', 1)[1] + '); different task and metric.', 120), fontsize=7.5, color=COLORS['gray_700'], va='top')
fig.text(0.0, -0.045, '* value stated in the paper\'s abstract. Panels use different metrics and are not comparable with one another.',
         fontsize=7.5, color=COLORS['gray_700'], va='top')

# %%
save_figure(fig, '../fig_sec6_sleep_staging_vs_expert_agreement.png')
print('saved ../fig_sec6_sleep_staging_vs_expert_agreement.png')
