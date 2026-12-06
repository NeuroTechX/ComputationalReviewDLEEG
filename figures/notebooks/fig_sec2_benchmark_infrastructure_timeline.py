# # fig_sec2_benchmark_infrastructure_timeline
# Evaluation infrastructure for EEG deep learning (benchmarks, corpus, archives/registries, challenge), shown in separate panels by counting unit.
# Data: `fig_sec2_benchmark_infrastructure_timeline_data.csv` (evidence-database figure_data `fig:sec2-benchmark-infrastructure-timeline`, from cluster_02 `benchmark-infrastructure-scale`; every value has its `value_source_sentence`).
# Caveats: units differ and are never put on one axis; pipeline, session, strategy and task counts are not plotted; EEGDash counts span five modalities; NEMAR counts are EEG-only (Feb 2022); `>` marks lower bounds; `*` marks values taken from an abstract.

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from shared_style import COLORS, apply_style, save_figure
apply_style()
DATA = '../data/fig_sec2_benchmark_infrastructure_timeline_data.csv'
df = pd.read_csv(DATA).fillna({'qualifier': '', 'note': '', 'split_protocol_class': ''})
print('rows in data file:', len(df))
plot = df[df.plot_status == 'plotted'].copy()
print('rows plotted after unit restructuring:', len(plot), '| rows not plotted:', (df.plot_status != 'plotted').sum())
print(df.loc[df.plot_status != 'plotted', ['resource', 'note']].to_string(index=False))

# one y position per resource, ordered by publication year (timeline), then name
res = (plot[['cite_key', 'label', 'resource', 'resource_type', 'year', 'split_protocol_class', 'text_access']]
       .drop_duplicates('cite_key').sort_values(['year', 'resource'], ascending=[False, False]).reset_index(drop=True))
res['y'] = np.arange(len(res))
def ylabel(r):
    star = '*' if r.text_access == 'abstract_only' else ''
    tag = f"\nsplit: {r.split_protocol_class}" if isinstance(r.split_protocol_class, str) and r.split_protocol_class else ''
    return f"{r.resource}{star} ({r.label}){tag}"
res['ylab'] = res.apply(ylabel, axis=1)
ypos = dict(zip(res.cite_key, res.y))
type_color = {'benchmark': COLORS['resource_benchmark'], 'corpus': COLORS['resource_corpus'],
              'archive/registry': COLORS['resource_archive'], 'challenge': COLORS['resource_challenge']}
panels = [('datasets', 'Number of datasets', None),
          ('subjects/participants', 'Subjects / participants', 'subjects/participants (deduplicated)'),
          ('hours', 'Hours of recording', None)]
print(res[['year', 'resource', 'resource_type', 'split_protocol_class']].to_string(index=False))

fig, axes = plt.subplots(1, 3, figsize=(16, 7.5), sharey=True, gridspec_kw={'wspace': 0.14})
for ax, (unit, xlabel, extra) in zip(axes, panels):
    sub = plot[plot.unit == unit]
    for _, r in sub.iterrows():
        y = ypos[r.cite_key]; col = type_color[r.resource_type]
        ax.hlines(y, 1, r.value, color=col, lw=2, alpha=0.5)
        if r.qualifier == 'lower bound':
            ax.plot(r.value, y, marker='>', ms=11, color=col, mec='black', mew=0.6, zorder=3)
            txt = '>' + f"{int(r.value):,}"
        else:
            ax.plot(r.value, y, marker='o', ms=9, color=col, mec='black', mew=0.6, zorder=3)
            txt = ('~' if r.qualifier == 'approximate' else '') + f"{int(r.value):,}"
        if r.note and r.qualifier == '':
            txt += f"\n({r.note})"
        ax.annotate(txt, (r.value, y), xytext=(8, 0), textcoords='offset points', va='center', fontsize=9.5)
    if extra:
        for _, r in plot[plot.unit == extra].iterrows():
            y = ypos[r.cite_key]
            ax.plot(r.value, y - 0.28, marker='o', ms=8, mfc='white', mec=type_color[r.resource_type], mew=1.8, zorder=3)
            ax.annotate(f"{int(r.value):,} (deduplicated)", (r.value, y - 0.28), xytext=(8, -2), textcoords='offset points',
                        va='center', fontsize=9.5, color=COLORS['gray_700'])
    ax.set_xscale('log')
    ax.set_xlabel(xlabel + ' (log scale)')
    ax.set_xlim(5, {'datasets': 3e4, 'subjects/participants': 1.5e7, 'hours': 1e8}[unit])
    ax.grid(axis='x', which='major')
axes[0].set_yticks(res.y); axes[0].set_yticklabels(res.ylab, fontsize=10)
axes[0].set_ylim(-0.8, len(res) - 0.4)
for ax, letter in zip(axes, 'abc'):
    ax.text(-0.02 if letter != 'a' else -0.02, 1.02, letter, transform=ax.transAxes, fontsize=16, fontweight='bold', ha='right')
handles = [plt.Line2D([], [], marker='o', ls='', color=c, mec='black', ms=9, label=t) for t, c in type_color.items()]
handles += [plt.Line2D([], [], marker='>', ls='', color='grey', mec='black', ms=10, label='lower bound (">")')]
if (plot.unit == 'subjects/participants (deduplicated)').any():
    handles.append(plt.Line2D([], [], marker='o', ls='', mfc='white', mec='grey', mew=1.8, ms=8, label='deduplicated count'))
fig.legend(handles=handles, loc='lower center', ncol=6, frameon=False, bbox_to_anchor=(0.55, -0.06), fontsize=10.5)

save_figure(fig, '../fig_sec2_benchmark_infrastructure_timeline.png')
print('saved ../fig_sec2_benchmark_infrastructure_timeline.png')
