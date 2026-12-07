# %% [markdown]
# # Within-paper architectural and augmentation effects versus within-paper protocol effects
# Only within-paper pairs are drawn. Nothing is averaged across papers.
# Panel a: before/after accuracy for architectural ablations (within-subject protocols), with chance level per task.
# Panel b: reported gains without a before/after pair (augmentation; external-baseline gap); units as stated by the papers.
# Panel c: the same model under two or three evaluation protocols.
# Table rows (maxima or between-paper contrasts) are printed, not drawn.

# %%
import sys; sys.path.insert(0, '.')  # shared_style.py sits next to this notebook
import pandas as pd
import matplotlib.pyplot as plt
from shared_style import COLORS, SPLIT_COLORS, apply_style, add_panel_label
apply_style()
DATA = '../data/fig_sec4_architecture_gain_vs_protocol_gain_data.csv'
g = pd.read_csv(DATA)
print('rows total:', len(g))
print(g.groupby(['panel', 'row_status']).size())
print('table-note rows (not drawn):')
print(g[g.panel == 'table_note'][['study', 'contrast']].to_string(index=False))

# %%
SHORT = {
    'CNN-only baseline vs full TCFormer': 'CNN-only vs full model',
    'learnable convolutions replace fixed wavelet': 'learnable convolutions (ablated) vs full',
    'participant-specific training only (no two-stage schedule)': 'no two-stage schedule (ablated) vs full',
    'without vs with multi-scale fusion module': 'without vs with fusion module',
    'single 90/10 split vs 10-fold CV': 'resampling scheme: single 90/10 split vs 10-fold CV',
    'cross-trial vs cross-subject (1-s window)': 'cross-trial vs cross-subject, 1-s window',
    'random / mirror-constrained / pairing-type held-out split': 'three trial-level CV schemes',
}

def fv(x):
    return f'{float(x):g}'

def dumbbells(ax, sub, title, xlabel, xlim, label_fmt):
    for i, (_, r) in enumerate(sub.iterrows()):
        arms = [(r['arm_a'], float(r['value_a']), r['split_arm_a']), (r['arm_b'], float(r['value_b']), r['split_arm_b'])]
        if isinstance(r.get('arm_c'), str) and r['arm_c']:
            arms.append((r['arm_c'], float(r['value_c']), r['split_arm_a']))
        xs = [a[1] for a in arms]
        ax.plot(xs, [i] * len(xs), color=COLORS['gray_300'], lw=1.5, zorder=1)
        for j, (name, v, sp) in enumerate(arms):
            key = 'unclear' if sp == 'unclear' else sp
            ax.scatter(v, i, s=60, zorder=3, facecolor='white' if j == 0 else SPLIT_COLORS[key],
                       edgecolor=SPLIT_COLORS[key], linewidths=1.6, marker='o')
        ax.annotate(label_fmt(r), (max(xs), i), xytext=(7, 0), textcoords='offset points', va='center', fontsize=8)
    ax.set_yticks(range(len(sub)))
    ax.set_yticklabels([f"{r['study']}, {r['dataset'] if isinstance(r['dataset'], str) else ''}\n{SHORT.get(r['contrast'], '')}" for _, r in sub.iterrows()], fontsize=8.5)
    ax.set_ylim(len(sub) - 0.5, -0.6)
    ax.set_xlim(*xlim); ax.set_xlabel(xlabel, fontsize=10)
    ax.set_title(title, fontsize=10.5)

fig = plt.figure(figsize=(12.5, 8.6))
gs = fig.add_gridspec(2, 2, width_ratios=[1, 1], height_ratios=[1, 1.15], hspace=0.5, wspace=1.05)
axA = fig.add_subplot(gs[0, 0]); axB = fig.add_subplot(gs[0, 1]); axC = fig.add_subplot(gs[1, :])

A = g[g.panel == 'A'].reset_index(drop=True)
dumbbells(axA, A, 'Architectural ablations (within-subject)', 'reported accuracy (%)', (40, 100),
          lambda r: f"{fv(r['value_a'])} vs {fv(r['value_b'])}\nchance {r['chance_level']}")

Bd = g[g.panel == 'A_delta'].reset_index(drop=True)
for i, (_, r) in enumerate(Bd.iterrows()):
    if '-' in str(r['value_b']):
        lo, hi = [float(x) for x in str(r['value_b']).split('-')]
        axB.plot([lo, hi], [i, i], color=SPLIT_COLORS['within-subject'], lw=3, solid_capstyle='butt')
        axB.annotate(f"{lo:g} to {hi:g} (range)", (hi, i), xytext=(6, 0), textcoords='offset points', va='center', fontsize=8)
    else:
        v = float(r['value_b'])
        axB.barh(i, v, color='white', edgecolor=SPLIT_COLORS['within-subject'], hatch='//', height=0.6)
        axB.annotate(f"+{v:g}", (v, i), xytext=(5, 0), textcoords='offset points', va='center', fontsize=8)
axB.set_yticks(range(len(Bd)))
axB.set_yticklabels([f"{r['study']}{', ' + r['dataset'] if isinstance(r['dataset'], str) and r['dataset'] and r['study'].startswith('Yue') else ''}: {r['contrast'].replace('augmentation applied to ', 'aug. on ')}"
                     .replace('GDNet-EEG vs comparison baselines (range)', 'vs external baselines') for _, r in Bd.iterrows()], fontsize=8.5)
axB.set_ylim(len(Bd) - 0.4, -0.6); axB.set_xlim(0, 30)
axB.set_xlabel('reported gain (unit as stated; may be relative)', fontsize=10)
axB.set_title('Augmentation and external-baseline gains\n(no before/after pair; within-subject)', fontsize=10.5)

C = g[g.panel.isin(['B', 'B3'])].reset_index(drop=True)
def lab_c(r):
    if isinstance(r.get('arm_c'), str) and r['arm_c']:
        return f"random {fv(r['value_a'])} / mirror-constrained {fv(r['value_b'])} / pairing-type held-out {fv(r['value_c'])} (balanced accuracy)"
    return f"{r['arm_a']} {fv(r['value_a'])} -> {r['arm_b']} {fv(r['value_b'])}"
dumbbells(axC, C, 'Same model, different evaluation protocol', 'reported accuracy (%) [Yan et al.: balanced accuracy]', (40, 100), lab_c)

for ax, lab, x in [(axA, 'a', -0.55), (axB, 'b', -0.85), (axC, 'c', -0.2)]:
    add_panel_label(ax, lab, x=x, y=1.1, fontsize=12)
from matplotlib.lines import Line2D
handles = [Line2D([], [], marker='o', ls='', markerfacecolor='white', markeredgecolor=COLORS['gray_700'], label='first arm (reference / ablated / looser split; Huang: single split)'),
           Line2D([], [], marker='o', ls='', color=COLORS['gray_700'], label='second arm (full model / stricter split; Huang: 10-fold CV)')]
handles += [Line2D([], [], marker='o', ls='', color=SPLIT_COLORS[k], label=f'split: {k}') for k in ['within-subject', 'cross-subject', 'unclear']]
fig.legend(handles=handles, loc='lower center', ncol=3, fontsize=8.5, frameon=False, bbox_to_anchor=(0.5, -0.02))

# %%
fig.savefig('../fig_sec4_architecture_gain_vs_protocol_gain.png', dpi=300, bbox_inches='tight', facecolor='white', pad_inches=0.3)
fig
