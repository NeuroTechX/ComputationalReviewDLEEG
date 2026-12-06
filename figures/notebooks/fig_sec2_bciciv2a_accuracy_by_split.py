# # fig_sec2_bciciv2a_accuracy_by_split
# Reported 4-class motor-imagery accuracy on BCI Competition IV-2a, in two panels by split protocol (within-subject vs leave-one-subject-out). No statistic is computed across panels.
# Data: `fig_sec2_bciciv2a_accuracy_by_split_data.csv` (evidence-database figure_data `fig:sec2-bciciv2a-accuracy-by-split`, from cluster_02 `bciiv2a-accuracy-by-split-protocol` and `bciciv2a-accuracy-by-split-protocol-frame6`).
# Restricted to 4-class BCI IV-2a accuracies per the comparability audit: one row excluded (no numeric value), seven omitted (binary task, non-2a dataset, deltas or balanced accuracy with unstated split); reasons are printed below. The LOSO value for Tejesh et al. is the audit-corrected 55.50 (not the 93.67 binary within-subject headline). `*` = value taken from an abstract.

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import ConnectionPatch
from shared_style import COLORS, SPLIT_COLORS, apply_style, save_figure
apply_style()
DATA = '../data/fig_sec2_bciciv2a_accuracy_by_split_data.csv'
df = pd.read_csv(DATA)
print('rows in data file:', len(df), '| distinct papers:', df.cite_key.nunique())
plot = df[df.plot_status == 'plotted'].copy()
print('accuracy arms plotted (4-class BCI IV-2a only):', len(plot), 'from', plot.cite_key.nunique(), 'papers')
print('rows not plotted, with reason:')
print(df.loc[df.plot_status != 'plotted', ['cite_key', 'plot_status']].to_string(index=False))
print('corrected rows (comparability audit):', df.loc[df.audit_row_status == 'corrected', ['cite_key', 'value_audited']].to_dict('records'))

panels = [('within-subject', 'a  Within-subject (subject-specific)', SPLIT_COLORS['within-subject']),
          ('cross-subject (LOSO)', 'b  Cross-subject (LOSO, or protocol not stated)', SPLIT_COLORS['cross-subject'])]
SESSION_MARKER = {'held-out session': 's', 'trial-level split': 'o', 'not stated': 'D', '': 'o'}
def xlabel(r):
    return r.label + ('*' if r.text_access == 'abstract_only' else '')
for p, _, _ in panels:
    sub = plot[plot.panel == p].sort_values('accuracy_pct', ascending=False)
    print(p, '->', ', '.join(f"{k} {v}" for k, v in zip(sub.cite_key, sub.accuracy_pct)))

fig, axes = plt.subplots(1, 2, figsize=(15, 7), sharey=True, gridspec_kw={'wspace': 0.06})
pos = {}
pair_style = {'Tejesh2026sliding': ':', 'Aktar2025balancing': '--', 'Akuthota2026dual': '-'}
for ax, (p, title, col) in zip(axes, panels):
    sub = plot[plot.panel == p].copy()
    # papers reporting both protocols are placed next to the panel gap so their linking lines stay short
    pair_order = list(pair_style) if p == 'within-subject' else list(pair_style)[::-1]   # mirrored, so links are nested
    unpaired = sub[~sub.cite_key.isin(pair_order)].sort_values('label')  # ordered by paper, not by accuracy
    paired = sub.set_index('cite_key').loc[pair_order].reset_index()
    sub = (pd.concat([unpaired, paired]) if p == 'within-subject' else pd.concat([paired, unpaired])).reset_index(drop=True)
    for i, r in sub.iterrows():
        sd = r.sd_pct if pd.notna(r.sd_pct) else None
        if sd is not None:
            ax.errorbar(i, r.accuracy_pct, yerr=sd, color=col, lw=1.2, capsize=4, alpha=0.7, zorder=2)
        sep = isinstance(r.separate_mark, str) and r.separate_mark != ''
        mcol = COLORS['gray_500'] if sep else col
        mk = '^' if sep else SESSION_MARKER.get(r.session_handling if isinstance(r.session_handling, str) else '', 'o')
        ax.plot(i, r.accuracy_pct, marker=mk, ms=11, mfc='white', mec=mcol, mew=2.4, zorder=3)  # hollow = author-defined protocol
        if sep:
            ax.annotate(r.separate_mark, (i, r.accuracy_pct), xytext=(0, -18), textcoords='offset points', ha='center', fontsize=8.5, color=COLORS['gray_700'])
        vtxt = f"{r.accuracy_pct:.2f}".rstrip('0'); vtxt = vtxt + '0' if vtxt.endswith('.') else vtxt
        ax.annotate(vtxt, (i, r.accuracy_pct), xytext=(9, 0),
                    textcoords='offset points', va='center', fontsize=10, color=COLORS['gray_900'])
        pos[(r.cite_key, p)] = (i, r.accuracy_pct)
    ax.set_xticks(range(len(sub)))
    ax.set_xticklabels([xlabel(r) for _, r in sub.iterrows()], rotation=40, ha='right', fontsize=10.5)
    ax.set_xlim(-0.6, len(sub) - 0.2)
    ax.axhline(25, color=COLORS['gray_500'], ls='--', lw=1)
    ax.text(len(sub) - 0.3, 26, 'chance (4 classes, 25%)', ha='right', va='bottom', fontsize=9.5, color=COLORS['gray_500'])
    ax.set_title(title, loc='left', fontsize=13, color=col, fontweight='bold')
    ax.grid(axis='y')
axes[0].set_ylim(0, 100)
axes[0].set_ylabel('Reported 4-class accuracy on BCI IV-2a (%)')
for k, ls in pair_style.items():
    (x0, y0), (x1, y1) = pos[(k, 'within-subject')], pos[(k, 'cross-subject (LOSO)')]
    con = ConnectionPatch(xyA=(x0, y0), coordsA=axes[0].transData, xyB=(x1, y1), coordsB=axes[1].transData,
                          color=COLORS['gray_700'], lw=1.3, ls=ls, alpha=0.8, zorder=1)
    fig.add_artist(con)
handles = [plt.Line2D([], [], color=COLORS['gray_700'], ls=ls, lw=1.3, label=f"same paper, both protocols: {plot.loc[plot.cite_key == k, 'label'].iloc[0]}")
           for k, ls in pair_style.items()]
handles += [plt.Line2D([], [], marker='o', ls='', mfc='white', mec='black', mew=2, ms=10, label='hollow marker = author-defined evaluation protocol'),
            plt.Line2D([], [], color='black', lw=1.2, label='error bar = ± SD across subjects, where reported'),
            plt.Line2D([], [], marker='s', ls='', mfc='white', mec=SPLIT_COLORS['within-subject'], mew=2, ms=10, label='(a) held-out session (cross-session)'),
            plt.Line2D([], [], marker='o', ls='', mfc='white', mec=SPLIT_COLORS['within-subject'], mew=2, ms=10, label='(a) trial-level split within subject'),
            plt.Line2D([], [], marker='D', ls='', mfc='white', mec=SPLIT_COLORS['within-subject'], mew=2, ms=9, label='(a) session handling not stated'),
            plt.Line2D([], [], marker='^', ls='', mfc='white', mec=COLORS['gray_500'], mew=2, ms=10, label='(b) separately marked: class count not confirmed')]
fig.legend(handles=handles, loc='lower center', ncol=2, frameon=False, bbox_to_anchor=(0.5, -0.45), fontsize=10)

save_figure(fig, '../fig_sec2_bciciv2a_accuracy_by_split.png')
print('saved ../fig_sec2_bciciv2a_accuracy_by_split.png')
