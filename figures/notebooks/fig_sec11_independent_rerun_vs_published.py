# %% [markdown]
# # Published versus independently re-run performance of the same model
# Data: figure table `fig:sec11-independent-rerun-vs-published` (8 rows). Panel A: independent replications of a
# published result, one dumbbell per paper on its own metric scale (no shared axis, no averaging); Liu2025libeer is a
# single annotated mean gap. Panel B: self-consistency / parity checks shown as text. The fMRI row is not drawn.
# The Li2026leakage value uses the corrected value 3.55e-15 percentage points (the numeric field had dropped the exponent).

# %%
import sys
sys.path.insert(0, '.')
import textwrap
import pandas as pd
import matplotlib.pyplot as plt
from shared_style import SPLIT_COLORS, EVAL_MARKERS, COLORS, apply_style_print, save_figure, add_panel_label
# merged shared_style stores EVAL_MARKERS as (marker, filled); this figure uses the marker only
EVAL_MARKERS = {k: (v[0] if isinstance(v, tuple) else v) for k, v in EVAL_MARKERS.items()}
apply_style_print()
df = pd.read_csv('../data/fig_sec11_independent_rerun_vs_published_data.csv', dtype={'published': str, 'rerun': str, 'rerun_lo': str, 'rerun_hi': str, 'rerun2': str})
print('rows loaded:', len(df))

# %%
print('not drawn:', list(df.loc[df['audit_row_status'] == 'excluded_from_plot', 'cite_key']))
A = df[(df['panel'] == 'A') & (df['audit_row_status'] != 'excluded_from_plot')]
B = df[(df['panel'] == 'B') & (df['audit_row_status'] != 'excluded_from_plot')]
order = ['Kamrud2021effects', 'Johny2026large', 'Shahi2026eegdash', 'Kukhilava2025evaluation', 'Liu2025libeer']
A = A.set_index('cite_key').loc[order].reset_index()
print('panel A rows:', len(A), '| panel B rows:', len(B))
print(A[['cite_key', 'split_protocol_class', 'evaluation_protocol', 'published', 'rerun', 'rerun_lo', 'rerun_hi', 'rerun2', 'audit_row_status']].to_string())
def f(x):
    return float(x) if isinstance(x, str) and x.strip() != '' else None

# %%
fig = plt.figure(figsize=(7.4, 9.2))
gs = fig.add_gridspec(len(A) + 1, 1, height_ratios=[1] * len(A) + [1.2], hspace=1.9)
for i, r in A.iterrows():
    ax = fig.add_subplot(gs[i, 0])
    col = SPLIT_COLORS.get(r['split_protocol_class'], SPLIT_COLORS['unclear'])
    mk = EVAL_MARKERS['Open EEG Bench'] if r['evaluation_protocol'] == 'Open EEG Bench' else 'o'
    hollow = r['evaluation_protocol'] != 'Open EEG Bench'
    pub, rr, lo, hi, r2 = f(r['published']), f(r['rerun']), f(r['rerun_lo']), f(r['rerun_hi']), f(r['rerun2'])
    flag = ' *' if r['audit_row_status'] == 'flag_only' else ''
    if r['cite_key'] == 'Liu2025libeer':
        ax.plot([0, rr], [0, 0], color=COLORS['gray_500'], lw=1.0)
        ax.plot(0, 0, marker='|', color=COLORS['gray_900'], ms=10)
        ax.plot(rr, 0, marker=mk, ms=6, mfc='white' if hollow else col, mec=col, mew=1.4)
        ax.text(rr, 0.35, f'mean gap {rr}% below reported (17 models; max <10%)', fontsize=7, ha='center')
        ax.set_xlim(-0.5, 10)
        ax.set_xlabel('Reproduced below reported, % (0 = parity)', fontsize=8, labelpad=2)
    else:
        vals = [v for v in [pub, rr, lo, hi, r2] if v is not None]
        span = max(vals) - min(vals)
        if lo is not None:
            ax.plot([lo, hi], [0, 0], color=col, lw=4, alpha=0.55, solid_capstyle='butt')
            ax.plot([hi, pub], [0, 0], color=COLORS['gray_500'], lw=1.0, ls=':')
            ax.text((lo + hi) / 2, 0.35, f're-runs {lo}\u2013{hi}', fontsize=7, ha='center')
        else:
            ax.plot([rr, pub], [0, 0], color=COLORS['gray_500'], lw=1.0)
            ax.plot(rr, 0, marker=mk, ms=6, mfc='white' if hollow else col, mec=col, mew=1.4)
            ax.text(rr, 0.35, f're-run {r["rerun"]}', fontsize=7, ha='center')
        if r2 is not None:
            ax.plot(r2, 0, marker=mk, ms=6, mfc='white', mec=col, mew=1.0)
            ax.text(r2, -0.55, f'retrained {r["rerun2"]}', fontsize=7, ha='center')
        ax.plot(pub, 0, marker='D', ms=5, color=COLORS['gray_900'])
        ax.text(pub, 0.35, f'published {r["published"]}', fontsize=7, ha='center')
        ax.set_xlim(min(vals) - 0.25 * span, max(vals) + 0.25 * span)
        ax.set_xlabel(r['metric_plot'], fontsize=8, labelpad=2)
    ax.set_ylim(-0.9, 0.9)
    ax.set_yticks([])
    ax.spines['left'].set_visible(False)
    if r['cite_key'] == 'Liu2025libeer':
        gap = f'gap {rr:g}% (mean)'
    elif lo is not None:
        gap = f'gap {pub - hi:.1f} to {pub - lo:.1f} (native units)'
    else:
        gap = f'gap {pub - rr:.3g} (native units)'
    ax.set_title(f"{r['label']}{flag}  |  split: {r['split_protocol_class']}  |  evaluation: {r['evaluation_protocol']}  |  {gap}", loc='left', fontsize=8)
    if i == 0:
        add_panel_label(ax, 'A', x=-0.02, y=1.9, fontsize=11)
axb = fig.add_subplot(gs[len(A), 0])
axb.axis('off')
add_panel_label(axb, 'B', x=-0.02, y=1.15, fontsize=11)
axb.text(0.0, 1.0, 'Self-consistency and parity checks (gap \u2248 0 by construction; not independent replications)', fontsize=8, weight='bold', va='top')
yy = 0.68
for _, r in B.iterrows():
    shown = '3.55\u00d710\u207b\u00b9\u2075 pp (corrected value)' if r['cite_key'] == 'Li2026leakage' else str(r['value'])
    line = '\u2022 ' + r['label'] + ' (' + r['split_protocol'] + '; ' + r['evaluation_protocol'] + '): ' + r['metric_plot'] + ' = ' + shown + ' \u2014 ' + r['note']
    line = line.replace('|Delta|', '|\u0394|')
    wrapped = textwrap.fill(line, 118, subsequent_indent='   ')
    axb.text(0.0, yy, wrapped, fontsize=7, va='top')
    yy -= 0.2 * (wrapped.count('\n') + 1) + 0.08
from matplotlib.lines import Line2D
h = [Line2D([], [], marker='D', ls='', color=COLORS['gray_900'], label='published value'),
     Line2D([], [], marker='o', ls='', mfc='white', mec=SPLIT_COLORS['pooled'], mew=1.4, label='re-run, pooled split (author-defined)'),
     Line2D([], [], marker='o', ls='', mfc='white', mec=SPLIT_COLORS['within-subject'], mew=1.4, label='re-run, within-subject (author-defined)'),
     Line2D([], [], marker='s', ls='', color=SPLIT_COLORS['cross-subject'], label='re-run, cross-subject benchmark task splits (Open EEG Bench)'),
     Line2D([], [], marker='o', ls='', mfc='white', mec=SPLIT_COLORS['unclear'], mew=1.4, label='re-run, split unclear (author-defined)')]
fig.legend(handles=h, loc='lower center', ncol=2, fontsize=7, frameon=False, bbox_to_anchor=(0.5, -0.04))
fig.text(0.06, -0.075, '* Caveated row. Johny and Sankoorikal: published 83.08 and the re-runs are ROC-AUC. Each axis is scaled to its own row; gaps are printed in native units. Liu et al.: mean gap '
        'drawn once, from the journal version;\n   the same work appears under its preprint DOI elsewhere with the opposite '
        'sign convention, so the sign of this single summary value is not independently confirmed.', fontsize=7, va='top', color=COLORS['gray_700'])

# %%
save_figure(fig, '../fig_sec11_independent_rerun_vs_published.png')
print('saved ../fig_sec11_independent_rerun_vs_published.png')
