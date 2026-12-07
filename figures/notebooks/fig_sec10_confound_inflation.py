# %% [markdown]
# # fig_sec10_confound_inflation
# Within-paper confound and artefact-handling contrasts, grouped by manipulation family.
# Data: `../data/fig_sec10_confound_inflation_data.csv` (rows taken verbatim from the section's figure table).
# Each paper is drawn in its own native units; there is no cross-paper axis, mean or pooled estimate.
# Row handling: one source row was excluded upstream under the quarantine rule and is absent from the CSV.
# Pinto Neto 2026 is a modality ablation, not a confound, and is not drawn.
# Bindra and Panwar 2026 is drawn as text only because its dataset label is unverified (flagged row).
# Jochmann et al. 2023: only the post-removal value (74% +/- 2%) is traceable to a verbatim sentence, so no pre-removal point is drawn.

# %%
import sys
sys.path.insert(0, '.')
import textwrap
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from shared_style import (COLORS, SPLIT_COLORS, SPLIT_MARKERS, DIRECTION_COLORS,
                          apply_style_print, save_figure)
apply_style_print()
df = pd.read_csv('../data/fig_sec10_confound_inflation_data.csv')
print('rows in data file:', len(df))
print(df.groupby(['panel', 'plot_kind']).size().to_string())
print('flagged rows:', df.loc[df.audit_row_status.fillna('') != '', 'cite_key'].tolist())

# %%
def row(key):
    return df.loc[df.cite_key == key].iloc[0]

def mk(r):
    s = r.split_plot
    return dict(marker=SPLIT_MARKERS[s], color=SPLIT_COLORS[s], markeredgecolor='black',
                markeredgewidth=0.5, markersize=6, linestyle='none')

fig = plt.figure(figsize=(7.6, 10.2))
gs = fig.add_gridspec(4, 5, height_ratios=[1.2, 1.15, 1.1, 0.35], hspace=1.35, wspace=1.2)

# ---- Panel A: stimulus / block-design confounds ----
axA = fig.add_subplot(gs[0, 0:3])
a_keys = ['Palazzo2021decoding', 'Bharadwaj2023still', 'Ahmed2021object']
for i, k in enumerate(a_keys):
    r = row(k)
    axA.hlines(i, 0, 62, color=COLORS['gray_300'], lw=0.6, ls=':', zorder=0)  # row guide only; values drawn as points, not bars
    axA.plot(r.arm_a_value, i, **mk(r))
    flag = ' (flag: garbled source sentence)' if str(r.audit_row_status) == 'flag_only' else ''
    axA.text(r.arm_a_value + 1.2, i, f'{r.value_verbatim.split(" ")[0]}{flag}', va='center', fontsize=8)
axA.axvline(2.5, color='black', ls=':', lw=1)
axA.text(3.2, -0.55, 'chance 2.5%', fontsize=8, va='bottom')
axA.set_ylim(2.5, -0.8)
axA.set_yticks(range(len(a_keys)))
axA.set_yticklabels([f'{row(k).label}\n{row(k).arm_a_label}' for k in a_keys], fontsize=8)
axA.set_xlim(0, 62)
axA.set_xlabel('40-class accuracy (%)')
axA.set_title('A  Stimulus / block-design confounds\n(separate datasets; not one manipulation)', loc='left', fontsize=9, fontweight='bold')

axA2 = fig.add_subplot(gs[0, 3:5])
r = row('Kilgallen2025repeated')
axA2.hlines(0, r.arm_a_value, r.arm_b_value, color=SPLIT_COLORS[r.split_plot], lw=4)
axA2.plot([r.arm_a_value, r.arm_b_value], [0, 0], **mk(r))
axA2.text((r.arm_a_value + r.arm_b_value) / 2, 0.28, f'{r.value_verbatim}\noverestimated', ha='center', fontsize=8)
axA2.text(0.2, 1.15, f"{row('Yan2025overestimated').label}:\nsignificant drop, block to\nnon-block design (no number)",
          fontsize=8, va='center', color=COLORS['gray_700'])
axA2.set_ylim(-0.6, 1.7)
axA2.set_yticks([0])
axA2.set_yticklabels([r.label], fontsize=8)
axA2.set_xlim(0, 10)
axA2.set_xlabel('accuracy points overestimated')
axA2.set_title('repeated-stimulus confound', loc='left', fontsize=9)

# ---- Panel B: artefact removal, one mini-axis per paper in native units ----
b_keys = ['Hu2025ica', 'VanStigt2023effect', 'Jochmann2023sex', 'Nguyen2026lightweight', 'Sarkar2026nasr']
for j, k in enumerate(b_keys):
    ax = fig.add_subplot(gs[1, j])
    r = row(k)
    if r.plot_kind == 'slope':
        ax.plot([0, 1], [r.arm_a_value, r.arm_b_value], color=COLORS['gray_500'], lw=1)
        ax.plot([0, 1], [r.arm_a_value, r.arm_b_value], **mk(r))
        for x, v in [(0, r.arm_a_value), (1, r.arm_b_value)]:
            ax.text(x, v, f' {v:g}', fontsize=8, va='bottom', ha='center')
        lo, hi = sorted([r.arm_a_value, r.arm_b_value])
        pad = max((hi - lo) * 0.8, abs(hi) * 0.04)
        ax.set_ylim(lo - pad, hi + pad * 1.6)
        ax.set_xticks([0, 1]); ax.set_xticklabels([r.arm_a_label, r.arm_b_label], rotation=35, ha='right', fontsize=8)
        if not r.higher_is_better:
            ax.invert_yaxis()
    elif r.plot_kind == 'change':
        ax.annotate('', xy=(0.5, r.change_value), xytext=(0.5, 0),
                    arrowprops=dict(arrowstyle='-|>', color=DIRECTION_COLORS['gain'], lw=1.5))
        ax.plot(0.5, r.change_value, **mk(r))
        ax.text(0.62, r.change_value, f'+{r.change_value:.2f}', fontsize=8, va='center')
        ax.axhline(0, color='black', lw=0.6)
        ax.set_ylim(-4, 36); ax.set_xlim(0, 1.4)
        ax.set_xticks([0.5]); ax.set_xticklabels(['after vs before ICA'], rotation=35, ha='right', fontsize=8)
    elif r.plot_kind == 'after_only':
        ax.errorbar(1, r.arm_b_value, yerr=r.arm_b_err, color='black', capsize=3, lw=0.8)
        ax.plot(1, r.arm_b_value, **mk(r))
        ax.annotate('dropped to', xy=(1, r.arm_b_value + 2.5), xytext=(0.15, r.arm_b_value + 7),
                    arrowprops=dict(arrowstyle='-|>', color=DIRECTION_COLORS['drop'], lw=1.2), fontsize=8)
        ax.text(1.08, r.arm_b_value, f' {r.arm_b_value:g}', fontsize=8, va='center')
        ax.set_ylim(64, 86); ax.set_xlim(-0.2, 1.6)
        ax.set_xticks([1]); ax.set_xticklabels([r.arm_b_label], rotation=35, ha='right', fontsize=8)
    ax.set_ylabel(textwrap.fill(r.unit, 22), fontsize=8)
    d = r.direction.split(' (')[0]
    dcol = DIRECTION_COLORS.get('gain' if 'gain' in d or 'better' in d else ('drop' if 'drop' in d else 'no change'))
    ax.set_title(textwrap.fill(r.label, 22) + f'\n[{textwrap.fill(d, 18)}]', fontsize=8, color=dcol)
    if j == 0:
        pos = ax.get_position()
        fig.text(0.07, pos.y1 + 0.062, 'B  Artefact removal (each paper in its own native units; direction varies)',
                 fontsize=9, fontweight='bold')

# ---- Panel C: spectral / latency interventions ----
axC = fig.add_subplot(gs[2, 0:2])
r = row('Li2024assessing')
axC.plot([0, 1], [r.arm_a_value, r.arm_b_value], color=COLORS['gray_500'], lw=1)
axC.plot([0, 1], [r.arm_a_value, r.arm_b_value], **mk(r))
for x, v in [(0, r.arm_a_value), (1, r.arm_b_value)]:
    axC.text(x, v + 0.4, f'{v:g}', ha='center', fontsize=8)
axC.set_xticks([0, 1]); axC.set_xticklabels([r.arm_a_label, r.arm_b_label], rotation=0, ha='center', fontsize=8)
axC.set_ylim(64, 76); axC.set_xlim(-0.4, 1.4)
axC.text(0.5, 0.06, f'change {r.arm_b_value - r.arm_a_value:+g} points; y-axis starts at 64'.replace('-', '\u2212', 1), transform=axC.transAxes, ha='center', fontsize=7.5, color=COLORS['gray_700'])
axC.set_ylabel(r.unit, fontsize=8)
axC.set_title(f'C  Spectral / latency interventions\n{r.label} [drop]', loc='left', fontsize=9, fontweight='bold')
rb = row('Bindra2026spectral')
axC.text(0.0, -0.58, f'{rb.label}: aperiodic flattening lowers balanced accuracy;\nvalue not drawn (flag: dataset label TUAB vs sleep-wake unverified)',
         transform=axC.transAxes, fontsize=8, va='top', color=COLORS['gray_700'])

# ---- Panel D: pretraining leakage ----
axD = fig.add_subplot(gs[2, 3:5])
r = row('Yu2026neural')
axD.plot([0, 1], [r.arm_a_value, r.arm_b_value], color=COLORS['gray_500'], lw=1)
axD.plot([0, 1], [r.arm_a_value, r.arm_b_value], **mk(r))
for x, v in [(0, r.arm_a_value), (1, r.arm_b_value)]:
    axD.text(x, v + 0.12, f'{v:g}', ha='center', fontsize=8)
axD.set_xticks([0, 1]); axD.set_xticklabels([r.arm_a_label, r.arm_b_label], rotation=20, ha='right', fontsize=8)
axD.set_ylim(82.0, 84.6); axD.set_xlim(-0.4, 1.4)
axD.text(0.5, 0.06, f'change {r.arm_b_value - r.arm_a_value:+.2f} points; y-axis starts at 82'.replace('-', '\u2212', 1), transform=axD.transAxes, ha='center', fontsize=7.5, color=COLORS['gray_700'])
axD.set_ylabel(textwrap.fill(r.unit, 22), fontsize=8)
axD.set_title(f'D  Pretraining-manifest leakage\n{r.label} [drop; named benchmark]', loc='left', fontsize=9, fontweight='bold')

# ---- legend / note ----
axL = fig.add_subplot(gs[3, :]); axL.axis('off')
handles = [Line2D([], [], marker=SPLIT_MARKERS[s], color=SPLIT_COLORS[s], markeredgecolor='black',
                  markeredgewidth=0.5, linestyle='none', markersize=6, label=('unclear or benchmark-defined' if s == 'unclear' else s))
           for s in ['pooled', 'within-subject', 'cross-subject', 'unclear']]
axL.legend(handles=handles, title='split protocol (colour + marker)', ncol=4, loc='upper center', frameon=False)
axL.text(0.5, -0.45, 'Not drawn: Pinto Neto 2026 (EEG vs EMG modality ablation, not a confound manipulation).',
         ha='center', transform=axL.transAxes, fontsize=8, color=COLORS['gray_700'])

# %%
save_figure(fig, '../fig_sec10_confound_inflation.png')
print('saved ../fig_sec10_confound_inflation.png')
