# %% [markdown]
# # Clinical pretraining results against the control each paper reports (direction-of-effect matrix)
# Data: package figure_data entry `fig:sec6-clinical-pretraining-vs-control` (cluster_06 figure_data clinical-pretraining-gain-vs-control-frame6
# and pretraining-gain-under-matched-controls-frame4). Restructured per figure audit into a table-form matrix grouped by control type;
# only the direction of each within-paper contrast is compared. Wang et al. 2025 (recording-paradigm ablation) and Wu et al. 2025
# (challenge rank without pretraining) are not pretraining-versus-control contrasts and are moved out of the figure.

# %%
import sys; sys.path.insert(0, '.')
import textwrap
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from shared_style import COLORS, apply_style_print, save_figure, SPLIT_COLORS, CHECKLIST_COLORS, CHECKLIST_HATCH, DOUBLE_COLUMN_IN, lighten_color
apply_style_print()
src = pd.read_csv('../data/fig_sec6_clinical_pretraining_vs_control_source_rows.csv')
d = pd.read_csv('../data/fig_sec6_clinical_pretraining_vs_control_data.csv')
print('source rows in figure_data entry:', len(src), '| audit status:', src['audit_row_status'].fillna('ok').value_counts().to_dict())
moved = sorted(set(src['cite_key']) - set(d['cite_key']))
print('moved out of figure (not pretraining-vs-control contrasts):', moved)
print('matrix rows:', len(d), '| papers:', d['cite_key'].nunique())
print('corrected values used:', d.loc[d['audit_row_status'].eq('corrected'), ['cite_key', 'value_audited']].values.tolist())

# %%
glyph = {'+': ('▲', 'favours pretrained / transfer arm'), '0': ('●', 'no difference on re-run'), '−': ('▼', 'favours the supervised baseline'),
         '−q': ('▽', 'favours the supervised baseline (qualitative statement, no paired value)')}
dcol = {'+': COLORS['gray_900'], '0': COLORS['gray_500'], '−': COLORS['gray_900'], '−q': COLORS['gray_700']}
split_disp = {'cross-subject': 'cross-subject', 'within-subject': 'within-subject', 'unclear': 'not stated'}
headers = ['Study', 'Metric', 'Arms as reported', 'Dir.', 'Split', 'Modality;\npopulation', 'Random-init\ncontrol']
X = [0.0, 0.12, 0.27, 0.56, 0.60, 0.70, 0.88, 1.0]
W = [max(3, int((X[i + 1] - X[i]) * 118 * 0.78)) for i in range(7)]
W[3] = 3

fig, ax = plt.subplots(figsize=(DOUBLE_COLUMN_IN, 10.5))
ax.axis('off')
line_h = 0.0165
y = 0.995
for j, h in enumerate(headers):
    ax.text(X[j] + 0.004, y, h, fontsize=7.5, weight='bold', va='top', transform=ax.transAxes)
y -= line_h * 2.3
for g, gd in d.groupby('group', sort=True):
    ax.add_patch(Rectangle((0, y - line_h * 1.1), 1, line_h * 1.25, transform=ax.transAxes, facecolor=COLORS['gray_100'], edgecolor='none', clip_on=False))
    ax.text(0.004, y, g[3:], fontsize=8, weight='bold', va='top', transform=ax.transAxes)
    y -= line_h * 1.45
    for _, r in gd.iterrows():
        star = '*' if r['text_access'] == 'abstract_only' else ''
        note = f" [{r['note']}]" if isinstance(r['note'], str) and r['note'] else ''
        cells = [r['label'] + star, r['metric'], r['arms_as_reported'] + note, '', split_disp[r['split_protocol_class']], r['modality_population'], '']
        wrapped = [textwrap.fill(str(c), w) if w > 3 else c for c, w in zip(cells, W)]
        n = max(c.count('\n') + 1 for c in wrapped)
        hgt = line_h * n + line_h * 0.45
        ax.add_patch(Rectangle((X[4], y - hgt + line_h * 0.35), X[5] - X[4] - 0.004, hgt, transform=ax.transAxes,
                               facecolor=lighten_color(SPLIT_COLORS[r['split_protocol_class']], 0.6), edgecolor='none', clip_on=False))
        for j, c in enumerate(wrapped):
            if c:
                ax.text(X[j] + 0.004, y, c, fontsize=7.5, va='top', transform=ax.transAxes, linespacing=1.15)
        gch = glyph[r['direction']][0]
        ax.text(X[3] + 0.012, y, gch, fontsize=9, va='top', transform=ax.transAxes, color=dcol[r['direction']])
        v = r['random_init_verdict']
        if v in CHECKLIST_COLORS:
            ax.add_patch(Rectangle((X[6] + 0.006, y - line_h * 0.85), 0.022, line_h * 0.8, transform=ax.transAxes,
                                   facecolor=CHECKLIST_COLORS[v], hatch=CHECKLIST_HATCH[v], edgecolor=COLORS['gray_700'], lw=0.5))
            ax.text(X[6] + 0.034, y, v.replace('_', ' '), fontsize=7.5, va='top', transform=ax.transAxes)
        else:
            ax.text(X[6] + 0.006, y, '— (not coded)', fontsize=7.5, va='top', transform=ax.transAxes)
        y -= hgt
        ax.plot([0, 1], [y + line_h * 0.35] * 2, color=COLORS['gray_300'], lw=0.5, transform=ax.transAxes)
    y -= line_h * 0.4
key = '   '.join(f'{g} {t}' for g, t in glyph.values())
ax.text(0.0, y - 0.005, textwrap.fill('Direction: ' + key + '.   Split cell colour: blue cross-subject, orange within-subject, grey not stated.', 110),
        fontsize=7.5, va='top', transform=ax.transAxes, color=COLORS['gray_700'])
ax.text(0.0, y - 0.005 - line_h * 3.6,
        textwrap.fill('* value stated in the paper\'s abstract. Metrics, datasets and controls differ by row: only the direction '
                'of each within-paper contrast is shown, never averaged.', 110),
        fontsize=7.5, va='top', transform=ax.transAxes, color=COLORS['gray_700'])

# %%
save_figure(fig, '../fig_sec6_clinical_pretraining_vs_control.png')
print('saved ../fig_sec6_clinical_pretraining_vs_control.png')
