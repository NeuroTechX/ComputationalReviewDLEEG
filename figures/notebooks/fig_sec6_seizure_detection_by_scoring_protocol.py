# %% [markdown]
# # Seizure-detection performance by scoring unit and split protocol
# Data: package figure_data entry `fig:sec6-seizure-detection-by-scoring-protocol` (cluster_06 figure_data[1] seizure-detection-numbers-by-scoring-protocol
# and figure_data[5] epoch-level-versus-event-level-seizure-scoring; evidence version 1c91146b-8fa5-4fe0-a47c-300844552ba5).
# Restructured per figure audit: no shared axis. Panel A = within-paper contrasts (each paper its own control);
# Panel B = table of remaining rows with native metrics grouped by task x scoring level x split x modality. No ranking, no pooling.

# %%
import sys; sys.path.insert(0, '.')
import pandas as pd
import textwrap
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from shared_style import COLORS, apply_style, apply_style_print, save_figure, SPLIT_COLORS, SPLIT_MARKERS, REFERENCE_COLORS, DOUBLE_COLUMN_IN, add_panel_label, lighten_color
apply_style_print()
df = pd.read_csv('../data/fig_sec6_seizure_detection_by_scoring_protocol_data.csv')
print('rows in figure_data entry:', len(df))
print('audit row status:', df['audit_row_status'].fillna('ok').value_counts().to_dict())

# %%
excluded = df[df['audit_row_status'].eq('excluded_from_plot')]
print('excluded from plotting (text only):', excluded['cite_key'].tolist())
A = df[df['panel'].eq('A')].copy()
Bt = df[df['panel'].isin(['B', 'B-text'])].copy()
print('Panel A pairs:', len(A), A['cite_key'].tolist())
print('Panel B rows:', len(Bt))
print('Not plotted as pair (reason):')
for _, r in df[df['writer_note'].notna()].iterrows():
    print(' -', r['cite_key'], ':', r['writer_note'])
order_A = ['Gomez2020automatic', 'Wang2021one', 'Roy2020seizure', 'Wu2024time']
A = A.set_index('cite_key').loc[order_A].reset_index()
task_order = {'detection': 0, 'prediction': 1, 'seizure-type classification': 2}
Bt['task_rank'] = Bt['task'].map(task_order)
Bt = Bt.sort_values(['task_rank', 'scoring_level', 'split_protocol_class', 'cite_key'])

# %%
fig = plt.figure(figsize=(DOUBLE_COLUMN_IN, 9.6))
gs = fig.add_gridspec(2, 1, height_ratios=[1.0, 1.75], hspace=0.2)
gsa = gs[0].subgridspec(2, 2, hspace=0.95, wspace=0.55)
axes = [fig.add_subplot(gsa[i // 2, i % 2]) for i in range(4)]
for ax, (_, r) in zip(axes, A.iterrows()):
    top = 100 if r['scale'] == 'percent' else 1.0
    ya, yb = 1, 0
    ax.plot([r['arm_a_value'], r['arm_b_value']], [ya, yb], color=COLORS['gray_300'], lw=1.0, zorder=1)
    for y, v, l, s in [(ya, r['arm_a_value'], r['arm_a_label'], r['arm_a_split']), (yb, r['arm_b_value'], r['arm_b_label'], r['arm_b_split'])]:
        ax.scatter([v], [y], s=42, color=SPLIT_COLORS[s], marker=SPLIT_MARKERS[s], edgecolor='black', linewidth=0.5, zorder=3)
        ax.annotate(f'{v:g}', (v, y), xytext=(0, 6), textcoords='offset points', ha='center', fontsize=8)
    if isinstance(r.get('alt_a_value'), (int, float)) and not pd.isna(r.get('alt_a_value')):
        # second within-paper pair (different model / split), drawn with its own split marker
        ax.plot([r['alt_a_value'], r['alt_b_value']], [ya, yb], color=COLORS['gray_300'], lw=1.0, ls='--', zorder=1)
        for y, v in [(ya, r['alt_a_value']), (yb, r['alt_b_value'])]:
            ax.scatter([v], [y], s=42, color=SPLIT_COLORS[r['alt_split']], marker=SPLIT_MARKERS[r['alt_split']], edgecolor='black', linewidth=0.5, zorder=3)
            ax.annotate(f'{v:g}', (v, y), xytext=(0, -12), textcoords='offset points', ha='center', fontsize=8)
    ax.set_yticks([ya, yb]); ax.set_yticklabels([textwrap.fill(r['arm_a_label'], 14), textwrap.fill(r['arm_b_label'], 14)])
    ax.set_ylim(-0.6, 1.7); ax.set_xlim(0, top * 1.04)
    ax.set_xlabel(r['metric_label'])
    star = '*' if r['abstract_only'] else ''
    ax.set_title(r['label'] + star, fontsize=9, loc='left')
add_panel_label(axes[0], 'a', x=-0.42, y=1.45, fontsize=11)
handles = [Line2D([], [], marker=SPLIT_MARKERS[k], color='w', markerfacecolor=SPLIT_COLORS[k], markeredgecolor='black', markersize=6, label=lbl)
           for k, lbl in [('cross-subject', 'patient-disjoint (cross-subject)'), ('within-subject', 'patient-specific (within-subject)'),
                          ('pooled', 'seizure-wise CV (same patients in train and test)'), ('unclear', 'split not stated')]]
fig.legend(handles=handles, loc='upper center', bbox_to_anchor=(0.5, 0.995), ncol=2, frameon=False, fontsize=8)

# %%
axt = fig.add_subplot(gs[1]); axt.axis('off')
add_panel_label(axt, 'b', x=0.0, y=1.02, fontsize=11)
split_disp = {'cross-subject': 'patient-disjoint', 'within-subject': 'patient-specific', 'unclear': 'not stated', 'pooled': 'pooled'}
from matplotlib.patches import Rectangle
headers = ['Task; scoring', 'Split', 'Modality; population', 'Study', 'Reported value (native metric)']
W = [17, 10, 22, 14, 38]                    # wrap widths (characters)
X = [0.0, 0.17, 0.28, 0.51, 0.66, 1.0]      # column edges (axes fraction)
rows = []
for _, r in Bt.iterrows():
    star = '*' if r['abstract_only'] else ''
    txt = r['native_metric_text'] + (' [text only]' if r['panel'] == 'B-text' else '')
    raw = [f"{r['task']}; {r['scoring_level']}", split_disp.get(r['split_protocol_class'], r['split_protocol_class']),
           f"{r['modality']}; {r['population']}", r['label'] + star, txt]
    rows.append(([textwrap.fill(str(x), w) for x, w in zip(raw, W)], r['split_protocol_class']))
line_h = 0.034
y = 0.97
for j, h in enumerate(headers):
    axt.text(X[j] + 0.005, y, h, fontsize=7.5, weight='bold', va='top', transform=axt.transAxes)
y -= line_h * 1.4
axt.plot([0, 1], [y + line_h * 0.3] * 2, color=COLORS['gray_500'], lw=0.6, transform=axt.transAxes)
for cells_r, split in rows:
    n = max(c.count('\n') + 1 for c in cells_r)
    hgt = line_h * n + line_h * 0.35
    axt.add_patch(Rectangle((X[1], y - hgt + line_h * 0.3), X[2] - X[1] - 0.005, hgt, transform=axt.transAxes,
                            facecolor=lighten_color(SPLIT_COLORS[split], 0.6), edgecolor='none', zorder=0))
    for j, c in enumerate(cells_r):
        axt.text(X[j] + 0.005, y, c, fontsize=7.5, va='top', transform=axt.transAxes, linespacing=1.15)
    y -= hgt
    axt.plot([0, 1], [y + line_h * 0.3] * 2, color=COLORS['gray_300'], lw=0.5, transform=axt.transAxes)
axt.text(0.0, y - 0.005, '* value stated in the paper\'s abstract. Rows are grouped, not ranked; metrics are not on a common scale.',
         transform=axt.transAxes, fontsize=7.5, color=COLORS['gray_700'], va='top')

# %%
save_figure(fig, '../fig_sec6_seizure_detection_by_scoring_protocol.png')
print('saved ../fig_sec6_seizure_detection_by_scoring_protocol.png')
