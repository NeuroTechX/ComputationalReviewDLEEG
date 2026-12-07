# Figure: offline versus online / shifted performance of the same BCI system, within-paper pairs only (section: brain-computer interfaces)
# Data: figure_data_sec7-offline-vs-online.csv (rows copied from the evidence-database comparison fig:sec7-offline-vs-online;
# sources offline-vs-online-same-system and offline-to-online-and-session-gaps).
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from shared_style import COLORS, SPLIT_COLORS, FONT_PT, WIDTH_IN, apply_style_print, save_figure, add_panel_label
apply_style_print()
df = pd.read_csv('../data/figure_data_sec7-offline-vs-online.csv')
print('rows loaded:', len(df))
print('rows excluded_from_plot:', int((df['audit_row_status'] == 'excluded_from_plot').sum()))
df = df[df['audit_row_status'] != 'excluded_from_plot']
print('rows after exclusions:', len(df), '| flag_only rows:', int((df['audit_row_status'] == 'flag_only').sum()))

# %%
# Panel A: offline -> online; Panel B: hardware / session / subject shift; Panel C: single online values with no matched
# offline arm (table, not slopes). Lines are within-paper contrasts; nothing is averaged across papers.
A = df[df['panel'] == 'A'].reset_index(drop=True)
B = df[df['panel'] == 'B'].reset_index(drop=True)
T = df[df['panel'] == 'table'].reset_index(drop=True)
print(A[['label', 'value_arm1', 'value_arm2', 'chance_arm1', 'chance_arm2']].to_string(index=False))
print(B[['label', 'contrast', 'value_arm1', 'value_arm2']].to_string(index=False))
print(T[['label', 'arm1', 'value_arm1']].to_string(index=False))

# %%
fig = plt.figure(figsize=(WIDTH_IN['double_column'], 4.6))
gs = fig.add_gridspec(2, 2, height_ratios=[3.2, 1], hspace=0.55, wspace=0.95)
axA = fig.add_subplot(gs[0, 0]); axB = fig.add_subplot(gs[0, 1], sharey=axA); axT = fig.add_subplot(gs[1, :])

def slope(ax, sub, xlabels, label_offsets):
    for i, r in sub.iterrows():
        col = SPLIT_COLORS[r['split_protocol']]
        ls = '--' if r['linestyle'] == 'dashed' else '-'
        ax.plot([0, 1], [r['value_arm1'], r['value_arm2']], color=col, ls=ls, lw=1.5, marker='o', ms=5,
                mfc='white', mec=col, mew=1.4, zorder=3)
        if r['audit_row_status'] == 'flag_only':
            ax.plot(0, r['value_arm1'], marker='x', ms=8, color=COLORS['flag_marker'], mew=1.3, zorder=4)
        for x, ch in ((0, r['chance_arm1']), (1, r['chance_arm2'])):
            if pd.notna(ch):
                ax.hlines(ch, x - 0.06, x + 0.06, color=col, lw=2.2, alpha=0.6, zorder=2)
        if pd.notna(r['extra_point']):
            ax.plot(1, r['extra_point'], marker='D', ms=5, mfc='white', mec=col, mew=1.2, ls='none', zorder=3)
            ax.annotate(f"{r['label']}: with adaptation {r['extra_point']:g}%", (1, r['extra_point']), xytext=(7, 7), textcoords='offset points',
                        va='center', ha='left', fontsize=FONT_PT['annotation'] - 1, color=COLORS['gray_700'])
        dy0, dy1 = label_offsets.get(r['cite_key'], (0, 0))
        ax.annotate(f"{r['value_arm1']:g}", (0, r['value_arm1']), xytext=(-6, dy0), textcoords='offset points', ha='right', va='center',
                    fontsize=FONT_PT['annotation'] - 1)
        ax.annotate(f"{r['value_arm2']:g}  {r['label']}\n({r['contrast']}; chance {r['chance_arm2']:g}%)", (1, r['value_arm2']), xytext=(6, dy1),
                    textcoords='offset points', ha='left', va='center', fontsize=FONT_PT['annotation'] - 1)
    ax.set_xticks([0, 1]); ax.set_xticklabels(xlabels); ax.set_xlim(-0.25, 1.1); ax.set_ylim(0, 100)

slope(axA, A, ['offline /\ncalibration', 'online'], {'Bai2023hybrid': (4, 2), 'Jiang2026online': (-4, 7), 'Mondini2024unlocking': (0, -7)})
slope(axB, B, ['reference arm', 'shifted arm'], {'Ma2022large': (0, -1), 'Park2025practical': (0, -15), 'Mari2023machine': (0, 13)})
axA.set_ylabel('Reported performance (%)')
axA.set_title('Offline -> online, same system', fontsize=FONT_PT['title'], loc='left')
axB.set_title('Hardware, session or subject shift', fontsize=FONT_PT['title'], loc='left')
axA.text(0.12, 9, 'dashed: metric changes\n(calibration accuracy -> online detection rate;\ncalibration chance 72.9%)', fontsize=FONT_PT['annotation'] - 1,
         color=COLORS['gray_700'], ha='left')

axT.axis('off')
axT.set_title('Single online values without a matched offline arm (not drawn as slopes)', fontsize=FONT_PT['title'], loc='left')
cell_text = [[r['label'], r['arm1'], f"{r['value_arm1']:g}%", r['note']] for _, r in T.iterrows()]
tab = axT.table(cellText=cell_text, colLabels=['Study', 'Metric and condition', 'Value', 'Why not paired'],
                bbox=[-0.08, 0.0, 1.22, 0.9], cellLoc='left', colLoc='left', colWidths=[0.15, 0.36, 0.07, 0.42])
tab.auto_set_font_size(False); tab.set_fontsize(FONT_PT['annotation'] - 1); tab.scale(1, 1.35)
for (rr, cc), cell in tab.get_celld().items():
    cell.set_edgecolor(COLORS['gray_300'])
    if rr == 0: cell.set_facecolor(COLORS['text_box_fill'])

handles = [Line2D([], [], color=SPLIT_COLORS['within-subject'], marker='o', mfc='white', label='within-subject arms'),
           Line2D([], [], color=SPLIT_COLORS['cross-subject'], marker='o', mfc='white', label='cross-subject external arm'),
           Line2D([], [], color=COLORS['gray_500'], lw=2.2, alpha=0.6, label='chance level of that arm'),
           Line2D([], [], marker='x', ls='none', color=COLORS['flag_marker'], label='arm stated in a separate sentence')]
fig.legend(handles=handles, loc='upper center', ncol=4, bbox_to_anchor=(0.5, 0.995), frameon=False)
add_panel_label(axA, 'A', x=-0.2, y=1.1, fontsize=FONT_PT['panel_letter'])
add_panel_label(axB, 'B', x=-0.2, y=1.1, fontsize=FONT_PT['panel_letter'])
add_panel_label(axT, 'C', x=-0.02, y=1.25, fontsize=FONT_PT['panel_letter'])

# %%
save_figure(fig, '../fig_sec7_offline_vs_online.png')
print('saved ../fig_sec7_offline_vs_online.png')
