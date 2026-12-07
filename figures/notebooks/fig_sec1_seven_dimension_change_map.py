# %% [markdown]
# # Seven-dimension change map (section 1)
# Data: `../data/fig_sec1_seven_dimension_change_map_data.csv`. Baseline counts are the 2010-2018 data-item coding
# of the 2019 systematic review (156 coded rows). The "what changed" column is a narrative synthesis of the owning
# sections of this review, not a measured count. Rendered as a table (no shared axis, no percentages across rows).

# %%
import sys, textwrap
import pandas as pd
import matplotlib.pyplot as plt
sys.path.insert(0, '.')
from shared_style import COLORS, apply_style, save_figure
apply_style()
df = pd.read_csv('../data/fig_sec1_seven_dimension_change_map_data.csv')
print('rows loaded:', len(df), '| rows after exclusions: ', len(df), '(no exclusions)')

# %%
def wrap(s, w):
    return '\n'.join(textwrap.wrap(str(s), w))

headers = ['Anchor data-item\ndimension', '2010-2018 baseline counts\n(of 156 coded rows)', 'Coverage of\nlisted categories',
           'What changed since 2018\n(narrative synthesis, not a count)', 'Reported in']
widths = [0.14, 0.24, 0.16, 0.30, 0.16]
wraps = [16, 30, 20, 38, 20]
cells = []
for _, r in df.iterrows():
    cells.append([wrap(r.dimension, wraps[0]), wrap(r.baseline_2010_2018_counts, wraps[1]),
                  wrap(r.denominator_note, wraps[2]), wrap(r.what_changed_narrative_synthesis, wraps[3]),
                  wrap(r.reported_in, wraps[4])])
fig, ax = plt.subplots(figsize=(14, 8.2))
ax.axis('off')
tab = ax.table(cellText=cells, colLabels=headers, colWidths=widths, loc='upper center', cellLoc='left')
tab.auto_set_font_size(False)
tab.set_fontsize(9.5)
celld = tab.get_celld()
row_lines = {}
for (i, j), cell in celld.items():
    n = str(cell.get_text().get_text()).count('\n') + 1
    row_lines[i] = max(row_lines.get(i, 2), n)
for (i, j), cell in celld.items():
    cell.set_edgecolor(COLORS['gray_300'])
    cell.set_height(0.028 * row_lines[i] + 0.02)
    if i == 0:
        cell.set_facecolor(COLORS['table_header'])
        cell.get_text().set_fontweight('bold')
    elif bool(df.iloc[i - 1].changed_most):
        cell.set_facecolor(COLORS['table_highlight'])
        if j == 0:
            cell.get_text().set_fontweight('bold')
ax.set_title('Seven anchor data-item dimensions: 2010-2018 baseline and the change since 2018', loc='left', fontsize=13, pad=4)
ax.text(0.0, 0.02, 'Shaded row: the dimension this review judges to have changed most (evaluation and baselines).',
        transform=ax.transAxes, fontsize=9.5, color=COLORS['gray_700'], va='top')

# %%
save_figure(fig, '../fig_sec1_seven_dimension_change_map.png')
print('saved ../fig_sec1_seven_dimension_change_map.png')
