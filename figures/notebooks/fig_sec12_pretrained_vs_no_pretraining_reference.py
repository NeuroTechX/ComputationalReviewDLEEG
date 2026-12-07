# %% [markdown]
# # Foundation models against a no-pretraining reference: evidence map
# Table-form evidence map. Rows are grouped by contrast type:
# (a) same architecture, pretrained versus random initialisation or untrained;
# (b) foundation model versus a supervised baseline with a different architecture;
# (c) foundation model versus other foundation models (no no-pretraining arm).
# Units are incommensurable across rows, so only the direction of each contrast is coloured.
# The lower panels show the three contrasts with explicit paired arms, one panel per metric.
# No mean, median or pooled estimate is computed across rows.
# Rows with a caption caveat are kept; an asterisk marks a value taken from the paper's abstract.
# Protocol tags for two rows are harmonised with the body sections (see protocol_tag_note).

# %%
import pandas as pd
import matplotlib.pyplot as plt
from shared_style import COLORS, DIRECTION_COLORS, TABLE_FONT_PT, apply_style, save_figure, draw_table

apply_style()
ev = pd.read_csv('../data/fig_sec12_pretrained_vs_no_pretraining_reference_data.csv')
pairs = pd.read_csv('../data/fig_sec12_pretrained_vs_no_pretraining_reference_paired.csv')
print('evidence rows loaded:', len(ev), '| paired contrasts loaded:', len(pairs))
print('rows excluded: 0 | rows with caption caveats:', int((ev.audit_row_status == 'flag_only').sum()))
print(ev.groupby('margin_class').size().to_dict())

# %%
GROUPS = {
    'a': '(a) Same architecture: pretrained vs random-init or untrained',
    'b': '(b) Foundation model vs a different-architecture supervised baseline',
    'c': '(c) Foundation model vs other foundation models (no no-pretraining arm)',
}
columns = [
    ('Study', 'study', 0.15),
    ('Metric', 'metric', 0.21),
    ('Value as reported', 'value', 0.25),
    ('Direction', 'direction', 0.14),
    ('Split', 'split', 0.10),
    ('Evaluation protocol', 'evalp', 0.15),
]
rows = []
for g in ['a', 'b', 'c']:
    rows.append({'_span': (GROUPS[g], COLORS['gray_100'], None)})
    for _, r in ev[ev.contrast_group == g].iterrows():
        mark = '*' if r.text_access == 'abstract_only' else ''
        rows.append({
            'study': r.label + mark,
            'metric': r.metric,
            'value': r.value_as_reported,
            'direction': ((r.direction + (f' ({r.direction_qualifier})' if isinstance(r.direction_qualifier, str) and r.direction_qualifier else '')),
                          DIRECTION_COLORS[r.direction], ('//' if isinstance(r.direction_qualifier, str) and r.direction_qualifier else None)),
            'split': r.split_protocol_class,
            'evalp': r.evaluation_protocol,
        })
fig, ax, H = draw_table(rows, columns, extra_bottom_in=2.3)

# %%
# Paired arms, one small panel per metric (values as reported; no shared axis)
w = fig.get_figwidth()
for i, (_, p) in enumerate(pairs.iterrows()):
    pax = fig.add_axes([0.05 + i * 0.33, 0.45 / H, 0.27, 1.35 / H])
    vals = [p.reference_value, p.pretrained_value]
    labs = [p.reference_arm, p.pretrained_arm]
    cols = [COLORS['dir_none'], COLORS['dir_pretraining']]
    pax.barh([0, 1], vals, color=cols, edgecolor=COLORS['gray_700'], lw=0.6, height=0.45)
    top = 100 if 'accuracy (%)' in p.metric else 1.0
    for y, (v, l) in enumerate(zip(vals, labs)):
        pax.text(0, y + 0.3, f'{l}: {v:g}', va='bottom', ha='left', fontsize=TABLE_FONT_PT)
    pax.set_yticks([]); pax.set_ylim(-0.4, 1.75)
    pax.set_xlim(0, top)
    if pd.notna(p.get('chance')) and str(p.get('chance')) not in ('', 'nan'):
        pax.axvline(float(p.chance), color=COLORS['chance_line'], lw=0.9, ls='--')
        pax.text(float(p.chance), 1.62, f' chance {float(p.chance):g}', fontsize=TABLE_FONT_PT - 1, color=COLORS['chance_line'], va='top')
    pax.set_xlabel(p.metric + (' (0\u2013100)' if top == 100 else ' (0\u20131)'), fontsize=TABLE_FONT_PT + 1)
    pax.tick_params(axis='x', labelsize=TABLE_FONT_PT)
    pax.spines['left'].set_visible(False)
    pax.set_title(p.label + ('*' if p.cite_key == 'Li2026corpus' else ''), fontsize=TABLE_FONT_PT + 1, loc='left')
print('paired panels drawn:', len(pairs))

# %%
save_figure(fig, '../fig_sec12_pretrained_vs_no_pretraining_reference.png')
print('saved ../fig_sec12_pretrained_vs_no_pretraining_reference.png')
