# %% [markdown]
# # Evaluation ladder for EEG decoding claims
# Descriptive table built from the split-protocol definitions used throughout the review.
# It carries no performance numbers. Cross-session is a sub-row of within-subject, the
# returning-versus-new-participants partition is a separate column (it partitions the test
# set, not the training/test split), and cross-dataset is marked "subject-disjointness to be
# stated". Rungs are numbered by nominal strictness (pooled 1, within-subject 2 with
# cross-session as 2b, cross-subject 3, cross-dataset 4). Example infrastructure is given only for the within-subject and cross-subject rows,
# the only rows with matching examples in the evidence.

# %%
import pandas as pd
import matplotlib.pyplot as plt
from shared_style import COLORS, LADDER_COLORS, apply_style, save_figure, draw_table

apply_style()
lad = pd.read_csv('../data/fig_sec12_evaluation_ladder_data.csv', dtype=str).fillna('')
print('rows loaded:', len(lad))

# %%
def rated(text):
    t = text.lower()
    key = 'not' if t.startswith('not addressed') else 'partly' if t.startswith('partly') else 'addressed'
    return (text, LADDER_COLORS[key], '//' if key == 'not' else None)

columns = [
    ('Rung', 'row_id', 0.06),
    ('Split', 'rung', 0.10),
    ('Definition', 'definition', 0.225),
    ('Test-set partition (returning vs new participants)', 'test_set_partition', 0.145),
    ('Subject-identity confound', 'subject_identity', 0.165),
    ('Split-protocol match', 'split_match', 0.145),
    ('Example infrastructure', 'example_labels', 0.16),
]
rows = []
for _, r in lad.iterrows():
    rows.append({
        'row_id': r['row_id'], 'rung': r['rung'], 'definition': r['definition'],
        'test_set_partition': r['test_set_partition'],
        'subject_identity': rated(r['subject_identity']),
        'split_match': rated(r['split_match']),
        'example_labels': r['example_labels'] or '(none in the evidence)',
    })
orth = lad['orthogonal_items'].unique()
assert len(orth) == 1
rows.append({'_span': ('All rows: ' + orth[0] + '. Shading: green = addressed; yellow = partly addressed; '
                       'grey hatched = not addressed. No per-row values are plotted.', 'white', None)})

# %%
fig, ax, h = draw_table(rows, columns)
print('table rows drawn:', len(lad), '| figure height (in):', round(h, 2))
save_figure(fig, '../fig_sec12_evaluation_ladder.png')
print('saved ../fig_sec12_evaluation_ladder.png')
