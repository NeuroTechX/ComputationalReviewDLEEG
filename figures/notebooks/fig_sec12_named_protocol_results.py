# %% [markdown]
# # Results under named community protocols, benchmarks and competitions
# Table-form figure, one row per benchmark result or resource, with modality, task, split,
# evaluation protocol, metric, reported values and n definition. No values share an axis and
# no comparison with author-defined headline numbers is drawn (no task appears under both).
# Panel A: scalp-EEG results. Panel B: benchmark resources whose values are not performance
# values (a scaling slope and a dataset size). Panel C: a separately labelled non-EEG (MEG)
# reference panel; these rows are excluded from the EEG panels and are not comparable with them.
# The open-benchmark entry is shown with both its frozen-probe and fine-tuned values, each
# matched to its own source sentence. Rows with include_in_plot = False are dropped, with the
# reason recorded in the data file. An asterisk marks a value taken from the paper's abstract.

# %%
import pandas as pd
import matplotlib.pyplot as plt
from shared_style import COLORS, apply_style, save_figure, draw_table

apply_style()
d = pd.read_csv('../data/fig_sec12_named_protocol_results_data.csv')
print('rows loaded:', len(d), '| by panel:', d.groupby('panel').size().to_dict())
excluded = d[~d.include_in_plot]
for _, r in excluded.iterrows():
    print('excluded from plot:', r.cite_key, '|', r.exclusion_reason)
d = d[d.include_in_plot].reset_index(drop=True)
print('rows after exclusions:', len(d), '| by panel:', d.groupby('panel').size().to_dict())
print('EEG performance rows (panel A):', int((d.panel == 'A').sum()))

# %%
PANELS = {
    'A': ('A  Scalp EEG: named benchmark (Open EEG Bench) or author-defined external / leakage-controlled protocols', COLORS['panel_eeg']),
    'B': ('B  Benchmark resources (values are not performance values)', COLORS['panel_resource']),
    'C': ('C  Non-EEG reference (MEG): not comparable with panels A and B', COLORS['panel_non_eeg']),
}
columns = [
    ('Study', 'study', 0.115),
    ('Modality / task', 'task', 0.165),
    ('Split', 'split', 0.125),
    ('Evaluation protocol', 'evalp', 0.14),
    ('Metric', 'metric', 0.16),
    ('Reported value(s)', 'vals', 0.165),
    ('n definition', 'ndef', 0.13),
]
rows = []
for p in ['A', 'B', 'C']:
    title, fc = PANELS[p]
    rows.append({'_span': (title, fc, None)})
    sub = d[d.panel == p]
    if p == 'C':
        # a study with several tracks is shown as one entry with aligned sub-entries
        for key, g in sub.groupby('cite_key', sort=False):
            if len(g) == 1:
                continue
            for j, (_, r) in enumerate(g.iterrows()):
                star = '*' if r.text_access == 'abstract_only' else ''
                rows.append({
                    'study': (r.label if j == 0 else 'same study,') + ' sub-entry ' + 'abc'[j] + star,
                    'task': f'{r.modality}; {r.task}', 'split': r.split_class,
                    'evalp': r.evaluation_protocol, 'metric': r.metric,
                    'vals': r.reported_values, 'ndef': r.n_definition,
                })
        sub = sub[sub.groupby('cite_key').cite_key.transform('size') == 1]
    for _, r in sub.iterrows():
        rows.append({
            'study': r.label + ('*' if r.text_access == 'abstract_only' else ''),
            'task': f'{r.modality}; {r.task}',
            'split': r.split_class, 'evalp': r.evaluation_protocol, 'metric': r.metric,
            'vals': r.reported_values, 'ndef': r.n_definition,
        })
fig, ax, H = draw_table(rows, columns)
print('table rows drawn:', sum(1 for r in rows if '_span' not in r), 'from', len(d), 'data rows')

# %%
save_figure(fig, '../fig_sec12_named_protocol_results.png')
print('saved ../fig_sec12_named_protocol_results.png')
