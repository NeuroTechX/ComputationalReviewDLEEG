# %% [markdown]
# # Architecture families, 2010-2018 baseline versus 2019-2026 evidence corpus
# Baseline: single-label human coding of the 156 rows of the Roy et al. (2019) review (dl-eeg-review data_items.csv, "Architecture (clean)").
# 2019-2026: multi-label architecture families per paper from the review's evidence corpus.
# The two eras use different instruments and sampling frames; they are drawn in separate panels and never summed or differenced.

# %%
import sys; sys.path.insert(0, '.')  # shared_style.py sits next to this notebook
import pandas as pd
import matplotlib.pyplot as plt
from shared_style import COLORS, apply_style, add_panel_label
apply_style()
DATA = '../data/fig_sec4_architecture_mix_then_now_data.csv'
df = pd.read_csv(DATA)
print('rows total:', len(df))
print(df.groupby(['era', 'audit_row_status']).size())

# %%
# Baseline era: single label per paper, n = 156; explicit crosswalk to any-mention prevalence
base = df[df.era == '2010-2018'].set_index('category')['n'].astype(int)
n_base = int(base.sum())
assert n_base == 156, n_base
crosswalk = [
    # (label, count, has_counterpart_in_other_era)
    ('CNN (incl. CNN+RNN)', base['CNN'] + base['CNN+RNN'], True),
    ('RNN (incl. CNN+RNN)', base['RNN'] + base['CNN+RNN'], True),
    ('Autoencoder', base['AE'], True),
    ('DBN / RBM', base['DBN'] + base['RBM'], True),
    ('Fully connected', base['FC'], False),
    ('GAN', base['GAN'], False),
    ('Other', base['Other'], False),
    ('Not mentioned', base['N/M'], False),
]
base_tab = pd.DataFrame(crosswalk, columns=['family', 'count', 'shared'])
base_tab['pct'] = 100 * base_tab['count'] / n_base

# Forward era: drop rows excluded for duplicate works or off-scope modality; keep flagged rows
fwd = df[df.era == '2019-2026']
print('2019-2026 rows before exclusions:', len(fwd))
fwd = fwd[fwd.audit_row_status != 'excluded_from_plot'].copy()
print('2019-2026 rows after exclusions :', len(fwd), '| flagged rows kept:', int((fwd.audit_row_status == 'flag_only').sum()))
fwd.loc[fwd['corrected_families_str'].notna(), 'families_str'] = fwd['corrected_families_str']  # verified correction (original kept in data CSV)
fwd['fams'] = fwd['families_str'].fillna('').apply(lambda s: sorted(set(t for t in s.split(';') if t)))
n_fwd = len(fwd)
n_multi = int((fwd['fams'].apply(len) > 1).sum())
labels = [('cnn', 'CNN', True), ('rnn', 'RNN', True), ('autoencoder', 'Autoencoder', True), ('dbn_rbm', 'DBN / RBM', True),
          ('transformer_attention', 'Transformer / attention', False), ('graph', 'Graph', False),
          ('state_space', 'State-space', False), ('other_or_none', 'Other or none', False)]
fwd_tab = pd.DataFrame([(lab, int(fwd['fams'].apply(lambda f: key in f).sum()), sh) for key, lab, sh in labels],
                       columns=['family', 'count', 'shared'])
fwd_tab['pct'] = 100 * fwd_tab['count'] / n_fwd
print('baseline n =', n_base); print(base_tab)
print('forward n =', n_fwd, '| papers with >1 family =', n_multi); print(fwd_tab)

# %%
fig, axes = plt.subplots(1, 2, figsize=(11, 4.6), sharex=False)  # separate axes: shares are not comparable across panels
for ax, tab, era_key, title, n in [
        (axes[0], base_tab, 'era_baseline', f'2010-2018 baseline (single label, n = {n_base} coded rows)', n_base),
        (axes[1], fwd_tab, 'era_forward', f'2019-2026 corpus (multi-label, n = {n_fwd})', n_fwd)]:
    y = range(len(tab))[::-1]
    for yi, (_, r) in zip(y, tab.iterrows()):
        ax.barh(yi, r['pct'], color=COLORS[era_key] if r['shared'] else 'white',
                edgecolor=COLORS[era_key], hatch=None if r['shared'] else '//', linewidth=1.0)
        ax.text(r['pct'] + 0.8, yi, f"{r['count']} ({r['pct']:.1f}%)", va='center', fontsize=9)
    ax.set_yticks(list(y)); ax.set_yticklabels(tab['family'], fontsize=10)
    ax.set_title(title, fontsize=11)
    ax.set_xlabel('coded rows with this label (%, manual single-label coding)' if n == n_base else 'papers mentioning family (%, automated multi-label coding)', fontsize=10)
    ax.set_xlim(0, 62)
add_panel_label(axes[0], 'a', x=-0.38, y=1.08, fontsize=12)
add_panel_label(axes[1], 'b', x=-0.38, y=1.08, fontsize=12)
from matplotlib.patches import Patch
fig.legend(handles=[Patch(facecolor=COLORS['gray_500'], edgecolor=COLORS['gray_500'], label='family coded in both eras'),
                    Patch(facecolor='white', edgecolor=COLORS['gray_500'], hatch='//', label='family without a counterpart in the other era')],
           loc='lower center', ncol=2, fontsize=9, frameon=False, bbox_to_anchor=(0.5, -0.06))
fig.tight_layout()

# %%
fig.savefig('../fig_sec4_architecture_mix_then_now.png', dpi=300, bbox_inches='tight', facecolor='white', pad_inches=0.3)
fig
