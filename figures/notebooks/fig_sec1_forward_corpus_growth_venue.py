# %% [markdown]
# # Forward-citation corpus growth and venue mix (section 1)
# Data: `../data/fig_sec1_forward_corpus_growth_venue_data.csv` (95 rows: publications per year, venue mix by year,
# and two baseline-only human-coded tables). Baseline 2010-2018 counts come from the 2019 review's own corpus; the
# 2019-2026 counts are works citing that review, screened by this review. Eras are drawn as separate series and never
# differenced. Excluded from panels A and B: the baseline row dated 2019 (3 papers), forward rows dated 2013 or undated.
# Panel C era totals deliberately keep all venue-mix rows (baseline n=155 incl. its 2019 row; forward n=1647 incl. one
# undated row), because the venue-bucket shares quoted in the caption (73.5%, 84.8%, 18.7%) are computed on those totals.

# %%
import sys
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
sys.path.insert(0, '.')
from shared_style import COLORS, apply_style, save_figure, add_panel_label
apply_style()
d = pd.read_csv('../data/fig_sec1_forward_corpus_growth_venue_data.csv')
print('rows loaded:', len(d))
ppy = d[d.table == 'publications_per_year'].copy()
base = ppy[(ppy.corpus == 'baseline_2010_2018_dleeg_corpus') & ppy.year.between(2010, 2018)]
fwd = ppy[(ppy.corpus == 'forward_2019_2026_screened_include') & ppy.year.between(2019, 2026)]
allr = ppy[(ppy.corpus == 'forward_2019_2026_all_retrieved') & ppy.year.between(2019, 2026)]
dropped = ppy[~ppy.index.isin(base.index.union(fwd.index).union(allr.index))]
print('publications_per_year rows plotted:', len(base) + len(fwd) + len(allr), '| excluded:', len(dropped))
print(dropped[['corpus', 'year', 'n_papers']].to_string(index=False))
vm = d[(d.table == 'venue_mix_by_year')].copy()
vm_f = vm[(vm.corpus == 'forward_2019_2026_screened_include') & vm.year.between(2019, 2026)]
print('forward venue rows plotted:', len(vm_f), 'of', int((vm.corpus == 'forward_2019_2026_screened_include').sum()))

# %%
buckets = [('domain_venue_TNSRE_TBME_JNE', 'domain journal (TNSRE/TBME/JNE)', 'venue_domain_journal'),
           ('ml_conference_NeurIPS_ICLR_ICML_AAAI', 'ML conference (NeurIPS/ICLR/ICML/AAAI)', 'venue_ml_conference'),
           ('preprint_server', 'preprint server', 'venue_preprint'),
           ('other', 'other', 'venue_other'),
           ('unknown_or_unindexed_venue', 'unknown or unindexed', 'venue_unknown')]
fig = plt.figure(figsize=(14, 11))
gs = fig.add_gridspec(2, 2, height_ratios=[1.0, 0.95], width_ratios=[1.15, 1.0], hspace=0.38, wspace=0.22)
axA = fig.add_subplot(gs[0, :]); axB = fig.add_subplot(gs[1, 0]); axC = fig.add_subplot(gs[1, 1])

# Panel A: papers per year, two eras as distinct series
axA.bar(allr.year, allr.n_papers, width=0.6, facecolor='none', edgecolor=COLORS['era_forward'], linestyle='--',
        linewidth=1.0, label='2019-2026, all retrieved (outline)')
axA.plot(base.year, base.n_papers, marker='s', color=COLORS['era_baseline'], label='2010-2018 baseline corpus of the 2019 review')
axA.plot(fwd.year, fwd.n_papers, marker='o', color=COLORS['era_forward'], label='2019-2026 works citing the 2019 review, screened')
axA.axvline(2018.5, color=COLORS['gray_500'], linewidth=1.0, linestyle=':')
for _, r in pd.concat([base, fwd]).iterrows():
    axA.annotate(f'{int(r.n_papers)}', (r.year, r.n_papers), textcoords='offset points', xytext=(0, 6), ha='center', fontsize=9)
y26 = int(fwd[fwd.year == 2026].n_papers.iloc[0])
axA.annotate('2026: partial year', (2026, y26), textcoords='offset points', xytext=(-10, 22), ha='right', fontsize=10,
             arrowprops=dict(arrowstyle='-', color=COLORS['gray_500']))
axA.text(2018.4, axA.get_ylim()[1] * 0.45, 'different corpus construction\nleft and right of this line', ha='right', fontsize=9.5,
         color=COLORS['gray_700'])
axA.set_xticks(range(2010, 2027)); axA.set_xlabel('Publication year'); axA.set_ylabel('Papers per year (count)')
axA.set_ylim(0, None); axA.legend(loc='upper left', fontsize=10)
add_panel_label(axA, 'A', x=-0.04)

# Panel B: forward corpus venue-bucket shares by year (own panel only)
years = list(range(2019, 2027)); bottom = np.zeros(len(years))
tot = vm_f.groupby('year').n_papers.sum().reindex(years).values
for key, lab, ck in buckets:
    v = vm_f[vm_f.venue_bucket == key].groupby('year').n_papers.sum().reindex(years).fillna(0).values
    axB.bar(years, v / tot, bottom=bottom, color=COLORS[ck], edgecolor='white', linewidth=0.5, label=lab)
    bottom += v / tot
for x, n in zip(years, tot):
    axB.text(x, 1.01, f'n={int(n)}', ha='center', fontsize=8.5, rotation=0)
axB.set_ylim(0, 1.08); axB.set_xticks(years); axB.set_xticklabels([str(y) for y in years], rotation=45)
axB.set_ylabel('Share of screened papers'); axB.set_xlabel('Publication year (2019-2026 corpus only)')
axB.legend(loc='upper center', bbox_to_anchor=(0.5, -0.30), ncol=2, fontsize=9)
add_panel_label(axB, 'B', x=-0.1)

# Panel C: table, era totals under the venue-bucket rule plus baseline-only human-coded items
eras = vm.groupby(['corpus', 'venue_bucket']).n_papers.sum().unstack(0).fillna(0)
nb_ = int(eras['baseline_2010_2018_dleeg_corpus'].sum()); nf_ = int(eras['forward_2019_2026_screened_include'].sum())
rows = []
for key, lab, ck in buckets:
    b = int(eras.loc[key, 'baseline_2010_2018_dleeg_corpus']); f = int(eras.loc[key, 'forward_2019_2026_screened_include'])
    rows.append([lab.split(' (')[0], f'{b} ({100*b/nb_:.1f}%)', f'{f} ({100*f/nf_:.1f}%)'])
rows.append(['total (all venue-mix rows)', f'{nb_}', f'{nf_}'])
print('panel C totals (all venue-mix rows):', nb_, nf_, '| panel A plotted baseline sum:', int(base.n_papers.sum()), '| panel B forward sum:', int(vm_f.n_papers.sum()))
tp = d[d.table == 'baseline_type_of_paper']; pf = d[d.table == 'baseline_preprint_first']
rows.append(['Different instrument, baseline only:', '', ''])
for _, r in tp.iterrows():
    rows.append([f'  type of paper: {r.venue_bucket}', f'{int(r.n_papers)} of 156', 'not coded'])
for _, r in pf.iterrows():
    rows.append([f'  {r.venue_bucket.replace("_", "-")}', f'{int(r.n_papers)} of 156', 'not coded'])
axC.axis('off')
t = axC.table(cellText=rows, colLabels=['Venue bucket rule', '2010-2018', '2019-2026'], colWidths=[0.56, 0.22, 0.22],
              loc='upper center', cellLoc='left')
t.auto_set_font_size(False); t.set_fontsize(9)
for (i, j), c in t.get_celld().items():
    c.set_edgecolor(COLORS['gray_300']); c.set_height(0.062)
    if i == 0:
        c.set_facecolor(COLORS['table_header']); c.get_text().set_fontweight('bold')
    if i == len(buckets) + 2:
        c.get_text().set_fontstyle('italic'); c.set_facecolor(COLORS['gray_100'])
axC.set_title('Venue-bucket totals per era, side by side (not differenced)', fontsize=11, loc='left')
axC.text(0.0, 0.02, 'Totals include the baseline 2019 row (3) and one undated\nforward row (1) that panels A and B exclude.', transform=axC.transAxes,
        fontsize=9, color=COLORS['gray_700'], va='bottom')
add_panel_label(axC, 'C', x=-0.02)

# %%
save_figure(fig, '../fig_sec1_forward_corpus_growth_venue.png')
print('saved ../fig_sec1_forward_corpus_growth_venue.png')
