# %% [markdown]
# # Five-point foundation-model checklist applied field-wide
# Data: rebuilt per-work checklist table for `fig:sec11-fm-checklist-field-audit` (3050 item-verdict rows,
# one work per cite key; 610 works from 634 DOIs). Restructure applied here, using only columns in the rows:
# (i) screen-overwritten coder verdicts of reported/contradicted are restored (shown as disputed where coding
# clusters disagreed); (ii) reviews/surveys/bibliometric/guideline works and non-EEG works named in the audit are
# dropped; (iii) disputed is kept as its own hatched category; (iv) bars are rates among scored verdicts
# (reported / not reported / contradicted), with disputed and not-applicable counts annotated beside each bar;
# (v) supplementary panel: not-reported rate by coding cluster, full-text single-coded works only.
# All counts are provisional: the FM-claim applicability screen is a keyword heuristic.

# %%
import sys
sys.path.insert(0, '.')
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from shared_style import VERDICT_COLORS, VERDICT_HATCH, COLORS, apply_style_print, save_figure, add_panel_label
apply_style_print()
R = pd.read_csv('../data/fig_sec11_fm_checklist_field_audit_data.csv')
drop = pd.read_csv('../data/fig_sec11_fm_checklist_field_audit_dropped_works.csv')
print('rows loaded:', len(R), '| works:', R['cite_key'].nunique())

# %%
r = R[R['include_in_plot'] == True].copy()
print('after include_in_plot:', len(r), 'rows,', r['cite_key'].nunique(), 'works')
restore = (r['verdict_rebuilt'] == 'not_applicable_screen') & (r['verdict_selected_before_dispute_flag'].isin(['reported', 'contradicted']))
r['verdict'] = r['verdict_rebuilt']
r.loc[restore, 'verdict'] = np.where(r.loc[restore, 'cluster_verdicts_disagree'], 'disputed', r.loc[restore, 'verdict_selected_before_dispute_flag'])
print('restored coder verdicts:', int(restore.sum()), 'rows on', r.loc[restore, 'cite_key'].nunique(), 'works ->', r.loc[restore, 'verdict'].value_counts().to_dict())
corr = r['corrected_verdict'].notna()  # verified per-paper corrections (original verdict kept in verdict_rebuilt)
r.loc[corr, 'verdict'] = r.loc[corr, 'corrected_verdict']
print('verdict corrections applied:', int(corr.sum()), 'rows')
r = r[~r['cite_key'].isin(drop['cite_key'])]
print('after dropping', len(drop), 'review/non-EEG works:', len(r), 'rows,', r['cite_key'].nunique(), 'works')
FM_ONLY = ['random_init_control', 'baseline_artifact_availability']
GENERAL = ['subject_identity_confound', 'release_status', 'split_protocol_match']
NICE = {'random_init_control': 'Random-init control', 'baseline_artifact_availability': 'Baseline code/weights\navailable',
        'subject_identity_confound': 'Subject-identity\nanalysis', 'release_status': 'Release status\n(weights/code/licence)',
        'split_protocol_match': 'Split-protocol match'}
kw = r[r['fm_claim_keyword_screen'] == 'fm_keyword_present']
def tally(df, item):
    v = df.loc[df['item'] == item, 'verdict'].value_counts()
    scored = int(v.get('reported', 0) + v.get('not_reported', 0) + v.get('contradicted', 0))
    return dict(item=item, scored=scored, reported=int(v.get('reported', 0)), not_reported=int(v.get('not_reported', 0)),
                contradicted=int(v.get('contradicted', 0)), disputed=int(v.get('disputed', 0)),
                not_applicable=int(v.get('not_applicable', 0) + v.get('not_applicable_screen', 0)))
# Panel A population: FM-only items, works passing the keyword screen plus works whose coder verdict was restored
A = pd.DataFrame([tally(r[r['verdict'] != 'not_applicable_screen'], it) for it in FM_ONLY])
A['not_applicable'] = [int(r.loc[r['item'] == it, 'verdict'].isin(['not_applicable', 'not_applicable_screen']).sum()) for it in FM_ONLY]
B_kw = pd.DataFrame([tally(kw, it) for it in GENERAL])
B_all = pd.DataFrame([tally(r, it) for it in GENERAL])
for name, t in [('A (FM-only items)', A), ('B keyword-present works', B_kw), ('B all works', B_all)]:
    t['share_reported'] = (t['reported'] / t['scored']).round(3)
    print(name); print(t.to_string(index=False))
sup = r[(r['n_clusters_coding'] == 1) & (r['text_access_kept'] == 'fulltext') & (r['verdict'].isin(['reported', 'not_reported', 'contradicted']))]
sup_t = sup.groupby(['item', 'coding_cluster'])['verdict'].agg(n='size', nr=lambda s: (s == 'not_reported').mean()).reset_index()
print('supplementary rows (full-text, single-coded, scored):', len(sup))

# %%
fig = plt.figure(figsize=(7.4, 8.6))
gs = fig.add_gridspec(3, 2, height_ratios=[1.0, 1.4, 1.6], hspace=0.95, wspace=0.35)
def stack(ax, t, ypos, label_prefix=''):
    for y, (_, row) in zip(ypos, t.iterrows()):
        left = 0.0
        for k in ['reported', 'not_reported', 'contradicted']:
            w = row[k] / row['scored'] if row['scored'] else 0
            ax.barh(y, w, left=left, height=0.6, color=VERDICT_COLORS[k], hatch=VERDICT_HATCH[k], edgecolor=COLORS['gray_700'], lw=0.5)
            left += w
        ax.text(row['reported'] / row['scored'] / 2 if row['reported'] / row['scored'] > 0.08 else row['reported'] / row['scored'] + 0.01, y,
                f"{100 * row['reported'] / row['scored']:.1f}%", va='center', ha='center' if row['reported'] / row['scored'] > 0.08 else 'left', fontsize=7,
                bbox=dict(facecolor='white', edgecolor='none', pad=0.8))
        dw = row['disputed'] / row['scored'] if row['scored'] else 0
        ax.barh(y, dw, left=1.03, height=0.6, color=VERDICT_COLORS['disputed'], hatch=VERDICT_HATCH['disputed'], edgecolor=COLORS['gray_900'], lw=0.5)
        ax.text(1.05 + dw, y, f"n={row['scored']} scored; disputed {row['disputed']}; n/a {row['not_applicable']}", va='center', fontsize=7)
axA = fig.add_subplot(gs[0, :])
stack(axA, A, range(len(A)))
axA.set_yticks(range(len(A))); axA.set_yticklabels([NICE[i] for i in A['item']]); axA.invert_yaxis(); axA.set_xlim(0, 1.25); axA.set_xticks([0, 0.2, 0.4, 0.6, 0.8, 1.0])
axA.set_title('FM-only items: works with an FM/pretraining claim (keyword screen; restored coder verdicts kept)', loc='left', fontsize=8.5)
axA.set_xlabel('Share of scored verdicts (dotted segment right of 1.0: disputed, scaled to scored n)')
add_panel_label(axA, 'A', x=-0.2, y=1.3, fontsize=11)
axB = fig.add_subplot(gs[1, :])
ys_kw = np.arange(len(GENERAL)) * 2.4
ys_all = ys_kw + 0.8
stack(axB, B_kw, ys_kw)
stack(axB, B_all, ys_all)
axB.set_yticks(list(ys_kw) + list(ys_all))
axB.set_yticklabels([NICE[i].replace('\n', ' ') + '  [FM-claim works]' for i in GENERAL] + ['[all works]'] * len(GENERAL), fontsize=7)
axB.invert_yaxis(); axB.set_xlim(0, 1.25); axB.set_xticks([0, 0.2, 0.4, 0.6, 0.8, 1.0])
axB.set_title(f"General items: FM-claim works ({kw['cite_key'].nunique()}) and all works ({r['cite_key'].nunique()})", loc='left', fontsize=8.5)
axB.set_xlabel('Share of scored verdicts (dotted segment right of 1.0: disputed, scaled to scored n)')
add_panel_label(axB, 'B', x=-0.2, y=1.15, fontsize=11)
# Panel C: per-cluster not_reported rate, one facet per item
items_all = FM_ONLY + GENERAL
clusters = sorted(sup_t['coding_cluster'].unique())
axC = fig.add_subplot(gs[2, :])
for j, it in enumerate(items_all):
    s_ = sup_t[sup_t['item'] == it].set_index('coding_cluster')
    for i, c in enumerate(clusters):
        if c in s_.index and s_.loc[c, 'n'] >= 5:
            x = j + (i - (len(clusters) - 1) / 2) * 0.07
            axC.scatter(x, s_.loc[c, 'nr'], s=8 + 2.2 * np.sqrt(s_.loc[c, 'n']) ** 2 / 4, color=COLORS['gray_700'], alpha=0.75, edgecolor='white', lw=0.4)
axC.set_xticks(range(len(items_all))); axC.set_xticklabels([NICE[i] for i in items_all], fontsize=7)
axC.set_ylim(0, 1.02); axC.set_ylabel('Not-reported rate\n(per coding cluster)')
axC.set_title('Supplementary: not-reported rate by topical coding cluster (full-text, single-coded works; clusters with n \u2265 5; marker area \u221d n)', loc='left', fontsize=8)
add_panel_label(axC, 'C', x=-0.12, y=1.12, fontsize=11)
from matplotlib.patches import Patch
h = [Patch(facecolor=VERDICT_COLORS[k], hatch=VERDICT_HATCH[k], edgecolor=COLORS['gray_700'], label=k.replace('_', ' ')) for k in ['reported', 'not_reported', 'contradicted', 'disputed']]
fig.legend(handles=h, loc='lower center', ncol=4, fontsize=7, frameon=False, bbox_to_anchor=(0.5, -0.02))
print('clusters in panel C:', clusters)

# %%
save_figure(fig, '../fig_sec11_fm_checklist_field_audit.png')
A.to_csv('../data/fig_sec11_fm_checklist_field_audit_panelA_counts.csv', index=False)
pd.concat([B_kw.assign(population='FM-claim works'), B_all.assign(population='all works')]).to_csv('../data/fig_sec11_fm_checklist_field_audit_panelB_counts.csv', index=False)
sup_t.to_csv('../data/fig_sec11_fm_checklist_field_audit_panelC_by_cluster.csv', index=False)
print('saved ../fig_sec11_fm_checklist_field_audit.png and panel count tables')
