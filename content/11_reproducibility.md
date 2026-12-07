(sec-reproducibility-reporting)=
# Reproducibility and reporting: revisiting the 2019 checklist

{ref}`sec-interpretability-validity` closed by asking whether the information needed to check a claim is published. A claim about what a decoder uses, or about how well it performs, can be checked only if the code, the trained weights, the data splits and the evaluation script are available to someone other than the authors. This section audits whether that information is released. It takes the reporting items that {cite:t}`Roy2019deep` coded for the 2010–2018 literature, revisits them item by item for 2019–2026, and adds the items that foundation-model claims now require. The reproducibility row of the seven-dimension change map in {ref}`sec-intro-baseline-to-foundation-models` summarises the result; the evidence behind that row is laid out here.

The central finding is mixed. Code was coded as public in a larger share of 2019–2026 records than of 2010–2018 papers; because the coding instruments and samples differ, this is consistent with, but does not measure, a rise. Weights with a stated licence, statistical testing, seed variance, baseline availability and architecture-matched random-initialisation controls remain uncommon. In the few EEG cases where an independent group re-ran a published model on the same data and both numbers are stated, the re-run was lower, and it was lower on average across one library's reproductions. Exact re-execution of released code can also reproduce a number, as an fMRI audit shows. Shared benchmark harnesses, challenges with hidden test sets and dataset platforms fix protocol items in code, which no checklist can do. Whether they have improved checkability more than reporting policies has not been measured, and the one conference-level policy evaluation found a large rise in code submission {cite:p}`Pineau2020improving`. Each of these statements carries a qualification about how it was measured, and the qualifications are stated where the claims are made.

(sec-11-baseline-checklist)=
## The 2019 checklist and what it measured

The baseline is the coding of 154 papers (156 coded rows) published between 2010 and 2018 that {cite:t}`Roy2019deep` reviewed, as recorded in the dl-eeg-review data items that accompany that review. Their reproducibility items were binary or categorical and were coded by hand: whether code was available, whether the performance comparison was backed by a statistical test, whether hyperparameter optimisation was described, and whether the dataset was public. In that coding, code was available for 20 of 156 rows and unavailable for 136. For statistical analysis of performance, 27 rows named a test and 125 of 156 were coded 'No'; a further 4 entries were blank or not mentioned. Hyperparameter optimisation was not mentioned in 124 rows. The data were public in 84 rows, private in 65, both in 6 and available on request in 1. These counts were the motivation for the original checklist, and they remain the only human-coded baseline against which 2019–2026 practice can be set.

Three properties of the baseline limit what a comparison can show. First, the coding instrument for 2019–2026 is different: release fields were extracted from each paper's text, so a paper that does not mention code is coded as not releasing it, whereas a human coder could have followed a link. Second, some items have no counterpart across the two periods: statistical testing and seed variance were not coded for 2019–2026 paper records, and foundation-model release status did not exist as an item in 2018. Third, the 2019–2026 counts are drawn from topic-focused samples of the literature and are not a random sample of the field. The figures below therefore place the two periods side by side, each with its own denominator, and never difference them into a single change statistic.

(sec-11-release)=
## Code, weights and licences

Code was coded as public in a larger share of 2019–2026 records than in the 2010–2018 baseline. Across 1948 paper records from 2019–2026, code was coded as public for 414 and as not public for 1521; weights were coded as public for only 61 and as not public for 1797 (see {numref}`fig-sec11-release-reporting-rates-then-now`). Among the 595 records to which the foundation-model release item applied, release status was reported in 125 and not reported in 466. The baseline share of code release (20 of 156), coded by hand in the released data-items table of {cite:t}`Roy2019deep`, is lower than the 2019–2026 share (414 of 1948); because the instruments and samples differ, this is consistent with, but does not measure, a rise. The weights share is the more telling number: in 2019–2026 records, weights were coded as public for only 61 of 1948, so trained models are rarely made available in a form another group could evaluate without retraining; the 2010–2018 coding did not record weights.

:::{figure} ../figures/fig_sec11_release_reporting_rates_then_now.png
:name: fig-sec11-release-reporting-rates-then-now
:width: 100%
**Release and reporting, then and now.** Three panels, each with its own denominator and coding instrument: (A) the 2010–2018 baseline corpus coded by hand in the dl-eeg-review data items (n = 156 rows; code available and statistical analysis of performance); (B) 2019–2026 paper records extracted from the text of each paper, one count per DOI (n = 1948; code public and weights public); (C) the foundation-model release-status item for records where that item applies (n = 595). Bars are stacked shares within each row; counts are printed on the segments and the reported count over the denominator at right. Hatching marks not-reported and unclear categories. No cross-panel difference is drawn. Licence rows are not plotted. The statistical-analysis bar in panel A is split into a named test (27), 'No' (125) and blank or not mentioned (4), following the dl-eeg-review data items. Records whose sources could not be verified, review-level coded values and papers under a notice of removal are excluded from every count; the table had 18 rows before and after these exclusions. Data: 19 rows after the statistical-analysis item was split into three categories. Baseline bars (code available, statistical analysis of performance; n=156, dl-eeg-review, the 2019 review's manual coding) and 2019-2026 bars (code public, weights public, n=1948; automated literature coding) come from different coding instruments; side-by-side placement is not a measured change over time. Foundation-model release-status shares use the subset to which that item applies (denominator 595), not all 1948 papers. That denominator counts paper records, whereas {numref}`fig-sec11-fm-checklist-field-audit` counts one rating per work after dropping reviews and non-EEG works and sets disputed ratings apart, which leaves 512 scored works overall and 354 among works with a foundation-model claim. Licence was coded only in two of the eleven topical coding groups; the 98.8% 'not stated' share over 1948 papers counts uncoded papers as 'not stated' and must not be read as a field-wide licence-reporting rate.
:::

:::{dropdown} 📓 Figure code
```python
import sys
sys.path.insert(0, '.')
import pandas as pd
import matplotlib.pyplot as plt
from shared_style import ERA_COLORS, VERDICT_COLORS, VERDICT_HATCH, COLORS, apply_style_print, save_figure, add_panel_label
apply_style_print()
df = pd.read_csv('../data/fig_sec11_release_reporting_rates_then_now_data.csv')
print('rows loaded:', len(df))

# ---

plotted = df[df['item'] != 'licence'].copy()
print('rows after dropping licence rows:', len(plotted), '| licence rows held for caption only:', int((df['item'] == 'licence').sum()))
POS = {'Yes', 'Yes (test named)', 'yes', 'reported'}
NEG = {'No', 'no', 'not_reported'}
def cat_kind(c):
    if c in POS: return 'reported'
    if c in NEG: return 'not_reported'
    if c == 'contradicted': return 'contradicted'
    return 'unclear'
plotted['kind'] = plotted['category'].map(cat_kind)
panels = [
    ('A', 'Baseline corpus 2010-2018\n(dl-eeg-review, human-coded, n = 156)', ['baseline_code_available', 'baseline_statistical_testing'], ERA_COLORS['baseline_2010_2018']),
    ('B', 'Evidence corpus 2019-2026\n(paper records, n = 1948)', ['code_public', 'weights_public'], ERA_COLORS['corpus_2019_2026']),
    ('C', 'FM-applicable subset 2019-2026\n(checklist item, n = 595)', ['fm_release_status'], ERA_COLORS['corpus_2019_2026']),
]
NICE = {'baseline_code_available': 'Code available', 'baseline_statistical_testing': 'Statistical analysis\nof performance',
        'code_public': 'Code public', 'weights_public': 'Weights public', 'fm_release_status': 'Release status\n(weights/code/licence)'}
for p in panels:
    sub = plotted[plotted['item'].isin(p[2])]
    print(p[0], sub.groupby(['item', 'kind'])['n'].sum().to_dict())

# ---

fig, axes = plt.subplots(3, 1, figsize=(7.2, 6.6), gridspec_kw={'height_ratios': [2, 2, 1.2], 'hspace': 1.35})
order = ['reported', 'not_reported', 'contradicted', 'unclear']
for ax, (letter, title, items, col) in zip(axes, panels):
    for yi, item in enumerate(items):
        sub = plotted[plotted['item'] == item]
        denom = int(sub['denominator'].iloc[0])
        left = 0.0
        for kind in order:
            n = int(sub.loc[sub['kind'] == kind, 'n'].sum())
            if n == 0:
                continue
            w = n / denom
            face = col if kind == 'reported' else VERDICT_COLORS[kind]
            ax.barh(yi, w, left=left, color=face, hatch=VERDICT_HATCH[kind], edgecolor=COLORS['gray_700'], linewidth=0.5, height=0.62)
            if w > 0.06:
                ax.text(left + w / 2, yi, f'{n}', ha='center', va='center', fontsize=7,
                        color='white' if kind == 'reported' and col == ERA_COLORS['baseline_2010_2018'] else COLORS['gray_900'],
                        bbox=None if kind == 'reported' else dict(facecolor='white', edgecolor='none', pad=1.0))
            left += w
        yes = int(sub.loc[sub['kind'] == 'reported', 'n'].sum())
        ax.text(1.01, yi, f'{yes}/{denom}', va='center', fontsize=7, color=COLORS['gray_900'])
    ax.set_yticks(range(len(items)))
    ax.set_yticklabels([NICE[i] for i in items])
    ax.set_xlim(0, 1)
    ax.invert_yaxis()
    ax.set_title(title, loc='left', fontsize=9)
    ax.set_xlabel('Share of coded rows in this panel')
    add_panel_label(ax, letter, x=-0.27, y=1.35, fontsize=11)
from matplotlib.patches import Patch
handles = [Patch(facecolor=ERA_COLORS['baseline_2010_2018'], edgecolor=COLORS['gray_700'], label='yes / reported (baseline)'),
           Patch(facecolor=ERA_COLORS['corpus_2019_2026'], edgecolor=COLORS['gray_700'], label='yes / reported (2019-2026)'),
           Patch(facecolor=VERDICT_COLORS['not_reported'], hatch='//', edgecolor=COLORS['gray_700'], label='no / not reported'),
           Patch(facecolor=VERDICT_COLORS['contradicted'], hatch='xx', edgecolor=COLORS['gray_700'], label='contradicted'),
           Patch(facecolor=VERDICT_COLORS['unclear'], hatch=VERDICT_HATCH['unclear'], edgecolor=COLORS['gray_700'], label='unclear / n/a / blank or not mentioned')]
fig.legend(handles=handles, loc='lower center', ncol=3, fontsize=7, bbox_to_anchor=(0.5, -0.06), frameon=False)

# ---

save_figure(fig, '../fig_sec11_release_reporting_rates_then_now.png')
print('saved ../fig_sec11_release_reporting_rates_then_now.png')
```
:::

Individual papers show how partial most release still is. {cite:t}`ElOuahidi2024strong` released the code to reproduce all experiments of a motor-imagery baseline but did not state that trained weights or a licence were released. {cite:t}`Cho2026systematic` released code and a full hyperparameter list for an MEG tokeniser study and again left the status of weights unstated. {cite:t}`Hoffsommer2025deap` provided training scripts in a public repository without a statement on weights or licence. {cite:t}`Geethapriya2026subject` made trained weights and fold-assignment code available only on request, despite using a public dataset. {cite:t}`Brusch2024comprehensive` released their code on GitHub without stating a release of their own pretrained weights, whereas they used the publicly available weights of the BENDR baseline they compared against. {cite:t}`Batizi2026bits` describe a pipeline in which reloaded checkpoints reproduce stored predictions exactly, but do not state that code or weights are public. Together these cases show that "code available" covers a wide range: a training script without weights, weights without a licence, or a full archive. Each of these cases is a single-study report of the paper's own practice.

A smaller set of papers treats the release itself as a result. {cite:t}`Islam2026eeg` preregistered a neonatal-seizure foundation-model study and released an archive of all 347 training-run folders with a manifest linking every run to its git commit. They distribute no fine-tuned weights, but every run can be retrained from the released code, configurations, folds, seeds and pinned upstream checkpoints. {cite:t}`Kabbara2023successful` archived all preprocessing code for a cross-package reproduction on Zenodo with a DOI. {cite:t}`Sanchis2026benchmarking` released their curated dataset, feature-extraction software and a portable implementation under open licences. {cite:t}`Magarelli2025machine` published a neonatal EEG competition dataset under an open-access licence and the competition platform under a BSD licence. {cite:t}`Arthur2025meegnet` released an MEG/EEG CNN library under the MIT licence. {cite:t}`Mishra2025challenges` released a new MCI dataset and its analysis code, and {cite:t}`Sibisanu2026high` documented the software versions of their controlled evaluation design. These are the practices that the reporting items were meant to encourage, and they remain the exception in the counts above.

Licences deserve separate treatment because the corpus cannot measure them well. A licence field was coded in only two topical subcorpora, so the 2019–2026 share of papers stating a licence is a lower bound and is not plotted. What can be said rests on direct audits. {cite:t}`Feldick2026training` audited 66 brain foundation models on a public model repository and found licence documentation in 59 of them (89.4%; 95% CI 79.7% to 94.8%). The same audit found participant consent documented for none of the 66 models (0.0%; 95% CI 0.0% to 5.5%). Documentation completeness rose with model popularity, but only for descriptive items such as licence and provenance; even the most-downloaded models documented no consent. {cite:t}`Hanley2026training` describe a governance consequence: at least one company has trained a brain foundation model on a public clinical archive combined with proprietary data, which merges distinct consent contexts into one training substrate. Training-dataset identifiers in model cards often point to corpora that the repository itself cannot resolve, so consent and use restrictions cannot be traced from the card alone {cite:p}`Feldick2026training`. Licence restrictions also cut the other way. {cite:t}`Suo2026checkpoint` could not redistribute the SEED family of datasets, and their reproducibility package excludes raw EEG, prediction arrays and checkpoints while archiving the code.

:::{margin} Provenance
**Source:** "Across the four documentation dimensions, licence documentation was present in 59 of 66 models (89.4%; 95% CI 79.7% to 94.8%), and training-data provenance in 54 of 66 (81.8%; 95% CI 70.9% to 89.3%)." {cite:p}`Feldick2026training`
**Replication:** not yet independently replicated
:::

:::{admonition} Evidence Conflict
:class: warning
**How common is release documentation?** {cite:t}`Feldick2026training` report licence documentation for 89.4% of 66 repository-hosted brain foundation models (95% CI 79.7 to 94.8) and training-data provenance for 81.8%, while consent was documented for none. {cite:t}`BaHammam2026algorithms` report that training data and source code are publicly unavailable in over 90% of AI sleep-scoring studies. The two figures describe different populations. Models hosted on a public repository are selected for release by construction; published clinical studies are not. The conflict is resolved by method: licence-documentation rates for repository-hosted models and code-and-data availability rates for published clinical studies measure different things in different populations, and neither figure is a field-wide estimate. The sleep figure is also stated as a bound in a perspective article and not as a measured proportion.
:::


(sec-11-audits)=
## What independent literature audits find

The release counts above are corroborated by audits that other groups ran on their own sampling frames (see {numref}`fig-sec11-literature-audit-rates`). Each audit measured a different quantity on a different unit, so the figure is a table with one row per audit and no common axis. Read row by row, the audits agree on one point: practices that make a result checkable are reported by a minority of papers in every EEG subfield that has been audited. The exception is licence documentation on repository-hosted foundation models, a release-selected population that is not EEG-only.

:::{figure} ../figures/fig_sec11_literature_audit_rates.png
:name: fig-sec11-literature-audit-rates
:width: 100%
**Audits of release and reporting.** One row per independent literature or resource audit, grouped by theme: (a) code, data and outcome sharing; (b) evaluation leakage; (c) reporting and documentation; (d) baseline strength. Columns give the quantity in the audit's own words, the value as reported, the denominator and its unit, the domain and whether the value is a primary measurement. No polarity recoding, common scale or pooled value is drawn. Sources: {cite:p}`Demirezen2024reproducible, BaHammam2026algorithms, Brookshire2024data, Tegenaw2026generalization, Chen2023evaluation, Feldick2026training, Morales2025generalizability, Aristimunha2026eegdash, McGreivy2024weak`. Data: two audit tables (10 usable rows); one further row was excluded before plotting because its source could not be verified. The outcome-sharing row from {cite:t}`Gundersen2022sources` is not drawn because it is a secondary, non-EEG citation; it is discussed in the text. Rows marked * carry caveats: the sleep-scoring value is a bound stated in a perspective article, and the licence-documentation audit covers EEG, MEG and fMRI foundation models together, not EEG alone. Each entry is a different quantity from a different audit: code sharing (Demirezen), data/code unavailability (BaHammam), evaluation reporting (Chen), leakage avoidance or vulnerability (Brookshire, Tegenaw), licence documentation (Feldick), BIDS compliance (Aristimunha), outcome sharing (Gundersen), weak baselines (McGreivy) and race reporting (Morales). No common scale or pooled value is implied. Denominators differ (papers, studies, models, model cards, datasets, articles). Gundersen 4% is a secondary citation of a 2018 survey, and BaHammam '>90%' is a bound, not a measurement. McGreivy (fluid-PDE ML), Chen (psychiatric neuroimaging AI) and Gundersen (general AI) are non-EEG context.
:::

:::{dropdown} 📓 Figure code
```python
import sys
sys.path.insert(0, '.')
import textwrap
import pandas as pd
import matplotlib.pyplot as plt
from shared_style import SCOPE_COLORS, COLORS, apply_style_print, save_figure
apply_style_print()
df = pd.read_csv('../data/fig_sec11_literature_audit_rates_data.csv')
print('rows loaded:', len(df))

# ---

excluded = df[df['audit_row_status'] == 'excluded_from_plot']
tab = df[df['audit_row_status'] != 'excluded_from_plot'].copy()
print('rows excluded from plot:', list(excluded['cite_key']))
print('rows drawn:', len(tab), '| flag_only:', list(tab.loc[tab['audit_row_status'] == 'flag_only', 'cite_key']))
theme_order = ['a. Code, data and outcome sharing', 'b. Evaluation leakage', 'c. Reporting and documentation', 'd. Baseline strength']
tab['theme'] = pd.Categorical(tab['theme'], theme_order, ordered=True)
tab = tab.sort_values(['theme', 'label'])
def mark(r):
    m = r['label']
    if r['scope'] == 'non-EEG':
        m += ' \u2020'
    if r['audit_row_status'] == 'flag_only':
        m += ' *'
    return m
tab['audit'] = tab.apply(mark, axis=1)

# ---

cols = ['audit', 'quantity_words', 'value_as_reported', 'denominator_unit', 'domain', 'source_type']
heads = ['Audit', 'Quantity (audit definition)', 'Value as reported', 'Denominator', 'Domain', 'Source']
wrap = [15, 30, 15, 13, 17, 13]
xpos = [0.0, 0.145, 0.445, 0.6, 0.735, 0.885]
line_h = 0.024
fig, ax = plt.subplots(figsize=(8.8, 7.4))
ax.axis('off')
ax.set_xlim(0, 1); ax.set_ylim(0, 1)
y = 0.98
ax.add_patch(plt.Rectangle((0, y - line_h * 1.4), 1.0, line_h * 1.4, color=COLORS['gray_700'], lw=0))
for x, h in zip(xpos, heads):
    ax.text(x + 0.005, y - line_h * 0.7, h, fontsize=7, weight='bold', color='white', va='center')
y -= line_h * 1.6
for th in theme_order:
    sub = tab[tab['theme'] == th]
    if sub.empty:
        continue
    ax.add_patch(plt.Rectangle((0, y - line_h * 1.1), 1.0, line_h * 1.1, color=COLORS['gray_100'], lw=0))
    ax.text(0.005, y - line_h * 0.55, th, fontsize=7.5, weight='bold', va='center', color=COLORS['gray_900'])
    y -= line_h * 1.3
    for _, r in sub.iterrows():
        cells = [textwrap.wrap(str(r[c]), w) for c, w in zip(cols, wrap)]
        n = max(len(c) for c in cells)
        col = SCOPE_COLORS['non-EEG'] if r['scope'] == 'non-EEG' else COLORS['gray_900']
        for x, lines in zip(xpos, cells):
            ax.text(x + 0.005, y - 0.004, '\n'.join(lines), fontsize=7, va='top', color=col, linespacing=1.25)
        y -= line_h * n + 0.012
        ax.plot([0, 1], [y + 0.005, y + 0.005], color=COLORS['gray_300'], lw=0.4)
ax.text(0.0, y - 0.01, '\u2020 non-EEG audit (grey, context only).  * value carries a caveat (see caption).\n'
        'No common scale or pooled value: quantities differ in definition, polarity and unit of n.', fontsize=7,
        color=COLORS['gray_700'], va='top')
print('table rows drawn:', len(tab))

# ---

save_figure(fig, '../fig_sec11_literature_audit_rates.png')
print('saved ../fig_sec11_literature_audit_rates.png')
```
:::

Sharing of code and data is reported by a small minority wherever it has been counted. Among 59 mental-workload EEG machine-learning publications, only two shared their data-processing repositories, and only three made raw data available on request {cite:p}`Demirezen2024reproducible`. A perspective article on AI sleep scoring states that training data and source code are publicly unavailable in over 90% of studies (a bound, not a count), and that only 55% of 230 AI sleep-medicine studies met high methodological-rigour standards {cite:p}`BaHammam2026algorithms`. In driver-state monitoring, 28.6% of the reviewed EEG datasets are available only on request {cite:p}`Ammar2025multidimensional`. Datasets also disappear: some epilepsy datasets used in earlier work are no longer available for research, and a derived CHB-MIT meta-dataset requires explicit permission from its author {cite:p}`Handa2023reporting`. The demographic layer is thinner still: only 28% of 700 paediatric EEG studies reported race, with no improvement over the years examined {cite:p}`Morales2025generalizability`. The mental-workload and sleep findings have each been replicated by an independent study; the demographic audit has not.

:::{margin} Provenance
**Source:** "Out of the 63 relevant papers we found, only 17 (27.0%) unambiguously avoided this type of data leakage ( Figure 4 ; Table 1 )." {cite:p}`Brookshire2024data`
**Replication:** replicated by an independent study
:::

Reporting of the evaluation protocol is the second weak item, and it matters more than release because it decides whether a number can be compared at all. {cite:t}`Brookshire2024data` found that only 17 of 63 translational deep-learning EEG studies (27.0%) unambiguously avoided subject-level leakage. {cite:t}`Kukhilava2025evaluation` found that in 19.1% of reviewed emotion-recognition experiments not enough information was reported to determine the splitting approach at all. {cite:t}`Tegenaw2026generalization` found significant leakage vulnerability in 16.7% of neonatal seizure-detection papers (31.7% of study observations), and open code availability was only weakly associated with leakage. A seizure-prediction study cites a review of 119 published studies in which over 96% used randomised or patient-specific splits {cite:p}`Chen2026cg`; this is a secondary citation of an earlier systematic review. A separate systematic review of cross-patient seizure prediction flags one study's near-100% accuracy as likely produced by an unclearly described, randomised evaluation and not by patient-independent generalisation {cite:p}`Shafiezadeh2024systematic`. {cite:t}`Los2026artificial` rated 76.7% of 43 schizophrenia EEG studies at high risk of bias and found external validation in only 2 of them. {cite:t}`Khan2025role` found methodological flaws in a review of 101 DEAP studies that were identifiable from the publications themselves, which suggests potential gaps in the rigour of peer review. Whether end-to-end networks are robust to segment-level leakage is itself contested. On a paediatric ADHD dataset of 121 children, end-to-end CNNs lost less than 3 percentage points moving to subject-wise validation, while hand-crafted spectral features lost more than 24 {cite:p}`Geethapriya2026subject`. A CNN on clinical EEG, by contrast, reached 99.8% with subject-agnostic segment splits and fell to 53.0% cross-subject {cite:p}`Brookshire2024data`. The gap is dataset- and pipeline-dependent, and the disagreement is open. The leakage audits are independently replicated across subfields; how much leakage inflates individual results is the subject of {ref}`sec-datasets-benchmarks-evaluation` and {ref}`sec-transfer-generalisation`, and is not repeated here.

Documentation of models and datasets has a different profile: cheap, descriptive items are reported more often than items that carry ethical or scientific weight. In psychiatric neuroimaging AI, a non-EEG context, 544 of 555 models (98.0%) lacked reports on how to evaluate performance publicly, 83.1% carried a high risk of bias, and overall reporting completeness was 61.2% {cite:p}`Chen2023evaluation`. For brain foundation models, licence documentation reached 89.4% while consent documentation was absent {cite:p}`Feldick2026training`. Among OpenNeuro EEG datasets, 182 of 548 (33.2%) on which the BIDS validator completed passed it, and 67.4% of the audited corpus was not demonstrably compliant {cite:p}`Aristimunha2026eegdash`. The same audit showed that validator status did not predict whether a dataset loads, and a repair layer recovered 95.8% of recordings for training. Surveys of foundation models add that pretraining dataset size is often not disclosed {cite:p}`Lai2025simple`, and that preprocessing and evaluation are too heterogeneous for cross-study comparison of downstream performance {cite:p}`Portmann2026systematic, Kuruppu2026eeg`. In artefact removal, normalisation procedures, hyperparameters, hardware and compute time were inconsistently reported across the surveyed literature {cite:p}`Fabietti2022abot`. All of these are single-study audits of their own domain except the foundation-model heterogeneity and artefact-removal reporting findings, which have been replicated independently.

Composite scores can hide the release item. {cite:t}`Peksa2026dataset` retained 129 of 1054 candidate records on BCI dataset fragmentation and scored transparency on a 10-point rubric. Because code availability contributed one point of ten, a paper without any code statement could still score 9/10. A high transparency score therefore did not establish that code or data were open. This is a measurement point that applies to any checklist-derived summary, including the field-level checklist tallies later in this section.

Baseline strength, the last row of the table, has been audited systematically only outside EEG. {cite:t}`McGreivy2024weak` found that 60 of 76 articles (79%) claiming that machine learning outperforms numerical solvers for fluid-related PDEs compared against a weak baseline. When ten highly cited articles were re-run with stronger baselines, the stronger baseline beat the machine-learning solver in 7 of 10. The finding is independently replicated within its own field, but it is a cross-domain reference for EEG, not an EEG measurement. EEG has no equivalent audit; the closest evidence is the baseline disputes discussed in {ref}`sec-11-baselines`.

The general machine-learning literature supplies the reference point for how far reporting rules can move practice. {cite:t}`Pineau2020improving` report that after a code-submission policy was introduced at NeurIPS, the share of authors willingly submitting code rose from less than 50% to nearly 75%, while 34% of reviewers found the reproducibility checklist useful. They also cite a report in which 63.5% of results in 255 manuscripts were replicated, with 85% success when the original authors helped and 4% when they did not. {cite:t}`Kapoor2023reforms` describe editors who, after 13 months of effort, could verify the computational reproducibility of only 7 of 12 papers in a special issue. {cite:t}`Gundersen2022sources` cite an earlier survey in which only 4% of AI studies shared the outcomes needed to assess outcome reproducibility; this is a secondary, non-EEG figure and is kept out of the audit table for that reason. {cite:t}`Albertoni2023reproducibility` and {cite:t}`Raff2025machine` add that released code is not sufficient: meta-parameters and system details are often missing, and not all released code runs without issue. {cite:t}`Zhou2024impact` caution that automated counts of code release undercount code hosted outside GitHub, so code-release shares from scraping are lower bounds. The policy evidence is single-study, and none of it is from EEG.

:::{admonition} Evidence Conflict
:class: warning
**Code availability at a leading machine-learning conference.** {cite:t}`Pineau2020improving` report that the share of authors willingly submitting code rose from less than 50% to nearly 75% under the NeurIPS reproducibility programme. {cite:t}`Kapoor2023reforms` cite a finding that only around half of NeurIPS 2018 submissions contained the code and data needed to reproduce results. The figures differ in year (before versus after the code-submission policy) and in what is counted (willingness to submit code versus code plus data sufficient for reproduction). The conflict is resolved by method: both can be true, and neither measures whether the submitted code reproduced the reported numbers.
:::


(sec-11-variance)=
## Seeds, variance and statistical testing

In the released data-items table of the baseline review, 27 of 156 rows named a statistical test of performance and 125 were coded 'No'; a further 4 entries were blank or not mentioned {cite:p}`Roy2019deep`. The 2019–2026 records do not code this item, so there is no matched count. What the later literature does provide is direct evidence on how large run-to-run variation is, and on whether the comparisons that papers draw exceed it. That evidence shows that variation from random seeds alone can be as large as the differences that papers report as improvements.

The size of seed variance is documented both outside and inside EEG. Scanning 10^4 seeds for one CIFAR-10 model gave accuracies from 89.01% to 90.83%, a 1.82-point spread produced by seed choice alone; on ImageNet, fine-tuning from shared pretrained weights reduced the spread to around 0.5 points without removing it {cite:p}`Picard2021torch`. In one cited experiment, 16 identical training runs of a deep model gave test accuracies from 9% to 99% {cite:p}`Gundersen2022sources`. In Bayesian deep learning, a single-seed estimate at the variance peak had a relative RMSE of 93.6% and a 5.9% chance of falling within ±10% of the repeated-run mean {cite:p}`Zhan2026tale`. {cite:t}`Hagmann2023inferential` show that once meta-parameter variation is taken into account, the relation between a baseline and a state-of-the-art model can reverse. These are non-EEG results, and the seed-scan and identical-run findings are independently replicated; they set the scale against which EEG comparisons should be read.

EEG studies find run-to-run effects of a similar order, measured in different ways. Retrained with a different seed, a sleep-staging CNN disagreed with itself on 15.2% of epochs and a temporal-context network on 9.4% (cross-subject, author-defined evaluation) {cite:p}`Batizi2026bits`. In open-set seizure-type classification, closed-set accuracy ranged from 0.43 to 0.86 across seeds and leave-one-class-out rounds, a range the authors attribute mainly to the subject partition. The 0.02–0.03 AUROC gaps between the top scorers were no larger than the seed-to-seed standard deviation, so the authors claimed no ranking (cross-subject, author-defined) {cite:p}`Bakhtiarvand2026benchmark`. In a cross-subject vowel-decoding benchmark, deep architectures showed substantial seed-dependent variance, especially in trial-level prediction agreement across identical folds, despite stable aggregate means {cite:p}`Li2026leakage`. {cite:t}`Musienko2026nimbus` report that a two-seed estimate made one implementation look more stable than it was, with an apparent spread of 2.16 points and an apparent systematic gap; a third seed dissolved both. The open-set ranking and the two-seed finding are independently replicated; the sleep-staging and vowel-decoding results are single studies.

Seeds also enter reproducibility directly, through released code. {cite:t}`Shahi2026eegdash` found that the released training code of the REVE foundation model sets no seed, and that each GPU shuffled the training data with its own unsynchronised generator. As a result, one epoch on 16 GPUs visited only about 64% of the training data, some of it twice. {cite:t}`Han2025divera` could not replicate a baseline foundation model's reported results even with its released code and weights, and attribute the gap partly to undisclosed seeds. The same paper reports a FACED margin over CBraMod (59.2% against 55.1% balanced accuracy) under the standard partition {cite:p}`Han2025divera`, whereas frozen CBraMod's FACED advantage over a band-power baseline held for familiar clips and was absent for novel ones, an interaction of 14.9 points {cite:p}`Cui2026shared`. FACED margins under the standard partition may therefore partly measure stimulus overlap; the disagreement is open. A separate audit found that rerunning released code with the same seed changed the metrics, so that code was not bit-reproducible {cite:p}`Johny2026large`. In the other direction, {cite:t}`AlMasud2025benchmarking` deliberately did not fix a global seed in an ECG foundation-model benchmark, following robustness recommendations; that choice makes exact numbers unrepeatable by design and puts the burden on reported dispersion.

:::{margin} Provenance
**Source:** "FP32 models trained with different seeds disagree on 15.2% of epochs for SleepCNN and 9.4% for ContextSleepNet." {cite:p}`Batizi2026bits`
**Replication:** not yet independently replicated
:::

Several benchmark papers now report dispersion across seeds; how common this is across the field has not been counted. {cite:t}`ElOuahidi2024strong` averaged five training runs with different initial weights. {cite:t}`Kastrati2021eegeyenet` ran every experiment five times and reported mean and standard deviation; for one InceptionTime regression target the standard deviation was 21.85 mm on a mean RMSE of 43.6 mm, half the mean. {cite:t}`Yuce2026benchmarking` repeated all fine-tuning experiments over five seeds, {cite:t}`Kwon2026megnist` trained every configuration with ten seeds for paired testing, and {cite:t}`Pei2021neural` reported baselines over multiple seeds except for a deterministic smoother. {cite:t}`Geethapriya2026subject` reported a subject-wise ADHD CNN accuracy of 72.5% ± 0.5% across five seeds (cross-subject, author-defined). {cite:t}`Weiguo2026eeg` reported 76.31% average and 77.49% peak accuracy over three runs of an emotion model evaluated with an 80%–20% train–validation split whose subject independence is not stated. {cite:t}`Nicolescu2026deception` repeated an ablation with three seeds on a fixed split. {cite:t}`Borra2025protocol` built ten random initialisations into a trustworthy decoding protocol, after an open-source benchmarking library had identified sensitivity to random initialisation, and the lack of pipeline-wide hyperparameter search, as gaps in MOABB and braindecode {cite:p}`Borra2024speechbrain`. Three to ten seeds give, at best, a rough estimate of dispersion {cite:p}`Bakhtiarvand2026benchmark`, and none of these reports is a replication of another.

Fixing a seed is not the same as controlling variance, and the literature disagrees on what a fixed seed buys. {cite:t}`Bethard2022need` analysed 85 ACL Anthology articles and found risky seed use in more than half: 24 used a single fixed seed and 24 used only seeds to generate distributions for comparison. They argue that a fixed seed does not guarantee replicability, because libraries can produce different results from the same seed, and that tuning the seed can make simple baselines exceed published state of the art. {cite:t}`Raff2025machine` summarise a reinforcement-learning replication in which seed and reward scale changed the perceived improvement of methods. The EEG studies above show the same pattern at smaller scale.

:::{admonition} Evidence Conflict
:class: warning
**Are fixed seeds an adequate control for run-to-run variability?** {cite:t}`Cho2026systematic` present a fixed random seed as controlling stochasticity for a fair comparison of MEG tokenisers, while acknowledging that repeated runs would allow a more robust statistical assessment. {cite:t}`Bethard2022need` argue, from a meta-analysis of seed use in published articles, that fixing a seed does not guarantee replicability and that varying only the seed when comparing two architectures samples a small, biased slice of each model family. The question is open. A fixed seed makes one run repeatable on one software stack; it does not estimate the variance against which a difference between models must be judged.
:::

Formal statistical testing has spread with benchmark tooling. {cite:t}`Benavoli2016time` showed that the frequentist t-test commonly applied to cross-validated classifier comparisons is miscalibrated, because fold-wise differences are not independent, and that failing to reject the null does not show that two classifiers are equivalent. {cite:t}`Niso2022good` recommend permutation testing to estimate chance in decoding, adapted to the cross-validation scheme. {cite:t}`Junqueira2024systematic` tested alignment pipelines with a permutation-based paired t-test using MOABB's statistical utilities instead of asserting differences from raw accuracy. {cite:t}`Appriou2021biopyc` built repeated-measures ANOVA and post-hoc tests into an offline classification toolbox, although such tests inherit the miscalibration that {cite:t}`Benavoli2016time` describe unless the dependence between folds is modelled; the two positions are not reconciled in either paper. Corrected comparisons often remove apparent winners. Under participant-disjoint evaluation, no pairwise comparison between a proposed ADHD/Parkinson's architecture and three baselines survived Bonferroni correction {cite:p}`Aggul2026window`. In a controlled comparison of temporal feature extractors, post-hoc pairwise comparisons were not significant after correction despite significant Friedman tests {cite:p}`Yuce2026temporal`. In an ADHD feature-family benchmark, most contrasts did not cross the Holm threshold, and the authors cautioned that non-significance does not establish equivalence {cite:p}`Sanchis2026benchmarking`. In cross-subject vowel decoding, none of 13 implementations survived multiplicity correction against chance {cite:p}`Li2026leakage`, and in cross-subject imagined speech no participant pair showed above-chance transfer after correction {cite:p}`Adeika2026cross`. {cite:t}`Wang2026leakageb` report which of nine hypotheses survive Benjamini–Hochberg correction instead of reporting uncorrected wins. Each of these is a single study, but together they show that the statistical analysis absent from most baseline papers is present in a number of recent studies, and that applying it changes conclusions.

Ranking aggregates add a further layer. {cite:t}`Vasques2026average` found that on PhysionetMI the two leading motor-imagery pipelines were statistically indistinguishable despite a point-estimate lead, and that matching the pipeline to each participant would gain about 7.0 accuracy points over the best fixed pipeline (within-subject, MOABB). {cite:t}`Vasques2026subject` observed 42 distinct winning pipelines across 52 Cho2017 subjects and 93 across 109 PhysionetMI subjects, under the same protocol. {cite:t}`Barbaste2025rethinking` adopted a per-subject analysis for the same reason. These results are independently replicated within MOABB and imply that a single aggregate rank, reported without its subject-level spread, is not a reproducible description of a decoder's performance.


(sec-11-baselines)=
## Baselines and controls

A reported gain is a difference between a proposed model and a reference. If the reference is weak, untuned or unavailable, the difference cannot be reproduced even when the proposed model's code is public. The 2019 checklist did not code baseline availability. The 2019–2026 literature shows that it is one of the least reported items, and that the strength of the reference changes the conclusion.

The comparison problem was named before 2019. {cite:t}`Jayaram2018moabb` observed that scarce code for BCI algorithms forces each lab to reimplement competing methods to claim comparability, and that reproducing FBCSP and regularised CSP variants under MOABB's standardised single-session, AUC-based evaluation did not replicate the originally reported performance trends. {cite:t}`Heilmeyer2018large` took hyperparameters for four architectures directly from their publications without per-dataset tuning, and acknowledged that this out-of-the-box approach is probably suboptimal. The same practice persists. {cite:t}`ElOuahidi2024strong` took literature comparison numbers for competing deep models from the original publications, which conflates each architecture with its often undisclosed training routine. {cite:t}`Bindra2026much` could not verify the higher reconstruction metrics of a published EEG denoising baseline because no public code exists. {cite:t}`Kwon2026megnist` describe a digit-decoding leaderboard on which high-performing methods typically lack code and independent validation attempts failed to match them. The MOABB and denoising observations are independently replicated; the others are single reports.

When baselines are re-implemented under a shared protocol, published margins shrink. Under the unified LibEER benchmark, several deep emotion-recognition algorithms that had beaten baselines in their original papers did not outperform a simple SVM (protocol not stated per model) {cite:p}`Liu2025libeer`. Under LibEMER, all multimodal models performed substantially below their originally reported results, with standard deviations sometimes exceeding the mean {cite:p}`Liu2025libemer`. With strict subject-wise stratification, XGBoost rivalled or exceeded deep baselines for Parkinson's disease {cite:p}`Avola2025benchmarking`, and QDA or random forests on spectral features matched or exceeded attention-based models across four diagnostic datasets {cite:p}`Jawad2026spectral`. On ERP tasks under Monte Carlo subject-independent splits, an older architecture, EEGConformer, achieved the best average rank, and foundation models fine-tuned from released checkpoints showed no clear advantage over supervised models trained from scratch {cite:p}`Wang2026benchmarking`. On clinical tasks, by contrast, Brain4FMs found brain foundation models ahead of its selected supervised references on most tasks {cite:p}`Shen2026benchmark`; the two differ in task family, baselines and adaptation regime, and the disagreement is open. In pseudo-online MOABB evaluation, deep models generally scored below Riemannian and classical pipelines {cite:p}`Carrara2024pseudo`, and Riemannian classifiers outperformed deep learning in a cross-session passive-BCI competition {cite:p}`Roy2022retrospective`. The direction is not universal. On EEGEyeNet, a large cross-participant gaze-estimation benchmark with a 70/15/15 participant split, deep models were superior to other statistical techniques {cite:p}`Kastrati2021eegeyenet`; the reversal tracks data scale, task (regression versus few-class classification) and the type of shift. These results are cross-subject or competition-based and are not numerically comparable to one another; most, but not all, point the same way. Three of them (the LibEER, LibEMER and ERP benchmarks) are independently replicated or contested, and the competition result is contested.

The disagreement over Riemannian and deep decoders under MOABB shows how much depends on tuning effort.

:::{admonition} Evidence Conflict
:class: warning
**Baseline strength in MOABB-style comparisons.** {cite:t}`Chevallier2024largest` report that Riemannian distance-based pipelines consistently outperform deep-learning and raw pipelines across all datasets and paradigms (within-subject, MOABB). The same paper states that deep pipelines were not tuned per dataset with the nested hyperparameter search applied to the Riemannian and raw pipelines. {cite:t}`Eder2024benchmarking` found statistically significant differences in only four of 30 within-session, cross-session and cross-subject comparisons between Riemannian approaches and CNNs (MOABB; uncorrected α = 0.05), and judged the two families comparable overall. The conflict is open. The gap in the first study may reflect unequal tuning effort, not decoder family. Consistent with that explanation, a deep-learning toolkit that adds full-pipeline hyperparameter search and multi-seed training reports average accuracy gains of 14.9% over MOABB and 25.2% over braindecode {cite:p}`Borra2024speechbrain`, although its protocol is not directly comparable. Under pseudo-online MOABB evaluation with an idle class, deep models scored generally lower {cite:p}`Carrara2024pseudo`, so the comparison also depends on evaluation mode. None of these studies reports a tuning-budget-matched comparison across all paradigms.
:::

Hyperparameter search itself is a reproducibility item that the baseline coding left unmentioned in 124 of 156 rows. {cite:t}`Cooney2020evaluation` showed for imagined speech that hyperparameter values that look best in isolation differ from those chosen in the best combination. It follows that a partially reported search cannot be reproduced. {cite:t}`Junqueira2024systematic` acknowledged that they did not explore hyperparameter ranges or subject-specific tuning, which could affect their aligned-versus-unaligned comparison. {cite:t}`Bethard2022need` also relay an earlier finding that treating the seed as a tuned hyperparameter can lift simple baselines above published results. {cite:t}`Raff2025machine` describe metric-learning gains that dissolved once confounded baseline changes were separated from the proposed method. The general point is single-study in each case: reporting a search space, a budget and the selection data is part of reporting a baseline.

For pretraining claims, the reference that matters is the same architecture trained or probed from random initialisation under the same protocol. Several papers now report such a control. Under leave-one-participant-out fine-tuning, pretraining improved every downstream task over a de novo twin of the same model {cite:p}`Ogg2025eeg`; under a frozen probe, by contrast, a random-initialisation twin matched or beat pretraining in many model-task cells {cite:p}`Jeon2026controlled`, so the outcome tracks the adaptation regime. In CORTEG, removing pretraining reduced performance, particularly on an audio ECoG task (Δr = −0.183; pooled and leave-one-out fine-tuning across nine subjects, author-defined) {cite:p}`Yang2026corteg`. For ICU burst-suppression detection with 25% of the training data, pretraining improved event-based F1 by 0.723 over random initialisation (cross-subject, author-defined) {cite:p}`Vasta2026evaluation`; the gain shrinks to 0.037 with all training labels, so it is confined to the low-label regime. REVE-base also beat EEGNet on that task {cite:p}`Vasta2026evaluation`, whereas on four-class BCI IV-2a every supervised comparator exceeded every foundation-model configuration {cite:p}`Zhou2026matched`; task, label budget and split differ, and the disagreement is open. AdaBrain-Bench reported that LaBraM and CBraMod with pretraining outperform their non-pretrained counterparts by over 10% and 7% on average (multiple protocols, author-defined) {cite:p}`Wu2025adabrain`. AdaBrain-Bench also reports foundation models consistently ahead of traditional baselines trained from scratch on most datasets {cite:p}`Wu2025adabrain`, a margin that NeuralBench finds narrow and sensitive to dataset coverage {cite:p}`Banville2026neuralbench`; the two differ in task panel, adaptation recipe and baseline tuning. {cite:t}`Brusch2024comprehensive` found that every contrastive pretraining strategy improved over training from scratch, mostly at small sample sizes, with the gap closing as data grew. Against tuned specialist models trained from scratch, existing foundation models showed no clear advantage on ERP tasks {cite:p}`Wang2026benchmarking`, so the answer depends on the labelled-data regime and on whether the comparator is the same architecture. {cite:t}`Ballas2023domain` trained all backbones from random initialisation, giving an explicit no-pretraining condition. {cite:t}`Andre2026brainwidebench` report gains over matched single-session baselines for animal recordings, with transfer depending on the match between pretraining objective and task. The CORTEG and burst-suppression controls are independently replicated; the remainder are single studies or contested.

Other studies find mixed, small or absent benefits. A review of EEG foundation models notes that linear-probed BrainBERT matched randomly initialised supervised networks on most tasks, and that BIOT beat earlier supervised models even without pretraining {cite:p}`Kuruppu2026eeg`. Together, these two observations leave the contribution of pretraining unclear. EEG-FM-Bench found pretraining generally better than training from scratch but with narrow gaps in some tasks, and a gradient analysis suggesting that pretraining acts mainly as a time-series-aware initialisation {cite:p}`Xiong2025eeg`. Architecture-matched random-initialisation controls showed a genuine but smaller pretraining benefit once a stimulus-familiarity confound was removed {cite:p}`Cui2026shared`. In a multi-institution intracranial benchmark, pretrained systems generally outperformed non-pretrained baselines within their preprocessing tracks. Strong spectral baselines nonetheless remained competitive, and a released BrainBERT checkpoint used as a frozen extractor underperformed them {cite:p}`Chau2026imindbench`. The review's report that linear-probed BrainBERT only matched randomly initialised networks {cite:p}`Kuruppu2026eeg` differs in probing regime and comparator, and the disagreement is open. Outside EEG, an untrained model predicted scanner site as well as pretrained brain-MRI foundation models, and no reliable case of pretraining beating an untrained model on clinical targets emerged across 30 comparisons {cite:p}`Rahbar2026site`. Those authors recommend reporting an untrained-model probe and a raw-input probe with every probe of a brain foundation model. {cite:t}`Cho2026systematic` compared tokenisers on one foundation model without a no-pretraining control, so their results bear on tokenisation and not on pretraining. How often the control is reported across the field is quantified in {ref}`sec-11-fm-checklist`.

:::{admonition} Evidence Conflict
:class: warning
**Does pretraining help once a random-initialisation twin is included?** {cite:t}`Chen2026benchmarking` report that EEG foundation models outperform strong supervised baselines on most evaluated tasks, with the largest advantages under non-bipolar channel montages (largely full fine-tuning, author-defined task panel). {cite:t}`Jeon2026controlled`, using a same-architecture random-initialisation twin probed identically, find that random initialisation equals or beats pretraining for 3 of 6 models on sleep, 3 of 6 on emotion, 2 of 5 on within-subject motor imagery and 1 of 6 on event-related potentials under a frozen probe. The disagreement tracks the adaptation regime (full fine-tuning versus frozen probe) and the reference (supervised baselines versus a matched random-initialisation twin). It is open; the two studies use different protocols and their numbers are not comparable.
:::

:::{admonition} Evidence Conflict
:class: warning
**Do specialist models remain competitive with foundation models?** {cite:t}`Mahuas2026cocot` report that a convolution-first architecture trained from scratch on individual datasets outperforms previous single-task models and, for many tasks, large pretrained EEG foundation models; {cite:t}`Kastrati2025eeg` report that simpler models often remain competitive, particularly under clinical distribution shift. {cite:t}`Chen2026benchmarking` report that pretrained EEG foundation models outperform strong supervised baselines on most tasks, and {cite:t}`Chen2025uni` report a model that, even without fine-tuning, outperforms task-specific methods and other foundation models on most tasks. The sides use different benchmarks and protocols, so no numeric margin is quoted across them. The question is unresolved, and its resolution depends on the baseline-strength and random-initialisation reporting discussed above.
:::

:::{admonition} Evidence Conflict
:class: warning
**Does scaling pay off?** Two axes are in dispute and are kept apart. On model size, {cite:t}`Chen2026benchmarking` find no consistent positive relationship between model size and downstream performance, whereas {cite:t}`Lu2026omnieeg` find that both the number of pretraining datasets and model size are significantly associated with better average ranks. On data size, {cite:t}`Shuai2026osf` report that sleep-staging performance improves from 1% to 10% of the pretraining corpus but shows little or no gain from 10% to 100%, whereas {cite:t}`Hogan2025scaling` report performance gains of up to 50% from scaling the data. {cite:t}`Chen2026benchmarking` also report consistent gains from more pretraining data with architecture fixed, so they are not evidence against data scaling. The conflict is unresolved; none of these studies reports matched compute budgets with released checkpoints at each scale, which is what an independent check would need.
:::


(sec-11-reruns)=
## Independent re-runs against published numbers

The most direct test of a reported number is for another group to re-run the same model on the same data. Such re-runs are rare. In the EEG cases collected here the re-run lands below the published value, and in one library of reproductions it is lower on average; exact re-execution of released code can match a published number, as an fMRI audit discussed below shows. {numref}`fig-sec11-independent-rerun-vs-published` collects the cases in which a published value and an independent re-run of the same model on the same dataset are both stated, each on its own metric scale. Because metrics, datasets and split protocols differ between papers, only the within-paper gap is drawn, and gaps are not ranked across papers.

:::{figure} ../figures/fig_sec11_independent_rerun_vs_published.png
:name: fig-sec11-independent-rerun-vs-published
:width: 100%
**Published versus re-run.** Panel A: independent replications of a published result, one dumbbell per paper on its own axis; the diamond is the published value and the marker the re-run (colour: split protocol; square: Open EEG Bench evaluation; hollow circle: author-defined evaluation). Fatigue classification re-run under the same improper pooled split {cite:p}`Kamrud2021effects`; seizure-detection probe from released code, range across replication runs of five seeds each {cite:p}`Johny2026large`; foundation-model released weights re-run and retrained from scratch, chance-adjusted mean over seven Open EEG Bench tasks {cite:p}`Shahi2026eegdash`; leave-one-trial-out reimplementation of TSception on DEAP {cite:p}`Kukhilava2025evaluation`; mean reproduction gap over 17 emotion-recognition models, drawn as one annotated point {cite:p}`Liu2025libeer`. Panel B: self-consistency and parity checks, shown as text {cite:p}`Li2026leakage, Musienko2026nimbus`. The value for {cite:t}`Li2026leakage` is the corrected 3.55×10⁻¹⁵ percentage points; the numeric field had dropped the exponent. Rows marked * carry caveats: the mean gap of {cite:t}`Liu2025libeer` is drawn once, from the journal version, because the same work appears under its preprint DOI in another table with the opposite sign convention. The fMRI re-execution row is not drawn. No other row was excluded. Data: figure table 'independent-rerun-vs-published' (8 rows). Each bar or segment is a within-paper reported-vs-reproduced pair; gaps are not averaged and are not comparable in size across papers because metrics differ (accuracy, balanced accuracy, chance-adjusted BA, F1, mean % gap). {cite:t}`Li2026leakage` and {cite:t}`Musienko2026nimbus` are self-consistency/parity checks (gap ≈ 0 by construction), not independent replications of another group's published result. {cite:t}`Ubaida2026reproducible` is an fMRI (ABIDE) study, not EEG. The published baseline of {cite:t}`Johny2026large` (83.08) and its re-run range (51.99–64.48) are both ROC-AUC per the source paper, not balanced accuracy. Each row has its own x-axis, so dumbbell lengths are not comparable across rows, and the gap in native units is printed with each row. The Open EEG Bench row is tagged cross-subject (benchmark task splits), as in the section 12 figures.
:::

:::{dropdown} 📓 Figure code
```python
import sys
sys.path.insert(0, '.')
import textwrap
import pandas as pd
import matplotlib.pyplot as plt
from shared_style import SPLIT_COLORS, EVAL_MARKERS, COLORS, apply_style_print, save_figure, add_panel_label
# merged shared_style stores EVAL_MARKERS as (marker, filled); this figure uses the marker only
EVAL_MARKERS = {k: (v[0] if isinstance(v, tuple) else v) for k, v in EVAL_MARKERS.items()}
apply_style_print()
df = pd.read_csv('../data/fig_sec11_independent_rerun_vs_published_data.csv', dtype={'published': str, 'rerun': str, 'rerun_lo': str, 'rerun_hi': str, 'rerun2': str})
print('rows loaded:', len(df))

# ---

print('not drawn:', list(df.loc[df['audit_row_status'] == 'excluded_from_plot', 'cite_key']))
A = df[(df['panel'] == 'A') & (df['audit_row_status'] != 'excluded_from_plot')]
B = df[(df['panel'] == 'B') & (df['audit_row_status'] != 'excluded_from_plot')]
order = ['Kamrud2021effects', 'Johny2026large', 'Shahi2026eegdash', 'Kukhilava2025evaluation', 'Liu2025libeer']
A = A.set_index('cite_key').loc[order].reset_index()
print('panel A rows:', len(A), '| panel B rows:', len(B))
print(A[['cite_key', 'split_protocol_class', 'evaluation_protocol', 'published', 'rerun', 'rerun_lo', 'rerun_hi', 'rerun2', 'audit_row_status']].to_string())
def f(x):
    return float(x) if isinstance(x, str) and x.strip() != '' else None

# ---

fig = plt.figure(figsize=(7.4, 9.2))
gs = fig.add_gridspec(len(A) + 1, 1, height_ratios=[1] * len(A) + [1.2], hspace=1.9)
for i, r in A.iterrows():
    ax = fig.add_subplot(gs[i, 0])
    col = SPLIT_COLORS.get(r['split_protocol_class'], SPLIT_COLORS['unclear'])
    mk = EVAL_MARKERS['Open EEG Bench'] if r['evaluation_protocol'] == 'Open EEG Bench' else 'o'
    hollow = r['evaluation_protocol'] != 'Open EEG Bench'
    pub, rr, lo, hi, r2 = f(r['published']), f(r['rerun']), f(r['rerun_lo']), f(r['rerun_hi']), f(r['rerun2'])
    flag = ' *' if r['audit_row_status'] == 'flag_only' else ''
    if r['cite_key'] == 'Liu2025libeer':
        ax.plot([0, rr], [0, 0], color=COLORS['gray_500'], lw=1.0)
        ax.plot(0, 0, marker='|', color=COLORS['gray_900'], ms=10)
        ax.plot(rr, 0, marker=mk, ms=6, mfc='white' if hollow else col, mec=col, mew=1.4)
        ax.text(rr, 0.35, f'mean gap {rr}% below reported (17 models; max <10%)', fontsize=7, ha='center')
        ax.set_xlim(-0.5, 10)
        ax.set_xlabel('Reproduced below reported, % (0 = parity)', fontsize=8, labelpad=2)
    else:
        vals = [v for v in [pub, rr, lo, hi, r2] if v is not None]
        span = max(vals) - min(vals)
        if lo is not None:
            ax.plot([lo, hi], [0, 0], color=col, lw=4, alpha=0.55, solid_capstyle='butt')
            ax.plot([hi, pub], [0, 0], color=COLORS['gray_500'], lw=1.0, ls=':')
            ax.text((lo + hi) / 2, 0.35, f're-runs {lo}\u2013{hi}', fontsize=7, ha='center')
        else:
            ax.plot([rr, pub], [0, 0], color=COLORS['gray_500'], lw=1.0)
            ax.plot(rr, 0, marker=mk, ms=6, mfc='white' if hollow else col, mec=col, mew=1.4)
            ax.text(rr, 0.35, f're-run {r["rerun"]}', fontsize=7, ha='center')
        if r2 is not None:
            ax.plot(r2, 0, marker=mk, ms=6, mfc='white', mec=col, mew=1.0)
            ax.text(r2, -0.55, f'retrained {r["rerun2"]}', fontsize=7, ha='center')
        ax.plot(pub, 0, marker='D', ms=5, color=COLORS['gray_900'])
        ax.text(pub, 0.35, f'published {r["published"]}', fontsize=7, ha='center')
        ax.set_xlim(min(vals) - 0.25 * span, max(vals) + 0.25 * span)
        ax.set_xlabel(r['metric_plot'], fontsize=8, labelpad=2)
    ax.set_ylim(-0.9, 0.9)
    ax.set_yticks([])
    ax.spines['left'].set_visible(False)
    if r['cite_key'] == 'Liu2025libeer':
        gap = f'gap {rr:g}% (mean)'
    elif lo is not None:
        gap = f'gap {pub - hi:.1f} to {pub - lo:.1f} (native units)'
    else:
        gap = f'gap {pub - rr:.3g} (native units)'
    ax.set_title(f"{r['label']}{flag}  |  split: {r['split_protocol_class']}  |  evaluation: {r['evaluation_protocol']}  |  {gap}", loc='left', fontsize=8)
    if i == 0:
        add_panel_label(ax, 'A', x=-0.02, y=1.9, fontsize=11)
axb = fig.add_subplot(gs[len(A), 0])
axb.axis('off')
add_panel_label(axb, 'B', x=-0.02, y=1.15, fontsize=11)
axb.text(0.0, 1.0, 'Self-consistency and parity checks (gap \u2248 0 by construction; not independent replications)', fontsize=8, weight='bold', va='top')
yy = 0.68
for _, r in B.iterrows():
    shown = '3.55\u00d710\u207b\u00b9\u2075 pp (corrected value)' if r['cite_key'] == 'Li2026leakage' else str(r['value'])
    line = '\u2022 ' + r['label'] + ' (' + r['split_protocol'] + '; ' + r['evaluation_protocol'] + '): ' + r['metric_plot'] + ' = ' + shown + ' \u2014 ' + r['note']
    line = line.replace('|Delta|', '|\u0394|')
    wrapped = textwrap.fill(line, 118, subsequent_indent='   ')
    axb.text(0.0, yy, wrapped, fontsize=7, va='top')
    yy -= 0.2 * (wrapped.count('\n') + 1) + 0.08
from matplotlib.lines import Line2D
h = [Line2D([], [], marker='D', ls='', color=COLORS['gray_900'], label='published value'),
     Line2D([], [], marker='o', ls='', mfc='white', mec=SPLIT_COLORS['pooled'], mew=1.4, label='re-run, pooled split (author-defined)'),
     Line2D([], [], marker='o', ls='', mfc='white', mec=SPLIT_COLORS['within-subject'], mew=1.4, label='re-run, within-subject (author-defined)'),
     Line2D([], [], marker='s', ls='', color=SPLIT_COLORS['cross-subject'], label='re-run, cross-subject benchmark task splits (Open EEG Bench)'),
     Line2D([], [], marker='o', ls='', mfc='white', mec=SPLIT_COLORS['unclear'], mew=1.4, label='re-run, split unclear (author-defined)')]
fig.legend(handles=h, loc='lower center', ncol=2, fontsize=7, frameon=False, bbox_to_anchor=(0.5, -0.04))
fig.text(0.06, -0.075, '* Caveated row. Johny and Sankoorikal: published 83.08 and the re-runs are ROC-AUC. Each axis is scaled to its own row; gaps are printed in native units. Liu et al.: mean gap '
        'drawn once, from the journal version;\n   the same work appears under its preprint DOI elsewhere with the opposite '
        'sign convention, so the sign of this single summary value is not independently confirmed.', fontsize=7, va='top', color=COLORS['gray_700'])

# ---

save_figure(fig, '../fig_sec11_independent_rerun_vs_published.png')
print('saved ../fig_sec11_independent_rerun_vs_published.png')
```
:::

The gaps vary widely in size. The largest arise where the original split was improper or the released defaults diverged from the published setup. Re-running a published fatigue-classification configuration under the same improper pooled split reached 0.83 accuracy, much lower than the reported 0.968 (pooled, author-defined) {cite:p}`Kamrud2021effects`. Running a pretrained BIOT seizure probe from its released code gave 51.99 to 64.48 across replication runs of five seeds each, 18.6 to 31.1 points below the published 83.08 (split unclear, author-defined); the published value is ROC-AUC {cite:p}`Johny2026large`. The same audit found that, with the released defaults, the adaptation step trains a randomly initialised encoder instead of the pretrained one, and that most test positives in the inherited split are duplicate windows {cite:p}`Johny2026large`. The emotion-recognition reproductions are closer. A leave-one-trial-out reimplementation of TSception on DEAP reached an arousal F1 of 61.40% against 63.35% reported (within-subject, author-defined) {cite:p}`Kukhilava2025evaluation`. Seventeen emotion models reproduced in LibEER averaged 3.85% below their reported results, with a maximum difference under 10% (split not stated, author-defined) {cite:p}`Liu2025libeer`. LibEER admitted only models whose replication fell within that 10% margin, so the average is conditioned on successful replication and is a lower bound on the typical gap. The fatigue, TSception and LibEER findings have each been replicated by an independent study; the BIOT audit has not yet been.

:::{margin} Provenance
**Source:** "After fine-tuning, the retrained model reaches 0.273 (seeds 0.287 and 0.260), compared with 0.325 published and 0.301 for our rerun of the released weights (untrained: 0.205)." {cite:p}`Shahi2026eegdash`
**Replication:** not yet independently replicated
:::

The foundation-model case is the most informative because it separates three sources of a gap. {cite:t}`Shahi2026eegdash` retrained REVE-Base from scratch on a public corpus with the released trainer and evaluated it on Open EEG Bench. After fine-tuning, the retrained model reached 0.273, the rerun of the released weights 0.301 and the published value 0.325, all chance-adjusted means over seven tasks (split unclear, Open EEG Bench). The retrained model reproduced the released encoder's linear-probe score within seed spread, but under fine-tuning a gap remained to both the published and the rerun released-weight scores {cite:p}`Shahi2026eegdash`. The rerun-versus-published gap isolates differences in scoring pipeline and seeds; the retrained-versus-rerun gap isolates the training run, which may include the effect of the unseeded, unsynchronised shuffling described above. This decomposition is possible only because the weights, the trainer and a shared harness were all available. These numbers are not comparable with MOABB accuracies or with REVE's own per-benchmark tables, because the Open EEG Bench score is a chance-adjusted mean under its own scoring pipeline.

Self-consistency and parity checks, in panel B, test something narrower. {cite:t}`Li2026leakage` derived all model rankings, seed summaries and inferential tests from one complete prediction table, and regenerated metrics differed from the reported ones by at most 3.55×10⁻¹⁵ percentage points (cross-subject, author-defined). {cite:t}`Musienko2026nimbus` found that a visual pipeline platform reproduced hand-written reference implementations of deterministic pipelines exactly, to 0.00 points on 54 of 54 subject-runs (within-subject session hold-out, author-defined parity protocol on a MOABB-hosted dataset). Both authors caution against reading parity as replication. The reference implementations were written by the platform's own author, which the authors flag as a limit on independence, and their accuracies are not comparable with MOABB leaderboard numbers because splits and hyperparameters differ {cite:p}`Musienko2026nimbus`. A zero gap by construction shows that a pipeline is deterministic and that its reporting is internally consistent; it does not show that another group would obtain the same number. An fMRI connectivity audit outside EEG shows why the distinction matters: a headline balanced accuracy of 0.999 was reproduced exactly by re-running released code, and then fell to 0.632 once five leakage pathways were closed {cite:p}`Ubaida2026reproducible`.

Re-runs on new data from the same clinical task show a larger and less interpretable gap. Five epilepsy models reproduced from the literature fell from at least 94% accuracy on the benchmark dataset to 42%–53% on an external clinical cohort, and permitting subject overlap raised accuracy to 59%–96% against 41%–53% under strict patient separation {cite:p}`BandhuLahiri2025evaluating`. Published seizure-classification accuracies could not be replicated on local hospital data, and the model with the best metrics on public test data ranked last there with an AUROC of 0.495 {cite:p}`CarvajalDossman2025retraining`. Under strictly subject-independent evaluation, an imagined-speech reimplementation scored below the original authors' numbers, which the authors attribute to the stricter test {cite:p}`Trier2026decoding`. Standardised re-evaluation under SzCORE found notable discrepancies between originally reported and re-evaluated seizure-detection performance {cite:p}`Samanos2025benchmark`. These results are independently replicated as a pattern. They are not reproductions in the narrow sense: the data, and often the split, differ from the original, so they measure generalisation and reporting together. {ref}`sec-clinical-applications` and {ref}`sec-transfer-generalisation` discuss the clinical and cross-cohort numbers in their own right.

A related body of work re-evaluates published pipelines under a stricter split instead of re-running them as published, and it bears on reproducibility because it shows which reported numbers cannot be compared with anything. Literature accuracies for EEG schizophrenia detection had a median of 97.00% from leaky pipelines against 86.00% from leakage-free ones {cite:p}`Racz2026information`. Reproduced ADHD models yielded much lower but more reliable performance under leave-one-subject-out validation than under epoch-level validation {cite:p}`Hamouda2026re`, and an ADHD study re-evaluated under subject-wise validation reports the leakage it set out to unmask {cite:p}`Das2026unmasking`. In the AHEPA dementia dataset, validation rigour was inversely related to reported accuracy, and under subject-level validation traditional algorithms performed comparably to deep ones {cite:p}`Miltiadous2026ahepa`. Sample-based K-fold results consistently exceeded subject-based results, and non-nested leave-one-subject-out designs remained prone to leakage {cite:p}`DelPup2025role`. After correcting per-record standardisation, one group stated that its earlier accuracies could not be compared directly with the new ones {cite:p}`Girard2023enhanced`. The same pattern recurs in emotion recognition {cite:p}`Pandilova2026participant, Xu2026much`, visual decoding {cite:p}`Yu2026evd, Zhu2024crosspt`, survival prediction {cite:p}`Zhou2026preventing`, EEG-to-fMRI synthesis {cite:p}`Mehta2025eeg`, ensembles evaluated separately on two schizophrenia datasets {cite:p}`Han2026configurable` and cross-validated metrics in general {cite:p}`Gil2026subject`. Outside EEG, leakage through feature selection and repeated subjects inflated connectome-based prediction {cite:p}`Rosenblatt2024data`, and feature selection outside cross-validation inflated biomarker accuracy {cite:p}`Shim2021inflated`. In a psychiatric MRI meta-analysis, the predictive advantage of MRI over clinical variables shrank substantially once studies with apparent leakage were excluded {cite:p}`VanDeMortel2025data`. Data leakage was potentially present in more than half of 32 surveyed Alzheimer's MRI studies {cite:p}`Wen2020convolutional`, and label-dependent transformations inflated tabular ROC-AUC while label-free scaling did not {cite:p}`Sharma2026all`. Most of these are independently replicated. Their sizes and mechanisms belong to {ref}`sec-datasets-benchmarks-evaluation`; their consequence for this section is that a published number without a precise split description cannot be reproduced, because the reproducer cannot know which split to use. Publication bias makes the problem worse, because inflated or false-positive associations are the ones that get published {cite:p}`Marek2024replicability`.

:::{admonition} Evidence Conflict
:class: warning
**Does challenge performance hold on held-out data?** For crowd-sourced intracranial-EEG seizure prediction, {cite:t}`Kuhlmann2018epilepsyecosystem` report that top contest performance fell by only 6.7% on a much larger held-out dataset. For scalp-EEG seizure detection, {cite:t}`Dan2025quantifying` report a strong discrepancy between developers' self-reported performance and organiser-run hold-out evaluation in the SzCORE challenge. The conflict is resolved by method. The first measures a contest's own leaderboard against further held-out data under one organiser's scoring; the second compares developers' own reports with organiser scoring. Both support the same conclusion: numbers scored by a third party on data the developer never saw are the ones that hold.
:::

The same lesson appears in reproductions of non-decoding EEG analyses, where independent re-runs are more common. {cite:t}`Kabbara2023successful` reproduced a large ERP study across software packages; peak latencies matched, but peak amplitudes differed once a manual ICA blink-correction step was removed, a step they dropped because it introduces inter-rater variability. {cite:t}`Pernet2021bids` reproduced the qualitative face effect of an earlier study with a fully scripted BIDS workflow, at weaker amplitude (about 4 μV in the original against about 1.5 μV), and attributed the difference to preprocessing and the statistical model. {cite:t}`Briels2020reproducibility` validated the largest Alzheimer's connectivity effect in an independent cohort. {cite:t}`Jas2018reproducible` report that a fully scripted MEG/EEG group analysis, repeated by many collaborators, perhaps detected quality-control problems more often than usual. {cite:t}`Suo2026checkpoint` had a separate local implementation reconstruct their saved scores before publication. Each is a single study, and none involves deep learning; together they show that a re-run is informative mainly when the pipeline differences are documented well enough to explain the gap.


(sec-11-fm-checklist)=
## The foundation-model checklist across the field

Foundation-model claims add five items that the 2019 checklist could not anticipate:

- whether the pretrained model is compared with the same architecture trained or probed from random initialisation under the same protocol;
- whether a subject-identity confound is analysed;
- whether the split protocol of the reported numbers matches that of the baselines they are compared with;
- whether the baselines' code or weights are available;
- whether the model's weights, code and licence are released.

{ref}`sec-self-supervised-foundation-models` and {ref}`sec-transfer-generalisation` apply these items claim by claim. Here they are tallied across every work in the 2019–2026 corpus to which they were applied, one work per citation key (see {numref}`fig-sec11-fm-checklist-field-audit`).

:::{figure} ../figures/fig_sec11_fm_checklist_field_audit.png
:name: fig-sec11-fm-checklist-field-audit
:width: 100%
**Checklist items across the field.** Share of works in which each checklist item is reported, not reported or contradicted, among scored ratings; the dotted segment to the right of each bar shows works on which topical coding groups disagreed (disputed), scaled to the scored n, and the annotation gives scored n, disputed and not-applicable counts. (A) Items that apply only to pretraining claims (random-initialisation control; baseline code or weights available), for works whose title or claims carry a foundation-model or pretraining keyword, plus works where a coder's rating of reported or contradicted had been overwritten by that screen and is restored here. (B) General items (subject-identity analysis; release status; split-protocol match), shown for the 416 keyword-positive works and for all 579 works. (C) Not-reported rate by topical coding group for full-text, single-coded works (groups with at least 5 scored items; marker area proportional to n). Of the 603 plotted works, 24 reviews, surveys, bibliometric analyses, guidelines or non-EEG works were dropped, leaving 579; 39 coder ratings on 37 works were restored. No performance numbers are shown. Data: audited figure table 'fm-checklist-field-audit' (3050 item rows, 610 works). Counts are per work (610 works from 634 DOIs; 38 conflicting preprint/published ratings resolved full-text-first). 603 works plotted after excluding 1 non-EEG paper and 6 with applicability false or unknown in the evidence base. Item denominators differ: random-init control and baseline-artifact availability are scored only for works passing a title/claim keyword screen for foundation-model or pretraining claims (scored n=377 and 349); the other three items are scored for all 603 works (scored n=516-554). The keyword screen is heuristic, with roughly 5% false negatives and roughly 10% false positives on a title check (provisional). Hatched 'disputed' marks items on which topical coding groups disagreed (306 of 3015 plotted item ratings). On baseline-artifact availability, disputed ratings (69) outnumber reported (47). Ratings come from 11 topical coding groups whose not-reported rates (of scored items) range from 66% to 96%. 150 works were coded from the abstract only, and the set includes some review and bibliometric papers. 'Not reported' is therefore an upper bound on true non-reporting. Split-protocol classes are pooled within each bar (cross-subject, unclear, within-subject, pooled, multiple); 'not reported' is highest where the split protocol is itself unclear (84%). Counts quoted in the preceding sentences (scored n=377/349/516-554; disputed 69 vs reported 47; 603 works) are before ratings were restored and reviews and non-EEG works dropped; the counts plotted here are printed beside each bar.
:::

:::{dropdown} 📓 Figure code
```python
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

# ---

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

# ---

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

# ---

save_figure(fig, '../fig_sec11_fm_checklist_field_audit.png')
A.to_csv('../data/fig_sec11_fm_checklist_field_audit_panelA_counts.csv', index=False)
pd.concat([B_kw.assign(population='FM-claim works'), B_all.assign(population='all works')]).to_csv('../data/fig_sec11_fm_checklist_field_audit_panelB_counts.csv', index=False)
sup_t.to_csv('../data/fig_sec11_fm_checklist_field_audit_panelC_by_cluster.csv', index=False)
print('saved ../fig_sec11_fm_checklist_field_audit.png and panel count tables')
```
:::

The tally supports a narrower statement than a simple ranking. Among all 579 works, a subject-identity analysis was reported in 10.6% of 530 scored works, the lowest of the five items; among the 416 works with a foundation-model or pretraining claim the share was 8.9% of 369. Baseline code or weights were reported as available in 17.3% of 364 scored works with a pretraining claim, and release status in 18.9% of 512 scored works overall (21.2% of 354 among pretraining-claim works). A random-initialisation control was reported in 38.7% of 393 scored works with a pretraining claim, and split-protocol match in 40.0% of 492 (44.9% of 334 among pretraining-claim works). These shares are provisional: the pretraining-claim screen is a keyword heuristic, about 5% of its exclusions and about 10% of its inclusions were misclassified on a title check, and not-reported is an upper bound on true non-reporting. The ordering, however, is stable under the restructuring: subject-identity analyses and baseline-artefact availability are the least reported items, release status follows, and random-initialisation controls and split matching are reported in roughly two of five scored works. Random-initialisation controls are therefore not the least reported item in these counts.

Two features of the tally limit what it can show. First, the disputed band is not small. On baseline-artefact availability, 70 works were disputed against 62 reported, and on subject-identity analysis 49 against 57; for these items, which coder read a paper matters almost as much as what the paper says. Second, panel C shows that not-reported rates differ widely between topical coding groups even among full-text, single-coded works. The coding groups were organised by topic, so coder and topic effects cannot be separated. The tally is therefore a description of how often the items can be found in the papers, not an estimate of how often authors ran the corresponding analysis.

Subject identity is the item whose absence matters most, because a subject-disjoint split does not by itself remove it. {cite:t}`Lin2026identity` argue that subject-disjoint splitting is necessary but not sufficient when foundation-model features align with stable subject traits. They also point out that a prior foundation-model evaluation on the same dataset used a split in which the same subjects appear in different folds. {cite:t}`Kostas2020open` showed early that a network pretrained to classify over 1000 subjects identified novel subjects in unseen labs and hardware with well over 90% accuracy. {cite:t}`Ogg2025eeg` found near-ceiling participant identification from a BCI foundation model. {cite:t}`Tai2026pretrained` found that an attribute decoder learned on one frozen encoder transfers through a linear bridge to held-out-subject splits of every other encoder, and that no audited defence passed their privacy–utility gate. Dataset membership was perfectly linearly decodable from every encoder audited by {cite:t}`Zare2026negative`. Subject identity accounts for far more spectral EEG feature variance than session or run drift, by a factor of roughly 24 to 28 in two datasets {cite:p}`Ugail2026quantifying`. In emotion recognition, a predictor using no EEG, only each participant's label tendency, accounted for 42 to 84 percent of a pooled model's above-chance discrimination {cite:p}`Pandilova2026subject`. In open-set seizure-type detection, part of the apparent signal for held-out known classes may reflect detection of new subjects {cite:p}`Bakhtiarvand2026benchmark`. The variance-decomposition and open-set findings are independently replicated; the other findings in this paragraph are single studies. Against that background, a 10.6% reporting rate for a subject-identity analysis means that most foundation-model numbers in the corpus cannot be checked for this confound from the paper alone. The confound itself is treated in {ref}`sec-transfer-generalisation` and {ref}`sec-interpretability-validity`.

:::{margin} Provenance
**Source:** "Prior work identifies subject-disjoint splitting as a necessary protocol; we show that this protocol alone is not sufficient for clinical discovery if the model instead aligns its features with stable subject traits." {cite:p}`Lin2026identity`
**Replication:** not yet independently replicated
:::

Release and baseline availability fail in specific, checkable ways. {cite:t}`Wang2026benchmarking` selected foundation-model baselines precisely because code and checkpoints were public, and explicit licensing or release details were still not reported for them. Potential overlap between pretraining corpora and downstream evaluation sets is common across audited foundation models, and most overlapping cases lack a control run {cite:p}`Li2026corpus`. Where the same audit ran a control, it detected no accuracy advantage from corpus membership, though with a wide interval {cite:p}`Li2026corpus`; a leakage-aware ranking that excluded overlapping datasets preserved the relative order of top models in one benchmark {cite:p}`Liu2026eegb`. A review of fine motor-imagery decoding reports a foundation-model gain without stating whether the comparison used matched subject-disjoint splits, released baseline code or weights, or a licence {cite:p}`Zhang2026cross`. {cite:t}`Kuruppu2026eeg` call on developers to release data sources, splits, patient characteristics and pipeline configurations, which implies that these are currently inconsistent. CORTEG is a counter-example on several items at once. It reports a random-initialisation control, gains over the strongest task-specific decoders that are small and not statistically significant across nine subjects, and code release; its weights status is not stated {cite:p}`Yang2026corteg`.

Adaptation choices are a further item that foundation-model papers rarely report in enough detail to reproduce, and several studies show that they change conclusions. Poor head-only performance was largely a pooling artefact: replacing mean pooling with token flattening improved head-only accuracy for all tested models {cite:p}`Sirca2026accuracy`. Probing-head choice partly explained reported gaps between pretraining targets {cite:p}`Xie2026specbram`. Fixed or native channel mappings matched or beat a learned projection in 18 of 25 model-task cells, and full fine-tuning degraded some models relative to a frozen probe {cite:p}`Kokate2026eeg`. Differences between adapter designs for one model were small relative to seed variation {cite:p}`Jiang2026backbone`, and added fine-tuning modules had dataset-dependent effects whose sign varied across held-out subjects {cite:p}`Jiang2026dataset`. Paired subject-level tests found every supervised comparator ahead of every foundation-model configuration on four-class BCI IV-2a, a deficit that did not reproduce uniformly on a two-class dataset {cite:p}`Zhou2026matched`. Compact baselines matched pretrained models on speech decoding {cite:p}`Khanday2026eeg`, and foundation models were on par with supervised models on short-window tasks while gaining on long-window clinical ones {cite:p}`Kommineni2026multi`. Low-rank adaptation reduced trainable parameters without sacrificing performance once applied across several layer types {cite:p}`Lee2025large`; personal adapters carried over across sessions for some models and not others {cite:p}`Tao2026personal`; and spatial and spectral probes showed model profiles that architecture descriptions did not predict {cite:p}`Avramidis2026probing`. Under full-context retrieval evaluation, the inference rule that wins is frequently not the best once query context is reduced, so the evaluation context is itself part of the protocol {cite:p}`Xiao2026full`. Claims of best average performance against eight baselines {cite:p}`Foumani2025eeg` and of robustness to small training sets {cite:p}`Bussalb2025automatic` are protocol-specific and cannot be compared across these studies. The adapter and speech-decoding findings are independently replicated or contested; the others are single studies. Taken together, they mean that the pooling, probe, adapter, layer selection and tuning budget belong to the reported protocol of any foundation-model number.

The field has begun to treat the evidence base itself as an object of study. A registered meta-evaluation sets out to map how foundation-model evaluations differ in what they measure, which comparators they use and how they control subject, stimulus and corpus overlap and tuning-budget parity, and to derive a minimum reporting standard {cite:p}`Li2026benchmarks`. NeuroAtlas finds that model rankings and absolute performance shift substantially across datasets within one domain, so single-dataset comparisons are unreliable predictors of broader behaviour {cite:p}`Kontras2026neuroatlas`. The first is a protocol, not a result; the second is independently replicated. Both point to the same requirement as the tally: a foundation-model number is checkable only when the five items travel with it.


(sec-11-harnesses)=
## Harnesses, challenges and hidden test sets as reporting infrastructure

Checklists ask authors to report; harnesses make the report unnecessary for the items they fix. A benchmark harness specifies datasets, splits, preprocessing, metrics and statistics in code, so a number produced through it carries its protocol by construction. No study in this literature compares harnesses with checklists directly, so their relative effect on checkability has not been measured; what the previous subsections show is that harnesses fix items that checklists can only request. The harnesses themselves are described in {ref}`sec-datasets-benchmarks-evaluation`; here the question is what they do and do not fix for reproducibility.

MOABB is the longest-running case. It was designed to make BCI algorithm comparisons trustworthy by fixing evaluation and making pipelines available {cite:p}`Jayaram2018moabb`, and it is cited as a project for valid, reproducible BCI research through algorithm availability, benchmarking and open data {cite:p}`Niso2022good`. Its large-scale reproducibility study ran many pipelines over many datasets under one protocol {cite:p}`Chevallier2024largest`. MOABB is now the substrate for pseudo-online evaluation {cite:p}`Carrara2024pseudo`, for permutation-tested alignment studies {cite:p}`Junqueira2024systematic`, for per-subject pipeline analyses {cite:p}`Vasques2026average, Barbaste2025rethinking` and for parity checks of other platforms {cite:p}`Musienko2026nimbus`. Libraries extend the harness to deep pipelines: SpeechBrain-MOABB adds hyperparameter search across the pipeline {cite:p}`Borra2024speechbrain`, and a Bayesian cross-subject study released a patch exposing MOABB predictions alongside its posterior diagnostics {cite:p}`Davis2026bayesian`. MOABB does not by itself settle baseline tuning, as the Riemannian-versus-deep conflict above shows, and numbers from studies that only download data through MOABB are author-defined, not MOABB-evaluated.

Foundation-model harnesses arrived after 2024 and already show what a harness adds. Open EEG Bench evaluates foundation models across 12 pre-windowed datasets and 8 fine-tuning strategies through a single reproducible call {cite:p}`Guetschel2026open`, and its scoring is what allowed {cite:t}`Shahi2026eegdash` to separate retraining, rerun and published gaps for REVE. NeuralBench frames motor imagery, P300 and N2pc as cross-subject tasks and finds them close to dummy-level performance, which shows that the splitting strategy strongly affects apparent difficulty {cite:p}`Banville2026neuralbench`. Foundation models stand out more on its cognitive decoding tasks than on saturated classic tasks, and their margin over task-specific models trained from scratch is narrow and sensitive to dataset coverage {cite:p}`Banville2026neuralbench`. NeuroAtlas reports that rankings shift across datasets within a domain and that aggregate metrics translate only partially into clinical usability {cite:p}`Kontras2026neuroatlas`. Other benchmarks fix different parts of the protocol: OmniEEG-Bench runs ten models on 54 datasets under four protocols {cite:p}`Lu2026omnieeg`; EEG-FM-Bench, AdaBrain-Bench, Brain4FMs, EEG-Bench and EEG-FM-Audit each define their own task panels {cite:p}`Xiong2025eeg, Wu2025adabrain, Shen2026benchmark, Kastrati2025eeg, Wang2026eegc`. Within NeuroDoc, within-subject evaluation systematically outperformed cross-subject evaluation on the same released benchmark units {cite:p}`Qin2026eeg`. Benchmark numbers from these harnesses are comparable within a harness and not across harnesses, because tasks, splits, metrics and adaptation regimes differ.

:::{margin} Provenance
**Source:** "Moreover, standard benchmark tasks, i . e ., motor imagery , P300 and N2pc classification, become particularly challenging when framed as cross-subject tasks, often yielding performance close to dummy level." {cite:p}`Banville2026neuralbench`
**Replication:** not yet independently replicated
:::

Challenges with hidden test sets add independence, which a harness alone does not provide. The 2025 EEG Foundation Challenge ensured that no subject's data appears in more than one release {cite:p}`Aristimunha2025eeg`. The PNPL competition computes final rankings on an independent hold-out and requires Standard-track winners to share training code to verify that no external data were used {cite:p}`Landau2025pnpl`. The Neural Latents Benchmark withholds test data on its platform to prevent overfitting and hyperparameter hacking {cite:p}`Pei2021neural`. FALCON scores streaming, causal predictions through an evaluation server {cite:p}`Karpowicz2024few`. The ZuCo reading benchmark hides its test set behind a public leaderboard and shuffled sentence order before release to remove a block-identity shortcut {cite:p}`Hollenstein2023zuco`. A paediatric psychiatric benchmark provides true hidden data sets {cite:p}`Langer2022benchmark`. EEGEyeNet, by contrast, releases its test sets and flags this as a limitation it plans to fix {cite:p}`Kastrati2021eegeyenet`. Challenge retrospectives show what independence buys: in a passive-BCI competition, validation accuracy of the best five entrants was close to test accuracy, while 3 of 10 valid submissions performed at chance {cite:p}`Roy2022retrospective`. In the 2020 international BCI competition, organisers argued that competition data permit fairer comparison than local or limited datasets {cite:p}`Jeong2022international`.

Harnesses also have failure modes that a reproducibility audit must report. On the canonical ZuCo EEG-to-text benchmark, scores with true EEG were statistically indistinguishable from scores with random noise, so the benchmark measured language priors {cite:p}`Zhang2026eega`. FALCON may favour models that exploit implicit trial structure that would not help real control {cite:p}`Karpowicz2024few`. In a neonatal EEG-grading competition, XGBoost topped the public leaderboard but deep models generalised better on held-out validation data, and all methods declined from testing to validation {cite:p}`Magarelli2025machine`. In SzCORE, the algorithms with the highest aggregate F1 were not the most consistent across subjects {cite:p}`Dan2025quantifying`. Outside EEG, removing every leaked test image from a brain-tumour MRI benchmark barely changed balanced accuracy, so a stable leaderboard score was not evidence of an uncontaminated benchmark {cite:p}`Vangala2026scores`. These are single studies except the SzCORE and FALCON findings, which are independently replicated. They show that a harness fixes the protocol it encodes and nothing else.

Benchmark and dataset papers have become the main vehicle by which reproducible baselines enter the literature, and they differ in what they release. One group releases data, code and baselines together, so the whole evaluation can be re-run. Such releases cover SSVEP decoding, EEG denoising and artefact detection on an open corpus with patient-level splits {cite:p}`Oikonomou2016comparative, Zhang2021eegdenoisenet, Roy2019machine`. They also cover driver cognitive load, intracranial epilepsy, multi-disorder clinical EEG with patient-level splitting, TUSZ-derived seizure prediction and EEG emotion recognition under standardised protocols {cite:p}`Angkan2023multimodal, Duan2026omni, Samanta2025clinically, Mohammad2025mlspred, Yin2026pre, Liu2026eega`. A second group fixes a protocol item that earlier work left open, such as unknown-attacker testing for brainwave authentication {cite:p}`Chaurasia2024neuroidbench`, out-of-distribution sleep cohorts {cite:p}`Rossi2025sleepyland`, label-revealed online updates {cite:p}`Kozyrskiy2026benchmarking` or domain generalisation in emotion recognition {cite:p}`Li2022benchmarking`. A third group builds leakage control into the design: subject-level dementia evaluation across eight tasks and leakage-safe or factorial pipelines {cite:p}`Zaitsev2026comprehensive, Wang2026leakagea, Sonmez2026comparative`, and architecture search that keeps the held-out subject out of both search and fitting {cite:p}`Hihn2026efficient`. It also includes the official patient-disjoint TUSZ split and cross-validation that keeps trial blocks together {cite:p}`Zabihi2026transparent, Perkins2025sonic`. The first kind of release is what allows another laboratory to re-run the reported numbers without reimplementation.

A few benchmark papers report their own limits frankly. Calibration metrics fitted on the same out-of-fold predictions used to assess them may be optimistic {cite:p}`Shamsi2025alzheimer`. A public release containing only precomputed features prevents raw-signal baselines {cite:p}`Siam2026comprehensive`. Condition labels collinear with trial position undermine a dataset's control axis {cite:p}`Adeika2026large`. A single train/validation/test split was formed after six subjects were excluded {cite:p}`Avola2022analyzing`. Single-dataset benchmarks with author-defined splits remain common {cite:p}`Ergezer2026temporal`, and even a multi-dataset meta-learning library evaluates each of its two datasets separately {cite:p}`Berdyshev2024eeg`. Agent benchmarks for EEG analysis {cite:p}`Wu2026eegagentbench` and benchmarks of autonomous reproduction systems {cite:p}`Gaddipati2026mlreplicate` extend the same question to automated pipelines; in the latter, human reviewers found fabricated or unsupported claims in 59% of automatically accepted reviews. Almost all of these are single studies. A benchmark is reproducible to the extent that its splits, code and baseline weights are released with it, which is not always the case.

Dataset and software infrastructure supports the same goal one layer down. SzCORE defines an open evaluation framework for seizure detection, motivated by the lack of standardised training and evaluation protocols {cite:p}`Dan2024szcore`. EEGDash loads OpenNeuro datasets through one class with lazy repair {cite:p}`Aristimunha2026eegdash`. Open libraries now cover large-scale data assimilation {cite:p}`Kostas2020open`, self-supervised pipelines {cite:p}`DelPup2024selfeeg`, SPD networks {cite:p}`Aristimunha2026spd`, MEG/EEG CNNs {cite:p}`Arthur2025meegnet`, multimodal physiological classification with built-in statistics {cite:p}`Appriou2021biopyc`, connectivity pipelines described by shareable parameter files {cite:p}`Meunier2020neuropycon` and inverse solvers {cite:p}`Hecker2026invertmeeg`. Overviews frame open-source software and BIDS tooling as the practical basis for reproducible EEG analysis {cite:p}`Medani2026open`, and the MNE group study showed what fully scripted analysis exposes {cite:p}`Jas2018reproducible`. ZarrFM proposes a canonical storage layer for foundation-model pretraining whose concurrency tests showed readers seeing complete tables and a repair function that restored conformance without changing event counts {cite:p}`Chintapalli2026zarrfm`; no decoding model was evaluated with it. Metadata formats aim to make the evaluation itself machine-readable: given only Croissant Tasks files, an agent reproduced metric implementations with 97.1% success against 90% from full papers {cite:p}`Benjelloun2026croissant`. Each of these tools is described in a single paper; their value for reproducibility is that they turn reporting items into executable defaults.


(sec-11-reporting-standards)=
## Reporting standards, preregistration and documentation

Reporting checklists have multiplied since 2019, and their record is uneven. REFORMS sets field-agnostic standards for machine-learning-based science {cite:p}`Kapoor2023reforms`. NERVE-ML addresses neural engineering, motivated by surveys showing that many clinical EEG deep-learning papers split training and test data incorrectly and that skipping cross-validation yields near-perfect, dramatically incorrect performance {cite:p}`Carlson2025nerve`. COBIDAS MEEG predates the period and was prompted by the replication crisis in psychology {cite:p}`Pernet2018best`. EEG CONNECT proposes a reporting checklist for EEG connectivity but has had no Delphi process, consensus procedure or independent pilot, so its authors present it as preliminary {cite:p}`Kuroda2026eeg`. ARTEM-IS offers structured ERP reporting, noting that systematic reviews found no immediate effect of an earlier ERP checklist on how methods were documented {cite:p}`Soskic2025artem`. A peer-review-inspired guide for epilepsy neurotechnology found that reviewer comments targeted methods most often (37%) {cite:p}`Viana2025report`. Recent reviews derive minimum checklists for EEG-based Alzheimer's detection {cite:p}`Wang2026acquisition` and recommend robustness metrics beyond accuracy for motor-imagery feature extraction {cite:p}`McCulloch2026proposed`. Each guideline is a single proposal, and the evaluations of an earlier ERP checklist cited by {cite:t}`Soskic2025artem` found no immediate effect on methods documentation.

Documentation artefacts attached to models are the checklist's executable counterpart. {cite:t}`Kinahan2024achieving` identify flawed data analysis as a prevalent source of irreproducible results and exaggerated claims, propose a framework against data leakage, data scarcity and flawed model selection, and introduce an EEG ML Model Card as a standard documentation tool. DREAMS generates structured model cards automatically from a training configuration and records dataset imbalance and memory limits in them {cite:p}`Khadka2025dreams`. {cite:t}`Suo2026checkpoint` propose three reporting items for checkpoint selection: the data used to select the checkpoint, the candidate epochs with a separate scoring comparison, and the unit of prediction and aggregation. Their analysis showed that increasing candidate checkpoints raised selection-pool accuracy while cross-scored accuracy changed little. Brain-to-text work recommends that dataset releases include the train, validation and test division {cite:p}`Yin2025rethinking`. A BCI review recommends that cross-subject studies report participant-level performance alongside pooled accuracy {cite:p}`Peksa2026dataset`, and an ESANN tutorial asks that, where code cannot be shared, every parameter and its selection procedure be described {cite:p}`Riascos2024machine`. For neonatal seizure detection, AUC is the most commonly reported metric despite its known limitations, and the authors of an evaluation framework released their code for reproducible comparison {cite:p}`Kljajic2026honest`. Outside EEG, a proposal for NeurIPS would require a claim inventory and tiered disclosure for frontier safety claims, modelled on existing reporting standards {cite:p}`Vishwarupe2026neurips`. Most of these are single proposals without a test of uptake.

Preregistration and locked protocols address a problem that release alone cannot: analytic flexibility before the result is known. {cite:t}`Soskic2025artem` cite a demonstration in which varying eight N400 processing steps produced 864 possible pipelines, with effects that fluctuated across 14 chosen ones; {cite:t}`Robbins2020sensitive` argue that a diversity of analysis paths may be more reproducible than a single gold standard. {cite:t}`Islam2026eeg` preregistered their neonatal-seizure study before any training beyond timing pilots. {cite:t}`Chen2026scalp` evaluated a paediatric seizure-warning method under a written, locked protocol and found it no better than chance: 44% of seizures detected at 0.48 false alarms per hour against 51% for a random predictor (p = 0.86). A re-designed scheme was frozen, hash-verified and deposited before unblinding, and on two validation cohorts it detected 19% of 101 seizures at 0.60 false alarms per hour against 26% chance (p = 0.96; cross-subject, author-defined). {cite:t}`Amini2026eeg` fixed model parameters, participant rosters, comparison rules and code before held-out evaluation. They also state that their stage-conditioned analyses were specified after initial results and are descriptive. #EEGManyLabs plans multi-lab replications of influential EEG experiments with samples powered to detect half the original effect size {cite:p}`Pavlov2021eegmanylabs`. The locked-protocol studies are single studies; their value is that a negative result reported under a locked protocol is itself reproducible.

The same papers show the limits of openness when data cannot be shared. Raw infant EEG with identifiable information could not be released, so the raw-to-BIDS conversion step remains unreproducible even though code and example data are public {cite:p}`Meyer2021enhancing`. Licence restrictions kept the SEED datasets out of one reproducibility package {cite:p}`Suo2026checkpoint`, and consent for foundation-model training data is undocumented {cite:p}`Feldick2026training`. Synthetic data are not a way round this, because generated signals can still leak identity- or health-related information if the generator memorises its training data {cite:p}`Wang2026synthetic`. Brain-age benchmarking illustrates the cost: comparisons between machine-learning strategies are difficult because most models were developed and validated in one context with dataset-specific code {cite:p}`Engemann2022reusable`. These observations are single studies, but they mark the boundary of what release norms can achieve without shared hold-out infrastructure.

Computational environments and measurement choices are a quieter source of irreproducibility. A source-connectomics pipeline requires a specific operating system, software versions and hardware to process a case {cite:p}`ArecesGonzalez2024ciftistorm`. A deep-learning group described running TUH experiments on a scheduled GPU cluster with TensorFlow as its core library, in a paper on issues in the reproducibility of deep-learning results {cite:p}`JeanPaul2019issues`. In MEG, the reliability of graph measures was best or equal at full density for most parameters, and it did not differ significantly between two thresholding methods across 20–100% density {cite:p}`Pourmotabbed2022reproducibility`. Not every analytic choice changes reliability, therefore; MEG fingerprinting, by contrast, depended on the connectivity measure, band and leakage correction {cite:p}`Sareen2021exploring`. Brain-age models varied in accuracy with scanner type, with code public but part of the data available only on request {cite:p}`Jirsaraie2022benchmarking`. A metrological review of motor-imagery classification could not assess reproducibility at all because experimental protocols were not standardised {cite:p}`Arpaia2022successfully`. These are single studies, several outside EEG decoding, and they extend the release list to containers, versions and measurement settings.

Taken together, the 2019 checklist reads differently in 2026. Code release, the item most often counted, is coded in a larger share of recent records than of baseline papers, a difference that is consistent with a rise but does not measure one, and it still describes a minority of papers. Code without weights, seeds, splits or a licence does not let another group reproduce a number. Statistical testing and seed dispersion are reported in a number of recent studies, though their prevalence has not been counted, and applying them removes many apparent winners. Baseline availability and subject-identity analyses are the least reported items for foundation-model claims, and random-initialisation controls are reported in about two of five scored pretraining works. In the EEG re-runs of {ref}`sec-11-reruns`, independent re-runs landed below published values, and the gap can be decomposed only where weights, trainer and harness are all released. Shared harnesses, hidden-test challenges and dataset platforms encode the protocol in code, which no checklist can do; whether they have improved checkability more than reporting policies has not been measured. {ref}`sec-conclusion-recommendations` turns this audit into recommendations: which release and reporting items the community infrastructure should make defaults, and which numbers in this review should be read as provisional until they are.
