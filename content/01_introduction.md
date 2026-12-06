(sec-intro-baseline-to-foundation-models)=
# Introduction: from the 2019 systematic review to EEG foundation models

In 2019, {cite:t}`Roy2019deep` published a systematic review of 154 papers that had applied deep learning to electroencephalography (EEG) between 2010 and 2018. The review came with a public data-item table that codes those papers in 156 rows across the decisions an EEG deep-learning study has to make. Most of the work it described trained a task-specific network with supervision, on a single dataset that was often private, and evaluated it with a protocol chosen by the authors. The infrastructure that later changed this was only beginning to exist. A hospital-scale clinical archive had been released {cite:p}`Harati2014tuh`, end-to-end convolutional networks had been shown to match filter-bank baselines on raw signals {cite:p}`Schirrmeister2017deepa`, and an open harness for benchmarking brain-computer interface (BCI) decoders across many datasets had just appeared {cite:p}`Jayaram2018moabb`. Seven years later the field looks different. Its most visible products are EEG foundation models, pretrained on tens of thousands of hours of recordings and fine-tuned on many tasks {cite:p}`ElOuahidi2025reve, Pan2026labram, Chen2025uni`.

This review measures the change between those two points. Its argument is that the largest change since 2018 is not in architectures but in what an evaluation number means. The field moved from supervised networks on private or single datasets to pretrained models evaluated on shared corpora. Over the same period, the split protocol, the controls and the release practice became the variables that decide whether a reported gain is real {cite:p}`Brookshire2024data, Liu2026eegb, Banville2026neuralbench, Lin2026identity`. The rest of this section first sets out the baseline and the growth of the literature. It then traces the arc from self-supervised pretext tasks to foundation models and explains why evaluation, more than any other dimension, now has to be read before any number can be.

(sec-intro-baseline)=
## The 2019 baseline as a measured reference

The value of the 2019 review as a baseline is that its coding can be counted. In its separately released data-items table (the counts are not given in the article text), the data were public in 84 rows, private in 65, both in 6 and available on request in 1 {cite:p}`Roy2019deep`. Convolutional networks accounted for 63 of the 156 rows, autoencoders for 20 and recurrent networks for 20. Training was standard supervised training in 71 rows, some form of pre-training in 39, and not stated in 40. On evaluation, 97 rows trained across subjects, 40 within subjects, 13 both and 6 did not say, and 65 rows used no cross-validation at all. Code was available for 20 of the 156 rows. For statistical analysis of performance, the same released table codes 125 of 156 rows 'No', 27 naming a test and a further 4 blank or not mentioned, while the article text reports that 19.9% of the selected studies used statistical tests {cite:p}`Roy2019deep`. Those counts define the starting point against which every section of this review reports change.

The same baseline already contained the evaluation problem that dominates the later literature. A re-reading of the anchor review found that only 23 of its 108 cross-participant models used a partitioning scheme that kept test participants out of training {cite:p}`Kamrud2021effects`. In the same study, error rates under proper evaluation were between 35% and 3900% higher than under improper evaluation of the same models (pooled against cross-subject; author-defined) {cite:p}`Kamrud2021effects`. Pre-2019 BCI evaluation was also concentrated on a handful of competition datasets, which together held fewer than 50 subjects {cite:p}`Jayaram2018moabb`. Reported gains could therefore rarely be tested across datasets. Feature selection performed outside the cross-validation loop added about ten points of accuracy on clinical data (split unclear; author-defined) {cite:p}`Shim2021inflated`, and shuffling windows before splitting inflates workload decoding in the same way {cite:p}`Kingphai2025mental`. These are the conditions under which the 2010–2018 numbers were produced, and they matter for every comparison that follows.

:::{margin} Provenance
**Source:** "In a recent literature review of deep learning-based EEG models [...], only 23 out of 108 cross-participant models utilized some method of proper dataset partitioning to ensure the model was tested with a participant that was not used for training." {cite:p}`Kamrud2021effects` (main text), referring to {cite:t}`Roy2019deep`
:::

(sec-intro-seven-dimensions)=
## Seven dimensions as the measuring frame

The data items of the 2019 review group naturally into seven dimensions, and this review reports change since 2018 on each of them:

- application domain
- data and preprocessing
- input representation
- architecture
- training procedure
- evaluation and baselines
- reproducibility

{numref}`fig-sec1-seven-dimension-change-map` lays out the baseline count for each dimension next to the change that the owning section of this review describes. The baseline column is a count; the change column is a narrative synthesis of the evidence in the owning section, and the two cannot be read as a before-and-after measurement.

:::{figure} ../figures/fig_sec1_seven_dimension_change_map.png
:name: fig-sec1-seven-dimension-change-map
:width: 100%
**Seven dimensions, one baseline.** For each of the seven anchor data-item dimensions (rows), the 2010–2018 baseline count from the data-item coding in the released data-items table of {cite:t}`Roy2019deep` (156 coded rows), the coverage of the categories listed, a narrative summary of the change since 2018 and the sections of this review that report it. The shaded row marks the dimension this review judges to have changed most. Rendered as a table: no shared axis and no percentages across rows. Data: 7 rows; no rows excluded. Baseline counts (2010-2018) come from a single coded corpus of 156 papers; category lists are partial or multi-label in the domain, input-representation and architecture rows, so counts do not sum to 156 there. The 'what changed' column is a qualitative synthesis, not a measured post-2018 count; no quantitative before/after contrast is implied. 'Pre-training' in the 2010-2018 coding and 'Inter/Intra' subject categories follow the original coding scheme and are not equivalent to the self-supervised pretraining and split-protocol classes used elsewhere in this review.
:::

:::{dropdown} 📓 Figure code
```python
import sys, textwrap
import pandas as pd
import matplotlib.pyplot as plt
sys.path.insert(0, '.')
from shared_style import COLORS, apply_style, save_figure
apply_style()
df = pd.read_csv('../data/fig_sec1_seven_dimension_change_map_data.csv')
print('rows loaded:', len(df), '| rows after exclusions: ', len(df), '(no exclusions)')

# ---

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

# ---

save_figure(fig, '../fig_sec1_seven_dimension_change_map.png')
print('saved ../fig_sec1_seven_dimension_change_map.png')
```
:::

On most dimensions the change was one of form more than of measured effect. Input representations gained patch tokenisation and channel-agnostic embeddings, but their controlled effects are small next to split-protocol premiums, as {ref}`sec-input-representations-preprocessing` and {numref}`fig-sec3-preprocessing-reporting-then-now` show. The architecture mix diversified into transformers, graph networks and state-space models, as {numref}`fig-sec4-architecture-mix-then-now` shows, yet matched comparisons keep finding small or no differences between families. Under MOABB, compact and deep convolutional networks differed significantly from Riemannian decoders in only 4 of 30 within-session, cross-session and cross-subject comparisons (multiple; MOABB) {cite:p}`Eder2024benchmarking`, as {ref}`sec-supervised-architectures` reports. The largest open BCI reproducibility benchmark found Riemannian decoders ahead of deep networks across motor imagery, P300 and steady-state visual evoked potential (SSVEP) datasets (within-subject; MOABB), a result disputed by a second MOABB benchmark {cite:p}`Chevallier2024largest`. On a four-cohort brain-age benchmark, the best classical and deep models both relied on spatially aware representations (split unclear; author-defined) {cite:p}`Engemann2022reusable`. Model rankings also turned on the input representation in a four-architecture benchmark {cite:p}`Avola2022analyzing`.

The training dimension changed more, because self-supervised pretraining at scale replaced the layer-wise pre-training coded in 2018, a change traced in {ref}`sec-self-supervised-foundation-models`. Even there, the decisive question turned out to be an evaluation question: does the gain survive an architecture-matched random-initialisation control under the same split? Evaluation and baselines is the dimension on which all the others now depend. A reported gain from a new representation, block or pretraining objective is interpretable only once its split protocol and evaluation protocol are known {cite:p}`Brookshire2024data, Aggul2026window, Lahiri2026prism, Kontras2026neuroatlas`. That is the sense in which this review calls it the dimension that changed most.

(sec-intro-forward-literature)=
## How the literature grew after 2019

The literature that cites the 2019 review {cite:p}`Roy2019deep` is much larger than the corpus it reviewed. After screening, the works citing it grew from 23 papers in 2019 to 321 in 2025, with small dips from 2021 to 2022 (180 to 175) and from 2023 to 2024 (185 to 180); 2026 is a partial year. Panel A of {numref}`fig-sec1-forward-corpus-growth-venue` shows the series. These counts describe citations to one review and not the output of the whole field. They also come from a different corpus construction from the 2010–2018 counts, so the two eras are drawn side by side and never turned into a growth rate. The venue mix of the forward corpus is shown within its own era (panel B). Because the baseline venue coding used different instruments, this review does not state a shift in venue shares between eras.

:::{figure} ../figures/fig_sec1_forward_corpus_growth_venue.png
:name: fig-sec1-forward-corpus-growth-venue
:width: 100%
**Growth of the citing literature.** (A) Papers per year in the 2010–2018 baseline corpus of the 2019 review (squares) and in the screened 2019–2026 corpus of works citing that review (circles), with all 2019–2026 records before screening as dashed outlines; a dotted rule separates the two corpus constructions. (B) Venue-bucket shares per year within the 2019–2026 corpus only, with n per year. (C) Era totals under the venue-bucket rule, side by side and not differenced, and the baseline-only human-coded items for type of paper and preprint-first. Data: 95 rows; panels A and B exclude the baseline row dated 2019 and three forward rows dated 2013 or undated, while the era totals in panel C keep all venue-mix rows (155 and 1647), on which the venue shares below are computed. These counts describe the corpus of works citing the 2019 review; the 2019–2026 record corpus coded in the body sections (1863 to 1948 records, depending on the coded item and exclusions) is a different, larger set, and the Methods section describes how the two relate. Baseline 2010-2018 counts are the human-curated {cite:t}`Roy2019deep` DL-EEG corpus (154 papers in the published abstract and 156 in its body; 155 of these are matched to the year and venue records plotted here); 2019-2026 counts come from a database search with automated screening (1647 included of 1938 retrieved). The change between eras reflects both field growth and a change in corpus construction and must not be read as a growth rate. The baseline corpus's 3 papers dated 2019 overlap the forward-era 2019 bar; forward rows dated 2013 or undated are retrieval artefacts; 2026 may be a partial year. Venue shares are comparable across eras only for the OpenAlex venue-bucket rule; the baseline 'Preprint' (27.6%) and 'preprint-first' (45.5%) figures use different definitions from the bucket rule (18.7%). 'Other' venues are 73.5% (baseline) and 84.8% (forward) of papers.
:::

:::{dropdown} 📓 Figure code
```python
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

# ---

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

# ---

save_figure(fig, '../fig_sec1_forward_corpus_growth_venue.png')
print('saved ../fig_sec1_forward_corpus_growth_venue.png')
```
:::

What grew was not only the volume but the range of problems. Decoding moved into domains that the 2010–2018 coding barely contained. Contrastive alignment of non-invasive recordings to self-supervised speech representations identifies perceived speech segments far above chance, with the best results from MEG {cite:p}`Defossez2023decoding`. Reading-task benchmarks were built because within-subject models scored high while cross-subject models scored low {cite:p}`Hollenstein2023zuco`, and tri-modal EEG, image and text alignment now targets zero-shot visual decoding {cite:p}`Chen2026mindalign`. The broadening has also produced disagreement over what has been achieved. A review of inner-speech decoding concludes that small vocabularies under controlled conditions can yield reasonable accuracy {cite:p}`Almufareh2025inner`, whereas a cross-dataset re-analysis finds within-category discrimination at or near chance {cite:p}`Dyck2026limits`. Eleven vision-language models asked signal-grounded EEG questions scored a mean of 33.88%, and none exceeded half the available score (split not applicable; EEGProbe benchmark) {cite:p}`Zhu2026eegprobe`. Clinical and mental-state screening widened as well, with an open annotated corpus from a non-Western population released to test whether pathology decoders generalise beyond one hospital archive {cite:p}`Khan2022nmt`. The application sections take up these domains: clinical work in {ref}`sec-clinical-applications`, BCIs in {ref}`sec-brain-computer-interfaces` and mental-state monitoring in {ref}`sec-cognitive-affective-monitoring`.

(sec-intro-foundation-models)=
## From pretext tasks to foundation models

The training dimension changed through a short lineage. Self-supervised pretext tasks on unlabelled sleep and clinical EEG came first. Their features outperformed a randomly initialised network and an autoencoder for sleep staging when labels were few {cite:p}`Banville2019self`. Linear classifiers on such features then matched or beat purely supervised networks in low-to-medium labelled-data regimes and stayed competitive when all labels were available {cite:p}`Banville2021uncovering` [random-init control: reported · subject-identity confound: not reported · split-protocol match: reported · baseline code/weights: not reported · release: not reported]. That result is independently replicated, and its authors attributed the field's modest supervised gains to the scarcity of labels in EEG research. Transformer pretraining followed. BENDR used recordings of over 10,000 people, approximately 1.5 TB of EEG before preprocessing {cite:p}`Kostas2021bendr`. A GPT-style model pretrained on the same archive improved low-data motor-imagery classification over an identical model trained from scratch {cite:p}`Cui2024neuro` [random-init control: reported · subject-identity confound: not reported · split-protocol match: contradicted · baseline code/weights: not reported · release: not reported], and channel-wise tokenisation left models less affected by missing channels than the compared baselines {cite:p}`Yang2023biot`.

:::{margin} Provenance
**Source:** "All SSL tasks systematically outperformed or equaled other approaches in low-to-medium labeled data regimes and remained competitive in a high labeled data regime." {cite:p}`Banville2021uncovering` (main text)
**Replication:** independently replicated
:::

Scale came next, and it came fast. LaBraM pretrained on about 2,500 hours of heterogeneous EEG and scaled to 369M parameters {cite:p}`Jiang2024large`. REVE pretrained on over 60,000 hours from 92 datasets and 25,000 subjects {cite:p}`ElOuahidi2025reve`. Encoders of up to 1.97B parameters were trained on up to 79,910 hours, with fitted fine-tuning performance peaking at finite data volumes {cite:p}`Pan2026labram`. Supervised decoding shows a related dependence on data: in supervised image decoding, performance rose log-linearly with recording hours per subject, with slopes of 0.045 for EEG and 0.064 for MEG (split unclear; author-defined) {cite:p}`Banville2025scaling`. Alongside scale came new tokenisers, latent-prediction objectives and topology-agnostic encoders {cite:p}`Wang2024eegpt, Wang2024cbramod, Doner2025luna, Chen2025uni`. In this review, an EEG foundation model is a model pretrained on large multi-dataset EEG corpora with a self-supervised or distillation objective and adapted to several downstream tasks. {ref}`sec-self-supervised-foundation-models` follows this lineage model by model, with a per-claim table of controls in {numref}`tbl-sec5-fm-claims`.

The headline claims of this wave are made under author-defined protocols, and on shared benchmarks they sit close together. CBraMod reported a balanced accuracy of 0.8289 on the TUH Abnormal corpus (TUAB) with 4.0M parameters, against 0.8258 for a 369M-parameter model (multiple splits; author-defined) {cite:p}`Wang2024cbramod` [random-init control: reported · subject-identity confound: not reported · split-protocol match: reported · baseline code/weights: not reported · release: reported]. LUNA reported 81.57% on the same corpus with far fewer operations (official TUAB train-test split) {cite:p}`Doner2025luna` [random-init control: not reported · subject-identity confound: contradicted · split-protocol match: contradicted · baseline code/weights: not reported · release: reported]. Before foundation models, supervised feature-based and end-to-end decoders already fell within a narrow 81–86% accuracy band on TUAB, which the authors attributed to imperfect inter-rater labels (split unclear; author-defined) {cite:p}`Gemein2020machine`. That band uses accuracy and not balanced accuracy, so it cannot be compared directly with the foundation-model numbers. Even so, the band shows how little room the benchmark leaves for a pretraining gain to appear. Small models land in the same place: a 1.46M-parameter encoder matched LUNA-Base and CBraMod under a unified frozen-transfer protocol on TUAB {cite:p}`Peng2026lightweight`, and a 3.8M-parameter sleep-pretrained model matched or exceeded much larger foundation models on TUAB balanced accuracy {cite:p}`LehnSchioler2026pretraining`. {ref}`sec-self-supervised-foundation-models` reports this band and the split and adaptation effects of comparable or larger size measured elsewhere.

Independent re-benchmarks have narrowed the claimed margins. A unified re-benchmark found that current foundation models do not consistently or significantly outperform competitive specialist models trained from scratch (multiple; author-defined) {cite:p}`Liu2026eegb`. A benchmark covering many tasks found the foundation-model advantage task-dependent, absent for evoked-response and clinical downstream tasks (multiple; NeuralBench) {cite:p}`Banville2026neuralbench` [random-init control: reported · subject-identity confound: not reported · split-protocol match: reported · baseline code/weights: not reported · release: reported]. On speech decoding, neither of two pretrained models beat a compact EEGNet under a unified fine-tuning protocol (cross-subject; author-defined) {cite:p}`Khanday2026eeg` [random-init control: reported · subject-identity confound: not reported · split-protocol match: reported · baseline code/weights: not reported · release: not reported]. A review notes that on two clinical tasks (IIIC, TUEV) both the untrained and the pretrained BIOT outperformed all supervised baselines {cite:p}`Kuruppu2026eeg`. On those tasks, the gain over baselines therefore cannot be assigned to pretraining from that comparison alone. Of these, the first is independently replicated, the third is contested, and the second is a single, unreplicated study.

:::{margin} Provenance
**Source:** "This provides statistical support for our observation that current EEG FMs do not consistently and significantly outperform competitive specialist models trained from scratch, and that specialist architectures remain highly competitive under the present data regimes and evaluation scenarios." {cite:p}`Liu2026eegb` (main text)
**Replication:** independently replicated
:::

:::{margin} Provenance
**Source:** "While foundation models often outperform task-specific models, this is not the case across all tasks, e . g . in evoked responses and clinical downstream tasks." {cite:p}`Banville2026neuralbench` (main text)
**Replication:** single study, unreplicated
:::

:::{admonition} Evidence Conflict
:class: warning
**Do foundation models deliver general gains over specialists?** The criss-cross transformer reports the highest TUAB balanced accuracy among the models it compares, with far fewer parameters than the largest competitor {cite:p}`Wang2024cbramod`. An independent re-benchmark finds that specialist models trained from scratch remain competitive across many tasks, that linear probing is frequently insufficient, and that larger foundation models do not necessarily generalise better {cite:p}`Liu2026eegb`. The disagreement is partly about protocol: self-selected downstream suites with full fine-tuning on one side, leave-one-subject-out and linear-probing scenarios on the other. Status: open. A unified benchmark across many tasks adds that foundation models only marginally outperform task-specific models once evaluation is standardised {cite:p}`Banville2026neuralbench`, which leaves the self-reported lead {cite:p}`Wang2024cbramod` unresolved under shared protocols; that second contrast is open as well. {ref}`sec-self-supervised-foundation-models` presents both in full.
:::

:::{admonition} Evidence Conflict
:class: warning
**Specialist from scratch or pretrained foundation model?** A convolution-first architecture trained from scratch on individual datasets outperforms previous single-task models and, for many tasks, surpasses large pretrained EEG foundation models {cite:p}`Mahuas2026cocot`. A clinical benchmark likewise finds simpler models often competitive, particularly under clinical distribution shifts {cite:p}`Kastrati2025eeg`. Against them, a large benchmark reports that pretrained EEG foundation models outperform strong supervised baselines on most evaluated tasks and transfer better than supervised training from scratch {cite:p}`Chen2026benchmarking`. A dual-domain model reports consistently outperforming task-specific methods and other foundation models even without fine-tuning {cite:p}`Chen2025uni`. The sides use different benchmarks and protocols, and no numeric margin can be quoted across them. Status: unresolved. {ref}`sec-supervised-architectures` and {ref}`sec-self-supervised-foundation-models` take the two sides in turn.
:::

:::{admonition} Evidence Conflict
:class: warning
**Does scaling pay off?** One benchmark reports that current EEG foundation models do not show a consistent positive relationship between model size and downstream performance {cite:p}`Chen2026benchmarking`. A ten-model benchmark on 54 datasets reports that both the number of pretraining datasets and model size are significantly associated with better average ranks {cite:p}`Lu2026omnieeg`. The two use different harnesses, model sets and ranking measures. Status: unresolved. {ref}`sec-self-supervised-foundation-models` records the related conflict on returns to additional data {cite:p}`DeOliveira2026scaling, Zhang2025multi`.
:::

The 2021 pretext-task result and the 2026 speech-decoding benchmark are best read as a contrast between task families, not as a conflict. Small-scale self-supervision helped sleep staging and pathology detection at low label counts {cite:p}`Banville2021uncovering`, whereas large pretrained encoders gave no consistent advantage on speech {cite:p}`Khanday2026eeg`.

What would settle these disputes is a set of controls, and they are reported unevenly. This review applies a five-point checklist to every foundation-model claim:

- an architecture-matched random-initialisation control under the same protocol
- an analysis of the subject-identity confound
- a split protocol matched between the model and its baselines
- available code or weights for the baselines
- release of the model's own code, weights or licence

In a five-point audit of 72 foundation-model papers coded in two passes, subject-identity analyses were reported in 17 of 35 and 14 of 37 papers, and random-initialisation controls in 21 of 35 and 21 of 37, as reported in {ref}`sec-self-supervised-foundation-models`. Across the wider corpus, a subject-identity analysis was reported in 10.6% of 530 scored works, and random-initialisation controls in about two of five scored pretraining works, as reported in {ref}`sec-reproducibility-reporting`. Among the 22 studies in the pretraining table of {ref}`sec-clinical-applications`, 12 report a random-init control. The denominators and the instruments differ, so these rates describe their own samples and are not pooled into a field rate. Where controlled comparisons exist, their signs disagree. Some, including a model paper's own architecture-matched control, favour pretraining {cite:p}`Chen2026benchmarking, Chen2026sleepxa`, and others find negative effects on out-of-corpus cohorts or frozen probes {cite:p}`Jeon2026controlled, Zare2026negative`; {ref}`sec-self-supervised-foundation-models` gives their checklist ratings.

The identity item deserves separate mention, because a subject-disjoint split does not dispose of it. A diagnostic audit of three foundation models across four resting-state cohorts found that subject identity dominates frozen features and that fine-tuning amplifies subject geometry in every model-cohort pair {cite:p}`Lin2026identity` [random-init control: reported · subject-identity confound: contradicted · split-protocol match: contradicted · baseline code/weights: not reported · release: not reported]. Linear probes on released foundation-model embeddings decode the subject better than the task label on standard BCI datasets (multiple; author-defined) {cite:p}`Kommineni2026aperiodic`. A related leak is not about identity: a spectral-attribute decoder learned on one frozen encoder transfers through a linear bridge to held-out-subject splits of every other encoder tested, a privacy leak and not an identity-recovery result {cite:p}`Tai2026pretrained`. Embedding neighbourhoods are organised by subject rather than by task state {cite:p}`Madapura2026quantifying`. {ref}`sec-transfer-generalisation` takes up what this means for transfer claims.

(sec-intro-evaluation)=
## Evaluation is the dimension that changed most

Shared evaluation infrastructure now exists where in 2018 it barely did. MOABB fixed datasets, decoding methods and metrics for BCI {cite:p}`Jayaram2018moabb`, although its within-session protocol measures generalisation only to unseen trials of the same session {cite:p}`Vasques2026subject`. A standardised deep-learning toolkit reports average accuracy improvements over MOABB and braindecode reference implementations, which it attributes to hyperparameter search across the whole decoding chain (multiple; MOABB) {cite:p}`Borra2024speechbrain`. Foundation-model benchmarks followed. Open EEG Bench evaluates foundation models across many pre-windowed datasets and fine-tuning strategies in one reproducible call {cite:p}`Guetschel2026open`. NeuroAtlas uses frozen linear probing under subject-disjoint folds and finds that metric choice alone reorders models {cite:p}`Kontras2026neuroatlas`. NeuralBench chooses a split per task {cite:p}`Banville2026neuralbench`. Harness design is itself a variable: two standardised foundation-model benchmarks produced ranking reversals of up to 24 percentage points on identical datasets, traceable to six methodological differences including train/validation split construction (multiple; EEG-Bench against EEG-FM-Bench) {cite:p}`Lahiri2026prism`. These protocols are not interchangeable, and numbers from them are never placed on one axis in this review.

Challenges made the distinction between returning and new participants explicit. In the 2021 BEETL competition, no-transfer baselines scored 57.6% and 49.9% on its cross-subject sleep and cross-dataset motor-imagery tasks, and the winning entries reached 65.55% and 76.33% (cross-subject; BEETL 2021) {cite:p}`Wei2022beetl`. The winning team attributed most of its gain to statistical alignment rather than to architecture {cite:p}`Bakas2022team`. The 2025 EEG Foundation Challenge built its releases so that no subject appears in more than one partition (cross-subject; EEG Foundation Challenge 2025) {cite:p}`Aristimunha2025eeg`. The 2026 EEG/EMG Foundation Challenge draws on a multi-session dataset, described in {ref}`sec-02-challenges`. A multi-year MEG speech-decoding competition reports its winning results on within-subject tasks and restructures its next edition {cite:p}`Mantegna2026pnpl`. In each case the organisers, not the authors, decide which subjects are unseen. {ref}`sec-datasets-benchmarks-evaluation` treats these benchmarks and challenges in detail.

The strongest evidence that evaluation changed what numbers mean comes from papers that report the same model under two splits. {numref}`fig-sec1-paired-split-protocol-inflation` collects such within-paper pairs. In a re-implementation of published convolutional architectures for Alzheimer's classification, accuracy fell from 99.8% under segment-based holdout to 53.0% under subject-based holdout, with a 95% interval that included chance (pooled against cross-subject; author-defined) {cite:p}`Brookshire2024data`. On a paediatric seizure corpus, window-level sensitivity and specificity of 0.96 and 1.00 fell to 0.77 and 0.90 at subject level (pooled against cross-subject; author-defined) {cite:p}`Gil2026subject`. A seizure-type benchmark reported weighted-F1 of 0.901 under seizure-wise and 0.561 under patient-wise cross-validation, although corpus version, model and fold count also changed between the two (pooled against cross-subject; author-defined) {cite:p}`Roy2020seizure`. A pooled-split balanced accuracy of 0.9047, quoted from prior work, did not reproduce under subject-disjoint cross-validation on the same dataset; the gap was about 45 points (pooled against cross-subject; author-defined) {cite:p}`Lin2026identity`, as {ref}`sec-transfer-generalisation` reports.

:::{margin} Provenance
**Source:** "When we used subject-based holdout, ensuring that individual subjects' data did not appear in both the training and test sets, test accuracy dropped to 53.0% [43.1-64.8%], with 95% confidence intervals that included chance performance of 50%." {cite:p}`Brookshire2024data` (main text)
:::

:::{figure} ../figures/fig_sec1_paired_split_protocol_inflation.png
:name: fig-sec1-paired-split-protocol-inflation
:width: 100%
**Same data, two splits.** Within-paper pairs of reported performance under a permissive split and a subject-disjoint split. (A) Pooled, epoch, segment or window-level splits against subject-disjoint splits on the same data {cite:p}`Brookshire2024data, Masry2026montage, Gil2026subject, Roy2020seizure, Lin2026identity`. (B) Within-subject against cross-subject evaluation on the same data {cite:p}`Duarte2026disentangling, Li2026leakage`. (C) Cross-study means by validity tier from one scoping review, shown as a table {cite:p}`Miltiadous2026ahepa`. Colour gives the split protocol; every row uses an author-defined evaluation protocol (hollow circles); bars give a reported range or 95% CI; black ticks give chance where it is defined. Values are proportions on each paper's own metric. * value reported in the paper's abstract. Data: 17 plotted arms from 7 papers and 2 table rows; three further within-paper contrasts in the source table are not shown because they are not cited elsewhere in this review. Each pair is a within-paper contrast between split protocols, except one pair whose pooled-split peak is quoted from prior work and set against an in-paper range over models (see the note on the quoted value below). † marks values from a preprint version. Values are on each paper's own metric (weighted-F1 for {cite:t}`Roy2020seizure`, balanced accuracy for {cite:t}`Lin2026identity`, sensitivity/specificity for {cite:t}`Gil2026subject`, accuracy elsewhere) and are not pooled or averaged across papers. Chance level differs by task: 50% for binary tasks and about 20% for {cite:t}`Li2026leakage` (5 vowels); no chance tick is drawn for the sleep-staging pair of {cite:t}`Duarte2026disentangling`, whose stage classes are imbalanced. In the first preprint version of {cite:t}`Li2026leakage`, the within-subject and LOSO values (24.1% vs 23.3%) are near chance; the published version reports LOSO results only, with a best mean balanced accuracy of 21.474%. {cite:t}`Roy2020seizure`'s seizure-wise vs patient-wise pair also differs in corpus version (v1.4.0 vs v1.5.2), best model and fold count. {cite:t}`Lin2026identity`'s pooled-split value (0.9047) is quoted from prior work (best of four seeds), not re-run by the authors. {cite:t}`Miltiadous2026ahepa` (cross-study means by validity tier) is not a same-data split manipulation and is shown separately.
:::

:::{dropdown} 📓 Figure code
```python
import sys
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
sys.path.insert(0, '.')
from shared_style import COLORS, apply_style, save_figure, add_panel_label
apply_style()
d = pd.read_csv('../data/fig_sec1_paired_split_protocol_inflation_data.csv')
tc = pd.read_csv('../data/fig_sec1_paired_split_protocol_inflation_tableC.csv')
ex = pd.read_csv('../data/fig_sec1_paired_split_protocol_inflation_excluded.csv')
print('arm rows loaded:', len(d), '| papers plotted:', d.cite_key.nunique(), '| table rows:', len(tc), '| papers excluded:', len(ex))
print(ex[['cite_key', 'reason']].to_string(index=False))
print('evaluation protocol classes:', sorted(d.evaluation_protocol_class.unique()))
print('flag_only rows (plotted with caveat):', sorted(d[d.audit_row_status == 'flag_only'].cite_key.unique()))

# ---

split_col = {'pooled': COLORS['split_pooled'], 'within-subject': COLORS['split_within_subject'],
             'cross-subject': COLORS['split_cross_subject']}
labels = d.groupby('cite_key').study_label.first().to_dict()  # from the author-name table

def draw_panel(ax, sub):
    groups = list(dict.fromkeys(zip(sub.cite_key, sub.sub_pair.fillna(''))))
    yt, yl = [], []
    for k, (ck, sp) in enumerate(groups[::-1]):
        y = k
        g = sub[(sub.cite_key == ck) & (sub.sub_pair.fillna('') == sp)]
        xs = []
        for j, (_, r) in enumerate(g.iterrows()):
            c = split_col[r.split_class]
            off = 0.0 if len(g) == 2 else (-0.12 + 0.12 * j)
            yy = y + off
            if not np.isnan(r.range_lo):
                ax.plot([r.range_lo, r.range_hi], [yy, yy], color=c, linewidth=4, alpha=0.55, solid_capstyle='butt')
                xm = r.point if not np.isnan(r.point) else (r.range_lo + r.range_hi) / 2
            else:
                xm = r.point
            if not np.isnan(r.point):
                ax.plot(r.point, yy, marker='o', markersize=8, markerfacecolor='white', markeredgecolor=c,
                        markeredgewidth=1.0 if r.quoted_arm else 2.0, linestyle='none', alpha=0.6 if r.quoted_arm else 1)
            xs.append(xm)
            lab = r.arm
            ax.annotate(lab, (xm, yy), textcoords='offset points', xytext=(0, 7 if j % 2 == 0 else -13), ha='center',
                        fontsize=8, color=COLORS['gray_700'])
        ax.plot([min(xs), max(xs)], [y, y], color=COLORS['gray_300'], linewidth=1, zorder=0)
        ch = g.chance.dropna()
        if len(ch):
            ax.plot([ch.iloc[0]] * 2, [y - 0.3, y + 0.3], color=COLORS['gray_900'], linewidth=1.2)
        metric = g.metric.iloc[0]
        yt.append(y); yl.append(f'{labels[ck]}\n{metric}')
    ax.set_yticks(yt); ax.set_yticklabels(yl, fontsize=9)
    ax.set_xlim(0, 1.05); ax.set_ylim(-0.7, len(groups) - 0.3)
    ax.set_xlabel("Reported value on the paper's own metric (proportion)")

fig = plt.figure(figsize=(14, 12))
gs = fig.add_gridspec(3, 1, height_ratios=[3.3, 1.3, 0.9], hspace=0.42)
axA = fig.add_subplot(gs[0]); axB = fig.add_subplot(gs[1]); axC = fig.add_subplot(gs[2])
draw_panel(axA, d[d.panel == 'A'])
axA.set_title('A  Pooled, epoch, segment or window-level split against a subject-disjoint split, same data', loc='left', fontsize=12)
draw_panel(axB, d[d.panel == 'B'])
axB.set_title('B  Within-subject against cross-subject evaluation, same data', loc='left', fontsize=12)
from matplotlib.lines import Line2D
h = [Line2D([], [], marker='o', markerfacecolor='white', markeredgecolor=split_col[s], markeredgewidth=2, linestyle='none',
            label=s + (' (pooled, epoch, segment or window)' if s == 'pooled' else '')) for s in split_col]
h += [Line2D([], [], color=COLORS['gray_900'], linewidth=1.2, label='chance level (binary or balanced classes)'),
      Line2D([], [], color=COLORS['gray_500'], linewidth=4, alpha=0.55, label='reported range or 95% CI')]
axA.legend(handles=h, loc='upper left', fontsize=9, title='split protocol (all: author-defined evaluation)', title_fontsize=9)
axC.axis('off')
rows = [[r.study_label, r.task, f'{r.value_all_pct:.2f}%', f'{r.value_validity1_pct:.2f}%', r.note]
        for _, r in tc.iterrows()]
t = axC.table(cellText=rows, colLabels=['Study', 'Task', 'Mean accuracy,\nall reviewed studies',
              'Mean accuracy, Validity 1\n(subject-independent) studies', 'Note'],
              colWidths=[0.16, 0.12, 0.22, 0.3, 0.2], loc='upper center', cellLoc='left')
t.auto_set_font_size(False); t.set_fontsize(9.5)
for (i, j), c in t.get_celld().items():
    c.set_edgecolor(COLORS['gray_300']); c.set_height(0.40 if i == 0 else 0.26)
    if i == 0:
        c.set_facecolor(COLORS['table_header']); c.get_text().set_fontweight('bold')
axC.set_title('C  Not a same-data split manipulation: cross-study means by validity tier of a scoping review', loc='left', fontsize=12)
fig.text(0.01, 0.06, '* value reported in the paper\'s abstract. The epoch-level arm of the AD vs HC federated study is a reported range (89-97%); its FedProx subject-level value carries ±14.3%.\n† preprint value: Lin et al. 2026 is an arXiv preprint; the Li and Tao 2026 values are from the first arXiv version (the published version reports LOSO only). No chance tick for sleep staging (imbalanced classes).',
         fontsize=9, color=COLORS['gray_700'])

# ---

save_figure(fig, '../fig_sec1_paired_split_protocol_inflation.png')
print('saved ../fig_sec1_paired_split_protocol_inflation.png')
```
:::

The gaps are not uniform, and their size is itself disputed. Inter-subject sleep staging lost only 3.4 points against intra-subject evaluation, 79.2% against 75.8%, even though the same features identified individuals at 63.9% accuracy (within-subject against cross-subject; author-defined) {cite:p}`Duarte2026disentangling`. In the first preprint version, auditory vowel decoding gave 24.1% within subjects and 23.3% under leave-one-subject-out, both near the five-class chance level (within-subject against cross-subject; author-defined); the current version reports only leave-one-subject-out results, with a best mean balanced accuracy of 21.474% against 20% chance {cite:p}`Li2026leakage`. In paediatric ADHD data, a spectral-feature classifier fell from 90.0% under segment-wise to 65.6% under subject-wise evaluation, while an end-to-end CNN lost only 2.5 points (pooled against cross-subject; author-defined) {cite:p}`Geethapriya2026subject`. Elsewhere the gaps are large. Window leakage inflated balanced accuracy by 34.61 points in ADHD and 35.85 points in Parkinson's disease, in an independently replicated audit (random windows against participant-disjoint; author-defined) {cite:p}`Aggul2026window`. On a wearable deception dataset, a hybrid model reached 99.94% window-level accuracy under a subject-dependent split with overlapping windows, whereas a compact residual network reached 66.70% session-level accuracy on unseen subjects (cross-subject; author-defined); the two numbers come from different models and scoring units {cite:p}`Nicolescu2026deception`. A trial-independent split cut peak familiarity-prediction F1 from 0.9853 to 0.6038 (split unclear; author-defined) {cite:p}`Nanayakkara2026automating`, and replicating leading ADHD classifiers under subject-wise cross-validation produced a pronounced loss of accuracy {cite:p}`Das2026unmasking`. Across mental-state papers that report both arms, subject-disjoint evaluation lowered the number in 20 of 21, by a median of 12.88 points, as {ref}`sec-cognitive-affective-monitoring` reports.

:::{margin} Provenance
**Source:** "Balanced accuracy fell by 34.61 percentage points in ADHD and 35.85 points in Parkinson's when Random Forest evaluation changed from random windows to unseen participants." {cite:p}`Aggul2026window` (main text)
**Replication:** independently replicated
:::

Two mechanisms explain most of these gaps. The first is leakage: any path by which test information reaches training, from overlapping windows to trials shared across folds. Trial-wise cross-validation lifted one CNN from 74.24% under subject-wise cross-validation to 85.61% under overlapped trial-wise cross-validation (pooled against cross-subject; author-defined) {cite:p}`Lee2023risk`. In a meta-review of neonatal seizure-detection studies, data-leakage risk was significantly associated with reported accuracy {cite:p}`Tegenaw2026generalization`. Across studies on the AHEPA dementia dataset graded by validation validity, mean accuracy for Alzheimer's disease against controls was 90.81% over all studies and 82.11% for the rigorously validated tier (multiple; author-defined) {cite:p}`Miltiadous2026ahepa`. The second mechanism is subject identity. In one longitudinal dataset, subject identity accounted for 70.2% of spectral feature variance, against 2.4% for session drift, and naive splits inflated segment-level AUC by 0.061 (0.041 at subject level; pooled against cross-subject; author-defined) {cite:p}`Ugail2026quantifying`. A survey of cross-subject decoding reports a standard CNN identifying 40 subjects at 62.6% accuracy against 2.5% chance (secondary; author-defined protocols) {cite:p}`Li2026crossa`. Because identity survives a subject-disjoint split in foundation-model features {cite:p}`Lin2026identity`, and linear probes decode subject identity from foundation-model embeddings better than the task {cite:p}`Kommineni2026aperiodic`, a subject-disjoint split is necessary but not sufficient. Both mechanisms are properties of the evaluation, not of the architecture, and that is why this review treats evaluation as the dimension that changed most.

(sec-intro-open-disputes)=
## Disputes the body of the review takes up

Several further disagreements run through the body of the review. Each is presented with both sides where it arises:

- whether motor-imagery accuracy reflects imagery or the visual cue {cite:p}`Trocellier2026visual`, set against cross-subject motor-imagery transfer results {cite:p}`Zhang2023mi`, open, in {ref}`sec-interpretability-validity`
- whether imagined-speech decoding yields usable accuracy {cite:p}`Almufareh2025inner, Dyck2026limits`, unresolved, in {ref}`sec-datasets-benchmarks-evaluation`
- whether architecture choice matters once inputs are fixed {cite:p}`Avola2022analyzing, Shama2026cognitive`, partially resolved, in {ref}`sec-self-supervised-foundation-models`
- whether returns to additional data saturate {cite:p}`DeOliveira2026scaling, Zhang2025multi`, partially resolved, in {ref}`sec-self-supervised-foundation-models`
- how large architecture-driven differences are {cite:p}`SJ2026comparative, Zhang2025multi`, partially resolved, in {ref}`sec-cognitive-affective-monitoring`
- what accuracy Parkinson's detection reaches once leakage is removed {cite:p}`Rasmussen2026channel`, set against the published pooled mean of earlier studies {cite:p}`Maitin2022survey`, partially resolved, in {ref}`sec-input-representations-preprocessing`
- whether pooled high accuracy for clinical prediction can be trusted {cite:p}`Cohen2023electroencephalography, Geethapriya2026subject`, unresolved, in {ref}`sec-clinical-applications`
- whether segment-pooled cross-validation accuracies are valid {cite:p}`Schroeder2025impact`, with one segment-pooled seizure study as an instance {cite:p}`Abdelhameed2021deep`, partially resolved, in {ref}`sec-clinical-applications`
- whether sleep foundation-model representations carry health information beyond simpler features {cite:p}`Coon2026sleep, Velez2025sleep`, partially resolved, in {ref}`sec-clinical-applications`
- which way the within-subject against cross-subject gap runs on wearable EEG {cite:p}`Anubhav2026energy, Nicolescu2026deception`, unresolved, in {ref}`sec-transfer-generalisation`

Most of these disputes turn on the split, the reference standard or the control, not on the model. In that respect they repeat, case by case, the argument of this introduction.

(sec-intro-reading-rules)=
## How the evidence is read

Because evaluation decides what a number means, every performance value in this review carries a protocol tag in parentheses: split protocol first (within-subject, pooled, cross-subject, multiple or unclear), then evaluation protocol (MOABB, Open EEG Bench, NeuroAtlas, a named challenge or another named benchmark, or author-defined). Numbers with different tags are not compared without saying why the comparison fails. This rule answers a problem that reviews of the field have already identified: evaluations of foundation models are too heterogeneous for numbers to be compared across studies {cite:p}`Portmann2026systematic, Kuruppu2026eeg`. Published evaluations of the same models even reach opposite conclusions on whether they beat supervised baselines {cite:p}`Li2026benchmarks`. Each foundation-model performance claim also carries its five checklist ratings in brackets, each reported, not reported or contradicted, and an inferred rating is written as not reported. Replication status is stated in words: independently replicated, contested, disputed, or single study and unreplicated. Reproducibility, replicability, robustness and generalisability are treated as distinct requirements {cite:p}`Medani2026open`. Baseline 2010–2018 counts come from the data-item coding of {cite:t}`Roy2019deep`; the corpus construction, databases and screening of this review are described in the Methods.

(sec-intro-roadmap)=
## Plan of the review

The review proceeds from evaluation to methods, then to applications and finally to validity and reporting:

1. {ref}`sec-datasets-benchmarks-evaluation` sets out the shared corpora, harnesses and challenges, and the split taxonomy that every later protocol tag uses.
2. {ref}`sec-input-representations-preprocessing` asks whether representation, preprocessing and augmentation gains survive once they are read with their protocol tags.
3. {ref}`sec-supervised-architectures` applies the same test to convolutional, recurrent, transformer, graph and state-space networks.
4. {ref}`sec-self-supervised-foundation-models` follows the foundation-model lineage and its random-initialisation controls.
5. {ref}`sec-clinical-applications` tests those claims against clinical scoring conventions for seizures, sleep and pathology.
6. {ref}`sec-brain-computer-interfaces` follows decoding from motor imagery to speech and vision, offline and online.
7. {ref}`sec-cognitive-affective-monitoring` examines the domain where trial-level labels make split inflation largest.
8. {ref}`sec-transfer-generalisation` asks what transfers across subjects, sessions and devices, and why identity leaks through.
9. {ref}`sec-interpretability-validity` asks whether attribution methods can tell what a model relies on.
10. {ref}`sec-reproducibility-reporting` revisits the 2019 reporting items, including the reproducibility row of {numref}`fig-sec1-seven-dimension-change-map`, against current release practice in {numref}`fig-sec11-release-reporting-rates-then-now`.
11. {ref}`sec-conclusion-recommendations` turns the evidence into recommendations for evaluation and release.

The argument therefore begins where the change was largest. If the meaning of a reported number now depends on its split, its harness and its controls, then those have to be described before any method can be judged. {ref}`sec-datasets-benchmarks-evaluation` does that first, with the corpora, the benchmarks and the split taxonomy on which every protocol tag in this review rests, beginning with how often each split is used in {numref}`fig-sec2-split-protocol-prevalence`.
