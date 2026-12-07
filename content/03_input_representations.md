(sec-input-representations-preprocessing)=
# Input representations and preprocessing (raw signals, spectrograms, channel handling)

{ref}`sec-datasets-benchmarks-evaluation` ended by asking whether preprocessing and augmentation effects survive once each is read with its protocol tag, and its split taxonomy is the instrument for answering that question. A preprocessing step, an input format or an augmentation scheme is never evaluated in isolation; it is evaluated inside a within-subject, pooled or cross-subject split, and the same intervention can look decisive under one and negligible under another. Since 2019 the input side of EEG deep learning has changed in three visible ways. Transformers brought patching and tokenisation of the raw signal. Channel-agnostic and montage-flexible encoders joined the fixed channel vector as an alternative {cite:p}`Yang2023biot, Grieger2026anysleep`. Augmentation became a common experimental variable. The answer argued here is that controlled comparisons show these changes to have effects that are modest next to split-protocol premiums, rarely replicated and protocol-dependent, and that preprocessing is still reported too sparsely for most pipelines to be rebuilt.

(sec-input-representations-preprocessing-baseline)=
## What the 2019 baseline recorded, and what changed

The reference point is the coding of the 2010–2018 literature in {cite:t}`Roy2019deep`, using the data-item instrument released with that review. Across its 156 coded rows, the input representation was raw EEG in 74, frequency-domain features in 60, other features in 16, a combination in 2 and not mentioned in 4. Preprocessing was coded as applied in 112 rows, absent in 23 and not mentioned in 21. Artefact handling was coded as absent in 73 rows, not mentioned in 47 and present in only 36. For data augmentation, 93 rows did not mention it and 29 did not use it. That baseline already showed raw input as the single most common choice. It also showed that artefact handling was usually either skipped or left unstated.

Two things changed after 2019. On the input-representation dimension, transformer encoders introduced patch and token construction over raw or spectral signals, and a family of encoders now accepts variable montages {cite:p}`Yang2023biot, Jiang2024large, Bucagu2026cerebro, Helwan2026nomad`. On the data-and-preprocessing dimension, augmentation and artefact handling began to be studied as controlled experimental variables, often with small or null effects outside low-data regimes {cite:p}`Rommel2022data, Kang2024see, Choi2026trust, Hajhassani2026automated`, and in several cases under subject-disjoint splits {cite:p}`Rommel2022data, Choi2026trust, Hajhassani2026automated`. Neither change, however, shows up as a clear improvement in how preprocessing is reported.

:::{figure} ../figures/fig_sec3_preprocessing_reporting_then_now.png
:name: fig-sec3-preprocessing-reporting-then-now
:width: 100%
**Artefact-handling reporting, then and now, under different instruments.** (a) Share of papers or records that state any artefact handling, in the 2010–2018 baseline coding of the released data-items table of {cite:t}`Roy2019deep` (n = 156 coded rows) and in the 2019–2026 corpus of this review (n = 1863 after exclusions). (b) Input representation in the same two corpora: the baseline uses five single-label categories, with Other, Combination and N/M listed above the bar; the corpus uses a binary raw-input flag. (c) Corpus-only shares of records stating artefact handling (circles) and coded as raw input (squares), split by the eleven topical coding subsets in which records were coded, with records per subset under each tick; no pooled share across subsets is drawn. Before counting, 42 records from excluded or withdrawn sources and review articles were removed (1954 to 1912 records); then 44 preprint duplicates of published works and 5 off-scope records (a telecom time-series paper, a MEG tokenisation study, two generic machine-learning methodology papers and a dataset record) were excluded, leaving 1863 of 1912 records. Four retained records carry caveats: three have cite years outside the era label (2018, 2027, 2027) and one concerns intracranial recordings. Under the harmonised coding, artefact handling was not stated in 120 of 156 baseline coded rows and in 1545 of 1863 corpus records; the corpus not-stated count comes from automated keyword coding and is an upper bound, so the corpus 'stated' share is a lower bound. The then-and-now gap may therefore reflect the change of instrument as much as reporting practice, and panel (c) shows that the stated share also varies widely across the coding subsets of the corpus. Baseline 2010-2018 values are the 2019 review's manual coding of 156 rows in its released data-items table ({cite:t}`Roy2019deep` instrument); 2019-2026 values are automated literature coding over 1912 DOIs. Values are shown side by side, not differenced. Artefact handling is compared only as 'stated' vs 'not stated': the baseline's 'No' (73) and 'Not mentioned' (47) are merged to match the forward coding, which does not distinguish them. Baseline 'Raw EEG' is one of five single-label feature categories, while the forward raw-input item is a binary flag, so the raw-input shares (47.4% vs 28.3%) are not on the same scale. The 2019-2026 denominator includes preprint/published duplicates (44 works) and some non-scalp-EEG or non-empirical records (MEG, intracranial, methodology reviews). After the duplicate and off-scope exclusions shown here, the corpus raw-input share is 28.3% (527 of 1863).
:::

:::{dropdown} 📓 Figure code
```python
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from shared_style import COLORS, ERA_COLORS, FONT_PT, WIDTH_IN, apply_style_print, save_figure
apply_style_print()
d = pd.read_csv('../data/fig_sec3_preprocessing_reporting_then_now_data.csv')
base = d[d.era == '2010-2018']
fw_all = d[d.era == '2019-2026']
fw = fw_all[fw_all.audit_row_status != 'excluded_from_plot']
print('baseline aggregate rows:', len(base), '| corpus rows before exclusions:', len(fw_all), '| after:', len(fw))
print('flag_only rows retained:', (fw.audit_row_status == 'flag_only').sum())

# ---

b_art = base[base.instrument.str.startswith('dl-eeg-review Artefact')].set_index('category').n
b_feat = base[base.instrument.str.startswith('dl-eeg-review Features')].set_index('category').n
art = {'2010-2018': {'stated': b_art['Yes'], 'not stated': b_art['No'] + b_art['N/M']},
       '2019-2026': {'stated': (fw.artefact_status == 'artefact_handling_stated').sum(),
                     'not stated': fw.artefact_status.isin(['artefact_handling_not_mentioned', 'preprocessing_not_stated']).sum()}}
raw_fw = {'raw input': (fw.raw_input == True).sum(), 'no raw input': (fw.raw_input == False).sum()}
for e, v in art.items():
    tot = sum(v.values()); print(e, {k: f'{x} ({100 * x / tot:.1f}%)' for k, x in v.items()})
print('baseline input categories:', b_feat.to_dict(), '| total', b_feat.sum())
print('corpus raw input:', raw_fw, f"share {raw_fw['raw input'] / sum(raw_fw.values()):.3f}")
by = fw.groupby('coding_cluster').agg(n=('doi', 'size'),
                                       art=('artefact_status', lambda s: (s == 'artefact_handling_stated').mean()),
                                       raw=('raw_input', lambda s: (s == True).mean()))
by.index = [c.replace('cluster_', 'subset ') for c in by.index]
print(by.round(3).to_string())

# ---

fig = plt.figure(figsize=(WIDTH_IN['double_column'], 7.6))
gs = fig.add_gridspec(3, 1, height_ratios=[1, 1.15, 1.5], hspace=0.75)
axA, axB, axC = fig.add_subplot(gs[0]), fig.add_subplot(gs[1]), fig.add_subplot(gs[2])

def hbar(ax, y, parts, colors, min_w=0.2):
    left = 0
    tot = sum(v for _, v in parts)
    for (lab, v), c in zip(parts, colors):
        w = v / tot
        ax.barh(y, w, left=left, color=c, edgecolor=COLORS['gray_700'], lw=0.6, height=0.6)
        if w >= min_w:
            dark = c in (ERA_COLORS['2010-2018'],)
            ax.text(left + w / 2, y, f'{lab}\n{int(v)} ({100 * w:.1f}%)', ha='center', va='center',
                    fontsize=FONT_PT['annotation'], color='white' if dark else COLORS['gray_900'])
        left += w

# panel a: artefact handling stated vs not stated
na = {e: int(sum(v.values())) for e, v in art.items()}
for y, e in [(1, '2010-2018'), (0, '2019-2026')]:
    v = art[e]
    hbar(axA, y, [('stated', v['stated']), ('not stated', v['not stated'])],
         [ERA_COLORS[e], COLORS['category_fill_4']], min_w=0.1)
axA.set_yticks([1, 0]); axA.set_yticklabels([f"2010-2018\nbaseline\n(n = {na['2010-2018']})", f"2019-2026\ncorpus\n(n = {na['2019-2026']})"])
axA.set_xlim(0, 1); axA.set_xlabel('share of coded rows (baseline) / records (corpus)')
axA.set_title('a  Artefact handling', loc='left', fontsize=FONT_PT['title'], fontweight='bold')

# panel b: input representation
bparts = [('Raw EEG', b_feat['Raw EEG']), ('Frequency-domain', b_feat['Frequency-domain']), ('Other', b_feat['Other']),
          ('Combination', b_feat['Combination']), ('N/M', b_feat['N/M'])]
hbar(axB, 1, bparts, [ERA_COLORS['2010-2018'], COLORS['category_fill_1'], COLORS['category_fill_2'],
                      COLORS['category_fill_3'], COLORS['category_fill_4']])
nb_tot = int(b_feat.sum())
small = ', '.join(f"{k} {int(b_feat[k])} ({100 * b_feat[k] / nb_tot:.1f}%)" for k in ['Other', 'Combination', 'N/M'])
axB.text(1.0, 1.38, 'baseline right-hand segments: ' + small, ha='right', va='bottom', fontsize=FONT_PT['annotation'], color=COLORS['gray_700'])
nf = int(sum(raw_fw.values()))
hbar(axB, 0, [('raw input', raw_fw['raw input']), ('no raw input', raw_fw['no raw input'])],
     [ERA_COLORS['2019-2026'], COLORS['category_fill_1']])
axB.text(1.0, -0.36, 'corpus coding is a binary raw-input flag', ha='right', va='top', fontsize=FONT_PT['annotation'], color=COLORS['gray_700'])
axB.set_yticks([1, 0]); axB.set_yticklabels([f'2010-2018\nbaseline\n(n = {nb_tot})', f'2019-2026\ncorpus\n(n = {nf})'])
axB.set_xlim(0, 1); axB.set_ylim(-0.8, 1.75); axB.set_xlabel('share of coded rows (baseline) / records (corpus)')
axB.set_title('b  Input representation', loc='left', fontsize=FONT_PT['title'], fontweight='bold')

# panel c: corpus shares by topical coding subset (no era-level pooling across subsets drawn)
x = np.arange(len(by))
axC.plot(x - 0.12, by.art, ls='', marker='o', color=ERA_COLORS['2019-2026'], mec=COLORS['gray_700'], label='artefact handling stated')
axC.plot(x + 0.12, by.raw, ls='', marker='s', color=COLORS['split_within_subject'], mec=COLORS['gray_700'], label='raw input')
axC.set_xticks(x); axC.set_xticklabels([f"{i.split()[1]}\nn={int(n)}" for i, n in zip(by.index, by.n)])
axC.set_xlabel('topical coding subset (records per subset)')
axC.set_ylim(0, 0.6); axC.set_ylabel('share of records in subset')
axC.legend(loc='upper left', frameon=False, ncol=2)
axC.set_title('c  2019-2026 corpus only: share by topical coding subset', loc='left', fontsize=FONT_PT['title'], fontweight='bold')

# ---

save_figure(fig, '../fig_sec3_preprocessing_reporting_then_now.png')
print('saved ../fig_sec3_preprocessing_reporting_then_now.png')
```
:::

{numref}`fig-sec3-preprocessing-reporting-then-now` supports a narrow statement and no more. Under a stated-versus-not-stated harmonisation, artefact handling went unstated in 120 of 156 baseline papers and in 1545 of 1863 corpus records. That is no evidence of improvement; it is not a measured decline either, because one count comes from the 2019 review's manual coding and the other from an automated keyword coding that gives an upper bound. Panel (c) adds a second reason for caution. The share of corpus records stating artefact handling varies more than tenfold across topical subsets, which mixes real differences between application domains with differences in how each subset was coded. The input panel supports no directional claim at all. Raw-input share in the corpus (527 of 1863) sits below the baseline Raw EEG share (74 of 156), but the instruments differ in granularity, so the drop cannot be read as a move away from raw signals.

Primary studies of reporting say the same thing more directly. A systematic review of mobile-EEG P3 work found that no two studies used the same preprocessing pipeline, that at least one option was missing from 55.56% of articles, and that line-noise correction was reported in 3 of 27 studies {cite:p}`Jacobsen2024preprocessing`. A cognitive-load review and a sleep-staging benchmark reach the same diagnosis: there is no agreed pipeline, and the absence of standardised training, validation and testing protocols is what makes cross-study numbers unreliable {cite:p}`Kyriaki2024comprehensive, Rossi2025sleepyland`. Benchmark builders now treat heterogeneous preprocessing as the reason published results are non-comparable {cite:p}`Liu2025libeer, Xiong2025eeg`, and harmonisation tools impose a common pipeline and channel template {cite:p}`Zanola2024bidsalign`. {cite:t}`DelPup2024improving` go further and name preprocessing as a reproducibility hazard, because different implementations of a nominally identical pipeline change the results. A practical remedy—logging every processing step together with the random seed—has been made operational in at least one open toolbox {cite:p}`VanEs2025osl`, and an infant-EEG re-implementation documents its basic preprocessing stages explicitly {cite:p}`Moletta2026apice`. These are exceptions. The baseline problem of unstated preprocessing has not gone away.

:::{margin} Provenance
**Source:** "On motor imagery (BCI-IV-2a), a mean of 42.4% of predictions flip across 128 pipelines." {cite:p}`Hou2026same`
**Replication:** independently replicated
:::

Why reporting matters becomes concrete once preprocessing is varied while everything else is held fixed. {cite:t}`Hou2026same` held model, data and labels constant and varied only the preprocessing pipeline across 128 configurations. On motor imagery, a mean of 42.4% of trial-level predictions flipped, and the gap between best and worst pipeline reached 24.0 accuracy points (49.7% against 25.7%). Sensitivity was lowest on the easier event-related potential (ERP) and sleep tasks, so the hazard concentrates where decoders are least confident. Earlier work had shown the same mechanism at smaller scale: reference choice and high-pass cutoff moved a downstream classifier between AUC 56.3 and 66.0 {cite:p}`BigdelyShamlo2015prep`, and it is widely asserted that independent laboratories reach divergent conclusions from identical recordings because their preprocessing differs {cite:p}`Zhu2026easybci`. Across 21 wearable-EEG studies of one clinical question, reported accuracy spans 46–95% {cite:p}`He2026wearable`. That spread mixes protocol, preprocessing and device differences, so it cannot be read as a measure of device capability. The finding of {cite:t}`Hou2026same` is the strongest single argument in this section that preprocessing is a model parameter, and it is independently replicated in direction by the studies above.

(sec-input-representations-preprocessing-raw-engineered)=
## Raw signals against engineered representations

The claim that end-to-end networks on lightly preprocessed raw EEG can replace engineered spatial-spectral features rests on a landmark study. {cite:t}`Schirrmeister2017deepa` trained deep and shallow ConvNets on raw cropped trials from BCI Competition IV 2a and the High-Gamma Dataset. With normalisation layers, exponential linear units and cropped training, both networks reached the accuracy of filter-bank common spatial patterns (FBCSP). Where the difference was statistically significant, the deep ConvNet was 1.9% and the shallow ConvNet 3.3% higher. The protocol was within-subject and author-defined. The same paper also found that the best trial start relative to the cue differed by method, 500 ms before the cue for the ConvNets and 500 ms after it for FBCSP, and ran each method with its own best start {cite:p}`Schirrmeister2017deepa`. That second result matters as much as the first: the time window is itself a design variable, not a neutral preprocessing default.

The parity result is contested. {cite:t}`Mane2021fbcnet` fed a filter-bank spectral-spatial input into a network with a variance layer and reported 76.20% four-class accuracy on BCIC-IV-2a, with up to 8% higher binary accuracy on three further datasets, again under within-subject, author-defined evaluation. The more consequential observation was about data regime. Raw-input deep baselines degraded much faster than FBCSP as training data shrank, and FBCSP-SVM lost accuracy significantly only once the training portion fell to 30% {cite:p}`Mane2021fbcnet`. The largest open MOABB benchmark reached a compatible conclusion from a different direction {cite:p}`Chevallier2024largest`.

:::{admonition} Evidence Conflict
:class: warning
**Raw time series or filter-bank spatial patterns?** {cite:t}`Schirrmeister2017deepa` report that ConvNets on lightly preprocessed raw trials reach FBCSP accuracy, with small but significant advantages in some settings. {cite:t}`Mane2021fbcnet` report that raw-input deep baselines degrade much faster than FBCSP-SVM as training data are reduced, and that a filter-bank input restores the advantage. Both papers use within-subject, author-defined evaluation on overlapping motor-imagery data. The disagreement resolves largely on the data regime, which the first study did not vary. Status: partially resolved.
:::

The largest open BCI benchmark ranks covariance inputs above raw inputs. Under MOABB, Riemannian pipelines that project covariance matrices to the tangent space outranked deep networks on raw signals across motor imagery, P300 and SSVEP, and the tangent-space projection beat working on the manifold surface directly {cite:p}`Chevallier2024largest`. The deep pipelines were not hyperparameter-tuned per dataset, and a tuned deep-learning toolkit and a re-analysis finding few significant differences contest the ranking {cite:p}`Borra2024speechbrain, Eder2024benchmarking`; that debate is treated in {ref}`sec-reproducibility-reporting`. The tangent-space SVM pipeline rarely fell below seventh rank. The authors attribute the lower standing of deep pipelines partly to the specific architectures tested and to trial count, and report that increasing trials beyond 50 brought no significant AUC improvement for those pipelines. Covariance as a representation in its own right predates the 2019 baseline: classifying covariance matrices in Riemannian space raised mean accuracy from 65.1% to 70.2% over a spatial-filter reference {cite:p}`Barachant2012multiclass`. Later within-subject work confirms the direction. A filter-bank Riemannian representation reached 70.85% against 69.33% for an improved FBCSP and sat 3.63% above the dataset paper's own FBCSP baseline {cite:p}`Raisa2026motor`. Riemannian spatial filtering placed before ten different motor-imagery decoders improved their accuracy and cut computation {cite:p}`Pan2025enhancing`. Minimal-preprocessing covariance pipelines also support end-to-end online P300 decoding with released code {cite:p}`Barthelemy2022end`.

Covariance representations have since been absorbed into deep models rather than set against them. Explicit band selection followed by covariance input makes the spectral-spatial structure explicit for subject-independent motor imagery {cite:p}`Kwon2020subject`. A geometry-preserving covariance-token encoder trained from scratch reached 75.44% motor-imagery accuracy and beat published deep baselines on three BCI paradigms without any pretraining {cite:p}`Wang2026spd`. Normalisation inside such an embedding is not cosmetic: it was worth +26% accuracy on a 56-channel dataset and +23% on BCI2a, but only +1.43% (p = 0.66) for low-dimensional tokens {cite:p}`Chen2026unified`. A phase-space-augmented covariance input to an SPD network is reported to surpass the deep-learning state of the art in ROC AUC for left- versus right-hand imagery when data are reduced {cite:p}`Carrara2025geometric`. At larger scale, a compact learnable-wavelet and Riemannian model matched or beat both classical Riemannian baselines and much larger deep models across six tasks and over 5,000 participants {cite:p}`Paillard2025green`. What this body of work shows is convergence of the two families, not the victory of either.

None of these rankings is stable across datasets or subjects. Using MOABB data under a within-subject protocol, {cite:t}`Vasques2026subject` found 42 distinct winning pipelines across 52 subjects on Cho2017. The winning feature family also changed with the dataset: tangent-space covariance features in 8–30 Hz led on Cho2017 at 0.712, while CSP in 8–15 Hz led on Zhou2016 at 0.832. Aggregate pipeline rankings therefore average over strong per-subject heterogeneity, and a single global ranking is a summary, not a law.

:::{margin} Provenance
**Source:** "Results: Under Protocol B (subject-wise), these models collapsed: SVM dropped to 65.6% (Δ = 24.4 percentage points, p < 0.001)…" {cite:p}`Geethapriya2026subject`
**Replication:** independently replicated
:::

The split protocol can reverse the direction of the raw-versus-engineered comparison. {cite:t}`Geethapriya2026subject` evaluated the same ADHD recordings under segment-wise and subject-wise protocols. A support vector machine on hand-engineered spectral features reached 90.0% segment-wise and fell to 65.6% subject-wise, a loss of 24.4 points. An end-to-end CNN on raw EEG lost far less and reached 72.7% under the subject-wise protocol. The authors read this as identity leakage: spectral features carry who the subject is, and segment-wise splits reward that. That small leakage gap is not general: on another ADHD benchmark a convolutional network fell from 0.995 to 0.843 balanced accuracy once segment leakage was removed {cite:p}`Basol2026benchmarking`. Other audits report large CNN inflation under segment- or trial-level splits {cite:p}`Lee2023risk, Brookshire2024data`, a dispute treated in {ref}`sec-cognitive-affective-monitoring` and {ref}`sec-reproducibility-reporting`. The MOABB ranking above comes from within-session evaluation, so the two results may reflect different split tags rather than a contradiction; the conflict is only partially resolved.

:::{admonition} Evidence Conflict
:class: warning
**Engineered covariance or end-to-end raw input?** {cite:t}`Chevallier2024largest` rank Riemannian tangent-space pipelines above deep networks on raw inputs across motor imagery, P300 and SSVEP (within-session; MOABB). {cite:t}`Geethapriya2026subject` find that engineered spectral features lose 24.4 points when an ADHD split becomes subject-wise, while a raw-input CNN loses little (cross-subject; author-defined). The paradigms, split protocols and evaluation protocols differ, and the numbers must not be pooled. Status: partially resolved — the ranking appears to depend on whether the split rewards subject-specific structure.
:::

Source-space representations follow the same pattern of task-dependence. Moving covariance features from sensor to source space improved age prediction by about 1.5 years of mean absolute error, even when cross-terms were discarded {cite:p}`Sabbagh2020predictive`. In an Alzheimer's assessment study, by contrast, sLORETA source localisation did not improve results {cite:p}`Fruhwirt2025standardized`; the source method and target differ, and whether the source step adds information is unresolved. Yet Riemannian regression on sensor-space covariances recovered most of that benefit without explicit source modelling, at 96% improvement over baseline against 95% for the biophysics-informed model {cite:p}`Sabbagh2019manifold`. For inner-speech decoding, sensor-space and cortical source-space inputs were complementary rather than ordered, each winning for a different subset of participants across three corpora {cite:p}`Suva2026inner`. Source-space time series improved kinematic decoding within one architecture {cite:p}`Pancholi2023source`, and source-space motor-imagery accuracy peaked at 61 channels (84.73%) and fell at 118 (83.95%) {cite:p}`Yazici2025effect`. The source space is itself a modelling choice:

- restricting it to the cortex rather than the whole brain changes reconstruction {cite:p}`Liu2017detecting`;
- the inverse operator depends on the chosen sensor and source covariance priors {cite:p}`Lopez2014algorithmic`;
- parcel time courses need leakage correction before they can be treated as separate inputs {cite:p}`VanEs2025osl`;
- a network trained on realistic head-model simulations has been proposed for subcortical as well as cortical localisation {cite:p}`Yokoyama2024m`.

{numref}`fig-sec3-input-representation-head-to-head` collects the within-paper contrasts that hold model family, data and protocol fixed. Only two of them oppose raw input to engineered features inside one paper, and both favour raw input. Outside the figure, other within-paper contrasts favour transformed input, for example STFT magnitude over raw voltage under an identical linear probe {cite:p}`Morello2026self` and a filter-bank input over raw-input deep baselines {cite:p}`Mane2021fbcnet`. {cite:t}`Tibrewal2022classification` report a CNN on minimally processed motor-imagery EEG at 69.42% against 52.56% for CSP+LDA under per-subject training. {cite:t}`Geethapriya2026subject` report the raw CNN at 72.7% against 65.6% for the spectral SVM under the subject-wise protocol. With two contrasts, neither a field-wide "raw wins" nor a "no winner" conclusion is supported. The remaining rows of the figure vary something else:

- complex against magnitude spectrum {cite:p}`Ravi2020comparing`;
- the pretraining target {cite:p}`Panchavati2026laya`;
- the retained frequency band {cite:p}`Palazzo2021decoding`;
- fused against single-stream input {cite:p}`Angkan2026graph`.

Each of these within-representation choices moved the result by several points, and in the band sweep by 28.4 points.

:::{figure} ../figures/fig_sec3_input_representation_head_to_head.png
:name: fig-sec3-input-representation-head-to-head
:width: 100%
**Within-paper input contrasts only.** Each row is one paper; points are the two (or three) arms that the paper compared under one protocol, on that paper's own metric and axis. Colour marks the split protocol (orange within-subject, blue cross-subject, grey unclear); hollow circles mark author-defined evaluation and filled downward triangles a named benchmark (EEG-Bench). Dotted lines give chance where the task defines one. Rows: CNN on minimally processed signals against CSP+LDA {cite:p}`Tibrewal2022classification`; raw-input CNN against a spectral-feature SVM {cite:p}`Geethapriya2026subject`; complex against magnitude spectrum with the same CNN and 1 s windows {cite:p}`Ravi2020comparing`; latent-prediction against raw-signal-reconstruction pretraining under frozen linear probing {cite:p}`Panchavati2026laya`; retained frequency band with model and split fixed {cite:p}`Palazzo2021decoding`; full fused model against two single-stream ablations, BCI-2a column {cite:p}`Angkan2026graph`. † {cite:t}`Geethapriya2026subject`: the plotted SVM arm (65.6%) is the subject-wise SVM result stated in the paper's results; the paper's headline comparison sets the CNN against a CNN-BiLSTM (65.7%), not against the SVM. † {cite:t}`Palazzo2021decoding`: n counts trials, not participants, the split is unclear, and the high-gamma advantage may reflect non-neural or temporal-order confounds. One row, single-lead ECG sleep staging {cite:p}`Li2018deep`, was excluded as off-scope. Six single-arm rows are listed in the table below the figure. All values are taken from the source papers' full text. Values come from different tasks with chance levels from 2.5% (40-class) to 50% (binary) and from different metrics; absolute heights are not comparable. Only within-paper representation contrasts are interpretable; split protocols differ across papers (within-subject, cross-subject, unclear) and are marked per entry.
:::

:::{dropdown} 📓 Figure code
```python
import pandas as pd
import matplotlib.pyplot as plt
from shared_style import COLORS, SPLIT_COLORS, EVAL_MARKERS, FONT_PT, WIDTH_IN, apply_style_print, save_figure
apply_style_print()
df = pd.read_csv('../data/fig_sec3_input_representation_head_to_head_data.csv', dtype={'value_str': str})
print('rows (arms):', len(df), '| studies:', df.cite_key.nunique())
print(df.groupby('cite_key').row_status.first().to_string())

# ---

studies = df.sort_values('order').drop_duplicates('cite_key')[['order', 'cite_key', 'study_label', 'unit', 'chance',
                                                            'chance_note', 'split_protocol', 'evaluation_protocol',
                                                            'row_status', 'contrast_type']].reset_index(drop=True)
print(studies[['study_label', 'split_protocol', 'evaluation_protocol', 'row_status']].to_string())

# ---

n = len(studies)
fig, axes = plt.subplots(n, 1, figsize=(WIDTH_IN['double_column'], 1.15 * n + 0.7))
for ax, (_, s) in zip(axes, studies.iterrows()):
    arms = df[df.cite_key == s.cite_key].sort_values('value')
    col = SPLIT_COLORS[s.split_protocol]
    mk, filled = EVAL_MARKERS[s.evaluation_protocol]
    lo, hi = arms.value.min(), arms.value.max()
    pct = s.unit.startswith('accuracy')
    xmin, xmax, ticks = (0, 112, range(0, 101, 20)) if pct else (0.40, 0.72, [0.40, 0.45, 0.50, 0.55, 0.60, 0.65, 0.70])
    ax.plot([lo, hi], [0, 0], color=col, lw=1.5, zorder=1)
    for _, a in arms.iterrows():
        ax.scatter(a.value, 0, s=40, marker=mk, facecolor=col if filled else 'white', edgecolor=col, lw=1.4, zorder=3)
    top = arms.iloc[-1]; rest = arms.iloc[:-1]
    left_txt = f"{rest.arm.iloc[0]}: " + ' | '.join(rest.value_str)
    ax.text(lo - 0.012 * (xmax - xmin), 0, left_txt, ha='right', va='center', fontsize=FONT_PT['annotation'])
    ax.text(hi + 0.012 * (xmax - xmin), 0, f'{top.arm}: {top.value_str}', ha='left', va='center', fontsize=FONT_PT['annotation'])
    if pd.notna(s.chance):
        ax.plot([s.chance, s.chance], [-1.7, -0.35], color=COLORS['chance_line'], ls=':', lw=1.0, zorder=0)
        ax.text(s.chance, -1.65, f' chance {s.chance:g}%', fontsize=FONT_PT['annotation'], color=COLORS['chance_line'],
                ha='left', va='bottom')
    ax.set_xlim(xmin, xmax); ax.set_xticks(list(ticks))
    ax.set_ylim(-1.7, 1); ax.set_yticks([]); ax.spines['left'].set_visible(False)
    flag = ' \u2020' if s.row_status == 'flag_only' else ''
    unit_note = '' if pd.notna(s.chance) else f'; chance: {s.chance_note}'
    ax.set_title(f'{s.study_label}{flag}: {s.contrast_type}\n'
                 f'split: {s.split_protocol}; evaluation: {s.evaluation_protocol}; '
                 f'within-paper difference {hi - lo:+.3g} {"pp" if pct else "score units"}',
                 loc='left', fontsize=FONT_PT['annotation'], pad=2)
    ax.set_xlabel(s.unit + unit_note, fontsize=FONT_PT['annotation'], labelpad=1)
from matplotlib.lines import Line2D
handles = [Line2D([], [], marker='o', ls='', markerfacecolor='white', markeredgecolor=SPLIT_COLORS[k], markeredgewidth=1.4,
                  label=f'split: {k}') for k in ['within-subject', 'cross-subject', 'unclear']]
handles += [Line2D([], [], marker='o', ls='', markerfacecolor='white', markeredgecolor=COLORS['gray_700'], label='author-defined evaluation'),
            Line2D([], [], marker='v', ls='', markerfacecolor=COLORS['gray_700'], markeredgecolor=COLORS['gray_700'], label='named benchmark (EEG-Bench)'),
            Line2D([], [], ls=':', color=COLORS['chance_line'], label='chance level'),
            Line2D([], [], ls='', marker='$\u2020$', color=COLORS['gray_900'], label='row carries a caveat (see caption)')]
fig.legend(handles=handles, loc='lower center', ncol=4, frameon=False, bbox_to_anchor=(0.5, 0.0), fontsize=FONT_PT['annotation'])
fig.tight_layout(rect=(0, 0.07, 1, 1), h_pad=0.6)

# ---

save_figure(fig, '../fig_sec3_input_representation_head_to_head.png')
print('saved ../fig_sec3_input_representation_head_to_head.png')
```
:::

The single-arm results that cannot speak to a representation effect are listed separately, with their protocol tags, so that their headline values are not read as contrasts.

| Study | Input representation | Reported value | Split | Evaluation |
|---|---|---|---|---|
| {cite:t}`Aljanabi2025connectogram` | coherence connectogram image, ResNet | 99.33% accuracy, three-class | cross-subject (subject-wise k-fold) | author-defined |
| {cite:t}`Alanazi2026learning` | oscillatory-mode tokens, transformer | F1 70.76%, CHB-MIT (abstract) | cross-subject (patient-independent) | author-defined |
| {cite:t}`Li2020novela` | time-frequency images at electrode coordinates | 88.62%, 92.28%, 96.86% (abstract) | unclear (10-fold) | author-defined |
| {cite:t}`Suva2026inner` | sensor/source hybrid | 39.48% (4-class), 20.60% and 25.53% (8-word) (abstract) | within-subject | author-defined |
| {cite:t}`Dai2025time` | fused time and frequency branches | 89.72% (12-class); 72.11% and 82.50% (40-class) (abstract) | cross-subject | author-defined |
| {cite:t}`Banville2021uncovering` | self-supervised features, linear probe | 72.3% balanced accuracy, five-class sleep | unclear | author-defined |

Within-representation choices are where the clearest controlled effects sit. Keeping the complex spectrum rather than its magnitude raised user-independent SSVEP accuracy from 73.5% to 81.6% with the same CNN, though user-dependent training remained more accurate {cite:p}`Ravi2020comparing`. On a neural time-series benchmark, a linear probe on STFT magnitude reached AUROC 0.8621 against 0.7633 on raw voltage, and frozen self-supervised features added only a little, at 0.8728 {cite:p}`Morello2026self`. In intracranial recordings under patient-level cross-validation, swapping the time-frequency transform under a fixed VGG19 left the STFT model trailing its Superlets counterpart by over 13% {cite:p}`Fu2026localizing`. Fixing the front-end filters to Morlet wavelets beat learnable convolutions, 71.00% against 63.15%, but omitting the two-stage training schedule cut accuracy to 47.38% {cite:p}`Choi2026unified`. In an EEG-EMG grasp decoder, a graph network's apparent advantage shrank from 0.643 to 0.568 once input bandwidth was harmonised with the classical decoders {cite:p}`PintoNeto2026architecture`. That last result shows how an input-side difference can masquerade as an architectural gain.

Learned front ends have tried to dissolve the raw-versus-feature choice altogether. A learned scaling layer extracts spectrogram-like features from raw EEG {cite:p}`Hu2021scalingnet`. Adaptive filter banks learn band cut-offs and remove manual band selection {cite:p}`Zhang2024adaptive`. Generalised-Gaussian filters keep the learned representation inspectable as centre frequency and bandwidth {cite:p}`Ludwig2024eegminer`, and learning CSP features across multiple time windows and frequency bands reframes the CSP front end {cite:p}`Miao2021learning`. In sleep staging, compact models on raw single-channel EEG matched heavier spectrogram-image pipelines {cite:p}`Supratak2020tinysleepnet, Eldele2021attention`. On motor execution data, a one-layer CNN trained without smoothing beat a deeper model, so neither extra depth nor that smoothing step helped {cite:p}`Farghaly2021evaluation`. Each of these is a single-study, unreplicated result. In the other direction, engineered or transformed inputs still win specific contests:

- wavelet time-frequency input with a vision transformer reached AUC 0.940 against 0.746 for a spectrogram CNN in seizure prediction across scalp and intracranial data {cite:p}`Hussein2022multi`;
- gradient-boosted trees on multitaper spectral features matched or beat deep baselines for Parkinson's classification under subject-wise cross-validation {cite:p}`Avola2025benchmarking`;
- discretised microstate tokens beat continuous-input CNN and transformer baselines for subject-independent emotion recognition, at 82.22% {cite:p}`Ye2026brain`.

On a shared input, classical classifiers can also tie deep ones: a random forest trained directly on filtered infant EEG matched a deep model for artefact detection, .873 against .881 balanced accuracy {cite:p}`Kemmerich2025evaluating`.

Compression and transformed inputs are also chosen for deployment rather than accuracy. Depression classification held at 90.2% after an 89.30-fold compression ratio under leave-one-subject-out {cite:p}`RezakhaniTaleghani2026machine`. A dimensionality-reducing transform cut on-device latency while costing emotion accuracy two points, 79.9% raw against 77.9% {cite:p}`Popa2026end`. Collapsing a 3D spatial-spectral input to 2D saved parameters but degraded every seizure-prediction metric {cite:p}`Meng2025robust`. Square topographic images waste about 30% of their pixels outside the scalp disc {cite:p}`Faremi2026integrating`, and two representations of the same resting-state recording—microstates and phase-based connectivity states—disagreed about whether a preceding motor task changed anything {cite:p}`Rosjat2024previous`.

The band-sweep row of {numref}`fig-sec3-input-representation-head-to-head` deserves its own caution. On the ImageNet-EEG paradigm, keeping only 55–95 Hz gave 48.1% accuracy against 19.7% for 5–32 Hz, and lengthening the analysis window from 20–240 ms to 20–460 ms raised accuracy from 39.4% to 48.1% {cite:p}`Palazzo2021decoding`. A competing analysis argues that block-design results on this paradigm classify temporal autocorrelation rather than stimulus-related activity, and that a random codebook performs as well {cite:p}`Li2020perils`. Both papers are contested. When the strongest band is high gamma, which the competing analysis and the figure caveat both leave open to non-neural and temporal-order confounds {cite:p}`Li2020perils`, a large representation effect is a warning before it is a finding.

(sec-input-representations-preprocessing-images-tokens)=
## Images, tokens and the representation claims of pretrained encoders

Recasting EEG as an image was a common route to borrowing computer-vision backbones, and its headline numbers are among the highest in the literature. They are also among the most protocol-dependent. {cite:t}`Liang2023convolutional` mapped electrodes onto a topographic grid before convolution and raised DeepConvNet accuracy by 6.54% on average, from 84.21% to 90.75%, under within-subject training. The same gain did not survive cross-subject training. The paper also found that interpolating empty grid cells performed worse than filling them with zeros, a detail that has not been replicated. A survey of emotion recognition reaches the general form of this result: topographic and connectivity-map inputs reach 90% or higher in subject-dependent settings on DEAP and SEED and decline significantly under cross-subject validation {cite:p}`Flower2026eeg`. Topographic power maps scored by image-similarity features reported 99.34% seizure-detection accuracy with the partition unit unstated {cite:p}`Rathod2026topographic`, and coherence connectograms fed to a ResNet reported 99.49% {cite:p}`Aljanabi2025connectogram`. Only the second can be placed on a protocol axis: it is reported under subject-wise k-fold cross-validation, so it is a cross-subject figure on a small three-class cohort, notable as such and unreplicated. On a related three-class dementia problem, a convolutional transformer reports 97.22% under leave-one-subject-out on 36 subjects, and deepening its transformer raised the parameter count to 655.8K without a significant gain {cite:p}`Suffian2026eegdecoder`.

Image inputs do earn their place where the comparison is controlled. Topographic scalp maps with a recurrent model were designed so that recordings from different EEG systems could be combined, which a flat channel vector prevents {cite:p}`Zhu2022topographynet`. Placing time-frequency features at true electrode coordinates improved motor-imagery recognition over earlier image representations {cite:p}`Li2020novela`. Combining a raw time-domain pathway with a topographic frequency-domain pathway beat either alone under the datasets' own leave-one-subject-out protocol {cite:p}`Angkan2026multidomain`, and fusing topographic maps with spectrograms gave a few points over a single-representation CNN {cite:p}`Angkan2026graph`. Spectrogram-space augmentation helped image-pretrained backbones under patient-disjoint group k-fold splits {cite:p}`Bhatti2024comparative`. Band-wise topographic video for workload classification has been evaluated under leave-one-subject-out with a window length chosen by sensitivity analysis {cite:p}`Abdelrahman2026hybrid`. Variational topographic embeddings with domain-adversarial regularisation generalised better across subjects than feature embeddings paired with the same classifier, though no random-initialisation control of the encoder was reported {cite:p}`Hagad2021learning`. Near-ceiling results from STFT spectrograms with runtime oversampling of seizure segments, 99.8% average sensitivity {cite:p}`Aadi2026effiformer`, and from a handcrafted entropy pipeline that does not state its subject split, 94.9% {cite:p}`Abrar2025enhanced`, read as signatures of protocol rather than of representation.

Tokenisation is the input-side innovation that the transformer era added, and its design choices are now measurable. The tokenisation and channel embeddings of BIOT, LaBraM and REVE are treated in {ref}`sec-self-supervised-foundation-models`; here the question is narrower, namely what controlled evidence says about the token itself. Per-channel tokenisation with flattened token sequences let one encoder ingest recordings with different channel sets, sampling rates and durations, and tolerate missing channels {cite:p}`Yang2023biot`. The same work reported that input duration affected downstream results. A learned neural tokeniser trained on Fourier-domain targets was the component that separated LaBraM from naive masked modelling on event classification, with balanced accuracy of 0.8140 on TUAB and 0.6409 on TUEV {cite:p}`Jiang2024large`. That paper also found linear probing markedly worse than fine-tuning, so its headline numbers depend on end-to-end adaptation more than on the frozen representation. Neither paper tests whether subject identity explains the gain. For BIOT the checklist reads: random-init control reported; subject-identity confound not reported; split-protocol match reported; baseline code and weights not reported; release terms not reported {cite:p}`Yang2023biot`. For LaBraM the random-init control is coded reported, because an appendix experiment trains the model from scratch without pretraining; the other four items are coded not reported, and the paper states a code release but gives no weights or licence {cite:p}`Jiang2024large`.

The pretraining target is a representation decision in its own right. Under EEG-Bench with frozen linear probing and an identical backbone, latent prediction raised the mean clinical score to 0.603 against 0.529 for raw-signal reconstruction, while leaving motor-imagery performance essentially unchanged {cite:p}`Panchavati2026laya`. Reconstruction-trained encoders also degraded faster under additive noise: at 10 dB SNR the latent-prediction model kept 91% of its clean accuracy against 78% for LaBraM. Ten times more pretraining data did not consistently help, with clinical means of 0.603 and 0.597. The checklist reads: random-init control not reported; subject-identity confound reported, through exclusion of downstream subjects from the pretraining corpus; split-protocol match reported; baseline code and weights not reported; release not reported. Other tokenisers argue from design rather than from controls:

- a spectral tokeniser over the discretised log power spectrum reached AUROC 0.926 for seizure detection {cite:p}`Bettinardi2025bioserenity`, with only the random-init control reported among the five checklist items, through a same-architecture model trained from scratch, and in unresolved tension with the latent-prediction result above, because it reaches state-of-the-art clinical results with a masked spectral-reconstruction objective under task fine-tuning on proprietary data with an undescribed split, so the two cannot be ranked;
- a dual-domain residual vector-quantised tokeniser is motivated by the loss of either transient or spectral structure in single-domain tokenisers {cite:p}`Cui2026brainrvq`;
- autoregressive next-token prediction over vector-quantised physiological streams trained on over 20,000 overnight recordings beat earlier sleep foundation models on most benchmarks {cite:p}`Carter2026hypnos`;
- patch tokenisation with alternating attention cut memory up to sixfold against standard self-attention {cite:p}`Bucagu2026cerebro`;
- vector-quantised frequency-domain tokens let one transformer absorb scalp and intracranial EEG, and raising the masking ratio dropped FNUSA F1 from 0.805 to 0.631 {cite:p}`Zhang2025crossa`;
- a shared vocabulary with text let one instruction-following model cover screening, event detection and sleep staging {cite:p}`Cong2025neurocognitor`;
- an audio-pretrained codec transferred to EEG once the signal was reframed to the codec's input constraints {cite:p}`Kastrati2026adapting`;
- routing channel dependencies through a centralised token is reported to raise accuracy on medical time-series benchmarks {cite:p}`Yu2026decentralized`.

Where token boundaries and axes are varied directly, the effects are large but unreplicated. A neural-state-aligned tokeniser raised silhouette scores to 0.81–0.85 against 0.33–0.48 for fixed-length windowing {cite:p}`ZulkifalAziz2026sedat`. Keeping channel, within-patch time and across-patch time as explicit axes gave a 4.3% relative improvement in average accuracy over the second-best of fifteen evaluated models under strict cross-subject evaluation {cite:p}`Su2026flattened`. A model that routes attention across channels within a temporal patch exceeded CodeBrain and CBraMod in balanced accuracy by +2.14% and +9.42% on imagined speech, under author-defined subject-disjoint splits {cite:p}`Ma2026trace`. Removing a spatio-temporal tokenisation module lowered accuracy in an emotion model {cite:p}`Eris2026lightweight`, and adaptive oscillatory-mode tokens and wavelet tokenisation have been proposed as alternatives to raw windows and spectrogram patches {cite:p}`Alanazi2026learning, Yu2026wmmrf`. Representation capacity sets its own ceiling: with a latent size of 512, a time-domain self-supervised encoder fell to 94.4% on a synthetic higher-frequency probe {cite:p}`AquilueLlorens2026spectral`. Noise type, not only noise level, governs degradation; ocular noise left parameter recovery near baseline (r = 0.81) while EMG-like noise dropped it to 0.53 {cite:p}`Cui2026neurodyn`. Contrastive encoders over short stimulus-locked epochs now feed semantic decoding, reaching 94.8% two-way zero-shot classification accuracy on ThingsEEG, averaged over ten subjects, while generating only category-level images {cite:p}`Chen2024necomimi`; a two-view encoder for brain-to-text generation improves some metrics over the strongest baseline and not others {cite:p}`Liu2026neural`. Geometry is a further axis: removing the Lorentz component of a hyperbolic attention encoder cost 19.75% of accuracy in its ablation {cite:p}`Bdeir2026latte`. Finally, channel-axis convolutional positional encodings are order-sensitive, so permuting an unchanged electrode set changes the representation {cite:p}`Han2025diverb`.

:::{margin} Provenance
**Source:** "Across 20 label permutations the encoder means are 0.488–0.506, showing that the probe does not produce ceiling values for arbitrary labels; ten balanced 88-versus- 88 draws remain at 1.000…" {cite:p}`Zare2026negative`
**Replication:** single study, unreplicated
:::

The most direct test of what pretrained representations encode is a negative one. {cite:t}`Zare2026negative` probed embeddings from five foundation models and found that every encoder identified the source dataset of a recording with AUROC 1.000, while shuffled labels gave means of 0.488–0.506. Embeddings therefore carry dataset identity at ceiling. Whether that identity inflates clinical-benchmark accuracy is contested: a controlled corpus-overlap audit found no detectable accuracy advantage from corpus membership in the motor-imagery cases it could test, and did not test clinical benchmarks {cite:p}`Li2026corpus`, a dispute treated in {ref}`sec-self-supervised-foundation-models`. The same paper documented that pretraining corpora overlap universally with the TUAB evaluation corpus; TUH supplies 44% of REVE's pretraining data. It also reported a standardised benchmark in which, on Sleep-EDF, the best foundation model reached 69.47% against 69.55% for the best traditional model. On the checklist, the random-init control is reported and cuts both ways. Pretrained REVE was above a fully random initialisation on CHB-MIT ictal detection and below it on CAUEEG dementia classification under a frozen probe, where random initialisation averaged 0.659 AUROC against 0.570 across three seeds. The subject- and dataset-identity item is contradicted, because the confound was measured and found maximal. Split-protocol match is reported, with the pipeline refitted inside each leave-one-subject-out fold. Baseline code and weights, and release terms, are not reported. This is a single-study, unreplicated result. It is one of very few analyses that measure identity encoding directly instead of assuming that subject-disjoint splits remove it; a leakage study of emotion decoding likewise found participant identity decodable from the same features used for decoding {cite:p}`Pandilova2026participant`.

Random-initialisation controls, where they exist, point both ways, and the pretraining benefit they do show sits mostly in low-label or matched-channel regimes. A paired random initialisation of the same architecture reached AUROC 0.8252 on one benchmark, so pretraining added no measurable gain there {cite:p}`Morello2026self`. Self-supervised features beat handcrafted ones by up to 5.6 balanced-accuracy points in the low-label regime, but the gap to full supervision shrank to about 1% with all labels {cite:p}`Banville2021uncovering`. In the other direction, a randomly initialised full architecture was ineffective where contrastive pretraining transferred across hardware and paradigms, which the authors tentatively read as a need for pretraining or enough data, although on the sleep dataset the supervised model was not outperformed {cite:p}`Kostas2021bendr`. Channel-agnostic contrastive pretraining reached 74.8% when pretraining and downstream channel configurations matched and 58.5% when they did not, and random representations reached at most 30% on five sleep stages, far below the pretrained encoders {cite:p}`Brusch2024comprehensive`. In age-matched datasets recorded with the same F3-M2 channel, pretraining, fine-tuning and training from scratch were indistinguishable in sleep staging; channel mismatch broke pretraining and required targeted training {cite:p}`VanDerAar2024deep`. The opposite result appears with natural-image pretraining: with the same EfficientNet-B0, pretrained weights gave 80.21% against 72.50% without them on BCI IV 2b, under an unstated split {cite:p}`Liu2025channel`. That result and the paired null above are not reconciled; they differ in what was pretrained, in dataset size and in split. Across benchmarks, whether a pretraining gain survives a matched random-init control is contested {cite:p}`Brusch2024comprehensive, Chen2026benchmarking, Jeon2026controlled, Hong2025samba, Avramidis2026braincodes, Fu2026layer, Thapa2026multimodal, Chau2026imindbench, Andre2026brainwidebench`, with from-scratch comparisons that are not architecture-matched or cover only added layers in two further studies {cite:p}`Wang2026benchmarking, Benfenati2024biseizure` and a review that summarises such comparisons {cite:p}`Kuruppu2026eeg`, a dispute treated in {ref}`sec-self-supervised-foundation-models` and {ref}`sec-reproducibility-reporting`. Across the papers discussed in this paragraph, the random-init item is reported and the subject-identity item is not. The table below gives the five checklist items for every pretraining or foundation-model claim discussed in this section.

| Study | Pretraining or representation claim | Random-init control | Subject identity | Split match | Baseline artefacts | Release |
|---|---|---|---|---|---|---|
| {cite:t}`Zare2026negative` | embeddings encode dataset identity; corpus overlaps TUAB | reported | contradicted | reported | not reported | not reported |
| {cite:t}`Helwan2026nomad` | montage-native encoder robust to electrode loss | reported | not reported | reported | reported | not reported |
| {cite:t}`Panchavati2026laya` | latent prediction beats raw-signal reconstruction | not reported | reported | reported | not reported | not reported |
| {cite:t}`Yang2023biot` | per-channel tokens accept variable montages | reported | not reported | reported | not reported | not reported |
| {cite:t}`Jiang2024large` | learned Fourier-target tokeniser drives the gain | reported | not reported | not reported | not reported | not reported |
| {cite:t}`Morello2026self` | paired random init matches pretraining on one benchmark | reported | not reported | not reported | not reported | not reported |
| {cite:t}`Banville2021uncovering` | self-supervised features beat handcrafted at low label counts | reported | not reported | reported | not reported | not reported |
| {cite:t}`Kostas2021bendr` | contrastive pretraining transfers across hardware and paradigms | reported | not reported | not reported | not reported | not reported |
| {cite:t}`Brusch2024comprehensive` | pretraining helps only when channel configurations match | reported | not reported | not reported | reported | not reported |
| {cite:t}`VanDerAar2024deep` | channel mismatch breaks pretraining in sleep staging | reported | not reported | reported | not reported | not reported |
| {cite:t}`Xiong2025eeg` | pretraining generally beats training from scratch | reported | not reported | reported | reported | reported |
| {cite:t}`Su2026flattened` | explicit-axis tokens beat flattened tokens | reported | not reported | reported | reported | reported |
| {cite:t}`Suva2026inner` | ten decoders, including a pretrained model, converge | reported | not reported | reported | reported | reported |
| {cite:t}`Shen2026benchmark` | supervised baselines remain competitive | not reported | not reported | reported | not reported | reported |
| {cite:t}`Sukhbaatar2026singlem` | single-channel encoder best under frozen features | not reported | not reported | reported | not reported | reported |
| {cite:t}`Han2025diverb` | montage-agnostic encoder beats a spectrogram decoder | reported | not reported | reported | not reported | not reported |
| {cite:t}`Chen2026benchmarking` | montage configuration separates foundation models | reported | not reported | reported | not reported | not reported |
| {cite:t}`Helwan2026diffeeg` | diffusion backbone beats published numbers | not reported | not reported | contradicted | not reported | not reported |
| {cite:t}`Klein2025flexible` | patched transformer needs augmentation to exceed chance | reported | not reported | contradicted | reported | not reported |
| {cite:t}`Xiang2026cross` | source-space projection enables cross-montage pretraining | reported | contradicted | not reported | not reported | not reported |
| {cite:t}`Bettinardi2025bioserenity` | spectral tokeniser at or above published state of the art | reported | not reported | not reported | not reported | not reported |
| {cite:t}`Cui2026brainrvq` | dual-domain vector-quantised tokeniser | reported | not reported | not reported | not reported | reported |
| {cite:t}`Carter2026hypnos` | autoregressive tokens improve with scale | not reported | not reported | reported | not reported | not reported |
| {cite:t}`Bucagu2026cerebro` | patch tokens with alternating attention | reported | not reported | not reported | not reported | not reported |
| {cite:t}`Zhang2025crossa` | frequency-domain tokens absorb scalp EEG and iEEG | reported | not reported | reported | not reported | reported |
| {cite:t}`Cong2025neurocognitor` | shared EEG-text vocabulary for instruction following | not reported | not reported | not reported | not reported | not reported |
| {cite:t}`Kastrati2026adapting` | audio codec transfers to EEG | reported | not reported | not reported | not reported | not reported |
| {cite:t}`Ma2026trace` | within-patch channel attention beats CodeBrain and CBraMod | not reported | not reported | reported | not reported | not reported |
| {cite:t}`Bdeir2026latte` | hyperbolic encoder improves cross-subject accuracy | not reported | not reported | reported | not reported | not reported |
| {cite:t}`Hagad2021learning` | VAE topographic embeddings generalise across subjects | not reported | not reported | not reported | not reported | not reported |
| {cite:t}`Zhang2023ganser` | self-supervised GAN augmentation | not reported | contradicted | not reported | not reported | not reported |
| {cite:t}`Aadi2026effiformer` | pretrained vision backbone on STFT spectrograms | not reported | not reported | reported | not reported | not reported |
| {cite:t}`Abrar2025enhanced` | metaheuristic and rough-set feature selection with an SVM, no pretraining | not reported | not reported | not reported | not reported | not reported |
| {cite:t}`Tholke2026roadmap` | latent or source space enables montage agnosticism (perspective paper) | not reported | not reported | not reported | not applicable | not applicable |
| {cite:t}`Liu2025channel` | ImageNet weights help an EfficientNet on EEG | reported | not reported | not reported | not reported | not reported |
| {cite:t}`Hussain2026deep` | pretrained CNN-LSTM beats non-pretrained | reported | not reported | reported | not reported | not reported |
| {cite:t}`CamaretNdir2025eeg` | report-aligned pretraining beats task pretraining | reported | not reported | reported | not reported | not reported |
| {cite:t}`Miao2025satrans` | transformer trained from scratch without pretraining | not applicable | not reported | reported | not reported | not reported |
| {cite:t}`Wang2026spd` | covariance tokens from scratch beat pretrained baselines | reported | not reported | reported | not reported | not reported |

The table makes one gap obvious: the subject-identity item is reported for only one entry and contradicted for three. Only one foundation-model study measures dataset-identity encoding directly, and it finds the confound at its maximum {cite:p}`Zare2026negative`; participant identity has also been measured directly in a non-pretrained emotion pipeline {cite:p}`Pandilova2026participant`. Elsewhere, benchmarks that re-run foundation models under dataset-aware preprocessing and subject-disjoint cross-validation find supervised baselines still competitive {cite:p}`Shen2026benchmark`, and ten decoders spanning five architecture families, including a 25-million-parameter pretrained model, converged to the same narrow accuracy band once preprocessing and protocol were held fixed {cite:p}`Suva2026inner`. This is contested. Under a unified benchmark with random-initialisation controls, pretraining generally outperformed training from scratch, especially on complex tasks such as SEED-V and BCIC-2A {cite:p}`Xiong2025eeg`. Both studies report random-init controls and subject-independent splits, so the disagreement is not obviously a split-protocol artefact; paradigm and task difficulty remain uncontrolled, and the question is unresolved. A diffusion-pretrained backbone reported AUROC 0.922 on TUAB against 0.902 for LaBraM, but the paper itself states that the LaBraM figure is taken from publication, not re-run {cite:p}`Helwan2026diffeeg`. A critical review of ten early foundation models judged their evaluations too heterogeneous to assess off-the-shelf utility {cite:p}`Kuruppu2026eeg`, and an EEG-only model with about 6% of the parameters retained 99.27% of a multimodal model's accuracy {cite:p}`Samanta2026multimodal`. Same-architecture controls favouring pretraining exist for some claims {cite:p}`DelPup2025self, Liu2025channel, Hussain2026deep`, whereas a report-aligned encoder was matched or beaten by a randomly initialised task network once labels were plentiful {cite:p}`CamaretNdir2025eeg` (see {ref}`sec-self-supervised-foundation-models`). Pretraining can also be declined outright: a sparse-attention transformer trained from scratch reached 84.72% on BCI IV-2a under a cross-session, within-subject protocol {cite:p}`Miao2025satrans`. The pretraining question proper belongs to {ref}`sec-self-supervised-foundation-models`.

(sec-input-representations-preprocessing-channels)=
## Channel handling and montage

Montage handling is a first-order representation decision. The strongest evidence comes from three independent groups working on different tasks, montages and model families. It points one way. A model built for a fixed channel set loses heavily when the set changes, while a model that represents channel identity explicitly loses a few points. In sleep staging, U-Sleep was designed for exactly one EEG and one EOG channel, and swapping their order cut macro F1 by 0.160–0.203 {cite:p}`Grieger2026anysleep`. A channel-attention model that accepts arbitrary montages stayed within 0.726–0.760 across all two-channel configurations, under subject-disjoint, author-defined evaluation. A model trained on mixed montages reached 76.9% when tested on a 23-channel montage, against 57.2% for a model trained on 128 channels and tested on the same sparse set {cite:p}`Truong2023deep`. The abstract of a montage-native clinical encoder reports mean AUROC falling only from 0.942 to 0.891 with just 5 of its 19 electrodes retained {cite:p}`Helwan2026nomad`. Montage choice matters even for channel-flexible models: one unified benchmark ranked models separately for bipolar and non-bipolar settings, and foundation models beat task-specific supervised baselines on most tasks, particularly under non-bipolar settings {cite:p}`Chen2026benchmarking`.

:::{margin} Provenance
**Source:** "…performance decreased substantially when deviating from this design choice by swapping the order of EEG and EOG channels (average macro F1 decrease of 0.160–0.203…)" {cite:p}`Grieger2026anysleep`
**Replication:** independently replicated
:::

The same evidence revises an older claim about how many channels are worth having. {cite:t}`Chambon2018deep` found that adding spatial context no longer improved sleep-staging accuracy once several well-distributed EEG channels were used, and that temporal context helped up to a point and then hurt. Eight years later a channel-agnostic model kept gaining with additional channels {cite:p}`Grieger2026anysleep`. The two architectures differ in how they handle the montage, so the ceiling may belong to fixed-montage models rather than to the signal.

:::{admonition} Evidence Conflict
:class: warning
**Is there a channel-count ceiling in sleep staging?** {cite:t}`Chambon2018deep` report that accuracy "does not improve once we have 6 well distributed channels" for a fixed-montage convolutional model. {cite:t}`Grieger2026anysleep` report that macro F1 "increased with the number of available EEG channels, reaching 0.771 when six EEG and one EOG channels were provided", and attribute the difference to dynamic multi-channel handling. Both use subject-disjoint, author-defined evaluation, but the architectures and the montage mechanism differ. Status: partially resolved — the ceiling is probably a property of fixed-montage models.
:::

Handling missing or mismatched channels is now a method in its own right, and the choice of filler matters. With 32 channels, region-based pooling and spherical-spline interpolation gave mean AUC of 93.34% and 93.36%, while zero-filling collapsed to 76.82%, and the gap widened as the system got sparser {cite:p}`Tveitstol2024introducing`. When train and test montages share few channels, physics-informed field interpolation outperformed channel selection, spline interpolation and covariance imputation {cite:p}`Mellot2024physics`. Interpolation has a practical ceiling: when too many channels are bad, with a tenth given as an example, it can degrade the montage instead of repairing it {cite:p}`Razmara2026best`. A channel's signal is largely reconstructable from nearby electrodes and stays partly predictable even when they are excluded {cite:p}`Memar2026spatially`, and dense montages can be synthesised from sparse ones by conditioning generation on electrode positions {cite:p}`Chen2024only` or on topographic embeddings and a channel-relation graph {cite:p}`Yao2026geometry`. One regression model that reconstructs electrode signals reports per-subject reconstruction quality between r² 0.567 and 0.641 {cite:p}`GomezMorales2025eeg`. Merging repositories forces one channel template on all of them, which makes the template itself a modelling decision {cite:p}`Zanola2024bidsalign`. At the encoder level, projecting recordings through source space onto a target layout allowed pretraining across incompatible montages; the abstract reports gains of 12.1–15.4% on four target datasets under within-subject evaluation {cite:p}`Xiang2026cross`. A roadmap for MEG foundation models states the principle in modality-general terms: a latent or source-linked space is what lets one model ingest different sensor counts {cite:p}`Tholke2026roadmap`. A montage-agnostic pretrained encoder has also overtaken a linear spectrogram decoder under leakage-aware evaluation without pretraining on the benchmark corpus {cite:p}`Han2025diverb`.

Fewer channels often cost less than expected, but the result depends on how channels are chosen. Learned channel selection embedded in the network approached full-montage accuracy with 10 channels {cite:p}`Strypsteen2021end`. Subject-specific electrode choice added 2.19% at four electrodes and almost nothing at sixteen {cite:p}`Pan2026efficient`, and a leave-one-subject-out consensus ranking of filters pruned significantly worse than each subject's own ranking {cite:p}`Lee2026gradient`. With per-subject tangent-space alignment, reducing a high-density montage cost only 1.60–1.86% at 61 electrodes and 1.62–1.69% at 19 {cite:p}`LaiTan2025cross`, although whether such alignment yields transferable cross-subject structure is contested {cite:p}`Notaro2026alignment` (see {ref}`sec-transfer-generalisation`). For single-source localisation, optimal 6-electrode subsets matched or beat a montage of more than 200 channels in over 88% of synthetic and 63% of real cases {cite:p}`Soler2022automated`, an advantage that degraded as sources multiplied. For distributed resting-state networks the conclusion runs the other way: robust source-space network detection has been reported from 256-channel recordings, with the common 32- and 64-channel systems treated as insufficient {cite:p}`Liu2017detecting`. The scopes differ, discrete sources against distributed networks, so how many electrodes a source-space model needs is task-dependent and only partially resolved. Clinical and wearable studies converge on the same message:

- two- and four-channel montages matched or beat the full montage for cross-population Parkinson's detection once training populations were diverse enough, reaching up to 94.1% on held-out cohorts {cite:p}`Rasmussen2026robust`;
- a sixteen-channel, two-band signature preserved accuracy and held on an independent paediatric cohort {cite:p}`Sadi2026minimal`;
- a symmetry-aware model on 16 electrodes put 268 of 280 users above 70% inter-subject motor-imagery accuracy {cite:p}`PerezVelasco2022eegsym`;
- two-channel headband sleep staging reached 74% against 77% on full polysomnography {cite:p}`Casciola2021deep`;
- decile statistics of band-filtered EEG held up as channel count fell {cite:p}`Fernandez2025eeg`.

The counter-evidence shows that the cost of fewer channels is specific to task and dataset. Cutting the montage to three motor-cortex electrodes cost ShallowNet about 10% on BNCI2014001 under within-subject MOABB evaluation {cite:p}`Carrara2025geometric`. Overlapping-window FBCSP kept high accuracy with seven channels but was best with all twenty-two {cite:p}`Hwang2023improving`. Very short windows and sparse 10–20 subsets kept near-peak mental-state accuracy in one contested study {cite:p}`Koraganji2021performance`. Which single sleep channel is used changes F1 {cite:p}`Nazih2023influence`, and the same architecture scored 80% and 91% on two datasets, so the dataset can matter more than the derivation. A single-channel self-supervised encoder applied independently to each electrode gave the best frozen-feature performance under strict leave-one-subject-out evaluation {cite:p}`Sukhbaatar2026singlem`. Single-channel denoising benchmarks are built without a fixed channel count so that they apply across the diversity of EEG caps {cite:p}`Zhang2021eegdenoisenet`. In a matched within-subject comparison, the EEG branch was by far the weakest modality, 33.6 points below haemodynamic features on the same trials, 57.0% against 90.6% {cite:p}`Li2025brainfusion`. Multi-objective selection has even been reported to give higher seizure-classification accuracy with selected channel subsets than with all channels, with selection run per patient {cite:p}`Moctezuma2020eeg`. A leakage-controlled Parkinson's study argues that overlapping windows and subject overlap let models exploit patient-specific idiosyncrasies, and under held-out population testing reports lower accuracy than the above-95% figures common in that literature {cite:p}`Rasmussen2026channel`; the two remain in open conflict. A survey of 31 Parkinson's studies pooled a mean accuracy of 97.35 ± 3.46% from primary studies whose split protocols are not reported, and concluded that channel count and cleaning protocol do not matter {cite:p}`Maitin2022survey`. The nested-cross-validation study, which excludes patient-level leakage by construction, reports 80.6% (patient-disjoint; author-defined) and calls it state of the art {cite:p}`Rasmussen2026channel`. What accuracy is achievable once leakage is removed is only partially resolved.

(sec-input-representations-preprocessing-windows)=
## Windows, segmentation and sampling rate

Segmentation is usually described as preprocessing, but it determines what a test set can leak, and so it belongs with the input representation. The split definitions of {ref}`sec-datasets-benchmarks-evaluation` explain the mechanism; the input-side studies measure its size. When emotion trials were cut into windows and pooled, trial-level AUC rose from 0.71 to 0.91 and then fell to 0.455–0.565 once participants were held out {cite:p}`Pandilova2026participant`. The same paper cites a re-analysis of DEAP in which k-fold splitting after segmentation lifted accuracy from about 53% to over 90%. Window length alone carried ADHD accuracy from about 53% for full recordings to 96% for 20 s segments under an unclear split {cite:p}`Songhori2026adhd`. Denser overlapping segmentation raised mean balanced accuracy across 60 matched cells from 0.324 to 0.380, with the gains concentrated in within-participant and pooled-stratified evaluation instead of strict unseen-participant transfer {cite:p}`Booth2026benchmarking`. One group explicitly downgraded its own numbers to window-level separability because adjacent windows overlapped by 95.83% {cite:p}`Surya2026structured`. Random 80/20 splits of overlapping segments still produce emotion accuracies above 80% {cite:p}`Dong2025fdc`, and multi-scale segment clipping is still used for augmentation in depression detection without a clearly stated subject-level split {cite:p}`Wang2022eeg`.

Within-paper comparisons put a size on this segmentation premium:

- 0.995 balanced accuracy with segment leakage against 0.843 subject-independent for the same ADHD network, with inflation of up to 0.280 {cite:p}`Basol2026benchmarking`;
- 98.06% epoch-level accuracy under k-fold against 76.12% under leave-one-subject-out {cite:p}`Han2026configurable`;
- Cohen's kappa of 0.77–0.88 when classes were balanced before splitting against 0.19–0.26 under leave-one-subject-out for rest against mental arithmetic on EEGMAT {cite:p}`Sibisanu2026high`;
- 95.5% accuracy record-wise against 52.7% balanced accuracy under subject-independent testing on DREAMER, an external dataset {cite:p}`Eris2026lightweight`;
- 84.9% training against 59.1% test accuracy under an intersubject split, against chance at 33% {cite:p}`Rogelj2025estimation`;
- 70.15% within-subject against 47.38% cross-subject on BNCI2014001 for one backbone {cite:p}`Luo2026time`;
- 93.12% subject-dependent against 85.40% under leave-one-subject-out for one emotion model on SEED {cite:p}`Li2021novel`.

Most of these premiums exceed the controlled representation contrasts in {numref}`fig-sec3-input-representation-head-to-head`, and none of them involves a change of model. Over 96% of published seizure-prediction studies use splits that permit patient-level leakage, a figure one recent paper quotes from an earlier systematic review {cite:p}`Chen2026cg`, and cross-subject transfer is commonly described as costing 20–40 points against within-subject decoding {cite:p}`Zhang2025multidiffnet`. Leakage-aware designs now state their unit explicitly:

- a single 10 s window per subject, split at subject level {cite:p}`Tveitstol2024introducing`;
- test subjects held out at subject level {cite:p}`Rommel2021cadda`;
- patient-level cross-validation {cite:p}`Fu2026localizing`;
- preprocessing and feature selection fitted inside the cross-validation loop {cite:p}`Lee2026eeg`.

Challenge specifications now define the training, validation and test split and an overall scoring rule {cite:p}`Aristimunha2025eeg`. Cross-subject evaluation is the required protocol whenever generalisation is the stated goal {cite:p}`Razmara2026best`. Dataset-based partitions have become common in self-supervised work, which changes what reported numbers mean {cite:p}`Li2026deep`. Under subject-disjoint partitions, Parkinson's detection sits near 78.45% median balanced accuracy {cite:p}`DelPup2025transformeeg`, far below near-perfect segment-level figures.

Window length and sampling rate are tuned hyperparameters more often than reported ones. Classification was stable across a fourfold change of epoch length in one study {cite:p}`Li2020effectiveness`, but in another the best trial start relative to the cue differed between the ConvNets and FBCSP {cite:p}`Schirrmeister2017deepa`. Input duration changed downstream results in a channel-flexible transformer {cite:p}`Yang2023biot`. Learning which time window to decode improved eight motor-imagery backbones {cite:p}`Luo2026time`. Online decoding forces brief windows and reduces the evidence per decision {cite:p}`SediNzakuna2025real`; deep motor-imagery decoders that reach the low-to-mid 80s offline fell to about 70% online at 2 s windows. Downsampling to 250 Hz cost little artefact-detection sensitivity despite a twenty-fold shorter sequence {cite:p}`Fabietti2022abot`. In contrast, a 500 Hz to 128 Hz reduction was checked only by topographic and spectrogram comparisons, with no downstream accuracy control {cite:p}`AtheefGA2026estimating`. A large motor-imagery corpus that documents impedance checks and per-subject performance tiers shows the acquisition metadata that later deep-learning papers rarely report {cite:p}`Kaya2018large`.

(sec-input-representations-preprocessing-artefacts)=
## Artefact handling, filtering and normalisation

Adding preprocessing stages can raise deep-model accuracy substantially, but the controlled evidence points both ways. In workload classification, adding preprocessing stages raised the accuracy of three recurrent models by 14.08%, 13.36% and 4.52% over a minimally preprocessed scenario, under an unclear split {cite:p}`Kingphai2021eeg`. Regressing out auxiliary muscle and ocular electrodes raised SSVEP accuracy by 9% in 12 participants under leave-one-subject-out evaluation {cite:p}`Kolodziej2026improved`. Preprocessing also raised average performance in another study, though each subject's own signal-to-noise ratio explained up to 74% of the between-subject differences that no pipeline removed {cite:p}`Anders2023optimization`.

Whether non-cerebral activity is noise depends on the task. A learned soft weighting of ICA component categories assigned moderate importance to heart (0.60) and eye (0.47) components and reached 0.95 macro ROC-AUC against 0.84 for static ICA rejection in a clinical classification task under an unclear split {cite:p}`Gao2026dwl`. That argues for keeping what auxiliary-channel regression removes {cite:p}`Kolodziej2026improved`, and the disagreement is unresolved. A multichannel transformer artefact remover improved downstream BCI classification when its corrected signals were used for training {cite:p}`Chuang2025augmenting`, whereas artefact correction combined with rejection did not improve SVM and LDA decoding in the vast majority of cases {cite:p}`Zhang2025assessing`; the decoders differ, and that disagreement is also unresolved.

Minimal preprocessing also helps relative to raw input. In a benchmark of four architectures across six tasks, raw data were significantly worse than every preprocessed pipeline on the eye, Parkinson's and Alzheimer's tasks {cite:p}`DelPup2025more`. Only DeepConvNet's Friedman test across tasks was significant (p = 0.029). The authors explicitly decline to attribute the advantage of filtering to the pipeline itself. In a second analysis of the same work, filtering again ranked best on average, but the Friedman test was not significant. A subject-level ablation disagrees on where any residual value sits: adding filtering, clipping and channel masking did not improve on normalisation alone, and the full stack was statistically indistinguishable from it {cite:p}`Mishra2026eeg`. Whether filtering carries a residual advantage is therefore protocol-dependent and only partially resolved.

Cleaning beyond filtering is where the benefit becomes doubtful, and two other studies found little or no benefit from it. A comprehensive ICA and notch cleaning pipeline suppressed non-neural artefacts but left decoding accuracy comparable to a minimal normalisation-only baseline {cite:p}`Elichatiti2026effects`. For brain-age prediction, only two variants of one artefact-removal method consistently improved on doing nothing; the other seven methods produced significant gains in only 17 of 126 comparisons and were neutral or harmful on average {cite:p}`Hajhassani2026automated`. That study and the filtering benchmark above therefore disagree on whether cleaning beyond simple filtering pays off, and the conflict is unresolved. A large sleep model even dropped bandpass filtering after preliminary experiments showed no notable gain {cite:p}`Grieger2026anysleep`.

:::{admonition} Evidence Conflict
:class: warning
**Does ICA artefact rejection help deep decoding?** {cite:t}`Kang2024see` ran a factorial comparison of two decompositions, three rejection strategies, three datasets and three architectures under within-participant cross-validation and conclude that "the benefit from using IC-based noise rejection for decoding analyses is at best minor". {cite:t}`DelPup2025transformeeg`, under leave-N-subjects-out partitions on four Parkinson's datasets, report median accuracy of 66% with minimal filtering, 75% with independent-component rejection, and 67% once artefact subspace reconstruction is added. The disagreement tracks split protocol and task: within-participant BCI decoding, where subject-specific artefact structure may itself be informative, against cross-subject clinical classification, where it is nuisance. Both agree that cleaning beyond IC rejection does not help. Status: partially resolved.
:::

A cautious reading is that the benefit of ICA cleaning for deep decoders is unsettled. A factorial within-participant study found it at best minor {cite:p}`Kang2024see`. Under different protocols, gains of 9 median points have been reported for cross-subject Parkinson's detection {cite:p}`DelPup2025transformeeg`, and F1 improvements averaging 22.06–28.38% for healthy motor execution under an unstated split {cite:p}`Hu2025ica`; the second dispute is treated in {ref}`sec-interpretability-validity`. The classical case for automated ICA rests on agreement with experts, not on downstream deep decoding. A fully automatic detector largely matched expert component classification, agreeing on 95.2% of the data variance {cite:p}`Mognon2011adjust`. A linear classifier over six features automated component selection {cite:p}`Winkler2011automatic`, and a guideline review named second-order-statistics ICA as the safest default when nothing is known about the contaminants {cite:p}`Uriguen2015eeg`. Even there, the right method depends on artefact class: canonical correlation outperforms ICA for muscle artefacts because EMG lacks a stereotyped topography {cite:p}`Jiang2019removal`. A CNN replacement cut processing time per subject from 332.73 s with ICA to 4.86 s {cite:p}`Avital2025optimizing`. None of these studies varies cleaning while holding a deep decoder fixed, which is the comparison that matters here. The confound analyses in {ref}`sec-interpretability-validity` bear directly on whether artefact removal should help: if a decoder exploits artefact, cleaning lowers its apparent accuracy while improving its validity.

Cleaning also removes signal, and several studies now measure how much. Denoisers removed 35–59% of raw RMS even in quiet-baseline windows with little visible artefact {cite:p}`Bindra2026capacity`. The same work showed reconstruction quality saturating at 3–6.5K parameters, far below the millions used by published denoisers, most of which lack public code. Artefact-removed "clean" EEG loses high-frequency spectral content that semi-synthetic reinjection preserves {cite:p}`Akama2026ssdlabeler`. A review argues that blind source separation applied indiscriminately removes neural signal along with artefact {cite:p}`Li2026deep`, which the energy-removal and clean-segment measurements here bear out for denoisers and global correction {cite:p}`Bindra2026capacity, Nyanney2026detection`, and noise-related and emotional features overlap in the theta band {cite:p}`Dong2025fdc`. Selective cleaning is the consistent remedy:

- correcting only detector-flagged windows kept clean-segment correlation above 0.987, against values as low as 0.39 for global CCA removal {cite:p}`Nyanney2026detection`;
- denoising every epoch reduced speller decoding, while denoising 12.45% of flagged segments raised AUC by 0.327 {cite:p}`Shaikh2026multi`;
- annotating signal quality instead of deleting data retained more ERP segments without attenuating the ERP {cite:p}`Desjardins2021eeg`.

A learned denoising stage can even do something other than denoise. In one hybrid pipeline it lowered SNR by 5.22 dB while cutting epoch-to-epoch variance by 91.16%, acting as consistency regularisation {cite:p}`Kadayat2026hybrid`. Deep denoisers continue to multiply, although benchmarking them is limited by the absence of ground-truth clean EEG {cite:p}`Zhang2021eegdenoisenet`. Recent designs include:

- multi-scale separable convolution with variational latent encoding {cite:p}`Raj2025physiological`;
- supervised removal of MR gradient and ballistocardiogram artefacts {cite:p}`Shahriar2026supervised`;
- stationary wavelet decomposition feeding dual TCN-Transformer branches {cite:p}`Wang2026swtt`;
- image-to-image translation, which kept a correlation of 0.8247 with the clean signal at −7 dB SNR {cite:p}`Wang2024eeg`;
- two-stage denoise-then-classify networks for wearable montages {cite:p}`Farabbi2025two`.

Some generative pipelines deliberately skip notch and band-pass filtering so that artefact morphology survives {cite:p}`Arasu2025artifactgen`.

Filtering and referencing choices are not neutral either. Four accepted TMS-EEG artefact pipelines applied to the same recordings produced evoked responses whose waveforms at latencies under 100 ms correlated anywhere from 0.2 to 0.9 {cite:p}`Bertazzoli2021impact`. The IIR filter family changed SNR significantly while leaving band power unchanged {cite:p}`Pousti2026eeg`. High-pass cutoff strongly affected a downstream classifier and is rarely reported in enough detail to reproduce {cite:p}`BigdelyShamlo2015prep`. A personalised Gabor filter bank, a purely preprocessing-side change, has raised SSVEP accuracy on two datasets {cite:p}`Guo2026personalized`.

Normalisation is examined less often than filtering or artefact removal in the studies reviewed here, yet its effects can be large {cite:p}`Chen2026unified, Truong2025data`. The best normalisation strategy depended on the training paradigm rather than being universal, and the same paper notes earlier reports that automated cleaning such as autoreject reduced deep-model performance {cite:p}`Truong2025data`. Normalisation choice measurably changed transformer motor classification, more for executed than for imagined movement {cite:p}`Mattei2026effects`. The same review argues that z-scoring across channels stabilises training but may mask inter-individual amplitude differences {cite:p}`Li2026deep`. Strict within-fold normalisation of alpha/theta power-ratio, entropy, fractal-dimension and phase-locking features supports leave-one-subject-out affective classification {cite:p}`Iovane2026wearable`. Removing the normalisation stage and substituting a time-frequency prior still improved cross-subject RSVP decoding {cite:p}`Geng2026zmw`. One adversarial-training model normalises each input window by min–max scaling to [−1, 1] {cite:p}`Arasu2025artifactgen`. Small adversarial perturbations can make EEG decoders misclassify, and both white-box and black-box attacks can be detected {cite:p}`Chen2024adversarial`.

(sec-input-representations-preprocessing-augmentation)=
## Data augmentation under subject-disjoint splits

Data augmentation helps most where data are scarce. The broadest controlled comparison, under subject-wise cross-validation, found a 45% relative improvement over the unaugmented model on a training subset two to three times smaller than the original {cite:p}`Rommel2022data`. It also found several widely used transforms ineffective: sign flipping was equivalent to the unaugmented baseline, and sensor-rotation gains were not statistically significant. Class-wise automatic augmentation search did not deliver the expected gain over class-agnostic policies on sleep staging {cite:p}`Rommel2021cadda`. The low-data finding is independently replicated. Source-aliasing augmentation raised SSVEP accuracy by about 12% for eTRCA and 3% for TDCA with as few as two calibration trials {cite:p}`Luo2023data`. In a study that included a GAN on raw single-trial EEG, data augmentations significantly improved 70% of analyses at sample sizes of 30 and below while significantly impairing 4% {cite:p}`Williams2025eeg`. Self-supervised features show the same concentration of benefit in the low-label regime {cite:p}`Banville2021uncovering`, and a patched transformer exceeded chance on a small motor-imagery dataset only with time-shift augmentation {cite:p}`Klein2025flexible`.

:::{admonition} Evidence Conflict
:class: warning
**Large reliable gains, or small ones confined to low data?** {cite:t}`Rommel2022data` find several transforms indistinguishable from the unaugmented baseline under subject-wise k-fold cross-validation and locate the real gains in low-data regimes. {cite:t}`Zhang2023ganser` report that their framework "significantly outperforms existing GAN-based data augmentation frameworks with a large margin of over 8.0%", and an SVM gain of 2.97% on SEED, under a ten-fold split of randomly drawn samples that pools windows of the same subject across folds. The conflict is at least partly a split-protocol artefact; the numbers are not comparable. Status: open.
:::

{numref}`fig-sec3-augmentation-gain-by-split` sorts reported gains by split protocol, and the sorting carries the argument. Under within-subject splits, background-EEG mixing raised SSVEP accuracy of four deep models by 11.06–21.39% on one dataset and 4.81–25.17% on another {cite:p}`Yue2025augmenting`. Reliability-weighted bootstrap averaging raised ERP decoding from 68.35% to 71.25% at best {cite:p}`Jeong2025informed`. Under unclear or segment-level splits, the reported maxima reach 29.84% for Gaussian-mixture column exchange {cite:p}`Liao2025eeg`, 16% for GAN-generated trials {cite:p}`Williams2025eeg` and 15% for biophysically simulated motor imagery {cite:p}`Galvan2024neurophysiologically`. Time shift, amplitude scaling and noise addition gave at most about 2.06% and 4.07% where baselines were already high {cite:p}`Chen2026eeg`. Among the plotted rows, the one subject-disjoint paired estimate of augmentation against none is negligible.

:::{margin} Provenance
**Source:** "With the EEGNet decoder at 25% scarcity, the mean AUROC was 0.627 (95% CI 0.584–0.676) for real-only training and 0.637 (0.588–0.685) for ungated augmentation." {cite:p}`Choi2026trust`
**Replication:** contested
:::

{cite:t}`Choi2026trust` trained EEGNet on BCI-IV-2a at 25% data scarcity under subject-disjoint, author-defined evaluation. Mean AUROC was 0.627 for real-only training and 0.637 with ungated synthetic augmentation, with overlapping confidence intervals. The paired distribution showed a substantial probability that ungated augmentation harmed subject-disjoint generalisation, a risk that the mean hides. The other cross-subject row is a different comparison. A learned augmentation policy reached 72.72% balanced accuracy on Sleep-EDFX against 65.52% for the best single fixed augmentation, which measures policy search over augmentations, not augmentation over none {cite:p}`Lee2026rl`. The figure therefore supports the narrower reading: among its rows, large reported gains come from within-subject, unclear or segment-level splits and from "up to" maxima, while the only subject-disjoint estimate of augmentation against no augmentation is small. Outside the figure, subject-disjoint gains do exist, but they concentrate in low-data regimes {cite:p}`Rommel2022data` or come from single studies of generative augmentation {cite:p}`Fahimi2021generative, Torma2025generative` and of spectrogram-space masking and mixup {cite:p}`Bhatti2024comparative`.

:::{figure} ../figures/fig_sec3_augmentation_gain_by_split.png
:name: fig-sec3-augmentation-gain-by-split
:width: 100%
**Augmentation gains by split protocol.** Gain of augmented over comparator training as reported by each paper, in separate panels for within-subject (orange), cross-subject (blue) and unclear or segment-level (grey) splits; split definitions follow {ref}`sec-datasets-benchmarks-evaluation`. Paired rows are the difference of the two reported arms: {cite:t}`Jeong2025informed` +2.90 (71.25 − 68.35, weighted against uniform bootstrap), {cite:t}`Lee2026rl` +7.20 balanced-accuracy points (72.72 − 65.52, learned against best fixed policy; both arms taken from the paper's results) and {cite:t}`Choi2026trust` +0.010 AUROC on its own axis. Triangles are maxima stated by the source; bars for {cite:t}`Yue2025augmenting` are the stated range across four models on each of two datasets. All evaluation protocols are author-defined. No mean, median or regression is computed across rows or panels. † Rows carrying caveats: {cite:t}`Chen2026eeg` (segment-level split; n counts two-channel segments; partly intracranial data); {cite:t}`Choi2026trust` (n counts subject-disjoint runs); {cite:t}`Lee2026rl` (learned against fixed augmentation). Values for {cite:t}`Jeong2025informed`, {cite:t}`Choi2026trust` and {cite:t}`Lee2026rl` are paired arms (baseline vs augmented) and are plotted as differences, not as levels. The {cite:t}`Choi2026trust` gain is in AUROC units (+0.010, overlapping 95% CIs), not accuracy percentage points. Gains for {cite:t}`Chen2026eeg`, {cite:t}`Williams2025eeg`, {cite:t}`Liao2025eeg` and {cite:t}`Galvan2024neurophysiologically` are best-case 'up to' maxima across models, datasets or sample sizes, whereas {cite:t}`Yue2025augmenting` reports ranges of model-averaged gains (11.06–21.39% and 4.81–25.17% on its two datasets). Whether they are absolute or relative is not stated for {cite:t}`Liao2025eeg`, {cite:t}`Galvan2024neurophysiologically` and {cite:t}`Williams2025eeg` (abstract-only). Large gains come from within-subject or unclear/segment-level splits ({cite:t}`Chen2026eeg` uses segment-level 10-fold CV). The only subject-disjoint paired estimate of augmentation against no augmentation ({cite:t}`Choi2026trust`) shows a negligible mean gain. Hollow triangles mark percentage gains whose absolute or relative basis is not stated, so they are not on the scale of the point gains, and the shared x-range does not make gains comparable across panels. Panels are separated by split protocol and are not pooled. {cite:t}`Lee2026rl` compares a learned policy with a fixed augmentation, not augmentation with none.
:::

:::{dropdown} 📓 Figure code
```python
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from shared_style import COLORS, SPLIT_COLORS, FONT_PT, WIDTH_IN, apply_style_print, save_figure
apply_style_print()
df = pd.read_csv('../data/fig_sec3_augmentation_gain_by_split_data.csv')
print('rows:', len(df), '| studies:', df.cite_key.nunique())
print(df.groupby('panel', sort=False).study_label.count().to_string())

# ---

panels = ['within-subject', 'cross-subject', 'cross-subject AUROC', 'unclear / segment-level']
titles = {'within-subject': 'within-subject split (accuracy gain as stated by source)',
          'cross-subject': 'cross-subject (subject-disjoint) split (balanced-accuracy points)',
          'cross-subject AUROC': 'cross-subject (subject-disjoint) split (AUROC units)',
          'unclear / segment-level': 'unclear or segment-level split (gain as stated: points or %, not specified)'}
marker = {'up to (maximum)': '^', 'paired arms (best condition)': 'o', 'paired arms (learned vs fixed)': 'o',
          'paired arms (mean)': 'o'}
counts = [max(1, (df.panel == p).sum()) for p in panels]
print(dict(zip(panels, counts)))

# ---

fig, axes = plt.subplots(len(panels), 1, figsize=(WIDTH_IN['double_column'], 0.42 * sum(counts) + 2.4),
                         gridspec_kw={'height_ratios': [c + 0.9 for c in counts]})
for ax, p in zip(axes, panels):
    sub = df[df.panel == p].sort_values('order').reset_index(drop=True)
    auroc = p.endswith('AUROC')
    for i, r in sub.iterrows():
        y = len(sub) - 1 - i
        col = SPLIT_COLORS[r.split_protocol]
        if pd.notna(r.gain_low):
            ax.plot([r.gain_low, r.gain_high], [y, y], color=col, lw=2.2, solid_capstyle='butt')
            ax.plot([r.gain_low, r.gain_high], [y, y], ls='', marker='|', ms=9, mew=2, color=col)
            txt = f'{r.gain_low:g} to {r.gain_high:g}'
            xt = r.gain_high
        else:
            unspec = 'not stated' in str(r.unit)  # absolute vs relative unknown: hollow marker, not on the points scale
            ax.plot(r.gain, y, ls='', marker=marker[r.statistic], ms=7, color=('white' if unspec else col), mec=col, mew=1.4)
            txt = f'{r.gain:+.3f}' if auroc else (f'{r.gain:+.2f}' if r.statistic.startswith('paired') else f'{r.gain:+g}')
            xt = r.gain
        flag = ' \u2020' if r.row_status == 'flag_only' else ''
        ax.text(xt, y + 0.05, f'  {txt}; {r.statistic}', va='center', ha='left', fontsize=FONT_PT['annotation'],
                color=COLORS['gray_900'])
        ax.text(-0.02, y, r.study_label + flag, transform=ax.get_yaxis_transform(), ha='right', va='center',
                fontsize=FONT_PT['annotation'])
    ax.axvline(0, color=COLORS['gray_500'], lw=0.8)
    ax.set_ylim(-0.7, len(sub) - 0.3)
    ax.set_yticks([])
    ax.spines['left'].set_visible(False)
    if auroc:
        ax.set_xlim(-0.01, 0.06)
        ax.set_xlabel('gain in AUROC (augmented minus real-only)', fontsize=FONT_PT['axis_label'])
    else:
        ax.set_xlim(-2, 46)
        ax.set_xlabel('reported gain' + (' (balanced-accuracy points)' if p == 'cross-subject' else ' (as stated)'), fontsize=FONT_PT['axis_label'])
    ax.set_title(titles[p], loc='left', fontsize=FONT_PT['title'], color=SPLIT_COLORS['cross-subject' if 'cross' in p else
                 ('within-subject' if p == 'within-subject' else 'unclear')])
handles = [Line2D([], [], marker='o', ls='', color=COLORS['gray_700'], label='paired arms: difference of two reported values'),
           Line2D([], [], marker='^', ls='', color=COLORS['gray_700'], label="'up to' maximum stated by the source (points)"),
           Line2D([], [], marker='^', ls='', mfc='white', mec=COLORS['gray_700'], mew=1.4, label="'up to' maximum in %, absolute or relative not stated"),
           Line2D([], [], marker='|', ms=9, mew=2, ls='-', lw=2.2, color=COLORS['gray_700'], label='range of model-averaged gains across four models'),
           Line2D([], [], ls='', marker='$\u2020$', color=COLORS['gray_900'], label='row carries a caveat (see caption)')]
fig.legend(handles=handles, loc='lower center', ncol=2, frameon=False, bbox_to_anchor=(0.55, 0.0), fontsize=FONT_PT['annotation'])
fig.tight_layout(rect=(0.2, 0.07, 1, 1), h_pad=1.0)

# ---

save_figure(fig, '../fig_sec3_augmentation_gain_by_split.png')
print('saved ../fig_sec3_augmentation_gain_by_split.png')
```
:::

Generative augmentation reports larger gains, and most of them come from splits that do not separate subjects. A conditional DCGAN improved accuracy by 7.32% over a leave-one-out baseline in a diverted-attention condition {cite:p}`Fahimi2021generative`. DCGAN augmentation raised CNN accuracy by 12.6% and 8.7% on two motor-imagery datasets (split unclear; author-defined) {cite:p}`Zhang2020data`. Simulator-generated data raised Alzheimer's-versus-control accuracy from 91.6% to 94.5% {cite:p}`Bunterngchit2026neurosim`, though a classifier trained purely on simulated EEG mainly measures the simulator's separability. Generated-sample augmentation for emotion recognition improved accuracy {cite:p}`Luo2020data`, but the benefit was non-monotone in the number of generated samples, so the gain is tied to a tuned augmentation volume. Non-generative transforms report gains of similar size under unstated splits: channel-level recombination lifted EEGNet up to 8.3% above CSP-SVM trained on the same augmented data {cite:p}`Pei2021data`, and in an ablation augmentation contributed 7.33% accuracy against 1.74% for channel selection {cite:p}`Zheng2025motor`. Spectrogram-space masking and mixup {cite:p}`Bhatti2024comparative`, augmentation with cross-dataset transfer {cite:p}`PerezVelasco2022eegsym` and clipping with channel fusion {cite:p}`Wang2022eeg` extend the list. The weakest case is an end-to-end raw motor-imagery network whose abstract reports 88.4% and 88.6% on BCI Competition IV 2a and 2b, with at least three points from augmentation {cite:p}`Zhang2021eeg`. No split is stated, and those values sit above the 76.20% and 84.72% reported for BCI IV 2a under declared within-subject protocols {cite:p}`Mane2021fbcnet, Miao2025satrans`.

Sample realism is a separate question from decoding gain, and the two are often conflated. A progressively grown Wasserstein GAN produced single-channel EEG resembling real signals in time and frequency domain but did not test downstream decoding {cite:p}`Hartmann2018eeg`. Diffusion-generated EEG improved inter-subject classification, but sample quality traded off sharply against the number of sampling steps {cite:p}`Torma2025generative`. The spectral realism of GAN-generated EEG depended on the colour of input noise and on ERP-shaped penalties {cite:p}`Li2025evaluating`. Augmentation in independent-component space {cite:p}`Kang2022ica`, natural rather than synthetic noise {cite:p}`Gordienko2025effect` and class-targeted conditional GANs for minority clinical classes {cite:p}`Mutlu2025synthetic` all target realism or balance. A dissenting view holds that two-stage synthetic augmentation transfers artefacts and lacks realism, and that denoising and decoding should be learned jointly {cite:p}`Zhang2025multidiffnet`. Class balance alone moves reported accuracy: sleep-staging accuracy was higher on a balanced than on an unbalanced database {cite:p}`Sharma2021automatic`, so balance-oriented generators must be compared at matched class distributions. A review dates augmentation for deep EEG to roughly five years before 2020 and lists accuracy and stability gains as the typical claim {cite:p}`Lashgari2020data`. Evidence for augmentation at full data scale remains thin: the controlled gains concentrate in low-data regimes, and augmentation is also applied in studies that are not data-limited, where the evidence for it is thinnest.

Two further results extend input-side design to simulated and cross-species data. Biophysically informed simulation outperformed standard augmentation as a source of motor-imagery training data {cite:p}`Galvan2024neurophysiologically`, and a spectrogram input with domain-invariant training let a mouse sleep-scoring CNN transfer across cohorts, species and laboratories {cite:p}`Miladinovic2019spindle`. The first is independently replicated and the second is a single-study result; both use author-defined protocols. Scaling pretraining data helps less when the test is cross-subject than when it is within-subject {cite:p}`Chen2026benchmarking`, a pattern that recurs for several input-side interventions examined here.

Taken together, the input side of EEG deep learning changed more in form than in measured effect. Tokenisation, montage-flexible encoders and augmentation studied as an experimental variable are real changes since {cite:t}`Roy2019deep`, and montage handling in particular shows large, replicated effects. Elsewhere, controlled effects of representation, cleaning and augmentation range from a few points to more than ten within single papers, and few of them are replicated. Most are smaller than the segmentation and split-protocol premiums documented above, which exceed 20 points in several of the within-paper cases listed above. At least one comparison reverses between segment-wise and subject-wise evaluation {cite:p}`Geethapriya2026subject`, and others shrink, as when a gain obtained with within-subject training was not significant under cross-subject training {cite:p}`Liang2023convolutional`. Preprocessing is still too often unstated to rebuild. If the input side moved little once protocols are matched, the next candidate source of progress is the network itself. {ref}`sec-supervised-architectures` applies the same test to architectures: an architectural gain means little until it is shown under a matched split and evaluation protocol, with the input pipeline held fixed.
