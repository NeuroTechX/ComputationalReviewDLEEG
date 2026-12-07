(sec-transfer-generalisation)=
# Transfer, domain adaptation and generalisation across subjects, sessions and devices

{ref}`sec-cognitive-affective-monitoring` ended on a blunt result: once evaluation became subject-disjoint, reported performance fell in almost every affective and mental-state paper that measured both arms. That result turns a reporting question into a scientific one. If a decoder that looked near-perfect under a pooled split falls towards chance on a new person, something other than the target state was carrying the pooled score. The question then becomes what, if anything, transfers across subjects, sessions and devices, and why identity leaks through even when subjects are held out {cite:p}`Lin2026identity, Aggul2026window, Wang2024causes, Sibisanu2026high`.

This section argues that cross-subject, cross-session and cross-device generalisation is the central threat to the validity of deep learning on EEG. Three claims organise it. First, the gap between leaky and subject-disjoint evaluation recurs across laboratories and tasks, is large for several feature-based pipelines and trait labels, and is driven at least partly by subject identity {cite:p}`Ugail2026quantifying, Geethapriya2026subject, Duarte2026disentangling, Wang2024causes`. Second, subject identity is encoded strongly enough in EEG features and in foundation-model embeddings that a subject-disjoint split does not by itself rule out identity-driven gains {cite:p}`Lin2026identity, Kommineni2026aperiodic, Muhaimin2026riemannian`. In released foundation-model embeddings, spectral attribute leakage also survives subject-disjoint splits, although identity recovery for held-out subjects is not claimed {cite:p}`Tai2026pretrained`. Third, the remedies deliver gains that are real where they were measured but conditional on dataset, paradigm and pipeline. They include Euclidean and Riemannian alignment, test-time adaptation, parameter-efficient adapters and explicit identity modelling {cite:p}`He2020transfer, Xu2020cross, Lee2026test, Deng2026deft, Chen2026mindalign`.

(sec-transfer-baseline)=
## From a reporting choice to the central validity question

In the literature from 2010 to 2018 reviewed by {cite:t}`Roy2019deep`, the split between subjects was a coded reporting item (intra- or inter-subject), and many studies did not clearly describe the EEG data they used. In the data-items table released with that review, which codes each reviewed study on a fixed set of items, 156 rows are coded. Of these, 97 reported inter-subject evaluation, 40 intra-subject, 13 both and 6 did not state it; only 16 used leave-one-subject-out (LOSO) cross-validation. Pre-training of any kind appeared in 39 of 156 rows. Inter-subject evaluation was therefore already the majority label in 2018, but the label was loose. It covered pooled designs that let one person's trials sit on both sides of a split, and it was rarely paired with an audit of what the model had learned about the person.

Two of the seven anchor data-item dimensions on which that review coded each study changed most since then. On evaluation and baselines, LOSO and cross-dataset designs appear frequently in the transfer papers discussed in this section, and two community competitions made cross-subject transfer the explicit target. The BEETL 2021 competition set a sleep-staging task across subjects and a motor-imagery task across datasets. The second was harder because datasets, tasks, channel locations and sampling rates all varied, and the organisers' baseline scored 57.6% on the first task and 49.9% on the second {cite:p}`Wei2022beetl`. The EEG Foundation Challenge 2025 went further and separated cross-task from cross-subject transfer. Its first challenge defines the source domain as concatenated multi-task data from training subjects and the target domain as a specific task on unseen test subjects {cite:p}`Aristimunha2025eeg`. On training procedure, methods developed since then add Euclidean and Riemannian alignment, test-time adaptation and adapter-based fine-tuning of pretrained models to supervised training per dataset {cite:p}`He2020transfer, Bakas2023latent, Wang2025neurottt, Deng2026deft`. The competitions' handling of returning versus new participants is treated in {ref}`sec-datasets-benchmarks-evaluation`.

:::{margin} Provenance
**Source:** "In task 2, the variability across different data sets, tasks, channel locations, and sampling rates make transfer more challenging (table 1 )." {cite:p}`Wei2022beetl` (main text)
**Replication:** independently replicated
:::

The competitions also showed what kind of method won. In BEETL 2021 the winning entries relied on aligning latent distributions across subjects and datasets {cite:p}`Wei2022beetl`. One competition entry reported that statistical alignment raised the six-class sleep cross-validation unweighted average recall from 56.89% to 67.70%, with 65.55% on the final test set (cross-subject; BEETL 2021) {cite:p}`Bakas2022team`. The same team's latent-alignment work found that subject-level alignment raised subject-independent motor-imagery accuracy by about 3–8% across methods, with weaker significance for Euclidean alignment (cross-subject; author-defined) {cite:p}`Bakas2023latent`. Both numbers come from cross-validation inside the authors' own pipelines, so neither is a leaderboard score and neither can be set against MOABB or Open EEG Bench results. Together they establish the pattern that runs through this section: alignment helps on the benchmark where it was designed, and the size of the benefit depends on what was aligned to what.

A third change is the arrival of identity audits. Several papers now measure how well a model or its features identify the subject, and treat that measurement as a diagnostic for the transfer claim {cite:p}`Wang2024causes, Fdez2021cross, Muhaimin2026riemannian, Lin2026identity`. A survey of deep cross-subject methods argues that subject-dependent, segment-pooled evaluation introduces severe leakage, and that subject-independent evaluation exposes identity-based shortcuts {cite:p}`Li2026crossa`. It cites a standard convolutional network reaching 62.6% subject identification on 40 subjects, where chance is 2.5%. A review of non-stationarity in brain–computer interfaces adds that small, widely used datasets of about nine participants limit what can be learned about session-to-session and subject-to-subject shift {cite:p}`Cecotti2025non`. Neither review supplies new measurements. Both, however, frame the transfer question in terms that the empirical papers below can test.

(sec-transfer-leakage)=
## The leaky-to-strict gap within the same paper

The most direct evidence that subject identity inflates EEG decoding comes from papers that run the same pipeline twice, once with a leaky split and once with a subject-disjoint split. Within each such paper the comparison is clean, because data, model and metric are held fixed and only the partition changes. Across papers the comparison is not clean, because metric, cohort and model all change {cite:p}`Ugail2026quantifying, Aggul2026window, Sibisanu2026high, Zhou2026preventing`. {numref}`fig-sec9-leaky-vs-strict-same-paper` therefore draws each paper on its own metric and computes no pooled estimate.

The direction holds in every in-sample pair, but the size ranges from 0.041 AUC to about 35 points of balanced accuracy, and most pairs come from classical or feature-based models. On paediatric ADHD resting EEG, a random-forest pipeline on band-power features gave 95.59% balanced accuracy under random-window splitting and 60.98% under participant-disjoint evaluation of the same pipeline, a 34.61-point gap, and the same audit found a gap of similar size in a Parkinson's disease cohort {cite:p}`Aggul2026window`. On what appears to be the same 121-child ADHD cohort, segment-wise pooling lifted a support-vector machine to 90.0%, and subject-wise validation dropped it to 65.6% {cite:p}`Geethapriya2026subject`. In the same audit, however, end-to-end convolutional architectures showed minimal degradation, 2.5 percentage points. Whether deep networks resist segment-level leakage is contested: EEGNet was inflated by about 15–20 points under trial-wise cross-validation with augmentation in one cohort {cite:p}`Lee2023risk`, and a CNN reached 99.8% when segments were split without regard to subject identity and 53.0% cross-subject in another {cite:p}`Brookshire2024data`. These conflicts are presented in {ref}`sec-cognitive-affective-monitoring` and {ref}`sec-reproducibility-reporting`. For major depressive disorder, naive segment-level splitting gave logistic regression a subject-level AUC of 1.000, falling to 0.959 under the subject-wise split {cite:p}`Ugail2026quantifying`. For EEGMAT rest-versus-mental-arithmetic classification with a multilayer perceptron on 57 time-domain features, balancing before splitting gave kappa 0.77–0.88, with 45–47% of test items duplicated in training, and a correct random epoch split still gave kappa 0.29–0.58 {cite:p}`Sibisanu2026high`. Under leave-one-subject-out evaluation, kappa fell to 0.19–0.26, above chance but modest {cite:p}`Sibisanu2026high`. Every pair carries the same protocol tag: pooled versus cross-subject split, author-defined evaluation.

:::{margin} Provenance
**Source:** "In ADHD, random-window balanced accuracy was 95.59% ± 0.44%, compared with 60.98% ± 15.07% under participant-disjoint evaluation, a 34.61-percentage-point difference." {cite:p}`Aggul2026window` (main text)
**Replication:** independently replicated (second cohort in the same paper; same-dataset result in a second laboratory)
:::

What the pairs share is a label that is constant within a subject. {cite:t}`Wang2024causes` made this the experimental variable. Across four public datasets, tasks whose label is constant per subject lost 30.66% in F1 when evaluation moved from subject-dependent to subject-independent, whereas tasks whose label varies within each subject lost only 0.90%. The same models discriminated subjects at an F1 of 98.59%, higher than their F1 on the constant-label task itself. The implication is that a model can solve a trait-like label by identifying the person and recalling that person's label. The gap is smallest where labels change within the subject. Sleep staging on single-channel recordings lost only 3.4 percentage points in accuracy between intra- and inter-subject evaluation {cite:p}`Duarte2026disentangling`, a task in which every subject contributes every label.

:::{figure} ../figures/fig_sec9_leaky_vs_strict_same_paper.png
:name: fig-sec9-leaky-vs-strict-same-paper
:width: 100%
**Leaky versus subject-disjoint, within each paper.** (A) Paired dumbbells, faceted by metric, contrast a leaky test estimate (orange; segment-level, random-window or pooled split) with a subject-disjoint estimate (blue) on the same data and model {cite:p}`Ugail2026quantifying, Aggul2026window, Geethapriya2026subject, Sibisanu2026high`. (B) Papers that report only a decrease: an intra- to inter-subject accuracy change in healthy sleep {cite:p}`Duarte2026disentangling` and the F1 decrease, in absolute F1 points, from subject-dependent to subject-independent evaluation for single-class-per-subject (SCPS) and multi-class-per-subject (MCPS) tasks {cite:p}`Wang2024causes`. (C) A different leakage mechanism, patient overlap between two training stages, scored on an independent test cohort {cite:p}`Zhou2026preventing`. Pairs are within-paper leaky vs subject-disjoint contrasts, each on its own metric: AUC ({cite:t}`Ugail2026quantifying`), balanced accuracy ({cite:t}`Aggul2026window`, {cite:t}`Sibisanu2026high`), accuracy ({cite:t}`Geethapriya2026subject`), sensitivity at 99% specificity ({cite:t}`Zhou2026preventing`). They are not pooled across papers. {cite:t}`Aggul2026window` and {cite:t}`Geethapriya2026subject` appear to analyse the same 121-child ADHD dataset and are not independent. The leakage in {cite:t}`Zhou2026preventing` is between training stages, and both arms are scored on an independent test cohort, so its leaky arm is lower. {cite:t}`Sibisanu2026high` reports both arms as ranges over models: balanced accuracy 0.63–0.80 under a random epoch split and 0.58–0.67 under leave-one-subject-out evaluation. All protocols are author-defined; none is comparable with MOABB or Open EEG Bench results. The values of {cite:t}`Sibisanu2026high` are from its published version, whose numbers differ from those in its preprint abstract; the panel (B) sleep-staging values are stated in the abstract of their source, and all other values are from the main text.
:::

:::{dropdown} 📓 Figure code
```python
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from shared_style import COLORS, SPLIT_COLORS, apply_style_print, save_figure, add_panel_label

apply_style_print()
LABELS = {'Ugail2026quantifying': 'Ugail et al. 2026', 'Aggul2026window': 'Aggul 2026', 'Geethapriya2026subject': 'Geethapriya and Pattabiraman 2026', 'Sibisanu2026high': 'Sibisanu et al. 2026', 'Duarte2026disentangling': 'Duarte et al. 2026', 'Wang2024causes': 'Wang et al. 2024', 'Zhou2026preventing': 'Zhou et al. 2026'}  # author-year labels
src = pd.read_csv('../data/fig_sec9_leaky_vs_strict_same_paper_source_rows.csv')
tab = pd.read_csv('../data/fig_sec9_leaky_vs_strict_same_paper_plot_table.csv', dtype={'value_str': str})
print('source rows:', len(src), '| excluded rows: 0 | plotted values:', len(tab))
print('row status:', src['audit_row_status'].fillna('clean').value_counts().to_dict())
# check every plotted, non-derived value occurs in its source text
for _, r in tab.iterrows():
    s = src[src.cite_key == r.cite_key]
    txt = ' '.join(s['value'].astype(str)) + ' ' + ' '.join(s['value_source_sentence']) + ' ' + ' '.join(s['extra_fields_json'].fillna(''))
    assert str(r.value_str) in txt, (r.cite_key, r.value_str)
print('all plotted values found verbatim in source rows')

# ---

LEAKY = SPLIT_COLORS['pooled']
STRICT = SPLIT_COLORS['cross-subject']
fig = plt.figure(figsize=(7.2, 6.0))
gs = fig.add_gridspec(2, 3, height_ratios=[1.1, 1], hspace=1.0, wspace=0.8)

def dumbbell(ax, rows, xlabel, xlim):
    labels = []
    for y, (key, g) in enumerate(rows):
        g = g.set_index('arm')
        if 'strict_low' in g.index:  # both arms reported as ranges over models: draw two offset bars, no connector
            lo, hi = g.loc['leaky_low', 'value'], g.loc['leaky_high', 'value']
            slo, shi = g.loc['strict_low', 'value'], g.loc['strict_high', 'value']
            ax.plot([lo, hi], [y + 0.16, y + 0.16], color=LEAKY, lw=3.2, solid_capstyle='butt', zorder=2, alpha=0.85)
            ax.plot([slo, shi], [y - 0.16, y - 0.16], color=STRICT, lw=3.2, solid_capstyle='butt', zorder=2, alpha=0.85)
            ax.annotate(f"{g.loc['leaky_low','value_str']}–{g.loc['leaky_high','value_str']}", ((lo+hi)/2, y + 0.16), xytext=(0, 5), textcoords='offset points', ha='center', fontsize=7, color=LEAKY)
            ax.annotate(f"{g.loc['strict_low','value_str']}–{g.loc['strict_high','value_str']}", (slo, y - 0.16), xytext=(-4, 0), textcoords='offset points', ha='right', va='center', fontsize=7, color=STRICT)
            ax.text(xlim[0], y + 0.42, LABELS.get(key, key), fontsize=7, ha='left', va='bottom', color=COLORS['gray_700'])
            continue
        st = g.loc['strict', 'value']
        if 'leaky' in g.index:
            lk = g.loc['leaky', 'value']
            ax.plot([st, lk], [y, y], color=COLORS['slope_gray'], lw=1.0, zorder=1)
            ax.scatter([lk], [y], s=34, facecolor='white', edgecolor=LEAKY, lw=1.6, zorder=3)
            ax.annotate(f"{g.loc['leaky','value_str']}", (lk, y), xytext=(0, 6), textcoords='offset points', ha='center', fontsize=7, color=LEAKY)
        else:
            lo, hi = g.loc['leaky_low', 'value'], g.loc['leaky_high', 'value']
            ax.plot([st, lo], [y, y], color=COLORS['slope_gray'], lw=1.0, zorder=1)
            ax.plot([lo, hi], [y, y], color=LEAKY, lw=3.2, solid_capstyle='butt', zorder=2, alpha=0.85)
            ax.annotate(f"{g.loc['leaky_low','value_str']}–{g.loc['leaky_high','value_str']}", ((lo+hi)/2, y), xytext=(0, 6), textcoords='offset points', ha='center', fontsize=7, color=LEAKY)
        ax.scatter([st], [y], s=34, facecolor='white', edgecolor=STRICT, lw=1.6, zorder=3)
        ax.annotate(f"{g.loc['strict','value_str']}", (st, y), xytext=(0, -11), textcoords='offset points', ha='center', fontsize=7, color=STRICT)
        lab = LABELS.get(key, key) + ('\u2020' if key == 'Geethapriya2026subject' else '')
        ax.text(xlim[0], y + 0.42, lab, fontsize=7, ha='left', va='bottom', color=COLORS['gray_700'])
    ax.set_yticks([])
    ax.spines['left'].set_visible(False)
    ax.set_ylim(-0.6, len(rows) - 0.05)
    ax.set_xlim(*xlim)
    ax.set_xlabel(xlabel)

axA1 = fig.add_subplot(gs[0, 0]); axA2 = fig.add_subplot(gs[0, 1]); axA3 = fig.add_subplot(gs[0, 2])
dumbbell(axA1, list(tab[tab.panel == 'A_AUC'].groupby('cite_key')), 'AUC (subject level)', (0.9, 1.02))
barows = [(k, tab[(tab.panel == 'A_BA') & (tab.cite_key == k)]) for k in ['Aggul2026window', 'Sibisanu2026high']]
dumbbell(axA2, barows, 'Balanced accuracy (%)', (50, 100))
accrows = [(k, tab[(tab.panel == 'A_ACC') & (tab.cite_key == k)]) for k in ['Geethapriya2026subject']]
dumbbell(axA3, accrows, 'Accuracy (%)', (50, 100))
axA1.set_title('AUC', fontsize=9); axA2.set_title('Balanced accuracy', fontsize=9); axA3.set_title('Accuracy', fontsize=9)
add_panel_label(axA1, 'A', x=-0.08, y=1.22, fontsize=11)

# Panel B: deltas only (own metric per paper)
axB1 = fig.add_subplot(gs[1, 0]); axB2 = fig.add_subplot(gs[1, 1])
d = tab[(tab.panel == 'B_delta') & (tab.cite_key == 'Duarte2026disentangling')]
axB1.barh([0], d['value'], color=SPLIT_COLORS['multiple/paired'], height=0.35)
axB1.set_ylim(-0.8, 0.8)
axB1.set_yticks([]); axB1.set_title(LABELS['Duarte2026disentangling'], fontsize=8)
axB1.set_xlim(0, 10); axB1.set_xlabel('Accuracy decrease, intra- to\ninter-subject (pp)', fontsize=8)
axB1.annotate(d['value_str'].iloc[0], (d['value'].iloc[0], 0), xytext=(3, 0), textcoords='offset points', va='center', fontsize=7)
w = tab[(tab.panel == 'B_delta') & (tab.cite_key == 'Wang2024causes')]
axB2.barh([0, 1], w['value'], color=SPLIT_COLORS['multiple/paired'], height=0.45)
axB2.set_yticks([0, 1]); axB2.set_yticklabels(['SCPS', 'MCPS'], fontsize=7)
axB2.set_xlim(0, 40); axB2.set_xlabel('F1 decrease, subject-dependent\nto subject-independent (F1 points)', fontsize=8)
axB2.set_title(LABELS['Wang2024causes'], fontsize=8)
for y, (v, s) in enumerate(zip(w['value'], w['value_str'])):
    axB2.annotate(s, (v, y), xytext=(3, 0), textcoords='offset points', va='center', fontsize=7)
add_panel_label(axB1, 'B', x=-0.08, y=1.3, fontsize=11)

# Panel C: different leakage mechanism, both arms on an independent test cohort
axC = fig.add_subplot(gs[1, 2])
z = tab[tab.panel == 'C_stage'].set_index('arm')
xs = [0, 1]; vals = [z.loc['strict_isolation', 'value'], z.loc['leaky_between_stages', 'value']]
axC.plot(xs, vals, color=COLORS['slope_gray'], lw=1.0)
axC.scatter([0], [vals[0]], s=34, facecolor='white', edgecolor=STRICT, lw=1.6, zorder=3)
axC.scatter([1], [vals[1]], s=34, facecolor='white', edgecolor=LEAKY, lw=1.6, zorder=3)
for x, v, s in zip(xs, vals, [z.loc['strict_isolation', 'value_str'], z.loc['leaky_between_stages', 'value_str']]):
    axC.annotate(s, (x, v), xytext=(7, 0), textcoords='offset points', va='center', fontsize=7)
axC.set_xticks(xs); axC.set_xticklabels(['isolated\nstages', 'overlapping\nstages'], fontsize=7)
axC.set_xlim(-0.4, 1.6); axC.set_ylim(0, 1)
axC.set_ylabel('Sensitivity at 99% spec.\n(independent test cohort)', fontsize=8)
axC.set_title(LABELS['Zhou2026preventing'], fontsize=8)
add_panel_label(axC, 'C', x=-0.6, y=1.3, fontsize=11)

handles = [Line2D([], [], marker='o', ls='', mfc='white', mec=LEAKY, mew=1.6, label='leaky arm (segment / random-window split)'),
           Line2D([], [], color=LEAKY, lw=3.2, label='leaky range over models'),
           Line2D([], [], color=STRICT, lw=3.2, label='subject-disjoint range over models'),
           Line2D([], [], marker='o', ls='', mfc='white', mec=STRICT, mew=1.6, label='subject-disjoint arm'),
           Line2D([], [], color=SPLIT_COLORS['multiple/paired'], lw=5, label='reported decrease (delta only)')]
fig.legend(handles=handles, loc='lower center', ncol=2, frameon=False, bbox_to_anchor=(0.5, -0.11), fontsize=7)
fig.text(0.5, -0.15, 'Hollow markers: author-defined evaluation protocols.  \u2020 same 121-child ADHD cohort as Aggul 2026.', ha='center', fontsize=7, color=COLORS['gray_500'])

# ---

save_figure(fig, '../fig_sec9_leaky_vs_strict_same_paper.png')
print('saved ../fig_sec9_leaky_vs_strict_same_paper.png')
```
:::

Panel C of {numref}`fig-sec9-leaky-vs-strict-same-paper` shows why leakage must be defined by its path and not only by its outcome. {cite:t}`Zhou2026preventing` built a two-stage embedding-plus-transformer pipeline for outcome prediction after cardiac arrest. Strict patient-level isolation between the two training stages gave closely aligned validation and test results. Deliberately violating that isolation made validation look better while degrading the independent test set, where sensitivity at 99% specificity fell from 0.618 to 0.324. The sign is the reverse of panel A because both arms are scored on held-out patients, so the leak shows up as a loss in the honest estimate and not as an inflated one. The lesson generalises: pretraining, embedding extraction and fine-tuning are separate stages, and a subject can leak between any two of them.

The convergent evidence is broad. In a wearable deception-detection study, a compact residual network reached only 66.70% session-level accuracy on unseen subjects, about 30 points below the 99.94% window-level accuracy that a hybrid model obtained under a subject-dependent split with overlapping windows {cite:p}`Nicolescu2026deception`. In a high-density study of hypnotic susceptibility, occipital accuracy collapsed under LOSO to an AUC of 0.429, which the authors read as evidence that the high random-split accuracy reflected subject-specific fingerprints carried by posterior alpha {cite:p}`Wrobel2026region`. An attention-decoding SVM on STFT and connectivity features reached 86.27% under a pooled split and 72.27% under LOSO {cite:p}`Chen2025hybrid`. For Alzheimer's disease versus controls, a leakage-safe subject-level LOSO pipeline reached about 88% accuracy and beat classical baselines only when they were re-evaluated under the same LOSO protocol, rather than compared with their originally reported ten-fold numbers {cite:p}`Wang2026leakagea`. These studies differ in task, metric and recording system, so their magnitudes are not comparable. What they share is the direction of the change. Where label structure was varied directly, the change was largest for trait-like labels {cite:p}`Wang2024causes`. One wearable study reports the opposite direction: on three consumer-montage emotion datasets, subject-independent classification outperformed subject-dependent baselines, with valence at 86.8% (cross-subject; author-defined) {cite:p}`Anubhav2026energy`. Task, datasets and protocols differ from the deception study, so whether this is a genuine reversal or a protocol- or task-specific difference is unresolved {cite:p}`Anubhav2026energy, Nicolescu2026deception`.

The gap is not uniform, and three exceptions sharpen the argument. A multimodal tone-classification model lost only 2.98 points of accuracy from pooled K-fold to LOSO evaluation, while baselines lost more {cite:p}`Zhuang2026cat`. In naturalistic video tracking, a contrastive model beat a canonical-correlation baseline under LOSO, but the advantage disappeared when unseen segments of seen videos were held out and reversed when whole videos were held out with all subjects seen in training {cite:p}`Yao2026temporal`. Under the same leakage-controlled protocol on three imagined-speech corpora, LOSO decoding sat at chance and within-subject decoding only modestly above it {cite:p}`Adeika2026cross`. A small loss under subject hold-out is therefore not enough. Stricter protocols that also hold out stimuli or sessions can remove an advantage that subject hold-out left standing.

(sec-transfer-identity)=
## Subject identity in features and in foundation-model embeddings

The leaky-split evidence shows that identity can carry a score when a subject appears on both sides of the partition. A harder question is whether identity still shapes the result when subjects are held out. The answer from the representation-level audits is that it does, because the dominant structure in EEG features is often the subject and not the state {cite:p}`Ugail2026quantifying, Lin2026identity, Kommineni2026aperiodic, Fdez2021cross`.

At the level of hand-crafted features, subject identity accounts for most of the structured variance in spectral EEG features and stays stable across sessions and months {cite:p}`Ugail2026quantifying`. In cross-day biometric identification, blind Rank-1 accuracy without target-session calibration reached 44.82% for a support-vector machine. Target-session calibration raised it to 98.70%, with absolute improvements from +51.59 to +80.01 points across models (within-subject, cross-day; author-defined) {cite:p}`Chen2026interpretable`. Ordinal-pattern sleep features identified subjects at nearly twenty times chance, even though the same features staged sleep well on unseen subjects {cite:p}`Duarte2026disentangling`. Inside neural networks, participant identification from the last layer stayed at 33% and 31% for two- and three-category models with stratified normalisation, against a chance level of 20%; batch normalisation left it higher, at 41% and 59% {cite:p}`Fdez2021cross`. The person is therefore readable from the signal at every level so far examined.

Foundation-model embeddings concentrate this structure rather than removing it. The central audit is the identity trap reported by {cite:t}`Lin2026identity`. Using its released FMScope toolkit, it probed three pretrained transformers (LaBraM, CBraMod and REVE) on four small clinical and state resting-state cohorts (EEGMAT, ADFTD, SleepDep and Stress-DASS), using subject-disjoint five-fold cross-validation with three seeds (cross-subject; author-defined). In the frozen features the subject-variance fraction was 13–89 times a matched random-Gaussian null. Fine-tuning raised the subject-variance fraction in all 12 cohort-by-model pairs, by +10 to +63 percentage points, and rarely beat the frozen linear probe. The paper also re-ran a published stress headline of 0.9047 balanced accuracy under subject-disjoint cross-validation and found that it did not reproduce; the gap was about 45 points.

:::{margin} Provenance
**Source:** "across 12 (cell \times FM) frozen pairs the subject-variance fraction is 13–89 \times a matched random-Gaussian null; under fine-tuning, subject-variance fraction rises in all 12 pairs by +10 to +63 percentage points (pp)." {cite:p}`Lin2026identity` (main text)
**Replication:** single study, unreplicated
:::

The headline that failed to reproduce illustrates the mechanism. It appears to be that of {cite:t}`Wang2025theory`, who fine-tuned LaBraM on resting-state EEG from 18 graduate students recorded during a class session and reported a best-seed balanced accuracy of 90.47%, with 81.04% averaged across seeds against 53.76% without pretraining. Its split was pooled, and its replication status is contested. Both papers can be correct under their own protocols: the pooled number measures how well the model recognises recordings it has partly seen, and the subject-disjoint number measures how well it recognises a state in a new person. Only the second is the quantity a stress monitor needs.

Other audits converge on the same reading from different directions. Reconstruction-pretrained foundation models (LaBraM, CBraMod and CSBrain) show an aperiodic low-frequency spectral bias, and their frozen embeddings classify subject identity better than the task on BCI datasets {cite:p}`Kommineni2026aperiodic`. Released LaBraM embeddings leak spectral attributes that remain decodable for held-out subjects. A logistic-regression attacker reached five-class sleep-stage accuracy of 0.704 and balanced accuracy of 0.509 on held-out subjects, against balanced accuracy of 0.207 and 0.218 for random and permuted-embedding controls, and differential-privacy noise at utility-preserving settings did not remove the leak {cite:p}`Tai2026pretrained`. In stimulus-defined emotion datasets, published contrastive cross-subject encoders carry stimulus identity at six to fifteen times chance, and holding out stimuli jointly with subjects lowers balanced accuracy on FACED-2 by up to 26 points after permutation correction {cite:p}`Xu2026much`. The last result shows that identity is not the only shortcut: a shared stimulus can play the same role as a shared subject. Recording provenance is another. In a provenance stress test of physiological foundation models, a linear head fitted on paired EEG recordings while the recording reference co-occurred with diagnosis lost 0.20–0.22 AUROC when only that association was reversed on the same records and encoder. In the same audit framework applied to an ECG foundation model (ECGFounder, device metadata), removing a single rank-one direction cut excess vulnerability by 91%, beyond random controls, while utility stayed within the margin {cite:p}`Mussabayeva2026physiotrace`. The shortcut there is recording provenance, not subject identity.

These audits have a common consequence for evaluation. A subject-disjoint split removes the most direct route by which identity enters the test score, but it does not remove the subject axis from the representation, and it does nothing about labels that correlate with subject traits or about stimuli shared across subjects {cite:p}`Lin2026identity, Kommineni2026aperiodic, Xu2026much, Wang2024causes`. A paper that treats subject-disjoint splitting as sufficient to force universal patterns, such as the BENDR fine-tuning study that reported the first normalised RMSE below 1.0 (0.9799) in its zero-shot cross-subject suite {cite:p}`Jacques2026zero`, has therefore not yet tested the identity alternative. Whether models use the subject axis for the target decision, and not merely carry it, is taken up in {ref}`sec-interpretability-validity`. That section also covers subject-identity and sex decodability.

:::{admonition} Evidence Conflict
:class: warning
**Does subject identity dominate EEG representations?** {cite:t}`Lin2026identity` report that subject identity dominates the frozen features of LaBraM, CBraMod and REVE across four small clinical resting-state cohorts, and that standard fine-tuning amplifies this subject geometry in 12 of 12 cohort-by-model pairs. {cite:t}`Duarte2026disentangling` report that sleep-stage classification from ordinal-pattern features generalised well to unseen subjects, with accuracy decreasing only from 79.2% to 75.8% between intra- and inter-subject evaluation, although the same features also encode substantial identity information. The two papers differ in representation (self-supervised transformer embeddings versus hand-crafted statistical-complexity features) and in task (small clinical or trait contrasts versus sleep staging, where labels vary within each subject). The disagreement may therefore concern representation type and label structure, not EEG as such. **Status:** partially resolved. The foundation-model audit is a single, unreplicated study; the ordinal-pattern result has been independently replicated. Neither paper has tested the other's representation.
:::

(sec-transfer-identity-style)=
## Identity as style to remove, align or exploit

If subject structure is a dominant axis of the representation, a transfer method has three options. It can try to remove the axis, it can align subjects along it, or it can use it. The 2025–2026 literature tries all three, and the disagreement between them is the clearest sign that the field has not settled what subject information is for {cite:p}`Deng2026deft, Chen2026mindalign, Romani2025explicit, Wu2025brain`.

DEFT treats identity as style to be separated out. {cite:t}`Deng2026deft` first showed by probing that pretrained foundation-model embeddings make subject identity more linearly accessible. They then trained a disentanglement adapter on several pretrained foundation models across downstream datasets that include BCI Competition IV-2a, FACED, ISRUC-S1, MentalArith, BCIC-Speech and Mumtaz2016, all under subject-disjoint evaluation (cross-subject; author-defined). The adapter is reported to improve mean balanced accuracy across the 24 backbone–dataset cells, by 0.0460. An attention-control adapter isolates the contribution of the disentanglement objective. On MentalArith with CBraMod it reached 0.6017 against 0.7292 for DEFT, and on BCI IV-2a 0.4395 against 0.5579. The finding has been independently replicated. On the scrutiny checklist applied throughout this review, the paper reports the subject-identity confound, a matched split protocol and the availability of baseline artefacts, but no random-initialisation control and no complete release statement (the detailed rows are in {ref}`sec-self-supervised-foundation-models`).

:::{margin} Provenance
**Source:** "Across the 24 matched backbone–dataset cells, DEFT improves mean B-ACC by 0.0460, …" {cite:p}`Deng2026deft` (main text)
**Replication:** independently replicated
:::

MindAlign takes the alignment route on visual decoding. On the THINGS-EEG2 200-way zero-shot retrieval benchmark it reaches 54.1% Top-1 in the in-subject setting, and Top-1 accuracies of 7.8%–23.8% are reported in a separate setting {cite:p}`Chen2026mindalign`. Transferring all weights from a pretrained model gave the largest gain over training from scratch, +1.9 Top-1 points. The distance between the two settings is the distance alignment is meant to close, and the transfer gain is small next to it. The paper reports a random-initialisation control and a matched split, but not the subject-identity confound, baseline artefacts or a release licence. It is evaluated within subject, so its headline number is not a cross-subject result; the finding has been independently replicated.

Other methods condition explicitly on identity instead of removing it. {cite:t}`Romani2025explicit` conditioned a pretrained ERP decoder on a subject identifier, by projection or by FiLM-style feature modulation, and evaluated it on unseen subjects with minimal calibration under LOSO. {cite:t}`Tao2026personal` fitted a personal adapter per user on three foundation models. In 54 two-session subjects, the first-day adapter still beat other users' adapters on the second day for all three models, by +2.92 points for CBraMod. Part of the personalisation gain is therefore user-specific and survives across sessions. {cite:t}`Sarhane2026stacked` split adaptation into a shared global adapter and per-subject LoRA adapters, but evaluated on pooled random trial splits and required subject identity at inference. These designs make the subject explicit, which is more honest than leaving it implicit. They also make the benefit depend on the subject having been seen, which a calibration-free deployment does not allow.

:::{admonition} Evidence Conflict
:class: warning
**Is subject structure in foundation-model embeddings a confound or a resource?** {cite:t}`Deng2026deft` report that "pretrained EFM embeddings make subject identity more linearly accessible" and treat that identity as style to be separated out by a disentanglement adapter, with a mean balanced-accuracy gain of 0.0460 over vanilla fine-tuning across 24 cells. {cite:t}`Wu2025brain` report that "the frozen embedding geometry of a pretrained BFM encodes inter-subject compatibility that can guide source retrieval", using it to choose source subjects for a lightweight EEGNet; in ablation, combining distribution- and feature-level alignment reached 85.12% and 76.04% on two motor-imagery datasets, and source selection added 1.04% and 2.37%. The two differ in the role given to subject information (nuisance versus transferability prior), in the adaptation recipe (adapter on the foundation model versus EEGNet with the foundation model as a frozen selector) and in task coverage (24 backbone–dataset cells versus two motor-imagery datasets). **Status:** open. Neither paper tests the other's use of the same geometry.
:::

The two uses are not logically exclusive. An axis that predicts who a person is can also predict which other people resemble them, and both papers exploit subject structure in frozen foundation-model embeddings, one by probing its linear accessibility {cite:p}`Deng2026deft` and the other by using its geometry for source retrieval {cite:p}`Wu2025brain`. Identity audits of the same model families point to the same structure {cite:p}`Lin2026identity, Kommineni2026aperiodic`. What remains unresolved is whether removing the axis or selecting along it gives better transfer under a common protocol. No study cited here runs both on the same data.

(sec-transfer-eegmat)=
## One backbone, one dataset, several answers

Protocol dependence is sharpest when the same pretrained backbone is evaluated on the same dataset by different groups. {numref}`fig-sec9-eegmat-fm-vs-baseline` collects EEGMAT mental-arithmetic results for CBraMod together with BCI Competition IV-2a motor-imagery results, each in its own panel {cite:p}`Wu2025adabrain, Deng2026deft, Sibisanu2026high, Gong2026foundation`.

On EEGMAT, a cross-subject benchmark paper states that foundation models claim balanced accuracy above 80%, quoting 85.83% for LaBraM and 88.89% for CBraMod, while the best traditional model obtains 73.89% accuracy {cite:p}`Wu2025adabrain`. Under its own subject-disjoint protocol, CBraMod with the DEFT adapter reached 0.7292 on the same task {cite:p}`Deng2026deft`. A multilayer perceptron on 57 hand-crafted time-domain features reached a balanced accuracy of 58–67% (ROC-AUC 0.66–0.71) under leave-one-subject-out evaluation {cite:p}`Sibisanu2026high`. An EEG–language model reported 75.4% balanced accuracy on Mental Arithmetic, 2.1 points above REVE, under yet another author-defined protocol {cite:p}`Cho2026continuous`. All four are cross-subject and author-defined, and the two CBraMod values alone differ by about 16 points (88.89% against 72.92%). A spread of that size is what different subject cohorts, splits and adaptation regimes produce. It cannot be read as a property of the model.

:::{figure} ../figures/fig_sec9_eegmat_fm_vs_baseline.png
:name: fig-sec9-eegmat-fm-vs-baseline
:width: 100%
**One backbone, several protocols.** Reported scores for a pretrained backbone and comparators on EEGMAT mental arithmetic (A) and on BCI Competition IV-2a motor imagery, 4-class (B) and binary (C) {cite:p}`Wu2025adabrain, Deng2026deft, Sibisanu2026high, Gong2026foundation, Li2026multi, Wu2025brain`. Marker shape gives the metric (circle: balanced accuracy; square: plain accuracy); colour gives the split protocol; all markers are hollow because every protocol is author-defined. EEGMAT ({cite:t}`Wu2025adabrain`, {cite:t}`Deng2026deft`, {cite:t}`Sibisanu2026high`) and BCI Competition IV-2a ({cite:t}`Li2026multi`, {cite:t}`Gong2026foundation`, {cite:t}`Deng2026deft`, {cite:t}`Wu2025brain`) are shown in separate panels. {cite:t}`Wu2025brain` is binary left/right MI (chance 50%); the other BCIC-IV-2a entries are 4-class (chance 25%). {cite:t}`Li2026multi` is within-subject cross-session test-time adaptation and is not comparable with the cross-subject entries. The FUSED value in panel (B) comes from adaptation to unlabelled target-subject data (transductive leave-one-subject-out), so it also differs from the value of {cite:t}`Deng2026deft` in access to target data. The 88.89% CBraMod B-Acc of {cite:t}`Wu2025adabrain` may be a value claimed in the original model paper, and its 73.89% comparator is plain accuracy, so that in-paper gap mixes metrics; under the subject-disjoint protocol of {cite:t}`Deng2026deft` CBraMod+DEFT reaches 0.7292 on the same task. {cite:t}`Sibisanu2026high` reports balanced accuracy of 58–67% under leave-one-subject-out evaluation, as a range over models. {cite:t}`Deng2026deft` fractions are rescaled to percent; its attention-control adapter (0.6017) is shown as a within-paper comparator. The 68.77% of {cite:t}`Gong2026foundation` is a full-model value reported in an ablation sentence, and the 85.12% of {cite:t}`Wu2025brain` is an ablation variant with both alignment terms but no source selection (the full model reaches 86.16%); asterisks mark rows carrying such data-quality flags. No mean or regression is computed across rows, and none of the values is comparable with MOABB or Open EEG Bench leaderboards. One row was excluded because its source could not be verified; that study is discussed in the text. The value of {cite:t}`Sibisanu2026high` is from its published version, whose numbers differ from those in its preprint abstract; all others are from the main text.
:::

:::{dropdown} 📓 Figure code
```python
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from shared_style import COLORS, SPLIT_COLORS, apply_style_print, save_figure, add_panel_label

apply_style_print()
LABELS = {'Wu2025adabrain': 'Wu et al. 2025', 'Deng2026deft': 'Deng et al. 2026', 'Sibisanu2026high': 'Sibisanu et al. 2026', 'Gong2026foundation': 'Gong et al. 2026', 'Li2026multi': 'Li et al. 2026', 'Wu2025brain': 'Wu et al. 2025'}  # author-year labels
src = pd.read_csv('../data/fig_sec9_eegmat_fm_vs_baseline_source_rows.csv')
tab = pd.read_csv('../data/fig_sec9_eegmat_fm_vs_baseline_plot_table.csv', dtype={'value_str': str})
print('source rows:', len(src), '(+1 row excluded under quarantine rule upstream) | plotted values:', len(tab))
print('row status:', src['audit_row_status'].fillna('clean').value_counts().to_dict())
for _, r in tab.iterrows():
    s = src[src.cite_key == r.cite_key]
    txt = ' '.join(s['value'].astype(str)) + ' ' + ' '.join(s['value_source_sentence']) + ' ' + ' '.join(s['extra_fields_json'].fillna(''))
    probe = r.value_str if isinstance(r.value_str, str) else r.derived_from.split(' ')[0]
    assert probe in txt, (r.cite_key, probe)
print('all plotted values (or their unscaled fractions) found in source rows')

# ---

MK = {'% balanced accuracy': 'o', '% accuracy': 's'}
fig = plt.figure(figsize=(7.2, 5.4))
gs = fig.add_gridspec(3, 1, height_ratios=[5, 3.4, 1.3], hspace=0.75)

def hdraw(ax, rows, colors=None, ys=None):
    ys = list(range(len(rows)))[::-1] if ys is None else ys
    labels = []
    for y, (_, r) in zip(ys, rows.iterrows()):
        c = (colors or {}).get(r.label, SPLIT_COLORS['cross-subject'])
        txt = r.value_str if isinstance(r.value_str, str) else f"{r.value:.2f}"
        if isinstance(r.value_str, str) and '–' in r.value_str:  # reported range over models: draw an interval
            lo, hi = [float(v) for v in r.value_str.split('–')]
            ax.plot([lo, hi], [y, y], color=c, lw=3.2, solid_capstyle='butt', zorder=2, alpha=0.85)
            ax.annotate(txt + '%', (hi, y), xytext=(7, 0), textcoords='offset points', va='center', fontsize=7)
            labels.append(f"{LABELS.get(r.cite_key, r.cite_key)}: {r.label}")
            continue
        ax.scatter([r.value], [y], marker=MK[r.unit], s=46, facecolor='white', edgecolor=c, lw=1.7, zorder=3)
        dag = '*' if r.audit_row_status == 'flag_only' else ''
        ax.annotate(txt + dag, (r.value, y), xytext=(7, 0), textcoords='offset points', va='center', fontsize=7)
        labels.append(f"{LABELS.get(r.cite_key, r.cite_key)}: {r.label}")
    ax.set_yticks(ys); ax.set_yticklabels(labels, fontsize=7)
    ax.set_xlim(0, 100); ax.set_ylim(min(ys) - 0.7, max(ys) + 0.7)

ax1 = fig.add_subplot(gs[0])
e = tab[tab.panel == 'EEGMAT'].reset_index(drop=True)
order = [e.index[(e.cite_key == 'Wu2025adabrain') & (e.arm == 'FM')][0], e.index[(e.cite_key == 'Wu2025adabrain') & (e.arm == 'baseline')][0],
         e.index[e.label == 'CBraMod + DEFT adapter'][0], e.index[e.label == 'CBraMod + attention-control adapter'][0],
         e.index[e.cite_key == 'Sibisanu2026high'][0]]
hdraw(ax1, e.loc[order])
ax1.axvline(50, color=COLORS['chance_line'], lw=0.9, ls=':'); ax1.text(50.8, -0.6, 'chance 50%', fontsize=6.5, color=COLORS['chance_line'])
ax1.set_title('EEGMAT mental arithmetic, cross-subject splits (author-defined, cohorts differ)', fontsize=9, loc='left')
add_panel_label(ax1, 'A', x=-0.02, y=1.16, fontsize=11)

ax2 = fig.add_subplot(gs[1])
b = tab[tab.panel.isin(['BCIC4class_cross', 'BCIC4class_within'])]
cross = b[b.panel == 'BCIC4class_cross']; within = b[b.panel == 'BCIC4class_within']
rows = pd.concat([cross, within])
hdraw(ax2, rows, colors={within.label.iloc[0]: SPLIT_COLORS['within-subject']}, ys=[3.0, 2.0, 0.0])
ax2.axhline(1.0, color=COLORS['gray_300'], lw=1.0, ls='--')
ax2.text(99, 1.15, 'above: cross-subject   below: within-subject cross-session (not comparable)', ha='right', va='bottom', fontsize=6.5, color=COLORS['gray_500'])
ax2.axvline(25, color=COLORS['chance_line'], lw=0.9, ls=':'); ax2.text(25.8, -0.6, 'chance 25%', fontsize=6.5, color=COLORS['chance_line'])
ax2.set_title('BCI Competition IV-2a, 4-class motor imagery', fontsize=9, loc='left')
add_panel_label(ax2, 'B', x=-0.02, y=1.25, fontsize=11)

ax3 = fig.add_subplot(gs[2])
hdraw(ax3, tab[tab.panel == 'BCIC_binary'])
ax3.axvline(50, color=COLORS['chance_line'], lw=0.9, ls=':'); ax3.text(50.8, -0.6, 'chance 50%', fontsize=6.5, color=COLORS['chance_line'])
ax3.set_title('BCI Competition IV-2a, binary left/right motor imagery, cross-subject', fontsize=9, loc='left')
ax3.set_xlabel('Reported score (%)')
add_panel_label(ax3, 'C', x=-0.02, y=1.7, fontsize=11)

handles = [Line2D([], [], marker='o', ls='', mfc='white', mec=COLORS['gray_700'], mew=1.6, label='balanced accuracy'),
           Line2D([], [], marker='s', ls='', mfc='white', mec=COLORS['gray_700'], mew=1.6, label='plain accuracy'),
           Line2D([], [], color=SPLIT_COLORS['cross-subject'], lw=3.2, label='balanced-accuracy range over models'),
           Line2D([], [], marker='o', ls='', mfc='white', mec=SPLIT_COLORS['cross-subject'], mew=1.6, label='cross-subject split'),
           Line2D([], [], marker='o', ls='', mfc='white', mec=SPLIT_COLORS['within-subject'], mew=1.6, label='within-subject split')]
fig.legend(handles=handles, loc='lower center', ncol=3, frameon=False, bbox_to_anchor=(0.5, -0.06), fontsize=7)
fig.text(0.5, -0.11, 'Hollow markers: author-defined evaluation protocols.  * row carries a data-quality flag (see caption).', ha='center', fontsize=7, color=COLORS['gray_500'])

# ---

save_figure(fig, '../fig_sec9_eegmat_fm_vs_baseline.png')
print('saved ../fig_sec9_eegmat_fm_vs_baseline.png')
```
:::

:::{admonition} Evidence Conflict
:class: warning
**Same backbone, same dataset, sixteen points apart.** For CBraMod on EEGMAT (called MentalArith in the second paper) under subject-disjoint evaluation, {cite:t}`Wu2025adabrain` report 88.89% balanced accuracy with full fine-tuning, in a sentence that presents the figure as what foundation models "claim". {cite:t}`Deng2026deft` report 0.7292 balanced accuracy with the DEFT adapter and 0.6017 with an attention-control adapter, and present DEFT as an improvement over vanilla fine-tuning. Both protocols are author-defined and use benchmark-specific subject cohorts and splits, and the fine-tuning regimes differ. The gap therefore cannot be attributed to the model or to the adapter. **Status:** open.
:::

The motor-imagery panels repeat the point on a second dataset. Among 4-class cross-subject entries, a foundation-model-guided source-free co-adaptation framework reported 68.77% accuracy for its full model in an ablation sentence {cite:p}`Gong2026foundation`, and CBraMod with DEFT reached 0.5579 balanced accuracy {cite:p}`Deng2026deft`. A multi-feature Riemannian hypergraph for online test-time adaptation reached 71.2% {cite:p}`Li2026multi`, but in a within-subject cross-session design (train on day 1, test on day 2), so it sits in a separate column. The binary left/right entry {cite:p}`Wu2025brain` has a chance level of 50% and cannot share an axis with the 4-class results. None of these entries uses MOABB or Open EEG Bench, so the figure is a map of protocols and not a ranking.

Head-to-head comparisons run inside one paper are more informative than such cross-paper panels. Under ten-fold subject-independent cross-validation, fine-tuned large brainwave models beat the next-best standard deep model by only 1.2%, and training only their classification heads lagged by about 8–10% {cite:p}`Lee2025large`. On smaller motor-imagery datasets, by contrast, LaBraM and CBraMod underperformed task-specific models {cite:p}`Bdeir2026latte`, so the sign of the margin may depend on downstream dataset size; neither study reports a same-architecture random-initialisation control. A contrast-based cross-subject and cross-site model for depression beat foundation models by 10.7 points in cross-site zero-shot evaluation, and removing its own pretraining dropped balanced accuracy to 0.545 {cite:p}`Wong2026crcc`. Task-specific joint pretraining for emotional EEG improved zero-shot accuracy over generic foundation models by 11.9% on average {cite:p}`Zhang2025multi`. A Morlet spectral transformer trained without external pretraining reached 66.5% LOSO accuracy on SEED, a subject-paired gain of 4.07 points over pretrained LaBraM {cite:p}`Qing2026context`. On TUAB, a distilled student with 1.56 million parameters reached 90% accuracy, above REVE and LaBraM-Huge at 83% {cite:p}`Chowdhury2026bridge`. A subject-independent alignment method also outperformed foundation models in a multi-task, multi-dataset comparison {cite:p}`Zhang2026aligning`. All are author-defined, and all but one (the distillation study, whose split is unclear) are subject-disjoint. A cross-subject benchmark nonetheless reports that LaBraM and CBraMod generally outperform traditional supervised models across most BCI tasks {cite:p}`Wu2025adabrain`, so the size of the foundation-model advantage remains contested. Read together, the comparisons say that a pretrained backbone is not by itself the reason a cross-subject number is high.

(sec-transfer-random-init)=
## Pretraining, random initialisation and the scrutiny checklist

Whether pretraining transfers anything across subjects can only be answered against a random-initialisation control: the same architecture, trained or probed from random weights under the same split. A different architecture trained from scratch answers a different question. Against that standard, the transfer evidence is thin and points in both directions {cite:p}`Zare2026negative, Fu2026layer, Wang2025theory, Benfenati2024biseizure`.

The strongest negative result comes from an audit of pretrained encoders on clinical benchmark tasks and the CAUEEG cohort, which ran a fully random-initialisation control of REVE (cross-subject; author-defined). Under the evaluated frozen probe, random initialisation was descriptively higher in all three run means, by 9.62, 9.18 and 10.21 points, with grand means of 0.570 for pretrained and 0.667 for random weights {cite:p}`Zare2026negative`. The authors claim no inferential p-value because the runs reuse recordings, and the finding is contested. The strongest positive result with the same control comes from ERP decoding. Across matched masked-autoencoder and JEPA encoders, pretraining lifted selected-layer N170 AUROC to 74.42% and 74.47% against 70.47% for a random encoder, while final-layer specialisation dropped performance below random initialisation, to 69.42% and 63.82% against 70.59% {cite:p}`Fu2026layer`. The two results differ in task, readout layer and model, and both are contested. Taken together, they suggest that what pretraining puts into an encoder is accessible at some depths and lost at others, and that a frozen final-layer probe can underestimate it. Whether layer choice explains the REVE result has not been tested: the negative-control audit did not report a layer-wise probe, and the conflict remains open.

:::{margin} Provenance
**Source:** "In the repeated-split fully-random-initialization comparison, fully random initialization is descriptively higher in all three run means, which is directionally inconsistent with a benefit from REVE's pretrained weights under the evaluated probe; no inferential p -value is claimed because the runs reuse recordings." {cite:p}`Zare2026negative` (main text)
**Replication:** contested
:::

Positive pretraining effects measured against a same-architecture control exist, but rarely under a subject-disjoint split with an identity audit. With the same BENDR architecture, pretrained weights cut false positives from 132.24 to 10.38 per hour, while seizure sensitivity fell from 50.15% to 43.24%, on within-subject (patient-specific) numbers {cite:p}`Benfenati2024biseizure`. LaBraM fine-tuned on classroom stress EEG reached 81.04% averaged accuracy with pretraining against 53.76% without, on a pooled split {cite:p}`Wang2025theory`. Transfer learning with a convolutional relation network raised subject-independent motor-imagery accuracy on BCI IV-2a from 72.22% to 79.44% and reduced inter-subject variance, a contested result {cite:p}`Otarbay2026transfer`. Image-pretrained EfficientNet-B0 weights lifted few-channel motor-imagery accuracy on BCI IV-2b to 80.21% from 72.50% without pretrained weights {cite:p}`Liu2025channel`. Inter-subject contrastive pretraining improved cross-subject emotion recognition by 6.7% over a direct differential-entropy control {cite:p}`Shen2021contrastive`. In cross-corpus emotion recognition, one paper reports that pretrained initialisation beats training from scratch on every target dataset {cite:p}`Weng2026masked`, whereas another finds that the impact of removing pretraining varies significantly across tasks {cite:p}`Li2025attention`. These gains are real within each design. None of them controls for subject identity, and several are contested.

The checklist summary below makes the pattern explicit for every foundation-model or pretraining claim in this section, from the identity audits {cite:p}`Lin2026identity, Deng2026deft, Tao2026personal` to the random-initialisation controls {cite:p}`Zare2026negative, Fu2026layer, Qing2026context`. Each rating traces to the source text of the paper. A rating that would have to be inferred is recorded as not reported, and a contradicted rating means the paper's own text shows the item failing. Across the 53 claims, 15 report a random-initialisation control and 4 report a test of the subject-identity confound. Split-protocol matching is reported for 18 claims and contradicted for 2. Baseline artefacts are reported for 8 and a release statement covering weights, code and licence for 4; 19 claims report none of the five items, and one more reports only a contradicted split match. No claim reports both a random-initialisation control and an identity test. The pairing that would separate "pretraining transferred something" from "pretraining transferred the subject axis" has therefore not been run by any claim in this checklist. One study does pair the two, measuring identity clustering of pretrained embeddings against an untrained encoder {cite:p}`Gijsen2024eeg`; it is presented in {ref}`sec-self-supervised-foundation-models`.

:::{table} Five-point scrutiny checklist for each foundation-model or pretraining claim cited in this section. ✓ reported; · not reported (including inferred); ✗ contradicted. Split gives the split-protocol class of the claim's evaluation.
:name: tab-sec9-fm-checklist
| Claim | Split | Random-init control | Subject-identity confound | Split-protocol match | Baseline artefacts | Release |
|---|---|:-:|:-:|:-:|:-:|:-:|
| {cite:p}`Deng2026deft` | cross-subject | · | ✓ | ✓ | ✓ | · |
| {cite:p}`Lin2026identity` | cross-subject | · | ✓ | ✓ | ✓ | · |
| {cite:p}`Tao2026personal` | cross-subject | · | ✓ | ✓ | · | ✓ |
| {cite:p}`Zare2026negative` | cross-subject | ✓ | · | ✓ | ✓ | · |
| {cite:p}`Chen2026mindalign` | within-subject | ✓ | · | ✓ | · | · |
| {cite:p}`Fu2026layer` | cross-subject | ✓ | · | ✓ | · | · |
| {cite:p}`Kilani2024optimization` | pooled | ✓ | · | ✓ | · | · |
| {cite:p}`Lee2026test` | cross-subject | · | · | ✓ | · | ✓ |
| {cite:p}`Li2025attention` | cross-subject | ✓ | · | ✓ | · | · |
| {cite:p}`Mussabayeva2026physiotrace` | unclear | · | · | ✓ | · | ✓ |
| {cite:p}`Qing2026context` | cross-subject | ✓ | · | ✓ | · | · |
| {cite:p}`Zheng2026joint` | within-subject | · | · | ✓ | ✓ | · |
| {cite:p}`Accou2023clash` | pooled | · | · | · | · | ✓ |
| {cite:p}`Bdeir2026latte` | cross-subject | · | · | · | · | · |
| {cite:p}`Benfenati2024biseizure` | within-subject | ✓ | · | · | · | · |
| {cite:p}`Cho2026continuous` | cross-subject | · | · | · | ✓ | · |
| {cite:p}`Dani2026parameter` | cross-subject | · | · | ✓ | · | · |
| {cite:p}`Geenjaar2025citrus` | unclear | ✓ | · | · | · | · |
| {cite:p}`Guetschel2023transfer` | within-subject | · | · | ✓ | · | ✓ |
| {cite:p}`Guillot2021robustsleepnet` | cross-subject | ✓ | · | ✗ | · | · |
| {cite:p}`Kokate2026eeg` | cross-subject | · | · | · | ✓ | · |
| {cite:p}`Kommineni2026aperiodic` | unclear | · | ✓ | · | · | · |
| {cite:p}`Lee2025large` | cross-subject | · | · | ✓ | · | · |
| {cite:p}`Liu2025channel` | unclear | ✓ | · | · | · | · |
| {cite:p}`Otarbay2026transfer` | cross-subject | ✓ | · | · | · | · |
| {cite:p}`Ozturk2026leveraging` | within-subject | ✓ | · | · | · | · |
| {cite:p}`Puah2025eegdm` | unclear | · | · | · | · | · |
| {cite:p}`Shen2021contrastive` | cross-subject | ✓ | · | · | · | · |
| {cite:p}`Suzumura2024graph` | unclear | · | · | · | ✓ | · |
| {cite:p}`Wang2025neurottt` | cross-subject | · | · | ✓ | · | · |
| {cite:p}`Wang2025theory` | unclear | ✓ | · | · | · | · |
| {cite:p}`Wong2026crcc` | cross-subject | ✓ | · | · | · | · |
| {cite:p}`Zhou2026graft` | cross-subject | · | · | ✓ | · | · |
| {cite:p}`Chen2025afpm` | cross-subject | · | · | ✗ | ✓ | · |
| {cite:p}`Chen2025leveraging` | cross-subject | · | · | · | · | · |
| {cite:p}`Chowdhury2026bridge` | unclear | · | · | · | · | · |
| {cite:p}`Ferrante2024decoding` | within-subject | · | · | · | · | · |
| {cite:p}`Gong2026foundation` | cross-subject | · | · | ✓ | · | · |
| {cite:p}`Huang2026continual` | within-subject | · | · | · | · | · |
| {cite:p}`Jacques2026zero` | cross-subject | · | · | · | · | · |
| {cite:p}`Li2025integrating` | cross-subject | · | · | · | ✓ | · |
| {cite:p}`Li2026dsp` | cross-subject | · | · | · | · | · |
| {cite:p}`Li2026eva` | cross-subject | · | · | · | · | · |
| {cite:p}`Nguyen2026lightweight` | cross-subject | · | · | · | · | · |
| {cite:p}`Park2026q` | unclear | · | · | · | · | · |
| {cite:p}`Saadatyar2026enabling` | cross-subject | ✓ | · | · | · | · |
| {cite:p}`Sarhane2026stacked` | pooled | · | · | · | · | · |
| {cite:p}`Wu2025brain` | cross-subject | · | · | · | · | · |
| {cite:p}`Zayed2025novel` | pooled | · | · | · | · | · |
| {cite:p}`Zhang2025mclpd` | cross-subject | · | · | · | · | · |
| {cite:p}`Zhang2025multi` | cross-subject | · | · | · | ✓ | · |
| {cite:p}`Zhang2026aligning` | cross-subject | · | · | · | · | · |
| {cite:p}`Zini2026robust` | cross-subject | · | · | · | · | · |
:::

The two contradicted ratings concern split-protocol matching. RobustSleepNet's fine-tuned setting gave a 5.1% relative F1 increase over direct transfer to a new sleep dataset {cite:p}`Guillot2021robustsleepnet`, but the paper states that it used fewer folds than the works it compares against, so the compared numbers come from different partitions. AFPM reports calibration-free cross-dataset gains of up to 4.40% on motor imagery and 3.58% on event-related potential tasks over 17 approaches that need dataset-specific tuning {cite:p}`Chen2025afpm`. Its baselines, however, were trained and calibrated per dataset with native channel configurations while AFPM was evaluated without calibration, so the margin compares two regimes and not two models. Both results may be correct within their own protocols. Neither can be placed on a common scale with the subject-disjoint results above.

(sec-transfer-alignment)=
## Euclidean and Riemannian alignment: conditional gains

Alignment is a common tool in EEG transfer work. Its benefit for covariance-based motor imagery under LOSO is consistent across the studies below, although both EA papers are contested and the gain does not carry reliably to other paradigms. Euclidean alignment (EA) whitens each subject's trials by that subject's mean covariance, so that training and test trials overlap. In the original evaluation it made CSP-LDA beat unaligned CSP-LDA on 14 of 16 subjects in the motor-imagery datasets and beat Riemannian alignment with a minimum-distance classifier on 11 of 16 (cross-subject, LOSO; author-defined) {cite:p}`He2020transfer`. A later review and LOSO study reports that EA always improved transfer performance in a CSP pipeline, whether placed between temporal and spatial filtering or after both, and that the best pipeline reached 81.60% binary motor-imagery accuracy with no target calibration {cite:p}`Wu2025revisiting`. Across MOABB motor-imagery databases, tangent-space alignment beat Riemannian Procrustes analysis, and classical within-subject train–test cross-validation stayed about 1% above tangent-space alignment (cross-subject; MOABB) {cite:p}`Bleuze2022tangent`. Both EA papers are contested, and the MOABB result is a single study, but the direction is consistent across them.

{numref}`fig-sec9-alignment-gain-by-protocol` separates the reported gains by transfer setting. Within a single dataset under subject hold-out, every reported gain is positive (panel A). Subject-level alignment methods raised motor-imagery accuracy by about 3–8% {cite:p}`Bakas2023latent`. EA optimisation improved covert-attention LOSO accuracy over no alignment by 3.44% on average, a medium effect, but its own authors present that estimate as an oracle-tuned upper bound because the alignment parameter was chosen on the same sweep {cite:p}`Ahmed2026transfer`. The same paper found that subject-dependent training still beat the best transfer method by more than 25 points for several subjects. A memory-augmented online adaptation method beat the best direct-transfer EEGNet by 4.95% on BCI IV IIb {cite:p}`Zhang2026memory`. The largest gain in the panel is not domain adaptation at all. Per-domain Z2 normalisation lifted a support-vector machine on SEED from 52.96% to 74.71%, while domain-adaptation methods added about 6% {cite:p}`Apicella2022effects`. A preprocessing choice can therefore rival the method a paper sets out to test.

:::{figure} ../figures/fig_sec9_alignment_gain_by_protocol.png
:name: fig-sec9-alignment-gain-by-protocol
:width: 100%
**Alignment gains depend on the transfer setting.** Each paper's gain is measured against its own unadapted reference and drawn in the panel for its transfer setting; nothing is pooled. (A) Cross-subject alignment within one dataset, in accuracy points {cite:p}`Ahmed2026transfer, Bakas2023latent, Apicella2022effects, Zhang2026memory`. (B) Cross-dataset transfer: accuracy change with online pre-alignment on two target datasets, and a within-minus-cross-domain accuracy gap before and after multi-source fine-tuning {cite:p}`Xu2020cross, G2026multi`. (C) Within-subject transfer with source pretraining and target fine-tuning, before (hollow) and after (filled) {cite:p}`Ozturk2026leveraging, Xu2026maximizing`. For {cite:t}`Ozturk2026leveraging` the before value (52.52%) is the pretrained model applied without target fine-tuning and scored without the three source subjects, and the after value (83.5%) adds fine-tuning and augmentation for all 31 subjects. (D) THINGS-EEG2 200-way Top-1 retrieval with label-free or transductive adaptation {cite:p}`Chen2026hstta, Yadav2026structured`. (E) Results reported in quantities that cannot share an axis {cite:p}`He2020transfer, Zhuo2024riemannian, Bakas2022team`. Panels separate within-subject transfer ({cite:t}`Ozturk2026leveraging`, {cite:t}`Xu2026maximizing`), cross-subject alignment, and cross-dataset transfer ({cite:t}`Xu2020cross`, G2026multi). Gains are not comparable across panels. The +3.44% of {cite:t}`Ahmed2026transfer` is an oracle-tuned upper bound (α chosen on the evaluation sweep), not a leakage-free LOSO estimate. {cite:t}`Yadav2026structured` and {cite:t}`Chen2026hstta` use transductive or test-time adaptation on unlabeled target data and are drawn as diamonds. The accuracy axis of panel (C) starts at 60%, which visually enlarges the within-subject gains. {cite:t}`Xu2020cross` is positive on CNBCI2019004 (+19.8/+14.3) but negative on Cho2017 (−4/−8). The 11.14% of {cite:t}`Zhuo2024riemannian` is for high-quality subjects only (2.5% for low-quality). {cite:t}`Apicella2022effects`' gain is normalisation vs no normalisation (handcrafted features + SVM), not domain adaptation. The baseline of {cite:t}`Chen2026hstta` is a frozen backbone that is weak across subjects (25.65% Top-1 in 200-way retrieval). Derived values: the {cite:t}`Apicella2022effects` gain is the difference of its two reported accuracies; the Cho2017 changes are signed from reported decreases; fractions are rescaled to percent. {cite:t}`Xu2020cross` and G2026multi are drawn as cross-dataset, and {cite:t}`Ozturk2026leveraging` and {cite:t}`Xu2026maximizing` as within-subject, which reflects their actual split. The score of {cite:t}`Bakas2022team` is a BEETL 2021 cross-validation value, not a leaderboard score; all other protocols are author-defined and none is comparable with MOABB or Open EEG Bench results. All values are from full text.
:::

:::{dropdown} 📓 Figure code
```python
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from shared_style import COLORS, SPLIT_COLORS, apply_style_print, save_figure, add_panel_label

apply_style_print()
src = pd.read_csv('../data/fig_sec9_alignment_gain_by_protocol_source_rows.csv')
tab = pd.read_csv('../data/fig_sec9_alignment_gain_by_protocol_plot_table.csv', dtype={'value_str': str, 'derived_from': str})
print('source rows:', len(src), '| excluded rows: 0 | plotted/tabulated values:', len(tab))
print('row status:', src['audit_row_status'].fillna('clean').value_counts().to_dict())
for _, r in tab.iterrows():
    s = src[src.cite_key == r.cite_key]
    txt = ' '.join(s['value'].astype(str)) + ' ' + ' '.join(s['value_source_sentence']) + ' ' + ' '.join(s['extra_fields_json'].fillna(''))
    if isinstance(r.value_str, str):
        assert r.value_str in txt, (r.cite_key, r.value_str)
print('all non-derived values found verbatim in source rows')
SPLIT_OVERRIDE = {'Xu2020cross': 'cross-dataset', 'G2026multi': 'cross-dataset'}  # now also the CSV tag
LABELS = {'Ahmed2026transfer': 'Ahmed et al. 2026', 'Bakas2023latent': 'Bakas et al. 2023', 'Apicella2022effects': 'Apicella et al. 2022', 'Zhang2026memory': 'Zhang et al. 2026', 'Xu2020cross': 'Xu et al. 2020', 'G2026multi': 'G and K 2026', 'Ozturk2026leveraging': 'Öztürk and Göksel Duru 2026', 'Xu2026maximizing': 'Xu and Yu 2026', 'Chen2026hstta': 'Chen et al. 2026', 'Yadav2026structured': 'Yadav et al. 2026', 'He2020transfer': 'He and Wu 2020', 'Zhuo2024riemannian': 'Zhuo et al. 2024', 'Bakas2022team': 'Bakas et al. 2022'}  # author-year labels

# ---

fig = plt.figure(figsize=(7.4, 7.6))
gs = fig.add_gridspec(3, 3, height_ratios=[1.25, 1.0, 0.9], hspace=0.9, wspace=1.45, width_ratios=[1, 1, 1.15])
CS, CD, WS = SPLIT_COLORS['cross-subject'], SPLIT_COLORS['cross-dataset'], SPLIT_COLORS['within-subject']

def short(lbl):
    return lbl.split(': ', 1)

# A: cross-subject alignment gains (pp accuracy)
axA = fig.add_subplot(gs[0, 0])
a = tab[tab.panel == 'A_cross_subject']
keys = ['Ahmed2026transfer', 'Bakas2023latent', 'Apicella2022effects', 'Zhang2026memory']
for y, k in enumerate(keys[::-1]):
    g = a[a.cite_key == k].set_index('arm')
    if 'gain_low' in g.index:
        axA.plot([g.loc['gain_low', 'value'], g.loc['gain_high', 'value']], [y, y], color=CS, lw=3.5, solid_capstyle='butt')
        axA.annotate('about 3–8', (g.loc['gain_high', 'value'], y), xytext=(4, 0), textcoords='offset points', va='center', fontsize=7)
    else:
        v = g.loc['gain', 'value']; lab = g.loc['gain', 'value_str'] if isinstance(g.loc['gain', 'value_str'], str) else f'{v:.2f}'
        axA.plot([0, v], [y, y], color=COLORS['slope_gray'], lw=1.0)
        axA.scatter([v], [y], s=36, facecolor='white', edgecolor=CS, lw=1.6, zorder=3)
        axA.annotate('+' + lab + ('\u2021' if k == 'Ahmed2026transfer' else ''), (v, y), xytext=(5, 0), textcoords='offset points', va='center', fontsize=7)
axA.set_yticks(range(len(keys))); axA.set_yticklabels([LABELS[k] for k in keys[::-1]], fontsize=7)
axA.axvline(0, color=COLORS['gray_500'], lw=0.8)
axA.set_xlim(-2, 34); axA.set_xlabel('Gain over no alignment /\nunadapted model (pp accuracy)', fontsize=8)
axA.set_title('Cross-subject, single dataset', fontsize=8.5, color=CS)
add_panel_label(axA, 'A', x=-0.05, y=1.2, fontsize=11)

# B: cross-dataset
axB = fig.add_subplot(gs[0, 1])
b = tab[tab.panel == 'B_cross_dataset'].reset_index(drop=True)
for y, (_, r) in enumerate(list(b.iterrows())[::-1]):
    axB.plot([0, r.value], [y, y], color=COLORS['slope_gray'], lw=1.0)
    axB.scatter([r.value], [y], s=36, facecolor='white', edgecolor=CD, lw=1.6, zorder=3)
    txt = (r.value_str if isinstance(r.value_str, str) else f'{r.value:.0f}')
    axB.annotate(('+' + txt) if r.value > 0 else '\u2212' + txt.lstrip('-'), (r.value, y), xytext=(5 if r.value > 0 else -5, 0),
            textcoords='offset points', va='center', ha='left' if r.value > 0 else 'right', fontsize=7)
axB.set_yticks(range(len(b))); axB.set_yticklabels([short(l)[1].replace('CNBCI2019004', 'CNBCI').replace(', ', '\n') for l in b.label][::-1], fontsize=7)
axB.axvline(0, color=COLORS['gray_500'], lw=0.8)
axB.set_xlim(-14, 28); axB.set_xlabel('Accuracy change with online\npre-alignment (pp)', fontsize=8)
axB.set_title(LABELS['Xu2020cross'] + ' (cross-dataset)', fontsize=8.5, color=CD)
add_panel_label(axB, 'B', x=-0.05, y=1.2, fontsize=11)

axB2 = fig.add_subplot(gs[0, 2])
gg = tab[tab.panel == 'B_gap'].set_index('arm')
axB2.plot([0, 1], [gg.loc['before', 'value'], gg.loc['after', 'value']], color=COLORS['slope_gray'], lw=1.0)
for x, arm in [(0, 'before'), (1, 'after')]:
    axB2.scatter([x], [gg.loc[arm, 'value']], s=36, facecolor='white', edgecolor=CD, lw=1.6, zorder=3)
    axB2.annotate(gg.loc[arm, 'value_str'], (x, gg.loc[arm, 'value']), xytext=(6, 0), textcoords='offset points', va='center', fontsize=7)
axB2.set_xticks([0, 1]); axB2.set_xticklabels(['zero-shot', 'MSDG-FT\n(50 samples)'], fontsize=7)
axB2.set_xlim(-0.4, 1.6); axB2.set_ylim(0, 40)
axB2.set_ylabel('Within- minus cross-domain\naccuracy gap (pp)', fontsize=8)
axB2.set_title(LABELS['G2026multi'] + ' (cross-dataset)', fontsize=8.5, color=CD)

def prepost(ax, d, keys, color, ylabel, ylim, narrow=False, marker='o'):
    for i, k in enumerate(keys):
        g = d[d.cite_key == k].set_index('arm')
        x0, x1 = i * 1.0 - 0.18, i * 1.0 + 0.18
        y0, y1 = g.loc['before', 'value'], g.loc['after', 'value']
        ax.plot([x0, x1], [y0, y1], color=COLORS['slope_gray'], lw=1.0)
        ax.scatter([x0, x1], [y0, y1], s=36, marker=marker, facecolor=['white', color], edgecolor=color, lw=1.6, zorder=3)
        for x, yv, arm in [(x0, y0, 'before'), (x1, y1, 'after')]:
            lab = g.loc[arm, 'value_str'] if isinstance(g.loc[arm, 'value_str'], str) else f'{yv:.2f}'.rstrip('0').rstrip('.')
            ax.annotate(lab, (x, yv), xytext=(-6 if arm == 'before' else 6, 0), textcoords='offset points', va='center', ha='right' if arm == 'before' else 'left', fontsize=7)
    ax.set_xticks(range(len(keys))); ax.set_xticklabels([LABELS[k].replace(' et al. ', '\net al.\n') if narrow else LABELS[k] for k in keys], fontsize=6 if narrow else 7)
    if narrow:
        ax.set_xlim(-0.75, len(keys) - 0.25)
    if not narrow:
        ax.set_xlim(-0.7, len(keys) - 0.3)
    ax.set_ylim(*ylim); ax.set_ylabel(ylabel, fontsize=8)

axC = fig.add_subplot(gs[1, 0:2])
prepost(axC, tab[tab.panel == 'C_within'], ['Ozturk2026leveraging', 'Xu2026maximizing'], WS, 'Accuracy (%; axis starts at 50)', (50, 95))
axC.set_title('Within-subject transfer (source pretraining, target fine-tuning)', fontsize=8.5, color=WS, loc='right')
add_panel_label(axC, 'C', x=-0.06, y=1.32, fontsize=11)

axD = fig.add_subplot(gs[1, 2])
prepost(axD, tab[tab.panel == 'D_things'], ['Chen2026hstta', 'Yadav2026structured'], CS, 'Top-1, 200-way (%)', (0, 70), narrow=True, marker='D')
axD.set_title('THINGS-EEG2 retrieval,\nlabel-free / transductive', fontsize=8.5, color=CS)
add_panel_label(axD, 'D', x=-0.25, y=1.25, fontsize=11)

# E: text-only rows
axE = fig.add_subplot(gs[2, :]); axE.axis('off')
e = tab[tab.panel == 'E_table']
he = e[e.cite_key == 'He2020transfer'].iloc[0]
zh = e[e.cite_key == 'Zhuo2024riemannian'].set_index('label')
bk = e[e.cite_key == 'Bakas2022team'].set_index('arm')
rows = [[LABELS['He2020transfer'], 'cross-subject\n(LOSO)', 'author-defined', f"EA-CSP-LDA beat CSP-LDA on\n{he.value_str} of 16 subjects (MI datasets)", 'count of subjects'],
        [LABELS['Zhuo2024riemannian'], 'unclear', 'author-defined',
                f"RPA-LEM vs no transfer: {zh.iloc[0].value_str}% (high-\nquality subjects), {zh.iloc[1].value_str}% (low-quality)", 'relative rate;\nsubgroups'],
        [LABELS['Bakas2022team'], 'cross-subject', 'BEETL 2021\n(CV score)',
                f"6-class sleep UAR {bk.loc['before','value_str']}% to\n{bk.loc['after','value_str']}% with statistical alignment", 'UAR; not a\nleaderboard score']]
t = axE.table(cellText=rows, colLabels=['Paper', 'Split', 'Evaluation', 'Reported result', 'Why not plotted'], loc='center', cellLoc='left', colLoc='left',
              colWidths=[0.2, 0.13, 0.14, 0.37, 0.16], bbox=[0.0, 0.0, 1.0, 0.86])
t.auto_set_font_size(False); t.set_fontsize(6.8)
for (i, j), c in t.get_celld().items():
    c.set_edgecolor(COLORS['gray_300'])
    if i == 0: c.set_text_props(fontweight='bold')
axE.text(0.0, 0.93, 'Reported but not plotted (incompatible quantity)', fontsize=8.5, transform=axE.transAxes)
add_panel_label(axE, 'E', x=-0.02, y=1.02, fontsize=11)

handles = [Line2D([], [], marker='o', ls='', mfc='white', mec=CS, mew=1.6, label='cross-subject'),
           Line2D([], [], marker='o', ls='', mfc='white', mec=CD, mew=1.6, label='cross-dataset'),
           Line2D([], [], marker='o', ls='', mfc='white', mec=WS, mew=1.6, label='within-subject'),
           Line2D([], [], marker='o', ls='', mfc=COLORS['gray_500'], mec=COLORS['gray_500'], label='filled = after adaptation (C, D)'),
           Line2D([], [], marker='D', ls='', mfc='white', mec=CS, mew=1.6, label='transductive / test-time adaptation (D)')]
fig.legend(handles=handles, loc='lower center', ncol=3, frameon=False, bbox_to_anchor=(0.5, -0.01), fontsize=7)
fig.text(0.5, -0.045, 'Hollow markers: author-defined evaluation protocols.  \u2021 oracle-tuned upper bound.', ha='center', fontsize=7, color=COLORS['gray_500'])

# ---

save_figure(fig, '../fig_sec9_alignment_gain_by_protocol.png')
print('saved ../fig_sec9_alignment_gain_by_protocol.png')
```
:::

Across datasets the sign is no longer guaranteed (panel B). Online pre-alignment raised accuracy by 19.8% for ShallowNet and 14.3% for EEGNet when the target was CNBCI2019004, but reduced it by 4% and 8% when the target was Cho2017 {cite:p}`Xu2020cross`. In mental-workload classification across three heterogeneous datasets, multi-source domain generalisation with few-shot fine-tuning reduced the within-minus-cross-domain gap from 34.8 to 6.6 points with 50 labelled calibration samples {cite:p}`G2026multi`. The same paper reports that multi-source training with equal sampling alone reduced the gap to 6.7 points, so the fine-tuning step closed it only marginally further. The reversal in panel B rests on a single paper, and the cross-dataset evidence is too thin to estimate how often alignment hurts. What it does show is that a gain measured under LOSO within one dataset does not predict the sign of the gain on a new dataset.

Within-subject transfer behaves differently again (panel C). Pretraining on representative subjects and fine-tuning on the target raised colour-decoding accuracy with DeepConvNet from 52.52% without target fine-tuning to 82.0% after fine-tuning, and to 83.5% for the full group when augmentation was added {cite:p}`Ozturk2026leveraging`. A feature-space regulariser raised the average BCI IV-2a accuracy of standard transfer learning from 0.7616 to 0.8184 {cite:p}`Xu2026maximizing`. In that second paper, adding EA to source pretraining with target fine-tuning gave no significant gain over standard transfer, in contrast with the medium LOSO effect reported for EA alone {cite:p}`Ahmed2026transfer`. One reading is that the marginal value of alignment shrinks once target labels are available. That reading rests on a single non-significant comparison {cite:p}`Xu2026maximizing` set against an oracle-tuned LOSO estimate {cite:p}`Ahmed2026transfer`, and the question remains open. Several results also resist a common axis (panel E). They include a count of improved subjects {cite:p}`He2020transfer`, a gain of up to 11.14% that applies only to high-quality subjects (2.5% for low-quality ones) under an unclear split {cite:p}`Zhuo2024riemannian`, and a BEETL sleep UAR {cite:p}`Bakas2022team`.

The negative results inside test-time adaptation sharpen the boundary of the EA claim.

:::{admonition} Evidence Conflict
:class: warning
**Does Euclidean alignment always help?** {cite:t}`Wu2025revisiting` report that "Performing EA, no matter whether it was between temporal filtering and spatial filtering, or after both temporal filtering and spatial filtering, always improved the TL performance" in a LOSO CSP motor-imagery pipeline. {cite:t}`Li2026multi` report that Euclidean variants of their online test-time-adaptation hypergraph, EuHy and MEuHy, reached 45.7% and 56.5% and "perform drastically worse", which they attribute to the ineffectiveness of Euclidean cosine similarity and Euclidean alignment for SPD covariance matrices. The settings differ in method context (a CSP pipeline versus a Riemannian hypergraph on SPD features) and in split (cross-subject LOSO versus cross-day within-subject adaptation, on ECoG for the Euclidean comparison). **Status:** open.
:::

Three more papers mark where alignment stops helping, or helps little. In a simulated online P300 speller, EA combined with xDAWN improved zero-calibration accuracy from 0.731 to 0.819, but after calibration xDAWN added little without EA and reduced efficiency when EA was also enabled, lowering the information transfer rate by 9.13 {cite:p}`Yang2026more`. In leakage-controlled imagined-speech decoding, the largest subject-level alignment gain was +0.0390 on KaraOne. The unaligned baseline sat below chance, however, so much of that gain was a return towards chance {cite:p}`Adeika2026cross`. In strict single-source cross-subject EEG-to-image decoding, a prototype-alignment method lifted ATMS only from 3.34% to 3.99% Top-1, a floor at which any alignment gain is small in absolute terms {cite:p}`Zhou2026proca`. In the same setting, Euclidean alignment itself did not consistently improve contrastive EEG visual decoding {cite:p}`Zhou2026proca`, against the report that EA always improved CSP-based motor-imagery transfer {cite:p}`Wu2025revisiting`. EA is therefore a strong default for covariance-based motor imagery under LOSO. It is not a law of EEG transfer.

Riemannian re-centring raises a different question: what does removing subject identity buy?

:::{admonition} Evidence Conflict
:class: warning
**Does removing identity deliver transferable structure?** {cite:t}`Notaro2026alignment` report that "per-subject alignment removes subject identity while leaving measured cross-subject relational agreement unchanged, so de-identification does not by itself deliver relational alignment"; cross-subject representational agreement was ρ = 0.181 against a noise ceiling of κ = 0.423, and a CKA-based training loss did not improve held-out agreement. {cite:t}`LaiTan2025cross` report that tangent-space alignment gave the highest LOSO cross-subject and cross-montage F1, optimal for 10 of 18 subjects, with averaged F1 of 61.15 for individual tangent-space alignment against 57.44 for an adaptive-mean comparator. The first measures agreement of the representation; the second measures downstream classification, and its gain holds for a majority of subjects, not all. **Status:** open.
:::

The broader Riemannian toolkit shows both sides of that tension. Domain-specific batch normalisation on the SPD manifold was the second largest contributor to inter-session and inter-subject transfer, and removing it cost 3.9% {cite:p}`Kobler2022spd`. Geodesic re-centring jointly adapted with the regression output reached state-of-the-art age prediction across 14 recording sites {cite:p}`Mellot2024geodesic`. Aligning domain means and then correcting global rotations addressed a substantial portion of cross-subject shift on public datasets spanning motor imagery, workload, mental stress and driving fatigue, but unsupervised rotation estimation degraded under extreme rotation shifts {cite:p}`Li2026spdalign`. Geometry-aware congruence pre-aligners improved transductive cross-subject accuracy by 2–3% over Riemannian alignment, in a regime where cross-subject motor imagery typically saturates around 50–53% after re-centring {cite:p}`Manivannan2025geometry`. A rotation-based pole-ratio metric was a statistically significant but imperfect predictor of which source users help {cite:p}`Heskebeck2026rotation`. On re-identification, EA left 69.0% and 48.4% cross-session re-identification on BCI-IV-2a and OpenBMI, against chance levels of 11.1% and 1.85%. A transform that equalised both covariance location and tangent-space scatter cut re-identification to 15.6% and 9.9% {cite:p}`Muhaimin2026riemannian`. Re-centring therefore removes the most visible part of identity, the mean, and leaves the rest. Whether the rest matters for the target task is exactly what the relational-agreement result above questions.

(sec-transfer-tta)=
## Test-time and source-free adaptation

Test-time adaptation (TTA) changes the model on unlabelled target data as it arrives, and source-free adaptation does so without access to the source recordings. Both are attractive for EEG because they promise calibration-free use on a new person. The evidence shows that the promise holds for some method families on some tasks, and that methods imported from other domains often fail {cite:p}`Wang2025neurottt, Lee2026test, Jang2025calibration` or depend on labelled target data {cite:p}`Duan2025online`.

The positive results come mostly from motor imagery and SSVEP. A dual-stage alignment plus self-supervised TTA algorithm with single-trial updates raised average accuracy over the unadapted model by 4.90% on SSVEP and 3.64% on motor imagery, across five datasets and seven decoder backbones, and beat the second-best TTA method by under one point {cite:p}`Duan2025online`. Memory-augmented online adaptation beat the strongest TTA baseline by 2.22% on BCI IV IIb and 3.67% on OpenBMI, at a per-trial latency of about 40–60 ms {cite:p}`Zhang2026memory`. A backpropagation-free method that ranks augmented views beat unweighted averaging on all three datasets it tested, and reversing its learned ranking lowered accuracy by up to 2.06% {cite:p}`Li2026backpropagation`. Under label shift, online source-free SPD-manifold adaptation recovered a class-balanced geometric centre for imbalanced target streams {cite:p}`Chu2026rectifying`. A related source-free bias adaptation beat domain-specific batch normalisation by about 5% in a patient sleep group {cite:p}`Li2024spdim`. Failure-informed source-free expert routing raised mean macro-F1 by 0.080–0.166 over a non-aligned EEGNet anchor across LOSO protocols, while matching an EEGNet with EA and safe batch normalisation {cite:p}`Basit2026eeg`. All of these are author-defined cross-subject protocols.

The negative results are just as consistent. Entropy-based methods collapsed on cross-subject drowsiness detection: Tent reached an average F1 of 6.46% and CoTTA 10.47%, against 62.84–67.23% for the source models, while the pseudo-label method T3A improved on them {cite:p}`Jang2025calibration`. A systematic benchmark of 180 method-by-model-by-dataset comparisons found that TTA methods from other domains mostly degraded EEG foundation models under real distribution shift, with T3A the only consistently stable method {cite:p}`Lee2026test`. That benchmark reports both a matched split protocol and a release statement, which few TTA papers do.

:::{margin} Provenance
**Source:** "Our results highlight that distribution shift remains a fundamental challenge for deploying the evaluated EEG foundation models, and that the evaluated TTA methods from other domains do not transfer reliably in this benchmark, thereby motivating EEG-specific test-time adaptation approaches." {cite:p}`Lee2026test` (main text)
**Replication:** independently replicated
:::

:::{admonition} Evidence Conflict
:class: warning
**Does entropy-based test-time adaptation help EEG foundation models?** {cite:t}`Wang2025neurottt` report that "entropy-based TTA can outperform full-parameter self-supervised TTT in challenging cross-subject scenarios, likely because it avoids overfitting by tuning only normalization layers"; test-time training gave modest gains on a within-subject dataset and substantial gains on two cross-subject tasks. {cite:t}`Lee2026test` conclude that "the evaluated TTA methods from other domains do not transfer reliably in this benchmark", with Tent-style methods mostly degrading foundation models under clinical real-world shift. The two differ in task family (BCI versus clinical), in whether a domain-specific self-supervised stage precedes adaptation, and in batch regime. **Status:** open. The first result is contested; the second has been independently replicated.
:::

One hypothesis consistent with these results is that entropy-based adaptation helps when normalisation statistics have already been shaped on EEG by a self-supervised stage, which the first paper attributes to tuning only normalisation layers {cite:p}`Wang2025neurottt`. On this view it fails under clinical distribution shift, where gradient-based methods such as Tent degraded EEG foundation models {cite:p}`Lee2026test`. In class-imbalanced online motor-imagery streams, by contrast, a standard Riemannian re-centring baseline failed while an information-maximisation bias correction closed much of the gap to the offline reference {cite:p}`Chu2026rectifying`. Methods that pair adaptation with an alignment stage or with perturbation consistency also helped, without any self-supervised pretraining stage {cite:p}`Duan2025online, Zhang2026memory`. Plain Tent, by contrast, collapsed on cross-subject drowsiness detection {cite:p}`Jang2025calibration`. No paper here varies batch size and label balance under one protocol, so the hypothesis remains untested.

Visual decoding shows how much of a TTA gain can depend on the evaluation context. On THINGS-EEG2, a label-free structure-aware method lifted frozen SAMGA's cross-subject Top-1 accuracy from 25.65% to 59.22% and beat the strongest learnable baseline by 2.5 points {cite:p}`Chen2026hstta`. A transductive refinement over the held-out subject's test set raised Top-1 from 35.3% to 48.1% {cite:p}`Yadav2026structured`. An orthogonal re-alignment estimated from hubness-corrected pseudo-landmarks reached 53.23% Top-1, ahead of the strongest baseline by 17.45 points {cite:p}`Cui2026score`. Subject-adaptive whitening was the dominant source of improvement in another label-free calibration method, raising Top-1 from 9.2% to 13.7% {cite:p}`Huang2026sattc`. Subject-aware visual targets raised LOSO Top-1 from 22.4% to 34.4% {cite:p}`Jiang2026subject`. These numbers are not comparable with each other: the baselines, encoders and amount of target data used at test time all differ. More importantly, the best inference rule and the apparent ranking of frozen representations were not stable across changes in query-context size. The full-context winner was no longer optimal in 17 of 24 representation–context-size conditions, at an average Top-1 cost of 2.70 points {cite:p}`Xiao2026full`. A transductive gain is a property of the test batch as much as of the method.

Source-free adaptation across datasets is less mature. For emotion recognition from DEAP to SEED, one group's source-free method reached 65.84%, later improved to 69.56%, above re-implemented competing methods (binary labels) {cite:p}`Imtiaz2026practical, Imtiaz2026enhanced`. A foundation-model-guided co-adaptation framework improved each of three backbones by about 15% after adaptation on BCI IV-2a, FACED and SSVEP under LOSO, and beat the runner-up by 1.07–2.62% {cite:p}`Gong2026foundation`. It reports none of the five checklist items. A privacy-preserving framework combining alignment with adversarial training reported a 9.76% average gain over transfer methods without privacy mechanisms {cite:p}`Chen2024pat`. Federated mixup raised LOSO accuracy over FedAvg in both domain-generalisation and domain-adaptation settings {cite:p}`Liu2025mixeeg`. These methods address a deployment constraint, not a validity problem. Their gains are also measured against weaker unadapted references.

(sec-transfer-da-landscape)=
## Domain adaptation across applications: many claims, few shared protocols

Most transfer papers propose a new adaptation or generalisation method and report that it beats its chosen baselines under a cross-subject protocol. Taken one by one, these claims are plausible. Taken together, they show that the label "cross-subject" covers protocols too different to rank methods {cite:p}`Zhang2026cross, Xu2026much`. The most informative results are those that change the protocol and not the model {cite:p}`Yao2026temporal, Yu2026eeg`.

Emotion recognition on the SEED family is the clearest case. Under nominally LOSO cross-subject evaluation on SEED, reported accuracies include:
- 97.7% for a hyperbolic contrastive scheme {cite:p}`Alghamdi2025cross`
- 95.69% under an intra-session LOSO protocol {cite:p}`Wu2026ideal`
- 95.01% for a supervised variational network {cite:p}`Wu2026supervised`
- 94.86% for a multi-source adaptation network {cite:p}`Hu2025damsdan`
- 91.97% in the best session for adversarial source selection {cite:p}`Liu2026ssas`
- 89.76% for dual-stream pretraining {cite:p}`Li2026dsp`
- 86.82% for a bi-hemispheric adversarial model {cite:p}`Chen2026bi`
- 66.5% for a Morlet spectral transformer {cite:p}`Qing2026context`

A domain-generalisation benchmark that re-ran methods under one LOSO protocol found a best accuracy of 0.7941, for a well-tuned four-layer perceptron with representation self-challenging, and a best average across baselines of 0.7117 for mixup {cite:p}`Li2022benchmarking`. The spread of more than 30 points (97.7% against 66.5%) under one dataset and one split label is not method progress. It reflects differences in sessions used, feature extraction, whether baselines were re-run or copied, and whether test subjects watched the same film clips as training subjects. On that last point, stimulus identity alone can carry a large share of cross-subject SEED and FACED accuracy {cite:p}`Xu2026much`.

The ordering of transfer settings is more consistent than the absolute numbers. Cross-session transfer within a subject is easier than cross-subject transfer: on SEED, the bi-hemispheric model reached 92.71% cross-session against 86.82% cross-subject {cite:p}`Chen2026bi`, and the supervised variational network 96.84% against 95.01% {cite:p}`Wu2026supervised`. Multi-source marginal adaptation gained at least 7% cross-session and 3% cross-subject on SEED {cite:p}`Chen2021ms`. Cross-corpus transfer is harder again. A dual-view pretraining framework reached 68.01%–81.65% across six SEED, SEED-IV and SEED-V transfer tasks {cite:p}`Li2025attention`, and every model dropped sharply on unseen EEG and ECG domains in a domain-generalisation study, even where the proposed method still led {cite:p}`Ballas2023domain`. In one EEG–fNIRS study the same model reached 96.98% under subject-dependent five-fold evaluation and 62.56% under LOSO {cite:p}`Yu2026eeg`. On consumer-grade data, random-forest features beat EEGNet both within DREAMER and in transfer to SEED-VII, with a Cohen's d of 3.863 against the optimised network {cite:p}`ParedesOcaranza2025traditional`.

Within each paper, gains over the runner-up are usually small and the runner-up is self-selected. The multi-source network improved on its best baseline by 1.8 points {cite:p}`Hu2025damsdan`. The variational network gained 1.26 points cross-subject {cite:p}`Wu2026supervised`. Prototype-graph label propagation gained 2.17% over the best baseline {cite:p}`Dan2026prototypical`, and a hard–easy dual network gained 1.04% on SEED and 3.59% on SEED-IV over the second-best method {cite:p}`Wang2025hedn`. Larger margins appear when the reference is weak. Adversarial source selection gained about 33.52% over a non-transfer baseline {cite:p}`Liu2026ssas`, and a Mamba-based channel-prioritisation model reported margins over 20% on every SEED session {cite:p}`Zhou2026prism`. A few-shot adapter reached 98.95% on SEED-V with about 8% of the labelled target samples {cite:p}`Liu2025face`. A semantic-dynamic consistency network reported zero instances of negative transfer {cite:p}`Tang2025sdc`. Further cross-subject emotion-transfer methods report gains of the same kind under their own protocols {cite:p}`Xiao2024multi, Sartipi2024multi, Lu2024domain, Ding2025emt, He2026graph, Wu2026aligning, Wu2026region, Xiao2026modeling, Luo2024manifold, Tang2025sda, Albuquerque2019generalizing`, and one reports them for cross-session transfer within subject {cite:p}`Mirzaei2025eeg`. Related designs include contrastive alignment, physiology-informed label denoising and residual shrinkage {cite:p}`Xie2026cross, Zhu2026physiological, Feng2025cross`, and their primary treatment is in {ref}`sec-cognitive-affective-monitoring`. Two papers report more sobering results. A seven-class LOSO model reached about 40% accuracy {cite:p}`Zhou2026local`, and another model reduced cross-subject variability at a moderate, not higher, mean accuracy {cite:p}`Yang2026cross`. A continual-learning study found that no regularisation method gave a significant forward-transfer improvement over sequential fine-tuning across subjects {cite:p}`Peire2026affect`. Further affective transfer studies, using distillation, quantum kernels, generative augmentation, label-free gain scaling or Riemannian contrastive learning, report gains of the same kind. Five are cross-subject {cite:p}`Cui2026quantum, Sarikaya2025improved, Gu2026knowledge, Wang2026modeling, Xie2026mgmcl`, and two do not state their split {cite:p}`Zhang2025multimodal, Jang2025uncertainty`.

Motor imagery shows the same dispersion with a clearer floor. Calibration-free subject-independent networks reached only modest accuracy for most new users: of 55 subjects, 18 exceeded the 70% effective-control threshold with EEGNet, 10 with DeepConvNet and none with MIN2Net {cite:p}`Alimardani2023end`. Cross-subject motor imagery after Riemannian re-centring typically saturates around 50–53% {cite:p}`Manivannan2025geometry`. In a single-source-to-single-target setting on BCI IV-2a, a bi-discriminator adaptation network reached 58.79% average accuracy against 47.68%–52.57% for six comparators {cite:p}`Chen2024bdan`. Against these floors stand cross-session BCI IV-2a accuracies such as 84.65%, 23.15 points above ConvNet {cite:p}`Wang2026band`, and LOSO results such as 74.31% for an EA-plus-ICA pipeline with weight averaging {cite:p}`Sagayaraju2026overcoming`. Gains over weak references are large: an adaptive feature-refinement framework gained 13.88 points over ConvNet but 3.00 over a CORAL comparator {cite:p}`Liang2024adaptive`. Against strong references they shrink. A cross-subject decoding method gained 3.28% over ShallowConvNet, a difference that was not statistically significant {cite:p}`Li2025system`. Many further MI adaptation and generalisation methods report gains under their own cross-subject protocols {cite:p}`Xu2022dual, Zheng2025cross, Jin2026domain, Li2025motor, Zhao2026rmetnet, Qamar2026multi, Sartipi2024subject, Wang2025tcpl, Kim2026motor, Ma2024cross, Mao2025mcl, Jing2025ptsm, An2024subject, Li2026eva, Jiang2025recognition, Wang2026pa`. Others report gains under within-subject, cross-session designs {cite:p}`Zhang2023priming, Andrikopoulos2026eeg`. One more adapts a model trained on other subjects to a target subject {cite:p}`Tang2020conditional`, and one is presented as cross-subject without describing its subject partition {cite:p}`Zhang2026generative`. Their margins cannot be compared because their reference models, subject subsets and target-data access differ. A review of cross-subject fine motor imagery reaches the same conclusion for its subfield: no study compared more than one method family against another under a common dataset, split and calibration budget, so the evidence does not permit a ranking {cite:p}`Zhang2026cross`.

The most reliable gain in motor imagery comes from a little target data. Fine-tuning a five-subject CNN with 10% of a held-out subject's data gained 10.0, 18.8 and 22.1 points on two binary and one ternary classification task {cite:p}`Chen2025leveraging`. A model pretrained on a large public cohort moved from 64.60% zero-shot to 81.83% after brief session-specific calibration on different hardware, although the paper's abstract gives 81.38% for the same three-class setting {cite:p}`Zini2026robust`. Continual adaptation raised online four-class accuracy from 47.4% to 66.2% over three sessions {cite:p}`Huang2026continual`. In children with cerebral palsy, broad cross-subject pretraining, with or without brief calibration on the target session, achieved the highest detection accuracies, with means of 0.92 and 0.91, although the discussion describes both as consistently above 95% {cite:p}`Saadatyar2026enabling`. On a longitudinal online dataset, cross-subject training enabled calibration-free decoding for unseen subjects {cite:p}`Wimpff2025fine`. Comparing source-selection pipelines on two datasets, no single pipeline dominated every summary, and a confidence-gated pipeline matched full pooling at 37% of the runtime {cite:p}`Shen2026confidence`. Few-shot calibration is a protocol, and papers that use it should be compared with each other and not with calibration-free results.

Several evoked-response results transfer across subjects with small losses, although no study here compares paradigms under one protocol. One explanation is label structure: tasks whose labels vary within each subject lost far less under subject-independent evaluation than tasks with one label per subject {cite:p}`Wang2024causes`. Under LOSO across nine ERP datasets, an interpretable prototype network stayed within an average of 0.025 AUROC of the best baseline {cite:p}`Wyman2026erp`. A distribution-matching model-selection strategy reached F1 comparable to within-subject decoding on motor imagery, ERN and P300, but on a pooled split {cite:p}`Liu2026render`. For SSVEP, a calibration-free framework reached 29.2% at 0.3 s against 16.5% for TRCA {cite:p}`Wang2025fast`, and a source-quality-guided method reached 81.57% with one calibration trial per stimulus at 1.0 s {cite:p}`Lin2026sq`. Further SSVEP and ERP transfer methods report similar gains under their own protocols, cross-subject in five cases {cite:p}`Jiang2024ifuzzytl, Wang2026rethinking, Wang2026instance, Song2021msda, Li2025integrating`, pooled in two {cite:p}`Chen2025adaptive, Kilani2024optimization`, with source data merged with the target participant's first calibration sequences in one {cite:p}`Ma2025bayesian` and within-subject in one {cite:p}`Kueper2024avoidance`.

Clinical transfer pairs large patient-disjoint drops with large gains from personalisation. Leave-one-patient-out seizure prediction degraded substantially relative to pooled modelling, and domain adaptation recovered accuracy by 7.40% on CHB-MIT and 11.58% on SIENA, values that differ from the 10.30% and 7.4% given in the paper's abstract {cite:p}`Jemal2024domain`. Minimally labelled continual personalisation improved F1 by 21.33% over a leave-one-out baseline that failed on unseen patients {cite:p}`Shahbazinia2025personalization`. Fine-tuning with five minutes of patient-specific data per class reached 95.87% accuracy after strict leave-one-patient-out prediction {cite:p}`Ranasingha2025interpretable`. Cross-species transfer between canine and human seizure EEG raised unsupervised AUC above source-only training {cite:p}`Wang2024canine`. Near-ceiling subject-disjoint numbers also appear. They include an AUC of 0.9998 for neonatal seizure detection under subject-grouped five-fold cross-validation {cite:p}`Xu2026neonatal`, 97.22% LOSO accuracy on a 36-subject dementia dataset {cite:p}`Suffian2026eegdecoder` and 99.44% under a transductive leave-one-pair-out protocol {cite:p}`Ding2026style`. Each is a single study on a small cohort with no identity audit, and the leakage evidence above gives reason to ask for one. Other clinical and cross-modal transfer results report more modest numbers {cite:p}`Joshi2026eegsync, Ji2026subject, Zhang2025mclpd, Feng2025heterogeneous, Chen2025novel`, and one cross-modal pipeline is evaluated within subject {cite:p}`Wang2022cross`.

Outside these three domains, results that change the protocol are again the informative ones. Cross-dataset sleep staging was asymmetric: transfer from SHHS to Sleep-EDF beat the reverse by 5.3% and 10.97% {cite:p}`Tallal2026stda`. A channel-agnostic model matched or slightly exceeded U-Sleep on held-out studies, with macro F1 of 0.777 against 0.768 {cite:p}`Grieger2026anysleep`. In imagined speech, a spectral pipeline beat a time-domain pipeline under strictly subject-independent evaluation, at 49.03% against 37.97% {cite:p}`Trier2026decoding`. Under one fixed within-subject protocol across three inner-speech corpora, accuracies were 39.48% on a four-class task (chance 25%) and 20.60% and 25.53% on two eight-word tasks (chance 12.5%) {cite:p}`Suva2026inner`. Auditory-attention decoding generalised to unseen subjects in two studies {cite:p}`Nguyen2024aadnet, Accou2023clash`, and further cross-subject results cover vigilance, personality, sleep decoding, and image and cortical reconstruction {cite:p}`Gao2026cross, Li2026crossc, Postepski2026cnn, Pham2026cross, Lu2026spsc, Zheng2023si`, with one drowsiness study of unclear split {cite:p}`Zayed2025novel` and one within-subject speech study {cite:p}`Zheng2026joint`.

The direction of the within- versus cross-subject gap is itself contested in two settings. A subject-independent i-vector model beat subject-dependent models for cross-session workload classification, improving Session 3 accuracy from 0.44 to 0.48 {cite:p}`Lasko2024using`. A phase-template model for speech-stimulus identification reached 74.96% subject-independent against 36.57% subject-specific {cite:p}`Malekmohammadi2025speech`. An inter-subject meditation classifier reached up to 96.4%, which its authors describe as comparable to the best intra-subject results; in its own matched comparison, intra-subject accuracy was still higher, at 98.2% against 94.1% {cite:p}`Panachakel2025subject`, so it is not a reversal. Consistent with the usual direction, the inter-subject meditation study of another group found lower accuracy in every instance than its own intra-subject study, with a mean of 62.3% in one example against 72.1% intra-subject {cite:p}`Liyanagedera2025machine`. One reading consistent with these results is that pooling many subjects helps when per-subject data are scarce, so a subject-independent model can beat a subject-dependent one trained on little data. If so, the reversals concern training-set size and are not evidence that identity is irrelevant.

(sec-transfer-devices)=
## Sessions, montages and devices

Transfer across sessions of the same person is easier than transfer across people, but it is not free. A personal adapter fitted on day one kept part of its gain on day two in 54 subjects {cite:p}`Tao2026personal`. Replacing the within-session validation set used for early stopping with 50 labelled epochs from the target session improved binary cross-session workload accuracy on all 14 directional transfer pairs, by 2.7–4.4 points on average {cite:p}`G2026target`. Domain-specific SPD batch normalisation contributed to transfer across sessions as well as subjects {cite:p}`Kobler2022spd`. A universal domain-adaptation framework treated the unlabelled evaluation session as the target domain and improved cross-session motor imagery {cite:p}`Zhang2023priming`. In cross-day EEG biometrics, target-session calibration was what moved identification from 44.82% to 98.70% for one classifier {cite:p}`Chen2026interpretable`. The person is stable across days, and a short calibration on the day is the most dependable bridge between sessions.

Montage and device shifts add a spatial problem to the statistical one. Physics-informed channel interpolation combined with Riemannian alignment transferred better than alternatives when training data contained few target channels {cite:p}`Mellot2024physics`. Spatial distillation with distribution alignment beat homogeneous transfer across headsets by exploiting extra source channels {cite:p}`Liu2025spatial`. Combining heterogeneous-montage datasets through graph and latent-alignment models beat single-dataset CNNs, which reached 64.5% and 63.9% on BCIC 2a and OpenBMI, while restricting to common channels lost accuracy {cite:p}`Han2023eeg`. A coordinate-conditioned model pretrained on five datasets and 132 subjects transferred without calibration to nine held-out sets. With five or fewer electrodes it beat both interpolations in nearly every subject, whereas spherical-spline interpolation was superior with 15 or more electrodes on dense montages {cite:p}`Higashi2026coordinate`. A neural-field model generated signals at unseen electrode positions and improved downstream decoding on BCI2000 by 0.01–0.02 accuracy over the strongest baseline, a small margin {cite:p}`Liu2026coordinate`.

Foundation models were expected to dissolve this problem, and so far they have not. Montage-flexible foundation models did not keep predictions stable across electrode configurations, and the cross-montage drop was larger for motor imagery than for resting state, consistent with motor imagery relying on focal sensorimotor channels {cite:p}`Steglich2026representational`. For models facing heterogeneous montages, channel adapters were not a universal default, and a fixed channel mapping or native handling was best in 18 of 25 model–task cells. For one model a fixed external map beat native handling by up to 13.9 points, at 81.9% against 68.0% on depression {cite:p}`Kokate2026eeg`. LoRA adaptation for stroke motor imagery was strongly architecture-dependent. Head-only probing stayed near chance for every model, and with LoRA LaBraM-base stayed at 0.499 while REVE-base improved to 0.847 {cite:p}`Nguyen2026lightweight`. Parameter-efficient self-supervised adaptation lifted frozen linear probes most strongly on out-of-distribution tasks, by 29.5 AUROC points on CHB-MIT for CBraMod, and raised CHB-MIT seizure AUCPR for CBraMod from 17.35 to 24.62 {cite:p}`Dani2026parameter`. A re-analysis that re-ran the released code found that the CHB-MIT gain disappears once adaptation starts from the loaded pretrained weights and the probe is read in eval mode, with gains of −0.6 for BIOT and +0.01 for CBraMod on the same split {cite:p}`Johny2026large`. The size of this adaptation benefit is therefore contested, and the conflict is presented in {ref}`sec-interpretability-validity`. One-to-one transfer of pretrained motor-imagery embeddings across twelve MOABB datasets used the MOABB library for both data access and normalised evaluation, and released code and models {cite:p}`Guetschel2023transfer`. It is one of the few transfer studies here whose numbers can be placed on a community protocol. A leave-one-dataset-out comparison of a gauge-aware field-transport model against BIOT reported a positive effect in every target {cite:p}`Zhou2026graft`. A tokenisation-plus-transformer model was evaluated within session and on zero-shot cross-session, cross-subject and sensor-failure generalisation {cite:p}`Chau2024generalizability`.

Cross-modal and cross-species transfer extends the same logic beyond scalp EEG. EEG spatial patterns from healthy subjects were transferred to fNIRS motor-imagery classification in stroke patients {cite:p}`Feng2025heterogeneous`, and an EEG–fNIRS pipeline improved fNIRS accuracy by at least 6% on average {cite:p}`Wang2022cross`. A multi-channel-to-single-channel distillation framework beat a channel-matched model trained from random initialisation on the same physical channel, though component effects varied by task and metric {cite:p}`Gu2026knowledge`. Scalp EEG was used to reconstruct intracranial signals for unseen patients when a channel-selection strategy picked viable subjects {cite:p}`Pham2026cross`. Canine and human seizure recordings were bridged by combining alignment, channel resizing, adaptation and distillation {cite:p}`Wang2024canine`. These studies show that alignment ideas travel. They do not show that the transferred representation is free of the source population's idiosyncrasies.

Continual and lifelong adaptation is the session problem stretched over many subjects. In subject-incremental motor imagery, a retention and transfer method beat other continual-learning approaches {cite:p}`Li2024personalized`. A prototype-guided method without stored exemplars kept backward transfer near zero, while regularisation baselines forgot heavily {cite:p}`Li2025prototype`. Two unsupervised individual continual-learning frameworks improved on the BrainUICL baseline while using a fraction of its buffer {cite:p}`Xie2026adaptive, Zhou2025spiced`. For emotion recognition, however, regularisation-based continual learning gave no significant forward transfer over sequential fine-tuning {cite:p}`Peire2026affect`. Personalised seizure detection gained most from continual updates with minimal labels {cite:p}`Shahbazinia2025personalization`.

Transfer also opens attack and privacy surfaces, and the identity results above make them concrete. Released foundation-model embeddings leak attributes of held-out subjects {cite:p}`Tai2026pretrained`. An adversarial attack crafted only through a public foundation encoder and a small labelled reference set transferred to private downstream models, causing an average balanced-accuracy drop of 22.90 points across 36 configurations, against 5.93 for a task-agnostic baseline {cite:p}`Cong2026sw`. Active poisoning of source-domain samples raised backdoor attack success from 83.2% to 94.3% for EEGNet on P300 at the same poisoning rate {cite:p}`Jiang2024active`. Euclidean alignment followed by adversarial training improved both benign accuracy and robustness over adversarial training without alignment {cite:p}`Chen2024alignment`, and alignment-based privacy-preserving transfer has been proposed for source-free and federated settings {cite:p}`Chen2024pat`, and mixup-based federated learning for cross-subject transfer {cite:p}`Liu2025mixeeg`. Representations that carry subject and recording attributes therefore expose those attributes, and shared pretrained encoders give attackers a transferable surface.

(sec-transfer-closing)=
## What transfer evaluation has to control

The evidence in this section supports a narrower and firmer conclusion than any single paper states. Leaky splits inflate EEG decoding most for labels that are constant within a subject, and the inflation is recurrent and large for several hand-crafted-feature pipelines and trait labels {cite:p}`Aggul2026window, Wang2024causes, Geethapriya2026subject, Ugail2026quantifying`. Subject-disjoint splits remove that inflation but not the subject axis. Subject identity is strongly decodable from hand-crafted features and foundation-model embeddings {cite:p}`Kommineni2026aperiodic, Muhaimin2026riemannian, Duarte2026disentangling`. In one single-study audit of small clinical cohorts it dominated frozen embeddings and grew under fine-tuning {cite:p}`Lin2026identity`, although sleep staging from identity-rich features still generalised to unseen subjects {cite:p}`Duarte2026disentangling`. Shared stimuli {cite:p}`Xu2026much, Yao2026temporal` and patient overlap between the stages of a multi-stage training pipeline {cite:p}`Zhou2026preventing` are further leakage paths that a final-stage subject hold-out does not close. Alignment and adaptation help within the protocol on which they were measured. They can help little or hurt on a new dataset, paradigm or pipeline {cite:p}`Xu2020cross, Li2026multi, Lee2026test, Jang2025calibration`. The strongest audits are mostly single, unreplicated studies, and the strongest negative pretraining control is contested {cite:p}`Lin2026identity, Zare2026negative, Notaro2026alignment, Tai2026pretrained`.

Five protocol elements follow from this evidence for any transfer claim:
- a subject-disjoint split, with stimulus or session hold-out wherever labels or stimuli are shared across subjects
- an identity audit that reports how well the representation predicts the subject
- a random-initialisation control of the same architecture under the same split
- a re-run, not a copy, of the strongest baseline under that split
- a named evaluation protocol (MOABB, Open EEG Bench, NeuroAtlas or a challenge) where one exists

Each element has been reported somewhere in the transfer literature {cite:p}`Bleuze2022tangent, Guetschel2023transfer, Wei2022beetl, Aristimunha2025eeg, Zare2026negative, Deng2026deft`, but no claim in the checklist table reports both the random-initialisation control and the identity test. The recommendations that turn these elements into evaluation protocols that defeat identity shortcuts are collected in {ref}`sec-conclusion-recommendations`.

What none of these protocols can settle is what a model that passes them actually uses. A subject-disjoint, stimulus-disjoint score above chance shows that something transfers. It does not show that the transferred feature is the neural correlate of the target state and not a residue of identity, montage, artefact or recording site {cite:p}`Kommineni2026aperiodic, Mussabayeva2026physiotrace, Wrobel2026region, Steglich2026representational`. Can interpretability methods tell which of these a model relies on? That question moves the argument from evaluation to explanation, and {ref}`sec-interpretability-validity` takes it up.
