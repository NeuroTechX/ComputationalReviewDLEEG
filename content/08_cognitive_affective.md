(sec-cognitive-affective-monitoring)=
# Cognitive, affective and mental-state monitoring

{ref}`sec-brain-computer-interfaces` showed that within-subject evaluation flatters offline decoders, and it asked how far that inflation grows when labels belong to whole trials. In affective and mental-state EEG the inflation is especially large. Here the label usually belongs to a whole trial, a film clip or a recording session, and not to a single event, so every window cut from one trial inherits the same label and the same subject. When windows from all subjects are shuffled into training and test folds, a decoder can score well by recognising the trial or the person instead of the state {cite:p}`Pandilova2026participant, Racz2026information, Aggul2026window, Lee2023risk`. The consequences run through emotion recognition, workload and fatigue estimation, and psychiatric screening alike. In the same-paper audits available, the split protocol moved reported performance more than the choice of architecture did, although the size of the gap also depends on model family {cite:p}`Geethapriya2026subject`.

This section argues that affective and mental-state decoding grew quickly on a few small corpora, chiefly DEAP, SEED and FACED. Pooled and within-subject splits on these corpora produce near-ceiling accuracies that fall sharply once subjects, and in some designs stimuli, are held out {cite:p}`Algarni2022deep, Chen2023large, Xu2026much, Kukhilava2025evaluation, Qing2026context`. Label validity and dataset monoculture then limit what the remaining numbers mean. Every performance figure below carries its split protocol and its evaluation protocol. Almost all evaluation protocols in this domain are author-defined. None of the results discussed here was obtained under MOABB or Open EEG Bench, which cover neither these tasks nor these splits. The exceptions are challenge protocols, such as the passive-BCI cross-session workload competition and the EEG Foundation Challenge {cite:p}`Roy2022retrospective, Aristimunha2025eeg`, and audits that run several protocols on one dataset {cite:p}`Racz2026information, Booth2026benchmarking`. Definitions of pooled, within-subject and cross-subject splits follow {ref}`sec-datasets-benchmarks-evaluation`.

(sec-08-change-since-2018)=
## What changed since the baseline from 2010 to 2018

The 154 papers reviewed by {cite:t}`Roy2019deep` were coded, as 156 rows, in that review's data-item table; the counts in this paragraph come from that coding. Monitoring was already a substantial application domain, at 34 of 156 rows. Within it, 18 rows were affective and 12 cognitive. The data were mostly private: 20 monitoring rows used internal recordings and 8 used DEAP. Evaluation was mixed, with 19 rows inter-subject, 10 intra-subject, 3 not stated and 2 reporting both. Code was available for 2 of the 34 rows. The 2019–2026 evidence differs from that baseline along each of the seven anchor data-item dimensions:

- **Application domain.** Public affective corpora with more participants, such as SEED and the 123-participant FACED dataset {cite:p}`Chen2023large, Li2021cross`, now sit alongside psychiatric and neurodevelopmental screening for depression, schizophrenia, ADHD and autism {cite:p}`Li2020deep, Shoeibi2021automatic, DubreuilVall2020deep, Tawhid2021spectrogram`. Consumer-grade and wearable devices have entered with them {cite:p}`Suzuki2024machine, Kutafina2021tracking, Nandini2025ensemble`.
- **Data and preprocessing.** Dataset monoculture persists. Many emotion papers report on SEED or DEAP, and workload papers on STEW, so a new method is usually tested on the same few hundred recordings as its competitors {cite:p}`Li2022benchmarking, Fan2022eeg, Roy2023hybrid, Xing2019sae`.
- **Input representation.** Engineered features remain competitive. Differential-entropy, band-power and connectivity inputs are common, and band power alone is not beaten by six foundation models on FACED emotion {cite:p}`Jeon2026controlled, Guragain2026attention, Gupta2021subject`.
- **Architecture.** Graph networks, transformers and state-space models joined the convolutional and recurrent designs of the baseline period {cite:p}`Li2021cross, He2026graph, Siddhad2024drowzee, Xie2026cross`.
- **Training procedure.** Domain adaptation, self-supervised pretraining and test-time adaptation are now routine, and their benefit is conditional {cite:p}`Chen2021ms, Kan2022self, Jang2025calibration, Weng2026masked`.
- **Evaluation and baselines.** Leakage audits and leave-one-subject-out (LOSO) benchmarks now exist, yet pooled splits are still common {cite:p}`Kukhilava2025evaluation, Girard2023enhanced, Racz2026information, Pandilova2026participant`.
- **Reproducibility.** Audits, benchmarks and a few models now release code, per-cell results or weights {cite:p}`Jeon2026controlled, ElOuahidi2025reve, Booth2026benchmarking, Leng2026edugage`. Most model papers state neither weights nor a licence, so their comparisons cannot be rerun.

The application-domain shift is quantified by {numref}`fig-sec8-headline-numbers-by-split`. The evaluation shift is quantified by {numref}`fig-sec8-same-paper-leakage-gap` and {numref}`fig-sec8-adhd-same-dataset-by-split`.

(sec-08-headline-numbers)=
## Headline numbers track the split protocol

Reported accuracies in this domain crowd against the ceiling. On DEAP, a feature-selected stacked Bi-LSTM reports 99.45% valence accuracy from a 70/30 split of a pooled feature matrix (pooled; author-defined) {cite:p}`Algarni2022deep`. A CNN on alpha-asymmetry images reports 98.85% accuracy for major depression against controls (pooled; author-defined) {cite:p}`Kang2020deep`. A spectrogram CNN reports 99.15% for autism detection (pooled; author-defined) {cite:p}`Tawhid2021spectrogram`. A stacked LSTM-GRU ensemble reports about 99% discrete-emotion accuracy on a consumer headband with a pooled 60:20:20 split {cite:p}`Nandini2025ensemble`. On consumer-grade Emotiv data, by contrast, random-forest feature models outperform EEGNet, and the authors conclude that their findings challenge the assumption that architectural complexity universally improves consumer-grade biosignal processing {cite:p}`ParedesOcaranza2025traditional`. The splits differ (pooled against five-fold within-dataset and cross-dataset), so this conflict with {cite:t}`Nandini2025ensemble` is open. Comparable figures appear for driver fatigue, for schizophrenia on pooled trial images and for depression on segment splits {cite:p}`Ardabili2024novel, Siuly2023exploring, Jan2022applying`.

{numref}`fig-sec8-headline-numbers-by-split` places 188 such numbers by split protocol and metric family. Pooled-split accuracies sit mostly in the top band of the axis. Cross-subject accuracies spread from the high nineties down to near chance, and multi-class cross-subject results such as 40.1% for seven-class SEED-VII and 41.47% for SEED-IV sit far below the binary results partly because chance is lower {cite:p}`Zhou2026local, Weng2026masked, Kanai2026predicting, Fdez2021cross`. A ten-class cognitive-task decoder, for instance, reaches 30.13% balanced accuracy against 10% chance {cite:p}`Kanai2026predicting`, while binary cross-subject SEED reaches 91.6% {cite:p}`Fdez2021cross`. The figure supports a descriptive claim and nothing more. Datasets, class counts and task domains differ between columns, so the gap between columns cannot be attributed to the split alone.

:::{figure} ../figures/fig_sec8_headline_numbers_by_split.png
:name: fig-sec8-headline-numbers-by-split
:width: 100%
**Headline numbers by split protocol.** Reported performance of affective, workload, cognitive-state and psychiatric-screening models from 188 reported results, one point per reported number, faceted by metric family (rows) and split protocol (columns: cross-subject, within-subject, pooled, unclear). Marker shape gives the evaluation-protocol tag (hollow circle, author-defined; filled down-triangle, a named public dataset). A named dataset is not a standard evaluation protocol: these rows include in-house, self-collected and Kaggle datasets evaluated under the authors' own splits. The class count, and hence chance, is not stated for 125 of the 188 plotted points. Within each panel, points are grouped by class count; dashed lines mark 50% chance for binary tasks and for AUROC, and short grey bars mark the chance level of each multi-class row. The right-hand column draws the two same-paper leakage audits as arrows from the leaky to the leakage-free estimate {cite:p}`Racz2026information, Aggul2026window`. Of 234 rows, 2 were removed before plotting because their sources could not be verified, and 44 further rows are listed but not drawn (extraction artefacts or duplicates, rows with flagged values, values that could not be confirmed in the source text, ranges, non-accuracy metrics, off-domain tasks, and the two audit rows drawn as arrows). Values are as reported by each paper under its own task, dataset, class count and split; no number is MOABB- or Open EEG Bench-comparable, and no pooled statistic is computed. Only accuracy-family metrics on a percentage scale are plotted; error, correlation, delta and qualitative results are excluded. Chance level differs by class count (binary vs 3- to 10-class). Pooled (random epoch/window) splits are subject to identity leakage: for {cite:t}`Racz2026information` and {cite:t}`Aggul2026window` the leakage-free estimates in the same papers are 58.06% and 60.98%, against 86.33% and 95.59% plotted. Split-protocol groups differ in task-domain mix (emotion, workload, psychiatric), so between-group differences are not attributable to the split alone.
:::

:::{dropdown} 📓 Figure code
```python
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)) if '__file__' in globals() else os.getcwd())
import sys, re
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from shared_style import COLORS, SPLIT_COLORS, EVAL_MARKERS, apply_style_print, save_figure, add_panel_label
apply_style_print()

df = pd.read_csv('../data/fig_sec8_headline_numbers_by_split_data.csv')
print('rows loaded:', len(df))
print(df['split_protocol_class'].value_counts().to_dict())

# ---

def metric_family(label):
    m = str(label).lower()
    excl = ['mae', 'rmse', 'mape', 'r^2', 'r-squared', 'r2', 'correlation', 'isc', 'gain', 'drop',
            'change', 'difference', 'macro-average score', 'mean score', 'precision/f1 mean', 'adapacc']
    if any(e in m for e in excl):
        return None
    if m.startswith('acc') or m.startswith('test acc') or m.startswith('mean acc'):
        return 'accuracy'
    if 'auc' in m or 'auroc' in m:
        return 'AUROC'
    if 'balanced' in m or 'bacc' in m or re.search(r'\bbac\b', m):
        return 'balanced accuracy'
    if 'f1' in m and 'acc' not in m:
        return 'F1'
    if 'acc' in m:
        return 'accuracy'
    return None

def num_tokens(s):
    s = str(s).replace('\u2212', '-')
    out = set()
    for t in re.findall(r'\d+(?:\.\d+)?', s):
        t2 = t.lstrip('0') or '0'
        if '.' in t2:
            t2 = t2.rstrip('0').rstrip('.')
        if t2.startswith('.'):
            t2 = '0' + t2
        out.add(t2)
    return out

def traceable(row):
    v = row['value_numeric']
    if pd.isna(v):
        return False
    src = str(row['value_source_sentence'])
    toks = num_tokens(src)
    cands = set()
    for x in (v, v * 100, v / 100):
        for fmt in ('{:.0f}', '{:.1f}', '{:.2f}', '{:.3f}', '{:.4f}', '{:g}'):
            cands |= num_tokens(fmt.format(x))
    if toks & cands:
        return True
    m = re.search(r'\d+(?:\.\d+)?', str(row['value']))
    return bool(m and m.group(0) in src)

OFF_DOMAIN = ['TUAB', 'Siena', 'PhysioNet-MI', 'PhysioNet Motor Imagery', 'CHB-MIT', 'R-Peak', 'RSVP']
AUDIT_ARROWS = {'Racz2026information': 58.06, 'Aggul2026window': 60.98}   # leakage-free values in the same source sentences
AUDIT_LABELS = {'Racz2026information': 'Racz and Csukly\n2026 (RepOD,\nCNN)', 'Aggul2026window': 'Aggul 2026\n(ADHD,\nRandom Forest)'}

def exclusion_reason(row):
    st = row['audit_row_status']
    if st == 'excluded_from_plot':
        return 'non-recoverable value or duplicate record'
    if st == 'flag_only':
        return 'integrity flag: ' + str(row['audit_row_status_reason']).split(':')[0]
    if not traceable(row):
        return 'value not found in its source sentence'
    v = re.sub(r'\(.*?\)', '', str(row['value']).lower())
    if 'up to' in v or '~' in v or re.search(r'\d\s*[-\u2013]\s*0?\.?\d', v) and 'vs' not in v and '±' not in v:
        return 'range, up-to or approximate value'
    if metric_family(row['metric']) is None:
        return 'metric not accuracy, balanced accuracy, F1 or AUROC'
    if any(o.lower() in str(row['study_system']).lower() for o in OFF_DOMAIN):
        return 'task not cognitive, affective or mental-state'
    if row['cite_key'] in AUDIT_ARROWS:
        return 'drawn as same-paper leaky -> leakage-free arrow'
    return ''

df['exclusion_reason'] = df.apply(exclusion_reason, axis=1)
df['family'] = df['metric'].map(metric_family)
df['value_pct'] = np.where(df['value_numeric'] <= 1.0, df['value_numeric'] * 100, df['value_numeric'])

WORDS = {'two': 2, 'three': 3, 'four': 4, 'five': 5, 'six': 6, 'seven': 7, 'eight': 8, 'nine': 9, 'ten': 10}
def n_classes(row):
    t = (str(row['taxonomic_level']) + ' ' + str(row['metric'])).lower()
    m = re.search(r'(\d+)-class', t)
    if m:
        return int(m.group(1))
    for w, k in WORDS.items():
        if w + '-class' in t or w + ' class' in t:
            return k
    if 'binary' in t:
        return 2
    nvs = len(re.findall(r'\bvs\.?\b', t))
    if nvs:
        return nvs + 1
    return np.nan

df['n_classes'] = df.apply(n_classes, axis=1)
df['class_group'] = np.where(df['n_classes'] == 2, 'binary', np.where(df['n_classes'] > 2, 'multi-class', 'not stated'))

plot_df = df[df['exclusion_reason'] == ''].copy()
excluded = df[df['exclusion_reason'] != ''][['row_index', 'cite_key', 'metric', 'value', 'split_protocol_class', 'exclusion_reason']]
print('rows before exclusions:', len(df), '| plotted:', len(plot_df), '| excluded:', len(excluded))
print(excluded['exclusion_reason'].value_counts().to_dict())
print(pd.crosstab(plot_df['family'], plot_df['split_protocol_class']))
excluded.to_csv('../data/fig_sec8_headline_numbers_by_split_excluded.csv', index=False)

# ---

FAMILIES = ['accuracy', 'balanced accuracy', 'F1', 'AUROC']
SPLITS = ['cross-subject', 'within-subject', 'pooled', 'unclear']
GROUPS = ['binary', 'multi-class', 'not stated']
rng = np.random.default_rng(0)

counts = plot_df.groupby('family').size()
fig = plt.figure(figsize=(7.2, 8.6))
gs = fig.add_gridspec(4, 5, height_ratios=[3.0, 1.4, 1.4, 1.4], width_ratios=[1, 1, 1, 1, 0.75],
                      hspace=0.45, wspace=0.12)
axes = {}
for i, fam in enumerate(FAMILIES):
    for j, sp in enumerate(SPLITS):
        ax = fig.add_subplot(gs[i, j])
        axes[(fam, sp)] = ax
        sub = plot_df[(plot_df['family'] == fam) & (plot_df['split_protocol_class'] == sp)]
        for g_i, grp in enumerate(GROUPS):
            gsub = sub[sub['class_group'] == grp]
            x = g_i + rng.uniform(-0.22, 0.22, len(gsub))
            for xi, (_, r) in zip(x, gsub.iterrows()):
                mk, filled = EVAL_MARKERS.get(r['evaluation_protocol_class'], ('o', False))
                col = SPLIT_COLORS[sp]
                ax.scatter(xi, r['value_pct'], s=16, marker=mk, linewidths=0.8,
                           facecolors=col if filled else 'none', edgecolors=col, zorder=3)
                if fam in ('accuracy', 'balanced accuracy') and grp == 'multi-class' and not np.isnan(r['n_classes']):
                    ax.plot([xi - 0.12, xi + 0.12], [100 / r['n_classes']] * 2, color=COLORS['chance_line'], lw=0.8, zorder=2)
        if fam in ('accuracy', 'balanced accuracy'):
            ax.plot([-0.4, 0.4], [50, 50], ls='--', color=COLORS['chance_line'], lw=0.8, zorder=1)
        if fam == 'AUROC':
            ax.axhline(50, ls='--', color=COLORS['chance_line'], lw=0.8, zorder=1)
        ax.set_ylim(0, 102)
        ax.set_xlim(-0.6, 2.6)
        ax.set_xticks(range(3))
        ax.set_xticklabels(['bin.', 'multi', 'n.s.'] if i == 3 else [])
        if j == 0:
            ax.set_ylabel(f'{fam} (%)')
        else:
            ax.set_yticklabels([])
        if i == 0:
            ax.set_title(sp, color=SPLIT_COLORS[sp], fontsize=9, fontweight='bold')
        ax.text(0.97, 0.03, f'n={len(sub)}', transform=ax.transAxes, ha='right', va='bottom', fontsize=7,
                color=COLORS['gray_700'])

# Same-paper leakage audits: leaky -> leakage-free arrows
audit_rows = df[df['cite_key'].isin(list(AUDIT_ARROWS))]
for i, fam in enumerate(FAMILIES):
    ax = fig.add_subplot(gs[i, 4])
    ax.set_ylim(0, 102); ax.set_xlim(-0.6, 0.6); ax.set_xticks([]); ax.set_yticklabels([])
    if i == 0:
        ax.set_title('same-paper\naudits', fontsize=9, fontweight='bold')
    for _, r in audit_rows.iterrows():
        if r['family'] != fam:
            continue
        hi, lo = r['value_pct'], AUDIT_ARROWS[r['cite_key']]
        ax.scatter(0, hi, s=18, marker='o', facecolors='none', edgecolors=SPLIT_COLORS['pooled'], zorder=3)
        ax.annotate('', xy=(0, lo), xytext=(0, hi),
                    arrowprops=dict(arrowstyle='->', color=COLORS['gray_700'], lw=1.0))
        ax.scatter(0, lo, s=18, marker='o', facecolors=SPLIT_COLORS['cross-subject'], edgecolors=SPLIT_COLORS['cross-subject'], zorder=3)
        ax.text(0.08, (hi + lo) / 2, AUDIT_LABELS[r['cite_key']], fontsize=6.5, va='center')
        ax.plot([-0.4, 0.4], [50, 50], ls='--', color=COLORS['chance_line'], lw=0.8, zorder=1)

from matplotlib.lines import Line2D
handles = [Line2D([], [], marker='o', ls='', mfc='none', mec='k', label='author-defined protocol'),
           Line2D([], [], marker='v', ls='', mfc='k', mec='k', label='named public dataset (not a standard evaluation protocol)'),
           Line2D([], [], ls='--', color=COLORS['chance_line'], label='chance, binary / AUROC'),
           Line2D([], [], ls='-', color=COLORS['chance_line'], label='chance, multi-class row')]
fig.legend(handles=handles, loc='lower center', ncol=4, frameon=False, bbox_to_anchor=(0.5, 0.005), fontsize=7.5)
fig.text(0.5, 0.035, 'class count (bin. = binary; multi = 3- to 10-class; n.s. = not stated)', ha='center', fontsize=8)
save_figure(fig, '../fig_sec8_headline_numbers_by_split.png')
print('saved ../fig_sec8_headline_numbers_by_split.png')
```
:::

Author labels for the split are an unreliable guide to which column a number belongs in. A multimodal mood-recognition model is described as cross-subject, yet its stated protocol is a random 8:2 division of the data; its 93.12% on SEED is therefore a pooled number {cite:p}`Dong2024multi`. A leave-one-subject-out domain-generalisation benchmark on the same corpus tops out at 0.7941 {cite:p}`Li2022benchmarking`. An EEG-fNIRS model reports 98.03% ternary emotion accuracy, but the result holds only under a within-subject random window-level split. Its cross-subject transfer, even with target-subject fine-tuning, averages 67.76 ± 14.33% {cite:p}`Wang2026eegb`. In the same way, a cross-subject CNN reports competitive SEED accuracy while noting that many reference cross-subject studies use the excluded users' data for validation {cite:p}`Cimtay2020investigating`. Each number in this section is therefore filed by the split stated in the methods text, not by the label in the title or abstract {cite:p}`Dong2024multi, Wang2026eegb, Cimtay2020investigating`.

(sec-08-leakage-audits)=
## Same-paper audits isolate the leakage

Cross-study figures confound split with dataset. Same-paper comparisons do not, because the model, the data and the pipeline are held fixed and only the partition changes. Four independent audits of this kind cover clinical-state and affective EEG, and they agree in direction.

- {cite:t}`Racz2026information` re-tested convolutional, ensemble and foundation-model pipelines on three open schizophrenia datasets. Leakage scenarios inflate schizophrenia classification by up to more than 30% compared with leakage-free evaluation. On RepOD, a CNN reaches 86.33% under epoch-random folds and 58.06% under subject-based folds (pooled versus cross-subject; author-defined stratified 7-fold).
- {cite:t}`Aggul2026window` held a Random Forest audit fixed on the 121-child ADHD dataset. Random-window balanced accuracy was 95.59% and participant-disjoint balanced accuracy 60.98%, a 34.61-point difference (pooled versus cross-subject; author-defined 8-fold). The leakage effect replicated in a Parkinson's cohort, and under participant-disjoint evaluation no neural architecture significantly outperformed the others.
- {cite:t}`Lee2023risk` showed that trial-wise cross-validation after cropping-based augmentation inflates PTSD accuracy. CNN-13 surpassed 80% (81.54%) under the leaky protocol. Its best subject-wise accuracy was 74.24% (author-defined).
- {cite:t}`Pandilova2026participant` found that once participants were held out, trial-level AUC for emotion decoding ranged from 0.455 to 0.565 across the eight leak-free estimates on DEAP and DREAMER, and the FACED repeat fell in the same range, with valence at 0.559 (cross-subject; author-defined).

:::{margin} Provenance
**Source:** "Our findings explicitly demonstrate that bias introduced by various leakage scenarios can inflate SZ classification performance by up to > 30%." {cite:p}`Racz2026information` (main text)
**Replication:** independently replicated
:::

These four studies are independently replicated in the sense used throughout this review: separate laboratories, separate disorders or affective tasks, and separate data, the same direction of effect {cite:p}`Racz2026information, Aggul2026window, Lee2023risk, Pandilova2026participant`. A fifth paper corrects the splitting and standardisation of an earlier mental-state benchmark and re-establishes accuracies after removing the leak, with a random forest best at 66.3% {cite:p}`Girard2023enhanced`. Together they make leakage the default explanation for an unexplained near-ceiling number, not an exotic failure.

{numref}`fig-sec8-same-paper-leakage-gap` collects every paper in this domain that reports both a lenient and a subject-disjoint arm. Twenty-one papers report both arms, one of them for two contrasts, and in 20 of the 21 papers the subject-disjoint arm is lower. The single exception compares cross-session with cross-subject SEED accuracy and is a domain-adaptation result {cite:p}`Chen2021ms`. The gaps are not one quantity, and the figure keeps them apart. Panel A measures leakage. A mindfulness-state classifier falls from 98.33% under a mix-subject split to 48.95% inter-subject, below the CSP and FBCSP baselines that it beat under pooling {cite:p}`Shang2023eeg`. A workload DNN falls from 90.37% to 59.52% under leave-one-person-out evaluation {cite:p}`Wang2023characterisation`. A drowsiness network falls from 0.87 to 0.76 under LOSO {cite:p}`Jeong2019classification`. Panel B measures inter-subject variability. On FACED, binary accuracy is 78.8% intra-subject and 69.3% cross-subject {cite:p}`Chen2023large`. On SEED, two-class accuracy is 95.2% subject-dependent and 75.1% subject-independent {cite:p}`Emsawas2022multi`. On the L-FAME meditation corpus, intra-subject AUC exceeds 97% while cross-subject performance plateaus between 66% and 70% {cite:p}`Li2026l`.

:::{figure} ../figures/fig_sec8_same_paper_leakage_gap.png
:name: fig-sec8-same-paper-leakage-gap
:width: 100%
**Lenient versus subject-disjoint arms within papers.** Each row joins the lenient arm (open marker; orange-red for pooled or window splits, amber for within-subject or personalised training) to the subject-disjoint arm (filled blue marker) reported in the same paper. Marker shape gives the metric (circle, accuracy; triangle, balanced accuracy; square, AUC); proportions are shown multiplied by 100; the grey tick on each row marks chance for that row where the class count is known. Twenty-one papers contribute 22 pairs, because {cite:t}`Booth2026benchmarking` contributes two; 20 pairs are drawn. The pairs of {cite:t}`Dar2024insights` and {cite:t}`Kanai2026predicting` are listed in the caveats below but are not drawn because their lenient-arm values could not be confirmed in the source text at the precision recorded. For {cite:t}`Pandilova2026participant` the FACED valence pair (0.714 under window pooling to 0.559 with participants held out, both values from one sentence of the paper) is drawn in place of the DEAP valence pair. {cite:t}`Booth2026benchmarking` contributes a pooled-stratified pair to panel A and a within-participant pair to panel B. † marks values read from an unlabelled table row of the source paper; ‡ marks values that are not EEG-only; * marks models that are not deep networks. Sample sizes are not shown; for several rows the recorded sample size is a multi-dataset total. The cross-subject value of {cite:t}`Ahuja2025ss` differs from the value in that paper's abstract. Evaluation protocols are author-defined for every pair. Each pair is drawn within one paper; pairs are not pooled or averaged across papers. Gaps in panel A (leaky pooled/window vs subject-disjoint: e.g., {cite:t}`Racz2026information`, {cite:t}`Aggul2026window`, {cite:t}`Shang2023eeg`, {cite:t}`Hosseini2019deep`) measure leakage. Gaps in panel B (within-subject vs cross-subject: {cite:t}`Chen2023large`, {cite:t}`Li2023gmss`, {cite:t}`Li2020novelb`, {cite:t}`Emsawas2022multi`, {cite:t}`Li2026l`; cross-session vs cross-subject: {cite:t}`Chen2021ms`) measure inter-subject variability. The two are different quantities. The 'cross-subject' arm of {cite:t}`Wang2026eegb` fine-tunes on the target subject and is not subject-independent. Chance levels of drawn rows range from 33% (SEED 3-class rows) to 50% (binary rows), and the undrawn pairs would sit at 10% ({cite:t}`Kanai2026predicting`, 10-class) and 25% ({cite:t}`Dar2024insights`); {cite:t}`Pandilova2026participant` and {cite:t}`Li2026l` report AUC, not accuracy. {cite:t}`Bhatti2025clare`, {cite:t}`Wang2026eegb` and {cite:t}`Booth2026benchmarking` values are not EEG-only; {cite:t}`Aggul2026window`, {cite:t}`Pandilova2026participant`, {cite:t}`Chen2023large` and {cite:t}`Booth2026benchmarking` are not deep-learning models.
:::

:::{dropdown} 📓 Figure code
```python
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)) if '__file__' in globals() else os.getcwd())
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from shared_style import COLORS, SPLIT_COLORS, METRIC_MARKERS, apply_style_print, save_figure, add_panel_label
apply_style_print()

df = pd.read_csv('../data/fig_sec8_same_paper_leakage_gap_data.csv')
print('pairs listed:', len(df), '| drawn:', int(df['plot'].sum()))
print(df.loc[~df['plot'], ['cite_key', 'exclusion_reason']].to_string(index=False))
d = df[df['plot']].copy()
d['gap_points'] = d['lenient_value'] - (d['strict_value_lo'] + d['strict_value_hi']) / 2
print(d.groupby('panel')['gap_points'].apply(lambda s: (s > 0).sum()).rename('pairs with lower strict arm').to_dict())
print(d.groupby('panel').size().rename('pairs drawn').to_dict())

# ---

MULTIMODAL = {'Bhatti2025clare', 'Wang2026eegb', 'Booth2026benchmarking'}
NON_DL = {'Aggul2026window', 'Pandilova2026participant', 'Chen2023large', 'Booth2026benchmarking'}
TITLES = {'A': 'A  leaky pooled/window split vs subject-disjoint split',
          'B': 'B  within-subject / personalised vs cross-subject',
          'C': 'C  cross-subject arm fine-tuned on the target subject'}
order = {p: d[d['panel'] == p].sort_values('lenient_value', ascending=True) for p in ['A', 'B', 'C']}
heights = [len(order[p]) + 0.8 for p in ['A', 'B', 'C']]
fig, axes = plt.subplots(3, 1, figsize=(7.2, 8.4), sharex=True, gridspec_kw={'height_ratios': heights, 'hspace': 0.28})
for ax, p in zip(axes, ['A', 'B', 'C']):
    sub = order[p]
    for y, (_, r) in enumerate(sub.iterrows()):
        mk = METRIC_MARKERS[r['metric']]
        lcol = SPLIT_COLORS['within-subject'] if r['lenient_split'].startswith('within') else SPLIT_COLORS['pooled']
        scol = SPLIT_COLORS['cross-subject']
        lo, hi = r['strict_value_lo'], r['strict_value_hi']
        ax.plot([r['lenient_value'], (lo + hi) / 2], [y, y], color=COLORS['connector'], lw=1.0, zorder=1)
        if hi > lo:
            ax.plot([lo, hi], [y, y], color=scol, lw=3.0, solid_capstyle='butt', zorder=2)
        ax.scatter(r['lenient_value'], y, marker=mk, s=30, facecolors='none', edgecolors=lcol, linewidths=1.2, zorder=3)
        ax.scatter((lo + hi) / 2 if hi == lo else lo, y, marker=mk, s=30, facecolors=scol, edgecolors=scol, zorder=3)
        if hi > lo:
            ax.scatter(hi, y, marker=mk, s=30, facecolors=scol, edgecolors=scol, zorder=3)
        if pd.notna(r['chance_pct']):
            ax.plot([r['chance_pct']] * 2, [y - 0.32, y + 0.32], color=COLORS['chance_line'], lw=1.2, zorder=1)
        lab = r['label']
        if r['unlabelled_table_row']:
            lab += ' \u2020'
        if r['cite_key'] in MULTIMODAL:
            lab += ' \u2021'
        if r['cite_key'] in NON_DL:
            lab += ' *'
        ax.text(-1.5, y, lab, ha='right', va='center', fontsize=7.5)
        ax.text(101.5, y, r['contrast'], ha='left', va='center', fontsize=6.5, color=COLORS['gray_700'])
    ax.set_ylim(-0.7, len(sub) - 0.3)
    ax.set_yticks([])
    ax.spines['left'].set_visible(False)
    ax.set_xlim(0, 100)
    ax.set_title(TITLES[p], loc='left', fontsize=9, fontweight='bold')
axes[-1].set_xlabel('reported value, % (proportions shown \u00d7100; metric by marker shape)')
handles = [Line2D([], [], marker='o', ls='', mfc='none', mec=SPLIT_COLORS['pooled'], label='lenient arm: pooled/window'),
           Line2D([], [], marker='o', ls='', mfc='none', mec=SPLIT_COLORS['within-subject'], label='lenient arm: within-subject'),
           Line2D([], [], marker='o', ls='', mfc=SPLIT_COLORS['cross-subject'], mec=SPLIT_COLORS['cross-subject'], label='subject-disjoint arm'),
           Line2D([], [], marker='o', ls='', mfc='k', mec='k', label='accuracy'),
           Line2D([], [], marker='^', ls='', mfc='k', mec='k', label='balanced accuracy'),
           Line2D([], [], marker='s', ls='', mfc='k', mec='k', label='AUC'),
           Line2D([], [], marker='|', ls='', color=COLORS['chance_line'], markersize=9, label='chance for that row')]
fig.legend(handles=handles, loc='lower center', ncol=4, frameon=False, bbox_to_anchor=(0.5, -0.045), fontsize=7.5)
fig.text(0.01, -0.07, '\u2020 arm values from an unlabelled table row   \u2021 not EEG-only   * not a deep-learning model', fontsize=7)
save_figure(fig, '../fig_sec8_same_paper_leakage_gap.png')
print('saved ../fig_sec8_same_paper_leakage_gap.png')
```
:::

Whether deep networks resist this kind of leakage better than feature pipelines is open. On the ADHD dataset, a stand-alone CNN loses only 2.5 points (75.2% to 72.7%) when the split becomes subject-wise, whereas SVM, random-forest and logistic-regression models on hand-crafted features lose 13.9 to 24.4 points {cite:p}`Geethapriya2026subject`. On PTSD data, by contrast, the CNN accuracy is inflated substantially under trial-wise validation {cite:p}`Lee2023risk`. A willingness-to-pay network loses about one point from a pooled split to one-subject-out (75.09% to 74.14%), while the meditation-state Shallow ConvNet falls from 98.33% to 48.95% {cite:p}`Hakim2023deepay, Shang2023eeg`. Two readings remain open. Within one ADHD dataset and one label, the gap depends on model family: small for a CNN and large for feature pipelines {cite:p}`Geethapriya2026subject`. Elsewhere, a CNN shows nearly perfect test-set accuracy of 99.8% when segments are split without regard to subject ID and falls sharply once subjects are separated, a disagreement presented in {ref}`sec-reproducibility-reporting` {cite:p}`Geethapriya2026subject, Brookshire2024data`. Across papers, a per-trial label (willingness to pay) shows a small gap and a session-level state (meditation) a large one, which suggests a role for label granularity {cite:p}`Hakim2023deepay, Shang2023eeg`. The result of {cite:t}`Geethapriya2026subject` is contested, and no study has yet varied label granularity with the model held fixed.

The subject split is also not the only leak. Three further routes inflate affective numbers even with subjects held out:

- **Shared stimuli.** Cross-subject encoders on stimulus-defined datasets exploit video identity; released encoders lose 2.17 to 44.43 points once test videos are unseen {cite:p}`Xu2026much`.
- **Checkpoint selection on the scored data.** Selecting a DGCNN checkpoint on the scoring pool raised its selection-pool accuracy by 6.24 points from five to 80 candidates, whereas the cross-scored change was −1.24 points {cite:p}`Suo2026checkpoint`.
- **Segment-level folds.** In a dyslexia study evaluated with segment-level stratified 10-fold cross-validation, the best DNN reports 98.85% {cite:p}`Jan2026discrete`.

None of these leaks is removed by a subject-disjoint split, which is why a cross-subject label certifies less than it appears to {cite:p}`Xu2026much, Suo2026checkpoint, Jan2026discrete, Pandilova2026participant`.

:::{admonition} Evidence Conflict
:class: warning
**DEAP valence: pooled near-ceiling versus participant-disjoint near-chance.** {cite:t}`Algarni2022deep` report 99.45% valence, 96.87% arousal and 99.68% liking accuracy on DEAP with a BGWO-selected stacked Bi-LSTM, from a 70/30 split of a pooled feature matrix (pooled; author-defined). {cite:t}`Pandilova2026participant` report that once participants were held out, trial-level AUC ranged from 0.455 to 0.565 across the eight leak-free estimates on DEAP and DREAMER (cross-subject; author-defined). The metrics differ (accuracy against AUC) and the pipelines differ, so the numbers are not directly comparable. The conflict is resolved by method: the pooled number is consistent with participant identity leakage, and the participant-disjoint estimate is the one that measures transferable affective signal. The participant-disjoint result is independently replicated; the pooled result is contested.
:::

:::{margin} Provenance
**Source:** "Once participants were held out, trial-level AUC ranged from 0.455 to 0.565 across the eight leak-free estimates." {cite:p}`Pandilova2026participant` (main text)
**Replication:** independently replicated
:::

(sec-08-emotion-corpora)=
## Emotion corpora: monoculture, stimuli and labels

Cross-subject SEED results illustrate how far nominally comparable numbers diverge. A contrastive model reports 97.7% three-class cross-subject accuracy, compared against baseline numbers copied from earlier publications {cite:p}`Alghamdi2025cross`. A unified re-run of four popular architectures under LOSO on six emotion datasets finds that they generally fail to beat trivial baselines on valence and arousal. On SEED, DeepConvNet reaches 0.52 weighted F1 against 0.34 for the trivial baseline {cite:p}`Kukhilava2025evaluation`. Between these, graph and domain-adaptation models report 86.81% {cite:p}`Li2021cross`, 79.6% for ternary classification with stratified normalisation {cite:p}`Fdez2021cross`, and 79.3% averaged over subjects {cite:p}`Valderrama2025identifying`. A context-aware tokeniser trained without external data reaches 66.5% under strict LOSO {cite:p}`Qing2026context`, and a multi-kernel ConvNet reaches 54.6% for subject-independent three-class SEED {cite:p}`Emsawas2022multi`. All are author-defined protocols on the same corpus, with different models, window lengths, fold constructions and checkpoint rules, and the unified re-run reports a different metric (weighted F1). The spread therefore cannot be assigned to protocols or to architectures from these papers alone, and the disagreement between the 97.7% contrastive result and the unified LOSO re-run is open {cite:p}`Alghamdi2025cross, Kukhilava2025evaluation`.

Method papers on SEED and DEAP mostly report gains over their own baselines, and their protocol determines what the gain means. A graph-based multi-task self-supervised model reaches 96.48% on SEED under the subject-dependent protocol but 86.52% under LOSO, and 86.37% against 73.48% on SEED-IV {cite:p}`Li2023gmss`. A transferability-attention network reports improvements over BiDANN in both subject-dependent and subject-independent settings {cite:p}`Li2020novelb`. Multi-source and multi-representation adaptation reports gains of at least 10 points cross-subject on SEED-IV {cite:p}`Cao2022multi`, and an intra-subject 4D attention network reaches 96.10% on SEED {cite:p}`Xiao2022attention`. Cascaded self-supervision reports subject-independent gains on DEAP and DREAMER {cite:p}`Wang2024cascaded`, a hybrid transfer strategy combines domain adaptation with few-shot fine-tuning on target data {cite:p}`Lu2023hybrid`, and an emotion framework with Euclidean alignment is carried over to depression assessment {cite:p}`Chang2022depression`. Contrastive learning of shared spatiotemporal representations raises inter-subject correlation by 81.2% relative to sensor space {cite:p}`Shen2024contrastive`. On DEAP, pooled-split results include 97.26% arousal for fused AlexNet and DenseNet features {cite:p}`Pichandi2024hybrid`, 76.84% from five frontal channels {cite:p}`Liu2022enhancing`, a CapsNet on multiband features {cite:p}`Chao2019emotion`, and a CNN-SAE-DNN whose improvement over a CNN baseline is contested {cite:p}`Liu2020eeg`. Continual learning with a dynamic memory buffer is reported to outperform supervised and self-supervised continual baselines across subjects and datasets {cite:p}`Ahmad2025robust`. None of these comparisons holds out stimuli, and most compare against baselines run under the authors' own protocol.

FACED was meant to relieve this monoculture with 123 participants {cite:p}`Chen2023large`. It reproduces the problem. For nine-class cross-subject FACED, a temporal-alignment contrastive model reports 64.5% accuracy {cite:p}`Xie2026cross`. A tokeniser evaluated over subject-disjoint folds reports 17.52% at the 1-s window level {cite:p}`Qing2026context`. A cross-scale foundation model reports 0.5752 balanced accuracy on a fixed split {cite:p}`Zhou2025csbrain`. A label-free valence axis built from nine category centroids reaches an AUC of 0.720 across five subject-stratified splits {cite:p}`Radwan2026nine`. FACED stimuli are shared across participants and presented in same-valence blocks, so none of these cross-subject splits is stimulus-disjoint {cite:p}`Xu2026much, Chen2023large, Xie2026cross, Qing2026context`. The two nine-class accuracy results differ by about 47 points under nominally the same subject-disjoint split. Window length (1 s in the tokeniser study, unstated in the other) and checkpoint rule are candidate explanations that neither paper resolves; stimulus overlap affects both equally, so it cannot explain the gap, and the conflict is open {cite:p}`Xie2026cross, Qing2026context`.

The stimulus problem has been measured directly. {cite:t}`Xu2026much` re-scored released cross-subject emotion encoders with subjects held out and the training set fixed, varying only whether the test videos had been seen. The corrected drop is positive on every cell, from 2.17 to 44.43 points. On every dataset in the re-scored cohort, which includes FACED and SEED, part of the cross-subject accuracy therefore reflects memorisation of the videos. {cite:t}`Pandilova2026participant` report the same effect in a different form: having seen the test stimuli helped valence on DREAMER and FACED but not on DEAP. Gains reported under the standard partitions of SEED and FACED {cite:p}`Xie2026cross, Wang2025mmoc, Zhu2026physiological` therefore do not separate emotion from stimulus; on DEAP, where stimulus exposure did not help valence, the inference is weaker {cite:p}`Pandilova2026participant`. The finding is contested and comes from a single re-scoring study, but its direction is plausible.

:::{margin} Provenance
**Source:** "From [source] Table 1 , the corrected drop is positive on every cell of the cohort, from 2.17 to 44.43 points, so on every dataset the released classifiers lose accuracy once the test videos are unseen, with the subjects held out and the training set held fixed, and the drop is therefore attributable to the videos alone." {cite:p}`Xu2026much` (main text)
**Replication:** contested
:::

:::{admonition} Evidence Conflict
:class: warning
**What a cross-subject FACED accuracy measures.** {cite:t}`Xie2026cross` report that TA2CL achieves 79.5% ± 3.8% in the binary task and 64.5% ± 6.6% in the nine-class task on FACED, an improvement over DAEST under the standard partition in which test subjects watched the same videos used in training (cross-subject; author-defined). {cite:t}`Xu2026much` show that released cross-subject encoders, DAEST among them, lose 2.17 to 44.43 points once test videos are unseen, with subjects still held out (cross-subject and stimulus-disjoint; author-defined). Standard-protocol gains may therefore partly measure stimulus memorisation. The conflict is open: the TA2CL paper reports no stimulus-disjoint arm, and the re-scoring study did not include TA2CL. Both papers are contested.
:::

Labels add a third layer of uncertainty. Video-level labels assume that every second of a clip carries the intended emotion. A label-noise study treats this timescale-dependent inconsistency as the central problem and regularises against it {cite:p}`Zeng2025commuting`. A label-refinement framework that uses a spectral-slope noise quantifier gains 2.76 points on DEAP and 2.66 on SEED under strict LOSO across seven backbones {cite:p}`Zhu2026physiological`. A graph regulariser reduces psychologically implausible confusions, such as positive classified as negative {cite:p}`Kuang2026graph`. A dataset that labels temporally localised emotional events yields significantly higher F1 than DEAP and SEED with the same hybrid model {cite:p}`Asif2022emotion`; one reading is that clip-level labels are the weaker ground truth. VR paradigms decode subjective arousal from alpha power at 60.83% accuracy {cite:p}`Hofmann2021decoding` and fear levels with test accuracies from 42.5% on a 4-choice scale to 89.5% on a 2-choice scale {cite:p}`Balan2020investigation`. None of these studies shows that EEG tracks the felt emotion and not the stimulus category, and all are single studies.

Domain-feature baselines often match the deep models. On small datasets, band-power EEG features are reported to outperform factorised attention architectures {cite:p}`Guragain2026attention`. Methods aimed at the subject problem do not always help either: regularisation-based continual learning fails to improve generalisation to unseen subjects on DREAMER and SEED {cite:p}`Peire2026affect`. Dry electrodes add a hardware gap on top. A dry-electrode denoising encoder reaches 55.01% for five classes within subject, a margin of 3.57 points over the next baseline {cite:p}`Zhang2024decan`. Cross-corpus transfer varies widely with the corpus pair. Transfer between SEED-family corpora reaches 91.61% for SEED-IV to SEED {cite:p}`Liu2024eegb`, while source-free adaptation between SEED and DEAP reaches 61.38% in one direction and 69.56% in the other {cite:p}`Imtiaz2026enhanced`. Cross-corpus numbers are therefore not one quantity either {cite:p}`Li2026boundary, Dan2022multi, Liu2024eegb, Imtiaz2026enhanced`.

(sec-08-pretraining)=
## Pretraining and foundation models on affective EEG

Foundation-model papers increasingly include emotion datasets in their downstream suites, and several report gains over training from scratch. REVE was pretrained on over 60,000 hours of EEG from 92 datasets and reports state-of-the-art results across ten downstream tasks {cite:p}`ElOuahidi2025reve`. Its authors state that pretraining improves REVE-Base by 11%, while CBraMod gains only 2% {cite:p}`ElOuahidi2025reve`. A masked generative-contrastive model pretrained on FACED reports that pretrained initialisation consistently outperforms training from scratch on SEED-IV, SEED-V and SEED-VII under LOSO {cite:p}`Weng2026masked`. Universal pre-training on SEED, DEAP and DREAMER raises within-subject DREAMER accuracy from 90.38% from scratch to 94.08% {cite:p}`Li2025one`. Under a unified cross-subject benchmark, by contrast, NeuroLM, despite pretraining on emotion-related data, does not consistently generalise across subjects {cite:p}`Shen2026benchmark`. The within-subject gain and this cross-subject result may differ because of the split protocol as well as the model; the conflict is open {cite:p}`Li2025one, Shen2026benchmark`. A group-contrastive model fine-tuned with 50 labelled samples per category reaches 91.01% on SEED, above the 89.83% of full supervision, under a pooled split {cite:p}`Kan2022self`. Multi-dataset joint pretraining reports average gains of 1.68 accuracy points over the best compared method in cross-dataset few-shot emotion recognition {cite:p}`Zhang2025multi`. The same study reports a large margin over the next-best pretrained encoder, EEGPT, on SEED {cite:p}`Zhang2025multi`, whereas a controlled schizophrenia comparison found the differences between six architectures statistically non-significant {cite:p}`SJ2026comparative`. How large architecture-driven differences are is only partially resolved, because the two studies differ in task and in what is compared. A further pretraining framework is reported to outperform the strongest evaluated baseline on average macro balanced accuracy under full-parameter multi-task fine-tuning, on a benchmark that mixes affective with other tasks {cite:p}`Yu2026neural`. Pretraining on emotion corpora also transfers to cognitive load: masked-autoencoder pretraining on SEED and SEED-IV lifts CL-Drive accuracy to 74.07% against 64.92% fully supervised, with the split unclear {cite:p}`Pulver2023eeg`.

Controlled comparisons disagree. Some find the gain small or absent once a random-initialisation twin, a band-power probe and validation-selected layers are added. Others, with architecture-matched or de novo twins, find a genuine pretraining benefit: architecture-matched random controls showed transferable benefits of pretraining on unseen stimuli {cite:p}`Cui2026shared`, and pretraining improved every downstream task over a de novo version of the model {cite:p}`Ogg2025eeg`. A 20,000-evaluation benchmark reaches the same direction {cite:p}`Chen2026benchmarking`. These disagreements with the controlled audit below are presented in full in {ref}`sec-reproducibility-reporting`. On the first side, {cite:t}`Jeon2026controlled` gave every pretrained checkpoint a random-initialisation twin of the same architecture, probed identically. The audit also added a band-power probe and validation-selected layers. On the added tasks, random initialisation equals or beats pretraining for 3 of 6 models on emotion. On emotion, band power beats all six models at the validation-selected stage, against a chance level of 0.125 (FACED; subject-disjoint, author-defined). On SEED under strict LOSO, pretrained LaBraM reaches 62.4% against 59.8% for the same architecture from scratch {cite:p}`Qing2026context`. On AffectiveVR arousal, fine-tuned LaBraM reaches 54.6% balanced accuracy against 55.6% from scratch {cite:p}`Bexten2026clever`. The authors judge the difference between fine-tuned and from-scratch configurations negligible. Set against the within-subject gain of {cite:t}`Li2025one`, this subject-level result differs in split as well as in model, and the conflict is open. A single-channel cognitive-task decoder obtained no clear benefit from self-supervised pretraining and was trained from fresh initialisation {cite:p}`Kanai2026predicting`. A benchmark of brain foundation models under a unified cross-subject protocol reports that full fine-tuning improves over frozen fine-tuning by 3.26 AUROC points on average, so the frozen representation alone leaves part of the attainable performance unrealised {cite:p}`Shen2026benchmark`.

:::{margin} Provenance
**Source:** "On the added tasks random-init equals or beats pretrained for 3 of 6 models on sleep, 3 of 6 on emotion, 2 of 5 on within-subject motor imagery, and 1 of 6 on event-related potential ([source] Figure 4 )." {cite:p}`Jeon2026controlled` (main text)
**Replication:** contested
:::

:::{admonition} Evidence Conflict
:class: warning
**Pretraining versus a randomly initialised twin on emotion EEG.** {cite:t}`Jeon2026controlled` find that random initialisation equals or beats pretraining for 3 of 6 foundation models on emotion, with FACED among the tasks and subject-disjoint splits. {cite:t}`Weng2026masked` report that, across all datasets, models initialised with pretraining weights consistently outperform those trained from scratch (pretrained on FACED; fine-tuned on SEED-IV, SEED-V and SEED-VII under LOSO). Models, target datasets and adaptation regimes differ. The audit selects the probed layer on validation data and, when fine-tuning, lowers the learning rate on pretrained weights; the self-supervised paper is fine-tuned end to end and states neither practice. The conflict is open, and both papers are contested.
:::

The same disagreement recurs at the level of whole benchmarks, and it is not specific to affective EEG. One side holds that specialists trained from scratch remain competitive. A convolution-first architecture trained from scratch on individual datasets outperforms previous single-task models and on many tasks surpasses large pretrained EEG foundation models {cite:p}`Mahuas2026cocot`. The other side holds that pretraining wins. A 20,000-evaluation benchmark concludes that pretrained EEG foundation models outperform strong supervised baselines on most tasks {cite:p}`Chen2026benchmarking`, and a unified foundation model reports outperforming task-specific methods even without fine-tuning {cite:p}`Chen2025uni`. An independent multi-dataset benchmark finds that under full fine-tuning seven foundation models outperform EEGConformer and nine outperform EEGNet, whereas under linear probing only five surpass EEGConformer, so frozen pretrained representations remain substantially limited {cite:p}`Lu2026omnieeg`. A multi-dimensional evaluation finds gains on long-context tasks such as depression classification but none on short-window tasks {cite:p}`Kommineni2026multi`.

:::{admonition} Evidence Conflict
:class: warning
**Foundation models versus specialists trained from scratch.** {cite:t}`Mahuas2026cocot` report that a convolution-first architecture trained from scratch on individual datasets outperforms previous best single-task models and, for many tasks, surpasses large-scale pretrained EEG foundation models. {cite:t}`Chen2026benchmarking` report that pretrained EEG foundation models outperform strong supervised baselines on most evaluated tasks and provide meaningful transfer benefits over supervised training from scratch, and {cite:t}`Chen2025uni` report that even without fine-tuning their model outperforms task-specific methods and other pretrained foundation models across most tasks. The two sides use different benchmarks, task panels and protocols, so no numeric margin can be quoted across them. The conflict is unresolved; the treatment of foundation models in {ref}`sec-self-supervised-foundation-models` takes it up in full.
:::

The large foundation models evaluated here, such as LaBraM and REVE, were built for mixed clinical, BCI and affective suites in which emotion is one downstream task among several {cite:p}`Jiang2024large, ElOuahidi2025reve`; the emotion-specific pretrained models above {cite:p}`Weng2026masked, Li2025one, Zhang2025multi` are the exception. LaBraM, the checkpoint behind the SEED and AffectiveVR comparisons above, was reported to outperform baselines on abnormality detection and event-type classification {cite:p}`Jiang2024large`. A multi-task state-space model trained jointly on eight datasets ranks among the top three on seven of them {cite:p}`Gui2024eegmamba`. Test-time training on top of domain-specific self-supervised fine-tuning improves CBraMod and LaBraM on a mental-stress task among others {cite:p}`Wang2025neurottt`. A physics-informed decoder makes encoder tokens more spectrally decodable without translating into large downstream gains {cite:p}`Adith2026phymind`. Foundation models also encode a large fraction of a hand-crafted clinical feature lexicon: a transparent classifier on causally confirmed features recovers on average 79.3% of the foundation-model advantage over a random-feature baseline {cite:p}`Tang2026eeg`. That audit covers five clinical tasks and no emotion corpus. If pretrained encoders also lean on hand-crafted spectral structure for affective tasks, which has not been tested, the band-power result on FACED would be less surprising {cite:p}`Jeon2026controlled, Tang2026eeg, Guragain2026attention`.

Each pretraining claim above can be checked against the five-point scrutiny checklist. {numref}`tbl-sec8-fm-checklist` lists the entries as coded from each paper's own text; an item counts as reported only where the paper's text states it.

```{list-table} Scrutiny checklist for pretraining and foundation-model claims on affective and mental-state tasks. R = reported; — = not reported; X = contradicted by the paper's own text.
:header-rows: 1
:name: tbl-sec8-fm-checklist
* - Paper
  - Random-init control
  - Subject-identity confound
  - Split-protocol match
  - Baseline code/weights
  - Weights/code/licence release
* - {cite:t}`Jeon2026controlled`
  - R
  - —
  - R
  - —
  - R
* - {cite:t}`ElOuahidi2025reve`
  - R
  - —
  - R
  - R
  - R
* - {cite:t}`Weng2026masked`
  - R
  - —
  - R
  - —
  - —
* - {cite:t}`Qing2026context`
  - R
  - —
  - R
  - R
  - —
* - {cite:t}`Li2025one`
  - R
  - —
  - —
  - —
  - —
* - {cite:t}`Kan2022self`
  - R
  - —
  - —
  - —
  - R
* - {cite:t}`Bexten2026clever`
  - R
  - —
  - —
  - —
  - —
* - {cite:t}`Pulver2023eeg`
  - R
  - —
  - —
  - —
  - —
* - {cite:t}`Kanai2026predicting`
  - R
  - R
  - —
  - —
  - —
* - {cite:t}`Zhang2025multi`
  - —
  - —
  - —
  - R
  - R
* - {cite:t}`Lu2026omnieeg`
  - —
  - —
  - R
  - R
  - R
* - {cite:t}`Shen2026benchmark`
  - —
  - —
  - R
  - R
  - R
* - {cite:t}`Yuce2026temporal`
  - —
  - —
  - X
  - —
  - —
```

The column that matters most for affective EEG is almost empty. Only {cite:t}`Kanai2026predicting` reports a subject-identity issue, by acknowledging that two task classes in its reserved benchmark include participants whose EEG was used in training on other tasks. Identity is highly decodable from affective EEG. An identification system reaches 99.67% on DEAP in the calm state and 96.67% in the stressed state {cite:p}`AbdelGhaffar2024effect`, and the drop in emotion AUC from pooled to held-out-participant evaluation is consistent with the authors' hypothesis that pooled performance partly reflects participant identity {cite:p}`Pandilova2026participant`. Subject-disjoint splits do not rule out identity-driven gains when labels correlate with subject traits, and {ref}`sec-transfer-generalisation` examines how identity leaks into pretrained embeddings {cite:p}`Pandilova2026participant, Kanai2026predicting`.

(sec-08-workload-fatigue)=
## Workload, fatigue and attention

Workload decoding shows the same dependence on protocol, with an added question about whether deep models help at all. The clearest evidence comes from a benchmark that ran eleven classical and neural models through one shared pipeline on the same OpenNeuro arithmetic-workload data {cite:p}`Booth2026benchmarking`. Average best balanced accuracy fell from 0.382 within-participant to 0.321 pooled-stratified and 0.269 group-holdout, and only the group-holdout scores evidence subject-independent generalisation. Classical models outperformed the tested deep models in most feature-based settings, and EEG was the strongest single modality. A passive-BCI competition on cross-session workload reached the same conclusion from a different direction. Its winning entry used Riemannian geometry with per-subject electrode selection and reached 54.26% three-class accuracy among 10 valid submissions, while deep-learning entries largely overfit and performed at or below chance (cross-session within subject; competition protocol) {cite:p}`Roy2022retrospective`. On STEW, a temporal network falls to 82.78% for no-task against SIMKAP multitasking and 66.83% for three levels once subjects are left out {cite:p}`Fan2022eeg`. Across datasets the gap is larger again: within-domain accuracy averages 78.8% against 44.0% cross-domain, and multi-source training with equal sampling narrows the transfer gap from 34.8% to 6.7% {cite:p}`G2026multi`.

:::{margin} Provenance
**Source:** "Protocol-wise, within-participant evaluation gave the highest average best-balanced accuracy at 0.382, followed by pooled-stratified evaluation at 0.321 and group-holdout evaluation at 0.269." {cite:p}`Booth2026benchmarking` (main text)
**Replication:** independently replicated
:::

:::{admonition} Evidence Conflict
:class: warning
**Classical versus deep models for workload classification.** {cite:t}`Booth2026benchmarking` find that, across a benchmark suite of eleven models in one shared pipeline, fused representations generally performed best, EEG was the strongest unimodal modality, and classical machine-learning models outperformed the tested deep-learning approaches in most feature-based settings (within-participant, pooled-stratified and group-holdout protocols; author-defined). {cite:t}`Lee2023decoding` report that a CNN-LSTM reached an average accuracy of 0.8613 for three pilot workload levels, above conventional comparison models (randomly shuffled five-fold cross-validation with per-participant accuracies; split unclear; author-defined). Inputs differ (engineered features against spatio-temporal raw input), the baselines in the second study were run by the same authors, and the first study shows that the ranking itself depends on protocol. The conflict is open. The benchmark's protocol-dependence finding is independently replicated by the leakage audits, but its classical-over-deep ranking is a single-study result, and the flight-simulator result is contested.
:::

Many workload results come from within-subject or pooled designs on small samples. A mutual-information connectivity CNN reaches 80.87% for subject-specific three-class workload {cite:p}`Gupta2021subject`. A shallow network on a mobile sensor separates baseline from the highest load at 86.24% with a day-based train/test division {cite:p}`Kutafina2021tracking`. Spectral feature-enhanced maps reach 93.71% with ResNet-152 under a pooled split {cite:p}`Zhang2019parallel`, and a multimodal surgical model reports 100% binary workload detection from EEG, fNIRS and pupil diameter {cite:p}`Jin2022identification`. A single-channel hybrid reaches up to about 78.5% within subject, and its authors caution that within-subject results from nine participants are optimistic {cite:p}`Hussein2026single`. Continuous load is predicted with r² = 0.67 in an intelligence-test paradigm {cite:p}`Friedman2019eeg`. Six-class verbal working-memory load reaches 89% average intrasubject accuracy, and 96.67% for the best single subject, with Bayesian connectivity and a graph network {cite:p}`Gangapuram2024bayesian`. Temporal order in the EEG time series contributes to working-memory decoding beyond spatial pattern {cite:p}`Goldstein2019decoding`. None of these designs tests a new operator, which is the use case that motivates workload monitoring.

Subject-independent workload results are mostly lower, though not uniformly so. A joint self-supervised and supervised model on a portable Muse headband reaches 62.68% on CL-Drive under LOSO, 4.27 points above the strongest baseline {cite:p}`Yang2025neuro`. A multimodal transformer reaches 85.58% under pooled 10-fold and 72.70% under LOSO {cite:p}`Bhatti2025clare`. A modality-agnostic transformer finds EEG the strongest single modality under LOSO. In the same study, adding modalities does not consistently improve performance, although the full five-modality combination achieves the highest average score {cite:p}`Gkikas2026unified`. A driver-engagement study instead finds EEG-only inputs the weakest, with feature-level fusion best at 82.0% {cite:p}`AminoshariehNajafi2023drivers`. Tasks and datasets differ, and whether fusion reliably helps is open. Task identity is easier than load level. A raw-EEG CNN detects which MATB-II subtask is active but confuses the two highest load levels with each other {cite:p}`Pusica2024mental`. Task-independent discrimination reaches up to 65.11% {cite:p}`Wei2025task`. On a continuous target, a pretrained LaBraM reaches an average Pearson correlation of 0.281 against 0.147 for power spectral density with a linear estimator {cite:p}`Shama2026cognitive`. Label design also matters: participant-specific label smoothing driven by subjective workload ratings gives the best macro F1 among six supervision strategies under participant-specific stratified normalisation, with a less consistent benefit under global normalisation {cite:p}`Wosiak2026participant`.

Further workload results mostly follow the same split-dependent pattern, with one exception. A hybrid autoencoder-CNN-XGBoost model reports 89.94% and 92.10% on two STEW conditions under a split tagged cross-subject {cite:p}`Abinaya2025acxnet`; that is an exception on the same STEW data where a LOSO temporal network reaches 82.78% and 66.83% {cite:p}`Fan2022eeg`. A bidirectional LSTM with attention reaches 87.11% on a Kaggle workload set under a pooled split {cite:p}`Yoo2023prediction`. Simultaneous classification of workload and stress with instance-based transfer is 12.3 and 15.11 points above subject-specific and non-transfer cross-subject approaches {cite:p}`Bagheri2022simultaneous`. A single-block transformer gives the best mean performance at a fraction of the parameters of deeper configurations {cite:p}`Gkikas2026one`. Self-supervised brain-rate regression reaches low error within subject, at about 11% MAPE {cite:p}`Longo2022modeling`. A lightweight CNN classifies joint sleep-condition and eye-state classes at 83.69% within subject, 36.03 points above the best classical baseline {cite:p}`Vo2026tinycnndeep`.

Language models have entered this subfield without changing the picture. Fine-tuning an LLM on EEG microstate features is reported to improve detection of cognitive load over the same model before fine-tuning, under a pooled split {cite:p}`Raufi2025fine`. LLM-based detection of attention and sleep from EEG and activity data underperforms traditional machine-learning models {cite:p}`Sano2024exploration`. Multimodal and spiking alternatives report parity with classical baselines. Spiking networks reach accuracy comparable to MLP and SVM classifiers, and EEG combined with heart-rate variability, electrodermal activity and temperature beats EEG alone {cite:p}`An2025spiking`. EEG and fNIRS features predict subjective and behavioural workload measures {cite:p}`Zakeri2023multimodal`. Pilot-state studies report gains from EEG-EMG fusion within subject and from an interpretable 1D-CNN with the split unclear {cite:p}`Li2025temporal, Alreshidi2023illuminating`. Cognitive-load classification from pupillometry and EEG favours XGBoost as the most balanced and efficient model {cite:p}`Farrukh2026pupillometry`. A neuro-adaptive simulation study concludes that adaptation in critical environments is a sociotechnical coordination problem and not only an individual assistance problem {cite:p}`Juarez2026spatial`.

Driver fatigue and drowsiness carry the largest body of cross-subject work in this section, mostly from simulators. Under LOSO, an interpretable single-channel CNN-LSTM beats spectral SVM baselines {cite:p}`Cui2021subject`. A decomposition-based ensemble CNN reaches 82.11% {cite:p}`Li2022decomposition`, and a single-channel residual network reaches 74.72% on an unbalanced dataset {cite:p}`Feng2025cross`. Domain-adaptation models report higher cross-subject accuracy: 91.63% for GDANN against 72.95% for EasyTL and 67.77% for an SVM {cite:p}`Zeng2021eeg`, and 92.82% for label-based multi-source alignment {cite:p}`Zhao2021label`. Calibration-free approaches act on features or on the test stream. Feature-level augmentation such as Manifold Mixup and MixStyle improves calibration-free generalisation over input-level Mixup {cite:p}`Kim2022calibration`. Online test-time adaptation with a memory bank improves on the best test-time baselines by approximately 11%, whereas plain Tent degrades to an average F1 of 6.46% in the same LOSO setting {cite:p}`Jang2025calibration`. Pooled-split drowsiness results sit higher: 90.42% testing accuracy for a seven-electrode consumer headset {cite:p}`Chaabene2021convolutional`, 95.59% for a wearable Inception model {cite:p}`Zhu2021vehicle`, and 99.1% for a GAN-augmented graph network {cite:p}`Ardabili2024novel`. On SEED-VIG, a state-space hybrid reaches 83.24% under a pooled split {cite:p}`Siddhad2024drowzee` and a lightweight attention CNN 83.71% with the split unclear {cite:p}`Siddhad2024awake`.

Vigilance and fatigue labels themselves vary. Several studies regress PERCLOS, an ocular proxy, from EEG or from EEG with EOG, which ties the EEG target to an eye-based measure {cite:p}`Wang2025researchb, Zhang2025tmu`. Regression of a continuous drowsiness index with EEGNet on spectral features matches the best prior method at lower computational cost {cite:p}`Cui2018eeg`, and a log-Mel CRNN improves SEED-VIG fatigue classification over its own ablations {cite:p}`Gao2023eeg`. Cross-participant, cross-task detection of vigilance decrement reaches a balanced accuracy of 64% {cite:p}`Kamrud2021generalized`. Mental fatigue in language comprehension reaches 85.34% with a CNN on combined features {cite:p}`Ye2021identification`, and cognitive fatigue on MEFAR reaches 97.59% with the split unclear {cite:p}`Nooh2025exploratory`. A multimodal model on DROZY reaches 98.41% {cite:p}`Cao2025optimized`. A within-subject fatigue classifier reports 92.71% {cite:p}`Ren2021eeg`, a graph network reports inter-subject improvements of at least 2.09% and 15.06% over the next-best models on two datasets {cite:p}`Xu2025exact`, and a modified PCANet matches PCANet at lower computational cost {cite:p}`Ma2019driving`. Adversarial training against recording-block identity can even make an ERP decoder drowsiness-invariant {cite:p}`Ozdenizci2019adversarial`. Among these studies, only one records in a real vehicle. That study, with semi-dry electrodes and transfer from sleep staging, reports 83.3% across ten participants with the split unclear {cite:p}`Wang2025researcha`. Driver distraction and attention-state detectors are tested in simulators, one of them also online {cite:p}`Tan2020detecting, Wu2024driving`.

Attention, engagement and mind-wandering decoding has the least protocol discipline. A 14-dataset mind-wandering benchmark with a fixed person-independent split finds that traditional machine learning frequently matches or surpasses deep architectures across EEG, eye tracking and physiology {cite:p}`Bodonhelyi2026automatic`. A remote-learning mental-state study (engaged, confused and relaxed learning modes) reports 79.2% for a CNN on a shuffled pooled split, described as a decent result {cite:p}`Liu2021predicting`. Leave-one-out cognitive engagement reaches 88.13% {cite:p}`Kumar2020machine`. Attention against distraction in a naturalistic monastic-debate setting reaches 95.86% under a pooled split {cite:p}`Kaushik2022decoding`. A multimodal attention-level model reaches 95.24% within subject {cite:p}`Zhong2026electroencephalogram`. A mind-wandering CNN on two participants reports run-wise accuracies of 67.63%, 65.26% and 81.84% {cite:p}`Hosseini2019deep`. Momentary engagement during video learning remains noisy even with multimodal fusion, with a mean absolute error of 0.80 {cite:p}`Leng2026edugage`. Single-trial EEGNet accuracy from an active auditory task separates high- and low-performance groups, whereas passive listening does not {cite:p}`Ma2026active`. Real-time attention classifiers and closed-loop neurofeedback appear too {cite:p}`Guan2026eegbiformer, Zhu2026wearable`. Meditation-state decoding shows the same within-to-cross-subject collapse as emotion, from very high intra-subject AUC to a cross-subject plateau {cite:p}`Li2026l, Shang2023eeg`. Brief-meditation and guided-imagery classifiers report cross-subject results without a within-subject comparator arm {cite:p}`Luo2025electroencephalographic, Postepski2025recurrent`.

:::{admonition} Evidence Conflict
:class: warning
**Classical versus deep learners for attention-type state detection.** This tension is related to, but distinct from, the workload conflict above. {cite:t}`Bodonhelyi2026automatic` report that across 14 mind-wandering datasets traditional machine learning frequently matches or surpasses deep architectures (fixed person-independent 80/10/10 split; author-defined). {cite:t}`Liu2021predicting` report that a CNN classifies student mental states at 79.2%, a result they consider possibly usable in a real-world scenario (shuffled pooled 80/20 split; author-defined). The split protocols differ, so the results are not comparable; the conflict is open and both papers are contested.
:::

(sec-08-psychiatric)=
## Psychiatric and neurodevelopmental screening

Screening studies classify people, not states, so a leak at the segment level is a leak of the label itself. Every segment from a patient carries the diagnosis. The ADHD literature shows what follows on a single public dataset of 121 children (61 ADHD, 60 control). {numref}`fig-sec8-adhd-same-dataset-by-split` plots the results of five papers on that dataset. Reported results span 38 points. Apart from one outlier, the subject-disjoint results lie below the pooled result: balanced accuracy 60.98% for a participant-disjoint Random Forest audit {cite:p}`Aggul2026window`, accuracy 72.7% for a CNN under subject-wise folds {cite:p}`Geethapriya2026subject`, and an F1 of 0.8281 for a CNN on a 14-channel subset {cite:p}`Sanchis2024novel`. An epoch-based pooled CNN reports 98.56% {cite:p}`Mafi2022high`. Outside the figure, a GCN reports 96.67% on the same dataset under five-fold cross-validation over segments {cite:p}`Li2025adhd`. The outlier is ADHDeepNet, which reports 99.17% accuracy and 100% sensitivity under nested cross-subject validation with data augmentation {cite:p}`Amini2025adhdeepnet`. That figure exceeds the random-window balanced accuracy of the leakage audit (95.59%) and sits about 38 points above its participant-disjoint estimate {cite:p}`Aggul2026window, Amini2025adhdeepnet`.

:::{figure} ../figures/fig_sec8_adhd_same_dataset_by_split.png
:name: fig-sec8-adhd-same-dataset-by-split
:width: 100%
**One ADHD dataset, many protocols.** Reported ADHD-versus-control results on the Nasrabadi paediatric dataset, plus the within-paper arms stated in the same papers. (a) Subject-disjoint results, one axis per metric, with the scoring unit (subject, epoch, window) printed on each point; the hollow grey marker is the unverified outlier {cite:p}`Amini2025adhdeepnet`. (b) Within-paper leakage contrasts: random-window to participant-disjoint balanced accuracy {cite:p}`Aggul2026window`; segment-wise to subject-wise accuracy for a PSD-SVM and a CNN {cite:p}`Geethapriya2026subject`, where the PSD-SVM segment-wise value of 90.0% is derived from the stated 65.6% and its 24.4-point drop; and the epoch-based pooled result of {cite:t}`Mafi2022high`, which has no subject-disjoint counterpart, with its subject-based 99.17% marked by a cross. Dashed lines mark 50% chance. All protocols are author-defined; no pooled statistic is computed. All entries use the same Nasrabadi pediatric ADHD dataset (61 ADHD / 60 control). Mafi (98.56%) is epoch-pooled CV and is shown separately from the subject-disjoint entries. Amini's 99.17% is subject-level (120/121) under author-reported nested cross-subject CV. The abstract was unavailable, so it could not be verified against the 60.98-72.7% subject-disjoint results of Aggul and Geethapriya. Metrics differ: accuracy (Amini, Mafi, Geethapriya), balanced accuracy (Aggul) and F1 (Sanchis, 14-channel selected subset). They are plotted on separate axes.
:::

:::{dropdown} 📓 Figure code
```python
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)) if '__file__' in globals() else os.getcwd())
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from shared_style import COLORS, SPLIT_COLORS, METRIC_MARKERS, apply_style_print, save_figure, add_panel_label
apply_style_print()

df = pd.read_csv('../data/fig_sec8_adhd_same_dataset_by_split_data.csv')
print('rows:', len(df), '| panel 1:', int((df['panel'] == 1).sum()), '| panel 2:', int((df['panel'] == 2).sum()))
print(df[['panel', 'cite_key', 'arm', 'metric', 'value', 'scoring_unit']].to_string(index=False))

# ---

fig = plt.figure(figsize=(7.2, 6.4))
gs = fig.add_gridspec(2, 1, height_ratios=[1.0, 1.25], hspace=0.55)
ga = gs[0].subgridspec(3, 1, hspace=1.1)
p1 = df[df['panel'] == 1]
specs = [('accuracy', 'accuracy (%)', (0, 100), 50), ('balanced accuracy', 'balanced accuracy (%)', (0, 100), 50),
         ('F1', 'F1 (0\u20131 scale)', (0, 1), None)]
for i, (met, xlab, xlim, chance) in enumerate(specs):
    ax = fig.add_subplot(ga[i])
    sub = p1[p1['metric'] == met].reset_index(drop=True)
    for j, r in sub.iterrows():
        col = SPLIT_COLORS['cross-subject']
        hollow = r['marker_style'] == 'hollow_unverified'
        ax.scatter(r['value'], 0, marker=METRIC_MARKERS[met], s=45, facecolors='none' if hollow else col,
                   edgecolors=COLORS['unverified'] if hollow else col, linewidths=1.3, zorder=3)
        txt = f"{r['label']}: {r['value']:g}" + (' (unverified)' if hollow else '') + f"  [unit: {str(r['scoring_unit']).split(' (')[0]}]"
        ax.annotate(txt, (r['value'], 0), xytext=(0, 6 + 10 * j), textcoords='offset points', fontsize=6.5,
                    ha='right' if r['value'] > 0.85 * xlim[1] else 'center', va='bottom')
    if chance is not None:
        ax.axvline(chance, ls='--', color=COLORS['chance_line'], lw=0.8)
    ax.set_xlim(*xlim); ax.set_ylim(-0.6, 2.4); ax.set_yticks([])
    ax.spines['left'].set_visible(False)
    ax.set_xlabel(xlab, fontsize=8, labelpad=1)
    if i == 0:
        ax.set_title('a   subject-disjoint results, one axis per metric', loc='left', fontsize=9, fontweight='bold', pad=10)

ax2 = fig.add_subplot(gs[1])
p2 = df[df['panel'] == 2]
rows = ['aggul', 'gee_svm', 'gee_cnn', 'mafi']
ylabels = []
for y, pid in enumerate(rows[::-1]):
    sub = p2[p2['pair_id'] == pid]
    met = sub['metric'].iloc[0]
    mk = METRIC_MARKERS[met]
    vals = []
    for _, r in sub.iterrows():
        if r['marker_style'] == 'annotation':
            ax2.scatter(r['value'], y, marker='x', s=24, color=COLORS['gray_700'], zorder=4)
            ax2.annotate(f"x = subject-based {r['value']:.2f}% [unit: subject; subject-disjointness not established]",
                         (r['value'], y), xytext=(0, -11), textcoords='offset points', fontsize=6.3, ha='right',
                         color=COLORS['gray_700'])
            continue
        col = SPLIT_COLORS['pooled'] if r['split'] == 'pooled' else SPLIT_COLORS['cross-subject']
        filled = r['marker_style'] == 'filled'
        ax2.scatter(r['value'], y, marker=mk, s=45, facecolors=col if filled else 'none', edgecolors=col, linewidths=1.3, zorder=3)
        up = r['split'] == 'pooled'
        ax2.annotate(f"{r['value']:g} [{r['scoring_unit']}]", (r['value'], y), xytext=(0, 7 if up else -11),
                     textcoords='offset points', fontsize=6.3, ha='center')
        vals.append(r['value'])
    if len(vals) == 2:
        ax2.plot(vals, [y, y], color=COLORS['connector'], lw=1.0, zorder=1)
    MODEL = {'aggul': 'Random Forest audit', 'gee_svm': 'PSD-SVM', 'gee_cnn': 'CNN', 'mafi': '4D CNN'}
    model = MODEL[pid]
    ylabels.append((y, f"{sub['label'].iloc[0]}\n{model}; {met}"))
ax2.set_yticks([y for y, _ in ylabels]); ax2.set_yticklabels([t for _, t in ylabels], fontsize=7)
ax2.tick_params(axis='y', length=0)
ax2.axvline(50, ls='--', color=COLORS['chance_line'], lw=0.8)
ax2.set_xlim(40, 102); ax2.set_ylim(-0.8, len(rows) - 0.4)
ax2.spines['left'].set_visible(False)
ax2.set_xlabel('reported value (%)')
ax2.set_title('b   within-paper leakage contrast on the same dataset', loc='left', fontsize=9, fontweight='bold', pad=8)
handles = [Line2D([], [], marker='o', ls='', mfc='none', mec=SPLIT_COLORS['pooled'], label='pooled (epoch/window) split'),
           Line2D([], [], marker='o', ls='', mfc=SPLIT_COLORS['cross-subject'], mec=SPLIT_COLORS['cross-subject'], label='subject-disjoint split'),
           Line2D([], [], marker='o', ls='', mfc='none', mec=COLORS['unverified'], label='unverified outlier'),
           Line2D([], [], marker='o', ls='', mfc='k', mec='k', label='accuracy'),
           Line2D([], [], marker='^', ls='', mfc='k', mec='k', label='balanced accuracy'),
           Line2D([], [], marker='D', ls='', mfc='k', mec='k', label='F1')]
fig.legend(handles=handles, loc='lower center', ncol=3, frameon=False, bbox_to_anchor=(0.5, -0.06), fontsize=7.5)
save_figure(fig, '../fig_sec8_adhd_same_dataset_by_split.png')
print('saved ../fig_sec8_adhd_same_dataset_by_split.png')
```
:::

The narrower claim the figure supports is that the split class alone does not order every value. The ADHDeepNet number is reported under a split coded as cross-subject, yet it sits above the pooled numbers of other groups. Candidate explanations include augmentation applied before splitting, fold construction and model differences, and none of the texts resolves them {cite:p}`Geethapriya2026subject, Aggul2026window, Sanchis2024novel`. For the ADHDeepNet number the first is less likely, since the paper states that augmentation is used only during training {cite:p}`Amini2025adhdeepnet`. Channel selection is a further degree of freedom: the 0.8281 F1 comes from a subset chosen by backward stepwise feature selection, and whether the selection was nested inside cross-validation is not stated {cite:p}`Sanchis2024novel`. ADHD studies outside this dataset show the same range. An adult ADHD CNN trained on event-related spectral perturbations reaches 88% subject-level accuracy {cite:p}`DubreuilVall2020deep`. EEGNet on single-trial event-related EEG separates ADD or ADHD from controls at 83 ± 23% and 80 ± 21% but cannot distinguish the subtypes {cite:p}`Vahid2019deep`. An ADHD and conduct-disorder network reports 93.70% internally and 98.19% on external evaluation {cite:p}`Loh2023adhd`, and a spectrogram ResNet reports an F1 of 0.90 {cite:p}`Pappula2024adhd`.

:::{admonition} Evidence Conflict
:class: warning
**Same ADHD dataset, nominally cross-subject: 99.17% against 72.7%.** {cite:t}`Amini2025adhdeepnet` report that, under the influence of data augmentation, ADHDeepNet exceeded 97% across four metrics, with a sensitivity of 100%, an accuracy of 99.17% and an AUC of 99.38% in diagnosing ADHD against controls (nested 10-fold cross-subject validation; author-defined). {cite:t}`Geethapriya2026subject` report that under strict subject-wise validation the stand-alone CNN achieved the highest accuracy, 72.7% ± 9.3% (subject-wise 10-fold; author-defined). Both use the public 121-child dataset and both describe their evaluation as subject-level. Augmentation before splitting, fold construction and model differences are candidate explanations that neither text resolves. The conflict is open, and both papers are contested.
:::

:::{margin} Provenance
**Source:** "In ADHD, random-window balanced accuracy was 95.59% ± 0.44%, compared with 60.98% ± 15.07% under participant-disjoint evaluation, a 34.61-percentage-point difference." {cite:p}`Aggul2026window` (main text)
**Replication:** independently replicated
:::

Schizophrenia studies show the same pattern with a direct re-test. On the Warsaw (RepOD) dataset, a 1D-CNN-LSTM reports 99.25% accuracy without stating a subject-disjoint split {cite:p}`Shoeibi2021automatic`. A re-test on the same data finds a CNN at 86.33% under epoch-random folds and 58.06% under subject-based folds {cite:p}`Racz2026information`. That conflict is resolved by method. Near-ceiling schizophrenia results continue to appear: 99.23% for ResNet features on pooled trial images {cite:p}`Siuly2023exploring`, 99.67% and 99.97% for scalogram transfer learning {cite:p}`Aich2025schizophrenia`, 99.5% for a cascaded atrous network {cite:p}`AlMazroa2025eeg`, and 99.22% for a hybrid CNN-LSTM with fuzzy entropy {cite:p}`Sun2021hybrid`. A risk-of-bias review of schizophrenia EEG studies reports a pronounced discrepancy between subject-wise (88.22%) and segment-wise (98.14%) validation protocols, which it attributes to pervasive data leakage {cite:p}`Los2026artificial`. The 99.23% of {cite:t}`Siuly2023exploring`, obtained on pooled trial images, sits in the segment-wise band; whether any individual near-ceiling result survives subject-wise validation remains open. Subject-level results are lower and more varied. A transformer on spectrograms reaches a subject-level AUC of 0.9500 against 0.8750 for a DWT-CNN baseline {cite:p}`Shafiei2026schizophrenia`, and an ERP network reaches 78% average accuracy on merged datasets {cite:p}`Barros2022sound`. Separately, a nonlinear-feature CNN reports only 75% training accuracy, lower than existing classifiers, with the split unclear {cite:p}`Sv2024novel`. A multiverse analysis explains why the target is hard. Of 194 resting-state features, 69 (35.57%) differed significantly between patients and controls, yet the significant features were only weakly correlated with each other, so no single feature represents the disorder {cite:p}`Gordillo2022eeg`. Relapse prediction with clinical and sentiment features reaches 97% {cite:p}`Yasin2025cnn`. One study separates schizophrenia from bipolar disorder at 96.154% through disorder-specific network components; the result is single-study and unreplicated {cite:p}`Jiang2026distinguishing`.

Depression detection rests largely on MODMA, HUSM and a few in-house sets. Its pooled or unclear splits cluster near ceiling, but subject-level designs overlap them, so the split alone does not order the numbers here either. Pooled or unclear splits report 98.85% {cite:p}`Kang2020deep`, 89.63% on MODMA {cite:p}`Liu2022depression`, 98.68% {cite:p}`Yan2025attention`, 98.42% {cite:p}`Yousefi2026depression`, 97% {cite:p}`Ksibi2023electroencephalography` and 100% internally from three electrodes {cite:p}`Jan2022applying`. Cross-subject or subject-level designs report 80.74% for mild depression with coherence images under 24-fold cross-validation {cite:p}`Li2020deep` and 92.30% on MODMA for a generative discriminator {cite:p}`Mao2024eeg`. Leave-subjects-out transfer learning reports up to 98% within database, but at most 75.10% accuracy when trained on one database and tested on the other {cite:p}`Bagherzadeh2025automated`. That drop is among the most informative numbers in this subsection, because it changes the recording site. The cross-source evaluation of normative-deviation modelling does the same, and reports improved accuracy over discriminative, generative-augmentation and domain-adaptation baselines in both within-source and cross-source settings {cite:p}`Jiang2026normative`. Score-guided priors, hyperbolic graphs, graph attention and contrastive time-frequency fusion each report state-of-the-art accuracy on their chosen dataset {cite:p}`Chen2026augmentation, Li2026sa, Hazra2025bridging, Zhao2025tf`. A consumer-grade device reaches a macro F1 of 91.59% with LightGBM {cite:p}`Suzuki2024machine`. Domain adaptation on few-electrode wearable EEG addresses inter-subject variability for cross-user detection {cite:p}`Wu2022few`. A compact pretrained model reports best-in-class balanced accuracy on MDD among compared foundation models {cite:p}`Cui2026neurodyn`. Response prediction for rTMS therapy compares against EEG-specific baselines whose best reaches 89.98% {cite:p}`Korani2026predicting`. Explanation methods applied to one MDD classifier converge only partially across attribution techniques {cite:p}`Sarcevic2026comparing`, which matters because attributions are often offered as validation of these models; {ref}`sec-interpretability-validity` examines that use.

Other disorders are covered by one or two studies each, mostly under pooled or unclear splits. Autism detection reports 99.15% on spectrogram images {cite:p}`Tawhid2021spectrogram` and 98.68% with time-frequency fusion {cite:p}`Shi2025tfsnet`. Self-supervised multi-brain decoding of autistic and neurotypical dyads beats supervised and spectral baselines {cite:p}`Ranjbaran2026multi`. Stress classification in autistic adolescents reaches 93.27% for four states with subject-dependent (within-subject) models {cite:p}`Sundaresan2021evaluating`. PTSD appears both as a leakage audit {cite:p}`Lee2023risk` and as an emotion-recognition application reporting 98% under a pooled split {cite:p}`Chakravarthi2022eeg`. Generalised anxiety severity is regressed with a mean absolute error of 0.32 on HAM-A scores {cite:p}`Luo2026novel`, and generated virtual channels improve anxiety classification over four real channels {cite:p}`Yuan2025spatio`. Alcoholism detection reports 97.5% {cite:p}`Sadiq2024fast` and roughly 90% on an on-device system {cite:p}`Dey2022omad`, and dyslexia detection reports 98.85% under segment-level folds {cite:p}`Jan2026discrete`. A coherence-enhanced multimodal pipeline reaches 96.4% across mental disorders against 88.7% without coherence features {cite:p}`Singh2025multimodal`. The clinical-translation questions these results raise are treated in {ref}`sec-clinical-applications`.

(sec-08-stress-wearables)=
## Stress, consumer devices and deployment

Stress detection is where affective EEG meets consumer hardware, and the same split problem applies. Pooled-split stress classifiers report 98.10% on STEW {cite:p}`Roy2023hybrid`, 93.17% from a Muse headband with 10-fold cross-validation {cite:p}`Phutela2022stress`, and 97.3% (split unclear) {cite:p}`Andhare2025novel` and 81.25% {cite:p}`Mynoddin2025deep` on DEAP-derived stress labels. A Sudoku-induced stress study reports a highest accuracy of 98.78% under its comforting-condition scenario, while ECG was the most effective input for its separate LRCN model, at 93.42% {cite:p}`Chen2023deep`. A spiking network reports 98.61% with the split unclear {cite:p}`Joshi2025advancing`, and a CNN reaches 96% with lower computation time than SVM, decision-tree and logistic-regression baselines {cite:p}`AlSaggaf2022performance`. Cross-subject stress results include 97.3% for a CLIP-backbone pipeline on SAM-40 {cite:p}`Acharya2026neurostrata` and an AUROC of 0.954 for EEG with galvanic skin response in a VR mock interview {cite:p}`Kim2024deep`. A geometric graph network on stress data reaches an AUC-ROC of 0.67 {cite:p}`Koszut2025decoding`. Spectral images from 32-channel EEG improve calm-versus-distress classification over machine-learning baselines {cite:p}`MartinezRodrigo2021detection`.

Consumer and wearable deployment is growing, although none of the studies below compares consumer with research-grade hardware on matched tasks. Single-channel and few-channel systems span a mobile workload sensor {cite:p}`Kutafina2021tracking`, a seven-electrode configuration of a 14-channel drowsiness headset {cite:p}`Chaabene2021convolutional`, a Muse headband for workload {cite:p}`Yang2025neuro` and a consumer-grade depression device {cite:p}`Suzuki2024machine`. A dry-electrode emotion model is aligned to paired wet-electrode recordings {cite:p}`Zhang2024decan`, and a consumer-friendly multi-scale CNN improves on TSception for DREAMER {cite:p}`Ly2025consumer`. Online use is reported in a few studies. An 11-channel LDA with artefact subspace reconstruction detects classroom stress online at a level comparable to offline full-scalp processing {cite:p}`Chang2024online`. A closed-loop wearable neurofeedback system reduces self-reported car sickness against control and sham conditions {cite:p}`Zhu2026wearable`, and a real-time CNN-transformer ranks auditory stimuli by their effect on attention {cite:p}`Guan2026eegbiformer`. Edge deployment compresses models: an on-device system cuts model size and inference time {cite:p}`Dey2022omad`, and distilled students retain or exceed foundation-model accuracy on emotion benchmarks at up to 3.0 times lower energy per inference {cite:p}`Chowdhury2026bridge`.

Application-specific emotion studies multiply the settings without adding protocol control. Consumer-preference decoding for neuromarketing reports up to 93% with random forests and a comparable DNN {cite:p}`Aldayel2021recognition`, and an ensemble with genetic-algorithm weights reports higher accuracy than its individual classifiers {cite:p}`Shah2022ensemble`. Trader emotion during simulated trading reaches 85.65% {cite:p}`Tripathi2023eeg`. Olfactory-induced emotion on a wearable multimodal dataset surpasses prior results on AMIGOS {cite:p}`Xu2026multimodal`. Music-listening emotion with a wearable device reaches 98.28% for multi-class tasks with the split unclear {cite:p}`Wang2024recording`. Audio-visual contrastive fusion outperforms feature-level and decision-level fusion across four datasets {cite:p}`Lee2024emotion`, and EEG-ECG fusion is reported to beat EEG alone on DREAMER and AMIGOS {cite:p}`Wang2025emotion, Dar2020cnn`. Within-subject results on new paradigms include 95.45% for seven-class PhyMER {cite:p}`Bhattacharjee2026adaptive` and 75.67% for arousal and 76.47% for valence in VR emotion with spatial and temporal transformers {cite:p}`Li2025spatial`. Reduced channel sets reach 90.76% for DREAMER valence {cite:p}`Topic2022emotion` and per-subject accuracies up to 1.00 with as few as two channels on DEAP {cite:p}`Moctezuma2022two`. With filter-bank CSP features, valence detection reaches 96.1% within subject with an ANN and 80.2% across subjects with k-NN {cite:p}`Apicella2021eeg`. Few of these settings has been tested on a second dataset.

(sec-08-reporting)=
## Reporting practice and what the numbers can support

Three reporting gaps limit what the published record can establish:

- **Protocol labels.** Papers labelled subject-independent or cross-subject sometimes place test-subject data in training, through random splits, target fine-tuning or shared blocks {cite:p}`Dong2024multi, Wang2026eegb`.
- **Identity analysis.** Of the pretraining and foundation-model papers in {numref}`tbl-sec8-fm-checklist`, only one reports a subject-identity issue, and none runs a subject-identity probe; the closest is a source-supervised probe for a recording-source signal {cite:p}`Kanai2026predicting`.
- **Release.** Weights and licences are rarely stated. The release item of the checklist is satisfied by a minority of the papers in {numref}`tbl-sec8-fm-checklist`, which are the exceptions {cite:p}`ElOuahidi2025reve, Jeon2026controlled, Lu2026omnieeg, Shen2026benchmark`, so most baselines cannot be rerun.

Each gap has a remedy already demonstrated in published work, and none of the remedies is expensive:

- a unified LOSO re-run of popular architectures against trivial baselines {cite:p}`Kukhilava2025evaluation`
- matched protocols in one shared pipeline {cite:p}`Booth2026benchmarking`
- stimulus-disjoint re-scoring with subjects held out {cite:p}`Xu2026much`
- checkpoint selection kept separate from the scored data {cite:p}`Suo2026checkpoint`

Per-cell results released alongside a controlled audit let any single claim be checked against its own numbers {cite:p}`Jeon2026controlled`. The broader reporting standards that would make these practices routine are discussed in {ref}`sec-reproducibility-reporting`. Until they are routine, the defensible reading of a headline accuracy in this domain is a conditional one. Its protocol tag says which population it describes, and a pooled or within-subject number describes the training participants.

Subject-disjoint evaluation lowered the reported number in 20 of the 21 papers that report both arms, by a median of 12.88 points and by up to 34.61 points in the leakage audits {cite:p}`Aggul2026window, Racz2026information`, and it did not remove every leak. Participant identity is decodable from affective EEG at near-ceiling accuracy, stimulus identity carries part of cross-subject emotion accuracy, and pretrained representations have not been shown to separate either from the target state {cite:p}`AbdelGhaffar2024effect, Pandilova2026participant, Xu2026much`. The question therefore shifts from how high a number is to two others: what, if anything, transfers across people, and why does identity leak into a score even when they are held out? {ref}`sec-transfer-generalisation` asks both across subjects, sessions and devices.
