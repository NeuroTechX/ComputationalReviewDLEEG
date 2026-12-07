(sec-conclusion-recommendations)=
# Conclusion: open problems and recommendations

{ref}`sec-reproducibility-reporting` closed its audit on a division of labour. Shared harnesses, hidden-test challenges and dataset platforms encode the evaluation protocol in code {cite:p}`Chevallier2024largest, Guetschel2026open, Aristimunha2025eeg, Pei2021neural`, whereas checklists can only ask authors to report it {cite:p}`Kapoor2023reforms, Carlson2025nerve`. This section turns that audit into recommendations. It first answers the question posed in {ref}`sec-intro-baseline-to-foundation-models` on each of seven anchor dimensions that group the data items of {cite:t}`Roy2019deep`. It then states which conflicts the body of the review leaves open. Finally, it sets out the evaluation and reporting practices that the evidence supports, each tied to the studies that show why it is needed.

The recommendations are not new in kind. Every element they ask for has already been demonstrated in at least one published study:

- subject-based holdout {cite:p}`Brookshire2024data`
- release-level separation of participants {cite:p}`Aristimunha2025eeg`
- architecture-matched random-initialisation twins and negative controls {cite:p}`Jeon2026controlled, Zare2026negative`
- retraining of a released model from a public corpus {cite:p}`Shahi2026eegdash`
- benchmark evaluation through a single reproducible call {cite:p}`Guetschel2026open`

What the literature lacks is their combination in one reported result. Until that combination is routine, most headline numbers in this review describe the protocol under which they were produced as much as the method that produced them.

(sec-12-dimensions)=
## The thesis question, dimension by dimension

The Introduction asked what has changed in deep learning for EEG since the 154 papers that {cite:t}`Roy2019deep` reviewed, coded as 156 rows in the data-item table released with that review. The table below answers on each dimension. Each baseline value is that review's manual coding as reported in the section that owns the dimension. Each 2019–2026 value comes from a different coding instrument, so no row is a measured difference.

| Anchor dimension | 2010–2018 baseline (coding of {cite:t}`Roy2019deep`) | 2019–2026 evidence | Open problem | Owning section |
|---|---|---|---|---|
| application domain | clinical 49, BCI 45 and monitoring 34 of 156 rows | speech, visual and language-aligned decoding; psychiatric screening; wearable and ICU monitoring | supporting numbers are mostly within-subject, offline and author-defined | {ref}`sec-clinical-applications`, {ref}`sec-brain-computer-interfaces`, {ref}`sec-cognitive-affective-monitoring` |
| data and preprocessing | artefact handling coded 'No' in 73 and not mentioned in 47 of 156 | unstated in 1545 of 1863 corpus records (an upper bound); shared public corpora and challenge datasets | preprocessing acts as a model parameter and is rarely reported | {ref}`sec-input-representations-preprocessing`, {ref}`sec-datasets-benchmarks-evaluation` |
| input representation | raw EEG in 74 of 156 | learned patch and token construction; montage-agnostic encoders | changed in form more than in measured effect | {ref}`sec-input-representations-preprocessing` |
| architecture | CNNs in 63 of 156; no transformer category | convolutional components in 747 (40.0%) and transformer or attention components in 491 (26.3%) of 1866 papers | compact baselines match newer supervised designs under matched protocols | {ref}`sec-supervised-architectures` |
| training procedure | some pre-training in 39 of 156, layer-wise or supervised | large-corpus self-supervised pretraining, then fine-tuning, probing or PEFT | the sign of the pretraining gain depends on the control and the adaptation regime | {ref}`sec-self-supervised-foundation-models`, {ref}`sec-transfer-generalisation` |
| evaluation and baselines | no cross-validation in 65, k-fold in 40 and LOSO in 16 of 156; no model inspection in 119 of 156 | cross-subject split in 737 (37.8%) of 1,948 records; harnesses and challenges | split protocol moves numbers more than method choice; identity survives subject-disjoint splits | {ref}`sec-datasets-benchmarks-evaluation`, {ref}`sec-interpretability-validity` |
| reproducibility | code available in 20 of 156; statistical analysis coded "No" in 125 of 156 | code release coded in 414 of 1948 records | weights, licences, seeds, baselines and controls are under-reported | {ref}`sec-reproducibility-reporting` |

Read across the rows, the answer is uneven. Evaluation and baselines changed most, as {ref}`sec-datasets-benchmarks-evaluation` argues. Shared harnesses and challenges now exist {cite:p}`Jayaram2018moabb, Chevallier2024largest, Guetschel2026open, Kontras2026neuroatlas, Banville2026neuralbench, Aristimunha2025eeg`, and the cross-subject split is the most common single class in the coded corpus. Architecture and input representation changed in form, but where models are compared under one protocol the differences shrink: one cross-architecture benchmark found that no model dominates {cite:p}`Avola2022analyzing`, and a controlled schizophrenia comparison found six architectures statistically indistinguishable {cite:p}`SJ2026comparative`. Training procedure changed most in kind, and its payoff is the most contested result in the review. On code release, the item most often counted, the counts are consistent with a rise without measuring one {cite:p}`Roy2019deep`. The items that let another group re-run a number are still uncommon, and released code can fail to reproduce its own results {cite:p}`Johny2026large, Shahi2026eegdash`. Hosted brain foundation models usually document licences but not participant consent {cite:p}`Feldick2026training`.

The 2019 review had already identified the problem that remains. Only 12 of 154 studies (8%) could easily be reproduced from the same data and code {cite:p}`Roy2019deep`. Later audits point the same way. Two of 59 mental-workload publications shared their data-processing repositories {cite:p}`Demirezen2024reproducible`. A systematic review of the EEG-BCI literature found code or processing availability stated in 20.9% of 129 curated publications, despite a median transparency score of 9 of 10 {cite:p}`Peksa2026dataset`. Across the neonatal seizure-detection literature, validation strategy explained 59.8% of the variance in data-leakage risk, and leakage accounted for 20.2% of the variation in reported performance, while open code was only weakly associated with leakage {cite:p}`Tegenaw2026generalization`. All but the BCI-review count are independently replicated; that count is a single study.

:::{margin} Provenance
**Source:** "Therefore, taking both data and code availability into account, only 12 out of 154 studies (8%) could easily be reproduced using both the same data and code [95, 115, 166, 170, 178, 179, 182, 186, 214, 240, 241, 243]." {cite:p}`Roy2019deep`
**Replication:** independently replicated
:::

(sec-12-open-problems)=
## Conflicts the evidence leaves open

(sec-12-pretraining)=
### Does pretraining help?

Self-supervised pretraining improves downstream performance over an architecture-matched random-initialisation control in most papers that report the control, as {ref}`sec-self-supervised-foundation-models` concludes. Controlled evaluations support that reading in several settings. All ten models in a benchmark of more than 20,000 evaluations showed a positive final-epoch gain over training from scratch (split not stated for this comparison; EEG-Arena, the authors' benchmark), a contested result {cite:p}`Chen2026benchmarking`. On cross-subject CHB-MIT ictal detection, pretrained REVE reached 0.793 AUROC against 0.701 for a random-initialised encoder, while a label-permutation probe sat at 0.500, values from the first preprint version (cross-subject; author-defined negative-control protocol) {cite:p}`Zare2026negative`. A REVE-Base retrained on a public corpus scored 0.331 in chance-adjusted balanced accuracy against 0.200 for the untrained encoder (cross-subject; Open EEG Bench seven-task subset, frozen probe) {cite:p}`Shahi2026eegdash`. Under full fine-tuning on a ten-model benchmark, seven foundation models outranked EEGConformer and nine outranked EEGNet (multiple splits; OmniEEG-Bench) {cite:p}`Lu2026omnieeg`.

:::{margin} Provenance
**Source:** "On CHB-MIT cross-subject ictal detection (held-out epilepsy patients, full n{=}23 cohort), pretrained REVE reaches 0.793 AUROC versus 0.701 for a random-initialised encoder and 0.505 for random features of the raw signal; the label-permutation probe yields 0.500." {cite:p}`Zare2026negative` (first preprint version)
**Replication:** contested
:::

The same comparisons turn against pretraining when the reference or the adaptation regime changes. Under a frozen probe, random initialisation equalled or beat pretraining for 3 of 6 models on sleep, 3 of 6 on emotion, 2 of 5 on within-subject motor imagery and 1 of 6 on ERP tasks (multiple splits; author-defined) {cite:p}`Jeon2026controlled`. In the same audit, the authors' own JEPA-style encoder scored 0.507 AUROC under a frozen output-layer probe on a public motor-imagery dataset, below 0.741 for a five-band log-power baseline on the same split (single benchmark split; author-defined) {cite:p}`Jeon2026controlled`. LaBraM reached 0.192 balanced accuracy on sleep staging against around 0.66 for classical baselines (cross-subject; author-defined), a value below five-class chance; the paper raises channel-set mismatch only for BENDR and Neuro-GPT {cite:p}`Kastrati2025eeg`. In a twelve-model head-to-head, specialist models trained from scratch took 16 first places and 47 top-3 placements against the selected foundation models (multiple splits; EEG-FM-Compass) {cite:p}`Liu2026eegb`. Fine-tuned released checkpoints showed no clear advantage over supervised models trained from scratch on ERP tasks (cross-subject; author-defined) {cite:p}`Wang2026benchmarking`. The negative-control audit itself found pretrained weights below full random initialisation on a clinical dementia task, so its contribution is task-specific (cross-subject; author-defined) {cite:p}`Zare2026negative`. On intracranial benchmark units, a released BrainBERT checkpoint used as a frozen extractor fell below direct spectral baselines (multiple splits; author-defined) {cite:p}`Chau2026imindbench`. These seven results come from different tasks, metrics and protocols and cannot be ranked against one another.

:::{margin} Provenance
**Source:** "4.5 Random initialisation often matches pretraining On the added tasks random-init equals or beats pretrained for 3 of 6 models on sleep, 3 of 6 on emotion, 2 of 5 on within-subject motor imagery, and 1 of 6 on event-related potential (Figure 4 )." {cite:p}`Jeon2026controlled`
**Replication:** contested
:::

{numref}`fig-sec12-pretrained-vs-no-pretraining-reference` sets the twelve contrasts with a no-pretraining or different-architecture reference side by side. Eleven of the twelve contrasts have a no-pretraining or different-architecture reference; of these, 5 show a small or absent margin and 6 a clear one, and the twelfth compares foundation models with each other {cite:p}`Cao2026clef`. The split is close to even. In {cite:t}`Jeon2026controlled`, random initialisation matched or beat pretraining in 9 of 23 cells. The units differ from row to row, so the figure supports a statement about direction only. Every row that favours the reference sets a foundation model against a supervised model of a different architecture {cite:p}`Li2026corpus, Kastrati2025eeg, Liu2026eegb`, and in one of them the baseline advantage holds only under the shared fine-tuning recipe {cite:p}`Li2026corpus`. The same-architecture rows without a clear margin are a frozen-probe audit {cite:p}`Jeon2026controlled` and a seizure re-analysis in which all 16 comparisons kept their sign but only 7 met the gain criterion and none survived the dependence-corrected interval {cite:p}`Johny2026large`. The disagreement is therefore about the reference and the adaptation regime, not only about the models.

:::{figure} ../figures/fig_sec12_pretrained_vs_no_pretraining_reference.png
:name: fig-sec12-pretrained-vs-no-pretraining-reference
:width: 100%
**Pretraining against a no-pretraining reference.** Table-form evidence map of twelve contrasts in which a foundation model is compared with a random-initialised or untrained twin (a), with a supervised baseline of a different architecture (b), or with other foundation models without a no-pretraining arm (c). Columns give the metric, the value as reported, the direction of the contrast, the split protocol class and the evaluation protocol; cells are coloured by direction only (blue, favours pretraining; grey, no clear difference; orange, favours the baseline; pink, favours the new model over foundation-model baselines). Lower panels show the three contrasts with explicit paired arms, one panel per metric, with values as reported. No mean, median or pooled estimate is computed across rows. Values for {cite:t}`Zare2026negative` are from the first preprint version; a later version adds a CAUEEG cohort on which a matched fully randomly initialised encoder is descriptively higher than pretrained REVE (0.667 versus 0.570). Dashed lines in the paired panels mark chance where it is defined. * value taken from the paper's abstract. {cite:t}`Shahi2026eegdash` (probe score), {cite:t}`Zare2026negative` and {cite:t}`Cao2026clef` (AUROC), {cite:t}`Kastrati2025eeg` (balanced accuracy), {cite:t}`Li2026corpus` and {cite:t}`Chowdhury2026bridge` (accuracy), {cite:t}`Lu2026omnieeg` (average rank), {cite:t}`Liu2026eegb` (first-place counts), {cite:t}`Jeon2026controlled`, {cite:t}`Chen2026benchmarking` and {cite:t}`Johny2026large` (counts of cells, models or comparisons), and {cite:t}`Kuruppu2026eeg` (training-data fraction) use incommensurable units. Only the direction of effect is compared. {cite:t}`Kastrati2025eeg`'s sleep-staging LaBraM value (0.192) is below 5-class chance; the paper links unseen channel sets to the failures of BENDR and Neuro-GPT, not of LaBraM, so the cause of this value is not established and its direction is drawn as uncertain (hatched). {cite:t}`Kuruppu2026eeg`'s BrainBERT result is quoted second-hand in a review and concerns an intracranial-EEG model. {cite:t}`Li2026corpus` is labelled cross-subject, but the authors note that random splits share subjects; the baseline advantage holds under the shared fine-tuning recipe, and with the model's own recipe the two are level.
:::

:::{dropdown} 📓 Figure code
```python
import pandas as pd
import matplotlib.pyplot as plt
from shared_style import COLORS, DIRECTION_COLORS, TABLE_FONT_PT, apply_style, save_figure, draw_table

apply_style()
ev = pd.read_csv('../data/fig_sec12_pretrained_vs_no_pretraining_reference_data.csv')
pairs = pd.read_csv('../data/fig_sec12_pretrained_vs_no_pretraining_reference_paired.csv')
print('evidence rows loaded:', len(ev), '| paired contrasts loaded:', len(pairs))
print('rows excluded: 0 | rows with caption caveats:', int((ev.audit_row_status == 'flag_only').sum()))
print(ev.groupby('margin_class').size().to_dict())

# ---

GROUPS = {
    'a': '(a) Same architecture: pretrained vs random-init or untrained',
    'b': '(b) Foundation model vs a different-architecture supervised baseline',
    'c': '(c) Foundation model vs other foundation models (no no-pretraining arm)',
}
columns = [
    ('Study', 'study', 0.15),
    ('Metric', 'metric', 0.21),
    ('Value as reported', 'value', 0.25),
    ('Direction', 'direction', 0.14),
    ('Split', 'split', 0.10),
    ('Evaluation protocol', 'evalp', 0.15),
]
rows = []
for g in ['a', 'b', 'c']:
    rows.append({'_span': (GROUPS[g], COLORS['gray_100'], None)})
    for _, r in ev[ev.contrast_group == g].iterrows():
        mark = '*' if r.text_access == 'abstract_only' else ''
        rows.append({
            'study': r.label + mark,
            'metric': r.metric,
            'value': r.value_as_reported,
            'direction': ((r.direction + (f' ({r.direction_qualifier})' if isinstance(r.direction_qualifier, str) and r.direction_qualifier else '')),
                          DIRECTION_COLORS[r.direction], ('//' if isinstance(r.direction_qualifier, str) and r.direction_qualifier else None)),
            'split': r.split_protocol_class,
            'evalp': r.evaluation_protocol,
        })
fig, ax, H = draw_table(rows, columns, extra_bottom_in=2.3)

# ---

# Paired arms, one small panel per metric (values as reported; no shared axis)
w = fig.get_figwidth()
for i, (_, p) in enumerate(pairs.iterrows()):
    pax = fig.add_axes([0.05 + i * 0.33, 0.45 / H, 0.27, 1.35 / H])
    vals = [p.reference_value, p.pretrained_value]
    labs = [p.reference_arm, p.pretrained_arm]
    cols = [COLORS['dir_none'], COLORS['dir_pretraining']]
    pax.barh([0, 1], vals, color=cols, edgecolor=COLORS['gray_700'], lw=0.6, height=0.45)
    top = 100 if 'accuracy (%)' in p.metric else 1.0
    for y, (v, l) in enumerate(zip(vals, labs)):
        pax.text(0, y + 0.3, f'{l}: {v:g}', va='bottom', ha='left', fontsize=TABLE_FONT_PT)
    pax.set_yticks([]); pax.set_ylim(-0.4, 1.75)
    pax.set_xlim(0, top)
    if pd.notna(p.get('chance')) and str(p.get('chance')) not in ('', 'nan'):
        pax.axvline(float(p.chance), color=COLORS['chance_line'], lw=0.9, ls='--')
        pax.text(float(p.chance), 1.62, f' chance {float(p.chance):g}', fontsize=TABLE_FONT_PT - 1, color=COLORS['chance_line'], va='top')
    pax.set_xlabel(p.metric + (' (0\u2013100)' if top == 100 else ' (0\u20131)'), fontsize=TABLE_FONT_PT + 1)
    pax.tick_params(axis='x', labelsize=TABLE_FONT_PT)
    pax.spines['left'].set_visible(False)
    pax.set_title(p.label + ('*' if p.cite_key == 'Li2026corpus' else ''), fontsize=TABLE_FONT_PT + 1, loc='left')
print('paired panels drawn:', len(pairs))

# ---

save_figure(fig, '../fig_sec12_pretrained_vs_no_pretraining_reference.png')
print('saved ../fig_sec12_pretrained_vs_no_pretraining_reference.png')
```
:::

:::{admonition} Evidence Conflict
:class: warning
**Does pretraining beat an architecture-matched random-initialisation control?** {cite:t}`Cui2026shared` report that architecture-matched random-initialisation controls nevertheless showed transferable benefits of pretraining on unseen stimuli. Under identical LP-FT schedules on FACED-9, pretraining improved novel-clip accuracy by 4.5 points [2.5, 6.6] for CBraMod and 3.6 points [1.7, 5.5] for LaBraM (multiple splits; author-defined). {cite:t}`Jeon2026controlled` find that random initialisation equals or beats pretraining in many model-task cells under a frozen probe. The adaptation regime (fine-tuning against frozen probing) and the task panel differ, and neither study runs the other's protocol. The conflict is open; {cite:t}`Cui2026shared` is a preprint whose result conflicts with the frozen-probe audit, which is itself contested.
:::

:::{admonition} Evidence Conflict
:class: warning
**Is a rank advantage a pretraining advantage?** {cite:t}`Lu2026omnieeg` report that under full fine-tuning seven foundation models outperform EEGConformer and nine outperform EEGNet, and read this as an advantage of pretraining after task-specific adaptation. {cite:t}`Kontras2026neuroatlas` report that pretrained model families exceed a random-initialised CBraMod reference on every dataset, but that per model the margin lies within one fold standard deviation of random initialisation on the majority of datasets. Both benchmarks rank pretrained models above their references; they disagree on whether the margin is meaningful, and their adaptation regimes differ (full fine-tuning against frozen probing under leave-one-subject-out). The conflict is partially resolved: the rank advantage is reported by both, its size relative to fold variability is not.
:::

:::{admonition} Evidence Conflict
:class: warning
**How large is the foundation-model advantage over task-specific models?** On AdaBrain-Bench, {cite:t}`Wu2025adabrain` report that foundation models consistently outperform traditional baselines trained from scratch in the cross-subject panel, with LaBraM and CBraMod reaching macro-averages of 64.61% and 62.66% against 58.12% for the strongest traditional model (cross-subject; author-defined). {cite:t}`Banville2026neuralbench` find over a much larger task and dataset panel that the gap is narrow enough for a task-specific model, CTNet, to overtake the LUNA foundation model as third best when dataset coverage is expanded. Task panel, adaptation recipe and baseline tuning differ, and neither paper reconciles them. The conflict is open.
:::

:::{admonition} Evidence Conflict
:class: warning
**Do specialists trained from scratch remain competitive?** {cite:t}`Mahuas2026cocot` report that a convolution-first architecture trained from scratch on individual datasets "for many tasks even surpasses large-scale pretrained EEG FMs", and {cite:t}`Kastrati2025eeg` report that simpler models often remain competitive, particularly under clinical distribution shift. {cite:t}`Chen2026benchmarking` report that pretrained foundation models outperform strong supervised baselines on most evaluated tasks, and {cite:t}`Chen2025uni` that a model without fine-tuning outperforms task-specific methods across the majority of tasks. The sides use different benchmarks and protocols, so no numeric margin can be quoted across them. The conflict is unresolved.
:::

:::{admonition} Evidence Conflict
:class: warning
**Does scaling pay off?** Two axes need to be kept apart. For model size, {cite:t}`Lu2026omnieeg` find that the number of pretraining datasets and model size are significantly associated with better average ranks, whereas {cite:t}`Chen2026benchmarking` find no consistent positive relationship between model size and downstream performance. For data, {cite:t}`Hogan2025scaling` report significant gains from scaling the training data for neonatal seizure detection, whereas {cite:t}`Shuai2026osf` find that sleep staging improves from 1% to 10% of the pretraining corpus but shows little or no gain from 10% to 100%. {cite:t}`Chen2026benchmarking` also report data-scale gains of 6.69 and 4.22 points under within-subject and cross-subject settings, so their result bears on model size only. These data-scale gains are author-defined and not comparable across the four studies. Both axes remain unresolved.
:::

(sec-12-split)=
### How much does the split explain?

Subject-disjoint evaluation lowers reported numbers, often by a large margin. Re-implementing a translational architecture, {cite:t}`Brookshire2024data` obtained 99.8% test accuracy with segment-based holdout and 53.0% [43.1–64.8%] with subject-based holdout, where chance was 50% (pooled against cross-subject; author-defined). The same study found that only 17 of 63 translational deep-learning EEG papers (27.0%) unambiguously avoided this leakage. In cognitive and affective monitoring, subject-disjoint evaluation lowered the number in 20 of the 21 papers that report both arms, by a median of 12.88 points, as {ref}`sec-cognitive-affective-monitoring` reports. Across 18 datasets run under one task specification, within-subject evaluation beat cross-subject evaluation by a mean of 12.6 percentage points (multiple splits; named harness) {cite:p}`Qin2026eeg`. Outside EEG, closing five leakage pathways in a multi-site fMRI connectivity classifier took balanced accuracy from 0.999 to 0.632 (cross-site; author-defined) {cite:p}`Ubaida2026reproducible`. A motor-imagery benchmark reported 35.36% leave-one-subject-out accuracy against a three-class chance level of 33.33% (cross-subject; author-defined), and its authors describe subject-independent performance as only slightly above chance {cite:p}`Siam2026comprehensive`. The direction of the segment-leakage effect and the within-paper gap are independently replicated; the size of the collapse for deep networks is not, and how much deep models gain from leakage is open, as {ref}`sec-clinical-applications` records.

:::{margin} Provenance
**Source:** "When we used subject-based holdout, ensuring that individual subjects' data did not appear in both the training and test sets, test accuracy dropped to 53.0% [43.1-64.8%], with 95% confidence intervals that included chance performance of 50%." {cite:p}`Brookshire2024data`
**Replication:** independently replicated (direction only)
:::

The size of the penalty, however, is not a constant of the split. In auditory vowel decoding, within-subject and leave-one-subject-out accuracies were nearly identical, 24.1% and 23.3%, in the first preprint version (arXiv:2605.00865v1) of a study whose journal version omits this comparison (within-subject against cross-subject; author-defined) {cite:p}`Li2026leakage`. Sleep staging from identity-rich ordinal features still generalised to unseen subjects {cite:p}`Duarte2026disentangling`, and {ref}`sec-transfer-generalisation` finds large leaky-to-strict gaps for labels that are constant within a subject {cite:p}`Geethapriya2026subject, Ugail2026quantifying`. A split protocol therefore sets an upper bound on what a number can mean. It does not by itself say how much the number is inflated.

:::{admonition} Evidence Conflict
:class: warning
**How much of reported performance does cross-subject evaluation explain?** In translational disease classification, {cite:t}`Brookshire2024data` show that moving from segment-based to subject-based holdout takes accuracy from 99.8% to a confidence interval that includes chance. In auditory vowel decoding, the first preprint version of {cite:t}`Li2026leakage` reports within-subject and leave-one-subject-out accuracies within one point of each other and concludes that cross-subject generalisation is not the primary bottleneck there; the journal version finds limited evidence for cross-subject decoding at all. Together they imply that the leakage penalty is task-dependent and cannot be inferred from the split protocol alone. The conflict is partially resolved.
:::

(sec-12-identity)=
### Identity beyond the subject-disjoint split

A subject-disjoint split removes subject overlap. It does not remove the subject. Subject identity is strongly decodable from hand-crafted features and from foundation-model embeddings {cite:p}`Kommineni2026aperiodic, Madapura2026quantifying`, pretraining raises the within-subject similarity of embeddings {cite:p}`Gijsen2024eeg`, and near-ceiling participant identification has been reported from pretrained EEG networks {cite:p}`Kostas2020open, Ogg2025eeg`. Dataset membership was perfectly linearly decodable from every encoder in one audit, survived balanced subsampling and collapsed under label permutation {cite:p}`Zare2026negative`. Under naive segment-level splits, the inflated performance of a depression classifier could be explained by an identity classifier alone, without clinical labels {cite:p}`Ugail2026quantifying`. Stimulus identity is a second carrier: emotion encoders carry video identity well above chance {cite:p}`Xu2026much`, and in brain-to-text decoding a model fed shuffled noise performed similarly to one fed real EEG while text stimuli leaked across the split {cite:p}`Yin2025rethinking`. Overlap between pretraining corpora and downstream test sets is a third: 33 of 142 audited downstream results used a dataset in the model's pretraining list, and 6 of those 33 came with a control run {cite:p}`Li2026corpus`. Patient overlap between two training stages inflated validation metrics and degraded independent-test performance in a post-cardiac-arrest prognosis task {cite:p}`Zhou2026preventing`. Against this, {ref}`sec-reproducibility-reporting` found a subject-identity analysis reported in 10.6% of 530 scored works across the corpus. Several of the audits in this paragraph are single studies; the leaky-to-strict gap they explain recurs across laboratories, as {ref}`sec-transfer-generalisation` shows, and the identity-classifier demonstration of {cite:t}`Ugail2026quantifying` replicates its identity-variance result across four public datasets within the same paper.

(sec-12-other-conflicts)=
### Further conflicts recorded in the body

The body sections present ten further two-sided conflicts, each with its status:

- whether motor-imagery accuracy reflects imagery or visual-cue processing, {cite:t}`Trocellier2026visual` against the accuracies reported by {cite:t}`Zhang2023mi`: open; see {ref}`sec-interpretability-validity`
- whether inner-speech decoding yields usable accuracy, {cite:t}`Almufareh2025inner` against {cite:t}`Dyck2026limits`: unresolved; see {ref}`sec-datasets-benchmarks-evaluation`
- whether architecture choice matters, {cite:t}`Avola2022analyzing` against {cite:t}`Shama2026cognitive`: partially resolved; see {ref}`sec-self-supervised-foundation-models`
- whether returns to additional data saturate, {cite:t}`DeOliveira2026scaling` against {cite:t}`Zhang2025multi`: partially resolved; see {ref}`sec-self-supervised-foundation-models`
- how large architecture-driven differences are, {cite:t}`SJ2026comparative` against {cite:t}`Zhang2025multi`: partially resolved; see {ref}`sec-cognitive-affective-monitoring`
- what Parkinson's detection accuracy is once leakage is removed, the pooled accuracies surveyed by {cite:t}`Maitin2022survey` against {cite:t}`Rasmussen2026channel`: partially resolved; see {ref}`sec-input-representations-preprocessing`
- whether pooled clinical prediction accuracy is trustworthy, {cite:t}`Cohen2023electroencephalography` against {cite:t}`Geethapriya2026subject`: unresolved; see {ref}`sec-clinical-applications`
- whether segment-pooled cross-validation accuracies are valid, {cite:t}`Schroeder2025impact` against the segment-pooled results of {cite:t}`Abdelhameed2021deep`: partially resolved; see {ref}`sec-clinical-applications`
- whether sleep foundation-model representations carry health information beyond simpler ones, {cite:t}`Coon2026sleep` against {cite:t}`Velez2025sleep`: partially resolved; see {ref}`sec-clinical-applications`
- the direction of the within- versus cross-subject gap on wearable EEG, {cite:t}`Anubhav2026energy` against {cite:t}`Nicolescu2026deception`: unresolved; see {ref}`sec-transfer-generalisation`

Four of the ten turn on the split protocol or on leakage, one on a task confound, one on whether a decoding task yields usable accuracy, three on whether a newer model or representation adds anything under matched conditions, and one on returns to additional data.

(sec-12-recommendations)=
## Recommendations

The conflicts above share a structure. Two results disagree, and on inspection they were produced under different splits, references, adaptation regimes or harnesses. The recommendations below are designed so that the next pair of results can be compared directly. They are ordered from what every paper can do now to what the community infrastructure should standardise.

(sec-12-ladder)=
### An evaluation ladder

{numref}`fig-sec12-evaluation-ladder` arranges the split protocols used in this review as a ladder from pooled to cross-dataset evaluation. Each rung is paired with what it can and cannot address. Two features of the ladder matter more than its order. First, returning versus new participants is a distinction about who appears in the test set, not a training split, and competitions make it explicit through held-out releases or separate tracks {cite:p}`Aristimunha2025eeg, Mantegna2026pnpl`. Second, no rung removes subject identity; the cross-subject rung removes overlap, and an identity analysis is needed on top of it {cite:p}`Ugail2026quantifying`; dataset membership, too, stays linearly decodable from encoder embeddings {cite:p}`Zare2026negative`. A calibration-free decoder must be evaluated on subjects absent from training {cite:p}`Davis2026bayesian`, and a harness such as MOABB fixes the within-subject and cross-session protocols for many datasets at once {cite:p}`Jayaram2018moabb, Chevallier2024largest`.

:::{figure} ../figures/fig_sec12_evaluation_ladder.png
:name: fig-sec12-evaluation-ladder
:width: 100%
**An evaluation ladder for EEG decoding claims.** Rows give the split protocols used throughout the review, from pooled to cross-dataset evaluation, with their definitions, the test-set partition into returning and new participants, whether each rung addresses the subject-identity confound and split-protocol match (green, addressed; yellow, partly addressed; grey hatched, not addressed), and the community infrastructure that implements it where the evidence names one. Rungs are numbered by nominal strictness (pooled 1, within-subject 2 with cross-session as 2b, cross-subject 3, cross-dataset 4); returning versus new participants is shown as a column. The random-initialisation control, baseline code or weights and release are independent of the split and must be reported at whichever rung is used. Cross-session is a sub-case of within-subject (rung 2), not a separate stricter rung. Returning-vs-new participants partitions the test set and is orthogonal to the training/test split ladder. Subject-disjoint (cross-subject) splits do not by themselves exclude subject-identity confounds. Rung order shows nominal strictness of the split, not a guarantee of no leakage. Example studies are given only for the within-subject ({cite:t}`Jayaram2018moabb`, {cite:t}`Chevallier2024largest`) and cross-subject ({cite:t}`Kontras2026neuroatlas`, {cite:t}`Aristimunha2025eeg`) rungs. No per-rung values are plotted.
:::

:::{dropdown} 📓 Figure code
```python
import pandas as pd
import matplotlib.pyplot as plt
from shared_style import COLORS, LADDER_COLORS, apply_style, save_figure, draw_table

apply_style()
lad = pd.read_csv('../data/fig_sec12_evaluation_ladder_data.csv', dtype=str).fillna('')
print('rows loaded:', len(lad))

# ---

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

# ---

fig, ax, h = draw_table(rows, columns)
print('table rows drawn:', len(lad), '| figure height (in):', round(h, 2))
save_figure(fig, '../fig_sec12_evaluation_ladder.png')
print('saved ../fig_sec12_evaluation_ladder.png')
```
:::

(sec-12-practice)=
### Evaluation practice

**Report every number with its protocol tag.** A performance figure should travel with its split protocol, its evaluation protocol and, for cross-subject numbers, its calibration regime, as {ref}`sec-datasets-benchmarks-evaluation` sets out. Authors who compare their numbers with a harness's leaderboard should say why the two are not comparable, as one platform study did for MOABB {cite:p}`Musienko2026nimbus`. Dataset releases should include the training, validation and test division {cite:p}`Yin2025rethinking`. Cross-subject evaluations should report participant-level performance alongside pooled accuracy {cite:p}`Peksa2026dataset`, because a pooled mean can hide near-chance subjects. Every step that is fitted, including spatial filters, hyperparameters and feature or channel selection, should be fitted on the training set only {cite:p}`Riascos2024machine`. Comparisons between foundation models need shared downstream datasets before their best scores can be set against one another {cite:p}`Lai2025simple`.

**Evaluate on the rung that matches the claim.** A claim about new users needs a subject-disjoint split; a claim about a user's next session needs a session hold-out; a claim about another site needs a dataset hold-out with subject overlap stated. Where labels or stimuli are shared across subjects, the split should also hold out stimuli {cite:p}`Yin2025rethinking, Xu2026much, Cui2026shared`. Challenges show the cleanest form: no subject's data spread across releases {cite:p}`Aristimunha2025eeg` and final rankings computed on an independent hold-out {cite:p}`Landau2025pnpl`. Reported accuracies above 90% from epoch-level splits are common enough in some clinical areas that the split, not the method, should be read first {cite:p}`Han2026configurable, Brookshire2024data`.

**Add an identity analysis to every cross-subject claim.** A linear probe for subject and dataset identity on the learned representation, with a label-permutation control, costs little, yet {ref}`sec-reproducibility-reporting` found one reported in a small minority of scored works. The audits that ran one found identity or dataset membership strongly decodable {cite:p}`Zare2026negative, Kommineni2026aperiodic, Madapura2026quantifying, Ugail2026quantifying`.

**Re-run the strongest baseline under the same split.** Copied baseline numbers inherit the original protocol. A five-band log-power baseline beat the frozen probe of the authors' own pretrained encoder on the same split {cite:p}`Jeon2026controlled`. Strong spectral baselines remained competitive with pretrained waveform systems on intracranial benchmarks, and training-set-derived normalisation raised baseline ROC-AUC by more than 0.10 in some settings (multiple splits; author-defined) {cite:p}`Chau2026imindbench`. Classical feature-based models remained competitive in a leakage-safe dementia benchmark {cite:p}`Wang2026leakagea`, and classical, deep and convolutional-kernel families were statistically indistinguishable in a recording-grouped seizure benchmark {cite:p}`Sunitha2026leakage`. On multi-site fMRI connectivity graphs, outside EEG, a graph attention network did not outperform a kernel machine given less information once model selection was confined to training sites {cite:p}`Ubaida2026reproducible`.

(sec-12-fm-reporting)=
### Foundation-model reporting

Each item of the five-point checklist becomes a reporting requirement. The rates below come from different samples and coding procedures and are not pooled:

- **Random-initialisation control.** Report the same architecture trained or probed from random initialisation under the same split and adaptation regime, frozen and fine-tuned where both are claimed. Such controls were reported in 21 of 35 and 21 of 37 papers in the two coding passes of {ref}`sec-self-supervised-foundation-models`, and in 38.7% of 393 scored pretraining works in {ref}`sec-reproducibility-reporting`. Select probed layers on validation data: selecting on test inflated reported peaks by 0.034 on average and by up to 0.191 (multiple splits; author-defined) {cite:p}`Jeon2026controlled`. Check that released defaults load the pretrained weights, because in one release the adaptation step trained a randomly initialised encoder {cite:p}`Johny2026large`.
- **Subject-identity analysis.** Report an identity probe and its permutation control. This was the least reported item field-wide, at 10.6% of 530 scored works in {ref}`sec-reproducibility-reporting`. Information linked to identity also survives subject-disjoint splits, as {ref}`sec-transfer-generalisation` shows: spectral attributes leak from released foundation-model embeddings {cite:p}`Tai2026pretrained`, and dataset membership stays linearly decodable {cite:p}`Zare2026negative`.
- **Split-protocol match.** Compare only numbers produced under the same split, and state pretraining-corpus overlap with every downstream test set, with a control run where overlap exists {cite:p}`Li2026corpus, Liu2026eegb`. In the foundation-model audit of {ref}`sec-self-supervised-foundation-models`, contradicted ratings concentrate on this item.
- **Baseline code and weights.** Release or cite runnable baselines. Baseline artefacts were reported as available in 17.3% of 364 scored pretraining works in {ref}`sec-reproducibility-reporting`, and baselines selected for public code still lacked stated licences {cite:p}`Wang2026benchmarking`.
- **Weights, code and licence.** Release all three with seeds and splits. Release status was reported in 18.9% of 512 scored works in {ref}`sec-reproducibility-reporting`. Released code was not bit-reproducible under the same seed {cite:p}`Johny2026large`, and retraining from a public corpus reproduced frozen-probe scores within seed spread but not fine-tuned ones {cite:p}`Shahi2026eegdash`. Among publicly hosted brain foundation models, participant consent was undocumented {cite:p}`Feldick2026training`.

Model cards and structured reporting items give these items a standard place in the documentation {cite:p}`Kinahan2024achieving, Khadka2025dreams, Suo2026checkpoint`, and field-agnostic and neural-engineering checklists ask for the same split and leakage information {cite:p}`Kapoor2023reforms, Carlson2025nerve`. Released code with processed data or predictions, as in a leakage audit and a cross-subject calibration study, let a reader check a claim against its own numbers {cite:p}`Ugail2026quantifying, Davis2026bayesian`.

(sec-12-infrastructure)=
### What the community infrastructure should standardise

Harnesses fix what checklists can only request, so the most effective recommendations are addressed to MOABB, Open EEG Bench, NeuroAtlas and the challenges described in {ref}`sec-datasets-benchmarks-evaluation`. Open EEG Bench already evaluates foundation models across datasets and fine-tuning strategies through a single call {cite:p}`Guetschel2026open`, and its scoring is what let {cite:t}`Shahi2026eegdash` separate retraining, rerun and published gaps. NeuroAtlas includes a random-initialised reference in its probing protocol {cite:p}`Kontras2026neuroatlas`. NeuralBench frames classic paradigms as cross-subject tasks {cite:p}`Banville2026neuralbench`, and the EEG Foundation Challenge separates participants by release {cite:p}`Aristimunha2025eeg`. Hidden test sets add independence that a harness alone does not provide {cite:p}`Pei2021neural, Hollenstein2023zuco, Roy2022retrospective`, whereas a benchmark that releases its test sets flags this as a limitation {cite:p}`Kastrati2021eegeyenet`. Four defaults would make most of the conflicts above decidable:

- an architecture-matched random-initialisation row reported beside every pretrained model, under frozen and fine-tuned adaptation
- an identity probe with a permutation control run on every submitted representation
- returning-versus-new participant partitions and, where stimuli repeat, stimulus-disjoint test sets
- a re-run supervised baseline and a spectral baseline under the same split, with weights, seeds and licences recorded

Harnesses can still fail. On a canonical EEG-to-text benchmark, true EEG and random noise gave statistically indistinguishable scores {cite:p}`Zhang2026eega`, and in a seizure framework the algorithms with the highest aggregate F1 were not the most consistent across subjects {cite:p}`Dan2025quantifying`. A streaming benchmark may favour models that exploit implicit trial structure {cite:p}`Karpowicz2024few`, and in a neonatal grading competition the model ranking changed between the public test set and a held-out validation set {cite:p}`Magarelli2025machine`. A harness fixes the protocol it encodes and nothing else, which is why the defaults above include controls and not only splits.

{numref}`fig-sec12-named-protocol-results` lists the results in this section's evidence that were reported under a named or external protocol. No task appears both under a named protocol and under an author-defined one, so the table cannot show whether named-protocol results sit below author-defined headlines. It can show what a protocol-tagged result looks like. The Open EEG Bench entry reports frozen and fine-tuned scores with retrained, rerun and published references {cite:p}`Shahi2026eegdash`. A fine-tuned clinical foundation model reached 82.25% [78.27–87.48] on the TUAB evaluation set with its training split unseen (cross-subject external corpus; author-defined) {cite:p}`Bussalb2025automatic`. A leakage-safe dementia benchmark reported 87.69% accuracy under subject-level leave-one-subject-out validation (cross-subject; author-defined) {cite:p}`Wang2026leakagea`. A recording-grouped seizure benchmark reported an average precision of 0.997985 (split unclear, recording-grouped; author-defined), but its authors decline a patient-independent claim because verified patient identifiers were unavailable {cite:p}`Sunitha2026leakage`. A released dataset with a recommended split and two reference benchmarks is a resource, not a result {cite:p}`Bhagubai2025wearable`.

:::{figure} ../figures/fig_sec12_named_protocol_results.png
:name: fig-sec12-named-protocol-results
:width: 100%
**Results under named protocols and competitions.** Table-form summary, one row per benchmark result or resource, giving modality and task, split protocol, evaluation protocol, metric, reported values and n definition. (A) Scalp-EEG results under a named benchmark (only the Open EEG Bench rows) or under author-defined protocols with an external test corpus or leakage-controlled splits; the Open EEG Bench entry is shown with its frozen-probe and fine-tuned values, each matched to its own source sentence. (B) Benchmark resources whose values are not performance values. (C) A separately labelled non-EEG (MEG) reference panel, with one study shown as aligned sub-entries for its tracks; these rows are excluded from the EEG panels. No values share an axis, and no comparison with author-defined headline numbers is drawn. Only results cited in the text are shown. * value taken from the paper's abstract. Entries are not on a common scale: {cite:t}`Chau2026imindbench` is a ROC-AUC slope per data doubling and {cite:t}`Bhagubai2025wearable` is a dataset size (883 seizures/125 patients), not performance values. {cite:t}`Landau2025pnpl` and {cite:t}`Mantegna2026pnpl` are MEG and {cite:t}`Chau2026imindbench` is intracranial EEG; none is comparable with the scalp-EEG entries. {cite:t}`Shahi2026eegdash` reports chance-adjusted balanced accuracy on OpenEEGBench (frozen 0.331; fine-tuned 0.273), which is not raw accuracy. {cite:t}`Mantegna2026pnpl` F1-macro 95.6%/73.6% are 2025 competition-winner scores quoted from a separate 2026 report, within-subject, on a single MEG participant. {cite:t}`Sunitha2026leakage` has unclear subject separation, and its 0.998 AP is not a patient-independent result.
:::

:::{dropdown} 📓 Figure code
```python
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

# ---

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

# ---

save_figure(fig, '../fig_sec12_named_protocol_results.png')
print('saved ../fig_sec12_named_protocol_results.png')
```
:::

(sec-12-limitations)=
## Limitations of this review

This review has limits of its own, and the Methods section records them in detail. Its corpus was assembled from works citing {cite:t}`Roy2019deep` and from topical searches, so it describes that literature and not every EEG deep-learning paper. The 2010–2018 baseline is the 2019 review's manual coding, whereas the 2019–2026 counts come from different instruments, several of them automated; no row of the change table above is a measured difference, and several corpus counts are upper bounds, as {ref}`sec-input-representations-preprocessing` and {ref}`sec-reproducibility-reporting` note. The checklist tallies are provisional. Two coding passes on the same foundation-model papers disagreed most on baseline artefacts and release in {ref}`sec-self-supervised-foundation-models`, and in the field-wide tally of {ref}`sec-reproducibility-reporting` coder and topic effects cannot be separated. Many of the studies on which the strongest recommendations rest are 2026 preprints and single studies, including negative-control and identity audits {cite:p}`Zare2026negative, Li2026corpus, Cui2026shared, Jeon2026controlled`. This review re-ran no models; its statements about re-runs are statements about published re-runs {cite:p}`Shahi2026eegdash, Johny2026large`.

(sec-12-closing)=
## What a number now needs

The Introduction asked what changed between the 2019 systematic review and the arrival of EEG foundation models. On the seven anchor dimensions, the clearest change is in evaluation and baselines, where the field built shared infrastructure {cite:p}`Chevallier2024largest, Guetschel2026open, Kontras2026neuroatlas`; preprocessing, statistical testing and release, which depend on individual papers' reporting, show no comparable change that the available counts can measure {cite:p}`Roy2019deep`. Foundation models changed the training procedure and raised the stakes of evaluation {cite:p}`Lu2026omnieeg`, because a pretraining claim needs a control that a supervised claim does not {cite:p}`Jeon2026controlled, Zare2026negative, Chen2026benchmarking`. A number in 2026 is interpretable when its split, its evaluation protocol, its reference model and its identity analysis travel with it, and when the weights behind it can be re-run. The infrastructure to provide all of these exists in pieces {cite:p}`Aristimunha2025eeg, Banville2026neuralbench, Shahi2026eegdash`, alongside audits of how often published work avoids leakage {cite:p}`Brookshire2024data`. The open problem for the next review is whether the field assembles them.
