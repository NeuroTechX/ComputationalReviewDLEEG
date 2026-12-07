(sec-supervised-architectures)=
# Architectures: CNNs, recurrent and hybrid models, transformers

{ref}`sec-input-representations-preprocessing` found that gains from a new representation or preprocessing step are small and move with the split protocol under which they are measured, so the obvious next place to look for progress is the network. The same test applies to architectures. A new block that adds two points under a within-subject split may add nothing once subjects are disjoint, and a compact network that loses under one authors' protocol may win under another. This section therefore reads the architectural literature of 2019–2026 through its protocol tags. Each performance number below carries its tag in parentheses: split protocol first, evaluation protocol second. Numbers with different tags are not compared unless the sentence says why the comparison fails. Foundation-model and pretraining claims also carry a five-item bracket giving, in order, the random-init control, the subject-identity confound, the split-protocol match, availability of baseline artefacts and release status, each marked R (reported), NR (not reported) or C (contradicted).

The argument has three steps. The architecture mix diversified well beyond the convolutional, autoencoder and recurrent families that dominated the 2010–2018 corpus {cite:p}`Roy2019deep, Song2023eeg, Gui2024eegmamba, Jia2020graphsleepnet, Yang2026corteg`. In the few papers that measure both, however, the median architectural-block gain (two pairs) is smaller than the median augmentation gain (one paper) and the median split-protocol gap (four contrasts), though not row by row {cite:p}`Zhao2025multi, Altaheri2025temporal, Dai2026gcanet, Yue2025augmenting`. And under matched protocols, compact convolutional baselines in the EEGNet lineage remain competitive with newer supervised families {cite:p}`Keutayeva2024compact, Liu2024ertnet`, although on one 54-dataset benchmark most foundation models outrank EEGNet after full fine-tuning {cite:p}`Lu2026omnieeg`. Of the seven anchor data-item dimensions defined in {ref}`sec-datasets-benchmarks-evaluation`, this section reports change since 2018 on two: architecture and training procedure.

(sec-04-architecture-mix)=
## What changed in the architecture mix

In the 2010–2018 corpus, convolutional networks were already the largest family. Of the 156 rows in the released data-items table of the review by {cite:t}`Roy2019deep`, 63 were CNNs, 20 autoencoders, 20 recurrent neural networks (RNNs), 11 CNN–RNN hybrids, 11 fully connected networks and 11 deep belief networks. No transformer category existed in that coding. The same coding records a training procedure that was most often standard supervised training: 71 rows used standard training, 39 used some form of pre-training and 40 did not say. Hyperparameter optimisation was not mentioned in 124 of the 156 rows and reported in 32. The pre-training of that era was layer-wise or supervised, not the large-corpus self-supervision discussed in {ref}`sec-self-supervised-foundation-models`.

The 2019–2026 corpus looks different. {numref}`fig-sec4-architecture-mix-then-now` sets the two eras side by side without differencing them. After removal of duplicate preprint records and two off-scope records, 1866 papers remain. Of these, 747 (40.0%) mention a convolutional component, 491 (26.3%) a transformer or attention component, 249 (13.3%) a recurrent one, 124 (6.6%) a graph network and 53 (2.8%) a state-space model. Autoencoders fall to 67 papers (3.6%) and deep belief or restricted Boltzmann machines to six. Hybrids are common: 469 papers carry more than one family. The families that did not exist in the baseline coding are now among the most visible. Attention-based convolutional transformers {cite:p}`Song2023eeg, Song2021transformer, Altaheri2025temporal, Ding2025eegb` sit beside graph networks with learned adjacency {cite:p}`Song2020eeg, Jia2020graphsleepnet, Lu2024mast` and a fast-growing state-space line {cite:p}`Gui2024eegmamba, Guo2025mi, Zhou2024bit, Broustail2026lumamba`.

What the figure cannot show is whether any of this improved decoding. The two panels come from different instruments: a single human-assigned label per paper in the baseline, and a multi-label description per paper in the later corpus. There, 740 of the 1866 papers (39.7%) fall into a residual class that mixes non-deep-learning work with unlisted or unstated architectures. The later corpus is also enriched for architecture papers by construction, whereas the baseline annotated every paper in a systematic review of deep-learning EEG work of its period {cite:p}`Roy2019deep`. So the figure documents a change in what authors build and describe. It is silent on whether the change bought accuracy, and the rest of the section takes up that question.

:::{figure} ../figures/fig_sec4_architecture_mix_then_now.png
:name: fig-sec4-architecture-mix-then-now
:width: 100%
**Architecture families, then and now.** (a) Single-label architecture coding of the 156 rows of the released data-items table of the 2010–2018 baseline {cite:p}`Roy2019deep`, crosswalked so that the CNN+RNN class counts towards both the CNN and the RNN bars and DBN and RBM are combined; fully connected, GAN, other and not-mentioned classes have no 2019–2026 counterpart and are hatched. (b) Share of 2019–2026 papers whose architecture description mentions each family. Forty-six rows are removed before plotting (44 preprint versions of published works, one MEG record and one telecom time-series record), leaving 1866 papers, of which 469 carry more than one family; three retained rows carry cite-key years outside 2019–2026 (two 2027, one 2018). The later keyword set does contain a DBN/RBM token (six papers), which panel b shows. The two panels use different instruments and sampling frames; no statistic is computed across them. Baseline (2010-2018) architecture is a single label per coded row (the 2019 review's manual coding, n=156 coded rows); 2019-2026 families are multi-label per paper (automated literature coding, n=1866 after the removals above; 469 papers carry more than one family). Shares are per paper and do not sum to 100% in the forward era. Forward 'other or none' (39.7% of papers) mixes non-DL papers, unlisted architectures and not-stated. Transformer, graph and state-space families had no baseline category, and baseline FC and GAN have no forward family. Bar lengths are not comparable across panels, which use different instruments and are drawn on separate axes.
:::

:::{dropdown} 📓 Figure code
```python
import sys; sys.path.insert(0, '.')  # shared_style.py sits next to this notebook
import pandas as pd
import matplotlib.pyplot as plt
from shared_style import COLORS, apply_style, add_panel_label
apply_style()
DATA = '../data/fig_sec4_architecture_mix_then_now_data.csv'
df = pd.read_csv(DATA)
print('rows total:', len(df))
print(df.groupby(['era', 'audit_row_status']).size())

# ---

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

# ---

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

# ---

fig.savefig('../fig_sec4_architecture_mix_then_now.png', dpi=300, bbox_inches='tight', facecolor='white', pad_inches=0.3)
fig
```
:::

(sec-04-compact-cnn)=
## The compact convolutional lineage under matched protocols

EEGNet remains the reference point for compact convolutional decoding. Its original report showed that a depthwise-separable CNN generalised across four BCI paradigms and matched reference algorithms when training data were limited {cite:p}`Lawhern2018eegnet`. Later work routinely re-implements EEGNet as the baseline against which new designs are judged {cite:p}`Wu2019parallel, Keutayeva2024compact, Zhou2026trirouter, Liu2024ertnet`. Its compactness has also made it the default for embedded systems. One ARM–FPGA implementation reports 93.3% SSVEP accuracy (split unclear; author-defined), 0.7% below the same network on a conventional processor {cite:p}`Cai2024high`, and concept-relevance analysis of EEGNet filters trained under leave-one-subject-out validation finds filter-level concepts that recur across participants and random initialisations {cite:p}`Eilts2026explainable`.

Head-to-head comparisons inside single papers show how little room newer blocks have found. {numref}`fig-sec4-eegnet-baseline-protocol-matching` collects them by split protocol. On BCI IV-2a without augmentation, EEGNet records the highest average accuracy in {cite:t}`Keutayeva2024compact`, 69.14% against 66.55% for a compact convolutional transformer (cross-subject; author-defined). With augmentation on the two-class BCI IV-2b set, the transformer edges ahead, 70.28% against 70.12% (cross-subject; author-defined). An EEGNet-derived attention model reports 66.68% for previously unseen subjects and 81.17% within subject on BCI IV-2a {cite:p}`Wu2025ameegnet`, and only the unseen-subject figure belongs beside the other cross-subject rows. Where the split is not stated, a multiscale filter-bank variant reports 70.8% against 66.7% for EEGNet on BCI IV-2a {cite:p}`Wu2019parallel`, and a quantum-encoder variant reports 42.1% against 39.8% {cite:p}`Chen2024qeegnet` (both split unclear; author-defined). The second pair is selected on the test fold and sits near chance for several subjects. These head-to-heads are all single-study and unreplicated, and none uses a community harness.

:::{margin} Provenance
**Source:** "Despite having a lower parameter count, EEGNet recorded the highest average accuracy of 69.14%, demonstrating its efficiency." {cite:p}`Keutayeva2024compact` (main text)
**Replication:** single study, unreplicated
:::

The same pattern appears on emotion data, and further motor-imagery comparisons add nuance. On DEAP under a subject-independent split, a transformer reaches 50.33% while EEGNet reaches 52.14%, ShallowConvNet 47.84%, DeepConvNet 43.37% and a CNN-BiLSTM 49.71% (cross-subject; author-defined) {cite:p}`Liu2024ertnet`. On BNCI2014-004 under that dataset's own subject-specific protocol, an electrode-routing model reaches 83.01% against 80.78% for EEGNet and 80.84% for ShallowConvNet with all channels present (within-subject; author-defined) {cite:p}`Zhou2026trirouter`. In subject-specific evaluation, a convolutional–transformer hybrid reaches 82.52% on BCI IV-2a against 75.69–77.78% for ShallowConvNet, DeepConvNet and EEGNet, and 88.49% on IV-2b against 85.13–87.71%, but under leave-one-subject-out evaluation on IV-2a it reaches 58.64% against 60.15% for DeepConvNet (within-subject and cross-subject; author-defined) {cite:p}`Zhao2024ctnet`. A deliberately simple 1D convolutional baseline built from standard layers is reported to match or exceed more complex motor-imagery decoders across subjects {cite:p}`ElOuahidi2024strong`, although that report is disputed. A filter-bank spatial–temporal CNN shows a different advantage: compact baselines degrade sharply when training trials are reduced, while the filter-bank design is more data-efficient {cite:p}`Mane2021fbcnet`. In imagined speech, the comparison collapses for every family. Under one leave-one-subject-out protocol applied to all models, neither of two foundation models outperformed a compact CNN, and all five models sat at the 20% chance level (cross-subject; author-defined) [R, NR, R, NR, NR] {cite:p}`Khanday2026eeg`.

Field-wide comparisons against pretrained models point the other way. On a 54-dataset benchmark of ten foundation models, nine foundation models outperform EEGNet and seven outperform EEGConformer under full fine-tuning [R, R, R, R, R] {cite:p}`Lu2026omnieeg`. The two supervised baselines hold average ranks of 8.24 and 7.25 (the rank summary does not state whether it pools the multi-subject or the cross-subject setting; OmniEEG-Bench, a named benchmark not interchangeable with MOABB). Competitiveness therefore holds against other supervised architectures, not against most pretrained models after full fine-tuning on this benchmark. The cross-subject ceiling also caps what any architecture can show: after Riemannian alignment, cross-subject motor-imagery accuracy is characterised as saturating near 50–53%, with prior methods adding 0.4–2 points (cross-subject, transductive; author-defined) {cite:p}`Manivannan2025geometry`. That range is the paper's characterisation of earlier work, not its own measurement.

:::{figure} ../figures/fig_sec4_eegnet_baseline_protocol_matching.png
:name: fig-sec4-eegnet-baseline-protocol-matching
:width: 100%
**Compact CNN baselines under matched protocols.** (a) BCI IV-2a four-class motor imagery under cross-subject splits: the EEGNet baseline and a compact convolutional transformer from the same paper {cite:p}`Keutayeva2024compact`, and an EEGNet-derived attention model on unseen subjects {cite:p}`Wu2025ameegnet`. (b) BCI IV-2a with the split not stated: EEGNet against a multiscale filter-bank variant {cite:p}`Wu2019parallel` and a quantum-encoder variant, whose 42.1% is the table average {cite:p}`Chen2024qeegnet`. Grey lines join models from the same paper; the dashed line marks 25% chance. (c) Cross-subject rows from other paradigms, given as a table because task, chance level, population or modality differ {cite:p}`Tan2023transformer, Wang2026cfspmnet, Kim2026motor, Cui2023eeg, Kyprakis2026focus`. An average rank {cite:p}`Lu2026omnieeg` and a literature-characterised ceiling {cite:p}`Manivannan2025geometry` are discussed in the text and not drawn. All evaluation protocols are author-defined; no value is pooled, averaged or compared across panels. An asterisk marks a row whose label was corrected or queried. The 66.68% of {cite:t}`Wu2025ameegnet` is unseen-subject (cross-subject) accuracy despite a within-subject tag; its within-subject figure is 81.17%. {cite:t}`Lu2026omnieeg` is an average rank (lower is better) and {cite:t}`Manivannan2025geometry` is a literature-characterised range (50-53%); neither is a per-study accuracy and neither can share an accuracy axis. {cite:t}`Cui2023eeg` (binary drowsiness), {cite:t}`Kyprakis2026focus` (binary workload), {cite:t}`Kim2026motor` (EEG+fNIRS) and {cite:t}`Wang2026cfspmnet` (stroke patients, transductive) differ in task, chance level, modality or population from the BCI IV-2a 4-class MI rows. {cite:t}`Chen2024qeegnet` ('highest test accuracy') and {cite:t}`Kyprakis2026focus` (per-fold maximum over 190 epochs) select on the test fold.
:::

:::{dropdown} 📓 Figure code
```python
import sys; sys.path.insert(0, '.')  # shared_style.py sits next to this notebook
import pandas as pd
import matplotlib.pyplot as plt
from shared_style import COLORS, SPLIT_COLORS, apply_style, add_panel_label
apply_style()
DATA = '../data/fig_sec4_eegnet_baseline_protocol_matching_data.csv'
d = pd.read_csv(DATA)
print('rows total:', len(d))
print(d.groupby(['panel', 'row_status']).size())
plotted = d[d.panel.isin(['A', 'B'])]
print('rows drawn on an accuracy axis:', len(plotted), '| table rows:', int((d.panel == 'C').sum()),
      '| text-only rows (not plotted):', int((d.panel == 'text_only').sum()))

# ---

def dot_panel(ax, sub, split_key, title):
    # one row per (study, model); models from the same paper are joined by a grey line
    sub = sub.copy(); sub['value'] = sub['value'].astype(float)
    ylabels, pos, y = [], [], 0.0
    for st in list(dict.fromkeys(sub['study'])):
        rows = sub[sub.study == st]
        ys = []
        for _, r in rows.iterrows():
            baseline = r['role'].startswith('compact CNN')
            ax.scatter(r['value'], y, s=70, marker='o', zorder=3, linewidths=1.6,
                       facecolor='white', edgecolor=SPLIT_COLORS[split_key])
            if baseline:
                ax.scatter(r['value'], y, s=14, marker='o', zorder=4, color=SPLIT_COLORS[split_key])
            flag = '*' if r['row_status'] in ('flag_only', 'corrected') else ''
            ax.annotate(f"{r['value']:g}{flag}", (r['value'], y), xytext=(8, 0),
                        textcoords='offset points', va='center', fontsize=8.5)
            ylabels.append(f"{st}: {r['model']}"); pos.append(y); ys.append(y); y += 1
        if len(ys) > 1:
            ax.plot(rows['value'].tolist(), ys, color=COLORS['gray_300'], lw=1.2, zorder=1)
        y += 0.5
    ax.set_yticks(pos); ax.set_yticklabels(ylabels, fontsize=9)
    ax.axvline(25, color=COLORS['gray_500'], ls='--', lw=1)
    ax.text(25.6, pos[-1] + 0.5, 'chance (25%)', fontsize=8, color=COLORS['gray_500'], va='center')
    ax.set_ylim(pos[-1] + 0.9, -0.6)
    ax.set_xlim(20, 82); ax.set_xlabel('reported accuracy (%)', fontsize=10)
    ax.set_title(title, fontsize=10.5, color=SPLIT_COLORS[split_key])

fig = plt.figure(figsize=(12, 6.2))
gs = fig.add_gridspec(2, 2, height_ratios=[1, 0.85], hspace=0.5, wspace=0.85)
axA = fig.add_subplot(gs[0, 0]); axB = fig.add_subplot(gs[0, 1]); axC = fig.add_subplot(gs[1, :])
dot_panel(axA, d[d.panel == 'A'], 'cross-subject', 'BCI IV-2a, 4-class MI: cross-subject')
dot_panel(axB, d[d.panel == 'B'], 'unclear', 'BCI IV-2a, 4-class MI: split not stated')
axA.text(0.12, 0.30, 'AMEEGNet within-subject\naccuracy 81.17 not drawn\n(different split)', transform=axA.transAxes,
         ha='left', fontsize=8, color=COLORS['gray_700'])

# Panel c: table of other-paradigm cross-subject rows
axC.axis('off')
tab = d[d.panel == 'C'][['study', 'model', 'task', 'chance_level', 'population', 'modality', 'metric', 'value', 'notes']]
tab.columns = ['study', 'model', 'task', 'chance', 'population', 'modality', 'metric', 'value', 'note']
t = axC.table(cellText=tab.values, colLabels=tab.columns, loc='center', cellLoc='left', colLoc='left')
t.auto_set_font_size(False); t.set_fontsize(7.5); t.scale(1, 1.55)
t.auto_set_column_width(col=list(range(tab.shape[1])))
for (r_, c_), cell in t.get_celld().items():
    cell.set_edgecolor(COLORS['gray_300'])
    if r_ == 0:
        cell.set_text_props(weight='bold'); cell.set_facecolor(COLORS['gray_100'])
axC.set_title('Other paradigms, cross-subject (author-defined protocols): not placed on an accuracy axis',
              fontsize=10.5, color=SPLIT_COLORS['cross-subject'])
for ax, lab in [(axA, 'a'), (axB, 'b'), (axC, 'c')]:
    add_panel_label(ax, lab, x=0.0 if ax is axC else -0.62, y=1.12, fontsize=12)
fig.text(0.01, 0.03, 'Open circles: author-defined evaluation protocols. Filled centre: compact-CNN (EEGNet) baseline. '
         '* row flagged or split corrected (see caption).', fontsize=8, color=COLORS['gray_700'])

# ---

fig.savefig('../fig_sec4_eegnet_baseline_protocol_matching.png', dpi=300, bbox_inches='tight', facecolor='white', pad_inches=0.3)
fig
```
:::

:::{admonition} Evidence Conflict
:class: warning
**Do convolution–transformer hybrids beat compact CNNs?** On BCI IV-2a without augmentation, {cite:t}`Keutayeva2024compact` report that "EEGNet recorded the highest average accuracy of 69.14%" against a compact convolutional transformer (cross-subject; author-defined). {cite:t}`Ding2025eegb` report that their dense convolutional transformer improves on EEG-Conformer, "the next best performer", by 2.92% in accuracy on attention classification (cross-subject; author-defined). Both use subject-independent evaluation, but the datasets, tasks and baseline sets differ, and the second paper does not report an EEGNet comparison on the same split. The disagreement is about whether a hybrid advantage generalises beyond the authors' own task suite. Both results are single-study and unreplicated; the conflict is open.
:::

Efficiency is the axis on which compact designs most clearly improved. A 10.1K-parameter state-space drowsiness model reports 83.24% against 81.78% for an 819K-parameter variant (pooled; author-defined) {cite:p}`Siddhad2024drowzee`. A channel-adaptive seizure predictor reports 94.8% on CHB-MIT with 21.2K parameters (10-fold cross-validation, subject structure not stated; author-defined) {cite:p}`Lu2025slimseiz`. A 0.35M-parameter sleep stager is reported to give the best overall performance among its comparators while using fewer parameters than a 1.3M-parameter baseline {cite:p}`Hossain2026nanosleep`, and a 0.04M-parameter Mamba-2 workload classifier reaches 74.75% under 11-subject leave-one-subject-out evaluation (cross-subject; author-defined) {cite:p}`Kyprakis2026focus`. A compact channel-selection CNN keeps 75.84% four-class accuracy with 14 channels against 76.03% for the full montage (within-subject; author-defined) {cite:p}`Wang2024mi`. These results support a claim about cost, not accuracy. None of them tests a large and a small model under a shared protocol across laboratories, and the per-fold maximum used by the workload study is selected on the test fold.

Most later compact designs adapt the EEGNet template to one paradigm and report gains under the authors' own protocol. Adding a GRU branch to EEGNet raises driving-attention detection accuracy by 6.3 points over EEGNet and 12.8 points over a spectral SVM (split unclear; author-defined) {cite:p}`Wu2024driving`. S-EEGNet reports 77.9% motor-imagery accuracy, 2% above recent methods, and 79.5% at best (split unclear; author-defined) {cite:p}`Huang2020s`. Event-related-potential variants follow the same template, from an Inception-based decoder that improves command decoding over EEGNet and DeepConvNet in a cohort including people with motor disabilities to channel- and depth-attention, separable and octave-convolution networks {cite:p}`SantamariaVazquez2020eeg, Miao2023lmda, He2022separable, Jin2024mocnn`. Clinical variants for depression, Alzheimer's disease and seizures do the same {cite:p}`Wan2020hybrideegnet, Kachare2024steadynet, Thuwajit2022eegwavenet`. Their headline values come from author-defined protocols with unclear splits: 81.1% average accuracy for augmented-reality P300, 79.08% for three-class depression discrimination with markedly lower sensitivity than specificity, and 99.29% for Alzheimer's disease. The seizure network is comparable to baselines subject-dependently but better subject-independently. Nearly all of these are single-study.

Deployment and input choices bound what such variants can show. Cascade and parallel convolutional–recurrent networks reach near 98% on an offline movement-intention corpus but 93% over five intentions in a real-world BCI (cross-subject; author-defined) {cite:p}`Zhang2018cascade`. Holding the seizure task fixed, the input representation changes AUC as much as the network family does, with 2D raw-waveform images giving the best AUC of 0.993 (split unclear; author-defined) {cite:p}`Cho2020comparison`. An end-to-end CNN on single-channel raw EEG supports inter-subject attention decoding, again with input representation materially changing performance {cite:p}`Fahimi2019inter`. A multi-directional CNN–BiLSTM decodes six-direction reaching imagery at a grand-averaged correlation of 0.45 (split unclear; author-defined) {cite:p}`Jeong2020brain`, and a calibration-free framework is described on a 54-subject motor-imagery database {cite:p}`Kwon2020subject`. Adaptive fine-tuning on that kind of database raises subject-independent two-class accuracy to 84.19% (cross-subject; author-defined) [NR, NR, NR, NR, NR] {cite:p}`Zhang2021adaptive`. These reports connect the architectural question back to {ref}`sec-input-representations-preprocessing`: in these single-study reports, changing what enters the network moved performance about as much as changing the network.

The training-procedure dimension shows why such comparisons are fragile. A compact temporal convolutional network reaches 77.35% four-class accuracy on BCI IV-2a with fixed hyperparameters and 83.84% with per-subject hyperparameter search (within-subject; author-defined), a change as large as most of the architectural ablations discussed below {cite:p}`Ingolfsson2020eeg`. Under per-subject hyperparameter optimisation, six-word imagined-speech decoding still reached only 24.90% mean accuracy with EEGNet (within-subject; author-defined) {cite:p}`Cooney2020evaluation`. A benchmarking toolkit that standardises hyperparameter search and multi-seed evaluation reports large average gains over two existing decoding libraries {cite:p}`Borra2024speechbrain`. And a graph neural network (GNN) benchmark toolkit highlights that the choice between intra- and cross-subject splitting, and how the training-epoch count is selected per fold, can change reported accuracy {cite:p}`Zhang2023benchmark`. Hyperparameter optimisation was unreported in 124 of the 156 rows of the released data-items table {cite:p}`Roy2019deep`; the later literature shows that this omission can hide differences as large as the architectural ones being claimed.

(sec-04-recurrent-hybrid)=
## Recurrent and convolutional-recurrent hybrids

Recurrent layers survived the transition mainly as sequence-context modules on top of convolutional encoders. Sleep staging shows the lineage most clearly. A sequence-to-sequence CNN–BiRNN reports 84.26% overall accuracy and kappa 0.79 on single-channel EEG with released code (split unclear; author-defined) {cite:p}`Mousavi2019sleepeegnet`. A cascaded LSTM reports 86.7% across five stages (split unclear; author-defined) {cite:p}`Michielli2019cascaded`. SeqSleepNet reports a 3.4% absolute gain (pooled; author-defined) over an end-to-end attention-RNN baseline on MASS {cite:p}`Phan2019seqsleepnet`. A residual network with bidirectional LSTM adds sub-epoch context {cite:p}`Seo2020intra`. Later designs replaced or augmented recurrence with attention {cite:p}`Eldele2021attention, Phan2022sleeptransformer`, graph convolutions {cite:p}`Jia2020graphsleepnet, Jia2021multi` or state-space layers {cite:p}`Zhou2024bit`. A bilevel neural architecture search lands at 82.7%, 80.0% and 81.9% on Sleep-EDF-20, Sleep-EDF-78 and SHHS, in the same range as the hand-designed sequence models (split unclear; author-defined) {cite:p}`Kong2023eeg`. Each of these numbers is author-defined, most are split-unclear, and the datasets differ, so the sequence is a lineage of designs and not a ranking.

In seizure detection, hybrids carry the field's most striking headline numbers, and those numbers depend on protocol. A 1D CNN–LSTM reports 99.39% binary accuracy without stating its split (split unclear; author-defined) {cite:p}`Xu2020one`. A CNN–Bi-LSTM with feature fusion reports 100% on binary Bonn and New Delhi tasks and 98.43% on CHB-MIT (split unclear; author-defined) {cite:p}`Cao2025hybrid`. A CNN–GRU with attention reports 99.35% accuracy across 24 patients with per-case tenfold cross-validation (within-subject; author-defined) {cite:p}`Zhang2024scheme`, and a graph–GRU detector reports 97.35% (split unclear; author-defined) {cite:p}`Xu2024spatiotemporal`. Similar figures appear for residual BiLSTMs {cite:p}`Zhao2024residual`, path-signature attention BiLSTMs {cite:p}`Tang2024epileptic` and recurrent comparisons in which BiLSTM and GRU reach 0.983 and 0.984 (split unclear; author-defined) {cite:p}`Omar2023optimizing`. None of these is a cross-patient number, and all are of the size that segment-wise leakage produces {cite:p}`Brookshire2024data`, the inflation that surveys of cross-subject decoding warn about {cite:p}`Li2026crossa`.

Where patients are held out, the same architectural families fall well below the ceiling. Under inter-patient three-fold cross-validation, 1D-raw and 2D-convolutional networks reach weighted F1 of 0.611 and 0.599 on a clinical seizure corpus (cross-subject; author-defined) {cite:p}`Rivera2024evaluating`. A Mamba–BiLSTM predictor reaches AUC-ROC 0.7426 on CHB-MIT under strict patient-disjoint evaluation, in a paper that reports that over 96% of seizure-prediction papers use non-strict protocols (cross-subject; author-defined) {cite:p}`Chen2026clsp`. Within one study, spiking detectors reach 0.917–0.948 accuracy in within-patient streaming evaluation with patient-wise data separation, while a 1D-CNN trained on full-length recordings reports 99.3% (within-subject versus a different training condition; author-defined) {cite:p}`Mehrabi2026hybrid`. A dual-attention CNN–LSTM reports 95.18% and 77.65% on a single validation split but 92.42% and 67.24% under tenfold cross-validation on the same CHB-MIT and Bonn data {cite:p}`Huang2025eeg`. In each of these within-paper and within-dataset contrasts, the stricter protocol gives the lower number.

The emotion-recognition literature shows the same dependence with a sharper contrast. A multi-scale dynamic CNN with a gated transformer reports 99.66% on DEAP under five-fold cross-validation over 2-s segments (pooled; author-defined) {cite:p}`Cheng2024eeg`. Under a subject-independent split on the same dataset, every model in {cite:t}`Liu2024ertnet` sits near 50%. A CNN–BiLSTM evaluated under leakage-aware trial-level tenfold cross-validation, with all segments of a trial kept in one fold, still reports 97.2% valence and 98.1% arousal (within-subject; author-defined) {cite:p}`Hasan2026adaptive`. Removing segment overlap therefore does not bring DEAP numbers down to cross-subject levels, which is consistent with subject sharing across folds, not window overlap, keeping them high. The two reports use different models, so the attribution has not been tested within one study. Early recurrent emotion models were reported under intra-subject splits {cite:p}`Shen2020eeg`, under several protocols at once {cite:p}`Du2022efficient`, or as an LSTM advantage over an SVM on DEAP without a cross-subject arm {cite:p}`Xing2019sae`, so the gap was present from the start. Attention-based convolutional–recurrent emotion models {cite:p}`Tao2023eeg`, temporal convolutional networks with multi-anchor attentive fusion {cite:p}`Ding2024masa` and convolutional–recurrent models with temporal attention evaluated subject-independently {cite:p}`Zhang2019convolutional` all report beating the state of the art, each under its own protocol. One contrastive model reports 95.23% and 96.31% cross-subject accuracy for valence and arousal on DEAP [NR, NR, NR, NR, NR] {cite:p}`Dai2025contrastive`, far above the subject-independent values of {cite:t}`Liu2024ertnet` on the same dataset; that result is disputed.

:::{admonition} Evidence Conflict
:class: warning
**DEAP accuracy: 99.66% or about 50%?** {cite:t}`Cheng2024eeg` report "an accuracy of 99.66%" on DEAP for 2-s segments under five-fold cross-validation that pools epochs from the same subjects and trials (pooled; author-defined). {cite:t}`Liu2024ertnet` report "50.33%, 52.14%, 47.84%, 43.37%, and 49.71%" for their transformer, EEGNet, ShallowConvNet, DeepConvNet and a CNN-BiLSTM on the same dataset under a subject-independent split (cross-subject; author-defined). The two numbers differ by a factor of two on identical data, and the subject-independent result also reverses the architecture ranking: the compact CNN is not beaten by the transformer. This conflict is resolved by method: the pooled number does not measure generalisation to new people. The subject-independent report is disputed, and the pooled report is single-study and unreplicated.
:::

:::{margin} Provenance
**Source:** "On the DEAP dataset, the average accuracies of ERTNet, EEGNet, ShallowConvNet, DeepConvNet, and CNN-BiLSTM are 50.33%, 52.14%, 47.84%, 43.37%, and 49.71%, respectively." {cite:p}`Liu2024ertnet` (main text)
**Replication:** disputed
:::

(sec-04-transformers)=
## Attention and transformers

Transformers entered EEG decoding as attention stages attached to convolutional front ends, and most remain hybrids. Ablations disagree about which attention axis matters. In one spatial–temporal transformer, removing the temporal attention stage costs 35.93% of mean accuracy {cite:p}`Song2021transformer`. A later design argues that channel-decentralised attention is the wrong inductive bias for medical time series and reports a centralised-attention model 10.3% more accurate than Medformer with 33% of its memory {cite:p}`Yu2026decentralized`. Both are single-study results under author-defined protocols on different data, so the disagreement over where attention should act remains open. Positional encoding, an often-ignored design choice, gives no consistent winner when only that module is swapped inside a transformer foundation model with training and hyperparameters held fixed [R, NR, R, NR, NR] {cite:p}`Yuce2026benchmarking`. In a parallel controlled comparison, a frozen pretrained time-series encoder does not beat a linear temporal projection on motor imagery [R, R, R, NR, NR] {cite:p}`Yuce2026temporal`.

The transformer gains that are reported tend to be small, and they shrink further under ablation. A review of transformer architectures cites improvements of 0.96% to 1.91% over existing methods in one surveyed study (protocol not stated in the review), and separately reviews data augmentation and transfer learning as potential solutions to the challenges of applying transformers to EEG [NR, NR, NR, NR, NR] {cite:p}`Vafaei2025transformers`. A spatial–temporal transformer reports 83.31%, 74.44% and 64.22% on two-, three- and four-class cross-individual motor imagery, which the authors describe as 0.88%, 2.11% and 1.06% above other models (cross-individual; author-defined) {cite:p}`Xie2022transformer`. A multiscale convolutional transformer with attention over spatial, spectral and temporal domains reports 0.62, 0.70 and 0.72 accuracy on a private dataset, BCI IV-2a and an external dataset (split unclear; author-defined) {cite:p}`Ahn2023multiscale`. An optimised cross-subject transformer reports 63.56% on a public motor-imagery dataset (cross-subject; author-defined) {cite:p}`Tan2023transformer`. Inside one multi-scale convolutional transformer, removing the transformer encoder costs 3.30% on BCI IV-2a (p = 0.055) and 2.38% on IV-2b, while removing data augmentation costs 9.57% on IV-2a (within-subject; author-defined) {cite:p}`Zhao2025multi`. The architectural contribution in that paper is smaller than the augmentation contribution, and the 2a difference does not reach significance.

:::{margin} Provenance
**Source:** "Removing the Transformer module resulted in a 3.30% decrease in average accuracy on the BCI IV-2a dataset ( p = 0.055)…" {cite:p}`Zhao2025multi` (main text)
**Replication:** single study, unreplicated
:::

Split protocol moves transformer numbers further than any block does. An attention-based temporal convolutional network reports 85.38% subject-dependent and 70.97% subject-independent accuracy on BCI IV-2a (within-subject and cross-subject arms; author-defined) {cite:p}`Altaheri2023physics`. A transformer–CNN emotion model reports 96.67% on SEED (within-subject; author-defined) and leaves cross-subject recognition to future work {cite:p}`Yao2024emotion`. A hybrid transformer framework for major depressive disorder reports 99.92% accuracy on a clinical dataset (split unclear; author-defined) {cite:p}`De2024slitranet`, while a dual-input convolution–transformer reports 83.28% for Alzheimer's disease versus controls (cross-subject, leave-one-subject-out; author-defined) {cite:p}`Miltiadous2023dice`. A mixed-attention convolution–transformer gives about an 8% gain over compact CNN baselines in nine-class cross-subject emotion recognition on THU-EP and reports higher accuracy and F1 than existing methods in most settings on DEAP (cross-subject; author-defined) {cite:p}`Si2024temporal`. These numbers come from different tasks and protocols and are not comparable with one another; what they share is that the largest values come with the weakest splits.

:::{admonition} Evidence Conflict
:class: warning
**MOABB ranking versus a convolutional-transformer state of the art.** In the largest reproducibility benchmark of BCI pipelines, {cite:t}`Chevallier2024largest` report that "TS+EL consistently outperforms other pipelines", a Riemannian tangent-space pipeline, with deep networks not dominating the ranking (within-session headline comparison; MOABB). {cite:t}`Song2023eeg` present a compact convolutional transformer that reports state-of-the-art accuracy against deep baselines under its own protocol (author-defined). The two statements concern different quantities: one is a harness ranking that includes classical pipelines, the other an author-defined comparison against deep baselines only. The MOABB ranking has been reproduced, but the benchmark states that its deep-learning hyperparameters were not tuned per dataset; the convolutional-transformer claim is an author-defined report. The conflict is open until the transformer is ranked inside the same harness; {ref}`sec-datasets-benchmarks-evaluation` treats the MOABB ranking in detail.
:::

:::{margin} Provenance
**Source:** "Secondly, the TS+LR and TS+EL Riemannian pipelines exhibit comparable AUC scores, yet TS+EL consistently outperforms other pipelines…" {cite:p}`Chevallier2024largest` (main text)
**Replication:** replicated
:::

Exhaustive classical benchmarks are consistent with the MOABB ranking under its tuning budget. A within-session MOABB study finds the best pipeline family dataset-dependent and classical: tangent-space covariance features reach 0.712 ± 0.140 on one dataset, while CSP leads on another at 0.832 ± 0.121 (within-subject; MOABB) {cite:p}`Vasques2026subject`. A benchmark of more than 340,000 algorithmic configurations finds covariance tangent-space projection and CSP with the highest average accuracies, and the best method dependent on dataset and participant {cite:p}`Barbaste2025rethinking`. That ranking is contested. A toolkit that adds full-pipeline hyperparameter search and multi-seed training reports average accuracy improvements of 14.9% and 25.2% over the deep pipelines of MOABB and braindecode {cite:p}`Borra2024speechbrain`. Because the MOABB benchmark did not tune its deep-learning hyperparameters per dataset, the classical lead may be partly a tuning-budget difference, although the toolkit's evaluation protocol is not directly comparable with the MOABB ranking. A separate MOABB-style benchmark finds statistically significant CNN–Riemannian differences in only four of 30 comparisons {cite:p}`Eder2024benchmarking`, a disagreement with {cite:t}`Chevallier2024largest` treated in {ref}`sec-reproducibility-reporting`. A 54-subject within-study comparison, by contrast, finds a CNN on raw EEG ahead of CSP+LDA for every subject {cite:p}`Tibrewal2022classification`, and {ref}`sec-brain-computer-interfaces` sets it against the benchmark result. Whether classical pipelines still lead once deep networks receive the same tuning budget is unresolved. Artefact rejection gives no uniform gain either: below a balanced accuracy of 0.6, two rejection methods help about 57% of subject-level evaluations, while above it every method helps fewer than 20% (cross-session and cross-subject; MOABB) {cite:p}`Hajhassani2026eeg`. Deep architectures that claim state-of-the-art motor-imagery decoding, including filter-bank multi-scale CNNs {cite:p}`Liu2023fbmsnet`, inception-style networks {cite:p}`Zhang2021eeg, Salami2022eeg` and attention-based convolutional networks {cite:p}`Ma2024attention`, report their numbers under author-defined hold-out or unclear splits. None of these reports places the model inside the MOABB harness, so the reported gains are not comparable with the Riemannian rankings. {ref}`sec-brain-computer-interfaces` returns to the BCI IV-2a numbers by protocol.

(sec-04-graph)=
## Graph neural networks

Graph networks brought one genuinely new inductive bias: an electrode graph whose adjacency is learned during training instead of fixed. The dynamical graph CNN established that line {cite:p}`Song2020eeg`, and later models extend it with sparsity constraints {cite:p}`Zhang2023sparsedgcnn`, pyramidal long-range edges {cite:p}`Jin2024pgcn`, multi-scale adaptive adjacency {cite:p}`Lu2024mast` and learned inter-channel graphs for sleep staging {cite:p}`Jia2020graphsleepnet`. Some controlled comparisons support the bias. A shallow graph convolutional network over a distance- and coherence-weighted electrode graph reaches AUC 0.90 for patient-versus-healthy classification against 0.71 for a fully connected network on the same features (split unclear; author-defined) {cite:p}`Wagh2020eeg`. In an empirical comparison of eight functional-connectivity estimators, the best GNN reaches 0.984 AUC and 92% accuracy against 0.924 AUC and 84.7% for the best CNN baseline, but no connectivity measure is consistently best (split unclear; author-defined) {cite:p}`Klepl2022eeg`. A brain-age benchmark makes a broader point that does not test graph networks as such: across four cohorts, spatially aware representations, graph-based or not, gave the best classical and deep pipelines {cite:p}`Engemann2022reusable`.

The supporting ablations are within-paper and modest. Removing the graph module from a graph-attention mixture-of-experts CNN–GRU lowers test AUC by nearly 7% under a leave-group-of-subjects-out protocol (cross-subject; author-defined) {cite:p}`Chen2025gcmcg`. Adding a learnable-adjacency GCN to a CNN–Mamba–BiLSTM seizure model adds 0.0726 AUC on CHB-MIT and 0.0092 on SIENA under leave-one-patient-out evaluation, bringing the full model to 0.8152 and 0.7104 (cross-subject; author-defined) {cite:p}`Chen2026cg`. In a dual-attention emotion model reported at 99.42% on SEED, ablations attribute only a few points to the GCN block (within-subject; author-defined) {cite:p}`Chen2024eeg`. A survey of graph-network EEG classification notes that most GNN pipelines train their node-feature processing end-to-end, with pretrained feature extractors the exception {cite:p}`Klepl2024graph`. All four reports are single-study, so the size of the graph contribution under a shared protocol is not established. Self-supervised graph models show the same small margins: a graph-based multi-task self-supervised model outperforms a regularised graph network by 1.22% on SEED and only matches it on SEED-IV [NR, NR, R, NR, R] {cite:p}`Li2023gmss`. A node-holistic graph network with exact-fit attention loses accuracy when moved from within-subject to cross-subject fatigue evaluation {cite:p}`Xu2025exact`.

As with other families, the split determines the headline. A brain-topology-informed graph system reports 97.44% (SEED) and 89.55% (SEED-IV) in subject-dependent experiments but 92.72% and 82.03% in subject-independent ones (author-defined) {cite:p}`Li2025efficient`. A self-organised graph network reports 86.81% on SEED and 75.27% on SEED-IV (cross-subject; author-defined) {cite:p}`Li2021cross`, and a self-constructing spatio-temporal GNN reports 85.90% and 76.37% (cross-subject; author-defined) {cite:p}`Pan2024st`. A linear graph convolution network with focal loss reports 99.30% seizure-detection accuracy on CHB-MIT without stating a patient-disjoint split (split unclear; author-defined) {cite:p}`Zhao2021eeg`; that result is contested by the patient-wise CHB-MIT numbers of {cite:t}`Mehrabi2026hybrid`. A graph convolutional network for motor imagery reports the highest averaged accuracy against existing studies on PhysioNet and High Gamma {cite:p}`Hou2024gcns`. In an emotion-recognition GCN with modelled connectivity uncertainty, graph mixup adds only a fraction of a point over the original data {cite:p}`Gao2024graph`. Graph models for driver fatigue {cite:p}`Ardabili2024novel`, motor imagery {cite:p}`Tan2024efficient`, cross-subject emotion with domain disentanglement {cite:p}`Chen2024gddn, Ding2025emt` and seizure prediction {cite:p}`Li2022spatio` add further author-defined results. An emotion GNN evaluated under trial-wise splits inherited from prior protocols, in which early trials of each session train and later trials test within the same subjects {cite:p}`Feng2025adaptive`, illustrates how inherited protocols propagate within-subject numbers.

(sec-04-state-space)=
## State-space models

State-space models are the newest family in the corpus and the one whose case rests most on efficiency. A bidirectional state-space model with a mixture of experts outperforms non-state-space baselines on most of eight datasets spanning four tasks {cite:p}`Gui2024eegmamba`. MI-Mamba reports 80.59% on four-class BCI IV-2a and 84.42% on two-class IV-2b while reducing parameter count by nearly six times relative to earlier models (split unclear; author-defined) {cite:p}`Guo2025mi`. A spatial–temporal Mamba network reports 82.37% on BCI IV-2a, against 78.55% for EEGNet and 47.61% for ShallowConvNet in the same table (within-subject; author-defined) {cite:p}`Yang2024spatial`. A bidirectional Mamba sleep stager reports 85.18% on Sleep-EDF-20 (split unclear; author-defined) {cite:p}`Zhou2024bit`, and a Mamba–dynamic-graph seizure model reports AUROC 0.931 on the TUH Seizure corpus (TUSZ) while cutting training time tenfold (split unclear; author-defined) {cite:p}`Li2024novel`. A dementia classifier built on state-space layers peaks at 91.0% at 2-s segments and reaches 87.5% against 55.6% for EEGNet at 4-s segments (split unclear; author-defined) {cite:p}`Tran2024eeg`, and a deep-autoencoder front end with a hybrid Mamba classifier reports 99% accuracy (split unclear; author-defined) {cite:p}`Senturk2025advanced`.

The efficiency claims are specific and checkable. A 4.6M-parameter Mamba model reports 377× fewer FLOPS than LaBraM and 12× longer sequences before memory limits [NR, NR, R, NR, R] {cite:p}`Broustail2026lumamba`. A Mamba foundation model for parcellated MEG pre-trains in 22 GPU-hours against 400 for a transformer on the same dataset while modelling a 4-s instead of a 0.32-s context [R, R, R, NR, R] {cite:p}`Gohil2026meg`; that result is MEG, not EEG. A state-space EEG foundation model trained on over 21,000 hours reports 81.82% balanced accuracy and 0.8921 AUROC on TUAB, with a 7.8M-parameter variant for constrained devices (split unclear; author-defined) [NR, NR, NR, NR, NR] {cite:p}`Tegon2025femba`. Its successor raises TUAB AUROC from 0.863 to 0.893 with low-pass pre-training and compresses weights to 2 bits with quantisation-aware training (split unclear; author-defined) [NR, NR, NR, NR, R] {cite:p}`Tegon2026femba`. State-space layers also appear in EEG spatial super-resolution {cite:p}`Zhang2024maser, Lomoio2026bidirectional`, long-context seizure monitoring with channel-resolved memory {cite:p}`Wang2026neurduo` and speech-envelope reconstruction, where Mamba combined with attention outperforms either alone {cite:p}`Fan2025state`.

Accuracy advantages under subject-disjoint protocols are much thinner. A bidirectional Mamba model for Parkinson's disease reaches 71.4% on UNM under subject-independent five-fold cross-validation, 0.08 points behind a patch transformer and ahead of a TCN at 70.8% (cross-subject; author-defined) {cite:p}`Zulfiqar2026mambapd`. The paper reports the difference as not statistically distinguishable and notes that its checkpoints were selected on the held-out fold. A multi-scale inverted Mamba for emotion reports large margins in session-wise comparisons, while its authors report suboptimal cross-subject and cross-session performance {cite:p}`Zhou2025mimamba`. A CNN–Mamba hybrid reports 99% accuracy and an AUC of .97 on CHB-MIT under a stratified random 80/20 split (pooled; author-defined) {cite:p}`Khan2026convmambanet`. The same dataset gives AUC 0.8152 under leave-one-patient-out evaluation in {cite:t}`Chen2026cg`. That pair is resolved by method: the pooled number measures windows from patients already seen in training. Graph state-space models carry a parallel debate about pretraining, taken up below.

(sec-04-other-families)=
## Spiking, denoising and multimodal designs

Several smaller families target constraints other than accuracy. Spiking networks are motivated by energy cost. A spiking transformer with a wavelet front end reports 76.51% arousal and 77.10% valence accuracy on DEAP (split unclear; author-defined) {cite:p}`Yuan2025spiking`. A spiking network with adaptive graph convolution and spike-based LSTM is reported to outperform state-of-the-art classifiers on emotion and motor imagery {cite:p}`Gong2023spiking`. Spiking seizure detectors keep 0.917–0.948 accuracy under patient-wise evaluation {cite:p}`Mehrabi2026hybrid`. Denoising networks gained a shared benchmark dataset of clean and artefact segments {cite:p}`Zhang2021eegdenoisenet`. An attention-augmented CNN–LSTM artefact-removal network reports gains of 2.45% in SNR over a prior model (author-defined) {cite:p}`Jiang2025novel`. A channel-width sweep shows the risk of optimising reconstruction alone: the best denoised CSP+LDA accuracy is 0.547 against 0.612 for the noisy baseline across nine subjects (within-subject; named benchmark) {cite:p}`Bindra2026much`. Device choice also matters: a research-grade headset gave more stable signals and more consistent neurometrics than consumer devices on the same tasks {cite:p}`Vincenzo2025lab`.

Multimodal and cross-signal designs report accuracy under protocols that are rarely comparable with EEG-only work. A cross-attention network for subject-independent stress detection reports the highest accuracy in its comparison, with ablations crediting both its modules {cite:p}`Hyung2025deepattnet`. A dual-branch network reports 95.08% two-class SSMAEP decoding at 5-s windows (split unclear; author-defined) {cite:p}`Zhang2025dual`, and a bimodal motion–colour paradigm reaches 83.81% in one stimulus configuration (within-subject; author-defined) {cite:p}`Liu2025improvement`. Cross-subject reconstruction of intracranial signals from scalp EEG uses a short calibration segment from each new patient {cite:p}`Pham2026cross`. A multi-scale vision transformer for motor imagery reports state-of-the-art results under subject-dependent and subject-independent protocols on three datasets {cite:p}`Liu2024msvtnet`. Fatigue, Alzheimer's and seizure models report 97.37% under a within-subject split {cite:p}`Gao2019eeg`, 96.52% under stratified five-fold cross-validation with subject segmentation (split unclear; author-defined) {cite:p}`Khosravi2024fusing`, and AUC-ROC .957 with 80% sensitivity and 13.63 false alarms per 24 h (split unclear; author-defined) {cite:p}`Tang2021seizure`. Each of these is single-study, and none is evaluated under a community harness.

(sec-04-gain-vs-protocol)=
## Architecture gains against training and protocol gains

The most direct test of the section's thesis uses differences measured inside a single paper, where dataset, preprocessing and code are held fixed. {numref}`fig-sec4-architecture-gain-vs-protocol-gain` assembles the available pairs without averaging them across papers. Architectural ablations sit in panel (a). Removing the transformer and temporal-convolution stages from a motor-imagery model leaves a CNN-only baseline at 80.14% against 84.79% for the full model on BCI IV-2a (within-subject; author-defined) {cite:p}`Altaheri2025temporal`. Adding a multi-scale fusion module raises DEAP affect accuracy from 81.10% to 91.27% under trial-grouped subject-dependent cross-validation (within-subject; author-defined) {cite:p}`Guan2026multi`. In an eight-class hybrid paradigm, replacing fixed wavelets with learnable convolutions lowers accuracy to 63.15% and participant-specific training alone lowers it to 47.38%, against 71.00% for the full model (within-subject; author-defined) {cite:p}`Choi2026unified`.

Panel (b) holds gains that have no before-and-after pair. The same brain-informed mixing augmentation raises the accuracy of ShallowConvNet, DeepConvNet, EEGNet and a transformer by 21.39%, 18.44%, 11.06% and 11.62% (within-subject; author-defined) {cite:p}`Yue2025augmenting`. Augmentation gains are themselves conditional: a benchmark across four datasets, five classifiers and seven sample sizes finds augmentation effective mainly for sample sizes of 30 and below, where it significantly improves 70% of analyses and significantly impairs 4% {cite:p}`Williams2025eeg`; {ref}`sec-input-representations-preprocessing` treats that disagreement in full. A group depth-wise convolutional SSVEP network reports gains of 1.96% to 18.2% over external comparison baselines {cite:p}`Wan2023gdnet`; that is a gap to other published models, not an ablation, and neither paper states whether its gains are absolute or relative. Two further reports point the same way. An InceptionTime-based motor-imagery network credits its augmentation scheme with at least 3% of its gain {cite:p}`Zhang2021eeg`. In the multi-scale convolutional transformer discussed above, removing augmentation costs nearly three times what removing the transformer costs {cite:p}`Zhao2025multi`.

Panel (c) holds the same model under different evaluation protocols. A graph convolutional auditory-attention decoder falls from 92.2% to 75.1% on KUL, from 83.2% to 57.1% on DTU and from 62.6% to 55.6% on AVGC when the 1-s evaluation moves from cross-trial to cross-subject (within-subject versus cross-subject arms; author-defined) {cite:p}`Dai2026gcanet`. The dual-attention CNN–LSTM described above loses accuracy on both CHB-MIT and Bonn when its single split is replaced by tenfold cross-validation {cite:p}`Huang2025eeg`. A stimulus-driven attention decoder, by contrast, gives 68.4%, 68.2% and 68.3% balanced accuracy under three cross-validation schemes (within-subject; author-defined) {cite:p}`Yan2026high`. Protocol sensitivity is therefore large where a trial- or subject-identity shortcut exists, and small in the one paper whose schemes do not differ in that shortcut {cite:p}`Yan2026high`.

:::{margin} Provenance
**Source:** "With a 1-second decision window, GCANet achieves average accuracies of 92.2%, 83.2% and 62.6% in cross-trial settings, and 75.1%, 57.1% and 55.6% in cross-subject settings." {cite:p}`Dai2026gcanet` (abstract)
**Replication:** single study, unreplicated
:::

Read together, the panels support a narrower claim than the one usually made about architectures. On medians, the two within-paper architectural-block gains (median 7.41 points) are smaller than the four augmentation gains reported in one paper (median 15.03 points) and smaller than the four within-paper split-protocol gaps (median 12.05 points). The ordering does not hold row by row: the fusion-module gain of 10.17 points exceeds two of the four split gaps {cite:p}`Guan2026multi, Yan2026high, Dai2026gcanet`. The training-schedule and preprocessing rows cannot be added to the comparison, because a preprocessing study reports maxima of up to 0.92 on KUL without a full-model reference {cite:p}`Pallenberg2026scattering` and only one paper ablates its training schedule {cite:p}`Choi2026unified`. With two architectural pairs, one augmentation paper and four protocol gaps, the medians describe these papers and not the field. They nonetheless point in the same direction as the larger-scale protocol evidence that follows.

Not every ablation is small, and the exceptions are instructive. A hyperbolic attention model attributes most of its accuracy to Lorentz geometry and subject-specific low-rank adapters: removing them costs 19.75% and 12.11% relative accuracy from a 71.53% full model (cross-subject; author-defined) {cite:p}`Bdeir2026latte`. Hyperbolic embeddings with latent-space moment alignment lose at least 12.3% without the alignment step (cross-subject; MOABB) {cite:p}`Li2026heegnet`. Both models build subject-specific adaptation or latent alignment into the network, which ties these gains to the cross-subject problem itself; the Lorentz-geometry ablation is the one generic component with a large reported effect, and it is single-study. The convolutional transformer and the TCN head of {cite:t}`Altaheri2025temporal` and the fusion module of {cite:t}`Guan2026multi` are the generic case. Their gains (4.65 and 10.17 points) are smaller than the subject-specific adaptation and alignment effects above, but not uniformly smaller than the other ablations in panel (a).

:::{figure} ../figures/fig_sec4_architecture_gain_vs_protocol_gain.png
:name: fig-sec4-architecture-gain-vs-protocol-gain
:width: 100%
**Architecture effects against protocol effects.** (a) Before-and-after accuracy for within-paper architectural ablations under within-subject protocols {cite:p}`Altaheri2025temporal, Choi2026unified, Guan2026multi`; Choi and Yeom contribute two ablations against one full model. (b) Reported gains without a before-and-after pair: one augmentation applied to four architectures {cite:p}`Yue2025augmenting` and a range of gains over external baselines {cite:p}`Wan2023gdnet`. (c) The same model under two or three evaluation protocols {cite:p}`Huang2025eeg, Dai2026gcanet, Yan2026high`; open markers are the first arm (ablated model or looser split), filled markers the second. Colour gives the split protocol of each arm. Three rows are not drawn because they report maxima or between-paper contrasts {cite:p}`Pallenberg2026scattering, Zulfiqar2026mambapd, Patel2025stimulus`, and one further candidate row was excluded because its source could not be verified. All protocols are author-defined; no value is pooled across papers. Entries are within-paper effects of different causes (ablation: Altaheri, Choi, Guan; augmentation: Yue; external-baseline gap: Wan; preprocessing: Pallenberg; evaluation protocol: Huang, Yan, Dai, Zulfiqar, Patel). They are not comparable across papers and are not averaged, and setting panel (a) beside panel (c) illustrates the two kinds of effect without ranking protocol effects above architecture effects. The Yue gains are from its dataset I, and the two Huang arms differ in resampling scheme (a single 90/10 split against 10-fold CV), not in subject disjointness. Pallenberg ('up to 0.92') and Patel ('up to 100%', best channel) are maxima, not effects. Zulfiqar's contrast is against other papers' epoch-split results. Chance levels range from 2.5% (40-target SSVEP) to 50% (binary tasks). Yan reports balanced accuracy. Yue and Wan gains may be relative rather than percentage points.
:::

:::{dropdown} 📓 Figure code
```python
import sys; sys.path.insert(0, '.')  # shared_style.py sits next to this notebook
import pandas as pd
import matplotlib.pyplot as plt
from shared_style import COLORS, SPLIT_COLORS, apply_style, add_panel_label
apply_style()
DATA = '../data/fig_sec4_architecture_gain_vs_protocol_gain_data.csv'
g = pd.read_csv(DATA)
print('rows total:', len(g))
print(g.groupby(['panel', 'row_status']).size())
print('table-note rows (not drawn):')
print(g[g.panel == 'table_note'][['study', 'contrast']].to_string(index=False))

# ---

SHORT = {
    'CNN-only baseline vs full TCFormer': 'CNN-only vs full model',
    'learnable convolutions replace fixed wavelet': 'learnable convolutions (ablated) vs full',
    'participant-specific training only (no two-stage schedule)': 'no two-stage schedule (ablated) vs full',
    'without vs with multi-scale fusion module': 'without vs with fusion module',
    'single 90/10 split vs 10-fold CV': 'resampling scheme: single 90/10 split vs 10-fold CV',
    'cross-trial vs cross-subject (1-s window)': 'cross-trial vs cross-subject, 1-s window',
    'random / mirror-constrained / pairing-type held-out split': 'three trial-level CV schemes',
}

def fv(x):
    return f'{float(x):g}'

def dumbbells(ax, sub, title, xlabel, xlim, label_fmt):
    for i, (_, r) in enumerate(sub.iterrows()):
        arms = [(r['arm_a'], float(r['value_a']), r['split_arm_a']), (r['arm_b'], float(r['value_b']), r['split_arm_b'])]
        if isinstance(r.get('arm_c'), str) and r['arm_c']:
            arms.append((r['arm_c'], float(r['value_c']), r['split_arm_a']))
        xs = [a[1] for a in arms]
        ax.plot(xs, [i] * len(xs), color=COLORS['gray_300'], lw=1.5, zorder=1)
        for j, (name, v, sp) in enumerate(arms):
            key = 'unclear' if sp == 'unclear' else sp
            ax.scatter(v, i, s=60, zorder=3, facecolor='white' if j == 0 else SPLIT_COLORS[key],
                       edgecolor=SPLIT_COLORS[key], linewidths=1.6, marker='o')
        ax.annotate(label_fmt(r), (max(xs), i), xytext=(7, 0), textcoords='offset points', va='center', fontsize=8)
    ax.set_yticks(range(len(sub)))
    ax.set_yticklabels([f"{r['study']}, {r['dataset'] if isinstance(r['dataset'], str) else ''}\n{SHORT.get(r['contrast'], '')}" for _, r in sub.iterrows()], fontsize=8.5)
    ax.set_ylim(len(sub) - 0.5, -0.6)
    ax.set_xlim(*xlim); ax.set_xlabel(xlabel, fontsize=10)
    ax.set_title(title, fontsize=10.5)

fig = plt.figure(figsize=(12.5, 8.6))
gs = fig.add_gridspec(2, 2, width_ratios=[1, 1], height_ratios=[1, 1.15], hspace=0.5, wspace=1.05)
axA = fig.add_subplot(gs[0, 0]); axB = fig.add_subplot(gs[0, 1]); axC = fig.add_subplot(gs[1, :])

A = g[g.panel == 'A'].reset_index(drop=True)
dumbbells(axA, A, 'Architectural ablations (within-subject)', 'reported accuracy (%)', (40, 100),
          lambda r: f"{fv(r['value_a'])} vs {fv(r['value_b'])}\nchance {r['chance_level']}")

Bd = g[g.panel == 'A_delta'].reset_index(drop=True)
for i, (_, r) in enumerate(Bd.iterrows()):
    if '-' in str(r['value_b']):
        lo, hi = [float(x) for x in str(r['value_b']).split('-')]
        axB.plot([lo, hi], [i, i], color=SPLIT_COLORS['within-subject'], lw=3, solid_capstyle='butt')
        axB.annotate(f"{lo:g} to {hi:g} (range)", (hi, i), xytext=(6, 0), textcoords='offset points', va='center', fontsize=8)
    else:
        v = float(r['value_b'])
        axB.barh(i, v, color='white', edgecolor=SPLIT_COLORS['within-subject'], hatch='//', height=0.6)
        axB.annotate(f"+{v:g}", (v, i), xytext=(5, 0), textcoords='offset points', va='center', fontsize=8)
axB.set_yticks(range(len(Bd)))
axB.set_yticklabels([f"{r['study']}{', ' + r['dataset'] if isinstance(r['dataset'], str) and r['dataset'] and r['study'].startswith('Yue') else ''}: {r['contrast'].replace('augmentation applied to ', 'aug. on ')}"
                     .replace('GDNet-EEG vs comparison baselines (range)', 'vs external baselines') for _, r in Bd.iterrows()], fontsize=8.5)
axB.set_ylim(len(Bd) - 0.4, -0.6); axB.set_xlim(0, 30)
axB.set_xlabel('reported gain (unit as stated; may be relative)', fontsize=10)
axB.set_title('Augmentation and external-baseline gains\n(no before/after pair; within-subject)', fontsize=10.5)

C = g[g.panel.isin(['B', 'B3'])].reset_index(drop=True)
def lab_c(r):
    if isinstance(r.get('arm_c'), str) and r['arm_c']:
        return f"random {fv(r['value_a'])} / mirror-constrained {fv(r['value_b'])} / pairing-type held-out {fv(r['value_c'])} (balanced accuracy)"
    return f"{r['arm_a']} {fv(r['value_a'])} -> {r['arm_b']} {fv(r['value_b'])}"
dumbbells(axC, C, 'Same model, different evaluation protocol', 'reported accuracy (%) [Yan et al.: balanced accuracy]', (40, 100), lab_c)

for ax, lab, x in [(axA, 'a', -0.55), (axB, 'b', -0.85), (axC, 'c', -0.2)]:
    add_panel_label(ax, lab, x=x, y=1.1, fontsize=12)
from matplotlib.lines import Line2D
handles = [Line2D([], [], marker='o', ls='', markerfacecolor='white', markeredgecolor=COLORS['gray_700'], label='first arm (reference / ablated / looser split; Huang: single split)'),
           Line2D([], [], marker='o', ls='', color=COLORS['gray_700'], label='second arm (full model / stricter split; Huang: 10-fold CV)')]
handles += [Line2D([], [], marker='o', ls='', color=SPLIT_COLORS[k], label=f'split: {k}') for k in ['within-subject', 'cross-subject', 'unclear']]
fig.legend(handles=handles, loc='lower center', ncol=3, fontsize=8.5, frameon=False, bbox_to_anchor=(0.5, -0.02))

# ---

fig.savefig('../fig_sec4_architecture_gain_vs_protocol_gain.png', dpi=300, bbox_inches='tight', facecolor='white', pad_inches=0.3)
fig
```
:::

Larger-scale evidence shows that the split protocol can move the reported number by more than most within-paper architectural ablations do, although the size of the effect depends on dataset and pipeline. An eleven-layer CNN reports 98.07% under non-subject-based testing but 81.26% under subject-based testing on the same schizophrenia data (pooled versus cross-subject; author-defined) {cite:p}`Oh2019deep`, a result that has been replicated. A cross-subject survey relays reports of drops from above 95% to about 60% on unseen subjects and of a standard CNN that identifies subjects at 62.6% on a 40-subject task where chance is 2.5% (secondary; author-defined protocols) {cite:p}`Li2026crossa`. Segment-wise splits inflate deep-network accuracy to near-perfect levels, while subject-wise holdout on the same data drops to chance in one dataset {cite:p}`Brookshire2024data`. The inflation is not uniform across pipelines: on a paediatric ADHD dataset of 121 children, end-to-end convolutional networks lose less than 3 percentage points to leakage while hand-crafted spectral features lose more than 24 {cite:p}`Geethapriya2026subject`, a disagreement over magnitude that {ref}`sec-reproducibility-reporting` treats in full. In a review of dementia studies, each step toward weaker validation was associated with an increase of about 7–10 percentage points in reported accuracy, explaining more than half of the variance (across author-defined protocols) {cite:p}`Miltiadous2026ahepa`. A deep CNN for depression is reported to achieve high accuracy and AUC under a record-wise data split {cite:p}`Seal2021deprnet`, the kind of split these studies identify as inflationary. A CNN–LSTM–attention stress classifier reports 81.25% validation accuracy and 0.68 AUC under an 80:20 split that is not subject-disjoint, while training accuracy exceeds 95% (pooled; author-defined) {cite:p}`Mynoddin2025deep`. Intra-subject AUC above 97% falls to 66–70% across subjects in one benchmark task (author-defined) {cite:p}`Li2026l`, and patient-specific seizure accuracies of 98.77% and 93.61% become 93.78% and 91.37% cross-patient (author-defined) {cite:p}`Zhu2024novel`.

:::{margin} Provenance
**Source:** "The proposed model generated classification accuracies of 98.07% and 81.26% for non-subject based testing and subject based testing, respectively." {cite:p}`Oh2019deep` (abstract)
**Replication:** replicated
:::

Cross-dataset transfer opens a second gap. A pretrained image CNN reports 86.56% cross-subject accuracy on two-class SEED but 58.10% when the SEED-trained model is applied to DEAP [NR, NR, NR, NR, NR] {cite:p}`Cimtay2020investigating`. A hybrid drowsiness network reports 98.87% on one public dataset and 82.73% on SEED-VIG (split unclear; author-defined) {cite:p}`Alghanim2024hybrid`. A multiscale convolutional prototype network for Parkinson's disease reports 92.5% under leave-one-subject-out evaluation within a dataset and 90.2% across datasets with a calibration strategy (cross-subject and cross-dataset; author-defined) {cite:p}`Qiu2024novel`. Where a leakage-audited benchmark is run across 13 implementations, no method is significantly above chance for five-vowel decoding: the best mean balanced accuracy is 21.474% against 20% chance (cross-subject; author-defined) {cite:p}`Li2026leakage`. One speech-decoding paper relays a prior report of lower accuracies when more classes are decoded with classical classifiers {cite:p}`Chen2025decoding`. Speech decoding with a wav2vec2.0 encoder reaches 48.5% top-1 zero-shot segment classification, but the same encoder still decodes speech from EMG, so muscle artefact cannot be excluded (within-subject, chronological split; author-defined) {cite:p}`Sato2024scaling`.

Auditory attention decoding shows the full arc from architecture claim to protocol correction. Early nonlinear networks lifted two-talker decoding from 66% to 81% with wet EEG over a linear baseline, using per-subject models (within-subject; author-defined) {cite:p}`Ciccarelli2019comparison`. A joint CNN–LSTM reported median accuracies of 72.6%, 48.1% and 69.1% on three datasets under a within-subject split {cite:p}`Kuruvila2021extracting`. For unseen subjects, an adapted deep model reports at least 58% on a competing-speech paradigm (cross-subject; author-defined) {cite:p}`Nguyen2024single`. A SincNet model with contrastive alignment then reported 92.2% on DTU at 1 s under cross-trial evaluation, against 56.6% for a CNN baseline in the same comparison (cross-trial; author-defined) {cite:p}`Liao2025frequency`. Independent reproductions find that canonical 95–97% direction-decoding accuracies fall by 17–45% under a strict trial-disjoint split (author-defined reproductions) {cite:p}`Alavi2026neurotoken`. A related study cites evidence that accuracy drops to near chance when training and test data come from different trials, and reports 72.8% at 5 s on KU Leuven once an implicated fold is removed (cross-subject; author-defined) {cite:p}`Alavi2026coupleflow`. A preprocessing study reports that published accuracies of up to 90% could not be repeated under trial-wise cross-validation, with no median above 0.64 for the baseline pipeline (trial-wise, within-subject; author-defined) {cite:p}`Pallenberg2026scattering`. That failure-to-replicate bears on high-accuracy reports such as a recurrence-feature classifier evaluated under an author-defined cross-validation {cite:p}`EskandariNasab2024gru`. A controlled-stimulus study adds that public datasets lacking eye-gaze and trial-order control may inflate within-subject performance {cite:p}`Ham2026linking`, and a perspective on neuro-steered hearing argues for abandoning offline accuracy as the primary benchmark {cite:p}`Li2026closing`. The disagreement between {cite:t}`Liao2025frequency` and {cite:t}`Alavi2026neurotoken` is a split-protocol disagreement, not an architectural one, and it remains unresolved.

Within auditory attention decoding, architectural refinements report small effects next to these protocol gaps. A hybrid channel-attention network improves very-short-window decoding by 2.5 points on DTU and 1.1 on KUL (split unclear; author-defined), while its ablation shows overfitting to subjects with atypical responses {cite:p}`Wen2025hybrid`. A reliability-aware multimodal model finds EEG alone at 74.23% and 87.03% on two datasets, consistently above EOG alone, with fusion adding a few points (split unclear; author-defined) {cite:p}`He2026ramamba`; the EOG result matters because gaze is one of the shortcuts flagged at short windows {cite:p}`Dai2026gcanet`. A transformer–graph model reports 80.12% with a K-fold scheme whose subject structure is not stated (split unclear; author-defined) {cite:p}`Geravanchizadeh2024selective`, and a named-benchmark entry reports a 60.4% relative gain over a linear baseline (within-subject, unseen-stimulus test set; named benchmark) {cite:p}`Thakkar2026decaf`. Non-deep and semi-supervised alternatives remain competitive: an unsupervised discriminative-CCA pipeline outperforms a supervised state-of-the-art model {cite:p}`Heintz2025unsupervised`, and a conditional-random-field prior over window-level outputs improves causal decoding over post-hoc smoothing {cite:p}`Yashengjiang2026end`. Hardware also bounds what decoding can reach. No non-linear decoder was tested on these recordings. With a linear stimulus-reconstruction decoder on simultaneous recordings, accuracy falls from 83.4% with scalp EEG to 67.2% around the ear and 61.1% in the ear (split unclear; author-defined) {cite:p}`Geirnaert2025direct`, and the statistically grounded comparison of {cite:t}`Geirnaert2021electroencephalography` frames these signal-processing challenges for neuro-steered hearing devices. Related designs decode attention to musical elements {cite:p}`Akama2026decoding` or split intracranial decoders by glimpsed and masked acoustic events {cite:p}`Raghavan2024improving`.

Parkinson's disease detection repeats the pattern with two architectures. A bidirectional Mamba model reaches 71.4% under subject-independent five-fold cross-validation (cross-subject; author-defined) and notes that the >95% accuracies common in this literature rest on epoch-level splits that leak subject identity {cite:p}`Zulfiqar2026mambapd`. A channel-wise Parkinson's benchmark reports 100% accuracy for several individual channels in one of its evaluation settings, with average accuracy varying across channels (split of that setting not stated in the reporting sentence; author-defined) {cite:p}`Patel2025stimulus`. The architectures differ, but the gap between these reports is far larger than any architectural effect either paper measures, and the conflict is unresolved. Across all of these cases, the replication base is firmest for the protocol effect: the within-paper inflation reported by {cite:t}`Oh2019deep` has been replicated, segment-wise leakage is demonstrated directly by {cite:t}`Brookshire2024data`, and the pattern is surveyed by {cite:t}`Li2026crossa`, while almost every architectural gain is single-study.

(sec-04-pretraining-boundary)=
## Where architecture ends and pretraining begins

Once architectures are trained on large corpora, the architectural claim and the pretraining claim become hard to separate. The five-item checklist brackets introduced at the start of this section are the tool for separating them. The graph–recurrent seizure literature shows why the checks matter. Self-supervised pretraining of a distance-based graph recurrent network raises 60-s seizure-detection AUROC to 0.875 on TUSZ (cross-subject; author-defined) [R, NR, R, NR, R] {cite:p}`Tang2021self`. A graph network with structured state-space layers, trained from scratch, then beats that pretrained model by 3.1 AUROC points under the same patient-disjoint evaluation (cross-subject; author-defined) [R, NR, R, R, R] {cite:p}`Tang2022modeling`. Both results are disputed. The open question is whether the earlier gain reflected pretraining at all, given that a different architecture without pretraining exceeded it.

Matched random-initialisation controls give heterogeneous answers. A benchmark with a randomly initialised reference encoder finds that per model, foundation models' margin over random initialisation lies within one fold standard deviation on most datasets. Pretraining still adds a small but consistent 0.067 AUROC on Bonn, 0.023 on TUAB and 0.024 on NMT (cross-subject; NeuroAtlas) [R, NR, R, R, NR] {cite:p}`Kontras2026neuroatlas`. A negative-control protocol finds pretrained weights above full random initialisation on CHB-MIT and below it on a clinical dementia task, so the contribution is task-specific (cross-subject; author-defined) [R, R, R, NR, NR] {cite:p}`Zare2026negative`. A Mamba-based foundation model reports that in-domain pretraining raises accuracy on a crowdsourced task from 69.66% by 23.58 points over random initialisation (split unclear; author-defined) [R, NR, NR, NR, R] {cite:p}`Hong2025samba`. A unified EEG–iEEG masked autoencoder consistently outperforms randomly initialised models of the same architecture under a strict cross-subject split [R, NR, R, R, R] {cite:p}`Zhang2025crossa`. {ref}`sec-self-supervised-foundation-models` collects these controls in {numref}`fig-sec5-pretrained-vs-random-init`; the point for this section is that only a random-init control of the same architecture can attribute a gain to pretraining instead of to the network.

:::{margin} Provenance
**Source:** "All three pretrained families exceed the CBraMod random-init reference on every dataset, but per-model the margin lies within one fold-standard-deviation of random init on the majority of datasets." {cite:p}`Kontras2026neuroatlas` (main text)
**Replication:** contested
:::

:::{admonition} Evidence Conflict
:class: warning
**Random-init parity versus a state-of-the-art pretraining claim.** {cite:t}`Kontras2026neuroatlas` evaluate public foundation-model checkpoints against a randomly initialised reference encoder under one frozen-embedding probe (cross-subject; NeuroAtlas) [R, NR, R, R, R]. They find that "per-model the margin lies within one fold-standard-deviation of random init on the majority of datasets". {cite:t}`Wang2025eegmamba` report that a Mamba foundation model pretrained on 16,724 hours "achieves the state-of-the-art performance across all the tasks" (split unclear; author-defined) [NR, NR, NR, NR, NR]. Under one leave-one-subject-out protocol applied to every model, neither of two foundation models beat EEGNet on speech decoding, which runs against such blanket state-of-the-art claims [R, NR, R, NR, NR] {cite:p}`Khanday2026eeg`. The disagreement concerns the control condition, not the datasets: the EEGMamba claim carries no random-init control, so its gain cannot be assigned to pretraining, to the state-space backbone or to the protocol. All three findings are contested, and the conflict is unresolved.
:::

Smaller transfer studies show the same dependence on control and on downstream scale. A contrastively pretrained transformer transfers to unseen subjects, hardware and tasks, but needs fine-tuning, and its gains over linear baselines are task-dependent [R, NR, R, NR, R] {cite:p}`Kostas2021bendr`. A long-sequence sleep stager reports larger gains with pretraining-based initialisation than with random initialisation on several cohorts [R, NR, R, NR, R] {cite:p}`Phan2023l`. A contrastive self-supervised sleep representation exceeds supervised training by about 4 accuracy points with under 2% of data labelled [R, NR, NR, R, R] {cite:p}`Yang2023self`. A hybrid self-supervised sleep framework reaches 76.74% at best and reports that supervised methods are superior when transferring from ISRUC-Sleep to Sleep-EDFX [R, NR, R, NR, NR] {cite:p}`Lee2024neuronet`. The advantage therefore depends on which shift is tested. Pretraining a GPT-style encoder on clinical EEG raises leave-one-subject-out motor-imagery accuracy over the identical architecture from scratch {cite:p}`Cui2024neuro`, whereas on a corpus with far more labelled samples the pretraining gain becomes modest {cite:p}`Zhou2025csbrain`. A Mamba seizure model improves AUROC after self-supervised pretraining over the same model trained from scratch {cite:p}`Panchavati2025mentality`; checklist codes for these three are given in {ref}`sec-self-supervised-foundation-models`. Transfer from other domains also appears. An ImageNet-pretrained hybrid vision transformer beats an identical transformer trained from scratch by about 10% on gaze regression under a participant-disjoint split [R, NR, R, R, R] {cite:p}`Yang2023leveraging`. Self-supervised pretraining on MEG, in a study using about 400 hours from nearly 900 subjects across pre-training and downstream training, beats a no-pretraining control with random frozen weights [R, R, R, NR, NR] {cite:p}`Jayalath2024brain`. A graph adapter on a pretrained backbone is reported to improve F1 by up to 16.1% on two healthcare tasks under a pooled split [NR, NR, C, R, NR] {cite:p}`Suzumura2024graph`. A vector-quantised transformer pretrained on clinical EEG reports AUPRC improvements over the best baselines {cite:p}`Chen2024eegformer`; {ref}`sec-clinical-applications` examines that result with its checklist.

Benchmarks that run architectures and foundation models under one harness are the strongest evidence on the specialist question, and they do not agree. In a unified benchmark spanning many EEG tasks, current foundation models only marginally outperform task-specific models trained from scratch (task-dependent splits including cross-subject; NeuralBench) [R, NR, R, NR, R] {cite:p}`Banville2026neuralbench`. A benchmark of 30 foundation models and 25 supervised baselines over 57 tasks finds that pretrained models beat strong supervised baselines on most tasks (within- and cross-subject settings; EEG-Arena, the authors' benchmark) [R, R, R, R, R] {cite:p}`Chen2026benchmarking`. On the 54-dataset OmniEEG-Bench, only five foundation models outperform the EEGConformer baseline in one evaluation setting, against seven under full fine-tuning [R, R, R, R, R] {cite:p}`Lu2026omnieeg`. A 25,000-hour multi-task foundation model with a language-model backbone surpasses some single-task baselines but lags behind end-to-end models trained on each dataset [R, NR, R, NR, NR] {cite:p}`Jiang2024neurolm`. A from-scratch U-Net–transformer seizure detector tops a challenge leaderboard against other trained seizure detectors, and the leaderboard F1 scores sit far below the self-reported performance in the published literature (cross-subject; challenge protocol) [R, NR, R, R, NR] {cite:p}`Wu2025large`. These findings are contested or single-study, and their harnesses differ, so their headline numbers are not comparable across benchmarks.

:::{margin} Provenance
**Source:** "First, current foundation models only marginally outperform task-specific models." {cite:p}`Banville2026neuralbench` (abstract)
**Replication:** replicated
:::

Community protocols are the remedy the benchmark papers propose. A 2025 challenge fixes a shared cross-task and cross-subject protocol on an EEG corpus of over 3,000 participants, with a public starter kit, so entries are scored on one split (cross-subject; EEG Foundation Challenge 2025) {cite:p}`Aristimunha2025eeg`. A unified ERP benchmark compares manual features, deep models and foundation models across 12 public datasets [NR, NR, R, NR, R] {cite:p}`Wang2026benchmarking`. Large models continue to report state of the art without such controls. A foundation model linked to a curated corpus from 25,000 subjects claims state-of-the-art results across ten tasks [NR, NR, NR, NR, NR] {cite:p}`ElOuahidi2025reve`. A 745M-parameter model is pretrained on 1.7 TB of scalp and intracranial recordings [NR, NR, NR, NR, NR] {cite:p}`Shi2026fome`. Without a random-init control and a shared split, such reports say nothing about whether the architecture or the pretraining earned the result.

:::{admonition} Evidence Conflict
:class: warning
**Do specialists trained from scratch remain competitive with foundation models?** On one side, {cite:t}`Mahuas2026cocot` report that their "convolution-first architecture trained from scratch on individual datasets outperforms previous best single-task models, and for many tasks even surpasses large-scale pretrained EEG FMs" (cross-subject; author-defined) [R, NR, R, NR, NR]. {cite:t}`Kastrati2025eeg` similarly report that simpler models often remain competitive, particularly under clinical distribution shifts (no checklist assessment available). A 2026 MEG foundation-model paper reads the benchmark literature the same way, stating that large EEG foundation models have not reliably outperformed specialists trained from scratch (relaying cited benchmarks) {cite:p}`Gohil2026meg`. On the other, {cite:t}`Chen2026benchmarking` report that "pretrained EEG FMs outperform strong supervised baselines on most evaluated tasks" (EEG-Arena, the authors' benchmark) [R, R, R, R, R], and {cite:t}`Chen2025uni` report that their model, even without fine-tuning, outperforms task-specific methods and other foundation models on most tasks (no checklist assessment available). These reports use different benchmarks, task sets and adaptation protocols, so no numeric margin can be quoted across them. The question is unresolved.
:::

:::{admonition} Evidence Conflict
:class: warning
**Does scaling pay off?** {cite:t}`Chen2026benchmarking` find that "current EEG FMs do not exhibit a consistent positive relationship between model size and downstream performance". {cite:t}`Shuai2026osf` report that sleep staging on SHHS improves from 1% to 10% of the pretraining corpus but shows little or no gain from 10% to 100%. The same paper nonetheless concludes that scaling sample size, capacity and data mixture improves downstream performance overall (no checklist assessment available). Against this, {cite:t}`Lu2026omnieeg` report that the number of pretraining datasets and model size are significantly associated with better average ranks [R, R, R, R, R]. {cite:t}`Hogan2025scaling` report MCC gains of up to 50% from scaling data and up to 15% from scaling model size in neonatal seizure detection (cross-subject; author-defined) [R, NR, R, NR, R]. A further scaling study reports one encoder, at its best evaluated full fine-tuning checkpoint, at 59.05% mean balanced accuracy across 23 tasks, 3.61 percentage points above the strongest baseline foundation model, under an author-defined suite whose splits are not subject-disjoint for all tasks [R, C, C, R, NR] {cite:p}`Pan2026labram`. The studies differ in what is scaled (data, parameters or datasets), in task and in harness; the conflict is open.
:::

The scaling literature outside foundation models is equally mixed. Under cross-subject validation, clinical abnormality detection reaches 90–92% of its maximum achievable gain with 40% of trials (author-defined) {cite:p}`DeOliveira2026scaling`. Deep pathology classification approaches a ceiling as training-set size grows {cite:p}`Kiessner2024reaching`. Brain-to-image decoding improves with data per subject and with test-time repetitions {cite:p}`Banville2025scaling`. On a subject-count ladder for video decoding, initialisation mattered more than capacity: only the arm initialised from a foundation model kept improving past about 700 subjects [R, NR, NR, NR, NR] {cite:p}`Truong2026scaling`. Adapter design is subject to the same capacity confound. In a capacity-controlled comparison on frozen foundation models, a branch-preserving MLP matched or beat the architecture-native adapter, with balanced accuracy .4637 against .4548 on TUEV with a CBraMod backbone (split unclear, record/prefix splits on TUEV; author-defined) [NR, NR, R, R, R] {cite:p}`Jiang2026backbone`. An automated architecture search produced a model at 64.16% against 63.87% for the strongest baseline (cross-subject; author-defined) [R, NR, R, NR, R] {cite:p}`Jiang2026autobci`. Each of these is single-study.

(sec-04-corteg)=
## CORTEG and the 2026 transformer variants

The 2026 transformer variants extend the architecture question beyond scalp EEG. CORTEG adapts a scalp-EEG foundation model to intracranial recordings and reaches r = 0.554 on a public finger-trajectory benchmark, against 0.542 for DeepFingerNet and 0.534 for HiLoFuseNet (cross-subject; author-defined) [R, NR, R, NR, R] {cite:p}`Yang2026corteg`. The same work reports that the gain over the next-best task-specific deep-learning baselines is small and not statistically significant, and that intracranial foundation models perform substantially worse than both CORTEG and those baselines. In zero-shot decoding on held-out patients, it reports positive mean correlations on both tasks. The architectural content of the result is a spatial adapter that bridges EEG and ECoG channel layouts. A random-init control of the same architecture is reported for one subject only, so across the cohort the pretraining contribution is not separated from the spatial adapter; the result is single-study and unreplicated.

Neighbouring intracranial and cross-modal transformers make claims of the same form. A generative iEEG foundation model with multi-variate parallel attention reaches an average Cohen's kappa of 0.57 against expert labels on 50 unseen subjects (cross-subject; author-defined) [R, NR, R, R, R] {cite:p}`Carzaniga2025foundation`. In a 12.72M-to-1.83B-parameter iEEG sweep, a model trained from scratch is reported to perform significantly worse than fine-tuned and frozen-backbone models (cross-subject; named benchmark) [R, NR, R, R, R] {cite:p}`Han2025diverb`. A tokeniser-based model that encodes sensor geometry is reported to outperform both foundation models and task-specific models across EEG and MEG [NR, NR, NR, NR, NR] {cite:p}`Xiao2025brainomni`. A criss-cross transformer reports gains over LaBraM and adds a pretraining run that excludes a downstream corpus to check leakage [R, NR, R, C, R] {cite:p}`Wang2024cbramod`. On OmniEEG-Bench, by contrast, many foundation models fail to match the task-specific EEGConformer baseline in one evaluation setting [R, R, R, R, R] {cite:p}`Lu2026omnieeg`, and that benchmark's ranking and the per-dataset metrics of the CBraMod paper come from different harnesses. A critical review of ten early foundation models finds that most use transformer backbones with masked reconstruction and that heterogeneous evaluation makes their utility hard to judge [NR, NR, C, NR, NR] {cite:p}`Kuruppu2026eeg`. Text decoding raises a sharper warning. A contrastive EEG–text autoencoder reports large ROUGE-1 and BLEU-4 gains over its baseline [NR, NR, R, NR, NR] {cite:p}`Wang2024enhancing`, while a noise-substitution analysis finds that such scores survive when the EEG input is replaced by noise under teacher forcing [NR, NR, NR, NR, R] {cite:p}`Jo2025evaluating`. Both findings are disputed. If the language decoder alone can produce the metric, no architectural comparison on that metric measures neural decoding.

(sec-04-synthesis)=
## What the architecture evidence supports

Two conclusions follow for the 2019–2026 architecture literature. First, the families diversified, and in the papers that run a compact convolutional baseline and a newer supervised design under one subject-disjoint protocol, the compact design matches the newer one {cite:p}`Keutayeva2024compact, Liu2024ertnet`. Where every model sits at chance the comparison is uninformative {cite:p}`Khanday2026eeg`, and on one large benchmark most foundation models outrank EEGNet {cite:p}`Lu2026omnieeg`. Second, the protocol effects have the firmer replication base: the within-paper inflation of {cite:t}`Oh2019deep` has been replicated and segment-wise leakage is demonstrated directly {cite:p}`Brookshire2024data`, although its size depends on dataset and pipeline. In the handful of papers that measure them side by side, architectural-block gains have a smaller median than the augmentation gains (reported in one paper, and dependent on training-set size) and the split-protocol gaps reported alongside them. They are not uniformly smaller, and almost all are single-study {cite:p}`Altaheri2025temporal, Zhao2025multi, Yue2025augmenting, Dai2026gcanet`. Under these conditions the field's attention turned from what to build towards what to pretrain on. If architecture adds little under matched protocols, does large-corpus pretraining add what architecture does not? {ref}`sec-self-supervised-foundation-models` takes up that question, and it can answer only where a random-init control of the same architecture is reported.

