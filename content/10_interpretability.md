(sec-interpretability-validity)=
# Interpretability and neurophysiological validity

{ref}`sec-transfer-generalisation` ended on an uncomfortable possibility and a question about explanation. It has been argued there that subject identity can be encoded strongly enough that subject-disjoint splits do not rule out identity-driven gains. Whether such splits are sufficient protection remains contested, since foundation-model embeddings encode subject identity more strongly than task information {cite:p}`Kommineni2026aperiodic`, and the dispute is presented in {ref}`sec-clinical-applications`. If identity does drive gains, a high accuracy no longer says what a model has learned. Interpretability is the tool the field reaches for to answer that question. This section asks what that tool has delivered. Interpretability has moved from rare inspection of weights and activations to routine saliency, attribution and probing. Yet most claims of neurophysiological validity still rest on visual plausibility or band ablation, and a growing set of confound studies shows that non-neural signals can drive decoding.

(sec-10-inspection-baseline)=
## From occasional inspection to routine attribution

In the 2010–2018 baseline corpus, model inspection was the exception. In the 156 records of the released data-items table for the papers reviewed by {cite:t}`Roy2019deep`, 119 report no inspection of the trained model and 37 report some form of it; panel A of {numref}`fig-sec10-model-inspection-then-now` shows the split. In the reviewed papers, inspection typically involved analysing learned weights or activations, or generating inputs that maximise a unit's response {cite:p}`Roy2019deep`. The early landmarks of that period set the template that later work followed. {cite:t}`Sturm2016interpretable` applied layer-wise relevance propagation to a fully connected network for motor imagery and reported single-trial heatmaps resembling CSP scalp maps, with accuracy comparable to CSP-LDA. {cite:t}`Schirrmeister2017deepa` introduced input-perturbation correlation maps and reported, for the first time in non-invasive EEG, a somatotopic organisation of gamma-band contributions to decoding executed movements. {cite:t}`Lawhern2018eegnet` concluded that EEGNet extracts features that generally correspond to known neurophysiological phenomena. {cite:t}`Hartmann2018hierarchical` traced where in the network phase information gives way to amplitude information for each classical band.

A second cluster of pre-2019 work inspected learned filters directly. {cite:t}`Tsinalis2016automatic` found first-layer filters of a single-channel sleep-staging CNN consistent with the AASM scoring manual. {cite:t}`Vilamala2017deep` reported alpha-band sensitivity for the Wake stage in an ImageNet-pretrained network applied to spectrograms. {cite:t}`VanPutten2018predicting` located the sex-discriminative information of a resting-state CNN in beta-band filter peaks. Other studies of the same years probed predictions by cue-combination class activation mapping (ccCAM), by spatial analysis of ERP features or by surrogate replacement of waveform segments {cite:p}`Ghosh2018deep, Yoon2018spatial, Schwabedal2018addressing`. {cite:t}`Zubarev2018adaptive` went further and mapped the spatial-filter patterns of a compact network onto cortical source estimates, reporting a mean spatial correlation between the most consistent components of r = 0.67 in one experiment (N = 7) and r = 0.52 in another (N = 17). These studies share an evidential style. A pattern that resembles prior knowledge is taken as evidence that the network has learned physiology.

After 2018 the toolset broadened and the volume of interpretability work grew. Gradient-based saliency, Grad-CAM, SHAP, integrated gradients and LRP became standard accompaniments to classification papers across application domains {cite:p}`Fujiwara2022deep, Kumar2022neurophysiologically, Loh2023adhd, Zhao2025interpretable, Olbrich2026deep, Khan2025explainable`. Probing and sparse autoencoders arrived later, mostly to interrogate pretrained encoders {cite:p}`Tang2026eeg, LehnSchioler2026mechanistic, Cao2026perturbation`, though also task-trained decoders {cite:p}`Farooq2026interpretability`. Representational similarity analysis was used to compare network layers with brain responses {cite:p}`Kong2020time`. Two surveys of the period map this growth. A PRISMA-based review of explainable BCI studies published from 2015 onwards proposed a design space and found that current research mainly serves developers and researchers, to justify outcomes and improve performance {cite:p}`Rajpura2024explainable`. A later survey concluded that clinical evaluation of the many proposed explanation techniques is scarce {cite:p}`Presacan2026comprehensive`.

What cannot be read from this growth is a field-wide rate of inspection after 2018. The 2019–2026 evidence corpus for this section was assembled because its papers do interpretability work, so it cannot estimate how often the field as a whole inspects its models. What it can show is the depth of validation within interpretability papers. Of 182 papers in that corpus, 112 make no statement about correspondence between their interpretability results and known physiology, and 15 did not assess it, as panel B of {numref}`fig-sec10-model-inspection-then-now` shows. Correspondence was coded as partial for 23, as matching known physiology for 21 and as a direct yes for 11. The two panels use different instruments. They cannot be differenced into a trend.

:::{figure} ../figures/fig_sec10_model_inspection_then_now.png
:name: fig-sec10-model-inspection-then-now
:width: 100%
**Model inspection (2010–2018) and physiology correspondence (2019–2026), under different instruments.** Panel A: model inspection in the 2010–2018 baseline, as coded in the released data-items table of {cite:t}`Roy2019deep` (no inspection 119, some inspection 37; denominator 156 coded rows). Panel B: physiology correspondence of interpretability results in the 2019–2026 interpretability evidence corpus (no value coded 112, not assessed 15, partially 23, matches known physiology 21, yes 11; denominator 182). The largest panel B bar counts papers whose correspondence field is empty, which is not the same as a paper stating that no correspondence was found; 'yes' and 'matches known physiology' are two affirmative labels that were not harmonised during coding and are shown as coded. Hatching marks categories without inspection or without a correspondence assessment; shares are computed within each panel only. Panels use different instruments: 2010-2018 codes whether any model inspection was done (the 2019 review's manual coding, field-wide, n=156); 2019-2026 codes physiology correspondence of interpretability results (automated literature coding, interpretability literature only, n=182). Categories are not aligned and no era trend can be read across panels. The 2019-2026 sample is restricted to papers in the interpretability literature and is not representative of the field.
:::

:::{dropdown} 📓 Figure code
```python
import sys
sys.path.insert(0, '.')
import pandas as pd
import matplotlib.pyplot as plt
from shared_style import (COLORS, ERA_COLORS, INSPECTION_BASELINE_COLORS, INSPECTION_CORPUS_COLORS,
                          apply_style_print, save_figure)
apply_style_print()
df = pd.read_csv('../data/fig_sec10_model_inspection_then_now_data.csv', keep_default_na=False)
print(df[['era', 'category', 'n', 'denominator']].to_string(index=False))
for era, g in df.groupby('era'):
    assert g.n.sum() == g.denominator.iloc[0], era
    print(era, 'sum of categories =', g.n.sum(), '= denominator')

# ---

fig, (axA, axB) = plt.subplots(2, 1, figsize=(6.8, 4.6), gridspec_kw=dict(height_ratios=[1, 1.5], hspace=0.95))

def draw(ax, sub, order, colors, labels, title, edge):
    sub = sub.set_index('category').loc[order].reset_index()
    den = sub.denominator.iloc[0]
    ys = range(len(sub))
    for y, (_, r) in zip(ys, sub.iterrows()):
        ax.barh(y, r.n, color=colors[r.category], edgecolor=edge, lw=0.8,
                hatch='//' if r.category in ('no_inspection', 'None', 'not_assessed') else None)
        ax.text(r.n + den * 0.01, y, f'{r.n} of {den} ({100 * r.n / den:.1f}%)', va='center', fontsize=8)
    ax.set_yticks(list(ys)); ax.set_yticklabels([labels[c] for c in sub.category], fontsize=8)
    ax.invert_yaxis()
    ax.set_xlim(0, den)
    ax.set_xlabel(f"{'coded rows' if den == 156 else 'papers'} (denominator {den})")
    ax.set_title(title, loc='left', fontsize=9, fontweight='bold')

draw(axA, df[df.era == '2010-2018'], ['no_inspection', 'some_inspection'], INSPECTION_BASELINE_COLORS,
     {'no_inspection': 'no model inspection', 'some_inspection': 'some model inspection'},
     'A  2010-2018 baseline: was any model inspection reported?\n    (human coding, field-wide review corpus, n = 156 coded rows)',
     ERA_COLORS['2010-2018 baseline (dl-eeg-review coding)'])
draw(axB, df[df.era == '2019-2026'], ['None', 'not_assessed', 'partially', 'matches_known_physiology', 'yes'],
     INSPECTION_CORPUS_COLORS,
     {'None': 'no value coded (empty field)', 'not_assessed': 'not assessed', 'partially': 'partially',
      'matches_known_physiology': 'matches known physiology', 'yes': 'yes (label as coded)'},
     'B  2019-2026 interpretability corpus: did results correspond to known physiology?\n'
     '    (extracted coding, interpretability papers only, not field-wide, n = 182)',
     ERA_COLORS['2019-2026 evidence corpus'])

# ---

save_figure(fig, '../fig_sec10_model_inspection_then_now.png')
print('saved ../fig_sec10_model_inspection_then_now.png')
```
:::

(sec-10-spectral-correspondence)=
## Spectral and spatial correspondence: what the evidence consists of

Learned features often line up with canonical rhythms. In motor decoding, perturbation analyses implicate gamma-band contributions {cite:p}`Schirrmeister2017deepa`, with gamma, beta and alpha information handled in a layer-specific order {cite:p}`Hartmann2018hierarchical`. Filter-bank relevance in healthy subjects concentrates in 12–16 Hz and 8–12 Hz, which together carry 34% of total input relevance {cite:p}`Mane2021fbcnet`. Learned filters of EEG-ITNet show alpha-modulated activity over contralateral sensorimotor cortex {cite:p}`Salami2022eeg`. Class-activation topographies of EEG Conformer concentrate on motor cortex {cite:p}`Song2023eeg`, and sinc-parameterised networks recover motor-related spectral-spatial features {cite:p}`Borra2020interpretable`; a filter-bank sinc-convolutional network with channel self-attention builds on the same parameterisation {cite:p}`Chen2023filter`. Compact networks with interpretation rules for spatial and temporal weights produce physiologically plausible patterns for ECoG and EEG kinematics {cite:p}`Petrosyan2021decoding`. Mapping raw EEG into a scalp topography before convolution improved the accuracy of three standard CNNs on two datasets, a representation choice that builds spatial structure into the input {cite:p}`Liang2023convolutional`. Grad-CAM applied to a cross-subject Residual-EEGNet showed localised activity near the premotor cortex {cite:p}`Fujiwara2022deep`. Group-level clustering of convolutional filters localised sensorimotor alpha ERD more accurately than individual-level analysis {cite:p}`Joo2023group`.

Sleep staging shows the same pattern. Templates guiding training made learned filters capture spindles, K-complexes and frequency bands referenced by experts {cite:p}`Lee2020trier`. LRP combined with a Fourier transform of relevance identified delta, beta and gamma as the most important bands, with age and sex affecting the learned spectral patterns {cite:p}`Ellis2021gradient`. Frequency-domain integrated gradients aligned with the known role of delta waves in deep sleep {cite:p}`Grave2025using`, and a Gabor filterbank was reported to align with canonical sleep oscillations {cite:p}`Lu2026sleepband`. A latent-space saliency analysis found opposite-signed sensitivity to adjacent slow-oscillation and delta bands during NREM sleep {cite:p}`Ganglberger2026brain`. Removing a hand-engineered feature from a network's hypothesis space corroborated that eye-movement signatures help classify sleep stages {cite:p}`Beer2020using`.

Clinical, affective and cognitive applications produce a long tail of such correspondences. In depression, Grad-CAM implicated frontal alpha {cite:p}`Olbrich2026deep`, and a separate analysis reported higher beta power and right-hemisphere correlation in MDD across 50 folds {cite:p}`Ellis2024identifying`. Thresholds learned for depression detection were consistent with slowing and reduced complexity {cite:p}`Khaleghi2025interpretable`. Studies of dementia {cite:p}`Khan2025explainable, Lopes2023using, Zhao2024interpretable`, Parkinson's disease {cite:p}`Shabanpour2022parkinson, Ruffini2019deep`, schizophrenia {cite:p}`Sancho2024identifying`, ADHD {cite:p}`Loh2023adhd`, anxiety {cite:p}`Luo2026novel`, disease-relevant connectivity {cite:p}`Wu2026eeg` and brain age {cite:p}`Hu2025lifespan, An2025eeg` read their attributions against the clinical literature. In emotion recognition, attributions were said to match lateralisation theory {cite:p}`Zhao2025interpretable` or to favour central sensors {cite:p}`Fiorini2024eeg`, and convolutional kernels were matched to emotion-related bands {cite:p}`Liu2024ertnet`. Learned band-pass filters differed between autistic and non-autistic groups in high-alpha and beta power {cite:p}`MayorTorres2021interpretable`. Similar band readings appear for auditory attention {cite:p}`Liao2025frequency`, decision processes {cite:p}`Sun2022decision` and working memory {cite:p}`Ming2021coherence`. For visual ERPs {cite:p}`Mortier2023classification`, error-related potentials {cite:p}`JeremyChan2025informing` and target detection {cite:p}`Boshra2019neurophysiological`, attributions are read over channels, time points or ERP features instead of frequency bands. Further examples come from driving imagery {cite:p}`Alavi2026driver`, imagery paradigms {cite:p}`Ahn2021natural`, cybersickness {cite:p}`Yau2025uncovering` and visual-semantic decoding {cite:p}`Yang2024mapping`. These readings rest on descriptive comparison with prior literature (compare {numref}`fig-sec10-spectral-correspondence-heatmap`). In a consumer willingness-to-pay task, first-layer filters of the decoding network concentrated in the beta band, 12–30 Hz {cite:p}`Hakim2023deepay`. For clinical pathology detection, topographic maps of input-perturbation effects matched spectral power differences, and both networks relied heavily on delta and theta frequencies {cite:p}`Schirrmeister2017deepb`.

What these correspondences share is their evidence type. {numref}`fig-sec10-spectral-correspondence-heatmap` tabulates the band each study names and the kind of evidence behind it. Most rows rest on visual or descriptive matching of filters, maps or spectra to prior knowledge. A minority use perturbation or band ablation. Agreement with any external reference is rare: in this set, only the EEGNet spatial filters were compared with another decomposition, FBCSP, which is itself a decoder-derived reference {cite:p}`Lawhern2018eegnet`. One clinical paper states the limitation explicitly: its attention weights plus SHAP and LIME explanations had not been validated against known neurophysiology {cite:p}`Almadhor2025interpretable`. Others assert plausibility without a test. One paper's support is that its results agree with previous clinical evidence {cite:p}`Hazra2025bridging`. Another reports neurophysiologically plausible features from a model with an average ROC AUC of 61.44% (cross-subject; author-defined protocol) {cite:p}`Li2025task`.

The band named also depends on the method. For sex classification, filter spectra located the discriminative information in beta {cite:p}`VanPutten2018predicting`, whereas visualisation of a different network located it in theta {cite:p}`Truong2021assessing`. The beta finding is disputed and the theta finding replicated, so neither settles the question. An independent-dataset test of a beta-power sex biomarker found that a multivariate model using relative beta power of all channels was inferior to the mean beta-power approach once out-of-sample prediction was applied {cite:p}`Buckova2020predicting`. After artefact rejection, sex remained decodable from topographies but not from waveforms or classical bands {cite:p}`Jochmann2023sex`. Datasets, montages, inputs and attribution methods all differ across these studies. The disagreement may therefore be methodological as much as physiological.

:::{figure} ../figures/fig_sec10_spectral_correspondence_heatmap.png
:name: fig-sec10-spectral-correspondence-heatmap
:width: 100%
**What correspondence claims rest on.** Panel A lists, for each study, the task, population, attribution method and the band its attribution implicates, grouped by task, with the evidence type behind the claim (visual or descriptive matching, perturbation or band ablation, agreement with a reference) and the split protocol (colour plus marker). A boxed sub-table holds two confound audits of band attributions {cite:p}`Cao2026perturbation, Bindra2026spectral`; the Bindra and Panwar row is drawn without its number because its dataset label is unverified. {cite:t}`Lawhern2018eegnet` reports spatial-filter agreement with FBCSP rather than a band and appears as a footnote. Panel B is an ordinal table of attribution methods judged more or less reliable by {cite:t}`Cui2023best`, {cite:t}`Apicella2022application` and {cite:t}`SujathaRavindran2023empirical`, with test type and data type; the ROAR ranking of {cite:t}`MayorTorres2023evaluation` is not drawn because its tabulated numeric field is a feature-removal threshold. No numeric axis is shared. Entries are qualitative findings from different tasks (motor execution/imagery, sleep staging, sex prediction, AD, MDD, emotion, willingness-to-pay), attribution methods and populations. The band each study names reflects its task and is not a cross-study estimate of a single quantity. {cite:t}`Bindra2026spectral` and {cite:t}`Cao2026perturbation` are confound audits. They show that band attributions can be inflated by aperiodic or distortion effects and should be read as caveats on the other rows, not as additional band findings. Attribution-method rankings ({cite:t}`Cui2023best`, {cite:t}`Apicella2022application`, {cite:t}`MayorTorres2023evaluation`, {cite:t}`SujathaRavindran2023empirical`) use different faithfulness tests (sensitivity vs random maps, MoRF, ROAR, simulated ground truth). {cite:t}`SujathaRavindran2023empirical` uses simulated EEG only. Split protocols are mixed (within-subject, cross-subject, unclear) and all are author-defined.
:::

:::{dropdown} 📓 Figure code
```python
import sys
sys.path.insert(0, '.')
import textwrap
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from shared_style import (COLORS, SPLIT_COLORS, SPLIT_MARKERS, JUDGEMENT_COLORS,
                          EVIDENCE_CLASS_COLORS, apply_style_print, save_figure)
apply_style_print()
df = pd.read_csv('../data/fig_sec10_spectral_correspondence_heatmap_data.csv')
A = df[df.panel == 'A'].copy()
B = df[df.panel == 'B'].copy()
print('panel A rows:', len(A), '| panel B cells:', len(B))
B_drawn = B[B.audit_row_status.fillna('') != 'excluded_from_plot']
print('panel B cells excluded_from_plot:', len(B) - len(B_drawn), B.loc[B.audit_row_status == 'excluded_from_plot', 'cite_key'].unique().tolist())

# ---

EV_LABEL = {'visual_or_descriptive': 'visual / descriptive',
            'perturbation_or_band_ablation': 'perturbation / band ablation',
            'reference_validation': 'reference agreement'}
fig = plt.figure(figsize=(7.6, 9.8))
axA = fig.add_axes([0.02, 0.36, 0.96, 0.62]); axA.axis('off')
axA.set_xlim(0, 1); axA.set_ylim(0, 1); axA.set_autoscale_on(False)
cols = [('study', 0.00, 0.17), ('task', 0.17, 0.16), ('attribution method', 0.33, 0.20),
        ('band named', 0.53, 0.22), ('evidence type', 0.75, 0.15), ('split', 0.90, 0.10)]
y = 0.97
axA.text(0.0, 1.0, 'A  Band implicated by attribution (one row per study; no shared scale)', fontsize=9.5,
         fontweight='bold', va='bottom')
for name, x0, w in cols:
    axA.text(x0 + 0.005, y, name, fontsize=8, fontweight='bold', va='top')
axA.axhline(y - 0.022, color='black', lw=0.6)
y -= 0.035
rowh = 0.052
groups = ['motor', 'sleep', 'resting clinical/demographic', 'other', 'confound control']
for g in groups:
    sub = A[A.group == g]
    if g == 'confound control':
        y -= 0.012
        top = y + 0.004
    axA.text(0.0, y, g if g != 'confound control' else 'confound controls (audits of band attributions; read as caveats on the rows above)',
             fontsize=8, fontstyle='italic', color=COLORS['gray_700'], va='top')
    y -= 0.026
    for _, r in sub.iterrows():
        flag = ' *' if str(r.audit_row_status) == 'flag_only' else ''
        vals = [r.label + flag, r.task, r.attribution_method, r.band_named]
        nl = 1
        for (name, x0, w), v in zip(cols[:4], vals):
            txt = textwrap.fill(str(v), int(w * 108))
            nl = max(nl, txt.count('\n') + 1)
            axA.text(x0 + 0.005, y, txt, fontsize=7.6, va='top')
        x0, w = cols[4][1], cols[4][2]
        axA.add_patch(Rectangle((x0, y - 0.036), w - 0.01, 0.036, color=EVIDENCE_CLASS_COLORS[r.evidence_class]))
        axA.text(x0 + 0.005, y - 0.002, textwrap.fill(EV_LABEL[r.evidence_class], 17), fontsize=6.9, va='top')
        s = r.split_protocol_class
        axA.plot(cols[5][1] + 0.015, y - 0.012, marker=SPLIT_MARKERS[s], color=SPLIT_COLORS[s], markeredgecolor='black',
                 markeredgewidth=0.5, markersize=6, clip_on=False)
        axA.text(cols[5][1] + 0.03, y - 0.004, textwrap.fill(s, 9), fontsize=7, va='top')
        y -= max(rowh, 0.019 * nl + 0.016)
    if g == 'confound control':
        axA.add_patch(Rectangle((-0.005, y + 0.006), 1.0, top - y, fill=False, lw=0.9, ec=COLORS['gray_700'], clip_on=False))
foot = A[A.group == 'footnote'].iloc[0]
axA.text(0.0, y - 0.012, f'Footnote: {foot.label} * reports spatial-filter agreement with FBCSP (not a band finding); not drawn as a row.\n'
         '* flagged row: Bindra and Panwar 2026 dataset label (TUAB vs sleep-wake) unverified; Lawhern et al. 2018 n refers to a different dataset.',
         fontsize=7.2, va='top', color=COLORS['gray_700'])

# ---

axB = fig.add_axes([0.3, 0.09, 0.55, 0.2])
studies = ['Cui2023best', 'Apicella2022application', 'SujathaRavindran2023empirical']
methods = ['DeepLIFT', 'LRP', 'Integrated gradients', 'Gradient x input', 'Saliency', 'Guided backprop', 'Deconvolution']
for i, k in enumerate(studies):
    for j, m in enumerate(methods):
        r = B_drawn[(B_drawn.cite_key == k) & (B_drawn.method == m)].iloc[0]
        jd = r.judgement
        key = 'more' if jd.startswith('more') else ('less' if jd.startswith('less') else 'not tested')
        axB.add_patch(Rectangle((j, i), 0.96, 0.92, color=JUDGEMENT_COLORS[key]))
        glyph = {'more': '+', 'less': 'x', 'not tested': '–'}[key]
        extra = jd[jd.find('(') + 1:jd.find(')')] if '(' in jd else ''
        axB.text(j + 0.48, i + 0.42, glyph + ('\n' + textwrap.fill(extra.replace('randomisation', 'random- isation'), 8) if extra else ''), ha='center', va='center',
                 fontsize=8 if not extra else 6.8, color='white' if key != 'not tested' else COLORS['gray_500'], fontweight='bold')
axB.set_xlim(0, len(methods)); axB.set_ylim(len(studies), 0)
axB.set_xticks([j + 0.48 for j in range(len(methods))]); axB.set_xticklabels(methods, rotation=35, ha='right', fontsize=8)
axB.set_yticks([i + 0.46 for i in range(len(studies))])
ylabels = []
for k in studies:
    r = B_drawn[B_drawn.cite_key == k].iloc[0]
    ylabels.append(f'{r.label}\n{textwrap.fill(r.test_type, 30)}\n[{r.data_type}; {r.split_protocol_class}]')
axB.set_yticklabels(ylabels, fontsize=7)
for sp in axB.spines.values(): sp.set_visible(False)
axB.tick_params(length=0)
axB.set_title('B  Attribution-method faithfulness (ordinal; + more reliable, x less reliable, – not tested)', fontsize=9.5,
              fontweight='bold', loc='center', x=0.25)
fig.text(0.02, -0.035, 'Not drawn in B: Mayor Torres et al. 2023 (ROAR) row excluded; its numeric field is a removal threshold, not a result.',
         fontsize=7.2, color=COLORS['gray_700'])

# ---

save_figure(fig, '../fig_sec10_spectral_correspondence_heatmap.png')
print('saved ../fig_sec10_spectral_correspondence_heatmap.png')
```
:::

(sec-10-faithfulness)=
## Are the attributions faithful? Sanity checks and method benchmarks

Attribution methods do not agree with one another, and some do no better than chance. This is the most robust finding of the interpretability literature reviewed here, and it is replicated across independent groups. On simulated EEG with known ground-truth features, {cite:t}`SujathaRavindran2023empirical` compared twelve back-propagation attribution methods. DeepLIFT was the most accurate by relevance mass accuracy, followed by LRP and input × gradient. ScoreCAM, FullGrad, LayerCAM and plain saliency had good sensitivity but were not robust to randomising labels and weights. On three real EEG datasets, {cite:t}`Cui2023best` tested seven methods against a baseline of randomly generated contribution maps. The medians of correlation coefficients for gradient × input, DeepLIFT, integrated gradients and LRP ranged from 0.4 to 1 under different conditions. Saliency, deconvolution and guided backpropagation sat mostly around 0 and failed to beat the random baseline (cross-subject; author-defined protocol).

:::{margin} Provenance
**Source:** "Specifically, in the sensitivity tests the medians of correlation coefficients of the first group of methods range from 0.4 to 1 under different conditions, while the medians of the second group of methods are mostly around 0 under different conditions, which fail to outperform the baseline method." {cite:p}`Cui2023best`
**Replication:** replicated (converging rankings from simulated ground truth, MoRF curves and ROAR)
:::

Two further evaluations reach the same split with different tests. On an emotion-classification network trained on SEED, LRP, integrated gradients and DeepLIFT produced steeper most-relevant-first perturbation curves than saliency and guided backpropagation (within-subject; author-defined) {cite:p}`Apicella2022application`. A remove-and-retrain analysis of a facial-emotion decoder in typically developing and autistic participants found LRP-B, PatternNet and PatternAttribution the most reliable, with effects visible only after removing more than half of the relevant features {cite:p}`MayorTorres2023evaluation`. For a 3D-EEGNet motor-imagery model, DeepLIFT agreed most closely with a permutation-based reference explanation {cite:p}`Park2023spatio`. Panel B of {numref}`fig-sec10-spectral-correspondence-heatmap` lays these rankings side by side. Because the tests differ, only the ordering is comparable, not the values.

Plain saliency, described as the most used visualisation technique in EEG {cite:p}`SujathaRavindran2023empirical`, is one of the methods that fails these tests. It is also often presented as a neurophysiological finding, as in the P300 study discussed below. Grad-CAM has a further, general limitation. Its gradient-averaging step means it is not guaranteed to reflect the locations a model used for its prediction {cite:p}`Draelos2020use`. That demonstration was made on natural-image CNNs, not on EEG, so its transfer to EEG architectures is an inference. Within EEG, the choice of method changed the conclusion in a direct test. EEGNet and a ResNet decoded visual and auditory EEG at similar accuracy, yet their gradient-based maps differed, and switching between saliency and Grad-CAM changed the latency and electrode distribution deemed important {cite:p}`GoktepeKavis2025network`.

:::{admonition} Evidence Conflict
:class: warning
**Is a plain gradient saliency map evidence about the neural features an EEG CNN uses?** {cite:t}`Farahat2019convolutional` decoded covert attention in a P300 paradigm at 90.6% (SD 10%) and 90.7% (SD 8.6%) on two datasets (within-subject; author-defined) and explored saliency maps to investigate whether they give insight into the electrophysiological signals underlying the task. Their saliency maps were interpreted against the expected P300 rather than tested for faithfulness. {cite:t}`Cui2023best` tested saliency against random contribution maps on three EEG datasets and found that it can fail to outperform that baseline. The disagreement concerns the validation standard: agreement with prior expectation versus a faithfulness test against a null. It remains open, because no study has applied both standards to the same saliency maps. Replication status: {cite:t}`Farahat2019convolutional` disputed; {cite:t}`Cui2023best` replicated by the agreement of the attribution benchmarks discussed later in this section.
:::

Methodological fixes exist, and each is tested in a narrow setting. A compensated integrated-gradients method removed the need for a hand-picked baseline and correlated above 0.99 with Shapley-sampling attributions for temporal CNNs on UCI EEG, whereas zero-baseline integrated gradients were unreliable {cite:p}`Kawai2022compensated`. Adversarial information masking gave the most consistent explanation rankings in 30 of 48 configurations across image, audio and EEG tasks. It also showed that zero or interpolation masking can favour signed gradient explanations {cite:p}`Hsieh2026aim`. A pattern-based transformation of local surrogate explanations reduced false-positive attributions to suppressor variables and improved physiological plausibility of dipole fits relative to LIME {cite:p}`Gjolbye2025minimizing`. A context-aware perturbation method outperformed gradient saliency on DEAP and suppressed artefact-driven saliency {cite:p}`Wang2022rethinking`. Simulation-validated extensions of perturbation methods recover contributing electrodes and cortical sources across decoder types {cite:p}`Bennett2021universal`, and a perturbation method isolates important frequency bands {cite:p}`Nahmias2020easy`. A framework that aligns hidden units with clinical concepts scores interpretability and agreed with human judgement in a user study {cite:p}`Gu2022going`. Each of these is a single study, and no independent replication has been reported.

Explanations can also fail their intended users. In seizure prediction, clinicians shown LIME explanations of a CNN could not identify any brain pattern in the marked segments {cite:p}`Pinto2023goal`. The authors concluded that explanations should guide model and hypothesis refinement rather than justify individual decisions. A seizure-detection pipeline that combined domain knowledge with SHAP was found in a user study to reduce validation time and to increase trust {cite:p}`Raab2022spectral`. Trust is not faithfulness, however, and the abstract reports no test of whether the explanations reflected what the model used. Model outputs, if not explanations, can also expose label error. A CNN's confident disagreements with expert annotations led to a blinded re-review that changed the label in 25% of flagged segments {cite:p}`Diachenko2022improved`. For artefact-removal networks, reconstruction metrics alone could not show whether errors came from residual artefact or from suppressed neural activity {cite:p}`Lam2026reconstruction`.

(sec-10-reference-standards)=
## Reference standards: checking attributions against something external

The strongest validation compares an attribution with an independent measurement of where activity arises. Few studies do this, and those that do give mixed results. {cite:t}`Singh2025high` trained a graph attention network on face-perception MEG and compared sensor saliency with LCMV beamformer source estimates. Cosine similarity stayed high, between 0.66 and 0.81 across subjects. Pearson correlations, however, were weak or negative (−0.28 to +0.24), and saliency maxima lay 15.2–89.7 mm from LCMV peaks (within-subject; author-defined; values as stated in the abstract). High classification accuracy did not guarantee neurophysiological interpretability.

:::{margin} Provenance
**Source:** "While cosine similarity values remain consistently high across subjects(0.66-0.81), indicating broad spatial agreement, Pearson correlations are weak or negative (-0.28 to +0.24), demonstrating poor fine-grained pattern matching." {cite:p}`Singh2025high`
**Replication:** single study, unreplicated
:::

The contrast with the earliest LRP work is instructive. {cite:t}`Sturm2016interpretable` judged its heatmaps neurophysiologically plausible because they resembled CSP-derived scalp maps. That reference is itself a decoder-derived pattern, so agreement with it does not establish physiological validity. The MEG study used beamformer source estimates instead, and found poor fine-grained agreement. The modalities differ (EEG motor imagery versus MEG faces). Plausibility judged against another decomposition is still a weaker standard than agreement with source-level measurement. Whether LRP heatmaps of EEG motor-imagery decoders would also fail a source-level comparison has not been tested, so the conflict remains open.

Source-imaging networks offer a different route to ground truth, because they can be trained and tested on simulations with known sources. DeepSIF, trained on synthetic data from biophysical neural mass models, recovered simulated source extents with a Pearson correlation of 0.83. Its estimated spike waveforms correlated at about 0.95 with interictal spikes recorded intracranially in two patients {cite:p}`Sun2022deep`. An earlier network trained on simulated EEG/MEG outperformed weighted minimum-norm algorithms in simulation and localised epileptogenic activity in one focal-epilepsy patient, in agreement with the clinically determined epileptogenic zone {cite:p}`Sun2020sifnet`. A Gaussian-mixture decoder placed high-amplitude components near known stimulation sites in the Localize-MI dataset without source supervision {cite:p}`Lazarovich2026emag`. These are the cases in which an interpretable output is checked against invasive or stimulation-based truth. They are also cases in which interpretation is built into the architecture rather than applied after training.

Representational similarity analysis compares network layers with brain responses, and its results depend on how latency is defined. {cite:t}`Kong2020time` found that, across layers, the onset time of layer–EEG correlation did not follow layer depth in a strictly hierarchical fashion in two EEG datasets. {cite:t}`Holm2025shared` reported that early EEG components match early network layers and low-level features, while later components match deeper layers and semantic content. {cite:t}`Kong2020time` themselves observed a peak-latency hierarchy for some similarity metrics, so the disagreement may turn partly on onset versus peak latency. Both studies are disputed. Other alignment studies refine the interpretation. Across layers, a DCNN's correlation with EEG tracked its correlation with a figure–ground segmentation model (AlexNet r = 0.98), which the authors read as shared background segregation and not object-category coding {cite:p}`Loke2024human`. Recurrent but not feedforward networks matched prefrontal beta-band activity after a retro-cue {cite:p}`PachecoEstefan2024maintenance`. Identity-trained networks correlated more strongly than expression-trained networks with intracranial recordings in all face-selective regions tested {cite:p}`Schwartz2023intracranial`. Representations of real-world size peaked later than those of retinal size and depth {cite:p}`Lu2025human`. A generative image-to-EEG model reproduced canonical phenomena such as the N170 {cite:p}`Lu2026scalable`.

Some studies anchor interpretation in signals other than scalp EEG. Decoding networks for intracranial EEG specialised into amplitude-only, phase-only and mixed units that matched motor-cortical topology under ablation {cite:p}`Hammer2022interpretable`. End-to-end decoders of raw LFP outperformed spectral feature sets, especially when the relevant features were not captured by predefined bands {cite:p}`Rodriguez2023potential`. An interpretable architecture decoded subcortical BOLD signals from EEG {cite:p}`Kovalev2022fmri`. A recurrent encoder of MEG word responses captured modulation by pre-stimulus alpha that linear encoders missed {cite:p}`Chehab2021deep`. Full-epoch decoding with permutation feature importance recovered the same spatiotemporal information as sliding-window MVPA {cite:p}`Csaky2023interpretable`. A source-level alpha decoder trained per participant refined conventional lateralisation contrasts {cite:p}`Magosso2026cortical`, and a source-reconstructed interaction network was designed to learn pairwise regional representations {cite:p}`Mahjoory2024convolutional`.

:::{admonition} Evidence Conflict
:class: warning
**Do topographically plausible attributions validate what an EEG foundation model has learned?** {cite:t}`Ma2026eeg` attributed the decisions of pretrained EEG foundation models on resting-state depression data and reported that the occipital pattern for healthy controls aligns with the physiology of resting-state EEG, presenting this alignment as support for clinical interpretability. {cite:t}`Trocellier2026visual` showed, in cued motor imagery, that including the visual-cue onset in the epoch raised the accuracy of DeepConvNet and the REVE foundation model. Attribution maps revealed reliance on early parietal, probably cue-evoked, potentials rather than sensorimotor ERD/ERS. A plausibility reading of the maps would not have detected that confound. The tasks differ (resting-state clinical versus cued motor imagery), so the disagreement concerns the evidential status of attribution maps, not a shared dataset. It remains open. Both studies are disputed. For the foundation-model claim in {cite:t}`Trocellier2026visual`: random-init control not reported; subject-identity confound not reported; split-protocol match contradicted, because the CSP+LDA comparator was evaluated within-subject and the deep models cross-subject; baseline artefacts not reported; release not reported.
:::

(sec-10-confounds)=
## Confounds: when the model decodes something other than the brain

The clearest lesson of the period is that a high accuracy can be produced by signals that are not neural, or not task-related. Confound studies make this point by manipulation rather than by inspection: they remove or reverse the suspected confound and measure what is left. Apart from two foundation-model studies that use named benchmarks, every accuracy in this section comes from an author-defined protocol. None is comparable with the MOABB or Open EEG Bench results discussed in {ref}`sec-02-harnesses` and {ref}`sec-bci-motor-imagery`. {numref}`fig-sec10-confound-inflation` groups these within-paper contrasts by manipulation family. Each paper is drawn in its own units, because the magnitudes are not comparable across rows.

The block-design controversy over visual object decoding is the landmark case. {cite:t}`Palazzo2021decoding` reported that an EEG-ChannelNet encoder decoded 40 ImageNet classes at 48.1% test accuracy, against 31.9% for EEGNet, from block-design recordings (pooled; author-defined protocol). {cite:t}`Li2018training` had already argued that the high accuracy of the original block-design study came from classifying long-term activity associated with a block, even when the block contained stimuli of different classes. With high-pass filtering, accuracy on those data dropped to 32.4% at 14 Hz, 29.8% at 10 Hz and 29.7% at 5 Hz (pooled; author-defined). {cite:t}`Ahmed2022confounds` re-analysed the block-design data and new recordings. EEGChannelNet, EEGNet and SyncNet reached high accuracy only when training and test trials shared a block. Under leave-one-subject-out splits, randomised-trial designs or cross-run tests with a different stimulus order, accuracy fell to chance for all classifiers, and block indices were as decodable as class labels.

:::{margin} Provenance
**Source:** "Note that accuracy drops to chance for all classifiers." {cite:p}`Ahmed2022confounds`
**Replication:** disputed (the original block-design result is contested by three re-analyses)
:::

New randomised recordings confirm how little remains once the block confound is removed. With 1,000 presentations per class from a single subject, only an SVM and a 1D CNN reached statistically significant above-chance accuracy, at 5.0% and 5.1% against a 40-class chance level of 2.5%. An LSTM reached 2.2%, a k-NN 2.1% and an MLP 2.5% (within-subject; author-defined) {cite:p}`Ahmed2021object`. On a confound-free rapid-event dataset, EEGNet reached 7.0% on single randomised trials, statistically above chance, while EEGChannelNet and SyncNet were at chance (within-subject; author-defined) {cite:p}`Bharadwaj2023still`. Training and testing on aggregated supertrials brought EEGNet and SyncNet above chance but not EEGChannelNet.

:::{admonition} Evidence Conflict
:class: warning
**Is 40-class visual object category decodable from scalp EEG?** {cite:t}`Palazzo2021decoding` reports 48.1% accuracy from block-design recordings with an image-disjoint pooled split. {cite:t}`Ahmed2022confounds` shows that under leave-one-subject-out splits (test blocks differ from training blocks), randomised-trial designs and cross-run tests, every classifier including EEGChannelNet falls to chance. It attributes the original accuracy to block and temporal-order confounds rather than stimulus category. The disagreement is about split protocol and acquisition design, that is, about what the reported number measures. It is resolved by method: the confound-controlled designs answer the question the block design could not, and none of those discussed above reproduced the block-design accuracy. The related dispute between {cite:t}`Palazzo2021decoding` and {cite:t}`Li2020perils` is recorded as unresolved in {ref}`sec-input-representations-preprocessing`. The two numbers are not comparable, because they come from different datasets and different split protocols (pooled versus cross-subject and randomised designs). Both studies are disputed.
:::

The same logic extends beyond visual decoding. Re-running models from 16 publications on a dataset with repeated stimuli showed that testing on stimuli also seen in training overestimated decoding accuracy by 4.46–7.42% {cite:p}`Kilgallen2025repeated`. The overestimation grew by 0.26% per 1% gain in accuracy under the confound, so reported improvements were overstated by a factor of about 1.35. The split protocol of the re-runs is not stated, and the protocol is author-defined. In auditory attention decoding, block design enhanced the coherence of neural responses but produced a significant accuracy drop when moving to a non-block dataset {cite:p}`Yan2025overestimated`. For encoding models, stimulus-specific cross-validation with repeated stimuli produced spurious above-chance prediction for uninformative null features {cite:p}`Kim2026stimulus`. The null accuracies there (maximum null accuracy r = 0.052, maximum average null accuracy r = 0.056) exceeded the true held-out prediction accuracy (max r = 0.047), with topographies that mimicked genuine encoding results.

Temporal correlation creates a related trap in clinical prediction. Simple networks trained on arbitrary fake seizure labels, decoupled from biology, reached accuracy comparable to real labels, because EEG contains slow, temporally correlated noise that random splits of bulk-labelled windows let a model learn {cite:p}`West2023machine`. In a neurophysiological classification task, peak F1 dropped from 98.53% under stratified k-fold, which leaked, to 60.38% for a CNN under group k-fold at trial level (split class unclear; author-defined) {cite:p}`Nanayakkara2026automating`. The ordering of explanations matters here. When accuracy is inflated by leakage, even a faithful attribution map describes how the model uses the leak, not neural physiology.

Non-neural physiology provides a second family of shortcuts. Artefact components of the EEG were more informative for decoding movement class than cleaned brain components, at 70% and 81% against 56% and 69% for two feature methods (within-subject; author-defined) {cite:p}`McDermott2021artifacts`. In joint EEG–EMG decoding of grasp properties under leave-one-subject-out evaluation, EEG-only decoding was near chance for weight (0.34–0.37) while EMG-only decoding reached 0.712 (cross-subject; author-defined) {cite:p}`PintoNeto2026architecture`. Cardiac artefacts leaked into a CNN that detects sex from clinical EEG, and balanced accuracy dropped to 74% ± 2% after artefact removal (cross-subject; author-defined) {cite:p}`Jochmann2023sex`. Seizure detectors trained across patients relied mainly on EEG amplitude, and high-gamma content in maximised inputs may reflect amplitude conservation or movement artefacts {cite:p}`Gabeff2021interpreting`. A vision transformer for hippocampal interictal discharges relied on sharp-edge, artefact-like features rather than ripple-band features {cite:p}`Zhang2025dissociating`. Interpretation of a compact drowsiness network revealed alpha spindles and theta bursts, but also EMG and eye-movement confounds, as decision features {cite:p}`Cui2023eeg, Cui2022compact`.

Task design supplies a third family. In cued motor imagery, including the visual-cue onset in the epoch inflated deep-network accuracy, and attribution showed the model relying mainly on early parietal activations, most likely cue-related visual evoked potentials {cite:p}`Trocellier2026visual`. The same study reports that cue placement alone changes accuracy {cite:p}`Trocellier2026visual`, whereas a transformer reports 85.26% on BCI IV-2b (cross-subject; author-defined) from standard cue-locked epochs with no cue-free control {cite:p}`Zhang2023mi`. Whether such motor-imagery accuracies reflect imagery or visual-cue processing remains open. Attention-aware LRP applied to the LaBraM foundation model exposed a Clever-Hans strategy on PhysioNet motor imagery, with reliance on task-correlated ocular signals rather than motor correlates {cite:p}`Bexten2026clever`. In priming, much of EEGNet's classification was driven by latency jitter and latency shifts; after latency correction, residual performance reflected topographic differences, and genuine amplitude differences had no significant influence {cite:p}`Li2024assessing`. Accuracy dropped from 71% after the first correction step to 69% after synchronising within-subject latencies (pooled; author-defined). On paired clinical EEG, a linear head fitted while the recording reference co-occurred with diagnosis lost substantial AUROC when only that association was reversed {cite:p}`Mussabayeva2026physiotrace`. Removing a localised reference subspace restored control-level behaviour. Its within-paper regimes share records, labels, embeddings and heads, so split-protocol match is reported; the other checklist items are not.

:::{figure} ../figures/fig_sec10_confound_inflation.png
:name: fig-sec10-confound-inflation
:width: 100%
**Confound and artefact contrasts within papers.** Panel A: stimulus and block-design confounds. 40-class accuracy from block-design EEG {cite:p}`Palazzo2021decoding` and from randomised-trial recordings {cite:p}`Bharadwaj2023still, Ahmed2021object`, drawn as separate datasets with a 2.5% chance line; repeated-stimulus overestimation {cite:p}`Kilgallen2025repeated`; a block versus non-block drop reported without a number {cite:p}`Yan2025overestimated`. Panel B: artefact removal, each paper in its own native units with its direction of effect: F1 gain after ICA {cite:p}`Hu2025ica`, no change with CNN artefact rejection {cite:p}`VanStigt2023effect`, balanced accuracy after cardiac-artefact removal (the pre-removal value is not drawn) {cite:p}`Jochmann2023sex`, accuracy of a REVE-base LoRA model in healthy participants with and without artefact subspace reconstruction (ASR) {cite:p}`Nguyen2026lightweight`, and mean rank of fixed versus learnable ASR {cite:p}`Sarkar2026nasr`. Panel C: latency intervention {cite:p}`Li2024assessing`; the aperiodic-flattening drop of {cite:t}`Bindra2026spectral` is noted without its value because its dataset label (TUAB versus sleep–wake) is unverified. Panel D: pretraining-manifest leakage on TUAB under the EEG-FM-Bench protocol {cite:p}`Yu2026neural`. Marker shape and colour encode split protocol. One source row was excluded because its underlying finding did not pass verification, and the EEG versus EMG modality ablation of {cite:t}`PintoNeto2026architecture` is not drawn because it is not a confound manipulation. The {cite:t}`Hu2025ica` value comes from a study whose tabulated n counts decoders, not participants; the {cite:t}`Nguyen2026lightweight` values come from its healthy-participant dataset (EEGMMIDB), not from its 30-participant stroke cohort. Only within-paper differences are drawn; no cross-paper scale, average or pooled estimate is shown. Each row is a within-paper contrast in that paper's own metric and units (accuracy, balanced accuracy, F1, mean rank); magnitudes are not comparable across rows and are not pooled or averaged. {cite:t}`Palazzo2021decoding` (block design, 55–95 Hz band only, pooled split with images held out) and {cite:t}`Bharadwaj2023still`/{cite:t}`Ahmed2021object` (randomized trials, within-subject, different recordings) differ in dataset, frequency band and split protocol as well as in the block confound; chance is 2.5%. Panels C and D use truncated y-axes, and each prints its absolute change. Split protocols differ (pooled: {cite:t}`Palazzo2021decoding`, {cite:t}`Li2024assessing`; within-subject: {cite:t}`Bharadwaj2023still`, {cite:t}`Ahmed2021object`, {cite:t}`Sarkar2026nasr`; cross-subject: {cite:t}`PintoNeto2026architecture`, {cite:t}`VanStigt2023effect`, {cite:t}`Jochmann2023sex`, {cite:t}`Nguyen2026lightweight`; defined by a named benchmark or an official dataset split: {cite:t}`Yu2026neural` (EEG-FM-Bench) and {cite:t}`Bindra2026spectral` (official TUAB train/evaluation split); unstated: {cite:t}`Kilgallen2025repeated`, {cite:t}`Yan2025overestimated`, {cite:t}`Hu2025ica`). {cite:t}`Yan2025overestimated` reports only a significant drop with no number; the +27.90 of {cite:t}`Hu2025ica` is an average F1 improvement in healthy motor execution that may be relative; {cite:t}`Sarkar2026nasr` is a mean rank where lower is better.
:::

:::{dropdown} 📓 Figure code
```python
import sys
sys.path.insert(0, '.')
import textwrap
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from shared_style import (COLORS, SPLIT_COLORS, SPLIT_MARKERS, DIRECTION_COLORS,
                          apply_style_print, save_figure)
apply_style_print()
df = pd.read_csv('../data/fig_sec10_confound_inflation_data.csv')
print('rows in data file:', len(df))
print(df.groupby(['panel', 'plot_kind']).size().to_string())
print('flagged rows:', df.loc[df.audit_row_status.fillna('') != '', 'cite_key'].tolist())

# ---

def row(key):
    return df.loc[df.cite_key == key].iloc[0]

def mk(r):
    s = r.split_plot
    return dict(marker=SPLIT_MARKERS[s], color=SPLIT_COLORS[s], markeredgecolor='black',
                markeredgewidth=0.5, markersize=6, linestyle='none')

fig = plt.figure(figsize=(7.6, 10.2))
gs = fig.add_gridspec(4, 5, height_ratios=[1.2, 1.15, 1.1, 0.35], hspace=1.35, wspace=1.2)

# ---- Panel A: stimulus / block-design confounds ----
axA = fig.add_subplot(gs[0, 0:3])
a_keys = ['Palazzo2021decoding', 'Bharadwaj2023still', 'Ahmed2021object']
for i, k in enumerate(a_keys):
    r = row(k)
    axA.hlines(i, 0, 62, color=COLORS['gray_300'], lw=0.6, ls=':', zorder=0)  # row guide only; values drawn as points, not bars
    axA.plot(r.arm_a_value, i, **mk(r))
    flag = ' (flag: garbled source sentence)' if str(r.audit_row_status) == 'flag_only' else ''
    axA.text(r.arm_a_value + 1.2, i, f'{r.value_verbatim.split(" ")[0]}{flag}', va='center', fontsize=8)
axA.axvline(2.5, color='black', ls=':', lw=1)
axA.text(3.2, -0.55, 'chance 2.5%', fontsize=8, va='bottom')
axA.set_ylim(2.5, -0.8)
axA.set_yticks(range(len(a_keys)))
axA.set_yticklabels([f'{row(k).label}\n{row(k).arm_a_label}' for k in a_keys], fontsize=8)
axA.set_xlim(0, 62)
axA.set_xlabel('40-class accuracy (%)')
axA.set_title('A  Stimulus / block-design confounds\n(separate datasets; not one manipulation)', loc='left', fontsize=9, fontweight='bold')

axA2 = fig.add_subplot(gs[0, 3:5])
r = row('Kilgallen2025repeated')
axA2.hlines(0, r.arm_a_value, r.arm_b_value, color=SPLIT_COLORS[r.split_plot], lw=4)
axA2.plot([r.arm_a_value, r.arm_b_value], [0, 0], **mk(r))
axA2.text((r.arm_a_value + r.arm_b_value) / 2, 0.28, f'{r.value_verbatim}\noverestimated', ha='center', fontsize=8)
axA2.text(0.2, 1.15, f"{row('Yan2025overestimated').label}:\nsignificant drop, block to\nnon-block design (no number)",
          fontsize=8, va='center', color=COLORS['gray_700'])
axA2.set_ylim(-0.6, 1.7)
axA2.set_yticks([0])
axA2.set_yticklabels([r.label], fontsize=8)
axA2.set_xlim(0, 10)
axA2.set_xlabel('accuracy points overestimated')
axA2.set_title('repeated-stimulus confound', loc='left', fontsize=9)

# ---- Panel B: artefact removal, one mini-axis per paper in native units ----
b_keys = ['Hu2025ica', 'VanStigt2023effect', 'Jochmann2023sex', 'Nguyen2026lightweight', 'Sarkar2026nasr']
for j, k in enumerate(b_keys):
    ax = fig.add_subplot(gs[1, j])
    r = row(k)
    if r.plot_kind == 'slope':
        ax.plot([0, 1], [r.arm_a_value, r.arm_b_value], color=COLORS['gray_500'], lw=1)
        ax.plot([0, 1], [r.arm_a_value, r.arm_b_value], **mk(r))
        for x, v in [(0, r.arm_a_value), (1, r.arm_b_value)]:
            ax.text(x, v, f' {v:g}', fontsize=8, va='bottom', ha='center')
        lo, hi = sorted([r.arm_a_value, r.arm_b_value])
        pad = max((hi - lo) * 0.8, abs(hi) * 0.04)
        ax.set_ylim(lo - pad, hi + pad * 1.6)
        ax.set_xticks([0, 1]); ax.set_xticklabels([r.arm_a_label, r.arm_b_label], rotation=35, ha='right', fontsize=8)
        if not r.higher_is_better:
            ax.invert_yaxis()
    elif r.plot_kind == 'change':
        ax.annotate('', xy=(0.5, r.change_value), xytext=(0.5, 0),
                    arrowprops=dict(arrowstyle='-|>', color=DIRECTION_COLORS['gain'], lw=1.5))
        ax.plot(0.5, r.change_value, **mk(r))
        ax.text(0.62, r.change_value, f'+{r.change_value:.2f}', fontsize=8, va='center')
        ax.axhline(0, color='black', lw=0.6)
        ax.set_ylim(-4, 36); ax.set_xlim(0, 1.4)
        ax.set_xticks([0.5]); ax.set_xticklabels(['after vs before ICA'], rotation=35, ha='right', fontsize=8)
    elif r.plot_kind == 'after_only':
        ax.errorbar(1, r.arm_b_value, yerr=r.arm_b_err, color='black', capsize=3, lw=0.8)
        ax.plot(1, r.arm_b_value, **mk(r))
        ax.annotate('dropped to', xy=(1, r.arm_b_value + 2.5), xytext=(0.15, r.arm_b_value + 7),
                    arrowprops=dict(arrowstyle='-|>', color=DIRECTION_COLORS['drop'], lw=1.2), fontsize=8)
        ax.text(1.08, r.arm_b_value, f' {r.arm_b_value:g}', fontsize=8, va='center')
        ax.set_ylim(64, 86); ax.set_xlim(-0.2, 1.6)
        ax.set_xticks([1]); ax.set_xticklabels([r.arm_b_label], rotation=35, ha='right', fontsize=8)
    ax.set_ylabel(textwrap.fill(r.unit, 22), fontsize=8)
    d = r.direction.split(' (')[0]
    dcol = DIRECTION_COLORS.get('gain' if 'gain' in d or 'better' in d else ('drop' if 'drop' in d else 'no change'))
    ax.set_title(textwrap.fill(r.label, 22) + f'\n[{textwrap.fill(d, 18)}]', fontsize=8, color=dcol)
    if j == 0:
        pos = ax.get_position()
        fig.text(0.07, pos.y1 + 0.062, 'B  Artefact removal (each paper in its own native units; direction varies)',
                 fontsize=9, fontweight='bold')

# ---- Panel C: spectral / latency interventions ----
axC = fig.add_subplot(gs[2, 0:2])
r = row('Li2024assessing')
axC.plot([0, 1], [r.arm_a_value, r.arm_b_value], color=COLORS['gray_500'], lw=1)
axC.plot([0, 1], [r.arm_a_value, r.arm_b_value], **mk(r))
for x, v in [(0, r.arm_a_value), (1, r.arm_b_value)]:
    axC.text(x, v + 0.4, f'{v:g}', ha='center', fontsize=8)
axC.set_xticks([0, 1]); axC.set_xticklabels([r.arm_a_label, r.arm_b_label], rotation=0, ha='center', fontsize=8)
axC.set_ylim(64, 76); axC.set_xlim(-0.4, 1.4)
axC.text(0.5, 0.06, f'change {r.arm_b_value - r.arm_a_value:+g} points; y-axis starts at 64'.replace('-', '\u2212', 1), transform=axC.transAxes, ha='center', fontsize=7.5, color=COLORS['gray_700'])
axC.set_ylabel(r.unit, fontsize=8)
axC.set_title(f'C  Spectral / latency interventions\n{r.label} [drop]', loc='left', fontsize=9, fontweight='bold')
rb = row('Bindra2026spectral')
axC.text(0.0, -0.58, f'{rb.label}: aperiodic flattening lowers balanced accuracy;\nvalue not drawn (flag: dataset label TUAB vs sleep-wake unverified)',
         transform=axC.transAxes, fontsize=8, va='top', color=COLORS['gray_700'])

# ---- Panel D: pretraining leakage ----
axD = fig.add_subplot(gs[2, 3:5])
r = row('Yu2026neural')
axD.plot([0, 1], [r.arm_a_value, r.arm_b_value], color=COLORS['gray_500'], lw=1)
axD.plot([0, 1], [r.arm_a_value, r.arm_b_value], **mk(r))
for x, v in [(0, r.arm_a_value), (1, r.arm_b_value)]:
    axD.text(x, v + 0.12, f'{v:g}', ha='center', fontsize=8)
axD.set_xticks([0, 1]); axD.set_xticklabels([r.arm_a_label, r.arm_b_label], rotation=20, ha='right', fontsize=8)
axD.set_ylim(82.0, 84.6); axD.set_xlim(-0.4, 1.4)
axD.text(0.5, 0.06, f'change {r.arm_b_value - r.arm_a_value:+.2f} points; y-axis starts at 82'.replace('-', '\u2212', 1), transform=axD.transAxes, ha='center', fontsize=7.5, color=COLORS['gray_700'])
axD.set_ylabel(textwrap.fill(r.unit, 22), fontsize=8)
axD.set_title(f'D  Pretraining-manifest leakage\n{r.label} [drop; named benchmark]', loc='left', fontsize=9, fontweight='bold')

# ---- legend / note ----
axL = fig.add_subplot(gs[3, :]); axL.axis('off')
handles = [Line2D([], [], marker=SPLIT_MARKERS[s], color=SPLIT_COLORS[s], markeredgecolor='black',
                  markeredgewidth=0.5, linestyle='none', markersize=6, label=('unclear or benchmark-defined' if s == 'unclear' else s))
           for s in ['pooled', 'within-subject', 'cross-subject', 'unclear']]
axL.legend(handles=handles, title='split protocol (colour + marker)', ncol=4, loc='upper center', frameon=False)
axL.text(0.5, -0.45, 'Not drawn: Pinto Neto 2026 (EEG vs EMG modality ablation, not a confound manipulation).',
         ha='center', transform=axL.transAxes, fontsize=8, color=COLORS['gray_700'])

# ---

save_figure(fig, '../fig_sec10_confound_inflation.png')
print('saved ../fig_sec10_confound_inflation.png')
```
:::

The figure supports a narrower claim than the one usually made. For stimulus and block-design confounds, controlling the confound lowers reported performance in every case shown. For artefact handling, the direction is mixed, as the next subsection shows. Only the first family supports the statement that removing a confound lowers accuracy.

(sec-10-artefact-handling)=
## Artefact removal is not a neutral preprocessing step

Whether deep networks need artefact removal at all is a contested question, and the evidence points in three directions. Artefact handling as a preprocessing choice is treated in {ref}`sec-input-representations-preprocessing`. Large gains have been reported. ICA-based removal improved F1 by averages of 27.90% for a CNN, 22.06% for an LSTM and 28.38% for CEBRA in healthy motor execution, and by 18.90%, 21.04% and 25.84% in motor imagery after stroke {cite:p}`Hu2025ica`. The split protocol is not stated, and the values come from the abstract. Null results have also been reported. A CNN abnormal-versus-normal classifier on clinical EEG reached 84% bootstrap test accuracy with and without upstream CNN-based artefact rejection (cross-subject; author-defined) {cite:p}`VanStigt2023effect`. Adding ICA and notch filtering to a visual-EEG transformer pipeline suppressed noise without changing decoding accuracy {cite:p}`Elichatiti2026effects`.

Drops have been reported too, and they are informative. For a REVE-base model with LoRA adaptation, ASR preprocessing reduced motor-imagery accuracy in healthy participants from 0.957 to 0.896 (cross-subject; author-defined) {cite:p}`Nguyen2026lightweight`. None of the five foundation-model checklist items is reported for that study. In age and sex prediction, basic rejection of noisy channels and segments improved performance, but additional ICA-based removal of muscle and eye artefacts consistently decreased it {cite:p}`Bomatter2024machine`. This finding is replicated. Peripheral signals there were themselves predictive of age and sex, though they accounted for only a fraction of the performance attributable to brain signals. In that study, the drop after artefact removal indicates that the removed peripheral signals carried label information. A drop can also reflect loss of neural signal, or, as the authors of the ASR result above interpret it, a change in signal distribution unfavourable to pretrained pipelines {cite:p}`Nguyen2026lightweight`, so the direction of a change alone does not identify its cause. Learnable artefact layers sit between these positions: all learnable ASR variants outperformed fixed ASR in mean rank, 2.31 against 3.56, on a four-subject motor-imagery dataset {cite:p}`Sarkar2026nasr`. The split is reported as a temporal within-subject split.

:::{admonition} Evidence Conflict
:class: warning
**Does ICA-based artefact removal improve deep EEG decoding?** {cite:t}`Kang2024see` tested Infomax and AMICA decompositions with ICLabel or MARA rejection across motor-imagery, memory-formation and visual-memory datasets, for two CNNs and an LSTM. Differences were significant for many participants, but the overall benefit for final performance metrics was not clear (within-subject; author-defined). {cite:t}`Hu2025ica` reports F1 gains of 27.90% (CNN), 22.06% (LSTM) and 28.38% (CEBRA) after ICA-based removal in healthy motor execution. The studies differ in rejection method, window length, metric, population (stroke patients in one arm of {cite:t}`Hu2025ica`) and in an unstated split in {cite:t}`Hu2025ica`, so the gains are not directly comparable. A third study found no benefit of CNN-based artefact rejection for clinical abnormal-EEG classification {cite:p}`VanStigt2023effect`. The disagreement is open. All three studies are disputed. A further tension with the ASR drop reported for a pretrained foundation model {cite:p}`Nguyen2026lightweight` is not attributable to any single factor, because removal method, model family, task and split all differ.
:::

One untested reconciling hypothesis is that the effect of removal depends on whether the artefact is correlated with the label. Where label-correlated artefacts were shown, removal lowered accuracy and exposed a shortcut {cite:p}`Jochmann2023sex, Bomatter2024machine`. The null results {cite:p}`VanStigt2023effect, Kang2024see, Elichatiti2026effects` are consistent with the other arm of the hypothesis, but those studies did not measure artefact–label correlation. Large gains may arise when short windows and patient data let artefact and label co-vary in a way that removal disrupts, though this explanation has not been tested directly. Robustness is a separate axis again. Of 288 realistic shifted settings for seizure detectors, 89 produced material degradations, and the failures were rooted in preprocessing choices such as per-recording normalisation {cite:p}`Mohammadi2026robustseiz`. Acquisition problems can corrupt individual subjects in a benchmark dataset and cause model failures for them {cite:p}`Cisotto2024hveegnet`. In sleep scoring, multi-channel multi-modal models offered little improvement over single-channel EEG models {cite:p}`Lu2023channel`. More channels do not guarantee better performance, even when they carry more information.

(sec-10-identity-traits)=
## Subject identity and trait shortcuts

Who a person is can be decoded from EEG with high accuracy, and so can traits such as sex. This makes identity and traits candidate shortcuts for any label that correlates with them. Identity encoded in embeddings is discussed in {ref}`sec-transfer-generalisation`. Resting-state power spectra re-identified individuals from 2-s samples on a different day with a limited loss in accuracy relative to same-day classification (within-subject, cross-day; author-defined) {cite:p}`Hommelsen2022robustness`. The decision rules relied on features distributed across bands and channels rather than a narrow, spurious signature. In resting-state MEG, a participant-agnostic model trained without identity labels differentiated participants from segments as short as 14 s and generalised above chance across sessions {cite:p}`Lapatrie2026unsupervised`. Sex prediction is similarly strong: EEGNet and InceptionNetwork reached per-subject accuracies of 90.5% (± 1.6) and 90.7% (± 2.4) on a test set of 356 subjects (cross-subject; author-defined) {cite:p}`Tveter2024advancing`. Earlier CNNs reached 81% {cite:p}`VanPutten2018predicting` and 85.1% per subject by majority voting, the latter for the model whose features {cite:t}`Truong2021assessing` analyse, both cross-subject under author-defined protocols.

Evaluation protocol decides how much of this identity signal reaches a reported number. Within-session evaluation of EEG biometrics gave equal error rates down to 0, while cross-session evaluation of the same features gave rates above 30 {cite:p}`Holler2026stability`. Strict trial-level partitioning that prevents window and event overlap is needed to avoid optimistic cross-session biometric estimates {cite:p}`Chen2026interpretable`. In ADHD classification, an SVM on hand-engineered spectral features dropped from 90.0% under segment-wise validation to 65.6% under subject-wise validation. A CNN on raw EEG dropped only from 75.2% to 72.7%, a non-significant change {cite:p}`Geethapriya2026subject`. Both protocols are author-defined, and the two models' numbers are comparable only within each protocol. Identity and task information can also occupy different spectral components. Delta-band features reached 86.9% for task discrimination but only 15.6–23.6% for person authentication, while broadband features showed the opposite pattern (within-subject; author-defined) {cite:p}`Ovi2026frequency`.

Whether identity helps or hurts task decoding is not settled. Embeddings trained to separate both subjects and motor-imagery classes showed a non-significant trend towards better class separation than embeddings trained on classes alone {cite:p}`Guetschel2023embedding`. The small subject pool prevented confirmation. Generalisation across datasets is a harder test than generalisation across subjects. Deep brain-age models under leave-one-dataset-out validation reached Pearson correlations between 0.10 and 0.84 depending on the held-out dataset (cross-dataset; author-defined) {cite:p}`Tveitstol2026assessing`. Few of the clinical decoders whose attributions are discussed above report balancing or testing for sex or age shortcuts; one dementia study checked that its saliency-derived biomarkers did not correlate with age {cite:p}`Lopes2023using`. Sex, however, is decodable from the same kind of recordings. A disease-specific attribution map cannot be read as disease physiology until that shortcut has been excluded.

(sec-10-spectral-shortcuts)=
## Spectral shortcuts and the magnitude of perturbations

Band-removal and band-stop analyses are the most common causal-looking evidence that a model relies on a physiological rhythm. Two 2026 audits show that this evidence can be inflated. {cite:t}`Bindra2026spectral` flattened the aperiodic spectral structure of the inputs to EEG and ECG models. High-performing models relied on broadband aperiodic structure rather than on the oscillatory or morphological biomarkers invoked to interpret them, and the reliance was task-dependent. EEGNet dropped by 0.437 balanced-accuracy points after flattening; the dataset to which this value belongs is not verified (split unclear; author-defined). Six of seven foundation-model audits showed significant aperiodic reliance. {cite:t}`Cao2026perturbation` showed that matching alpha and sham notch interventions on input distortion substantially reduced the apparent preference of sparse-autoencoder latents for alpha removal, to a mean ratio of 1.42, while leaving a residual difference.

:::{margin} Provenance
**Source:** "Using EEG foundation models as a controlled case study, we show that directly matching target and control perturbations on input distortion substantially reduces the apparent preference of SAE latents for alpha removal, while leaving a smaller residual sensitivity that varies across configurations." {cite:p}`Cao2026perturbation`
**Replication:** single study, unreplicated
:::

:::{admonition} Evidence Conflict
:class: warning
**Does band-removal perturbation show that a model relies on a physiological rhythm?** {cite:t}`Lin2026leveraging` applied band-stop filtering to the inputs of a LaBraM-based dementia classifier and found ROC-AUC drops of 8.91% for alpha and 7.85% for theta (cross-subject; author-defined). It read this reliance as capturing spectral slowing, a clinical hallmark of Alzheimer's disease, without controlling how much each band-stop distorts the input. {cite:t}`Cao2026perturbation` shows that, for frozen EEG foundation backbones, matching alpha and sham interventions on input distortion substantially reduces the apparent alpha preference. Uncontrolled band-removal effects therefore partly measure perturbation magnitude. A related cross-task tension comes from the aperiodic-flattening audit of {cite:t}`Bindra2026spectral`, which found aperiodic reliance in six of seven foundation models. The conflict is open; neither main study has been independently replicated. Foundation-model checklist for {cite:t}`Lin2026leveraging`: random-init control not reported; subject-identity confound not reported; split-protocol match reported, since baselines used the same subject-independent five-fold framework; baseline artefacts not reported; release not reported.
:::

The bias towards aperiodic and low-frequency content may originate in pretraining objectives. Reconstruction-based EEG foundation models encoded aperiodic and low-frequency information preferentially, on both synthetic and real BCI data {cite:p}`Kommineni2026aperiodic`. This bias made embeddings cluster by subject rather than by task, which explains their weak linear-probe performance. That finding is replicated. A frequency-balanced masked autoencoder that counteracts low-frequency bias achieved state-of-the-art results on 24 of 41 downstream tasks of its benchmark {cite:p}`Yu2026understanding`; none of the five checklist items is reported. BrainCodes, by contrast, showed greater sensitivity to oscillatory components than to the aperiodic slope, compared with other models {cite:p}`Avramidis2026braincodes`. In a clinical dementia task, excluding delta-band activity improved classification from 72.96% to 74.23% (cross-subject; author-defined), attributed to delta activity obscuring disease-relevant dynamics in eyes-open EEG {cite:p}`Kang2025cnn`. An occlusion analysis of preparatory activity attributed predictive information to arrhythmic broadband activity rather than oscillations {cite:p}`Kaboodvand2024preparatory`, and Shapley analyses of age prediction ranked aperiodic offset among the leading features {cite:p}`An2025eeg`. Aperiodic structure is not merely a nuisance. But a claim that a model uses a rhythm needs a control that separates the rhythm from the broadband spectrum.

(sec-10-fm-probing)=
## Probing what foundation models represent

Probing is how the field has begun to ask what pretrained EEG encoders represent; the pretraining objectives themselves are reviewed in {ref}`sec-self-supervised-foundation-models`. The two studies singled out here as landmarks probe different things. {cite:t}`Guetschel2026masking` compared masked autoencoding and JEPA objectives across mask geometries. The two objectives agreed on which geometries help and which do not. They shared an optimum at moderate spatial radius and short temporal length, and three failure modes: single-channel blocks, full-channel blocks and most long temporal blocks. The evaluation used Open EEG Bench. Checklist: random-init control, subject-identity confound, split-protocol match, baseline artefacts and release all not reported. {cite:t}`Ma2025codebrain` reported that codes learned by the CodeBrain tokeniser align with K-complexes and sleep spindles, the hallmark waveforms of N2 sleep. Its decoupled codebook achieved the highest class-specific token ratios, 54.7% on ISRUC_S3 and 46.4% on FACED (split unclear; author-defined). A token ratio is not a decoding accuracy and is not comparable with benchmark scores. Checklist: all five items not reported. Both are single studies.

:::{margin} Provenance
**Source:** "First, MAE and JEPA agree on which mask geometries help and which do not: a shared optimum at moderate spatial radius and short temporal length, and three shared failure modes (single-channel blocks, full-channel blocks, and most long temporal blocks)." {cite:p}`Guetschel2026masking`
**Replication:** single study, unreplicated
:::

Probing studies agree that foundation-model representations contain more than downstream accuracy reveals, and that this content is not always used. Three EEG foundation models recovered most of a hand-crafted clinical feature catalogue: 648 of 945 model–task–feature units (68.6%) were representation-causal, and confirmed features recovered 79.3% of the advantage over a random-feature baseline on average {cite:p}`Tang2026eeg`. Recovery ranged from about 0.99 for depression to about 0.56 for stress. Checklist for {cite:t}`Tang2026eeg`: split-protocol match reported (published subject-level partitions); the other four items not reported. Permuting LaBraM's positional codes displaced its embeddings heavily yet reduced motor-imagery accuracy by only 1.2 points {cite:p}`Avramidis2026probing`. In this one model, positional information that strongly shapes the representation was not needed for the motor-imagery decision. Sparse-autoencoder steering produced entangled degradation, for example of psychiatric medication in a SleepFM layer and of age in a LaBraM layer {cite:p}`LehnSchioler2026mechanistic`. Embedding similarity and probe robustness to montage reduction dissociated across four foundation models, and the readout mattered as much as the encoder {cite:p}`Steglich2026representational`.

Attribution of foundation models raises the same validation problem as attribution of task-specific networks. Attribution maps of several EEG foundation models emphasised task-appropriate regions, such as central and centroparietal electrodes for motor tasks and occipital sites for ERPs {cite:p}`Sirca2026accuracy`. In the same study, flatten pooling narrowed the head-only gap with EEGNet to 1.6–3.0 percentage points for the strongest models (cross-subject; author-defined). Frozen first-layer attention weights of a single REVE head, used as connectivity-like features, were competitive with fully fine-tuned foundation models on SEED-IV under leave-one-subject-out evaluation {cite:p}`Arvanitopoulos2026probing`. The most discriminative edges were frontal. Enhanced signals from a LaBraM-based framework raised the Spearman correlation between channel rankings and an emotion-related reference topography from 0.41 to 0.62 {cite:p}`Dong2026bridging`. A video-JEPA model's attention aligned with clinically meaningful features {cite:p}`Hojjati2025video`. A Riemannian foundation model offered ellipsoid visualisations and reconstruction from embeddings {cite:p}`Chen2025mendr`. DeeperBrain's learned spatial pattern was described as a smooth, isotropic diffusion pattern in contrast to a compared model {cite:p}`Wang2026deeperbrain`. A mixture-of-experts model reported strong results across 12 benchmarks {cite:p}`Xiong2026prise`. An automatically synthesised pipeline aligned backbone choices with each dataset's nuisance structure {cite:p}`Wang2026neuroweaver`. LLM-aligned training produced readable summaries of seizure-detection reasoning {cite:p}`Riazi2025llm`, and a language-model approach reached an AUROC of 0.86 when trained on 2% of available data (split unclear; author-defined) {cite:p}`Kim2025eeg`. The checklist records of the nine foundation-model papers in this paragraph show one pattern. Only {cite:t}`Xiong2026prise` report a random-init comparison. {cite:t}`Chen2025mendr` disclose that downstream data are subsets of the pretraining corpus but run no subject-identity analysis, and their split-protocol match is contradicted because baseline numbers were quoted from other studies. None of the nine reports baseline artefacts or release. The interpretability claims are therefore no better controlled than the performance claims they accompany.

The random-initialisation control is where interpretability and performance questions meet. {cite:t}`Bexten2026clever` found the difference between fine-tuned and from-scratch LaBraM negligible on motor imagery, and its LRP analysis showed that the models used ocular signals. Checklist: random-init control reported; the other four items not reported. {cite:t}`Yu2026neural` reported that neural-state-prediction pretraining kept a positive gain over random-initialisation and weight-permutation controls on most datasets of EEG-FM-Bench. Removing downstream recordings from its pretraining manifest changed balanced accuracy from 83.83 to 82.87 on TUAB, 73.17 to 71.83 on TUEV and 81.17 to 79.88 on TUSL (split unclear; EEG-FM-Bench protocol, a named benchmark outside the MOABB and Open EEG Bench harnesses). Checklist: random-init control reported; pretraining-recording exposure tested, although subject identity itself was not probed; split-protocol match reported; baseline artefacts and release not reported. The two studies use different models, task sets and protocols, so the disagreement is open and task-dependent. Older work already included the control. BrainBERT with fine-tuning gained on average 0.23 AUC over its randomised ablation (random 80/10/10 split; author-defined); its checklist records the random-init control as reported and the other four items as not reported, although the paper links its training code on GitHub {cite:p}`Wang2023brainbert`. BrainCodes performed worse on chance-normalised balanced accuracy when its backbone was initialised from scratch, and worse again when its tokeniser was also replaced by a random one {cite:p}`Avramidis2026braincodes`.

Re-analysis can also remove an apparent adaptation benefit. {cite:t}`Dani2026parameter` reported that parameter-efficient self-supervised adaptation of BIOT and CBraMod improved linear-probe performance by up to +36.2 ROC-AUC points on CHB-MIT (split unclear; author-defined). {cite:t}`Johny2026large` re-ran the released code and an independent pipeline. Once adaptation started from pretrained weights and the probe read the encoder in evaluation mode, the gain on the same split was −0.6 points for BIOT (95% interval −3.8 to +2.6) and +0.01 for CBraMod. The disagreement concerns the baseline configuration, not the dataset or split, and both studies are disputed. Checklist for {cite:t}`Dani2026parameter`: split-protocol match reported; the other four items not reported. {cite:t}`Johny2026large` report a random-init control and attribute the original gain to a configuration in which adaptation started from randomly initialised weights. The disagreement remains open. Transfer analyses of a different kind map which cognitive tasks share representations. Linear-probe transfer across ERP paradigms improved balanced accuracy for MMN by up to 28.3% with ShallowNet (cross-subject; author-defined), while tasks such as LRP and N400 relied on narrow, non-transferable representations {cite:p}`Aristimunha2023evaluating`. Reference and transfer accuracies there shared the same cross-subject splits, so split-protocol match is reported; no random-init control is reported. Pretraining population composition also mattered: a diverse-source checkpoint outperformed a narrow-source one by 12.3 percentage points in balanced accuracy (cross-subject; author-defined) on an epilepsy-versus-mimicker task {cite:p}`Lahiri2026prism`. That paper's split-protocol match is contradicted: it reports that a compared benchmark folds validation into training, and its other checklist items are not reported.

(sec-10-interpretable-by-design)=
## Physiologically informed and interpretable-by-design models

An alternative to explaining a black box after training is to build models whose parameters have physiological meaning. On the architecture dimension, this is the main change since 2018: the baseline's weight and activation analyses have been joined by models whose layers are constrained to filters, bands or covariance structures. The design costs little in accuracy in the studies that test it. xEEGNet, a 168-parameter derivative of ShallowNet with band-pass-constrained kernels, came within 1.5 points of ShallowNet's median weighted accuracy for Alzheimer's classification under nested leave-N-subjects-out validation (cross-subject; author-defined), with 200 times fewer parameters {cite:p}`Zanola2025xeegnet`. EEGminer, with learnable generalised-Gaussian filters and differentiable band, correlation and phase-locking features, reached accuracy similar to conventional and deep-learning comparators on three tasks across two datasets (cross-subject; author-defined) {cite:p}`Ludwig2024eegminer`. GREEN, which combines learnable Gabor wavelets with Riemannian computation, matched or exceeded deep and Riemannian baselines with far fewer parameters. Its alpha-band wavelet recovered the Berger eyes-closed effect {cite:p}`Paillard2025green`.

Sinc and filter-bank front ends are the most common physiologically constrained layers {cite:p}`Borra2020interpretable, Chen2023filter, MayorTorres2021interpretable, Liao2025frequency, Sun2022decision`. Prototype-based networks offer a different kind of transparency. ProtoPMed-EEG outperformed a black-box baseline on both classification and an interpretability metric of neighbourhood consistency {cite:p}`Barnett2024improving`. Disentangled β-VAE representations mapped through SCAN rediscovered a known depression biomarker, the lack of separation between valence conditions that marks anhedonia {cite:p}`Honke2020representation`. A brain-inspired spiking network (NeuCube) is reported to allow opening the black box and extracting spatiotemporal rules {cite:p}`Doborjeh2021deep`. A generative brain network reported firing-rate and connectivity patterns that overlapped with brain-network theories of depression {cite:p}`Hu2025brain`. A graph-Matérn prior for sensor-space generative models lowered spectral divergence on most of eight EEG datasets {cite:p}`Hwang2026sensor`. A physiologically inspired two-stage decoder localised its weighted features to contralateral and then ipsilateral SM1 {cite:p}`Iwama2020scalp`.

Interpretability is also used to change the model, not only to describe it. Grad-CAM-guided frequency filtering raised motor-imagery accuracy by nearly 1% with p < 0.01 over raw EEG (pooled; author-defined) {cite:p}`Yan2021novel`. An attribution-driven training method improved EEGNet by +0.86% and ShallowConvNet by +1.45%, while the +0.37% change for DeepConvNet was not significant (within-subject; author-defined) {cite:p}`Nam2023effects`. Two models trained on all channels and on motor-relevant channels were reported to rely on very different features despite a non-significant accuracy difference {cite:p}`Rajpura2024optimising`. DeepSHAP-guided channel selection for auditory attention decoding lost 1.79% at 48 channels and 0.06% at 32 (split unclear; author-defined) {cite:p}`Salmi2026shap`. Other studies used interpretability for channel weighting in seizure detection {cite:p}`Shao2025application`, SHAP attribution of engineered features {cite:p}`Kina2025enhancing`, visualising decision processes {cite:p}`Nejedly2019exploiting` or tracking permutation entropy across layers {cite:p}`LoGiudice2022permutation`. Clinical systems combined explanation with decision support. Examples include an explainable consciousness indicator whose LRP maps implicated parietal regions {cite:p}`Lee2022quantifying` and a link between network confidence and neural synchrony in coma prognosis {cite:p}`Aellen2023auditory`. Others include seizure sonification for non-expert clinicians {cite:p}`GomezQuintana2022method` and interpretable sleep scoring that improved macro-F1 in a stress test {cite:p}`Hwang2022clinical`. Event-related representations were reported to be more discriminative than raw EEG for object classification {cite:p}`Zheng2020evoked`, and spatial ERP correlation drove a group difference in another study {cite:p}`Yoon2018spatial`. A random-label control on one subject brought accuracy to chance, confirming that the learned model depended on the labels {cite:p}`Ail2024intrinsically`.

These designs constrain what a model can represent. They do not by themselves show that the constrained parameters carry the causal information. A band-pass kernel can still learn an artefact band, and a prototype can still match on a shortcut. The confound and faithfulness tests above apply to them as much as to post-hoc explanations.

(sec-10-synthesis)=
## What the evidence supports

On the evaluation-and-baselines dimension, inspection has changed from rare to routine within interpretability work, but validation has not kept pace. Saliency, LRP, probing and perturbation are now common. Sanity checks against randomised weights, faithfulness tests against random maps and validation against an external reference remain rare. The attribution-method benchmarks agree on one actionable point, a replicated one: DeepLIFT, LRP, integrated gradients and gradient × input are more faithful on EEG networks than plain saliency, guided backpropagation and deconvolution {cite:p}`SujathaRavindran2023empirical, Cui2023best, Apicella2022application`, and a ROAR evaluation of a different method set also found LRP among the more reliable {cite:p}`MayorTorres2023evaluation`. The confound literature agrees on a second point. Block-design, repeated-stimulus, cue, ocular, muscular, cardiac and recording-reference signals can each produce accuracy that a model will happily exploit {cite:p}`Ahmed2022confounds, Kilgallen2025repeated, Trocellier2026visual, Bexten2026clever, McDermott2021artifacts, Jochmann2023sex, Mussabayeva2026physiotrace`. Band attributions need controls for perturbation magnitude and aperiodic structure before they can be read as rhythms {cite:p}`Cao2026perturbation, Bindra2026spectral, Kommineni2026aperiodic`.

Every one of these checks depends on access to the trained model, the code and the evaluation splits. A faithfulness test cannot be run on a published heatmap. A random-initialisation control cannot be added to a model whose weights are not released, and a confound audit requires the split that produced the original number. The re-analysis by {cite:t}`Johny2026large` depended in part on the released code. Is the information needed to check interpretability and performance claims actually published? {ref}`sec-reproducibility-reporting` answers that question item by item against the 2019 checklist.
