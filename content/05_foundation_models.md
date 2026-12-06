(sec-self-supervised-foundation-models)=
# Self-supervised learning and EEG foundation models (BENDR, BIOT, LaBraM, EEGPT, CBraMod and successors)

{ref}`sec-supervised-architectures` closed on a question: if architecture alone buys little, does pretraining add what architecture does not? Within-study architectural gains were small relative to training, augmentation and split-protocol effects, and compact convolutional baselines stayed competitive under matched protocols. The field's response was to change what a network learns from before it sees a label. Large-corpus self-supervised pretraining — contrastive, masked-reconstruction, latent-prediction and distillation objectives — became the dominant bet of 2021–2026, and its product, the EEG foundation model (FM), now features prominently in new results on clinical and BCI benchmarks {cite:p}`Kostas2021bendr, Yang2023biot, Jiang2024large, Wang2024eegpt, Wang2024cbramod, ElOuahidi2025reve`. That bet has a precise test. If pretraining is what produces a gain, the same architecture trained from random initialisation under the same protocol should do worse, and the gain should survive when the test subjects, sites and datasets are kept out of both pretraining and fine-tuning.

This section argues that the EEG foundation-model wave, from BENDR to CBraMod, REVE, LUNA and the 2026 successors, delivers benchmark wins under author-defined protocols {cite:p}`Doner2025luna, Chen2025uni, Ma2025codebrain, Warner2026more, Helwan2026nomad, Doan2026mage`. It also argues that the controls needed to attribute those wins to pretraining are reported unevenly. In a five-point audit of 72 papers coded in two passes, subject-identity analyses were reported in 17 of 35 and 14 of 37 papers, and random-initialisation controls in 21 of 35 and 21 of 37. Reporting of baseline artefacts and release differed so much between passes (25 of 35 against 7 of 37 for baseline artefacts) that no pooled rate is given (see {numref}`fig-sec5-fm-scrutiny-checklist-heatmap`). Reviews of the field reach a compatible conclusion from a different direction: evaluations are too heterogeneous for numbers to be compared across studies {cite:p}`Kuruppu2026eeg, Portmann2026systematic`, and a registered comparison argues the same {cite:p}`Li2026benchmarks`. Where an architecture-matched control exists, most within-paper contrasts favour pretraining. However, independent audits that run the same control on out-of-corpus cohorts or under frozen probes have found negative pretraining effects {cite:p}`Jeon2026controlled, Zare2026negative`. The pretraining effect is therefore real in many reported settings and of uncertain sign in others, and the headline numbers alone cannot tell the two apart.

(sec-ssfm-baseline-shift)=
## What changed since the baseline from 2010 to 2018

The 2010–2018 baseline corpus already contained pretraining, but of a different kind. In the released data-items table that accompanies the systematic review by {cite:t}`Roy2019deep` (the dl-eeg-review data items), 39 of 156 coded rows used a pre-training step. That step was layer-wise or supervised pretraining of a single network on its own task data, not self-supervision on a corpus of thousands of hours. The baseline's comparisons were mostly against traditional pipelines, which were the baseline model type in 70 of 123 rows that named one. Code was available for 20 of 156 rows. Three of the seven anchor data-item dimensions have moved most since then:

- **training procedure**, from per-task pretraining to large-corpus self-supervised pretraining (contrastive, masked, latent-prediction and distillation objectives) followed by full fine-tuning, linear probing or parameter-efficient fine-tuning (PEFT);
- **evaluation and baselines**, from traditional pipelines as the comparator to comparisons in which foundation models are ranked mainly against other foundation models or against numbers copied from earlier papers, with random-initialisation controls reported unevenly;
- **reproducibility**, from rare code release to frequent release of weights and code, with licences and data provenance documented inconsistently.

The other four dimensions changed with them:

- **application domain** now includes zero-shot retrieval, language-aligned decoding and zero-shot question answering on EEG by vision-language models alongside classification {cite:p}`Chen2026mindalign, Zhu2026eegprobe`;
- **data and preprocessing** moved to multi-dataset pretraining corpora, and models that start from the same recordings band-pass them differently {cite:p}`Chintapalli2026zarrfm`;
- **input representation** became a learned component, with vector-quantised and per-channel tokenisers {cite:p}`Jiang2024large, Yang2023biot`;
- **architecture** spans transformers, state-space models and diffusion autoencoders from about a million to more than a billion parameters {cite:p}`Peng2026lightweight, Tegon2025femba, Warner2026more, Chen2025uni`.

A 2024 review of 81 deep representation-learning BCI papers already showed the turn. Autoencoders were the most common approach, in 31 of 81 articles, and self-supervised learning appeared in 13, ten of them published in 2022 or later {cite:p}`Guetschel2024review`. The same review noted that no foundation model had yet been adopted as a standard by the BCI community, and pointed to MOABB as the framework for rigorous transfer benchmarking.

The rest of this section follows the chain of inference that a foundation-model claim needs. The lineage subsection asks what the early models claimed and under which protocols. The successors subsection asks what scale, tokenisers and objectives added. The next two ask whether adaptation regime and random-initialisation controls support attributing gains to pretraining. The identity subsection asks whether those gains could reflect who the subject is rather than what state the subject is in. The re-benchmark and checklist subsections ask what independent evaluations and a five-point reporting audit show. Throughout, numbers carry their protocol tag where the paper states one: the split (within-subject, cross-subject, pooled, multiple or unclear) and the evaluation protocol (author-defined, or a named benchmark such as MOABB, Open EEG Bench or NeuroAtlas, described in {ref}`sec-datasets-benchmarks-evaluation`).

(sec-ssfm-lineage)=
## From pretext tasks to the first EEG foundation models

Self-supervision entered EEG as a remedy for scarce labels, not as a route to general-purpose models. Pretext tasks based on temporal context and contrastive predictive coding gave frozen features on which linear classifiers beat fully supervised deep networks in low-label regimes {cite:p}`Banville2019self, Banville2021uncovering`. The earlier of the two papers also ran the control that later foundation models often omit. Features from a randomly initialised network and from an autoencoder performed much worse than the pretext-task features, though above chance {cite:p}`Banville2019self`. This result has been independently replicated. Single-channel sleep work then showed contrastive pretraining with permutation and crop-resize augmentations giving about two points more accuracy and F1 than the same network randomly initialised {cite:p}`Jiang2021self`. Fine-tuning self-supervised sleep models with 5% of labels was reported to be competitive with fully labelled supervised training {cite:p}`Eldele2023self`. A SimCLR study reported sleep-staging accuracy above 80% with no more than 10% of labels {cite:p}`Estevan2025systematic`. Patient-disjoint graph pretraining improved rare seizure-type classification relative to random initialisation {cite:p}`Tang2021self`. In one sleep-staging comparison, the differences between pretraining strategies were largest with 10 labelled subjects and shrank as labelled subjects increased {cite:p}`Sandino2025learning`.

Two other early lines prefigured the foundation-model framing. Pretraining a decoder on pooled intracranial data from several participants and transferring it to unseen participants, including a different recording modality, beat participant-specific decoders {cite:p}`Peterson2021generalized`. Contrastive alignment of non-invasive recordings with self-supervised speech representations identified perceived speech segments far above chance, including words absent from training. That study reported up to 41% accuracy among more than 1,000 candidates from 3 s of MEG, averaged across participants {cite:p}`Defossez2023decoding`. Neither was an EEG foundation model in the later sense. Both, however, established that representations learned across people could carry decodable structure to new people.

BENDR made the step to a single model pretrained on a large clinical archive and evaluated on several downstream BCI datasets, covering motor imagery, error-related potentials, sleep and P300 {cite:p}`Kostas2021bendr`. Its own reporting is more cautious than its reputation. Contrastive pretraining produced representations that transferred across hardware and paradigms, and the randomly initialised full architecture was ineffective. On the sleep dataset, however, pretraining did not beat the fully supervised counterpart {cite:p}`Kostas2021bendr`. BENDR's downstream evaluation is cross-subject under author-defined splits. It reports a random-init control and a release statement, but no subject-identity analysis or baseline artefacts (see {numref}`tbl-sec5-fm-claims`). It remains a single study, and later parameter-efficient adapters built on its frozen backbone report F1 improvements of up to 16.1% over fully fine-tuning BENDR itself {cite:p}`Suzumura2024graph`.

BIOT changed the input side. Tokenising each channel separately and flattening the tokens let one encoder ingest recordings with different channel sets, sampling rates and durations {cite:p}`Yang2023biot`. Under missing channels and segments, BIOT and its pretrained variant degraded less than the other models compared. On CHB-MIT seizure detection, the from-scratch BIOT reported about 3% balanced-accuracy improvement over baselines. Pretraining on other data sources added up to a further 4% (cross-subject; author-defined) {cite:p}`Yang2023biot`. That second number is the pretraining effect, and it is of the same order as the architecture effect in the same paper. BIOT also set the patient-grouped split convention for TUAB and TUEV later reused by several foundation models: dataset-provided train and test separation, with training patients further divided 80/20 {cite:p}`Yang2023biot, Jiang2024large`. That convention matters for {numref}`fig-sec5-tuab-headline-by-protocol`.

LaBraM scaled the recipe. A vector-quantised neural tokeniser over channel patches allowed cross-dataset pretraining at up to 369 M parameters {cite:p}`Jiang2024large`. Under the BIOT splits, it reported TUAB balanced accuracy of 0.8140 ± 0.0019 and TUEV balanced accuracy of 0.6409 ± 0.0065 (author-defined). Its own scaling curve was not monotonic. The Base model trained on 500 hours exceeded the 2,500-hour model on TUAB, while reaching over 90% of the 2,500-hour performance on TUEV {cite:p}`Jiang2024large`. The learned tokeniser was the component that separated it from naive masked modelling on event classification. Linear probing was markedly worse than fine-tuning, so the headline numbers depend on end-to-end adaptation {cite:p}`Jiang2024large`. LaBraM's replication status is contested, and it is a frequent comparator both in later foundation-model papers and in independent re-benchmarks.

EEGPT took the opposite position on adaptation. A 10-million-parameter transformer with dual mask-based self-supervision and spatio-temporal alignment of representations, rather than raw signals, reported linear-probing results competitive with BENDR, BIOT and LaBraM across downstream tasks {cite:p}`Wang2024eegpt`. The paper reports that claim without numbers or controls in its abstract. Independent re-benchmarking later found EEGPT to be the only one of twelve models with a significant advantage for linear probing over full fine-tuning {cite:p}`Liu2026eegb`. This is a partial, if indirect, corroboration of its design goal.

CBraMod is a criss-cross transformer that factorises spatial and temporal attention, pretrained on the TUH corpus {cite:p}`Wang2024cbramod`. On PhysioNet-MI it reported Cohen's kappa of 0.5222 against 0.4912 for LaBraM (multiple splits; author-defined). On TUAB its balanced accuracy was 0.8289, under a protocol described only as identical splits for every compared method. CBraMod also reported a no-pretraining ablation of the same architecture and a pretraining run that excluded TUEV, a direct control for pretraining-set leakage {cite:p}`Wang2024cbramod`. Its claim of state-of-the-art performance across all tasks is one side of an open conflict with an independent re-benchmark, discussed below. Other early foundation models followed the same template with different backbones. Examples include a Mamba state-space encoder pretrained on 16,724 h from five datasets {cite:p}`Wang2025eegmamba` and a bidirectional Mamba model that matched transformer accuracy at lower cost {cite:p}`Tegon2025femba`. NeuroLM was pretrained on about 25,000 hours and built on LaBraM's format compatibility {cite:p}`Jiang2024neurolm`, and a discrete-token model was pretrained on TUH data {cite:p}`Chen2024eegformer`. A comparative review of ten early models found that the field converged on transformer backbones with masked temporal reconstruction {cite:p}`Kuruppu2026eeg`, and a second survey describes masked pretraining with around 40% of patches masked as a typical recipe {cite:p}`Lai2025simple`. An opinion piece argued that recipes imported from language and vision do not yet address EEG non-stationarity {cite:p}`Cui2024brain`.

(sec-ssfm-successors)=
## The successors of 2025 and 2026: scale, tokenisers and objectives

The second generation scaled corpora and diversified objectives. REVE pretrained a masked autoencoder on over 60,000 hours of EEG from 92 datasets spanning 25,000 subjects, using a four-dimensional positional encoding to absorb arbitrary electrode layouts {cite:p}`ElOuahidi2025reve`. Across 10 benchmarks it reported an average gain of 2.5% balanced accuracy over prior foundation models and up to 17% in linear probing (multiple splits; author-defined). The same paper contains the most instructive ablation in this literature. Without pretraining, CBraMod outperformed REVE by at least 8%. Pretraining improved REVE-Base by 11% while CBraMod gained only 2% {cite:p}`ElOuahidi2025reve`. The state-of-the-art architecture was therefore the weaker one from scratch. Its advantage is a pretraining effect measured against its own random-init control, which is exactly the attribution most papers cannot make. REVE's split-protocol match is coded as contradicted because some comparisons reuse results displayed in earlier studies, and its replication status is contested.

:::{margin} Provenance
**Source:** "Without pretraining, CBraMod outperforms REVE by at least 8%." {cite:p}`ElOuahidi2025reve`
**Replication:** contested (random-init REVE is beaten by pretrained REVE here, and the reverse holds under a frozen probe on an external cohort)
:::

LUNA addressed the cost of channel-level attention. A topology-agnostic latent-query encoder decoupled compute from electrode count {cite:p}`Doner2025luna`. It reported balanced accuracy of 81.57% on TUAB and 39.18% on SEED-V, and AUROC of 0.921 on TUAR and 0.802 on TUSL (author-defined evaluation), with 300 times fewer FLOPs and up to 10 times less GPU memory. Two of those four headline benchmarks, TUAR and TUSL, are scored on randomised sample-level splits rather than subject-independent ones. The authors state this choice and acknowledge subject-independent splits as the gold standard {cite:p}`Doner2025luna`. Both the subject-identity and split-protocol items of the checklist are therefore rated as contradicted. The TUAB number sits on the official split and is the only one of the four that can be placed next to other TUAB results.

Uni-NTFM pushed parameter count furthest. A dual-domain masked-reconstruction model scaled to 1.9 B parameters on 28,000 hours reported improvements on nine downstream tasks under both linear probing and fine-tuning {cite:p}`Chen2025uni`. Its large model reached TUAB balanced accuracy of 0.7844 (split not stated; author-defined). That is below the values several much smaller models report in {numref}`fig-sec5-tuab-headline-by-protocol`, although those values rest on different and partly unstated splits. The largest single-component gain in its ablation came from an architectural module, which raised TUAB AUROC from 0.7116 to 0.7805, not from scale {cite:p}`Chen2025uni`. It reports none of the five scrutiny items in {numref}`tbl-sec5-fm-claims`. CodeBrain decoupled the tokeniser from the encoder and learned separate time- and frequency-domain codebooks, improving linear-probe transfer across ten datasets {cite:p}`Ma2025codebrain`. Its learned codes correspond to known sleep events such as K-complexes and spindles {cite:p}`Ma2025codebrain`, a link taken up in {ref}`sec-interpretability-validity`. ZUNA, a 380M-parameter diffusion autoencoder, was trained for signal reconstruction instead of a general-purpose latent space for classification {cite:p}`Warner2026more`. Of the five scrutiny items, it reports only the release of weights and code. EEGDINO belongs to the same wave but could not be assessed.

The 2026 papers moved the argument from scale to efficiency and objective. NOMAD-EEG, a 12 M-parameter diffusion model pretrained on only 147 h of unlabelled EEG, performed close to, and on some metrics better than, other foundation models when all were re-run from released weights under one evaluation protocol {cite:p}`Helwan2026nomad`. Scaling its own pretraining corpus and model did not produce a significant benchmark gain {cite:p}`Helwan2026nomad`. MAGE argued that single-timescale tokenisation suppresses information at other timescales. A multi-timescale masked encoder outperformed existing foundation models by 2–3% with fewer parameters (cross-subject; author-defined), and the optimal timescale mix was dataset-specific {cite:p}`Doan2026mage`. Multi-teacher distillation reported that a distilled EEG student surpassed self-supervised counterparts across 9 downstream tasks and 12 datasets while using 25% of the pretraining data {cite:p}`Li2026standing`. A 1.46M-parameter reconstruction encoder matched LUNA-Base and CBraMod on TUAB under a unified frozen-transfer protocol {cite:p}`Peng2026lightweight`. A 3.8M-parameter sleep-pretrained model reported TUAB balanced accuracy of 0.825, against 0.816 for the 311M-parameter LUNA-Huge, using the dataset's pre-partitioned training and evaluation sets {cite:p}`LehnSchioler2026pretraining`. Distillation of intermediate layers into a 1.25M-parameter student approached fully fine-tuned accuracy at far lower cost {cite:p}`Wang2026dlink`. A SimCLR-pretrained convolutional teacher distilled into small students reported results comparable to, and sometimes above, foundation models with 10–1000 times more parameters {cite:p}`Chowdhury2026bridge`. Factorised temporal and spatial attention cut memory by up to 6× and runtime by up to 2× relative to standard self-attention while keeping performance competitive {cite:p}`Bucagu2026cerebro`. Taken together, these papers show that small models can match much larger ones on several benchmarks. Whether parameter count predicts downstream performance in general is disputed, as the scaling conflict below sets out.

:::{table} Five-point checklist ratings for the foundation-model claims discussed in this section. "Not reported" includes items that could only be inferred. Split and evaluation are the protocol tags of each paper's headline numbers. Replication is the status recorded for the claim. "Contradicted" marks an item that the paper's own text contradicts.
:name: tbl-sec5-fm-claims
| Model | Paper | Split | Evaluation | Random-init control | Subject-identity confound | Split-protocol match | Baseline artefacts | Release | Replication |
|---|---|---|---|---|---|---|---|---|---|
| BENDR | {cite:p}`Kostas2021bendr` | cross-subject | author-defined/none | reported | not reported | reported | not reported | reported | single study unreplicated |
| BIOT | {cite:p}`Yang2023biot` | cross-subject | author-defined/none | reported | not reported | reported | not reported | reported | single study unreplicated |
| LaBraM | {cite:p}`Jiang2024large` | multiple | author-defined/none | reported | not reported | reported | not reported | reported | contested |
| EEGPT | {cite:p}`Wang2024eegpt` | unclear | author-defined/none | reported | not reported | not reported | not reported | reported | single study unreplicated |
| CBraMod | {cite:p}`Wang2024cbramod` | multiple | author-defined/none | reported | not reported | reported | not reported | reported | single study unreplicated |
| REVE | {cite:p}`ElOuahidi2025reve` | multiple | author-defined/none | reported | not reported | reported | reported | reported | contested |
| LUNA | {cite:p}`Doner2025luna` | unclear | author-defined/none | not reported | **contradicted** | **contradicted** | not reported | not reported | contested |
| ZUNA | {cite:p}`Warner2026more` | unclear | author-defined/none | not reported | not reported | not reported | not reported | reported | single study unreplicated |
| CodeBrain | {cite:p}`Ma2025codebrain` | cross-subject | author-defined/none | not reported | not reported | reported | not reported | not reported | single study unreplicated |
| Uni-NTFM | {cite:p}`Chen2025uni` | unclear | author-defined/none | not reported | not reported | not reported | not reported | not reported | single study unreplicated |
| NOMAD-EEG | {cite:p}`Helwan2026nomad` | cross-subject | author-defined/none | reported | not reported | reported | reported | not reported | single study unreplicated |
| DEFT | {cite:p}`Deng2026deft` | cross-subject | author-defined/none | not reported | reported | reported | not reported | reported | single study unreplicated |
| MAGE | {cite:p}`Doan2026mage` | cross-subject | author-defined/none | not reported | not reported | reported | not reported | reported | single study unreplicated |
| Multi-teacher distillation | {cite:p}`Li2026standing` | cross-subject | author-defined/none | reported | not reported | reported | not reported | not reported | independently replicated |
| CORTEG | {cite:p}`Yang2026corteg` | cross-subject | author-defined/none | reported | not reported | reported | reported | reported | single study unreplicated |
| MindAlign | {cite:p}`Chen2026mindalign` | within-subject | author-defined/none | reported | not reported | reported | not reported | reported | single study unreplicated |
| Masking-geometry sweep | {cite:p}`Guetschel2026masking` | cross-subject | Open EEG Bench | reported | not reported | reported | not reported | reported | single study unreplicated |
:::

The objective has been tested more cleanly than scale. A sweep of masking geometries evaluated 58 pretrained checkpoints on the 12 datasets of Open EEG Bench under a linear probe {cite:p}`Guetschel2026masking`. Masked-autoencoder and joint-embedding predictive (JEPA) objectives agreed on an optimal masking configuration and on shared failure modes. Outside those failure modes, 11 MAE and 9 JEPA configurations were statistically indistinguishable from their framework's best. Because this is one of the few foundation-model results produced under a named community protocol with benchmark-provided cross-subject splits, it is also one of the few that can be compared with other Open EEG Bench numbers. Holding backbone, corpus and training duration fixed, latent-space prediction (EEG-JEPA) raised 14-task frozen macro balanced accuracy from 40.49% to 50.42% over CBraMod-style masked waveform reconstruction (multiple splits; a named multi-task benchmark; reported in the abstract). Under protocol-matched full fine-tuning the nine-task average rose from 68.98% to 70.65% {cite:p}`Li2026eeg`. A LeJEPA-style latent-prediction model reported the highest mean clinical balanced accuracy under frozen linear probing (cross-subject; author-defined): 0.603, against 0.578 for LaBraM, 0.547 for REVE, 0.540 for LUNA and 0.511 for CBraMod {cite:p}`Panchavati2026laya`. Its controlled ablation with an MAE decoder fell to 0.529, attributing the gap to the objective. A continuous latent-prediction objective beat the strongest foundation-model baseline on six of seven datasets under subject-disjoint splits (cross-subject; author-defined), and its masked-reconstruction variant scored lower on the datasets reported {cite:p}`Cho2026continuous`. Masked band-power prediction beat waveform targets on sleep staging by 1.6–2.8 balanced-accuracy points with all labels and 4.7–7.3 points with 1% of labels (cross-subject; author-defined) {cite:p}`Xie2026specbram`. Predicting masked EEG in latent space was also reported to improve on conventional masked reconstruction across six tasks {cite:p}`MohammadiFoumani2024enhancing`.

Not every objective comparison favours novelty. Replacing a free-form decoder with a physics-based forward model never hurt the four-task frozen mean but gained only about three points (53.8 to 56.6; cross-subject; author-defined), which the authors judged small relative to split-to-split standard deviations of up to 9–10 points {cite:p}`Adith2026phymind`. Flow-matching pretraining raised one model's average balanced accuracy from 0.635 to 0.754 over its own from-scratch control (split not stated; author-defined). Masked pretraining of CBraMod on the same 307 h barely changed CBraMod's from-scratch performance {cite:p}`Hwang2026b`. A diffusion representation learner's noise schedule alone moved balanced accuracy by several points {cite:p}`Puah2025eegdm`. Diffusion pretraining on a single seizure corpus matched foundation models pretrained on many corpora, while its multi-view concatenation added about 0.002 AUROC {cite:p}`Helwan2026diffeeg`. A time-frequency motif tokeniser improved existing foundation models when substituted into them {cite:p}`Pradeepkumar2025tokenizing`. Learned augmentation policies improved contrastive representations by 8.8–9.7 macro-F1 points over random sampling {cite:p}`Lee2026rl`. Other second-generation models reported gains from discrete codes {cite:p}`Avramidis2026braincodes, Zhou2026msbram, Cui2026brainrvq`, cross-scale attention {cite:p}`Zhou2025csbrain, Zhou2026scalebrain`, mixtures of experts {cite:p}`Fang2025neuript, Xiong2026prise, Darankoum2026specmoe` and correlation-driven positional encoding {cite:p}`Choi2026cabrain`. Further variants include objective redesign {cite:p}`Dou2026taming, Yu2026neural, Kulkarni2026manas, Wang2026deeperbrain`, process conditioning {cite:p}`Ding2025brainpro` and graph-enhanced pretraining {cite:p}`Wang2024gefm`. One of them reported ranking first among recent foundation models on 26 of 30 linear-probing metrics, and noted that the seed-to-seed standard deviation of balanced accuracy was 88.0% lower for linear-probed foundation models than for task-specific encoders {cite:p}`Dou2026taming`. Almost all of these models are single studies evaluated under author-defined protocols, and their comparisons are mostly to other foundation models. One component ablation was even run without the pretraining stage {cite:p}`Fang2025neuript`.

Smaller studies fill in the same picture task by task, and most compare only against other pretrained models. A large EEG model reported balanced-accuracy gains of 3.2% and 3.11% over EEGPT on BCIC-2A and 2B, with splits not stated {cite:p}`Chen2025large`. A model pretrained on only 10% of its pretraining data outperformed CBraMod on FACED, 59.2% against 55.1% balanced accuracy, while CBraMod was slightly ahead on another task {cite:p}`Han2025divera`. FACED margins may partly reflect whether test clips were seen in training {cite:p}`Cui2026shared`, a question taken up in {ref}`sec-reproducibility-reporting`. A low-pass reconstruction objective for a Mamba encoder raised TUAB AUROC from 0.863 to 0.893 over the best contrastive baseline (multiple splits; author-defined), a different metric from the balanced accuracies in {numref}`fig-sec5-tuab-headline-by-protocol` {cite:p}`Tegon2026femba`. Another model exceeded LaBraM on three of four seizure-related subtasks by a small average F2 margin {cite:p}`Shi2026fome`. Transferring self-supervised encoder weights into a recurrent seizure detector improved AUROC on the TUH seizure corpus {cite:p}`Das2022improving`. A noise-aware masked autoencoder improved cross-device transfer, while a standard artefact-removal step helped on some datasets and hurt on others {cite:p}`Foumani2025eeg`. A frozen general time-series model served as a competitive temporal feature extractor inside an EEG foundation model {cite:p}`Yuce2026temporal`. In seizure work, contrastive pretraining helped mainly in low-data and class-imbalance regimes {cite:p}`Merker2026time`. A self-supervised graph anomaly detector trained only on normal EEG was reported to outperform supervised detectors on TUSZ {cite:p}`Ho2023self`. On an open-set seizure-type benchmark, the best novelty scorer reached a mean AUROC of only 0.66 on unknown classes {cite:p}`Bakhtiarvand2026benchmark`. Emotion recognition contributed jigsaw-style pretext tasks {cite:p}`Li2023gmss`, adversarial masked-reconstruction augmentation {cite:p}`Zhang2023ganser`, next-scale autoregressive pretraining over a channel hierarchy {cite:p}`Yang2025thd` and adapters in a multi-axis transformer {cite:p}`Wang2026eega`. None of these reports a subject-identity analysis.

:::{admonition} Evidence Conflict: is EEG-specific pretraining necessary?
:class: warning
{cite:t}`Li2026standing` report that "DINOv3 consistently outperforms CBraMod across all datasets except CHB-MIT, suggesting that, compared to EEG FMs, large-scale vision FMs generalize well to EEG tasks", under linear probing with CBraMod-inherited cross-subject splits. {cite:t}`Chen2025uni` report that Uni-NTFM "outperforms existing models across nine distinct downstream tasks under both linear probing and fine-tuning settings", from dual-domain EEG pretraining at 1.9 B parameters on 28,000 hours, with splits that are not stated. The comparison sets and split protocols differ, so the disagreement cannot be settled on numbers. Generic time-series models have been reported to match or beat EEG-specific foundation models on several clinical and motor-imagery tasks {cite:p}`Gnassounou2025leveraging, Turgut2025foundation, Kontras2026neuroatlas`. A vision-language model fine-tuned on images of EEG outperformed EEG-pretrained models on epileptiform-discharge detection {cite:p}`Zhou2026recasting`. Both point the same way as the vision-model result. Against this, an EEG-pretrained continuous latent-predictive model reports that, "Compared with the strongest EEG foundation model baseline on each dataset, BLPM achieves a higher balanced accuracy on six datasets" (cross-subject; author-defined) {cite:p}`Cho2026continuous`; the two rest on different protocols, canonical benchmark splits against author-defined subject-disjoint splits. A spectral mixture-of-experts model pretrained on TUEG likewise reports that it "maintains a substantial performance lead over the second-best foundation models (CBraMod and CSBrain) by 7.2% and 9.9%" on MACO and SIENA {cite:p}`Darankoum2026specmoe`, while the generic model pretrained only on synthetic data beat CBraMod on SHU-MI {cite:p}`Gnassounou2025leveraging`. The downstream datasets differ, so the disagreement concerns where transfer comes from, not one shared number. The status of this conflict is unresolved.
:::

Scale is where the evidence most clearly splits. LaBraM's 500-hour model beat its 2,500-hour model on TUAB {cite:p}`Jiang2024large`. Within one pretraining-objective family, model size did not predict downstream rank in an independent twelve-model benchmark {cite:p}`Liu2026eegb`. Removing pretrained weights from one model cost about 4.9 percentage points of balanced accuracy (cross-subject; author-defined). Its fitted scaling curve implied that at least 100M more parameters would be needed for a further 1% {cite:p}`Shao2026dare`. On the other side, linear-probe balanced accuracy of a latent-prediction family rose from 0.584 at 18M to 0.684 at 396M parameters, using the same splits as baseline EEG foundation models {cite:p}`Kim2026spera`. A hybrid transformer scaled across five sizes from 16.3M to 540M parameters reported a fitted model-size scaling law {cite:p}`Xiong2025alfee`, and a vector-quantised recipe reached its best 23-task average with a 46.3M-parameter model {cite:p}`Pan2026labram`. Larger nominal training volumes generally gave higher peak balanced accuracy in a data-scaling study, although on clinical abnormality detection 90–92% of the maximum gain was reached with 40% of trials {cite:p}`DeOliveira2026scaling`. A multi-dataset pretraining study reports instead that performance keeps scaling as more pretraining datasets are added {cite:p}`Zhang2025multi`. The returns to additional data are therefore a partially resolved conflict between the two studies. For naturalistic video decoding, no model improved meaningfully over an untrained encoder below a threshold subject count, and above it decoding rose log-linearly with subjects {cite:p}`Truong2026scaling`. Pretraining on a geographically diverse corpus beat a narrow EU/US corpus by 12.3 percentage points of balanced accuracy on distinguishing epilepsy from its mimickers (cross-subject; author-defined; reported in the abstract) {cite:p}`Lahiri2026prism`. Corpus diversity may matter for out-of-site transfer: accuracy on unseen sites also rose with the number of training sites {cite:p}`Wong2026crcc`. Single-corpus diffusion pretraining nevertheless matched multi-corpus models on seizure tasks {cite:p}`Helwan2026diffeeg`, so the evidence on diversity against size is partial.

:::{admonition} Evidence Conflict: does scaling pay off?
:class: warning
Two axes are in dispute and should be kept apart. On **model size**, {cite:t}`Lu2026omnieeg` report that "both the number of pretraining datasets and model size are significantly associated with better average ranks across datasets" in a ten-model, 54-dataset benchmark run under one protocol suite. {cite:t}`Chen2026benchmarking` report that "Current EEG FMs do not exhibit a consistent positive relationship between model size and downstream performance." On **data scale**, {cite:t}`Hogan2025scaling` report "significant performance gains, up to 50%, from scaling the data". {cite:t}`Shuai2026osf` report that sleep staging improves from 1% to 10% of the pretraining corpus "but shows little or no gain when further scaling from 10% to 100%." {cite:t}`Chen2026benchmarking` also report data-scale gains, so that paper sits on the model-size side of the dispute only. The benchmarks, tasks and adaptation regimes differ across all four papers. The conflict is unresolved.
:::

(sec-ssfm-adaptation)=
## Adaptation regime decides the headline

How a pretrained encoder is adapted changes its reported performance substantially, by amounts comparable to the differences between pretraining objectives reported above. Most foundation models are worse under linear probing than under full fine-tuning, and the difference is large. In an independent twelve-model benchmark, 9 of the 12 models showed a significant advantage for full-parameter fine-tuning over linear probing {cite:p}`Liu2026eegb`. BENDR and CBraMod favoured full fine-tuning in 23 of 25 scenarios, and only EEGPT showed a significant advantage for linear probing (cross-subject, leave-one-subject-out and within-subject few-shot protocols; author-defined). Across 17 brain foundation models and 21 EEG and intracranial datasets, full fine-tuning beat frozen-encoder fine-tuning by 3.26 AUROC points on average over 414 paired model–dataset observations (cross-subject; author-defined) {cite:p}`Shen2026benchmark`. No single model dominated across tasks and modalities in that benchmark. Training only the classification head left foundation models behind traditional deep-learning approaches by almost 8–10% {cite:p}`Lee2025large`. Both of these findings have been independently replicated. Linear-probe performance on short-window tasks was at least 12% lower than on long-window clinical tasks in a third study {cite:p}`Kommineni2026multi`. A model supervised with neural order parameters noted that existing models lose much of their advantage under frozen probing {cite:p}`Wang2026deeperbrain`.

The adaptation dependence has a direct consequence for attribution. When a representation is good only after every weight has been updated on the target data {cite:p}`Jiang2024large, Liu2026eegb, Lee2025large`, the downstream fit plausibly does much of the work that the representation is credited with. Full fine-tuning can also underperform the frozen backbone when the backbone has already seen the target dataset during pretraining, as reported for LaBraM on SEED {cite:p}`Ma2026scope`. Which regime a paper reports is therefore part of the protocol tag. A linear-probe number and a fine-tuned number from the same model are not comparable.

Parameter-efficient fine-tuning is the field's attempt to keep most of the fine-tuning gain while updating little. The reported effects are mostly positive but small, and they vary by backbone:

- Stacked LoRA, a shared adapter plus per-subject adapters, gave the best or tied-best cross-subject balanced accuracy in 7 of 9 backbone–dataset combinations. With REVE on BCI IV-2a it improved on linear probing by 18.6 points, from 61.7% to 80.3% (pooled; MOABB) {cite:p}`Sarhane2026stacked`.
- A montage-alignment adapter improved 13 of 15 evaluations on five MOABB datasets, with average balanced-accuracy gains of 0.80% for EEGPT and 0.70% for LaBraM but 3.26% for CBraMod (cross-subject; MOABB) {cite:p}`Hong2026cortexbridge`.
- First-day personal adapters retained a positive second-day net gain of +1.31 pp for REVE and +1.64 pp for LaBraM, but +0.04 pp for CBraMod, across 54 two-session subjects (cross-subject; MOABB; reported in the abstract) {cite:p}`Tao2026personal`.
- A backbone-informed adapter showed no consistent advantage over a token-wise MLP of matched capacity, with differences often smaller than seed variation {cite:p}`Jiang2026backbone`.
- Updating about 5.1% of parameters matched or beat full fine-tuning, with balanced accuracy differing by about one point in either direction across datasets {cite:p}`Chen2026steam`.

Several further adaptation studies report gains under author-defined protocols. Parameter-efficient self-supervised adaptation of BIOT and CBraMod was reported to improve substantially over frozen probing on clinical datasets including TUEV and CHB-MIT {cite:p}`Dani2026parameter`. An independent re-run found that starting adaptation from the pretrained weights and probing the encoder output removed the large CHB-MIT gain {cite:p}`Johny2026large`; that conflict is examined in {ref}`sec-interpretability-validity`. Low-rank adapter ensembles beat full fine-tuning, LoRA and DoRA by small margins {cite:p}`Lotey2024eeg`. Per-subject low-rank corrections beat both subject-agnostic and per-subject models on MOABB motor imagery {cite:p}`Klein2025mitigating`. Fixed or native channel-adaptation routes were best in 18 of 25 model–task cells {cite:p}`Kokate2026eeg`. Adapters generated zero-shot from unlabelled target recordings recovered 93.5% of the gain of supervised multimodal adaptation under a dataset-disjoint split {cite:p}`Wang2026zeromag`. Test-time training with entropy minimisation improved CBraMod on BCIC2020-III from 0.5008 with SHOT to 0.5898 (split not stated; author-defined) {cite:p}`Wang2025neurottt`. Standard test-time adaptation methods, however, gave inconsistent gains and often degraded performance in a systematic benchmark. The largest single gain there was +18.9 percentage points for REVE-Base on CHB-MIT {cite:p}`Lee2026test`. Continual post-training kept relative forgetting below 4.0% across task orders {cite:p}`Zhou2026evobrain`. An online-adaptation ablation found lower performance when either of its two mechanisms was removed {cite:p}`Li2026neuroonline`. LoRA adaptation for stroke motor imagery reached 0.952 mean leave-one-subject-out accuracy, but per-subject accuracy spanned 0.586 to 1.000 {cite:p}`Nguyen2026lightweight`. Montage robustness turned out to be a joint property of encoder and readout {cite:p}`Steglich2026representational`. Relearning positional embeddings from scratch could beat the pretrained geometry when montages differed {cite:p}`Yuce2026benchmarking`. Taken together, these studies show adaptation choices moving reported performance by amounts comparable to the differences between foundation models.

(sec-ssfm-random-init)=
## Does pretraining help? Evidence from random-initialisation controls

The decisive comparison for a pretraining claim is the same architecture, trained from random initialisation under the same protocol. Where papers report that comparison as numeric pairs, every contrast in {numref}`fig-sec5-pretrained-vs-random-init`a favours pretraining. Pretraining raised CSBrain's balanced accuracy on BCIC-IV-2a from 0.39 to 0.57 (cross-subject; author-defined), though the gap narrows when downstream data are large {cite:p}`Zhou2025csbrain`. A flow-matching model rose from 0.635 to 0.754 average balanced accuracy over nine tasks (split not stated) {cite:p}`Hwang2026b`. A GPT-style encoder's linear-head accuracy rose from 0.398 to 0.443 under leave-one-subject-out evaluation {cite:p}`Cui2024neuro`. That result is recorded as replicated. Removing pretraining from a region-aggregation model lowered balanced accuracy by 1.01 points on TUAB and 4.36 points on TUEV (official test sets; subject- or patient-disjoint) {cite:p}`Liu2026hybra`. A multimodal sleep foundation model raised the C-index for senile dementia from 0.87 to 0.99 relative to the same architecture trained from scratch (cross-subject) {cite:p}`Thapa2026multimodal`. Senile dementia is one of 130 conditions, a best-case selection and not an average. Spectro-temporal pretraining raised one silent-speech participant's word-level accuracy from 47.8% to 66.2% within subject {cite:p}`Zhou2025pretraining`. That too is a best-case participant, and the paper's average gain was a few points.

:::{figure} ../figures/fig_sec5_pretrained_vs_random_init.png
:name: fig-sec5-pretrained-vs-random-init
:width: 100%
**Within-paper pretraining contrasts, split by question.** (a) Same architecture trained from random initialisation (open circles) and after pretraining (filled circles), one row per paper, metric named in the row label; colour gives the split protocol. {cite:t}`Liu2026hybra` report only the drop from removing pretraining. (b) Foundation model against a different architecture, shown as a paired table because it is not a pretraining effect. (c) Direction of effect only, where no numeric pair is reported. Four further rows are not drawn: two report only p-values or a qualitative statement, one has values that cannot be recovered from the source text, and one reports attribution-localisation accuracy in simulation, which is not a pretraining contrast. Rows are ordered alphabetically; no average or ranking is computed. Each entry is a within-paper contrast under that paper's own author-defined protocol. Values are not comparable across papers and must not be averaged or ranked. Metrics differ by entry: balanced accuracy ({cite:t}`Zhou2025csbrain`, {cite:t}`Hwang2026b`, {cite:t}`Zhang2026eegc`, {cite:t}`Darankoum2026specmoe`), accuracy ({cite:t}`Cui2024neuro`, {cite:t}`Zhou2025pretraining`), BAcc change in points ({cite:t}`Liu2026hybra`), weighted F1 ({cite:t}`Gnassounou2025leveraging`), C-index ({cite:t}`Thapa2026multimodal`). {cite:t}`Zhou2025pretraining` (single subject S09, within-subject cross-session) and {cite:t}`Thapa2026multimodal` (senile dementia, one of 130 conditions) are best-case selections, not cohort averages. Split protocol is cross-subject except {cite:t}`Zhou2025pretraining` (within-subject), {cite:t}`Zhang2026eegc` (several splits), and {cite:t}`Hwang2026b`, {cite:t}`Jiang2021self` and {cite:t}`Wu2025large` (split not stated); {cite:t}`Liu2026hybra` states subject- or patient-disjoint test sets. Black ticks in (a) mark chance where it is defined (0.25 for the four-class BCI IV-2a rows, 0.5 for the C-index), and the challenge ranking in (c) is external evidence, not a within-paper pretraining contrast. Sources: {cite:p}`Zhou2025csbrain, Hwang2026b, Cui2024neuro, Liu2026hybra, Thapa2026multimodal, Zhou2025pretraining, Zhang2026eegc, Gnassounou2025leveraging, Darankoum2026specmoe, Jiang2021self, Wu2025large`.
:::

:::{dropdown} 📓 Figure code
```python
import os, sys
sys.path.insert(0, os.getcwd()); sys.path.insert(0, '../scripts')
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from shared_style import COLORS, SPLIT_COLOR_KEY, apply_style, apply_compact_style, save_figure, add_panel_label

apply_style(); apply_compact_style()
df = pd.read_csv('../data/fig_sec5_pretrained_vs_random_init_data.csv')
print('rows total:', len(df))
print('rows by panel:', df.panel.value_counts().to_dict())
print('not plotted:', df.loc[df.panel == 'not_plotted', 'cite_key'].tolist())

# ---

LABELS = {'Zhou2025csbrain': 'Zhou et al. 2025', 'Hwang2026b': 'Hwang et al. 2026', 'Cui2024neuro': 'Cui et al. 2024', 'Liu2026hybra': 'Liu et al. 2026', 'Jiang2021self': 'Jiang et al. 2021', 'Thapa2026multimodal': 'Thapa et al. 2026', 'Zhou2025pretraining': 'Zhou et al. 2025', 'Ogg2025eeg': 'Ogg et al. 2025', 'Sirca2026accuracy': 'Širca et al. 2026', 'Zhang2026eegc': 'Zhang et al. 2026', 'Gnassounou2025leveraging': 'Gnassounou et al. 2025', 'Darankoum2026specmoe': 'Darankoum et al. 2026', 'Shama2026eeg': 'Shama et al. 2026', 'Wu2025large': 'Wu et al. 2025', 'Wang2026neurduo': 'Wang et al. 2026'}  # author-year labels
A = df[df.panel == 'A'].copy().sort_values('cite_key')   # alphabetical: no ranking by effect
B = df[df.panel == 'B'].copy().sort_values('cite_key')
C = df[df.panel == 'C'].copy().sort_values('cite_key')

def split_color(s):
    return COLORS[SPLIT_COLOR_KEY.get(s, 'unclear')]

import textwrap
fig = plt.figure(figsize=(7.2, 8.6))
ax = fig.add_axes([0.40, 0.56, 0.57, 0.38])
ypos = np.arange(len(A))[::-1]
for y, (_, r) in zip(ypos, A.iterrows()):
    col = split_color(r.split_protocol_class)
    flag = ' [best-case selection]' if r.phase_row_status == 'flag_only' else ''
    label = f"{LABELS.get(r.cite_key, r.cite_key)}{flag}\n{r.metric_label}"
    if r.scale == 'delta':
        ax.text(0.02, y, textwrap.fill(f"random init lowers BAcc by {r.delta_1:g} points ({r.delta_1_label}) and "
                         f"{r.delta_2:g} points ({r.delta_2_label}); absolute values not in the source sentence", 70),
                va='center', fontsize=7, color=COLORS['gray_700'])
    else:
        s0, p0 = float(r.scratch_value), float(r.pretrained_value)
        ax.plot([s0, p0], [y, y], color=col, lw=1.5, zorder=1)
        if pd.notna(r.chance) and str(r.chance) != '':
            ax.plot([float(r.chance)] * 2, [y - 0.3, y + 0.3], color=COLORS['gray_900'], lw=1.1, zorder=1)
        ax.scatter([s0], [y], s=34, facecolor='white', edgecolor=col, lw=1.3, zorder=2)
        ax.scatter([p0], [y], s=34, facecolor=col, edgecolor=col, lw=1.3, zorder=3)
        ax.text(max(s0, p0) + 0.015, y, f"{s0:g} \u2192 {p0:g}" + (' (%/100)' if r.scale == '%/100' else ''),
                va='center', fontsize=7, color=COLORS['gray_900'])
    ax.text(-0.02, y, label, ha='right', va='center', fontsize=7, transform=ax.get_yaxis_transform())
ax.set_yticks([]); ax.set_ylim(-0.6, len(A) - 0.4)
ax.set_xlim(0, 1.12)
ax.set_xlabel('Reported value (0\u20131 scale; percentages divided by 100)')
ax.set_title('Same architecture: random initialisation (open) vs pretrained (filled)', fontsize=9, loc='left', pad=22)
fig.text(0.01, 0.955, 'a', fontsize=11, fontweight='bold')
leg = [Line2D([], [], marker='o', ls='', color=COLORS['split_cross'], label='cross-subject'),
       Line2D([], [], marker='o', ls='', color=COLORS['split_within'], label='within-subject'),
       Line2D([], [], marker='o', ls='', color=COLORS['split_unclear'], label='split not stated'),
       Line2D([], [], marker='o', ls='', mfc='white', color=COLORS['gray_700'], label='random init / scratch'),
       Line2D([], [], marker='o', ls='', color=COLORS['gray_700'], label='pretrained'),
       Line2D([], [], marker='|', ls='', ms=8, mew=1.1, color=COLORS['gray_900'], label='chance (where defined)')]
ax.legend(handles=leg, loc='lower left', bbox_to_anchor=(-0.02, 1.0), ncol=6, fontsize=6.3, frameon=False,
          handletextpad=0.2, columnspacing=0.8)
print('panel a rows:', A.cite_key.tolist())
gains = []
for _, r in A.iterrows():
    if r.scale == 'delta':
        gains += [r.delta_1, r.delta_2]
    else:
        gains.append(100 * (float(r.pretrained_value) - float(r.scratch_value)))
print('panel a: pretrained minus scratch (points, per row/arm):', [round(g, 2) for g in gains],
      '| negative:', sum(g < 0 for g in gains))

def text_table(axt, header, rows, xs, wraps, title, letter, ytop=0.86, line_h=0.085):
    axt.axis('off'); axt.set_xlim(0, 1); axt.set_ylim(0, 1)
    axt.set_title(title, fontsize=9, loc='left')
    for x, h in zip(xs, header):
        axt.text(x, ytop, h, fontsize=7, fontweight='bold', va='top')
    axt.plot([0, 1], [ytop - 0.07, ytop - 0.07], color=COLORS['gray_300'], lw=0.8)
    y = ytop - 0.1
    for row in rows:
        cells = [textwrap.fill(str(c), w) for c, w in zip(row, wraps)]
        nl = max(c.count('\n') + 1 for c in cells)
        for x, c in zip(xs, cells):
            axt.text(x, y, c, fontsize=6.8, va='top')
        y -= nl * line_h + 0.03
        axt.plot([0, 1], [y + 0.015, y + 0.015], color=COLORS['gray_100'], lw=0.6)
    fig.text(0.01, axt.get_position().y1 + 0.005, letter, fontsize=11, fontweight='bold')

rowsB = []
for _, r in B.iterrows():
    if r.cite_key == 'Zhang2026eegc':
        comp = f"{r.comparator_label} {r.comparator_value:g}; {r.comparator_label_2} {r.comparator_value_2:g}"
        direc = 'foundation model below both supervised models'
        fmv = f"{r.fm_value:g}"
    elif r.cite_key == 'Gnassounou2025leveraging':
        comp = f"{r.comparator_label} {r.comparator_value:g}%"
        direc = 'generic model above the EEG-specific foundation model'
        fmv = f"{r.fm_value:g}%"
    else:
        comp = r.comparator_label
        direc = 'foundation model above the supervised model'
        fmv = f"{r.fm_value:g}"
    rowsB.append([LABELS.get(r.cite_key, r.cite_key), r.metric_label, f"{r.fm_label}: {fmv}", comp, direc, r.split_protocol_class])
axb = fig.add_axes([0.03, 0.23, 0.94, 0.24])
text_table(axb, ['Paper', 'Metric', 'Pretrained model', 'Comparator', 'Direction', 'Split'], rowsB,
           [0.0, 0.2, 0.35, 0.55, 0.77, 0.93], [20, 18, 24, 27, 21, 9],
           'Foundation model vs a different architecture (not a pretraining effect)', 'b', line_h=0.075)

rowsC = [[LABELS.get(r.cite_key, r.cite_key), r.metric_label, r.direction_text, r.split_protocol_class, r.evaluation_protocol_class]
         for _, r in C.iterrows()]
axc = fig.add_axes([0.03, 0.03, 0.94, 0.17])
text_table(axc, ['Paper', 'Metric', 'Direction of effect (no numeric pair)', 'Split', 'Evaluation'], rowsC,
           [0.0, 0.2, 0.42, 0.77, 0.87], [20, 26, 46, 9, 16], 'Direction only, or external evidence (the challenge ranking is not a within-paper contrast)', 'c', line_h=0.11)

# ---

save_figure(fig, '../fig_sec5_pretrained_vs_random_init.png')
print('saved ../fig_sec5_pretrained_vs_random_init.png')
```
:::

Many more matched controls support the same direction without entering the figure. BrainBERT fine-tuned on intracranial recordings gained 0.23 AUC on average over its randomised ablation (within-subject, held-out sessions; author-defined) {cite:p}`Wang2023brainbert`. Under linear probing, the same model has been reported only to match randomly initialised supervised networks across most evaluation tasks {cite:p}`Kuruppu2026eeg`. Initialising a discrete-code model's backbone from scratch reduced mean chance-normalised balanced accuracy from 0.498 to 0.270 (cross-subject; author-defined) {cite:p}`Avramidis2026braincodes`. Removing pretraining from a channel-preserving self-distillation model collapsed within-subject 50-way stimulus identification from 0.487 to 0.050 {cite:p}`Qing2026channel`. A Mamba model pretrained on the TUH seizure corpus reached 0.72 AUROC for seizure detection on a held-out test set, against 0.64 for the same architecture from scratch (patient-disjoint test set of 43 patients; reported in the abstract) {cite:p}`Panchavati2025mentality`. That result is recorded as replicated. A TUH-pretrained model improved every downstream task over a de novo version of itself under leave-one-participant-out evaluation, with all comparisons at p < 0.001 {cite:p}`Ogg2025eeg`. Pretraining also raised a long-sequence model's FACED balanced accuracy and CHB-MIT AUC-PR relative to random initialisation under a common fine-tuning recipe {cite:p}`Wang2026neurduo`. Self-supervised sleep pretraining improved health-screening outcomes over architecture-matched random-init transformers {cite:p}`Coon2026sleep`. A self-supervised P300 speller's from-scratch arm failed at low calibration {cite:p}`Hong2025spellerssl`. A conversational EEG-language model's randomly initialised encoder performed at guess level {cite:p}`Zeng2025wavemind`. Under frozen probing, a REVE-Base retrained on a public corpus scored 0.331, the released model 0.333 and an untrained encoder 0.200 (cross-subject; Open EEG Bench; reported in the abstract) {cite:p}`Shahi2026eegdash`.

That direction is not the whole picture. The matched-control evidence is weakest exactly where labels are plentiful and the comparator is strong. A from-scratch encoder came within 0.0571 macro F1 of pretrained LaBraM on EEG-only sleep staging {cite:p}`Mehdi2026comparative`. A contrastive encoder and a supervised baseline with the same backbone were statistically indistinguishable on seizure-detection AUROC, 0.990 against 0.989. The self-supervised model was worse calibrated, with expected calibration error of 0.066 against 0.027, and the split used could not exclude subject leakage (reported in the abstract) {cite:p}`AlTaie2026contrastive`. EEG–report contrastive alignment transferred well with few labels, but a task-specific network trained from random initialisation matched or beat it on every task with all labels {cite:p}`CamaretNdir2025eeg`. For pathology, that meant 0.851 against 0.847 balanced accuracy (cross-subject; author-defined). On NeuroAtlas, most pretrained models' event-sensitivity AUC lay near a random-init baseline of about 0.44, and only NeuroLM and REVE exceeded it, at about 0.55 {cite:p}`Kontras2026neuroatlas`. That benchmark is one of the few independently replicated results here.

Two independent audits went further and ran the matched control under conditions the original papers did not test. Both report negative pretraining effects. Their protocols differ from those of the papers they audit, which is why the conflicts are presented separately below and not as points in {numref}`fig-sec5-pretrained-vs-random-init`.

:::{margin} Provenance
**Source:** "The clear negative pair, LUNA on APAVA at - 0.290 ± 0.035, persists under three shared learning rates ( - 0.184, - 0.287 and - 0.124, 5 seeds each), so the asymmetric schedule did not manufacture it (Appendix I )." {cite:p}`Jeon2026controlled`
**Replication:** contested
:::

:::{admonition} Evidence Conflict: a controlled random-init twin for LUNA
:class: warning
{cite:t}`Jeon2026controlled` ran a random-initialisation twin of the same architecture and found a clear negative pretraining effect for LUNA on APAVA, −0.290 ± 0.035 AUROC, robust to three shared learning rates (fixed split with four test subjects; author-defined). {cite:t}`Doner2025luna` report that LUNA "achieves strong results across a range of EEG benchmarks", including 81.57% balanced accuracy on TUAB, under the authors' own benchmark protocol with no random-init control on that dataset. The two sets of numbers come from different datasets and protocols and are not comparable. What conflicts is the inference that pretraining produced the reported performance. The conflict is unresolved.
:::

:::{margin} Provenance
**Source:** "Fully random REVE was above pretrained REVE in a separate repeated-split control (0.667 vs. 0.570)." {cite:p}`Zare2026negative`
**Replication:** contested
:::

:::{admonition} Evidence Conflict: the same control gives opposite signs across cohorts
:class: warning
{cite:t}`Zare2026negative` report that under a frozen probe on a Korean dementia cohort, fully random REVE reached a grand-mean AUROC of 0.667 against 0.570 for pretrained REVE in a repeated-split control, a 9.7-point gap in favour of random initialisation (cross-subject; author-defined). All 15 paired evaluations favoured random initialisation. {cite:t}`Avramidis2026braincodes` report that "initializing the backbone from scratch reduced mean chance-normalized BAC from 0.498 to 0.270" on a multi-task suite with trained downstream heads (cross-subject; author-defined). The two differ in adaptation regime (frozen probe against trained heads), in whether the cohort lies inside the pretraining corpus's provenance, and in whether the tokeniser was also re-initialised. Pretraining value therefore appears conditional, not general. The conflict is partially resolved by these differences but has not been tested by a design that varies them one at a time.
:::

The audits differ in scope. The REVE audit concerns an external clinical cohort: there, frozen REVE scored 0.568 AUROC against 0.734 for simple classical features, and the ordering held on an annotated no-overlap subset (0.717 against 0.565) {cite:p}`Zare2026negative`. The controlled-twin audit goes beyond LUNA and covers standard benchmarks. On its added tasks, "random-init equals or beats pretrained for 3 of 6 models on sleep, 3 of 6 on emotion, 2 of 5 on within-subject motor imagery, and 1 of 6 on event-related potential", and the authors report that "random initialisation often matches pretraining under a frozen probe and that most fine-tuning gains sit within seed noise" {cite:p}`Jeon2026controlled`. The negative results therefore track the adaptation regime (frozen probe) more consistently than distance from the pretraining corpus, whereas the positive contrasts in {numref}`fig-sec5-pretrained-vs-random-init`a mostly come from fine-tuned models. Whether pretraining helps in the fine-tuned settings where most papers report it remains contested. A benchmark with architecture-matched from-scratch controls reports that foundation models beat supervised baselines on most tasks {cite:p}`Chen2026benchmarking`, and a TUH-pretrained model beat its de novo twin on every task {cite:p}`Ogg2025eeg`; these conflicts with the controlled-twin audit are set out in {ref}`sec-reproducibility-reporting` and {ref}`sec-clinical-applications`.

Comparisons with a different supervised architecture answer a separate question and point both ways (see {numref}`fig-sec5-pretrained-vs-random-init`b). A prototype-aligned foundation model reached 0.7956 balanced accuracy on OpenBMI motor imagery, behind EEG Conformer at 0.8274 and EEGNet at 0.8170 (multiple splits; author-defined) {cite:p}`Zhang2026eegc`. A generic time-series model pretrained only on synthetic data reached 72.15% F1 on SHU-MI against 69.88% for CBraMod (cross-subject) {cite:p}`Gnassounou2025leveraging`. A spectral mixture-of-experts model reached 0.6229 balanced accuracy on a pharmaco-EEG task, 6% above EEG Conformer (cross-subject; author-defined) {cite:p}`Darankoum2026specmoe`. Its replication status is contested. A 3.4K-parameter EEGNet trained from scratch matched or exceeded several of six foundation models on some tasks, and the top six clustered tightly in average balanced accuracy {cite:p}`Sirca2026accuracy`. None of these is a pretraining effect. Each shows instead that a foundation model's margin over a well-chosen supervised baseline is often small or absent.

:::{admonition} Evidence Conflict: a no-pretraining model wins an externally run challenge
:class: warning
{cite:t}`Wu2025large` describe a U-Net transformer for time-step-level seizure detection, trained without pretraining, that ranked first in the 2025 seizure detection challenge. Their report of the challenge reads: "The competition leaderboard shows a relatively low F1-score across every algorithm compared to the results shown in previously published reviews [ 21 , 22 ] and the self-reported performance of computing algorithms" (challenge protocol; split not stated). {cite:t}`Chen2024eegformer` report that a pretrained discrete-token model "achieves a 15.8% improvement on the Neonate dataset and a 14.1% on the TUSZ under the AUPRC metric" over the best baselines, under an in-house protocol in which TUSZ, unlike the Neonate dataset, comes from the TUH corpus used for pretraining. The question is whether pretraining is needed for clinical seizure detection and how far self-reported numbers travel. The conflict is open; {ref}`sec-clinical-applications` treats seizure scoring conventions in detail.
:::

(sec-ssfm-identity)=
## Subject identity, dataset identity and leakage

A subject-disjoint split keeps test subjects out of training. It does not stop a model from encoding who a subject is, and when labels correlate with stable subject traits, identity can carry the gain. The foundation-model literature now measures this directly. In linear probes of LaBraM, CBraMod and CSBrain embeddings on BCI datasets, subject identity was decoded much better than the task. For LaBraM on BCIC-IV-2a, task kappa was 0.34 ± 0.020 against subject kappa of 0.91 ± 0.010 (cross-session, split by recording day; author-defined) {cite:p}`Kommineni2026aperiodic`. The same embeddings preferentially encoded aperiodic and low-frequency components. An independent spectral audit found a persistent low-frequency bias across diverse foundation models that survived changes in dataset scale, capacity and objective {cite:p}`Yu2026understanding`. An embedding audit found subject purity above chance of 37.75%, 39.6% and 26.1% for REVE, BIOT and LaBraM, against state purity above chance of only 2.09%, 2.43% and 1.36% {cite:p}`Madapura2026quantifying`. A survey reports earlier work in which even a standard convolutional network identified which of 40 subjects produced a trial with 62.6% accuracy against 2.5% chance {cite:p}`Li2026crossa`. Subject-specific features are therefore a live confound for any cross-subject claim.

:::{margin} Provenance
**Source:** "Foundation model embeddings achieve significantly higher performance on subject identification than on task decoding." {cite:p}`Kommineni2026aperiodic`
**Replication:** independently replicated
:::

The confound extends from subjects to datasets and to attributes. A linear probe separated two clinical cohorts from frozen REVE embeddings at AUROC 1.000, while the same encoder reached only 0.568 macro-AUROC on the three-way normal, MCI and dementia diagnosis it should encode {cite:p}`Zare2026negative`. A ridge attribute decoder trained on one frozen foundation model's embeddings transferred, through a fitted linear bridge, to held-out-subject test splits of every other tested encoder (BIOT, LaBraM and EEGPT) {cite:p}`Tai2026pretrained`. Its subject-disjoint matched-control 95% confidence interval had a lower bound of at least 0.081 across all six directions (reported in the abstract). This spectral attribute leakage was missed by single-endpoint privacy audits. Gender was inferable from compact EEG features at 0.858 balanced accuracy, above the 0.788 of the cognitive-state classifier those features were built for {cite:p}`Gomasta2026neuropriv`. Identity is also a target in its own right. A foundation model for EEG authentication, after fine-tuning, reduced equal error rate by 0.44–8.06 percentage points relative to the state of the art {cite:p}`Fallahi2026neuroshield`. The same identity structure that makes authentication possible can act as a confound when the target is a clinical or cognitive state, as the embedding audits above suggest {cite:p}`Madapura2026quantifying, Kommineni2026aperiodic`. Site effects behave similarly. The variant with the best in-site balanced accuracy had lower zero-shot accuracy than the full model, and performance rose monotonically with the number of training sites {cite:p}`Wong2026crcc`.

The most direct audit of foundation models on this point is the FMScope study {cite:p}`Lin2026identity`. Across small-N clinical resting-state datasets under subject-disjoint cross-validation, frozen and fine-tuned LaBraM, CBraMod and REVE were dominated by subject variance. Fine-tuning amplified subject-identity variance in every cell but amplified label variance only where a consensus cross-subject signal existed {cite:p}`Lin2026identity`. Its conclusion is that subject-disjoint splitting is necessary but not sufficient when foundation-model features align with stable subject traits. {ref}`sec-transfer-generalisation` treats FMScope, DEFT and MindAlign as subject-identity interventions. Here the relevant point is the remedy's size. A disentangling adapter added at fine-tuning time improved mean balanced accuracy by 0.0460 across 24 matched backbone–dataset cells, with a clustered-bootstrap 95% CI of 0.0240 to 0.0745 (cross-subject; author-defined) {cite:p}`Deng2026deft`. Identity residualisation is built into a newer latent-predictive model {cite:p}`Yu2026neural`. Normalising embeddings was reported to give a 10% balanced-accuracy improvement in the embedding audit above {cite:p}`Madapura2026quantifying`. Brain-foundation-model embeddings have also been used to select and align source subjects for cross-subject motor imagery {cite:p}`Wu2025brain`. A registered study proposes a planted-shortcut benchmark to measure shortcut reliance directly {cite:p}`Kartic2026interpretability`.

:::{margin} Provenance
**Source:** "We find that while embeddings of single EEG crops of an untrained encoder are only minimally more similar within-subject than between-subject (ratio of 1.1x), this effect is much more pronounced after pretraining ELM e,l [sic] on correctly paired reports ( 6.3x), and even more so after pretraining on shuffled reports ( 15.7x; figure 3" {cite:p}`Gijsen2024eeg`
**Replication:** single study, unreplicated
:::

:::{admonition} Evidence Conflict: is a subject-disjoint split enough?
:class: warning
{cite:t}`Jacques2026zero` describe subject-disjoint splitting as a separation that "guarantees that there is zero subject overlap between sets, forcing the model to learn universal brain patterns instead of memorizing subject-specific EEG fingerprints." {cite:t}`Gijsen2024eeg` measure what pretraining does to subject structure. Embeddings of an untrained encoder were only minimally more similar within-subject than between-subject (ratio of 1.1x). The ratio rose to 6.3x after EEG–language pretraining on correctly paired reports and to 15.7x after pretraining on shuffled reports. Pretraining on shuffled reports still improved pathology detection over an untrained encoder, so subject-level alignment carries part of the gain even when report semantics are destroyed. The first paper treats the split as sufficient; the second shows that pretraining sharpens exactly the structure the split is meant to neutralise. The conflict is unresolved.
:::

Leakage also enters through the pretraining corpus itself. Downstream benchmarks are often drawn from the same archives used for pretraining, and in some cases the downstream dataset is inside the pretraining list. An audit of EEG foundation models counted reported downstream results whose dataset appeared in the model's pretraining list or a sub-corpus of a pretraining collection {cite:p}`Li2026corpus`. Whether overlap inflates accuracy is unresolved. In a controlled test, LaBraM, whose corpus contains PhysioNet, did not lose detectably more accuracy moving to held-out Cho2017 than a control model that saw neither (+0.6 points, 95% CI −4.6 to +5.8, too wide to exclude a 3-point effect; cross-subject; author-defined) {cite:p}`Li2026corpus`. Frozen REVE embeddings, by contrast, separate two clinical cohorts at AUROC 1.000 {cite:p}`Zare2026negative`. An accuracy-level null and a representation-level ceiling are not logically incompatible, but they point to opposite conclusions about whether overlap needs controlling. One masked-autoencoder paper explicitly flagged that a competitor's downstream dataset lay inside that competitor's pretraining corpus {cite:p}`Kulkarni2026manas`. Full fine-tuning underperformed the frozen backbone when the backbone had already seen the target dataset {cite:p}`Ma2026scope`. A sleep model found that 756 SHHS-1 test subjects were also in its SHHS-2 pretraining set and reported the 960 non-overlapping subjects separately {cite:p}`Huang2026unified`. CBraMod's TUEV-excluded pretraining run is the clearest positive example of controlling this path {cite:p}`Wang2024cbramod`. A further form of leakage is the within-subject protocol itself. Train and test may share participants and sentence identities there, so reconstruction quality can draw on identity-level regularities {cite:p}`Bao2026mindvoice`. Multi-task joint training brought cross-dataset gains, but generalisation to unseen subjects was explicitly not tested {cite:p}`Lu2025unimind`.

Split protocol can move headline numbers by as much as, or more than, typical architectural or pretraining differences, although the studies below measure it on different data from those differences. Across 266 runs spanning 18 datasets and 37 tasks executed under one specification, within-subject evaluation beat cross-subject evaluation by a mean of 12.6 percentage points (multiple splits; a named benchmark harness) {cite:p}`Qin2026eeg`. An adapter for EEG image retrieval reported within-subject Top-1 accuracy of 95.4% against 35.5% cross-subject on the same dataset (reported in the abstract) {cite:p}`Jin2026rpa`. The measured benefit of pretraining in a multimodal seizure model depended on the split. Balanced accuracy was 0.9957 under a random-session split and 0.9718 with a whole subject held out, and pretraining mainly reduced false alarms in the first case {cite:p}`Lu2026multimodal`. A seizure model reported 0.874 AUROC on the standard CHB-MIT split but mean leave-one-subject-out balanced accuracy of 0.558 across 19 subjects (reported in the abstract) {cite:p}`Bakhtiarvand2026multimodal`. A conversational EEG-language model's 40-way accuracy was 0.096 subject-dependent and 0.074 subject-independent, against a chance level of 0.033 {cite:p}`Zeng2025wavemind`. One mixture-of-experts model adopted subject-dependent splits on emotion datasets specifically to stay comparable with baselines {cite:p}`Xiong2026prise`. Another reported higher subject-level than sample-level accuracy with a foundation-model adapter {cite:p}`Singh2025ead`. A motor-imagery pipeline reported state-of-the-art decoding while fine-tuning on 30% of a single session from each target user, a within-subject protocol that is not comparable with the cross-subject numbers above {cite:p}`Liu2026mirepnet`. Conversely, one self-supervised study evaluated every compared method under leave-one-subject-out, including methods designed for within-subject use {cite:p}`Wang2024cascaded`. Under leakage-audited, participant-grouped validation, implementations that included deep architectures failed to beat chance on cross-subject vowel decoding {cite:p}`Li2026leakage`. A survey of foundation models pretrained on non-EEG data names insufficient cross-subject generalisation as the first open challenge {cite:p}`Li2025foundation`. These differences are large enough that a foundation-model number without its split tag cannot be interpreted.

(sec-ssfm-rebenchmarks)=
## Independent re-benchmarks and the TUAB band

Self-reported foundation-model results are produced under each paper's own protocol, against baselines that are often copied from earlier papers. Independent re-benchmarks that re-run released models under one protocol change the picture. An evaluation of 12 open-source foundation models on 13 datasets under leave-one-subject-out and within-subject few-shot protocols found that specialist models trained from scratch took 16 first places and 47 top-3 placements {cite:p}`Liu2026eegb`. The best foundation model, CBraMod with 4.0M parameters, had an average rank of 6.56, against 7.40 for EEGNet with about 2K parameters. With a Nemenyi critical difference of 4.94 at α = 0.05, the ranks were not statistically separable {cite:p}`Liu2026eegb`. That finding is independently replicated. A second benchmark across 12 ERP datasets found that existing foundation models show no clear advantage over supervised models trained from scratch, with EEG Conformer at the best average rank of 3.83 across the 12 datasets (12 ERP datasets; subject-independent Monte Carlo cross-validation; author-defined) {cite:p}`Wang2026benchmarking`. Against this, an invariance-oriented pretraining objective was reported, on its own ten-dataset benchmark, to rank first among recent foundation models on 26 of 30 linear-probing and 24 of 30 fine-tuning metrics and to surpass task-specific specialist encoders (cross-subject; author-defined) {cite:p}`Dou2026taming`. The two differ in task family (time-locked ERP against mixed clinical and state tasks), in how many foundation models were compared and in whether baselines were tuned per model, so the disagreement is only partially resolved. With model-tailored hyperparameter optimisation applied equally to both arms, well-tuned supervised baselines matched or beat tuned foundation models on smaller datasets {cite:p}`Wang2026eegc`. EEGNet significantly outperformed the top foundation models on BCI IV 2b at p < 0.01, while LaBraM kept an advantage on TUEV and TUAB.

:::{margin} Provenance
**Source:** "Specialist models achieved 16 first-place finishes and 47 top-3 placements, outperforming the selected FMs." {cite:p}`Liu2026eegb`
**Replication:** independently replicated
:::

Matched-recipe comparisons explain part of the gap between self-report and re-benchmark. Under one fine-tuning recipe shared by all models, LaBraM did not beat EEGNet on either motor-imagery dataset: 79.1% against 82.1% on PhysioNet and 66.9% against 69.2% on Cho2017 {cite:p}`Li2026corpus`. Under LaBraM's own recipe it gained 4.0 and 4.9 points and drew level, at +0.5 points (95% CI −1.7 to +2.8) on PhysioNet (cross-subject; author-defined; reported in the abstract). In that comparison the fine-tuning recipe accounted for the whole difference between the two models. In a matched comparison, validation-selected CBraMod fine-tuning reached 0.4796 accuracy, below EEG Conformer (0.5305) and ShallowConvNet (0.6962), with no subject-level wins for the foundation-model arm (within-subject, held-out session; author-defined) {cite:p}`Zhou2026matched`. EEGNet significantly outperformed LaBraM, by 4.0 points, and EEGMamba, by 4.7 points, on speech-mode decoding (cross-subject; author-defined) {cite:p}`Khanday2026eeg`. Both results have been independently replicated. Other benchmarks are more favourable to foundation models. On AdaBrain-Bench, LaBraM and CBraMod achieved higher macro-average scores than the strongest traditional model {cite:p}`Wu2025adabrain`. On EEG-FM-Bench, REVE achieved the strongest average balanced accuracy under a matched full-parameter multi-task protocol, a comparison that also reflects differences in objective and checkpoint compatibility {cite:p}`Xiong2025eeg`. A further model reported that it "outperforms recent EEG foundation model baselines on 229 of 234 tasks, improving mean AUROC from 0.65 for the strongest baseline to 0.74" under frozen-encoder probing on clinical labels {cite:p}`Cao2026clef`. That protocol differs from the BCI audits in which a compact supervised network matched several foundation models {cite:p}`Sirca2026accuracy`.

:::{admonition} Evidence Conflict: CBraMod's self-reported state of the art against an independent re-benchmark
:class: warning
{cite:t}`Wang2024cbramod` report that "CBraMod achieves state-of-the-art performance across all the tasks, highlighting its successful generalizability", under per-dataset splits of the authors' design. {cite:t}`Liu2026eegb` re-evaluate open-source foundation models, CBraMod included, against specialists trained from scratch under leave-one-subject-out and few-shot scenarios and report, pooled over both, that "Specialist models achieved 16 first-place finishes and 47 top-3 placements, outperforming the selected FMs." The split and evaluation protocols differ, so the numbers are not comparable. CBraMod still had the best average rank of any model in the re-benchmark, while specialists collected most first places, so the disagreement concerns the size and consistency of the margin over specialists more than the ordering itself. The conflict is open.
:::

:::{admonition} Evidence Conflict: do foundation models outperform supervised specialists?
:class: warning
On one side, a convolution-first architecture "trained from scratch on individual datasets outperforms previous best single-task models, and for many tasks even surpasses large-scale pretrained EEG FMs" {cite:p}`Mahuas2026cocot`. A clinical comparison reports that "simpler models often remain competitive, particularly under clinical distribution shifts" {cite:p}`Kastrati2025eeg`. On the other side, a benchmarking study reports that "pretrained EEG FMs outperform strong supervised baselines on most evaluated tasks and provide meaningful transfer benefits over supervised training from scratch" {cite:p}`Chen2026benchmarking`. The Uni-NTFM authors write: "Even without fine-tuning, the model consistently outperforms traditional task-specific methods and other pretrained foundation models across the majority of tasks" {cite:p}`Chen2025uni`. The four papers use different benchmarks and protocols, and no numeric margin can be carried across them. The conflict is unresolved.
:::

Headline TUAB numbers show how little separates foundation models once protocol is fixed, and how often the protocol is not stated. Five foundation-model papers report single-model balanced accuracy between 0.7844 and 0.8289 on TUAB (see {numref}`fig-sec5-tuab-headline-by-protocol`a). A supervised decoding study reported recording-level accuracies in a narrow range of 81–86% across feature-based and end-to-end decoders, over about 3,000 recordings {cite:p}`Gemein2020machine`. That is a different metric on a different scoring unit, shown separately in {numref}`fig-sec5-tuab-headline-by-protocol`b. Only LaBraM states that it follows the BIOT patient-grouped split, and LUNA states the official TUAB split for its TUAB number {cite:p}`Jiang2024large, Doner2025luna`. Uni-NTFM does not state a split, FEMBA uses the predefined TUAB train–test split without saying whether its randomised splits elsewhere are subject-disjoint, and CBraMod states subject-wise splits for each dataset {cite:p}`Chen2025uni, Tegon2025femba, Wang2024cbramod`. LaBraM and CBraMod score 10-s crops, not recordings. Additional TUAB values reported outside the figure fall in the same band under unstated or mixed splits: 0.825 for a 3.8M-parameter sleep-pretrained model against 0.826 for LaBraM-Huge {cite:p}`LehnSchioler2026pretraining`, and 81.88% for a jointly pretrained fMRI/EEG/MEG model {cite:p}`Guo2026brain`. A clinical model fine-tuned on an internal dataset noted that the TUAB leaderboard models it was compared with were trained on the TUAB training set, not externally validated {cite:p}`Bussalb2025automatic`. Within this band, differences of a point or two are of the same order as, or smaller than, the split and adaptation effects documented above, though those effects were measured on other benchmarks. {ref}`sec-clinical-applications` returns to TUAB with clinical scoring conventions.

:::{figure} ../figures/fig_sec5_tuab_headline_by_protocol.png
:name: fig-sec5-tuab-headline-by-protocol
:width: 85%
**Headline TUAB numbers sit in a narrow band.** (a) Single-model balanced accuracy for abnormal-EEG detection on TUAB as reported by five foundation-model papers, rescaled to 0–1. Colour gives the split-protocol class and fill gives split confidence: filled where the paper states the official or BIOT-convention TUAB split, hollow where it does not. All five use author-defined evaluation. (b) A supervised reference on a different metric: recording-level plain accuracy across feature-based and end-to-end decoders. The x-axis spans 0.76–0.87 only, so the spread is magnified; no mean, median or regression is computed. Each paper appears once. {cite:t}`Wang2024cbramod` use the dataset-provided TUAB training and test splits, with training subjects divided 80/20 for validation as in BIOT, and state subject-wise splits for their other datasets. {cite:t}`Gemein2020machine` is recording-level plain accuracy given as a range (81-86%) over many decoders; it is not a single-model balanced accuracy and is shown as a reference band, not a point. {cite:t}`Jiang2024large` and {cite:t}`Wang2024cbramod` balanced accuracy is computed on 10-s crops, not on recordings. Split protocol is unclear for {cite:t}`Chen2025uni`; {cite:t}`Tegon2025femba` uses the pre-defined TUAB train-test split without stating subject separation, and the value for {cite:t}`Doner2025luna` rests on the source text, not on its abstract. The evaluation unit (10-s crop or recording) is not stated for these three papers, and row labels give the unit for each entry. Values were converted to a common 0-1 scale; {cite:t}`Jiang2024large` and {cite:t}`Doner2025luna` appear once each. Asterisk: value taken from the paper's abstract. Sources: {cite:p}`Jiang2024large, Wang2024cbramod, Tegon2025femba, Doner2025luna, Chen2025uni, Gemein2020machine`.
:::

:::{dropdown} 📓 Figure code
```python
import os, sys
sys.path.insert(0, os.getcwd()); sys.path.insert(0, '../scripts')
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from shared_style import COLORS, SPLIT_COLOR_KEY, apply_style, apply_compact_style, save_figure

apply_style(); apply_compact_style()
df = pd.read_csv('../data/fig_sec5_tuab_headline_by_protocol_data.csv')
print('rows total:', len(df))
print('excluded duplicates:', df.loc[df.panel == 'excluded_duplicate', 'cite_key'].tolist())
A = df[df.panel == 'A'].copy()
B = df[df.panel == 'B'].copy()
print('panel a rows:', len(A), '| panel b rows:', len(B))
assert A.cite_key.is_unique

# ---

LABELS = {'Jiang2024large': 'Jiang et al. 2024', 'Chen2025uni': 'Chen et al. 2025', 'Tegon2025femba': 'Tegon et al. 2025', 'Doner2025luna': 'Döner et al. 2025', 'Gemein2020machine': 'Gemein et al. 2020', 'Wang2024cbramod': 'Wang et al. 2024'}  # author-year labels
A = A.sort_values('cite_key')
fig, (ax, axb) = plt.subplots(2, 1, figsize=(6.0, 4.8), gridspec_kw={'height_ratios': [5, 1.2], 'hspace': 1.05},
                              sharex=True)
for y, (_, r) in enumerate(A.iterrows()):
    col = COLORS[SPLIT_COLOR_KEY.get(r.split_protocol_class, 'split_unclear')]
    stated = r.split_confidence != 'split not stated'
    ax.scatter(r.value_0_1, y, s=46, marker='o', facecolor=col if stated else 'white', edgecolor=col, lw=1.4, zorder=3)
    star = '*' if r.text_access != 'fulltext' else ''
    shown = str(r.reported_value).replace('+/-', '\u00b1')
    ax.text(r.value_0_1 + 0.002, y + 0.22, f"{shown}{star}", fontsize=7, color=COLORS['gray_900'])
ax.set_yticks(range(len(A)))
ax.set_yticklabels([f"{LABELS.get(k, k)}{'*' if t != 'fulltext' else ''}\n[unit: {u}]" for k, t, u in zip(A.cite_key, A.text_access, A.eval_unit)], fontsize=7.5)
ax.tick_params(labelbottom=True)  # panel (a) keeps its own tick labels
ax.set_ylim(-0.6, len(A) - 0.3)
ax.set_title('Single-model balanced accuracy on TUAB (as reported, rescaled to 0\u20131)', fontsize=9, loc='left')
ax.text(-0.25, 1.04, 'a', transform=ax.transAxes, fontsize=11, fontweight='bold')
leg = [Line2D([], [], marker='o', ls='', mfc=COLORS['split_multiple'], mec=COLORS['split_multiple'],
              label='dataset train/test split stated; training subjects split 80/20 (class: multiple)'),
       Line2D([], [], marker='o', ls='', mfc=COLORS['split_unclear'], mec=COLORS['split_unclear'],
              label='official split stated, subject separation not stated'),
       Line2D([], [], marker='o', ls='', mfc='white', mec=COLORS['split_unclear'], label='split not stated')]
ax.legend(handles=leg, loc='lower left', bbox_to_anchor=(0.0, -0.42), fontsize=6.5, frameon=False, ncol=1)

for _, r in B.iterrows():
    axb.axvspan(r.band_low, r.band_high, ymin=0.25, ymax=0.75, color=COLORS['gray_300'])
    axb.text((r.band_low + r.band_high) / 2, 0.5, f"{LABELS.get(r.cite_key, r.cite_key)}: {r.reported_value}% accuracy (recordings)",
             ha='center', va='center', fontsize=7, transform=axb.get_xaxis_transform())
axb.set_yticks([])
axb.spines['left'].set_visible(False)
axb.set_title('Different metric: recording-level plain accuracy range across decoders', fontsize=9, loc='left')
axb.text(-0.25, 1.25, 'b', transform=axb.transAxes, fontsize=11, fontweight='bold')
axb.set_xlim(0.76, 0.87)
axb.set_xlabel('Value (0\u20131 scale)')
axb.text(1.0, -1.25, '* value from the paper\'s abstract', transform=axb.transAxes, ha='right', fontsize=6.5,
         color=COLORS['gray_500'])
print(A[['cite_key', 'value_0_1', 'split_confidence']].to_string(index=False))

# ---

save_figure(fig, '../fig_sec5_tuab_headline_by_protocol.png')
print('saved ../fig_sec5_tuab_headline_by_protocol.png')
```
:::

The benchmarks themselves are beginning to converge. Open EEG Bench evaluates foundation models across 12 pre-windowed datasets and eight fine-tuning strategies through a single call {cite:p}`Guetschel2026open`. NeuroAtlas evaluates clinical EEG domains and found that pretrained models perform largely on par, with only narrow advantages for a few. Its authors concluded that "current models do not yet deliver on the promise of an out-of-the-box unified EEG model" {cite:p}`Kontras2026neuroatlas`. A benchmark of ten foundation models on 54 datasets was motivated by the observation that evaluation settings alone can substantially alter results {cite:p}`Lu2026omnieeg`. It found a median rank correlation of ρ = −0.27 between the number of pretraining datasets and average rank (p = 1.1 × 10⁻⁷), where a lower rank is better (multiple splits; OmniEEG-Bench, a standardised benchmark distinct from Open EEG Bench). The 2025 EEG Foundation Challenge evaluates zero-shot generalisation to new tasks and new subjects on a withheld release, with training, validation and test releases separated by subject to avoid leakage {cite:p}`Aristimunha2025eeg`. Across seven datasets, no single foundation model was best (split not stated; a named benchmark). An instance-level selector raised accuracy from 53.7% for the single best model to 66.9%, against an oracle ceiling of 83.7% {cite:p}`Zhang2026eegd`. A registered comparison argues that published evaluations of the same models reach opposite conclusions because they are not commensurable {cite:p}`Li2026benchmarks`. A systematic review of 19 studies reaches the same conclusion {cite:p}`Portmann2026systematic`. {ref}`sec-datasets-benchmarks-evaluation` describes these protocols. The point here is that a foundation-model ranking is a property of the protocol as much as of the models.

(sec-ssfm-checklist)=
## What the five-point checklist shows

The preceding subsections point to five questions that any foundation-model claim should answer. Was the same architecture trained from random initialisation under the same protocol? Was subject identity analysed as a possible carrier of the gain? Do the split and evaluation protocol match those of the numbers being compared? Are baseline code and weights available? Are the model's weights, code and licence released? {numref}`fig-sec5-fm-scrutiny-checklist-heatmap` codes 72 papers that train, adapt or independently evaluate foundation models, including benchmark and audit papers, on these five items. The headline models discussed above are rated separately in {numref}`tbl-sec5-fm-claims`. An item is coded "reported" only when a sentence in the paper states it, "contradicted" when a sentence states the opposite, and "not reported" otherwise, including where the item could only be inferred.

:::{figure} ../figures/fig_sec5_fm_scrutiny_checklist_heatmap.png
:name: fig-sec5-fm-scrutiny-checklist-heatmap
:width: 100%
**Checklist compliance differs by item and by coding pass.** (a, b) Counts of reported (green), not reported (grey, hatched //) and contradicted (pink, count marked x) ratings on the five-point scrutiny checklist (random-init control, subject-identity confound, split-protocol match, baseline artefact availability, release status), one panel per coding pass, with n papers per panel. Within each bar, segments hatched xx are intracranial or mixed-modality models and segments hatched with dots are papers coded from abstracts. No performance numbers are plotted and the two passes are not merged. (c) Number of item ratings in each pass that differ from the corpus-wide checklist table, for the papers present in both. Four records withdrawn from the evidence base on integrity grounds were removed before plotting. Ratings come from two coding passes with different procedures (35 papers coded on retrieved text vs 37 coded by targeted full-text search); their 'reported' rates differ markedly (e.g. baseline artefacts 25/35 vs 7/37) and are shown separately. Two papers ({cite:t}`Zhang2023brant`, {cite:t}`Tai2026pretrained`) were coded from abstracts only. Intracranial foundation models (Brant, BrainBERT, DIVER-1) are included alongside scalp-EEG models. For 71 of these 72 papers, 45 of 355 item ratings differ from the corpus-wide FM checklist table. Panel c recomputes this comparison against the current version of that table and finds 47 of 355. Papers coded include {cite:p}`Zhang2023brant, Tai2026pretrained, Wang2023brainbert, Han2025diverb, Shen2026benchmark, Jalali2026mosaic, Wu2026neuro, Zhou2026recasting`.
:::

:::{dropdown} 📓 Figure code
```python
import os, sys
sys.path.insert(0, os.getcwd()); sys.path.insert(0, '../scripts')
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from shared_style import COLORS, apply_style, apply_compact_style, save_figure, add_panel_label, HATCHES

apply_style(); apply_compact_style()
DATA = '../data/fig_sec5_fm_checklist_by_batch_data.csv'
CONC = '../data/fig_sec5_fm_checklist_concordance_data.csv'
df = pd.read_csv(DATA)
cc = pd.read_csv(CONC)
for i in df.index[df['corrected_verdict'].notna()]:  # verified per-paper corrections (original in original_verdict)
    df.at[i, df.at[i, 'corrected_item']] = df.at[i, 'corrected_verdict']
cc.loc[cc['corrected_verdict'].notna(), 'verdict_this_table'] = cc['corrected_verdict']
print('rows (papers):', len(df), '| by batch:', df.groupby('batch').size().to_dict())
print('rows excluded from plot: 0 (all 72 rows usable; 4 flag-only modality rows are hatched)')
print('concordance rows:', len(cc), 'papers matched:', cc.cite_key.nunique())

# ---

ITEMS = ['random_init_control', 'subject_identity_confound', 'split_protocol_match',
         'baseline_artifact_availability', 'release_status']
LABELS = ['Random-init control', 'Subject-identity confound', 'Split-protocol match',
          'Baseline artefact availability', 'Release status']
VERDICTS = ['reported', 'not_reported', 'contradicted']
VCOL = {'reported': COLORS['verdict_reported'], 'not_reported': COLORS['verdict_not_reported'],
        'contradicted': COLORS['verdict_contradicted']}
VHATCH = {'reported': '', 'not_reported': HATCHES['not_reported'], 'contradicted': ''}

def stratum(r):
    if r['text_access'] != 'fulltext':
        return 'abstract'
    if r['modality'] == 'intracranial/mixed':
        return 'intracranial'
    return 'scalp'

df['stratum'] = df.apply(stratum, axis=1)
batches = sorted(df.batch.unique())
counts = {}
for b in batches:
    g = df[df.batch == b]
    for it in ITEMS:
        for v in VERDICTS:
            for s in ['scalp', 'intracranial', 'abstract']:
                counts[(b, it, v, s)] = int(((g[it] == v) & (g.stratum == s)).sum())
summary = pd.DataFrame([{'batch': b, 'item': it, 'verdict': v,
                         'n': sum(counts[(b, it, v, s)] for s in ['scalp', 'intracranial', 'abstract'])}
                        for b in batches for it in ITEMS for v in VERDICTS])
print(summary.pivot_table(index=['batch', 'item'], columns='verdict', values='n').to_string())

# ---

fig = plt.figure(figsize=(7.2, 7.0))
gs = fig.add_gridspec(2, 2, height_ratios=[1.0, 0.62], hspace=0.85, wspace=0.08)
axes = [fig.add_subplot(gs[0, 0]), fig.add_subplot(gs[0, 1])]
for pi, (ax, b) in enumerate(zip(axes, batches)):
    g = df[df.batch == b]
    n = len(g)
    y = np.arange(len(ITEMS))[::-1]
    for yi, it in zip(y, ITEMS):
        left = 0
        for v in VERDICTS:
            for s in ['scalp', 'intracranial', 'abstract']:
                c = counts[(b, it, v, s)]
                if c == 0:
                    continue
                hatch = VHATCH[v]
                if s == 'intracranial':
                    hatch = HATCHES['intracranial']
                elif s == 'abstract':
                    hatch = HATCHES['abstract_only']
                ax.barh(yi, c, left=left, color=VCOL[v], hatch=hatch, edgecolor='white' if hatch == '' else '#555555',
                        linewidth=0.4, height=0.7)
                left += c
            tot = sum(counts[(b, it, v, s)] for s in ['scalp', 'intracranial', 'abstract'])
            if v == 'reported' and tot > 0:
                ax.text(tot / 2, yi, str(tot), ha='center', va='center', fontsize=7, color='white', fontweight='bold')
            if v == 'contradicted' and tot > 0:
                ax.text(left + 0.4, yi, f'x{tot}', ha='left', va='center', fontsize=7, color=COLORS['verdict_contradicted'])
    ax.set_xlim(0, max(len(df[df.batch == bb]) for bb in batches) + 3)
    ax.set_yticks(y)
    ax.set_yticklabels(LABELS if pi == 0 else [])
    ax.set_xlabel('Papers (count)')
    short = 'Coded on retrieved text' if b.startswith('A') else 'Coded by targeted full-text search'
    ax.set_title(f'{short}\n(n = {n} papers)', fontsize=9)
    add_panel_label(ax, 'ab'[pi], x=-0.03 if pi else -0.02, y=1.16, fontsize=11)

handles = [Patch(facecolor=VCOL['reported'], label='reported'),
           Patch(facecolor=VCOL['not_reported'], hatch=HATCHES['not_reported'], edgecolor='#555555', label='not reported'),
           Patch(facecolor=VCOL['contradicted'], label='contradicted (x = count)'),
           Patch(facecolor='white', hatch=HATCHES['intracranial'], edgecolor='#555555', label='intracranial / mixed-modality model'),
           Patch(facecolor='white', hatch=HATCHES['abstract_only'], edgecolor='#555555', label='coded from abstract only')]
fig.legend(handles=handles, loc='upper center', bbox_to_anchor=(0.5, 0.405), ncol=3, frameon=False, fontsize=7)

# concordance table (panel c)
axc = fig.add_subplot(gs[1, :]); axc.axis('off')
cc['disagree'] = cc.verdict_this_table != cc.verdict_corpus_table
rows = []
for it, lab in zip(ITEMS, LABELS):
    r = [lab]
    for b in batches:
        g = cc[(cc.batch == b) & (cc.item == it)]
        r.append(f'{int(g.disagree.sum())} / {len(g)}')
    g = cc[cc.item == it]
    r.append(f'{int(g.disagree.sum())} / {len(g)}')
    rows.append(r)
tot = ['All items'] + [f"{int(cc[cc.batch == b].disagree.sum())} / {len(cc[cc.batch == b])}" for b in batches] + \
      [f'{int(cc.disagree.sum())} / {len(cc)}']
rows.append(tot)
tab = axc.table(cellText=rows, colLabels=['Checklist item', 'Batch a', 'Batch b', 'Both batches'],
                loc='center', cellLoc='center', colLoc='center')
tab.auto_set_font_size(False); tab.set_fontsize(7.5); tab.scale(1, 1.25)
for (ri, ci), cell in tab.get_celld().items():
    cell.set_width(0.34 if ci == 0 else 0.2)
for (ri, ci), cell in tab.get_celld().items():
    cell.set_edgecolor(COLORS['gray_300'])
    if ri == 0 or ri == len(rows):
        cell.set_text_props(fontweight='bold')
axc.set_title('Item-verdicts differing from the corpus-wide checklist table (disagreements / paired verdicts, '
              f'{cc.cite_key.nunique()} papers)', fontsize=8.5)
add_panel_label(axc, 'c', x=-0.02, y=1.22, fontsize=11)
print('total disagreements:', int(cc.disagree.sum()), 'of', len(cc))

# ---

save_figure(fig, '../fig_sec5_fm_scrutiny_checklist_heatmap.png')
print('saved ../fig_sec5_fm_scrutiny_checklist_heatmap.png')
```
:::

Read pass by pass, the figure supports a narrower statement than the one usually made about foundation-model reporting. In the first coding pass (35 papers), random-initialisation controls were reported in 21, subject-identity analyses in 17, split-protocol match in 28, baseline artefacts in 25 and release status in 26. In the second pass (37 papers), coded by targeted search of each paper's text, the corresponding counts were 21, 14, 24, 7 and 11. Pooled over the 72 papers, subject-identity analyses (43.1%) and baseline-artefact availability (44.4%) are reported in a minority, while random-initialisation controls (58.3%) and release status (51.4%) are reported in a slight majority. The two passes disagree most on baseline artefacts and release, which is why they are shown separately. The difference between them most likely reflects the coding procedure, not the literature. Against the corpus-wide checklist table, 35 of 175 item ratings differ in the first pass and 12 of 180 in the second (see {numref}`fig-sec5-fm-scrutiny-checklist-heatmap`c). The most common disagreement is an item coded as reported here and as not reported there. The pooled shares should therefore be read as approximate.

Two things hold in both passes. First, contradicted ratings concentrate on split-protocol match, where 1 paper in the first pass and 7 in the second are coded as contradicted. LUNA's randomised sample-level splits for TUAR and TUSL, rated in {numref}`tbl-sec5-fm-claims`, are an example of this pattern {cite:p}`Doner2025luna`. Second, a subject-identity analysis is reported for fewer than half of the papers in the first pass (17 of 35) and in the second (14 of 37). A subject-disjoint split, which many papers offer in its place, does not by itself rule out the confound, as one of these studies argues and as the strong subject-identity structure the other two find in foundation-model embeddings suggests {cite:p}`Lin2026identity, Gijsen2024eeg, Kommineni2026aperiodic`. The figure does not show that compliance predicts which claims hold, and the checklist is offered here as a reading aid, not as a score. {ref}`sec-reproducibility-reporting` extends the same audit to the whole evidence corpus.

Among models that are publicly hosted, documentation is common but incomplete. A cross-sectional audit of 66 brain foundation models on Hugging Face found licence documentation in 89.4% (95% CI 79.7–94.8%) and training-data provenance in 81.8% {cite:p}`Feldick2026training`. Participant consent was documented in 0% (95% CI 0.0–5.5%) and intended-use restrictions in 10.6%, and documentation completeness increased with model popularity. Because hosted models are selected for release, these rates are an upper bound for the field. Release matters because it allows independent re-runs. NOMAD-EEG's comparison re-ran every foundation model from released weights under one protocol {cite:p}`Helwan2026nomad`. A public corpus of 77 redistributable datasets was enough to retrain REVE-Base to within seed-to-seed variation of the released model under linear probing, though a gap remained after fine-tuning {cite:p}`Shahi2026eegdash`. Where baselines are not released, papers fall back on quoting numbers. One auditory-attention study quoted several baselines from their source papers because no code was available, so its comparisons mix re-run and transcribed values {cite:p}`Fan2023dgsd`. Another stated that its comparison was not fully controlled, because the proposed model was fine-tuned while the baselines used fixed-feature classifiers {cite:p}`Sukhbaatar2026bandvq`.

(sec-ssfm-beyond-scalp)=
## Beyond scalp classification: sleep, intracranial, multimodal and language-aligned models

Sleep has the deepest unlabelled archives, and many sleep papers report within-paper gains from pretraining, especially with few labels {cite:p}`Yang2023self`. The gains are not uniform. A from-scratch encoder came close to pretrained LaBraM on EEG-only staging {cite:p}`Mehdi2026comparative`, and in cross-dataset transfer between sleep corpora supervised training has been reported to be superior in one direction, from ISRUC-Sleep to Sleep-EDFX {cite:p}`Lee2024neuronet` (see {ref}`sec-supervised-architectures`). On a 17,467-recording clinical polysomnography benchmark, several pretraining methods performed comparably for staging, apnoea diagnosis and age estimation, but contrastive pretraining significantly outperformed the others for disease and mortality prediction (cross-subject; a named benchmark) {cite:p}`Kjaer2025stanford`. Adding a temporal-context module to a multimodal hybrid-pretrained model improved macro-F1 by about 8.62 points for staging, 5.57 for apnoea and 2.23 for hypopnoea detection over the same model without it, for one modality combination (cross-subject; author-defined) {cite:p}`Lee2025foundational`. A multimodal polysomnography (PSG) model improved staging over existing models and stayed competitive at 2% label supervision {cite:p}`Hou2026omni`. Composing independently pretrained models ranked among the top two methods on 22 of 27 tasks {cite:p}`Chen2026sleepxa`. Further sleep work reports transfer to unseen montages and to individual identification and brain age {cite:p}`Ogg2024self` and out-of-the-box transfer to an independent paediatric cohort {cite:p}`Pandey2026bitimecrossnet`. A frozen-model adapter gave small spindle-localisation gains {cite:p}`Bollengier2026adapting`. A hybrid contrastive and masked framework worked best at a 75% masking ratio {cite:p}`Lee2024neuronet`. An ensemble beat individual staging models in 94.9% of cases {cite:p}`Rossi2025sleepyland`. Sleep pretraining also encodes health information beyond the five sleep stages, with a clear advantage over stage-supervised pretraining only for BMI and age {cite:p}`Coon2026sleep`. {ref}`sec-clinical-applications` sets these results against expert agreement.

Intracranial foundation models raise a modality question that the scalp-EEG literature often blurs. Brant was pretrained on intracranial recordings and reported benefits from model size {cite:p}`Zhang2023brant`, and its successor transferred knowledge to other physiological signals {cite:p}`Zhang2024brant`. In the first preprint version of this work, then titled Brant-2, a brain-signal model reported F1 decreases of less than 10% as labels fell from 100% to 1% {cite:p}`Yuan2024brainwave`. On leakage-aware Neuroprobe, DIVER-1 outperformed earlier intracranial foundation models without using that benchmark's pretraining data {cite:p}`Han2025diverb`. On a multi-institution intracranial benchmark with fixed splits, the best pretrained model beat the strongest non-pretrained spectral baseline by only 0.014 ROC-AUC, 0.645 against 0.631 (multiple splits; a named benchmark) {cite:p}`Chau2026imindbench`. Adding up to 25 times more cross-subject training data yielded only small or task-dependent gains there. A physiology-guided intracranial model reported that physiological supervision beat waveform reconstruction on every task in matched ablations {cite:p}`Zhang2026phase`. Unified invasive-BCI pretraining reported strong new-session and new-subject performance {cite:p}`Hong2026unibci`. CORTEG, a scalp-EEG model adapted to intracranial recordings, supported zero-shot decoding in held-out patients with positive mean correlations (finger r = 0.092, audio r = 0.112) {cite:p}`Yang2026corteg`. Self-supervised multi-channel pretraining improved SEEG seizure detection over the best baseline {cite:p}`Cai2023mbrain`, and montage-agnostic graph learning addressed patient-specific electrode layouts {cite:p}`Jalali2026mosaic`. Intracranial and mixed models are hatched separately in {numref}`fig-sec5-fm-scrutiny-checklist-heatmap` because their signal and their downstream tasks differ from scalp EEG.

Cross-modal and multimodal models extend the same template. A joint EEG–MEG model outperformed specialised and pretrained baselines under a strict cross-subject protocol, with its largest margins on MEG and joint tasks {cite:p}`Xiao2025brainomni`. A jointly pretrained fMRI/EEG/MEG model reported small fusion gains, for example LEMON balanced accuracy of 78.32% with fusion against 78.04% with EEG alone {cite:p}`Guo2026brain`. A framework that synthesises MEG from EEG with a frozen foundation-model backbone reported higher median decoding accuracy when the synthetic MEG was added {cite:p}`Li2026pre`. An EEG-pretrained transformer was fine-tuned for blood-pressure estimation from ECG and PPG {cite:p}`Toth2025finetuning`. A pretrained ECG foundation model gave the best point estimate for post-cardiac-arrest prognosis, but its improvement over a static clinical baseline had a confidence interval that included zero {cite:p}`Gao2026neuroecg`. Pretraining on simulated neural-mass EEG gave the best balanced accuracy on one dementia dataset {cite:p}`Cui2026neurodyn`. A tabular foundation model on handcrafted EEG features reported near-ceiling seizure-segment accuracy under subject-independent grouping {cite:p}`Obaido2026evaluating`.

Language and vision alignment change what a foundation model is asked to do. Language-aligned models report gains on classification {cite:p}`Jiang2025leaf, Choi2026camel`, robust cross-modal retrieval across acquisition protocols {cite:p}`Wang2026neuronarrator` and zero-shot multi-task prediction {cite:p}`Gui2026braincot`. A frozen in-context predictor beat eleven specialised and fine-tuned baselines on mean balanced accuracy without task-specific updates {cite:p}`Cai2026eeg`. Benchmarks of EEG understanding are sobering, however. Among 11 evaluated models, the best scored 41.63% in total, and cross-modal alignment subtasks stayed near the 25% chance level {cite:p}`Zhu2026eegprobe`. A black-box benchmark of large language models found its automated judge to be the dominant source of evaluation uncertainty {cite:p}`Zhou2026brainbench`. One foundation-model approach to closed-set inner-speech classification, a pre-trained BERT, performed close to chance (accuracy 0.165) {cite:p}`SumerArpak2026current`. Visual decoding with frozen image encoders reports high retrieval accuracy {cite:p}`Chen2026mindalign, Zhang2026neurobridge, Lee2025synapse`. On an out-of-distribution handwriting task, a single oculomotor independent component reproduced most of a published 94% decoding accuracy (85.6%), and two pretrained foundation models exceeded chance even under linear probing, though none outperformed the specialist models {cite:p}`Ravishankar2026handwriting`. It is a direct warning that a decodable signal may not be a neural one. {ref}`sec-interpretability-validity` examines what these embeddings encode.

Clinical and applied deployments of foundation models are beginning to appear. REVE-base gave the best event-based F1 for burst-suppression detection in ICU EEG without patient-specific calibration {cite:p}`Vasta2026evaluation`. A clinical model developed on EEGs from multiple hospitals reached expert-level AUC-ROC across 17 findings with modest declines on external validation {cite:p}`Sun2026unified`. A calibration-free code-modulated visual evoked potential (c-VEP) foundation model matched full-calibration accuracy on one dataset (68.8% against 66.2%) but fell well short on another (71.8% against 93.7%) (cross-subject; author-defined; reported in the abstract) {cite:p}`Behboodi2025leveraging`. Other applied reports include Alzheimer's detection {cite:p}`Wang2025lead, NguyenQuang2026deeptokeneeg`, Parkinson's and Alzheimer's screening with self-supervised pretraining {cite:p}`DelPup2025self` and a clinical model outperformed by CBraMod in a reported comparison {cite:p}`Bettinardi2025bioserenity`. Further reports cover continuous emotion regression {cite:p}`Zhou2026eegdancer`, microstate tokenisation {cite:p}`Ye2026brain`, asynchronous event detection {cite:p}`Wen2026neurodetr`, signal enhancement {cite:p}`Dong2026bridging`, cognitive load {cite:p}`Shama2026cognitive` and attribution mapping {cite:p}`Shama2026eeg`. The cognitive-load study reports that foundation models with group-average spatial and global temporal pooling, especially LaBraM, consistently outperform prior methods {cite:p}`Shama2026cognitive`, whereas a cross-architecture comparison on data from 109 volunteers concludes that CNNs are the best category of models for EEG {cite:p}`Avola2022analyzing`. Whether architecture choice matters in this way is only partially resolved. Generalist models were reported to beat dataset-specific specialists across 12 benchmarks {cite:p}`Yue2024braingpt`, and vision transformers applied to an EEG benchmark were reported to improve on the preceding state of the art by about 12% {cite:p}`Yang2023leveraging`. A single 0.29M-parameter tokenisation network reporting up to 100% accuracy on specific frequency bands {cite:p}`NguyenQuang2026deeptokeneeg` is the kind of result that the checklist exists to interrogate.

(sec-ssfm-outlook)=
## What the evidence supports

Four conclusions follow from this evidence. First, self-supervised pretraining improves downstream performance over an architecture-matched random-initialisation control in most papers that report the control {cite:p}`Zhou2025csbrain, Hwang2026b, Cui2024neuro, ElOuahidi2025reve, Wang2023brainbert`. The within-paper gains in {numref}`fig-sec5-pretrained-vs-random-init`a are all positive. Second, that gain is conditional and contested. Under frozen probes on standard benchmarks, on an external clinical cohort, and against well-tuned supervised baselines, it has been reported to shrink, vanish or reverse {cite:p}`Jeon2026controlled, Zare2026negative, Liu2026eegb, Li2026corpus, Wang2026benchmarking`; whether it holds in the fine-tuned settings where most papers report it remains disputed. Third, subject and dataset identity are strongly encoded in foundation-model embeddings, and one of these studies argues that a subject-disjoint split therefore cannot by itself establish subject-independent learning {cite:p}`Kommineni2026aperiodic, Gijsen2024eeg, Lin2026identity, Madapura2026quantifying`. Fourth, headline TUAB numbers sit in a band of a few points, and studies on other data report split and adaptation effects of comparable or larger size: a mean 12.6-point within- versus cross-subject gap across 18 datasets, and 3.26 AUROC points for full versus frozen fine-tuning {cite:p}`Qin2026eeg, Jiang2024large, Shen2026benchmark, Gemein2020machine`. These effects were not measured on the same benchmark, so the comparison is indicative.

None of these conclusions makes the foundation-model programme a failure. They make it a programme whose claims cannot yet be read from a leaderboard. A foundation-model result is interpretable when it reports a random-init twin, a subject-identity analysis, a split that matches its comparators, released baseline artefacts and released weights, and when it is evaluated under a named protocol such as Open EEG Bench, NeuroAtlas or MOABB {cite:p}`Guetschel2026masking, Kontras2026neuroatlas, Hong2026cortexbridge`. A handful of 2026 papers come closest to the full checklist, although none of them reports a subject-identity analysis {cite:p}`Kontras2026neuroatlas, Adith2026phymind, Chau2026imindbench, Shahi2026eegdash`. Most do not, and their gains should be treated as reported results under their own protocols, not as established facts.

Nowhere does the gap between a leaderboard result and an interpretable one matter more than on clinical corpora. The TUH corpora, including TUAB, TUEV and TUSZ, supply both pretraining data and downstream benchmarks for many of the models discussed here {cite:p}`Wang2024cbramod, Chen2024eegformer, Li2026corpus`, and they are also where clinical scoring conventions — event-based seizure scoring, recording-level pathology decisions, patient-disjoint and external validation — are strictest. The question for {ref}`sec-clinical-applications` is therefore whether the foundation-model fine-tuning claims made on those corpora still hold against random-init controls and when they are scored the way clinicians score.
