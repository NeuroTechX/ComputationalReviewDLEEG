# Original Review Request

| Field | Value |
|---|---|
| Project ID | `proj_a0776a26bfc0` |
| Captured at (UTC) | 2026-11-27T07:46:56Z |
| Pipeline version | 30 |
| Verbatim capture | `provenance/review_request.txt` |
| SHA256 of verbatim capture | `7b8ba41e29b488043b1ac2ed8044fdcf471993f83acc26d59198175795061d05` |
| Byte length of verbatim capture | 7056 |
| Review title | Deep Learning for EEG Analysis, 2019-2026: A Critical Review Since Roy et al. (2019) |

This file is the human-readable rendering of the submitted review request. The
authoritative, byte-exact copy is `provenance/review_request.txt`; where the two
differ in whitespace or markup, the `.txt` file governs.

## Verbatim user prompt

> Start a comprehensive critical literature review titled: "Deep Learning for EEG Analysis, 2019-2026: A Critical Review Since Roy et al. (2019)"
>
> GitHub Repository: https://github.com/NeuroTechX/ComputationalReviewDLEEG
> Clone it into the workspace. The files in its skills/ folder define the complete pipeline;
> nothing needs to be installed — follow the "Runtime: Claude Science" section of the orchestrator.
>
> skills/comprev-orchestrator.md — The coordinator protocol. Read this FIRST.
> It defines the routing across 21 phases, gate artifacts, and the session protocol.
> Per-phase rules live in the agent skills, which the coordinator passes to sub-agents.
>
> skills/comprev-reviewer-agent.md — The worker skill for LITREVIEW roles.
> Pass it to every LITREVIEW delegation.
>
> skills/comprev-figure-construction.md — Section writers use it for figure production.
>
> In Phase 20, push all outputs to a new branch named `review-v1`, not to `main`. The site deploys
> from `main`; the human author reads the review and merges the branch to publish it. Phase 21's
> live-URL checks therefore use the manual-checklist fallback; record that as intended.
>
> Anchor paper: Roy Y, Banville H, Albuquerque I, Gramfort A, Falk TH, Faubert J. "Deep
> learning-based electroencephalography analysis: a systematic review." J Neural Eng 2019;
> 16(5):051001 (PMID 31151119; arXiv 1901.05498). It reviewed 154 papers from 2010-2018.
> Find it by database search, then use it as the snowball root: backward citations recover its
> corpus as the baseline, and forward citations are the core of this review. Use its data-item
> dimensions (application domain, data and preprocessing, input representation, architecture,
> training procedure, evaluation and baselines, reproducibility) as the comparison frame, and
> report for each section what has changed since 2018. Its supplementary tables
> (github.com/hubertjb/dl-eeg-review, MIT licence) may be cited as a data source.
>
> Databases: arXiv, OpenAlex, Semantic Scholar and DBLP are required alongside PubMed and Europe
> PMC, because much of this literature is in ML conference proceedings (NeurIPS, ICLR, ICML) and
> IEEE venues that PubMed does not index.
>
> Builds on: this review is a NeuroTechX project that extends open community infrastructure, and
> its evaluation sections must be framed around it: MOABB (Mother of All BCI Benchmarks,
> github.com/NeuroTechX/moabb; Jayaram & Barachant 2018, and the Aristimunha et al. Zenodo release
> 10.5281/zenodo.10034223); braindecode (github.com/braindecode/braindecode) and its pretrained
> foundation-model wrappers; and Open EEG Bench (github.com/braindecode/OpenEEGBench, Zenodo
> 10.5281/zenodo.19698863), which benchmarks parameter-efficient fine-tuning of EEG foundation
> models across 12 datasets. It also covers the community challenges built on that
> infrastructure: the EEG/EMG Foundation Challenge 2026 (NeurIPS 2026 Brain and Body Workshop;
> neural-interfaces26.github.io, benchmarks at github.com/neural-interfaces26/2026-competition, run
> with Benchopt and NeuralBench; organised with Yneuro and Meta FAIR / Meta Reality Labs), its
> predecessors the EEG Foundation Challenge 2025 and BEETL 2021, and their datasets (e.g. PROTEUS,
> NEMAR nm000290). Report what these challenges show about cross-subject generalisation, returning
> versus new participants, and subject-identity shortcuts. For every result discussed, say which of these protocols (if any) it
> was evaluated under, and where a paper's numbers are not comparable to MOABB or Open EEG Bench
> numbers, say why.
>
> Required coverage (find each by database search; these are names, not DOIs to copy):
> FMScope "identity trap" (arXiv 2606.06647); NeuroAtlas (Kontras et al., NeurIPS 2026 Datasets &
> Benchmarks); NOMAD-EEG (arXiv 2610.35246); Guetschel et al. on masking geometry and JEPA collapse
> (arXiv 2609.33487); OpenEEGBench; REVE, LUNA, CBraMod, LaBraM, BIOT, BENDR, EEGPT, EEGDINO, ZUNA,
> CodeBrain, Uni-NTFM; the NeurIPS 2026 Neural Interfaces competition; and the NeurIPS 2026 EEG
> papers DEFT (arXiv 2610.14497), MAGE (2611.09928), multi-teacher distillation pretraining
> (2603.04478), CORTEG (2605.10337) and MindAlign (2605.24523). The critic and the
> reproducibility analysis must check, for each foundation-model claim: whether a random-init
> control was reported; whether subject identity can explain the gain (subject-disjoint splits do
> not rule this out); whether the split protocol (within-subject, pooled, cross-subject) matches the
> numbers it is compared with; whether baselines have public code and weights; and whether weights,
> code and licence are released.
>
> Replication evidence: the NeuroTechX EEG-FM Atlas (github.com/m9h/emeg-fm) holds hands-on re-runs
> of these models. It has no DOI, so do not cite it as a finding; it may be named by URL in
> Methods or the limitations as related work in progress.
>
> Search completeness (lessons from the pilot run of this pipeline):
> - Forward citations of the anchor (about 2,000 works in OpenAlex) must be paged through
>   exhaustively and screened, not sampled by top-cited or most-recent pages.
> - Run to the saturation criterion in every cluster; do not exit on reaching the paper target.
> - An OpenAlex API key is configured in Credentials; use it. Semantic Scholar keyword search was
>   rate-limited in the pilot: back off and retry, and use its per-paper endpoints.
> - DBLP served a bot-check page on every request in the pilot. Do not circumvent it. Cover its
>   venues through OpenAlex and Semantic Scholar venue filters (NeurIPS, ICLR, ICML, AAAI, IEEE
>   TNSRE, IEEE TBME, J Neural Eng) and record DBLP as unavailable if it still is.
>
> Environment: `myst build` needs node >= 22 with npm (current mystmd refuses older). The shared
> python environment has neither; create a dedicated conda environment for the MyST toolchain
> (nodejs and mystmd from conda-forge), as the pilot did, and record the captured version output.
>
> Evidence parameters:
> - Target >=150 papers per cluster, snowball 2 rounds
> - Saturation criterion: <2% new unique in last 100
> - Total bibliography target: >=1000
>
> Table of Contents:
> 1. Introduction: from the 2019 systematic review to EEG foundation models
> 2. Datasets, benchmarks and evaluation practice (TUH, MOABB, Open EEG Bench, NeuroAtlas; within-subject, pooled and cross-subject splits; leakage and subject identity)
> 3. Input representations and preprocessing (raw signals, spectrograms, channel handling)
> 4. Architectures: CNNs, recurrent and hybrid models, transformers
> 5. Self-supervised learning and EEG foundation models (BENDR, BIOT, LaBraM, EEGPT, CBraMod and successors)
> 6. Clinical applications: epilepsy and seizure detection, sleep staging, pathology screening
> 7. Brain-computer interfaces: motor imagery, ERP/P300, SSVEP, decoding speech and vision
> 8. Cognitive, affective and mental-state monitoring
> 9. Transfer, domain adaptation and generalisation across subjects, sessions and devices
> 10. Interpretability and neurophysiological validity
> 11. Reproducibility and reporting: revisiting the 2019 checklist
> 12. Conclusion: open problems and recommendations
>

## Editorial note

Mechanical transformations applied in this rendering, and nothing else:

1. Each line of the prompt was prefixed with the Markdown blockquote marker (`> `) so the prompt renders as a quotation; empty lines carry a bare `>`.
2. Trailing whitespace introduced by that prefixing on otherwise-empty lines was removed; no trailing whitespace present in the original was altered.
3. The header table above was added by the pipeline; it is not part of the submitted text.

No other edits were applied: no reflow or re-wrapping of lines, no re-indentation,
no Unicode normalisation (the prompt's em-dashes and other non-ASCII characters are
preserved as submitted), no spelling or grammar correction, no reordering, and no
addition or removal of content. The file `provenance/review_request.txt` is
byte-for-byte identical to the request as captured by the coordinator
(SHA256 `7b8ba41e29b488043b1ac2ed8044fdcf471993f83acc26d59198175795061d05`, 7056 bytes).
