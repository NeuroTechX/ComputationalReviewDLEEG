---
title: "Deep Learning for EEG Analysis, 2019-2026: A Critical Review Since Roy et al. (2019)"
subtitle: A Reproducible Computational Review
---

# Deep Learning for EEG Analysis, 2019-2026: A Critical Review Since Roy et al. (2019)

:::{authorship-explorer}
:authors: ./authors.yml
:height: 600px
:::

:::{authorship-tables}
:authors: ./authors.yml
:::

:::{admonition} AI-Generated Content Disclosure
:class: danger

**This review was generated with substantial AI assistance.** The text, figures, and
evidence synthesis were produced by AI tools operating under human direction and
supervision.

**What the AI did:** Directed specialist tools carried out the literature search and evidence work under a written execution plan. They screened 1938 forward citations of the 2019 review (1647 included, 95 uncertain, 196 excluded) and 256 reference-list records. Data-curation and literature-review components extracted findings with verbatim source sentences, curated the evidence for each section and compiled the evidence base, which records 230 two-sided evidence conflicts. The same components drafted the twelve sections and built 37 figures (31 in the body sections and 6 in the Introduction and Conclusion), each with an executable notebook. Blinded figure and text assessments checked comparability, mandatory caveats and the alignment of each claim with its source, and the flagged issues were revised before integration. Citations are database-verified: 2033 DOIs resolve to 1981 unique works, checked against CrossRef or DataCite, of which 1785 are cited in the body sections.

**What the human did:** The human author, Morgan Hough, wrote the review request that fixed the topic, the scope, the comparison frame against the 2019 review and the evaluation framing. The author approved the execution plan and made the decisions requested at sign-off points, including amendments to the bibliography floor and the inclusion criteria and the handling of exclusions on source-integrity grounds. The author reviews the outputs before publication.

**All evidence is traceable:** Every factual claim links to a specific paper via DOI,
verified against CrossRef or DataCite. See the Methods section for the full protocol and the
Evidence Database for per-section interactive access to all extracted findings.
:::

## Abstract

In 2019, a systematic review of deep learning for electroencephalography (EEG) covered 154 papers published between 2010 and 2018 and coded them as 156 rows on seven data-item dimensions: application domain, data and preprocessing, input representation, architecture, training procedure, evaluation and baselines, and reproducibility. This structured computational review, anchored on those seven dimensions, measures what has changed as the field moved from task-specific supervised networks to self-supervised EEG foundation models. Its evidence base holds 1981 unique works, drawn from screened works citing the 2019 review (1647 of 1938 included), their reference lists and topical searches; 1785 of them are cited in the body. Every claim about a cited study is tied to a verbatim source sentence, and figures and text were checked in blinded assessments.

The largest change is in what an evaluation number means, not in architectures. Shared benchmarks now exist, yet the split protocol moves reported performance more than the choice of method. In one re-implementation, accuracy fell from 99.8% under segment-based holdout to 53.0% under subject-based holdout, and in cognitive and affective monitoring subject-disjoint evaluation lowered the reported number in 20 of the 21 papers that report both arms, by a median of 12.88 points. Compact convolutional baselines remain competitive under matched protocols, and input representations changed more in form than in measured effect. Whether foundation-model pretraining helps depends on the control and the adaptation regime. Architecture-matched random-initialisation controls were reported in 21 of 35 and 21 of 37 foundation-model papers in two coding passes, and subject identity, which survives subject-disjoint splits, was analysed in only 10.6% of 530 scored works. Code release was coded in 414 of 1948 recent records against 20 of 156 baseline rows, a difference consistent with, but not a measurement of, a rise. The review records 230 two-sided evidence conflicts in its evidence base and sets out 70 of them in boxed comparisons, with their resolution status.

The recommendations follow: a split and evaluation protocol attached to every reported number, evaluation on the rung of a split ladder that matches the claim, an identity analysis for every cross-subject claim, and baselines re-run under the same split. Foundation-model papers should report a random-initialisation control, an identity analysis, a matched split, runnable baselines, and released weights, code and licence. Harnesses such as MOABB, Open EEG Bench and NeuroAtlas could make these items defaults.

**Keywords:** electroencephalography, deep learning, EEG foundation models, self-supervised learning, evaluation protocols, data leakage, reproducibility, brain-computer interfaces
