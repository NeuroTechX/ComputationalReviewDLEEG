(sec-methods)=
# Methods

This review was produced by a 21-phase computational review pipeline (Expert Review Pipeline v30) in which a coordinator delegated each phase to a separate agent frame and advanced only after a gate artifact had been written. Every statement in this section is taken from recorded run metadata: the phase ledger, the gate artifact of each phase, the per-cluster search logs, and the run metrics file. Where a quantity was not recorded, the text says so. The execution record was rendered at the Phase 20a refresh, before the repository push, and covers Phases 1 to 19.

:::{figure} ../figures/fig_methods_pipeline.png
:name: fig-methods-pipeline
:width: 100%
**Pipeline architecture and recorded execution metrics (rendered at the Phase 20a refresh).** (a) The twenty-one phases of Expert Review Pipeline v30. Orange boxes are scientific-judgement steps run by LITREVIEW agents; blue boxes are mechanical steps run by DATAML agents; purple dashed boxes are blinded critic phases and independent validator steps (1V to 20V); grey hatched boxes are steps not yet run when the figure was rendered (the 20V validator and Phase 21, which follow the push that carries this figure); diamonds mark coordinator gates between phases. Text in each completed box gives metrics recorded in that phase's gate artifact. The Phase 2 validator step ended with the outcome FAIL_REQUIRES_USER_SIGNOFF after four rounds, and the run advanced on the user's recorded decision. (b) Cumulative new unique relevant records against cumulative records examined, one step per logged search pass, for the eleven evidence clusters (C01 to C11). Blue: cluster 10, the only cluster whose saturation criterion (fewer than 2% new unique records in the last 100) fired; the other ten stopped at the frame cap. The logs differ across clusters in what counts as a pass and as a new unique relevant record, so each curve shows the shape of one cluster's search and heights are not comparable across clusters. (c) Corpus and bibliography counts (works cited counted after Phase 19); "paper records across clusters" counts a paper once per cluster that extracted it. All values are read from `provenance/pipeline_metrics.json`; the notebook `figures/notebooks/fig_methods_pipeline.ipynb` regenerates the figure from that file.
:::

:::{dropdown} 📓 Figure code
```python
import json, pathlib, textwrap
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Patch
from matplotlib.ticker import FuncFormatter

# ---------------------------------------------------------------------------
# Inputs: everything plotted comes from provenance/pipeline_metrics.json
# ---------------------------------------------------------------------------
def find_metrics():
    for cand in ["provenance/pipeline_metrics.json", "../provenance/pipeline_metrics.json",
                 "../../provenance/pipeline_metrics.json"]:
        p = pathlib.Path(cand)
        if p.exists():
            return p
    raise FileNotFoundError("provenance/pipeline_metrics.json not found")

METRICS_PATH = find_metrics()
PM = json.loads(METRICS_PATH.read_text())
FIG_DIR = METRICS_PATH.resolve().parent.parent / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)
OUT = FIG_DIR / "fig_methods_pipeline.png"

# Three-size type ladder (titles/labels, annotations, ticks)
BASE, ANNOT, TICK = 9, 7.5, 6.5
plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": BASE, "axes.titlesize": BASE,
    "axes.labelsize": BASE, "xtick.labelsize": TICK, "ytick.labelsize": TICK,
    "legend.fontsize": ANNOT, "axes.spines.top": False, "axes.spines.right": False,
    "axes.titlelocation": "left", "savefig.dpi": 300,
})

# Okabe-Ito based, colour-vision-deficiency safe
EDGE = {"LITREVIEW": "#D55E00", "DATAML": "#0072B2", "reviewer": "#6A3D9A", "pending": "#9E9E9E"}
FILL = {"LITREVIEW": "#FBE0CC", "DATAML": "#D6E9F5", "reviewer": "#E9E0F2", "pending": "#F2F2F2"}
GATE = "#263238"


def k(n):
    return f"{n/1000:.1f}k" if n >= 1000 else f"{n}"


def metric_lines(p):
    m = p.get("metrics") or {}
    ph = p["phase"]
    if not m:
        return ["after the push" if ph == "21" else "not run"]
    if ph == "1":
        return [f"{m['clusters']} clusters", f"{m['sections']} sections"]
    if ph == "2":
        return [f"{k(m['unique_dois'])} unique DOIs", f"full text {m['fulltext_paper_rate']*100:.0f}% papers",
                f"{k(m['findings'])} findings"]
    if ph == "3":
        return [f"{k(m['dois_keyed'])} DOIs", f"{k(m['unique_cite_keys'])} keys"]
    if ph == "4":
        return [f"{m['figure_specs']} figure specs", f"{m['cross_references']} cross-refs"]
    if ph == "5":
        return [f"{k(m['findings_held_once'])} findings", f"{k(m['cross_section_pointers'])} pointers"]
    if ph == "6":
        return [f"{m['comparisons_blinded']} comparisons", f"{m['rows_flagged']} rows flagged"]
    if ph == "7":
        return [f"{m['body_sections']} sections", f"{m['figures']} figures"]
    if ph == "8":
        tot = m["must_fix_first_pass"] + m["must_fix_new_repass"] + m["must_fix_new_verification"]
        return [f"{tot} must-fix closed", f"{m['must_fix_open']} open"]
    if ph == "9":
        return [f"{k(m['bib_entries'])} entries", f"{k(m['cited_keys_resolved'])} cited keys"]
    if ph == "10":
        return [f"{m['integration_edits']} edits", f"{k(m['master_citation_keys'])} cited works"]
    if ph == "11":
        return [f"{m['intro_cite_keys']} + {m['conclusion_cite_keys']} keys", f"{m['novel_citations']} new works"]
    if ph == "12":
        return [f"{m['must_fix_round1'] + m['must_fix_new_verification']} must-fix closed",
                f"{m['evidence_conflict_boxes']} conflict boxes"]
    if ph == "13":
        return [f"{m['methods_sections']} Methods sections", "ledger to Phase 12"]
    if ph == "14":
        return [f"{m['html_pages']} HTML pages", f"{m['pdf_pages']}-page PDF"]
    if ph == "15":
        return [f"{k(m['triples'])} triples", f"{k(m['cited_keys'])} cited works"]
    if ph == "16":
        return [f"{k(m['verified'])} verified", f"{m['minor']} minor", f"{m['misattributed']} misattributed"]
    if ph == "17":
        return [f"{m['fix_requests']} fix requests"]
    if ph == "18":
        return [f"{m['text_diffs']} text edits", f"{m['figure_assets']} figure assets"]
    if ph == "19":
        return [f"{m['text_diffs_applied']} edits applied", f"{m['build_errors']} build errors"]
    if ph == "20":
        return ["this commit", f"branch {m['branch']}"]
    return []


def draw_pipeline(ax, phases):
    W, H, DX = 1.0, 1.08, 1.22
    rows = [phases[:11], phases[11:]]
    y_of = {0: 2.35, 1: 0.0}
    centres = {}
    for r, row in enumerate(rows):
        y = y_of[r]
        for i, p in enumerate(row):
            x = i * DX
            done = str(p["status"]).startswith("complete") or p["status"] == "this_commit"
            lane = p["agent"]
            reviewer = p["kind"] in ("critic", "validator")
            key = "pending" if not done else ("reviewer" if reviewer else lane)
            box = FancyBboxPatch((x, y), W, H, boxstyle="round,pad=0.02,rounding_size=0.06",
                                 facecolor=FILL[key], edgecolor=EDGE["pending" if not done else (lane if not reviewer else "reviewer")],
                                 linewidth=1.4 if done else 0.9,
                                 linestyle=(0, (3, 1.5)) if reviewer else "solid",
                                 hatch="////" if not done else None, zorder=2)
            ax.add_patch(box)
            title = f"Phase {p['phase']}"
            name = "\n".join(textwrap.wrap(p["name"], 14))
            ax.text(x + W / 2, y + H - 0.08, title, ha="center", va="top", fontsize=ANNOT,
                    fontweight="bold", color="#212121", zorder=3)
            ax.text(x + W / 2, y + H - 0.24, name, ha="center", va="top", fontsize=TICK,
                    color="#212121", zorder=3, linespacing=1.0)
            lines = metric_lines(p)
            ax.text(x + W / 2, y + 0.07, "\n".join(lines), ha="center", va="bottom", fontsize=TICK,
                    color="#000000" if done else "#616161", zorder=3, linespacing=1.05,
                    bbox=dict(boxstyle="round,pad=0.12", facecolor="white", edgecolor="none", alpha=0.85))
            if p.get("validator"):
                vm = (p.get("metrics") or {})
                vr = vm.get("validator_rounds")
                lab = p["validator"] + (f" ({vr} rounds)" if vr and vr > 1 else (" (1 round)" if vr == 1 else ""))
                vdone = done and p["status"] != "this_commit"
                ax.add_patch(FancyBboxPatch((x + 0.08, y - 0.36), W - 0.16, 0.24,
                                            boxstyle="round,pad=0.01,rounding_size=0.05",
                                            facecolor=FILL["reviewer"] if vdone else FILL["pending"],
                                            edgecolor=EDGE["reviewer"] if vdone else EDGE["pending"],
                                            linestyle=(0, (3, 1.5)), linewidth=1.0,
                                            hatch=None if vdone else "////", zorder=2))
                ax.text(x + W / 2, y - 0.24, lab, ha="center", va="center", fontsize=TICK,
                        color="#212121" if vdone else "#616161", zorder=3)
            centres[p["phase"]] = (x, y)
            if i > 0:
                xp = (i - 1) * DX + W
                ax.annotate("", xy=(x - 0.02, y + H / 2), xytext=(xp + 0.02, y + H / 2),
                            arrowprops=dict(arrowstyle="-|>", color=GATE, lw=0.8), zorder=1)
                ax.plot([(xp + x) / 2], [y + H + 0.1], marker="D", ms=3.2, color=GATE, zorder=3)
    # row wrap connector 11 -> 12
    x11, y11 = centres["11"]
    x12, y12 = centres["12"]
    yc = (y11 - 0.42 + y12 + H + 0.22) / 2
    ax.plot([x11 + W / 2, x11 + W / 2, x12 + W / 2], [y11 - 0.02, yc, yc], color=GATE, lw=0.8, zorder=1)
    ax.annotate("", xy=(x12 + W / 2, y12 + H + 0.02), xytext=(x12 + W / 2, yc),
                arrowprops=dict(arrowstyle="-|>", color=GATE, lw=0.8), zorder=1)
    ax.set_xlim(-0.15, 11 * DX + 0.05)
    ax.set_ylim(-0.95, 3.62)
    ax.axis("off")
    handles = [Patch(facecolor=FILL["LITREVIEW"], edgecolor=EDGE["LITREVIEW"], label="Scientific-judgement step (LITREVIEW)"),
               Patch(facecolor=FILL["DATAML"], edgecolor=EDGE["DATAML"], label="Mechanical step (DATAML)"),
               Patch(facecolor=FILL["reviewer"], edgecolor=EDGE["reviewer"], linestyle="--",
                     label="Blinded critic or independent validator"),
               Patch(facecolor=FILL["pending"], edgecolor=EDGE["pending"], hatch="////",
                     label="Not yet run when rendered"),
               plt.Line2D([], [], marker="D", ls="none", color=GATE, ms=4, label="Coordinator gate")]
    ax.legend(handles=handles, loc="lower left", bbox_to_anchor=(0.0, -0.02), ncol=5, frameon=False,
              fontsize=ANNOT, handlelength=1.6, columnspacing=1.4)
    snap = PM["snapshot"]
    ax.text(x12 + 10 * DX + W, -0.88,
            f"Rendered at the Phase {snap['snapshot_phase']} refresh ({snap['snapshot_at'][:10]}); "
            f"{len(snap['phases_completed'])} of 21 phases complete before the push",
            ha="right", va="bottom", fontsize=TICK, color="#424242")


def draw_saturation(ax, clusters):
    ends = []
    for c in clusters:
        sc = c["saturation_curve"]
        x = np.array(sc["cum_records_examined"]); y = np.array(sc["cum_new_unique_relevant"])
        if len(x) == 0:
            continue
        fired = c["saturation_criterion_fired"]
        num = c["cluster"].split("_")[1]
        ax.plot(x, y, color=EDGE["DATAML"] if fired else "#9E9E9E", lw=2.0 if fired else 0.9,
                zorder=3 if fired else 2, drawstyle="steps-post")
        ends.append([x[-1], y[-1], f"C{num}" + (" (criterion met)" if fired else ""), fired])
    # dodge end labels that would collide
    ends.sort(key=lambda e: e[1])
    ymax = max(e[1] for e in ends)
    for i in range(1, len(ends)):
        if abs(ends[i][0] - ends[i - 1][0]) < 0.25 * max(e[0] for e in ends) and ends[i][1] - ends[i - 1][1] < 0.045 * ymax:
            ends[i][1] = ends[i - 1][1] + 0.045 * ymax
    for xe, ye, lab, fired in ends:
        ax.text(xe * 1.03 + 300, ye, lab, fontsize=TICK, va="center",
                color=EDGE["DATAML"] if fired else "#616161")
    ax.set_xlabel("Records examined, cumulative over logged search passes")
    ax.set_ylabel("New unique relevant records, cumulative")
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v/1000:.0f}k"))
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v/1000:.0f}k" if v >= 1000 else f"{v:.0f}"))
    xmax = max(max(c["saturation_curve"]["cum_records_examined"] or [0]) for c in clusters)
    ax.set_xlim(0, xmax * 1.28)
    ax.set_ylim(0, None)
    ax.margins(y=0.04)
    nf = sum(c["saturation_criterion_fired"] for c in clusters)
    ax.set_title(f"Saturation criterion met in {nf} of {len(clusters)} clusters")


def draw_counts(ax):
    s, b = PM["search"], PM["bibliography"]
    ev = PM["phases"][1]["metrics"]
    rows = [("Paper records across clusters", s["paper_records_pre_dedup"]),
            ("Unique DOIs", s["unique_dois"]),
            ("Papers with full text", ev["fulltext_papers"]),
            ("DOIs given citation keys", b["dois_keyed"]),
            ("Bibliography entries", b["entries"]),
            ("Works cited in the review", b.get("works_cited_final", b["works_cited_sections_02_11"]))]
    y = np.arange(len(rows))[::-1]
    vals = [r[1] for r in rows]
    cols = ["#78909C"] * len(rows)
    ax.barh(y, vals, color=cols, height=0.62)
    for yi, v in zip(y, vals):
        ax.text(v + 40, yi, f"{v:,}", va="center", fontsize=ANNOT)
    ax.set_yticks(y)
    ax.set_yticklabels([r[0] for r in rows], fontsize=ANNOT)
    ax.set_xlim(0, max(vals) * 1.2)
    ax.set_xlabel("Count")
    ax.set_title(f"From {vals[0]:,} paper records to {vals[-1]:,} cited works")


fig = plt.figure(figsize=(15.5, 10.2))
gs = fig.add_gridspec(2, 2, height_ratios=[1.45, 1.0], width_ratios=[1.15, 1.0], hspace=0.16, wspace=0.42,
                      left=0.05, right=0.97, top=0.95, bottom=0.07)
axA = fig.add_subplot(gs[0, :])
axB = fig.add_subplot(gs[1, 0])
axC = fig.add_subplot(gs[1, 1])
draw_pipeline(axA, PM["phases"])
axA.set_title(f"Twenty-one phases with recorded outputs (pipeline v{PM['pipeline_version']})", loc="left")
draw_saturation(axB, PM["search"]["clusters"])
draw_counts(axC)
for ax, letter in [(axA, "a"), (axB, "b"), (axC, "c")]:
    ax.text(-0.02 if ax is axA else -0.10, 1.04, letter, transform=ax.transAxes, fontsize=BASE + 3,
            fontweight="bold", va="bottom", ha="right")
fig.savefig(OUT, dpi=300, facecolor="white")
print("saved", OUT.name)
print("phases plotted:", len(PM["phases"]), "| clusters plotted:", len(PM["search"]["clusters"]))

```
:::

(sec-methods-review-request)=
## Review Request

This review was initiated by a single user request that fixed the topic, scope, anchor paper, required databases, evidence parameters and table of contents. The full text of that request is preserved verbatim in [`provenance/review_request.md`](../provenance/review_request.md) and quoted below; the byte-exact capture is `provenance/review_request.txt` (7,056 bytes, SHA-256 `7b8ba41e29b488043b1ac2ed8044fdcf471993f83acc26d59198175795061d05`, captured 2026-11-27T07:46:56Z). Phase 1 (Scope and Thesis) translated the request into `gate_scope.json`: title, thesis question, audience, eleven evidence clusters, twelve sections, the cluster-to-section assignment, the foundation-model scrutiny checklist and the evidence parameters that drove all later phases. The Phase 1 validator passed in its second round with all eleven checks passing, including a byte-level check that the captured request is verbatim.

```{include} ../provenance/review_request.md
:start-after: ## Verbatim user prompt
:end-before: ## Editorial note
```

(sec-methods-search)=
## Search Strategy

**Databases.** The scope required six sources: arXiv, OpenAlex, Semantic Scholar, DBLP, PubMed and Europe PMC. Their availability during evidence gathering (Phase 2) was recorded as follows.

- **OpenAlex** (`https://api.openalex.org`), queried with the configured API key on every request: keyword passes, venue-filtered passes covering NeurIPS, ICLR, ICML, AAAI, IEEE TNSRE, IEEE TBME and J Neural Eng, and the citation snowball. The key's daily budget was exhausted during the fifth and sixth search frames of cluster 11 (HTTP 429, reason `daily_budget`).
- **arXiv** (export API at `https://export.arxiv.org/api/query`; full text from `https://arxiv.org/html/` and `https://arxiv.org/pdf/`): keyword passes in every cluster, with first attempts in some frames returning HTTP 429 and being retried with back-off. For metadata work in later phases the coordinator recorded that the arXiv API and the Semantic Scholar multi-paper endpoint returned HTTP 429 throughout, so arXiv HTML pages and DataCite records were used instead.
- **Semantic Scholar** (`https://api.semanticscholar.org/graph/v1`): keyword search mostly returned HTTP 429 after exponential back-off, so per-paper endpoints (citations and references of seed papers) were used.
- **DBLP** (`https://dblp.org/search/publ/api`): **unavailable**. Every request in every search frame returned HTTP 202 with a bot-check page; the check was not circumvented, and DBLP's venues were covered through the OpenAlex and Semantic Scholar venue filters listed above.
- **PubMed** (`https://eutils.ncbi.nlm.nih.gov/entrez/eutils`) and **Europe PMC** (`https://www.ebi.ac.uk/europepmc/webservices/rest`): keyword passes, title screens and the anchor's citation index entry.
- **CrossRef** (`https://api.crossref.org`) substituted for OpenAlex in the contradiction searches run during Phase 2 validation after the OpenAlex budget was exhausted, and supplied registry metadata in Phases 3 and 9; **DataCite** (`https://api.datacite.org`) supplied metadata for arXiv and Zenodo DOIs.

Across the eleven saturation logs, 1,526 search passes were recorded. Classified by the source named in each pass label (a keyword classification, so the split is approximate), they comprise 610 OpenAlex, 374 arXiv, 211 Europe PMC, 172 citation-snowball passes (forward and backward citations from seed papers), 64 PubMed, 37 Semantic Scholar, 2 DBLP probes (both blocked) and 56 screening or unlabelled passes. The query strings of every pass are preserved in the per-cluster saturation logs and search-state files.

**Date range.** Keyword passes filtered publication years to 2019 to 2026; the 2010 to 2018 baseline corpus came from the anchor paper. Searches ran between the first frame of the run (2026-11-27T06:55Z) and the close of Phase 2 (2026-12-04T17:21Z); the anchor record was retrieved on 2026-11-27T16:23Z.

**Anchor and citation snowball.** The anchor, {cite:t}`Roy2019deep`, was located by an OpenAlex title search and verified on title, six-author list, venue, year and pagination (OpenAlex `W2909338255`); its DOI was not typed from memory. Forward citations were paged exhaustively through the OpenAlex `cites:` filter: 1,938 records were returned, equal to the filter's reported count, and all 1,938 were screened (1,647 included). OpenAlex's stored cited-by count for the anchor was 2,005 at retrieval; the retrieval log attributes the 67-record difference to that denormalised count, not to dropped pages. The baseline corpus was the 155 records of the anchor's own data-item table (`github.com/hubertjb/dl-eeg-review`, MIT licence) resolved in OpenAlex, and the anchor's referenced works in OpenAlex (250 at retrieval) seeded the backward snowball. Each cluster then ran keyword passes and at least two snowball rounds from its own seeds (some clusters logged further rounds). The second-round forward snowball was capped at the 100 most-cited citers per seed in at least cluster 11.

**Evidence parameters.** The scope set a floor of 150 papers per cluster, the saturation criterion "fewer than 2% new unique in the last 100", two snowball rounds and a total bibliography floor of 1,000 that was declared a hard floor. The scope also stated that a cluster exits only when it holds at least 150 papers and the saturation criterion has fired.

**Per-cluster counts and saturation.** The table below gives, per cluster, the papers and findings counted by the Phase 2 validator (round 4, report D), the number of search frames and the exit reason from the Phase 2 evidence manifest, and the logged search passes from each cluster's saturation log. Saturation curves for every cluster are plotted in {numref}`fig-methods-pipeline`b and stored in `provenance/pipeline_metrics.json`.

| Cluster | Topic | Section(s) | Papers (unique DOIs) | Findings | Papers with full text | Search frames | Exit | Logged passes | Records examined (logged) | New-unique rate, last logged pass |
|---:|---|---|---:|---:|---:|---:|---|---:|---:|---:|
| 1 | Anchor corpus and shape of the field | 1, 12 | 310 | 318 | 160 (51.6%) | 5 | frame cap | 86 | 19,467 | 0.251 |
| 2 | Datasets, benchmarks, evaluation protocol | 2 | 305 | 305 | 109 (35.7%) | 5 | frame cap | 199 | 40,359 | 0.144 |
| 3 | Input representations and preprocessing | 3 | 236 | 308 | 152 (64.4%) | 6 | frame cap | 190 | 32,286 | 0.087 |
| 4 | Supervised architectures | 4 | 241 | 241 | 130 (53.9%) | 6 | frame cap | 108 | 25,954 | 0.054 |
| 5 | Self-supervised learning and foundation models | 5, 1 | 241 | 249 | 173 (71.8%) | 6 | frame cap | 186 | 20,048 | 0.000 |
| 6 | Clinical applications | 6 | 239 | 239 | 138 (57.7%) | 6 | frame cap | 34 | 9,340 | 0.230 |
| 7 | Brain-computer interfaces | 7 | 240 | 240 | 134 (55.8%) | 6 | frame cap | 74 | 7,677 | 0.141 |
| 8 | Cognitive, affective and mental-state monitoring | 8 | 237 | 237 | 237 (100.0%) | 6 | frame cap | 205 | 46,360 | 0.000 |
| 9 | Transfer and generalisation | 9 | 240 | 240 | 239 (99.6%) | 6 | frame cap | 181 | 40,697 | 0.017 |
| 10 | Interpretability and neurophysiological validity | 10 | 200 | 200 | 164 (82.0%) | 5 | saturation criterion | 94 | 41,045 | 0.010 |
| 11 | Reproducibility and reporting | 11, 12 | 232 | 857 | 210 (90.5%) | 6 | frame cap | 169 | 29,107 | 0.040 |
| **Total** | | | **2,721** | **3,434** | **1,846** (67.8%) | | | **1526** | **312,340** | |

Paper counts are per cluster, so a paper extracted by two clusters is counted twice. After cross-cluster deduplication (lower-cased DOIs, `doi.org` prefixes stripped, arXiv identifier forms unified) the corpus held **2,040 unique DOIs**. The coordinator's manifest count of paper records after the fourth validation round is 2,717, four fewer than the validator's 2,721 because cluster 5 is counted as 237 papers in the manifest and as 241 unique DOIs by the validator. Records-examined totals are summed as logged; some logs include screening passes over records already counted, so they overstate distinct records.

The saturation criterion fired only in cluster 10. The other ten clusters stopped at the frame cap (six continuation frames or twice the per-cluster floor), each holding at least 200 papers. The Phase 2 gate records this as the documented exit `SATURATION_LOGGED`, and the user accepted it at sign-off (see {ref}`sec-methods-inclusion`). In cluster 3 the first five frames used an over-inclusive "erp" pattern, so that cluster's candidate counts and early curve are upper bounds.

(sec-methods-inclusion)=
## Inclusion and Exclusion Criteria

The scope document specified the following criteria and targets:

- **Topic and period:** deep learning applied to EEG, 2019 to 2026, organised by the seven data-item dimensions of the anchor review (application domain, data and preprocessing, input representation, architecture, training procedure, evaluation and baselines, reproducibility).
- **Per-cluster floor:** 150 papers per cluster, with the saturation criterion also required to fire.
- **Total bibliography:** at least 1,000 works (hard floor). Met: 2,040 unique DOIs at Phase 2 and 1,981 bibliography entries at Phase 9.
- **Required coverage:** 36 named works and resources across the clusters (benchmarks, foundation models, challenge papers). At the Phase 2 gate, 31 were covered, 4 partly covered and 1 missing.
- **Foundation-model scrutiny:** for each foundation-model claim, whether a random-initialisation control was reported, whether subject identity could explain the gain, whether the split protocol matches the numbers compared, whether baselines have public code and weights, and whether weights, code and licence are released. A checklist rating had to trace to a verbatim sentence; an inferred rating was recorded as not reported.
- **Non-citable source:** the NeuroTechX EEG-FM Atlas has no DOI and was not used as evidence (see {ref}`sec-methods-limitations`).

**Criterion amendments decided by the user.** On 2026-11-28 the user amended two Phase 2 validator checks through a decision panel. `DOI_RESOLVES` passes when a DOI is registered at doi.org or resolves in CrossRef, DataCite, the arXiv API or Europe PMC; the original Europe PMC-only rule failed for conference and arXiv DOIs (all 526 failing DOIs in clusters 1 to 3 in validation round 1 resolved at doi.org or arXiv). `FULLTEXT_HONEST` keeps the rule of more than 15 KB plus a `<body>` element for JATS XML and HTML, and for PDFs requires more than 15 KB plus at least 5,000 characters of extracted body text excluding references. All other checks applied as written; `SATURATION_LOGGED` kept its rule, and its non-firing was reported as a documented exit rather than converted to a pass. In Phase 1 the bibliography target was marked as a hard floor, as stated in the scope notes.

**User sign-off at Phase 2.** The Phase 2 validator ran four rounds over four groups of clusters and ended with the outcome FAIL_REQUIRES_USER_SIGNOFF; the outcome was not changed afterwards. On 2026-12-04T14:56:36Z the user chose to proceed: quarantine 29 flagged findings, run a targeted coding pass over the seven anchor dimensions for the 159 uncoded papers of cluster 1, and then advance. The accepted documented exits were `SATURATION_LOGGED`, `REPLICATION_UNKNOWN_CEILING`, `DOI_TITLE_CROSSCHECK` (the CrossRef-only literal check fails for DataCite-registered DOIs; zero title mismatches) and `FULLTEXT_HONEST_bioRxiv` (four findings whose bioRxiv source returned HTTP 429 or 503 on every re-verification attempt). The cluster 1 coding pass completed 310 of 310 papers and passed under a coordinator ruling (see {ref}`sec-methods-limitations`).

**Source-integrity exclusions.** The Phase 2 gate quarantined 29 findings on 27 DOIs that failed source-provenance checks, under three rules recorded on 2026-12-04T17:27:49Z: (1) a quarantined finding is excluded from all section evidence files, citation triples and prose; (2) a figure-data row or conflict side whose DOI is quarantined is excluded unless a non-quarantined finding for the same DOI carries the same verbatim source sentence, and re-sourced or near-duplicate sentences do not qualify; (3) a quarantined DOI may be cited only through a different, non-quarantined finding. These rules were enforced at Phase 3 (no key for a DOI with only quarantined findings; one DOI, `10.1109/thms.2026.3681097`, was exempted because it was referenced only as replication evidence), at Phase 5 (14 conflicts excluded under rule 2, and 2 findings excluded because they re-carried a quarantined sentence) and at Phase 8 (one quarantined DOI cited only through three named non-quarantined findings). One withdrawn paper, whose publisher record at Phase 3 resolved to an IEEE "Notice of Removal", was not cited; its findings were marked do-not-use during curation.

**Other exclusions.** Off-scope records were excluded during screening (for example intracranial EEG or electrocorticography, and models without a deep network), with reasons logged per frame in the search-state files. Two required works could not be used because no text was retrievable: EEGDINO (found by search; closed access with no retrievable abstract or full text) and EEGPT (dropped from cluster 4 for lack of retrievable text). A complete count of papers excluded because neither full text nor abstract could be retrieved was not recorded. The eleven cluster evidence files hold 114 search-failure records; by keyword classification of their text (approximate), 44 concern works whose text was not retrievable, 14 DBLP's bot check, 12 Semantic Scholar rate limiting, 4 the OpenAlex daily budget, 4 findings dropped at validation, 1 arXiv rate limiting, and 35 other coverage gaps. Review-level values (80 values on 29 cluster 1 records describing reviewed corpora rather than the reviewing paper's own pipeline) were excluded from every pooled count and figure. Preprint and journal versions of the same work were merged under one citation key (52 merge groups at Phase 3); in figure tables the published DOI was kept and the preprint row excluded.

(sec-methods-retrieval)=
## Full-Text Retrieval

No Elsevier or Springer API keys were available, so the publisher tiers of the retrieval cascade were not used, and publisher domains (IOP, IEEE Xplore, ScienceDirect, Springer, ACM) were recorded as blocked in the sandbox in at least one cluster's search frames. Full text therefore came mainly from open sources. Of the 2,455 findings whose source sentence came from full text, the retrieval route was arXiv HTML or PDF for 1,551, Europe PMC full-text XML for 482, NCBI PMC (efetch) for 269, bioRxiv for 59, and other publisher or repository pages for 94. By format, 1,336 were HTML, 751 JATS XML and 368 PDF.

**Rates.** At the Phase 2 gate, **1,408 of 2,040 unique papers (69.0%)** had full text and the rest were abstract-only; **2,455 of 3,434 findings (71.5%)** rest on a full-text sentence and 979 on an abstract sentence. Per-cluster rates are in the table in {ref}`sec-methods-search`. These labels are the gathering agents' `text_access` values. In the fourth validation round, the validators re-retrieved all 583 distinct full-text documents of clusters 7 to 9 and all 374 of clusters 10 and 11 (all 374 passed); for clusters 1 to 6 the rate is as labelled by the gathering agents.

**Size validation.** A retrieved document counted as full text only if it exceeded 15 KB and contained a `<body>` element (HTML or JATS XML), or exceeded 15 KB with at least 5,000 characters of body text before the references (PDF), under the user-amended `FULLTEXT_HONEST` check. A finding was labelled full text only when its source sentence was found in the body and not in any retrieved abstract; validation rounds re-labelled findings as abstract-only when the sentence also appeared in an abstract.

(sec-methods-extraction)=
## Evidence Extraction

Each cluster produced one evidence file holding findings (claim, verbatim claim sentence, effect size with its source sentence, sample size, study system, replication status, DOI, text access and retrieval route), conflicts between studies, figure-data tables for cross-study comparisons, and evidence gaps. Phase 5 reorganised these into one curated evidence file per section.

| Metric | Count |
|--------|-------|
| Findings (Phase 2, eleven clusters) | 3,434 |
| Findings held exactly once across sections after curation (Phase 5) | 3,403 |
| Cross-section pointers (Phase 5) | 1,535 |
| Conflicts recorded (Phase 2) | 252 |
| Conflicts excluded under quarantine rule 2 (Phase 5) | 14 |
| Distinct conflicts carried into the text (Phase 8) | 230 |
| Figure-data tables (Phase 2) | 182 |
| Figure-data entries across section evidence files (Phase 6) | 273 |
| Cross-study comparisons audited (Phase 6) | 219 |
| Evidence gaps recorded (Phase 2) | 172 |

**Extraction rates (Phase 2 findings, n = 3,434).** 2,576 findings (75.0%) have a non-empty effect-size field, and 2,417 (70.4%) have one containing a number. 1,739 findings (50.6%) report a sample size greater than zero; the sample-size field is empty for the remaining 1,695.

**Replication status.** As extracted in Phase 2: replication unknown 1,990, single-study 593, independently replicated 487, contested 298, replicated 34, disputed 31, unreplicated 1. Phase 5 harmonised the two vocabularies for unknown status (2,560 findings relabelled, originals preserved); across the 3,296 top-level findings in the final section evidence files the distribution is single-study or unreplicated 2,495, independently replicated 460, contested 278, replicated 32 and disputed 31. The Phase 2 gate recorded replication-unknown shares above the validator's ceiling in six clusters (cluster 2 0.823, cluster 4 0.855, cluster 5 0.767, cluster 7 0.933, cluster 10 0.815, cluster 11 0.782) as a documented exit; no status was upgraded without a verbatim sentence.

**Curation and claim narrowing.** Phase 5 held each non-quarantined finding in full in exactly one section, with pointers elsewhere, and added 1,234 value-source sentences (from abstracts, sibling findings, the finding's own fields or figure data) so that every number in a claim traces to a sentence. About 495 claims that exceeded their sentences were narrowed, with the original claim kept byte-identical. Narrowing used a rewrite by the session model (Opus-class) and an independent check by a Sonnet-class model through the platform's model interface; 59 rewrites were made by hand after the per-frame token ceiling of that interface (2.0 M tokens) was reached, and 81 findings were flagged for critic review in Phase 8. The independent Phase 5 validator passed in its fourth round.

**Figure audit.** In Phase 6 the 219 cross-study comparisons were blinded (identifiers C001 to C219, with the argument and draft caption stripped) and audited by eleven fresh auditor frames plus one re-auditor. Original outcomes were PASS 0, CAVEAT 13, SPLIT 98 and REDESIGN 108; after inline restructuring every comparison carried a mandatory caption caveat and none required redesign. Row checks flagged 687 figure rows: 29 corrected (only where the stored source sentence contains the corrected value verbatim), 181 excluded from plots and 477 kept with a caveat. Coordinator checks of 1,952 citation-key and DOI pairs found no mismatches.

(sec-methods-citation-verification)=
## Citation Verification

**Citation key map (Phase 3).** 2,033 DOIs received 1,981 unique keys in the AuthorYEARword format (52 groups of preprint and published versions share a key). The Phase 3 validator passed in its second round: key format 2,033 of 2,033, key uniqueness with zero collisions, first-author match 2,032 of 2,033, year match 2,032 of 2,033, registry resolution 2,023 of 2,033 (1,313 CrossRef and 710 DataCite records), every DOI registered, and the merge groups confirmed as the same work on a seeded sample of 10 of 52.

**Bibliography (Phases 9 and 9V).** `references.bib` holds 1,981 entries, 1,306 built from CrossRef and 675 from DataCite (658 arXiv DOIs and 17 DOIs absent from CrossRef). The first validation round failed `KEY_MATCHES_MAP` on 12 entries whose DOI fields carried escaped underscores; after correction the second round passed with zero per-entry failures:

| Check | Pass | Fail | Unverifiable |
|---|---:|---:|---:|
| Has DOI | 1,981 | 0 | 0 |
| First author matches registry | 1,980 | 0 | 1 |
| Title similarity (Jaccard of word tokens) | 1,981 | 0 | 0 |
| Year matches registry (within one year) | 1,981 | 0 | 0 |
| ASCII only | 1,981 | 0 | 0 |
| Key matches citation key map | 1,981 | 0 | 0 |
| Strict parse (pybtex 0.26.1) | 1,981 | 0 | 0 |
| No duplicate DOI | 1,981 | 0 | 0 |
| Cited keys present in bibliography | 1,779 | 0 | 0 |

The unverifiable entry, {cite:t}`Mafi2022high`, has an empty author list in CrossRef, so its authors were taken from OpenAlex. At Phase 9 the 202 entries not yet cited were attributed to the unwritten Introduction and Conclusion; the bookend sections added no new works, and the review cited 1,787 distinct works (1,785 after two works were dropped from the text in Phase 18). A test build with mystmd 1.13 confirmed that the 12 corrected DOI fields render as complete `https://doi.org/` links.

**Claim-level checks during writing.** Before citation-triple verification, citation accuracy was checked by section critics (Phase 8) and bookend critics (Phase 12) against the curated evidence files, the stored source sentences and abstracts (available for 1,872 of 2,008 DOIs). Phase 8 closed 129 first-pass MUST_FIX items, 7 raised at re-pass and 1 raised at verification, with none open. Phase 12 closed 12 first-round and 1 verification MUST_FIX items, with none open, and found no work cited in the Introduction or Conclusion that is absent from the body.

**Triple-level citation verification (Phases 15 to 19).** Every citation occurrence in the assembled text was extracted as a citation triple (citing sentence, claimed finding, bibliography entry): 4,555 triples covering 1,787 cited works, in 259 batches of at most 18; the triple validator passed in its second round after the first round found 13 citations inside a checklist table without triples. Steps 1 to 4 of the verification protocol (DOI resolution, title, authors, other metadata) compared every bibliography entry with its CrossRef or DataCite record; one metadata error was found (a preregistration whose bibliography year was its embargo date, corrected to the registration year 2026), and a scan for the injected-author pattern "Bhatt" found no fabricated author. Step 5 (does the cited work support the specific claim) was run on all 4,555 triples in nine groups, full text first: 4,147 triples (91.0%) were checked against full text and 408 against abstracts only. A reasoning model proposed a verdict for every cited work; the verifying agent then read the source passages for every non-verified verdict, every triple that failed a mechanical guard (supporting passage not a verbatim substring of the retrieved text, or a number in the citing sentence absent from it) and a seeded sample of at least 10% of verified verdicts (sample agreement 95% to 100% per group). Thirty works whose triples received conflicting verdicts across groups were re-adjudicated together, which changed 26 verdicts. After verification, 4,154 triples were verified, 282 had minor problems (protocol tags, overstated confidence, values from a different version of the work, counts taken from the anchor's released data-items table rather than its article text) and 119 were misattributed; none was chimeric or hallucinated. During fix execution, six verdicts were shown to be wrong by passages the verifiers had missed and were reclassified as verified, giving final pre-fix rates of 91.3% verified, 6.1% minor and 2.5% misattributed. A figure-level check of all 38 figures found 9 valid, 24 needing caption caveats and 1 misleading figure (points joined across panels with different axes); 4 single-source figures were not assessed. 444 fix requests (one per non-verified triple, plus 25 figure requests, 17 surviving critic caveats and one cross-section rating reconciliation) were executed as 412 text edits, one bibliography correction and 114 regenerated figure assets, including three aggregate figures whose rates moved after 20 per-paper checklist codes were corrected. No new work entered the bibliography. Two works are no longer cited in the text and remain only in the evidence database. Changed sentences were not re-verified triple by triple; a seeded sample of 40 changed sentences was checked against the quoted evidence passages (of 22 changed numbers, 20 verbatim and 2 derived; none unsupported).

(sec-methods-pipeline)=
## Pipeline Execution

**Model version.** `claude-opus-5-5` (Anthropic Claude), invoked through the Claude Science agent runtime, the model identifier recorded for the run. Phase 5 claim narrowing also used a Sonnet-class model for its independent check, and Phase 16 used a reasoning model through the same runtime for first-pass claim judgements (see {ref}`sec-methods-citation-verification`).

**Frame counts.** Derived from the project's frame records (`host.frames`) at the Phase 20a refresh. Total session frames: **195** in the project, of which 37 belong to a separate pilot session that is not part of this run's phase ledger. The session tree of this run held **158 frames**: the coordinator frame and 157 child frames, all run with the same agent profile; LITREVIEW and DATAML roles were assigned in each frame's task. The first frame was created at 2026-11-27T06:55:01Z and the latest at 2026-12-06T21:10:53Z.

By phase, the child frames were 134 in Phases 1 to 12 (created before the Phase 13 snapshot), 1 in Phase 13, 2 in Phase 14, 1 in Phase 15, 11 in Phase 16, 2 in Phase 17, 5 in Phase 18 and 1 in Phase 19 (the validator frame was resumed for each of its four rounds).

**Elapsed time.** 230.3 hours of calendar time from the first frame to the latest frame at the refresh. This includes idle time and time waiting for the user; it is not compute time.

| Phase | Step | Status | Gate artifact | Child frames | Key recorded outputs |
|---:|---|---|---|---|---|
| 1 | Scope and Thesis | complete | `c7978cb4-03f7-404b-a664-723c28fd159e` | 3 | scope: 11 clusters, 12 sections, 36 required-coverage items; 1V pass (round 2) |
| 2 | Evidence Gathering | complete with user sign-off | `6e598c70-0708-43e5-a48d-91bcff5aedf9` | not recorded in ledger | 2,717 paper records (2,040 unique DOIs), 3,434 findings, 252 conflicts; 2V four rounds, advanced on user decision |
| 3 | Citation Infrastructure | complete | `2cfe2425-db8f-4252-bbf2-c7cdb5d23c77` | 2 | citation key map: 2,033 DOIs to 1,981 keys; 3V pass (round 2) |
| 4 | Section Plan Construction | complete | `eae6e897-6864-41a8-b485-8b5e4d718585` | 1 | section plan: 12 sections, 37 figure specifications, 45 cross-references, 21 callbacks |
| 5 | Evidence Curation | complete | `69b2c1ea-06d6-42c8-b506-a0f77e13dec9` | 2 | 3,403 findings held once, 1,535 cross-section pointers; 5V pass (round 4) |
| 6 | Figure Comparability Audit | complete | `47b96c5d-7152-4538-b729-100340240391` | 13 | 219 blinded comparisons audited; 687 figure rows flagged (29 corrected, 181 excluded, 477 flag only) |
| 7 | Section Drafting | complete | `87af5214-f1b4-46c8-b33a-67573e5c83cd` | 11 | 10 body sections, 31 figures with notebooks, 112 of 112 mandatory caveats; 7V pass after closure |
| 8 | Section Critics | complete | `4e4b3fcf-976f-4df9-846d-b51bf09c35c3` | 10 | 137 MUST_FIX items closed (129 + 7 + 1), 0 open |
| 9 | Bibliography | complete | `06001b9f-94b6-4f0d-a442-2fe4d2a5f67c` | 1 | references.bib 1,981 entries; 1,779 cited keys resolve; 9V pass (round 2) |
| 10 | Integration | complete | `257a5a04-5cd1-4ffa-8060-9b7602e2670e` | 1 | 381 integration edits; 1,787 cited works; all 230 conflicts two-sided |
| 11 | Introduction and Conclusion | complete | `fa215ce3-aab6-4e69-ba40-52a15c7422e5` | 2 | Introduction (91 keys), Conclusion (92 keys), abstract, front matter; 0 new works |
| 12 | Bookend Critic | complete | `23aeeaeb-cba1-4e2b-867c-ae11717b25c4` | 2 | 13 MUST_FIX items closed (12 + 1), 0 open; 70 Evidence Conflict boxes |
| 13 | Methods | complete | `a9ea7ded-ab4c-416f-a8c4-b4dbbac3e551` | 1 | Methods chapter (10 sections) and pipeline figure, with the execution ledger for Phases 1 to 12; refreshed at Phase 20a |
| 14 | Document Assembly | complete | `031a8649-b42b-4b7c-87e2-c584cd9d9e24` | 2 | MyST site (16 pages, 0 build errors), 377-page PDF, 38 figures re-executed; 14V pass (round 1, `019ff86b-7bc7-4efb-b183-a16c708df808`) |
| 15 | Citation Triples | complete | `124e1782-4900-4ed4-ac49-5ef8fbb9ae9d` | 1 | 4,555 citation triples, 1,787 cited works, 259 batches; 15V pass (round 2) |
| 16 | Citation Verification | complete | `f873cc71-abfa-499d-ab32-78c92f934067` | 11 | 4,154 verified, 282 minor, 119 misattributed, 0 chimeric, 0 hallucinated; 4,147 checked on full text, 408 on abstracts; 38 figures checked |
| 17 | Fix Preparation | complete | `b99b5607-c816-4f50-bb2b-5d3168b2bc86` | 2 | 444 fix requests in four tracks; 17V pass (round 2) |
| 18 | Fix Execution | complete | `3169ab3f-2d25-4cbc-b6f5-6dc2eb666f1e` | 5 | 412 text edits, 1 bibliography correction, 114 figure assets (28 figures regenerated), 6 verdicts reclassified as verified, 0 new citations |
| 19 | Fix Application | complete | `4288ff13-05eb-472e-b4c5-e9514cdbcd85` | 1 | 412 edits and 114 assets applied; build 0 errors; 1,785 cited works, 4,549 citation occurrences; 19V pass (round 4) |
| 20 | Repository Push | complete | `a609b505-4cd7-4652-87fe-e8fff07da59a` | 1 | content pushed to the new branch `review-v1` of NeuroTechX/ComputationalReviewDLEEG (main untouched); push record in `provenance/gates/gate_repository_push.json`; 20V pass (round 2) |

The ledger lists 48 child frames by identifier for Phases 1 to 12; the other Phase 1 to 12 child frames (evidence-gathering and continuation frames of Phase 2, validator frames of the Phase 2 and Phase 5 rounds, and revision rounds) are not itemised per phase. Phase 16 used nine verification groups, one figure verifier and one cross-group consistency adjudicator. The ledger records the Phase 8 and Phase 12 gates by file name; their artifact identifiers above were supplied by the coordinator. Phase 21 (deployment checks) ran on the pushed branch. Its first attempt found two relative directory links on this page that did not resolve, which one fix iteration replaced with repository URLs; the second attempt passed every Tier A check on a local build of the site (gate `4419e561-ef42-4712-b4d3-bc114dd02d25`). The Tier B checks (live page status and external links) need a deployment of the branch, which the push to a review branch does not trigger; they are listed in `provenance/manual_phase21_checklist.md` for a browser check after deployment. The frame counts above were taken before the push; the push, its validation, the Phase 21 checks and a PDF rebuild added 5 further child frames.

(sec-methods-figures)=
## Figure Reproducibility

The review contains 37 figures: 31 in the ten body sections and 6 in the Introduction and Conclusion. Each has a PNG, a Python source file and an executed Jupyter notebook, and each notebook regenerates its figure from a data table derived from the curated section evidence files and the Phase 6 audit. At Phase 7 the validator confirmed that all 31 body figures had notebooks containing plotting code and that 112 of 112 mandatory caption caveats from the Phase 6 audit were present. Figure notebooks are in [`figures/notebooks/`](https://github.com/NeuroTechX/ComputationalReviewDLEEG/tree/main/figures/notebooks); this section's figure is regenerated by `figures/notebooks/fig_methods_pipeline.ipynb` from `provenance/pipeline_metrics.json`.

Notebooks were executed in-process (cells run in a single Python process), because Jupyter kernels could not open their sockets in the run sandbox. Section figures use per-section copies of `shared_style.py` derived from one base version (artifact version `e18e9530`), which defines the primary palette (blue `#2563EB`, emerald `#059669`, red `#DC2626`, amber `#D97706`, violet `#7C3AED`, teal `#0891B2`, pink `#DB2777`, indigo `#4F46E5`) and grey text tones. Section writers extended their copies with split-protocol, era and evaluation-marker colours; at Phase 7 the ten copies could not be merged without conflicts, and at Phase 14 they were merged key by key into the single `figures/notebooks/shared_style.py`, with eight conflicting keys resolved. The Methods figure notebook is self-contained and uses an Okabe-Ito palette that is safe for colour-vision deficiency.

(sec-methods-skills)=
## Pipeline Skills

The pipeline is encoded as twenty-one markdown skill files in the repository's [`skills/`](https://github.com/NeuroTechX/ComputationalReviewDLEEG/tree/main/skills) directory at the template commit given below; six of them are validator skills (file names ending in `-validator`) that gate a phase with named pass or fail checks. The table is generated programmatically from the first line of each `skills/comprev-*.md` file at that commit and is reproduced unedited.

| Skill | Role |
|---|---|
| `comprev-citation-validator.md` | Expert Review Pipeline v30 (ComputationalReviewTemplate): Citation Validator — Binary Gate for Phases 3 and 9 |
| `comprev-critic.md` | Expert Review Pipeline v30 (ComputationalReviewTemplate): Section Critic Protocol |
| `comprev-curation-validator.md` | Expert Review Pipeline v30 (ComputationalReviewTemplate): Curation Validator — Binary Gate for Phase 5 |
| `comprev-dataml-phases.md` | Expert Review Pipeline v30 (ComputationalReviewTemplate): DATAML Phase Protocols |
| `comprev-deploy-polish.md` | Expert Review Pipeline v30 (ComputationalReviewTemplate): Deploy Polish — Phase 21 (post-deployment) UX validation skill. Runs after Phase 20 push to main confirms green build. Catches deployment-class defects (per-page rendering, plugin data-binding, figure dropdown completeness, link health, asset paths, frontmatter visibility) that compile-time checks miss. Loaded by a DATAML validator sub-frame; produces gate_phase21_deploy_polish.json and (on FAIL) a structured fix-list returned to coordinator. Coordinator opens at most one targeted fix-loop iteration before final user sign-off. |
| `comprev-evidence-gathering.md` | Expert Review Pipeline v30 (ComputationalReviewTemplate): Evidence Gathering Protocol |
| `comprev-evidence-validator.md` | Expert Review Pipeline v30 (ComputationalReviewTemplate): Evidence Validator — Binary Gate for Phase 2 |
| `comprev-figure-audit.md` | Expert Review Pipeline v30 (ComputationalReviewTemplate): Figure Comparability Audit Protocol |
| `comprev-figure-construction.md` | Expert Review Pipeline v30 (ComputationalReviewTemplate): Figure Construction — Worker skill for building publication-quality figures in scientific reviews and analyses. Covers both general figure design and review-specific requirements (cross-study comparison figures, figure_data usage, document style guide compliance). |
| `comprev-fix-execution.md` | Expert Review Pipeline v30 (ComputationalReviewTemplate): Citation Fix Execution Protocol |
| `comprev-integration.md` | Expert Review Pipeline v30 (ComputationalReviewTemplate): Integration and Bookend Protocol |
| `comprev-myst-validator.md` | Expert Review Pipeline v30 (ComputationalReviewTemplate): MyST Validator — Binary Gate for Phases 7, 14, 19, 20 |
| `comprev-orchestrator.md` | Expert Review Pipeline v30 (ComputationalReviewTemplate): Expert Review Orchestrator v29 — Coordinator-level skill governing how specialist agents compose outputs into unified long-form scientific reviews (30–200+ pages). |
| `comprev-reviewer-agent.md` | Expert Review Pipeline v30 (ComputationalReviewTemplate): Worker skill for LITREVIEW agents conducting evidence gathering and section writing in scientific reviews. Defines HOW to evaluate literature, gather evidence, and write review prose. The orchestrator skill defines WHEN and WHAT — this skill defines HOW. |
| `comprev-scaffold.md` | Expert Review Pipeline v30 (ComputationalReviewTemplate): Scaffold Construction Protocol |
| `comprev-scoping-validator.md` | Expert Review Pipeline v30 (ComputationalReviewTemplate): Scoping Validator — Binary Gate for Phase 1 — Phase 1V binary gate. Validates the Phase 1 scope outputs and provenance |
| `comprev-scoping.md` | Expert Review Pipeline v30 (ComputationalReviewTemplate): Scoping Protocol — Phase 1 (LITREVIEW actor) — Phase 1 scientific scoping. The LITREVIEW agent loaded with this skill reads the user's prompt at provenance/review_request.md and produces a structured scope.json plus a populated 21-phase plan_content list that downstream phases consume; it does not call generate_plan, so the coordinator submits the plan for user approval. |
| `comprev-section-writing.md` | Expert Review Pipeline v30 (ComputationalReviewTemplate): Section Writing Protocol |
| `comprev-triples-validator.md` | Expert Review Pipeline v30 (ComputationalReviewTemplate): Triples Validator — Binary Gate for Phases 15 and 17 |
| `comprev-verification.md` | Expert Review Pipeline v30 (ComputationalReviewTemplate): Citation Verification Protocol |
| `comprev-writing-style.md` | Expert Review Pipeline v30 (ComputationalReviewTemplate): Writing Style — prose rules for review sections. Loaded by LITREVIEW writers at Phases 7 and 11. Applied as a standard by the critics at Phases 8 and 12 and by the fix executor at Phase 18. |

To re-run the pipeline on a different topic, clone the template repository at that commit, replace the review request and the title and table of contents in `myst.yml`, and issue a single coordinator prompt of the form quoted in {ref}`sec-methods-review-request`.

(sec-methods-reproducibility)=
## Reproducibility Statement

**Pipeline identity.** Quoted from `provenance/pipeline_version.json`: pipeline version **30**; template repository `https://github.com/NeuroTechX/ComputationalReviewDLEEG`; template commit `d31b516274c64705b8e95c23ef587766fa928ea7`; template tag: none (the field is null). The coordinator wrote that file at Phase 13 from `skills/manifest.json` at the template commit, because the copy expected from session setup was not present.

**Artifacts.** Evidence files, gate artifacts and critic reports are saved as versioned artifacts and indexed by identifier in the phase ledger; the copies released with the review are in `provenance/`. They comprise the review request capture, the scope gate, the per-cluster evidence and search-state files with their saturation logs, the Phase 2 manifest and criterion amendments, the citation key map and author name table, the section plan, the curated section evidence files, the figure-audit gate, the section drafts with their critic reports and fix logs, the bibliography with its validation report, the integration log, and `provenance/pipeline_metrics.json`.

All figures can be regenerated by running the Jupyter notebooks in `figures/notebooks/` with the evidence data in `evidence/`. Each notebook reads the per-figure data table staged beside it, which was derived from the evidence files.

**Human and coordinator decisions.** The run was not free of manual steps. The user decided two validator-criterion amendments and the Phase 2 sign-off. The coordinator issued recorded rulings (citation-key format, quarantine rule clarifications, a split-class adjudication, caveat amendments) and edited section text between phases, with the edits logged in coordinator-edit artifacts named in the ledger and gates. 59 Phase 5 claim rewrites were made by hand. The gate of each phase records these interventions.

**Software environment.** Analyses ran under Python 3.11.18 with numpy 2.4.6, pandas 2.3.3, matplotlib 3.11.2 and scipy 1.17.1; the bibliography was parsed with pybtex 0.26.1. The MyST toolchain was installed in a dedicated conda environment (`myst`, nodejs and mystmd from conda-forge). Its captured version output (`provenance/myst_toolchain_versions.txt`, captured 2026-12-06T04:05Z) is:

```text
## env myst
$ node --version        -> v26.13.1
$ npm --version         -> 11.20.0
$ myst --version        -> v1.13.0
## env node22 (used for all myst builds in this run)
$ node --version        -> v22.23.5
$ npm --version         -> 10.9.9
$ node <myst env>/mystmd_py/myst.cjs --version -> v1.13.0
```

`myst build` under Node 26.13.1 crashed while fetching the book-theme template (`The onCancel handler was attached after the promise settled`), so every build in this run executed the same mystmd 1.13.0 bundle under Node 22.23.5. At Phase 7 that build completed the content stage (15 pages) and then exited on a sandbox network-interface error in the site-server stage.

(sec-methods-limitations)=
## Limitations

**Search coverage.**

- The saturation criterion fired in 1 of 11 clusters; the other ten stopped at the frame cap with at least 200 papers each, so their searches cannot be called saturated.
- DBLP was unavailable for the whole run. Semantic Scholar keyword search was largely rate-limited, the OpenAlex daily budget ran out during the last frames of cluster 11, and in at least cluster 11 the second snowball round was capped at the 100 most-cited citers per seed.
- Required coverage was incomplete at Phase 2: EEGDINO was missing, and four items were only partly covered (the anchor and its supplementary tables, the 2026 Neural Interfaces competition, MOABB with its Zenodo release, and braindecode's pretrained wrappers). The evidence holds no results of the 2026 EEG/EMG Foundation Challenge, only the PROTEUS dataset record.
- Full-text labels for clusters 1 to 6 rest on the gathering agents' records; the fourth validation round re-retrieved full text only for clusters 7 to 11.

**Coding and curation.**

- The cluster 1 anchor-dimension recoding passed on its primary reading (3 of 189 sampled values semantically unfit, 1.59%). On a strict reading that also counts 14 review-level values on 8 review papers, the failure rate is **8.99%** (17 of 189). The coordinator applied the primary reading and excluded all review-level values from pooled counts and figures. In addition, 153 earlier coding records carry 241 split or evaluation-protocol values without stored sentences.
- 59 Phase 5 claim rewrites were made by hand without an independent model check, and the Phase 5 validator covered about 2,900 unchanged claims by automated screens plus reading of screen hits rather than a full read. The Phase 5 validator ran in the same session tree as the curator, so its independence was procedural only.
- Addenda recorded for this section: the effect size of finding cluster_05#146 dropped the clause "mean LOSO validation balanced accuracy 0.729" that was present in the original, although the Phase 5 gate asserted the field unchanged (the prose uses only the retained test values, 0.874 AUROC and 0.558 LOSO balanced accuracy); one source sentence (arXiv 2606.08226) was labelled as abstract text although it comes from the introduction of the HTML full text (the sentence is verbatim in the full text, so traceability holds but the provenance label is wrong); and a figure row for {cite:t}`Nguyen2026lightweight` pairs an EEGMMIDB (healthy participants) accuracy with the sample size of the UET175 stroke cohort, a mismatch verified against the arXiv HTML and stated in the section 10 caption.

**Figure audit (Phase 6).**

- Auditors read abstracts truncated to about 900 to 1,100 characters; 36 DOIs had no abstract because arXiv and Semantic Scholar returned HTTP 429, and abstracts for the seven largest tables were sampled at 40 per table.
- 694 of the 1,188 audit issues were triaged for row-level data errors by an LLM classifier rather than read in full; the 195 flags kept from that triage are provisional.
- Applicability of the foundation-model checklist in the field-wide audit table was screened with a keyword heuristic over titles and claims (sampled error about 5% false negatives and 10% false positives); the recommended manual re-screen was deferred.
- The quarantine check for the two re-sourced conflicts used the exclusions recorded in the Phase 5 files plus one known DOI and did not re-read the canonical quarantine list.

**Drafting and critique (Phases 7, 8, 11 and 12).**

- Figure notebooks were executed in-process, not by Jupyter kernels.
- Abstracts for critic checks were available for 1,872 of 2,008 DOIs; the other 136 were truncated or missing.
- In re-pass and verification rounds, critics scanned only the changed passages. Critics could not follow cross-section references under blinding, and the coordinator checked those references mechanically. In Phase 12 some newly introduced citation pairs were checked against abstracts only ({cite:t}`Engemann2022reusable`, {cite:t}`Han2026configurable`), and the classification of citation pairs as inherited or new was a sentence-level judgement.
- The section 3 critic noted possible frame-level exposure to the section 3 writer's context; the frames were distinct.
- Critics and writers were separate frames of the same model, so their independence is procedural rather than a difference of model.
- Several body sections exceed the 7,500-word target (8,400 to 11,200 words).

**Coordinator amendments to mandatory caveats and ratings.**

- S06-25: one sleep-staging study was removed from the unstated-split list, and the sleep figure was regenerated with a cross-subject (hold-out) marker. S06-27: the seizure-detection caveat on intracranial recordings was amended (text only). The section 11 field-audit caption received a clarifying sentence, verified by the section 11 critic.
- Phase 11: in the Conclusion, one figure caveat replaced an author absent from the bibliography with "a separate 2026 report", one row was removed from the named-protocol results figure because its work is not cited in the body, and a duplicated caveat was removed. The front matter states what the human author and the AI did in plain paragraphs rather than nested admonitions, which do not render.
- Phase 12: in the Conclusion, a dataset caveat dropped "abstract was unavailable for audit" and gained a recipe qualification, and the rung reference was removed from the evaluation-ladder caveat after renumbering; the author substitution and row removal above were confirmed.
- Inter-section rating reconciliations: the baseline-artefact rating of {cite:t}`Wang2024cbramod` (CBraMod) was aligned across sections 2 and 5; coders disagreed without evidence sentences, and the rating was resolved to not reported by convention. The rating of {cite:t}`Banville2026neuralbench` (NeuralBench) in section 2 was aligned to section 4. In section 4, {cite:t}`Chen2026benchmarking` was tagged with its benchmark (EEG-Arena).

**Bibliography.** The authors of {cite:t}`Mafi2022high` come from OpenAlex because CrossRef lists none. For 26 keys the year in the key (date issued) differs by one year from the bibliography year (print publication), so author-year text shows the bibliography year. In the second Phase 9 round, 1,969 registry responses were reused from the first round, whose bibliography differed only in 12 DOI fields.

**Elapsed time.** The 230.3 hours reported in {ref}`sec-methods-pipeline` are calendar time, including idle periods and time waiting for the user.

**Verification and fixes (Phases 14 to 19).**

- The MyST site-server stage could not start in the sandbox (network interface query refused); content builds completed with no errors. The PDF was built at Phase 14 with a custom TeX setup, lacks margin notes, the abstract block and the author line, and predates the Phase 18 fixes; the web version is the corrected text.
- Claim verification used model-assisted first-pass judgements; 2,582 of the 4,154 verified verdicts (62.2%) were not read by an agent; they rest on the model verdict plus mechanical guards.
- 408 triples (9.0%) were verified against abstracts only because publisher full text was closed or blocked; non-verified abstract-only verdicts were flagged for manual review and corrected by narrowing rather than reversing claims. For some works the full text used was a preprint or another version of the cited DOI; values present only in an earlier version were treated as version drift.
- Publisher APIs that need keys (Elsevier, Springer) were not used.
- One verification group's retrieval script sent the user's contact email in the HTTP User-Agent header to every site it fetched from, beyond services that request a contact address. The requests had already been made when this was found; the email does not appear in any saved artifact, and the user was informed.
- Changed sentences were checked against quoted evidence on a seeded sample only.
- Figure data tables name the comparability-audit columns `audit_row_status`, `audit_row_status_reason` and `value_audited`; the same fields carry the prefix `phase6_` in the evidence files.
- Validation of the applied fixes took four rounds; rounds 2 to 4 changed only code comments, column names and figure-data text, and the figures were re-executed byte-identical.

**Deployment checks (Phase 21).** No GitHub Pages build exists for the `review-v1` branch, and static HTML export could not run in the sandbox, so the Tier A checks ran on the built site data (page syntax trees, assets and the cross-reference index) rather than on rendered HTML. After the branch was merged and deployed, the scripted live-site checks were run from outside the run sandbox on 7 December 2026: all 16 pages returned HTTP 200, all 58 site assets resolved (38 figures among them), no raw markup was found on any page, and of 1,820 external links one failed outright (0.05%, against a 2% threshold) and 330 returned bot-protection responses that were not rechecked. The failing link is the Zenodo record cited as {cite:t}`Islam2026eeg`, which now returns HTTP 410. A browser check at desktop width in one browser confirmed that all 38 figures load with continuous numbering, that the lightbox and the figure-code dropdowns work on each figure page, and that the evidence explorer's search, conflict and figure-data views work; mobile layout, citation hover previews and the other items it did not cover are listed in `provenance/gates/gate_phase21_tier_b.json`.

**Companion resource.** The NeuroTechX EEG-FM Atlas (https://github.com/m9h/emeg-fm) is a companion catalogue of EEG and MEG foundation models with hands-on re-runs; it has no DOI and was not used as evidence in this review.
