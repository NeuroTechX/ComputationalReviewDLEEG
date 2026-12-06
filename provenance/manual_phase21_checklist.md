# Phase 21 manual deploy checklist: review-v1 @ a73d4d6 (attempt 2)

Run this checklist in a browser after the branch has a real deployment. The automated Tier A checks ran on a local MyST build of the site data (page ASTs, assets, xref index), not on rendered HTML. Gate verdict: **PASS_WITH_BLOCKED_TIER_B**. All Tier A checks pass, and the attempt-1 defect (2 relative links on Methods) is fixed. Tier B checks are blocked because no deployment of review-v1 exists.

## How to get a deployment to check
- **Preview build (no deploy):** open a PR from `review-v1` into `main`. `deploy.yml` ("Build and Deploy MyST Site") also runs on `pull_request` to main. It executes the 38 notebooks and runs `myst build --html`, but it uploads and deploys only when the ref is `refs/heads/main`. A green PR run confirms BUILD_GREEN. To browse the result, run `myst start` locally on the branch.
- **Full deploy:** merge into `main`, then wait for "Build and Deploy MyST Site". The site URL is `https://neurotechx.github.io/ComputationalReviewDLEEG/` (BASE_URL `/ComputationalReviewDLEEG`).
- Record the workflow run URL, the deployed commit SHA, the browser and the date.

## 1. Build and deploy (BUILD_GREEN_AT_HEAD)
- [ ] The latest run for the deployed commit concluded `success`, with both the build and deploy jobs green.
- [ ] The notebook-execution step finished all 38 notebooks.
- [ ] The authorship plugin (loaded from `releases/latest`) downloaded without error in the build log.

## 2. Tier B: per-page HTTP 200 (PER_PAGE_HTTP_200)
Open each page, or run `curl -s -o /dev/null -w "%{http_code} %{url_effective}\n" <url>`. All 16 must return 200:
- [ ] `/` (title page, abstract, authorship)
- [ ] `/architectures`
- [ ] `/brain-computer-interfaces`
- [ ] `/clinical-applications`
- [ ] `/cognitive-affective`
- [ ] `/conclusion`
- [ ] `/datasets-evaluation`
- [ ] `/evidence-database`
- [ ] `/foundation-models`
- [ ] `/input-representations`
- [ ] `/interpretability`
- [ ] `/introduction`
- [ ] `/methods`
- [ ] `/provenance`
- [ ] `/reproducibility`
- [ ] `/transfer-generalisation`
- [ ] A hard refresh (cache bypass) on a deep page loads without a blank screen and without a 404 caused by the BASE_URL prefix.

## 3. Tier B: external links (EXTERNAL_LINK_HEALTH, target at most 2% failure)
- [ ] Run a link checker on the deployed site, for example `lychee --max-redirects 5 --timeout 10 https://neurotechx.github.io/ComputationalReviewDLEEG/`. This covers 12 unique body links and 1785 bibliography DOI/URL targets.
- [ ] Treat 403/429 from publisher bot protection (MDPI, IOP, bioRxiv, Wiley, Springer, Frontiers) as soft-fail. Recheck a sample of those in a browser.
- [ ] On Methods, the "Figure Reproducibility" `figures/notebooks` link and the "Pipeline Skills" `skills/` link open the repository folders. Both currently target `tree/review-v1`. If the branch is deleted after merge, they will 404, so switch them to `tree/main` (advisory).
- [ ] Body links open: MOABB, OpenEEGBench, braindecode, dl-eeg-review, emeg-fm, the 2026 competition repo and site (`neural-interfaces26.github.io` could not be reached from the sandbox), and the repository link in the top nav.

## 4. Evidence explorer (`/evidence-database`)
- [ ] The widget renders at about 800 px high, with no error or "no evidence" placeholder.
- [ ] The overview shows **12 sections**, with totals of **3296 findings, 991 conflicts and 273 figure comparisons**. These equal the source JSON.
- [ ] Switching between the findings, conflicts and figure-data views works.
- [ ] Search filters the findings list (for example "TUAB"), and clearing the search restores it.
- [ ] Section and tier filters change the counts.
- [ ] DOI links in findings and conflicts open.
- [ ] A long conflict shows both sides in full, with no "undefined" or "[object Object]".
- [ ] Advisory: note whether comparison names or conflict text show internal labels such as "(frame N)" (about 39 occurrences) or "Phase 2V remediation" (9). These are non-blocking; tell the coordinator if you want them removed.
- [ ] The browser console shows no errors on page load.

## 5. Figures, lightbox and "Figure code" dropdowns
- [ ] All 38 figures display, with no broken-image icons. Per page: architectures 3, brain-computer-interfaces 3, clinical-applications 3, cognitive-affective 3, conclusion 3, datasets-evaluation 3, foundation-models 3, input-representations 3, interpretability 3, introduction 3, methods 1, reproducibility 4, transfer-generalisation 3.
- [ ] Figure numbering is continuous. Cross-references such as "Figure 10" jump to the right figure, including links to other pages.
- [ ] Clicking a figure opens the lightbox. The lightbox closes with Esc, a click outside it and the close button. Check at least Introduction, Foundation models and Methods.
- [ ] Each figure has a collapsed "📓 Figure code" dropdown. It expands to readable, scrollable code, collapses again, and shows no stray `:open:` or raw directive text.
- [ ] Wide multi-panel figures stay legible at 100% zoom and in a narrow (mobile-width) window.

## 6. Title page and authorship (`/`)
- [ ] The title and subtitle each render once, with no visible `title:`, `subtitle:` or `---` text.
- [ ] The authorship explorer widget renders and responds to hover or selection. It names Claude and Morgan Hough, with no placeholder names.
- [ ] The 2 CRediT charts (contributions, section contributions) render.
- [ ] Advisory: the byline under the title is probably empty, because `authors.yml` uses `contributors`, not `authors`. Decide whether that is acceptable.
- [ ] The AI-generated content disclosure admonition renders with its intended style.

## 7. Rendering hygiene (spot-check at least 3 pages)
- [ ] No literal `:::{`, `{cite:p}`, `{ref}` or `(label)=` text is visible.
- [ ] Citations render as author–year links, and hover previews work.
- [ ] Conflict boxes (admonitions and asides) render, and margin notes stay in the margin on wide screens.
- [ ] The left TOC lists 15 entries in order, and the GitHub nav link works.
- [ ] Search (⌘K / Ctrl-K) returns hits from body text.
- [ ] On Methods, the included verbatim review request renders as quoted text, not as raw markdown.

## 8. PDF and print layout
- [ ] If the PDF export (`review_manuscript.pdf`) is built or published, it opens. Check the title page, the author block (see the advisory in 6), the table of contents, figure placement and the bibliography.
- [ ] Browser print preview of one long section has no clipped figures, and the figure-code dropdowns are not forced open across many pages.

## Sign-off
- [ ] All items pass, or each failure is listed with its page URL and a screenshot. Return the list to the coordinator to close Phase 21.
