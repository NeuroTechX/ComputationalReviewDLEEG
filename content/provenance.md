(sec-provenance)=
# Pipeline Provenance

This page records how the review was produced. Each phase of the production pipeline ends with a gate record: a JSON file that lists the checks run on that phase's outputs and their results. Gate records and the phase ledger are released in `provenance/`; the identifiers below are the versioned artifact identifiers under which each gate was stored during the run.

## Pipeline Summary

| Item | Value |
|---|---|
| Pipeline version | 30 (`provenance/pipeline_version.json`) |
| Template repository commit | `d31b516274c64705b8e95c23ef587766fa928ea7` |
| Review request | `provenance/review_request.txt` (verbatim) and `provenance/review_request.md` (rendered) |
| Phase ledger | `provenance/phase_ledger.json` |
| Run metrics | `provenance/pipeline_metrics.json` |
| Toolchain versions | `provenance/myst_toolchain_versions.txt` |
| Phases with a gate record | 21 of 21 |

The Methods chapter ({ref}`sec-methods-pipeline`) describes what each phase did and which interventions were made; this page lists the records.

## Phase Execution

| Phase | Name | Status before push | Gate artifact identifier | Gate file |
|---|---|---|---|---|
| 1 | Scope and thesis | complete | `c7978cb4-03f7-404b-a664-723c28fd159e` | `provenance/gates/gate_scope.json` |
| 2 | Evidence gathering | complete (user sign-off) | `6e598c70-0708-43e5-a48d-91bcff5aedf9` | `provenance/gates/gate_evidence_compliance.json` |
| 3 | Citation infrastructure | complete | `2cfe2425-db8f-4252-bbf2-c7cdb5d23c77` | `provenance/gates/gate_citation_infrastructure_3V.json` |
| 4 | Section plan construction | complete | `eae6e897-6864-41a8-b485-8b5e4d718585` | `provenance/gates/gate_scaffold_approved.json` |
| 5 | Evidence curation | complete | `69b2c1ea-06d6-42c8-b506-a0f77e13dec9` | `provenance/gates/gate_evidence_curated_5V.json` |
| 6 | Figure comparability audit | complete | `47b96c5d-7152-4538-b729-100340240391` | `provenance/gates/gate_figure_audit.json` |
| 7 | Section drafting | complete | `87af5214-f1b4-46c8-b33a-67573e5c83cd` | `provenance/gates/gate_sections_drafted.json` |
| 8 | Section critique | complete | `4e4b3fcf-976f-4df9-846d-b51bf09c35c3` | `provenance/gates/gate_critic_complete.json` |
| 9 | Bibliography | complete | `06001b9f-94b6-4f0d-a442-2fe4d2a5f67c` | `provenance/gates/gate_bibliography.json` |
| 10 | Integration | complete | `257a5a04-5cd1-4ffa-8060-9b7602e2670e` | `provenance/gates/gate_integration.json` |
| 11 | Introduction and conclusion | complete | `fa215ce3-aab6-4e69-ba40-52a15c7422e5` | `provenance/gates/gate_intro_conclusion.json` |
| 12 | Introduction and conclusion critique | complete | `23aeeaeb-cba1-4e2b-867c-ae11717b25c4` | `provenance/gates/gate_bookend_critic.json` |
| 13 | Methods | complete | `a9ea7ded-ab4c-416f-a8c4-b4dbbac3e551` | `provenance/gates/gate_methods.json` |
| 14 | Document assembly | complete | `031a8649-b42b-4b7c-87e2-c584cd9d9e24` | `provenance/gates/gate_assembly.json` |
| 14V | Document assembly validation | pass | `019ff86b-7bc7-4efb-b183-a16c708df808` | `provenance/gates/gate_assembly_validation.json` |
| 15 | Citation triples | complete | `124e1782-4900-4ed4-ac49-5ef8fbb9ae9d` | `provenance/gates/gate_triples.json` |
| 16 | Citation verification | complete | `f873cc71-abfa-499d-ab32-78c92f934067` | `provenance/gates/gate_verification.json` |
| 17 | Fix preparation | complete | `b99b5607-c816-4f50-bb2b-5d3168b2bc86` | `provenance/gates/gate_fix_preparation.json` |
| 18 | Fix execution | complete | `3169ab3f-2d25-4cbc-b6f5-6dc2eb666f1e` | `provenance/gates/gate_fix_execution.json` |
| 19 | Fix application | complete | `a7a2ee3d-481e-45c3-bb2e-b210fbaf3331` | `provenance/gates/gate_fix_application.json` |
| 19V | Fix application validation | pass | `4288ff13-05eb-472e-b4c5-e9514cdbcd85` | `provenance/gates/gate_fix_application_validation.json` |
| 20 | Repository push | complete | push record | `provenance/gates/gate_repository_push.json` |
| 20V | Repository push validation | pass (round 2) | `a609b505-4cd7-4652-87fe-e8fff07da59a` | `provenance/gates/gate_repository_push_validation.json` |
| 21 | Deployment checks | Tier A pass; Tier B scripted checks pass; browser checklist run at desktop width | `4419e561-ef42-4712-b4d3-bc114dd02d25` | `provenance/gates/gate_phase21_deploy_polish_attempt_2.json` (attempt 1: `gate_phase21_deploy_polish.json`); Tier B: `provenance/gates/gate_phase21_tier_b.json` |

Phase 21 checks that need a live deployment are listed in `provenance/manual_phase21_checklist.md`. The scripted ones were run after deployment and are recorded in `provenance/gates/gate_phase21_tier_b.json`, which also lists the browser items not yet checked.

## Figure Regeneration

Every figure in the review is produced by a notebook in `figures/notebooks/` from a data table in `figures/data/`, with shared plotting defaults in `figures/notebooks/shared_style.py`. The code of each notebook is reproduced in the dropdown under its figure.
