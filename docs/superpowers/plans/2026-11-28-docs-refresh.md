# Documentation Refresh — 2026-11-28

Goal: every Markdown file either describes the current state or is clearly marked as a
frozen historical record. No stale phase claims, no placeholder status, no invented runs.

## Policy

- **Live docs** (README, AGENTS, docs/, research/) describe the project as of 2026-11-28:
  Phase 9 complete, `edns` 1.1.0, 266 tests.
- **Phase reports** keep their original content and get a one-line historical banner.
  Rewriting them would falsify the record; the banner prevents misreading.
- **Root-level phase-3/phase-2 reports** move to `docs/archive/` so the repository root
  stops advertising an unfinished project.

## Tasks

- [x] Create `docs/archive/` and move `PHASE_0_REPORT.md`, `README-Phase3.md`,
      `STATUS-Phase3-Final.md`, `phase_2_complete.md`; add an archive index.
- [x] Update links to the moved files in `AGENTS.md`, `PROJECT_UPDATE.md`,
      `research/research_plan.md`.
- [x] Add historical banners to `docs/phase_1_report.md`, `docs/phase_2_*`,
      `docs/phase_3_*`, `docs/supervisor_review_checklist.md`,
      `research/feasibility_checklist.md`, `PROJECT_DOCUMENTATION.md`,
      `docs/repository_audit.md`.
- [x] Refresh `docs/experiment_tracking.md`: real runs only, actual Phase 7 scope.
- [x] Refresh `docs/methodology_decisions.md`: status, MD-207/208 execution note.
- [x] Refresh `docs/evaluation.md` and `docs/reproducibility.md`: semantic axis is now run.
- [x] Refresh both `thesis_outline.md` copies and both `thesis_draft.md` copies with the
      Phase 7 numbers and the correct status.
- [x] Append Phases 5–9 to `research/research_log.md`; mark open items honestly.
- [x] Add an execution note to `research/research_plan.md` (timeline superseded).
- [x] Add a post-release addendum to `FINAL_REVIEW_REPORT.md`.
- [x] Fix `AGENTS.md` duplicated phase block and stale structure entries.
- [x] Verify: no "Phase 2 Complete" status outside archive, no "semantic skipped" without a
      Phase 7 follow-up, links resolve, tests still pass.

## Verified numbers to use

Source: `results/metrics/phase5_edsr_small_eval.json`, `phase6_hallucination.json`,
`phase7_eurosat.json`, `phase8_statistical_analysis.json`.

- EDSR-small 24.86 dB vs bicubic 21.83 dB (+3.03 dB), 30 val pairs.
- Hallucination 6.89% vs 13.03% on 1,742 clean test tiles.
- Phase 7, 4,139 EuroSAT-MS test patches: HR 0.9778, bicubic 0.3762 (61.5% relative drop),
  EDSR 0.4450 (54.5% relative drop); classifier val acc 0.9761.
- Phase 7 caveat: EDSR checkpoint trained on EuroSAT patches, not the Sentinel-2 checkpoint;
  EuroSAT is L1C TOA vs L2A training data. Only classification was executed.
- 266 tests pass.
