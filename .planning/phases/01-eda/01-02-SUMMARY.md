---
phase: 01-eda
plan: 02
subsystem: data
tags: [python, pandas, panel, balanced-panel, eda, tdd, data-contract]

# Dependency graph
requires:
  - src/config.py — COLUMN_RENAME, N_STORES/N_MONTHS/N_ROWS, FIRST_MONTH/LAST_MONTH, TARGET, paths
  - data/raw/train_2.csv — copied source data (Plan 01-01)
  - tests/conftest.py — panel fixture with a deferred import (Plan 01-01)
provides:
  - src/data/load.py — load_raw_train() / load_template() raw CSV readers
  - src/data/clean.py — to_panel() canonical tidy-panel contract + assert_balanced_panel()
  - scripts/eda.py — light print-first 6-section EDA report (DATA-03)
  - tests/test_clean.py — panel schema + balanced-panel contract suite
  - the conftest.py panel fixture is now live (deferred import resolves)
affects: [01-03 thin vertical slice (predict/submit consume the panel), all of Phases 2-5]

# Tech tracking
tech-stack:
  added: []
  patterns:
    - single tidy long-format panel as the one canonical data contract (ARCHITECTURE.md Pattern 1)
    - assert_balanced_panel runs inside to_panel — fail-loud safety net for the whole project
    - explicit column-group lists in clean.py — dtypes coerced by name, never inferred
    - print-first standalone EDA script, no heavy plotting (CONTEXT.md light-EDA decision)
    - generated EDA report gitignored — derived artifact, regenerable from code

key-files:
  created:
    - src/data/load.py
    - src/data/clean.py
    - scripts/eda.py
    - tests/test_clean.py
  modified:
    - .gitignore

key-decisions:
  - "foot_traffic / car_traffic placed in INT_COLUMNS — verified integer-valued in train_2.csv (no fractional values), so an int64 cast is lossless"
  - "experiments/eda_report.txt gitignored as a generated artifact — derived inventory regenerable from code, not source"

patterns-established:
  - "to_panel is the single data contract: ascii names, month Period, coerced dtypes, sorted, balanced-panel asserted"
  - "column dtype groups (INT/FLOAT/CATEGORICAL) declared explicitly in clean.py by ascii name"
  - "EDA is a read-only consumer of the panel — print-first, mirrored to experiments/"

requirements-completed: [DATA-01, DATA-02, DATA-03]

# Metrics
duration: 2min
completed: 2026-05-20
---

# Phase 1 Plan 02: Data loader, canonical tidy panel, and light EDA Summary

**A loader plus a cleaner that emits the ONE canonical tidy long-format panel — ascii column names, a parsed `month` Period, coerced dtypes — guarded by a hard balanced-panel assertion, and a print-first light EDA script that inventories the data for Phase 3 feature design.**

## Performance

- **Duration:** ~2 min
- **Started:** 2026-05-20T09:07:37Z
- **Completed:** 2026-05-20T09:09:30Z
- **Tasks:** 2
- **Files modified:** 4 created, 1 modified

## Accomplishments

- Built `src/data/load.py` — `load_raw_train()` / `load_template()` read the raw CSVs with pandas' RFC-4180 C parser, correctly handling the 6 double-quoted comma-containing header fields (24 logical columns, not 30).
- Built `src/data/clean.py` — `to_panel()` produces the canonical tidy panel: Cyrillic→ascii rename with a fail-loud check, a `month` PeriodIndex built from year+month_num, explicit dtype coercion (15 int / 5 float / 4 categorical columns), sorted by `(new_id, month)`. `assert_balanced_panel()` enforces 18,657 stores × 26 months = 485,082 rows, 26 rows per store, no null target, and the 2023-01…2025-02 month range.
- Wrote `tests/test_clean.py` (TDD) — 3 contract tests against the `panel` fixture: schema, balanced-panel invariant, and rejection of a deliberately broken panel. The `conftest.py` `panel` fixture now activates (its deferred import resolves).
- Built `scripts/eda.py` — a standalone print-first EDA script emitting 6 sections (panel shape, RTO distribution, categorical cardinalities, network monthly trend, missing-value audit, monthly-varying vs static check) to stdout and to `experiments/eda_report.txt`.

## Task Commits

Each task was committed atomically. Task 1 followed the TDD RED→GREEN cycle:

1. **Task 1 (RED): failing panel contract tests** — `c00ca52` (test)
2. **Task 1 (GREEN): loader + canonical tidy panel cleaner** — `6d61a78` (feat)
3. **Task 2: light print-first EDA script** — `e1c789e` (feat)

**Plan metadata:** see final docs commit.

## Files Created/Modified

- `src/data/load.py` - `load_raw_train()` / `load_template()` raw CSV readers
- `src/data/clean.py` - `to_panel()` canonical contract, `assert_balanced_panel()`, explicit INT/FLOAT/CATEGORICAL column groups
- `scripts/eda.py` - 6-section light EDA report; read-only panel consumer; mirrors to `experiments/eda_report.txt`
- `tests/test_clean.py` - `test_to_panel_schema`, `test_balanced_panel`, `test_assert_balanced_panel_rejects_bad_panel`
- `.gitignore` - added `experiments/eda_report.txt` (generated artifact)

## Decisions Made

- **`foot_traffic` / `car_traffic` cast to int.** The plan's dtype spec listed "the 14 count columns int" without naming the foot/auto-traffic columns explicitly. Direct inspection of `train_2.csv` showed both columns are integer-valued with no fractional entries, so they were placed in `INT_COLUMNS` — the `int64` cast is lossless. (The remaining float set is exactly the 4 per-check measures plus `rto`, matching the plan.)
- **`experiments/eda_report.txt` gitignored.** It is a generated inventory regenerable from `scripts/eda.py`; per ARCHITECTURE.md `experiments/` holds derived run outputs, so the report is treated as a non-source artifact and added to `.gitignore`. Only the script is committed.

## Deviations from Plan

None - plan executed exactly as written. The two decisions above are dtype/tracking choices left to discretion by the plan, not deviations from any plan instruction.

## TDD Gate Compliance

Task 1 carried `tdd="true"`. The RED→GREEN cycle is satisfied and verifiable in git log:

1. **RED gate** — `c00ca52` `test(01-02): add failing panel schema + balanced-panel contract tests`. Confirmed failing before implementation (`ModuleNotFoundError: No module named 'src.data.clean'`).
2. **GREEN gate** — `6d61a78` `feat(01-02): implement loader and canonical tidy panel cleaner`. `pytest -q tests/test_clean.py` → 3 passed.
3. **REFACTOR** — none needed; the implementation was clean on first pass.

Task 2 (`type="auto"`, no `tdd` flag) is verified by its automated `<verify>` check.

## Verification

- `.venv/bin/pytest -q tests/test_clean.py` → **3 passed** (schema, balanced panel, broken-panel rejection).
- `to_panel(load_raw_train())` → 485,082 rows, 18,657 stores, 26 months, all-ascii columns (`ascii OK`).
- `python scripts/eda.py` → exit 0; all 6 tokens (`RTO DISTRIBUTION`, `CARDINALITY`, `MONTHLY TREND`, `MISSING`, `PANEL SHAPE`, `VARYING`) present; `experiments/eda_report.txt` non-empty; monthly-trend section prints 26 rows; cardinality reports `region`=67, `settlement`=3270 (matches RESEARCH.md verified values).
- Full `pytest -q` → 6 passed, 1 failed. The single failure is `tests/test_pipeline_e2e.py` — the **deliberately-RED phase target test** documented in 01-01-SUMMARY as "RED until Plan 03" (`scripts/run_pipeline.py` does not exist yet, by design). This is the planned phase target, not a regression, and out of scope for Plan 02.

## Issues Encountered

None.

## User Setup Required

None - no external service configuration required.

## Next Phase Readiness

- The canonical tidy panel and its balanced-panel guard are in place; the `conftest.py` `panel` fixture is live.
- Plan 01-03 (thin vertical slice) can now build `features/build.py`, `model.py` (last-value trivial model), `predict.py`, `submit.py`, and `scripts/run_pipeline.py` — turning `test_pipeline_e2e.py` GREEN and producing the first valid `test.csv`.
- No blockers.

## Self-Check: PASSED

All created files verified present on disk; all three task commits verified in git log.

---
*Phase: 01-eda*
*Completed: 2026-05-20*
