---
phase: 01-eda
plan: 03
subsystem: pipeline
tags: [python, pandas, last-value-model, submission, format-validator, tdd, vertical-slice]

# Dependency graph
requires:
  - src/config.py — LAST_MONTH, TARGET, EXPECTED_SUBMISSION_ROWS, MAX_SUBMISSION_BYTES, SUBMISSION_COLUMNS, paths, set_seed (Plan 01-01)
  - src/data/load.py — load_raw_train() / load_template() (Plan 01-02)
  - src/data/clean.py — to_panel() canonical tidy panel (Plan 01-02)
  - data/raw/train_2.csv, data/raw/test_template.csv — raw + template data (Plan 01-01)
  - tests/conftest.py — session-scoped panel fixture (Plan 01-01/02)
provides:
  - src/model.py — predict_last_value() trivial last-value model
  - src/predict.py — build_march_prediction() stable predict-layer entry point
  - src/features/build.py — build_features() lag-1 Phase-1 stub
  - src/submit.py — write_submission() (join onto template) + validate_submission()
  - scripts/run_pipeline.py — thin end-to-end driver (load -> clean -> predict -> submit)
  - data/test.csv — the first format-valid submission artifact (18,658 lines)
  - tests/test_predict.py, tests/test_submit.py — predict + submission contract suites
affects: [Phase 2 validation/CV reuses the panel + metric, Phase 3 replaces features/build.py, Phases 3-5 reuse predict/submit contracts, Phase 6 notebook mirrors run_pipeline.py]

# Tech tracking
tech-stack:
  added: []
  patterns:
    - join-onto-template submission pattern — new_id is never regenerated, always merged from the template (RESEARCH.md Pattern 2)
    - format validator run on every submission — header / row count / no-NaN / positivity / uniqueness / size, all asserted
    - stable predict-layer contract (panel) -> DataFrame[new_id, rto] — Phases 3-4 swap the body without touching callers
    - thin script drivers — scripts/ contain no business logic, only ordered layer calls
    - sys.path bootstrap in standalone scripts so src imports work outside pytest

key-files:
  created:
    - src/model.py
    - src/predict.py
    - src/features/build.py
    - src/submit.py
    - scripts/run_pipeline.py
    - tests/test_predict.py
    - tests/test_submit.py
    - data/test.csv
  modified: []

key-decisions:
  - "data/test.csv is git-tracked (not gitignored) — it is the < 1 MB submission artifact; tracking keeps a submission history per RESEARCH.md Open Question 1 (the plan listed it in files_modified)"
  - "scripts/run_pipeline.py adds the project root to sys.path before importing src — a plain script run does not put the rootdir on sys.path the way pytest does (Rule 3 blocking fix)"

patterns-established:
  - "submissions are built by joining predictions onto the template — new_id membership and order guaranteed by construction"
  - "validate_submission is the format gate — every phase from here runs it before a file is uploadable"
  - "predict-layer entry point build_march_prediction(panel) is the stable contract that later models implement behind"

requirements-completed: [SUB-01, SUB-02, SUB-03, SUB-04]

# Metrics
duration: 4min
completed: 2026-05-20
---

# Phase 1 Plan 03: Тонкий вертикальный срез — тривиальная модель и первая посылка Summary

**The trivial last-value model (March-2025 РТО = each store's Feb-2025 РТО), a submission writer that joins predictions onto the template with a one-to-one validated merge, a format validator, and a thin end-to-end driver — together producing the first format-valid `data/test.csv` and turning the deliberately-RED `test_pipeline_e2e.py` GREEN.**

## Performance

- **Duration:** ~4 min
- **Started:** 2026-05-20T09:12:00Z
- **Completed:** 2026-05-20T09:16:00Z
- **Tasks:** 3
- **Files modified:** 8 created

## Accomplishments

- Built `src/model.py` — `predict_last_value()` carries each store's Feb-2025 РТО forward as the March-2025 forecast, guarded by the Pitfall-6 count assert (exactly 18,657 stores at the last month).
- Built `src/predict.py` — `build_march_prediction(panel)` is the stable predict-layer entry point `(panel) -> DataFrame[new_id, rto]`; for Phase 1 it delegates to the trivial model, and Phases 3-4 will swap the body without touching callers.
- Built `src/features/build.py` — `build_features()` lag-1 stub (`rto_lag1` via `groupby("new_id").shift(1)`) for inspection only; the full leak-safe feature layer lands in Phase 3.
- Built `src/submit.py` — `write_submission()` left-joins the prediction onto a fresh read of the template on `new_id` with `validate="one_to_one"`, asserts no NaN after the join, writes `test.csv` with the `new_id,rto` header kept and no index column; `validate_submission()` asserts header, exactly 18,657 data rows, no NaN, positivity, unique `new_id`, file < 1 MB, and the first physical header line.
- Built `scripts/run_pipeline.py` — a thin driver wiring `set_seed -> load -> clean -> predict -> submit` with no business logic.
- Produced the first real `data/test.csv` — 18,658 lines, `new_id,rto` header, 330,108 bytes (< 1 MB), non-contiguous ids (max id 21745) joined from the template.
- TDD: `tests/test_predict.py` (3 tests) and `tests/test_submit.py` (4 tests) written RED-first, then made GREEN. Full suite: **14 passed**; `tests/test_pipeline_e2e.py` — the phase RED target — is now GREEN.

## Task Commits

Each task was committed atomically. Tasks 1 and 2 followed the TDD RED -> GREEN cycle:

1. **Task 1 (RED): failing predict-layer contract tests** — `2af82a1` (test)
2. **Task 1 (GREEN): trivial last-value model + predict layer** — `994c342` (feat)
3. **Task 2 (RED): failing submission writer + validator tests** — `12570fb` (test)
4. **Task 2 (GREEN): submission writer + format validator** — `a62f5f6` (feat)
5. **Task 3: end-to-end pipeline driver + first test.csv** — `238ccb9` (feat)

**Plan metadata:** see final docs commit.

## Files Created/Modified

- `src/model.py` - `predict_last_value()` trivial last-value model with the Pitfall-6 count guard
- `src/predict.py` - `build_march_prediction()` stable predict-layer entry point
- `src/features/build.py` - `build_features()` lag-1 stub (`rto_lag1`); Phase-1 inspection only
- `src/submit.py` - `write_submission()` (join onto template, one-to-one validated) + `validate_submission()` (format gate)
- `scripts/run_pipeline.py` - thin end-to-end driver: `set_seed -> load -> clean -> predict -> submit`
- `tests/test_predict.py` - `test_march_rows`, `test_last_value_equals_feb`, `test_predict_rejects_missing_feb`
- `tests/test_submit.py` - `test_join_alignment`, `test_validate_submission`, `test_validate_rejects_missing_header`, `test_write_rejects_id_misalignment`
- `data/test.csv` - the first format-valid submission artifact (git-tracked)

## Decisions Made

- **`data/test.csv` is git-tracked, not gitignored.** RESEARCH.md Open Question 1 left this to discretion; the plan frontmatter lists `data/test.csv` in `files_modified`. It is a cheap (330 KB, < 1 MB) artifact, and tracking it keeps a submission history as the model improves across phases. The `.gitignore` already covers only `data/interim/` and `.venv/`, so `data/test.csv` is committed by default.
- **`scripts/run_pipeline.py` bootstraps `sys.path`.** Running the driver as a plain script (`python scripts/run_pipeline.py`) does not put the project root on `sys.path` the way pytest's rootdir handling does, so `from src...` failed with `ModuleNotFoundError`. The driver now inserts the project root at `sys.path[0]` before any `src` import (with `# noqa: E402` on the deferred imports). The `test_pipeline_e2e.py` test runs the driver as a subprocess, so this fix is required for the phase RED target to go GREEN.

## Deviations from Plan

### Auto-fixed Issues

**1. [Rule 3 - Blocking] sys.path bootstrap in run_pipeline.py**
- **Found during:** Task 3 (end-to-end pipeline driver)
- **Issue:** The plan's `<action>` for Task 3 specified `from src.config import set_seed` etc. as the first lines of `run_pipeline.py`. Run as a standalone script (`python scripts/run_pipeline.py`, exactly how `tests/test_pipeline_e2e.py` invokes it via `subprocess`), Python does not add the project root to `sys.path` — only the `scripts/` directory — so every `src.*` import raised `ModuleNotFoundError: No module named 'src'`. pytest masks this because it puts the rootdir on `sys.path`; a bare script run does not. The driver could not complete its task without this fix.
- **Fix:** Added a 3-line bootstrap at the top of `run_pipeline.py` — `sys.path.insert(0, str(Path(__file__).resolve().parents[1]))` — before any `src` import, with `# noqa: E402` on the now-deferred `src` imports.
- **Files modified:** `scripts/run_pipeline.py`
- **Verification:** `.venv/bin/python scripts/run_pipeline.py` exits 0 and prints `pipeline complete`; `tests/test_pipeline_e2e.py` GREEN.
- **Committed in:** `238ccb9` (Task 3 commit)

---

**Total deviations:** 1 auto-fixed (1 blocking)
**Impact on plan:** The single auto-fix is a necessary correctness requirement for the driver to run standalone — the plan's import block as literally written cannot execute as a script. No scope creep; all plan artifacts delivered exactly as specified.

## TDD Gate Compliance

Tasks 1 and 2 carried `tdd="true"`. Both RED -> GREEN cycles are satisfied and verifiable in git log:

1. **Task 1 RED gate** — `2af82a1` `test(01-03): add failing predict-layer contract tests`. Confirmed failing before implementation (`ModuleNotFoundError: No module named 'src.predict'`).
2. **Task 1 GREEN gate** — `994c342` `feat(01-03): implement trivial last-value model and predict layer`. `pytest -q tests/test_predict.py` -> 3 passed.
3. **Task 2 RED gate** — `12570fb` `test(01-03): add failing submission writer + validator contract tests`. Confirmed failing before implementation (`ModuleNotFoundError: No module named 'src.submit'`).
4. **Task 2 GREEN gate** — `a62f5f6` `feat(01-03): implement submission writer and format validator`. `pytest -q tests/test_submit.py` -> 4 passed.
5. **REFACTOR** — none needed for either task; both implementations were clean on first pass.

Task 3 (`type="auto"`, no `tdd` flag) is verified by its automated `<verify>` check and the e2e test.

## Verification

- `.venv/bin/pytest -q tests/test_predict.py` -> **3 passed** (March rows, last-value equality, missing-Feb rejection).
- `.venv/bin/pytest -q tests/test_submit.py` -> **4 passed** (join alignment, validator pass, missing-header rejection, id-misalignment rejection).
- `.venv/bin/python scripts/run_pipeline.py` -> exit 0, prints `submission OK: 18657 rows, 330108 bytes` and `pipeline complete`.
- `.venv/bin/pytest -q tests/test_pipeline_e2e.py` -> **1 passed** — the deliberately-RED phase target is now GREEN.
- `.venv/bin/pytest -q tests/` -> **14 passed** — full suite GREEN (config, data-present, clean, predict, submit, e2e).
- `data/test.csv`: 18,658 lines, first line `new_id,rto`, 330,108 bytes (< 1,000,000), max `new_id` 21745 (non-contiguous ids confirmed — joined from template, not regenerated).

## Issues Encountered

None beyond the one auto-fixed blocking issue documented above.

## Known Stubs

- `src/features/build.py` — `build_features()` adds only a single `rto_lag1` column. This is an **intentional, plan-specified Phase-1 stub** (plan Task 1 `<action>` step 2; ARCHITECTURE.md Build Order: "Phase 1 = minimal build, 1-2 lags only"). It is NOT consumed by the Phase-1 trivial model and does not block the plan's goal — the submission is produced end to end without it. The full leak-safe feature layer (lags, rolling means, growth/trend, seasonality, geo/social features) is built in Phase 3, which replaces this module. The module docstring states this explicitly.

## User Setup Required

None for this plan. Post-phase manual verification (per 01-VALIDATION.md, SUB-04): the user uploads `data/test.csv` to Яндекс.Контест and confirms it is accepted — that upload is a manual user action outside this pipeline's runtime.

## Next Phase Readiness

- The thin vertical slice is closed: `python scripts/run_pipeline.py` produces a format-valid `data/test.csv` end to end, and the full pytest suite is GREEN.
- Phase 2 (honest time-based validation / CV) can now build `src/cv.py` and wire `metrics.mape()` into a validation loop against the canonical panel.
- The predict-layer contract `build_march_prediction(panel) -> DataFrame[new_id, rto]` and the `write_submission` / `validate_submission` format gate are stable and reused by every later phase.
- No blockers.

## Self-Check: PASSED

All 8 created files verified present on disk; all 5 task commits verified in git log.

---
*Phase: 01-eda*
*Completed: 2026-05-20*
