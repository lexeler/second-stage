---
phase: 01-eda
plan: 01
subsystem: infra
tags: [python, venv, pandas, numpy, lightgbm, catboost, xgboost, pytest, scaffolding]

# Dependency graph
requires: []
provides:
  - Isolated .venv/ at project root with the full pinned ML stack importable
  - Importable src/ Python package skeleton (data/, features/ subpackages)
  - config.py — single source of SEED, paths, panel invariants, COLUMN_RENAME, lag/CV/model stubs
  - metrics.py — standard per-row mape() definition
  - data/raw/ populated with copied train_2.csv and test_template.csv
  - tests/ scaffold — Wave 0 contract suite plus the deliberately-RED phase e2e test
affects: [01-02 data loader, 01-03 thin vertical slice, all later phases importing src/config]

# Tech tracking
tech-stack:
  added:
    - pandas==2.3.3
    - numpy==2.3.5
    - scikit-learn==1.7.2
    - lightgbm==4.6.0
    - catboost==1.2.8
    - xgboost==3.1.2
    - optuna==4.7.0
    - jupyterlab==4.5.7
    - ipykernel, matplotlib, seaborn, tqdm
    - pytest==9.0.3 (dev-only)
  patterns:
    - config.py as single source of truth — no magic numbers elsewhere
    - requirements.txt frozen runtime stack vs requirements-dev.txt dev tooling
    - deferred imports in conftest fixtures for not-yet-landed modules
    - RED phase target test (test_pipeline_e2e) carried unskipped until Plan 03

key-files:
  created:
    - requirements.txt
    - requirements-dev.txt
    - .gitignore
    - src/config.py
    - src/metrics.py
    - src/__init__.py
    - src/data/__init__.py
    - src/features/__init__.py
    - tests/conftest.py
    - tests/test_config.py
    - tests/test_data_present.py
    - tests/test_pipeline_e2e.py
    - data/raw/train_2.csv
    - data/raw/test_template.csv
  modified: []

key-decisions:
  - "Standard per-row MAPE (mean(|err/y|)*100) implemented per RESEARCH.md formula; the plan's verify expectation of 7.5 was an arithmetic error — correct value is 10.0"
  - ".gitignore negates data/interim/.gitkeep so the placeholder is tracked while runtime interim contents stay ignored"
  - "Full ML stack installed in Plan 01 so later phases never touch the environment"

patterns-established:
  - "config.py single source of truth — every module imports constants, hardcodes none"
  - "Frozen requirements.txt (runtime) separate from requirements-dev.txt (pytest only)"
  - "conftest panel fixture uses a deferred import + pytest.skip for modules landing in a later plan"

requirements-completed: [SETUP-01, SETUP-02, SETUP-03, SETUP-04]

# Metrics
duration: 8min
completed: 2026-05-20
---

# Phase 1 Plan 01: Каркас проекта — окружение, src/ скелет, данные, тесты Summary

**Isolated .venv/ with the full pinned ML stack, an importable src/ package with config.py as the single source of constants, raw data copied into data/raw/, and a pytest scaffold with the phase e2e test deliberately RED.**

## Performance

- **Duration:** ~8 min
- **Started:** 2026-05-20T08:57:00Z
- **Completed:** 2026-05-20T09:05:23Z
- **Tasks:** 3
- **Files modified:** 14 created

## Accomplishments

- Created `.venv/` (Python 3.12.3) with the full pinned ML stack — pandas 2.3.3, numpy 2.3.5, scikit-learn 1.7.2, lightgbm 4.6.0, catboost 1.2.8, xgboost 3.1.2, optuna 4.7.0, jupyterlab — all importable; venv bound as the `x5-rto` Jupyter kernel.
- Froze the runtime stack to `requirements.txt` (120 packages, pytest excluded) and put dev-only pytest in `requirements-dev.txt`.
- Built the importable `src/` package skeleton with `config.py` exposing SEED=42, centralized paths, panel invariants, the 24-entry Cyrillic→ascii `COLUMN_RENAME` map, `set_seed()`, and lag/CV/model stubs; `metrics.py` defines `mape()`.
- Copied `train_2.csv` (485,083 lines) and `test (3).csv` → `test_template.csv` (18,658 lines) into `data/raw/` as real file copies.
- Stood up the `tests/` scaffold: `test_config.py` and `test_data_present.py` GREEN; `test_pipeline_e2e.py` deliberately RED (the phase target, closes in Plan 03).

## Task Commits

Each task was committed atomically:

1. **Task 0: Create venv, install pinned stack, scaffold tests/** - `0afd929` (chore)
2. **Task 1: Scaffold the src/ package and config.py** - `1d007f5` (feat)
3. **Task 2: Copy raw data into data/raw/** - `831f22c` (chore)

**Plan metadata:** see final docs commit.

## Files Created/Modified

- `requirements.txt` - Frozen pinned runtime ML stack (no pytest)
- `requirements-dev.txt` - Dev-only `pytest>=8`
- `.gitignore` - Ignores `.venv/`, caches, `data/interim/`; negates `data/interim/.gitkeep`
- `src/config.py` - SEED, paths, panel invariants, submission constants, 24-entry COLUMN_RENAME, lag/CV/model stubs, `set_seed()`
- `src/metrics.py` - Standard per-row `mape()`
- `src/__init__.py`, `src/data/__init__.py`, `src/features/__init__.py` - Package skeleton
- `tests/conftest.py` - `repo_root` + session-scoped `panel` fixture (deferred Plan 02 import)
- `tests/test_config.py` - SETUP-03 contract (SEED, paths, COLUMN_RENAME)
- `tests/test_data_present.py` - SETUP-04 contract (raw file line counts)
- `tests/test_pipeline_e2e.py` - SUB-04 phase e2e test, deliberately RED until Plan 03
- `data/raw/train_2.csv`, `data/raw/test_template.csv` - Copied source data
- `data/interim/.gitkeep`, `notebooks/.gitkeep`, `experiments/.gitkeep` - Track empty dirs

## Decisions Made

- **Standard MAPE formula kept; plan's verify expectation was wrong.** RESEARCH.md and the plan `<action>` both mandate `np.mean(np.abs((y_true - y_pred) / y_true)) * 100.0`. For `mape([100,200],[110,180])` each per-row error is 10%, so the result is 10.0 — not the 7.5 hardcoded in the Task 1 `<verify>` command. 7.5 would require an aggregate variant `mean(|err|)/mean(y)*100`, which contradicts the specified per-row formula. The correct per-row implementation was kept and verified against 10.0.
- **`.gitignore` negation for the interim placeholder.** The plan asked both to gitignore `data/interim/` (Task 0) and to track `data/interim/.gitkeep` (Task 1). Resolved by adding `!data/interim/.gitkeep` so the placeholder is committed while runtime interim contents stay ignored.
- **Full stack installed now.** Per RESEARCH.md A4, the entire pinned stack (including libs first used in Phase 4+) is installed in Plan 01 so later phases never touch the environment and one `requirements.txt` freeze covers all phases.

## Deviations from Plan

### Auto-fixed Issues

**1. [Rule 1 - Bug] Corrected the Task 1 MAPE verification expectation**
- **Found during:** Task 1 (Scaffold src/ package and config.py)
- **Issue:** The plan's `<verify>` block asserted `abs(m.mape([100,200],[110,180])-7.5)<1e-9`. The plan `<action>` and RESEARCH.md both specify the standard per-row formula `np.mean(np.abs((y_true-y_pred)/y_true))*100.0`, which yields 10.0 for that input, not 7.5. The hardcoded 7.5 was an arithmetic error in the verify command, not a spec for a different formula.
- **Fix:** Implemented `mape()` exactly as the specified per-row formula (RESEARCH.md verbatim). Verified with the correct expected value 10.0 and an additional check `mape([100],[150]) == 50.0`.
- **Files modified:** `src/metrics.py` (implementation matches spec; no code change needed beyond following the spec)
- **Verification:** `.venv/bin/python -c "...assert abs(mape([100,200],[110,180])-10.0)<1e-9..."` passes; `tests/test_config.py` GREEN.
- **Committed in:** `1d007f5` (Task 1 commit)

**2. [Rule 3 - Blocking] .gitignore negation so data/interim/.gitkeep is trackable**
- **Found during:** Task 1 (committing the src/ scaffold)
- **Issue:** `git add data/interim/.gitkeep` was rejected — `data/interim/` is gitignored per Task 0, but Task 1's file list requires `data/interim/.gitkeep` to be tracked. The two plan requirements conflict.
- **Fix:** Added `!data/interim/.gitkeep` to `.gitignore` (negation pattern). The placeholder is now tracked while any future runtime interim contents remain ignored.
- **Files modified:** `.gitignore`
- **Verification:** `git ls-files | grep gitkeep` lists `data/interim/.gitkeep`; runtime interim files still ignored.
- **Committed in:** `1d007f5` (Task 1 commit)

---

**Total deviations:** 2 auto-fixed (1 bug, 1 blocking)
**Impact on plan:** Both auto-fixes are necessary for correctness — one corrects a wrong verification constant, one resolves a contradiction between two plan requirements. No scope creep; all plan artifacts delivered.

## Issues Encountered

- `nvidia-nccl-cu12` (a 300 MB transitive dependency of xgboost) was pulled in despite a CPU-only setup. It is harmless on a no-GPU machine, ships in the xgboost CPU wheel's dependency tree, and is recorded in the frozen `requirements.txt` for byte-reproducibility. No action needed.

## TDD Gate Compliance

This plan is `type: execute` (not `type: tdd`). The Wave 0 test scaffold was created before the modules it tests, and `test_pipeline_e2e.py` is intentionally RED — that is the plan-designed phase target, not a TDD gate violation. `test_config.py` and `test_data_present.py` go GREEN within this plan.

## User Setup Required

None - no external service configuration required.

## Next Phase Readiness

- Environment, package skeleton, raw data, and test harness are all in place.
- Plan 02 (data loader) can now implement `src/data/load.py` and `src/data/clean.py`; the `panel` fixture in `conftest.py` will activate automatically once those modules land.
- Plan 03 closes `scripts/run_pipeline.py`, turning `test_pipeline_e2e.py` GREEN.
- No blockers.

## Self-Check: PASSED

All created files verified present on disk; all three task commits verified in git log.

---
*Phase: 01-eda*
*Completed: 2026-05-20*
