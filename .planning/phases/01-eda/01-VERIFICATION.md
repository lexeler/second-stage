---
phase: 01-eda
verified: 2026-05-20T00:00:00Z
status: human_needed
score: 14/14 must-haves verified
overrides_applied: 0
human_verification:
  - test: "Upload data/test.csv to Яндекс.Контест"
    expected: "The contest accepts the file as a format-valid submission and returns a public-leaderboard MAPE score"
    why_human: "External system (Яндекс.Контест) — outside the pipeline's runtime; per 01-VALIDATION.md Manual-Only Verifications, SUB-04 acceptance can only be confirmed by uploading the file"
---

# Phase 1: Каркас проекта, EDA и тонкий вертикальный срез — Verification Report

**Phase Goal:** Получить первый валидный, форматно-проверенный `test.csv` через сквозной тонкий срез — на модульном каркасе `src/`, который расширяют все последующие фазы.
**Verified:** 2026-05-20
**Status:** human_needed
**Re-verification:** No — initial verification

## Goal Achievement

### Observable Truths

Truths merged from ROADMAP Success Criteria (5) and PLAN frontmatter must_haves (13 unique truths across 3 plans). Deduplicated to the table below.

| #  | Truth | Status | Evidence |
| -- | ----- | ------ | -------- |
| 1  | Pipeline produces `test.csv` with exactly 18,657 data rows + `new_id,rto` header (18,658 lines), < 1 MB; format validator passes (SC1) | ✓ VERIFIED | `run_pipeline.py` ran clean; `data/test.csv` = 18,658 lines, 330,108 bytes, header line `new_id,rto`, 18,657 data rows. `validate_submission` printed `submission OK: 18657 rows, 330108 bytes` |
| 2  | `test.csv` built by left-joining trivial last-value prediction onto template on `new_id` with `validate="one_to_one"` + no-NaN assert (SC2) | ✓ VERIFIED | `src/submit.py:66` `template.merge(pred, on="new_id", how="left", validate="one_to_one")`; line 67 `assert out["rto"].notna().all()`; lines 60-65 also add a symmetric id-set check |
| 3  | Loader yields canonical tidy long-format panel: ascii names, parsed `month` Period, coerced dtypes (SC3, DATA-01) | ✓ VERIFIED | `to_panel(load_raw_train())` → 485,082 rows, all-ascii columns, `month` dtype `period`, `rto` dtype kind `f`; `clean.py` declares explicit INT/FLOAT/CATEGORICAL groups |
| 4  | Balanced-panel invariant asserted: 18,657 stores × 26 months = 485,082 rows, no null target (SC3, DATA-02) | ✓ VERIFIED | `assert_balanced_panel` in `clean.py:64-88` checks all 7 conditions; called inside `to_panel`; live run confirms 485,082 / 18,657 / 26 |
| 5  | EDA shows RTO distribution, categorical cardinalities, network monthly trend, missing-value audit; static features inventoried (SC4, DATA-03) | ✓ VERIFIED | `scripts/eda.py` ran exit 0; all 6 section tokens present (`PANEL SHAPE`, `RTO DISTRIBUTION`, `CARDINALITY`, `MONTHLY TREND`, `MISSING`, `VARYING`); `experiments/eda_report.txt` non-empty |
| 6  | `config.py` exposes single `SEED` and centralized paths/params; pinned-version venv installed (SC5) | ✓ VERIFIED | `SEED=42` (int); `RAW_DIR`/`TRAIN_CSV`/`TEMPLATE_CSV`/`SUBMISSION_CSV` are `Path`; `LAGS`/`CV_N_FOLDS`/`MODEL_PARAMS` stubs present; `.venv/` imports pandas 2.3.3, numpy 2.3.5, sklearn, lightgbm, catboost, xgboost, optuna |
| 7  | `.venv/` exists with the full pinned ML stack importable | ✓ VERIFIED | `.venv/bin/python -c "import pandas,numpy,sklearn,lightgbm,catboost,xgboost,optuna"` → `stack OK 2.3.3 2.3.5` |
| 8  | `src/` is an importable package skeleton with config and empty-tree layout | ✓ VERIFIED | `src/__init__.py`, `src/data/__init__.py`, `src/features/__init__.py` exist; all `src.*` imports succeed |
| 9  | `config.py` exposes SEED, paths, 24-entry Cyrillic→ascii rename map, set_seed(), lag/CV/model stubs | ✓ VERIFIED | `len(COLUMN_RENAME)==24`, `COLUMN_RENAME["new_id"]=="new_id"`, `COLUMN_RENAME["РТО"]=="rto"`, `set_seed` callable |
| 10 | Raw source files copied into `data/raw/` (real files, not symlinks) | ✓ VERIFIED | `train_2.csv` 485,083 lines, `test_template.csv` 18,658 lines (header `new_id,rto`); `test -L` → real copy |
| 11 | `pytest` installed and `tests/` exists with Wave 0 contract scaffold | ✓ VERIFIED | 7 test files in `tests/`; `requirements-dev.txt` = `pytest>=8`; `requirements.txt` has no pytest |
| 12 | Trivial last-value model produces March-2025 prediction for all 18,657 stores | ✓ VERIFIED | `build_march_prediction` → 18,657 rows, cols `[new_id, rto]`, all positive, no NaN |
| 13 | Format validator asserts header `new_id,rto`, exactly 18,657 rows, no NaN, < 1 MB | ✓ VERIFIED | `validate_submission` in `submit.py:77-110` asserts columns, row count, no-NaN, positivity, uniqueness, size, first physical header line |
| 14 | Running `python scripts/run_pipeline.py` produces a format-valid `data/test.csv` end-to-end | ✓ VERIFIED | Fresh run exited 0, printed `pipeline complete`; e2e test `test_pipeline_e2e.py` GREEN |

**Score:** 14/14 truths verified

### Required Artifacts

| Artifact | Expected | Status | Details |
| -------- | -------- | ------ | ------- |
| `src/config.py` | SEED, paths, COLUMN_RENAME, set_seed, stubs | ✓ VERIFIED | 116 lines; SEED=42, 24-entry rename, set_seed(), LAGS/CV/MODEL stubs |
| `src/metrics.py` | `mape()` definition | ✓ VERIFIED | `def mape` present; standard per-row formula |
| `requirements.txt` | pinned runtime stack, no pytest | ✓ VERIFIED | `pandas==2.3.3` present; no pytest line |
| `data/raw/train_2.csv` | 485,083 lines | ✓ VERIFIED | 485,083 lines, real copy |
| `data/raw/test_template.csv` | 18,658 lines | ✓ VERIFIED | 18,658 lines, header `new_id,rto` |
| `tests/conftest.py` | session panel fixture | ✓ VERIFIED | fixture live; suite runs against it |
| `tests/test_pipeline_e2e.py` | phase e2e test | ✓ VERIFIED | now GREEN; 18,658-line + header + size asserts |
| `src/data/load.py` | raw CSV readers | ✓ VERIFIED | `load_raw_train`, `load_template` |
| `src/data/clean.py` | to_panel + assert_balanced_panel | ✓ VERIFIED | 128 lines; both functions present and wired |
| `scripts/eda.py` | light EDA report | ✓ VERIFIED | 6-section report, runs exit 0 |
| `tests/test_clean.py` | panel contract tests | ✓ VERIFIED | `test_balanced_panel` present |
| `src/model.py` | predict_last_value() | ✓ VERIFIED | trivial last-value model with Pitfall-6 guard |
| `src/predict.py` | March-2025 prediction entry point | ✓ VERIFIED | `build_march_prediction` delegates to model |
| `src/submit.py` | write_submission + validate_submission | ✓ VERIFIED | 110 lines; join-on-template + format gate |
| `scripts/run_pipeline.py` | end-to-end driver | ✓ VERIFIED | thin driver, `run_pipeline()` defined |
| `data/test.csv` | 18,658-line submission | ✓ VERIFIED | 18,658 lines, 330,108 bytes |
| `tests/test_submit.py` | join + validator tests | ✓ VERIFIED | `test_validate_submission` present |
| `src/features/build.py` | lag-1 stub | ✓ VERIFIED (intentional stub) | Phase-1 stub by design (ARCHITECTURE.md Build Order); not consumed by trivial model; full layer in Phase 3 |

### Key Link Verification

| From | To | Via | Status | Details |
| ---- | -- | --- | ------ | ------- |
| every src/ module | src/config.py | import — single source of constants | ✓ WIRED | `clean.py`, `load.py`, `model.py`, `submit.py`, `eda.py`, `run_pipeline.py` all `from src.config import ...` |
| tests/conftest.py | src.data.clean.to_panel | panel fixture | ✓ WIRED | fixture import live; 14 tests run against it |
| src/data/clean.py | src/config.py | imports COLUMN_RENAME, N_STORES, N_MONTHS, N_ROWS | ✓ WIRED | `clean.py:12-20` imports all named constants |
| scripts/eda.py | src.data.clean.to_panel | reads tidy panel | ✓ WIRED | `eda.py:107` `to_panel(load_raw_train())` |
| src/submit.py | data/raw/test_template.csv | merge on new_id, validate=one_to_one | ✓ WIRED | `submit.py:66` merge with `validate="one_to_one"` |
| scripts/run_pipeline.py | src.submit.write_submission | driver calls submit last | ✓ WIRED | `run_pipeline.py:33` `write_submission(pred)` |
| src/predict.py | src.model.predict_last_value | predict step invokes trivial model | ✓ WIRED | `predict.py:12,28` imports and calls `predict_last_value` |

### Data-Flow Trace (Level 4)

| Artifact | Data Variable | Source | Produces Real Data | Status |
| -------- | ------------- | ------ | ------------------ | ------ |
| `data/test.csv` | `rto` column | `predict_last_value` reading panel Feb-2025 РТО, joined onto real template | Yes — 18,657 real positive values, e.g. last row `21745,199639668.73` | ✓ FLOWING |
| panel (`to_panel`) | all 25 columns | `load_raw_train` reading 86 MB `train_2.csv` | Yes — 485,082 real rows, balanced-panel assert passes | ✓ FLOWING |
| `experiments/eda_report.txt` | report text | `build_report` over the live panel | Yes — non-empty 6-section report from real aggregates | ✓ FLOWING |

### Behavioral Spot-Checks

| Behavior | Command | Result | Status |
| -------- | ------- | ------ | ------ |
| Full test suite green | `.venv/bin/pytest -q tests/` | `14 passed in 5.37s` | ✓ PASS |
| ML stack importable | `.venv/bin/python -c "import pandas,numpy,...optuna"` | `stack OK 2.3.3 2.3.5` | ✓ PASS |
| End-to-end pipeline | `.venv/bin/python scripts/run_pipeline.py` | exit 0, `submission OK: 18657 rows, 330108 bytes` | ✓ PASS |
| EDA script | `.venv/bin/python scripts/eda.py` | exit 0, all 6 section tokens present | ✓ PASS |
| Submission shape | data-row count of `data/test.csv` | 18,657 data rows + header = 18,658 lines | ✓ PASS |

### Requirements Coverage

All 11 declared requirement IDs cross-referenced against REQUIREMENTS.md. All appear in PLAN frontmatter `requirements:` fields and all map to Phase 1 in the REQUIREMENTS.md traceability table — no orphans.

| Requirement | Source Plan | Description | Status | Evidence |
| ----------- | ----------- | ----------- | ------ | -------- |
| SETUP-01 | 01-01 | Isolated venv with pinned versions | ✓ SATISFIED | `.venv/` imports full pinned stack |
| SETUP-02 | 01-01 | Modular `src/` skeleton | ✓ SATISFIED | `src/` importable package with data/features subpackages |
| SETUP-03 | 01-01 | `config.py` single SEED + centralized paths/params | ✓ SATISFIED | `config.py` verified: SEED, paths, LAGS/CV/MODEL stubs |
| SETUP-04 | 01-01 | Source data copied into `data/` | ✓ SATISFIED | `data/raw/` has both real-copy CSVs with correct line counts |
| DATA-01 | 01-02 | Loader yields canonical tidy panel | ✓ SATISFIED | `to_panel` → ascii names, `month` Period, coerced dtypes |
| DATA-02 | 01-02 | Balanced-panel invariant asserted | ✓ SATISFIED | `assert_balanced_panel` runs inside `to_panel` |
| DATA-03 | 01-02 | EDA: distribution, cardinality, trend, missing audit | ✓ SATISFIED | `scripts/eda.py` 6-section report runs clean |
| SUB-01 | 01-03 | `predict.py` builds March-2025 row per store | ✓ SATISFIED | `build_march_prediction` → 18,657 rows |
| SUB-02 | 01-03 | `submit.py` writes `test.csv` joined onto template | ✓ SATISFIED | join-on-template, one-to-one validated |
| SUB-03 | 01-03 | Submission format validator | ✓ SATISFIED | `validate_submission` asserts 18,657 rows, 2 cols, < 1 MB |
| SUB-04 | 01-03 | First end-to-end submission via thin slice | ✓ SATISFIED (pending external upload) | `run_pipeline.py` produces valid `test.csv`; contest-acceptance is the human item below |

### Anti-Patterns Found

| File | Line | Pattern | Severity | Impact |
| ---- | ---- | ------- | -------- | ------ |
| `src/config.py` | 101 | `MODEL_PARAMS = {}` | ℹ️ Info | Intentional, documented stub consumed from Phase 4 — not a phase-1 deliverable |
| `src/features/build.py` | — | single-column `rto_lag1` build | ℹ️ Info | Intentional Phase-1 stub per ARCHITECTURE.md Build Order; not consumed by the trivial model; full feature layer is Phase 3 |

No blocker or warning anti-patterns. All `=[]`/`={}` matches are documented forward-looking stubs, not hollow rendering paths.

### Human Verification Required

#### 1. Upload data/test.csv to Яндекс.Контест

**Test:** Upload `data/test.csv` to the Яндекс.Контест competition submission form.
**Expected:** The contest accepts the file as format-valid and returns a public-leaderboard MAPE score.
**Why human:** Яндекс.Контест is an external system outside the pipeline's runtime. Per `01-VALIDATION.md` Manual-Only Verifications, SUB-04 acceptance can only be confirmed by a human performing the upload. The pipeline produces a locally format-valid file (header, row count, size, no-NaN, positivity all asserted) — only the contest's own acceptance is unverifiable here.

### Gaps Summary

No gaps. All 14 observable truths are verified against the codebase with real data flowing end-to-end. The full pytest suite (14 tests) is green, the pipeline runs clean and produces a format-valid `data/test.csv` (18,658 lines, `new_id,rto` header, 330,108 bytes < 1 MB), the canonical tidy panel passes the balanced-panel assertion (485,082 rows / 18,657 stores / 26 months), and EDA produces the 6-section report. All 11 declared requirement IDs are satisfied and traceable.

The ROADMAP Success Criterion 1 wording ambiguity ("без заголовка") was correctly handled — the success criterion itself documents the correction, and the codebase produces a file WITH the `new_id,rto` header, matching the corrected contract and the organizers' template.

Status is `human_needed` rather than `passed` solely because SUB-04 has a documented external-upload acceptance step that cannot be verified programmatically. All automated verification has passed.

---

_Verified: 2026-05-20_
_Verifier: Claude (gsd-verifier)_
