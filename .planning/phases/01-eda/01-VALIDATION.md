---
phase: 1
slug: eda
status: planned
nyquist_compliant: true
wave_0_complete: false
created: 2026-05-20
updated: 2026-05-20
---

# Phase 1 — Validation Strategy

> Per-phase validation contract for feedback sampling during execution.

---

## Test Infrastructure

| Property | Value |
|----------|-------|
| **Framework** | pytest 8.x (installed in `.venv/`, kept in `requirements-dev.txt`, NOT in the pinned `requirements.txt`) |
| **Config file** | none — Plan 01 Task 0 installs pytest and creates `tests/` |
| **Quick run command** | `.venv/bin/pytest -q tests/` |
| **Full suite command** | `.venv/bin/pytest tests/` |
| **Estimated runtime** | ~30 seconds |

---

## Sampling Rate

- **After every task commit:** Run `.venv/bin/pytest -q tests/` (or the task's specific test file)
- **After every plan wave:** Run `.venv/bin/pytest tests/`
- **Before `/gsd-verify-work`:** Full suite must be green
- **Max feedback latency:** 30 seconds

---

## Per-Task Verification Map

| Task ID | Plan | Wave | Requirement | Threat Ref | Secure Behavior | Test Type | Automated Command | File Exists | Status |
|---------|------|------|-------------|------------|-----------------|-----------|-------------------|-------------|--------|
| T0 venv+test scaffold | 01-01 | 1 | SETUP-01 | T-01-02 | N/A | smoke | `.venv/bin/python -c "import pandas,numpy,sklearn,lightgbm,catboost,xgboost,optuna"` | ❌ W0 creates | ⬜ pending |
| T1 src/ + config.py | 01-01 | 1 | SETUP-02, SETUP-03 | — | N/A | unit | `.venv/bin/pytest -q tests/test_config.py` | ❌ W0 creates | ⬜ pending |
| T2 copy raw data | 01-01 | 1 | SETUP-04 | T-01-01 | N/A | unit | `.venv/bin/pytest -q tests/test_data_present.py` | ❌ W0 creates | ⬜ pending |
| T1 loader + cleaner | 01-02 | 2 | DATA-01, DATA-02 | T-01-03 | balanced-panel assert inside `to_panel` | unit | `.venv/bin/pytest -q tests/test_clean.py` | ❌ W0 creates | ⬜ pending |
| T2 light EDA | 01-02 | 2 | DATA-03 | T-01-04 | N/A | smoke | `.venv/bin/python scripts/eda.py` (exit 0, 6 sections present) | ❌ W0 creates | ⬜ pending |
| T1 model + predict | 01-03 | 3 | SUB-01 | — | N/A | unit | `.venv/bin/pytest -q tests/test_predict.py` | ❌ W0 creates | ⬜ pending |
| T2 submit + validator | 01-03 | 3 | SUB-02, SUB-03 | T-01-05 | join-on-template + format validator | unit | `.venv/bin/pytest -q tests/test_submit.py` | ❌ W0 creates | ⬜ pending |
| T3 e2e driver | 01-03 | 3 | SUB-04 | T-01-05 | end-to-end format-valid `test.csv` | integration | `.venv/bin/python scripts/run_pipeline.py && .venv/bin/pytest -q tests/test_pipeline_e2e.py` | ❌ W0 creates | ⬜ pending |

*Status: ⬜ pending · ✅ green · ❌ red · ⚠️ flaky*

---

## Wave 0 Requirements

Wave 0 is **Plan 01 Task 0** — it installs the test framework and creates the full `tests/` scaffold before any production code is written:

- [ ] `pytest>=8` installed into `.venv/` (in `requirements-dev.txt`, NOT in the pinned `requirements.txt`)
- [ ] `tests/` directory + `tests/__init__.py` + `tests/conftest.py` with the session-scoped `panel` fixture (deferred import — goes live when Plan 02 lands `clean.py`)
- [ ] `tests/test_config.py` — SETUP-03 (SEED, paths, COLUMN_RENAME)
- [ ] `tests/test_data_present.py` — SETUP-04 (raw files copied)
- [ ] `tests/test_clean.py` — DATA-01, DATA-02 (created in Plan 02 Task 1, TDD-first)
- [ ] `tests/test_predict.py` — SUB-01 (created in Plan 03 Task 1, TDD-first)
- [ ] `tests/test_submit.py` — SUB-02, SUB-03 (created in Plan 03 Task 2, TDD-first)
- [ ] `tests/test_pipeline_e2e.py` — SUB-04; created RED in Plan 01 Task 0, goes GREEN in Plan 03 Task 3

> `tests/test_pipeline_e2e.py` is the phase-level RED target: it exists from the first task of the phase and stays failing until the vertical slice is closed. This guarantees the whole phase has a single end-to-end goal under continuous sampling.

---

## Manual-Only Verifications

| Behavior | Requirement | Why Manual | Test Instructions |
|----------|-------------|------------|-------------------|
| Загрузка `test.csv` в Яндекс.Контест | SUB-04 | Внешняя система — недоступна автоматизации | Пользователь загружает `data/test.csv` в Контест и проверяет, что файл принят |

---

## Validation Sign-Off

- [x] All tasks have `<automated>` verify or Wave 0 dependencies
- [x] Sampling continuity: no 3 consecutive tasks without automated verify
- [x] Wave 0 covers all MISSING references
- [x] No watch-mode flags
- [x] Feedback latency < 30s
- [x] `nyquist_compliant: true` set in frontmatter

**Approval:** planned — ready for `/gsd-execute-phase 1`
