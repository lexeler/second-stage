# Walking Skeleton — X5 Hackathon: Прогноз РТО магазинов

**Phase:** 1
**Generated:** 2026-05-20

## Capability Proven End-to-End

> One sentence: the smallest user-visible capability that exercises the full stack.

Running `python scripts/run_pipeline.py` reads `data/raw/train_2.csv`, applies the trivial last-value model (March 2025 РТО = each store's February 2025 РТО), and writes a format-valid `data/test.csv` (header `new_id,rto`, exactly 18,657 data rows, < 1 MB) that a user can upload to Яндекс.Контест.

This proves the full data → clean → model → submit pipeline path end to end before any real modeling effort is spent.

## Architectural Decisions

| Decision | Choice | Rationale |
|---|---|---|
| Runtime | Python 3.12 (`python3.12 3.12.3` verified on this machine) | Matches organizers' env; all GBM wheels available |
| Environment | Isolated `.venv/` at project root, `pip` with pinned versions, frozen to `requirements.txt` | CONTEXT.md locked decision; zero-friction reproducibility for Task B |
| Data layer | pandas 2.3.x — one canonical tidy long-format panel DataFrame, one row per `(new_id, month)` | ARCHITECTURE.md Pattern 1; `groupby().shift()/rolling()` is the panel-feature toolkit later phases need |
| Code organization | Modular `src/` package — `.py` modules are the single source of truth; `notebooks/` holds zero logic | ARCHITECTURE.md; the Task B notebook (Phase 6) is a *generated* assembly of `src/` modules |
| Config | Single `src/config.py` — `SEED`, all paths, lag lists, CV/model param stubs; no magic numbers anywhere else | ARCHITECTURE.md Anti-Pattern 5; reproducibility requires one source of truth |
| Submission strategy | Build `test.csv` by left-joining predictions onto a fresh read of the `test (3).csv` template on `new_id` (`validate="one_to_one"`, no-NaN assert) | RESEARCH.md Pattern 2 — `new_id` space is non-contiguous (0…21745 with gaps); never regenerate ids |
| Test framework | pytest 8.x in `requirements-dev.txt` (NOT in the pinned `requirements.txt` for Task B) | RESEARCH.md Validation Architecture; dev-only convenience must not pollute the reproducible env |
| Directory layout | `data/{raw,interim}/`, `src/{data,features}/`, `scripts/`, `tests/`, `notebooks/`, `experiments/` | ARCHITECTURE.md Recommended Project Structure |

## Stack Touched in Phase 1

- [x] Project scaffold — `.venv/`, `src/` package with `__init__.py` files, `config.py`, `.gitignore`, pinned `requirements.txt`
- [x] "Routing" (pipeline entry point) — `scripts/run_pipeline.py` drives `load → clean → predict → submit` end to end
- [x] Data layer — one real read (`train_2.csv` 485,082 rows → tidy panel) AND one real write (`data/test.csv`)
- [x] "UI" (user-facing artifact) — `data/test.csv`, a format-validated submission file the user uploads to Яндекс.Контест
- [x] Local full-stack run command — `python scripts/run_pipeline.py` exercises the entire pipeline

## Out of Scope (Deferred to Later Slices)

> Anything that is *not* in the skeleton. Be explicit — this prevents future phases from re-litigating Phase 1's minimalism.

- Honest time-based cross-validation (`cv.py`, OOF predictions, per-fold MAPE) — Phase 2
- Real feature engineering (lags 1/2/3/6/12/13, rolling stats, growth ratios, calendar, static, aggregate features) — Phase 3. Phase 1 ships only a thin `features/build.py` (lag-1 stub) — used by EDA/inspection, NOT consumed by the trivial model.
- Gradient-boosting models (CatBoost, LightGBM, XGBoost), target transforms, hyperparameter tuning, ensembling — Phases 4–5
- The reproducible `submission.ipynb` notebook and `assemble_notebook.py` — Phase 6
- `experiments/runs.csv` experiment logging — Phase 2
- Heavy EDA visualizations — explicitly excluded by CONTEXT.md (light, print-first EDA only)

## Subsequent Slice Plan

Each later phase adds one vertical slice on top of this skeleton without altering its architectural decisions:

- **Phase 2:** Honest expanding-window time-based CV with a 1-month gap; trusted local MAPE estimate; `experiments/runs.csv` — still ships a valid `test.csv`.
- **Phase 3:** Full leak-safe feature layer (lags, rolling stats, growth, calendar, static, aggregates) — measurably lower CV-MAPE.
- **Phase 4:** CatBoost with MAPE-aligned target transform — first model that confidently beats the ≈9.7% baseline.
- **Phase 5:** Optuna tuning, LightGBM/XGBoost, weighted blend, bias correction and clipping.
- **Phase 6:** Mechanical assembly of `src/` modules into a byte-reproducible `submission.ipynb` for Task B.
