# Project Research Summary

**Project:** X5 Hackathon — Прогноз РТО магазинов (HSE × X5 «Градиент роста», final stage)
**Domain:** Tabular time-series regression — single-month retail-turnover forecast on a balanced monthly panel, MAPE-scored ML competition
**Researched:** 2026-05-20
**Confidence:** HIGH

## Executive Summary

This is a 10-day solo ML competition project: forecast March 2025 retail turnover (РТО) for 18,657 «Пятёрочка» stores from a balanced 26-month panel (485,082 rows × 24 columns), scored by MAPE on a partial public leaderboard with the final score on all stores. The deliverable is two artifacts — a `test.csv` submission (Task A) and a reproducible Jupyter notebook (Task B). Experts solve this class of problem with **gradient boosting on a long-format panel**: lag and rolling-window features of the target, time-based cross-validation, and a MAPE-aligned target transform. Deep learning and per-series ARIMA are explicitly the wrong tools at this scale — a single global GBM on the pooled panel with cross-sectional store features wins.

The recommended approach is opinionated and convergent across all four research files. Build a **modular `src/` codebase** (config / data / features / cv / model / submit) that produces a valid submission after the very first thin vertical slice, then deepen. Use **CatBoost as the primary model** (best native handling of the 67-value region and other high-cardinality categoricals), **LightGBM for fast iteration and a second blend member**, **Optuna for tuning**, all pinned to the organizers' sample-solution versions (pandas 2.3, numpy 2.3, lightgbm 4.6, catboost 1.2.8, xgboost 3.1.2) — explicitly *not* the latest PyPI releases, to dodge the pandas 3.0 string-dtype reproducibility trap. The Task B notebook is *generated* from the modules by a build script, never hand-authored cell by cell.

The dominant risks are not technical capacity — the dataset trains in seconds on the available 20-core / 31 GB machine — but **self-deception and disqualification**. Five intertwined traps must be designed out from the start: (1) the four monthly-varying columns (promo, items/receipt, cancellations, working hours) do **not exist** for March 2025, so they must be consumed only as lags, never as raw same-month features; (2) random K-fold CV leaks the future and produces meaningless optimistic scores — only expanding-window time-based CV is trustworthy; (3) the public leaderboard is partial and must never be the optimization target; (4) tree models cannot extrapolate a trend, so the target must be framed as a growth ratio (or log), which is also what aligns the loss with MAPE; (5) the notebook must reproduce a byte-identical submission, so a single `SEED` and disciplined submission-code retention start in the baseline phase, not at the end.

## Key Findings

### Recommended Stack

The stack is small, mature, and deliberately pinned to the organizers' sample-solution environment for reproducibility (Task B prize verification). All work is in-memory pandas/numpy — Polars, GPU, AutoML, and deep learning are explicitly rejected as unnecessary complexity for 485k rows. See `STACK.md` for full version table and the pandas 3.0 trap rationale.

**Core technologies:**
- **CatBoost 1.2.8**: primary gradient-boosting regressor — best-in-class native categorical handling (ordered target statistics) for region (67 values), settlement, площадь, открытие; leak-resistant by construction; strong robust defaults.
- **LightGBM 4.6**: fast-iteration primary + second blend member — leaf-wise growth gives the quickest tune cycles; native `categorical_feature`; `deterministic=True` for reproducibility.
- **XGBoost 3.1.2**: third ensemble member only — included for blend diversity, not as a primary.
- **pandas 2.3 / numpy 2.3**: data loading, panel reshaping, `groupby().shift()/rolling()` lag features — pinned to 2.3 (not 3.0) to match reviewers' env and avoid the PyArrow string-dtype default.
- **scikit-learn 1.7**: CV scaffolding, metrics, a fast `HistGradientBoosting`/`Ridge` sanity baseline.
- **Optuna 4.7**: hyperparameter tuning (TPE sampler, fixed seed) — used only after a working submission exists.
- **JupyterLab + nbformat**: the Task B notebook is the deliverable; it is *generated* from `src/` modules.

### Expected Features

"Features" here spans both ML feature-engineering techniques and solution capabilities (validation, target transform, ensembling). The single defining constraint: the four monthly-varying columns are absent for March 2025 — every feature must be computable from history ≤ Feb 2025 plus static store attributes. See `FEATURES.md` for the full prioritization matrix and dedicated unknown-feature strategy.

**Must have (table stakes — without these the solution barely matches the ≈9.7% baseline):**
- РТО lag features (lag-1, 2, 3, 6, 12, 13) — the dominant predictors.
- Rolling-window РТО stats (mean/std/min/max over 3/6/12 months, leak-free closed window).
- YoY and MoM growth ratios — scale-normalized, the baseline's core idea.
- Static store features passed through directly (region, population, traffic, POIs) — free, fully-known signal.
- Per-store historical РТО mean/median — the store-identity signal.
- Native categorical handling for region/settlement (CatBoost `cat_features`) — leak-free high-cardinality encoding.
- Lags/rollings of the four monthly-varying columns, with raw same-month columns dropped — solves the unknown-future problem.
- Honest time-based last-month validation (volatile columns dropped for the validation month too).
- MAPE-aligned target handling (log-transform or ratio target).
- Reproducible pipeline (fixed seed, deterministic features, `pip list`) — from day one.

**Should have (competitive differentiators — where margin over the baseline is won):**
- Predicting the growth ratio (`РТО / РТО_lag1`) rather than absolute РТО — also fixes tree extrapolation.
- Trend/slope features per store (6- and 12-month).
- Multi-model blend (CatBoost + LightGBM + XGBoost weighted average).
- Hyperparameter tuning (Optuna, early stopping on MAPE).
- Store-segment/region-level aggregate growth features.
- Calendar features (days-in-month — March has 31 vs Feb 28 — store age).

**Defer (v2+ — only if time remains in the 10 days):**
- Stacking meta-model on OOF predictions — small gain, overfit risk on one holdout month.
- Two-stage forecasting of the volatile columns themselves — high effort, lag approach already captures most value.
- Custom MAPE gradient/hessian objective — numerically unstable; log/ratio target is the safer route.

### Architecture Approach

This is a single-shot batch forecasting pipeline — no service, no API, no users. "Architecture" means a modular `src/` codebase where the `.py` modules are the source of truth and the Task B notebook is a *generated assembly* of them. Raw data is read-only; a single tidy long-format panel DataFrame (one row per store × month, ascii column names) is the canonical data contract that every downstream component consumes. The bottleneck is developer iteration speed and overfitting, not machine resources. See `ARCHITECTURE.md` for the layer diagram, project structure, and build order.

**Major components:**
1. **Config layer** (`config.py`) — single source of `SEED`, paths, lag lists, CV fold definition, model params, feature list; imported by everything, hardcodes nothing.
2. **Data layer** (`load.py`, `clean.py`) — read CSV, rename Cyrillic→ascii, parse dates, enforce dtypes, assert the balanced-panel invariant; emits the one canonical tidy panel.
3. **Feature layer** (`features/` split by family: lags, rolling, calendar, static) — `build_features(df) → (X, y, feature_cols)`, all time-derived features `shift`-guarded.
4. **Validation + model layer** (`cv.py`, `model.py`) — expanding-window time-based splits with a 1-month gap; train/score GBMs, collect OOF predictions and per-fold MAPE, refit on all data.
5. **Submission layer** (`predict.py`, `submit.py`) — build the March-2025 feature row per store, write and format-validate `test.csv`.
6. **Notebook assembler** (`assemble_notebook.py`) — inlines module sources into ordered cells, prepends `pip list` + `set_seed()`, appends the driver → the self-contained Task B notebook.

### Critical Pitfalls

`PITFALLS.md` catalogues 10 failure modes mapped to phases. The top five that most realistically wreck this submission:

1. **Train/inference feature mismatch on the monthly-varying columns** — promo, items/receipt, cancellations, working hours do not exist for March 2025. Avoid by consuming them *only* as lags/rollings, dropping the raw same-month columns, and dropping them for the validation month too so CV mirrors inference.
2. **Improper cross-validation** — random K-fold leaks the future and same-store rows across folds, producing meaningless optimistic MAPE. Avoid with expanding-window time-based splits: train on months ≤ T-1, validate on the single month T, multiple recent folds, average MAPE with variance.
3. **Tree extrapolation failure + distribution shift** — GBMs cannot predict beyond the training range, so naive absolute-level models cap trending stores and lose to the growth-rate baseline. Avoid by predicting a growth ratio/residual and adding YoY + month-of-year features; validate on late months.
4. **Optimizing RMSE when the metric is MAPE** — default L2 objectives over-serve the 656M stores and ignore small ones (550× РТО spread). Avoid by training on `log(РТО)` (or `1/РТО` sample weights) and using a MAPE eval metric for early stopping; beware MAPE asymmetry and small-denominator blow-ups (clip predictions to a plausible floor).
5. **Non-reproducibility + submission-format errors** — Task B requires a byte-identical regeneration; a misaligned `new_id` merge silently assigns every prediction to the wrong store. Avoid with a single `SEED` from the baseline phase, retained submission-generating code, a format-validation function (18,657 rows, correct `new_id` order, no index, < 1 MB), and building the submission by joining onto the provided template.

## Implications for Roadmap

Research strongly converges on a **vertical-MVP-first** sequence: produce a valid submission after the first slice, retire the overfitting risk before sinking modeling effort, then improve against a trustworthy CV number. The architecture build order and the pitfall-to-phase mapping agree on this six-phase structure.

### Phase 1: Project Setup, EDA & Thin Vertical Skeleton
**Rationale:** The user's stated priority is "at least one working submission now." A thin end-to-end slice retires submission-format risk immediately and establishes the modular `src/` skeleton everything else extends.
**Delivers:** Isolated venv with pinned versions; `config.py` with `SEED`; data layer producing the canonical tidy panel; minimal feature build (1–2 lags); a trivial model (growth-rate or last-value); `predict.py` + `submit.py` producing a correctly formatted, format-validated `test.csv`.
**Addresses:** Reproducible pipeline foundation, static-feature inventory via EDA.
**Avoids:** Submission-format errors (Pitfall 10) — built and validated from the template on day one.

### Phase 2: Honest Time-Based Validation Harness
**Rationale:** Validation gates every tunable decision (tuning, ensembling, target-transform choice). Building it before any modeling effort prevents every later conclusion from being misguided. This is the single most important anti-overfitting control.
**Delivers:** `cv.py` expanding-window time-based splits with a 1-month gap; `metrics.py` MAPE; `model.run_cv` collecting OOF predictions + per-fold MAPE; `experiments/runs.csv` tracking.
**Uses:** scikit-learn splitter scaffolding, the `STACK.md` reproducibility setup.
**Avoids:** Improper cross-validation (Pitfall 2); sets the "select by local CV, not leaderboard" rule (Pitfall 3).

### Phase 3: Feature Engineering Depth
**Rationale:** With a trustworthy CV in place, feature depth is pure measurable MAPE improvement. Lag features are the root dependency of rolling stats, growth ratios, trend features, and the ratio target — they come first.
**Delivers:** Full `features/` — РТО lags/rollings/growth ratios, lags of the monthly-varying columns (raw dropped), calendar, static geo/socio, per-store and segment aggregates; growth-ratio/log target framing.
**Addresses:** All P1 table-stakes features and most P2 differentiators from `FEATURES.md`.
**Avoids:** Target leakage (Pitfall 1), tree extrapolation (Pitfall 7), high-cardinality target-encoding leakage (Pitfall 8), MAPE small-denominator blow-ups (Pitfall 5).

### Phase 4: Baseline Model & First Competitive Submission
**Rationale:** A tuned CatBoost on the full feature set is the first model that should confidently beat the ≈9.7% baseline. The MAPE-aligned objective and target transform are decided here.
**Delivers:** CatBoost trained on the full feature matrix with a log/ratio target and MAPE eval metric; a verified submission beating the baseline on CV; the matched transform/inverse pair; `SEED` discipline and submission-code retention established.
**Uses:** CatBoost (`STACK.md`), the validation harness from Phase 2.
**Avoids:** RMSE-vs-MAPE mismatch (Pitfall 4), target-transformation mistakes (Pitfall 6); begins reproducibility discipline (Pitfall 9).

### Phase 5: Model Improvement, Tuning & Ensembling
**Rationale:** Pure MAPE optimization against the trustworthy CV — the convex scoring formula makes every fraction of a percent disproportionately valuable near the prize threshold.
**Delivers:** Optuna hyperparameter tuning; LightGBM and XGBoost as decorrelated blend members; a weighted blend; per-РТО-bucket error analysis and a CV-tuned downward bias correction; prediction clipping.
**Uses:** Optuna, LightGBM, XGBoost (`STACK.md`).
**Avoids:** Public-leaderboard overfitting (Pitfall 3) — discipline applied throughout; MAPE asymmetry exploited deliberately (Pitfall 5).

### Phase 6: Reproducible Task B Notebook & Final Submission
**Rationale:** Mechanical *because* all logic lived in modules from Phase 1 — the notebook is generated, not rewritten. A non-reproducible notebook is disqualified regardless of MAPE.
**Delivers:** `assemble_notebook.py` producing the self-contained `submission.ipynb`; `pip list` cell; verified Restart→Run-All regenerating a byte-identical `test.csv`; final candidate submissions selected by local CV.
**Avoids:** Non-reproducibility (Pitfall 9), final submission-format errors (Pitfall 10).

### Phase Ordering Rationale

- **Submission format and skeleton first** because the user explicitly wants an early end-to-end result, and format risk is cheap to retire and fatal if discovered late.
- **Validation before modeling** because every tuning/ensembling/target-transform decision is meaningless without a leak-free CV — building it second prevents wasted effort and is the primary anti-overfitting control.
- **Lag features are the root dependency** of rolling stats, growth ratios, trend features, and the ratio target, so feature engineering is one coherent phase ordered internally lags-first.
- **Notebook last** is correct *only because* the modular architecture makes assembly mechanical — but `SEED` discipline and submission-code retention deliberately start in Phase 4, not Phase 6, so the final phase is packaging, not rescue.

### Research Flags

Phases likely needing deeper research during planning (`/gsd-research-phase`):
- **Phase 3:** The unknown-monthly-feature strategy and the growth-ratio vs log-target decision are the highest-leverage and subtlest modeling choices; the leak-safe rolling-window construction and out-of-fold encoding details benefit from a focused pass.
- **Phase 5:** MAPE bias-correction calibration, per-bucket error handling, and blend-weight selection are nuanced and overfit-prone; worth a deeper look if Phase 4 results plateau.

Phases with standard patterns (skip research-phase):
- **Phase 1:** Standard venv setup, CSV loading, modular project scaffold — well-documented, fully specified in `ARCHITECTURE.md` and `STACK.md`.
- **Phase 2:** Expanding-window time-based CV is a well-understood pattern with a concrete code sketch already in `ARCHITECTURE.md`.
- **Phase 6:** Notebook assembly mechanism is specified with a code sketch in `ARCHITECTURE.md`.

## Confidence Assessment

| Area | Confidence | Notes |
|------|------------|-------|
| Stack | HIGH | All versions confirmed against live PyPI JSON; reproducibility behavior verified against official LightGBM/pandas docs. |
| Features | HIGH | Core techniques corroborated across M5 competition post-mortems, Kaggle forecasting literature, and official GBM docs. |
| Architecture | HIGH | Pattern is standard for tabular ML competitions; CV design backed by the authoritative Forecasting: Principles and Practice text; structure validated against PROJECT.md constraints. |
| Pitfalls | HIGH | MAPE/leakage/CV/extrapolation failure modes verified against multiple sources and competition shakeup postmortems; competition-specific details direct from PROJECT.md. |

**Overall confidence:** HIGH

### Gaps to Address

- **Growth-ratio vs log-transform target:** Both are recommended and compatible; which performs best on this data is empirical — A/B both on the Phase 2 CV harness early in Phase 3/4, do not pre-commit.
- **CatBoost native categorical vs out-of-fold target encoding:** An either/or decision (doing both double-encodes region). Default to CatBoost native; only revisit manual OOF encoding if a LightGBM-primary path is chosen.
- **Two-stage volatile-column forecasting:** Flagged as high-effort/modest-reward — left as a stretch experiment; the lag approach is the assumed default and likely the only one attempted within 10 days.
- **MAPE bias-correction magnitude:** The optimal downward correction factor is data-specific and must be tuned on CV folds in Phase 5, not assumed.
- **Actual data distribution / EDA findings:** Research is based on PROJECT.md's stated shape; Phase 1 EDA should confirm the balanced-panel invariant, the РТО range, and categorical cardinalities before feature design.

## Sources

### Primary (HIGH confidence)
- PyPI JSON APIs (lightgbm, catboost, xgboost, optuna, pandas, numpy, scikit-learn, polars) — confirmed available and latest versions.
- LightGBM official docs (Parameters) — `deterministic`, `force_col_wise`, `seed` semantics.
- pandas v3.0.0 whatsnew — PyArrow string-dtype default and `inplace` semantics change (the pinning rationale).
- CatBoost official docs (categorical features) — ordered target statistics, `cat_features`.
- XGBoost official docs (custom objective & metric) — MAPE objective feasibility.
- scikit-learn docs (lagged features, TimeSeriesSplit) — validation scaffolding.
- Forecasting: Principles and Practice (3rd ed), section 5.10 — time-series cross-validation / expanding window.
- `.planning/PROJECT.md` — competition rules, data shape, constraints, scoring formula.

### Secondary (MEDIUM confidence)
- M5 competition post-mortems (Artefact engineering blog, ScienceDirect M5 findings) — lag/rolling features dominate; equal-weighted GBM blends beat elaborate stacking.
- "Learnings from Kaggle's Forecasting Competitions" (arXiv 2009.07701) — forecasting competition practice.
- Kaggle shakeup analyses and overfitting postmortems — public-leaderboard overfitting risk.
- LightGBM GitHub issues (#6320, #3761, #6683) — determinism limited to same data/params/version/machine.
- Target-encoding leakage and regularized encoding sources (arXiv 2104.00629, K-fold target encoding articles).
- Skforecast docs, Snowflake engineering blog — tree extrapolation limits and target-transform comparisons.
- MAPE pitfall articles (alitiq, Manokhin, Ganguly) — MAPE asymmetry and small-denominator behavior.

### Tertiary (LOW confidence)
- None — all findings are corroborated by at least one HIGH or multiple MEDIUM sources.

---
*Research completed: 2026-05-20*
*Ready for roadmap: yes*
