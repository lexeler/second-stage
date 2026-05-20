<!-- GSD:project-start source:PROJECT.md -->
## Project

**X5 Hackathon — Прогноз РТО магазинов**

Соревновательное ML-решение для 2-го (финального) этапа хакатона ВШЭ × X5 «Градиент роста» (категория «школьники»). Задача — спрогнозировать РТО (розничный товарооборот) каждого из 18 657 магазинов сети «Пятёрочка» на март 2025 и оформить воспроизводимое решение для призовой проверки. Дедлайн — 30 мая 2026, 23:59:59 (10 дней с момента старта проекта).

**Core Value:** Получить модель с максимально низким MAPE на прогнозе РТО марта 2025 — каждый сэкономленный процент MAPE даёт всё больше баллов (формула баллов выпуклая), а значит напрямую двигает к призовому месту.

### Constraints

- **Timeline**: дедлайн 30 мая 2026, 23:59:59 — на всё про всё 10 дней
- **Reproducibility**: ноутбук Задачи B при последовательном прогоне ячеек должен формировать ровно ту же посылку, что загружена в Контест; обязательны вывод `pip list` и фиксированный random seed
- **Submission format**: `test.csv`, столбцы `new_id` + `rto`, ровно 18 657 строк данных, файл < 1 МБ
- **Anti-overfitting**: публичный лидерборд считается лишь по части магазинов, итог — по всем; качество оценивать по собственной time-based валидации
- **Tech stack**: Python 3.12, pandas, numpy, scikit-learn, градиентный бустинг (LightGBM / CatBoost / XGBoost) — стандарт для табличной регрессии
- **Data**: единственный источник — `train_2.csv`; внешние данные не разрешены/не предоставлены
- **Submission attempts**: 100 попыток посылок в Яндекс.Контест
<!-- GSD:project-end -->

<!-- GSD:stack-start source:research/STACK.md -->
## Technology Stack

## Executive Recommendation
## Recommended Stack
### Core Technologies
| Technology | Version | Purpose | Why Recommended |
|------------|---------|---------|-----------------|
| Python | 3.12 | Runtime | Fixed by dev machine + organizers' env; mature, all GBM wheels available. |
| pandas | 2.3.x | Data loading, panel reshaping, lag/rolling feature engineering | Industry standard for tabular ML; `groupby().shift()/rolling()` is exactly the panel-feature toolkit needed. Pin 2.3 (not 3.0) for reproducibility — see What NOT to Use. |
| numpy | 2.3.x | Numerical arrays, MAPE computation, seed control | Universal dependency of every library here; 2.3 is the version GBM 4.6/1.2.8/3.1.2 wheels were built and tested against. |
| scikit-learn | 1.7.x | CV splitters (`TimeSeriesSplit`), metrics, `Pipeline`, baseline `Ridge`/`HistGradientBoosting` | Provides the validation scaffolding and a fast sanity-check model. Not the primary model. |
| LightGBM | 4.6.x | **Primary gradient-boosting regressor** | Fastest training/iteration of the three (leaf-wise growth, histogram binning), excellent on 485k×24 tabular data, native categorical support, `deterministic=True` available. Best fit for a 10-day timeline where you tune many times. |
| CatBoost | 1.2.8 | **Second model / likely top single-model** | Best-in-class native categorical handling (ordered target encoding) — directly valuable given region (67 values), town, and the two categorical "date/area" columns. Robust defaults, strong without heavy tuning. Use for ensemble diversity and as a benchmark vs LightGBM. |
| XGBoost | 3.1.2 | Third ensemble member | Mature, well-understood; v2.0+ has native categorical support. Lowest priority — include only for ensemble diversity, not as a primary. |
### Supporting Libraries
| Library | Version | Purpose | When to Use |
|---------|---------|---------|-------------|
| Optuna | 4.x (4.7/4.8) | Hyperparameter tuning (TPE sampler) | After a working submission exists. Use `sampler=TPESampler(seed=SEED)` and a time-based CV objective. Cap trials (e.g. 50–150) given the 10-day budget. |
| matplotlib | 3.9+ | Diagnostic plots (feature importance, residuals, prediction vs actual) | EDA and validation diagnostics in the notebook. |
| seaborn | 0.13+ | Quick statistical plots | Optional convenience layer over matplotlib for EDA. |
| jupyterlab | 4.x | Notebook authoring environment for the Task B deliverable | The deliverable IS a notebook — author and run it here. |
| ipykernel | latest | Kernel binding the venv to Jupyter | Required so the notebook runs against the pinned venv, not system Python. |
| tqdm | 4.x | Progress bars for long loops (Optuna, CV folds) | Optional; quality-of-life only. |
| Library | Purpose | When to Use |
|---------|---------|-------------|
| scikit-learn `HistGradientBoostingRegressor` | Fast baseline GBM with zero extra deps | First-pass sanity check before tuning LightGBM. |
| shap | Model explanation (feature contribution) | Only if you want deeper feature-engineering insight; not required for the submission. Adds install weight — skip if time-pressed. |
### Development Tools
| Tool | Purpose | Notes |
|------|---------|-------|
| `venv` (stdlib) | Isolated environment | `python3.12 -m venv .venv`. No conda needed — all wheels are on PyPI. |
| `pip` + `requirements.txt` | Dependency pinning | Pin exact versions (`==`). Commit the file. |
| `pip list` / `pip freeze` | Reproducibility manifest | Task B requires `pip list` output IN the notebook — add a cell that runs `!pip list` (or `!pip freeze`). |
| `jupyter nbconvert --execute` | Verify top-to-bottom reproducibility | Run before submission to prove the notebook regenerates the exact `test.csv`. |
| git | Version control | Track notebook + requirements + data-prep scripts. |
## Installation
# Create and activate isolated environment (Python 3.12)
# Core data + modeling stack (pinned to organizers' sample-solution env)
# Tuning + notebook + diagnostics
# Bind the venv as a Jupyter kernel
# Freeze exact versions for the reproducible deliverable
## Reproducibility Setup (REQUIRED by Task B)
## Alternatives Considered
| Recommended | Alternative | When to Use Alternative |
|-------------|-------------|-------------------------|
| pandas 2.3 | Polars 1.40 | If data were 10–100× larger or memory-bound. Here 485k×24 fits trivially in RAM; pandas' `groupby().shift()/rolling()` is more idiomatic for lag features and matches the organizers' env. Polars adds a learning-curve risk on a 10-day clock. |
| LightGBM (primary) | CatBoost (primary) | CatBoost may win as the single best model due to categorical handling — let the time-based CV decide. Recommendation is to *develop* on LightGBM (faster iteration) and *also train* CatBoost; pick by validation, then ensemble. |
| Optuna | `RandomizedSearchCV` / `GridSearchCV` | Acceptable for a quick first tune, but Optuna's TPE sampler + pruning is more sample-efficient and is the competition standard. Use sklearn search only if Optuna setup stalls. |
| `requirements.txt` + venv | conda / uv / poetry | uv would be faster to install; conda heavier. venv+pip is zero-friction, universally reproducible, and matches what reviewers expect. uv is fine if already familiar. |
| Manual GBM + ensemble | AutoML (AutoGluon, FLAML, H2O) | AutoML could produce a decent baseline fast, but it obscures the pipeline, bloats the environment, complicates reproducibility, and the convex scoring formula rewards hand-tuned MAPE gains. Not worth it here. |
## What NOT to Use
| Avoid | Why | Use Instead |
|-------|-----|-------------|
| pandas 3.0.x / numpy 2.4.x (latest PyPI) | pandas 3.0 (Jan 2026) makes a **PyArrow-backed string dtype the default** and changes `inplace` return semantics. New string dtype can interact unexpectedly with GBM categorical detection and differs from the reviewers' env. Reproducibility risk for marginal gain. | pandas 2.3.x, numpy 2.3.x — the sample-solution versions. |
| Deep learning for time series (LSTM, TFT, N-BEATS, transformers) | Overkill for 485k rows of tabular panel data; slower, harder to tune, harder to make reproducible, needs more data to beat GBM. Explicitly out of scope in PROJECT.md. | LightGBM / CatBoost / XGBoost. |
| Classical TS libs (statsmodels SARIMA, Prophet, sktime per-series) | 18,657 separate series with rich cross-sectional features — a single global GBM on a long-format panel with lag features beats per-series ARIMA and exploits store covariates ARIMA cannot. | Global gradient-boosting regressor on the pooled panel. |
| GPU builds of LightGBM/XGBoost | Dev machine has no GPU; dataset is small — CPU training is seconds-to-minutes. GPU adds install friction and a non-deterministic-kernels reproducibility risk. | CPU wheels (default `pip install`). |
| `sklearn.model_selection.KFold` / random `train_test_split` for validation | Random splits leak future months into training and inflate scores — fatal for a forecast task. | Time-based holdout / expanding-window CV (`TimeSeriesSplit` or manual month cutoffs). |
| AutoML frameworks (AutoGluon, FLAML, H2O, PyCaret) | Heavy environments, opaque pipelines, reproducibility complications; convex scoring rewards explicit MAPE optimization. | Hand-built LightGBM/CatBoost pipeline + Optuna. |
| Tuning against the public leaderboard | Leaderboard is computed on a subset; final on all stores. Overfitting risk. (Echoes PROJECT.md.) | Trust the local time-based CV. |
## Version Compatibility
| Package | Compatible With | Notes |
|---------|-----------------|-------|
| pandas 2.3.x | numpy 2.3.x, Python 3.12 | Stable, well-tested pairing; the sample-solution baseline. |
| lightgbm 4.6.x | numpy 2.3, pandas 2.3, Python 3.12 | Native categorical via `categorical_feature`; supports `deterministic=True` + `force_col_wise=True`. |
| catboost 1.2.8 | numpy 2.3, pandas 2.3, Python 3.12 | `cat_features` takes column names/indices directly; no manual encoding needed. (catboost 1.2.10 exists but pin 1.2.8 to match reviewers' env.) |
| xgboost 3.1.2 | numpy 2.3, pandas 2.3, Python 3.12 | v2.0+ supports `enable_categorical=True` with pandas `category` dtype. |
| optuna 4.7.x | Python 3.12, all above | Framework-agnostic; pass the fixed-seed sampler. optuna 4.8 (Jan 2026) also fine — pin whichever you install. |
| scikit-learn 1.7.x | numpy 2.3, pandas 2.3 | `TimeSeriesSplit`, metrics, pipelines. |
## Stack Patterns by Variant
- pandas + numpy + LightGBM only, default-ish params, simple lag features.
- Time-based holdout: train Jan 2023–Jan 2025, validate on Feb 2025, then refit on all
- Goal: beat the ~9.7% MAPE baseline end-to-end before any tuning.
- Add CatBoost and XGBoost; richer features (rolling means, YoY growth, month
- Optuna tuning on each model against expanding-window CV.
- Ensemble (weighted average or stacking) the tuned models.
- Consolidate into one top-to-bottom Jupyter notebook with `SEED`, `!pip list` cell,
## Sources
- https://pypi.org/pypi/lightgbm/json — confirmed latest 4.6.0 (HIGH)
- https://pypi.org/pypi/catboost/json — confirmed latest 1.2.10, 1.2.8 available (HIGH)
- https://pypi.org/pypi/xgboost/json — confirmed latest 3.2.0; 3.1.2 available (HIGH)
- https://pypi.org/pypi/optuna/json — confirmed latest 4.8.0 (Jan 19 2026) (HIGH)
- https://pypi.org/pypi/pandas/json — confirmed latest 3.0.3 (HIGH)
- https://pypi.org/pypi/numpy/json — confirmed latest 2.4.6 (HIGH)
- https://pypi.org/pypi/scikit-learn/json — confirmed latest 1.8.0 (HIGH)
- https://pypi.org/pypi/polars/json — confirmed latest 1.40.1 (HIGH)
- https://lightgbm.readthedocs.io/en/latest/Parameters.html — `deterministic`, `force_col_wise`, `seed` semantics (HIGH)
- https://github.com/microsoft/LightGBM/issues/6320, /3761, /6683 — determinism limited to same data/params/version/machine (MEDIUM, multiple corroborating)
- https://pandas.pydata.org/docs/whatsnew/v3.0.0.html — pandas 3.0 default PyArrow string dtype + `inplace` semantics change (HIGH)
<!-- GSD:stack-end -->

<!-- GSD:conventions-start source:CONVENTIONS.md -->
## Conventions

Conventions not yet established. Will populate as patterns emerge during development.
<!-- GSD:conventions-end -->

<!-- GSD:architecture-start source:ARCHITECTURE.md -->
## Architecture

Architecture not yet mapped. Follow existing patterns found in the codebase.
<!-- GSD:architecture-end -->

<!-- GSD:skills-start source:skills/ -->
## Project Skills

No project skills found. Add skills to any of: `.claude/skills/`, `.agents/skills/`, `.cursor/skills/`, `.github/skills/`, or `.codex/skills/` with a `SKILL.md` index file.
<!-- GSD:skills-end -->

<!-- GSD:workflow-start source:GSD defaults -->
## GSD Workflow Enforcement

Before using Edit, Write, or other file-changing tools, start work through a GSD command so planning artifacts and execution context stay in sync.

Use these entry points:
- `/gsd-quick` for small fixes, doc updates, and ad-hoc tasks
- `/gsd-debug` for investigation and bug fixing
- `/gsd-execute-phase` for planned phase work

Do not make direct repo edits outside a GSD workflow unless the user explicitly asks to bypass it.
<!-- GSD:workflow-end -->



<!-- GSD:profile-start -->
## Developer Profile

> Profile not yet configured. Run `/gsd-profile-user` to generate your developer profile.
> This section is managed by `generate-claude-profile` -- do not edit manually.
<!-- GSD:profile-end -->
