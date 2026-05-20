# Stack Research

**Domain:** Tabular time-series regression — ML competition (gradient boosting on a balanced monthly panel, ~485k rows / 24 cols, predict one future month per store, MAPE metric)
**Researched:** 2026-05-20
**Confidence:** HIGH

## Executive Recommendation

Match the organizers' sample-solution environment exactly. Lead with **LightGBM** for
speed and iteration velocity, validate the winner with **CatBoost** (best native
categorical handling — relevant here because region/town/"Дата открытия"/"Торговая
площадь" are categorical). Keep **XGBoost** as the third ensemble member only. Tune with
**Optuna**. Do all data work in **pandas + numpy** — the dataset is ~485k rows, trivially
in-memory on 31 GB RAM; Polars is unnecessary complexity. No GPU, no deep learning, no
AutoML.

**Pin to the sample-solution versions** (pandas 2.3, numpy 2.3, scikit-learn 1.7,
lightgbm 4.6, catboost 1.2.8, xgboost 3.1.2). They are recent enough and they are the
environment the prize-check reviewers will recognize. Do NOT chase the absolute latest
PyPI releases — see "What NOT to Use" for the pandas 3.0 trap.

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

Optional / situational:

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

```bash
# Create and activate isolated environment (Python 3.12)
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip

# Core data + modeling stack (pinned to organizers' sample-solution env)
pip install \
  "pandas==2.3.*" \
  "numpy==2.3.*" \
  "scikit-learn==1.7.*" \
  "lightgbm==4.6.*" \
  "catboost==1.2.8" \
  "xgboost==3.1.2"

# Tuning + notebook + diagnostics
pip install \
  "optuna==4.7.*" \
  "jupyterlab==4.*" \
  ipykernel \
  "matplotlib>=3.9" \
  "seaborn>=0.13" \
  "tqdm>=4.66"

# Bind the venv as a Jupyter kernel
python -m ipykernel install --user --name x5-rto --display-name "X5 RTO (.venv)"

# Freeze exact versions for the reproducible deliverable
pip freeze > requirements.txt
```

## Reproducibility Setup (REQUIRED by Task B)

The notebook must regenerate the exact submission on a clean top-to-bottom run. Concrete
checklist:

1. **Single global seed.** Define `SEED = 42` once at the top; reuse everywhere.
2. **Seed every source of randomness:**
   - `import random; random.seed(SEED)`
   - `import numpy as np; np.random.seed(SEED)`
   - LightGBM: pass `seed=SEED` (or `random_state=SEED`) AND `deterministic=True`,
     plus `force_col_wise=True`. Determinism in LightGBM is only guaranteed for the
     **same data, same params, same library version, same machine** — which is exactly
     the Task B scenario.
   - CatBoost: `random_seed=SEED`.
   - XGBoost: `random_state=SEED`.
   - Optuna: `TPESampler(seed=SEED)` so the search itself is reproducible.
3. **Fix thread count** if you want bit-identical results — floating-point reduction
   order can vary with thread count. Set `num_threads`/`n_jobs` to a fixed value
   (LightGBM `deterministic=True` covers same-machine thread variation, but pinning is
   safest). 20 cores available; fixing e.g. `n_jobs=16` is fine.
4. **Pin all versions** in `requirements.txt` with `==`. Different GBM versions or
   compilers produce different numbers — pinning is mandatory, not optional.
5. **Embed the environment manifest:** a notebook cell running `!pip list` (Task B
   explicitly requires this).
6. **Deterministic feature engineering:** sort the panel by `(store_id, month)` before
   any `groupby().shift()`/`rolling()` so lag features are order-stable; avoid
   `set`-based or dict-iteration-order-dependent logic.
7. **No wall-clock or network dependencies** in the notebook.
8. **Verify before submitting:** `jupyter nbconvert --to notebook --execute notebook.ipynb`
   on a fresh kernel, then diff the produced `test.csv` against the submitted one.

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

**Latest available (NOT recommended — for awareness only):** pandas 3.0.3, numpy 2.4.6,
scikit-learn 1.8.0, lightgbm 4.6.0, catboost 1.2.10, xgboost 3.2.0, optuna 4.8.0,
polars 1.40.1. Recommendation deliberately pins to the organizers' tested env where it
diverges.

## Stack Patterns by Variant

**First working submission (priority 1):**
- pandas + numpy + LightGBM only, default-ish params, simple lag features.
- Time-based holdout: train Jan 2023–Jan 2025, validate on Feb 2025, then refit on all
  data and predict March 2025.
- Goal: beat the ~9.7% MAPE baseline end-to-end before any tuning.

**Improvement phase (priority 2):**
- Add CatBoost and XGBoost; richer features (rolling means, YoY growth, month
  seasonality, geo/social features).
- Optuna tuning on each model against expanding-window CV.
- Ensemble (weighted average or stacking) the tuned models.

**Reproducible deliverable (priority 3, final):**
- Consolidate into one top-to-bottom Jupyter notebook with `SEED`, `!pip list` cell,
  and a verified clean-run that regenerates the exact `test.csv`.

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

---
*Stack research for: tabular time-series regression ML competition (X5 РТО forecast)*
*Researched: 2026-05-20*
