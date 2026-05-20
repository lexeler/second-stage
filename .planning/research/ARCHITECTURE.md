# Architecture Research

**Domain:** Tabular ML competition solution — next-month retail-turnover (РТО) forecasting for 18,657 retail stores
**Researched:** 2026-05-20
**Confidence:** HIGH

## Standard Architecture

This is a single-shot batch forecasting pipeline, not a service. There is no runtime, no
API, no users. "Architecture" here means: how the codebase is organized so that (1) a
working submission is produced fast, (2) experiments stay reproducible and comparable, and
(3) the modular `.py` code collapses cleanly into one self-contained reproducible notebook.

The decisive structural fact: the deliverable is **two artifacts** — Task A (`test.csv`
submission) and Task B (one reproducible notebook). The architecture must serve both. The
chosen strategy ("modular project + notebook") means the `.py` modules are the *source of
truth*; the Task B notebook is a *generated assembly* of those modules, built last.

### System Overview

```
┌──────────────────────────────────────────────────────────────────────┐
│                          CONFIG LAYER                                 │
│   config.py: SEED, paths, lag list, CV folds, model params, FEATURES   │
│   (single import — every other module reads from here, hardcodes none) │
└───────────────────────────────┬──────────────────────────────────────┘
                                 │ (imported by all)
┌────────────────────────────────▼─────────────────────────────────────┐
│                          DATA LAYER                                    │
│  ┌──────────────┐   ┌──────────────────┐   ┌────────────────────┐     │
│  │ load.py      │   │ clean.py         │   │ panel checks       │     │
│  │ read CSVs,   │──▶│ dtypes, parse    │──▶│ assert balanced    │     │
│  │ Rus→ascii    │   │ date, sort       │   │ panel, 26 months   │     │
│  └──────────────┘   └──────────────────┘   └────────────────────┘     │
│  Output: tidy long-format DataFrame (store × month), one canonical df  │
└────────────────────────────────┬─────────────────────────────────────┘
                                 │ tidy panel df
┌────────────────────────────────▼─────────────────────────────────────┐
│                       FEATURE LAYER                                    │
│  ┌──────────────┐  ┌──────────────┐  ┌──────────────┐  ┌───────────┐  │
│  │ lags.py      │  │ rolling.py   │  │ calendar.py  │  │ static.py │  │
│  │ rto lag 1,2, │  │ roll mean/   │  │ month, sin/  │  │ geo/socio │  │
│  │ 3,6,12       │  │ std, trend   │  │ cos season   │  │ encodings │  │
│  └──────────────┘  └──────────────┘  └──────────────┘  └───────────┘  │
│  build_features(df) → feature matrix X + target y, leak-safe by month  │
└────────────────────────────────┬─────────────────────────────────────┘
                                 │ X, y, feature list
┌────────────────────────────────▼─────────────────────────────────────┐
│                    VALIDATION + MODEL LAYER                            │
│  ┌──────────────────────┐   ┌──────────────────────────────────────┐  │
│  │ cv.py                │   │ model.py                             │  │
│  │ time-based folds:    │──▶│ train LGBM/CatBoost/XGB on each fold, │  │
│  │ expanding-window,    │   │ predict held-out month, return OOF + │  │
│  │ 1-month gap          │   │ fitted models + fold MAPE scores     │  │
│  └──────────────────────┘   └──────────────────────────────────────┘  │
│  Output: OOF predictions, per-fold MAPE, refit-on-all-data model       │
└────────────────────────────────┬─────────────────────────────────────┘
                                 │ fitted model(s)
┌────────────────────────────────▼─────────────────────────────────────┐
│                       SUBMISSION LAYER                                 │
│  ┌──────────────────┐   ┌───────────────────┐  ┌───────────────────┐  │
│  │ predict.py       │   │ submit.py         │  │ format validator  │  │
│  │ build March-2025 │──▶│ map new_id → rto, │─▶│ assert 18657 rows,│  │
│  │ feature row/store│   │ write test.csv    │  │ 2 cols, <1 MB     │  │
│  └──────────────────┘   └───────────────────┘  └───────────────────┘  │
│  Output: test.csv (Task A artifact)                                    │
└────────────────────────────────────────────────────────────────────────┘
```

### Component Responsibilities

| Component | Responsibility | Typical Implementation |
|-----------|----------------|------------------------|
| `config.py` | Single source of all constants: `SEED`, file paths, lag list, rolling windows, CV fold definition, model hyperparameters, the canonical feature list | A module of module-level constants (or one `@dataclass`/dict). No magic numbers anywhere else. |
| Data layer (`load.py`, `clean.py`) | Read `train_2.csv`, rename Cyrillic columns to ascii snake_case, parse the month column to a `period`/datetime, enforce dtypes, sort by `store, month`, assert the balanced-panel invariant (18,657 stores × 26 months = 485,082 rows) | pandas; return ONE tidy long-format DataFrame that everything downstream consumes |
| Feature layer (`features/`) | Turn the tidy panel into a model matrix: lag features of РТО, rolling mean/std/trend, month seasonality, growth rates, static geo/socio features. All time-derived features computed with `groupby('store')` and strictly past-only windows | pandas `groupby().shift()` / `.rolling()`; one `build_features(df) -> (X, y, feature_cols)` entry point |
| `cv.py` | Define and yield time-based train/validation index splits that mirror the real train→predict gap (predict month *t* using data up to *t-1*) | A generator yielding `(train_idx, valid_idx)` per fold; expanding window with a 1-month gap |
| `model.py` | Train a gradient-boosting model on given indices, predict, score with MAPE; orchestrate CV (collect OOF predictions + per-fold scores); refit final model on all available data | LightGBM/CatBoost/XGBoost wrapped behind one `fit_predict` interface |
| `predict.py` | Construct the March-2025 feature row for every store (lags computed from history through Feb-2025) and run the final model | Reuses the feature layer with `target_month = 2025-03` |
| `submit.py` | Map predictions to `new_id`, write `test.csv` in exact format, validate (row count, columns, no header, size, no NaN/negatives) | pandas `to_csv`; explicit `assert`s |
| `assemble.py` / build script | Stitch the modules + a thin driver into the single Task B notebook | `jupytext` / `nbformat` concatenation, or a percent-script converted to `.ipynb` |

## Recommended Project Structure

```
second-stage/
├── data/
│   ├── raw/                 # train_2.csv, test (3).csv — read-only, never edited
│   └── interim/             # cached feature matrix (parquet) — gitignored
├── src/
│   ├── config.py            # SEED, paths, lags, CV folds, model params, FEATURE list
│   ├── data/
│   │   ├── load.py          # read raw CSVs
│   │   └── clean.py         # rename cols, dtypes, parse dates, panel asserts
│   ├── features/
│   │   ├── lags.py          # rto lags 1/2/3/6/12
│   │   ├── rolling.py       # rolling mean/std/min/max, trend slope
│   │   ├── calendar.py      # month, sin/cos seasonality, months-since-open
│   │   ├── static.py        # geo/socio encodings (region, traffic, environment)
│   │   └── build.py         # build_features(df) -> (X, y, feature_cols)
│   ├── cv.py                # time_based_splits() generator
│   ├── model.py             # fit_predict(), run_cv(), refit_full()
│   ├── predict.py           # build March-2025 matrix, score final model
│   ├── submit.py            # write + validate test.csv
│   └── metrics.py           # mape()  (one definition, imported everywhere)
├── notebooks/
│   ├── 01_eda.ipynb         # exploratory only — never a deliverable
│   └── submission.ipynb     # Task B deliverable — GENERATED by assemble.py
├── experiments/
│   └── runs.csv             # one row per experiment: id, CV MAPE, config hash, notes
├── scripts/
│   ├── run_pipeline.py      # end-to-end: load → features → cv → refit → submit
│   └── assemble_notebook.py # modules + driver → notebooks/submission.ipynb
├── requirements.txt         # pinned versions (==) for reproducibility
└── .planning/
```

### Structure Rationale

- **`data/raw/` is read-only.** Raw inputs are immutable. Anything derived lands in
  `data/interim/` and is gitignored — derived data is reproducible from code, so it is not
  source. Caching the feature matrix as parquet avoids recomputing on every run.
- **`src/` holds all logic; `notebooks/` holds zero logic.** `01_eda.ipynb` is throwaway
  exploration. `submission.ipynb` is *generated*, never hand-edited. This is the single
  rule that makes "modular project + notebook" work: the notebook is an output, not a
  workspace. The trap to avoid — diverging logic between notebook cells and `.py` files.
- **`features/` is split by feature *family*, not by one giant file.** Each file is
  independently testable and the families map cleanly onto roadmap phases (lags first,
  rolling next, static later). `build.py` is the single composition point.
- **`config.py` is imported by everything.** Reproducibility requires every constant
  (especially `SEED`) to live in exactly one place. No function takes a bare literal.
- **`scripts/` are thin drivers.** `run_pipeline.py` just calls modules in order; it
  contains no business logic. This driver IS the skeleton of the Task B notebook.

## Architectural Patterns

### Pattern 1: Single tidy panel as the canonical data contract

**What:** The data layer emits exactly one long-format DataFrame — one row per
(store, month), Cyrillic columns renamed to ascii — and every downstream component
consumes that shape. The store identifier and the month period are the join keys
throughout.

**When to use:** Always for balanced-panel time-series tabular data. It makes lag/rolling
features a one-liner (`groupby('store')[col].shift(k)`) and eliminates index ambiguity.

**Trade-offs:** Long format uses slightly more memory than wide, but 485k rows × ~24 cols
fits in well under 1 GB on a 31 GB machine — a non-issue. The win in feature-engineering
simplicity and leak-safety is decisive.

**Example:**
```python
# clean.py — the canonical contract
def to_panel(df_raw):
    df = rename_to_ascii(df_raw)
    df["month"] = pd.PeriodIndex(df["month_col"], freq="M")
    df = df.sort_values(["store", "month"]).reset_index(drop=True)
    assert len(df) == df["store"].nunique() * df["month"].nunique()  # balanced
    return df
```

### Pattern 2: Time-based cross-validation that mirrors the real prediction gap

**What:** The real task predicts month *t* (March 2025) using history through *t-1*
(February 2025) — a horizon-1 forecast. CV must reproduce exactly that: each fold trains
on months `[start … v-1]` and validates on a single month `v`. Use an **expanding
window** (keep all earlier history) because long-term trend/seasonality dominates and the
panel is short (26 months). Validation folds should be the **most recent** months so the
CV estimate reflects the regime the model will actually predict.

**When to use:** Any next-step time-series forecast. This is the single most important
anti-overfitting control in the project (PROJECT.md explicitly distrusts the partial
public leaderboard).

**Trade-offs:** Expanding window gives fewer, larger folds than a plain K-fold and the
earliest fold trains on little data — acceptable here. Each validation month needs enough
lag history; with lags up to 12, the first usable validation month is ~2024-02.

**Example:**
```python
# cv.py — expanding-window, horizon-1, last N months as folds
def time_based_splits(months, n_folds=4, min_train=14):
    """months: sorted unique PeriodIndex. Yields (train_months, valid_month)."""
    for v in months[-n_folds:]:
        train = months[months < v]          # strictly past — the 1-month gap is implicit
        if len(train) >= min_train:
            yield train, v
# Fold pattern (n_folds=4):
#   train Jan23–Oct24  → validate Nov24
#   train Jan23–Nov24  → validate Dec24
#   train Jan23–Dec24  → validate Jan25
#   train Jan23–Jan25  → validate Feb25   ← closest analog to predicting Mar25
```

### Pattern 3: Notebook-as-generated-artifact (modular code → one reproducible notebook)

**What:** Develop and debug in `src/` modules. The Task B notebook is *assembled* from
those modules by a build script — never authored cell-by-cell. The assembly inlines each
module's source into ordered cells, prepends a `pip list` / `pip freeze` cell and a
`set_seed()` cell, and appends the driver that calls them in pipeline order.

**When to use:** When the deliverable demands "sequential run reproduces the exact
submission" AND you want clean, testable development code. This resolves the core tension
in the chosen strategy.

**Trade-offs:** Requires a small build step and discipline (no hidden notebook state).
Two viable mechanisms:
- **Inline assembly** — concatenate module sources into cells via `nbformat`. The notebook
  is fully self-contained (no imports of `src/`), which is what Task B needs.
- **`jupytext` paired script** — keep a percent-format `.py` and convert to `.ipynb`.
  Cleaner diffs, but the script must inline logic, not import `src/`.
Prefer inline assembly: the grader runs only the notebook, so it must carry all code.

**Example:**
```python
# assemble_notebook.py (sketch)
import nbformat as nbf
nb = nbf.v4.new_notebook()
cells = [
    "import subprocess; print(subprocess.run(['pip','list'],capture_output=True,text=True).stdout)",
    "import random, numpy as np\nSEED=42\nrandom.seed(SEED); np.random.seed(SEED)",
]
for mod in ["config","metrics","data/load","data/clean",
            "features/lags","features/rolling","features/calendar",
            "features/static","features/build","cv","model","predict","submit"]:
    cells.append(read_source(f"src/{mod}.py"))      # inline, strip local imports
cells.append(read_source("scripts/run_pipeline.py"))  # the driver
nb.cells = [nbf.v4.new_code_cell(c) for c in cells]
nbf.write(nb, "notebooks/submission.ipynb")
```

## Data Flow

### Train → Submission Flow

```
data/raw/train_2.csv ─┐
                      ├─▶ load.py ─▶ clean.py ─▶ tidy panel df (store × 26 months)
data/raw/test(3).csv ─┘                                │
                                                       ▼
                                          build_features(df) for ALL months
                                                       │
                            ┌──────────────────────────┴───────────────────┐
                            ▼                                               ▼
                  rows for months ≤ Feb-2025                   row per store for Mar-2025
                  (have target РТО)                            (lags from history; no target)
                            │                                               │
                            ▼                                               │
                  cv.py time_based_splits ──▶ model.py run_cv                │
                            │                     │                         │
                            ▼                     ▼                         │
                  per-fold MAPE  ◀── OOF predictions (honest score)          │
                            │                                               │
                            ▼                                               │
                  model.py refit_full  ──▶  final model trained on ALL ≤Feb25│
                                              │                             │
                                              └────────────┬────────────────┘
                                                           ▼
                                              predict.py  →  rto per store
                                                           │
                                                           ▼
                                  submit.py  →  data/  test.csv  (new_id, rto)
                                                           │
                                                           ▼
                                           format validator (18657 rows, <1 MB)
```

### Key Data Flows

1. **The 1-month-gap discipline.** Both CV folds and the final March-2025 prediction
   build features the *same way*: feature month *t* uses only data from *t-1* and earlier.
   The single `build_features` function guarantees CV and inference are identical — the
   most common source of leaderboard-vs-CV divergence.

2. **The unknown-future-feature problem.** Monthly-varying columns (promo items, items per
   check, cancellations, working hours) do NOT exist for March 2025. They must NOT be used
   as raw same-month features (they would be unavailable at inference). Use them only as
   *lagged* features (their Feb-2025 value, rolling means), or drop them. The feature
   layer must enforce this — every monthly column is consumed as a lag, never as-of-month.

3. **OOF vs final-fit split.** CV produces out-of-fold predictions used *only* to estimate
   MAPE and compare experiments. The submission uses a separate model refit on all data
   through Feb-2025. Never submit OOF predictions; never score the refit model on training
   data.

### Experiment Tracking & Reproducibility

```
config.py (SEED, params) ──▶ run_pipeline.py ──▶ CV MAPE ──▶ experiments/runs.csv
                                                                  │
                                       one row: timestamp, config-hash, CV MAPE,
                                       per-fold MAPE, feature count, notes
```

- **Seed propagation:** one `SEED` constant in `config.py`; a `set_seed()` helper sets
  `random`, `numpy`, `PYTHONHASHSEED`, and passes `random_state`/`seed` into every model
  and every sklearn split. No component generates randomness without reading `SEED`.
- **Deterministic config:** all hyperparameters and feature choices live in `config.py`.
  An experiment is fully described by a config snapshot. Hash the config and log the hash
  with the score — given a hash you can reconstruct the exact run.
- **Lightweight tracking:** for a 10-day solo hackathon, a single `experiments/runs.csv`
  appended by `run_pipeline.py` is sufficient. MLflow/W&B are overkill — avoid the setup
  cost. Each row: run id, CV MAPE, per-fold MAPE, model, feature count, one-line note.
- **Pinned environment:** `requirements.txt` with `==` versions; the Task B notebook's
  first cell prints `pip list` (required by the grader) and confirms the same versions.

## Build Order (Vertical MVP First)

The roadmap should sequence work so a *valid submission exists after the first slice*,
then deepen. Each phase ends with a submittable `test.csv`.

| Order | Slice | Components touched | Exit criterion |
|-------|-------|--------------------|----------------|
| 1 | **Thin vertical skeleton** | `config`, `load`, `clean`, minimal `build` (1–2 lags only), trivial `model` (or even last-value/growth-rate baseline), `predict`, `submit` | A correctly formatted `test.csv` is produced end-to-end. Beats the constant baseline. |
| 2 | **Honest validation** | `cv.py` (time-based splits), `metrics.py`, `model.run_cv`, `experiments/runs.csv` | CV MAPE reported; estimate ≈ matches the ~9.7% demo reference on the held-out month. |
| 3 | **Feature depth** | `features/lags`, `rolling`, `calendar`, `static` filled out | CV MAPE improves measurably below baseline; no leakage (CV stable across folds). |
| 4 | **Model strength** | `model.py` — tune LightGBM/CatBoost/XGBoost hyperparameters | CV MAPE improves; best single model selected. |
| 5 | **Ensembling** | `model.py` — blend/stack the best models on OOF predictions | Ensemble CV MAPE ≤ best single model. |
| 6 | **Task B assembly** | `assemble_notebook.py` → `notebooks/submission.ipynb` | Notebook runs top-to-bottom, prints `pip list`, sets seed, regenerates the *exact* submitted `test.csv`. |

Rationale: Phase 1 retires submission-format risk immediately (the user's stated priority
— "at least one working submission now"). Phase 2 retires the overfitting risk before any
modeling effort is sunk. Phases 3–5 are pure MAPE improvement against a trustworthy CV
number. Phase 6 is mechanical *because* logic lived in modules all along — the notebook is
generated, not rewritten.

## Anti-Patterns

### Anti-Pattern 1: Developing the solution inside the notebook

**What people do:** Write all code in `submission.ipynb`, run cells out of order, rely on
hidden kernel state.
**Why it's wrong:** "Sequential run reproduces the submission" silently breaks — a cell
depends on a variable defined later, or a cell must run twice. Task B fails the grader.
**Do this instead:** All logic in `src/`. The notebook is generated by `assemble_notebook.py`
and tested with "Restart & Run All" before every submission.

### Anti-Pattern 2: Random-shuffle cross-validation on time-series data

**What people do:** `KFold(shuffle=True)` or `train_test_split` on the panel.
**Why it's wrong:** It lets the model train on the future and validate on the past. CV
MAPE looks great, March-2025 MAPE is far worse. PROJECT.md explicitly calls this out.
**Do this instead:** Expanding-window time-based splits where every validation month is
strictly later than its training months (Pattern 2).

### Anti-Pattern 3: Using same-month monthly features as raw predictors

**What people do:** Feed March-2025 promo count, items-per-check, cancellations, working
hours directly into the model.
**Why it's wrong:** Those values do not exist for March 2025. CV (which has them) looks
optimistic; at inference they are NaN or must be guessed — a built-in train/serve skew.
**Do this instead:** Consume monthly-varying columns only as lags / rolling stats of past
months. The feature layer enforces it for every such column.

### Anti-Pattern 4: Tuning against the public leaderboard

**What people do:** Submit repeatedly, keep whatever raises the public score.
**Why it's wrong:** The public leaderboard covers only part of the stores; the final score
is on all 18,657. Chasing it overfits to a subset.
**Do this instead:** Trust the time-based CV MAPE in `experiments/runs.csv`; treat the
leaderboard as a sanity check only.

### Anti-Pattern 5: Magic numbers scattered across modules

**What people do:** Hardcode `random_state=0` here, `n_estimators=500` there, lag lists
inline in feature code.
**Why it's wrong:** Reproducibility breaks when one literal is missed; experiments are not
comparable; the seed is not actually fixed everywhere.
**Do this instead:** Every constant in `config.py`; every model and split reads `SEED`
from it via a `set_seed()` helper.

## Internal Boundaries

| Boundary | Communication | Notes |
|----------|---------------|-------|
| Data layer ↔ Feature layer | Single tidy panel DataFrame (the data contract) | Feature layer assumes ascii column names, sorted by store/month, balanced panel |
| Feature layer ↔ CV/Model layer | `(X, y, feature_cols)` tuple | `feature_cols` is the explicit list — model never infers columns from `X.columns` |
| CV layer ↔ Model layer | `(train_idx, valid_idx)` index pairs | CV knows nothing about models; model knows nothing about month logic |
| Model layer ↔ Submission layer | Fitted model + March-2025 feature matrix | Submission layer never re-trains; only maps predictions to `new_id` |
| `src/` modules ↔ Task B notebook | Source inlined by `assemble_notebook.py` | Notebook is self-contained — it does NOT `import src` |
| Everything ↔ `config.py` | One-way import | `config.py` imports nothing from the project |

## Scaling Considerations

Not a scaling problem — there are no users and the dataset is fixed and small.

| Concern | Reality |
|---------|---------|
| Data size | 485,082 rows × ~24 cols — well under 1 GB in RAM (machine has 31 GB). Keep everything in pandas; no chunking, no Dask, no database. |
| Compute | Gradient boosting on 485k rows trains in seconds–minutes on 20 cores. The full CV loop runs in minutes. Iterate freely. |
| The real bottleneck | *Developer iteration speed and overfitting*, not machine resources. Cache the feature matrix to `data/interim/*.parquet` so feature recompute is skipped when only model params change. |

## Sources

- [Forecasting: Principles and Practice (3rd ed) — §5.10 Time series cross-validation](https://otexts.com/fpp3/tscv.html) — HIGH confidence (authoritative text; rolling-origin / expanding-window CV)
- [Time Series Cross-Validation: Best Practices — Medium](https://medium.com/@pacosun/respect-the-order-cross-validation-in-time-series-7d12beab79a1) — MEDIUM confidence (order-preserving CV)
- [5 Ways to Use Cross-Validation to Improve Time Series Models — MachineLearningMastery](https://machinelearningmastery.com/5-ways-to-use-cross-validation-to-improve-time-series-models/) — MEDIUM confidence (expanding vs rolling window trade-offs)
- [Time Series Cross-Validation — GeeksforGeeks](https://www.geeksforgeeks.org/machine-learning/time-series-cross-validation/) — MEDIUM confidence
- [Organizing Code, Experiments, and Research for Kaggle Competitions — Towards Data Science](https://towardsdatascience.com/organizing-code-experiments-and-research-for-kaggle-competitions/) — MEDIUM confidence (modules-as-source-of-truth, notebook reproducibility pitfalls)
- [arnabbiswas1/kaggle_pipeline_tps_aug_22 — GitHub](https://github.com/arnabbiswas1/kaggle_pipeline_tps_aug_22) — MEDIUM confidence (reference modular pipeline layout for tabular competitions)
- [The Kaggle Grandmasters Playbook — NVIDIA Technical Blog](https://developer.nvidia.com/blog/the-kaggle-grandmasters-playbook-7-battle-tested-modeling-techniques-for-tabular-data/) — MEDIUM confidence (tabular GBDT practices)
- Project context: `.planning/PROJECT.md` — HIGH confidence (competition rules, data shape, constraints)

---
*Architecture research for: tabular ML competition — next-month retail-turnover forecasting*
*Researched: 2026-05-20*
