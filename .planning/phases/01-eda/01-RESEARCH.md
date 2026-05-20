# Phase 1: Каркас проекта, EDA и тонкий вертикальный срез - Research

**Researched:** 2026-05-20
**Domain:** Python ML-project scaffolding, robust CSV ingestion (Cyrillic/quoted headers), balanced-panel data contract, format-validated competition submission
**Confidence:** HIGH

## Summary

Phase 1 is standard ML-competition scaffolding with one non-negotiable correctness goal: emit a `test.csv` whose format the Yandex.Contest grader accepts on the first try. Project-level research (`ARCHITECTURE.md`, `STACK.md`, `SUMMARY.md`) already fixed the modular `src/` layout, the pinned stack, and the vertical-MVP build order. This phase research closes the remaining gaps by **verifying every claim against the actual data files in `~/Downloads`** rather than trusting the ROADMAP or PROJECT.md prose. Three findings materially change the plan.

First, the **submission format**: the ROADMAP Phase 1 success criterion says the file is "без заголовка" (no header) — this is **WRONG** and verified wrong. The real template `test (3).csv` has a `new_id,rto` header followed by exactly 18,657 data rows (18,658 lines total), and the organizers' own `sample_solution.ipynb` writes it with `df.to_csv('test.csv', index=None)` which keeps the header. The submission MUST carry the `new_id,rto` header. Second, the **`new_id` space is non-contiguous**: 18,657 distinct ids spanning 0…21745 with gaps — any `range(18657)` id generation is silently wrong. The robust contract is: build the submission by joining the prediction onto the `test (3).csv` template, never by regenerating ids. Third, the data is **clean**: `train_2.csv` has exactly 485,082 data rows, a perfectly balanced 18,657×26 panel, zero nulls in РТО, all numeric columns parse cleanly, and the `.unique()` order of `new_id` in train is identical to the template order (both ascending-sorted) — but the plan must still *assert* this rather than assume it.

**Primary recommendation:** Build the 8-module `src/` skeleton exactly as `ARCHITECTURE.md` specifies; load `train_2.csv` with an explicit ascii-rename dict and explicit dtypes; assert the 18,657×26 panel invariant immediately after load; implement the last-value trivial model (March 2025 РТО = each store's Feb 2025 РТО); and generate `test.csv` by left-joining predictions onto a fresh read of the `test (3).csv` template so `new_id` order and membership are guaranteed by construction. Write a format validator that is run on every submission from this phase onward.

## Architectural Responsibility Map

This is a single-shot batch pipeline — no client/server tiers. "Tier" here means pipeline layer (the architecture's source of truth).

| Capability | Primary Tier | Secondary Tier | Rationale |
|------------|-------------|----------------|-----------|
| Constants, SEED, paths, lag lists | Config layer (`config.py`) | — | One import source; no literals anywhere else |
| Raw CSV reading | Data layer (`data/load.py`) | — | Isolates file paths + encoding handling |
| Cyrillic→ascii rename, dtypes, date parse, panel assert | Data layer (`data/clean.py`) | — | Produces the one canonical tidy panel everything consumes |
| Light EDA (distributions, cardinalities, trend, missing-audit) | EDA script (`scripts/eda.py`) | Data layer | Read-only consumer of the tidy panel; informs Phase 3 feature design |
| Minimal feature stub (lag-1 of РТО) | Feature layer (`features/build.py`) | — | Thin stub now; Phase 3 fills the rest |
| Trivial model (last-value) | Model layer (`model.py`) | — | Pure function; no training in Phase 1 |
| March-2025 prediction row construction | Submission layer (`predict.py`) | Feature layer | Builds per-store inference row from history ≤ Feb 2025 |
| Write + format-validate `test.csv` | Submission layer (`submit.py`) | — | Joins onto template; runs the validator |
| MAPE metric definition | Metrics (`metrics.py`) | — | Defined once now (stub OK); Phase 2 wires it into CV |

## Standard Stack

The stack is fully decided in `STACK.md` and CONTEXT.md. Phase 1 installs the **whole** pinned stack in one pass (so later phases need no environment work), even though Phase 1 code only exercises pandas/numpy. All versions below were confirmed against PyPI during project-level STACK research (2026-05-20).

### Core
| Library | Version | Purpose | Why Standard |
|---------|---------|---------|--------------|
| Python | 3.12 | Runtime | `[VERIFIED: python3.12 --version → 3.12.3]` on this machine; matches organizers' env |
| pandas | 2.3.* | CSV load, panel reshape, `to_csv` | `[CITED: STACK.md]` pinned to organizers' env; pandas 3.0 string-dtype default is a reproducibility trap |
| numpy | 2.3.* | numeric arrays, seed control | `[CITED: STACK.md]` version GBM 4.6/1.2.8/3.1.2 wheels built against |
| scikit-learn | 1.7.* | (installed now, used Phase 2+) | `[CITED: STACK.md]` |
| lightgbm | 4.6.* | (installed now, used Phase 2+) | `[CITED: STACK.md]` |
| catboost | 1.2.8 | (installed now, used Phase 4+) | `[CITED: STACK.md]` exact pin to reviewers' env (1.2.10 exists, do not use) |
| xgboost | 3.1.2 | (installed now, used Phase 5+) | `[CITED: STACK.md]` |

### Supporting
| Library | Version | Purpose | When to Use |
|---------|---------|---------|-------------|
| optuna | 4.7.* | hyperparameter tuning | Installed now; first used Phase 5 |
| jupyterlab | 4.* | Task B notebook authoring | Installed now; first used Phase 6 |
| ipykernel | latest | binds `.venv` as Jupyter kernel | Installed now |
| matplotlib | >=3.9 | EDA diagnostics | Optional in Phase 1 — light EDA can be print-only per CONTEXT.md |
| seaborn | >=0.13 | quick stat plots | Optional |
| tqdm | >=4.66 | progress bars | Optional QoL |

### Alternatives Considered
| Instead of | Could Use | Tradeoff |
|------------|-----------|----------|
| venv + pip | conda / uv / poetry | `[CITED: STACK.md]` venv+pip is zero-friction and matches reviewers; uv only if already familiar. Locked to venv by CONTEXT.md. |
| pandas 2.3 | pandas 3.0 | `[CITED: STACK.md]` 3.0 makes PyArrow string dtype the default — reproducibility risk. Do NOT use latest. |
| Install only pandas now | Install full stack now | Installing everything in Phase 1 means later phases never touch the environment; one `requirements.txt` freeze covers all phases. **Recommended.** |

**Installation** (CONTEXT.md locks venv + pinned pip):
```bash
cd /home/lexeler/second-stage
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install \
  "pandas==2.3.*" "numpy==2.3.*" "scikit-learn==1.7.*" \
  "lightgbm==4.6.*" "catboost==1.2.8" "xgboost==3.1.2" \
  "optuna==4.7.*" "jupyterlab==4.*" ipykernel \
  "matplotlib>=3.9" "seaborn>=0.13" "tqdm>=4.66"
python -m ipykernel install --user --name x5-rto --display-name "X5 RTO (.venv)"
pip freeze > requirements.txt
```

**Version verification:** All versions above carry over `[VERIFIED: STACK.md PyPI JSON checks, 2026-05-20]`. `pip 26.0.1` and `python3.12 -m venv` are `[VERIFIED]` available on this machine. No new `npm view`-style check needed — STACK.md already verified the registry. The plan should still verify the install succeeded by checking `python -c "import pandas, numpy, lightgbm, catboost, xgboost; print(...)"` after install.

## Architecture Patterns

### System Architecture Diagram

Phase 1 builds only the thin slice (config → data → minimal feature stub → trivial model → predict → submit). The validation/CV layer (`cv.py`) is created as a stub or deferred to Phase 2.

```
~/Downloads/train_2.csv ──┐
                          │  (copy, not symlink — SETUP-04)
~/Downloads/test (3).csv ─┤
                          ▼
              data/raw/train_2.csv          data/raw/test_template.csv
                          │                          │
                          ▼                          │
              data/load.py  (read CSV, utf-8)         │
                          │                          │
                          ▼                          │
              data/clean.py                          │
                ├ rename Cyrillic → ascii            │
                ├ build month = Period('YYYY-MM')    │
                ├ enforce dtypes                     │
                ├ sort by (new_id, month)            │
                └ ASSERT 18657×26 balanced panel ────┤
                          │                          │
                          ▼  tidy long panel df      │
              features/build.py                      │
                └ stub: lag-1 of РТО per store       │
                          │                          │
            ┌─────────────┴──────────────┐           │
            ▼                            ▼           │
   rows ≤ Feb-2025 (have target)   per-store row for Mar-2025
            │                            │           │
            └──────────┐    ┌────────────┘           │
                       ▼    ▼                        │
              model.py  predict_last_value()         │
                (Mar-2025 РТО := Feb-2025 РТО)       │
                       │                             │
                       ▼  DataFrame[new_id, rto]     │
              submit.py                              │
                ├ LEFT JOIN prediction onto ◀────────┘
                │   test_template (guarantees new_id
                │   order + membership)
                ├ write data/test.csv (header new_id,rto)
                └ run format validator ─────────────┐
                                                    ▼
                                   ASSERT: 18657 data rows,
                                   header == [new_id,rto],
                                   no NaN, all rto > 0,
                                   file < 1 MB
                                                    │
                                                    ▼
                                          data/test.csv  ✓ submittable
```

### Recommended Project Structure

Per `ARCHITECTURE.md`. Phase 1 creates the directory tree and the files marked **(P1)**; files marked (later) are created in their owning phase. Empty `features/` family files may be stubbed now or created in Phase 3 — Claude's discretion.

```
second-stage/
├── .venv/                       # (P1) gitignored
├── data/
│   ├── raw/                     # (P1) read-only
│   │   ├── train_2.csv          # (P1) copied from ~/Downloads
│   │   └── test_template.csv    # (P1) copied from ~/Downloads/test (3).csv
│   ├── interim/                 # (P1) created, gitignored — feature cache (later)
│   └── test.csv                 # (P1) the submission artifact — gitignored or tracked
├── src/
│   ├── __init__.py              # (P1)
│   ├── config.py                # (P1) SEED, paths, lags, (CV/model params stubs)
│   ├── metrics.py               # (P1) mape() — definition only
│   ├── data/
│   │   ├── __init__.py          # (P1)
│   │   ├── load.py              # (P1) read raw CSVs
│   │   └── clean.py             # (P1) rename, dtypes, dates, panel assert
│   ├── features/
│   │   ├── __init__.py          # (P1)
│   │   └── build.py             # (P1) build_features() — lag-1 stub
│   ├── cv.py                    # (later, Phase 2)
│   ├── model.py                 # (P1) predict_last_value() trivial model
│   ├── predict.py               # (P1) build Mar-2025 rows, call model
│   └── submit.py                # (P1) join onto template, write + validate test.csv
├── scripts/
│   ├── eda.py                   # (P1) light EDA — DATA-03
│   └── run_pipeline.py          # (P1) driver: load→clean→features→predict→submit
├── notebooks/                   # (P1) created empty; submission.ipynb in Phase 6
├── experiments/                 # (P1) created; runs.csv in Phase 2
├── requirements.txt             # (P1) pip freeze output
├── .gitignore                   # (P1) .venv/, data/interim/, __pycache__/
└── .planning/
```

**`new_id` is the store identifier.** It IS a column in `train_2.csv` (verified — header position 0). Keep the ascii name `new_id` (already ascii) so it joins directly against the template column. Do not rename it to `store_id` — that creates a needless join-key mismatch with the template.

### Pattern 1: Single tidy panel as the canonical data contract
**What:** `data/clean.py` emits exactly one long-format DataFrame — one row per (`new_id`, `month`), ascii column names, sorted by (`new_id`, `month`). Every downstream module consumes that shape.
**When to use:** Always, for balanced-panel data. `[CITED: ARCHITECTURE.md Pattern 1]`
**Example:**
```python
# data/clean.py — the canonical contract
def to_panel(df_raw: pd.DataFrame) -> pd.DataFrame:
    df = df_raw.rename(columns=COLUMN_RENAME)        # Cyrillic -> ascii
    df["month"] = pd.PeriodIndex(
        pd.to_datetime(dict(year=df["year"], month=df["month_num"], day=1)),
        freq="M",
    )
    df = df.sort_values(["new_id", "month"]).reset_index(drop=True)
    assert_balanced_panel(df)                        # DATA-02
    return df
```

### Pattern 2: Build the submission by joining onto the provided template
**What:** Never construct `new_id` values yourself. Read `data/raw/test_template.csv`, left-join the prediction DataFrame onto it on `new_id`, then write. This guarantees correct membership (exactly the 18,657 required ids) AND correct order (the template's order) by construction.
**When to use:** Always — this is the single most important submission-correctness pattern. `[CITED: ARCHITECTURE.md Data Flow §2; SUMMARY.md Pitfall 5]`
**Why it matters:** The `new_id` space is non-contiguous (verified: 0…21745, 18,657 distinct, gaps present). `range(18657)` or `np.arange` id generation is silently wrong. A merge on `new_id` with an assertion that no row gained a NaN `rto` catches misalignment immediately.
**Example:**
```python
# submit.py
def write_submission(pred: pd.DataFrame, out_path, template_path) -> None:
    # pred has columns: new_id, rto
    template = pd.read_csv(template_path, usecols=["new_id"])
    out = template.merge(pred, on="new_id", how="left", validate="one_to_one")
    assert out["rto"].notna().all(), "new_id misalignment: some stores have no prediction"
    assert len(out) == 18657
    out.to_csv(out_path, index=False)                # index=False, header KEPT
    validate_submission(out_path)
```

### Pattern 3: Light EDA as a standalone script, print-first
**What:** `scripts/eda.py` reads the tidy panel and prints a structured report. CONTEXT.md locks EDA as "lightweight, separate script, no heavy plotting." `[CITED: 01-CONTEXT.md Decisions]`
**When to use:** Phase 1 only; output informs Phase 3 feature design.

### Anti-Patterns to Avoid
- **Regenerating `new_id` from `range()`/`arange()`:** the id space has gaps — use the template's ids. `[CITED: PITFALLS join misalignment]`
- **Writing `test.csv` without a header:** the ROADMAP says "без заголовка" — it is wrong; the template and the sample notebook both keep the `new_id,rto` header. `[VERIFIED: head test (3).csv; sample_solution.ipynb cell 18]`
- **Writing `test.csv` with `index=True`:** pandas default writes a leading index column → 3-column file → grader reject. Always `index=False`.
- **Developing logic inside a notebook:** all logic lives in `src/`; the notebook is generated in Phase 6. `[CITED: ARCHITECTURE.md Anti-Pattern 1]`
- **Reading data from `~/Downloads` or symlinking it:** CONTEXT.md locks "copy into `data/raw/`, not symlink, not read from Downloads." `[CITED: 01-CONTEXT.md Decisions]`
- **Magic numbers across modules:** every constant (SEED, paths, lag list) in `config.py`. `[CITED: ARCHITECTURE.md Anti-Pattern 5]`

## Don't Hand-Roll

| Problem | Don't Build | Use Instead | Why |
|---------|-------------|-------------|-----|
| Parsing the CSV with quoted, comma-containing column names | A custom line splitter / comma counter | `pd.read_csv` | pandas' C parser is RFC-4180 compliant — it correctly reads the 6 double-quoted header fields containing commas. A naive comma split sees 30 fields, not 24. `[VERIFIED: csv.reader gives 24 logical cols]` |
| Aligning predictions to required store ids | A dict-keyed loop or positional assignment | `DataFrame.merge(..., on="new_id", validate="one_to_one")` | merge handles gaps, ordering, and missing ids; `validate` raises on duplicates; a NaN check raises on misalignment |
| Month arithmetic / date parsing | String slicing of "2024-01" | `pd.PeriodIndex(..., freq="M")` | Period objects sort and compare correctly; `period < target` gives the leak-safe filter for free |
| Reproducible seed setup | Scattered `random_state=0` | One `SEED` const + a `set_seed()` helper in `config.py` | `[CITED: ARCHITECTURE.md]` one source of truth; Phase 1 only needs the const + helper, no models use it yet |
| Pinning the environment | Hand-writing `requirements.txt` | `pip freeze > requirements.txt` | Captures exact transitive versions for Task B byte-reproducibility `[CITED: STACK.md]` |
| MAPE | A bespoke formula | `mape()` defined once in `metrics.py` | `[CITED: ARCHITECTURE.md]` — Phase 1 only stubs/defines it; Phase 2 wires it into CV. Use the task's exact definition. |

**Key insight:** The data is clean and the panel is balanced — the risk in Phase 1 is not data wrangling, it is **submission-format and id-alignment mistakes** that are invisible until the grader rejects the file. Lean on pandas primitives (`read_csv`, `merge`, `PeriodIndex`) and assert aggressively.

## Runtime State Inventory

Not applicable — Phase 1 is greenfield. There is no existing codebase, no running service, no stored state. `data/raw/` is created fresh by copying immutable source files. **None — verified: `second-stage/` contains only `CLAUDE.md`, `.git/`, `.planning/`.**

## Common Pitfalls

### Pitfall 1: Wrong submission format (missing header)
**What goes wrong:** Writing `test.csv` without the `new_id,rto` header because the ROADMAP Phase 1 criterion says "без заголовка."
**Why it happens:** The ROADMAP text is factually wrong. The actual template `test (3).csv` HAS the header; the organizers' `sample_solution.ipynb` writes via `to_csv('test.csv', index=None)` which keeps it.
**How to avoid:** The submission MUST have first line `new_id,rto`, then 18,657 data rows (18,658 lines total). The format validator must assert the header explicitly. `[VERIFIED: head ~/Downloads/test (3).csv; sample_solution.ipynb cell 18]`
**Warning signs:** Validator passes but grader rejects; file has 18,657 lines instead of 18,658.

### Pitfall 2: `new_id` misalignment on join
**What goes wrong:** Predictions get attached to the wrong stores, or some stores get no prediction, because ids were regenerated with `range()` or rows were assigned positionally.
**Why it happens:** The `new_id` space is non-contiguous — 18,657 distinct values across 0…21745 with gaps. Positional/`range` assignment looks plausible but is wrong.
**How to avoid:** Always `merge` the prediction onto a fresh read of the template on `new_id`, with `validate="one_to_one"` and an assertion that no `rto` is NaN after the join. `[VERIFIED: csv analysis — max id 21745, count 18657]`
**Warning signs:** A NaN `rto` after the merge; row count ≠ 18,657; a `MergeError` on duplicate keys.

### Pitfall 3: Cyrillic / encoding mishandling
**What goes wrong:** Garbled column names (`mojibake`), or a rename dict whose keys do not byte-match the header so the rename silently does nothing.
**Why it happens:** Wrong encoding assumption, or copy-pasted Cyrillic keys that differ from the file (e.g., Latin lookalike letters, trailing spaces, the comma inside quoted names).
**How to avoid:** `train_2.csv` is UTF-8 (verified — system locale `en_US.UTF-8`, file reads cleanly). Pass `encoding="utf-8"` explicitly to `read_csv`. Build the rename dict from the EXACT header (the 6 names with embedded commas must include the comma, e.g. `"Дата открытия, категориальный"`). After rename, assert the resulting columns equal the expected ascii set — a rename that matched nothing leaves Cyrillic names in place.
**Warning signs:** Cyrillic still present in `df.columns` after rename; `KeyError` on an ascii name downstream.

### Pitfall 4: dtype coercion of numeric columns
**What goes wrong:** A numeric column is read as `object`/string, or integer counts become floats, breaking later arithmetic or model input.
**Why it happens:** pandas infers dtypes per column; usually fine here (verified: all 14 count columns are clean integers, all 5 measure columns are clean floats, no empty cells), but relying on inference is fragile.
**How to avoid:** Pass an explicit `dtype=` map to `read_csv` (or cast in `clean.py`): `new_id`/`Год`/`Месяц`/counts → `int`; measures and `РТО` → `float64`; the 4 categorical text columns → `category` or `string`. After `clean.py`, assert `df.dtypes` matches an expected schema.
**Warning signs:** `df.describe()` omits a column that should be numeric; an `object`-dtype column where a number is expected.

### Pitfall 5: Panel-invariant assumption instead of assertion
**What goes wrong:** Downstream feature code assumes 26 rows per store; if the assumption is silently false, lag features misalign.
**Why it happens:** The panel IS balanced (verified: every (year,month) has exactly 18,657 rows, 26 periods, 0 РТО nulls), but trusting it without checking is brittle.
**How to avoid:** `assert_balanced_panel(df)` in `clean.py` — assert `len(df) == 485082`, `df["new_id"].nunique() == 18657`, `df["month"].nunique() == 26`, every store has exactly 26 rows, `df["РТО"].notna().all()`. This is DATA-02 and a Phase-2-onward safety net. `[VERIFIED: csv scan — rows-per-period set is {18657}, 0 null РТО]`
**Warning signs:** The assert fires (good — caught early); silent feature misalignment later (bad — assert was missing).

### Pitfall 6: The trivial model has nothing to predict if Feb-2025 is filtered out
**What goes wrong:** `predict_last_value` needs each store's Feb-2025 РТО; if the prediction step accidentally filters to "rows with a target for March" it gets an empty frame.
**Why it happens:** Confusing "training rows" with "the row that supplies the lag."
**How to avoid:** The last-value model: for each `new_id`, take the РТО at `month == Period('2025-02')` and emit it as the March prediction. This is a simple `df[df.month == FEB_2025].set_index('new_id')['РТО']`. Verify the result has 18,657 rows before the join. `[VERIFIED: data spans 2023-01…2025-02, 26 months, Feb-2025 present for all stores]`

## Code Examples

Verified patterns. Cyrillic header strings below are the exact `train_2.csv` header.

### Robust load of `train_2.csv` (quoted comma-containing headers)
```python
# data/load.py
import pandas as pd

def load_raw_train(path) -> pd.DataFrame:
    # pandas C parser is RFC-4180 compliant: the 6 double-quoted column
    # names that contain commas are parsed as single fields (24 cols total).
    return pd.read_csv(path, encoding="utf-8")

def load_template(path) -> pd.DataFrame:
    return pd.read_csv(path, encoding="utf-8")  # columns: new_id, rto
```

### Cyrillic → ascii rename map (config.py)
```python
# config.py — exact keys from the train_2.csv header (verified)
COLUMN_RENAME = {
    "new_id":                                          "new_id",
    "Год":                                             "year",
    "Месяц":                                           "month_num",
    "Среднее количество промо товаров в чеке":          "avg_promo_items",
    "Среднее количество товаров в чеке":                "avg_items",
    "Среднее количество отмен":                         "avg_cancellations",
    "Рабочие часы в день":                             "work_hours",
    "Дата открытия, категориальный":                    "open_date_cat",
    "Торговая площадь, категориальный":                 "area_cat",
    "Населенный пункт":                                "settlement",
    "Регион":                                          "region",
    "Численность населения":                           "population",
    "Количество домохозяйств":                          "households",
    "Трафик пеший, в час":                             "foot_traffic",
    "Трафик авто, в час":                              "car_traffic",
    "Маркетплейсы, доставки, постаматы (100 м)":        "marketplaces_100m",
    "Медицинские уч. и аптеки (300 м)":                 "medical_300m",
    "Школы (300 м)":                                   "schools_300m",
    "Остановки (300 м)":                               "stops_300m",
    "Продуктовые магазины (500 м)":                     "grocery_500m",
    "Пятерочки (500 м)":                               "pyaterochka_500m",
    "Количество касс":                                 "n_checkouts",
    "Флаг алкогольной лицензии":                        "alcohol_license",
    "РТО":                                             "rto",
}
# After rename, the canonical target column is `rto` (lowercase) — matches
# the submission column name, so no second rename is needed for output.
```
> Note on ascii names: exact snake_case spellings are Claude's discretion per CONTEXT.md. The above is a recommended set; the only hard requirements are (a) every Cyrillic key byte-matches the header, (b) `new_id` keeps its name, (c) the target maps to a consistent name used everywhere.

### Balanced-panel assertion (DATA-02)
```python
# data/clean.py
N_STORES, N_MONTHS, N_ROWS = 18657, 26, 485082

def assert_balanced_panel(df: pd.DataFrame) -> None:
    assert len(df) == N_ROWS, f"expected {N_ROWS} rows, got {len(df)}"
    assert df["new_id"].nunique() == N_STORES
    assert df["month"].nunique() == N_MONTHS
    counts = df.groupby("new_id").size()
    assert (counts == N_MONTHS).all(), "panel not balanced — some store != 26 months"
    assert df["rto"].notna().all(), "nulls in target rto"
    assert df["month"].min() == pd.Period("2023-01", "M")
    assert df["month"].max() == pd.Period("2025-02", "M")
```

### Trivial last-value model + March-2025 prediction
```python
# model.py
import pandas as pd

def predict_last_value(panel: pd.DataFrame, last_month=pd.Period("2025-02", "M")) -> pd.DataFrame:
    """March-2025 РТО := each store's last observed (Feb-2025) РТО."""
    last = panel.loc[panel["month"] == last_month, ["new_id", "rto"]].copy()
    assert len(last) == 18657, f"expected 18657 stores, got {len(last)}"
    return last.rename(columns={"rto": "rto"})  # columns: new_id, rto
```

### Submission writer + format validator (SUB-02, SUB-03)
```python
# submit.py
import os, pandas as pd

EXPECTED_ROWS, MAX_BYTES = 18657, 1_000_000

def write_submission(pred, out_path, template_path):
    template = pd.read_csv(template_path, usecols=["new_id"], encoding="utf-8")
    out = template.merge(pred, on="new_id", how="left", validate="one_to_one")
    assert out["rto"].notna().all(), "new_id misalignment — missing predictions"
    out.to_csv(out_path, index=False)            # header kept, no index col
    validate_submission(out_path)

def validate_submission(path):
    df = pd.read_csv(path, encoding="utf-8")
    assert list(df.columns) == ["new_id", "rto"], f"bad header: {list(df.columns)}"
    assert len(df) == EXPECTED_ROWS, f"expected {EXPECTED_ROWS} data rows, got {len(df)}"
    assert df["rto"].notna().all(), "NaN in rto"
    assert (df["rto"] > 0).all(), "non-positive rto"
    assert df["new_id"].is_unique, "duplicate new_id"
    assert os.path.getsize(path) < MAX_BYTES, "file >= 1 MB"
    # first physical line must be the header
    with open(path, encoding="utf-8") as f:
        assert f.readline().strip() == "new_id,rto", "missing/wrong header line"
    print(f"submission OK: {len(df)} rows, {os.path.getsize(path)} bytes")
```

### MAPE definition (metrics.py — defined now, used Phase 2)
```python
# metrics.py
import numpy as np

def mape(y_true, y_pred) -> float:
    """Mean Absolute Percentage Error, as a percentage. Match the task's
    exact definition; Phase 2 (VALID-02) confirms it against the brief."""
    y_true, y_pred = np.asarray(y_true, float), np.asarray(y_pred, float)
    return float(np.mean(np.abs((y_true - y_pred) / y_true)) * 100.0)
```

## Light EDA Scope (DATA-03)

CONTEXT.md locks light EDA: a standalone script, print-first, no heavy plotting. Compute exactly what informs Phase 3 feature design:

| EDA item | What to compute / print | Why it matters for planning |
|----------|-------------------------|-----------------------------|
| РТО distribution | min/max/mean/median/quantiles (1,5,25,50,75,95,99%), skew | `[VERIFIED]` min 1.18M, max 655.7M, mean 88.5M, median 75.2M → ~550× spread confirms a log/ratio target is needed (Phase 4) |
| Categorical cardinalities | `nunique()` for region, settlement, open_date_cat, area_cat | `[VERIFIED]` region=67, settlement=3270, open_date_cat=3, area_cat=4 → confirms CatBoost native categorical handling for high-cardinality region |
| Network monthly РТО trend | sum/mean РТО per (year,month), printed as a 26-row table | reveals trend + seasonality magnitude → informs YoY/MoM features and the validation regime |
| Missing-value audit | null count per column | `[VERIFIED]` 0 nulls in РТО; full audit confirms data cleanliness, flags any surprise |
| Panel shape confirmation | rows, n_stores, n_months, rows-per-store | `[VERIFIED]` 485082 / 18657 / 26 / all 26 — re-confirms DATA-02 invariant in the EDA report |
| Monthly-varying vs static check | for the 4 monthly columns + static columns, count distinct values per store | confirms which columns vary over time (the "unknown for March 2025" set) vs which are static — central to Phase 3 leak-safety |

Plotting (histograms, trend line) is optional and at Claude's discretion — print tables suffice. Output the report to stdout and optionally to `experiments/eda_report.txt`.

## State of the Art

| Old Approach | Current Approach | When Changed | Impact |
|--------------|------------------|--------------|--------|
| `requirements.txt` hand-maintained | `pip freeze` after a pinned install | long-standing | Captures exact transitive deps for byte-reproducibility |
| Latest-PyPI-always | Pin to organizers' env (pandas 2.3, not 3.0) | pandas 3.0, Jan 2026 | `[CITED: STACK.md]` pandas 3.0 PyArrow string dtype default is a reproducibility/categorical-detection risk |

**Deprecated/outdated:**
- The ROADMAP Phase 1 success criterion "файл без заголовка" — outdated/incorrect. The current and correct format has the `new_id,rto` header. `[VERIFIED]`

## Assumptions Log

| # | Claim | Section | Risk if Wrong |
|---|-------|---------|---------------|
| A1 | The Yandex.Contest grader for the final stage accepts (and expects) the `new_id,rto` header — i.e., the template format IS the required format | Pitfall 1, Code Examples | If the grader actually wants no header, the first submission is rejected. Mitigation: this matches the organizers' own `sample_solution.ipynb` output exactly, which is strong evidence; risk is LOW. User can confirm against the contest brief. |
| A2 | The exact MAPE definition is the standard `mean(|y-ŷ|/y)` with no clipping/epsilon | metrics.py | A different definition (e.g., symmetric MAPE, or a denominator floor) would change validation numbers. Low impact in Phase 1 (metric only stubbed); Phase 2 VALID-02 must confirm against the task brief. |
| A3 | `SEED = 42` is an acceptable arbitrary seed value | config.py | None — any fixed integer works; value is immaterial as long as it is fixed and single-sourced. |
| A4 | Installing the full ML stack in Phase 1 (not just pandas/numpy) is desired | Standard Stack | If install fails for a later-phase lib, it surfaces now rather than mid-Phase-4. Lower risk than deferring. CONTEXT.md lists the full pinned set as the Phase 1 environment decision, supporting this. |

**Note:** A1 and A2 are the only claims that could affect correctness; both are corroborated by the organizers' own artifacts. All data-shape claims are `[VERIFIED]` against the actual files, not assumed.

## Open Questions

1. **Should `data/test.csv` be git-tracked or gitignored?**
   - What we know: it is a generated artifact; `data/interim/` is gitignored per ARCHITECTURE.md.
   - What's unclear: whether the user wants submissions versioned in git for history.
   - Recommendation: gitignore `data/interim/` and `.venv/`; the user may choose to track `data/test.csv` to keep a submission history (cheap, < 1 MB). Default: gitignore it; the planner can make it a one-line decision.

2. **Stub `cv.py` and `features/` family files now, or create them in their owning phase?**
   - What we know: ARCHITECTURE.md lists them; Phase 1 only needs `features/build.py` (lag-1 stub).
   - What's unclear: whether empty stub files help or clutter.
   - Recommendation: create directories + `__init__.py` now; create `cv.py`, `features/lags.py` etc. in Phases 2–3. CONTEXT.md leaves module structure to Claude's discretion.

3. **Does the РТО column name collide between train and template?**
   - What we know: train target is `РТО` (Cyrillic) → renamed to `rto`; template column is already `rto`.
   - Resolved: renaming the target to lowercase `rto` makes the join and output column names consistent — no collision, intentional alignment.

## Environment Availability

| Dependency | Required By | Available | Version | Fallback |
|------------|------------|-----------|---------|----------|
| Python 3.12 | entire project | ✓ | 3.12.3 `[VERIFIED]` | — |
| `venv` stdlib module | SETUP-01 isolated env | ✓ | bundled `[VERIFIED]` | — |
| pip | SETUP-01 install | ✓ | 26.0.1 `[VERIFIED]` | — |
| `~/Downloads/train_2.csv` | DATA-01, SETUP-04 | ✓ | 86 MB, 485,083 lines `[VERIFIED]` | — |
| `~/Downloads/test (3).csv` | SUB-02, SETUP-04 | ✓ | 456,926 bytes, 18,658 lines `[VERIFIED]` | — |
| `Final stage - sample solution.zip` | reference for format | ✓ | contains `sample_solution.ipynb` + `train_2.csv` `[VERIFIED]` | — |
| git | version control | ✓ | 2.43.0; `second-stage/` is a git repo `[VERIFIED]` | — |
| Internet (PyPI) | `pip install` of pinned stack | assumed ✓ | — | If offline, install blocked — no fallback; flag to user |
| CPU / RAM | all compute | ✓ | 20 cores, 31 GB `[VERIFIED]` | — |

**Missing dependencies with no fallback:** None. (PyPI access is the only assumed-available item; if the install machine is offline the plan must surface it, but this is normally available.)
**Missing dependencies with fallback:** None.

**Note:** ML libraries (pandas, numpy, lightgbm, etc.) are NOT yet installed — that is the Phase 1 SETUP-01 task itself, not a blocker. `~/Downloads` also contains 80+ prior `testNN.csv` files from the prep stage — ignore them; only `test (3).csv` is the final-stage template.

## Validation Architecture

`workflow.nyquist_validation` is `true` in `.planning/config.json` — this section is required.

### Test Framework
| Property | Value |
|----------|-------|
| Framework | None detected — greenfield project, no test config exists |
| Config file | none — see Wave 0 |
| Quick run command | `pytest -q` (after Wave 0 sets up pytest), or `python scripts/run_pipeline.py` for the end-to-end check |
| Full suite command | `pytest` |

Phase 1 has no test infrastructure. The validation strategy is **assertion-based** (the panel assert and the format validator are themselves the safety net) plus a small `pytest` suite for the load/submit contract. Heavy test infrastructure is not warranted for a 10-day solo competition — a focused set of contract tests is sufficient.

### Phase Requirements → Test Map
| Req ID | Behavior | Test Type | Automated Command | File Exists? |
|--------|----------|-----------|-------------------|--------------|
| SETUP-01 | venv exists with pinned versions importable | smoke | `python -c "import pandas,numpy,sklearn,lightgbm,catboost,xgboost,optuna"` | n/a (env) |
| SETUP-02 | `src/` modules import without error | smoke | `python -c "import src.config, src.data.clean, src.model, src.submit"` | ❌ Wave 0 |
| SETUP-03 | `config.py` exposes a single `SEED` and paths | unit | `pytest tests/test_config.py::test_seed_and_paths -x` | ❌ Wave 0 |
| SETUP-04 | `data/raw/train_2.csv` + `test_template.csv` exist | unit | `pytest tests/test_data_present.py -x` | ❌ Wave 0 |
| DATA-01 | loader yields tidy panel: ascii cols, `month` Period, dtypes | unit | `pytest tests/test_clean.py::test_to_panel_schema -x` | ❌ Wave 0 |
| DATA-02 | balanced-panel assert: 18657×26, 0 null rto | unit | `pytest tests/test_clean.py::test_balanced_panel -x` | ❌ Wave 0 |
| DATA-03 | EDA script runs and prints the required report | smoke | `python scripts/eda.py` (exit 0, expected sections present) | ❌ Wave 0 |
| SUB-01 | March-2025 prediction row built for all 18657 stores | unit | `pytest tests/test_predict.py::test_march_rows -x` | ❌ Wave 0 |
| SUB-02 | submission built by join onto template, correct `new_id` order | unit | `pytest tests/test_submit.py::test_join_alignment -x` | ❌ Wave 0 |
| SUB-03 | format validator: 18657 rows, `new_id,rto` header, <1 MB, no NaN | unit | `pytest tests/test_submit.py::test_validate_submission -x` | ❌ Wave 0 |
| SUB-04 | end-to-end run produces a valid `test.csv` | integration | `python scripts/run_pipeline.py && pytest tests/test_submit.py::test_validate_submission -x` | ❌ Wave 0 |

### Sampling Rate
- **Per task commit:** `pytest -q` (the relevant test file for the task touched) — runs in seconds.
- **Per wave merge:** full `pytest` suite green.
- **Phase gate:** `python scripts/run_pipeline.py` produces `data/test.csv`, format validator passes, full `pytest` green before `/gsd-verify-work`.

### Wave 0 Gaps
- [ ] `pytest` not installed — add `pytest>=8` to the dev install (not required for Task B reproducibility; keep it out of the pinned `requirements.txt` or in a separate `requirements-dev.txt`).
- [ ] `tests/` directory does not exist — create it.
- [ ] `tests/conftest.py` — shared fixture: load the tidy panel once per session (reading 86 MB repeatedly is wasteful).
- [ ] `tests/test_config.py` — covers SETUP-03.
- [ ] `tests/test_data_present.py` — covers SETUP-04.
- [ ] `tests/test_clean.py` — covers DATA-01, DATA-02.
- [ ] `tests/test_predict.py` — covers SUB-01.
- [ ] `tests/test_submit.py` — covers SUB-02, SUB-03, SUB-04.

> Note: `pytest` is a dev-only convenience and must NOT pollute the Task B reproducible environment. Keep it in `requirements-dev.txt`; `requirements.txt` (frozen for Task B) contains only the pinned runtime stack.

## Project Constraints (from CLAUDE.md)

`CLAUDE.md` is a generic GSD/agent-conventions file — it contains no project-specific code conventions, forbidden patterns, or stack rules beyond the GSD workflow. The single actionable directive:

- **GSD workflow enforcement:** file-changing tools must be used inside a GSD command (`/gsd-execute-phase` etc.), not as ad-hoc edits. This is a process constraint for execution, not a code constraint — it does not affect what the planner specifies.

No CLAUDE.md directives constrain the technical content of the plan. Conventions are noted as "not yet established" in `CLAUDE.md`/PROJECT.md — Phase 1 effectively *sets* the conventions (module layout, ascii naming, config-single-source).

<user_constraints>
## User Constraints (from CONTEXT.md)

### Locked Decisions
- **Trivial model for the first submission — last-value:** March 2025 forecast = each store's February 2025 РТО. Simplest honest forecast; reliably beats a constant baseline.
- **Environment — isolated `.venv/` at project root;** dependencies via `pip` with versions pinned to the organizers' environment (pandas 2.3, numpy 2.3, scikit-learn 1.7, lightgbm 4.6, catboost 1.2.8, xgboost 3.1.2, optuna); frozen in `requirements.txt`.
- **EDA depth — light EDA as a separate script:** РТО distribution, categorical cardinalities, network monthly turnover trend, missing-value audit. Enough for feature design, no heavy visualizations.
- **Data placement — copy `train_2.csv` and the submission template into `data/raw/`** for self-containment and reproducibility (NOT a symlink, NOT reading from `~/Downloads`).

### Claude's Discretion
- Exact `src/` module structure, function names, EDA output format — Claude's discretion, guided by `.planning/research/ARCHITECTURE.md`.
- Method of ascii-renaming the Cyrillic columns.

### Deferred Ideas (OUT OF SCOPE)
None — the discussion stayed within the phase boundary.
</user_constraints>

<phase_requirements>
## Phase Requirements

| ID | Description | Research Support |
|----|-------------|------------------|
| SETUP-01 | Isolated Python venv with pinned library versions matching the organizers' env | Standard Stack (install block); Environment Availability (venv/pip verified) |
| SETUP-02 | Modular `src/` skeleton (config, data, features, cv, model, submit) — `.py` as source of truth | Recommended Project Structure; Architectural Responsibility Map |
| SETUP-03 | `config.py` with a single `SEED` and centralized paths, lag lists, CV/model params | Don't Hand-Roll (seed); Code Examples (config.py rename map + SEED) |
| SETUP-04 | Raw data (`train_2.csv`, submission template) copied into `data/` | Pattern: copy not symlink; Environment Availability (source files verified) |
| DATA-01 | Loader produces a canonical tidy long panel (ascii names, parsed dates, coerced dtypes) | Pattern 1; Code Examples (load.py, COLUMN_RENAME, to_panel); Pitfalls 3 & 4 |
| DATA-02 | Balanced-panel invariant asserted (18,657 stores × 26 months, no null target) | Code Examples (assert_balanced_panel); Pitfall 5 — verified against real data |
| DATA-03 | Light EDA — РТО distribution, categorical cardinalities, monthly trend, missing audit | Light EDA Scope table — all metrics pre-verified from the actual file |
| SUB-01 | `predict.py` builds the March-2025 feature row per store | Code Examples (predict_last_value); Pitfall 6 |
| SUB-02 | `submit.py` writes `test.csv` by joining onto the provided template (correct `new_id` order) | Pattern 2; Code Examples (write_submission) — non-contiguous id space verified |
| SUB-03 | Submission-format validator (exactly 18,657 data rows, `new_id`/`rto` columns, < 1 MB) | Code Examples (validate_submission); Pitfall 1 — header correction verified |
| SUB-04 | First end-to-end submission produced by the thin vertical slice | System Architecture Diagram; run_pipeline.py driver; Validation Architecture (SUB-04 integration test) |
</phase_requirements>

## Sources

### Primary (HIGH confidence)
- `~/Downloads/train_2.csv` — direct inspection: header (24 logical columns, 6 quoted with embedded commas), 485,082 data rows, 18,657 unique `new_id`, 26 (year,month) periods each with exactly 18,657 rows, 0 null РТО, all numeric columns clean, РТО range 1.18M–655.7M.
- `~/Downloads/test (3).csv` — direct inspection: header `new_id,rto`, 18,657 data rows (18,658 lines), 456,926 bytes, `new_id` non-contiguous 0–21745, ascending order identical to train `.unique()` order, id set equals the train id set.
- `~/Downloads/Final stage - sample solution.zip` → `sample_solution.ipynb` — organizers' reference: builds submission from `train['new_id'].unique()`, constant `33503980.259272862`, writes `to_csv('test.csv', index=None)` (header kept).
- This machine — `python3.12 3.12.3`, `pip 26.0.1`, `venv` available, 20 cores / 31 GB, git 2.43.0, locale `en_US.UTF-8`, `second-stage/` is a git repo.
- `.planning/research/ARCHITECTURE.md` — modular `src/` layout, data contract, build order, anti-patterns.
- `.planning/research/STACK.md` — pinned versions (PyPI-verified), reproducibility setup, pandas 3.0 trap.
- `.planning/research/SUMMARY.md` — phase rationale, pitfall-to-phase mapping.
- `.planning/phases/01-eda/01-CONTEXT.md` — locked user decisions.
- `.planning/REQUIREMENTS.md` — requirement IDs and definitions.

### Secondary (MEDIUM confidence)
- None required — all Phase 1 claims are verified directly against files/tools or cited from project-level research.

### Tertiary (LOW confidence)
- None.

## Metadata

**Confidence breakdown:**
- Standard stack: HIGH — versions PyPI-verified in STACK.md; venv/pip/Python verified on this machine.
- Architecture: HIGH — layout fully specified in ARCHITECTURE.md; this phase only instantiates the thin slice.
- Data facts (panel shape, dtypes, id space, submission format): HIGH — every claim verified by direct file inspection, not assumed.
- Pitfalls: HIGH — the two correctness-critical ones (header, id alignment) verified against the actual template and the organizers' notebook.

**Research date:** 2026-05-20
**Valid until:** 2026-05-30 (project deadline) — data files are fixed; the only volatile item would be a contest-brief change to the submission format, which the user can confirm.
