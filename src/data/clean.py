"""The canonical tidy panel — the one data contract every downstream module
consumes (ARCHITECTURE.md Pattern 1).

`to_panel` renames Cyrillic columns to ascii, builds a `month` Period column,
coerces dtypes, sorts by (new_id, month), and guards the result with
`assert_balanced_panel` — the project-wide safety net against silent data
corruption or feature misalignment.
"""

import pandas as pd

from src.config import (
    COLUMN_RENAME,
    FIRST_MONTH,
    LAST_MONTH,
    N_MONTHS,
    N_ROWS,
    N_STORES,
    TARGET,
)

# --------------------------------------------------------------------------
# Column-group definitions — derived explicitly here, never inferred from
# dtypes (Pitfall 4). All names are the ascii values from COLUMN_RENAME.
# --------------------------------------------------------------------------

# Integer columns: identifiers, calendar parts, and the 14 count columns.
INT_COLUMNS = [
    "new_id",
    "year",
    "month_num",
    "population",
    "households",
    "marketplaces_100m",
    "medical_300m",
    "schools_300m",
    "stops_300m",
    "grocery_500m",
    "pyaterochka_500m",
    "n_checkouts",
    "alcohol_license",
    "foot_traffic",
    "car_traffic",
]

# Float columns: the per-check measures, working hours, and the target.
FLOAT_COLUMNS = [
    "avg_promo_items",
    "avg_items",
    "avg_cancellations",
    "work_hours",
    "rto",
]

# Categorical text columns.
CATEGORICAL_COLUMNS = [
    "open_date_cat",
    "area_cat",
    "settlement",
    "region",
]


def assert_balanced_panel(df: pd.DataFrame) -> None:
    """Assert the balanced-panel invariant (DATA-02).

    Raises `AssertionError` if the panel deviates from the verified shape:
    485,082 rows, 18,657 stores, 26 months, exactly 26 rows per store, no nulls
    in the target, and a month range of 2023-01 .. 2025-02.
    """
    assert len(df) == N_ROWS, f"expected {N_ROWS} rows, got {len(df)}"
    assert (
        df["new_id"].nunique() == N_STORES
    ), f"expected {N_STORES} stores, got {df['new_id'].nunique()}"
    assert (
        df["month"].nunique() == N_MONTHS
    ), f"expected {N_MONTHS} months, got {df['month'].nunique()}"
    counts = df.groupby("new_id").size()
    assert (
        counts == N_MONTHS
    ).all(), f"panel not balanced — {(counts != N_MONTHS).sum()} stores != {N_MONTHS} months"
    assert df[TARGET].notna().all(), f"nulls in target column '{TARGET}'"
    assert df["month"].min() == pd.Period(
        FIRST_MONTH, "M"
    ), f"earliest month {df['month'].min()} != {FIRST_MONTH}"
    assert df["month"].max() == pd.Period(
        LAST_MONTH, "M"
    ), f"latest month {df['month'].max()} != {LAST_MONTH}"


def to_panel(df_raw: pd.DataFrame) -> pd.DataFrame:
    """Turn the raw `train_2.csv` DataFrame into the canonical tidy panel.

    Steps: rename Cyrillic->ascii, build the `month` Period, coerce dtypes,
    sort by (new_id, month), assert the balanced-panel invariant.
    """
    df = df_raw.rename(columns=COLUMN_RENAME)

    # A rename that matched nothing must fail loudly (Pitfall 3).
    leftover = [c for c in df.columns if not c.isascii()]
    assert not leftover, f"rename left Cyrillic cols: {leftover}"

    # Coerce the calendar columns to int64 *before* constructing `month`
    # (WR-04). `pd.to_datetime` on a raw null/non-numeric `year`/`month_num`
    # raises a context-free error; the explicit cast fails first with the
    # offending column named (Pitfall 4).
    for col in ("year", "month_num"):
        df[col] = df[col].astype("int64")

    # Build the `month` Period column from year + month_num.
    df["month"] = pd.PeriodIndex(
        pd.to_datetime(dict(year=df["year"], month=df["month_num"], day=1)),
        freq="M",
    )

    # Coerce dtypes explicitly (Pitfall 4).
    for col in INT_COLUMNS:
        df[col] = df[col].astype("int64")
    for col in FLOAT_COLUMNS:
        df[col] = df[col].astype("float64")
    for col in CATEGORICAL_COLUMNS:
        df[col] = df[col].astype("category")

    df = df.sort_values(["new_id", "month"]).reset_index(drop=True)

    assert_balanced_panel(df)
    return df
