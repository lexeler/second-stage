"""Phase-1 feature stub — lag-1 of РТО per store.

This is a deliberately thin stub (ARCHITECTURE.md Build Order: Phase 1 =
"minimal build, 1-2 lags only"). `rto_lag1` is computed for inspection during
EDA and is NOT consumed by the Phase-1 trivial last-value model. The full
leak-safe feature layer (lags, rolling means, growth/trend, seasonality,
geo/social features) lands in Phase 3, which replaces this module.
"""

import pandas as pd


def build_features(panel: pd.DataFrame) -> pd.DataFrame:
    """Return a copy of the panel with a single `rto_lag1` column added.

    `rto_lag1` is each store's previous-month РТО (`groupby("new_id").shift(1)`).
    Phase-1 stub for inspection only — the trivial model does not use it.
    """
    df = panel.copy()
    df["rto_lag1"] = df.groupby("new_id")["rto"].shift(1)
    return df
