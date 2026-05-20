"""Trivial last-value model — the Phase-1 forecast.

`predict_last_value` is a pure function: it takes the canonical tidy panel and
returns each store's last observed (Feb-2025) РТО as the March-2025 prediction.
No training, no randomness. Phases 3-4 replace this with a feature matrix fed to
a trained gradient-boosting model; the `(panel) -> DataFrame[new_id, rto]`
signature is the stable contract the predict layer depends on.
"""

import pandas as pd

from src.config import EXPECTED_SUBMISSION_ROWS, LAST_MONTH, TARGET


def predict_last_value(panel: pd.DataFrame, last_month: str = LAST_MONTH) -> pd.DataFrame:
    """March-2025 РТО := each store's РТО at `last_month` (Feb-2025).

    Args:
        panel: the canonical tidy panel (columns include `new_id`, `month`,
            `rto`; `month` is a Period[M]).
        last_month: the month whose РТО is carried forward, as `YYYY-MM`.

    Returns:
        A DataFrame with exactly the columns `["new_id", "rto"]` and one row
        per store.

    Raises:
        AssertionError: if `last_month` is not present for exactly
            `EXPECTED_SUBMISSION_ROWS` stores (Pitfall 6 guard).
    """
    last = panel.loc[
        panel["month"] == pd.Period(last_month, "M"), ["new_id", TARGET]
    ].copy()
    assert len(last) == EXPECTED_SUBMISSION_ROWS, (
        f"expected {EXPECTED_SUBMISSION_ROWS} stores at {last_month}, got {len(last)}"
    )
    last = last.rename(columns={TARGET: "rto"})  # no-op if TARGET == "rto"
    return last.reset_index(drop=True)
