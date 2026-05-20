"""Contract tests for the canonical tidy panel (DATA-01, DATA-02).

These run against the session-scoped `panel` fixture in `conftest.py`, which
loads `train_2.csv` once and passes it through `to_panel`. The third test
exercises `assert_balanced_panel` directly on a deliberately broken panel.
"""

import pandas as pd

from src.data.clean import assert_balanced_panel


def test_to_panel_schema(panel):
    """The panel has ascii-only column names, a `month` Period, a float `rto`,
    and is sorted by (new_id, month)."""
    assert all(
        c.isascii() for col in panel.columns for c in col
    ), f"non-ascii column names remain: {[c for c in panel.columns if not c.isascii()]}"
    assert "month" in panel.columns
    assert "rto" in panel.columns
    assert str(panel["month"].dtype).startswith("period")
    assert panel["rto"].dtype.kind == "f"
    assert panel.equals(
        panel.sort_values(["new_id", "month"]).reset_index(drop=True)
    ), "panel is not sorted by (new_id, month)"


def test_balanced_panel(panel):
    """The balanced-panel invariant: 18,657 stores x 26 months = 485,082 rows,
    every store present in every month, no nulls in the target."""
    assert len(panel) == 485082
    assert panel["new_id"].nunique() == 18657
    assert panel["month"].nunique() == 26
    assert (panel.groupby("new_id").size() == 26).all()
    assert panel["rto"].notna().all()
    assert panel["month"].min() == pd.Period("2023-01", "M")
    assert panel["month"].max() == pd.Period("2025-02", "M")


def test_assert_balanced_panel_rejects_bad_panel(panel):
    """`assert_balanced_panel` must raise on a panel that violates the invariant
    (here: one row dropped, so the row/month-per-store counts are wrong)."""
    broken = panel.drop(panel.index[0]).reset_index(drop=True)
    try:
        assert_balanced_panel(broken)
    except AssertionError:
        return
    raise AssertionError("assert_balanced_panel accepted a broken panel")
