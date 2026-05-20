"""Contract tests for the trivial last-value model and the predict layer (SUB-01).

Verifies that `build_march_prediction` emits an 18,657-row `[new_id, rto]` frame
where each store's March-2025 prediction equals its Feb-2025 РТО, and that a
panel missing Feb-2025 rows is rejected (Pitfall 6 guard).
"""

import pandas as pd
import pytest

from src.predict import build_march_prediction


def test_march_rows(panel):
    """The March-2025 prediction is one positive `[new_id, rto]` row per store."""
    pred = build_march_prediction(panel)
    assert len(pred) == 18657, f"expected 18657 rows, got {len(pred)}"
    assert list(pred.columns) == ["new_id", "rto"], f"bad columns: {list(pred.columns)}"
    assert pred["new_id"].is_unique, "duplicate new_id in prediction"
    assert pred["rto"].notna().all(), "NaN in predicted rto"
    assert (pred["rto"] > 0).all(), "non-positive predicted rto"


def test_last_value_equals_feb(panel):
    """Each predicted March-2025 РТО equals that store's Feb-2025 РТО."""
    pred = build_march_prediction(panel).set_index("new_id")["rto"]
    feb = panel.loc[panel["month"] == pd.Period("2025-02", "M")]
    feb = feb.set_index("new_id")["rto"]

    sample_ids = list(pred.index[:: len(pred) // 5])[:5]
    assert len(sample_ids) == 5
    for new_id in sample_ids:
        assert pred.loc[new_id] == feb.loc[new_id], (
            f"store {new_id}: predicted {pred.loc[new_id]} != Feb-2025 {feb.loc[new_id]}"
        )


def test_predict_rejects_missing_feb(panel):
    """A panel with Feb-2025 dropped fails the count guard (Pitfall 6)."""
    broken = panel.loc[panel["month"] != pd.Period("2025-02", "M")].copy()
    with pytest.raises(AssertionError):
        build_march_prediction(broken)
