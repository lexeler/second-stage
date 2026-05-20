"""Predict layer — builds the March-2025 prediction the submission writer consumes.

`build_march_prediction` is the predict-layer entry point that the pipeline
driver calls. For the Phase-1 trivial model it delegates to the last-value
model. The signature `(panel) -> DataFrame[new_id, rto]` is the stable contract:
Phases 3-4 replace the body with a feature matrix + trained model without
changing this interface.
"""

import pandas as pd

from src.model import predict_last_value


def build_march_prediction(panel: pd.DataFrame) -> pd.DataFrame:
    """Build the March-2025 РТО prediction, one row per store.

    Phase 1 trivial model — March-2025 РТО = each store's Feb-2025 РТО.
    Phases 3-4 replace this with a feature matrix + trained model; the
    signature `(panel) -> DataFrame[new_id, rto]` is the stable contract.

    Args:
        panel: the canonical tidy panel.

    Returns:
        A DataFrame with columns `["new_id", "rto"]`, one row per store.
    """
    return predict_last_value(panel)
