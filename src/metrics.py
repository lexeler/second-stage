"""Evaluation metrics — defined once, imported everywhere.

`mape()` is defined here in Phase 1 and wired into time-based CV in Phase 2.
"""

import numpy as np


def mape(y_true, y_pred) -> float:
    """Mean Absolute Percentage Error, as a percentage.

    MAPE = mean(|y_true - y_pred| / y_true) * 100.

    This is the standard definition with no clipping or epsilon floor. The РТО
    target is strictly positive (verified: min 1.18M), so the denominator never
    hits zero. Phase 2 (VALID-02) confirms this exact definition against the
    competition task brief before it is wired into cross-validation.
    """
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    return float(np.mean(np.abs((y_true - y_pred) / y_true)) * 100.0)
