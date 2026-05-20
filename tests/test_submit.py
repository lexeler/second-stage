"""Contract tests for the submission writer and format validator (SUB-02, SUB-03).

Verifies that `write_submission` builds `test.csv` by joining onto the template
(correct `new_id` membership and order), that misalignment is caught loudly, and
that `validate_submission` enforces header, row count, no-NaN, positivity,
uniqueness, and size.
"""

import pandas as pd
import pytest

from src.config import TEMPLATE_CSV
from src.predict import build_march_prediction
from src.submit import validate_submission, write_submission


def test_join_alignment(panel, tmp_path):
    """The submission's `new_id` set and order match the template's."""
    pred = build_march_prediction(panel)
    out_path = tmp_path / "test.csv"
    write_submission(pred, out_path, TEMPLATE_CSV)

    out = pd.read_csv(out_path, encoding="utf-8")
    template = pd.read_csv(TEMPLATE_CSV, usecols=["new_id"], encoding="utf-8")

    assert len(out) == 18657, f"expected 18657 rows, got {len(out)}"
    assert set(out["new_id"]) == set(template["new_id"]), "new_id set mismatch"
    assert list(out["new_id"]) == list(template["new_id"]), "new_id order mismatch"


def test_validate_submission(panel, tmp_path):
    """A freshly written submission passes the validator and has 18,658 lines."""
    pred = build_march_prediction(panel)
    out_path = tmp_path / "test.csv"
    write_submission(pred, out_path, TEMPLATE_CSV)

    validate_submission(out_path)  # must not raise

    with open(out_path, encoding="utf-8") as f:
        lines = f.read().splitlines()
    assert len(lines) == 18658, f"expected 18658 lines, got {len(lines)}"
    assert lines[0] == "new_id,rto", f"bad header line: {lines[0]!r}"


def test_validate_rejects_missing_header(tmp_path):
    """A CSV written without the `new_id,rto` header is rejected."""
    bad_path = tmp_path / "no_header.csv"
    df = pd.DataFrame({"new_id": [0, 1, 2], "rto": [1.0, 2.0, 3.0]})
    df.to_csv(bad_path, index=False, header=False)
    with pytest.raises(AssertionError):
        validate_submission(bad_path)


def test_write_rejects_id_misalignment(panel, tmp_path):
    """A prediction missing some store ids fails the left-join no-NaN assert."""
    pred = build_march_prediction(panel).iloc[:-10].copy()
    out_path = tmp_path / "test.csv"
    with pytest.raises(AssertionError):
        write_submission(pred, out_path, TEMPLATE_CSV)
