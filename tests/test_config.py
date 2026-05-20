"""Contract tests for src/config.py (SETUP-03)."""

import pathlib


def test_seed_and_paths():
    """config exposes a single integer SEED and centralized Path constants."""
    from src.config import RAW_DIR, SEED, SUBMISSION_CSV, TEMPLATE_CSV, TRAIN_CSV

    assert isinstance(SEED, int)
    assert SEED == 42

    assert isinstance(TRAIN_CSV, pathlib.Path)
    assert isinstance(TEMPLATE_CSV, pathlib.Path)
    assert TRAIN_CSV.name == "train_2.csv"
    assert TEMPLATE_CSV.name == "test_template.csv"

    # RAW_DIR and SUBMISSION_CSV are also Path objects.
    assert isinstance(RAW_DIR, pathlib.Path)
    assert isinstance(SUBMISSION_CSV, pathlib.Path)


def test_column_rename_map():
    """COLUMN_RENAME is the exact 24-entry Cyrillic->ascii dict."""
    from src.config import COLUMN_RENAME

    assert isinstance(COLUMN_RENAME, dict)
    assert len(COLUMN_RENAME) == 24
    assert COLUMN_RENAME["new_id"] == "new_id"
    assert COLUMN_RENAME["РТО"] == "rto"  # "РТО" -> "rto"
