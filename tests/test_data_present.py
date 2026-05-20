"""Contract tests for raw data presence (SETUP-04).

Goes RED until Task 2 copies the source files into data/raw/, then GREEN.
"""

import pathlib

REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]


def _line_count(path: pathlib.Path) -> int:
    with open(path, encoding="utf-8") as f:
        return sum(1 for _ in f)


def test_raw_files_present():
    """data/raw/ holds train_2.csv (485083 lines) and test_template.csv (18658 lines)."""
    train = REPO_ROOT / "data" / "raw" / "train_2.csv"
    template = REPO_ROOT / "data" / "raw" / "test_template.csv"

    assert train.exists(), f"missing {train}"
    assert template.exists(), f"missing {template}"

    assert _line_count(train) == 485083, "train_2.csv wrong line count"
    assert _line_count(template) == 18658, "test_template.csv wrong line count"
