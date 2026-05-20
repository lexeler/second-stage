"""Raw CSV readers — the only module that touches the source files on disk.

`train_2.csv` has 24 logical columns; 6 header fields are double-quoted because
their names contain commas. pandas' C parser is RFC-4180 compliant and reads
them as single fields — do NOT hand-split on commas (RESEARCH.md Don't Hand-Roll).
"""

import pandas as pd

from src.config import TEMPLATE_CSV, TRAIN_CSV


def load_raw_train(path=TRAIN_CSV) -> pd.DataFrame:
    """Read `train_2.csv` into a raw DataFrame.

    Returns 485,082 data rows and 24 columns (Cyrillic header names intact).
    The Cyrillic->ascii rename and dtype coercion happen in `clean.to_panel`.
    """
    return pd.read_csv(path, encoding="utf-8")


def load_template(path=TEMPLATE_CSV) -> pd.DataFrame:
    """Read the submission template (`test_template.csv`).

    Columns: `new_id`, `rto`. Used by the submission layer to guarantee the
    correct, non-contiguous `new_id` set and ordering by construction.
    """
    return pd.read_csv(path, encoding="utf-8")
