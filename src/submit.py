"""Submission layer — write `test.csv` by joining onto the template, then validate.

The single most important submission-correctness pattern (RESEARCH.md Pattern 2):
never construct `new_id` values; build the submission by left-joining the
prediction onto a fresh read of the provided template. The `new_id` space is
non-contiguous (0…21745 with gaps) — `range`/`arange` id generation is silently
wrong. `validate_submission` is the format gate run on every submission from
Phase 1 onward.

CRITICAL: the submission MUST carry the `new_id,rto` header (verified against
the real template and the organizers' sample_solution.ipynb). The ROADMAP
"без заголовка" wording is wrong — do not follow it.
"""

import os

import pandas as pd

from src.config import (
    EXPECTED_SUBMISSION_ROWS,
    MAX_SUBMISSION_BYTES,
    SUBMISSION_COLUMNS,
    SUBMISSION_CSV,
    TEMPLATE_CSV,
)


def write_submission(
    pred: pd.DataFrame,
    out_path=SUBMISSION_CSV,
    template_path=TEMPLATE_CSV,
) -> None:
    """Write a format-valid `test.csv` by joining `pred` onto the template.

    Reads the template fresh, left-joins `pred` on `new_id` with a one-to-one
    validation, asserts no `rto` is NaN after the join (misalignment guard),
    writes the CSV with the `new_id,rto` header kept and no index column, then
    runs `validate_submission`.

    DESTRUCTIVE DEFAULT (WR-02): `out_path` defaults to `SUBMISSION_CSV`, the
    tracked repo-level `data/test.csv`. Calling `write_submission(pred)` with no
    `out_path` OVERWRITES that committed file. Callers that only want to
    materialise a frame elsewhere (e.g. a CV-scoring helper) MUST pass an
    explicit `out_path` — typically a `tmp_path` in tests.

    Args:
        pred: prediction frame with columns `["new_id", "rto"]`.
        out_path: destination path for the submission CSV. Defaults to the
            committed `data/test.csv` — see the destructive-default note above.
        template_path: path to the submission template (provides `new_id`).

    Raises:
        AssertionError: if any store has no prediction after the left join, or
            the joined row count is not `EXPECTED_SUBMISSION_ROWS`.
    """
    template = pd.read_csv(template_path, usecols=["new_id"], encoding="utf-8")
    # Explicit, symmetric id-set alignment check (WR-01). Catches both a
    # template id missing from `pred` and a `pred` id absent from the template
    # (the latter is silently dropped by the left join below).
    missing = set(template["new_id"]) - set(pred["new_id"])
    extra = set(pred["new_id"]) - set(template["new_id"])
    assert not missing and not extra, (
        f"id mismatch: {len(missing)} template ids absent from pred, "
        f"{len(extra)} pred ids absent from template"
    )
    out = template.merge(pred, on="new_id", how="left", validate="one_to_one")
    assert out["rto"].notna().all(), (
        "new_id misalignment — some stores have no prediction"
    )
    assert len(out) == EXPECTED_SUBMISSION_ROWS, (
        f"expected {EXPECTED_SUBMISSION_ROWS} rows, got {len(out)}"
    )
    out.to_csv(out_path, index=False)  # index=False, header KEPT (Pitfall 1)
    validate_submission(out_path)


def validate_submission(path=SUBMISSION_CSV) -> None:
    """Assert that the file at `path` is a format-valid submission (SUB-03).

    Checks: columns are exactly `new_id,rto`, exactly `EXPECTED_SUBMISSION_ROWS`
    data rows, no NaN in `rto`, all `rto` > 0, unique `new_id`, file size below
    `MAX_SUBMISSION_BYTES`, and the first physical line is `new_id,rto`.

    DEFAULT TARGET (WR-02): `path` defaults to `SUBMISSION_CSV` — calling
    `validate_submission()` with no argument validates the *committed*
    repo-level `data/test.csv`. Pass an explicit `path` to validate any other
    file (e.g. a freshly written `tmp_path` submission in tests).

    Args:
        path: submission CSV to validate. Defaults to the committed
            `data/test.csv` — see the default-target note above.

    Raises:
        AssertionError: on any format violation.
    """
    df = pd.read_csv(path, encoding="utf-8")
    assert list(df.columns) == SUBMISSION_COLUMNS, f"bad header: {list(df.columns)}"
    assert len(df) == EXPECTED_SUBMISSION_ROWS, (
        f"expected {EXPECTED_SUBMISSION_ROWS} data rows, got {len(df)}"
    )
    assert df["rto"].notna().all(), "NaN in rto"
    assert (df["rto"] > 0).all(), "non-positive rto"
    assert df["new_id"].is_unique, "duplicate new_id"
    size = os.path.getsize(path)
    assert size < MAX_SUBMISSION_BYTES, f"file >= 1 MB ({size} bytes)"
    # First physical line must be the header (Pitfall 1 — explicit check).
    with open(path, encoding="utf-8") as f:
        first_line = f.readline().strip()
    assert first_line == "new_id,rto", f"missing/wrong header line: {first_line!r}"
    print(f"submission OK: {len(df)} rows, {size} bytes")
