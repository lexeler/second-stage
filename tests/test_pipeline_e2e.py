"""Phase-level end-to-end test (SUB-04).

This test is the deliberate RED phase target. It runs the full pipeline driver
`scripts/run_pipeline.py`, which does not exist until Plan 03 closes the thin
vertical slice. It carries NO skip marker — it must visibly FAIL until then.
"""

import pathlib
import subprocess
import sys

REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]


def test_end_to_end_submission():
    """run_pipeline.py produces a valid data/test.csv submission."""
    # Use the interpreter running the tests (WR-03) — a hardcoded
    # `.venv/bin/python` breaks on CI runners, conda, and Windows layouts.
    result = subprocess.run(
        [sys.executable, "scripts/run_pipeline.py"],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, (
        f"run_pipeline.py exited {result.returncode}\n"
        f"stdout:\n{result.stdout}\nstderr:\n{result.stderr}"
    )

    submission = REPO_ROOT / "data" / "test.csv"
    assert submission.exists(), "data/test.csv was not produced"

    with open(submission, encoding="utf-8") as f:
        lines = f.read().splitlines()
    assert len(lines) == 18658, f"expected 18658 lines, got {len(lines)}"
    assert lines[0] == "new_id,rto", f"bad header line: {lines[0]!r}"

    assert submission.stat().st_size < 1_000_000, "submission file >= 1 MB"
