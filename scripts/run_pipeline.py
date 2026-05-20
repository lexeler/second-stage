"""End-to-end pipeline driver — load -> clean -> predict -> submit.

This is a thin driver: it contains NO business logic (ARCHITECTURE.md: "scripts
are thin drivers"). It only calls the layer entry points in order, producing a
format-valid `data/test.csv` the user can upload to Яндекс.Контест. This driver
is also the skeleton of the Task B reproducible notebook built in Phase 6.

Run:
    .venv/bin/python scripts/run_pipeline.py
"""

import sys
from pathlib import Path

# Make the `src` package importable when this file is run as a script
# (`python scripts/run_pipeline.py`). Unlike pytest, a plain script run does not
# put the project root on sys.path, so add it explicitly before any src import.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.config import set_seed  # noqa: E402 — must follow the sys.path bootstrap
from src.data.clean import to_panel  # noqa: E402
from src.data.load import load_raw_train  # noqa: E402
from src.predict import build_march_prediction  # noqa: E402
from src.submit import write_submission  # noqa: E402


def run_pipeline() -> None:
    """Run the full vertical slice and write a validated `data/test.csv`."""
    set_seed()  # single seed source — no randomness in the trivial model, but
    # the reproducibility discipline starts here.
    panel = to_panel(load_raw_train())  # load + clean to the canonical panel
    pred = build_march_prediction(panel)  # trivial last-value March-2025 forecast
    write_submission(pred)  # join onto the template, write + validate test.csv
    print("pipeline complete — data/test.csv written and validated")


if __name__ == "__main__":
    run_pipeline()
