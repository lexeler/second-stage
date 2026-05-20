"""Shared pytest fixtures for the X5 RTO project test suite.

The `panel` fixture loads the tidy long-format panel once per session so the
86 MB train CSV is not re-read by every test. It depends on `src.data.clean`
and `src.data.load`, which land in Plan 02 — until then the import is guarded
so test collection does not error.
"""

import pathlib

import pytest


@pytest.fixture(scope="session")
def repo_root() -> pathlib.Path:
    """Absolute path to the project root."""
    return pathlib.Path(__file__).resolve().parents[1]


@pytest.fixture(scope="session")
def panel():
    """The canonical tidy long-format panel, loaded once per session.

    Deferred import: `src.data.clean` / `src.data.load` are created in Plan 02.
    Importing them at module top would break collection for the whole suite
    before Plan 02 lands, so the import happens inside the fixture body and
    skips cleanly if the modules are not yet present.
    """
    try:
        from src.data.clean import to_panel
        from src.data.load import load_raw_train
    except ImportError:
        pytest.skip("Plan 02 not yet landed (src.data.clean / src.data.load missing)")

    from src.config import TRAIN_CSV

    df_raw = load_raw_train(TRAIN_CSV)
    return to_panel(df_raw)
