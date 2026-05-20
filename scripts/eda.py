"""Light EDA — a standalone, print-first inventory of the tidy panel (DATA-03).

CONTEXT.md locks EDA as "lightweight, separate script, no heavy plotting." This
script is a read-only consumer of the canonical panel from `src.data.clean`. It
prints six sections that inform Phase 3 feature design, and mirrors the same
report to `experiments/eda_report.txt`.

Run:  python scripts/eda.py
"""

import sys
from pathlib import Path

import pandas as pd

# Allow `python scripts/eda.py` from the project root by putting the repo on
# the path (the script imports the `src` package directly).
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.config import EXPERIMENTS_DIR  # noqa: E402
from src.data.clean import to_panel  # noqa: E402
from src.data.load import load_raw_train  # noqa: E402

# Columns whose value is expected to change month-to-month (the "unknown for
# March 2025" set) vs a sample of columns expected to be static per store.
MONTHLY_COLUMNS = ["avg_promo_items", "avg_items", "avg_cancellations", "work_hours"]
STATIC_SAMPLE = ["region", "population", "n_checkouts", "schools_300m"]


def _section(title: str) -> str:
    """A clearly labelled section header line."""
    return f"\n{'=' * 70}\n{title}\n{'=' * 70}"


def build_report(panel: pd.DataFrame) -> str:
    """Build the six-section light EDA report as one text block."""
    lines: list[str] = []

    def emit(text: str = "") -> None:
        lines.append(text)

    emit("LIGHT EDA REPORT — X5 RTO panel (DATA-03)")

    # 1. Panel shape confirmation -------------------------------------------
    emit(_section("PANEL SHAPE CONFIRMATION"))
    per_store = panel.groupby("new_id").size()
    emit(f"rows           : {len(panel)}")
    emit(f"n_stores       : {panel['new_id'].nunique()}")
    emit(f"n_months       : {panel['month'].nunique()}")
    emit(f"month range    : {panel['month'].min()} .. {panel['month'].max()}")
    emit(
        f"rows per store : min={per_store.min()} max={per_store.max()} "
        f"all_eq_26={(per_store == 26).all()}"
    )

    # 2. RTO distribution ---------------------------------------------------
    emit(_section("RTO DISTRIBUTION"))
    rto = panel["rto"]
    emit(f"min    : {rto.min():,.2f}")
    emit(f"max    : {rto.max():,.2f}")
    emit(f"mean   : {rto.mean():,.2f}")
    emit(f"median : {rto.median():,.2f}")
    emit(f"std    : {rto.std():,.2f}")
    emit(f"skew   : {rto.skew():,.4f}")
    emit("quantiles:")
    for q in (0.01, 0.05, 0.25, 0.50, 0.75, 0.95, 0.99):
        emit(f"  {int(q * 100):>3d}% : {rto.quantile(q):,.2f}")

    # 3. Categorical cardinalities -----------------------------------------
    emit(_section("CATEGORICAL CARDINALITY"))
    for col in ["region", "settlement", "open_date_cat", "area_cat"]:
        emit(f"{col:<16s}: {panel[col].nunique()} unique")

    # 4. Network monthly trend ---------------------------------------------
    emit(_section("NETWORK MONTHLY TREND (sum / mean RTO per month)"))
    trend = panel.groupby("month")["rto"].agg(["sum", "mean"]).sort_index()
    emit(f"{'month':<10s}{'sum_rto':>22s}{'mean_rto':>20s}")
    for month, row in trend.iterrows():
        emit(f"{str(month):<10s}{row['sum']:>22,.0f}{row['mean']:>20,.2f}")
    emit(f"({len(trend)} months)")

    # 5. Missing-value audit -----------------------------------------------
    emit(_section("MISSING-VALUE AUDIT (null count per column)"))
    nulls = panel.isna().sum()
    for col, n in nulls.items():
        emit(f"{col:<20s}: {n}")
    emit(f"total nulls across all {len(panel.columns)} columns: {int(nulls.sum())}")

    # 6. Monthly-varying vs static check -----------------------------------
    emit(_section("MONTHLY-VARYING VS STATIC CHECK"))
    emit("(count of stores whose value changes over the 26 months)")
    emit("expected MONTHLY columns:")
    for col in MONTHLY_COLUMNS:
        varies = (panel.groupby("new_id")[col].nunique() > 1).sum()
        emit(f"  {col:<20s}: {varies} of {panel['new_id'].nunique()} stores vary")
    emit("sample of expected STATIC columns:")
    for col in STATIC_SAMPLE:
        varies = (panel.groupby("new_id")[col].nunique() > 1).sum()
        emit(f"  {col:<20s}: {varies} of {panel['new_id'].nunique()} stores vary")

    emit("")
    return "\n".join(lines)


def main() -> int:
    """Load the panel once, build the report, print it, and persist it."""
    panel = to_panel(load_raw_train())
    report = build_report(panel)

    print(report)

    EXPERIMENTS_DIR.mkdir(parents=True, exist_ok=True)
    out_path = EXPERIMENTS_DIR / "eda_report.txt"
    out_path.write_text(report, encoding="utf-8")
    print(f"\n[eda] report written to {out_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
