"""Validate the dashboard time aggregation and the interactive budget planner."""

from pathlib import Path
import shutil

import pandas as pd
import pytest

pytest.importorskip("streamlit", minversion="1.53.0")
from streamlit.testing.v1 import AppTest

from app import aggregate_energy

ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.parametrize(
    "granularity,dates,totals",
    [
        ("Daily", ["2026-01-04", "2026-01-05", "2026-02-01"], [3, 4, 8]),
        ("Weekly", ["2025-12-29", "2026-01-05", "2026-01-26"], [3, 4, 8]),
        ("Monthly", ["2026-01-01", "2026-02-01"], [7, 8]),
    ],
)
def test_time_aggregation(granularity, dates, totals):
    """Energy must be conserved when grouping several households across periods."""
    frame = pd.DataFrame({
        "date": ["2026-01-04", "2026-01-04", "2026-01-05", "2026-02-01"],
        "consumption_kwh": [1.0, 2.0, 4.0, 8.0],
    })
    result = aggregate_energy(frame, granularity)
    assert result["period"].dt.strftime("%Y-%m-%d").tolist() == dates
    assert result["consumption_kwh"].tolist() == totals
    assert result["consumption_kwh"].sum() == frame["consumption_kwh"].sum()


@pytest.mark.parametrize(
    "limit,expected,element",
    [(1000.0, "Within budget", "success"),
     (800.0, "Near budget limit", "warning"),
     (500.0, "Over budget by", "error")],
)
def test_budget_interaction(limit, expected, element):
    """The same 250 kWh bill must change status when the spending limit changes."""
    at = AppTest.from_file(str(ROOT / "app.py"), default_timeout=40).run()
    at.radio[0].set_value("Bills & Tariffs").run()
    assert not at.exception
    at.number_input(key="monthly_budget").set_value(limit).run()
    assert not at.exception
    assert any(expected in item.value for item in getattr(at, element))
    metrics = {m.label: m.value for m in at.metric}
    assert metrics["Simulated bill"] == "727.38 TL"
    assert metrics["Budget used"] == f"{727.38 / limit * 100:,.1f}%"


def create_demo(tmp_path, daily=True):
    """Use a tiny deterministic dataset independent of untracked generated files."""
    script = tmp_path / "app.py"
    shutil.copyfile(ROOT / "app.py", script)
    data = tmp_path / "data"
    data.mkdir()
    pd.DataFrame({
        "household_id": [1, 2], "month": ["2026-01", "2026-01"],
        "consumption_kwh": [8.0, 7.0], "recorded_days": [2, 2], "anomaly_days": [0, 0],
    }).to_csv(data / "monthly_consumption.csv", index=False)
    if daily:
        pd.DataFrame({
            "date": ["2026-01-04", "2026-01-05", "2026-01-04", "2026-01-05"],
            "household_id": [1, 1, 2, 2], "consumption_kwh": [3.0, 5.0, 2.0, 5.0],
        }).to_csv(data / "daily_consumption.csv", index=False)
    return AppTest.from_file(str(script), default_timeout=40).run()


def test_overview_filter_interaction(tmp_path):
    """Switch between data resolutions using the actual dashboard widget."""
    at = create_demo(tmp_path)
    assert not at.exception
    for resolution, count in [("Daily", 2), ("Weekly", 2), ("Monthly", 1)]:
        at.selectbox(key="overview_granularity").set_value(resolution).run()
        assert not at.exception
        assert any(f"{count} recorded {resolution.lower()} periods" in c.value for c in at.caption)
        assert any(m.label == "Total energy" and m.value == "15.0 kWh" for m in at.metric)


def test_missing_daily_file(tmp_path):
    """A missing daily dataset must not prevent the monthly overview from rendering."""
    at = create_demo(tmp_path, daily=False)
    assert not at.exception
    at.selectbox(key="overview_granularity").set_value("Daily").run()
    assert not at.exception
    assert any("Choose Monthly" in m.value for m in at.info)
    at.selectbox(key="overview_granularity").set_value("Monthly").run()
    assert not at.exception
    assert any("1 recorded monthly periods" in c.value for c in at.caption)
