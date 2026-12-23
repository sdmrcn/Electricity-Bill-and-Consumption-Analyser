"""Smoke and interaction tests for the optional Streamlit interface."""

from pathlib import Path
import shutil

import pytest

pytest.importorskip("streamlit", minversion="1.53.0")
from streamlit.testing.v1 import AppTest

from src.tariffs import calculate_savings, calculate_time_of_use_bill, compare_tariffs

ROOT = Path(__file__).resolve().parents[1]
PAGES = [
    "Overview", "Consumption Analysis", "Bills & Tariffs", "Energy Savings",
    "Model Performance", "Anomaly Detection",
]


def open_page(page="Overview", script=None):
    at = AppTest.from_file(str(script or ROOT / "app.py"), default_timeout=40).run()
    assert not at.exception
    if page != "Overview":
        at.radio[0].set_value(page).run()
        assert not at.exception
    return at


@pytest.mark.parametrize("page", PAGES)
def test_dashboard_navigation(page):
    at = open_page(page)
    assert len(at.title) == 1


def get_metric(at, label):
    return next(m.value for m in at.metric if m.label == label)


def test_bill_comparison_250_kwh():
    at = open_page("Bills & Tariffs")
    assert get_metric(at, "Lowest simulated bill") == "727.38 TL"
    assert get_metric(at, "Best tariff") == "Six-Tier Tariff"
    assert get_metric(at, "Highest simulated bill") == "1,357.50 TL"


def test_bill_comparison_dynamic():
    at = open_page("Bills & Tariffs")
    at.number_input[0].set_value(620.0).run()
    assert not at.exception
    expected = compare_tariffs(620.0)
    assert get_metric(at, "Lowest simulated bill") == f"{expected[0]['total']:,.2f} TL"


def test_zero_consumption_tie():
    at = open_page("Bills & Tariffs")
    at.number_input[0].set_value(0.0).run()
    assert not at.exception
    assert get_metric(at, "Lowest simulated bill") == "0.00 TL"
    assert get_metric(at, "Best tariff") == "Tie"


def test_time_of_use_custom_periods():
    at = open_page("Bills & Tariffs")
    at.number_input[1].set_value(10.0)
    at.number_input[2].set_value(20.0)
    at.number_input[3].set_value(30.0).run()
    assert not at.exception
    expected = calculate_time_of_use_bill(10, 20, 30)
    assert get_metric(at, "Total consumption") == "60.0 kWh"
    assert get_metric(at, "Total bill") == f"{expected['total']:,.2f} TL"


@pytest.mark.parametrize("reduction", [0, 40, 100])
def test_savings_interaction(reduction):
    at = open_page("Energy Savings")
    at.slider[0].set_value(reduction).run()
    assert not at.exception
    expected = calculate_savings(250, reduction, "tiered")
    assert get_metric(at, "Monthly saving") == f"{expected['monthly_saving']:,.2f} TL"


def test_missing_generated_files(tmp_path):
    # The calculation engine stays available even without local CSV/model outputs.
    script = tmp_path / "app.py"
    shutil.copyfile(ROOT / "app.py", script)
    at = open_page(script=script)
    assert any("not available" in m.value for m in at.info)
    at.radio[0].set_value("Bills & Tariffs").run()
    assert not at.exception
    assert get_metric(at, "Lowest simulated bill") == "727.38 TL"
    at.radio[0].set_value("Model Performance").run()
    assert not at.exception
    assert any("not available" in m.value for m in at.info)
    at.radio[0].set_value("Anomaly Detection").run()
    assert not at.exception
    assert any("not available" in m.value for m in at.info)
