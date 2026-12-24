"""Unit tests and real Streamlit widget interactions for the appliance calculator."""

from pathlib import Path

import pytest

from src.appliance_calculator import calculate_appliance_consumption
from src.tariffs import compare_tariffs

ROOT = Path(__file__).resolve().parents[1]
AIR_CONDITIONER = {"name": "Air conditioner", "watt": 1500, "hours": 4, "count": 2}


def test_energy_formula_and_quantity():
    """1500 W x 4 hours x 2 devices is 12 kWh/day, or 360 kWh per 30 days."""
    frame = calculate_appliance_consumption([AIR_CONDITIONER])
    assert frame.iloc[0]["Daily energy (kWh)"] == 12
    assert frame.iloc[0]["Period energy (kWh)"] == 360


def test_multiple_devices_and_period():
    """Sum unrounded device results before calculating the household bill."""
    lamp = {"name": "Lamp", "watt": 15, "hours": 6, "count": 5}
    frame = calculate_appliance_consumption([AIR_CONDITIONER, lamp], 31)
    assert frame["Period energy (kWh)"].sum() == pytest.approx(385.95)


def test_empty_and_zero_hours():
    assert calculate_appliance_consumption([]).empty
    assert calculate_appliance_consumption([{**AIR_CONDITIONER, "hours": 0}]).iloc[0]["Period energy (kWh)"] == 0


@pytest.mark.parametrize("key,value", [
    ("name", ""), ("count", 0), ("count", 1.5), ("count", True),
    ("watt", -100), ("watt", float("nan")), ("hours", 25), ("hours", float("inf")),
])
def test_invalid_appliances(key, value):
    with pytest.raises(ValueError):
        calculate_appliance_consumption([{**AIR_CONDITIONER, key: value}])


@pytest.mark.parametrize("days", [0, 32, 2.5])
def test_invalid_billing_days(days):
    with pytest.raises(ValueError):
        calculate_appliance_consumption([AIR_CONDITIONER], days)


def open_calculator():
    pytest.importorskip("streamlit", minversion="1.53.0")
    from streamlit.testing.v1 import AppTest
    at = AppTest.from_file(str(ROOT / "app.py"), default_timeout=40).run()
    at.radio[0].set_value("Appliance Calculator").run()
    assert not at.exception
    return at


def metrics(at):
    return {m.label: m.value for m in at.metric}


def test_appliance_navigation_and_days():
    at = open_calculator()
    assert at.title[0].value == "Appliance calculator"
    assert metrics(at)["Period energy"] == "99.8 kWh"
    at.number_input(key="appliance_days").set_value(31).run()
    assert not at.exception
    assert metrics(at)["Period energy"] == "103.1 kWh"
    expected = compare_tariffs(3.325 * 31)[0]["total"]
    assert metrics(at)["Estimated bill"] == f"{expected:,.2f} TL"


def test_appliance_clear_add_remove():
    at = open_calculator()
    at.button(key="appliance_clear").click().run()
    assert not at.exception
    assert any("Add an appliance" in m.value for m in at.info)
    at.text_input(key="appliance_name_Custom appliance").set_value("Test appliance")
    at.number_input(key="appliance_power_Custom appliance").set_value(1500.0)
    at.number_input(key="appliance_hours_Custom appliance").set_value(4.0)
    at.number_input(key="appliance_quantity").set_value(2)
    next(b for b in at.button if b.label == "Add appliance").click().run()
    assert not at.exception
    assert metrics(at)["Daily energy"] == "12.0 kWh"
    assert metrics(at)["Period energy"] == "360.0 kWh"
    at.button(key="appliance_remove").click().run()
    assert not at.exception
    assert any("Add an appliance" in m.value for m in at.info)
