
import pytest

from src.tariffs import (
    calculate_tiered_energy,
    calculate_tariff_bill,
    calculate_time_of_use_bill,
    compare_tariffs,
    calculate_savings,
)


@pytest.mark.parametrize(
    "kwh, expected",
    [
        (0, 0),
        (50, 75),
        (100, 150),
        (150, 250),
        (200, 350),
        (300, 600),
        (500, 1200),
        (620, 1650),
        (750, 2137.5),
        (850, 2587.5),
        (1000, 3262.5),
    ]
)
def test_tiered_energy(kwh, expected):

    cost, breakdown = calculate_tiered_energy(kwh)

    assert float(cost) == pytest.approx(expected)

    assert sum(
        item["consumption_kwh"]
        for item in breakdown
    ) == pytest.approx(kwh)


def test_full_bill_620_kwh():

    bill = calculate_tariff_bill(620, "tiered")

    assert bill["energy_cost"] == 1650.00
    assert bill["distribution_fee"] == 403.00
    assert bill["consumption_tax"] == 82.50
    assert bill["subtotal"] == 2135.50
    assert bill["vat"] == 213.55
    assert bill["total"] == 2349.05


@pytest.mark.parametrize(
    "tariff",
    ["fixed", "tiered", "residential", "commercial"]
)
def test_zero_consumption(tariff):

    result = calculate_tariff_bill(0, tariff)

    assert result["total"] == 0


@pytest.mark.parametrize(
    "value",
    [-1, float("nan"), float("inf"), "invalid"]
)
def test_invalid_consumption(value):

    with pytest.raises(ValueError):
        calculate_tariff_bill(value)


def test_invalid_tariff():

    with pytest.raises(ValueError):
        calculate_tariff_bill(100, "unknown")


def test_fixed_tariff():

    bill = calculate_tariff_bill(100, "fixed")

    assert bill["energy_cost"] == 275.00


def test_residential_tariff():

    bill = calculate_tariff_bill(100, "residential")

    assert bill["energy_cost"] == 225.00


def test_commercial_tariff():

    bill = calculate_tariff_bill(100, "commercial")

    assert bill["energy_cost"] == 350.00


def test_time_of_use():

    bill = calculate_time_of_use_bill(
        day_kwh=100,
        peak_kwh=50,
        night_kwh=50
    )

    assert bill["consumption_kwh"] == 200

    assert bill["energy_cost"] == 537.50


def test_invalid_time_of_use():

    with pytest.raises(ValueError):
        calculate_time_of_use_bill(100, -20, 50)


def test_tariff_comparison():

    results = compare_tariffs(620)

    assert len(results) == 5

    totals = [item["total"] for item in results]

    assert totals == sorted(totals)


def test_comparison_equal_consumption():

    results = compare_tariffs(620)

    for result in results:

        assert result["consumption_kwh"] == (
            pytest.approx(620)
        )


def test_savings():

    result = calculate_savings(620, 15)

    assert result["reduced_kwh"] == 527

    assert result["saved_kwh"] == 93

    assert result["monthly_saving"] > 0

    assert result["annual_saving"] == pytest.approx(
        result["monthly_saving"] * 12
    )


def test_zero_reduction():

    result = calculate_savings(620, 0)

    assert result["monthly_saving"] == 0


def test_full_reduction():

    result = calculate_savings(620, 100)

    assert result["reduced_kwh"] == 0

    assert result["reduced_bill"] == 0


@pytest.mark.parametrize("reduction", [-10, 101])
def test_invalid_reduction(reduction):

    with pytest.raises(ValueError):
        calculate_savings(620, reduction)


def test_bill_increases_with_consumption():

    previous = 0

    for kwh in range(0, 1501, 10):

        bill = calculate_tariff_bill(kwh)

        assert bill["total"] >= previous

        previous = bill["total"]


def test_shift_to_night_reduces_cost():

    original = calculate_time_of_use_bill(
        100, 100, 0
    )

    shifted = calculate_time_of_use_bill(
        100, 0, 100
    )

    assert original["consumption_kwh"] == (
        shifted["consumption_kwh"]
    )

    assert shifted["total"] < original["total"]
