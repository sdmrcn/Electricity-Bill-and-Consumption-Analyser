import pytest
from src.bill import calculate_bill, energy_cost


def test_zero_consumption():
    assert calculate_bill(0)["total"] == 0


def test_first_tier_only():
    bill = calculate_bill(100)
    assert bill["energy"] == 200.0
    assert bill["distribution"] == 80.0
    assert bill["energy_fund"] == 2.0
    assert bill["consumption_tax"] == 10.0
    assert bill["vat"] == 58.4
    assert bill["total"] == 350.4


def test_tiers_are_cumulative():
    # 150*2.0 + 250*2.6 + 100*3.4 = 300 + 650 + 340
    assert energy_cost(500) == pytest.approx(1290.0)


def test_negative_raises():
    with pytest.raises(ValueError):
        calculate_bill(-1)


@pytest.mark.parametrize("value", [float("nan"), float("inf"), float("-inf")])
def test_nonfinite_consumption_raises(value):
    with pytest.raises(ValueError):
        calculate_bill(value)
