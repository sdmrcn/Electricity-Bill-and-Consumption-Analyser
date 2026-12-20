
import numpy as np
import pandas as pd
import pytest

from src.synthetic_data import (
    generate_dataset,
    aggregate_monthly,
)

from src.advanced_analysis import (
    validate_dataset,
    descriptive_statistics,
    yearly_analysis,
    seasonal_analysis,
    household_analysis,
    weekday_analysis,
    calculate_monthly_bills,
    tariff_summary,
    savings_analysis,
    correlation_analysis,
)


@pytest.fixture(scope="module")
def daily():

    return generate_dataset(
        n_households=3,
        start_date="2024-01-01",
        end_date="2024-12-31",
        seed=42
    )


@pytest.fixture(scope="module")
def monthly(daily):

    return aggregate_monthly(daily)


@pytest.fixture(scope="module")
def bills(monthly):

    return calculate_monthly_bills(monthly)


def test_valid_dataset(daily):

    assert validate_dataset(daily)


def test_missing_column(daily):

    invalid = daily.drop(
        columns=["consumption_kwh"]
    )

    with pytest.raises(ValueError):
        validate_dataset(invalid)


def test_negative_consumption(daily):

    invalid = daily.copy()

    invalid.loc[0, "consumption_kwh"] = -10

    with pytest.raises(ValueError):
        validate_dataset(invalid)


def test_duplicate_records(daily):

    invalid = pd.concat(
        [daily, daily.iloc[[0]]],
        ignore_index=True
    )

    with pytest.raises(ValueError):
        validate_dataset(invalid)


def test_non_finite_consumption(daily):

    invalid = daily.copy()

    invalid.loc[0, "consumption_kwh"] = np.inf

    with pytest.raises(ValueError):
        validate_dataset(invalid)


def test_empty_dataset(daily):

    with pytest.raises(ValueError):
        validate_dataset(daily.iloc[:0])


def test_statistics_mean():

    data = pd.DataFrame({
        "consumption_kwh": [10, 20, 30, 40, 50]
    })

    result = descriptive_statistics(data)

    assert result["mean_kwh"] == 30

    assert result["median_kwh"] == 30

    assert result["total_kwh"] == 150


def test_statistics_variance():

    data = pd.DataFrame({
        "consumption_kwh": [10, 20, 30, 40, 50]
    })

    result = descriptive_statistics(data)

    assert result["variance"] == 200

    assert result["std_kwh"] == pytest.approx(
        np.sqrt(200)
    )


def test_yearly_energy_conservation(daily):

    yearly = yearly_analysis(daily)

    assert yearly[
        "total_consumption_kwh"
    ].sum() == pytest.approx(
        daily["consumption_kwh"].sum(),
        rel=0,
        abs=0.001
    )


def test_seasonal_energy_conservation(daily):

    seasonal = seasonal_analysis(daily)

    assert len(seasonal) == 4

    assert seasonal[
        "total_consumption_kwh"
    ].sum() == pytest.approx(
        daily["consumption_kwh"].sum(),
        rel=0,
        abs=0.002
    )


def test_household_count(daily):

    result = household_analysis(daily)

    assert len(result) == 3


def test_household_energy_conservation(daily):

    result = household_analysis(daily)

    assert result[
        "total_consumption_kwh"
    ].sum() == pytest.approx(
        daily["consumption_kwh"].sum(),
        rel=0,
        abs=0.001
    )


def test_weekday_count(daily):

    result = weekday_analysis(daily)

    assert len(result) == 7


def test_bill_count(monthly, bills):

    assert len(bills) == len(monthly) * 5


def test_bill_non_negative(bills):

    assert (bills["total_bill"] >= 0).all()


def test_bill_components(bills):

    expected = (
        bills["energy_cost"]
        + bills["distribution_fee"]
        + bills["consumption_tax"]
        + bills["vat"]
    )

    assert np.allclose(
        expected,
        bills["total_bill"],
        rtol=0,
        atol=0.001
    )


def test_tariff_count(bills):

    result = tariff_summary(bills)

    assert len(result) == 5


def test_tariff_consumption_identity(
    monthly, bills
):

    expected = monthly["consumption_kwh"].sum()

    totals = bills.groupby(
        "tariff"
    )["consumption_kwh"].sum()

    assert np.allclose(
        totals,
        expected,
        rtol=0,
        atol=0.001
    )


def test_savings_scenarios(monthly):

    result = savings_analysis(monthly)

    assert len(result) == 6

    assert (
        result["total_cost_saving_tl"] > 0
    ).all()


def test_savings_monotonic(monthly):

    result = savings_analysis(monthly)

    assert result[
        "total_cost_saving_tl"
    ].is_monotonic_increasing


def test_correlation_range(daily):

    result = correlation_analysis(daily)

    values = result.to_numpy()

    valid = values[np.isfinite(values)]

    assert (valid >= -1).all()

    assert (valid <= 1).all()


def test_correlation_symmetry(daily):

    result = correlation_analysis(daily)

    assert np.allclose(
        result.to_numpy(),
        result.to_numpy().T,
        equal_nan=True
    )
