import numpy as np
import pandas as pd
import pytest

from src.predictive_billing import (
    validate_predictions,
    aggregate_monthly_predictions,
    calculate_predicted_bills,
    evaluate_bill_predictions,
    summarize_bill_performance,
    calculate_annual_bills,
)


@pytest.fixture
def sample_predictions():

    dates = pd.date_range(
        "2026-01-01",
        "2026-01-31",
        freq="D"
    )

    return pd.DataFrame({
        "date": dates,
        "household_id": 1,
        "actual_kwh": 10.0,
        "baseline_kwh": 11.0,
        "linear_regression_kwh": 10.5,
        "random_forest_kwh": 10.0,
    })


def test_valid_predictions(sample_predictions):

    result = validate_predictions(sample_predictions)

    assert len(result) == 31


def test_missing_column(sample_predictions):

    data = sample_predictions.drop(
        columns=["actual_kwh"]
    )

    with pytest.raises(ValueError):
        validate_predictions(data)


def test_empty_dataset(sample_predictions):

    with pytest.raises(ValueError):
        validate_predictions(
            sample_predictions.iloc[:0]
        )


def test_negative_consumption(sample_predictions):

    sample_predictions.loc[0, "actual_kwh"] = -1

    with pytest.raises(ValueError):
        validate_predictions(sample_predictions)


def test_non_finite_consumption(sample_predictions):

    sample_predictions.loc[0, "actual_kwh"] = np.inf

    with pytest.raises(ValueError):
        validate_predictions(sample_predictions)


def test_duplicate_records(sample_predictions):

    data = pd.concat([
        sample_predictions,
        sample_predictions.iloc[:1]
    ])

    with pytest.raises(ValueError):
        validate_predictions(data)


def test_invalid_date(sample_predictions):

    sample_predictions["date"] = (
        sample_predictions["date"].astype(str)
    )

    sample_predictions.loc[0, "date"] = "invalid"

    with pytest.raises(ValueError):
        validate_predictions(sample_predictions)


def test_missing_household_id(sample_predictions):

    sample_predictions.loc[0, "household_id"] = np.nan

    with pytest.raises(ValueError):
        validate_predictions(sample_predictions)


def test_monthly_aggregation(sample_predictions):

    monthly = aggregate_monthly_predictions(
        sample_predictions
    )

    assert len(monthly) == 1
    assert monthly.iloc[0]["actual_kwh"] == 310


def test_monthly_prediction_total(sample_predictions):

    monthly = aggregate_monthly_predictions(
        sample_predictions
    )

    assert monthly.iloc[0]["baseline_kwh"] == 341

    assert monthly.iloc[0]["random_forest_kwh"] == 310


def test_energy_conservation(sample_predictions):

    monthly = aggregate_monthly_predictions(
        sample_predictions
    )

    assert monthly["actual_kwh"].sum() == pytest.approx(
        sample_predictions["actual_kwh"].sum()
    )


def test_incomplete_month(sample_predictions):

    with pytest.raises(ValueError):
        aggregate_monthly_predictions(
            sample_predictions.iloc[:-1]
        )


def test_bill_comparison_count(sample_predictions):

    monthly = aggregate_monthly_predictions(
        sample_predictions
    )

    bills = calculate_predicted_bills(monthly)

    assert len(bills) == 15


def test_tariff_count(sample_predictions):

    monthly = aggregate_monthly_predictions(
        sample_predictions
    )

    bills = calculate_predicted_bills(monthly)

    assert bills["tariff"].nunique() == 5


def test_model_count(sample_predictions):

    monthly = aggregate_monthly_predictions(
        sample_predictions
    )

    bills = calculate_predicted_bills(monthly)

    assert bills["model"].nunique() == 3


def test_perfect_bill_prediction(sample_predictions):

    monthly = aggregate_monthly_predictions(
        sample_predictions
    )

    bills = calculate_predicted_bills(monthly)

    forest = bills[
        bills["model"] == "Random Forest"
    ]

    assert np.allclose(forest["error_tl"], 0)


def test_known_mae():

    result = evaluate_bill_predictions(
        [100, 200, 300],
        [110, 190, 320]
    )

    assert result["MAE_TL"] == pytest.approx(40 / 3)


def test_known_rmse():

    result = evaluate_bill_predictions(
        [100, 200],
        [110, 190]
    )

    assert result["RMSE_TL"] == pytest.approx(10)


def test_known_mape():

    result = evaluate_bill_predictions(
        [100, 200],
        [110, 220]
    )

    assert result["MAPE_pct"] == pytest.approx(10)


def test_zero_actual_bill():

    result = evaluate_bill_predictions(
        [0, 100],
        [0, 110]
    )

    assert result["MAPE_pct"] == pytest.approx(10)

    assert result["MAPE_records"] == 1


def test_length_mismatch():

    with pytest.raises(ValueError):
        evaluate_bill_predictions(
            [100, 200],
            [100]
        )


def test_negative_bill():

    with pytest.raises(ValueError):
        evaluate_bill_predictions(
            [100],
            [-100]
        )


def test_bill_bias():

    result = evaluate_bill_predictions(
        [100, 200],
        [110, 220]
    )

    assert result["Bias_TL"] == pytest.approx(15)


def test_performance_summary(sample_predictions):

    monthly = aggregate_monthly_predictions(
        sample_predictions
    )

    bills = calculate_predicted_bills(monthly)

    summary = summarize_bill_performance(bills)

    assert len(summary) == 15


def test_annual_bill_conservation(sample_predictions):

    monthly = aggregate_monthly_predictions(
        sample_predictions
    )

    bills = calculate_predicted_bills(monthly)

    annual = calculate_annual_bills(bills)

    assert annual["actual_annual_bill_tl"].sum() == (
        pytest.approx(bills["actual_bill_tl"].sum())
    )