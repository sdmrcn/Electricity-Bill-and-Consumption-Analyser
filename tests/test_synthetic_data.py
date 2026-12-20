
import numpy as np
import pandas as pd
import pytest

from src.appliance_profiles import calculate_energy
from src.synthetic_data import (
    generate_dataset,
    aggregate_monthly,
    get_season,
)


@pytest.fixture(scope="module")
def sample_data():
    return generate_dataset(
        n_households=3,
        start_date="2024-01-01",
        end_date="2024-12-31",
        seed=42
    )


def test_energy_calculation():
    assert calculate_energy(1000, 1) == 1.0
    assert calculate_energy(2000, 2) == 4.0
    assert calculate_energy(150, 8) == 1.2


def test_zero_energy():
    assert calculate_energy(0, 10) == 0
    assert calculate_energy(1000, 0) == 0


def test_negative_power():
    with pytest.raises(ValueError):
        calculate_energy(-100, 2)


def test_invalid_hours():
    with pytest.raises(ValueError):
        calculate_energy(100, -1)

    with pytest.raises(ValueError):
        calculate_energy(100, 25)


def test_non_finite_values():
    with pytest.raises(ValueError):
        calculate_energy(float("nan"), 2)

    with pytest.raises(ValueError):
        calculate_energy(100, float("inf"))


def test_seasons():
    assert get_season(1) == "Winter"
    assert get_season(4) == "Spring"
    assert get_season(7) == "Summer"
    assert get_season(10) == "Autumn"


def test_dataset_size(sample_data):
    assert len(sample_data) == 3 * 366


def test_no_missing_values(sample_data):
    assert sample_data.isna().sum().sum() == 0


def test_non_negative_consumption(sample_data):
    assert (sample_data["consumption_kwh"] >= 0).all()


def test_finite_consumption(sample_data):
    assert np.isfinite(
        sample_data["consumption_kwh"]
    ).all()


def test_no_duplicate_records(sample_data):
    assert not sample_data.duplicated(
        ["household_id", "date"]
    ).any()


def test_anomaly_labels(sample_data):
    assert set(
        sample_data["is_anomaly"].unique()
    ).issubset({0, 1})


def test_normal_consumption_identity(sample_data):
    normal = sample_data[
        sample_data["is_anomaly"] == 0
    ]

    assert np.allclose(
        normal["consumption_kwh"],
        normal["normal_consumption_kwh"]
    )


def test_high_consumption_anomalies(sample_data):
    high = sample_data[
        sample_data["anomaly_type"] == "High Consumption"
    ]

    assert not high.empty

    assert (
        high["consumption_kwh"]
        > high["normal_consumption_kwh"]
    ).all()


def test_low_consumption_anomalies(sample_data):
    low = sample_data[
        sample_data["anomaly_type"] == "Low Consumption"
    ]

    assert not low.empty

    assert (
        low["consumption_kwh"]
        < low["normal_consumption_kwh"]
    ).all()


def test_monthly_record_count(sample_data):
    monthly = aggregate_monthly(sample_data)
    assert len(monthly) == 36


def test_energy_conservation(sample_data):
    monthly = aggregate_monthly(sample_data)

    daily_total = sample_data["consumption_kwh"].sum()

    monthly_total = monthly["consumption_kwh"].sum()

    assert np.isclose(
        daily_total,
        monthly_total,
        rtol=0,
        atol=0.001
    )


def test_reproducibility():
    first = generate_dataset(
        n_households=2,
        start_date="2024-01-01",
        end_date="2024-01-31",
        seed=42
    )

    second = generate_dataset(
        n_households=2,
        start_date="2024-01-01",
        end_date="2024-01-31",
        seed=42
    )

    pd.testing.assert_frame_equal(first, second)
