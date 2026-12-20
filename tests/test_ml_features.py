
import numpy as np
import pandas as pd
import pytest

from src.synthetic_data import generate_dataset

from src.ml_features import (
    FEATURES,
    FORBIDDEN_FEATURES,
    build_features,
    prepare_dataset,
    chronological_split,
    get_xy,
)


@pytest.fixture(scope="module")
def daily():

    return generate_dataset(
        n_households=3,
        start_date="2025-10-01",
        end_date="2026-03-31",
        seed=42
    )


@pytest.fixture(scope="module")
def prepared(daily):

    return prepare_dataset(daily)


def test_feature_count():

    assert len(FEATURES) == 20


def test_no_forbidden_features():

    assert not set(FEATURES).intersection(
        FORBIDDEN_FEATURES
    )


def test_warmup_removal(daily, prepared):

    assert len(prepared) == len(daily) - 90


def test_no_missing_features(prepared):

    assert prepared[FEATURES].isna().sum().sum() == 0


def test_lag_1(daily):

    result = build_features(daily)

    for _, group in result.groupby(
        "household_id"
    ):

        expected = group[
            "consumption_kwh"
        ].shift(1)

        np.testing.assert_allclose(
            group["lag_1"],
            expected,
            equal_nan=True
        )


def test_lag_7(daily):

    result = build_features(daily)

    for _, group in result.groupby(
        "household_id"
    ):

        expected = group[
            "consumption_kwh"
        ].shift(7)

        np.testing.assert_allclose(
            group["lag_7"],
            expected,
            equal_nan=True
        )


def test_lag_30(daily):

    result = build_features(daily)

    for _, group in result.groupby(
        "household_id"
    ):

        expected = group[
            "consumption_kwh"
        ].shift(30)

        np.testing.assert_allclose(
            group["lag_30"],
            expected,
            equal_nan=True
        )


def test_rolling_mean(daily):

    result = build_features(daily)

    household = result[
        result["household_id"] == 1
    ].reset_index(drop=True)

    expected = household.loc[
        0:6, "consumption_kwh"
    ].mean()

    assert household.loc[
        7, "rolling_mean_7"
    ] == pytest.approx(expected)


def test_rolling_std(daily):

    result = build_features(daily)

    household = result[
        result["household_id"] == 1
    ].reset_index(drop=True)

    expected = household.loc[
        0:6, "consumption_kwh"
    ].std(ddof=0)

    assert household.loc[
        7, "rolling_std_7"
    ] == pytest.approx(expected)


def test_current_target_leakage(daily):

    original = build_features(daily)

    modified = daily.copy()

    date = pd.Timestamp("2026-01-15")

    mask = (
        (modified["household_id"] == 1)
        & (modified["date"] == date)
    )

    modified.loc[
        mask, "consumption_kwh"
    ] += 1000

    updated = build_features(modified)

    original_row = original[
        (original["household_id"] == 1)
        & (original["date"] == date)
    ][FEATURES]

    updated_row = updated[
        (updated["household_id"] == 1)
        & (updated["date"] == date)
    ][FEATURES]

    pd.testing.assert_frame_equal(
        original_row.reset_index(drop=True),
        updated_row.reset_index(drop=True)
    )


def test_chronological_split(prepared):

    train, test = chronological_split(
        prepared
    )

    assert train["date"].max() < test["date"].min()

    assert len(train) + len(test) == len(prepared)


def test_training_year(prepared):

    train, _ = chronological_split(
        prepared
    )

    assert train["date"].dt.year.max() == 2025


def test_testing_year(prepared):

    _, test = chronological_split(
        prepared
    )

    assert test["date"].dt.year.min() == 2026


def test_xy_dimensions(prepared):

    X, y = get_xy(prepared)

    assert len(X) == len(y)

    assert X.shape[1] == 20


def test_heating_degree(prepared):

    expected = np.maximum(
        18 - prepared["temperature_c"],
        0
    )

    np.testing.assert_allclose(
        prepared["heating_degree"],
        expected
    )


def test_cooling_degree(prepared):

    expected = np.maximum(
        prepared["temperature_c"] - 23,
        0
    )

    np.testing.assert_allclose(
        prepared["cooling_degree"],
        expected
    )


def test_cyclical_encoding(prepared):

    identity = (
        prepared["month_sin"] ** 2
        + prepared["month_cos"] ** 2
    )

    np.testing.assert_allclose(
        identity,
        1,
        atol=1e-10
    )


def test_duplicate_rejection(daily):

    invalid = pd.concat(
        [daily, daily.iloc[[0]]],
        ignore_index=True
    )

    with pytest.raises(ValueError):
        build_features(invalid)


def test_missing_day_rejection(daily):

    invalid = daily.drop(
        index=daily.index[10]
    )

    with pytest.raises(ValueError):
        build_features(invalid)
