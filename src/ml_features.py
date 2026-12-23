
"""Leakage-aware feature engineering for electricity forecasting."""

from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]

DATA_DIR = ROOT / "data"

RANDOM_STATE = 42

TARGET = "consumption_kwh"

TEST_START = "2026-01-01"


NUMERIC_FEATURES = [
    "household_size",
    "house_area_m2",
    "appliance_count",
    "temperature_c",
    "is_weekend",
    "month_sin",
    "month_cos",
    "day_sin",
    "day_cos",
    "heating_degree",
    "cooling_degree",
    "lag_1",
    "lag_7",
    "lag_30",
    "rolling_mean_7",
    "rolling_mean_30",
    "rolling_std_7",
    "rolling_std_30",
]


CATEGORICAL_FEATURES = [
    "household_type",
    "season",
]


FEATURES = (
    NUMERIC_FEATURES
    + CATEGORICAL_FEATURES
)


FORBIDDEN_FEATURES = {
    "consumption_kwh",
    "normal_consumption_kwh",
    "is_anomaly",
    "anomaly_type",
    "date",
    "household_id",
    "heating_hours",
    "cooling_hours",
}


def load_daily_data():

    """Load the generated household-level daily observations with parsed dates."""
    return pd.read_csv(
        DATA_DIR / "daily_consumption.csv",
        parse_dates=["date"]
    )


def build_features(daily):

    """Build calendar, temperature and backward-looking lag and rolling features per household."""
    data = daily.copy()

    data["date"] = pd.to_datetime(
        data["date"],
        errors="raise"
    )

    if data.duplicated(
        ["household_id", "date"]
    ).any():

        raise ValueError("Duplicate records.")

    data = data.sort_values(
        ["household_id", "date"]
    ).reset_index(drop=True)

    # Require consecutive daily observations.
    gaps = data.groupby(
        "household_id"
    )["date"].diff().dropna()

    if not gaps.eq(pd.Timedelta(days=1)).all():

        raise ValueError(
            "Missing or irregular daily observations."
        )

    data["month"] = data["date"].dt.month

    day = data["date"].dt.day_of_week

    data["is_weekend"] = (
        day >= 5
    ).astype(int)

    # Cyclical calendar encoding.
    data["month_sin"] = np.sin(
        2 * np.pi * (data["month"] - 1) / 12
    )

    data["month_cos"] = np.cos(
        2 * np.pi * (data["month"] - 1) / 12
    )

    data["day_sin"] = np.sin(
        2 * np.pi * day / 7
    )

    data["day_cos"] = np.cos(
        2 * np.pi * day / 7
    )

    # Temperature-related demand indicators.
    data["heating_degree"] = np.maximum(
        18 - data["temperature_c"],
        0
    )

    data["cooling_degree"] = np.maximum(
        data["temperature_c"] - 23,
        0
    )

    grouped = data.groupby(
        "household_id"
    )[TARGET]

    # Historical observations only.
    for lag in [1, 7, 30]:

        data[f"lag_{lag}"] = (
            grouped.shift(lag)
        )

    # Shift before rolling to exclude current-day target.
    for window in [7, 30]:

        data[f"rolling_mean_{window}"] = (
            grouped.transform(
                lambda x: x.shift(1)
                .rolling(window)
                .mean()
            )
        )

        data[f"rolling_std_{window}"] = (
            grouped.transform(
                lambda x: x.shift(1)
                .rolling(window)
                .std(ddof=0)
            )
        )

    return data


def prepare_dataset(daily):

    """Remove incomplete feature rows and check finite values and forbidden leakage-prone columns."""
    data = build_features(daily)

    data = data.dropna(
        subset=FEATURES + [TARGET]
    ).reset_index(drop=True)

    if data.empty:

        raise ValueError(
            "No usable feature records."
        )

    if not np.isfinite(
        data[NUMERIC_FEATURES + [TARGET]]
        .to_numpy()
    ).all():

        raise ValueError(
            "Non-finite feature values."
        )

    if FORBIDDEN_FEATURES.intersection(FEATURES):

        raise ValueError(
            "Potential target leakage detected."
        )

    return data


def chronological_split(
    data,
    test_start=TEST_START
):

    """Separate observations before and on or after the cutoff, ensuring no date overlap."""
    cutoff = pd.Timestamp(test_start)

    train = data[
        data["date"] < cutoff
    ].copy()

    test = data[
        data["date"] >= cutoff
    ].copy()

    if train.empty or test.empty:

        raise ValueError(
            "Training or testing dataset is empty."
        )

    if train["date"].max() >= test["date"].min():

        raise ValueError(
            "Chronological overlap detected."
        )

    return train, test


def get_xy(data):

    """Return the approved predictor columns and the consumption target as separate objects."""
    X = data[FEATURES].copy()

    y = data[TARGET].copy()

    return X, y


def run_feature_engineering():

    """Prepare the dataset and report feature counts, dates and train/test integrity checks."""
    daily = load_daily_data()

    prepared = prepare_dataset(daily)

    train, test = chronological_split(
        prepared
    )

    X_train, y_train = get_xy(train)

    X_test, y_test = get_xy(test)

    print("=" * 65)
    print("MACHINE LEARNING FEATURE ENGINEERING")
    print("=" * 65)

    print(f"Original records   : {len(daily):,}")
    print(f"Prepared records   : {len(prepared):,}")

    print(
        f"Warm-up rows removed: "
        f"{len(daily) - len(prepared):,}"
    )

    print(f"Numeric features   : {len(NUMERIC_FEATURES)}")

    print(
        f"Categorical features: "
        f"{len(CATEGORICAL_FEATURES)}"
    )

    print(f"Total features     : {len(FEATURES)}")

    print(f"Training records   : {len(train):,}")
    print(f"Testing records    : {len(test):,}")

    print(
        f"Training period    : "
        f"{train['date'].min().date()} - "
        f"{train['date'].max().date()}"
    )

    print(
        f"Testing period     : "
        f"{test['date'].min().date()} - "
        f"{test['date'].max().date()}"
    )

    print(f"X_train shape      : {X_train.shape}")
    print(f"X_test shape       : {X_test.shape}")

    print(f"Missing train data : {X_train.isna().sum().sum()}")
    print(f"Missing test data  : {X_test.isna().sum().sum()}")

    print("\nFEATURE LIST")

    for index, feature in enumerate(
        FEATURES, start=1
    ):

        print(f"{index:02d}. {feature}")

    print("\nChronological split: PASS")
    print("Forbidden feature check: PASS")
    print("FEATURE ENGINEERING COMPLETED")

    print("=" * 65)


if __name__ == "__main__":

    run_feature_engineering()
