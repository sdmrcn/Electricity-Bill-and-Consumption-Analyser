
"""Generate reproducible synthetic household electricity consumption."""

from pathlib import Path

import numpy as np
import pandas as pd

from src.appliance_profiles import APPLIANCE_PROFILES


SEED = 42

DATA_DIR = Path(__file__).resolve().parents[1] / "data"

HOUSEHOLD_TYPES = {
    "Single": (1, 45, 75),
    "Couple": (2, 65, 100),
    "Small Family": (3, 85, 130),
    "Large Family": (5, 120, 180),
    "Large House": (6, 160, 250),
}

MONTHLY_TEMPERATURE = {
    1: 6,
    2: 7,
    3: 10,
    4: 14,
    5: 19,
    6: 24,
    7: 28,
    8: 28,
    9: 23,
    10: 17,
    11: 12,
    12: 8,
}

OPTIONAL_APPLIANCES = {
    "freezer": 0.40,
    "dishwasher": 0.75,
    "air_conditioner": 0.70,
    "electric_heater": 0.45,
    "desktop_computer": 0.50,
    "water_heater": 0.55,
    "electric_fan": 0.65,
    "coffee_machine": 0.50,
    "clothes_dryer": 0.35,
}


def get_season(month):
    """Convert month number into season."""

    if month in (12, 1, 2):
        return "Winter"

    if month in (3, 4, 5):
        return "Spring"

    if month in (6, 7, 8):
        return "Summer"

    return "Autumn"


def generate_dataset(
    n_households=100,
    start_date="2020-01-01",
    end_date="2026-12-31",
    seed=SEED
):
    """Generate daily household electricity consumption."""

    if n_households < 1:
        raise ValueError("At least one household is required.")

    rng = np.random.default_rng(seed)

    dates = pd.date_range(
        start=start_date,
        end=end_date,
        freq="D"
    )

    if len(dates) == 0:
        raise ValueError("Invalid date range.")

    n_days = len(dates)

    months = dates.month.to_numpy()

    weekend = (
        dates.day_of_week.to_numpy() >= 5
    ).astype(int)

    temperature = np.array([
        MONTHLY_TEMPERATURE[m] for m in months
    ], dtype=float)

    temperature += rng.normal(0, 2.5, n_days)

    seasons = [get_season(m) for m in months]

    frames = []

    for household_id in range(1, n_households + 1):

        household_type = rng.choice(
            list(HOUSEHOLD_TYPES.keys())
        )

        size, min_area, max_area = HOUSEHOLD_TYPES[
            household_type
        ]

        area = int(
            rng.integers(min_area, max_area + 1)
        )

        appliances = []

        for appliance in APPLIANCE_PROFILES:

            probability = OPTIONAL_APPLIANCES.get(
                appliance, 1.0
            )

            if rng.random() < probability:
                appliances.append(appliance)

        energy = np.zeros(n_days)

        heating_hours = np.zeros(n_days)

        cooling_hours = np.zeros(n_days)

        usage_factor = rng.uniform(0.85, 1.15)

        for appliance in appliances:

            power, base_hours = APPLIANCE_PROFILES[
                appliance
            ]

            variation = rng.uniform(
                0.75, 1.25, n_days
            )

            hours = base_hours * variation

            if appliance == "electric_heater":

                hours = np.clip(
                    (18 - temperature) * 0.45,
                    0, 12
                ) * variation

                hours = np.clip(hours, 0, 24)

                heating_hours = hours.copy()

            elif appliance == "air_conditioner":

                hours = np.clip(
                    (temperature - 23) * 0.65,
                    0, 12
                ) * variation

                hours = np.clip(hours, 0, 24)

                cooling_hours = hours.copy()

            elif appliance == "electric_fan":

                hours = np.where(
                    temperature > 24,
                    hours,
                    0
                )

            elif appliance == "router":

                hours = np.full(n_days, 24.0)

            else:

                hours = (
                    hours
                    * usage_factor
                    * (0.7 + 0.12 * size)
                    * (1 + 0.08 * weekend)
                )

            hours = np.clip(hours, 0, 24)

            # Energy (kWh) = Power (W) * Time (h) / 1000
            appliance_energy = power * hours / 1000

            energy += appliance_energy

        normal_consumption = energy.copy()

        # Inject approximately 2% abnormal observations.
        anomaly_mask = rng.random(n_days) < 0.02

        anomaly_types = np.full(
            n_days, "Normal", dtype=object
        )

        high_mask = (
            anomaly_mask
            & (rng.random(n_days) < 0.70)
        )

        low_mask = anomaly_mask & ~high_mask

        energy[high_mask] *= rng.uniform(
            1.5, 2.5, high_mask.sum()
        )

        energy[low_mask] *= rng.uniform(
            0.15, 0.45, low_mask.sum()
        )

        anomaly_types[high_mask] = "High Consumption"

        anomaly_types[low_mask] = "Low Consumption"

        frame = pd.DataFrame({
            "date": dates,
            "household_id": household_id,
            "household_type": household_type,
            "household_size": size,
            "house_area_m2": area,
            "month": months,
            "season": seasons,
            "temperature_c": temperature.round(2),
            "is_weekend": weekend,
            "appliance_count": len(appliances),
            "heating_hours": heating_hours.round(3),
            "cooling_hours": cooling_hours.round(3),
            "normal_consumption_kwh":
                normal_consumption.round(3),
            "consumption_kwh": energy.round(3),
            "is_anomaly": anomaly_mask.astype(int),
            "anomaly_type": anomaly_types,
        })

        frames.append(frame)

    return pd.concat(frames, ignore_index=True)


def aggregate_monthly(daily):
    """Aggregate daily consumption into monthly totals."""

    data = daily.copy()

    data["month"] = (
        pd.to_datetime(data["date"])
        .dt.to_period("M")
        .astype(str)
    )

    monthly = data.groupby(
        ["household_id", "month"],
        as_index=False
    ).agg(
        consumption_kwh=("consumption_kwh", "sum"),
        average_temperature_c=("temperature_c", "mean"),
        anomaly_days=("is_anomaly", "sum"),
        recorded_days=("date", "count"),
    )

    return monthly.round(3)


def save_datasets():

    """Generate the fictional dataset, aggregate monthly totals, save both CSVs and report coverage checks."""
    DATA_DIR.mkdir(parents=True, exist_ok=True)

    daily = generate_dataset()

    monthly = aggregate_monthly(daily)

    daily_path = DATA_DIR / "daily_consumption.csv"

    monthly_path = DATA_DIR / "monthly_consumption.csv"

    daily.to_csv(daily_path, index=False)

    monthly.to_csv(monthly_path, index=False)

    print("=" * 60)
    print("SYNTHETIC ELECTRICITY DATASET")
    print("=" * 60)

    print(f"Households       : {daily['household_id'].nunique()}")
    print(f"Daily records    : {len(daily):,}")
    print(f"Monthly records  : {len(monthly):,}")
    print(f"Start date       : {daily['date'].min().date()}")
    print(f"End date         : {daily['date'].max().date()}")
    print(f"Anomaly records  : {daily['is_anomaly'].sum():,}")
    print(f"Missing values   : {daily.isna().sum().sum()}")
    print(f"Negative values  : {(daily['consumption_kwh'] < 0).sum()}")
    print(f"Mean daily kWh   : {daily['consumption_kwh'].mean():.3f}")
    print(f"Total energy kWh : {daily['consumption_kwh'].sum():,.3f}")

    print("=" * 60)
    print(f"Saved: {daily_path}")
    print(f"Saved: {monthly_path}")


if __name__ == "__main__":
    save_datasets()
