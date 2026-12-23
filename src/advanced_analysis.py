
"""Advanced electricity consumption and billing analysis."""

from pathlib import Path

import numpy as np
import pandas as pd

from src.tariffs import compare_tariffs, calculate_savings


ROOT = Path(__file__).resolve().parents[1]

DATA_DIR = ROOT / "data"
RESULTS_DIR = ROOT / "results"


def load_datasets():

    """Read the generated daily observations and monthly household totals."""
    daily = pd.read_csv(
        DATA_DIR / "daily_consumption.csv",
        parse_dates=["date"]
    )

    monthly = pd.read_csv(
        DATA_DIR / "monthly_consumption.csv"
    )

    return daily, monthly


def validate_dataset(data):

    """Reject missing columns, invalid dates or consumption values, and duplicate household-day records."""
    required = {
        "date",
        "household_id",
        "consumption_kwh"
    }

    missing = required - set(data.columns)

    if missing:
        raise ValueError(
            f"Missing columns: {missing}"
        )

    if data.empty:
        raise ValueError("Dataset is empty.")

    dates = pd.to_datetime(
        data["date"], errors="coerce"
    )

    if dates.isna().any():
        raise ValueError("Invalid dates found.")

    if data["household_id"].isna().any():
        raise ValueError("Missing household IDs.")

    values = pd.to_numeric(
        data["consumption_kwh"],
        errors="coerce"
    )

    if not np.isfinite(values).all():
        raise ValueError("Invalid consumption values.")

    if (values < 0).any():
        raise ValueError("Negative consumption found.")

    if data.duplicated(
        ["household_id", "date"]
    ).any():
        raise ValueError("Duplicate records found.")

    return True


def descriptive_statistics(data):

    """Summarize consumption using population variance, quantiles and relative variability."""
    values = data["consumption_kwh"]

    mean = values.mean()
    std = values.std(ddof=0)

    return {
        "records": len(values),
        "total_kwh": values.sum(),
        "mean_kwh": mean,
        "median_kwh": values.median(),
        "minimum_kwh": values.min(),
        "maximum_kwh": values.max(),
        "std_kwh": std,
        "variance": values.var(ddof=0),
        "p25_kwh": values.quantile(0.25),
        "p75_kwh": values.quantile(0.75),
        "p95_kwh": values.quantile(0.95),
        "coefficient_of_variation_pct": (
            std / mean * 100
            if mean > 0 else 0
        ),
    }


def yearly_analysis(daily):

    """Aggregate daily records by year and calculate percentage changes in annual total energy."""
    data = daily.copy()

    data["year"] = data["date"].dt.year

    yearly = data.groupby(
        "year", as_index=False
    ).agg(
        total_consumption_kwh=(
            "consumption_kwh", "sum"
        ),
        average_daily_kwh=(
            "consumption_kwh", "mean"
        ),
        maximum_daily_kwh=(
            "consumption_kwh", "max"
        ),
        total_records=(
            "consumption_kwh", "count"
        ),
        anomaly_records=(
            "is_anomaly", "sum"
        ),
    )

    yearly["annual_change_pct"] = (
        yearly["total_consumption_kwh"]
        .pct_change() * 100
    )

    return yearly.round(3)


def seasonal_analysis(daily):

    """Compare seasonal consumption, temperature and the proportion of injected anomalies."""
    result = daily.groupby(
        "season", as_index=False
    ).agg(
        total_consumption_kwh=(
            "consumption_kwh", "sum"
        ),
        average_daily_kwh=(
            "consumption_kwh", "mean"
        ),
        average_temperature_c=(
            "temperature_c", "mean"
        ),
        maximum_daily_kwh=(
            "consumption_kwh", "max"
        ),
        anomaly_records=(
            "is_anomaly", "sum"
        ),
        total_records=(
            "consumption_kwh", "count"
        ),
    )

    result["anomaly_rate_pct"] = (
        result["anomaly_records"]
        / result["total_records"]
        * 100
    )

    return result.round(3)


def household_analysis(daily):

    """Compare households, including average consumption normalized by household size and floor area."""
    result = daily.groupby(
        ["household_id", "household_type"],
        as_index=False
    ).agg(
        total_consumption_kwh=(
            "consumption_kwh", "sum"
        ),
        average_daily_kwh=(
            "consumption_kwh", "mean"
        ),
        maximum_daily_kwh=(
            "consumption_kwh", "max"
        ),
        household_size=(
            "household_size", "first"
        ),
        house_area_m2=(
            "house_area_m2", "first"
        ),
        appliance_count=(
            "appliance_count", "first"
        ),
        anomaly_records=(
            "is_anomaly", "sum"
        ),
    )

    result["daily_kwh_per_person"] = (
        result["average_daily_kwh"]
        / result["household_size"]
    )

    result["daily_kwh_per_m2"] = (
        result["average_daily_kwh"]
        / result["house_area_m2"]
    )

    return result.sort_values(
        "total_consumption_kwh",
        ascending=False
    ).round(4)


def weekday_analysis(daily):

    """Aggregate energy by day of the week in calendar order rather than alphabetical order."""
    data = daily.copy()

    data["day_name"] = (
        data["date"].dt.day_name()
    )

    result = data.groupby(
        "day_name", as_index=False
    ).agg(
        average_consumption_kwh=(
            "consumption_kwh", "mean"
        ),
        total_consumption_kwh=(
            "consumption_kwh", "sum"
        ),
    )

    order = [
        "Monday",
        "Tuesday",
        "Wednesday",
        "Thursday",
        "Friday",
        "Saturday",
        "Sunday"
    ]

    result["day_name"] = pd.Categorical(
        result["day_name"],
        categories=order,
        ordered=True
    )

    return result.sort_values(
        "day_name"
    ).round(3)


def calculate_monthly_bills(monthly):

    """Apply all five simulated tariffs to each monthly household record and store the bill components."""
    records = []

    for row in monthly.itertuples(index=False):

        results = compare_tariffs(
            row.consumption_kwh
        )

        for bill in results:

            records.append({
                "household_id": row.household_id,
                "month": row.month,
                "consumption_kwh":
                    row.consumption_kwh,
                "tariff": bill["tariff"],
                "energy_cost": bill["energy_cost"],
                "distribution_fee":
                    bill["distribution_fee"],
                "consumption_tax":
                    bill["consumption_tax"],
                "vat": bill["vat"],
                "total_bill": bill["total"],
                "effective_price_per_kwh":
                    bill["effective_price_per_kwh"],
                "assumed_period_distribution":
                    bill.get(
                        "assumed_period_distribution",
                        False
                    ),
            })

    return pd.DataFrame(records)


def tariff_summary(bills):

    """Aggregate costs and compute the energy-weighted effective price for each tariff."""
    result = bills.groupby(
        "tariff", as_index=False
    ).agg(
        total_cost_tl=("total_bill", "sum"),
        average_bill_tl=("total_bill", "mean"),
        minimum_bill_tl=("total_bill", "min"),
        maximum_bill_tl=("total_bill", "max"),
        total_consumption_kwh=(
            "consumption_kwh", "sum"
        ),
    )

    # Divide total cost by total energy to obtain a consumption-weighted effective tariff price.
    result["average_effective_price"] = (
        result["total_cost_tl"]
        / result["total_consumption_kwh"]
        .replace(0, np.nan)
    )

    return result.sort_values(
        "total_cost_tl"
    ).round(3)


def savings_analysis(monthly):

    """Recalculate tiered bills under fixed percentage-reduction scenarios across all household-months."""
    records = []

    # Recalculate bills for each scenario because fixed fees and cumulative tariff tiers are not proportional.
    for reduction in [5, 10, 15, 20, 25, 30]:

        total_energy_saving = 0
        total_cost_saving = 0
        original_cost = 0

        for row in monthly.itertuples(index=False):

            result = calculate_savings(
                row.consumption_kwh,
                reduction,
                "tiered"
            )

            total_energy_saving += result["saved_kwh"]

            total_cost_saving += result["monthly_saving"]

            original_cost += result["original_bill"]

        records.append({
            "reduction_pct": reduction,
            "total_energy_saving_kwh":
                total_energy_saving,
            "total_cost_saving_tl":
                total_cost_saving,
            "average_monthly_saving_tl":
                total_cost_saving / len(monthly),
            "bill_reduction_pct": (
                total_cost_saving / original_cost * 100
                if original_cost > 0 else 0
            ),
        })

    return pd.DataFrame(records).round(3)


def correlation_analysis(daily):

    """Compute Pearson correlations between numerical demand indicators and electricity consumption."""
    columns = [
        "household_size",
        "house_area_m2",
        "temperature_c",
        "is_weekend",
        "appliance_count",
        "heating_hours",
        "cooling_hours",
        "consumption_kwh",
    ]

    return daily[columns].corr().round(4)


def run_analysis():

    """Validate the data, compute descriptive and billing analyses, and save the result tables."""
    RESULTS_DIR.mkdir(
        parents=True, exist_ok=True
    )

    daily, monthly = load_datasets()

    validate_dataset(daily)

    print("=" * 65)
    print("ADVANCED ELECTRICITY CONSUMPTION ANALYSIS")
    print("=" * 65)

    stats = descriptive_statistics(daily)

    print("\nDESCRIPTIVE STATISTICS")

    for key, value in stats.items():
        print(f"{key:<32}: {value:,.4f}")

    pd.DataFrame([stats]).to_csv(
        RESULTS_DIR / "descriptive_statistics.csv",
        index=False
    )

    yearly = yearly_analysis(daily)

    seasonal = seasonal_analysis(daily)

    households = household_analysis(daily)

    weekdays = weekday_analysis(daily)

    print("\nYEARLY CONSUMPTION")
    print(yearly.to_string(index=False))

    print("\nSEASONAL CONSUMPTION")
    print(seasonal.to_string(index=False))

    print("\nTOP 5 HOUSEHOLDS")
    print(households.head().to_string(index=False))

    print("\nWEEKDAY CONSUMPTION")
    print(weekdays.to_string(index=False))

    print("\nCalculating monthly bills...")

    bills = calculate_monthly_bills(monthly)

    tariffs = tariff_summary(bills)

    print("\nTARIFF COMPARISON")
    print(tariffs.to_string(index=False))

    print("\nCalculating energy saving scenarios...")

    savings = savings_analysis(monthly)

    print("\nENERGY SAVING SCENARIOS")
    print(savings.to_string(index=False))

    correlation = correlation_analysis(daily)

    print("\nCONSUMPTION CORRELATIONS")

    print(
        correlation["consumption_kwh"]
        .sort_values(ascending=False)
    )

    outputs = {
        "yearly_analysis": yearly,
        "seasonal_analysis": seasonal,
        "household_analysis": households,
        "weekday_analysis": weekdays,
        "monthly_bills": bills,
        "tariff_summary": tariffs,
        "savings_analysis": savings,
    }

    for name, frame in outputs.items():

        frame.to_csv(
            RESULTS_DIR / f"{name}.csv",
            index=False
        )

    correlation.to_csv(
        RESULTS_DIR / "correlation_matrix.csv"
    )

    print("\n" + "=" * 65)
    print(f"Daily records: {len(daily):,}")
    print(f"Monthly records: {len(monthly):,}")
    print(f"Calculated bills: {len(bills):,}")
    print(f"Result files: {len(outputs) + 2}")
    print(f"Results saved to: {RESULTS_DIR}")
    print("ANALYSIS COMPLETED")
    print("=" * 65)


if __name__ == "__main__":
    run_analysis()