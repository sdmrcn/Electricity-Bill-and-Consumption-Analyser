from pathlib import Path

import numpy as np
import pandas as pd

from src.tariffs import compare_tariffs


ROOT = Path(__file__).resolve().parents[1]
RESULTS_DIR = ROOT / "results"
PREDICTIONS_PATH = RESULTS_DIR / "regression_predictions.csv"

MODEL_COLUMNS = {
    "Baseline": "baseline_kwh",
    "Linear Regression": "linear_regression_kwh",
    "Random Forest": "random_forest_kwh",
}

REQUIRED_COLUMNS = [
    "date",
    "household_id",
    "actual_kwh",
    *MODEL_COLUMNS.values(),
]


def validate_predictions(data):

    """Validate date, household and energy columns, rejecting duplicate or invalid daily records."""
    missing = [
        c for c in REQUIRED_COLUMNS
        if c not in data.columns
    ]

    if missing:
        raise ValueError(f"Missing columns: {missing}")

    if data.empty:
        raise ValueError("Prediction dataset is empty.")

    data = data.copy()

    data["date"] = pd.to_datetime(
        data["date"],
        format="%Y-%m-%d",
        errors="coerce"
    )

    if data["date"].isna().any():
        raise ValueError("Invalid dates detected.")

    data["date"] = data["date"].dt.normalize()

    if data["household_id"].isna().any():
        raise ValueError("Missing household IDs.")

    if data.duplicated(["household_id", "date"]).any():
        raise ValueError("Duplicate daily records.")

    for column in ["actual_kwh", *MODEL_COLUMNS.values()]:

        data[column] = pd.to_numeric(
            data[column], errors="coerce"
        )

        values = data[column].to_numpy()

        if not np.isfinite(values).all():
            raise ValueError(f"Invalid values in {column}")

        if (values < 0).any():
            raise ValueError(f"Negative energy in {column}")

    return data


def load_predictions(path=PREDICTIONS_PATH):

    """Read the saved forecasting CSV and validate it before billing calculations."""
    if not Path(path).exists():
        raise FileNotFoundError(
            f"Prediction file not found: {path}"
        )

    return validate_predictions(pd.read_csv(path))


def aggregate_monthly_predictions(data):

    """Sum actual and predicted daily energy by household and month, rejecting incomplete months."""
    data = validate_predictions(data)

    data["month"] = (
        data["date"].dt.to_period("M").astype(str)
    )

    monthly = (
        data.groupby(
            ["household_id", "month"],
            as_index=False
        )
        .agg(
            actual_kwh=("actual_kwh", "sum"),
            baseline_kwh=("baseline_kwh", "sum"),
            linear_regression_kwh=(
                "linear_regression_kwh", "sum"
            ),
            random_forest_kwh=(
                "random_forest_kwh", "sum"
            ),
            recorded_days=("date", "count"),
        )
    )

    # A partial month would understate its bill; require every calendar day before applying tariffs.
    monthly["expected_days"] = (
        pd.to_datetime(monthly["month"] + "-01")
        .dt.days_in_month
    )

    if (
        monthly["recorded_days"]
        != monthly["expected_days"]
    ).any():
        raise ValueError(
            "Incomplete monthly prediction records."
        )

    return monthly


def calculate_predicted_bills(monthly):

    """Apply identical simulated tariffs to observed and predicted monthly energy and record signed and absolute errors."""
    records = []

    for row in monthly.itertuples(index=False):

        # Compare actual and predicted energy under the same tariff, so billing errors reflect prediction differences.
        actual_bills = {
            bill["tariff"]: bill
            for bill in compare_tariffs(row.actual_kwh)
        }

        for model_name, column in MODEL_COLUMNS.items():

            predicted_kwh = getattr(row, column)

            for predicted_bill in compare_tariffs(
                predicted_kwh
            ):

                tariff = predicted_bill["tariff"]

                actual_total = actual_bills[tariff]["total"]
                predicted_total = predicted_bill["total"]

                error = predicted_total - actual_total

                percentage_error = (
                    abs(error) / actual_total * 100
                    if actual_total > 0
                    else np.nan
                )

                records.append({
                    "household_id": row.household_id,
                    "month": row.month,
                    "model": model_name,
                    "tariff": tariff,
                    "actual_kwh": row.actual_kwh,
                    "predicted_kwh": predicted_kwh,
                    "actual_bill_tl": actual_total,
                    "predicted_bill_tl": predicted_total,
                    "error_tl": error,
                    "absolute_error_tl": abs(error),
                    "percentage_error": percentage_error,
                    "assumed_period_distribution":
                        predicted_bill.get(
                            "assumed_period_distribution",
                            False
                        ),
                })

    return pd.DataFrame(records)


def evaluate_bill_predictions(actual, predicted):

    """Calculate monetary MAE, RMSE, bias and MAPE, excluding zero actual bills from percentage errors."""
    actual = np.asarray(actual, dtype=float)
    predicted = np.asarray(predicted, dtype=float)

    if actual.ndim != 1 or predicted.ndim != 1:
        raise ValueError("Expected one-dimensional arrays.")

    if len(actual) != len(predicted):
        raise ValueError("Array length mismatch.")

    if len(actual) == 0:
        raise ValueError("Empty prediction arrays.")

    if not (
        np.isfinite(actual).all()
        and np.isfinite(predicted).all()
    ):
        raise ValueError("Non-finite values detected.")

    if (actual < 0).any() or (predicted < 0).any():
        raise ValueError("Negative bill values.")

    errors = predicted - actual
    # Percentage error is undefined when the actual bill is zero.
    nonzero = actual > 0

    mae = np.mean(np.abs(errors))
    mse = np.mean(errors ** 2)
    rmse = np.sqrt(mse)

    mape = (
        np.mean(
            np.abs(errors[nonzero]) / actual[nonzero]
        ) * 100
        if nonzero.any()
        else np.nan
    )

    return {
        "records": len(actual),
        "MAE_TL": float(mae),
        "MSE_TL2": float(mse),
        "RMSE_TL": float(rmse),
        "MAPE_pct": float(mape),
        "MAPE_records": int(nonzero.sum()),
        "Bias_TL": float(np.mean(errors)),
        "actual_total_TL": float(actual.sum()),
        "predicted_total_TL": float(predicted.sum()),
    }


def summarize_bill_performance(bills):

    """Evaluate each model and tariff separately and rank their results by RMSE within each tariff."""
    records = []

    for (model, tariff), group in bills.groupby(
        ["model", "tariff"]
    ):

        metrics = evaluate_bill_predictions(
            group["actual_bill_tl"],
            group["predicted_bill_tl"]
        )

        metrics["model"] = model
        metrics["tariff"] = tariff

        records.append(metrics)

    return (
        pd.DataFrame(records)
        .sort_values(["tariff", "RMSE_TL"])
        .reset_index(drop=True)
    )


def calculate_annual_bills(bills):

    """Sum monthly predicted and actual energy and bills per household, model, tariff and year."""
    data = bills.copy()

    data["year"] = data["month"].str[:4].astype(int)

    annual = (
        data.groupby(
            ["household_id", "year", "model", "tariff"],
            as_index=False
        )
        .agg(
            actual_annual_kwh=("actual_kwh", "sum"),
            predicted_annual_kwh=("predicted_kwh", "sum"),
            actual_annual_bill_tl=("actual_bill_tl", "sum"),
            predicted_annual_bill_tl=(
                "predicted_bill_tl", "sum"
            ),
        )
    )

    annual["annual_error_tl"] = (
        annual["predicted_annual_bill_tl"]
        - annual["actual_annual_bill_tl"]
    )

    annual["absolute_annual_error_tl"] = (
        annual["annual_error_tl"].abs()
    )

    return annual


def run_predictive_billing():

    """Build, evaluate and export monthly and annual bill predictions from stored daily forecasts."""
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    print("=" * 65)
    print("PREDICTIVE ELECTRICITY BILL ANALYSIS")
    print("=" * 65)

    daily = load_predictions()
    monthly = aggregate_monthly_predictions(daily)

    print(f"Daily records   : {len(daily):,}")
    print(f"Monthly records : {len(monthly):,}")
    print(
        f"Households      : "
        f"{monthly['household_id'].nunique():,}"
    )
    print(f"Models          : {len(MODEL_COLUMNS)}")

    bills = calculate_predicted_bills(monthly)
    performance = summarize_bill_performance(bills)
    annual = calculate_annual_bills(bills)

    print(f"Bill comparisons: {len(bills):,}")
    print(f"Annual records  : {len(annual):,}")

    display_columns = [
        "model",
        "tariff",
        "MAE_TL",
        "RMSE_TL",
        "MAPE_pct",
        "Bias_TL",
    ]

    print("\nBILL PREDICTION PERFORMANCE")

    print(
        performance[display_columns]
        .round(4)
        .to_string(index=False)
    )

    print("\nBEST MODEL FOR EACH TARIFF")

    best = (
        performance
        .sort_values("RMSE_TL")
        .drop_duplicates("tariff")
    )

    print(
        best[display_columns]
        .round(4)
        .to_string(index=False)
    )

    monthly.round(6).to_csv(
        RESULTS_DIR / "monthly_predictions.csv",
        index=False
    )

    bills.round(6).to_csv(
        RESULTS_DIR / "predicted_bills.csv",
        index=False
    )

    performance.round(6).to_csv(
        RESULTS_DIR / "bill_prediction_metrics.csv",
        index=False
    )

    annual.round(6).to_csv(
        RESULTS_DIR / "annual_bill_predictions.csv",
        index=False
    )

    print("\n" + "=" * 65)
    print("PREDICTIVE BILLING COMPLETED")
    print(f"Results saved to: {RESULTS_DIR}")
    print("=" * 65)

    return monthly, bills, performance, annual


if __name__ == "__main__":
    run_predictive_billing()