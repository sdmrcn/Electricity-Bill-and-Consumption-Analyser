"""Electricity Bill and Consumption Analyser.
Programming with Python - Final Project.
"""

from pathlib import Path
import subprocess
import sys
import math
import pandas as pd

from src import analysis, report
from src.bill import calculate_bill
from src.data_loader import load_consumption
from src.tariffs import (
    compare_tariffs,
    calculate_time_of_use_bill,
    calculate_savings
)

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
RESULTS = ROOT / "results"

MENU = """
==================================================
    ELECTRICITY BILL AND CONSUMPTION ANALYSER
==================================================
DATA AND ENERGY ANALYSIS
 1. Load and analyse CSV
 2. Generate synthetic dataset
 3. Advanced consumption analysis
 4. Electricity bill and tariff comparison
 5. Time-of-use bill calculator
 6. Energy saving analysis

MACHINE LEARNING
 7. Consumption prediction
 8. Anomaly detection
 9. Predictive electricity billing

RESULTS AND VALIDATION
10. Generate visualizations
11. Display model performance
12. Run unit tests
13. Run complete analysis

 0. Exit
==================================================
"""

MODULES = {
    "2": "src.synthetic_data",
    "3": "src.advanced_analysis",
    "7": "src.ml_regression",
    "8": "src.ml_anomaly",
    "9": "src.predictive_billing",
    "10": "src.visualization"
}

REQUIRED_FILES = {
    "3": [
        DATA / "daily_consumption.csv",
        DATA / "monthly_consumption.csv"
    ],
    "7": [DATA / "daily_consumption.csv"],
    "8": [DATA / "daily_consumption.csv"],
    "9": [RESULTS / "regression_predictions.csv"],
    "10": [
        DATA / "daily_consumption.csv",
        DATA / "monthly_consumption.csv",
        RESULTS / "tariff_summary.csv",
        RESULTS / "savings_analysis.csv",
        RESULTS / "regression_predictions.csv",
        RESULTS / "regression_metrics.csv",
        RESULTS / "rf_feature_importance.csv",
        RESULTS / "anomaly_predictions.csv",
        RESULTS / "predicted_bills.csv"
    ]
}


def read_number(prompt, maximum=None):
    """Read a numeric menu input, rejecting non-finite, negative or out-of-range values."""
    value = float(input(prompt))

    if not math.isfinite(value) or value < 0:
        raise ValueError("Enter a finite, non-negative value.")

    if maximum is not None and value > maximum:
        raise ValueError(f"Maximum value is {maximum}.")

    return value


def confirm(message):
    """Require an explicit yes before an operation that can modify generated outputs."""
    return input(f"{message} [y/N]: ").lower().strip() in {
        "y", "yes"
    }


def run_module(choice):
    """Check required artifacts, then run the selected analysis using the current Python environment."""
    for path in REQUIRED_FILES.get(choice, []):
        if not path.is_file() or path.stat().st_size == 0:
            print(f"Missing or empty file: {path.name}")
            print("Run the required analysis first.")
            return False

    result = subprocess.run(
        [sys.executable, "-m", MODULES[choice]],
        cwd=ROOT
    )

    success = result.returncode == 0
    print("[PASS]" if success else "[FAIL]")

    return success


def show_values(values):
    """Display a dictionary as readable labels and formatted numeric values."""
    for key, value in values.items():
        label = key.replace("_", " ").title()

        if isinstance(value, (int, float)):
            print(f"{label:<30}: {value:,.2f}")
        else:
            print(f"{label:<30}: {value}")


def load_csv_menu():
    """Validate a monthly household CSV, summarize its consumption and optionally calculate a bill or save charts."""
    default = DATA / "sample_consumption.csv"
    print("Load a single-household CSV with one record per month (YYYY-MM).")
    path = input(f"CSV path [{default}]: ").strip()

    records, errors = load_consumption(
        path or str(default)
    )

    for error in errors:
        print(f"Skipped: {error}")

    if not records:
        print("No valid records found.")
        return

    print(f"\nLoaded {len(records)} months.")

    print("\nSUMMARY STATISTICS")
    show_values(analysis.summarize(records))

    print("\nYEARLY CONSUMPTION")
    show_values(analysis.yearly_totals(records))

    anomalies = analysis.detect_anomalies(records)

    print("\nDETECTED ANOMALIES")
    if not anomalies:
        print("No anomalies found.")

    for item in anomalies:
        show_values(item)

    print("\nENERGY SAVING SUGGESTION")
    show_values(analysis.savings_suggestion(records))

    if confirm("Calculate bill for a loaded month"):
        month = input("Month (YYYY-MM): ").strip()

        match = next(
            (r for r in records if r["month"] == month),
            None
        )

        if match:
            show_values(calculate_bill(match["kwh"]))
            print("Educational basic tariff model.")
        else:
            print("Month not found.")

    if confirm("Save basic charts"):
        paths = report.save_all(records, anomalies)
        show_values(paths)


def tariff_menu():
    """Compare the five simulated tariffs for the entered monthly consumption."""
    kwh = read_number("Monthly consumption (kWh): ")

    print("\nELECTRICITY TARIFF COMPARISON")

    bills = compare_tariffs(kwh)

    for bill in bills:
        print(
            f"{bill['tariff_name']:<25}"
            f"{bill['total']:>12,.2f} TL"
        )

    print("\nLOWEST SIMULATED BILL")
    show_values({
        key: value
        for key, value in bills[0].items()
        if isinstance(value, (str, int, float))
    })

    print("\nFictional educational tariffs.")
    print("TOU assumes 45% day, 35% peak, 20% night.")


def time_of_use_menu():
    """Calculate a bill from separate day, peak and night energy amounts."""
    day = read_number("Day consumption (kWh): ")
    peak = read_number("Peak consumption (kWh): ")
    night = read_number("Night consumption (kWh): ")

    bill = calculate_time_of_use_bill(day, peak, night)

    show_values(bill)
    print("Fictional educational tariff.")


def savings_menu():
    """Estimate energy and bill savings for a selected tariff and percentage reduction."""
    kwh = read_number("Monthly consumption (kWh): ")
    reduction = read_number("Reduction (%): ", 100)

    tariffs = {
        "1": "tiered",
        "2": "fixed",
        "3": "residential",
        "4": "commercial"
    }

    for key, tariff in tariffs.items():
        print(f"{key}. {tariff.title()}")

    choice = input("Select tariff [1]: ").strip() or "1"

    if choice not in tariffs:
        raise ValueError("Invalid tariff.")

    result = calculate_savings(
        kwh, reduction, tariffs[choice]
    )

    show_values(result)
    print("Annual saving assumes 12 identical months.")


def display_performance():
    """Read saved evaluation tables without retraining the forecasting or anomaly models."""
    files = [
        "regression_metrics.csv",
        "anomaly_metrics.csv",
        "bill_prediction_metrics.csv"
    ]

    for filename in files:
        path = RESULTS / filename

        print(f"\n{filename.upper()}")

        if path.exists():
            data = pd.read_csv(path)
            print(data.round(4).to_string(index=False))
        else:
            print("Run the corresponding analysis first.")

    print("\nResults are based on synthetic data.")


def run_tests():
    """Execute the pytest suite in the project directory and return whether it succeeded."""
    result = subprocess.run(
        [sys.executable, "-m", "pytest", "-q", "-W", "default"],
        cwd=ROOT
    )

    return result.returncode == 0


def run_pipeline():
    """Regenerate data, run the analysis stages in dependency order and stop if a stage fails."""
    if not confirm("Regenerate data and retrain all models"):
        return

    # Run data generation before analyses, forecasting before predictive billing, and visualization last.
    for choice in ["2", "3", "7", "8", "9", "10"]:
        if not run_module(choice):
            print("Pipeline stopped.")
            return

    if run_tests():
        print("COMPLETE PIPELINE: PASS")
    else:
        print("COMPLETE PIPELINE: REVIEW REQUIRED")


def main():
    """Dispatch menu choices and handle invalid inputs or user-requested termination."""
    actions = {
        "1": load_csv_menu,
        "4": tariff_menu,
        "5": time_of_use_menu,
        "6": savings_menu,
        "11": display_performance,
        "12": run_tests,
        "13": run_pipeline
    }

    while True:
        print(MENU)

        try:
            choice = input("Enter your choice: ").strip()

            if choice == "0":
                print("Goodbye!")
                break

            elif choice in actions:
                actions[choice]()

            elif choice in MODULES:
                if choice in {"2", "7", "8"}:
                    if not confirm("Generate or replace results"):
                        continue

                run_module(choice)

            else:
                print("Invalid choice.")

        except (ValueError, OSError, ArithmeticError, KeyError) as error:
            print(f"Error: {error}")

        except (KeyboardInterrupt, EOFError):
            print("\nProgram closed.")
            break


if __name__ == "__main__":
    main()