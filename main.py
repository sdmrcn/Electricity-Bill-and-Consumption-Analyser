"""Command-line menu for the Electricity Bill and Consumption Analyser."""
from src import analysis, report
from src.bill import calculate_bill
from src.data_loader import load_consumption

DEFAULT_CSV = "data/sample_consumption.csv"

MENU = """
=== Electricity Bill and Consumption Analyser ===
1. Load data from CSV
2. Show summary statistics
3. Calculate bill for a loaded month
4. Calculate bill for a custom kWh value
5. Yearly totals
6. Detect anomalies
7. Saving suggestion
8. Save charts to ./charts
0. Exit
"""


def print_bill(bill):
    labels = [("kwh", "Consumption (kWh)"), ("energy", "Energy cost"),
              ("distribution", "Distribution fee"), ("energy_fund", "Energy fund"),
              ("consumption_tax", "Consumption tax"), ("vat", "VAT"), ("total", "TOTAL")]
    for key, label in labels:
        print(f"  {label:<20}{bill[key]:>10}")


def main():
    records = []
    while True:
        print(MENU)
        choice = input("Choose: ").strip()
        if choice == "0":
            print("Goodbye!")
            break
        if choice == "1":
            path = input(f"CSV path [{DEFAULT_CSV}]: ").strip() or DEFAULT_CSV
            try:
                records, errors = load_consumption(path)
            except (OSError, ValueError) as exc:
                print(f"Could not load file: {exc}")
                continue
            print(f"Loaded {len(records)} months.")
            for err in errors:
                print(f"  skipped {err}")
        elif choice in {"2", "3", "5", "6", "7", "8"} and not records:
            print("Please load data first (option 1).")
        elif choice == "2":
            for key, value in analysis.summarize(records).items():
                print(f"  {key}: {value}")
        elif choice == "3":
            month = input("Month (YYYY-MM): ").strip()
            match = [r for r in records if r["month"] == month]
            if match:
                print_bill(calculate_bill(match[0]["kwh"]))
            else:
                print("Month not found.")
        elif choice == "4":
            try:
                print_bill(calculate_bill(float(input("kWh: "))))
            except ValueError as exc:
                print(f"Invalid input: {exc}")
        elif choice == "5":
            for year, total in analysis.yearly_totals(records).items():
                print(f"  {year}: {total} kWh")
        elif choice == "6":
            anomalies = analysis.detect_anomalies(records)
            if not anomalies:
                print("No anomalies found.")
            for a in anomalies:
                print(f"  {a['month']}: {a['kwh']} kWh (expected ~{a['expected_kwh']}, {a['deviation_pct']:+}%)")
        elif choice == "7":
            result = analysis.savings_suggestion(records)
            print(f"If the {len(result['items'])} highest months used {result['reduction_pct']:.0f}% less:")
            for item in result["items"]:
                print(f"  {item['month']}: save {item['saving']} TL")
            print(f"  Total saving: {result['total_saving']} TL")
        elif choice == "8":
            paths = report.save_all(records, analysis.detect_anomalies(records))
            print("Saved:", ", ".join(paths.values()))
        else:
            print("Invalid choice.")


if __name__ == "__main__":
    main()
