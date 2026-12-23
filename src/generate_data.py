"""Generate FICTIONAL monthly electricity consumption data (no real personal data)."""
import csv
import random
from pathlib import Path

# Rough seasonal pattern: winter heating and summer air-conditioning peaks.
SEASONAL_FACTOR = {1: 1.35, 2: 1.25, 3: 1.05, 4: 0.90, 5: 0.85, 6: 1.00,
                   7: 1.30, 8: 1.35, 9: 1.05, 10: 0.90, 11: 1.00, 12: 1.30}


def generate(start_year=2023, years=3, base_kwh=250, seed=42):
    """Return a list of (month 'YYYY-MM', kWh) rows. One month is a deliberate anomaly."""
    rng = random.Random(seed)
    rows = []
    for year in range(start_year, start_year + years):
        for month in range(1, 13):
            kwh = base_kwh * SEASONAL_FACTOR[month] * (1 + rng.uniform(-0.06, 0.06))
            if (year, month) == (start_year + 1, 5):  # injected anomaly for the analysis demo
                kwh *= 1.9
            rows.append((f"{year}-{month:02d}", round(kwh, 1)))
    return rows


def write_csv(path="data/sample_consumption.csv"):
    """Write deterministic fictional monthly consumption records to a CSV file and return its path."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["month", "consumption_kwh"])
        writer.writerows(generate())
    return path


if __name__ == "__main__":
    print(f"Written: {write_csv()}")
