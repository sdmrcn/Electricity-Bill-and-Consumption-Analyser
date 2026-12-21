"""Read and validate consumption data from a CSV file."""
import csv
import math
from datetime import datetime

REQUIRED_COLUMNS = {"month", "consumption_kwh"}


def load_consumption(path):
    """Load a CSV with columns month (YYYY-MM) and consumption_kwh.

    Returns (records, errors). records is a list of {"month": str, "kwh": float}
    sorted by month. Invalid rows are skipped and described in errors.
    """
    records, errors, seen = [], [], set()
    with open(path, newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        missing = REQUIRED_COLUMNS - set(reader.fieldnames or [])
        if missing:
            raise ValueError(f"Missing column(s): {', '.join(sorted(missing))}")
        for line_no, row in enumerate(reader, start=2):
            try:
                month = (row["month"] or "").strip()
                if len(month) != 7 or month[4] != "-":
                    raise ValueError("month must use YYYY-MM")
                datetime.strptime(month, "%Y-%m")
                kwh = float(row["consumption_kwh"])
                if not math.isfinite(kwh):
                    raise ValueError("consumption must be finite")
                if kwh < 0:
                    raise ValueError("negative consumption")
                if month in seen:
                    raise ValueError(f"duplicate month {month}")
            except (ValueError, TypeError) as exc:
                errors.append(f"line {line_no}: {exc}")
                continue
            seen.add(month)
            records.append({"month": month, "kwh": kwh})
    records.sort(key=lambda r: r["month"])
    return records, errors
