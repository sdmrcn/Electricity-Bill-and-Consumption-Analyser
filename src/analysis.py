"""Consumption analysis: statistics, trends, anomalies and saving suggestions."""
from collections import defaultdict
from statistics import mean, median

from .bill import DEFAULT_TARIFF, calculate_bill


def summarize(records):
    """Basic statistics over all months."""
    if not records:
        raise ValueError("no data")
    values = [r["kwh"] for r in records]
    highest = max(records, key=lambda r: r["kwh"])
    lowest = min(records, key=lambda r: r["kwh"])
    return {
        "months": len(records),
        "total_kwh": round(sum(values), 1),
        "average_kwh": round(mean(values), 1),
        "highest_month": highest["month"], "highest_kwh": highest["kwh"],
        "lowest_month": lowest["month"], "lowest_kwh": lowest["kwh"],
    }


def yearly_totals(records):
    """Total kWh per year, e.g. {'2023': 3500.2}."""
    totals = defaultdict(float)
    for r in records:
        totals[r["month"][:4]] += r["kwh"]
    return {year: round(v, 1) for year, v in sorted(totals.items())}


def seasonal_profile(records):
    """Average kWh for each calendar month (1-12) across all years."""
    groups = defaultdict(list)
    for r in records:
        groups[int(r["month"][5:7])].append(r["kwh"])
    return {m: round(mean(v), 1) for m, v in sorted(groups.items())}


def month_over_month(records):
    """Percentage change versus the previous month."""
    changes = []
    for prev, cur in zip(records, records[1:]):
        pct = (cur["kwh"] - prev["kwh"]) / prev["kwh"] * 100 if prev["kwh"] else None
        changes.append({"month": cur["month"], "change_pct": None if pct is None else round(pct, 1)})
    return changes


def detect_anomalies(records, tolerance=0.30, min_years=3):
    """Flag months that differ from the median of the same calendar month by > tolerance.

    Comparing with the same calendar month avoids flagging normal seasonal peaks.
    """
    groups = defaultdict(list)
    for r in records:
        groups[int(r["month"][5:7])].append(r["kwh"])
    anomalies = []
    for r in records:
        values = groups[int(r["month"][5:7])]
        if len(values) < min_years:
            continue
        expected = median(values)
        # A positive observation against a zero baseline is unusual, but
        # a relative percentage cannot be defined.
        deviation = ((r["kwh"] - expected) / expected
                     if expected > 0 else None)
        if ((deviation is None and r["kwh"] > 0)
                or (deviation is not None and abs(deviation) > tolerance)):
            anomalies.append({"month": r["month"], "kwh": r["kwh"],
                              "expected_kwh": round(expected, 1),
                              "deviation_pct": (round(deviation * 100, 1)
                                                if deviation is not None else None)})
    return anomalies


def savings_suggestion(records, reduction=0.10, top_n=3, tariff=DEFAULT_TARIFF):
    """Estimate the bill saving if the top_n highest months used `reduction` less."""
    top = sorted(records, key=lambda r: r["kwh"], reverse=True)[:top_n]
    items, total = [], 0.0
    for r in top:
        before = calculate_bill(r["kwh"], tariff)["total"]
        after = calculate_bill(r["kwh"] * (1 - reduction), tariff)["total"]
        items.append({"month": r["month"], "kwh": r["kwh"], "saving": round(before - after, 2)})
        total += before - after
    return {"reduction_pct": reduction * 100, "items": items, "total_saving": round(total, 2)}
