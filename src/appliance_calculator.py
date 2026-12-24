"""Estimate appliance energy for a fictional household using existing project rules."""

import math
from numbers import Integral

import pandas as pd

from src.appliance_profiles import calculate_energy

COLUMNS = ["Appliance", "Quantity", "Power (W)", "Hours/day",
           "Daily energy (kWh)", "Period energy (kWh)"]


def calculate_appliance_consumption(appliances, days=30):
    """Return one consumption row per appliance, without rounding before aggregation."""
    if isinstance(days, bool) or not isinstance(days, Integral) or not 1 <= days <= 31:
        raise ValueError("Billing period must be a whole number from 1 to 31 days.")

    rows = []
    for item in appliances:
        name = item["name"]
        count = item["count"]
        if not isinstance(name, str) or not name.strip():
            raise ValueError("Appliance name is required.")
        if isinstance(count, bool) or not isinstance(count, Integral) or not 1 <= count <= 100:
            raise ValueError("Quantity must be a whole number from 1 to 100.")
        power = float(item["watt"])
        hours = float(item["hours"])
        if not math.isfinite(power) or not 0 < power <= 100000:
            raise ValueError("Power must be positive and at most 100,000 W.")
        # Existing function checks hours and converts watts * hours into kWh.
        daily = calculate_energy(power, hours) * count
        rows.append({
            "Appliance": name.strip(),
            "Quantity": count,
            "Power (W)": power,
            "Hours/day": hours,
            "Daily energy (kWh)": daily,
            "Period energy (kWh)": daily * days,
        })

    # Keep the column names even when the user clears the whole appliance list.
    return pd.DataFrame(rows, columns=COLUMNS)
