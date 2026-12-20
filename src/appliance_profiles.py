
"""Electrical appliance profiles for synthetic energy simulation."""

import math


# Appliance power in watts and equivalent daily operating hours.
APPLIANCE_PROFILES = {
    "refrigerator": (150, 8.0),
    "freezer": (120, 8.0),
    "television": (100, 4.0),
    "washing_machine": (2000, 0.5),
    "dishwasher": (1800, 0.7),
    "air_conditioner": (1500, 4.0),
    "electric_heater": (2000, 3.0),
    "desktop_computer": (200, 4.0),
    "laptop": (65, 5.0),
    "lighting": (80, 5.0),
    "oven": (2200, 0.4),
    "microwave": (1200, 0.15),
    "kettle": (1800, 0.2),
    "water_heater": (2000, 1.0),
    "hair_dryer": (1800, 0.1),
    "vacuum_cleaner": (800, 0.15),
    "iron": (1800, 0.15),
    "router": (12, 24.0),
    "phone_charger": (15, 2.0),
    "electric_fan": (60, 3.0),
    "coffee_machine": (1000, 0.15),
    "clothes_dryer": (2500, 0.3),
}


def calculate_energy(power_w, hours):
    """Calculate electrical energy consumption in kWh."""

    power_w = float(power_w)
    hours = float(hours)

    if not math.isfinite(power_w) or not math.isfinite(hours):
        raise ValueError("Power and hours must be finite.")

    if power_w < 0:
        raise ValueError("Power cannot be negative.")

    if not 0 <= hours <= 24:
        raise ValueError("Daily operating hours must be between 0 and 24.")

    return power_w * hours / 1000


def get_appliance_profiles():
    """Return appliance profiles with daily energy consumption."""

    profiles = []

    for name, (power, hours) in APPLIANCE_PROFILES.items():

        profiles.append({
            "appliance": name,
            "power_w": power,
            "daily_hours": hours,
            "daily_energy_kwh": calculate_energy(power, hours)
        })

    return profiles


if __name__ == "__main__":

    profiles = get_appliance_profiles()

    print("ELECTRICAL APPLIANCE PROFILES")
    print("-" * 65)

    for item in profiles:
        print(
            f"{item['appliance']:<22}"
            f"{item['power_w']:>7.0f} W"
            f"{item['daily_hours']:>8.2f} h"
            f"{item['daily_energy_kwh']:>10.3f} kWh"
        )

    print("-" * 65)
    print(f"Total appliance types: {len(profiles)}")
