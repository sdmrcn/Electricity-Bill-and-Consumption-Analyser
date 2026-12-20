
"""Educational electricity tariff models.

All tariff rates are fictional and intended for simulation.
"""

from decimal import Decimal, ROUND_HALF_UP


def validate_number(value, name):
    """Convert a value to a finite non-negative Decimal."""

    try:
        number = Decimal(str(value))
    except (ValueError, ArithmeticError):
        raise ValueError(f"{name} must be numeric.")

    if not number.is_finite():
        raise ValueError(f"{name} must be finite.")

    if number < 0:
        raise ValueError(f"{name} cannot be negative.")

    return number


def money(value):
    """Round monetary values to two decimal places."""

    return value.quantize(
        Decimal("0.01"),
        rounding=ROUND_HALF_UP
    )


TIERED_RATES = [
    (100, "1.50"),
    (200, "2.00"),
    (300, "2.50"),
    (500, "3.00"),
    (750, "3.75"),
    (None, "4.50"),
]


TARIFFS = {
    "fixed": {
        "name": "Fixed Tariff",
        "rate": "2.75",
        "distribution": "0.65",
        "tax": "0.05",
        "vat": "0.10",
    },

    "tiered": {
        "name": "Six-Tier Tariff",
        "distribution": "0.65",
        "tax": "0.05",
        "vat": "0.10",
    },

    "residential": {
        "name": "Residential Tariff",
        "rate": "2.25",
        "distribution": "0.60",
        "tax": "0.05",
        "vat": "0.10",
    },

    "commercial": {
        "name": "Commercial Tariff",
        "rate": "3.50",
        "distribution": "0.85",
        "tax": "0.05",
        "vat": "0.20",
    },

    "time_of_use": {
        "name": "Time-of-Use Tariff",
        "day_rate": "2.50",
        "peak_rate": "4.25",
        "night_rate": "1.50",
        "distribution": "0.65",
        "tax": "0.05",
        "vat": "0.10",
    },
}


def calculate_tiered_energy(kwh):
    """Calculate cumulative energy cost across six tiers."""

    consumption = validate_number(kwh, "Consumption")

    remaining = consumption

    previous_limit = Decimal("0")

    total = Decimal("0")

    breakdown = []

    for index, (limit, rate) in enumerate(
        TIERED_RATES, start=1
    ):

        unit_price = Decimal(rate)

        if limit is None:
            used = remaining

        else:
            capacity = Decimal(limit) - previous_limit

            used = min(remaining, capacity)

        cost = used * unit_price

        total += cost

        breakdown.append({
            "tier": index,
            "consumption_kwh": float(used),
            "unit_price": float(unit_price),
            "energy_cost": float(money(cost)),
        })

        remaining -= used

        if limit is not None:
            previous_limit = Decimal(limit)

    return total, breakdown


def build_bill(kwh, energy, tariff):
    """Calculate fees, taxes and final bill."""

    config = TARIFFS[tariff]

    energy = money(energy)

    distribution = money(
        kwh * Decimal(config["distribution"])
    )

    consumption_tax = money(
        energy * Decimal(config["tax"])
    )

    subtotal = (
        energy
        + distribution
        + consumption_tax
    )

    vat = money(
        subtotal * Decimal(config["vat"])
    )

    total = money(subtotal + vat)

    return {
        "tariff": tariff,
        "tariff_name": config["name"],
        "consumption_kwh": float(kwh),
        "energy_cost": float(energy),
        "distribution_fee": float(distribution),
        "consumption_tax": float(consumption_tax),
        "subtotal": float(subtotal),
        "vat": float(vat),
        "total": float(total),
        "effective_price_per_kwh": (
            float(money(total / kwh))
            if kwh > 0 else 0.0
        ),
    }


def calculate_tariff_bill(kwh, tariff="tiered"):
    """Calculate a bill using the selected tariff."""

    consumption = validate_number(kwh, "Consumption")

    if tariff not in TARIFFS:
        raise ValueError("Unknown tariff.")

    if tariff == "time_of_use":
        raise ValueError(
            "Use calculate_time_of_use_bill "
            "with separate consumption periods."
        )

    if tariff == "tiered":

        energy, breakdown = calculate_tiered_energy(
            consumption
        )

    else:

        energy = (
            consumption
            * Decimal(TARIFFS[tariff]["rate"])
        )

        breakdown = []

    result = build_bill(
        consumption, energy, tariff
    )

    result["tier_breakdown"] = breakdown

    return result


def calculate_time_of_use_bill(
    day_kwh,
    peak_kwh,
    night_kwh
):
    """Calculate a bill using three consumption periods."""

    day = validate_number(day_kwh, "Day consumption")

    peak = validate_number(peak_kwh, "Peak consumption")

    night = validate_number(
        night_kwh, "Night consumption"
    )

    config = TARIFFS["time_of_use"]

    day_cost = day * Decimal(config["day_rate"])

    peak_cost = peak * Decimal(config["peak_rate"])

    night_cost = night * Decimal(config["night_rate"])

    energy = day_cost + peak_cost + night_cost

    consumption = day + peak + night

    result = build_bill(
        consumption,
        energy,
        "time_of_use"
    )

    result["period_breakdown"] = {
        "day_kwh": float(day),
        "peak_kwh": float(peak),
        "night_kwh": float(night),
        "day_cost": float(money(day_cost)),
        "peak_cost": float(money(peak_cost)),
        "night_cost": float(money(night_cost)),
    }

    return result


def compare_tariffs(kwh):
    """Compare tariffs for the same total consumption."""

    consumption = validate_number(kwh, "Consumption")

    results = []

    for tariff in (
        "fixed",
        "tiered",
        "residential",
        "commercial"
    ):

        results.append(
            calculate_tariff_bill(consumption, tariff)
        )

    # Assumed consumption distribution for comparison.
    # This is not measured time-of-use data.

    day = consumption * Decimal("0.45")

    peak = consumption * Decimal("0.35")

    night = consumption * Decimal("0.20")

    result = calculate_time_of_use_bill(
        day, peak, night
    )

    result["assumed_period_distribution"] = True

    results.append(result)

    return sorted(
        results,
        key=lambda item: item["total"]
    )


def calculate_savings(
    kwh,
    reduction_percent=10,
    tariff="tiered"
):
    """Estimate savings after reducing consumption."""

    consumption = validate_number(kwh, "Consumption")

    reduction = validate_number(
        reduction_percent, "Reduction percentage"
    )

    if reduction > 100:
        raise ValueError(
            "Reduction cannot exceed 100 percent."
        )

    reduced = consumption * (
        Decimal("1") - reduction / Decimal("100")
    )

    original_bill = calculate_tariff_bill(
        consumption, tariff
    )

    reduced_bill = calculate_tariff_bill(
        reduced, tariff
    )

    original_total = Decimal(
        str(original_bill["total"])
    )

    reduced_total = Decimal(
        str(reduced_bill["total"])
    )

    saving = original_total - reduced_total

    return {
        "original_kwh": float(consumption),
        "reduced_kwh": float(reduced),
        "saved_kwh": float(consumption - reduced),
        "original_bill": float(original_total),
        "reduced_bill": float(reduced_total),
        "monthly_saving": float(money(saving)),
        "annual_saving": float(money(saving * 12)),
    }


if __name__ == "__main__":

    print("=" * 65)
    print("ELECTRICITY TARIFF COMPARISON")
    print("Educational tariff simulation")
    print("=" * 65)

    for kwh in [100, 250, 400, 620, 850, 1200]:

        print(f"\nConsumption: {kwh} kWh")

        for result in compare_tariffs(kwh):

            print(
                f"{result['tariff_name']:<25}"
                f"{result['total']:>12.2f} TL"
            )

    print("\nSAVING SCENARIO")

    savings = calculate_savings(620, 15)

    for key, value in savings.items():
        print(f"{key:<25}: {value:.2f}")
