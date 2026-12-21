"""Electricity bill calculation with a tiered tariff.

All prices and rates are FICTIONAL example values, not a real tariff.
"""
from dataclasses import dataclass
import math


@dataclass(frozen=True)
class Tariff:
    # (tier size in kWh, price per kWh); None = no upper limit
    tiers: tuple = ((150, 2.00), (250, 2.60), (None, 3.40))
    distribution_fee_per_kwh: float = 0.80
    energy_fund_rate: float = 0.01      # applied to energy cost
    consumption_tax_rate: float = 0.05  # applied to energy cost
    vat_rate: float = 0.20              # applied to everything above


DEFAULT_TARIFF = Tariff()


def energy_cost(kwh, tariff=DEFAULT_TARIFF):
    """Cost of the energy itself, charged tier by tier."""
    if not math.isfinite(kwh) or kwh < 0:
        raise ValueError("kWh must be finite and non-negative")
    remaining, cost = kwh, 0.0
    for size, price in tariff.tiers:
        used = remaining if size is None else min(remaining, size)
        cost += used * price
        remaining -= used
        if remaining <= 0:
            break
    return cost


def calculate_bill(kwh, tariff=DEFAULT_TARIFF):
    """Return a dict with every bill component, rounded to 2 decimals."""
    energy = energy_cost(kwh, tariff)
    distribution = kwh * tariff.distribution_fee_per_kwh
    fund = energy * tariff.energy_fund_rate
    cons_tax = energy * tariff.consumption_tax_rate
    vat = (energy + distribution + fund + cons_tax) * tariff.vat_rate
    total = energy + distribution + fund + cons_tax + vat
    return {
        "kwh": kwh,
        "energy": round(energy, 2),
        "distribution": round(distribution, 2),
        "energy_fund": round(fund, 2),
        "consumption_tax": round(cons_tax, 2),
        "vat": round(vat, 2),
        "total": round(total, 2),
    }
