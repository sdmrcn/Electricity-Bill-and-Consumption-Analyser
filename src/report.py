"""Charts built with matplotlib. Each function returns the figure and optionally saves it."""
import matplotlib.pyplot as plt

from .analysis import seasonal_profile
from .bill import DEFAULT_TARIFF, calculate_bill


def _finish(fig, path):
    """Adjust figure spacing, optionally save the figure, and return it to the caller."""
    fig.tight_layout()
    if path:
        fig.savefig(path, dpi=120)
    return fig


def plot_monthly_consumption(records, anomalies=(), path=None):
    """Plot monthly usage and highlight months flagged by the historical anomaly rule."""
    fig, ax = plt.subplots(figsize=(10, 4))
    months = [r["month"] for r in records]
    ax.plot(months, [r["kwh"] for r in records], marker="o", markersize=3, label="Consumption")
    flagged = {a["month"] for a in anomalies}
    ax.scatter([r["month"] for r in records if r["month"] in flagged],
               [r["kwh"] for r in records if r["month"] in flagged],
               color="red", zorder=3, label="Anomaly")
    ax.set_title("Monthly consumption (kWh)")
    ax.set_ylabel("kWh")
    ax.set_xticks(months[::3])
    ax.tick_params(axis="x", rotation=45)
    ax.legend()
    return _finish(fig, path)


def plot_monthly_bills(records, tariff=DEFAULT_TARIFF, path=None):
    """Plot simulated basic-tariff bills calculated from each month's consumption."""
    fig, ax = plt.subplots(figsize=(10, 4))
    months = [r["month"] for r in records]
    ax.bar(months, [calculate_bill(r["kwh"], tariff)["total"] for r in records])
    ax.set_title("Monthly bill total (fictional tariff)")
    ax.set_ylabel("Amount (TL)")
    ax.set_xticks(months[::3])
    ax.tick_params(axis="x", rotation=45)
    return _finish(fig, path)


def plot_seasonal_profile(records, path=None):
    """Plot average consumption for each calendar month."""
    profile = seasonal_profile(records)
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.bar(list(profile.keys()), list(profile.values()))
    ax.set_title("Average consumption per calendar month")
    ax.set_xlabel("Month")
    ax.set_ylabel("kWh")
    ax.set_xticks(range(1, 13))
    return _finish(fig, path)


def save_all(records, anomalies, folder="charts"):
    """Save all charts as PNG files and return their paths."""
    from pathlib import Path
    Path(folder).mkdir(parents=True, exist_ok=True)
    paths = {
        "consumption": f"{folder}/monthly_consumption.png",
        "bills": f"{folder}/monthly_bills.png",
        "seasonal": f"{folder}/seasonal_profile.png",
    }
    for fig in (plot_monthly_consumption(records, anomalies, paths["consumption"]),
                plot_monthly_bills(records, path=paths["bills"]),
                plot_seasonal_profile(records, paths["seasonal"])):
        plt.close(fig)
    return paths
