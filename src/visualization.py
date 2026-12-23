from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns


# ==================================================
# CONFIGURATION
# ==================================================

ROOT = Path(__file__).resolve().parents[1]

DATA_DIR = ROOT / "data"
RESULTS_DIR = ROOT / "results"
FIGURES_DIR = ROOT / "figures"

DPI = 300

COLORS = {
    "primary": "#2563EB",
    "secondary": "#0891B2",
    "green": "#059669",
    "orange": "#EA580C",
    "red": "#DC2626",
    "purple": "#7C3AED",
    "dark": "#1E293B",
}

MODEL_COLORS = {
    "Baseline": "#64748B",
    "Linear Regression": "#2563EB",
    "Random Forest": "#059669",
}

sns.set_theme(
    style="whitegrid",
    context="notebook"
)

plt.rcParams.update({
    "figure.figsize": (12, 6),
    "figure.facecolor": "white",
    "axes.facecolor": "white",
    "axes.titlesize": 15,
    "axes.titleweight": "bold",
    "axes.labelsize": 11,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "font.family": "DejaVu Sans",
    "legend.frameon": False,
})


# ==================================================
# COMMON FUNCTIONS
# ==================================================

def read_csv_checked(path, required_columns=None):

    """Read a required result CSV and check its available columns."""
    path = Path(path)

    if not path.exists():
        raise FileNotFoundError(
            f"Required file not found: {path}"
        )

    data = pd.read_csv(path)

    if data.empty:
        raise ValueError(f"Empty dataset: {path.name}")

    if required_columns:

        missing = [
            c for c in required_columns
            if c not in data.columns
        ]

        if missing:
            raise ValueError(
                f"{path.name}: Missing columns {missing}"
            )

    return data


def save_figure(fig, filename, output_dir=FIGURES_DIR):

    """Save a figure to the requested output directory using the project's plotting conventions."""
    output_dir = Path(output_dir)

    output_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    path = output_dir / filename

    fig.text(
        0.5,
        0.012,
        "Electricity Bill and Consumption Analyser | "
        "Synthetic educational dataset",
        ha="center",
        fontsize=8,
        color="#64748B"
    )

    fig.tight_layout(rect=(0, 0.045, 1, 1))

    fig.savefig(
        path,
        dpi=DPI,
        bbox_inches="tight",
        facecolor="white"
    )

    plt.close(fig)

    print(f"[PASS] {filename}")

    return path


def create_chart(title, xlabel, ylabel):

    """Create a consistently styled figure with the supplied title and axis labels."""
    fig, ax = plt.subplots()

    ax.set_title(title, pad=18)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)

    return fig, ax


# ==================================================
# 01. DAILY CONSUMPTION
# ==================================================

def plot_daily_consumption(daily, output_dir=FIGURES_DIR):

    """Plot mean daily household consumption and its 30-day rolling mean."""
    data = daily.copy()

    data["date"] = pd.to_datetime(data["date"])

    trend = (
        data.groupby("date")["consumption_kwh"]
        .mean()
        .sort_index()
    )

    rolling = trend.rolling(
        30,
        min_periods=1
    ).mean()

    fig, ax = create_chart(
        "Daily Electricity Consumption",
        "Date",
        "Mean consumption per household (kWh/day)"
    )

    ax.plot(
        trend.index,
        trend.values,
        color=COLORS["primary"],
        alpha=0.30,
        linewidth=0.7,
        label="Daily mean"
    )

    ax.plot(
        rolling.index,
        rolling.values,
        color=COLORS["dark"],
        linewidth=1.8,
        label="30-day rolling mean"
    )

    ax.legend()

    return save_figure(
        fig,
        "01_daily_consumption.png",
        output_dir
    )


# ==================================================
# 02. MONTHLY CONSUMPTION
# ==================================================

def plot_monthly_consumption(monthly, output_dir=FIGURES_DIR):

    """Plot monthly total electricity consumption across all households."""
    data = monthly.copy()

    data["month"] = pd.to_datetime(data["month"])

    trend = (
        data.groupby("month")["consumption_kwh"]
        .sum()
        .sort_index()
    )

    fig, ax = create_chart(
        "Monthly Electricity Consumption",
        "Month",
        "Total consumption across households (kWh)"
    )

    ax.plot(
        trend.index,
        trend.values,
        color=COLORS["primary"],
        linewidth=2
    )

    ax.fill_between(
        trend.index,
        trend.values,
        alpha=0.12,
        color=COLORS["primary"]
    )

    return save_figure(
        fig,
        "02_monthly_consumption.png",
        output_dir
    )


# ==================================================
# 03. ANNUAL CONSUMPTION
# ==================================================

def plot_annual_consumption(daily, output_dir=FIGURES_DIR):

    """Compare the total electricity consumed in each recorded year."""
    data = daily.copy()

    data["year"] = pd.to_datetime(data["date"]).dt.year

    annual = (
        data.groupby("year")["consumption_kwh"]
        .sum()
        .sort_index()
    )

    fig, ax = create_chart(
        "Annual Electricity Consumption",
        "Year",
        "Total consumption (kWh)"
    )

    bars = ax.bar(
        annual.index.astype(str),
        annual.values,
        color=COLORS["primary"]
    )

    ax.bar_label(
        bars,
        labels=[f"{v:,.0f}" for v in annual.values],
        padding=4,
        fontsize=9
    )

    ax.set_ylim(0, annual.max() * 1.15)

    return save_figure(
        fig,
        "03_annual_consumption.png",
        output_dir
    )


# ==================================================
# 04. SEASONAL ANALYSIS
# ==================================================

def plot_seasonal_consumption(daily, output_dir=FIGURES_DIR):

    """Compare daily energy use across the four seasons."""
    order = [
        "Winter",
        "Spring",
        "Summer",
        "Autumn"
    ]

    seasonal = (
        daily.groupby("season")["consumption_kwh"]
        .mean()
        .reindex(order)
    )

    fig, ax = create_chart(
        "Seasonal Electricity Consumption",
        "Season",
        "Mean daily consumption (kWh/household)"
    )

    bars = ax.bar(
        seasonal.index,
        seasonal.values,
        color=[
            "#2563EB",
            "#059669",
            "#EA580C",
            "#A16207"
        ]
    )

    ax.bar_label(
        bars,
        fmt="%.2f",
        padding=4
    )

    ax.set_ylim(0, seasonal.max() * 1.2)

    return save_figure(
        fig,
        "04_seasonal_consumption.png",
        output_dir
    )


# ==================================================
# 05. WEEKDAY ANALYSIS
# ==================================================

def plot_weekday_consumption(daily, output_dir=FIGURES_DIR):

    """Compare consumption patterns by day of the week."""
    data = daily.copy()

    data["weekday"] = (
        pd.to_datetime(data["date"]).dt.day_name()
    )

    order = [
        "Monday",
        "Tuesday",
        "Wednesday",
        "Thursday",
        "Friday",
        "Saturday",
        "Sunday"
    ]

    weekday = (
        data.groupby("weekday")["consumption_kwh"]
        .mean()
        .reindex(order)
    )

    fig, ax = create_chart(
        "Electricity Consumption by Day of Week",
        "Day",
        "Mean daily consumption (kWh/household)"
    )

    bars = ax.bar(
        weekday.index,
        weekday.values,
        color=[
            COLORS["primary"]
        ] * 5 + [
            COLORS["orange"]
        ] * 2
    )

    ax.bar_label(
        bars,
        fmt="%.2f",
        padding=4
    )

    ax.set_ylim(0, weekday.max() * 1.2)

    return save_figure(
        fig,
        "05_weekday_consumption.png",
        output_dir
    )


# ==================================================
# 06. HOUSEHOLD COMPARISON
# ==================================================

def plot_household_comparison(daily, output_dir=FIGURES_DIR):

    """Compare mean household usage using the synthetic household identifiers and types."""
    households = (
        daily.groupby(
            ["household_id", "household_type"],
            as_index=False
        )["consumption_kwh"]
        .mean()
    )

    fig, ax = create_chart(
        "Electricity Consumption by Household Type",
        "Household type",
        "Mean daily consumption per household (kWh)"
    )

    sns.boxplot(
        data=households,
        x="household_type",
        y="consumption_kwh",
        color=COLORS["secondary"],
        ax=ax
    )

    ax.set_xlabel("Household type")
    ax.set_ylabel("Mean daily consumption (kWh)")

    ax.tick_params(axis="x", rotation=15)

    return save_figure(
        fig,
        "06_household_comparison.png",
        output_dir
    )


# ==================================================
# 07. CONSUMPTION DISTRIBUTION
# ==================================================

def plot_consumption_distribution(
    daily,
    output_dir=FIGURES_DIR
):

    """Visualize the distribution of daily electricity consumption."""
    values = daily["consumption_kwh"]

    fig, ax = create_chart(
        "Distribution of Daily Electricity Consumption",
        "Daily consumption (kWh)",
        "Number of household-day records"
    )

    ax.hist(
        values,
        bins=70,
        color=COLORS["primary"],
        alpha=0.80,
        edgecolor="white"
    )

    ax.axvline(
        values.mean(),
        color=COLORS["red"],
        linestyle="--",
        linewidth=2,
        label=f"Mean: {values.mean():.2f} kWh"
    )

    ax.axvline(
        values.median(),
        color=COLORS["green"],
        linestyle="--",
        linewidth=2,
        label=f"Median: {values.median():.2f} kWh"
    )

    ax.legend()

    return save_figure(
        fig,
        "07_consumption_distribution.png",
        output_dir
    )


# ==================================================
# 08. TEMPERATURE ANALYSIS
# ==================================================

def plot_temperature_relationship(
    daily,
    output_dir=FIGURES_DIR
):

    """Visualize the relationship between temperature and consumption using a reproducible sample."""
    sample = daily.sample(
        n=min(10000, len(daily)),
        random_state=42
    )

    fig, ax = create_chart(
        "Temperature vs. Electricity Consumption",
        "Temperature (°C)",
        "Daily consumption (kWh)"
    )

    ax.scatter(
        sample["temperature_c"],
        sample["consumption_kwh"],
        s=10,
        alpha=0.18,
        color=COLORS["primary"]
    )

    data = daily.copy()

    data["temperature_bin"] = (
        data["temperature_c"].round()
    )

    trend = (
        data.groupby("temperature_bin")["consumption_kwh"]
        .agg(["mean", "count"])
    )

    trend = trend[trend["count"] >= 30]

    ax.plot(
        trend.index,
        trend["mean"],
        color=COLORS["red"],
        linewidth=2.5,
        label="Mean consumption by temperature"
    )

    ax.legend()

    return save_figure(
        fig,
        "08_temperature_relationship.png",
        output_dir
    )


# ==================================================
# 09. CORRELATION MATRIX
# ==================================================

def plot_correlation_matrix(daily, output_dir=FIGURES_DIR):

    """Visualize correlations between consumption and selected numerical household or weather variables."""
    columns = [
        "household_size",
        "house_area_m2",
        "temperature_c",
        "is_weekend",
        "appliance_count",
        "heating_hours",
        "cooling_hours",
        "consumption_kwh"
    ]

    correlation = daily[columns].corr()

    labels = [
        "Household size",
        "House area",
        "Temperature",
        "Weekend",
        "Appliance count",
        "Heating hours",
        "Cooling hours",
        "Consumption"
    ]

    correlation.index = labels
    correlation.columns = labels

    fig, ax = plt.subplots(figsize=(11, 9))

    sns.heatmap(
        correlation,
        annot=True,
        fmt=".2f",
        cmap="RdBu_r",
        center=0,
        vmin=-1,
        vmax=1,
        square=True,
        linewidths=0.5,
        ax=ax
    )

    ax.set_title(
        "Electricity Consumption Correlation Matrix",
        pad=18
    )

    ax.tick_params(axis="x", rotation=35)

    return save_figure(
        fig,
        "09_correlation_matrix.png",
        output_dir
    )


# ==================================================
# 10. TARIFF COMPARISON
# ==================================================

def plot_tariff_comparison(summary, output_dir=FIGURES_DIR):

    """Compare the simulated tariffs using their recorded average monthly bills."""
    data = summary.sort_values(
        "average_bill_tl"
    )

    fig, ax = create_chart(
        "Electricity Tariff Comparison",
        "Average monthly bill (TL)",
        "Simulated tariff"
    )

    bars = ax.barh(
        data["tariff"],
        data["average_bill_tl"],
        color=COLORS["primary"]
    )

    ax.bar_label(
        bars,
        fmt="%.2f",
        padding=5
    )

    ax.set_xlim(
        0,
        data["average_bill_tl"].max() * 1.2
    )

    ax.invert_yaxis()

    return save_figure(
        fig,
        "10_tariff_comparison.png",
        output_dir
    )


# ==================================================
# 11. ENERGY SAVINGS
# ==================================================

def plot_energy_savings(savings, output_dir=FIGURES_DIR):

    """Visualize estimated savings across the tested consumption-reduction scenarios."""
    data = savings.sort_values("reduction_pct")

    fig, ax = create_chart(
        "Electricity Consumption and Bill Savings",
        "Energy consumption reduction (%)",
        "Reduction (%)"
    )

    ax.plot(
        data["reduction_pct"],
        data["reduction_pct"],
        marker="o",
        linewidth=2,
        color=COLORS["primary"],
        label="Energy reduction"
    )

    ax.plot(
        data["reduction_pct"],
        data["bill_reduction_pct"],
        marker="s",
        linewidth=2,
        color=COLORS["green"],
        label="Bill reduction"
    )

    ax.legend()

    return save_figure(
        fig,
        "11_energy_savings.png",
        output_dir
    )


# ==================================================
# 12. ACTUAL VS PREDICTED CONSUMPTION
# ==================================================

def plot_consumption_predictions(
    predictions,
    output_dir=FIGURES_DIR
):

    """Compare date-level mean actual and predicted consumption for the three forecasting approaches."""
    data = predictions.copy()

    data["date"] = pd.to_datetime(data["date"])

    columns = [
        "actual_kwh",
        "baseline_kwh",
        "linear_regression_kwh",
        "random_forest_kwh"
    ]

    trend = (
        data.groupby("date")[columns]
        .mean()
        .sort_index()
    )

    fig, ax = create_chart(
        "Actual vs. Predicted Daily Consumption — 2026",
        "Date",
        "Mean consumption per household (kWh/day)"
    )

    ax.plot(
        trend.index,
        trend["actual_kwh"],
        color=COLORS["dark"],
        linewidth=2,
        label="Actual synthetic consumption"
    )

    models = {
        "baseline_kwh": "Baseline",
        "linear_regression_kwh": "Linear Regression",
        "random_forest_kwh": "Random Forest"
    }

    for column, name in models.items():

        ax.plot(
            trend.index,
            trend[column],
            color=MODEL_COLORS[name],
            linewidth=1.2,
            alpha=0.85,
            label=name
        )

    ax.legend()

    return save_figure(
        fig,
        "12_consumption_predictions.png",
        output_dir
    )


# ==================================================
# 13. ML PERFORMANCE
# ==================================================

def plot_ml_performance(metrics, output_dir=FIGURES_DIR):

    """Compare the forecasting models using their saved evaluation metrics."""
    data = metrics.sort_values("RMSE_kWh")

    x = np.arange(len(data))

    width = 0.34

    fig, ax = create_chart(
        "Daily Consumption Prediction Performance",
        "Model",
        "Prediction error (kWh)"
    )

    mae = ax.bar(
        x - width / 2,
        data["MAE_kWh"],
        width,
        label="MAE",
        color=COLORS["secondary"]
    )

    rmse = ax.bar(
        x + width / 2,
        data["RMSE_kWh"],
        width,
        label="RMSE",
        color=COLORS["primary"]
    )

    ax.set_xticks(x)
    ax.set_xticklabels(data["model"])

    ax.bar_label(mae, fmt="%.3f", padding=3)
    ax.bar_label(rmse, fmt="%.3f", padding=3)

    ax.set_ylim(
        0,
        data["RMSE_kWh"].max() * 1.25
    )

    ax.legend()

    return save_figure(
        fig,
        "13_ml_performance.png",
        output_dir
    )


# ==================================================
# 14. RANDOM FOREST FEATURE IMPORTANCE
# ==================================================

def plot_feature_importance(
    importance,
    output_dir=FIGURES_DIR
):

    """Visualize the saved Random Forest feature importance values."""
    data = importance.copy()

    data.columns = [
        str(c).strip().lower().replace(" ", "_")
        for c in data.columns
    ]

    feature_column = next(
        (
            c for c in [
                "feature",
                "feature_name",
                "features"
            ]
            if c in data.columns
        ),
        None
    )

    importance_column = next(
        (
            c for c in [
                "importance",
                "feature_importance",
                "importance_score"
            ]
            if c in data.columns
        ),
        None
    )

    if feature_column is None or importance_column is None:

        raise ValueError(
            "Unrecognized feature importance columns: "
            f"{list(data.columns)}"
        )

    data = (
        data.sort_values(
            importance_column,
            ascending=False
        )
        .head(10)
        .sort_values(importance_column)
    )

    fig, ax = create_chart(
        "Random Forest — Top 10 Feature Importances",
        "Impurity-based feature importance",
        "Feature"
    )

    bars = ax.barh(
        data[feature_column],
        data[importance_column],
        color=COLORS["green"]
    )

    ax.bar_label(
        bars,
        fmt="%.4f",
        padding=4
    )

    ax.set_xlim(
        0,
        data[importance_column].max() * 1.2
    )

    return save_figure(
        fig,
        "14_feature_importance.png",
        output_dir
    )


# ==================================================
# 15. ANOMALY DETECTION
# ==================================================

def plot_anomaly_detection(
    predictions,
    output_dir=FIGURES_DIR
):

    """Plot observed consumption against historical means and show the full-test-set confusion matrix."""
    from sklearn.metrics import confusion_matrix

    data = predictions.copy()

    normal = data[data["predicted_anomaly"] == 0]

    anomaly = data[data["predicted_anomaly"] == 1]

    normal = normal.sample(
        n=min(5000, len(normal)),
        random_state=42
    )

    fig, axes = plt.subplots(
        1,
        2,
        figsize=(15, 6)
    )

    axes[0].scatter(
        normal["historical_mean_kwh"],
        normal["consumption_kwh"],
        color=COLORS["primary"],
        alpha=0.20,
        s=10,
        label="Predicted normal"
    )

    axes[0].scatter(
        anomaly["historical_mean_kwh"],
        anomaly["consumption_kwh"],
        color=COLORS["red"],
        alpha=0.65,
        s=18,
        label="Predicted anomaly"
    )

    axes[0].set_title("Isolation Forest Detection")

    axes[0].set_xlabel(
        "Historical mean consumption (kWh)"
    )

    axes[0].set_ylabel(
        "Observed consumption (kWh)"
    )

    axes[0].legend()

    matrix = confusion_matrix(
        data["actual_anomaly"],
        data["predicted_anomaly"],
        labels=[0, 1]
    )

    sns.heatmap(
        matrix,
        annot=True,
        fmt=",d",
        cmap="Blues",
        cbar=False,
        xticklabels=["Normal", "Anomaly"],
        yticklabels=["Normal", "Anomaly"],
        ax=axes[1]
    )

    axes[1].set_title("Confusion Matrix — Full Test Set")
    axes[1].set_xlabel("Predicted class")
    axes[1].set_ylabel("Actual synthetic class")

    return save_figure(
        fig,
        "15_anomaly_detection.png",
        output_dir
    )


# ==================================================
# 16. PREDICTIVE BILLING
# ==================================================

def plot_bill_predictions(bills, output_dir=FIGURES_DIR):

    """Compare actual and predicted mean monthly bills for the tiered tariff."""
    data = bills[
        bills["tariff"] == "tiered"
    ].copy()

    if data.empty:
        raise ValueError("Tiered tariff records not found.")

    data["month"] = pd.to_datetime(data["month"])

    actual = (
        data.drop_duplicates(
            ["household_id", "month"]
        )
        .groupby("month")["actual_bill_tl"]
        .mean()
        .sort_index()
    )

    predicted = (
        data.groupby(
            ["month", "model"]
        )["predicted_bill_tl"]
        .mean()
        .unstack("model")
        .sort_index()
    )

    fig, ax = create_chart(
        "Actual vs. Predicted Monthly Electricity Bills",
        "Month — 2026",
        "Mean monthly bill per household (TL)"
    )

    ax.plot(
        actual.index,
        actual.values,
        marker="o",
        linewidth=2.5,
        color=COLORS["dark"],
        label="Actual simulated bill"
    )

    for model in predicted.columns:

        ax.plot(
            predicted.index,
            predicted[model],
            marker="s",
            linestyle="--",
            linewidth=1.7,
            color=MODEL_COLORS.get(
                model,
                COLORS["purple"]
            ),
            label=model
        )

    ax.legend()

    fig.autofmt_xdate()

    return save_figure(
        fig,
        "16_bill_predictions.png",
        output_dir
    )


# ==================================================
# MAIN EXECUTION
# ==================================================

def generate_all_figures(output_dir=FIGURES_DIR):

    """Load the required saved data and result tables and generate all analytical figures."""
    print("=" * 65)
    print("ELECTRICITY CONSUMPTION DATA VISUALIZATION")
    print("=" * 65)

    daily = read_csv_checked(
        DATA_DIR / "daily_consumption.csv"
    )

    monthly = read_csv_checked(
        DATA_DIR / "monthly_consumption.csv"
    )

    tariff_summary = read_csv_checked(
        RESULTS_DIR / "tariff_summary.csv"
    )

    savings = read_csv_checked(
        RESULTS_DIR / "savings_analysis.csv"
    )

    regression_predictions = read_csv_checked(
        RESULTS_DIR / "regression_predictions.csv"
    )

    regression_metrics = read_csv_checked(
        RESULTS_DIR / "regression_metrics.csv"
    )

    importance = read_csv_checked(
        RESULTS_DIR / "rf_feature_importance.csv"
    )

    anomaly_predictions = read_csv_checked(
        RESULTS_DIR / "anomaly_predictions.csv"
    )

    bills = read_csv_checked(
        RESULTS_DIR / "predicted_bills.csv"
    )

    paths = [
        plot_daily_consumption(daily, output_dir),
        plot_monthly_consumption(monthly, output_dir),
        plot_annual_consumption(daily, output_dir),
        plot_seasonal_consumption(daily, output_dir),
        plot_weekday_consumption(daily, output_dir),
        plot_household_comparison(daily, output_dir),
        plot_consumption_distribution(daily, output_dir),
        plot_temperature_relationship(daily, output_dir),
        plot_correlation_matrix(daily, output_dir),
        plot_tariff_comparison(tariff_summary, output_dir),
        plot_energy_savings(savings, output_dir),
        plot_consumption_predictions(
            regression_predictions,
            output_dir
        ),
        plot_ml_performance(
            regression_metrics,
            output_dir
        ),
        plot_feature_importance(
            importance,
            output_dir
        ),
        plot_anomaly_detection(
            anomaly_predictions,
            output_dir
        ),
        plot_bill_predictions(bills, output_dir),
    ]

    print("\n" + "=" * 65)
    print("VISUALIZATION COMPLETED")
    print(f"Generated figures : {len(paths)}")
    print(f"Resolution        : {DPI} DPI")
    print(f"Output directory  : {output_dir}")
    print("=" * 65)

    return paths


if __name__ == "__main__":
    generate_all_figures()