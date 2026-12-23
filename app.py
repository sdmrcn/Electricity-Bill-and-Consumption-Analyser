"""Optional Streamlit interface for the SE307 electricity project.

Run from the root of the existing repository with:
    python -m streamlit run app.py

The CLI and core scientific modules remain unchanged. All tariffs and
generated data are educational simulations.
"""
from __future__ import annotations

from pathlib import Path
from tempfile import TemporaryDirectory

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

from src import analysis
from src.data_loader import load_consumption
from src.tariffs import (
    calculate_savings,
    calculate_time_of_use_bill,
    compare_tariffs,
)

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
RESULTS = ROOT / "results"

# Energy, comparison, anomaly and observed-value colors for the dark theme.
TEAL = "#F59E0B"
BLUE = "#60A5FA"
CORAL = "#F87171"
INK = "#F1F5F9"
GREEN = "#34D399"

PAGES = (
    "Overview",
    "Consumption Analysis",
    "Bills & Tariffs",
    "Energy Savings",
    "Model Performance",
    "Anomaly Detection",
)


@st.cache_data(show_spinner=False)
def _read_csv(path: str, modified_ns: int, size: int) -> pd.DataFrame:
    """The file timestamp and size refresh the cache after local regeneration."""
    return pd.read_csv(path)


def read_table(folder: Path, name: str, required: tuple[str, ...],
               numerical: tuple[str, ...] = (), *, silent_missing: bool = False):
    """Load a local artifact, validating its expected columns and numeric data."""
    path = folder / name
    try:
        meta = path.stat()
        table = _read_csv(str(path), meta.st_mtime_ns, meta.st_size)
        if table.empty:
            raise ValueError("The table is empty.")
        missing = set(required) - set(table.columns)
        if missing:
            raise ValueError("Missing columns: " + ", ".join(sorted(missing)))
        if numerical:
            numbers = table[list(numerical)].apply(pd.to_numeric, errors="raise")
            if not np.isfinite(numbers.to_numpy(dtype=float)).all():
                raise ValueError("Non-finite numeric values.")
            table = table.copy()
            table[list(numerical)] = numbers
        return table
    except FileNotFoundError:
        if not silent_missing:
            st.info(f"{name} is not available in this clone. Generate the outputs with CLI option 13.")
    except (OSError, ValueError, TypeError, pd.errors.ParserError) as exc:
        st.warning(f"Could not read {name}: {exc}")
    return None


def preparation_help():
    """Explain how to generate missing analysis artifacts without automatically retraining models."""
    st.markdown("### Prepare the analysis files")
    st.write(
        "Some large generated datasets, predictions and models are intentionally "
        "excluded from GitHub. For a fresh clone, run the existing command-line pipeline."
    )
    st.code("python main.py", language="powershell")
    st.write("Choose **13**, confirm with **y**, and wait until the pipeline finishes.")
    st.caption("The dashboard never trains models or overwrites data automatically.")


def title(heading, description):
    """Display a page heading and its explanatory caption."""
    st.title(heading)
    st.caption(description)


def metric_row(items, accents=None, prefix="metrics"):
    """Render metrics, optionally applying a semantic color to each card."""
    for index, (col, (label, value, detail)) in enumerate(zip(st.columns(len(items)), items)):
        with col:
            if accents is None:
                st.metric(label, value, help=detail)
            else:
                # A keyed container scopes custom colors to this metric only.
                with st.container(key=f"accent_{accents[index]}_{prefix}_{index}"):
                    st.metric(label, value, help=detail)


def format_kwh(value):
    """Format a consumption value in kilowatt-hours to one decimal place."""
    return f"{value:,.1f} kWh"


def format_tl(value):
    """Format a simulated monetary amount in Turkish lira to two decimal places."""
    return f"{value:,.2f} TL"


def format_percent(value):
    """Convert a fractional metric to a percentage with two decimal places."""
    return f"{100 * value:.2f}%"


def error_comparison(table, keys, unit):
    """Grouped bars: MAE and RMSE are individual errors, never additive."""
    ordered = table.sort_values(keys[0])
    chart_data = ordered[["model", *keys]].melt(
        id_vars="model", var_name="Metric", value_name="Error")
    metric_labels = {keys[0]: "MAE", keys[1]: "RMSE"}
    chart_data["Metric"] = chart_data["Metric"].map(metric_labels)
    chart = alt.Chart(chart_data).mark_bar(cornerRadiusEnd=3).encode(
        x=alt.X("model:N", title=None, sort=ordered["model"].tolist()),
        xOffset=alt.XOffset("Metric:N", sort=["MAE", "RMSE"]),
        y=alt.Y("Error:Q", title=f"Prediction error ({unit})", scale=alt.Scale(zero=True)),
        color=alt.Color("Metric:N", scale=alt.Scale(domain=["MAE", "RMSE"],
                                                   range=[TEAL, BLUE]),
                        legend=alt.Legend(orient="top")),
        tooltip=["model:N", "Metric:N", alt.Tooltip("Error:Q", format=".4f")],
    ).properties(height=300)
    st.altair_chart(chart, width="stretch")


def monthly_data():
    """Load and validate monthly totals, parsed dates and household-day counts."""
    cols = ("household_id", "month", "consumption_kwh", "recorded_days", "anomaly_days")
    df = read_table(DATA, "monthly_consumption.csv", cols,
                    ("consumption_kwh", "recorded_days", "anomaly_days"))
    if df is None:
        return None
    try:
        df = df.copy()
        df["month"] = pd.to_datetime(df["month"], format="%Y-%m", errors="raise")
        if ((df["recorded_days"] <= 0) | (df["consumption_kwh"] < 0) |
                (df["anomaly_days"] < 0) | (df["anomaly_days"] > df["recorded_days"])).any():
            raise ValueError("Invalid consumption or record counts.")
        return df
    except (ValueError, TypeError) as exc:
        st.warning(f"Monthly dataset is invalid: {exc}")
        return None


def monthly_chart(df, heading="Monthly electricity usage"):
    """Plot total consumption over time by summing the selected records for each month."""
    st.subheader(heading)
    monthly = df.groupby("month", as_index=False)["consumption_kwh"].sum()
    st.line_chart(monthly, x="month", y="consumption_kwh",
                  x_label="Month", y_label="Consumption (kWh)", color=TEAL)


def aggregate_energy(frame, granularity):
    """Sum household energy by day, Monday-start week, or calendar month."""
    if granularity not in {"Daily", "Weekly", "Monthly"}:
        raise ValueError("Unsupported time aggregation.")
    dates = pd.to_datetime(frame["date"], errors="raise")
    if dates.isna().any():
        raise ValueError("Missing dates.")
    energy = pd.to_numeric(frame["consumption_kwh"], errors="raise")
    if not np.isfinite(energy.to_numpy(dtype=float)).all() or (energy < 0).any():
        raise ValueError("Invalid consumption values.")
    if granularity == "Daily":
        periods = dates.dt.normalize()
    elif granularity == "Weekly":
        # Weeks begin on Monday; the edges of a dataset may be partial weeks.
        periods = dates.dt.to_period("W-SUN").dt.start_time
    else:
        periods = dates.dt.to_period("M").dt.start_time
    return (pd.DataFrame({"period": periods, "consumption_kwh": energy})
            .groupby("period", as_index=False)["consumption_kwh"].sum()
            .sort_values("period").reset_index(drop=True))


def daily_data():
    """Read recorded household-day energy; reject duplicates before aggregation."""
    cols = ("date", "household_id", "consumption_kwh")
    df = read_table(DATA, "daily_consumption.csv", cols, ("consumption_kwh",))
    if df is None:
        return None
    try:
        df = df[list(cols)].copy()
        df["date"] = pd.to_datetime(df["date"], format="%Y-%m-%d", errors="raise")
        if (df["date"].isna().any() or df["household_id"].isna().any()
                or df.duplicated(["date", "household_id"]).any()
                or (df["consumption_kwh"] < 0).any()):
            raise ValueError("Missing IDs, duplicate days, or invalid consumption.")
        return df
    except (TypeError, ValueError) as exc:
        st.warning(f"Daily dataset is invalid: {exc}")
        return None


def overview_trend(monthly):
    """Show total energy at the selected recorded time resolution."""
    st.subheader("Consumption over time")
    granularity = st.selectbox("Time aggregation", ["Daily", "Weekly", "Monthly"],
                               index=2, key="overview_granularity")
    if granularity == "Monthly":
        source = monthly.rename(columns={"month": "date"})
    else:
        source = daily_data()
        if source is None:
            st.info("Choose Monthly or regenerate the daily dataset with CLI option 13.")
            return
    trend = aggregate_energy(source, granularity)
    axis_label = {"Daily": "Date", "Weekly": "Week starting Monday", "Monthly": "Month"}[granularity]
    chart = alt.Chart(trend).mark_line(color=TEAL, strokeWidth=2.3).encode(
        x=alt.X("period:T", title=axis_label),
        y=alt.Y("consumption_kwh:Q", title=f"{granularity} total energy (kWh)",
                scale=alt.Scale(zero=True)),
        tooltip=[alt.Tooltip("period:T", title="Period start", format="%Y-%m-%d"),
                 alt.Tooltip("consumption_kwh:Q", title="Total (kWh)", format=",.2f")],
    ).properties(height=305)
    st.altair_chart(chart, width="stretch")
    st.caption(f"{len(trend):,} recorded {granularity.lower()} periods across all households."
               + (" First or last weeks may contain fewer than seven recorded days."
                  if granularity == "Weekly" else ""))


def overview():
    """Show dataset-level consumption summaries and available seasonal and tariff results."""
    title("Electricity overview", "Household energy analytics • SE307 Programming with Python")
    df = monthly_data()
    if df is None:
        preparation_help()
        st.write("Bills & Tariffs and Energy Savings remain available without generated datasets.")
        return
    # Use recorded household-days as the denominator for the daily average, not the number of months.
    total = df["consumption_kwh"].sum()
    period = f"{df['month'].min():%Y-%m} — {df['month'].max():%Y-%m}"
    st.markdown(
        f"<div class='period'><span>SYNTHETIC DATASET</span><strong>{period}</strong>"
        f"<span>Historical simulation</span></div>", unsafe_allow_html=True
    )
    metric_row([
        ("Total energy", format_kwh(total), "Sum of monthly consumption across all households."),
        ("Households", f"{df['household_id'].nunique():,}", "Distinct synthetic household identifiers."),
        ("Avg. daily use", f"{total / df['recorded_days'].sum():.2f} kWh", "Total energy divided by recorded household-days."),
        ("Synthetic anomalies", f"{int(df['anomaly_days'].sum()):,}", "Injected abnormal household-days, not model predictions."),
    ], accents=["energy", "info", "neutral", "alert"], prefix="overview")
    overview_trend(df)
    left, right = st.columns(2)
    with left:
        st.subheader("Seasonal patterns")
        season = read_table(RESULTS, "seasonal_analysis.csv",
                            ("season", "average_daily_kwh"), ("average_daily_kwh",))
        if season is not None:
            st.bar_chart(season, x="season", y="average_daily_kwh",
                         x_label="Season", y_label="Average daily use (kWh)", color=TEAL)
    with right:
        st.subheader("Recorded tariff comparison")
        tariffs = read_table(RESULTS, "tariff_summary.csv",
                             ("tariff", "average_bill_tl"), ("average_bill_tl",))
        if tariffs is not None:
            tariffs = tariffs.sort_values("average_bill_tl").copy()
            tariffs["tariff"] = tariffs["tariff"].str.replace("_", " ").str.title()
            st.bar_chart(tariffs, x="tariff", y="average_bill_tl",
                         x_label="Tariff", y_label="Mean monthly bill (TL)", color=BLUE)
    st.caption("All household records and tariff rates are synthetic educational examples.")


def consumption():
    """Filter generated household records or validate and analyze an uploaded monthly CSV."""
    title("Consumption analysis", "Explore generated household records or analyze an anonymized monthly CSV.")
    generated, uploaded = st.tabs(["Generated dataset", "Single-household CSV"])
    with generated:
        df = monthly_data()
        if df is not None:
            col1, col2 = st.columns(2)
            households = sorted(df["household_id"].astype(str).unique(), key=lambda x: (len(x), x))
            years = sorted(df["month"].dt.year.unique().tolist())
            with col1:
                household = st.selectbox("Household", ["All households", *households])
            with col2:
                year = st.selectbox("Year", ["All years", *years])
            selection = df
            if household != "All households":
                selection = selection[selection["household_id"].astype(str) == household]
            if year != "All years":
                selection = selection[selection["month"].dt.year == year]
            if selection.empty:
                st.info("No matching records.")
            else:
                metric_row([
                    ("Selected total", format_kwh(selection["consumption_kwh"].sum()), "Total across selected records."),
                    ("Household-months", f"{len(selection):,}", "Number of selected monthly household records."),
                    ("Avg. per day", f"{selection['consumption_kwh'].sum() / selection['recorded_days'].sum():.2f} kWh",
                     "Weighted average by recorded household-days."),
                ])
                monthly_chart(selection)
                table = selection.copy()
                table["month"] = table["month"].dt.strftime("%Y-%m")
                st.dataframe(table, hide_index=True, width="stretch")
                st.download_button("Download selected records", table.to_csv(index=False),
                                   file_name="selected_consumption.csv", mime="text/csv")
        else:
            preparation_help()
    with uploaded:
        st.write("The CSV must have the columns `month` (YYYY-MM) and `consumption_kwh`. "
                 "Only synthetic or anonymized data should be used.")
        st.download_button("Download CSV template",
                           "month,consumption_kwh\n2026-01,210\n2026-02,195\n2026-03,220\n",
                           file_name="consumption_template.csv", mime="text/csv")
        use_sample = st.checkbox("Use the included sample CSV", value=True)
        file = st.file_uploader("Upload a monthly consumption CSV", type=["csv"])
        try:
            if file is not None:
                # Reuse the existing path-based validator. No persistent upload is retained.
                with TemporaryDirectory(prefix="se307_") as directory:
                    path = Path(directory) / "uploaded.csv"
                    # utf-8-sig also accepts UTF-8 without a BOM.
                    path.write_text(file.getvalue().decode("utf-8-sig"), encoding="utf-8")
                    records, errors = load_consumption(path)
            elif use_sample:
                records, errors = load_consumption(DATA / "sample_consumption.csv")
            else:
                records, errors = [], []
            if errors:
                with st.expander(f"Skipped invalid rows ({len(errors)})"):
                    st.write(errors)
            if records:
                stats = analysis.summarize(records)
                metric_row([
                    ("Valid months", str(stats["months"]), "Successfully validated records."),
                    ("Total usage", format_kwh(stats["total_kwh"]), "Sum of valid monthly consumption."),
                    ("Average month", format_kwh(stats["average_kwh"]), "Average valid monthly consumption."),
                ])
                ts = pd.DataFrame(records)
                ts["month"] = pd.to_datetime(ts["month"], format="%Y-%m")
                st.line_chart(ts, x="month", y="kwh", x_label="Month",
                              y_label="Consumption (kWh)", color=TEAL)
                st.subheader("Unusual months")
                anomalies = analysis.detect_anomalies(records)
                if anomalies:
                    st.dataframe(pd.DataFrame(anomalies), hide_index=True, width="stretch")
                else:
                    st.info("No months flagged by the historical median rule (at least three observations of the same calendar month are needed).")
            elif file is not None or use_sample:
                st.info("No valid monthly records.")
        except (ValueError, OSError, UnicodeError) as exc:
            st.error(f"CSV validation failed: {exc}")


def bill_details(bill):
    """Display the individual cost components of a calculated electricity bill."""
    parts = [
        ("Energy cost", bill["energy_cost"]),
        ("Distribution fee", bill["distribution_fee"]),
        ("Consumption tax", bill["consumption_tax"]),
        ("VAT", bill["vat"]),
    ]
    st.dataframe(pd.DataFrame(parts, columns=["Component", "Amount (TL)"]),
                 hide_index=True, width="stretch",
                 column_config={"Amount (TL)": st.column_config.NumberColumn(format="%.2f")})


def budget_panel(calculated):
    """Compare a user-entered monthly budget with a simulated bill, not a real invoice."""
    st.subheader("Monthly budget")
    col1, col2 = st.columns(2)
    with col1:
        chosen = st.selectbox("Budget tariff", [b["tariff_name"] for b in calculated],
                              key="budget_tariff")
    with col2:
        limit = st.number_input("Monthly budget (TL)", min_value=1.0, max_value=10000000.0,
                                value=1000.0, step=50.0, key="monthly_budget")
    cost = next(b["total"] for b in calculated if b["tariff_name"] == chosen)
    ratio = cost / limit
    difference = limit - cost
    metric_row([
        ("Simulated bill", format_tl(cost), "Bill for the entered consumption and selected tariff."),
        ("Budget", format_tl(limit), "Your illustrative monthly spending limit."),
        ("Budget used", f"{ratio * 100:,.1f}%", "Simulated bill divided by the spending limit."),
    ], accents=["energy", "info", "alert" if ratio > 1 else "energy" if ratio >= .8 else "saving"],
       prefix="budget")
    # Cap the bar at 100%, but keep the full percentage and over-budget amount visible.
    bar_percent = min(100.0, ratio * 100)
    color = CORAL if ratio > 1 else TEAL if ratio >= .8 else GREEN
    st.markdown(
        f'<div class="budget-track" role="progressbar" aria-label="Budget used" '
        f'aria-valuemin="0" aria-valuemax="100" aria-valuenow="{bar_percent:.1f}">'
        f'<div style="width:{bar_percent:.3f}%;background:{color}"></div></div>',
        unsafe_allow_html=True)
    if ratio > 1:
        st.error(f"Over budget by {format_tl(-difference)}.")
    elif ratio >= .8:
        st.warning(f"Near budget limit. Remaining: {format_tl(difference)}.")
    else:
        st.success(f"Within budget. Remaining: {format_tl(difference)}.")
    st.caption("Illustrative monthly estimate using the consumption entered in Compare tariffs. "
               "This is not a utility invoice or a forecast.")


def bills():
    """Apply the existing tariff functions to the user's energy inputs and visualize the comparison."""
    title("Bills & tariffs", "Calculate and compare five educational electricity tariffs using the existing Python engine.")
    compare, custom, budget = st.tabs(["Compare tariffs", "Time-of-use calculator", "Budget planner"])
    with compare:
        kwh = st.number_input("Monthly consumption (kWh)", min_value=0.0,
                              max_value=100000.0, value=250.0, step=10.0)
        calculated = compare_tariffs(kwh)
        best = calculated[0]["total"]
        winners = [b["tariff_name"] for b in calculated if b["total"] == best]
        metric_row([
            ("Lowest simulated bill", format_tl(best), "Lowest total or a tie across the five simulated tariffs."),
            ("Best tariff", winners[0] if len(winners) == 1 else "Tie", ", ".join(winners)),
            ("Highest simulated bill", format_tl(calculated[-1]["total"]), "Largest total in the comparison."),
        ], accents=["saving", "energy", "alert"], prefix="tariffs")
        frame = pd.DataFrame(calculated)
        chart = alt.Chart(frame).mark_bar(color=TEAL, cornerRadiusEnd=3).encode(
            x=alt.X("total:Q", title="Total bill (TL)", scale=alt.Scale(zero=True)),
            y=alt.Y("tariff_name:N", title=None, sort=frame["tariff_name"].tolist()),
            tooltip=[alt.Tooltip("tariff_name:N", title="Tariff"),
                     alt.Tooltip("total:Q", title="Total (TL)", format=",.2f")],
        ).properties(height=210)
        st.altair_chart(chart, width="stretch")
        st.dataframe(frame[["tariff_name", "total", "effective_price_per_kwh"]].rename(columns={
            "tariff_name": "Tariff", "total": "Total (TL)",
            "effective_price_per_kwh": "Effective price (TL/kWh)"}),
            hide_index=True, width="stretch")
        chosen = st.selectbox("View bill breakdown", [b["tariff_name"] for b in calculated])
        selected = next(b for b in calculated if b["tariff_name"] == chosen)
        bill_details(selected)
        st.caption("Tariff rates are fictional. Time-of-use comparison assumes 45% day, 35% peak and 20% night consumption.")
    with custom:
        day, peak, night = st.columns(3)
        with day:
            d = st.number_input("Day usage (kWh)", 0.0, 100000.0, 120.0, 5.0)
        with peak:
            p = st.number_input("Peak usage (kWh)", 0.0, 100000.0, 80.0, 5.0)
        with night:
            n = st.number_input("Night usage (kWh)", 0.0, 100000.0, 50.0, 5.0)
        result = calculate_time_of_use_bill(d, p, n)
        metric_row([
            ("Total consumption", format_kwh(result["consumption_kwh"]), "Sum of entered periods."),
            ("Total bill", format_tl(result["total"]), "Simulated tariff total."),
        ])
        bill_details(result)
    with budget:
        budget_panel(calculated)


def savings():
    """Calculate a reduction scenario using the existing energy-saving engine."""
    title("Energy savings", "Estimate the bill reduction from a lower monthly consumption.")
    left, right = st.columns(2)
    names = {"tiered": "Six-tier", "residential": "Residential",
             "fixed": "Fixed rate", "commercial": "Commercial"}
    with left:
        kwh = st.number_input("Current monthly consumption (kWh)", 0.0, 100000.0, 250.0, 10.0)
        tariff = st.selectbox("Tariff", list(names), format_func=names.get)
    with right:
        reduction = st.slider("Consumption reduction (%)", 0, 100, 15)
    result = calculate_savings(kwh, reduction, tariff)
    metric_row([
        ("Energy saved", format_kwh(result["saved_kwh"]), "Monthly consumption difference."),
        ("Monthly saving", format_tl(result["monthly_saving"]), "Difference in simulated monthly bills."),
        ("Estimated annual saving", format_tl(result["annual_saving"]), "Assumes 12 identical months."),
    ], accents=["energy", "saving", "saving"], prefix="savings")
    a, b = st.columns(2)
    with a:
        st.subheader("Consumption")
        st.bar_chart(pd.DataFrame({"Scenario": ["Before", "After"],
                                   "kWh": [result["original_kwh"], result["reduced_kwh"]]}),
                     x="Scenario", y="kWh", y_label="Monthly energy (kWh)", color=TEAL, sort=False)
    with b:
        st.subheader("Simulated bill")
        st.bar_chart(pd.DataFrame({"Scenario": ["Before", "After"],
                                   "TL": [result["original_bill"], result["reduced_bill"]]}),
                     x="Scenario", y="TL", y_label="Monthly total (TL)", color=BLUE, sort=False)
    st.caption("Illustrative savings for fictional rates; annual savings assume 12 identical months.")


def model_performance():
    """Display saved daily forecasting and monthly billing metrics and available prediction summaries."""
    title("Model performance", "Recorded 2026 chronological test results • lower MAE and RMSE indicate lower prediction error.")
    daily, billing = st.tabs(["Daily consumption prediction", "Monthly billing prediction"])
    with daily:
        metrics = read_table(RESULTS, "regression_metrics.csv",
                             ("model", "MAE_kWh", "RMSE_kWh", "R2"), ("MAE_kWh", "RMSE_kWh", "R2"))
        if metrics is not None:
            best = metrics.loc[metrics["MAE_kWh"].idxmin()]
            metric_row([
                ("Lowest daily MAE", f"{best['MAE_kWh']:.4f} kWh", "Mean absolute error."),
                ("Best model by MAE", str(best["model"]), "On the recorded 2026 test set."),
                ("RMSE of selected model", f"{best['RMSE_kWh']:.4f} kWh", "Root mean squared error."),
            ])
            error_comparison(metrics, ["MAE_kWh", "RMSE_kWh"], "kWh")
            st.dataframe(metrics[["model", "MAE_kWh", "RMSE_kWh", "R2"]].round(4),
                         hide_index=True, width="stretch")
        series = read_table(RESULTS, "monthly_predictions.csv",
                            ("household_id", "month", "actual_kwh", "baseline_kwh",
                             "linear_regression_kwh", "random_forest_kwh"),
                            ("actual_kwh", "baseline_kwh", "linear_regression_kwh", "random_forest_kwh"),
                            silent_missing=True)
        if series is not None:
            st.subheader("Monthly aggregation of daily predictions")
            hh = st.selectbox("Prediction household", sorted(series["household_id"].unique().tolist()))
            cols = ["actual_kwh", "baseline_kwh", "linear_regression_kwh", "random_forest_kwh"]
            selected = series[series["household_id"] == hh].sort_values("month")
            st.line_chart(selected.set_index("month")[cols], y_label="Consumption (kWh)",
                          color=[INK, "#9CADBC", BLUE, TEAL])
        importance = read_table(RESULTS, "rf_feature_importance.csv",
                                ("feature", "importance"), ("importance",),
                                silent_missing=True)
        if importance is not None:
            with st.expander("Random Forest feature importance"):
                top = importance.nlargest(10, "importance")
                chart = alt.Chart(top).mark_bar(color=TEAL).encode(
                    x=alt.X("importance:Q", title="Relative importance"),
                    y=alt.Y("feature:N", title=None, sort=top["feature"].tolist()),
                    tooltip=["feature:N", alt.Tooltip("importance:Q", format=".4f")],
                ).properties(height=280)
                st.altair_chart(chart, width="stretch")
    with billing:
        data = read_table(RESULTS, "bill_prediction_metrics.csv",
                          ("model", "tariff", "MAE_TL", "RMSE_TL"),
                          ("MAE_TL", "RMSE_TL"))
        if data is not None:
            tariff = st.selectbox("Billing tariff", sorted(data["tariff"].unique()))
            selected = data[data["tariff"] == tariff].sort_values("MAE_TL")
            error_comparison(selected, ["MAE_TL", "RMSE_TL"], "TL")
            st.dataframe(selected[["model", "MAE_TL", "RMSE_TL"]].round(4),
                         hide_index=True, width="stretch")
            st.caption("Monthly bills are retrospective aggregates of rolling daily predictions, not fixed-origin annual forecasts.")
    st.caption("Results are based on synthetic data and may differ slightly between library versions. Daily predictions assume forecast-day temperature is available.")


def anomaly_detection():
    """Display evaluation metrics, the confusion matrix and observed household anomaly predictions."""
    title("Anomaly detection", "Isolation Forest • evaluation against synthetic labels on the 2026 test set")
    fields = ("precision", "recall", "f1_score", "balanced_accuracy", "true_negative",
              "false_positive", "false_negative", "true_positive")
    data = read_table(RESULTS, "anomaly_metrics.csv", fields, fields)
    if data is not None:
        row = data.iloc[0]
        metric_row([
            ("Precision", format_percent(row["precision"]), "Share of flagged records that were injected anomalies."),
            ("Recall", format_percent(row["recall"]), "Share of injected anomalies that were detected."),
            ("F1 score", format_percent(row["f1_score"]), "Harmonic mean of precision and recall."),
            ("Balanced accuracy", format_percent(row["balanced_accuracy"]), "Mean of normal and anomaly recall."),
        ])
        st.subheader("Confusion matrix")
        matrix = pd.DataFrame([
            [int(row["true_negative"]), int(row["false_positive"])],
            [int(row["false_negative"]), int(row["true_positive"])],
        ], index=["Actual normal", "Actual anomaly"],
            columns=["Predicted normal", "Predicted anomaly"])
        st.dataframe(matrix.style.background_gradient(cmap="Blues", axis=None).format("{:,}"),
                     width="stretch")
        st.caption("Rows = actual synthetic labels; columns = predicted labels.")
    rows = read_table(RESULTS, "anomaly_predictions.csv",
                      ("date", "household_id", "consumption_kwh", "historical_mean_kwh", "predicted_anomaly", "actual_anomaly"),
                      ("consumption_kwh", "historical_mean_kwh", "predicted_anomaly", "actual_anomaly"))
    if rows is not None:
        st.subheader("Household anomaly observations")
        hh = st.selectbox("Anomaly household", sorted(rows["household_id"].unique().tolist()))
        selected = rows[rows["household_id"] == hh].copy().sort_values("date")
        selected["Detection"] = np.where(selected["predicted_anomaly"] == 1, "Flagged", "Not flagged")
        scatter = alt.Chart(selected).mark_circle(size=55, opacity=.72).encode(
            x=alt.X("historical_mean_kwh:Q", title="Historical average (kWh)"),
            y=alt.Y("consumption_kwh:Q", title="Observed consumption (kWh)"),
            color=alt.Color("Detection:N", scale=alt.Scale(
                domain=["Not flagged", "Flagged"], range=[TEAL, CORAL])),
            tooltip=["date:N", "Detection:N",
                     alt.Tooltip("consumption_kwh:Q", format=".3f"),
                     alt.Tooltip("historical_mean_kwh:Q", format=".3f")],
        ).properties(height=340)
        st.altair_chart(scatter, width="stretch")
        flagged = selected[selected["predicted_anomaly"] == 1]
        st.write(f"Flagged observations for this household: **{len(flagged)}**")
        st.dataframe(flagged[["date", "consumption_kwh", "historical_mean_kwh", "actual_anomaly"]],
                     hide_index=True, width="stretch")
    st.caption("A flagged record is a statistical candidate; it is not proof of a physical fault. A non-flagged record is not guaranteed normal.")


def main():
    """Configure the Streamlit layout and route sidebar selections to the corresponding dashboard page."""
    st.set_page_config(page_title="Electricity Bill & Consumption Analyser",
                       page_icon="⚡", layout="wide", initial_sidebar_state="expanded")
    st.markdown("""
    <style>
    .block-container {max-width:1320px; padding-top:2.4rem; padding-bottom:2.5rem;}
    [data-testid="stMetric"] {background:#1E293B; border:1px solid #334155;
        border-radius:.8rem; padding:1rem 1.15rem; min-height:116px;}
    [data-testid="stMetricValue"] {font-size:clamp(1.1rem,1.55vw,1.45rem);
        font-weight:650; color:#F1F5F9; font-variant-numeric:tabular-nums;}
    [class*="st-key-accent_energy_"] [data-testid="stMetric"] {border-top:3px solid #F59E0B;}
    [class*="st-key-accent_energy_"] [data-testid="stMetricValue"] {color:#FBBF24;}
    [class*="st-key-accent_info_"] [data-testid="stMetric"] {border-top:3px solid #60A5FA;}
    [class*="st-key-accent_info_"] [data-testid="stMetricValue"] {color:#93C5FD;}
    [class*="st-key-accent_neutral_"] [data-testid="stMetric"] {border-top:3px solid #94A3B8;}
    [class*="st-key-accent_alert_"] [data-testid="stMetric"] {border-top:3px solid #F87171;}
    [class*="st-key-accent_alert_"] [data-testid="stMetricValue"] {color:#FCA5A5;}
    [class*="st-key-accent_saving_"] [data-testid="stMetric"] {border-top:3px solid #34D399;}
    [class*="st-key-accent_saving_"] [data-testid="stMetricValue"] {color:#6EE7B7;}
    [data-testid="stSidebar"] {border-right:1px solid #334155;}
    .side-brand {font-size:1.22rem; font-weight:750; letter-spacing:-.03em; line-height:1.22;
        margin:.25rem 0 .15rem; color:#FBBF24;}
    .side-caption {font-size:.82rem; color:#CBD5E1; margin:0 0 1.5rem;}
    .period {display:flex; flex-wrap:wrap; gap:.85rem; align-items:center; background:#1E293B;
        border:1px solid #334155; color:#F1F5F9; padding:.9rem 1.15rem;
        border-radius:.7rem; margin:.75rem 0 1rem;}
    .period span {font-size:.73rem; color:#FBBF24; font-weight:600;}
    .period strong {font-size:1.08rem;}
    .budget-track {background:#334155; width:100%; height:18px; border-radius:9px;
        margin:.8rem 0; overflow:hidden;}
    .budget-track > div {height:100%; border-radius:9px;}
    h1 {letter-spacing:-.035em;}
    </style>
    """, unsafe_allow_html=True)
    with st.sidebar:
        st.markdown("<div class='side-brand'>Electricity<br>Consumption Analyser</div>", unsafe_allow_html=True)
        st.markdown("<div class='side-caption'>SE307 • Educational simulation</div>", unsafe_allow_html=True)
        choice = st.radio("Navigation", PAGES, label_visibility="collapsed")
        st.divider()
        with st.expander("Run on a fresh clone"):
            st.write("Use the existing CLI to generate missing files.")
            st.code("python main.py", language="powershell")
            st.write("Choose option 13 and confirm with y.")
        st.caption("Şerife Sude Mercan")
    {
        "Overview": overview,
        "Consumption Analysis": consumption,
        "Bills & Tariffs": bills,
        "Energy Savings": savings,
        "Model Performance": model_performance,
        "Anomaly Detection": anomaly_detection,
    }[choice]()


if __name__ == "__main__":
    main()
