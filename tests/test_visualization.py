from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import pytest

from src.visualization import (
    DPI,
    read_csv_checked,
    save_figure,
    create_chart,
    plot_daily_consumption,
    plot_monthly_consumption,
    plot_annual_consumption,
    plot_ml_performance,
    plot_feature_importance,
    plot_bill_predictions,
)


@pytest.fixture
def daily_data():

    return pd.DataFrame({
        "date": pd.date_range(
            "2026-01-01",
            periods=31,
            freq="D"
        ),
        "household_id": 1,
        "consumption_kwh": 10.0
    })


@pytest.fixture
def monthly_data():

    return pd.DataFrame({
        "month": [
            "2026-01",
            "2026-02",
            "2026-03"
        ],
        "consumption_kwh": [
            310.0,
            280.0,
            320.0
        ]
    })


def test_dpi():

    assert DPI == 300


def test_missing_file(tmp_path):

    with pytest.raises(FileNotFoundError):

        read_csv_checked(
            tmp_path / "missing.csv"
        )


def test_empty_csv(tmp_path):

    path = tmp_path / "empty.csv"

    pd.DataFrame(
        columns=["value"]
    ).to_csv(path, index=False)

    with pytest.raises(ValueError):

        read_csv_checked(path)


def test_required_columns(tmp_path):

    path = tmp_path / "data.csv"

    pd.DataFrame({
        "value": [1, 2, 3]
    }).to_csv(path, index=False)

    with pytest.raises(ValueError):

        read_csv_checked(
            path,
            ["consumption_kwh"]
        )


def test_valid_csv(tmp_path):

    path = tmp_path / "data.csv"

    pd.DataFrame({
        "value": [1, 2, 3]
    }).to_csv(path, index=False)

    data = read_csv_checked(
        path,
        ["value"]
    )

    assert len(data) == 3


def test_chart_title():

    fig, ax = create_chart(
        "Test Chart",
        "Time",
        "Energy"
    )

    assert ax.get_title() == "Test Chart"

    plt.close(fig)


def test_axis_labels():

    fig, ax = create_chart(
        "Test",
        "Time",
        "Energy"
    )

    assert ax.get_xlabel() == "Time"
    assert ax.get_ylabel() == "Energy"

    plt.close(fig)


def test_save_figure(tmp_path):

    fig, ax = plt.subplots()

    ax.plot([1, 2, 3], [4, 5, 6])

    path = save_figure(
        fig,
        "test.png",
        tmp_path
    )

    assert path.exists()
    assert path.stat().st_size > 0


def test_png_signature(tmp_path):

    fig, ax = plt.subplots()

    path = save_figure(
        fig,
        "signature.png",
        tmp_path
    )

    with open(path, "rb") as file:

        signature = file.read(8)

    assert signature == b"\x89PNG\r\n\x1a\n"


def test_figure_closed(tmp_path):

    fig, ax = plt.subplots()

    number = fig.number

    save_figure(
        fig,
        "closed.png",
        tmp_path
    )

    assert not plt.fignum_exists(number)


def test_daily_plot(daily_data, tmp_path):

    path = plot_daily_consumption(
        daily_data,
        tmp_path
    )

    assert path.exists()


def test_monthly_plot(monthly_data, tmp_path):

    path = plot_monthly_consumption(
        monthly_data,
        tmp_path
    )

    assert path.exists()


def test_annual_plot(daily_data, tmp_path):

    path = plot_annual_consumption(
        daily_data,
        tmp_path
    )

    assert path.exists()


def test_ml_performance_plot(tmp_path):

    data = pd.DataFrame({
        "model": [
            "Baseline",
            "Linear Regression",
            "Random Forest"
        ],
        "MAE_kWh": [2.0, 1.5, 1.0],
        "RMSE_kWh": [3.0, 2.5, 2.0]
    })

    path = plot_ml_performance(
        data,
        tmp_path
    )

    assert path.exists()


def test_feature_importance_plot(tmp_path):

    data = pd.DataFrame({
        "feature": ["temperature", "lag_7"],
        "importance": [0.3, 0.7]
    })

    path = plot_feature_importance(
        data,
        tmp_path
    )

    assert path.exists()


def test_invalid_feature_importance(tmp_path):

    data = pd.DataFrame({
        "unknown": [1, 2]
    })

    with pytest.raises(ValueError):

        plot_feature_importance(
            data,
            tmp_path
        )


def test_bill_predictions_plot(tmp_path):

    data = pd.DataFrame({
        "household_id": [1, 1, 1],
        "month": ["2026-01"] * 3,
        "tariff": ["tiered"] * 3,
        "model": [
            "Baseline",
            "Linear Regression",
            "Random Forest"
        ],
        "actual_bill_tl": [1000] * 3,
        "predicted_bill_tl": [
            1010,
            1050,
            1020
        ]
    })

    path = plot_bill_predictions(
        data,
        tmp_path
    )

    assert path.exists()


def test_missing_tiered_tariff(tmp_path):

    data = pd.DataFrame({
        "tariff": ["fixed"]
    })

    with pytest.raises(ValueError):

        plot_bill_predictions(
            data,
            tmp_path
        )