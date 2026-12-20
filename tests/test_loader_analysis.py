import pytest
from src.analysis import detect_anomalies, summarize, yearly_totals, savings_suggestion
from src.data_loader import load_consumption


def test_loader_skips_bad_rows(tmp_path):
    f = tmp_path / "d.csv"
    f.write_text("month,consumption_kwh\n2024-01,100\n2024-02,abc\n2024-13,50\n2024-01,90\n2024-03,-5\n2024-04,120\n")
    records, errors = load_consumption(f)
    assert [r["month"] for r in records] == ["2024-01", "2024-04"]
    assert len(errors) == 4


def test_loader_missing_column(tmp_path):
    f = tmp_path / "d.csv"
    f.write_text("month,kwh\n2024-01,100\n")
    with pytest.raises(ValueError):
        load_consumption(f)


def make(values_by_year):
    return [{"month": f"{y}-{m:02d}", "kwh": v} for y, vals in values_by_year.items() for m, v in vals]


def test_summary_and_yearly():
    recs = make({2023: [(1, 100), (2, 300)], 2024: [(1, 200)]})
    s = summarize(recs)
    assert s["total_kwh"] == 600 and s["highest_month"] == "2023-02"
    assert yearly_totals(recs) == {"2023": 400.0, "2024": 200.0}


def test_anomaly_detected_only_for_outlier():
    recs = make({2023: [(5, 100)], 2024: [(5, 190)], 2025: [(5, 105)]})
    found = detect_anomalies(recs)
    assert [a["month"] for a in found] == ["2024-05"]


def test_savings_positive():
    recs = make({2023: [(1, 500), (2, 400), (3, 300), (4, 100)]})
    assert savings_suggestion(recs)["total_saving"] > 0
