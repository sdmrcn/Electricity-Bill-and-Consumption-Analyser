# Optional Streamlit dashboard

This web-based interface is an optional extension to the existing SE307
Electricity Bill and Consumption Analyser. The CLI in `main.py` and all
calculation, analysis and training modules in `src/` remain unchanged.

## Install and run

From the repository root in the existing Python virtual environment:

```powershell
python -m pip install -r requirements-ui.txt
python -m streamlit run app.py
```

Open the local URL shown in the terminal (usually
`http://localhost:8501`). Stop the local server with Ctrl+C.

On a fresh clone, some large reproducible datasets and model outputs are
intentionally excluded from GitHub. The bill calculator and savings
calculator work immediately; analysis screens show a clear message when a
required output is missing. To generate all data and results, run
`python main.py`, select option 13 and confirm with `y`. This can take several
minutes. Then reopen or refresh the dashboard.

## Interface

- **Overview:** synthetic household totals, daily, weekly and monthly consumption trends, seasonal usage
  and recorded tariff comparison.
- **Consumption Analysis:** household/year filtering, CSV download, local
  sample CSV analysis and validation of uploaded anonymous monthly CSVs.
- **Bills & Tariffs:** five-tariff comparison, detailed bill components and
  separately entered day, peak and night consumption, and interactive monthly budget planning.
- **Energy Savings:** simulated monthly and annual savings for a chosen
  reduction and tariff.
- **Model Performance:** saved consumption and billing evaluation metrics,
  monthly aggregation of rolling predictions and Random Forest feature
  importance. It does not train models during page refreshes.
- **Anomaly Detection:** saved Precision, Recall, F1, balanced accuracy,
  confusion matrix and household anomaly observations when available.

All rates are fictional educational examples. A statistical anomaly is not
evidence of a physical fault. Only synthetic or anonymous data should be
uploaded. The upload is validated through a temporary file that is removed
after reading.

## Design

The interface uses a dark navy and amber theme with semantic colors for energy, comparison, savings and anomalies. The budget planner uses the existing simulated tariff calculations.

`app.py` calls the existing tariff and savings functions and uses the
existing CSV loader and historical analysis functions. Other pages read
generated CSV artifacts, with cache invalidation when files change. Missing
or invalid tables produce an informative message rather than starting
training or inventing results. `requirements-ui.txt` references the original
requirements and adds Streamlit and Altair for the interface. The original
Python application can still be run independently using `python main.py`.

## Tests

```powershell
python -m pytest -q
```

The new optional dashboard test module uses Streamlit AppTest to verify six
navigation pages, bill calculations, zero consumption, time-of-use periods,
three savings scenarios and graceful handling of missing generated files. Eight additional tests cover time aggregation and interactive budget planning.

Validation on the available project snapshot: 195 existing tests plus
22 dashboard tests passed (217 total) with Python 3.12 and Streamlit
1.53.0. A pytest dependency deprecation warning was reported by the test
environment; no test failed. Results may differ slightly between library
versions. Full model retraining is not required to launch the dashboard.

ChatGPT assistance was used for the optional interface implementation,
debugging, testing and documentation. The interface uses the local Python
calculation engine, not an external AI service.
