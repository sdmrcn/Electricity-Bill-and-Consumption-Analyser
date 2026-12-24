# Electricity Bill and Consumption Analyser

## 1. Project Information

| Information | Details |
|---|---|
| Course | SE307 – Programming with Python |
| Topic Code | SE307-58 |
| Student Name | Şerife Sude Mercan |
| Student ID | 220206045 |
| Project Type | Individual |
| GitHub Username | sdmrcn |

## 2. Project Overview

This Python-based application analyses household electricity consumption, calculates electricity bills, compares tariffs, estimates energy savings, predicts electricity consumption and detects anomalies.

The project combines fundamental Python programming concepts with statistical analysis, data visualization and machine learning.

Two interfaces are available:

- Command-line interface (CLI)
- Interactive Streamlit web interface

### Streamlit Dashboard

The dashboard includes seven pages:

| Page | Function |
|---|---|
| Overview | Consumption statistics and daily, weekly and monthly trends |
| Consumption Analysis | Household-based and time-based analysis |
| Bills & Tariffs | Bill calculation, tariff comparison and monthly budget planning |
| Appliance Calculator | Device-level consumption estimates, energy distribution and simulated bills |
| Energy Savings | Monthly and annual energy-saving estimates |
| Model Performance | Forecasting and billing model evaluation |
| Anomaly Detection | Isolation Forest results and anomaly visualization |

The dashboard uses the existing Python calculation and analysis modules.

The dashboard uses a dark navy theme with emerald-green and gold accents, uniform metric cards, interactive area charts with readable date labels, and a confusion-matrix heatmap. Heatmap labels show record counts; colors show proportions within each actual-label row. Monthly percentage changes are calculated from the recorded data. Recorded consumption can be grouped by day, week or month.

### Appliance Calculator

Users can add or remove example appliances and specify rated power (W), equivalent daily operating hours, quantity, and a billing period (1–31 days). The calculator uses the existing energy formula:

**Daily energy (kWh) = Power (W) × Hours per day × Quantity / 1000**

**Period energy (kWh) = Daily energy × Number of days**

For example, one 1,500 W appliance operating for four hours per day consumes 6 kWh per day, or 180 kWh over 30 days. The application's existing five illustrative tariffs are used to estimate a bill for the total consumption. The calculator shows a device table and an energy-distribution chart. The same fixed monthly tariff thresholds are used for the selected billing period; they are not prorated official rates.

The appliance list is maintained only in the user's Streamlit session; it does not change the synthetic dataset or trained models. The budget planner in Bills & Tariffs compares a user-defined monthly limit with the simulated bill.

## 3. Dataset and Methodology

A reproducible synthetic dataset was generated using household characteristics, appliance power ratings, operating hours and seasonal temperature variations.

| Dataset Property | Value |
|---|---:|
| Households | 100 |
| Appliance Profiles | 22 |
| Data Period | 2020–2026 |
| Daily Records | 255,700 |
| Monthly Records | 8,400 |
| Synthetic Anomalies | 5,119 |
| Random Seed | 42 |

Electricity consumption is calculated using:

**Energy (kWh) = Power (W) × Time (h) / 1000**

Five electricity tariff models are supported:

- Fixed-rate
- Six-tier
- Residential
- Commercial
- Time-of-use

Historical Moving Average provides a baseline for forecasting. Linear Regression provides an interpretable predictive model, while Random Forest captures nonlinear relationships.

Isolation Forest is used for anomaly detection.

The forecasting models are evaluated using a chronological split, with 216,200 usable training records from 2020–2025 and 36,500 testing records from 2026. A 30-day feature warm-up is applied per household.

All household data and tariff rates are synthetic and illustrative.

## 4. Python Concepts, Libraries and Tools

| Library / Tool | Purpose |
|---|---|
| NumPy | Numerical calculations |
| Pandas | Data processing and statistical analysis |
| Matplotlib | Data visualization |
| Seaborn | Statistical visualization |
| Scikit-learn | Machine learning and anomaly detection |
| Joblib | Saving trained machine learning models |
| Streamlit | Interactive web interface |
| Altair | Interactive dashboard charts |
| Pytest | Automated testing |
| Google Colab | Optional interactive notebook demonstration |
| Visual Studio Code | Development and debugging |
| ChatGPT | AI-assisted planning, coding, debugging, testing and documentation |

The application uses functions, modules, conditional statements, loops, data structures, file operations and exception handling.

All calculations, statistical analysis and machine learning are performed locally in Python without relying on an external AI service at runtime.

## 5. Results and Validation

### Consumption Analysis

| Metric | Result |
|---|---:|
| Total Consumption | 3,315,902.402 kWh |
| Mean Daily Household Consumption | 12.968 kWh |
| Missing Values | 0 |
| Negative Consumption Values | 0 |

### Daily Forecasting Performance

| Model | MAE (kWh) | RMSE (kWh) | R² |
|---|---:|---:|---:|
| Historical Baseline | 1.6744 | 2.8825 | 0.7070 |
| Linear Regression | 1.5009 | 2.5418 | 0.7722 |
| Random Forest | 0.9891 | 2.1749 | 0.8332 |

Random Forest achieved the best daily forecasting performance, while the historical baseline achieved lower monthly billing prediction errors.

### Anomaly Detection

| Metric | Isolation Forest |
|---|---:|
| Precision | 62.85% |
| Recall | 61.69% |
| F1 Score | 62.27% |
| Balanced Accuracy | 80.46% |

### Automated Testing

| Test Category | Passed |
|---|---:|
| Original Python tests | 195 |
| Existing Streamlit dashboard tests | 22 |
| Appliance calculator and interaction tests | 16 |
| **Total** | **233** |

All 233 automated tests passed in the final Windows/VS Code local test run. Eleven NumPy timedelta deprecation warnings were reported, but no tests failed. The new tests cover energy calculations, quantities, billing periods, invalid inputs and Streamlit form/navigation behavior.

The application also includes 16 analytical figures. The notebook was previously executed successfully in saved-results mode, and regression, anomaly and billing metrics were independently recomputed from prediction CSV files.

Results may differ slightly between library versions.

See `VALIDATION.md` for the earlier backend validation and `DASHBOARD.md` for the dashboard design and testing.

![Machine Learning Performance](figures/13_ml_performance.png)

![Tariff Comparison](figures/10_tariff_comparison.png)

## 6. Installation and Usage

Python 3.12 is recommended.

Clone the repository:

```bash
git clone https://github.com/sdmrcn/Electricity-Bill-and-Consumption-Analyser.git
cd Electricity-Bill-and-Consumption-Analyser
```

Create a virtual environment in Windows PowerShell:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

Install all dependencies, including the dashboard libraries:

```bash
python -m pip install -r requirements-ui.txt
```

### Command-Line Interface

```bash
python main.py
```

Large reproducible datasets, prediction files and trained models are not stored in the GitHub repository.

On a fresh clone, select menu option 13 and confirm with `y` when you want to regenerate the datasets, train the models, produce the results and run the tests. This overwrites generated analysis outputs.

This process may take several minutes.

Option 11 displays saved model performance. Option 1 expects a single-household monthly CSV with the columns `month,consumption_kwh`. Option 3 analyses the multi-household datasets.

### Streamlit Web Interface

```bash
python -m streamlit run app.py
```

Open the application at:

http://localhost:8501 (or the URL printed in the terminal). If the default port is occupied, use `python -m streamlit run app.py --server.port 8503`.

The bill, appliance and energy-saving calculators can operate without generated model results. The remaining analysis pages display an informative message if their required files are missing. The dashboard does not retrain models automatically.

### Run Tests

```bash
python -m pytest -q
```

## 7. Project Structure and Design

```text
Electricity-Bill-and-Consumption-Analyser/
├── app.py
├── main.py
├── src/
│   └── appliance_calculator.py  # plus existing analysis and ML modules
├── tests/
│   └── test_appliance_calculator.py  # plus existing tests
├── data/
├── figures/
├── results/
├── models/                    # generated locally
├── .streamlit/
├── Electricity_Analyser_Demo.ipynb
├── requirements.txt
├── requirements-ui.txt
├── DASHBOARD.md
├── VALIDATION.md
└── README.md
```

The `src/` directory contains the Python calculation, data processing, analysis and machine learning modules. Key modules include:

| File | Purpose |
|---|---|
| `src/appliance_profiles.py` | Equipment profiles and basic energy formula |
| `src/appliance_calculator.py` | Input validation and device-level energy estimation |
| `src/synthetic_data.py` | Reproducible synthetic household electricity data |
| `src/data_loader.py` | Monthly CSV parsing and validation |
| `src/tariffs.py` | Five illustrative bill models and savings calculations |
| `src/analysis.py`, `src/advanced_analysis.py` | Consumption statistics and comparisons |
| `src/ml_features.py` | Chronological feature preparation |
| `src/ml_regression.py` | Historical baseline, Linear Regression and Random Forest |
| `src/ml_anomaly.py` | Isolation Forest anomaly detection |
| `src/predictive_billing.py` | Bill estimates based on daily predictions |
| `src/visualization.py` | Analytical figures |

The `main.py` file provides the original command-line interface.

The `app.py` file provides the Streamlit dashboard and reuses the existing Python calculation modules rather than duplicating their logic.

The `tests/` directory contains automated tests for the core application and dashboard.

This modular design separates the calculation logic from the user interface, improving maintainability, testing and readability.

Large generated files and model artifacts can be recreated using the application.

## 8. Development Environment and Video Presentation

The primary development and demonstration environment is Visual Studio Code with the local Streamlit dashboard. The notebook provides an optional additional demonstration and is not required to run the project. Follow its setup and execution instructions if using it.

- [Open Notebook from GitHub in Google Colab](https://colab.research.google.com/github/sdmrcn/Electricity-Bill-and-Consumption-Analyser/blob/main/Electricity_Analyser_Demo.ipynb)
- [Google Colab Notebook](https://colab.research.google.com/drive/12aSh6YNIhakSRqjvM_CJlrYg1PBPyiDw?usp=sharing)

### Video Presentation

- Language: English
- Planned duration: approximately 5 minutes
- Google Drive Link: To be added before submission.

## 9. Individual Contribution and AI Usage

This project was completed as an individual course project by Şerife Sude Mercan.

Project responsibilities included:

- Project planning and repository management
- Python application implementation
- Synthetic dataset generation and analysis
- Electricity tariff and billing calculations
- Machine learning and anomaly detection
- Data visualization
- Streamlit dashboard and appliance consumption calculator
- Testing, debugging and documentation

Generative AI assistance was used during project planning, code development, dashboard implementation, debugging, test preparation and documentation.

The student executed the application, tested its functionality and reviewed the results.

## 10. Conclusion and Limitations

The project demonstrates the practical application of Python programming to electricity consumption analysis, billing calculations, statistical analysis, machine learning and interactive visualization.

The dataset and electricity tariffs are synthetic and illustrative.

The forecasting method uses rolling daily predictions based on prior observations and assumes that the forecast-day temperature is available. Monthly bills are retrospective aggregations of rolling daily predictions, not fixed-origin annual forecasts.

The results do not represent official electricity bills or validated real-world forecasts. Detected anomalies are statistical observations and do not necessarily indicate physical faults.

Future improvements may include real smart-meter data, official electricity tariffs and real-world model validation.
