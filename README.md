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

This project is a Python-based application developed to analyse household electricity consumption, calculate electricity bills, compare tariffs, estimate energy savings, predict electricity consumption, and detect anomalies.

The application combines fundamental Python programming concepts with statistical analysis, data visualization, and machine learning through a menu-driven command-line interface.

## 3. Dataset and Methodology

A reproducible synthetic dataset was generated using household characteristics, appliance power ratings, operating hours, and seasonal temperature variations.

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

The application supports five electricity tariff models: fixed-rate, tiered, residential, commercial, and time-of-use.

Historical Moving Average, Linear Regression, and Random Forest are used for daily consumption forecasting. Isolation Forest is used for anomaly detection.

The models are evaluated using a chronological data split, with 216,200 usable training records from 2020–2025 (after a 30-day feature warm-up per household) and 36,500 testing records from 2026.

## 4. Python Concepts and Libraries

### External Libraries and Tools

| Library / Tool | Purpose |
|---|---|
| NumPy | Numerical calculations |
| Pandas | Data processing and statistical analysis |
| Matplotlib | Data visualization |
| Seaborn | Statistical visualization |
| Scikit-learn | Machine learning and anomaly detection |
| Joblib | Saving trained machine learning models |
| Pytest | Automated unit testing |
| Google Colab | Interactive project demonstration |
| ChatGPT | AI-assisted coding, debugging, testing and documentation |

Artificial intelligence assistance was used during development.
The application performs its calculations, statistical analysis
and machine learning locally in Python without relying on an
external AI service at runtime.

## 5. Results and Validation

### Consumption Analysis

| Metric | Result |
|---|---:|
| Total Consumption | 3,315,902.402 kWh |
| Mean Daily Household Consumption | 12.968 kWh |
| Missing Values | 0 |
| Negative Consumption Values | 0 |

### Machine Learning Performance

| Model | MAE (kWh) | RMSE (kWh) | R² |
|---|---:|---:|---:|
| Historical Baseline | 1.6744 | 2.8825 | 0.7070 |
| Linear Regression | 1.5009 | 2.5418 | 0.7722 |
| Random Forest | 0.9891 | 2.1749 | 0.8332 |

Random Forest achieved the best daily forecasting performance, while the historical baseline achieved lower monthly billing prediction errors.

Isolation Forest achieved 62.85% precision, 61.69% recall, and a 62.27% F1-score.

The application includes 16 analytical figures. The final submission passed 195 unit tests (187 original tests plus 8 new edge-case tests). All seven code cells of the final notebook were executed successfully in saved-results mode. Regression, anomaly and billing metrics were independently recomputed from the included prediction CSV files. The earlier demonstration was also executed in Google Colab. See `VALIDATION.md` for the scope of these checks.

![Machine Learning Performance](figures/13_ml_performance.png)

![Tariff Comparison](figures/10_tariff_comparison.png)

## 6. Installation and Usage

Extract the submission ZIP and open the inner project directory in VS Code. It contains `main.py`, `src/`, `data/`, `results/`, `models/`, `figures/` and the notebook.

Create a fresh Python environment (recommended: Python 3.12). In Windows PowerShell, run:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe main.py
```

Alternatively, clone the repository (make sure it contains the final submission revision) and navigate to the project directory:

```bash
git clone https://github.com/sdmrcn/Electricity-Bill-and-Consumption-Analyser.git
cd Electricity-Bill-and-Consumption-Analyser
```

Install the required libraries:

```bash
python -m pip install -r requirements.txt
```

Run the application:

```bash
python main.py
```

The included datasets, trained models, CSV results, and figures are ready for demonstration. Select option 11 to see saved model performance. Option 1 expects a single-household CSV with exactly one record per month (`month,consumption_kwh`); option 3 analyses the multi-household datasets. Select option 13 and confirm only when you intend to regenerate all data, retrain the models, overwrite the saved results, and run the tests.

The included Joblib model files are snapshots from the original training environment (scikit-learn 1.10.0, as recorded in the original environment metadata). They are not loaded by the demonstration. Regenerate models with option 13 for the installed library versions instead of assuming cross-version pickle compatibility.

Run automated tests:

```bash
python -m pytest -q
```
Large reproducible datasets, generated prediction files and trained model files are excluded from GitHub to keep the repository manageable. These files can be regenerated using menu option 13 or the Google Colab notebook.

## 7. Google Colab and Video Presentation

**Notebook:** Open `Electricity_Analyser_Demo.ipynb` inside the extracted project folder in VS Code/Jupyter, using the project's Python environment. If running in Colab, upload and extract the complete ZIP in `/content` and open the included notebook. Run cells in order. The default uses included results, so the demonstration does not need to retrain Random Forest. Set `REGENERATE = True` in the setup cell to rebuild the full analysis.

**Google Colab Notebook:

[Open in Google Colab](https://colab.research.google.com/github/sdmrcn/Electricity-Bill-and-Consumption-Analyser/blob/main/Electricity_Analyser_Demo.ipynb)

**Video Presentation:**

- Language: English
- Duration: 5 minutes
- Google Drive Link: To be added before submission.

## 8. Individual Contribution and AI Usage

This project was completed as an individual course project by Şerife Sude Mercan.

Project responsibilities included implementation, data analysis, testing, debugging, visualization, documentation, and repository management.

Generative AI assistance was used during project planning, code development, debugging, test preparation, and documentation. The student executed the application, tested its functionality, and reviewed the results.

## 9. Conclusion and Limitations

The project demonstrates the practical application of Python programming to electricity consumption analysis, billing calculations, statistical analysis, and machine learning.

The dataset and electricity tariffs are synthetic and illustrative. The forecasting method uses rolling daily predictions based on prior observations and assumes the forecast-day temperature is available. Monthly bills are retrospective aggregations of rolling daily predictions, not fixed-origin annual forecasts. Therefore, the results do not represent official electricity bills or validated real-world forecasts.

Future improvements may include real smart meter data, official electricity tariffs, and real-world model validation.
