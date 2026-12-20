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

The models are evaluated using a chronological data split, with 216,200 training records from 2020–2025 and 36,500 testing records from 2026.

## 4. Python Concepts and Libraries

The project demonstrates:

- Variables, data types, and operators
- Conditional statements and loops
- Lists, tuples, and dictionaries
- Functions, modules, and packages
- File handling and exception handling
- Input validation and unit testing

**Libraries:** NumPy, Pandas, Matplotlib, Seaborn, Scikit-learn, Joblib, and Pytest.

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

The application generates 16 analytical figures and successfully passed 187 local unit tests. The project was also executed in Google Colab.

![Machine Learning Performance](figures/13_ml_performance.png)

![Tariff Comparison](figures/10_tariff_comparison.png)

## 6. Installation and Usage

Clone the repository and navigate to the project directory:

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

Select option 13 to execute the complete analysis pipeline and generate the required datasets, models, and results.

Run automated tests:

```bash
python -m pytest -q
```

## 7. Google Colab and Video Presentation

**Google Colab Notebook:**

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

The dataset and electricity tariffs are synthetic and illustrative. The forecasting method uses rolling daily predictions based on historical observations. Therefore, the results do not represent official electricity bills or validated real-world forecasts.

Future improvements may include real smart meter data, official electricity tariffs, and real-world model validation.