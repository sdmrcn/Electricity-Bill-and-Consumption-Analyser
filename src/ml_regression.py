
"""Electricity consumption forecasting using machine learning."""

from pathlib import Path
from time import perf_counter

import joblib
import numpy as np
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import (
    OneHotEncoder,
    StandardScaler,
)
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor

from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score,
    mean_absolute_percentage_error,
)

from src.ml_features import (
    NUMERIC_FEATURES,
    CATEGORICAL_FEATURES,
    RANDOM_STATE,
    load_daily_data,
    prepare_dataset,
    chronological_split,
    get_xy,
)


ROOT = Path(__file__).resolve().parents[1]

MODELS_DIR = ROOT / "models"

RESULTS_DIR = ROOT / "results"


def create_preprocessor(scale_numeric=True):
    """Create preprocessing pipeline."""

    numeric_transformer = (
        StandardScaler()
        if scale_numeric
        else "passthrough"
    )

    return ColumnTransformer(
        transformers=[
            (
                "numeric",
                numeric_transformer,
                NUMERIC_FEATURES
            ),
            (
                "categorical",
                OneHotEncoder(
                    handle_unknown="ignore",
                    sparse_output=False
                ),
                CATEGORICAL_FEATURES
            ),
        ],
        remainder="drop"
    )


def create_linear_model():
    """Create Linear Regression pipeline."""

    return Pipeline([
        (
            "preprocessor",
            create_preprocessor(
                scale_numeric=True
            )
        ),
        (
            "regressor",
            LinearRegression()
        ),
    ])


def create_random_forest(
    n_estimators=100,
    max_depth=14,
    n_jobs=2
):
    """Create Random Forest regression pipeline."""

    return Pipeline([
        (
            "preprocessor",
            create_preprocessor(
                scale_numeric=False
            )
        ),
        (
            "regressor",
            RandomForestRegressor(
                n_estimators=n_estimators,
                max_depth=max_depth,
                min_samples_leaf=5,
                max_features=0.8,
                random_state=RANDOM_STATE,
                n_jobs=n_jobs,
            )
        ),
    ])


def baseline_predict(X):
    """Predict consumption using the previous 7-day mean."""

    return X["rolling_mean_7"].to_numpy()


def predict_consumption(model, X):
    """Generate physically non-negative predictions."""

    predictions = model.predict(X)

    return np.maximum(predictions, 0)


def evaluate_predictions(y_true, y_pred):
    """Calculate regression performance metrics."""

    actual = np.asarray(
        y_true, dtype=float
    )

    predicted = np.asarray(
        y_pred, dtype=float
    )

    if actual.ndim != 1 or predicted.ndim != 1:
        raise ValueError("Expected one-dimensional arrays.")

    if actual.shape != predicted.shape:
        raise ValueError("Prediction length mismatch.")

    if len(actual) < 2:
        raise ValueError("At least two records are required.")

    if not np.isfinite(actual).all():
        raise ValueError("Invalid actual values.")

    if not np.isfinite(predicted).all():
        raise ValueError("Invalid predicted values.")

    if (actual < 0).any() or (predicted < 0).any():
        raise ValueError("Negative consumption values.")

    mae = mean_absolute_error(
        actual, predicted
    )

    mse = mean_squared_error(
        actual, predicted
    )

    rmse = np.sqrt(mse)

    r2 = r2_score(
        actual, predicted
    )

    # MAPE is undefined for zero actual consumption.
    nonzero = actual > 0

    mape = (
        mean_absolute_percentage_error(
            actual[nonzero],
            predicted[nonzero]
        ) * 100
        if nonzero.any()
        else np.nan
    )

    bias = np.mean(
        predicted - actual
    )

    return {
        "MAE_kWh": float(mae),
        "MSE_kWh2": float(mse),
        "RMSE_kWh": float(rmse),
        "R2": float(r2),
        "MAPE_pct": float(mape),
        "MAPE_records": int(nonzero.sum()),
        "Bias_kWh": float(bias),
    }


def train_model(model, X_train, y_train):
    """Train a model and measure training duration."""

    start = perf_counter()

    model.fit(X_train, y_train)

    duration = perf_counter() - start

    return model, duration


def save_feature_importance(model):

    """Map transformed feature names to Random Forest importances, rank them and save the table."""
    preprocessor = model.named_steps[
        "preprocessor"
    ]

    regressor = model.named_steps[
        "regressor"
    ]

    feature_names = (
        preprocessor.get_feature_names_out()
    )

    importance = pd.DataFrame({
        "feature": feature_names,
        "importance": regressor.feature_importances_,
    })

    importance = importance.sort_values(
        "importance",
        ascending=False
    ).reset_index(drop=True)

    importance["rank"] = (
        importance.index + 1
    )

    importance.to_csv(
        RESULTS_DIR / "rf_feature_importance.csv",
        index=False
    )

    return importance


def run_regression():

    """Evaluate the historical baseline, train regression models on earlier data, and save test predictions and metrics."""
    MODELS_DIR.mkdir(
        parents=True, exist_ok=True
    )

    RESULTS_DIR.mkdir(
        parents=True, exist_ok=True
    )

    daily = load_daily_data()

    prepared = prepare_dataset(daily)

    train, test = chronological_split(
        prepared
    )

    X_train, y_train = get_xy(train)

    X_test, y_test = get_xy(test)

    print("=" * 65)
    print("ELECTRICITY CONSUMPTION FORECASTING")
    print("=" * 65)

    print(f"Training records: {len(train):,}")
    print(f"Testing records : {len(test):,}")

    metrics = []

    predictions = test[[
        "date",
        "household_id",
        "household_type",
        "consumption_kwh",
        "is_anomaly",
    ]].copy()

    predictions = predictions.rename(
        columns={
            "consumption_kwh": "actual_kwh"
        }
    )

    # Historical baseline.
    print("\n[1/3] Historical baseline")

    baseline = baseline_predict(X_test)

    result = evaluate_predictions(
        y_test, baseline
    )

    result["model"] = "Historical Baseline"

    result["training_time_s"] = 0.0

    metrics.append(result)

    predictions["baseline_kwh"] = baseline

    print(
        f"MAE : {result['MAE_kWh']:.4f} kWh"
    )

    print(
        f"RMSE: {result['RMSE_kWh']:.4f} kWh"
    )

    # Linear Regression.
    print("\n[2/3] Training Linear Regression...")

    linear_model = create_linear_model()

    linear_model, linear_time = train_model(
        linear_model,
        X_train,
        y_train
    )

    linear_predictions = predict_consumption(
        linear_model,
        X_test
    )

    result = evaluate_predictions(
        y_test,
        linear_predictions
    )

    result["model"] = "Linear Regression"

    result["training_time_s"] = linear_time

    metrics.append(result)

    predictions["linear_regression_kwh"] = (
        linear_predictions
    )

    joblib.dump(
        linear_model,
        MODELS_DIR / "linear_regression.joblib"
    )

    print(
        f"MAE : {result['MAE_kWh']:.4f} kWh"
    )

    print(
        f"RMSE: {result['RMSE_kWh']:.4f} kWh"
    )

    print(
        f"Training time: {linear_time:.2f} s"
    )

    # Random Forest.
    print("\n[3/3] Training Random Forest...")

    forest_model = create_random_forest()

    forest_model, forest_time = train_model(
        forest_model,
        X_train,
        y_train
    )

    forest_predictions = predict_consumption(
        forest_model,
        X_test
    )

    result = evaluate_predictions(
        y_test,
        forest_predictions
    )

    result["model"] = "Random Forest"

    result["training_time_s"] = forest_time

    metrics.append(result)

    predictions["random_forest_kwh"] = (
        forest_predictions
    )

    joblib.dump(
        forest_model,
        MODELS_DIR / "random_forest.joblib",
        compress=3
    )

    print(
        f"MAE : {result['MAE_kWh']:.4f} kWh"
    )

    print(
        f"RMSE: {result['RMSE_kWh']:.4f} kWh"
    )

    print(
        f"Training time: {forest_time:.2f} s"
    )

    # Performance comparison.
    comparison = pd.DataFrame(metrics)

    comparison = comparison.sort_values(
        "RMSE_kWh"
    ).reset_index(drop=True)

    baseline_rmse = comparison.loc[
        comparison["model"] == "Historical Baseline",
        "RMSE_kWh"
    ].iloc[0]

    comparison["RMSE_improvement_pct"] = (
        (baseline_rmse - comparison["RMSE_kWh"])
        / baseline_rmse * 100
        if baseline_rmse > 0
        else np.nan
    )

    comparison.to_csv(
        RESULTS_DIR / "regression_metrics.csv",
        index=False
    )

    # Prediction errors.
    predictions["linear_error_kwh"] = (
        predictions["linear_regression_kwh"]
        - predictions["actual_kwh"]
    )

    predictions["forest_error_kwh"] = (
        predictions["random_forest_kwh"]
        - predictions["actual_kwh"]
    )

    predictions.to_csv(
        RESULTS_DIR / "regression_predictions.csv",
        index=False
    )

    importance = save_feature_importance(
        forest_model
    )

    # Separate normal and anomalous performance.
    subgroup_results = []

    prediction_columns = {
        "Historical Baseline": "baseline_kwh",
        "Linear Regression": "linear_regression_kwh",
        "Random Forest": "random_forest_kwh",
    }

    for label, group in predictions.groupby(
        "is_anomaly"
    ):

        if len(group) < 2:
            continue

        for name, column in prediction_columns.items():

            result = evaluate_predictions(
                group["actual_kwh"],
                group[column]
            )

            result["model"] = name

            result["group"] = (
                "Normal"
                if label == 0
                else "Anomaly"
            )

            result["records"] = len(group)

            subgroup_results.append(result)

    subgroup = pd.DataFrame(
        subgroup_results
    )

    subgroup.to_csv(
        RESULTS_DIR / "regression_subgroups.csv",
        index=False
    )

    print("\n" + "=" * 65)
    print("MODEL PERFORMANCE COMPARISON")
    print("=" * 65)

    print(
        comparison.round(4)
        .to_string(index=False)
    )

    print("\nNORMAL / ANOMALY PERFORMANCE")

    print(
        subgroup.round(4)
        .to_string(index=False)
    )

    print("\nTOP 10 RANDOM FOREST FEATURES")

    print(
        importance.head(10)
        .round(4)
        .to_string(index=False)
    )

    print(
        f"\nLowest test RMSE: "
        f"{comparison.iloc[0]['model']}"
    )

    print(
        f"Prediction records: {len(predictions):,}"
    )

    print(f"Models saved to : {MODELS_DIR}")

    print(f"Results saved to: {RESULTS_DIR}")

    print("REGRESSION TRAINING COMPLETED")

    print("=" * 65)


if __name__ == "__main__":
    run_regression()
