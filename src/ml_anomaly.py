
"""Electricity consumption anomaly detection using Isolation Forest."""

from pathlib import Path
from time import perf_counter

import joblib
import numpy as np
import pandas as pd

from sklearn.ensemble import IsolationForest

from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    roc_auc_score,
    average_precision_score,
    classification_report,
)

from src.ml_features import (
    RANDOM_STATE,
    load_daily_data,
    prepare_dataset,
    chronological_split,
)


ROOT = Path(__file__).resolve().parents[1]

MODELS_DIR = ROOT / "models"
RESULTS_DIR = ROOT / "results"

CONTAMINATION = 0.02


ANOMALY_FEATURES = [
    "consumption_kwh",
    "historical_mean_7",
    "historical_mean_30",
    "deviation_kwh",
    "absolute_deviation_kwh",
    "consumption_ratio",
    "relative_deviation",
    "historical_z_score",
    "temperature_c",
    "heating_degree",
    "cooling_degree",
    "household_size",
    "appliance_count",
    "is_weekend",
]


def build_anomaly_features(data):

    """Describe observed consumption relative to historical means and variability, with safe nonzero denominators."""
    features = pd.DataFrame(index=data.index)

    actual = data["consumption_kwh"]

    mean_7 = data["rolling_mean_7"]

    mean_30 = data["rolling_mean_30"]

    std_30 = data["rolling_std_30"]

    # Protect relative deviations and standardized differences from division by near-zero historical values.
    safe_mean = mean_7.clip(lower=0.1)

    safe_std = std_30.clip(lower=0.1)

    deviation = actual - mean_7

    features["consumption_kwh"] = actual

    features["historical_mean_7"] = mean_7

    features["historical_mean_30"] = mean_30

    features["deviation_kwh"] = deviation

    features["absolute_deviation_kwh"] = (
        deviation.abs()
    )

    features["consumption_ratio"] = (
        actual / safe_mean
    )

    features["relative_deviation"] = (
        deviation / safe_mean
    )

    features["historical_z_score"] = (
        (actual - mean_30) / safe_std
    )

    for column in [
        "temperature_c",
        "heating_degree",
        "cooling_degree",
        "household_size",
        "appliance_count",
        "is_weekend",
    ]:

        features[column] = data[column]

    features = features[ANOMALY_FEATURES]

    if not np.isfinite(
        features.to_numpy(dtype=float)
    ).all():

        raise ValueError(
            "Non-finite anomaly features."
        )

    return features


def create_anomaly_model(
    n_estimators=200,
    contamination=CONTAMINATION,
    n_jobs=2
):

    """Construct a reproducible Isolation Forest with a configurable contamination rate and tree count."""
    return IsolationForest(
        n_estimators=n_estimators,
        contamination=contamination,
        max_samples=256,
        random_state=RANDOM_STATE,
        n_jobs=n_jobs,
    )


def predict_anomalies(model, X):

    """Convert Isolation Forest labels to binary anomaly flags and orient scores so larger means more anomalous."""
    raw_predictions = model.predict(X)

    # Isolation Forest:
    # -1 = anomaly, 1 = normal
    # Convert to 1 = anomaly, 0 = normal.

    predictions = (
        raw_predictions == -1
    ).astype(int)

    # Higher score means more anomalous.
    scores = -model.decision_function(X)

    return predictions, scores


def evaluate_anomalies(
    y_true,
    y_pred,
    scores
):

    """Validate binary labels and scores, then compute confusion counts and classification metrics; undefined metrics are NaN."""
    actual = np.asarray(y_true)

    predicted = np.asarray(y_pred)

    scores = np.asarray(
        scores, dtype=float
    )

    if (
        actual.ndim != 1
        or predicted.ndim != 1
        or scores.ndim != 1
    ):

        raise ValueError(
            "Expected one-dimensional arrays."
        )

    if not (
        actual.shape
        == predicted.shape
        == scores.shape
    ):

        raise ValueError(
            "Input length mismatch."
        )

    if len(actual) == 0:

        raise ValueError("Empty inputs.")

    if not np.isin(actual, [0, 1]).all():

        raise ValueError("Invalid actual labels.")

    if not np.isin(predicted, [0, 1]).all():

        raise ValueError("Invalid predicted labels.")

    if not np.isfinite(scores).all():

        raise ValueError("Invalid anomaly scores.")

    tn, fp, fn, tp = confusion_matrix(
        actual,
        predicted,
        labels=[0, 1]
    ).ravel()

    both_classes = len(np.unique(actual)) == 2

    return {
        "accuracy": accuracy_score(
            actual, predicted
        ),
        "balanced_accuracy": (
            balanced_accuracy_score(
                actual, predicted
            )
            if both_classes else np.nan
        ),
        "precision": precision_score(
            actual,
            predicted,
            zero_division=0
        ),
        "recall": recall_score(
            actual,
            predicted,
            zero_division=0
        ),
        "f1_score": f1_score(
            actual,
            predicted,
            zero_division=0
        ),
        "roc_auc": (
            roc_auc_score(actual, scores)
            if both_classes else np.nan
        ),
        "average_precision": (
            average_precision_score(
                actual, scores
            )
            if both_classes else np.nan
        ),
        "true_negative": int(tn),
        "false_positive": int(fp),
        "false_negative": int(fn),
        "true_positive": int(tp),
        "specificity": (
            tn / (tn + fp)
            if tn + fp > 0 else np.nan
        ),
    }


def classify_direction(
    predictions,
    deviations
):

    """Describe flagged observations as high, low or unspecified consumption using the signed deviation."""
    return np.where(
        predictions == 0,
        "Normal",
        np.where(
            deviations > 0,
            "High Consumption",
            np.where(
                deviations < 0,
                "Low Consumption",
                "Unspecified Anomaly"
            )
        )
    )


def run_anomaly_detection():

    """Train without anomaly labels on earlier observations, evaluate on the chronological test set and save results."""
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

    X_train = build_anomaly_features(train)

    X_test = build_anomaly_features(test)

    y_test = test["is_anomaly"].astype(int)

    print("=" * 65)
    print("ELECTRICITY CONSUMPTION ANOMALY DETECTION")
    print("=" * 65)

    print(f"Training records: {len(X_train):,}")

    print(f"Testing records : {len(X_test):,}")

    print(f"Features        : {len(ANOMALY_FEATURES)}")

    print(f"Contamination   : {CONTAMINATION}")

    print("\nTraining Isolation Forest...")

    model = create_anomaly_model()

    start = perf_counter()

    # Unsupervised training:
    # anomaly labels are not used.

    model.fit(X_train)

    training_time = perf_counter() - start

    predictions, scores = predict_anomalies(
        model, X_test
    )

    metrics = evaluate_anomalies(
        y_test,
        predictions,
        scores
    )

    metrics["training_time_s"] = training_time

    metrics["training_records"] = len(X_train)

    metrics["testing_records"] = len(X_test)

    metrics["actual_anomalies"] = int(
        y_test.sum()
    )

    metrics["predicted_anomalies"] = int(
        predictions.sum()
    )

    metrics["contamination"] = CONTAMINATION

    print("\nANOMALY DETECTION METRICS")

    for key, value in metrics.items():

        if isinstance(value, (int, np.integer)):

            print(f"{key:<25}: {value:,}")

        else:

            print(f"{key:<25}: {value:.4f}")

    print("\nCONFUSION MATRIX")

    matrix = confusion_matrix(
        y_test,
        predictions,
        labels=[0, 1]
    )

    print(matrix)

    print("\nCLASSIFICATION REPORT")

    print(
        classification_report(
            y_test,
            predictions,
            labels=[0, 1],
            target_names=["Normal", "Anomaly"],
            zero_division=0
        )
    )

    results = test[[
        "date",
        "household_id",
        "household_type",
        "consumption_kwh",
        "is_anomaly",
        "anomaly_type",
    ]].copy()

    results = results.rename(columns={
        "is_anomaly": "actual_anomaly",
        "anomaly_type": "actual_anomaly_type",
    })

    results["historical_mean_kwh"] = (
        X_test["historical_mean_7"].to_numpy()
    )

    results["deviation_kwh"] = (
        X_test["deviation_kwh"].to_numpy()
    )

    results["predicted_anomaly"] = predictions

    results["anomaly_score"] = scores

    results["predicted_anomaly_type"] = (
        classify_direction(
            predictions,
            X_test["deviation_kwh"].to_numpy()
        )
    )

    results["correct_detection"] = (
        results["actual_anomaly"]
        == results["predicted_anomaly"]
    )

    results.to_csv(
        RESULTS_DIR / "anomaly_predictions.csv",
        index=False
    )

    pd.DataFrame([metrics]).to_csv(
        RESULTS_DIR / "anomaly_metrics.csv",
        index=False
    )

    matrix_df = pd.DataFrame(
        matrix,
        index=["Actual Normal", "Actual Anomaly"],
        columns=[
            "Predicted Normal",
            "Predicted Anomaly"
        ]
    )

    matrix_df.to_csv(
        RESULTS_DIR / "anomaly_confusion_matrix.csv"
    )

    type_results = []

    for label, group in results.groupby(
        "actual_anomaly_type"
    ):

        if label == "Normal":
            continue

        type_results.append({
            "anomaly_type": label,
            "actual_records": len(group),
            "detected_records": int(
                group["predicted_anomaly"].sum()
            ),
            "detection_rate_pct": (
                group["predicted_anomaly"].mean()
                * 100
            ),
            "correct_direction_pct": (
                (
                    group["predicted_anomaly_type"]
                    == label
                ).mean() * 100
            ),
        })

    type_summary = pd.DataFrame(type_results)

    type_summary.to_csv(
        RESULTS_DIR / "anomaly_type_summary.csv",
        index=False
    )

    joblib.dump(
        model,
        MODELS_DIR / "isolation_forest.joblib",
        compress=3
    )

    print("\nANOMALY TYPE PERFORMANCE")

    print(
        type_summary.round(4)
        .to_string(index=False)
    )

    print("\nTOP 10 DETECTED ANOMALIES")

    detected = results[
        results["predicted_anomaly"] == 1
    ].sort_values(
        "anomaly_score",
        ascending=False
    )

    columns = [
        "date",
        "household_id",
        "consumption_kwh",
        "historical_mean_kwh",
        "anomaly_score",
        "predicted_anomaly_type",
    ]

    print(
    detected[columns]
    .head(10)
    .round({
        "consumption_kwh": 4,
        "historical_mean_kwh": 4,
        "anomaly_score": 4,
    })
    .to_string(index=False)
    )

    print("\n" + "=" * 65)

    print(f"Training time: {training_time:.2f} s")

    print(f"Prediction records: {len(results):,}")

    print(f"Model saved to: {MODELS_DIR}")

    print(f"Results saved to: {RESULTS_DIR}")

    print("ANOMALY DETECTION COMPLETED")

    print("=" * 65)


if __name__ == "__main__":

    run_anomaly_detection()
