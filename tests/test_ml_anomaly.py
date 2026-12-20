
import numpy as np
import pytest

from src.synthetic_data import generate_dataset

from src.ml_features import (
    prepare_dataset,
    chronological_split,
)

from src.ml_anomaly import (
    ANOMALY_FEATURES,
    build_anomaly_features,
    create_anomaly_model,
    predict_anomalies,
    evaluate_anomalies,
    classify_direction,
)


@pytest.fixture(scope="module")
def prepared():

    daily = generate_dataset(
        n_households=3,
        start_date="2025-01-01",
        end_date="2026-03-31",
        seed=42
    )

    return prepare_dataset(daily)


@pytest.fixture(scope="module")
def datasets(prepared):

    train, test = chronological_split(
        prepared
    )

    return (
        build_anomaly_features(train),
        build_anomaly_features(test)
    )


@pytest.fixture(scope="module")
def model(datasets):

    X_train, _ = datasets

    detector = create_anomaly_model(
        n_estimators=20,
        n_jobs=1
    )

    detector.fit(X_train)

    return detector


def test_feature_count():

    assert len(ANOMALY_FEATURES) == 14


def test_no_label_leakage():

    forbidden = {
        "is_anomaly",
        "anomaly_type",
        "normal_consumption_kwh",
    }

    assert not forbidden.intersection(
        ANOMALY_FEATURES
    )


def test_feature_shape(prepared):

    X = build_anomaly_features(prepared)

    assert X.shape == (
        len(prepared), 14
    )


def test_finite_features(prepared):

    X = build_anomaly_features(prepared)

    assert np.isfinite(
        X.to_numpy()
    ).all()


def test_deviation_calculation(prepared):

    X = build_anomaly_features(prepared)

    expected = (
        prepared["consumption_kwh"]
        - prepared["rolling_mean_7"]
    )

    np.testing.assert_allclose(
        X["deviation_kwh"],
        expected
    )


def test_absolute_deviation(prepared):

    X = build_anomaly_features(prepared)

    np.testing.assert_allclose(
        X["absolute_deviation_kwh"],
        X["deviation_kwh"].abs()
    )


def test_consumption_ratio(prepared):

    X = build_anomaly_features(prepared)

    expected = (
        prepared["consumption_kwh"]
        / prepared["rolling_mean_7"]
        .clip(lower=0.1)
    )

    np.testing.assert_allclose(
        X["consumption_ratio"],
        expected
    )


def test_zero_denominator_safety(prepared):

    sample = prepared.iloc[:5].copy()

    sample["rolling_mean_7"] = 0

    sample["rolling_std_30"] = 0

    X = build_anomaly_features(sample)

    assert np.isfinite(
        X.to_numpy()
    ).all()


def test_label_independence(prepared):

    original = build_anomaly_features(
        prepared
    )

    modified = prepared.copy()

    modified["is_anomaly"] = 1

    modified["anomaly_type"] = "Modified"

    modified["normal_consumption_kwh"] = 999

    updated = build_anomaly_features(
        modified
    )

    np.testing.assert_allclose(
        original.to_numpy(),
        updated.to_numpy()
    )


def test_prediction_shape(datasets, model):

    _, X_test = datasets

    predictions, scores = predict_anomalies(
        model, X_test
    )

    assert len(predictions) == len(X_test)

    assert len(scores) == len(X_test)


def test_binary_predictions(datasets, model):

    _, X_test = datasets

    predictions, _ = predict_anomalies(
        model, X_test
    )

    assert np.isin(
        predictions, [0, 1]
    ).all()


def test_finite_scores(datasets, model):

    _, X_test = datasets

    _, scores = predict_anomalies(
        model, X_test
    )

    assert np.isfinite(scores).all()


def test_score_direction(datasets, model):

    _, X_test = datasets

    predictions, scores = predict_anomalies(
        model, X_test
    )

    np.testing.assert_array_equal(
        predictions,
        (scores > 0).astype(int)
    )


def test_perfect_detection():

    result = evaluate_anomalies(
        [0, 0, 1, 1],
        [0, 0, 1, 1],
        [-1, -0.5, 0.5, 1]
    )

    assert result["accuracy"] == 1

    assert result["precision"] == 1

    assert result["recall"] == 1

    assert result["f1_score"] == 1

    assert result["roc_auc"] == 1


def test_confusion_matrix_values():

    result = evaluate_anomalies(
        [0, 0, 1, 1],
        [0, 1, 0, 1],
        [-1, 1, -1, 1]
    )

    assert result["true_negative"] == 1

    assert result["false_positive"] == 1

    assert result["false_negative"] == 1

    assert result["true_positive"] == 1


def test_known_metrics():

    result = evaluate_anomalies(
        [0, 0, 1, 1],
        [0, 1, 0, 1],
        [-1, 1, -1, 1]
    )

    assert result["precision"] == 0.5

    assert result["recall"] == 0.5

    assert result["f1_score"] == 0.5

    assert result["balanced_accuracy"] == 0.5


def test_no_detected_anomalies():

    result = evaluate_anomalies(
        [0, 0, 1, 1],
        [0, 0, 0, 0],
        [-1, -1, -1, -1]
    )

    assert result["precision"] == 0

    assert result["recall"] == 0

    assert result["f1_score"] == 0


def test_invalid_length():

    with pytest.raises(ValueError):

        evaluate_anomalies(
            [0, 1],
            [0],
            [-1, 1]
        )


def test_invalid_labels():

    with pytest.raises(ValueError):

        evaluate_anomalies(
            [0, 2],
            [0, 1],
            [-1, 1]
        )


def test_direction_classification():

    result = classify_direction(
        np.array([0, 1, 1, 1]),
        np.array([5, 10, -10, 0])
    )

    assert result.tolist() == [
        "Normal",
        "High Consumption",
        "Low Consumption",
        "Unspecified Anomaly",
    ]


def test_reproducibility(datasets, model):

    X_train, X_test = datasets

    second = create_anomaly_model(
        n_estimators=20,
        n_jobs=1
    )

    second.fit(X_train)

    np.testing.assert_allclose(
        model.decision_function(X_test),
        second.decision_function(X_test)
    )
