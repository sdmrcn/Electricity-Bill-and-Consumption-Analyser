
import joblib
import numpy as np
import pytest

from src.synthetic_data import generate_dataset

from src.ml_features import (
    prepare_dataset,
    chronological_split,
    get_xy,
)

from src.ml_regression import (
    create_linear_model,
    create_random_forest,
    baseline_predict,
    predict_consumption,
    evaluate_predictions,
    train_model,
)


@pytest.fixture(scope="module")
def datasets():

    daily = generate_dataset(
        n_households=3,
        start_date="2025-01-01",
        end_date="2026-03-31",
        seed=42
    )

    prepared = prepare_dataset(daily)

    train, test = chronological_split(
        prepared
    )

    X_train, y_train = get_xy(train)

    X_test, y_test = get_xy(test)

    return X_train, y_train, X_test, y_test


@pytest.fixture(scope="module")
def linear_model(datasets):

    X_train, y_train, _, _ = datasets

    model = create_linear_model()

    model, _ = train_model(
        model, X_train, y_train
    )

    return model


@pytest.fixture(scope="module")
def forest_model(datasets):

    X_train, y_train, _, _ = datasets

    model = create_random_forest(
        n_estimators=10,
        max_depth=5,
        n_jobs=1
    )

    model, _ = train_model(
        model, X_train, y_train
    )

    return model


def test_perfect_prediction():

    actual = [10, 20, 30]

    result = evaluate_predictions(
        actual, actual
    )

    assert result["MAE_kWh"] == 0

    assert result["MSE_kWh2"] == 0

    assert result["RMSE_kWh"] == 0

    assert result["R2"] == 1

    assert result["MAPE_pct"] == 0


def test_known_mae():

    result = evaluate_predictions(
        [10, 20, 30],
        [12, 18, 34]
    )

    assert result["MAE_kWh"] == pytest.approx(
        8 / 3
    )


def test_known_mse():

    result = evaluate_predictions(
        [10, 20, 30],
        [12, 18, 34]
    )

    assert result["MSE_kWh2"] == 8


def test_known_rmse():

    result = evaluate_predictions(
        [10, 20, 30],
        [12, 18, 34]
    )

    assert result["RMSE_kWh"] == pytest.approx(
        np.sqrt(8)
    )


def test_known_r2():

    result = evaluate_predictions(
        [10, 20, 30],
        [12, 18, 34]
    )

    assert result["R2"] == pytest.approx(0.88)


def test_known_mape():

    result = evaluate_predictions(
        [10, 20, 40],
        [11, 22, 44]
    )

    assert result["MAPE_pct"] == pytest.approx(10)


def test_prediction_bias():

    result = evaluate_predictions(
        [10, 20, 30],
        [12, 22, 32]
    )

    assert result["Bias_kWh"] == 2


def test_zero_actual_mape():

    result = evaluate_predictions(
        [0, 10, 20],
        [1, 11, 22]
    )

    assert result["MAPE_pct"] == pytest.approx(10)

    assert result["MAPE_records"] == 2


def test_length_mismatch():

    with pytest.raises(ValueError):

        evaluate_predictions(
            [10, 20],
            [10]
        )


def test_non_finite_prediction():

    with pytest.raises(ValueError):

        evaluate_predictions(
            [10, 20],
            [10, np.nan]
        )


def test_negative_prediction():

    with pytest.raises(ValueError):

        evaluate_predictions(
            [10, 20],
            [10, -1]
        )


def test_baseline(datasets):

    _, _, X_test, _ = datasets

    predictions = baseline_predict(X_test)

    np.testing.assert_allclose(
        predictions,
        X_test["rolling_mean_7"]
    )


def test_linear_prediction_shape(
    datasets, linear_model
):

    _, _, X_test, y_test = datasets

    predictions = predict_consumption(
        linear_model, X_test
    )

    assert len(predictions) == len(y_test)


def test_linear_predictions_valid(
    datasets, linear_model
):

    _, _, X_test, _ = datasets

    predictions = predict_consumption(
        linear_model, X_test
    )

    assert np.isfinite(predictions).all()

    assert (predictions >= 0).all()


def test_forest_prediction_shape(
    datasets, forest_model
):

    _, _, X_test, y_test = datasets

    predictions = predict_consumption(
        forest_model, X_test
    )

    assert len(predictions) == len(y_test)


def test_forest_predictions_valid(
    datasets, forest_model
):

    _, _, X_test, _ = datasets

    predictions = predict_consumption(
        forest_model, X_test
    )

    assert np.isfinite(predictions).all()

    assert (predictions >= 0).all()


def test_feature_importance_sum(forest_model):

    importance = forest_model.named_steps[
        "regressor"
    ].feature_importances_

    assert importance.sum() == pytest.approx(1)


def test_forest_reproducibility(
    datasets, forest_model
):

    X_train, y_train, X_test, _ = datasets

    second_model = create_random_forest(
        n_estimators=10,
        max_depth=5,
        n_jobs=1
    )

    second_model.fit(
        X_train, y_train
    )

    np.testing.assert_allclose(
        forest_model.predict(X_test),
        second_model.predict(X_test)
    )


def test_model_save_load(
    datasets, linear_model, tmp_path
):

    _, _, X_test, _ = datasets

    path = tmp_path / "test_model.joblib"

    joblib.dump(linear_model, path)

    loaded = joblib.load(path)

    np.testing.assert_allclose(
        linear_model.predict(X_test),
        loaded.predict(X_test)
    )


def test_unknown_category(
    datasets, linear_model
):

    _, _, X_test, _ = datasets

    sample = X_test.iloc[:5].copy()

    sample["household_type"] = "Unknown Type"

    predictions = predict_consumption(
        linear_model, sample
    )

    assert np.isfinite(predictions).all()
