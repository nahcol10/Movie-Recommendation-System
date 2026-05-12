"""Training + utils tests."""

import json
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from sklearn.datasets import make_classification
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import MultinomialNB
from sklearn.feature_extraction.text import TfidfVectorizer

from movie_recommender.train import (
    _instantiate_estimator,
    evaluate_model,
    select_best_model,
    train_classifiers,
)
from movie_recommender.utils import (
    display_metrics,
    load_json,
    save_joblib,
    save_json,
    save_metrics_csv,
)


@pytest.fixture
def classification_data():
    """Synthetic classification data."""
    X, y = make_classification(n_samples=200, n_features=20, n_classes=2, random_state=42)
    X_train, X_test = X[:160], X[160:]
    y_train, y_test = y[:160], y[160:]
    return X_train, X_test, y_train, y_test


@pytest.fixture
def classifier_configs():
    """Minimal classifier configs for testing."""
    return {
        "logistic_regression": {
            "estimator": "sklearn.linear_model.LogisticRegression",
            "params": {"max_iter": 500, "random_state": 42},
        },
        "multinomial_nb_alt": {
            "estimator": "sklearn.naive_bayes.GaussianNB",
            "params": {},
        },
    }


class TestInstantiateEstimator:
    def test_logistic_regression(self) -> None:
        model = _instantiate_estimator(
            "sklearn.linear_model.LogisticRegression",
            {"max_iter": 100, "random_state": 0},
        )
        assert isinstance(model, LogisticRegression)

    def test_gaussian_nb(self) -> None:
        model = _instantiate_estimator("sklearn.naive_bayes.GaussianNB")
        from sklearn.naive_bayes import GaussianNB
        assert isinstance(model, GaussianNB)


class TestEvaluateModel:
    def test_perfect_predictions(self) -> None:
        y_true = [0, 1, 1, 0]
        y_pred = [0, 1, 1, 0]
        scores = evaluate_model(y_true, y_pred, ["accuracy", "precision", "recall", "f1"])
        assert scores["accuracy"] == 1.0
        assert scores["precision"] == 1.0

    def test_unknown_metric_skipped(self) -> None:
        scores = evaluate_model([0, 1], [0, 1], ["accuracy", "nonexistent"])
        assert "accuracy" in scores
        assert "nonexistent" not in scores


class TestTrainClassifiers:
    def test_returns_trained_and_metrics(self, classification_data, classifier_configs) -> None:
        X_train, X_test, y_train, y_test = classification_data
        trained, metrics_df = train_classifiers(
            X_train, y_train, X_test, y_test,
            classifier_configs,
            ["accuracy"],
        )
        assert "logistic_regression" in trained
        assert "accuracy" in metrics_df.columns
        assert len(metrics_df) == 2

    def test_metrics_within_range(self, classification_data, classifier_configs) -> None:
        X_train, X_test, y_train, y_test = classification_data
        _, metrics_df = train_classifiers(
            X_train, y_train, X_test, y_test,
            classifier_configs,
            ["accuracy"],
        )
        assert (metrics_df["accuracy"] >= 0).all() and (metrics_df["accuracy"] <= 1).all()


class TestSelectBestModel:
    def test_selects_highest_accuracy(self) -> None:
        models = {"a": LogisticRegression(), "b": LogisticRegression()}
        metrics_df = pd.DataFrame([
            {"model": "a", "accuracy": 0.85},
            {"model": "b", "accuracy": 0.92},
        ])
        name, _ = select_best_model(models, metrics_df, criterion="accuracy")
        assert name == "b"


class TestSaveLoadJoblib:
    def test_round_trip(self, tmp_path: Path) -> None:
        model = LogisticRegression(max_iter=10)
        path = tmp_path / "test_model.joblib"
        save_joblib(model, path)
        loaded = save_joblib.__wrapped__ if False else None
        from movie_recommender.utils import load_joblib
        loaded = load_joblib(path)
        assert isinstance(loaded, LogisticRegression)


class TestSaveLoadJson:
    def test_round_trip(self, tmp_path: Path) -> None:
        data = {"name": "test", "values": [1, 2, 3]}
        path = tmp_path / "test.json"
        save_json(data, path)
        loaded = load_json(path)
        assert loaded == data


class TestSaveMetricsCsv:
    def test_saves_dataframe(self, tmp_path: Path) -> None:
        df = pd.DataFrame([{"model": "lr", "accuracy": 0.9}])
        path = tmp_path / "metrics.csv"
        save_metrics_csv(df, path)
        loaded = pd.read_csv(path)
        assert loaded["accuracy"].iloc[0] == 0.9


class TestDisplayMetrics:
    def test_format(self) -> None:
        metrics = {"accuracy": 0.95, "f1": 0.88}
        result = display_metrics(metrics)
        assert "accuracy=0.9500" in result
        assert "f1=0.8800" in result
