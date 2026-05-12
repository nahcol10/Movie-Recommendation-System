"""Train, evaluate, tune, save, plot."""

import importlib
import logging
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import RandomizedSearchCV

from movie_recommender.utils import save_joblib, save_json

logger = logging.getLogger(__name__)

METRIC_FUNCS = {
    "accuracy": accuracy_score,
    "precision": precision_score,
    "recall": recall_score,
    "f1": f1_score,
}


def _instantiate_estimator(dotted_path: str, params: dict[str, Any] | None = None) -> Any:
    """Dynamically import and instantiate a sklearn estimator."""
    module_path, class_name = dotted_path.rsplit(".", 1)
    cls = getattr(importlib.import_module(module_path), class_name)
    return cls(**(params or {}))


def evaluate_model(y_true: Any, y_pred: Any, metrics: list[str]) -> dict[str, float]:
    """Compute evaluation metrics."""
    results: dict[str, float] = {}
    for m in metrics:
        func = METRIC_FUNCS.get(m)
        if func:
            results[m] = float(func(y_true, y_pred))
    return results


def train_classifiers(
    X_train: Any,
    y_train: Any,
    X_test: Any,
    y_test: Any,
    classifiers: dict[str, dict[str, Any]],
    metrics: list[str],
) -> tuple[dict[str, Any], pd.DataFrame]:
    """Train multiple classifiers and return models + metrics DataFrame."""
    rows: list[dict[str, Any]] = []
    trained: dict[str, Any] = {}

    for name, spec in classifiers.items():
        est_path = spec["estimator"]
        params = spec.get("params", {})
        model = _instantiate_estimator(est_path, params)
        model.fit(X_train, y_train)
        trained[name] = model

        y_pred = model.predict(X_test)
        scores = evaluate_model(y_test, y_pred, metrics)
        scores["model"] = name
        rows.append(scores)
        logger.info("Trained %s: %s", name, {k: f"{v:.4f}" for k, v in scores.items() if k != "model"})

    metrics_df = pd.DataFrame(rows)
    return trained, metrics_df


def select_best_model(trained: dict[str, Any], metrics_df: pd.DataFrame, criterion: str = "accuracy") -> tuple[str, Any]:
    """Pick the model with the highest score on the given criterion."""
    best_idx = metrics_df[criterion].idxmax()
    best_name = str(metrics_df.loc[best_idx, "model"])
    best_score = float(metrics_df.loc[best_idx, criterion])
    logger.info("Best model: %s (%s=%.4f)", best_name, criterion, best_score)
    return best_name, trained[best_name]


def tune_model(
    model: Any,
    X_train: Any,
    y_train: Any,
    param_grid: dict[str, Any],
    n_iter: int = 10,
    cv: int = 3,
    scoring: str = "accuracy",
    random_state: int = 42,
) -> Any:
    """Run RandomizedSearchCV and return the best estimator."""
    search = RandomizedSearchCV(
        model,
        param_grid,
        n_iter=n_iter,
        cv=cv,
        scoring=scoring,
        random_state=random_state,
        n_jobs=-1,
    )
    search.fit(X_train, y_train)
    logger.info("tune_model: best_params=%s, best_score=%.4f", search.best_params_, search.best_score_)
    return search.best_estimator_


def compute_confusion_matrix(y_true: Any, y_pred: Any) -> np.ndarray:
    """Return confusion matrix array."""
    return confusion_matrix(y_true, y_pred)


def save_sentiment_pipeline(
    model: Any,
    vectorizer: Any,
    model_path: str | Path,
    vectorizer_path: str | Path,
) -> None:
    """Persist sentiment model and vectorizer."""
    save_joblib(model, model_path)
    save_joblib(vectorizer, vectorizer_path)
    logger.info("Saved sentiment pipeline: model=%s, vectorizer=%s", model_path, vectorizer_path)


def save_recommender_pipeline(
    vectorizer: Any,
    similarity_matrix: Any,
    vectorizer_path: str | Path,
    model_path: str | Path,
) -> None:
    """Persist recommender vectorizer and similarity matrix."""
    save_joblib(vectorizer, vectorizer_path)
    save_joblib(similarity_matrix, model_path)
    logger.info("Saved recommender pipeline: vectorizer=%s, similarity=%s", vectorizer_path, model_path)
