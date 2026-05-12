"""Load model, preprocess input, predict."""

import difflib
import logging
from typing import Any

import numpy as np
from sklearn.metrics.pairwise import cosine_similarity

from movie_recommender.utils import load_joblib

logger = logging.getLogger(__name__)


def predict_sentiment(text: str, model: Any, vectorizer: Any) -> str:
    """Classify a single review as positive or negative."""
    vector = vectorizer.transform([text])
    pred = model.predict(vector)[0]
    label = "positive" if pred == 1 else "negative"
    logger.info("predict_sentiment: '%s...' -> %s", text[:40], label)
    return label


def predict_sentiment_batch(texts: list[str], model: Any, vectorizer: Any) -> list[str]:
    """Classify multiple reviews."""
    vectors = vectorizer.transform(texts)
    preds = model.predict(vectors)
    labels = ["positive" if p == 1 else "negative" for p in preds]
    logger.info("predict_sentiment_batch: %d reviews classified", len(labels))
    return labels


def find_close_match(movie_name: str, title_list: list[str], cutoff: float = 0.6) -> str | None:
    """Find the closest matching movie title."""
    matches = difflib.get_close_matches(movie_name.lower(), [t.lower() for t in title_list], n=1, cutoff=cutoff)
    if not matches:
        logger.info("No close match for '%s'", movie_name)
        return None
    matched = matches[0]
    logger.info("Close match for '%s' -> '%s'", movie_name, matched)
    return matched


def recommend_movies(
    movie_title: str,
    titles: list[str],
    similarity_matrix: np.ndarray,
    top_n: int = 10,
    cutoff: float = 0.6,
) -> list[str] | str:
    """Return top-N movie recommendations based on cosine similarity."""
    lowered = [t.lower() for t in titles]
    close = find_close_match(movie_title, titles, cutoff=cutoff)
    if close is None:
        return f"Movie '{movie_title}' not found in database."

    idx = lowered.index(close)
    scores = list(enumerate(similarity_matrix[idx]))
    scores.sort(key=lambda x: x[1], reverse=True)
    recommendations = [titles[i] for i, _ in scores[1 : top_n + 1]]
    logger.info("recommend_movies: '%s' -> %s", movie_title, recommendations)
    return recommendations


def load_sentiment_pipeline(model_path: str, vectorizer_path: str) -> tuple[Any, Any]:
    """Load persisted sentiment model and vectorizer."""
    model = load_joblib(model_path)
    vectorizer = load_joblib(vectorizer_path)
    return model, vectorizer


def load_recommender_pipeline(vectorizer_path: str, model_path: str) -> tuple[Any, np.ndarray]:
    """Load persisted recommender vectorizer and similarity matrix."""
    vectorizer = load_joblib(vectorizer_path)
    similarity = load_joblib(model_path)
    return vectorizer, similarity
