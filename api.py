"""FastAPI backend for Movie Recommendation System."""

import sys
from pathlib import Path

_SRC = str(Path(__file__).resolve().parent / "src")
if _SRC not in sys.path:
    sys.path.insert(0, _SRC)

import json
import logging
from contextlib import asynccontextmanager
from typing import Any

import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from sklearn.metrics.pairwise import cosine_similarity

from movie_recommender.config import load_settings
from movie_recommender.data import (
    clean_movies_data,
    clean_reviews,
    encode_text,
    engineer_movies_combined,
    load_movies_data,
    load_reviews,
)
from movie_recommender.predict import (
    find_close_match,
    predict_sentiment,
    recommend_movies,
)
from movie_recommender.train import evaluate_model, train_classifiers, select_best_model
from movie_recommender.utils import load_joblib, load_json, save_joblib, save_json

logger = logging.getLogger(__name__)
settings = load_settings()

APP_DIR = Path(__file__).resolve().parent

_MODELS: dict[str, Any] = {}
_MOVIES_DF: pd.DataFrame | None = None
_REVIEWS_DF: pd.DataFrame | None = None
_TITLES: list[str] = []
_SIMILARITY: np.ndarray | None = None
_REC_VECTORIZER = None
_REC_MATRIX = None
_MOVIE_GENRES: dict[str, list[str]] = {}


class SentimentRequest(BaseModel):
    text: str


class RecommendRequest(BaseModel):
    title: str
    top_n: int = 10
    strategy: str = "hybrid"


@asynccontextmanager
async def lifespan(app: FastAPI):
    _load_artifacts()
    yield


app = FastAPI(
    title="Movie Recommender API",
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


def _load_artifacts() -> None:
    global _MODELS, _MOVIES_DF, _REVIEWS_DF, _TITLES, _SIMILARITY
    global _REC_VECTORIZER, _REC_MATRIX, _MOVIE_GENRES

    logger.info("Loading artifacts...")

    sent_model_path = APP_DIR / settings.get("output.sentiment_model", "models/sentiment_model.joblib")
    sent_vec_path = APP_DIR / settings.get("output.sentiment_vectorizer", "models/sentiment_vectorizer.joblib")
    rec_model_path = APP_DIR / settings.get("output.recommender_model", "models/recommender_model.joblib")
    rec_vec_path = APP_DIR / settings.get("output.recommender_vectorizer", "models/recommender_vectorizer.joblib")
    titles_path = APP_DIR / settings.get("output.feature_names", "models/feature_names.json")

    if sent_model_path.exists() and sent_vec_path.exists():
        _MODELS["sentiment_model"] = load_joblib(sent_model_path)
        _MODELS["sentiment_vectorizer"] = load_joblib(sent_vec_path)
        logger.info("Sentiment pipeline loaded")
    else:
        logger.warning("Sentiment model not found. Run: python main.py train")

    if rec_model_path.exists() and rec_vec_path.exists():
        _SIMILARITY = load_joblib(rec_model_path)
        _REC_VECTORIZER = load_joblib(rec_vec_path)
        logger.info("Recommender pipeline loaded")
    else:
        logger.warning("Recommender model not found. Run: python main.py train")

    if titles_path.exists():
        _TITLES = load_json(titles_path)

    movies_csv = APP_DIR / settings.get("paths.movies_csv", "data/movies.csv")
    if movies_csv.exists():
        _MOVIES_DF = load_movies_data(movies_csv)
        for _, row in _MOVIES_DF.iterrows():
            t = str(row.get("title", "")).lower()
            genres_raw = str(row.get("genres", ""))
            _MOVIE_GENRES[t] = [g.strip() for g in genres_raw.split() if g.strip()]

    reviews_txt = APP_DIR / settings.get("paths.reviews_txt", "data/reviews.txt")
    if reviews_txt.exists():
        _REVIEWS_DF = load_reviews(
            reviews_txt,
            sep=settings.get("data.reviews_sep", "\t"),
            columns=settings.get("data.reviews_columns", ["label", "text"]),
        )

    logger.info("Artifacts loaded: %d titles, sentiment=%s, recommender=%s",
                len(_TITLES),
                "sentiment_model" in _MODELS,
                _SIMILARITY is not None)


# ─── Health ──────────────────────────────────────────────────────────

@app.get("/api/health")
def health():
    return {
        "status": "ok",
        "sentiment_loaded": "sentiment_model" in _MODELS,
        "recommender_loaded": _SIMILARITY is not None,
        "movies_count": len(_TITLES),
    }


# ─── Stats ───────────────────────────────────────────────────────────

@app.get("/api/stats")
def stats():
    reviews_count = len(_REVIEWS_DF) if _REVIEWS_DF is not None else 0
    movies_count = len(_MOVIES_DF) if _MOVIES_DF is not None else 0
    genres = set()
    for g_list in _MOVIE_GENRES.values():
        genres.update(g_list)

    metrics_path = APP_DIR / settings.get("output.metrics_csv", "models/metrics.csv")
    model_metrics = []
    if metrics_path.exists():
        model_metrics = pd.read_csv(metrics_path).to_dict(orient="records")

    return {
        "movies_count": movies_count,
        "reviews_count": reviews_count,
        "unique_genres": len(genres),
        "genres": sorted(genres),
        "model_metrics": model_metrics,
    }


# ─── Movies ──────────────────────────────────────────────────────────

@app.get("/api/movies")
def list_movies(q: str = Query(default="", max_length=100)):
    """Autocomplete: return movie titles matching query."""
    if not _TITLES:
        raise HTTPException(503, "No movie data loaded. Run training first.")
    q_lower = q.lower()
    if not q_lower:
        return {"titles": _TITLES[:50]}
    matches = [t for t in _TITLES if q_lower in t.lower()]
    return {"titles": matches[:20]}


# ─── Recommend ───────────────────────────────────────────────────────

@app.post("/api/recommend")
def recommend(req: RecommendRequest):
    """Get movie recommendations with multiple strategies."""
    if _SIMILARITY is None:
        raise HTTPException(503, "Recommender model not loaded. Run training first.")
    if not _TITLES:
        raise HTTPException(503, "No movie data loaded.")

    title_lower = req.title.lower()
    close = find_close_match(req.title, _TITLES, cutoff=0.6)
    if close is None:
        raise HTTPException(404, f"Movie '{req.title}' not found in database.")

    idx = [t.lower() for t in _TITLES].index(close)
    top_n = min(req.top_n, 20)

    # Content-based scores
    content_scores = list(enumerate(_SIMILARITY[idx]))
    content_scores.sort(key=lambda x: x[1], reverse=True)

    # Genre boost: movies sharing genres get a bonus
    query_genres = set(_MOVIE_GENRES.get(title_lower, []))

    results = []
    for i, sim_score in content_scores[1:]:
        if len(results) >= top_n:
            break
        movie_title = _TITLES[i]
        movie_genres = set(_MOVIE_GENRES.get(movie_title.lower(), []))
        genre_overlap = len(query_genres & movie_genres) / max(len(query_genres), 1) if query_genres else 0

        if req.strategy == "genre":
            final_score = 0.3 * sim_score + 0.7 * genre_overlap
        elif req.strategy == "content":
            final_score = sim_score
        else:
            final_score = 0.6 * sim_score + 0.4 * genre_overlap

        reasons = []
        if genre_overlap > 0.5:
            reasons.append(f"Shares {len(query_genres & movie_genres)} genres")
        if sim_score > 0.3:
            reasons.append("Similar cast/crew/keywords")
        if not reasons:
            reasons.append("Related movie")

        results.append({
            "title": movie_title,
            "score": round(float(final_score), 4),
            "similarity": round(float(sim_score), 4),
            "genre_overlap": round(float(genre_overlap), 4),
            "genres": list(movie_genres)[:5],
            "reason": "; ".join(reasons),
        })

    results.sort(key=lambda x: x["score"], reverse=True)

    return {
        "query": req.title,
        "matched": close,
        "strategy": req.strategy,
        "recommendations": results,
    }


# ─── Sentiment ───────────────────────────────────────────────────────

@app.post("/api/sentiment")
def analyze_sentiment(req: SentimentRequest):
    """Predict sentiment of a review text with confidence."""
    if "sentiment_model" not in _MODELS:
        raise HTTPException(503, "Sentiment model not loaded. Run training first.")

    model = _MODELS["sentiment_model"]
    vectorizer = _MODELS["sentiment_vectorizer"]

    vector = vectorizer.transform([req.text])
    pred = model.predict(vector)[0]
    label = "positive" if pred == 1 else "negative"

    confidence = 0.5
    if hasattr(model, "decision_function"):
        try:
            df = float(model.decision_function(vector)[0])
            confidence = round(1.0 / (1.0 + np.exp(-abs(df))), 4)
        except Exception:
            pass
    elif hasattr(model, "predict_proba"):
        try:
            probs = model.predict_proba(vector)[0]
            confidence = round(float(max(probs)), 4)
        except Exception:
            pass

    return {
        "text": req.text,
        "sentiment": label,
        "confidence": confidence,
    }


# ─── Batch Sentiment ─────────────────────────────────────────────────

class BatchSentimentRequest(BaseModel):
    texts: list[str]


@app.post("/api/sentiment/batch")
def batch_sentiment(req: BatchSentimentRequest):
    """Predict sentiment for multiple reviews."""
    if "sentiment_model" not in _MODELS:
        raise HTTPException(503, "Sentiment model not loaded.")

    model = _MODELS["sentiment_model"]
    vectorizer = _MODELS["sentiment_vectorizer"]

    vectors = vectorizer.transform(req.texts)
    preds = model.predict(vectors)

    results = []
    for text, pred in zip(req.texts, preds):
        results.append({
            "text": text,
            "sentiment": "positive" if pred == 1 else "negative",
        })

    return {"results": results}


# ─── Genre Distribution ──────────────────────────────────────────────

@app.get("/api/genres")
def genre_distribution():
    """Return genre counts for visualization."""
    from collections import Counter
    counter = Counter()
    for g_list in _MOVIE_GENRES.values():
        counter.update(g_list)
    return {"genres": [{"genre": g, "count": c} for g, c in counter.most_common()]}


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("api:app", host="0.0.0.0", port=8000, reload=True)
