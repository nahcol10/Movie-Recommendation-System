"""CLI with argparse subcommands: train, evaluate, predict, eda, all."""

import argparse
import logging
import sys
from pathlib import Path

_SRC = str(Path(__file__).resolve().parent / "src")
if _SRC not in sys.path:
    sys.path.insert(0, _SRC)

import numpy as np
import pandas as pd
from sklearn.metrics.pairwise import cosine_similarity

from movie_recommender.config import load_settings
from movie_recommender.data import (
    clean_main_data,
    clean_movies_data,
    clean_reviews,
    encode_text,
    engineer_combined_feature,
    engineer_movies_combined,
    load_main_data,
    load_movies_data,
    load_reviews,
    split_data,
)
from movie_recommender.predict import predict_sentiment, recommend_movies
from movie_recommender.train import (
    evaluate_model,
    save_recommender_pipeline,
    save_sentiment_pipeline,
    select_best_model,
    train_classifiers,
    tune_model,
)
from movie_recommender.utils import (
    display_metrics,
    load_json,
    save_json,
    save_metrics_csv,
    setup_logging,
)

logger = logging.getLogger(__name__)


def cmd_train(args: argparse.Namespace) -> None:
    """Train both sentiment and recommender pipelines."""
    settings = load_settings(args.config)
    setup_logging(log_file=settings.get("paths.logs_dir", "logs/train.log"))

    Path(settings.get("paths.models_dir", "models")).mkdir(parents=True, exist_ok=True)

    _train_sentiment(settings, args.tune)
    _train_recommender(settings)

    logger.info("Training complete.")


def _train_sentiment(settings, tune: bool = False) -> None:
    """Full sentiment classification training pipeline."""
    df = load_reviews(
        settings.get("paths.reviews_txt"),
        sep=settings.get("data.reviews_sep", "\t"),
        columns=settings.get("data.reviews_columns", ["label", "text"]),
    )
    df = clean_reviews(df)

    X, vectorizer = encode_text(
        df["text"],
        use_idf=settings.get("models.sentiment.vectorizer.use_idf", True),
        lowercase=settings.get("models.sentiment.vectorizer.lowercase", True),
        strip_accents=settings.get("models.sentiment.vectorizer.strip_accents", "ascii"),
        stop_words=settings.get("models.sentiment.vectorizer.stop_words"),
    )
    y = df["label"]

    X_train, X_test, y_train, y_test = split_data(
        X, y,
        test_size=settings.get("split.test_size", 0.2),
        random_state=settings.get("split.random_state", 42),
    )

    classifiers_cfg = settings.get("models.sentiment.classifiers", {})
    metrics_list = settings.get("metrics.sentiment", ["accuracy", "precision", "recall", "f1"])
    trained, metrics_df = train_classifiers(X_train, y_train, X_test, y_test, classifiers_cfg, metrics_list)

    criterion = settings.get("models.sentiment.tuning.best_of", "accuracy")
    best_name, best_model = select_best_model(trained, metrics_df, criterion=criterion)

    if tune:
        param_grid = settings.get("models.sentiment.tuning.param_grids", {}).get(best_name, {})
        if param_grid:
            best_model = tune_model(
                best_model, X_train, y_train, param_grid,
                random_state=settings.get("split.random_state", 42),
            )
            y_pred = best_model.predict(X_test)
            tuned_scores = evaluate_model(y_test, y_pred, metrics_list)
            logger.info("Tuned %s: %s", best_name, display_metrics(tuned_scores))

    save_sentiment_pipeline(
        best_model, vectorizer,
        settings.get("output.sentiment_model", "models/sentiment_model.joblib"),
        settings.get("output.sentiment_vectorizer", "models/sentiment_vectorizer.joblib"),
    )
    save_metrics_csv(metrics_df, settings.get("output.metrics_csv", "models/metrics.csv"))


def _train_recommender(settings) -> None:
    """Build and persist the content-based recommender."""
    movies_df = load_movies_data(settings.get("paths.movies_csv"))
    selected = settings.get("data.movies_selected_features", [])
    movies_df = clean_movies_data(movies_df, selected)
    movies_df = engineer_movies_combined(movies_df, selected)

    vectorizer_cfg = settings.get("models.recommender.vectorizer", {})
    matrix, vectorizer = encode_text(
        movies_df["combined"],
        use_idf=vectorizer_cfg.get("use_idf", True),
        lowercase=vectorizer_cfg.get("lowercase", True),
        strip_accents=vectorizer_cfg.get("strip_accents", "ascii"),
    )

    similarity = cosine_similarity(matrix)
    titles = movies_df["title"].tolist()

    save_recommender_pipeline(
        vectorizer, similarity,
        settings.get("output.recommender_vectorizer", "models/recommender_vectorizer.joblib"),
        settings.get("output.recommender_model", "models/recommender_model.joblib"),
    )
    save_json(titles, settings.get("output.feature_names", "models/feature_names.json"))


def cmd_evaluate(args: argparse.Namespace) -> None:
    """Evaluate the sentiment model on test data."""
    settings = load_settings(args.config)
    setup_logging()

    from movie_recommender.predict import load_sentiment_pipeline
    model, vectorizer = load_sentiment_pipeline(
        settings.get("output.sentiment_model", "models/sentiment_model.joblib"),
        settings.get("output.sentiment_vectorizer", "models/sentiment_vectorizer.joblib"),
    )

    df = load_reviews(
        settings.get("paths.reviews_txt"),
        sep=settings.get("data.reviews_sep", "\t"),
        columns=settings.get("data.reviews_columns", ["label", "text"]),
    )
    df = clean_reviews(df)
    X_test_data, _ = encode_text(df["text"], vectorizer=vectorizer, fit=False)
    y_test_data = df["label"]

    from sklearn.model_selection import train_test_split
    _, X_test_split, _, y_test_split = train_test_split(
        X_test_data, y_test_data,
        test_size=settings.get("split.test_size", 0.2),
        random_state=settings.get("split.random_state", 42),
    )

    y_pred = model.predict(X_test_split)
    metrics_list = settings.get("metrics.sentiment", ["accuracy", "precision", "recall", "f1"])
    scores = evaluate_model(y_test_split, y_pred, metrics_list)
    print(display_metrics(scores))


def cmd_predict(args: argparse.Namespace) -> None:
    """Predict sentiment for a single review text."""
    settings = load_settings(args.config)
    setup_logging()

    from movie_recommender.predict import load_sentiment_pipeline
    model, vectorizer = load_sentiment_pipeline(
        settings.get("output.sentiment_model", "models/sentiment_model.joblib"),
        settings.get("output.sentiment_vectorizer", "models/sentiment_vectorizer.joblib"),
    )
    result = predict_sentiment(args.text, model, vectorizer)
    print(f"Sentiment: {result}")


def cmd_recommend(args: argparse.Namespace) -> None:
    """Get movie recommendations for a given title."""
    settings = load_settings(args.config)
    setup_logging()

    from movie_recommender.predict import load_recommender_pipeline
    vectorizer, similarity = load_recommender_pipeline(
        settings.get("output.recommender_vectorizer", "models/recommender_vectorizer.joblib"),
        settings.get("output.recommender_model", "models/recommender_model.joblib"),
    )
    titles = load_json(settings.get("output.feature_names", "models/feature_names.json"))

    top_n = args.top_n or settings.get("models.recommender.top_n", 10)
    cutoff = settings.get("models.recommender.close_match_cutoff", 0.6)
    result = recommend_movies(args.title, titles, similarity, top_n=top_n, cutoff=cutoff)

    if isinstance(result, str):
        print(result)
    else:
        print(f"Recommendations for '{args.title}':")
        for i, title in enumerate(result, 1):
            print(f"  {i}. {title}")


def cmd_eda(args: argparse.Namespace) -> None:
    """Print basic EDA summary to console."""
    settings = load_settings(args.config)
    setup_logging()

    main_df = load_main_data(settings.get("paths.main_data_csv"))
    print(f"Main data: {main_df.shape[0]} rows, {main_df.shape[1]} cols")
    print(f"Columns: {main_df.columns.tolist()}")
    print(f"Missing values:\n{main_df.isnull().sum()}")
    print(f"Duplicates: {main_df.duplicated().sum()}")

    movies_df = load_movies_data(settings.get("paths.movies_csv"))
    print(f"\nMovies data: {movies_df.shape[0]} rows, {movies_df.shape[1]} cols")

    reviews_df = load_reviews(
        settings.get("paths.reviews_txt"),
        sep=settings.get("data.reviews_sep", "\t"),
        columns=settings.get("data.reviews_columns", ["label", "text"]),
    )
    print(f"\nReviews: {reviews_df.shape[0]} rows")
    print(f"Label distribution:\n{reviews_df.iloc[:, 0].value_counts()}")


def cmd_all(args: argparse.Namespace) -> None:
    """Run EDA + training."""
    cmd_eda(args)
    print("\n" + "=" * 60 + "\n")
    cmd_train(args)


def build_parser() -> argparse.ArgumentParser:
    """Construct the argument parser."""
    parser = argparse.ArgumentParser(
        prog="movie-recommender",
        description="Movie Recommendation System CLI",
    )
    parser.add_argument("--config", type=str, default=None, help="Path to config.yaml")

    sub = parser.add_subparsers(dest="command", required=True)

    p_train = sub.add_parser("train", help="Train sentiment + recommender models")
    p_train.add_argument("--tune", action="store_true", help="Enable hyperparameter tuning")
    p_train.set_defaults(func=cmd_train)

    p_eval = sub.add_parser("evaluate", help="Evaluate sentiment model")
    p_eval.set_defaults(func=cmd_evaluate)

    p_pred = sub.add_parser("predict", help="Predict sentiment of review text")
    p_pred.add_argument("--text", type=str, required=True, help="Review text")
    p_pred.set_defaults(func=cmd_predict)

    p_rec = sub.add_parser("recommend", help="Get movie recommendations")
    p_rec.add_argument("--title", type=str, required=True, help="Movie title")
    p_rec.add_argument("--top-n", type=int, default=None, help="Number of recommendations")
    p_rec.set_defaults(func=cmd_recommend)

    p_eda = sub.add_parser("eda", help="Print EDA summary")
    p_eda.set_defaults(func=cmd_eda)

    p_all = sub.add_parser("all", help="Run EDA + training")
    p_all.add_argument("--tune", action="store_true", help="Enable hyperparameter tuning")
    p_all.set_defaults(func=cmd_all)

    return parser


def main() -> None:
    """Entry point."""
    parser = build_parser()
    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
