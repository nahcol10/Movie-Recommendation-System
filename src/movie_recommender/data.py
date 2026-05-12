"""Load, clean, engineer, encode, split."""

import logging
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split

logger = logging.getLogger(__name__)


def load_main_data(path: str | Path) -> pd.DataFrame:
    """Load the main movie data CSV."""
    df = pd.read_csv(path)
    logger.info("Loaded main data: %s rows, %s cols", *df.shape)
    return df


def load_movies_data(path: str | Path) -> pd.DataFrame:
    """Load the movies metadata CSV."""
    df = pd.read_csv(path)
    logger.info("Loaded movies data: %s rows, %s cols", *df.shape)
    return df


def load_reviews(path: str | Path, sep: str = "\t", columns: list[str] | None = None) -> pd.DataFrame:
    """Load reviews from tab-separated text file."""
    df = pd.read_csv(path, sep=sep, names=columns)
    logger.info("Loaded reviews: %s rows, %s cols", *df.shape)
    return df


def clean_main_data(df: pd.DataFrame) -> pd.DataFrame:
    """Strip whitespace from movie titles, fill NaN in text columns."""
    df = df.copy()
    before = df.shape
    text_cols = df.select_dtypes(include="object").columns
    for col in text_cols:
        df[col] = df[col].fillna("")
        df[col] = df[col].str.strip()
    df["movie_title"] = df["movie_title"].str.lower()
    logger.info("clean_main_data: %s -> %s", before, df.shape)
    return df


def clean_movies_data(df: pd.DataFrame, selected_features: list[str]) -> pd.DataFrame:
    """Fill NaN in selected text features of movies metadata."""
    df = df.copy()
    before = df.shape
    for col in selected_features:
        if col in df.columns:
            df[col] = df[col].fillna("")
    logger.info("clean_movies_data: %s -> %s", before, df.shape)
    return df


def clean_reviews(df: pd.DataFrame) -> pd.DataFrame:
    """Standardize review labels and text."""
    df = df.copy()
    before = df.shape
    df.columns = ["label", "text"]
    df["text"] = df["text"].fillna("").str.strip()
    df["label"] = df["label"].astype(int)
    logger.info("clean_reviews: %s -> %s", before, df.shape)
    return df


def engineer_combined_feature(df: pd.DataFrame, columns: list[str]) -> pd.DataFrame:
    """Concatenate text columns into a single 'combined' feature."""
    df = df.copy()
    existing = [c for c in columns if c in df.columns]
    df["combined"] = df[existing].apply(lambda row: " ".join(row.values.astype(str)), axis=1)
    logger.info("engineer_combined_feature: created 'combined' from %s", existing)
    return df


def engineer_movies_combined(df: pd.DataFrame, selected_features: list[str]) -> pd.DataFrame:
    """Create combined feature string from movies metadata columns."""
    df = df.copy()
    existing = [c for c in selected_features if c in df.columns]
    df["combined"] = df[existing].apply(lambda row: " ".join(row.values.astype(str)), axis=1)
    logger.info("engineer_movies_combined: created 'combined' from %s", existing)
    return df


def encode_text(
    texts: pd.Series | np.ndarray,
    vectorizer: TfidfVectorizer | None = None,
    fit: bool = True,
    use_idf: bool = True,
    lowercase: bool = True,
    strip_accents: str | None = "ascii",
    stop_words: str | list[str] | None = None,
) -> tuple[np.ndarray | Any, TfidfVectorizer]:
    """Vectorize text data with TF-IDF. Returns (matrix, vectorizer)."""
    if vectorizer is None:
        vectorizer = TfidfVectorizer(
            use_idf=use_idf,
            lowercase=lowercase,
            strip_accents=strip_accents,
            stop_words=stop_words,
        )
    if fit:
        matrix = vectorizer.fit_transform(texts)
    else:
        matrix = vectorizer.transform(texts)
    logger.info("encode_text: matrix shape %s (fit=%s)", matrix.shape, fit)
    return matrix, vectorizer


def split_data(
    X: Any,
    y: Any,
    test_size: float = 0.2,
    random_state: int = 42,
) -> tuple[Any, Any, Any, Any]:
    """Train/test split wrapper."""
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=y if hasattr(y, "nunique") and y.nunique() > 1 else None,
    )
    logger.info("split_data: train=%s, test=%s", X_train.shape[0], X_test.shape[0])
    return X_train, X_test, y_train, y_test


def get_movie_titles(df: pd.DataFrame) -> list[str]:
    """Return sorted list of unique movie titles (lowercase)."""
    return sorted(df["movie_title"].str.lower().unique().tolist())
