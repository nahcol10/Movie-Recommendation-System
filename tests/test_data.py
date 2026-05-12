"""Data module tests with synthetic fixtures."""

import numpy as np
import pandas as pd
import pytest
from sklearn.feature_extraction.text import TfidfVectorizer

from movie_recommender.data import (
    clean_main_data,
    clean_movies_data,
    clean_reviews,
    encode_text,
    engineer_combined_feature,
    engineer_movies_combined,
    split_data,
)


@pytest.fixture
def main_df() -> pd.DataFrame:
    """Synthetic main movie data."""
    return pd.DataFrame({
        "director_name": ["James Cameron", "Gore Verbinski", "Sam Mendes"],
        "actor_1_name": ["CCH Pounder", "Johnny Depp", "Christoph Waltz"],
        "actor_2_name": ["Joel David Moore", "Orlando Bloom", "Rory Kinnear"],
        "actor_3_name": ["Wes Studi", "Jack Davenport", "Stephanie Sigman"],
        "genres": ["Action Adventure Fantasy Sci-Fi", "Action Adventure Fantasy", "Action Adventure Thriller"],
        "movie_title": ["Avatar", "Pirates of the Caribbean", "Spectre"],
        "comb": ["CCH Pounder Joel David Moore Wes Studi James Cameron Action Adventure Fantasy Sci-Fi",
                 "Johnny Depp Orlando Bloom Jack Davenport Gore Verbinski Action Adventure Fantasy",
                 "Christoph Waltz Rory Kinnear Stephanie Sigman Sam Mendes Action Adventure Thriller"],
    })


@pytest.fixture
def movies_df() -> pd.DataFrame:
    """Synthetic movies metadata."""
    return pd.DataFrame({
        "title": ["Avatar", "Pirates of the Caribbean"],
        "genres": ["Action Adventure Fantasy", "Action Adventure Fantasy"],
        "keywords": ["culture clash future", "ocean drug abuse"],
        "tagline": ["Enter the World.", "At the end of the world."],
        "cast": ["Sam Worthington", "Johnny Depp"],
        "director": ["James Cameron", "Gore Verbinski"],
    })


@pytest.fixture
def reviews_df() -> pd.DataFrame:
    """Synthetic reviews data."""
    return pd.DataFrame({
        0: [1, 0, 1, 0, 1],
        1: ["Awesome movie!", "Terrible film.", "Loved it!", "Worst ever.", "Great story."],
    })


class TestCleanMainData:
    def test_strips_whitespace(self, main_df: pd.DataFrame) -> None:
        main_df.loc[0, "movie_title"] = "  Avatar  "
        result = clean_main_data(main_df)
        assert result["movie_title"].iloc[0] == "avatar"

    def test_fills_nan_text(self, main_df: pd.DataFrame) -> None:
        main_df.loc[0, "director_name"] = None
        result = clean_main_data(main_df)
        assert result["director_name"].iloc[0] == ""

    def test_does_not_mutate_original(self, main_df: pd.DataFrame) -> None:
        original = main_df.copy()
        clean_main_data(main_df)
        pd.testing.assert_frame_equal(main_df, original)


class TestCleanMoviesData:
    def test_fills_selected_nan(self, movies_df: pd.DataFrame) -> None:
        movies_df.loc[0, "keywords"] = None
        result = clean_movies_data(movies_df, ["keywords", "tagline"])
        assert result["keywords"].iloc[0] == ""

    def test_preserves_non_selected_nan(self, movies_df: pd.DataFrame) -> None:
        movies_df.loc[0, "cast"] = None
        result = clean_movies_data(movies_df, ["keywords"])
        assert pd.isna(result["cast"].iloc[0])


class TestCleanReviews:
    def test_column_rename(self, reviews_df: pd.DataFrame) -> None:
        result = clean_reviews(reviews_df)
        assert list(result.columns) == ["label", "text"]

    def test_label_is_int(self, reviews_df: pd.DataFrame) -> None:
        result = clean_reviews(reviews_df)
        assert result["label"].dtype == int


class TestEngineerCombinedFeature:
    def test_creates_combined_column(self, main_df: pd.DataFrame) -> None:
        cols = ["actor_1_name", "director_name", "genres"]
        result = engineer_combined_feature(main_df, cols)
        assert "combined" in result.columns

    def test_combined_content(self, main_df: pd.DataFrame) -> None:
        cols = ["actor_1_name", "genres"]
        result = engineer_combined_feature(main_df, cols)
        expected = "CCH Pounder Action Adventure Fantasy Sci-Fi"
        assert result["combined"].iloc[0] == expected


class TestEngineerMoviesCombined:
    def test_creates_combined(self, movies_df: pd.DataFrame) -> None:
        features = ["genres", "keywords", "tagline"]
        result = engineer_movies_combined(movies_df, features)
        assert "combined" in result.columns
        assert "Action Adventure Fantasy" in result["combined"].iloc[0]


class TestEncodeText:
    def test_fit_returns_matrix_and_vectorizer(self) -> None:
        texts = pd.Series(["good movie", "bad film", "great story"])
        matrix, vec = encode_text(texts)
        assert matrix.shape[0] == 3
        assert isinstance(vec, TfidfVectorizer)

    def test_transform_without_fit(self) -> None:
        texts = pd.Series(["good movie", "bad film"])
        _, vec = encode_text(texts)
        new_matrix, _ = encode_text(pd.Series(["good movie"]), vectorizer=vec, fit=False)
        assert new_matrix.shape[0] == 1


class TestSplitData:
    def test_split_sizes(self) -> None:
        X = np.random.rand(100, 5)
        y = np.random.randint(0, 2, 100)
        X_tr, X_te, y_tr, y_te = split_data(X, y, test_size=0.2)
        assert len(X_tr) == 80
        assert len(X_te) == 20
