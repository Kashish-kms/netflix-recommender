"""Download and preprocess the MovieLens dataset for NCF training."""

from __future__ import annotations

import argparse
import zipfile
from pathlib import Path
from urllib.request import urlretrieve

import pandas as pd
from sklearn.model_selection import train_test_split

from utils import RAW_DATA_DIR, PROCESSED_DATA_DIR, artifact_paths, ensure_directories, save_json


MOVIELENS_URL = "https://files.grouplens.org/datasets/movielens/ml-latest-small.zip"
DATASET_DIR = RAW_DATA_DIR / "ml-latest-small"


def download_movielens(force: bool = False) -> Path:
    """Download and extract MovieLens small if it is not already available."""
    ensure_directories()
    ratings_path = DATASET_DIR / "ratings.csv"
    movies_path = DATASET_DIR / "movies.csv"

    if ratings_path.exists() and movies_path.exists() and not force:
        return DATASET_DIR

    zip_path = RAW_DATA_DIR / "ml-latest-small.zip"
    print("Downloading MovieLens small dataset...")
    urlretrieve(MOVIELENS_URL, zip_path)

    print("Extracting dataset...")
    with zipfile.ZipFile(zip_path, "r") as zip_ref:
        zip_ref.extractall(RAW_DATA_DIR)

    return DATASET_DIR


def load_raw_data(dataset_dir: Path = DATASET_DIR) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Load raw ratings and movies CSV files."""
    ratings = pd.read_csv(dataset_dir / "ratings.csv")
    movies = pd.read_csv(dataset_dir / "movies.csv")
    return ratings, movies


def validate_columns(ratings: pd.DataFrame, movies: pd.DataFrame) -> None:
    """Fail early when the expected MovieLens columns are missing."""
    required_rating_cols = {"userId", "movieId", "rating", "timestamp"}
    required_movie_cols = {"movieId", "title", "genres"}

    missing_rating_cols = required_rating_cols.difference(ratings.columns)
    missing_movie_cols = required_movie_cols.difference(movies.columns)

    if missing_rating_cols:
        raise ValueError(f"ratings.csv is missing columns: {sorted(missing_rating_cols)}")
    if missing_movie_cols:
        raise ValueError(f"movies.csv is missing columns: {sorted(missing_movie_cols)}")


def preprocess_data(
    ratings: pd.DataFrame,
    movies: pd.DataFrame,
    test_size: float = 0.2,
    random_state: int = 42,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, dict[str, dict[str, int]]]:
    """Clean, encode, merge, split, and save MovieLens data.

    The original MovieLens IDs are not guaranteed to be zero-based or dense.
    Keras embeddings work best with integer indices from 0 to N-1, so this
    function creates encoded IDs while preserving the original IDs.
    """
    validate_columns(ratings, movies)

    ratings = ratings.copy()
    movies = movies.copy()

    ratings = ratings.drop_duplicates(subset=["userId", "movieId"], keep="last")
    ratings = ratings.dropna(subset=["userId", "movieId", "rating"])
    movies["title"] = movies["title"].fillna("Unknown Title")
    movies["genres"] = movies["genres"].fillna("Unknown")

    ratings["userId"] = ratings["userId"].astype(int)
    ratings["movieId"] = ratings["movieId"].astype(int)
    ratings["rating"] = ratings["rating"].astype(float)
    movies["movieId"] = movies["movieId"].astype(int)

    unique_users = sorted(ratings["userId"].unique())
    unique_movies = sorted(ratings["movieId"].unique())

    user_to_encoded = {str(user_id): index for index, user_id in enumerate(unique_users)}
    movie_to_encoded = {str(movie_id): index for index, movie_id in enumerate(unique_movies)}
    encoded_to_user = {str(index): int(user_id) for user_id, index in user_to_encoded.items()}
    encoded_to_movie = {str(index): int(movie_id) for movie_id, index in movie_to_encoded.items()}

    ratings["user_encoded"] = ratings["userId"].astype(str).map(user_to_encoded)
    ratings["movie_encoded"] = ratings["movieId"].astype(str).map(movie_to_encoded)

    merged = ratings.merge(movies, on="movieId", how="left")
    merged["title"] = merged["title"].fillna("Unknown Title")
    merged["genres"] = merged["genres"].fillna("Unknown")

    train_df, test_df = train_test_split(
        merged,
        test_size=test_size,
        random_state=random_state,
        stratify=merged["user_encoded"],
    )

    movie_catalog = (
        merged[["movieId", "movie_encoded", "title", "genres"]]
        .drop_duplicates("movieId")
        .sort_values("movie_encoded")
        .reset_index(drop=True)
    )

    mappings = {
        "user_to_encoded": user_to_encoded,
        "movie_to_encoded": movie_to_encoded,
        "encoded_to_user": encoded_to_user,
        "encoded_to_movie": encoded_to_movie,
        "num_users": len(unique_users),
        "num_movies": len(unique_movies),
        "min_rating": float(merged["rating"].min()),
        "max_rating": float(merged["rating"].max()),
    }

    return train_df, test_df, movie_catalog, mappings


def save_processed_data(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    movie_catalog: pd.DataFrame,
    mappings: dict[str, dict[str, int]],
) -> None:
    """Persist processed datasets and mapping artifacts."""
    paths = artifact_paths()
    PROCESSED_DATA_DIR.mkdir(parents=True, exist_ok=True)

    all_ratings = pd.concat([train_df, test_df], axis=0).sort_index()
    train_df.to_csv(paths["train"], index=False)
    test_df.to_csv(paths["test"], index=False)
    all_ratings.to_csv(paths["ratings"], index=False)
    movie_catalog.to_csv(paths["movies"], index=False)
    save_json(mappings, paths["mappings"])


def run_preprocessing(force_download: bool = False) -> dict[str, Path]:
    """Run the full preprocessing pipeline and return artifact paths."""
    dataset_dir = download_movielens(force=force_download)
    ratings, movies = load_raw_data(dataset_dir)
    train_df, test_df, movie_catalog, mappings = preprocess_data(ratings, movies)
    save_processed_data(train_df, test_df, movie_catalog, mappings)

    print(f"Processed train rows: {len(train_df):,}")
    print(f"Processed test rows: {len(test_df):,}")
    print(f"Users: {mappings['num_users']:,}")
    print(f"Movies: {mappings['num_movies']:,}")
    return artifact_paths()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Preprocess MovieLens data for NCF.")
    parser.add_argument("--force-download", action="store_true", help="Download dataset again.")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    run_preprocessing(force_download=args.force_download)
