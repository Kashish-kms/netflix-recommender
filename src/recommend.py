"""Generate movie recommendations with the trained NCF model."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import tensorflow as tf

CURRENT_DIR = Path(__file__).resolve().parent
if str(CURRENT_DIR) not in sys.path:
    sys.path.append(str(CURRENT_DIR))

from utils import artifact_paths, load_json, make_poster_url, normalize_title


class MovieRecommender:
    """Load model artifacts and serve user/movie recommendations."""

    def __init__(self) -> None:
        self.paths = artifact_paths()
        self._validate_artifacts()
        self.model = tf.keras.models.load_model(self.paths["model"])
        self.mappings = load_json(self.paths["mappings"])
        self.ratings = pd.read_csv(self.paths["ratings"])
        self.movies = pd.read_csv(self.paths["movies"])
        self.movies["poster_url"] = self.movies["movieId"].apply(make_poster_url)
        self.movies["normalized_title"] = self.movies["title"].apply(normalize_title)

    def _validate_artifacts(self) -> None:
        missing = [name for name, path in self.paths.items() if name in {"model", "mappings", "ratings", "movies"} and not path.exists()]
        if missing:
            missing_text = ", ".join(missing)
            raise FileNotFoundError(
                f"Missing artifacts: {missing_text}. Run `python src/train.py` first."
            )

    def search_movies(self, query: str, limit: int = 10) -> list[dict]:
        """Search movie titles by simple case-insensitive substring matching."""
        query = normalize_title(query)
        if not query:
            return []

        results = self.movies[self.movies["normalized_title"].str.contains(query, regex=False)]
        results = results.sort_values("title").head(limit)
        return results[["movieId", "movie_encoded", "title", "genres", "poster_url"]].to_dict("records")

    def recommend_for_user(self, user_id: int, top_k: int = 10) -> list[dict]:
        """Recommend top unseen movies for a MovieLens user ID."""
        user_key = str(int(user_id))
        if user_key not in self.mappings["user_to_encoded"]:
            raise ValueError(f"Unknown user ID: {user_id}")

        user_encoded = int(self.mappings["user_to_encoded"][user_key])
        watched_movie_ids = set(
            self.ratings.loc[self.ratings["userId"] == int(user_id), "movieId"].astype(int)
        )
        candidates = self.movies[~self.movies["movieId"].isin(watched_movie_ids)].copy()

        if candidates.empty:
            return []

        user_array = np.full(len(candidates), user_encoded, dtype=np.int32)
        movie_array = candidates["movie_encoded"].to_numpy(dtype=np.int32)
        predictions = self.model.predict([user_array, movie_array], verbose=0).reshape(-1)

        candidates["predicted_rating"] = predictions
        recommendations = candidates.sort_values("predicted_rating", ascending=False).head(top_k)

        return recommendations[
            ["movieId", "title", "genres", "poster_url", "predicted_rating"]
        ].to_dict("records")

    def recommend_similar_movies(self, movie_id: int, top_k: int = 10) -> list[dict]:
        """Recommend movies similar to a selected movie using high-rating users.

        The model is trained for user/movie scoring, not pure item similarity.
        This method finds users who rated the selected movie highly, scores
        candidate movies for those users, and averages the predictions.
        """
        movie_id = int(movie_id)
        if str(movie_id) not in self.mappings["movie_to_encoded"]:
            raise ValueError(f"Unknown movie ID: {movie_id}")

        fans = self.ratings[
            (self.ratings["movieId"] == movie_id) & (self.ratings["rating"] >= 4.0)
        ]["user_encoded"].drop_duplicates()

        if fans.empty:
            fans = self.ratings[self.ratings["movieId"] == movie_id]["user_encoded"].drop_duplicates()

        fans = fans.head(100).to_numpy(dtype=np.int32)
        candidates = self.movies[self.movies["movieId"] != movie_id].copy()

        if len(fans) == 0 or candidates.empty:
            return []

        candidate_scores = []
        movie_array = candidates["movie_encoded"].to_numpy(dtype=np.int32)

        for user_encoded in fans:
            user_array = np.full(len(candidates), user_encoded, dtype=np.int32)
            scores = self.model.predict([user_array, movie_array], verbose=0).reshape(-1)
            candidate_scores.append(scores)

        candidates["predicted_rating"] = np.mean(candidate_scores, axis=0)
        recommendations = candidates.sort_values("predicted_rating", ascending=False).head(top_k)

        return recommendations[
            ["movieId", "title", "genres", "poster_url", "predicted_rating"]
        ].to_dict("records")

    def top_popular_movies(self, top_k: int = 10, min_ratings: int = 20) -> list[dict]:
        """Return high-rated popular movies for the app home page."""
        stats = (
            self.ratings.groupby(["movieId", "title", "genres"], as_index=False)
            .agg(avg_rating=("rating", "mean"), rating_count=("rating", "count"))
        )
        stats = stats[stats["rating_count"] >= min_ratings]
        stats = stats.sort_values(["avg_rating", "rating_count"], ascending=False).head(top_k)
        stats["poster_url"] = stats["movieId"].apply(make_poster_url)
        return stats.to_dict("records")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate movie recommendations.")
    parser.add_argument("--user-id", type=int, default=1)
    parser.add_argument("--movie-id", type=int)
    parser.add_argument("--top-k", type=int, default=10)
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    recommender = MovieRecommender()

    if args.movie_id is not None:
        rows = recommender.recommend_similar_movies(args.movie_id, top_k=args.top_k)
    else:
        rows = recommender.recommend_for_user(args.user_id, top_k=args.top_k)

    for index, row in enumerate(rows, start=1):
        score = row.get("predicted_rating", row.get("avg_rating", 0.0))
        print(f"{index:02d}. {row['title']} | {row['genres']} | score={score:.3f}")
