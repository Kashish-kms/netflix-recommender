"""Flask web app for the Netflix-style NCF recommender."""

from __future__ import annotations

import sys
from pathlib import Path

from flask import Flask, render_template, request

ROOT_DIR = Path(__file__).resolve().parents[1]
SRC_DIR = ROOT_DIR / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.append(str(SRC_DIR))

from recommend import MovieRecommender


app = Flask(__name__)
recommender: MovieRecommender | None = None


def get_recommender() -> MovieRecommender:
    """Load recommender lazily so the app starts with clear errors."""
    global recommender
    if recommender is None:
        recommender = MovieRecommender()
    return recommender


@app.route("/", methods=["GET", "POST"])
def home():
    error = None
    search_results = []
    recommendations = []
    selected_movie = None
    user_id = request.form.get("user_id", "1")
    query = request.form.get("query", "")

    try:
        engine = get_recommender()
        top_movies = engine.top_popular_movies(top_k=8)

        if request.method == "POST":
            action = request.form.get("action")

            if action == "search":
                search_results = engine.search_movies(query, limit=12)

            elif action == "recommend_user":
                recommendations = engine.recommend_for_user(int(user_id), top_k=10)

            elif action == "recommend_movie":
                movie_id = int(request.form["movie_id"])
                selected = engine.movies[engine.movies["movieId"] == movie_id]
                if not selected.empty:
                    selected_movie = selected.iloc[0].to_dict()
                recommendations = engine.recommend_similar_movies(movie_id, top_k=10)

    except Exception as exc:
        top_movies = []
        error = str(exc)

    return render_template(
        "index.html",
        error=error,
        query=query,
        user_id=user_id,
        search_results=search_results,
        recommendations=recommendations,
        selected_movie=selected_movie,
        top_movies=top_movies,
    )


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000, debug=True)
