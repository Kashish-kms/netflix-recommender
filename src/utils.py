"""Shared utility helpers for the Netflix NCF recommender project."""

from __future__ import annotations

import json
import os
import random
from pathlib import Path
from typing import Any

import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
PROCESSED_DATA_DIR = DATA_DIR / "processed"
MODELS_DIR = PROJECT_ROOT / "models"


def ensure_directories() -> None:
    """Create all project directories used by training and inference."""
    for directory in [RAW_DATA_DIR, PROCESSED_DATA_DIR, MODELS_DIR]:
        directory.mkdir(parents=True, exist_ok=True)


def set_seed(seed: int = 42) -> None:
    """Make model training more reproducible."""
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)

    try:
        import tensorflow as tf

        tf.random.set_seed(seed)
    except ImportError:
        pass


def save_json(data: dict[str, Any], path: Path) -> None:
    """Save a dictionary as readable JSON."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as file:
        json.dump(data, file, indent=2)


def load_json(path: Path) -> dict[str, Any]:
    """Load a JSON file into a dictionary."""
    with path.open("r", encoding="utf-8") as file:
        return json.load(file)


def make_poster_url(movie_id: int) -> str:
    """Return a deterministic placeholder poster URL.

    MovieLens small does not include official poster URLs. For a local
    beginner project, generated poster placeholders keep the UI complete
    without requiring a separate movie metadata API key.
    """
    palette = [
        ("141414", "e50914"),
        ("1f2937", "22c55e"),
        ("111827", "38bdf8"),
        ("27272a", "f59e0b"),
        ("18181b", "a78bfa"),
    ]
    background, accent = palette[int(movie_id) % len(palette)]
    return (
        "https://placehold.co/300x450/"
        f"{background}/{accent}.png?text=Movie+{int(movie_id)}"
    )


def normalize_title(title: str) -> str:
    """Normalize a title for simple case-insensitive search."""
    return " ".join(str(title).lower().strip().split())


def artifact_paths() -> dict[str, Path]:
    """Central place for model and preprocessing artifact paths."""
    return {
        "model": MODELS_DIR / "ncf_model.keras",
        "best_model": MODELS_DIR / "best_ncf_model.keras",
        "metrics": MODELS_DIR / "metrics.json",
        "mappings": PROCESSED_DATA_DIR / "mappings.json",
        "train": PROCESSED_DATA_DIR / "train.csv",
        "test": PROCESSED_DATA_DIR / "test.csv",
        "ratings": PROCESSED_DATA_DIR / "ratings_processed.csv",
        "movies": PROCESSED_DATA_DIR / "movies_processed.csv",
    }
