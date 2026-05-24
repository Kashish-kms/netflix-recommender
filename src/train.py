"""Train and evaluate the Neural Collaborative Filtering recommender."""

from __future__ import annotations

import argparse

import numpy as np
import pandas as pd
import tensorflow as tf
from sklearn.metrics import mean_absolute_error, mean_squared_error

from data_preprocessing import run_preprocessing
from model import build_ncf_model
from utils import artifact_paths, ensure_directories, load_json, save_json, set_seed


def load_or_create_processed_data(force_preprocess: bool = False) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """Load processed data, running preprocessing first when needed."""
    paths = artifact_paths()
    if force_preprocess or not paths["train"].exists() or not paths["test"].exists():
        run_preprocessing(force_download=False)

    train_df = pd.read_csv(paths["train"])
    test_df = pd.read_csv(paths["test"])
    mappings = load_json(paths["mappings"])
    return train_df, test_df, mappings


def make_model_inputs(df: pd.DataFrame) -> tuple[list[np.ndarray], np.ndarray]:
    """Convert a dataframe into Keras model inputs and labels."""
    users = df["user_encoded"].to_numpy(dtype=np.int32)
    movies = df["movie_encoded"].to_numpy(dtype=np.int32)
    ratings = df["rating"].to_numpy(dtype=np.float32)
    return [users, movies], ratings


def precision_recall_at_k(
    test_df: pd.DataFrame,
    predictions: np.ndarray,
    k: int = 10,
    relevance_threshold: float = 4.0,
) -> tuple[float, float]:
    """Compute Precision@K and Recall@K from test predictions.

    For each user, movies are ranked by predicted rating. A relevant movie is
    one whose actual MovieLens rating is at least `relevance_threshold`.
    """
    evaluation_df = test_df[["user_encoded", "movie_encoded", "rating"]].copy()
    evaluation_df["prediction"] = predictions.reshape(-1)

    precisions: list[float] = []
    recalls: list[float] = []

    for _, user_rows in evaluation_df.groupby("user_encoded"):
        top_k = user_rows.sort_values("prediction", ascending=False).head(k)
        relevant_items = user_rows[user_rows["rating"] >= relevance_threshold]

        if len(relevant_items) == 0:
            continue

        recommended_relevant = top_k[top_k["rating"] >= relevance_threshold]
        precisions.append(len(recommended_relevant) / k)
        recalls.append(len(recommended_relevant) / len(relevant_items))

    precision = float(np.mean(precisions)) if precisions else 0.0
    recall = float(np.mean(recalls)) if recalls else 0.0
    return precision, recall


def train_model(
    epochs: int = 20,
    batch_size: int = 256,
    embedding_dim: int = 64,
    dropout_rate: float = 0.25,
    learning_rate: float = 0.001,
    force_preprocess: bool = False,
) -> dict[str, float]:
    """Run model training and save the final artifacts."""
    ensure_directories()
    set_seed(42)
    paths = artifact_paths()

    train_df, test_df, mappings = load_or_create_processed_data(force_preprocess)
    x_train, y_train = make_model_inputs(train_df)
    x_test, y_test = make_model_inputs(test_df)

    model = build_ncf_model(
        num_users=int(mappings["num_users"]),
        num_movies=int(mappings["num_movies"]),
        embedding_dim=embedding_dim,
        dropout_rate=dropout_rate,
        learning_rate=learning_rate,
    )

    callbacks = [
        tf.keras.callbacks.EarlyStopping(
            monitor="val_loss",
            patience=4,
            restore_best_weights=True,
            verbose=1,
        ),
        tf.keras.callbacks.ModelCheckpoint(
            filepath=paths["best_model"],
            monitor="val_loss",
            save_best_only=True,
            verbose=1,
        ),
        tf.keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss",
            factor=0.5,
            patience=2,
            min_lr=1e-6,
            verbose=1,
        ),
    ]

    model.fit(
        x=x_train,
        y=y_train,
        validation_split=0.1,
        epochs=epochs,
        batch_size=batch_size,
        callbacks=callbacks,
        verbose=1,
    )

    predictions = model.predict(x_test, batch_size=batch_size).reshape(-1)
    rmse = float(np.sqrt(mean_squared_error(y_test, predictions)))
    mae = float(mean_absolute_error(y_test, predictions))
    precision_at_10, recall_at_10 = precision_recall_at_k(test_df, predictions, k=10)

    metrics = {
        "rmse": rmse,
        "mae": mae,
        "precision_at_10": precision_at_10,
        "recall_at_10": recall_at_10,
        "epochs": epochs,
        "batch_size": batch_size,
        "embedding_dim": embedding_dim,
    }

    model.save(paths["model"])
    save_json(metrics, paths["metrics"])

    print("Evaluation metrics:")
    for key, value in metrics.items():
        print(f"{key}: {value}")

    return metrics


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train the NCF recommender.")
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--embedding-dim", type=int, default=64)
    parser.add_argument("--dropout-rate", type=float, default=0.25)
    parser.add_argument("--learning-rate", type=float, default=0.001)
    parser.add_argument("--force-preprocess", action="store_true")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    train_model(
        epochs=args.epochs,
        batch_size=args.batch_size,
        embedding_dim=args.embedding_dim,
        dropout_rate=args.dropout_rate,
        learning_rate=args.learning_rate,
        force_preprocess=args.force_preprocess,
    )
