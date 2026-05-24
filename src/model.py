"""TensorFlow/Keras Neural Collaborative Filtering model."""

from __future__ import annotations

import tensorflow as tf
from tensorflow.keras import Model
from tensorflow.keras.layers import Concatenate, Dense, Dropout, Embedding, Flatten, Input
from tensorflow.keras.regularizers import l2


def build_ncf_model(
    num_users: int,
    num_movies: int,
    embedding_dim: int = 64,
    hidden_units: tuple[int, ...] = (128, 64, 32),
    dropout_rate: float = 0.25,
    learning_rate: float = 0.001,
) -> Model:
    """Build and compile a Neural Collaborative Filtering model.

    Inputs are encoded user IDs and encoded movie IDs. The model learns
    embeddings for both entities, concatenates them, then uses dense layers
    to predict the rating.
    """
    user_input = Input(shape=(1,), name="user_id")
    movie_input = Input(shape=(1,), name="movie_id")

    user_embedding = Embedding(
        input_dim=num_users,
        output_dim=embedding_dim,
        embeddings_regularizer=l2(1e-6),
        name="user_embedding",
    )(user_input)

    movie_embedding = Embedding(
        input_dim=num_movies,
        output_dim=embedding_dim,
        embeddings_regularizer=l2(1e-6),
        name="movie_embedding",
    )(movie_input)

    user_vector = Flatten(name="flatten_user_embedding")(user_embedding)
    movie_vector = Flatten(name="flatten_movie_embedding")(movie_embedding)

    x = Concatenate(name="concatenate_user_movie")([user_vector, movie_vector])

    for index, units in enumerate(hidden_units, start=1):
        x = Dense(units, activation="relu", name=f"dense_{index}")(x)
        x = Dropout(dropout_rate, name=f"dropout_{index}")(x)

    output = Dense(1, activation="linear", name="predicted_rating")(x)

    model = Model(inputs=[user_input, movie_input], outputs=output, name="ncf_recommender")
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=learning_rate),
        loss="mse",
        metrics=[
            tf.keras.metrics.RootMeanSquaredError(name="rmse"),
            tf.keras.metrics.MeanAbsoluteError(name="mae"),
        ],
    )
    return model
