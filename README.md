<<<<<<< HEAD
# Netflix Recommendation System using Neural Collaborative Filtering

This project builds a Netflix-style recommendation engine with Neural Collaborative Filtering (NCF). It uses the MovieLens dataset to learn patterns from user and movie interactions, then serves recommendations through a Flask web app.

The goal is to be beginner-friendly while still following production-style project organization: reusable source modules, saved preprocessing artifacts, trained model checkpoints, evaluation metrics, notebooks for exploration, and a simple web interface.

## Problem Statement

Streaming platforms have thousands of movies and shows. A user rarely wants to browse everything manually, so the system should learn what each user is likely to enjoy and recommend relevant titles.

The core problem is:

Given historical user-movie ratings, predict which unseen movies a user is most likely to rate highly.

## Objective

The project trains a deep learning model that:

- Learns user preferences from past ratings.
- Learns movie characteristics from rating behavior.
- Predicts a rating score for a user and movie pair.
- Ranks unseen movies by predicted score.
- Returns top recommendations through a Flask app.

## How Netflix-Style Recommendation Systems Work

Real recommendation platforms usually combine several methods:

- Collaborative filtering: Users with similar behavior often like similar content.
- Content-based filtering: Movies with similar metadata, genres, cast, language, or tags may be recommended together.
- Contextual signals: Time of day, device, region, watch completion, and freshness influence ranking.
- Deep learning ranking models: Neural networks combine many features and optimize recommendation quality.
- Business rules: Diversity, maturity rating, availability, trending titles, and licensing constraints affect what is shown.

This project focuses on collaborative filtering with deep learning. It does not need poster clicks, watch duration, or full production-scale metadata. It learns from user-item interactions in MovieLens ratings.

## What Neural Collaborative Filtering Is

Neural Collaborative Filtering is a deep learning approach to recommendation systems. Traditional matrix factorization learns a user embedding and an item embedding, then combines them with a dot product. NCF keeps the useful embedding idea but replaces the simple dot product with neural network layers.

Instead of saying:

```text
predicted_rating = dot(user_embedding, movie_embedding)
```

NCF says:

```text
user_embedding + movie_embedding -> concatenate -> dense layers -> predicted_rating
```

The neural layers can learn non-linear relationships between users and movies. This makes the model more expressive than basic matrix factorization.

## Why Embeddings Are Used

User IDs and movie IDs are categorical values. A neural network cannot learn useful meaning from raw IDs such as `userId = 42` or `movieId = 318`.

Embeddings solve this by mapping each user and movie to a dense vector:

```text
user 42  -> [0.13, -0.41, 0.08, ...]
movie 318 -> [0.22, 0.16, -0.55, ...]
```

During training, the model updates these vectors so that:

- Similar users have related user embeddings.
- Movies liked by similar users get related movie embeddings.
- The combination of user and movie embeddings predicts ratings accurately.

## Architecture Explanation

The model architecture is:

```text
user_id input   -> user embedding  -> flatten
                                             \
                                              concatenate -> dense -> dropout -> dense -> dropout -> dense -> rating
                                             /
movie_id input  -> movie embedding -> flatten
```

Layer-by-layer:

- User input layer: Accepts encoded user IDs.
- Movie input layer: Accepts encoded movie IDs.
- User embedding layer: Learns a dense preference vector for every user.
- Movie embedding layer: Learns a dense content/interaction vector for every movie.
- Flatten layers: Convert embedding tensors into plain vectors.
- Concatenate layer: Joins user and movie vectors into one feature vector.
- Dense layers: Learn non-linear user-movie interaction patterns.
- Dropout layers: Reduce overfitting by randomly disabling part of the network during training.
- Output layer: Produces one predicted rating.

## Dataset

This project uses the MovieLens small dataset from GroupLens. The training script can download it automatically.

Important files:

- `ratings.csv`: User ratings for movies.
- `movies.csv`: Movie titles and genres.

### `ratings.csv` Columns

- `userId`: Original MovieLens user ID.
- `movieId`: Original MovieLens movie ID.
- `rating`: Rating value, usually from 0.5 to 5.0.
- `timestamp`: Unix timestamp of when the rating was created.

### `movies.csv` Columns

- `movieId`: MovieLens movie ID.
- `title`: Movie title with release year.
- `genres`: Pipe-separated genre list such as `Action|Adventure|Sci-Fi`.

## Data Preprocessing Workflow

The preprocessing pipeline does the following:

1. Loads raw MovieLens CSV files.
2. Checks required columns.
3. Removes duplicate ratings if any exist.
4. Handles missing values:
   - Drops rows with missing `userId`, `movieId`, or `rating`.
   - Fills missing movie titles with `Unknown Title`.
   - Fills missing genres with `Unknown`.
5. Encodes users and movies into zero-based integer IDs.
6. Merges rating rows with movie metadata.
7. Splits data into train and test sets.
8. Saves processed CSV files and mapping artifacts.

The model needs zero-based encoded IDs because Keras embedding layers expect integer indices from `0` to `num_entities - 1`.

## Training Pipeline

The training flow is:

1. Download MovieLens if raw files are missing.
2. Preprocess ratings and movies.
3. Build the NCF model.
4. Train with mean squared error loss.
5. Track validation loss, RMSE, and MAE.
6. Use early stopping to avoid overfitting.
7. Save the best model checkpoint.
8. Save encoders, movie catalog, and metrics.

Training settings:

- Optimizer: Adam.
- Loss: Mean Squared Error.
- Batch size: Configurable, default `256`.
- Epochs: Configurable, default `20`.
- Callback: Early stopping.
- Callback: Model checkpointing.
- Callback: Reduce learning rate on plateau.

## Recommendation Pipeline

To recommend movies for a user:

1. Load the trained model.
2. Load user and movie encoders.
3. Convert the original MovieLens user ID into the encoded user ID.
4. Identify movies the user has already rated.
5. Score all unseen movies with the model.
6. Sort movies by predicted rating.
7. Return the top `k` movies with titles, genres, predicted ratings, and poster URLs.

To recommend similar movies from a searched title:

1. Find the selected movie.
2. Read users who rated that movie highly.
3. Score movies for those users.
4. Aggregate predicted scores.
5. Filter the selected movie out.
6. Return the highest scoring related titles.

This is a practical approximation for a beginner project. A larger production system might use item embeddings directly for nearest-neighbor similarity search.

## Evaluation Metrics

### RMSE

Root Mean Squared Error measures prediction error in rating units. It penalizes large mistakes more strongly than MAE.

```text
RMSE = sqrt(mean((actual_rating - predicted_rating)^2))
```

Lower is better.

### MAE

Mean Absolute Error measures the average absolute difference between actual and predicted ratings.

```text
MAE = mean(abs(actual_rating - predicted_rating))
```

Lower is better.

### Precision@K

Precision@K asks:

Of the top K movies recommended, how many were actually relevant?

A movie is treated as relevant when the true rating is at least a threshold such as `4.0`.

Higher is better.

### Recall@K

Recall@K asks:

Of all relevant movies for the user, how many did the system recover in the top K recommendations?

Higher is better.

## Folder Structure

```text
netflix-recommender/
|
├── data/
│   ├── raw/
│   ├── processed/
|
├── notebooks/
│   ├── EDA.ipynb
│   ├── model_training.ipynb
|
├── models/
|
├── src/
│   ├── data_preprocessing.py
│   ├── model.py
│   ├── train.py
│   ├── recommend.py
│   ├── utils.py
|
├── app/
│   ├── app.py
│   ├── templates/
│   │   └── index.html
│   └── static/
│       ├── css/
│       │   └── styles.css
│       └── img/
│           └── poster-placeholder.svg
|
├── requirements.txt
├── README.md
├── .gitignore
```

## Installation

Create and activate a virtual environment:

```bash
python -m venv .venv
```

Windows PowerShell:

```powershell
.venv\Scripts\Activate.ps1
```

macOS/Linux:

```bash
source .venv/bin/activate
```

Install dependencies:

```bash
pip install -r requirements.txt
```

## Run the Project

Train the model:

```bash
python src/train.py --epochs 20 --batch-size 256
```

Generate recommendations from the command line:

```bash
python src/recommend.py --user-id 1 --top-k 10
```

Run the Flask app:

```bash
python app/app.py
```

Open:

```text
http://127.0.0.1:5000
```

## Notebook Usage

EDA notebook:

```text
notebooks/EDA.ipynb
```

This notebook includes:

- Rating distribution.
- Top-rated movies.
- Most active users.
- Genre frequency.
- Correlation heatmap.
- Rating trends.

Model training notebook:

```text
notebooks/model_training.ipynb
```

This notebook walks through:

- Loading processed data.
- Building the NCF model.
- Training.
- Evaluation.
- Generating sample recommendations.

## Screenshots

Add screenshots after running the app:

```text
docs/screenshots/home.png
docs/screenshots/search-results.png
docs/screenshots/recommendations.png
```

## Code Explanation Map

Each major file is written to be readable:

- `src/data_preprocessing.py`: Downloads and prepares MovieLens data.
- `src/model.py`: Defines the TensorFlow/Keras NCF architecture.
- `src/train.py`: Runs training, evaluation, callbacks, and artifact saving.
- `src/recommend.py`: Loads the trained model and returns recommendations.
- `src/utils.py`: Shared helpers for paths, JSON, reproducibility, and poster URLs.
- `app/app.py`: Flask backend for search and recommendation routes.
- `app/templates/index.html`: Frontend layout.
- `app/static/css/styles.css`: Netflix-inspired styling.

## Future Improvements

- Use implicit feedback such as watch time, clicks, likes, and completion rate.
- Add item-to-item retrieval using learned movie embeddings.
- Add content-based metadata such as cast, director, language, and plot.
- Use approximate nearest neighbor search with FAISS or ScaNN.
- Add ranking diversity so recommendations do not repeat the same genre.
- Add experiment tracking with MLflow or Weights & Biases.
- Deploy the Flask app with Docker and Gunicorn.
- Add automated tests and CI.

## Important Learning Note

This project predicts ratings, then uses those predictions for ranking. Real streaming platforms often optimize for more complex outcomes such as play probability, watch duration, retention, and satisfaction. Rating prediction is still an excellent way to learn the foundations of recommender systems.
=======
# netflix-recommender
>>>>>>> fcd78f718a18435bee1f2f4f80cb8456799074ae
