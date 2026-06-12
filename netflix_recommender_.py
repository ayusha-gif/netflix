# %% [markdown]
# # Netflix Prize Personalized Recommendation System
#
# This notebook-style script includes:
# - Dataset loading from the Netflix Prize zip file
# - Exploratory Data Analysis
# - Train-test split
# - Baseline recommender
# - Matrix factorization recommender
# - RMSE and MAP@10 evaluation
# - Top-10 recommendation generation

# %%
from __future__ import annotations

import zipfile
from pathlib import Path

import numpy as np
import pandas as pd


# %% [markdown]
# ## Configuration

# %%
ZIP_PATH = Path(r"C:\Users\theay\Downloads\archive (1).zip")
MAX_RATINGS = 200_000
TEST_SIZE = 0.2
RANDOM_STATE = 42
RELEVANCE_THRESHOLD = 3.5
TOP_K = 10


# %% [markdown]
# ## Load Movie Metadata

# %%
def load_movie_titles(zip_path: str | Path) -> pd.DataFrame:
    rows = []
    with zipfile.ZipFile(zip_path) as zf:
        with zf.open("movie_titles.csv") as file:
            for raw_line in file:
                line = raw_line.decode("ISO-8859-1").strip()
                if not line:
                    continue

                parts = line.split(",", 2)
                if len(parts) != 3:
                    continue

                movie_id, year, title = parts
                rows.append(
                    {
                        "movie_id": int(movie_id),
                        "year": int(year) if year.isdigit() else None,
                        "title": title,
                    }
                )

    return pd.DataFrame(rows)


movies = load_movie_titles(ZIP_PATH)
movies.head()


# %% [markdown]
# ## Load Ratings Sample
#
# The full Netflix Prize dataset has more than 100 million ratings, so this project uses a configurable sample.

# %%
def iter_combined_data(
    zip_path: str | Path,
    files: tuple[str, ...] = (
        "combined_data_1.txt",
        "combined_data_2.txt",
        "combined_data_3.txt",
        "combined_data_4.txt",
    ),
):
    with zipfile.ZipFile(zip_path) as zf:
        for filename in files:
            current_movie_id = None
            with zf.open(filename) as file:
                for raw_line in file:
                    line = raw_line.decode("utf-8").strip()
                    if not line:
                        continue

                    if line.endswith(":"):
                        current_movie_id = int(line[:-1])
                        continue

                    user_id, rating, date = line.split(",")
                    yield {
                        "user_id": int(user_id),
                        "movie_id": current_movie_id,
                        "rating": float(rating),
                        "date": pd.to_datetime(date),
                    }


def load_ratings_sample(zip_path: str | Path, max_ratings: int = 200_000) -> pd.DataFrame:
    records = []
    for i, record in enumerate(iter_combined_data(zip_path), start=1):
        records.append(record)
        if i >= max_ratings:
            break

    return pd.DataFrame.from_records(records)


ratings = load_ratings_sample(ZIP_PATH, max_ratings=MAX_RATINGS)
ratings.head()


# %% [markdown]
# ## Exploratory Data Analysis

# %%
def summarize_ratings(ratings: pd.DataFrame, n_movies_total: int | None = None) -> dict:
    n_users = ratings["user_id"].nunique()
    n_movies = ratings["movie_id"].nunique()
    possible_pairs = n_users * n_movies
    sparsity = 1 - (len(ratings) / possible_pairs) if possible_pairs else 0

    return {
        "ratings": int(len(ratings)),
        "users": int(n_users),
        "movies_in_sample": int(n_movies),
        "movies_total": int(n_movies_total) if n_movies_total else None,
        "mean_rating": round(float(ratings["rating"].mean()), 4),
        "median_rating": round(float(ratings["rating"].median()), 4),
        "sparsity": round(float(sparsity), 4),
    }


summarize_ratings(ratings, n_movies_total=len(movies))


# %%
rating_distribution = ratings["rating"].value_counts(normalize=True).sort_index()
rating_distribution


# %%
top_movies = (
    ratings.groupby("movie_id")
    .agg(rating_count=("rating", "size"), average_rating=("rating", "mean"))
    .reset_index()
    .sort_values(["rating_count", "average_rating"], ascending=False)
    .head(10)
    .merge(movies, on="movie_id", how="left")
)

top_movies


# %%
top_users = (
    ratings.groupby("user_id")
    .agg(rating_count=("rating", "size"), average_rating=("rating", "mean"))
    .reset_index()
    .sort_values("rating_count", ascending=False)
    .head(10)
)

top_users


# %% [markdown]
# ## Train-Test Split

# %%
def split_ratings(ratings: pd.DataFrame, test_size: float, random_state: int):
    test_df = ratings.sample(frac=test_size, random_state=random_state)
    train_df = ratings.drop(test_df.index)
    return train_df.reset_index(drop=True), test_df.reset_index(drop=True)


train_df, test_df = split_ratings(ratings, TEST_SIZE, RANDOM_STATE)

print("Train ratings:", len(train_df))
print("Test ratings:", len(test_df))


# %% [markdown]
# ## Evaluation Metrics
#
# RMSE measures rating prediction accuracy.
#
# MAP@10 measures recommendation ranking quality. A movie is relevant if the true rating is greater than or equal to 3.5.

# %%
def rmse(y_true, y_pred) -> float:
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    return float(np.sqrt(np.mean((y_true - y_pred) ** 2)))


def map_at_k(ranked_items_by_user: dict[int, list[tuple[float, float]]], k: int = 10) -> float:
    average_precisions = []

    for user_ratings in ranked_items_by_user.values():
        ranked = sorted(user_ratings, key=lambda item: item[0], reverse=True)[:k]
        relevant_total = sum(true_rating >= RELEVANCE_THRESHOLD for _, true_rating in user_ratings)

        if relevant_total == 0:
            continue

        hits = 0
        precision_sum = 0.0

        for rank, (_, true_rating) in enumerate(ranked, start=1):
            if true_rating >= RELEVANCE_THRESHOLD:
                hits += 1
                precision_sum += hits / rank

        average_precisions.append(precision_sum / min(relevant_total, k))

    return float(np.mean(average_precisions)) if average_precisions else 0.0


# %% [markdown]
# ## Model 1: Bias Baseline Recommender
#
# This model predicts ratings using:
#
# `global mean + user bias + movie bias`

# %%
class BiasBaselineRecommender:
    def __init__(self, reg: float = 10.0, n_epochs: int = 15, learning_rate: float = 0.005):
        self.reg = reg
        self.n_epochs = n_epochs
        self.learning_rate = learning_rate

    def fit(self, ratings: pd.DataFrame):
        self.global_mean = ratings["rating"].mean()
        self.user_bias = {user_id: 0.0 for user_id in ratings["user_id"].unique()}
        self.movie_bias = {movie_id: 0.0 for movie_id in ratings["movie_id"].unique()}

        rows = list(ratings[["user_id", "movie_id", "rating"]].itertuples(index=False, name=None))

        for _ in range(self.n_epochs):
            for user_id, movie_id, rating in rows:
                error = rating - self.predict(user_id, movie_id)
                self.user_bias[user_id] += self.learning_rate * (error - self.reg * self.user_bias[user_id])
                self.movie_bias[movie_id] += self.learning_rate * (error - self.reg * self.movie_bias[movie_id])

        return self

    def predict(self, user_id: int, movie_id: int) -> float:
        prediction = self.global_mean + self.user_bias.get(user_id, 0.0) + self.movie_bias.get(movie_id, 0.0)
        return float(np.clip(prediction, 1.0, 5.0))


# %% [markdown]
# ## Model 2: Matrix Factorization Recommender
#
# This model learns user and movie latent factors using stochastic gradient descent.

# %%
class MatrixFactorizationRecommender:
    def __init__(
        self,
        n_factors: int = 40,
        n_epochs: int = 12,
        learning_rate: float = 0.008,
        reg: float = 0.04,
        random_state: int = 42,
    ):
        self.n_factors = n_factors
        self.n_epochs = n_epochs
        self.learning_rate = learning_rate
        self.reg = reg
        self.random_state = random_state

    def fit(self, ratings: pd.DataFrame):
        rng = np.random.default_rng(self.random_state)

        self.global_mean = ratings["rating"].mean()
        self.user_ids = ratings["user_id"].unique()
        self.movie_ids = ratings["movie_id"].unique()
        self.user_to_idx = {user_id: idx for idx, user_id in enumerate(self.user_ids)}
        self.movie_to_idx = {movie_id: idx for idx, movie_id in enumerate(self.movie_ids)}

        self.user_factors = rng.normal(0, 0.1, size=(len(self.user_ids), self.n_factors))
        self.movie_factors = rng.normal(0, 0.1, size=(len(self.movie_ids), self.n_factors))
        self.user_bias = np.zeros(len(self.user_ids))
        self.movie_bias = np.zeros(len(self.movie_ids))

        train = ratings[["user_id", "movie_id", "rating"]].copy()
        train["user_idx"] = train["user_id"].map(self.user_to_idx)
        train["movie_idx"] = train["movie_id"].map(self.movie_to_idx)
        rows = train[["user_idx", "movie_idx", "rating"]].to_numpy()

        for _ in range(self.n_epochs):
            rng.shuffle(rows)

            for user_idx, movie_idx, rating in rows:
                user_idx = int(user_idx)
                movie_idx = int(movie_idx)
                prediction = self._predict_known(user_idx, movie_idx)
                error = rating - prediction

                user_vector = self.user_factors[user_idx].copy()
                movie_vector = self.movie_factors[movie_idx].copy()

                self.user_bias[user_idx] += self.learning_rate * (error - self.reg * self.user_bias[user_idx])
                self.movie_bias[movie_idx] += self.learning_rate * (error - self.reg * self.movie_bias[movie_idx])
                self.user_factors[user_idx] += self.learning_rate * (error * movie_vector - self.reg * user_vector)
                self.movie_factors[movie_idx] += self.learning_rate * (error * user_vector - self.reg * movie_vector)

        return self

    def _predict_known(self, user_idx: int, movie_idx: int) -> float:
        return (
            self.global_mean
            + self.user_bias[user_idx]
            + self.movie_bias[movie_idx]
            + float(np.dot(self.user_factors[user_idx], self.movie_factors[movie_idx]))
        )

    def predict(self, user_id: int, movie_id: int) -> float:
        user_idx = self.user_to_idx.get(user_id)
        movie_idx = self.movie_to_idx.get(movie_id)

        if user_idx is None or movie_idx is None:
            return float(np.clip(self.global_mean, 1.0, 5.0))

        return float(np.clip(self._predict_known(user_idx, movie_idx), 1.0, 5.0))


# %% [markdown]
# ## Train and Evaluate Models

# %%
def evaluate_model(name: str, model, train_df: pd.DataFrame, test_df: pd.DataFrame) -> dict:
    model.fit(train_df)

    predictions = [
        model.predict(user_id, movie_id)
        for user_id, movie_id in test_df[["user_id", "movie_id"]].itertuples(index=False, name=None)
    ]

    ranked_items_by_user = {}
    for user_id, predicted_rating, true_rating in zip(test_df["user_id"], predictions, test_df["rating"]):
        ranked_items_by_user.setdefault(int(user_id), []).append((float(predicted_rating), float(true_rating)))

    return {
        "model": name,
        "rmse": rmse(test_df["rating"], predictions),
        f"map@{TOP_K}": map_at_k(ranked_items_by_user, k=TOP_K),
        "model_object": model,
    }


results = [
    evaluate_model("Global mean + user/movie bias baseline", BiasBaselineRecommender(), train_df, test_df),
    evaluate_model(
        "Matrix factorization with SGD",
        MatrixFactorizationRecommender(random_state=RANDOM_STATE),
        train_df,
        test_df,
    ),
]

comparison = pd.DataFrame(
    [
        {
            "model": result["model"],
            "rmse": round(result["rmse"], 4),
            f"map@{TOP_K}": round(result[f"map@{TOP_K}"], 4),
        }
        for result in results
    ]
)

comparison


# %% [markdown]
# ## Generate Top-10 Recommendations

# %%
def choose_recommendation_user(ratings: pd.DataFrame, trained_model) -> int:
    if hasattr(trained_model, "movie_to_idx"):
        known_movie_count = len(trained_model.movie_to_idx)
    elif hasattr(trained_model, "movie_bias"):
        known_movie_count = len(trained_model.movie_bias)
    else:
        known_movie_count = ratings["movie_id"].nunique()

    user_counts = ratings["user_id"].value_counts()
    eligible_users = user_counts[user_counts < known_movie_count]

    if not eligible_users.empty:
        return int(eligible_users.index[0])

    return int(user_counts.index[0])


def recommend_top_k(model, user_id: int, ratings: pd.DataFrame, movies: pd.DataFrame, k: int = 10) -> pd.DataFrame:
    rated_movie_ids = set(ratings.loc[ratings["user_id"] == user_id, "movie_id"])

    if hasattr(model, "movie_to_idx"):
        known_movie_ids = set(model.movie_to_idx)
    elif hasattr(model, "movie_bias"):
        known_movie_ids = set(model.movie_bias)
    else:
        known_movie_ids = set(movies["movie_id"])

    candidate_movies = movies.loc[
        movies["movie_id"].isin(known_movie_ids - rated_movie_ids),
        ["movie_id", "title", "year"],
    ].copy()

    candidate_movies["predicted_rating"] = candidate_movies["movie_id"].apply(
        lambda movie_id: model.predict(user_id, movie_id)
    )

    return candidate_movies.sort_values("predicted_rating", ascending=False).head(k)


best_model = min(results, key=lambda result: result["rmse"])["model_object"]
sample_user_id = choose_recommendation_user(ratings, best_model)

recommendations = recommend_top_k(best_model, sample_user_id, ratings, movies, k=TOP_K)
recommendations


# %% [markdown]
# ## Key Observations
#
# - The dataset is sparse because each user rates only a small fraction of all movies.
# - Popular movies receive many more interactions than most movies.
# - RMSE evaluates rating prediction, while MAP@10 evaluates ranking quality.
# - The baseline model is fast and interpretable.
# - Matrix factorization can learn deeper user-item patterns, but it needs more data and compute.

