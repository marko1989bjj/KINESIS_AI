
from pathlib import Path
from functools import lru_cache

import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor


BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "data" / "processed" / "readiness_ml.csv"

FEATURES = [
    "readiness",
    "fatigue",
    "stress",
    "sleep_quality",
    "sleep_duration",
    "daily_load",
    "load_7d",
]


# --------------------------------------------------
# MODEL TRAINING
# --------------------------------------------------

@lru_cache(maxsize=1)
def train_model():

    df = pd.read_csv(
        DATA_PATH,
        parse_dates=["date"]
    )

    # Training period identical to final validation.
    # The application uses all available athletes
    # within this training period.

    cutoff = pd.Timestamp("2021-08-01")

    train = df[
        df["date"] < cutoff - pd.Timedelta(days=1)
    ].copy()

    X_train = train[FEATURES]

    delta_train = (
        train["readiness_next_day"]
        - train["readiness"]
    )

    model = HistGradientBoostingRegressor(
        max_iter=200,
        max_leaf_nodes=15,
        learning_rate=0.05,
        l2_regularization=1.0,
        random_state=42,
    )

    model.fit(X_train, delta_train)

    return model


# --------------------------------------------------
# NEXT-DAY READINESS PREDICTION
# --------------------------------------------------

def predict_readiness(model, athlete_data):

    X = pd.DataFrame(
        [athlete_data],
        columns=FEATURES
    )

    predicted_delta = model.predict(X)[0]

    predicted_readiness = (
        athlete_data["readiness"]
        + predicted_delta
    )

    # Readiness scale: 1–10
    predicted_readiness = max(
        1.0,
        min(10.0, predicted_readiness)
    )

    return float(predicted_readiness)


# --------------------------------------------------
# STANDALONE TEST
# --------------------------------------------------

if __name__ == "__main__":

    model = train_model()

    athlete = {
        "readiness": 7,
        "fatigue": 4,
        "stress": 3,
        "sleep_quality": 4,
        "sleep_duration": 8,
        "daily_load": 480,
        "load_7d": 2800,
    }

    prediction = predict_readiness(
        model,
        athlete
    )

    print("\n--- KINESIS AI: ML PREDICTION ---")
    print(f"Current readiness: {athlete['readiness']}")
    print(f"Predicted next-day readiness: {prediction:.2f}")

    print("\nModel cache:")
    train_model()
    print(train_model.cache_info())

    print("\nML prediction completed.")
