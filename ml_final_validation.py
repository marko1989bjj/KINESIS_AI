from pathlib import Path

import numpy as np
import pandas as pd

from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


# Ucitavanje podataka
BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "data" / "processed" / "readiness_ml.csv"

df = pd.read_csv(DATA_PATH, parse_dates=["date"])

features = [
    "readiness",
    "fatigue",
    "stress",
    "sleep_quality",
    "sleep_duration",
    "daily_load",
    "load_7d"
]


# Podjela sportasa na trening i test
athletes = sorted(df["athlete_id"].unique())

rng = np.random.RandomState(42)
rng.shuffle(athletes)

train_athletes = set(athletes[:40])
test_athletes = set(athletes[40:])


# Vremenska podjela podataka
# Zadnji trening dan je 30.7. zbog predvidanja sljedeceg dana
cutoff = pd.Timestamp("2021-08-01")

train = df[
    df["athlete_id"].isin(train_athletes)
    & (df["date"] < cutoff - pd.Timedelta(days=1))
].copy()

test = df[
    df["athlete_id"].isin(test_athletes)
    & (df["date"] >= cutoff)
].copy()


# Provjera curenja podataka
assert set(train["athlete_id"]).isdisjoint(set(test["athlete_id"]))
assert train["date"].max() + pd.Timedelta(days=1) < test["date"].min()

print(f"Trening sportasa: {train['athlete_id'].nunique()}")
print(f"Test sportasa: {test['athlete_id'].nunique()}")
print(f"Trening primjera: {len(train)}")
print(f"Test primjera: {len(test)}")
print(f"Zadnji trening datum: {train['date'].max().date()}")
print(f"Prvi test datum: {test['date'].min().date()}")


# Priprema podataka za treniranje
X_train = train[features]
X_test = test[features]

y_train = train["readiness_next_day"]
y_test = test["readiness_next_day"]

delta_train = y_train - train["readiness"]


# Treniranje modela
model = HistGradientBoostingRegressor(
    max_iter=200,
    max_leaf_nodes=15,
    learning_rate=0.05,
    l2_regularization=1.0,
    random_state=42
)

model.fit(X_train, delta_train)


# Predvidanje spremnosti sljedeceg dana
predicted_delta = model.predict(X_test)

delta_predictions = test["readiness"].to_numpy() + predicted_delta
baseline_predictions = test["readiness"].to_numpy()


# Evaluacija modela
results = {
    "Baseline": baseline_predictions,
    "Delta": delta_predictions
}

for name, predictions in results.items():
    mae = mean_absolute_error(y_test, predictions)
    rmse = np.sqrt(mean_squared_error(y_test, predictions))
    r2 = r2_score(y_test, predictions)

    print(f"\n{name}")
    print(f"MAE: {mae:.4f}")
    print(f"RMSE: {rmse:.4f}")
    print(f"R2: {r2:.4f}")