
from pathlib import Path

import numpy as np
import pandas as pd

from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import GroupKFold
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)


# ==================================================
# 1. UCITAVANJE PODATAKA
# ==================================================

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

target = "readiness_next_day"

X = df[features]
y = df[target]
groups = df["athlete_id"]

print("\n--- PODACI ---")
print(f"Ukupno primjera: {len(df)}")
print(f"Ukupno sportasa: {groups.nunique()}")


# ==================================================
# 2. GROUP KFOLD VALIDACIJA
# ==================================================

cv = GroupKFold(n_splits=5)

results = []

for fold, (train_idx, test_idx) in enumerate(
    cv.split(X, y, groups),
    start=1
):
    X_train = X.iloc[train_idx]
    X_test = X.iloc[test_idx]

    y_train = y.iloc[train_idx]
    y_test = y.iloc[test_idx]

    train_athletes = set(groups.iloc[train_idx])
    test_athletes = set(groups.iloc[test_idx])

    assert train_athletes.isdisjoint(test_athletes)

    # Baseline: sutrasnja spremnost = danasnja
    baseline_predictions = X_test["readiness"].to_numpy()

    baseline_mae = mean_absolute_error(
        y_test,
        baseline_predictions
    )

    baseline_rmse = np.sqrt(
        mean_squared_error(y_test, baseline_predictions)
    )

    baseline_r2 = r2_score(
        y_test,
        baseline_predictions
    )

    # Random Forest
    model = RandomForestRegressor(
        n_estimators=200,
        max_depth=10,
        min_samples_leaf=5,
        random_state=42,
        n_jobs=-1
    )

    model.fit(X_train, y_train)

    predictions = model.predict(X_test)

    model_mae = mean_absolute_error(
        y_test,
        predictions
    )

    model_rmse = np.sqrt(
        mean_squared_error(y_test, predictions)
    )

    model_r2 = r2_score(
        y_test,
        predictions
    )

    improvement = (
        (baseline_mae - model_mae) / baseline_mae
    ) * 100

    results.append({
        "Fold": fold,
        "Sportasi": len(test_athletes),
        "Test primjeri": len(test_idx),
        "Baseline MAE": baseline_mae,
        "RF MAE": model_mae,
        "Baseline RMSE": baseline_rmse,
        "RF RMSE": model_rmse,
        "Baseline R2": baseline_r2,
        "RF R2": model_r2,
        "Poboljsanje %": improvement
    })

    print(f"\n--- FOLD {fold} ---")
    print(f"Test sportasa: {len(test_athletes)}")
    print(f"Test primjera: {len(test_idx)}")
    print(f"Baseline MAE: {baseline_mae:.4f}")
    print(f"Random Forest MAE: {model_mae:.4f}")
    print(f"Random Forest R2: {model_r2:.4f}")
    print(f"Poboljsanje: {improvement:.2f} %")


# ==================================================
# 3. UKUPNI REZULTATI
# ==================================================

results_df = pd.DataFrame(results)

print("\n--- REZULTATI SVIH 5 PODJELA ---")
print(results_df.round(4).to_string(index=False))

metrics = [
    "Baseline MAE",
    "RF MAE",
    "Baseline RMSE",
    "RF RMSE",
    "Baseline R2",
    "RF R2",
    "Poboljsanje %"
]

print("\n--- PROSJECNI REZULTATI ---")
print(results_df[metrics].mean().round(4).to_string())

print("\n--- STANDARDNA DEVIJACIJA ---")
print(results_df[metrics].std().round(4).to_string())


# ==================================================
# 4. PROVJERA STABILNOSTI
# ==================================================

wins = (
    results_df["RF MAE"] <
    results_df["Baseline MAE"]
).sum()

print("\n--- ZAKLJUCAK ---")
print(f"Random Forest bolji od baseline: {wins}/5 podjela")

if wins == 5:
    print("Random Forest ima manju MAE pogresku u svih 5 podjela.")
elif wins >= 3:
    print("Random Forest ima manju MAE pogresku u vecini podjela.")
else:
    print("Random Forest nema stabilnu prednost nad baseline modelom.")

print("\nUnakrsna validacija zavrsena.")
