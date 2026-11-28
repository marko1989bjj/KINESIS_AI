
from pathlib import Path

import numpy as np
import pandas as pd

from sklearn.ensemble import (
    RandomForestRegressor,
    ExtraTreesRegressor,
    HistGradientBoostingRegressor
)
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import GroupKFold
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)


# ================================================
# 1. UCITAVANJE PODATAKA
# ================================================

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
print(f"Broj sportasa: {groups.nunique()}")
print(f"Broj znacajki: {len(features)}")


# ================================================
# 2. DEFINICIJA MODELA
# ================================================

def create_models():
    return {
        "Random Forest": RandomForestRegressor(
            n_estimators=200,
            max_depth=10,
            min_samples_leaf=5,
            random_state=42,
            n_jobs=-1
        ),

        "Extra Trees": ExtraTreesRegressor(
            n_estimators=200,
            max_depth=10,
            min_samples_leaf=5,
            random_state=42,
            n_jobs=-1
        ),

        "HistGradientBoosting": HistGradientBoostingRegressor(
            max_iter=200,
            max_leaf_nodes=15,
            learning_rate=0.05,
            l2_regularization=1.0,
            random_state=42
        ),

        "Ridge Regression": make_pipeline(
            StandardScaler(),
            Ridge(alpha=10.0)
        )
    }


# ================================================
# 3. GROUP KFOLD VALIDACIJA
# ================================================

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

    print(f"\n--- FOLD {fold} ---")
    print(f"Trening sportasa: {len(train_athletes)}")
    print(f"Test sportasa: {len(test_athletes)}")

    # Baseline: sutra = danas
    predictions = {
        "Baseline": X_test["readiness"].to_numpy()
    }

    # Novi model za svaku podjelu
    for name, model in create_models().items():
        model.fit(X_train, y_train)
        predictions[name] = model.predict(X_test)

    for name, y_pred in predictions.items():

        mae = mean_absolute_error(y_test, y_pred)
        rmse = np.sqrt(
            mean_squared_error(y_test, y_pred)
        )
        r2 = r2_score(y_test, y_pred)

        results.append({
            "Fold": fold,
            "Model": name,
            "MAE": mae,
            "RMSE": rmse,
            "R2": r2
        })

        print(
            f"{name:22s} "
            f"MAE: {mae:.4f} | "
            f"RMSE: {rmse:.4f} | "
            f"R2: {r2:.4f}"
        )


# ================================================
# 4. REZULTATI SVIH PODJELA
# ================================================

results_df = pd.DataFrame(results)

summary = results_df.groupby("Model")[
    ["MAE", "RMSE", "R2"]
].agg(["mean", "std"])

print("\n--- PROSJECNI REZULTATI ---")
print(summary.round(4).to_string())


# ================================================
# 5. RANGIRANJE MODELA
# ================================================

ranking = (
    results_df
    .groupby("Model")[["MAE", "RMSE", "R2"]]
    .mean()
    .sort_values("MAE")
)

print("\n--- RANGIRANJE PREMA MAE ---")
print(ranking.round(4).to_string())


# ================================================
# 6. POBJEDE NAD BASELINE MODELOM
# ================================================

mae_table = results_df.pivot(
    index="Fold",
    columns="Model",
    values="MAE"
)

print("\n--- POBJEDE NAD BASELINE ---")

for name in create_models():
    wins = (
        mae_table[name] < mae_table["Baseline"]
    ).sum()

    print(f"{name}: {wins}/5 podjela")


# ================================================
# 7. SPREMANJE REZULTATA
# ================================================

output_dir = BASE_DIR / "data" / "processed"
output_dir.mkdir(parents=True, exist_ok=True)

results_path = output_dir / "model_comparison_results.csv"

results_df.to_csv(results_path, index=False)

print("\n--- SPREMANJE ---")
print(f"Rezultati spremljeni: {results_path}")

print("\nUsporedba modela zavrsena.")
