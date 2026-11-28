
from pathlib import Path

import numpy as np
import pandas as pd


# ============================================================
# 1. PUTANJE I ULAZNE DATOTEKE
# ============================================================

BASE_DIR = Path(__file__).resolve().parent

WELLNESS_DIR = BASE_DIR / "data" / "subjective" / "wellness"
TRAINING_DIR = BASE_DIR / "data" / "subjective" / "training-load"

files = {
    "readiness": WELLNESS_DIR / "readiness.csv",
    "fatigue": WELLNESS_DIR / "fatigue.csv",
    "stress": WELLNESS_DIR / "stress.csv",
    "sleep_quality": WELLNESS_DIR / "sleep_quality.csv",
    "sleep_duration": WELLNESS_DIR / "sleep_duration.csv",
    "daily_load": TRAINING_DIR / "daily_load.csv",
}


# ============================================================
# 2. UCITAVANJE PODATAKA
# ============================================================

datasets = {}

for name, path in files.items():

    if not path.is_file():
        raise FileNotFoundError(
            f"Datoteka nije pronadena: {path}"
        )

    df = pd.read_csv(path)

    df = df.rename(
        columns={df.columns[0]: "date"}
    )

    df["date"] = pd.to_datetime(
        df["date"],
        format="%d.%m.%Y",
        errors="raise"
    )

    datasets[name] = df

    print(f"\n{name}")
    print(f"  Broj datuma: {len(df)}")
    print(f"  Broj sportasa: {len(df.columns) - 1}")
    print(
        "  Broj dostupnih vrijednosti: "
        f"{df.iloc[:, 1:].count().sum()}"
    )

print("\nSve datoteke uspjesno su ucitane.")


# ============================================================
# 3. SPAJANJE PODATAKA
# ============================================================

merged_data = None

for name, df in datasets.items():

    long_df = df.melt(
        id_vars="date",
        var_name="athlete_id",
        value_name=name
    )

    if merged_data is None:
        merged_data = long_df

    else:
        merged_data = merged_data.merge(
            long_df,
            on=["date", "athlete_id"],
            how="inner",
            validate="one_to_one"
        )

merged_data = merged_data.sort_values(
    ["athlete_id", "date"]
).reset_index(drop=True)

print("\n--- SPOJENI PODACI ---")
print(f"Broj redaka: {len(merged_data)}")
print(
    "Broj sportasa: "
    f"{merged_data['athlete_id'].nunique()}"
)
print(f"Broj stupaca: {len(merged_data.columns)}")

print("\nNedostajuce vrijednosti:")
print(merged_data.isna().sum())


# ============================================================
# 4. CILJNA VARIJABLA - READINESS SLJEDECEG DANA
# ============================================================

tomorrow = merged_data[
    ["date", "athlete_id", "readiness"]
].copy()

tomorrow["date"] = (
    tomorrow["date"] - pd.Timedelta(days=1)
)

tomorrow = tomorrow.rename(
    columns={
        "readiness": "readiness_next_day"
    }
)

merged_data = merged_data.merge(
    tomorrow,
    on=["date", "athlete_id"],
    how="left",
    validate="one_to_one"
)

ml_data = merged_data.dropna(
    subset=["readiness_next_day"]
).copy()

print("\n--- CILJNA VARIJABLA ---")
print(f"Ukupno redaka: {len(merged_data)}")
print(
    "Redaka s poznatom sutrasnjom spremnosti: "
    f"{len(ml_data)}"
)
print(
    "Broj sportasa: "
    f"{ml_data['athlete_id'].nunique()}"
)


# ============================================================
# 5. SEDMODNEVNO TRENAZNO OPTERECENJE
# ============================================================

merged_data = merged_data.sort_values(
    ["athlete_id", "date"]
).reset_index(drop=True)

# Ukljucuje danasnji i prethodnih 6 kalendarskih dana.

rolling_load = (
    merged_data
    .groupby("athlete_id")
    .rolling("7D", on="date")["daily_load"]
    .sum()
    .reset_index(level=0, drop=True)
)

merged_data["load_7d"] = rolling_load.to_numpy()


# ============================================================
# 6. AUTOMATSKA PROVJERA LOAD_7D
# ============================================================

print("\n--- AUTOMATSKA PROVJERA LOAD_7D ---")

# Neovisno izracunavanje:
# Za svakog sportasa zbrajamo opterecenja u
# posljednjih 7 kalendarskih dana bez rolling().

expected_load = np.empty(len(merged_data), dtype=float)

for athlete_id, group in merged_data.groupby(
    "athlete_id",
    sort=False
):

    dates = group["date"].to_numpy(
        dtype="datetime64[ns]"
    )

    loads = group["daily_load"].to_numpy(
        dtype=float
    )

    # Prethodni dani izvan prozora od 7 dana
    # ne smiju biti ukljuceni.
    for i in range(len(group)):

        start_date = (
            dates[i] - np.timedelta64(6, "D")
        )

        mask = (
            (dates >= start_date)
            & (dates <= dates[i])
        )

        expected_load[group.index[i]] = (
            loads[mask].sum()
        )

differences = np.abs(
    merged_data["load_7d"].to_numpy()
    - expected_load
)

invalid_count = int(
    (differences > 0.000001).sum()
)

print(f"Provjereno redaka: {len(merged_data)}")
print(
    f"Najveca razlika: {differences.max():.6f}"
)
print(f"Neispravnih redaka: {invalid_count}")

if invalid_count > 0:
    raise ValueError(
        "Pogreska u izracunu load_7d!"
    )


# ============================================================
# 7. PROVJERA GRANICA IZMEDU SPORTASA
# ============================================================

first_days = (
    merged_data
    .groupby("athlete_id")
    .head(1)
    .copy()
)

first_days["difference"] = (
    first_days["load_7d"]
    - first_days["daily_load"]
).abs()

invalid_first_days = int(
    (first_days["difference"] > 0.000001).sum()
)

print("\n--- PROVJERA GRANICA SPORTASA ---")
print(f"Broj sportasa: {len(first_days)}")
print(
    f"Neispravnih prvih dana: {invalid_first_days}"
)
print(
    "Najveca razlika: "
    f"{first_days['difference'].max():.6f}"
)

if invalid_first_days > 0:
    raise ValueError(
        "Pogreska na granici izmedu sportasa!"
    )


# ============================================================
# 8. DODAVANJE LOAD_7D U ML PODATKE
# ============================================================

ml_data = ml_data.merge(
    merged_data[
        ["date", "athlete_id", "load_7d"]
    ],
    on=["date", "athlete_id"],
    how="left",
    validate="one_to_one"
)


# ============================================================
# 9. ODABIR ZNACAJKI
# ============================================================

features = [
    "readiness",
    "fatigue",
    "stress",
    "sleep_quality",
    "sleep_duration",
    "daily_load",
    "load_7d"
]

ml_complete = ml_data.dropna(
    subset=features
).copy()

print("\n--- PROVJERA ML PODATAKA ---")
print(f"Poznat cilj: {len(ml_data)}")
print(f"Potpuni primjeri: {len(ml_complete)}")
print(
    "Broj sportasa: "
    f"{ml_complete['athlete_id'].nunique()}"
)

print("\nStatistika ciljne varijable:")
print(
    ml_complete["readiness_next_day"].describe()
)


# ============================================================
# 10. SPREMANJE PODATAKA
# ============================================================

output_dir = BASE_DIR / "data" / "processed"
output_dir.mkdir(
    parents=True,
    exist_ok=True
)

output_path = (
    output_dir / "readiness_ml.csv"
)

ml_complete.to_csv(
    output_path,
    index=False
)

print("\n--- SPREMANJE PODATAKA ---")
print(f"Datoteka: {output_path}")
print(f"Broj redaka: {len(ml_complete)}")
print(
    f"Broj stupaca: {len(ml_complete.columns)}"
)
print("Podaci su uspjesno spremljeni.")

print("\nKINESIS AI - PREPROCESSING COMPLETED")
