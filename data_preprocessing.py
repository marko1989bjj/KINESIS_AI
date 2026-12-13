from pathlib import Path

import numpy as np
import pandas as pd


BASE_DIR = Path(__file__).resolve().parent

WELLNESS_DIR = BASE_DIR / "data" / "subjective" / "wellness"
TRAINING_DIR = BASE_DIR / "data" / "subjective" / "training-load"

files = {
    "readiness": WELLNESS_DIR / "readiness.csv",
    "fatigue": WELLNESS_DIR / "fatigue.csv",
    "stress": WELLNESS_DIR / "stress.csv",
    "sleep_quality": WELLNESS_DIR / "sleep_quality.csv",
    "sleep_duration": WELLNESS_DIR / "sleep_duration.csv",
    "daily_load": TRAINING_DIR / "daily_load.csv"
}


# Ucitavanje podataka
datasets = {}

for name, path in files.items():
    if not path.is_file():
        raise FileNotFoundError(f"Datoteka nije pronadena: {path}")

    df = pd.read_csv(path)
    df = df.rename(columns={df.columns[0]: "date"})
    df["date"] = pd.to_datetime(df["date"], format="%d.%m.%Y")

    datasets[name] = df

    print(f"{name}: {len(df)} datuma, {len(df.columns) - 1} sportasa")


# Spajanje podataka prema datumu i sportasu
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

print(f"\nBroj spojenih zapisa: {len(merged_data)}")
print("\nNedostajuce vrijednosti:")
print(merged_data.isna().sum())


# Ciljna varijabla - spremnost sljedeceg dana
tomorrow = merged_data[["date", "athlete_id", "readiness"]].copy()

tomorrow["date"] = tomorrow["date"] - pd.Timedelta(days=1)
tomorrow = tomorrow.rename(columns={"readiness": "readiness_next_day"})

merged_data = merged_data.merge(
    tomorrow,
    on=["date", "athlete_id"],
    how="left",
    validate="one_to_one"
)


# Opterecenje danasnjeg i prethodnih sest dana
merged_data = merged_data.sort_values(
    ["athlete_id", "date"]
).reset_index(drop=True)

rolling_load = (
    merged_data.groupby("athlete_id")
    .rolling("7D", on="date")["daily_load"]
    .sum()
    .reset_index(level=0, drop=True)
)

merged_data["load_7d"] = rolling_load.to_numpy()


# Neovisna provjera sedmodnevnog opterecenja
expected_load = np.empty(len(merged_data), dtype=float)

for athlete_id, group in merged_data.groupby("athlete_id", sort=False):
    dates = group["date"].to_numpy(dtype="datetime64[ns]")
    loads = group["daily_load"].to_numpy(dtype=float)

    for i in range(len(group)):
        start_date = dates[i] - np.timedelta64(6, "D")
        mask = (dates >= start_date) & (dates <= dates[i])

        expected_load[group.index[i]] = loads[mask].sum()

differences = np.abs(merged_data["load_7d"].to_numpy() - expected_load)
invalid_count = int((differences > 0.000001).sum())

print(f"\nProvjereno zapisa: {len(merged_data)}")
print(f"Neispravnih izracuna: {invalid_count}")

if invalid_count > 0:
    raise ValueError("Pogreska u izracunu load_7d!")


# Provjera prvog dana svakog sportasa
first_days = merged_data.groupby("athlete_id").head(1).copy()

first_days["difference"] = (
    first_days["load_7d"] - first_days["daily_load"]
).abs()

invalid_first_days = int((first_days["difference"] > 0.000001).sum())

if invalid_first_days > 0:
    raise ValueError("Pogreska na granici izmedu sportasa!")


# Odabir ulaznih znacajki
features = [
    "readiness",
    "fatigue",
    "stress",
    "sleep_quality",
    "sleep_duration",
    "daily_load",
    "load_7d"
]

ml_data = merged_data.dropna(subset=["readiness_next_day"]).copy()
ml_complete = ml_data.dropna(subset=features).copy()

print(f"\nZapisi s poznatim ciljem: {len(ml_data)}")
print(f"Potpuni ML primjeri: {len(ml_complete)}")
print(f"Broj sportasa: {ml_complete['athlete_id'].nunique()}")

print("\nStatistika ciljne varijable:")
print(ml_complete["readiness_next_day"].describe())


# Spremanje obradenih podataka
output_dir = BASE_DIR / "data" / "processed"
output_dir.mkdir(parents=True, exist_ok=True)

output_path = output_dir / "readiness_ml.csv"

ml_complete.to_csv(output_path, index=False)

print(f"\nPodaci spremljeni: {output_path}")
print(f"Broj redaka: {len(ml_complete)}")
print(f"Broj stupaca: {len(ml_complete.columns)}")