import json
from pathlib import Path


KNOWLEDGE_DIR = Path(__file__).resolve().parent / "knowledge"


def load_knowledge(filename):
    file_path = KNOWLEDGE_DIR / filename

    with open(file_path, "r", encoding="utf-8") as file:
        return json.load(file)


def load_exercise_intensity():
    return load_knowledge("exercise_intensity.json")


def load_cpet():
    return load_knowledge("cpet.json")


def load_training_recommendations():
    return load_knowledge("training_recommendations.json")


def load_heart_rate_recovery():
    return load_knowledge("heart_rate_recovery.json")


def load_hiit_training():
    return load_knowledge("hiit_training.json")


def classify_intensity(hrr_percentage):
    if not 0 <= hrr_percentage <= 100:
        raise ValueError("Invalid HRR percentage.")

    data = load_exercise_intensity()
    classifications = data["classifications"]

    results = {"HRR_percentage": hrr_percentage}

    for guideline, categories in classifications.items():
        for category in categories:
            minimum = category["min"]
            maximum = category["max"]

            if minimum <= hrr_percentage < maximum:
                results[guideline] = category["name"]
                break

            elif hrr_percentage == 100 and maximum == 100:
                results[guideline] = category["name"]
                break

    return results