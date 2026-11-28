
import json
from pathlib import Path


# Knowledge base directory
KNOWLEDGE_DIR = Path(__file__).resolve().parent / "knowledge"


# Load JSON knowledge files
def load_knowledge(filename):
    file_path = KNOWLEDGE_DIR / filename

    with open(file_path, "r", encoding="utf-8") as file:
        return json.load(file)


# Load exercise intensity classifications
def load_exercise_intensity():
    return load_knowledge("exercise_intensity.json")


# Load CPET scientific knowledge
def load_cpet():
    return load_knowledge("cpet.json")


# Load scientific training recommendations
def load_training_recommendations():
    return load_knowledge("training_recommendations.json")


def load_heart_rate_recovery():
    return load_knowledge("heart_rate_recovery.json")


def load_hiit_training():
    return load_knowledge("hiit_training.json")


# Classify exercise intensity using scientific guidelines
def classify_intensity(hrr_percentage):

    if not 0 <= hrr_percentage <= 100:
        raise ValueError(
            "HRR percentage must be between 0 and 100."
        )

    data = load_exercise_intensity()
    classifications = data["classifications"]

    results = {"HRR_percentage": hrr_percentage}

    for guideline, categories in classifications.items():
        for category in categories:

            minimum = category["min"]
            maximum = category["max"]

            # Include 100% HRR in the final category
            if minimum <= hrr_percentage < maximum or (
                hrr_percentage == 100 and maximum == 100
            ):
                results[guideline] = category["name"]
                break

    return results


# Run only when this file is executed directly
if __name__ == "__main__":

    print("KINESIS AI - Scientific Knowledge Base")
    print("--------------------------------------")

    exercise = load_exercise_intensity()
    cpet = load_cpet()
    training = load_training_recommendations()

    print("\nLOADED KNOWLEDGE")
    print("-" * 45)
    print("Loaded:", exercise["topic"])
    print("Loaded:", cpet["topic"])
    print("Loaded:", training["topic"])

    print("\nINTENSITY CLASSIFICATION")
    print("-" * 45)
    print(classify_intensity(74.1))

    print("\nCPET PARAMETERS")
    print("-" * 45)

    for parameter, details in cpet["parameters"].items():
        print(f"{parameter}: {details['definition']}")
