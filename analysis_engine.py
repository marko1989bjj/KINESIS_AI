from physiology import (
    heart_rate_reserve,
    exercise_intensity,
    target_heart_rate,
    heart_rate_recovery
)

from knowledge_base import (
    load_exercise_intensity,
    load_cpet,
    load_training_recommendations,
    load_heart_rate_recovery,
    load_hiit_training,
    classify_intensity
)

from scientific_analysis import (
    prepare_scientific_context,
    prepare_goal_instructions,
    prepare_final_prompt,
    prepare_system_message,
    prepare_athlete_data,
    prepare_safe_ai_response
)

from ml_prediction import train_model, predict_readiness
from ai_engine import generate_ai_response
from hiit_protocols import get_hiit_protocols, display_hiit_protocols


# Fizioloski izracuni
def calculate_physiology(hr_max, hr_rest, hr_exercise, hr_end, hr_after_60s):
    hrr = heart_rate_reserve(hr_max, hr_rest)
    intensity = exercise_intensity(hr_exercise, hr_max, hr_rest)
    target_hr = target_heart_rate(hr_max, hr_rest, 70)
    hrr1 = heart_rate_recovery(hr_end, hr_after_60s)

    return {
        "hrr": hrr,
        "intensity": intensity,
        "target_hr": target_hr,
        "hrr1": hrr1
    }


# Izracun opterecenja treninga
def calculate_training_load(duration, rpe, previous_loads):
    daily_load = duration * rpe
    load_7d = sum(previous_loads) + daily_load

    return {
        "daily_load": daily_load,
        "load_7d": load_7d
    }


# ML predikcija spremnosti
def calculate_readiness(athlete_data):
    model = train_model()
    prediction = predict_readiness(model, athlete_data)

    return prediction


# Klasifikacija intenziteta
def calculate_classification(intensity):
    return classify_intensity(intensity)


# Cjelovita analiza sportasa
def analyze_athlete(data):
    physiology = calculate_physiology(
        data["hr_max"],
        data["hr_rest"],
        data["hr_exercise"],
        data["hr_end"],
        data["hr_after_60s"]
    )

    training = calculate_training_load(
        data["duration"],
        data["rpe"],
        data["previous_loads"]
    )

    classification = calculate_classification(physiology["intensity"])

    ml_data = {
        "readiness": data["readiness"],
        "fatigue": data["fatigue"],
        "stress": data["stress"],
        "sleep_quality": data["sleep_quality"],
        "sleep_duration": data["sleep_duration"],
        "daily_load": training["daily_load"],
        "load_7d": training["load_7d"]
    }

    prediction = calculate_readiness(ml_data)

    hiit_protocols = []

    if data["training_goal"] == "Improve high-intensity performance":
        hiit_knowledge = load_hiit_training()

        hiit_protocols = get_hiit_protocols(
            hiit_knowledge,
            data["training_experience"]
        )

    return {
        "physiology": physiology,
        "training": training,
        "classification": classification,
        "predicted_readiness": prediction,
        "hiit_protocols": hiit_protocols
    }


# Ucitavanje znanstvene literature
def load_scientific_knowledge():
    return {
        "exercise_intensity": load_exercise_intensity(),
        "cpet": load_cpet(),
        "training_recommendations": load_training_recommendations(),
        "heart_rate_recovery": load_heart_rate_recovery(),
        "hiit": load_hiit_training()
    }


# Generiranje znanstvene AI analize
def generate_scientific_analysis(knowledge, data, results):
    context = prepare_scientific_context(
        knowledge["exercise_intensity"],
        knowledge["cpet"],
        knowledge["training_recommendations"],
        knowledge["heart_rate_recovery"]
    )

    athlete_data = prepare_athlete_data(data, results)
    goal_instructions = prepare_goal_instructions(data["training_goal"])

    prompt = prepare_final_prompt(
        context,
        athlete_data,
        goal_instructions
    )

    system_message = prepare_system_message()

    response, last_chunk = generate_ai_response(prompt, system_message)

    safe_response = prepare_safe_ai_response(
        response,
        data["training_goal"],
        data["training_experience"],
        athlete_data=data
    )

    return safe_response, last_chunk


# Integracijski test
if __name__ == "__main__":
    test_data = {
        "hr_max": 190,
        "hr_rest": 55,
        "hr_exercise": 155,
        "hr_end": 160,
        "hr_after_60s": 135,
        "duration": 60,
        "rpe": 8,
        "previous_loads": [500, 400, 350, 250, 100, 150],
        "readiness": 7,
        "fatigue": 2,
        "stress": 3,
        "sleep_quality": 4,
        "sleep_duration": 8,
        "training_goal": "Improve high-intensity performance",
        "training_category": "Recreational exerciser",
        "training_experience": "Intermediate"
    }

    results = analyze_athlete(test_data)

    print("REZULTATI ANALIZE")

    for key, value in results.items():
        print(key, ":", value)

    knowledge = load_scientific_knowledge()

    print("\nZNANSTVENA LITERATURA")

    for name in knowledge:
        print(name, "- ucitano")

    if test_data["training_goal"] == "Improve high-intensity performance":
        display_hiit_protocols(results["hiit_protocols"])

    print("\nKINESIS AI ANALIZA")

    ai_response, last_chunk = generate_scientific_analysis(
        knowledge,
        test_data,
        results
    )

    print(ai_response)

    if last_chunk is not None:
        print("\nGeneration completed:", last_chunk.done)