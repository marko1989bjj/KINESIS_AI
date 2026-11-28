
from physiology import (
    heart_rate_reserve,
    exercise_intensity,
    target_heart_rate,
    heart_rate_recovery,
)

from knowledge_base import (
    load_exercise_intensity,
    load_cpet,
    load_training_recommendations,
    load_heart_rate_recovery,
    load_hiit_training,
    classify_intensity,
)

from scientific_analysis import (
    prepare_scientific_context,
    prepare_goal_instructions,
    prepare_final_prompt,
    prepare_system_message,
    prepare_athlete_data,
    prepare_safe_ai_response,
)

from ml_prediction import train_model, predict_readiness
from ai_engine import generate_ai_response
from hiit_protocols import get_hiit_protocols, display_hiit_protocols

# --------------------------------------------------
# PHYSIOLOGICAL CALCULATIONS
# --------------------------------------------------

def calculate_physiology(
    hr_max, hr_rest, hr_exercise, hr_end, hr_after_60s
):
    return {
        "hrr": heart_rate_reserve(hr_max, hr_rest),
        "intensity": exercise_intensity(
            hr_exercise, hr_max, hr_rest
        ),
        "target_hr": target_heart_rate(
            hr_max, hr_rest, 70
        ),
        "hrr1": heart_rate_recovery(
            hr_end, hr_after_60s
        ),
    }


# --------------------------------------------------
# TRAINING LOAD CALCULATIONS
# --------------------------------------------------

def calculate_training_load(duration, rpe, previous_loads):
    daily_load = duration * rpe
    load_7d = sum(previous_loads) + daily_load

    return {
        "daily_load": daily_load,
        "load_7d": load_7d,
    }


# --------------------------------------------------
# MACHINE LEARNING READINESS PREDICTION
# --------------------------------------------------

def calculate_readiness(athlete_data):
    model = train_model()

    prediction = predict_readiness(
        model, athlete_data
    )

    return prediction


# --------------------------------------------------
# SCIENTIFIC INTENSITY CLASSIFICATION
# --------------------------------------------------

def calculate_classification(intensity):
    return classify_intensity(intensity)


# --------------------------------------------------
# COMPLETE ATHLETE ANALYSIS
# --------------------------------------------------

def analyze_athlete(data):
    physiology = calculate_physiology(
        data["hr_max"],
        data["hr_rest"],
        data["hr_exercise"],
        data["hr_end"],
        data["hr_after_60s"],
    )

    training = calculate_training_load(
        data["duration"],
        data["rpe"],
        data["previous_loads"],
    )

    classification = calculate_classification(
        physiology["intensity"]
    )

    ml_data = {
        "readiness": data["readiness"],
        "fatigue": data["fatigue"],
        "stress": data["stress"],
        "sleep_quality": data["sleep_quality"],
        "sleep_duration": data["sleep_duration"],
        "daily_load": training["daily_load"],
        "load_7d": training["load_7d"],
    }

    prediction = calculate_readiness(ml_data)

    hiit_protocols = []

    if data["training_goal"] == "Improve high-intensity performance":
        hiit_knowledge = load_hiit_training()

        hiit_protocols = get_hiit_protocols(
            hiit_knowledge,
            data["training_experience"],
        )

    return {
        "physiology": physiology,
        "training": training,
        "classification": classification,
        "predicted_readiness": prediction,
        "hiit_protocols": hiit_protocols,
    }


# --------------------------------------------------
# LOAD SCIENTIFIC KNOWLEDGE
# --------------------------------------------------

def load_scientific_knowledge():
    return {
        "exercise_intensity": load_exercise_intensity(),
        "cpet": load_cpet(),
        "training_recommendations": load_training_recommendations(),
        "heart_rate_recovery": load_heart_rate_recovery(),
        "hiit": load_hiit_training(),
    }


# --------------------------------------------------
# GENERATE SCIENTIFIC AI ANALYSIS
# --------------------------------------------------

def generate_scientific_analysis(
    knowledge,
    data,
    results,
):
    context = prepare_scientific_context(
        knowledge["exercise_intensity"],
        knowledge["cpet"],
        knowledge["training_recommendations"],
        knowledge["heart_rate_recovery"],
    )

    athlete_data = prepare_athlete_data(
        data,
        results,
    )

    goal_instructions = prepare_goal_instructions(
        data["training_goal"]
    )

    prompt = prepare_final_prompt(
        context,
        athlete_data,
        goal_instructions,
    )

    system_message = prepare_system_message()

    response, last_chunk = generate_ai_response(prompt, system_message)

    safe_response = prepare_safe_ai_response(
        response,
        data["training_goal"],
        data["training_experience"],
        athlete_data=data,
    )

    return safe_response, last_chunk


# --------------------------------------------------
# TEST APPLICATION
# --------------------------------------------------

if __name__ == "__main__":

    # Physiological calculations
    results = calculate_physiology(
        190, 55, 155, 160, 135
    )
    print(results)

    # Scientific classification
    classification = calculate_classification(
        results["intensity"]
    )
    print(classification)

    # Training load calculations
    training_results = calculate_training_load(
        60, 8, [500, 400, 350, 250, 100, 150]
    )
    print(training_results)

    # ML athlete data
    athlete_data = {
        "readiness": 7,
        "fatigue": 2,
        "stress": 3,
        "sleep_quality": 4,
        "sleep_duration": 8,
        "daily_load": training_results["daily_load"],
        "load_7d": training_results["load_7d"],
    }

    # ML prediction
    prediction = calculate_readiness(athlete_data)

    print(
        "Predicted next-day readiness:",
        round(prediction, 2)
    )

    # Complete athlete test data
    test_data = {
        "hr_max": 190,
        "hr_rest": 55,
        "hr_exercise": 155,
        "hr_end": 160,
        "hr_after_60s": 135,
        "duration": 60,
        "rpe": 8,
        "previous_loads": [
            500, 400, 350, 250, 100, 150
        ],
        "readiness": 7,
        "fatigue": 2,
        "stress": 3,
        "sleep_quality": 4,
        "sleep_duration": 8,
        "training_goal": "Improve high-intensity performance",
        "training_category": "Recreational exerciser",
        "training_experience": "Intermediate",
    }

    print("\nCOMPLETE ATHLETE ANALYSIS")
    print("-" * 45)

    analysis = analyze_athlete(test_data)
    print("HIIT protocols returned:", len(analysis["hiit_protocols"]))

    for key, value in analysis.items():
        print(f"{key}: {value}")

    # Scientific knowledge test
    knowledge = load_scientific_knowledge()

    if test_data["training_goal"] == "Improve high-intensity performance":
        protocols = get_hiit_protocols(
            knowledge["hiit"],
            test_data["training_experience"],
        )
        display_hiit_protocols(protocols)

    print("\nSCIENTIFIC KNOWLEDGE TEST")
    print("-" * 45)

    for name in knowledge:
        print(name, "loaded successfully")



    print("\nKINESIS AI - INTEGRATION TEST")
    print("-" * 45)

    ai_response, last_chunk = generate_scientific_analysis(
        knowledge,
        test_data,
        analysis,
    )

    print(ai_response)

    if last_chunk is not None:
        print("\nGeneration completed:", last_chunk.done)


