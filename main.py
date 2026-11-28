
import json

from ollama import chat

from ml_prediction import train_model, predict_readiness

from physiology import (
    heart_rate_reserve,
    exercise_intensity,
    target_heart_rate,
    heart_rate_recovery,
)

from knowledge_base import (
    load_exercise_intensity,
    load_cpet,
    classify_intensity,
    load_training_recommendations,
    load_heart_rate_recovery,
    load_hiit_training,
)


MODEL = "gemma3:12b"

HIIT_GOAL = "Improve high-intensity performance"


# --------------------------------------------------
# HELPER FUNCTIONS
# --------------------------------------------------


def select_option(title, options):
    print(f"\n{title}")
    print("-" * 45)

    for key, value in options.items():
        print(f"{key}. {value}")

    while True:
        choice = input("Select option: ").strip()

        if choice in options:
            return options[choice]

        print("Error: Invalid selection. Please try again.")



def validate_training_data(
    hr_max,
    hr_rest,
    hr_exercise,
    duration,
    rpe,
    hr_end,
    hr_after_60s,
):
    if duration <= 0:
        raise ValueError(
            "Training duration must be greater than zero."
        )

    if not 0 <= rpe <= 10:
        raise ValueError(
            "Session RPE must be between 0 and 10."
        )

    if hr_max <= 0 or hr_rest <= 0 or hr_exercise <= 0:
        raise ValueError(
            "Heart rate values must be greater than zero."
        )

    if hr_rest >= hr_max:
        raise ValueError(
            "Resting heart rate must be below maximum heart rate."
        )

    if not hr_rest <= hr_exercise <= hr_max:
        raise ValueError(
            "Average exercise heart rate must be between "
            "resting and maximum heart rate."
        )

    if not 0 < hr_end <= hr_max:
        raise ValueError(
            "Heart rate at exercise cessation must be "
            "between 1 and maximum heart rate."
        )

    if not 0 < hr_after_60s <= hr_max:
        raise ValueError(
            "Heart rate after 60 seconds must be "
            "between 1 and maximum heart rate."
        )

    if hr_after_60s > hr_end:
        raise ValueError(
            "Heart rate after 60 seconds exceeds "
            "heart rate at exercise cessation. "
            "Check the measurements."
        )


def get_hiit_protocols(hiit_data, training_experience):
    """
    Return literature examples only for users
    who are not classified as beginners.

    This is a demonstration rule, not medical
    clearance or confirmation of HIIT readiness.
    """

    if training_experience == "Beginner":
        return []

    return hiit_data.get("protocols", [])


def display_hiit_protocols(protocols):
    """
    Display exact protocol parameters from JSON.

    Gemma does not generate or modify these values.
    """

    print("\nLITERATURE-BASED HIIT PROTOCOLS")
    print("-" * 45)

    if not protocols:
        print(
            "No advanced HIIT protocol is presented "
            "for this beginner."
        )
        print(
            "Individual training history, exercise "
            "modality and tolerance require assessment."
        )
        return

    for index, protocol in enumerate(protocols, start=1):
        print(f"\nPROTOCOL {index}")
        print(f"Name: {protocol.get('name', 'N/A')}")
        print(
            f"Work duration: "
            f"{protocol.get('work_duration', 'N/A')}"
        )
        print(
            f"Work intensity: "
            f"{protocol.get('work_intensity', 'N/A')}"
        )
        print(
            f"Repetitions: "
            f"{protocol.get('repetitions', 'N/A')}"
        )
        print(
            f"Recovery: "
            f"{protocol.get('recovery', 'N/A')}"
        )
        print(
            f"Primary focus: "
            f"{protocol.get('primary_focus', 'N/A')}"
        )
        print(
            f"Source: "
            f"{protocol.get('source', 'N/A')}"
        )

    print(
        "\nThese are literature-based examples, "
        "not individualized exercise prescriptions."
    )
    print(
        "Training experience alone does not "
        "establish readiness for HIIT or SIT."
    )


def generate_ai_response(prompt, system_message):
    """
    Collect the full Ollama response before display.
    """

    stream = chat(
        model=MODEL,
        messages=[
            {
                "role": "system",
                "content": system_message,
            },
            {
                "role": "user",
                "content": prompt,
            },
        ],
        options={
            "temperature": 0.2,
            "num_predict": 2048,
        },
        stream=True,
    )

    response = ""
    last_chunk = None

    for chunk in stream:
        response += chunk.message.content or ""
        last_chunk = chunk

    return response, last_chunk



def unos_broja(poruka, minimum, maksimum):
    while True:
        try:
            vrijednost = float(input(poruka))
            if minimum <= vrijednost <= maksimum:
                return vrijednost
            print(f"Error: Enter a value between {minimum} and {maksimum}.")
        except ValueError:
            print("Error: Enter a valid number.")


# --------------------------------------------------
# MAIN APPLICATION
# --------------------------------------------------

def main():

    print("=" * 45)
    print("KINESIS AI")
    print("Human Performance Intelligence")
    print("=" * 45)

    # --------------------------------------------------
    # ATHLETE DATA
    # --------------------------------------------------

    print("\nENTER TRAINING DATA")
    print("-" * 45)


    hr_max = int(unos_broja("Maximum heart rate (bpm): ", 1, 250))
    hr_rest = int(unos_broja("Resting heart rate (bpm): ", 1, hr_max - 1))
    hr_exercise = int(unos_broja("Average exercise heart rate (bpm): ", hr_rest, hr_max))
    duration = int(unos_broja("Training duration (minutes): ", 1, 1440))
    rpe = int(unos_broja("Session RPE (0-10): ", 0, 10))


    # --------------------------------------------------
    # HEART RATE RECOVERY DATA
    # --------------------------------------------------

    print("\nHEART RATE RECOVERY DATA")
    print("-" * 45)


    hr_end = int(unos_broja(
        "Heart rate at exercise cessation (bpm): ", 1, hr_max))

    hr_after_60s = int(unos_broja(
        "Heart rate after 60 seconds (bpm): ", 1, hr_end))


    # --------------------------------------------------
    # TRAINING GOAL
    # --------------------------------------------------

    training_goal = select_option(
        "TRAINING GOAL",
        {
            "1": "Improve aerobic endurance",
            "2": "Improve high-intensity performance",
            "3": "General fitness",
        },
    )

    # --------------------------------------------------
    # ATHLETE PROFILE
    # --------------------------------------------------

    training_category = select_option(
        "TRAINING CATEGORY",
        {
            "1": "Recreational exerciser",
            "2": "Competitive athlete",
        },
    )

    training_experience = select_option(
        "TRAINING EXPERIENCE",
        {
            "1": "Beginner",
            "2": "Intermediate",
            "3": "Advanced",
        },
    )


    # --------------------------------------------------
    # ML READINESS DATA
    # --------------------------------------------------

    print("\nML READINESS DATA")
    print("-" * 45)


    readiness = unos_broja("Current readiness (1-10): ", 1, 10)
    fatigue = unos_broja("Fatigue (1=very tired, 5=very fresh): ", 1, 5)
    stress = unos_broja("Stress (1=high stress, 5=very relaxed): ", 1, 5)
    sleep_quality = unos_broja("Sleep quality (1=very poor, 5=excellent): ", 1, 5)
    sleep_duration = unos_broja("Sleep duration (hours): ", 0, 24)


    previous_loads = []

    print("\nEnter training loads for the previous 6 days.")


    for day in range(6, 0, -1):
        load = unos_broja(
            f"Training load {day} days ago (AU): ", 0, 10000
        )
        previous_loads.append(load)



    # --------------------------------------------------
    # VALIDATE TRAINING DATA
    # --------------------------------------------------

    validate_training_data(
        hr_max,
        hr_rest,
        hr_exercise,
        duration,
        rpe,
        hr_end,
        hr_after_60s,
    )

    # --------------------------------------------------
    # TRAINING LOAD
    # --------------------------------------------------

    training_load = duration * rpe



    # --------------------------------------------------
    # ML READINESS PREDICTION
    # --------------------------------------------------

    daily_load = training_load
    load_7d = sum(previous_loads) + daily_load

    ml_athlete_data = {
        "readiness": readiness,
        "fatigue": fatigue,
        "stress": stress,
        "sleep_quality": sleep_quality,
        "sleep_duration": sleep_duration,
        "daily_load": daily_load,
        "load_7d": load_7d,
    }

    ml_model = train_model()

    predicted_readiness = predict_readiness(
        ml_model,
        ml_athlete_data,
    )

    print("\nML READINESS PREDICTION")
    print("-" * 45)
    print(f"Current readiness: {readiness:.2f}")
    print(f"Daily training load: {daily_load:.0f} AU")
    print(f"7-day training load: {load_7d:.0f} AU")
    print(
        f"Predicted next-day readiness: "
        f"{predicted_readiness:.2f}"
    )


    print("\nTRAINING LOAD")
    print("-" * 45)

    print(f"Training duration: {duration} minutes")
    print(f"Session RPE: {rpe}/10")
    print(
        f"Session-RPE Training Load: "
        f"{training_load} AU"
    )

    # --------------------------------------------------
    # PHYSIOLOGICAL CALCULATIONS
    # --------------------------------------------------

    hrr = heart_rate_reserve(
        hr_max,
        hr_rest,
    )

    intensity = exercise_intensity(
        hr_exercise,
        hr_max,
        hr_rest,
    )

    target_hr = target_heart_rate(
        hr_max,
        hr_rest,
        70,
    )

    hrr1 = heart_rate_recovery(
        hr_end,
        hr_after_60s,
    )

    # --------------------------------------------------
    # LOAD SCIENTIFIC KNOWLEDGE
    # --------------------------------------------------

    knowledge = load_exercise_intensity()

    cpet_knowledge = load_cpet()

    training_recommendations = (
        load_training_recommendations()
    )

    hrr_knowledge = load_heart_rate_recovery()

    hiit_data = load_hiit_training()

    # --------------------------------------------------
    # SCIENTIFIC CLASSIFICATION
    # --------------------------------------------------

    classification = classify_intensity(intensity)

    # --------------------------------------------------
    # DISPLAY PHYSIOLOGICAL RESULTS
    # --------------------------------------------------

    print("\nPHYSIOLOGICAL RESULTS")
    print("-" * 45)

    print(f"Heart Rate Reserve: {hrr} bpm")

    print(
        f"Exercise Intensity: {intensity:.1f}% HRR"
    )

    print(
        f"Target HR at 70% HRR: "
        f"{target_hr:.1f} bpm"
    )

    print(
        f"Heart Rate Recovery (60s): {hrr1} bpm"
    )

    print("\nSCIENTIFIC CLASSIFICATION")
    print("-" * 45)

    print(f"ACSM: {classification['ACSM']}")

    print(
        f"EAPC/ESC: {classification['EAPC_ESC']}"
    )

    # --------------------------------------------------
    # PYTHON-CONTROLLED HIIT PROTOCOLS
    # --------------------------------------------------

    hiit_protocols = []

    if training_goal == HIIT_GOAL:

        hiit_protocols = get_hiit_protocols(
            hiit_data,
            training_experience,
        )

        display_hiit_protocols(hiit_protocols)

    # --------------------------------------------------
    # PREPARE SCIENTIFIC CONTEXT
    # --------------------------------------------------

    source = knowledge["source"]

    context = f"""
SCIENTIFIC TOPIC:
{knowledge['topic']}

METRIC:
{knowledge['metric']}

DEFINITION:
{knowledge['definition']}

FORMULA:
{knowledge['formula']}

ACSM CLASSIFICATION:
{json.dumps(
    knowledge['classifications']['ACSM'],
    indent=2
)}

EAPC/ESC CLASSIFICATION:
{json.dumps(
    knowledge['classifications']['EAPC_ESC'],
    indent=2
)}

SCIENTIFIC SOURCE:
{source['authors']} ({source['year']})
{source['title']}
Page: {source['page']}
DOI: {source['doi']}

CPET SCIENTIFIC KNOWLEDGE:
{json.dumps(
    cpet_knowledge['parameters'],
    indent=2
)}

CPET INTERPRETATION:
{json.dumps(
    cpet_knowledge['interpretation'],
    indent=2
)}

CPET SOURCE:
{json.dumps(
    cpet_knowledge['source'],
    indent=2
)}

SCIENTIFIC TRAINING RECOMMENDATIONS:
{json.dumps(
    training_recommendations,
    indent=2
)}

HEART RATE RECOVERY KNOWLEDGE:
{json.dumps(
    hrr_knowledge,
    indent=2
)}
"""

    # --------------------------------------------------
    # PREPARE AI PROMPT
    # --------------------------------------------------

    athlete_data = f"""
ATHLETE PROFILE:
Training category: {training_category}
Training experience: {training_experience}
Training goal: {training_goal}

ATHLETE DATA:
Maximum heart rate: {hr_max} bpm
Resting heart rate: {hr_rest} bpm
Average exercise heart rate: {hr_exercise} bpm
Heart rate at exercise cessation: {hr_end} bpm
Heart rate after 60 seconds: {hr_after_60s} bpm

PYTHON-CALCULATED RESULTS:
Heart Rate Reserve: {hrr} bpm
Exercise Intensity: {intensity:.1f}% HRR
Target HR at 70% HRR: {target_hr:.1f} bpm
Heart Rate Recovery (60s): {hrr1} bpm
Training Duration: {duration} minutes
Session RPE: {rpe}/10
Session-RPE Training Load: {training_load} AU

PYTHON-DETERMINED CLASSIFICATIONS:
ACSM: {classification['ACSM']}
EAPC/ESC: {classification['EAPC_ESC']}


ML READINESS PREDICTION:
Current subjective readiness: {readiness:.2f}
Current fatigue: {fatigue:.2f}
Current stress: {stress:.2f}
Sleep quality: {sleep_quality:.2f}
Sleep duration: {sleep_duration:.1f} hours
Daily training load: {daily_load:.0f} AU
7-day training load: {load_7d:.0f} AU
Predicted next-day subjective readiness: {predicted_readiness:.2f}
"""

    # --------------------------------------------------
    # GOAL-SPECIFIC AI INSTRUCTIONS
    # --------------------------------------------------

    if training_goal == HIIT_GOAL:

        goal_instructions = """
TASK:
Provide a concise physiological interpretation
of the completed exercise session.

The application has already handled HIIT protocol
availability and displayed literature examples
separately using deterministic Python logic.

Do not generate, select, repeat or modify any
HIIT or SIT protocol.

Do not provide numerical interval prescriptions,
work durations, repetitions, recovery intervals,
weekly HIIT frequency or progression rates.

Do not claim that a particular HIIT protocol
is appropriate for this individual.

Use exactly three sections:

1. ASSESSMENT
- Explain the physiological results.
- Report the Python classifications.
- Report RPE, training load and HRR1.

2. RECOMMENDATIONS
- Provide two brief, qualitative considerations
  relevant to high-intensity performance.
- Discuss the need for appropriate preparation,
  training history and exercise-specific assessment.
- Do not provide a concrete training protocol.

3. LIMITATIONS
- Explain the limitations of the available
  physiological measurements.
- Do not infer complete recovery from HRR1.
- Do not assume individual HIIT readiness.
"""

    elif training_goal == "Improve aerobic endurance":

        goal_instructions = """
TASK:
Provide an evidence-based assessment and
practical recommendations for aerobic endurance.

Use exactly three sections:

1. ASSESSMENT
- Report exercise intensity and both classifications.
- Report RPE, training load and HRR1.

2. RECOMMENDATIONS
- Provide two or three practical recommendations.
- Use applicable scientific exercise guidelines.
- Distinguish general guidelines from individual
  exercise prescriptions.
- Do not assume the user's weekly training history.
- Do not invent individualized training targets.

3. LIMITATIONS
- State the main measurement limitations.
- Do not infer complete recovery from HRR1.
"""

    else:

        goal_instructions = """
TASK:
Provide an evidence-based assessment and
practical recommendations for general fitness.

Use exactly three sections:

1. ASSESSMENT
- Report exercise intensity and both classifications.
- Report RPE, training load and HRR1.

2. RECOMMENDATIONS
- Provide two or three practical recommendations.
- Use applicable general exercise guidelines.
- Address general fitness rather than assuming
  the primary goal is aerobic endurance.
- Include resistance exercise where supported
  by the provided scientific context.
- Distinguish general guidelines from
  individualized prescriptions.

3. LIMITATIONS
- State the main measurement limitations.
- Do not infer complete recovery from HRR1.
"""

    # --------------------------------------------------
    # FINAL PROMPT
    # --------------------------------------------------

    prompt = f"""
SCIENTIFIC CONTEXT:
{context}

{athlete_data}

{goal_instructions}

SCIENTIFIC SAFETY RULES:
- Treat Python-generated results as authoritative.
- Include the ML-predicted next-day subjective readiness
  in the ASSESSMENT section.
- Explain that this is a statistical prediction based
  on subjective wellness and training-load data.
- Do not present the prediction as a direct measurement
  of physiological recovery.
- Do not diagnose overtraining, injury risk or medical
  conditions from the ML prediction.
- A small predicted change does not establish that
  the athlete is fully recovered.
- Do not modify or recalculate the ML prediction.
- Never recalculate or modify Python results.
- Never invent scientific sources.
- Never invent physiological thresholds.
- Do not classify training load from one session.
- Session RPE describes perceived exertion.
- HRR1 is the heart rate decrease over 60 seconds.
- HRR1 does not establish complete recovery.
- Do not classify autonomic or parasympathetic
  reactivation from a single HRR1 measurement.
- Describe predicted readiness changes as model
  estimates, not confirmed physiological improvements.
- Do not diagnose fatigue or overtraining.
- Do not infer weekly training history.
- Do not assume physiological capacity or
  readiness from experience level alone.
- Treat 70% HRR as a reference, not an
  individually optimal training target.
- Respect the populations and methods
  of the scientific sources.
- State when available evidence is insufficient.

OUTPUT:
- Professional English.
- Approximately 100-130 words.
- Exactly three sections.
- No introduction or conclusion.
- Prioritize useful physiological interpretation.
"""

    # --------------------------------------------------
    # SYSTEM MESSAGE
    # --------------------------------------------------

    system_message = (
        "You are KINESIS AI, a scientific assistant "
        "specializing in exercise physiology, "
        "cardiovascular responses to exercise "
        "and evidence-based exercise recommendations. "

        "Use the provided scientific context. "

        "Treat Python-calculated values and "
        "classifications as authoritative. "

        "Your role is to interpret physiological "
        "results and explain scientific limitations. "

        "Do not invent measurements, thresholds, "
        "training protocols or references. "

        "Do not claim that a single training session "
        "establishes readiness for advanced training. "

        "Respond in professional English."
    )

    # --------------------------------------------------
    # AI SCIENTIFIC INTERPRETATION
    # --------------------------------------------------

    print("\nKINESIS AI - SCIENTIFIC ANALYSIS")
    print("-" * 45)

    ai_response, last_chunk = generate_ai_response(
        prompt,
        system_message,
    )

    # --------------------------------------------------
    # DISPLAY AI RESPONSE
    # --------------------------------------------------

    if training_goal == HIIT_GOAL:
        # HIIT parameters are never taken from
        # the language model's response.
        #
        # Only the assessment and limitations
        # are retained from the generated text.

        assessment_marker = "1. ASSESSMENT"
        limitations_marker = "3. LIMITATIONS"

        # Accept headings with or without
        # Markdown bold formatting.
        normalized = ai_response.replace("**", "")

        assessment_start = normalized.find(
            assessment_marker
        )

        limitations_start = normalized.find(
            limitations_marker
        )

        recommendations_start = normalized.find(
            "2. RECOMMENDATIONS"
        )

        valid_sections = (
            assessment_start != -1
            and recommendations_start != -1
            and limitations_start != -1
            and assessment_start < recommendations_start
            and recommendations_start < limitations_start
        )

        if valid_sections:

            assessment_text = normalized[
                assessment_start + len(assessment_marker):
                recommendations_start
            ].strip()

            limitations_text = normalized[
                limitations_start + len(limitations_marker):
            ].strip()

            print("1. ASSESSMENT\n")
            print(assessment_text)

            print("\n2. RECOMMENDATIONS\n")

            if training_experience == "Beginner":
                print(
                    "The available data do not support "
                    "selecting an individualized HIIT or "
                    "sprint interval protocol for this "
                    "beginner. Training history, exercise "
                    "modality and tolerance require "
                    "further assessment."
                )
            else:
                print(
                    "Literature-based HIIT examples are "
                    "displayed separately above using "
                    "verified parameters from the "
                    "scientific knowledge base. "
                    "Individual assessment is required "
                    "before selecting or implementing "
                    "a protocol."
                )

            print("\n3. LIMITATIONS\n")
            print(limitations_text)

        else:
            print(
                "The AI response did not follow the "
                "required structure and is not displayed."
            )
            print(
                "Physiological calculations and "
                "Python-controlled HIIT information "
                "remain available above."
            )

    else:
        print(ai_response)

    # --------------------------------------------------
    # OLLAMA GENERATION DIAGNOSTICS
    # --------------------------------------------------

    if last_chunk is not None:

        print("\nOLLAMA GENERATION DIAGNOSTICS")
        print("-" * 45)

        print("Done:", last_chunk.done)
        print("Done reason:", last_chunk.done_reason)
        print("Output tokens:", last_chunk.eval_count)


if __name__ == "__main__":
    main()
