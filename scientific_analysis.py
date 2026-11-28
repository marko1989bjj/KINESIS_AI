
import json


HIIT_GOAL = "Improve high-intensity performance"


# --------------------------------------------------
# PREPARE SCIENTIFIC CONTEXT
# --------------------------------------------------

def prepare_scientific_context(
    knowledge,
    cpet_knowledge,
    training_recommendations,
    hrr_knowledge,
):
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

    return context


# --------------------------------------------------
# GOAL-SPECIFIC AI INSTRUCTIONS
# --------------------------------------------------

def prepare_goal_instructions(training_goal):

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
- Report the Python-calculated exercise intensity,
  scientific classifications, RPE, session load,
  7-day load, HRR1 and predicted subjective readiness.
- Interpret the exercise intensity in relation
  to the athlete's high-intensity training goal.
- Explain how session RPE and training load
  complement heart-rate-based intensity measures.
- Explain the physiological relevance of HRR1
  using the provided scientific literature.
- Distinguish the observed HRR1 value from
  conclusions about individual recovery status.
- Integrate subjective readiness, fatigue,
  stress and sleep into the interpretation.
- Explain relevant relationships between
  measurements without claiming causation.
- Base physiological explanations on the
  provided scientific context.
- Do not invent relationships, thresholds
  or individualized physiological conclusions.

2. RECOMMENDATIONS
- Provide two brief, qualitative considerations
  relevant to high-intensity performance.
- Consider the athlete's reported readiness,
  fatigue, stress, sleep quality and sleep duration.
- Explain how these factors may influence
  the decision to perform another intense session.
- When multiple indicators suggest poor recovery,
  discuss reducing or postponing intense exercise
  pending further individual assessment.
- Do not diagnose overtraining or assume that
  subjective indicators establish physiological recovery.
- Do not generate or prescribe a HIIT protocol.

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
- Report RPE, session load, 7-day load and HRR1.
- Include current readiness, fatigue, stress, sleep
  quality, sleep duration and predicted readiness.
- Explain their relevance without assuming that
  any single indicator establishes recovery.

2. RECOMMENDATIONS
- Give two or three brief, practical considerations
  relevant to aerobic endurance and the reported data.
- Relate the advice to current wellness indicators,
  exercise intensity, RPE and known 7-day load.
- Prefer case-relevant considerations over generic
  population-wide weekly activity targets.
- Distinguish general guidance from individual
  exercise prescriptions.
- Do not invent individualized training targets.

3. LIMITATIONS
- State the main measurement limitations.
- The known 7-day load is a sum, not evidence of
  a long-term training trend or load tolerance.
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
- Report RPE, session load, 7-day load and HRR1.
- Include current readiness, fatigue, stress, sleep
  quality, sleep duration and predicted readiness.
- Explain the indicators without diagnosing recovery.

2. RECOMMENDATIONS
- Give two or three practical considerations for
  general fitness using the athlete's actual inputs.
- Consider wellness indicators, exercise intensity,
  session RPE and known 7-day training load.
- Do not default to generic weekly activity targets
  when more relevant qualitative advice is possible.
- Include resistance exercise only where supported
  by the supplied scientific context.
- Distinguish general guidance from individualized
  prescriptions and avoid invented targets.

3. LIMITATIONS
- State the main measurement limitations.
- The known 7-day load does not establish long-term
  trends or individual training-load tolerance.
- Do not infer complete recovery from HRR1.
"""

    return goal_instructions


# --------------------------------------------------
# FINAL AI PROMPT
# --------------------------------------------------

def prepare_final_prompt(context, athlete_data, goal_instructions):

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
- Do not independently compare numerical values
  unless the comparison is explicitly provided
  in the Python-generated results.
- Do not describe a measured value as above,
  below or equal to another value without an
  explicit Python-calculated comparison.
- If a numerical comparison is not provided,
  report the values separately without inferring
  their relationship.
- Never invent scientific sources.
- Never invent physiological thresholds.
- Do not classify training load from one session.
- Session RPE describes perceived exertion.
- HRR1 is the heart rate decrease over 60 seconds.
- HRR1 does not establish complete recovery.
- Do not describe a single HRR1 measurement as
  indicative of autonomic function.
- Report HRR1 as the observed 60-second heart
  rate decrease without assigning autonomic
  significance to the individual measurement.
- Do not classify autonomic or parasympathetic
  reactivation from a single HRR1 measurement.
- Describe predicted readiness changes as model
  estimates, not confirmed physiological improvements.
- Do not diagnose fatigue or overtraining.
- Use the Python-calculated 7-day training-load sum
  as available information, including the current day.
- Do not claim that weekly load is unknown when its
  7-day sum has been provided.
- Do not infer longer-term load trends, usual workload,
  recovery status or load tolerance from this sum alone.
- Integrate current readiness, fatigue, stress, sleep
  quality and sleep duration into the ASSESSMENT.
- Relate RECOMMENDATIONS to those indicators and
  the athlete's goal, without inventing thresholds.
- Distinguish population exercise guidelines from
  individualized recommendations.
- Prefer concise, case-relevant qualitative advice
  over generic weekly exercise-duration targets.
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

    return prompt


# --------------------------------------------------
# SYSTEM MESSAGE
# --------------------------------------------------

def prepare_system_message():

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

    return system_message


# --------------------------------------------------
# PREPARE ATHLETE DATA
# --------------------------------------------------

def prepare_athlete_data(data, results):

    physiology = results["physiology"]
    training = results["training"]
    classification = results["classification"]

    athlete_data = f"""
ATHLETE PROFILE:
Training category: {data['training_category']}
Training experience: {data['training_experience']}
Training goal: {data['training_goal']}

ATHLETE DATA:
Maximum heart rate: {data['hr_max']} bpm
Resting heart rate: {data['hr_rest']} bpm
Average exercise heart rate: {data['hr_exercise']} bpm
Heart rate at exercise cessation: {data['hr_end']} bpm
Heart rate after 60 seconds: {data['hr_after_60s']} bpm

PYTHON-CALCULATED RESULTS:
Heart Rate Reserve: {physiology['hrr']} bpm
Exercise Intensity: {physiology['intensity']:.1f}% HRR
Target HR at 70% HRR: {physiology['target_hr']:.1f} bpm
Heart Rate Recovery (60s): {physiology['hrr1']} bpm
Training Duration: {data['duration']} minutes
Session RPE: {data['rpe']}/10
Session-RPE Training Load: {training['daily_load']} AU

PYTHON-DETERMINED CLASSIFICATIONS:
ACSM: {classification['ACSM']}
EAPC/ESC: {classification['EAPC_ESC']}

ML READINESS PREDICTION:
Current subjective readiness: {data['readiness']:.2f}
Current fatigue: {data['fatigue']:.2f}
Current stress: {data['stress']:.2f}
Sleep quality: {data['sleep_quality']:.2f}
Sleep duration: {data['sleep_duration']:.1f} hours
Daily training load: {training['daily_load']:.0f} AU
7-day training load: {training['load_7d']:.0f} AU
Predicted next-day subjective readiness:
{results['predicted_readiness']:.2f}
"""

    return athlete_data


# --------------------------------------------------
# SAFE AI RESPONSE DISPLAY
# --------------------------------------------------

def prepare_safe_ai_response(
    ai_response,
    training_goal,
    training_experience,
    athlete_data=None,
):

    if training_goal != HIIT_GOAL:
        return ai_response

    assessment_marker = "1. ASSESSMENT"
    limitations_marker = "3. LIMITATIONS"
    recommendations_marker = "2. RECOMMENDATIONS"

    normalized = ai_response.replace("**", "")

    assessment_start = normalized.find(assessment_marker)
    recommendations_start = normalized.find(recommendations_marker)
    limitations_start = normalized.find(limitations_marker)

    valid_sections = (
        assessment_start != -1
        and recommendations_start != -1
        and limitations_start != -1
        and assessment_start < recommendations_start
        and recommendations_start < limitations_start
    )

    if not valid_sections:
        return (
            "The AI response did not follow the required "
            "structure and is not displayed.\n"
            "Physiological calculations and "
            "Python-controlled HIIT information "
            "remain available."
        )

    assessment_text = normalized[
        assessment_start + len(assessment_marker):
        recommendations_start
    ].strip()

    limitations_text = normalized[
        limitations_start + len(limitations_marker):
    ].strip()

    # --------------------------------------------------
    # RECOVERY INDICATORS
    # --------------------------------------------------

    recovery_concerns = []

    if athlete_data is not None:

        if athlete_data["readiness"] <= 3:
            recovery_concerns.append(
                "low subjective readiness"
            )

        if athlete_data["fatigue"] >= 8:
            recovery_concerns.append(
                "high reported fatigue"
            )

        if athlete_data["stress"] >= 8:
            recovery_concerns.append(
                "high reported stress"
            )

        if athlete_data["sleep_quality"] <= 2:
            recovery_concerns.append(
                "poor reported sleep quality"
            )

        if athlete_data["sleep_duration"] < 6:
            recovery_concerns.append(
                "short reported sleep duration"
            )

    # --------------------------------------------------
    # PYTHON-CONTROLLED HIIT RECOMMENDATIONS
    # --------------------------------------------------

    if training_experience == "Beginner":

        recommendations_text = (
            "The available data do not support "
            "selecting an individualized HIIT or "
            "sprint interval protocol for this "
            "beginner. Training history, exercise "
            "modality and tolerance require "
            "further assessment."
        )

    else:

        recommendations_text = (
            "Literature-based HIIT examples are "
            "displayed separately using verified "
            "parameters from the scientific "
            "knowledge base. Individual assessment "
            "is required before selecting or "
            "implementing a protocol."
        )

    # Recovery-related safety consideration

    if len(recovery_concerns) >= 2:

        recommendations_text += (
            "\n\nSeveral self-reported indicators suggest "
            "potentially inadequate recovery: "
            + ", ".join(recovery_concerns)
            + ". Consider reducing or postponing "
            "another high-intensity session until "
            "the athlete's condition has been "
            "individually assessed. These indicators "
            "do not establish a clinical diagnosis."
        )

    return (
        "1. ASSESSMENT\n\n"
        + assessment_text
        + "\n\n2. RECOMMENDATIONS\n\n"
        + recommendations_text
        + "\n\n3. LIMITATIONS\n\n"
        + limitations_text
    )


# --------------------------------------------------
# TEST
# --------------------------------------------------

if __name__ == "__main__":

    from knowledge_base import (
        load_exercise_intensity,
        load_cpet,
        load_training_recommendations,
        load_heart_rate_recovery,
    )

    context = prepare_scientific_context(
        load_exercise_intensity(),
        load_cpet(),
        load_training_recommendations(),
        load_heart_rate_recovery(),
    )

    print("SCIENTIFIC CONTEXT TEST")
    print("-" * 45)
    print("Context generated:", bool(context))
    print("Context length:", len(context))
    print(
        "ACSM included:",
        "ACSM CLASSIFICATION:" in context
    )
    print(
        "EAPC/ESC included:",
        "EAPC/ESC CLASSIFICATION:" in context
    )
    print(
        "CPET included:",
        "CPET SCIENTIFIC KNOWLEDGE:" in context
    )
    print(
        "HRR included:",
        "HEART RATE RECOVERY KNOWLEDGE:" in context
    )

    print("\nGOAL INSTRUCTIONS TEST")
    print("-" * 45)

    goals = [
        "Improve aerobic endurance",
        "Improve high-intensity performance",
        "General fitness",
    ]

    for goal in goals:

        instructions = prepare_goal_instructions(goal)

        print(f"\nGoal: {goal}")
        print(
            "Instructions generated:",
            bool(instructions)
        )
        print(
            "Instructions length:",
            len(instructions)
        )
        print(
            "Assessment included:",
            "1. ASSESSMENT" in instructions
        )
        print(
            "Recommendations included:",
            "2. RECOMMENDATIONS" in instructions
        )
        print(
            "Limitations included:",
            "3. LIMITATIONS" in instructions
        )

    print("\nFINAL PROMPT TEST")
    print("-" * 45)

    goal_instructions = prepare_goal_instructions(
        "Improve high-intensity performance"
    )

    prompt = prepare_final_prompt(
        context,
        "TEST ATHLETE DATA",
        goal_instructions,
    )

    system_message = prepare_system_message()

    print("Prompt generated:", bool(prompt))
    print(
        "Safety rules included:",
        "SCIENTIFIC SAFETY RULES:" in prompt
    )
    print(
        "ML rules included:",
        "ML-predicted next-day" in prompt
    )
    print(
        "HIIT restrictions included:",
        "Do not generate, select, repeat or modify"
        in prompt
    )
    print(
        "System message generated:",
        bool(system_message)
    )

    print("\nHIIT SAFETY TEST")
    print("-" * 45)

    test_response = """
1. ASSESSMENT
Exercise intensity was 74.1% HRR.

2. RECOMMENDATIONS
Perform 10 intervals of 60 seconds at maximum intensity.

3. LIMITATIONS
Individual exercise tolerance requires assessment.
"""

    safe_response = prepare_safe_ai_response(
        test_response,
        "Improve high-intensity performance",
        "Intermediate",
    )

    print(safe_response)

    print(
        "\nUnsafe protocol removed:",
        "10 intervals" not in safe_response
    )
