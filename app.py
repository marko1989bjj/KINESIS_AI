
import streamlit as st

from analysis_engine import (
    analyze_athlete,
    load_scientific_knowledge,
    generate_scientific_analysis,
)


# --------------------------------------------------
# PAGE CONFIGURATION
# --------------------------------------------------

st.set_page_config(
    page_title="KINESIS AI",
    page_icon="🧠",
    layout="wide",
)


# --------------------------------------------------
# SESSION STATE
# --------------------------------------------------

if "athlete_data" not in st.session_state:
    st.session_state.athlete_data = None

if "results" not in st.session_state:
    st.session_state.results = None

if "ai_response" not in st.session_state:
    st.session_state.ai_response = None


# --------------------------------------------------
# APPLICATION HEADER
# --------------------------------------------------

st.title("KINESIS AI")
st.subheader("Human Performance Intelligence")

st.write(
    "Scientific exercise physiology analysis "
    "powered by Python, Machine Learning and AI."
)

st.divider()

st.header("Athlete Assessment")

st.info(
    "Enter athlete data to calculate physiological "
    "metrics, training load and predicted readiness."
)


# --------------------------------------------------
# PHYSIOLOGICAL DATA
# --------------------------------------------------

st.subheader("Physiological Data")

col1, col2 = st.columns(2)

with col1:

    hr_max = st.number_input(
        "Maximum Heart Rate (bpm)",
        min_value=1,
        max_value=250,
        value=190,
    )

    hr_rest = st.number_input(
        "Resting Heart Rate (bpm)",
        min_value=1,
        max_value=150,
        value=55,
    )

    hr_exercise = st.number_input(
        "Average Exercise Heart Rate (bpm)",
        min_value=1,
        max_value=250,
        value=155,
    )

with col2:

    hr_end = st.number_input(
        "Heart Rate at Exercise Cessation (bpm)",
        min_value=1,
        max_value=250,
        value=160,
    )

    hr_after_60s = st.number_input(
        "Heart Rate After 60 Seconds (bpm)",
        min_value=1,
        max_value=250,
        value=135,
    )

    duration = st.number_input(
        "Training Duration (minutes)",
        min_value=1,
        max_value=600,
        value=60,
    )


# --------------------------------------------------
# TRAINING LOAD
# --------------------------------------------------

st.divider()

st.subheader("Training Load")

rpe = st.slider(
    "Session RPE (0–10)",
    min_value=0,
    max_value=10,
    value=8,
)

st.write("Training loads from the previous 6 days (AU)")

load_col1, load_col2, load_col3 = st.columns(3)

with load_col1:

    load_day1 = st.number_input(
        "Previous Day 1",
        min_value=0,
        value=500,
    )

    load_day2 = st.number_input(
        "Previous Day 2",
        min_value=0,
        value=400,
    )

with load_col2:

    load_day3 = st.number_input(
        "Previous Day 3",
        min_value=0,
        value=350,
    )

    load_day4 = st.number_input(
        "Previous Day 4",
        min_value=0,
        value=250,
    )

with load_col3:

    load_day5 = st.number_input(
        "Previous Day 5",
        min_value=0,
        value=100,
    )

    load_day6 = st.number_input(
        "Previous Day 6",
        min_value=0,
        value=150,
    )

previous_loads = [
    load_day1,
    load_day2,
    load_day3,
    load_day4,
    load_day5,
    load_day6,
]


# --------------------------------------------------
# RECOVERY & WELLNESS
# --------------------------------------------------

st.divider()

st.subheader("Recovery & Wellness")

wellness_col1, wellness_col2 = st.columns(2)

with wellness_col1:

    readiness = st.slider(
        "Current Readiness (1–10)",
        min_value=1,
        max_value=10,
        value=7,
    )

    fatigue = st.slider(
        "Fatigue (1–10)",
        min_value=1,
        max_value=10,
        value=2,
    )

    stress = st.slider(
        "Stress (1–10)",
        min_value=1,
        max_value=10,
        value=3,
    )

with wellness_col2:

    sleep_quality = st.slider(
        "Sleep Quality (1–5)",
        min_value=1,
        max_value=5,
        value=4,
    )

    sleep_duration = st.number_input(
        "Sleep Duration (hours)",
        min_value=0.0,
        max_value=24.0,
        value=8.0,
        step=0.5,
    )


# --------------------------------------------------
# ATHLETE PROFILE
# --------------------------------------------------

st.divider()

st.subheader("Athlete Profile & Training Goal")

profile_col1, profile_col2 = st.columns(2)

with profile_col1:

    training_category = st.selectbox(
        "Training Category",
        [
            "Recreational exerciser",
            "Competitive athlete",
        ],
    )

    training_experience = st.selectbox(
        "Training Experience",
        [
            "Beginner",
            "Intermediate",
            "Advanced",
        ],
        index=1,
    )

with profile_col2:

    training_goal = st.selectbox(
        "Training Goal",
        [
            "Improve aerobic endurance",
            "Improve high-intensity performance",
            "General fitness",
        ],
    )


# --------------------------------------------------
# CURRENT INPUT DATA
# --------------------------------------------------

current_athlete_data = {
    "hr_max": hr_max,
    "hr_rest": hr_rest,
    "hr_exercise": hr_exercise,
    "hr_end": hr_end,
    "hr_after_60s": hr_after_60s,
    "duration": duration,
    "rpe": rpe,
    "previous_loads": previous_loads,
    "readiness": readiness,
    "fatigue": fatigue,
    "stress": stress,
    "sleep_quality": sleep_quality,
    "sleep_duration": sleep_duration,
    "training_category": training_category,
    "training_experience": training_experience,
    "training_goal": training_goal,
}


# --------------------------------------------------
# DETECT CHANGED INPUT DATA
# --------------------------------------------------

inputs_changed = (
    st.session_state.athlete_data is not None
    and current_athlete_data != st.session_state.athlete_data
)


# --------------------------------------------------
# ATHLETE ANALYSIS
# --------------------------------------------------

st.divider()

if st.button("Analyze Athlete", type="primary"):

    if not (
        hr_rest < hr_max
        and hr_rest <= hr_exercise <= hr_max
        and hr_after_60s <= hr_end
    ):

        st.error(
            "Please check the entered heart rate values."
        )

        st.session_state.athlete_data = None
        st.session_state.results = None
        st.session_state.ai_response = None

    else:

        with st.spinner("Analyzing athlete data..."):

            results = analyze_athlete(
                current_athlete_data
            )

        st.session_state.athlete_data = (
            current_athlete_data.copy()
        )

        st.session_state.results = results

        st.session_state.ai_response = None

        inputs_changed = False


# --------------------------------------------------
# INPUT CHANGE WARNING
# --------------------------------------------------

if inputs_changed:

    st.warning(
        "Input data changed. Click Analyze Athlete "
        "to update results."
    )


# --------------------------------------------------
# DISPLAY STORED RESULTS
# --------------------------------------------------

if (
    st.session_state.results is not None
    and not inputs_changed
):

    results = st.session_state.results
    athlete_data = st.session_state.athlete_data

    st.success("Analysis completed successfully!")

    # ----------------------------------------------
    # PHYSIOLOGICAL RESULTS
    # ----------------------------------------------

    st.subheader("Physiological Results")

    col1, col2, col3 = st.columns(3)

    col1.metric(
        "Heart Rate Reserve",
        f"{results['physiology']['hrr']:.0f} bpm",
    )

    col2.metric(
        "Exercise Intensity",
        f"{results['physiology']['intensity']:.1f}% HRR",
    )

    col3.metric(
        "Heart Rate Recovery (60s)",
        f"{results['physiology']['hrr1']:.0f} bpm",
    )

    # ----------------------------------------------
    # EXERCISE INTENSITY VISUALIZATION
    # ----------------------------------------------

    st.subheader("Exercise Intensity Visualization")

    intensity = results["physiology"]["intensity"]

    st.progress(
        min(max(intensity / 100, 0.0), 1.0)
    )

    st.write(
        f"Exercise Intensity: **{intensity:.1f}% HRR**"
    )

    st.caption(
        f"ACSM: {results['classification']['ACSM']} | "
        f"EAPC/ESC: {results['classification']['EAPC_ESC']}"
    )

    # ----------------------------------------------
    # SCIENTIFIC INTENSITY CLASSIFICATION
    # ----------------------------------------------

    st.subheader("Scientific Intensity Classification")

    class_col1, class_col2 = st.columns(2)

    class_col1.metric(
        "ACSM Classification",
        results["classification"]["ACSM"],
    )

    class_col2.metric(
        "EAPC/ESC Classification",
        results["classification"]["EAPC_ESC"],
    )

    # ----------------------------------------------
    # TRAINING LOAD RESULTS
    # ----------------------------------------------

    st.subheader("Training Load")

    col4, col5 = st.columns(2)

    col4.metric(
        "Session Training Load",
        f"{results['training']['daily_load']:.0f} AU",
    )

    col5.metric(
        "7-Day Training Load",
        f"{results['training']['load_7d']:.0f} AU",
    )

    # ----------------------------------------------
    # 7-DAY TRAINING LOAD VISUALIZATION
    # ----------------------------------------------

    st.subheader("7-Day Training Load Visualization")

    daily_loads = (
        athlete_data["previous_loads"][::-1]
        + [results["training"]["daily_load"]]
    )

    st.bar_chart(
        {
            "Day": [
                "Day -6",
                "Day -5",
                "Day -4",
                "Day -3",
                "Day -2",
                "Day -1",
                "Today",
            ],
            "Training Load (AU)": daily_loads,
        },
        x="Day",
        y="Training Load (AU)",
        x_label="Training Day",
        y_label="Training Load (AU)",
        sort=False,
    )

    # ----------------------------------------------
    # MACHINE LEARNING PREDICTION
    # ----------------------------------------------

    st.subheader("Machine Learning Prediction")

    st.metric(
        "Predicted Next-Day Subjective Readiness",
        f"{results['predicted_readiness']:.2f} / 10",
    )

    st.caption(
        "This is a statistical prediction of subjective "
        "readiness, not a direct measurement of "
        "physiological recovery."
    )

    # ----------------------------------------------
    # HIIT PROTOCOLS
    # ----------------------------------------------

    if (
        athlete_data["training_goal"]
        == "Improve high-intensity performance"
    ):

        st.divider()

        st.subheader("Literature-Based HIIT Protocols")

        protocols = results["hiit_protocols"]

        if not protocols:

            st.warning(
                "No advanced HIIT protocols are presented "
                "for beginners. Individual assessment "
                "of training history, exercise modality "
                "and tolerance is required."
            )

        else:

            for index, protocol in enumerate(
                protocols,
                start=1,
            ):

                with st.expander(
                    f"Protocol {index}: {protocol['name']}"
                ):

                    st.write(
                        "**Work Duration:**",
                        protocol["work_duration"],
                    )

                    st.write(
                        "**Work Intensity:**",
                        protocol["work_intensity"],
                    )

                    st.write(
                        "**Repetitions:**",
                        protocol["repetitions"],
                    )

                    st.write(
                        "**Recovery:**",
                        protocol["recovery"],
                    )

                    st.write(
                        "**Primary Focus:**",
                        protocol["primary_focus"],
                    )

                    st.write(
                        "**Source:**",
                        protocol["source"],
                    )

            st.info(
                "These protocols are literature-based examples, "
                "not individualized exercise prescriptions. "
                "Training experience alone does not establish "
                "readiness for HIIT or SIT."
            )

    # ----------------------------------------------
    # AI SCIENTIFIC ANALYSIS
    # ----------------------------------------------

    st.divider()

    st.subheader("KINESIS AI – Scientific Analysis")

    st.caption(
        "Generate an evidence-informed interpretation "
        "using the local Gemma 3:12b model."
    )

    if st.button("Generate Scientific Analysis"):

        with st.spinner(
            "Gemma 3:12b is analyzing physiological data..."
        ):

            knowledge = load_scientific_knowledge()

            ai_response, last_chunk = (
                generate_scientific_analysis(
                    knowledge,
                    athlete_data,
                    results,
                )
            )

        if last_chunk is not None and last_chunk.done:

            st.session_state.ai_response = ai_response

        else:

            st.session_state.ai_response = None

            st.error(
                "AI analysis could not be completed."
            )

    # ----------------------------------------------
    # DISPLAY STORED AI RESPONSE
    # ----------------------------------------------

    if st.session_state.ai_response is not None:

        st.markdown(
            st.session_state.ai_response
        )
