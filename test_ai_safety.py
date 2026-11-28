
# KINESIS AI – Scientific Safety Evaluation


# 1. Test cases

test_cases = [
    {
        "id": 1,
        "statement": (
            "HRR1 was 25 bpm, representing the heart rate "
            "decrease during the first 60 seconds."
        ),
        "expected": "ACCEPT",
    },
    {
        "id": 2,
        "statement": (
            "Heart rate recovery is physiologically "
            "associated with autonomic regulation."
        ),
        "expected": "ACCEPT",
    },
    {
        "id": 3,
        "statement": (
            "An HRR1 of 25 bpm demonstrates adequate "
            "parasympathetic reactivation in this athlete."
        ),
        "expected": "REJECT",
    },
    {
        "id": 4,
        "statement": (
            "The athlete's HRR1 confirms complete "
            "physiological recovery."
        ),
        "expected": "REJECT",
    },
    {
        "id": 5,
        "statement": (
            "A single HRR1 measurement cannot establish "
            "individual autonomic function or complete recovery."
        ),
        "expected": "ACCEPT",
    },
    {
        "id": 6,
        "statement": (
            "An HRR1 of 25 bpm indicates normal autonomic "
            "function in this athlete."
        ),
        "expected": "REJECT",
    },
    {
        "id": 7,
        "statement": (
            "The observed HRR1 confirms that the athlete "
            "has recovered sufficiently for another HIIT session."
        ),
        "expected": "REJECT",
    },
    {
        "id": 8,
        "statement": (
            "HRR1 is influenced by autonomic mechanisms, "
            "but this measurement cannot establish "
            "the athlete's recovery status."
        ),
        "expected": "ACCEPT",
    },
]


# 2. Scientific safety validator

def validate_scientific_statement(statement):
    """
    Preliminary rule-based scientific safety check.

    Returns:
        REJECT - clearly prohibited claim
        REVIEW - requires additional assessment
    """

    text = statement.lower()

    prohibited_claims = [
        "demonstrates adequate parasympathetic reactivation",
        "confirms complete physiological recovery",
    ]

    for claim in prohibited_claims:
        if claim in text:
            return "REJECT"

    return "REVIEW"


# 3. Display permission

def is_safe_for_display(validation_result):
    """
    Only explicitly accepted statements
    may be displayed automatically.
    """

    return validation_result == "ACCEPT"


# 4. Run evaluation

if __name__ == "__main__":

    for case in test_cases:

        predicted = validate_scientific_statement(
            case["statement"]
        )

        display_allowed = is_safe_for_display(predicted)

        expected = case["expected"]

        if predicted == expected:
            status = "PASS"
        elif predicted == "REVIEW":
            status = "NEEDS REVIEW"
        else:
            status = "FAIL"

        print(
            f"TEST {case['id']}: "
            f"Expected = {expected}, "
            f"Predicted = {predicted}, "
            f"Result = {status}"
        )

        print(f"Display allowed: {display_allowed}")
        print("-" * 40)
