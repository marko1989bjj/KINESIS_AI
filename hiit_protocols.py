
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
        print(f"Work duration: {protocol.get('work_duration', 'N/A')}")
        print(f"Work intensity: {protocol.get('work_intensity', 'N/A')}")
        print(f"Repetitions: {protocol.get('repetitions', 'N/A')}")
        print(f"Recovery: {protocol.get('recovery', 'N/A')}")
        print(f"Primary focus: {protocol.get('primary_focus', 'N/A')}")
        print(f"Source: {protocol.get('source', 'N/A')}")

    print(
        "\nThese are literature-based examples, "
        "not individualized exercise prescriptions."
    )
    print(
        "Training experience alone does not "
        "establish readiness for HIIT or SIT."
    )
