
def heart_rate_reserve(hr_max, hr_rest):
    """Calculate heart rate reserve (HRR)."""
    if hr_max <= hr_rest:
        raise ValueError("Maximum heart rate must exceed resting heart rate.")

    return hr_max - hr_rest


def exercise_intensity(hr_exercise, hr_max, hr_rest):
    """Calculate exercise intensity as percentage of HRR."""
    hrr = heart_rate_reserve(hr_max, hr_rest)

    if not hr_rest <= hr_exercise <= hr_max:
        raise ValueError("Exercise heart rate must be between resting and maximum heart rate.")

    return (hr_exercise - hr_rest) / hrr * 100


def target_heart_rate(hr_max, hr_rest, intensity):
    """Calculate target heart rate using the Karvonen method."""
    if not 0 <= intensity <= 100:
        raise ValueError("Intensity must be between 0 and 100 percent.")

    hrr = heart_rate_reserve(hr_max, hr_rest)

    return hr_rest + (intensity / 100) * hrr



def heart_rate_recovery(hr_end, hr_after_60s):
    """
    Calculate heart rate recovery after 60 seconds.

    HRR1 = HR at exercise cessation - HR after 60 seconds
    """
    if hr_end <= 0 or hr_after_60s <= 0:
        raise ValueError("Heart rate values must be positive.")

    if hr_after_60s > hr_end:
        raise ValueError(
            "Heart rate after 60 seconds cannot exceed "
            "heart rate at exercise cessation for this calculation."
        )

    return hr_end - hr_after_60s



if __name__ == "__main__":
    hr_max = 190
    hr_rest = 55
    hr_exercise = 155

    print("KINESIS AI - Physiological Calculations")
    print("-" * 40)

    print(f"Heart Rate Reserve: {heart_rate_reserve(hr_max, hr_rest)} bpm")
    print(f"Exercise Intensity: {exercise_intensity(hr_exercise, hr_max, hr_rest):.1f}% HRR")
    print(f"Target HR at 70% HRR: {target_heart_rate(hr_max, hr_rest, 70):.1f} bpm")
