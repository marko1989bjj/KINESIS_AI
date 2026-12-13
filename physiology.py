def heart_rate_reserve(hr_max, hr_rest):
    if hr_max <= hr_rest:
        raise ValueError("Invalid maximum heart rate.")

    return hr_max - hr_rest


def exercise_intensity(hr_exercise, hr_max, hr_rest):
    hrr = heart_rate_reserve(hr_max, hr_rest)

    if hr_exercise < hr_rest or hr_exercise > hr_max:
        raise ValueError("Invalid exercise heart rate.")

    return (hr_exercise - hr_rest) / hrr * 100


def target_heart_rate(hr_max, hr_rest, intensity):
    if intensity < 0 or intensity > 100:
        raise ValueError("Invalid exercise intensity.")

    hrr = heart_rate_reserve(hr_max, hr_rest)

    return hr_rest + (intensity / 100) * hrr


def heart_rate_recovery(hr_end, hr_after_60s):
    if hr_end <= 0 or hr_after_60s <= 0:
        raise ValueError("Heart rate must be positive.")

    if hr_after_60s > hr_end:
        raise ValueError("Invalid recovery heart rate.")

    return hr_end - hr_after_60s