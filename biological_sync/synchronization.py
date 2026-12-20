
import numpy as np
import pandas as pd


def estimate_synchronization(
    mouth_df,
    audio_df,
    max_lag_seconds=1.0,
    sample_rate=25
):
    """
    Estimate temporal correspondence between
    mouth motion and audio activity using
    lag-aware cross-correlation.

    Returns:
        Dictionary containing correlation,
        estimated lag, and analysis status.
    """

    # Create common timeline
    duration = min(
        mouth_df["time"].max(),
        audio_df["time"].max()
    )

    common_time = np.arange(
        0,
        duration,
        1 / sample_rate
    )

    mouth = np.interp(
        common_time,
        mouth_df["time"],
        mouth_df["mouth_aperture"]
    )

    audio = np.interp(
        common_time,
        audio_df["time"],
        audio_df["normalized_activity"]
    )

    # Normalize signals
    def normalize(signal):
        std = np.std(signal)

        if std < 1e-8:
            return None

        return (signal - np.mean(signal)) / std

    mouth = normalize(mouth)
    audio = normalize(audio)

    if mouth is None or audio is None:
        return {
            "status": "Insufficient signal variation",
            "correlation": None,
            "estimated_lag_seconds": None
        }

    # Calculate cross-correlation
    max_lag = int(max_lag_seconds * sample_rate)

    best_corr = -np.inf
    best_lag = 0

    for lag in range(-max_lag, max_lag + 1):

        if lag < 0:
            x = mouth[-lag:]
            y = audio[:lag]

        elif lag > 0:
            x = mouth[:-lag]
            y = audio[lag:]

        else:
            x = mouth
            y = audio

        if len(x) < 3:
            continue

        corr = np.corrcoef(x, y)[0, 1]

        if np.isfinite(corr) and corr > best_corr:
            best_corr = corr
            best_lag = lag

    return {
        "status": "Analysis completed",
        "correlation": float(best_corr),
        "estimated_lag_seconds": float(
            best_lag / sample_rate
        ),
        "sample_rate": sample_rate
    }
