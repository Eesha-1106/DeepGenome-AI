
import subprocess
import tempfile
import os

import numpy as np
import pandas as pd
import librosa


def extract_audio_activity(
    video_path,
    sample_rate=16000,
    hop_length=640
):
    """
    Extract an energy-based audio activity signal
    from the audio track embedded in an MP4 video.

    Returns:
        DataFrame containing time, rms_energy,
        and normalized_activity.
    """

    if not os.path.exists(video_path):
        raise FileNotFoundError(video_path)

    with tempfile.TemporaryDirectory() as temp_dir:

        audio_path = os.path.join(temp_dir, "audio.wav")

        command = [
            "ffmpeg",
            "-y",
            "-i", video_path,
            "-vn",
            "-ac", "1",
            "-ar", str(sample_rate),
            "-c:a", "pcm_s16le",
            audio_path
        ]

        process = subprocess.run(
            command,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE
        )

        if process.returncode != 0:
            raise RuntimeError(
                process.stderr.decode(
                    errors="replace"
                )
            )

        audio, sr = librosa.load(
            audio_path,
            sr=sample_rate,
            mono=True
        )

    if len(audio) == 0:
        raise ValueError("Extracted audio is empty")

    rms = librosa.feature.rms(
        y=audio,
        frame_length=2048,
        hop_length=hop_length
    )[0]

    times = librosa.frames_to_time(
        np.arange(len(rms)),
        sr=sample_rate,
        hop_length=hop_length
    )

    max_rms = np.max(rms)

    if max_rms > 0:
        normalized_activity = rms / max_rms
    else:
        normalized_activity = np.zeros_like(rms)

    return pd.DataFrame({
        "time": times,
        "rms_energy": rms,
        "normalized_activity": normalized_activity
    })
