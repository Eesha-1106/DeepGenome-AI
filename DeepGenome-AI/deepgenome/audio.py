"""Sound from a video, as 16 kHz mono."""

from __future__ import annotations

import subprocess
import tempfile
from pathlib import Path

import numpy as np

RATE = 16_000


def load_audio(video: Path, max_seconds: float | None = None) -> np.ndarray | None:
    """Samples between -1 and 1, or None if the video has no sound track."""
    from scipy.io import wavfile

    probe = subprocess.run(
        ["ffprobe", "-v", "error", "-select_streams", "a", "-show_entries",
         "stream=index", "-of", "csv=p=0", str(video)],
        capture_output=True, text=True,
    )  # fmt: skip
    if probe.returncode != 0:
        raise RuntimeError(f"ffprobe could not read the file: {probe.stderr.strip()[-300:]}")
    if not probe.stdout.strip():
        return None
    with tempfile.TemporaryDirectory() as folder:
        wav = Path(folder) / "audio.wav"
        limit = ["-t", str(max_seconds)] if max_seconds else []
        done = subprocess.run(
            ["ffmpeg", "-nostdin", "-v", "error", "-y", "-i", str(video), *limit, "-vn",
             "-ac", "1", "-ar", str(RATE), "-c:a", "pcm_s16le", str(wav)],
            capture_output=True, text=True,
        )  # fmt: skip
        if done.returncode != 0:
            raise RuntimeError(f"ffmpeg could not read the sound: {done.stderr.strip()[-300:]}")
        _, samples = wavfile.read(wav)
    return samples.astype(np.float32) / 32768


def loudness(samples: np.ndarray, hop: int = 640, frame: int = 2048) -> np.ndarray:
    """RMS energy every `hop` samples. A hop of 640 gives 25 values per second."""
    padded = np.pad(samples.astype(np.float64) ** 2, frame // 2)
    total = np.concatenate([[0.0], np.cumsum(padded)])
    starts = np.arange(0, len(samples) + 1, hop)
    return np.sqrt(np.maximum(total[starts + frame] - total[starts], 0) / frame)
