"""Voice check: the project's SVM on 34 sound features (label 1 = fake voice)."""

from __future__ import annotations

import warnings
from pathlib import Path

import numpy as np
import pandas as pd

from deepgenome.audio import RATE, loudness

COLUMNS = [f"mfcc_{i}_{s}" for i in range(1, 14) for s in ("mean", "std")] + [
    f"{name}_{s}"
    for name in ("spectral_centroid", "zero_crossing_rate", "rms", "spectral_rolloff")
    for s in ("mean", "std")
]
WINDOW, HOP = 4.0, 2.0  # seconds, for the timeline
QUIET = 0.003  # RMS below this is treated as silence


def features(samples: np.ndarray) -> pd.DataFrame:
    """Must stay identical to the features the SVM was trained on."""
    import librosa

    tables = [
        *librosa.feature.mfcc(y=samples, sr=RATE, n_mfcc=13),
        librosa.feature.spectral_centroid(y=samples, sr=RATE),
        librosa.feature.zero_crossing_rate(samples),
        librosa.feature.rms(y=samples),
        librosa.feature.spectral_rolloff(y=samples, sr=RATE),
    ]
    return pd.DataFrame([[f(t) for t in tables for f in (np.mean, np.std)]], columns=COLUMNS)


class VoiceDetector:
    """Loads the saved SVM. Pickle files can run code: only open your own."""

    def __init__(self, path: Path):
        import joblib

        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            self.model = joblib.load(path)
        self.version_warning = any("InconsistentVersion" in w.category.__name__ for w in caught)
        if not hasattr(self.model, "predict_proba"):
            raise ValueError("The voice model must be an SVM trained with probability=True")
        if [int(c) for c in self.model.classes_] != [0, 1]:
            raise ValueError("The voice model must use the labels 0 = real and 1 = fake")
        count = getattr(self.model, "n_features_in_", len(COLUMNS))
        if count != len(COLUMNS):
            raise ValueError(f"The voice model expects {count} features, not {len(COLUMNS)}")

    def probability(self, samples: np.ndarray) -> float:
        return float(self.model.predict_proba(features(samples))[0, 1])


def windows(samples: np.ndarray) -> list[tuple[float, np.ndarray]]:
    """(centre time, samples) for each stretch of sound that is not silent."""
    size, hop = int(WINDOW * RATE), int(HOP * RATE)
    parts = []
    for start in range(0, max(len(samples) - size, 0) + 1, hop):
        part = samples[start : start + size]
        if len(part) == size and loudness(part).mean() >= QUIET:
            parts.append(((start + size / 2) / RATE, part))
    return parts
