
import librosa
import numpy as np
import pandas as pd

def extract_audio_features(audio_path):
    y, sr = librosa.load(audio_path, sr=16000, mono=True)

    mfcc = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=13)
    centroid = librosa.feature.spectral_centroid(y=y, sr=sr)
    zcr = librosa.feature.zero_crossing_rate(y)
    rms = librosa.feature.rms(y=y)
    rolloff = librosa.feature.spectral_rolloff(y=y, sr=sr)

    features = {}

    for i in range(13):
        features[f"mfcc_{i+1}_mean"] = np.mean(mfcc[i])
        features[f"mfcc_{i+1}_std"] = np.std(mfcc[i])

    features["spectral_centroid_mean"] = np.mean(centroid)
    features["spectral_centroid_std"] = np.std(centroid)
    features["zero_crossing_rate_mean"] = np.mean(zcr)
    features["zero_crossing_rate_std"] = np.std(zcr)
    features["rms_mean"] = np.mean(rms)
    features["rms_std"] = np.std(rms)
    features["spectral_rolloff_mean"] = np.mean(rolloff)
    features["spectral_rolloff_std"] = np.std(rolloff)

    return pd.DataFrame([features])
