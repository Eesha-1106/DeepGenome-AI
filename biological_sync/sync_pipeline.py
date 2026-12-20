
import os
from pathlib import Path

from mouth_features import extract_mouth_features
from audio_activity import extract_audio_activity
from synchronization import estimate_synchronization


# Automatically locate the saved Face Landmarker model
MODULE_DIR = Path(__file__).resolve().parent

MODEL_PATH = MODULE_DIR / "face_landmarker.task"


def analyze_video_synchronization(video_path):
    """
    Complete biological synchronization pipeline.

    Input:
        video_path: Path to an MP4 video.

    Output:
        Dictionary containing mouth features,
        audio activity, synchronization result,
        and basic quality indicators.
    """

    if not os.path.exists(video_path):
        raise FileNotFoundError(
            f"Video not found: {video_path}"
        )

    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Face Landmarker model not found: {MODEL_PATH}"
        )

    # 1. Extract mouth-motion features
    mouth_df = extract_mouth_features(
        video_path=str(video_path),
        model_path=str(MODEL_PATH)
    )

    # 2. Extract audio activity
    audio_df = extract_audio_activity(
        video_path=str(video_path)
    )

    # 3. Estimate synchronization
    sync_result = estimate_synchronization(
        mouth_df,
        audio_df
    )

    # 4. Calculate quality indicators
    total_frames = len(mouth_df)

    if total_frames > 0:
        face_detection_ratio = float(
            mouth_df["face_detected"].mean()
        )

        mouth_coverage = float(
            mouth_df["mouth_aperture"].notna().mean()
        )
    else:
        face_detection_ratio = 0.0
        mouth_coverage = 0.0

    audio_valid = bool(
        len(audio_df) > 0
        and audio_df["rms_energy"].notna().all()
        and audio_df["rms_energy"].std() > 1e-6
    )

    quality_checks = {
        "total_video_frames": total_frames,
        "face_detection_ratio": face_detection_ratio,
        "mouth_measurement_coverage": mouth_coverage,
        "audio_signal_valid": audio_valid
    }

    quality_checks["basic_quality_passed"] = bool(
        face_detection_ratio >= 0.90
        and mouth_coverage >= 0.90
        and audio_valid
    )

    # 5. Return structured results
    return {
        "mouth_features": mouth_df,
        "audio_activity": audio_df,
        "synchronization": sync_result,
        "quality_checks": quality_checks
    }
