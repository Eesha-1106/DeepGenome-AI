
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np
import pandas as pd

from mediapipe.tasks import python
from mediapipe.tasks.python import vision


# --------------------------------------------------
# CONFIGURATION
# --------------------------------------------------

ABR_MODEL_PATH = (
    Path(__file__).resolve().parent.parent
    / "biological_sync"
    / "face_landmarker.task"
)

ABR_FEATURE_COLUMNS = [
    "left_eye_open",
    "right_eye_open",
    "mouth_open",
    "left_brow_eye",
    "right_brow_eye",
    "nose_x",
    "nose_y"
]


# --------------------------------------------------
# DISTANCE CALCULATION
# --------------------------------------------------

def calculate_distance(p1, p2):
    return np.linalg.norm(
        np.array(p1) - np.array(p2)
    )


# --------------------------------------------------
# ABR FEATURE EXTRACTION
# --------------------------------------------------

def extract_abr_features(video_path, sample_every_n_frames=3):

    base_options = python.BaseOptions(
        model_asset_path=str(ABR_MODEL_PATH)
    )

    options = vision.FaceLandmarkerOptions(
        base_options=base_options,
        running_mode=vision.RunningMode.VIDEO,
        num_faces=1
    )

    landmarker = vision.FaceLandmarker.create_from_options(options)

    cap = cv2.VideoCapture(str(video_path))

    if not cap.isOpened():
        landmarker.close()
        raise ValueError(f"Cannot open video: {video_path}")

    fps = cap.get(cv2.CAP_PROP_FPS)

    if not fps or fps <= 0:
        fps = 25.0

    features = []
    frame_idx = 0

    try:
        while True:
            success, frame = cap.read()

            if not success:
                break

            if frame_idx % sample_every_n_frames == 0:

                rgb = cv2.cvtColor(
                    frame,
                    cv2.COLOR_BGR2RGB
                )

                mp_image = mp.Image(
                    image_format=mp.ImageFormat.SRGB,
                    data=rgb
                )

                timestamp_ms = int(frame_idx * 1000 / fps)

                result = landmarker.detect_for_video(
                    mp_image,
                    timestamp_ms
                )

                if result.face_landmarks:
                    lm = result.face_landmarks[0]

                    def point(index):
                        return np.array([
                            lm[index].x,
                            lm[index].y
                        ])

                    left_eye = calculate_distance(
                        point(159), point(145)
                    )

                    right_eye = calculate_distance(
                        point(386), point(374)
                    )

                    mouth_open = calculate_distance(
                        point(13), point(14)
                    )

                    left_brow = calculate_distance(
                        point(105), point(159)
                    )

                    right_brow = calculate_distance(
                        point(334), point(386)
                    )

                    nose = point(1)

                    face_center = (
                        point(10) + point(152)
                    ) / 2

                    face_scale = calculate_distance(
                        point(10), point(152)
                    )

                    if face_scale > 1e-6:

                        nose_relative = (
                            nose - face_center
                        ) / face_scale

                        features.append({
                            "frame": frame_idx,
                            "time": frame_idx / fps,
                            "left_eye_open": left_eye / face_scale,
                            "right_eye_open": right_eye / face_scale,
                            "mouth_open": mouth_open / face_scale,
                            "left_brow_eye": left_brow / face_scale,
                            "right_brow_eye": right_brow / face_scale,
                            "nose_x": nose_relative[0],
                            "nose_y": nose_relative[1]
                        })

            frame_idx += 1

    finally:
        cap.release()
        landmarker.close()

    return pd.DataFrame(features)


# --------------------------------------------------
# ABR SEQUENCE CREATION
# --------------------------------------------------

def create_abr_sequences(feature_df, sequence_length=30):

    data = feature_df[
        ABR_FEATURE_COLUMNS
    ].values.astype(np.float32)

    sequences = []

    for start in range(
        0,
        len(data) - sequence_length + 1,
        sequence_length
    ):

        sequence = data[
            start:start + sequence_length
        ]

        sequences.append(sequence)

    if not sequences:
        return np.empty((
            0,
            sequence_length,
            len(ABR_FEATURE_COLUMNS)
        ))

    return np.array(sequences)
