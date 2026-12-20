
import cv2
import mediapipe as mp
import numpy as np
import pandas as pd

from mediapipe.tasks import python
from mediapipe.tasks.python import vision


def extract_mouth_features(
    video_path,
    model_path="face_landmarker.task",
    sample_every_n_frames=1
):
    """
    Extract normalized mouth-opening measurements
    from a video using MediaPipe Face Landmarker.

    Returns:
        DataFrame containing frame, time,
        mouth_aperture and face_detected.
    """

    if sample_every_n_frames < 1:
        raise ValueError("sample_every_n_frames must be >= 1")

    base_options = python.BaseOptions(
        model_asset_path=model_path
    )

    options = vision.FaceLandmarkerOptions(
        base_options=base_options,
        num_faces=1
    )

    landmarker = vision.FaceLandmarker.create_from_options(
        options
    )

    cap = cv2.VideoCapture(video_path)

    if not cap.isOpened():
        landmarker.close()
        raise ValueError(f"Cannot open video: {video_path}")

    fps = cap.get(cv2.CAP_PROP_FPS)

    if not fps or fps <= 0:
        cap.release()
        landmarker.close()
        raise ValueError("Invalid video FPS")

    records = []
    frame_number = 0

    try:
        while True:
            ret, frame = cap.read()

            if not ret:
                break

            if frame_number % sample_every_n_frames == 0:

                rgb_frame = cv2.cvtColor(
                    frame, cv2.COLOR_BGR2RGB
                )

                mp_image = mp.Image(
                    image_format=mp.ImageFormat.SRGB,
                    data=rgb_frame
                )

                result = landmarker.detect(mp_image)

                mouth_aperture = np.nan
                face_detected = False

                if result.face_landmarks:
                    landmarks = result.face_landmarks[0]

                    upper_lip = landmarks[13]
                    lower_lip = landmarks[14]

                    forehead = landmarks[10]
                    chin = landmarks[152]

                    mouth_distance = abs(
                        lower_lip.y - upper_lip.y
                    )

                    face_height = abs(
                        chin.y - forehead.y
                    )

                    if face_height > 0:
                        mouth_aperture = (
                            mouth_distance / face_height
                        )
                        face_detected = True

                records.append({
                    "frame": frame_number,
                    "time": frame_number / fps,
                    "mouth_aperture": mouth_aperture,
                    "face_detected": face_detected
                })

            frame_number += 1

    finally:
        cap.release()
        landmarker.close()

    return pd.DataFrame(records)
