
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np
import pandas as pd
import tensorflow as tf

from mediapipe.tasks import python
from mediapipe.tasks.python import vision


# --------------------------------------------------
# CONFIGURATION
# --------------------------------------------------

MODULE_DIR = Path(__file__).resolve().parent
PROJECT_DIR = MODULE_DIR.parent

FACE_LANDMARKER_PATH = (
    PROJECT_DIR / "biological_sync" / "face_landmarker.task"
)

VISUAL_MODEL_PATH = (
    MODULE_DIR / "efficientnet_visual_best.keras"
)

IMAGE_SIZE = (224, 224)
FRAME_FRACTIONS = [0.2, 0.5, 0.8]


# --------------------------------------------------
# LOAD MODEL
# --------------------------------------------------

def load_visual_model():

    if not VISUAL_MODEL_PATH.exists():
        raise FileNotFoundError(VISUAL_MODEL_PATH)

    return tf.keras.models.load_model(
        str(VISUAL_MODEL_PATH)
    )


# --------------------------------------------------
# EXTRACT FACE CROPS
# --------------------------------------------------

def extract_face_crops(video_path):

    base_options = python.BaseOptions(
        model_asset_path=str(FACE_LANDMARKER_PATH)
    )

    options = vision.FaceLandmarkerOptions(
        base_options=base_options,
        running_mode=vision.RunningMode.IMAGE,
        num_faces=1
    )

    crops = []
    failures = []

    with vision.FaceLandmarker.create_from_options(options) as detector:

        cap = cv2.VideoCapture(str(video_path))

        if not cap.isOpened():
            raise ValueError(f"Cannot open video: {video_path}")

        total_frames = int(
            cap.get(cv2.CAP_PROP_FRAME_COUNT)
        )

        if total_frames <= 0:
            cap.release()
            raise ValueError("Video contains no readable frames")

        try:
            for frame_idx, fraction in enumerate(FRAME_FRACTIONS):

                frame_number = int(total_frames * fraction)

                cap.set(
                    cv2.CAP_PROP_POS_FRAMES,
                    frame_number
                )

                ret, frame = cap.read()

                if not ret:
                    failures.append(frame_number)
                    continue

                rgb = cv2.cvtColor(
                    frame,
                    cv2.COLOR_BGR2RGB
                )

                mp_image = mp.Image(
                    image_format=mp.ImageFormat.SRGB,
                    data=rgb
                )

                result = detector.detect(mp_image)

                if not result.face_landmarks:
                    failures.append(frame_number)
                    continue

                landmarks = result.face_landmarks[0]

                h, w = rgb.shape[:2]

                xs = [int(p.x * w) for p in landmarks]
                ys = [int(p.y * h) for p in landmarks]

                x1, x2 = min(xs), max(xs)
                y1, y2 = min(ys), max(ys)

                pad = int(max(x2-x1, y2-y1) * 0.20)
                side = max(x2-x1, y2-y1) + 2*pad

                cx = (x1+x2)//2
                cy = (y1+y2)//2

                x1 = max(0, cx-side//2)
                y1 = max(0, cy-side//2)
                x2 = min(w, x1+side)
                y2 = min(h, y1+side)

                face = rgb[y1:y2, x1:x2]

                if face.size == 0:
                    failures.append(frame_number)
                    continue

                face = cv2.resize(
                    face,
                    IMAGE_SIZE
                )

                crops.append({
                    "frame_number": frame_number,
                    "image": face
                })

        finally:
            cap.release()

    return crops, failures


# --------------------------------------------------
# VISUAL PREDICTION
# --------------------------------------------------

def predict_visual(video_path, model=None, threshold=0.32):

    if model is None:
        model = load_visual_model()

    crops, failures = extract_face_crops(video_path)

    if not crops:
        return {
            "status": "failed",
            "reason": "No usable face crops detected",
            "frames_analyzed": 0,
            "failed_frames": failures
        }

    images = np.array([
        crop["image"] for crop in crops
    ], dtype=np.float32)

    probabilities = model.predict(
        images,
        verbose=0
    ).reshape(-1)

    video_probability = float(
        np.mean(probabilities)
    )

    prediction = (
        "Fake" if video_probability >= threshold
        else "Real"
    )

    return {
        "status": "completed",
        "predicted_label": prediction,
        "fake_probability": video_probability,
        "threshold": threshold,
        "frames_analyzed": len(crops),
        "failed_frames": failures,
        "frame_results": [
            {
                "frame_number": crop["frame_number"],
                "fake_probability": float(probability)
            }
            for crop, probability in zip(crops, probabilities)
        ]
    }
