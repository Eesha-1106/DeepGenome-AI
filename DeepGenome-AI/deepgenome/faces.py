"""Decode a video once and extract everything the visual and ABR models need.

Training and inference both use `extract`, so a video is processed identically
in both cases.
"""

from __future__ import annotations

import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

import cv2
import numpy as np

LANDMARKER_URL = (
    "https://storage.googleapis.com/mediapipe-models/face_landmarker/"
    "face_landmarker/float16/1/face_landmarker.task"
)
DEFAULT_LANDMARKER = Path("models/face_landmarker.task")

FPS = 25.0
CROP_SIZE = 224
CROP_MARGIN = 0.25
N_BLENDSHAPES = 51  # MediaPipe returns 52; the constant "_neutral" one is dropped.
N_FEATURES = N_BLENDSHAPES + 3  # + pitch, yaw, roll


@dataclass
class Face:
    box: np.ndarray  # x1, y1, x2, y2 in pixels
    features: np.ndarray  # (N_FEATURES,)
    mouth: float = float("nan")  # lip gap divided by face height


class Tracker(Protocol):
    def __call__(self, rgb: np.ndarray, time_ms: int) -> list[Face]: ...


@dataclass
class Extraction:
    times: np.ndarray  # (T,) seconds
    features: np.ndarray  # (T, N_FEATURES), NaN where no face was found
    segment: np.ndarray  # (T,) increases at every cut or change of face; -1 = no face
    crops: list[np.ndarray]  # JPEG-encoded face crops
    crop_times: np.ndarray  # (K,)
    duration: float
    multiple_faces: bool
    mouth: np.ndarray | None = None  # (T,) for lip-sync; not kept in the training cache

    @property
    def coverage(self) -> float:
        """Share of analysed frames in which a face was found."""
        return float((self.segment >= 0).mean()) if len(self.segment) else 0.0

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        sizes = np.array([len(c) for c in self.crops], dtype=np.int64)
        data = np.concatenate(self.crops) if self.crops else np.zeros(0, np.uint8)
        tmp = path.with_suffix(".tmp.npz")
        np.savez(
            tmp,
            times=self.times,
            features=self.features,
            segment=self.segment,
            crop_data=data,
            crop_ends=np.cumsum(sizes),
            crop_times=self.crop_times,
            duration=self.duration,
            multiple_faces=self.multiple_faces,
        )
        tmp.replace(path)  # atomic, so an interrupted run never leaves half a file


def decode_crop(jpeg: np.ndarray) -> np.ndarray:
    image = cv2.imdecode(jpeg, cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError("Damaged face crop in cache")
    return cv2.cvtColor(image, cv2.COLOR_BGR2RGB)


def load_crops(path: str | Path, indices: list[int] | None = None) -> list[np.ndarray]:
    """Read RGB crops from a cache file. `indices` wrap around if out of range."""
    with np.load(path) as z:
        ends, data = z["crop_ends"], z["crop_data"]
    starts = np.concatenate([[0], ends[:-1]]).astype(int)
    wanted = range(len(ends)) if indices is None else [i % len(ends) for i in indices]
    return [decode_crop(data[starts[i] : ends[i]]) for i in wanted]


def download_landmarker(path: Path = DEFAULT_LANDMARKER) -> Path:
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".part")
        urllib.request.urlretrieve(LANDMARKER_URL, tmp)
        tmp.replace(path)
    return path


class MediaPipeTracker:
    """MediaPipe Face Landmarker. Create one per video: it keeps tracking state."""

    def __init__(self, model_path: Path = DEFAULT_LANDMARKER, max_faces: int = 2):
        if not Path(model_path).exists():
            raise FileNotFoundError(
                f"{model_path} not found. Run: deepgenome download-landmarker"
            )
        import mediapipe as mp
        from mediapipe.tasks.python import BaseOptions, vision

        self._mp = mp
        self._landmarker = vision.FaceLandmarker.create_from_options(
            vision.FaceLandmarkerOptions(
                base_options=BaseOptions(model_asset_path=str(model_path)),
                running_mode=vision.RunningMode.VIDEO,
                num_faces=max_faces,
                output_face_blendshapes=True,
                output_facial_transformation_matrixes=True,
            )
        )

    def __call__(self, rgb: np.ndarray, time_ms: int) -> list[Face]:
        image = self._mp.Image(image_format=self._mp.ImageFormat.SRGB, data=rgb)
        result = self._landmarker.detect_for_video(image, time_ms)
        height, width = rgb.shape[:2]
        faces = []
        for points, shapes, matrix in zip(
            result.face_landmarks,
            result.face_blendshapes,
            result.facial_transformation_matrixes,
        ):
            xy = np.array([[p.x * width, p.y * height] for p in points])
            blend = [s.score for s in shapes if s.category_name != "_neutral"]
            box = np.concatenate([xy.min(0), xy.max(0)])
            height_of_face = abs(xy[152, 1] - xy[10, 1])
            mouth = abs(xy[14, 1] - xy[13, 1]) / height_of_face if height_of_face else np.nan
            signals = np.array(blend + pose_angles(matrix), np.float32)
            faces.append(Face(box, signals, float(mouth)))
        return faces

    def close(self) -> None:
        self._landmarker.close()


def pose_angles(matrix: np.ndarray) -> list[float]:
    """Pitch, yaw and roll in degrees from a 4x4 facial transformation matrix."""
    from scipy.spatial.transform import Rotation

    rotation = np.asarray(matrix, dtype=float)[:3, :3]
    rotation = rotation / np.linalg.norm(rotation, axis=0, keepdims=True)
    yaw, pitch, roll = Rotation.from_matrix(rotation).as_euler("YXZ", degrees=True)
    return [pitch, yaw, roll]


def iou(a: np.ndarray, b: np.ndarray) -> float:
    w = min(a[2], b[2]) - max(a[0], b[0])
    h = min(a[3], b[3]) - max(a[1], b[1])
    if w <= 0 or h <= 0:
        return 0.0
    area = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1])
    return float(w * h / (area - w * h))


def crop_face(rgb: np.ndarray, box: np.ndarray, size: int = CROP_SIZE) -> np.ndarray:
    """Square crop around the face. Edges are padded, so faces are never stretched."""
    centre = ((box[0] + box[2]) / 2, (box[1] + box[3]) / 2)
    side = max(box[2] - box[0], box[3] - box[1]) * (1 + 2 * CROP_MARGIN)
    side = max(int(round(side)), 2)
    x, y = int(round(centre[0] - side / 2)), int(round(centre[1] - side / 2))
    height, width = rgb.shape[:2]
    pad = max(0, -x, -y, x + side - width, y + side - height)
    if pad:
        rgb = cv2.copyMakeBorder(rgb, pad, pad, pad, pad, cv2.BORDER_REPLICATE)
    patch = rgb[y + pad : y + pad + side, x + pad : x + pad + side]
    interpolation = cv2.INTER_AREA if side > size else cv2.INTER_CUBIC
    return cv2.resize(patch, (size, size), interpolation=interpolation)


def encode_crop(rgb: np.ndarray) -> np.ndarray:
    ok, data = cv2.imencode(
        ".jpg", cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 95]
    )
    if not ok:
        raise RuntimeError("Could not encode face crop")
    return data.ravel()


def extract(
    video: str | Path,
    tracker: Tracker,
    n_crops: int = 16,
    max_seconds: float | None = 12.0,
) -> Extraction:
    """Track the main face and collect ABR features plus evenly spaced face crops."""
    capture = cv2.VideoCapture(str(video))
    if not capture.isOpened():
        raise ValueError(f"Cannot open video: {video}")
    native = capture.get(cv2.CAP_PROP_FPS)
    native = native if native and np.isfinite(native) and native > 0 else FPS
    count = capture.get(cv2.CAP_PROP_FRAME_COUNT)
    duration = count / native if count > 0 else (max_seconds or 0.0)
    span = min(duration, max_seconds) if max_seconds else duration
    slots = (np.arange(n_crops) + 0.5) * span / n_crops  # one crop wanted per slot

    times, features, segments, crops, crop_times = [], [], [], [], []
    mouth: list[float] = []
    previous, segment, last_seen, multiple = None, -1, -1.0, False
    next_time, slot, index = 0.0, 0, 0
    try:
        while True:
            time = index / native
            if max_seconds and time >= max_seconds:
                break
            if not capture.grab():
                break
            index += 1
            if time + 1e-6 < next_time:
                continue
            next_time = max(next_time + 1 / FPS, time)
            ok, frame = capture.retrieve()
            if not ok:
                continue
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            faces = tracker(rgb, int(round(time * 1000)))
            multiple |= len(faces) > 1
            times.append(time)
            if not faces:
                features.append(np.full(N_FEATURES, np.nan, np.float32))
                segments.append(-1)
                mouth.append(np.nan)
                continue

            face = max(
                faces,
                key=lambda f: (
                    iou(f.box, previous) if previous is not None else 0.0,
                    (f.box[2] - f.box[0]) * (f.box[3] - f.box[1]),
                ),
            )
            if previous is None or iou(face.box, previous) < 0.2 or time - last_seen > 0.5:
                segment += 1  # scene cut, new person, or face lost for a while
            previous, last_seen = face.box, time
            features.append(face.features)
            segments.append(segment)
            mouth.append(face.mouth)

            if slot < n_crops and time >= slots[slot]:
                crops.append(encode_crop(crop_face(rgb, face.box)))
                crop_times.append(time)
                while slot < n_crops and time >= slots[slot]:
                    slot += 1
    finally:
        capture.release()

    if not times:
        raise ValueError(f"No readable frames: {video}")
    return Extraction(
        times=np.array(times, np.float64),
        features=np.stack(features),
        segment=np.array(segments, np.int32),
        crops=crops,
        crop_times=np.array(crop_times, np.float64),
        duration=float(duration or times[-1]),
        multiple_faces=multiple,
        mouth=np.array(mouth, np.float64),
    )
