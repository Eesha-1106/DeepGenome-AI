import cv2
import numpy as np
import pytest

from deepgenome.faces import N_FEATURES, Extraction, Face, encode_crop


class SquareTracker:
    """Stands in for MediaPipe: the "face" is any bright red square."""

    def __call__(self, rgb, time_ms):
        red = (rgb[..., 0] > 180) & (rgb[..., 1] < 90)
        if red.sum() < 50:
            return []
        ys, xs = np.nonzero(red)
        box = np.array([xs.min(), ys.min(), xs.max(), ys.max()], float)
        features = np.full(N_FEATURES, np.sin(time_ms / 200), np.float32)
        return [Face(box, features)]


@pytest.fixture
def tracker():
    return SquareTracker()


@pytest.fixture
def make_video(tmp_path):
    def build(position, seconds=4, fps=30, name="clip.mp4"):
        """`position(t)` gives the square's x, or None to hide it."""
        path = tmp_path / name
        writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (320, 240))
        assert writer.isOpened()
        for i in range(int(seconds * fps)):
            frame = np.full((240, 320, 3), 60, np.uint8)
            x = position(i / fps)
            if x is not None:
                cv2.rectangle(frame, (x, 80), (x + 80, 160), (0, 0, 255), -1)
            writer.write(frame)
        writer.release()
        return path

    return build


@pytest.fixture
def synthetic_cache(tmp_path):
    """A tiny prepared dataset: fakes are darker and jerkier than reals."""
    import pandas as pd

    rng = np.random.default_rng(0)
    rows = []
    for split, count in (("train", 6), ("val", 3), ("test", 3)):
        for n in range(count):
            person = f"{split}{n}"
            for method in ("original", "Deepfakes"):
                fake = int(method != "original")
                t = np.arange(100) / 25
                x = np.sin(t[:, None] * 3 + rng.random(N_FEATURES) * 6)
                x += rng.normal(0, 0.5 if fake else 0.02, x.shape)
                shade = 60 if fake else 190
                faces = [
                    np.clip(rng.normal(shade, 20, (224, 224, 3)), 0, 255).astype(np.uint8)
                    for _ in range(3)
                ]
                name = f"ffpp/{method}/{person}.npz"
                Extraction(
                    t, x.astype(np.float32), np.zeros(100, np.int32),
                    [encode_crop(f) for f in faces], np.array([0.5, 2.0, 3.5]), 4.0, False,
                ).save(tmp_path / name)  # fmt: skip
                rows.append(
                    dict(dataset="ffpp", method=method, label=fake, video=f"{person}.mp4",
                         pair=person, group=person, split=split, cache=name,
                         n_crops=3, coverage=1.0, error="")
                )  # fmt: skip
    pd.DataFrame(rows).to_csv(tmp_path / "manifest.csv", index=False)
    return tmp_path
