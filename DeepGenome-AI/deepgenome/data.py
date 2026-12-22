"""Dataset manifests, leak-free splits and preprocessing."""

from __future__ import annotations

import hashlib
import re
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd

from deepgenome.faces import MediaPipeTracker, extract

# DeepFakeDetection is left out: its videos use different actors whose real
# footage is not in this dataset, so a model could learn the actors instead.
FF_METHODS = ["Deepfakes", "Face2Face", "FaceShifter", "FaceSwap", "NeuralTextures"]
COLUMNS = ["dataset", "method", "label", "video", "pair", "group", "split"]


def assign_split(group: str) -> str:
    """Stable 72/14/14 split. The same group always lands in the same split."""
    bucket = int(hashlib.sha256(group.encode()).hexdigest(), 16) % 100
    return "train" if bucket < 72 else "val" if bucket < 86 else "test"


def _components(pairs: list[tuple[str, str]], ids: set[str]) -> dict[str, str]:
    """Union-find: every identity linked by a fake gets the same group name."""
    parent = {i: i for i in ids}

    def find(i: str) -> str:
        parent.setdefault(i, i)
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for a, b in pairs:
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[max(ra, rb)] = min(ra, rb)
    return {i: find(i) for i in list(parent)}


def ff_manifest(root: Path) -> pd.DataFrame:
    """FaceForensics++: `original/000.mp4` and `<method>/000_003.mp4`.

    A fake contains two people (target_source). Both must be in the same split,
    otherwise test faces leak into training.
    """
    reals = sorted((root / "original").glob("*.mp4"))
    if not reals:
        raise FileNotFoundError(f"No videos in {root / 'original'}")
    fakes = []
    for method in FF_METHODS:
        for path in sorted((root / method).glob("*.mp4")):
            match = re.fullmatch(r"(\d+)_(\d+)", path.stem)
            if match:
                fakes.append((method, path, match[1], match[2]))
    groups = _components([(t, s) for _, _, t, s in fakes], {p.stem for p in reals})
    rows = [("ffpp", "original", 0, p, p.stem, groups[p.stem]) for p in reals]
    rows += [("ffpp", m, 1, p, target, groups[target]) for m, p, target, _ in fakes]
    return _frame([(*r, assign_split(r[-1])) for r in rows])


def celebdf_manifest(root: Path) -> pd.DataFrame:
    """Official Celeb-DF test list. Used only for testing, never for training."""
    listing = root / "List_of_testing_videos.txt"
    rows = []
    for line in listing.read_text().splitlines():
        if not line.strip():
            continue
        is_real, name = line.split(maxsplit=1)
        path = root / name.strip()
        person = path.stem.split("_")[0]
        group = person if person.startswith("id") else f"yt{path.stem}"
        rows.append(
            ("celebdf", path.parent.name, 1 - int(is_real), path, path.stem, group, "test")
        )
    return _frame(rows)


def _frame(rows: list[tuple]) -> pd.DataFrame:
    frame = pd.DataFrame(rows, columns=COLUMNS)
    frame["video"] = frame["video"].astype(str)
    return frame


def limit_groups(frame: pd.DataFrame, per_split: int) -> pd.DataFrame:
    """Keep a few whole groups per split, for a quick trial run."""
    keep = (
        frame.drop_duplicates(["split", "group"]).groupby("split").head(per_split)["group"]
    )
    return frame[frame["group"].isin(keep)].reset_index(drop=True)


def _prepare_one(row: dict, out: str, landmarker: str, n_crops: int) -> dict:
    target = Path(out)
    try:
        if not target.exists():
            tracker = MediaPipeTracker(Path(landmarker))
            try:
                extract(row["video"], tracker, n_crops=n_crops).save(target)
            finally:
                tracker.close()
        with np.load(target) as z:
            n, coverage = len(z["crop_ends"]), float((z["segment"] >= 0).mean())
        return {"n_crops": n, "coverage": coverage, "error": ""}
    except Exception as error:  # one broken video must not stop the whole job
        return {"n_crops": 0, "coverage": 0.0, "error": f"{type(error).__name__}: {error}"}


def prepare(
    manifest: pd.DataFrame,
    out_dir: Path,
    landmarker: Path,
    n_crops: int = 16,
    workers: int = 4,
) -> pd.DataFrame:
    """Process every video into a small cache file. Safe to stop and resume."""
    out_dir.mkdir(parents=True, exist_ok=True)
    frame = manifest.copy().reset_index(drop=True)
    frame["cache"] = [
        f"{r.dataset}/{r.method}/{Path(r.video).stem}.npz" for r in frame.itertuples()
    ]
    results: dict[int, dict] = {}
    with ProcessPoolExecutor(workers) as pool:
        jobs = {
            pool.submit(
                _prepare_one, row, str(out_dir / row["cache"]), str(landmarker), n_crops
            ): i
            for i, row in enumerate(frame.to_dict("records"))
        }
        for done, job in enumerate(as_completed(jobs), 1):
            results[jobs[job]] = job.result()
            if done % 100 == 0 or done == len(jobs):
                print(f"{done}/{len(jobs)} videos processed", flush=True)
    frame = frame.join(pd.DataFrame.from_dict(results, orient="index"))
    frame.to_csv(out_dir / "manifest.csv", index=False)
    failed = int((frame["error"] != "").sum())
    print(f"Finished: {len(frame) - failed} usable, {failed} failed")
    return frame


def load_manifest(cache_dir: Path, min_crops: int = 1) -> pd.DataFrame:
    text = {"pair": str, "group": str, "error": str}
    frame = pd.read_csv(cache_dir / "manifest.csv", dtype=text, keep_default_na=False)
    for column in ("n_crops", "label"):
        frame[column] = frame[column].astype(int)
    frame = frame[(frame["error"] == "") & (frame["n_crops"] >= min_crops)].copy()
    frame["cache"] = [str(cache_dir / c) for c in frame["cache"]]
    return frame.reset_index(drop=True)
