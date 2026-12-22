"""Analyse one video and build its evidence record."""

from __future__ import annotations

import base64
import hashlib
import json
import math
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

from deepgenome import __version__, sync, voice
from deepgenome.audio import load_audio, loudness
from deepgenome.faces import Extraction, Tracker, decode_crop, extract
from deepgenome.sequences import make_windows, merge_times

LIKELY_FAKE, LIKELY_REAL = 0.75, 0.25
MIN_FACES, MIN_COVERAGE = 8, 0.5
MIN_RUN = 3  # suspicious samples in a row that block a clean verdict

LIMITATIONS = [
    "This is an automated screening result, not proof. A trained person should review it.",
    "The visual model looks for face swaps and face reenactment. It does not detect videos "
    "that are entirely AI-generated, or edits outside the face.",
    "Heavy compression, low resolution, filters and new manipulation tools can cause errors.",
    "The voice check uses simple sound features. Background noise, music and phone recordings "
    "can mislead it.",
    "Lips may not follow the sound for ordinary reasons, such as a narrator, music or dubbing.",
    "Unusual facial movement can have ordinary causes such as illness, emotion or poor tracking.",
]
MISSING = object()  # stands for a model that was not provided


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as file:
        while block := file.read(1 << 20):
            digest.update(block)
    return digest.hexdigest()


def run_visual(data: Extraction, detector: Any) -> dict:
    if len(data.crops) == 0:
        return {"status": "not_usable", "reason": "No face was found."}
    logits = np.asarray(detector.logits([decode_crop(c) for c in data.crops]), dtype=float)
    if not np.isfinite(logits).all():
        raise ValueError("the model returned an invalid number")
    frames = np.asarray(detector.probability(logits))
    flagged = frames >= LIKELY_FAKE
    step = float(np.median(np.diff(data.crop_times))) if len(frames) > 1 else 0.0
    # Crops are samples, so each one stands for the time around it.
    spans = [
        (max(0.0, a - step / 2), min(data.duration, b + step / 2))
        for a, b in merge_times(data.crop_times, flagged, gap=step * 1.5, minimum=0.0)
    ]
    return {
        "status": "completed",
        "fake_probability": float(detector.probability(logits.mean())),
        "faces_checked": len(frames),
        "times": data.crop_times.tolist(),
        "frame_probability": frames.tolist(),
        "suspicious": spans,
    }


def run_abr(data: Extraction, detector: Any) -> dict:
    windows, stamps = make_windows(data.times, data.features, data.segment)
    if len(windows) == 0:
        return {
            "status": "not_usable",
            "reason": "ABR needs one face in view for at least 2.6 seconds without a cut.",
        }
    errors = detector.errors(windows)
    if not np.isfinite(errors).all():
        raise ValueError("the model returned an invalid number")
    # Windows overlap, so average the errors that belong to the same moment.
    keys, where = np.unique(np.round(stamps.ravel(), 3), return_inverse=True)
    per_frame = np.bincount(where, errors.ravel()) / np.bincount(where)
    percentile = detector.frame_percentile(per_frame)
    return {
        "status": "completed",
        "unusualness_percentile": detector.video_percentile(errors),
        "times": keys.tolist(),
        "frame_percentile": percentile.tolist(),
        "suspicious": merge_times(keys, percentile >= 99),
    }


def _longest_run(probabilities: list[float]) -> int:
    best = run = 0
    for p in probabilities:
        run = run + 1 if p >= LIKELY_FAKE else 0
        best = max(best, run)
    return best


def run_voice(samples: np.ndarray | None, detector: Any) -> dict:
    if samples is None:
        return {"status": "not_usable", "reason": "The video has no sound track."}
    parts = voice.windows(samples)
    if not parts:
        return {
            "status": "not_usable",
            "reason": f"Needs at least {voice.WINDOW:.0f} seconds of sound that is not silent.",
        }
    overall = detector.probability(samples)
    times = np.array([t for t, _ in parts])
    scores = np.array([detector.probability(p) for _, p in parts])
    if not np.isfinite([overall, *scores]).all():
        raise ValueError("the model returned an invalid number")
    half = voice.HOP / 2
    return {
        "status": "completed",
        "fake_probability": overall,
        "windows_checked": len(parts),
        "older_library_warning": bool(getattr(detector, "version_warning", False)),
        "times": times.tolist(),
        "window_probability": scores.tolist(),
        "suspicious": [
            (a - half, b + half)
            for a, b in merge_times(times, scores >= LIKELY_FAKE, gap=voice.HOP, minimum=0.0)
        ],
    }


def run_sync(samples: np.ndarray | None, data: Extraction) -> dict:
    if samples is None:
        return {"status": "not_usable", "reason": "The video has no sound track."}
    if data.mouth is None:
        return {"status": "not_usable", "reason": "The mouth was not measured."}
    return sync.compare(data.times, data.mouth, loudness(samples))


def decide(modules: dict, data: Extraction) -> dict:
    """Written rules, not a trained fusion model. The order matters:

    1. A strong face or voice result means "likely manipulated".
    2. Too little evidence, a partly suspicious video, a borderline score or lips that
       do not follow the sound all mean "inconclusive".
    3. Only what is left can be called clean.

    ABR is never used here. Lip-sync can block a clean result but cannot cause a
    "manipulated" one, because its threshold has not been tested on labelled videos.
    """
    visual, speech, lips = modules["visual"], modules["voice"], modules["sync"]
    names = {"visual": "face", "voice": "voice", "sync": "lip-sync"}
    used = [name for key, name in names.items() if modules[key]["status"] == "completed"]
    basis = (
        f"Based on: {', '.join(used)}. " if used else "No check could be completed. "
    ) + "The checks are combined with fixed written rules, not a trained fusion model."

    def result(verdict: str, reason: str) -> dict:
        return {"verdict": verdict, "reason": reason, "basis": basis}

    face_ok = (
        visual["status"] == "completed"
        and visual["faces_checked"] >= MIN_FACES
        and data.coverage >= MIN_COVERAGE
    )
    voice_ok = speech["status"] == "completed"
    fake_face = face_ok and visual["fake_probability"] >= LIKELY_FAKE
    fake_voice = voice_ok and speech["fake_probability"] >= LIKELY_FAKE
    if fake_face or fake_voice:
        what = "face and the voice both show" if fake_face and fake_voice else (
            "face shows" if fake_face else "voice shows"
        )  # fmt: skip
        return result("likely manipulated", f"The {what} strong signs of manipulation.")
    if not face_ok:
        if visual["status"] != "completed":
            return result("inconclusive", f"The face could not be checked. {visual['reason']}")
        return result(
            "inconclusive", "The face was not visible for enough of the video to judge it."
        )
    if _longest_run(visual["frame_probability"]) >= MIN_RUN:
        return result(
            "inconclusive",
            "Most of the video looks normal, but part of it looks manipulated. See the timeline.",
        )
    if visual["fake_probability"] > LIKELY_REAL:
        return result("inconclusive", "The face evidence points in neither direction clearly.")
    if voice_ok and speech["fake_probability"] > LIKELY_REAL:
        return result(
            "inconclusive", "The face looks normal, but the voice evidence is not clear."
        )
    if lips["status"] == "completed" and lips["finding"] != "in step":
        return result(
            "inconclusive", "The face looks normal, but the lips do not clearly follow the sound."
        )
    checked = "face and voice" if voice_ok else "face"
    return result(
        "no strong signs of manipulation",
        f"The {checked} showed few signs of manipulation. This does not prove the video is real.",
    )


def _attempt(function: Any, *inputs: Any) -> dict:
    if any(i is MISSING for i in inputs):
        return {"status": "not_available", "reason": "No trained model was provided."}
    try:
        return function(*inputs)
    except Exception as error:  # one failing module must not lose the others' evidence
        return {"status": "failed", "reason": f"{type(error).__name__}: {error}"}


def _finite(value: Any) -> Any:
    """Replace NaN and infinity with null: they are not valid JSON."""
    if isinstance(value, dict):
        return {k: _finite(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_finite(v) for v in value]
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def analyze(
    video: Path,
    tracker: Tracker,
    visual: Any = None,
    abr: Any = None,
    voice_model: Any = None,
    n_crops: int = 32,
    max_seconds: float | None = 120.0,
    model_files: dict[str, Path] | None = None,
) -> tuple[dict, list[dict]]:
    """Return the evidence record and the most suspicious faces."""
    video = Path(video)
    if not video.is_file():
        raise FileNotFoundError(f"Video not found: {video}")
    data = extract(video, tracker, n_crops=n_crops, max_seconds=max_seconds)
    modules = {
        "visual": _attempt(run_visual, data, MISSING if visual is None else visual),
        "abr": _attempt(run_abr, data, MISSING if abr is None else abr),
    }
    try:
        samples = load_audio(video, max_seconds)
        modules["voice"] = _attempt(run_voice, samples, voice_model or MISSING)
        modules["sync"] = _attempt(run_sync, samples, data)
    except (RuntimeError, OSError) as error:
        problem = {"status": "failed", "reason": f"The sound could not be read. {error}"}
        modules |= {"voice": problem, "sync": dict(problem)}
    analysed = min(data.duration, max_seconds) if max_seconds else data.duration
    notes = list(LIMITATIONS)
    if analysed < data.duration:
        notes.insert(0, f"Only the first {analysed:.0f} of {data.duration:.0f} seconds were analysed.")
    if data.multiple_faces:
        notes.insert(0, "More than one face appears. Only the main face was analysed.")
    evidence = {
        "deepgenome_version": __version__,
        "analysed_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "file": {
            "name": video.name,
            "sha256": sha256(video),
            "bytes": video.stat().st_size,
            "duration_seconds": data.duration,
            "analysed_seconds": analysed,
        },
        "models": {k: {"sha256": sha256(p)} for k, p in (model_files or {}).items()},
        "quality": {
            "face_visible": data.coverage,
            "faces_sampled": len(data.crops),
            "multiple_faces": data.multiple_faces,
        },
        "assessment": decide(modules, data),
        "modules": modules,
        "limitations": notes,
    }
    return _finite(evidence), _top_faces(data, modules["visual"])


def _top_faces(data: Extraction, visual: dict, count: int = 6) -> list[dict]:
    if visual["status"] != "completed":
        return []
    p = np.array(visual["frame_probability"])
    return [
        {
            "time": float(data.crop_times[i]),
            "probability": float(p[i]),
            "jpeg": base64.b64encode(data.crops[i].tobytes()).decode(),
        }
        for i in np.argsort(-p, kind="stable")[:count]
    ]


def write_outputs(evidence: dict, faces: list[dict], out_dir: Path) -> tuple[Path, Path]:
    from deepgenome.report import render

    out_dir.mkdir(parents=True, exist_ok=True)
    record, report = out_dir / "evidence.json", out_dir / "report.html"
    record.write_text(json.dumps(evidence, indent=2, allow_nan=False), encoding="utf-8")
    report.write_text(render(evidence, faces), encoding="utf-8")
    return record, report
