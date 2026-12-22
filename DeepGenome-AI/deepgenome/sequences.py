"""ABR signal handling: windows, masks and anomaly scores. NumPy only."""

from __future__ import annotations

import numpy as np

from deepgenome.faces import FPS

WINDOW = 64  # frames, about 2.6 seconds
STRIDE = 16
SPAN = 8  # frames hidden at a time
PASSES = 4  # scoring passes; together they hide every frame exactly once
MAX_GAP = 0.2  # seconds without a face that may be filled by interpolation


def make_windows(
    times: np.ndarray, features: np.ndarray, segment: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Resample to a steady 25 fps and cut windows that never cross a scene cut.

    Returns windows (N, WINDOW, F) and frame times (N, WINDOW).
    """
    windows, stamps = [], []
    for name in np.unique(segment[segment >= 0]):
        rows = np.flatnonzero(segment == name)
        breaks = np.flatnonzero(np.diff(times[rows]) > MAX_GAP) + 1
        for run in np.split(rows, breaks):
            t = times[run]
            count = int(np.floor((t[-1] - t[0]) * FPS + 1e-6)) + 1
            if count < WINDOW:
                continue
            grid = t[0] + np.arange(count) / FPS
            values = np.stack(
                [np.interp(grid, t, column) for column in features[run].T], axis=1
            )
            starts = list(range(0, count - WINDOW + 1, STRIDE))
            if starts[-1] != count - WINDOW:
                starts.append(count - WINDOW)
            for s in starts:
                windows.append(values[s : s + WINDOW])
                stamps.append(grid[s : s + WINDOW])
    if not windows:
        return np.zeros((0, WINDOW, features.shape[1]), np.float32), np.zeros((0, WINDOW))
    return np.stack(windows).astype(np.float32), np.stack(stamps)


def random_masks(n: int, rng: np.random.Generator) -> np.ndarray:
    """Training masks: hide 2 of the 8 spans in every window. True = hidden."""
    spans = WINDOW // SPAN
    order = np.argsort(rng.random((n, spans)), axis=1) < spans // PASSES
    return np.repeat(order, SPAN, axis=1)


def scoring_masks() -> np.ndarray:
    """(PASSES, WINDOW). Every frame is hidden in exactly one pass."""
    span = np.arange(WINDOW) // SPAN
    return np.stack([span % PASSES == k for k in range(PASSES)])


def interpolation_baseline(windows: np.ndarray) -> np.ndarray:
    """Fill hidden spans with straight lines. ABR is only useful if it beats this."""
    output = np.empty_like(windows)
    frames = np.arange(WINDOW)
    for hidden in scoring_masks():
        for n, window in enumerate(windows):
            for f in range(window.shape[1]):
                output[n, hidden, f] = np.interp(
                    frames[hidden], frames[~hidden], window[~hidden, f]
                )
    return output


def frame_errors(windows: np.ndarray, rebuilt: np.ndarray, scale: np.ndarray) -> np.ndarray:
    """Error per frame. `scale` is each feature's usual error on real videos, so
    a naturally jumpy feature such as blinking does not dominate."""
    return ((windows - rebuilt) ** 2 / scale).mean(-1)


def video_score(errors: np.ndarray) -> float:
    """Mean of the worst 20% of frames, since manipulation may be brief."""
    flat = np.sort(errors.ravel())
    return float(flat[-max(1, len(flat) // 5) :].mean())


def percentile_of(value: float | np.ndarray, reference: np.ndarray) -> np.ndarray:
    """Share of real reference videos (or frames) scoring below `value`, 0-100."""
    ordered = np.sort(reference)
    return 100.0 * np.searchsorted(ordered, value) / len(ordered)


def merge_times(
    times: np.ndarray, flagged: np.ndarray, gap: float = 0.4, minimum: float = 0.2
) -> list[tuple[float, float]]:
    """Join flagged moments into (start, end) intervals."""
    intervals: list[list[float]] = []
    for t in np.sort(np.asarray(times)[np.asarray(flagged, bool)]):
        if intervals and t - intervals[-1][1] <= gap:
            intervals[-1][1] = float(t)
        else:
            intervals.append([float(t), float(t)])
    return [(a, b) for a, b in intervals if b - a >= minimum - 1e-6]
