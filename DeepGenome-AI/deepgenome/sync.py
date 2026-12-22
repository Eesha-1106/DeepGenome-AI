"""Lip-sync check: does the mouth open and close in step with the sound?

Builds on the project's mouth-opening and loudness correlation. Trying many time
shifts always finds *some* correlation, so the result is compared with what the same
video gives when its sound is deliberately moved out of place.
"""

from __future__ import annotations

import numpy as np

from deepgenome.faces import FPS

MAX_LAG = 1.0  # seconds searched in each direction
IN_STEP = 0.2  # a shift this small is ordinary recording delay
MIN_SECONDS = 6.0
MIN_SHIFT = 2.0  # how far the sound is moved to measure chance
CLEAR = 95.0  # percentile against chance that counts as a clear match


def best_match(mouth: np.ndarray, sound: np.ndarray) -> tuple[float, float]:
    """Highest correlation over all shifts, and that shift in seconds.

    Positive means the sound comes after the mouth. NaN marks moments with no face.
    """
    limit = int(MAX_LAG * FPS)
    n = len(mouth)
    best, best_lag = -1.0, 0
    for lag in range(-limit, limit + 1):
        a = mouth[max(0, -lag) : n - max(0, lag)]
        b = sound[max(0, lag) : n - max(0, -lag)]
        ok = np.isfinite(a)
        if ok.sum() < 3 * FPS:
            continue
        a, b = a[ok] - a[ok].mean(), b[ok] - b[ok].mean()
        size = np.sqrt((a @ a) * (b @ b))
        if size > 1e-12 and (value := float(a @ b / size)) > best:
            best, best_lag = value, lag
    return best, best_lag / FPS


def mouth_on_grid(times: np.ndarray, mouth: np.ndarray, count: int) -> np.ndarray:
    """Mouth opening at 25 fps. Gaps over 0.2 s stay NaN instead of being invented."""
    grid = np.arange(count) / FPS
    seen = np.isfinite(mouth)
    if seen.sum() < 2:
        return np.full(count, np.nan)
    known = times[seen]
    values = np.interp(grid, known, mouth[seen])
    after = np.clip(np.searchsorted(known, grid), 1, len(known) - 1)
    gap = known[after] - known[after - 1]
    outside = (grid < known[0] - 0.02) | (grid > known[-1] + 0.02)
    values[(gap > 0.2) | outside] = np.nan
    return values


def compare(times: np.ndarray, mouth: np.ndarray, sound: np.ndarray, rounds: int = 200) -> dict:
    """`sound` is loudness at 25 values per second."""
    count = min(len(sound), int(times[-1] * FPS) + 1)
    lips, sound = mouth_on_grid(times, mouth, count), sound[:count]
    if np.isfinite(lips).sum() < MIN_SECONDS * FPS:
        return _skip(f"Needs at least {MIN_SECONDS:.0f} seconds with a visible face and sound.")
    if sound.max() < 0.003 or sound.std() < 1e-4:
        return _skip("The sound is silent or never changes.")
    if np.nanstd(lips) < 0.003:
        return _skip("The mouth barely moves, so there is nothing to compare.")
    match, lag = best_match(lips, sound)
    low, high = int(MIN_SHIFT * FPS), count - int(MIN_SHIFT * FPS)
    shifts = np.unique(np.linspace(low, high, min(rounds, high - low + 1)).astype(int))
    chance = np.array([best_match(lips, np.roll(sound, s))[0] for s in shifts])
    percentile = float(100 * (chance < match).mean())
    if percentile < CLEAR:
        finding = "no clear match"
    else:
        finding = "in step" if abs(lag) <= IN_STEP else "shifted"
    return {
        "status": "completed",
        "finding": finding,
        "correlation": match,
        "shift_seconds": lag,
        "better_than_chance_percentile": percentile,
        "times": (np.arange(count) / FPS).tolist(),
        "mouth": [None if not np.isfinite(v) else float(v) for v in lips],
        "loudness": sound.tolist(),
    }


def _skip(reason: str) -> dict:
    return {"status": "not_usable", "reason": reason}
