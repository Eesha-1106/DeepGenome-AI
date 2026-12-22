"""Evaluation metrics and probability calibration."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, roc_curve


def eer(labels: np.ndarray, scores: np.ndarray) -> float:
    """Equal error rate: where false alarms and misses are equally common."""
    fpr, tpr, _ = roc_curve(labels, scores)
    gap = fpr - (1 - tpr)
    i = int(np.argmax(gap >= 0))
    if i == 0:
        return float(fpr[0])
    weight = gap[i - 1] / (gap[i - 1] - gap[i])
    return float(fpr[i - 1] + weight * (fpr[i] - fpr[i - 1]))


def auc_interval(
    labels: np.ndarray, scores: np.ndarray, groups: np.ndarray, rounds: int = 1000
) -> tuple[float, float]:
    """95% bootstrap interval. Resamples people, not videos, because videos of
    the same person are not independent."""
    rng = np.random.default_rng(0)
    members = [np.flatnonzero(groups == g) for g in np.unique(groups)]
    values = []
    for _ in range(rounds):
        picked = rng.integers(len(members), size=len(members))
        rows = np.concatenate([members[i] for i in picked])
        if len(np.unique(labels[rows])) == 2:
            values.append(roc_auc_score(labels[rows], scores[rows]))
    if not values:
        return float("nan"), float("nan")
    low, high = np.percentile(values, [2.5, 97.5])
    return float(low), float(high)


def evaluate(frame: pd.DataFrame, threshold: float | None = None) -> dict:
    """`frame` needs columns label, score, group and method (one row per video)."""
    labels, scores = frame["label"].to_numpy(), frame["score"].to_numpy()
    if len(np.unique(labels)) < 2:
        raise ValueError("Evaluation needs both real and fake videos")
    low, high = auc_interval(labels, scores, frame["group"].to_numpy())
    result: dict = {
        "videos": len(frame),
        "real": int((labels == 0).sum()),
        "fake": int((labels == 1).sum()),
        "auc": float(roc_auc_score(labels, scores)),
        "auc_95_interval": [low, high],
        "eer": eer(labels, scores),
    }
    if threshold is not None:
        guess = scores >= threshold
        sensitivity = float(guess[labels == 1].mean())
        specificity = float((~guess[labels == 0]).mean())
        result |= {
            "threshold": threshold,
            "fakes_caught": sensitivity,
            "reals_passed": specificity,
            "balanced_accuracy": (sensitivity + specificity) / 2,
        }
    reals = frame[frame["label"] == 0]
    result["auc_by_method"] = {
        str(method): float(
            roc_auc_score(
                np.r_[np.zeros(len(reals)), np.ones(len(part))],
                np.r_[reals["score"], part["score"]],
            )
        )
        for method, part in frame[frame["label"] == 1].groupby("method")
    }
    return result


def fit_platt(labels: np.ndarray, logits: np.ndarray) -> tuple[float, float]:
    """Turn raw logits into probabilities, treating real and fake as equally likely."""
    model = LogisticRegression(class_weight="balanced").fit(logits.reshape(-1, 1), labels)
    return float(model.coef_[0, 0]), float(model.intercept_[0])


def apply_platt(logits: np.ndarray, slope: float, bias: float) -> np.ndarray:
    return 1 / (1 + np.exp(-np.clip(slope * np.asarray(logits) + bias, -50, 50)))
