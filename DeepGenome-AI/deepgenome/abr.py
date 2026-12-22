"""Authentic Behaviour Reconstruction (ABR).

A Transformer learns, from real videos only, to fill in hidden moments of facial
movement. Movement it cannot predict well is unusual. That is a clue to look
closer, not proof of manipulation.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn

from deepgenome.data import load_manifest
from deepgenome.faces import N_FEATURES
from deepgenome.metrics import evaluate
from deepgenome.sequences import (
    PASSES,
    WINDOW,
    frame_errors,
    interpolation_baseline,
    make_windows,
    percentile_of,
    random_masks,
    scoring_masks,
    video_score,
)


class ABRModel(nn.Module):
    def __init__(self, features: int = N_FEATURES, width: int = 128, depth: int = 4):
        super().__init__()
        self.inputs = nn.Linear(features + 1, width)
        self.position = nn.Parameter(torch.randn(1, WINDOW, width) * 0.02)
        layer = nn.TransformerEncoderLayer(
            width, 4, width * 4, dropout=0.1, activation="gelu",
            batch_first=True, norm_first=True,
        )  # fmt: skip
        self.encoder = nn.TransformerEncoder(layer, depth, enable_nested_tensor=False)
        self.outputs = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, features))

    def forward(self, windows: torch.Tensor, hidden: torch.Tensor) -> torch.Tensor:
        """windows (B, WINDOW, F); hidden (B, WINDOW), True where blanked out."""
        flag = hidden.unsqueeze(-1).to(windows.dtype)
        x = torch.cat([windows * (1 - flag), flag], dim=-1)
        return self.outputs(self.encoder(self.inputs(x) + self.position))


@torch.inference_mode()
def rebuild(model: ABRModel, windows: np.ndarray, batch: int = 256) -> np.ndarray:
    """Predict every frame while it is hidden from the model."""
    model.eval()
    device = next(model.parameters()).device
    output = np.empty_like(windows)
    for mask in scoring_masks():
        hidden = torch.from_numpy(mask).to(device)
        for i in range(0, len(windows), batch):
            x = torch.from_numpy(windows[i : i + batch]).to(device)
            y = model(x, hidden.expand(len(x), -1)).cpu().numpy()
            output[i : i + batch, mask] = y[:, mask]
    return output


def _windows(path: str) -> np.ndarray:
    with np.load(path) as z:
        return make_windows(z["times"], z["features"], z["segment"])[0]


def _by_video(frame: pd.DataFrame) -> tuple[pd.DataFrame, list[np.ndarray]]:
    """Drop videos too short for even one window."""
    windows = [_windows(p) for p in frame["cache"]]
    keep = [len(w) > 0 for w in windows]
    skipped = len(keep) - sum(keep)
    if skipped:
        print(f"{skipped} of {len(keep)} videos skipped: no 2.6 s run with a visible face")
    return frame[keep].reset_index(drop=True), [w for w in windows if len(w)]


def train(
    cache_dir: Path,
    out: Path,
    epochs: int = 60,
    batch: int = 128,
    lr: float = 5e-4,
    patience: int = 10,
    seed: int = 0,
) -> dict:
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    frame = load_manifest(cache_dir)
    real = frame[(frame["dataset"] == "ffpp") & (frame["label"] == 0)]
    _, train_videos = _by_video(real[real["split"] == "train"])
    _, val_videos = _by_video(real[real["split"] == "val"])
    if not train_videos or not val_videos:
        raise ValueError("ABR needs real videos in both the train and val splits")

    data = np.concatenate(train_videos)
    mean = data.mean((0, 1))
    std = np.maximum(data.std((0, 1)), 1e-3)
    data = (data - mean) / std
    val_videos = [((v - mean) / std).astype(np.float32) for v in val_videos]
    val = np.concatenate(val_videos)
    baseline = float(((interpolation_baseline(val) - val) ** 2).mean())

    model = ABRModel().to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, epochs)
    best, stale, state, history = float("inf"), 0, None, []
    for epoch in range(1, epochs + 1):
        model.train()
        order = rng.permutation(len(data))
        for i in range(0, len(order), batch):
            x = torch.from_numpy(data[order[i : i + batch]].astype(np.float32)).to(device)
            hidden = torch.from_numpy(random_masks(len(x), rng)).to(device)
            loss = nn.functional.smooth_l1_loss(model(x, hidden)[hidden], x[hidden])
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
        schedule.step()
        error = float(((rebuild(model, val) - val) ** 2).mean())
        history.append({"epoch": epoch, "val_error": error})
        print(f"epoch {epoch}: val error {error:.4f} (straight line {baseline:.4f})", flush=True)
        if error < best:
            best, stale = error, 0
            state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        else:
            stale += 1
            if stale >= patience:
                break
    if state is None:
        raise RuntimeError("Training diverged: validation error was never a number")
    model.load_state_dict(state)

    rebuilt = rebuild(model, val)
    scale = np.maximum(((val - rebuilt) ** 2).mean((0, 1)), 1e-4)
    errors = [frame_errors(v, rebuild(model, v), scale) for v in val_videos]
    out.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "state": state,
            "mean": torch.from_numpy(mean),
            "std": torch.from_numpy(std),
            "scale": torch.from_numpy(scale),
            "real_scores": torch.tensor([video_score(e) for e in errors]),
            "real_frames": torch.from_numpy(
                np.percentile(np.concatenate([e.ravel() for e in errors]), np.arange(0, 100.5, 0.5))
            ),
            "meta": {"val_error": best, "straight_line_error": baseline, "seed": seed},
        },
        out,
    )
    out.with_suffix(".history.json").write_text(json.dumps(history, indent=2))
    return {"val_error": best, "straight_line_error": baseline, "beats_baseline": best < baseline}


class ABRDetector:
    """A trained ABR model ready for use."""

    def __init__(self, path: Path):
        saved = torch.load(path, map_location="cpu", weights_only=True)
        self.meta = saved["meta"]
        self.mean, self.std = saved["mean"].numpy(), saved["std"].numpy()
        self.scale = saved["scale"].numpy()
        self.real_scores = saved["real_scores"].numpy()
        self.real_frames = saved["real_frames"].numpy()
        self.model = ABRModel()
        self.model.load_state_dict(saved["state"])
        self.model.to("cuda" if torch.cuda.is_available() else "cpu").eval()

    def errors(self, windows: np.ndarray) -> np.ndarray:
        """Error for each frame of each window, relative to real videos."""
        x = ((windows - self.mean) / self.std).astype(np.float32)
        return frame_errors(x, rebuild(self.model, x), self.scale)

    def video_percentile(self, errors: np.ndarray) -> float:
        return float(percentile_of(video_score(errors), self.real_scores))

    def frame_percentile(self, errors: np.ndarray) -> np.ndarray:
        return percentile_of(errors, self.real_frames)


def test(checkpoint: Path, cache_dir: Path, out: Path) -> dict:
    """Do fakes look more unusual than reals? AUC 0.5 means ABR cannot tell."""
    detector = ABRDetector(checkpoint)
    frame = load_manifest(cache_dir)
    frame, videos = _by_video(frame[frame["split"] == "test"])
    frame["score"] = [video_score(detector.errors(v)) for v in videos]
    results = {str(name): evaluate(part) for name, part in frame.groupby("dataset")}
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"model": detector.meta, "results": results}, indent=2))
    return results


test.__test__ = False  # type: ignore[attr-defined]
assert WINDOW % PASSES == 0
