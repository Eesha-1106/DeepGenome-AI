"""Visual detector: an adapted CLIP ViT-L/14, with EfficientNet-B0 as baseline."""

from __future__ import annotations

import json
import math
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from sklearn.metrics import roc_auc_score
from torch import nn
from torch.utils.data import DataLoader, Dataset

from deepgenome.data import load_manifest
from deepgenome.faces import load_crops
from deepgenome.metrics import apply_platt, evaluate, fit_platt

CLIP_NAME = "openai/clip-vit-large-patch14"
CLIP_STATS = ((0.48145466, 0.4578275, 0.40821073), (0.26862954, 0.26130258, 0.27577711))
IMAGENET_STATS = ((0.485, 0.456, 0.406), (0.229, 0.224, 0.225))
BACKBONES = ("clip", "efficientnet", "tiny")


class VisualModel(nn.Module):
    """Backbone, L2-normalised features, then one linear layer giving a fake logit."""

    def __init__(self, backbone: str = "clip", pretrained: bool = True):
        super().__init__()
        self.name = backbone
        self.stats = IMAGENET_STATS
        if backbone == "clip":
            from transformers import CLIPVisionModel

            self.net = CLIPVisionModel.from_pretrained(CLIP_NAME).float()
            self.stats = CLIP_STATS
            width = self.net.config.hidden_size
            # Only layer norms are tuned. That is a tiny share of the weights,
            # which keeps CLIP's general knowledge and limits overfitting.
            self.net.requires_grad_(False)
            for module in self.net.modules():
                if isinstance(module, nn.LayerNorm):
                    module.requires_grad_(True)
        elif backbone == "efficientnet":
            from torchvision.models import EfficientNet_B0_Weights, efficientnet_b0

            self.net = efficientnet_b0(
                weights=EfficientNet_B0_Weights.IMAGENET1K_V1 if pretrained else None
            )
            self.net.classifier = nn.Identity()
            width = 1280
        elif backbone == "tiny":  # for tests only
            self.net = nn.Sequential(
                nn.Conv2d(3, 8, 7, stride=8), nn.ReLU(), nn.AdaptiveAvgPool2d(1), nn.Flatten()
            )
            width = 8
        else:
            raise ValueError(f"backbone must be one of {BACKBONES}")
        self.head = nn.Linear(width, 1)
        self.scale = nn.Parameter(torch.tensor(math.log(10.0)))

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        features = self.net(images)
        if self.name == "clip":
            features = features.pooler_output
        return self.head(F.normalize(features, dim=-1) * self.scale.exp()).squeeze(-1)


def to_tensor(rgb: np.ndarray, stats: tuple) -> torch.Tensor:
    image = (rgb.astype(np.float32) / 255 - np.float32(stats[0])) / np.float32(stats[1])
    return torch.from_numpy(image.transpose(2, 0, 1).copy())


def augment(images: list[np.ndarray], rng: np.random.Generator) -> list[np.ndarray]:
    """Apply the same random changes to a real face and its fake, so the changes
    themselves never reveal the label."""
    flip, shrink, blur, light, jpeg = rng.random(5)
    size, sigma = int(rng.integers(96, 200)), float(rng.uniform(0.3, 1.5))
    gain, shift = float(rng.uniform(0.8, 1.2)), float(rng.uniform(-20, 20))
    quality = int(rng.integers(40, 95))
    output = []
    for image in images:
        if flip < 0.5:
            image = image[:, ::-1].copy()
        if light < 0.5:
            image = cv2.convertScaleAbs(np.maximum(image * gain + shift, 0))
        if shrink < 0.3:
            small = cv2.resize(image, (size, size), interpolation=cv2.INTER_AREA)
            image = cv2.resize(small, image.shape[1::-1], interpolation=cv2.INTER_LINEAR)
        if blur < 0.2:
            image = cv2.GaussianBlur(image, (0, 0), sigma)
        if jpeg < 0.5:
            _, data = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, quality])
            image = cv2.imdecode(data, cv2.IMREAD_COLOR)
        output.append(image)
    return output


class PairDataset(Dataset):
    """Each item is a real face and a fake made from the same video and moment."""

    def __init__(self, frame: pd.DataFrame, stats: tuple, frames_per_video: int):
        fakes = {k: list(v) for k, v in frame[frame["label"] == 1].groupby("pair")["cache"]}
        reals = frame[(frame["label"] == 0) & frame["pair"].isin(list(fakes))]
        self.items = [(r.cache, fakes[r.pair]) for r in reals.itertuples()]
        if not self.items:
            raise ValueError("No real/fake pairs found in the training split")
        self.stats, self.repeat = stats, frames_per_video

    def __len__(self) -> int:
        return len(self.items) * self.repeat

    def __getitem__(self, index: int) -> torch.Tensor:
        rng = np.random.default_rng(int(torch.randint(0, 2**31 - 1, ()).item()))
        real, fakes = self.items[index % len(self.items)]
        fake = fakes[int(rng.integers(len(fakes)))]
        moment = int(rng.integers(1 << 16))
        with np.load(real) as z:
            moment %= len(z["crop_ends"])
        images = [load_crops(path, [moment])[0] for path in (real, fake)]
        return torch.stack([to_tensor(i, self.stats) for i in augment(images, rng)])


class VideoDataset(Dataset):
    """Each item is every cached face crop of one video."""

    def __init__(self, paths: list[str], stats: tuple):
        self.paths, self.stats = paths, stats

    def __len__(self) -> int:
        return len(self.paths)

    def __getitem__(self, index: int) -> torch.Tensor:
        return torch.stack([to_tensor(c, self.stats) for c in load_crops(self.paths[index])])


def pick_device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def autocast(device: torch.device):
    return torch.autocast(device.type, dtype=torch.float16, enabled=device.type == "cuda")


@torch.inference_mode()
def predict_videos(
    model: VisualModel, paths: list[str], device: torch.device, workers: int = 2
) -> np.ndarray:
    """Mean logit per video."""
    model.eval()
    loader = DataLoader(
        VideoDataset(paths, model.stats), batch_size=None, num_workers=workers
    )
    logits = []
    for images in loader:
        with autocast(device):
            output = model(images.to(device))
        logits.append(output.float().mean().item())
    return np.array(logits)


def train(
    cache_dir: Path,
    out: Path,
    backbone: str = "clip",
    epochs: int = 8,
    batch_pairs: int = 16,
    frames_per_video: int = 8,
    lr: float = 1e-4,
    head_lr: float = 1e-3,
    workers: int = 4,
    seed: int = 0,
) -> dict:
    torch.manual_seed(seed)
    device = pick_device()
    frame = load_manifest(cache_dir)
    frame = frame[frame["dataset"] == "ffpp"]
    val = frame[frame["split"] == "val"].reset_index(drop=True)
    model = VisualModel(backbone).to(device)

    dataset = PairDataset(frame[frame["split"] == "train"], model.stats, frames_per_video)
    loader = DataLoader(
        dataset,
        batch_size=batch_pairs,
        shuffle=True,
        drop_last=len(dataset) > batch_pairs,
        num_workers=workers,
        pin_memory=device.type == "cuda",
        persistent_workers=workers > 0,
    )
    head = [*model.head.parameters(), model.scale]
    body = [p for p in model.net.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(
        [{"params": body, "lr": lr}, {"params": head, "lr": head_lr}], weight_decay=1e-4
    )
    steps = epochs * len(loader)
    warmup = max(1, steps // 20)
    schedule = torch.optim.lr_scheduler.LambdaLR(
        optimizer,
        lambda s: min((s + 1) / warmup, 0.5 * (1 + math.cos(math.pi * min(s / steps, 1)))),
    )
    scaler = torch.amp.GradScaler(device.type, enabled=device.type == "cuda")

    best, history = -1.0, []
    for epoch in range(1, epochs + 1):
        model.train()
        total = 0.0
        for pairs in loader:
            images = pairs.flatten(0, 1).to(device, non_blocking=True)
            labels = torch.tensor([0.0, 1.0], device=device).repeat(len(pairs))
            with autocast(device):
                logits = model(images)
            loss = F.binary_cross_entropy_with_logits(logits.float(), labels)
            optimizer.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            nn.utils.clip_grad_norm_(body + head, 1.0)
            scaler.step(optimizer)
            scaler.update()
            schedule.step()
            total += loss.item()
        val_logits = predict_videos(model, list(val["cache"]), device, workers)
        auc = float(roc_auc_score(val["label"], val_logits))
        history.append({"epoch": epoch, "loss": total / len(loader), "val_auc": auc})
        print(f"epoch {epoch}: loss {total / len(loader):.4f}, val AUC {auc:.4f}", flush=True)
        if auc > best:
            best = auc
            slope, bias = fit_platt(val["label"].to_numpy(), val_logits)
            meta = {
                "backbone": backbone, "epoch": epoch, "val_auc": auc,
                "slope": slope, "bias": bias, "seed": seed,
            }  # fmt: skip
            save(model, meta, out)
    out.with_suffix(".history.json").write_text(json.dumps(history, indent=2))
    return {"best_val_auc": best, "history": history}


def save(model: VisualModel, meta: dict, path: Path) -> None:
    """Frozen CLIP weights are public, so only the weights we changed are saved."""
    frozen = {n for n, p in model.named_parameters() if not p.requires_grad}
    state = {k: v.cpu() for k, v in model.state_dict().items() if k not in frozen}
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"state": state, "meta": meta}, path)


class VisualDetector:
    """A trained visual model ready for use."""

    def __init__(self, path: Path, device: torch.device | None = None):
        self.device = device or pick_device()
        checkpoint = torch.load(path, map_location="cpu", weights_only=True)
        self.meta = checkpoint["meta"]
        self.model = VisualModel(self.meta["backbone"], pretrained=False)
        missing, unexpected = self.model.load_state_dict(checkpoint["state"], strict=False)
        trainable = {n for n, p in self.model.named_parameters() if p.requires_grad}
        if unexpected or trainable & set(missing):
            raise ValueError(f"{path} does not match the {self.meta['backbone']} model")
        self.model.to(self.device).eval()

    def probability(self, logits: np.ndarray) -> np.ndarray:
        return apply_platt(logits, self.meta["slope"], self.meta["bias"])

    @torch.inference_mode()
    def logits(self, crops: list[np.ndarray], batch: int = 16) -> np.ndarray:
        """One logit per RGB face crop."""
        output = []
        for i in range(0, len(crops), batch):
            images = torch.stack([to_tensor(c, self.model.stats) for c in crops[i : i + batch]])
            with autocast(self.device):
                output.append(self.model(images.to(self.device)).float().cpu().numpy())
        return np.concatenate(output)


def test(checkpoint: Path, cache_dir: Path, out: Path, workers: int = 4) -> dict:
    """Score every test video, with a separate result for each dataset."""
    detector = VisualDetector(checkpoint)
    frame = load_manifest(cache_dir)
    frame = frame[frame["split"] == "test"].reset_index(drop=True)
    logits = predict_videos(detector.model, list(frame["cache"]), detector.device, workers)
    frame["score"] = detector.probability(logits)
    results = {
        str(name): evaluate(part, threshold=0.5) for name, part in frame.groupby("dataset")
    }
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"model": detector.meta, "results": results}, indent=2))
    columns = ["dataset", "method", "label", "group", "score"]
    frame.assign(video=[Path(v).name for v in frame["video"]])[["video", *columns]].to_csv(
        out.with_suffix(".csv"), index=False
    )
    return results


# pytest collects functions called "test"; this one is not a unit test.
test.__test__ = False  # type: ignore[attr-defined]
