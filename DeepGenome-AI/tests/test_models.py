"""Real training runs on tiny synthetic data. Needs PyTorch."""

import json

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from deepgenome import abr, visual  # noqa: E402
from deepgenome.faces import N_FEATURES, load_crops  # noqa: E402
from deepgenome.sequences import WINDOW, scoring_masks  # noqa: E402


def test_visual_train_save_load_and_test(synthetic_cache, tmp_path):
    out = tmp_path / "models/visual.pt"
    result = visual.train(
        synthetic_cache, out, "tiny", epochs=4, batch_pairs=4, lr=1e-2, head_lr=1e-1, workers=0
    )
    assert result["best_val_auc"] > 0.9
    scores = visual.test(out, synthetic_cache, tmp_path / "results/visual.json", workers=0)
    assert scores["ffpp"]["auc"] > 0.9
    json.loads((tmp_path / "results/visual.json").read_text())
    detector = visual.VisualDetector(out)
    crops = load_crops(synthetic_cache / "ffpp/original/test0.npz")
    assert detector.logits(crops).shape == (3,)


def test_abr_train_save_load_and_test(synthetic_cache, tmp_path):
    out = tmp_path / "models/abr.pt"
    result = abr.train(synthetic_cache, out, epochs=3, batch=8)
    assert np.isfinite(result["val_error"])
    scores = abr.test(out, synthetic_cache, tmp_path / "results/abr.json")
    assert 0 <= scores["ffpp"]["auc"] <= 1
    detector = abr.ABRDetector(out)
    errors = detector.errors(np.zeros((2, WINDOW, N_FEATURES), np.float32))
    assert errors.shape == (2, WINDOW)
    assert 0 <= detector.video_percentile(errors) <= 100


def test_abr_cannot_see_hidden_frames():
    model = abr.ABRModel().eval()
    hidden = torch.from_numpy(scoring_masks()[0]).expand(1, -1)
    x = torch.randn(1, WINDOW, N_FEATURES)
    changed = x.clone()
    changed[hidden] += 100
    with torch.no_grad():
        assert torch.allclose(model(x, hidden), model(changed, hidden))


def test_real_and_fake_get_the_same_augmentation():
    image = np.random.default_rng(0).integers(0, 255, (224, 224, 3), dtype=np.uint8)
    for seed in range(20):
        a, b = visual.augment([image, image.copy()], np.random.default_rng(seed))
        assert np.array_equal(a, b) and a.shape == image.shape
