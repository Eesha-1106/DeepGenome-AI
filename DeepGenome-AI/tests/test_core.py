import numpy as np
import pandas as pd
import pytest

from deepgenome import data, metrics
from deepgenome import sequences as seq
from deepgenome.faces import crop_face, extract, load_crops, pose_angles


def touch(root, *names):
    for name in names:
        path = root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.touch()


def test_ffpp_pairs_never_cross_splits(tmp_path):
    for i in range(0, 60, 2):
        a, b = f"{i:03d}", f"{i + 1:03d}"
        touch(tmp_path, f"original/{a}.mp4", f"original/{b}.mp4")
        touch(tmp_path, f"Deepfakes/{a}_{b}.mp4", f"Deepfakes/{b}_{a}.mp4")
    touch(tmp_path, "DeepFakeDetection/01_02__walking__ABC.mp4")
    frame = data.ff_manifest(tmp_path)
    assert len(frame) == 120 and "DeepFakeDetection" not in set(frame["method"])
    split_of = frame[frame["label"] == 0].set_index("pair")["split"]
    for row in frame[frame["label"] == 1].itertuples():
        target, source = row.video.rsplit("/", 1)[1][:-4].split("_")
        assert row.pair == target
        assert split_of[target] == split_of[source] == row.split


def test_linked_identities_share_a_group():
    groups = data._components([("1", "2"), ("2", "3")], {"1", "2", "3", "4"})
    assert groups["1"] == groups["2"] == groups["3"] != groups["4"]


def test_splits_are_stable_and_sized():
    splits = pd.Series([data.assign_split(str(i)) for i in range(5000)])
    share = splits.value_counts(normalize=True)
    assert share["train"] == pytest.approx(0.72, abs=0.03)
    assert share["test"] == pytest.approx(0.14, abs=0.03)


def test_celebdf_labels_are_flipped(tmp_path):
    (tmp_path / "List_of_testing_videos.txt").write_text(
        "1 YouTube-real/00170.mp4\n1 Celeb-real/id1_0007.mp4\n0 Celeb-synthesis/id1_id0_0007.mp4\n"
    )
    frame = data.celebdf_manifest(tmp_path)
    assert list(frame["label"]) == [0, 0, 1]
    assert list(frame["group"]) == ["yt00170", "id1", "id1"]
    assert set(frame["split"]) == {"test"}


def test_manifest_keeps_leading_zeros(tmp_path):
    rows = [["ffpp", "original", 0, "000.mp4", "000", "000", "test", "a.npz", 3, 1.0, ""]]
    pd.DataFrame(rows, columns=[*data.COLUMNS, "cache", "n_crops", "coverage", "error"]).to_csv(
        tmp_path / "manifest.csv", index=False
    )
    assert data.load_manifest(tmp_path)["pair"][0] == "000"


@pytest.mark.parametrize("fps", [24, 25, 30, 60])
def test_extract_follows_face(make_video, tracker, tmp_path, fps):
    video = make_video(lambda t: 20 + int(20 * t), seconds=4, fps=fps)
    result = extract(video, tracker, n_crops=8)
    assert len(result.times) == pytest.approx(min(fps, 25) * 4, abs=2)
    assert result.coverage == 1 and set(result.segment) == {0}
    assert len(result.crops) == 8 and result.crop_times[0] == pytest.approx(0.25, abs=0.05)
    result.save(tmp_path / "x.npz")
    crops = load_crops(tmp_path / "x.npz")
    assert len(crops) == 8 and crops[0].shape == (224, 224, 3)
    assert crops[0][112, 112, 0] > 180  # still RGB: the red square stays red
    assert np.array_equal(load_crops(tmp_path / "x.npz", [9])[0], crops[1])


def test_cut_and_missing_face(make_video, tracker):
    video = make_video(lambda t: 10 if t < 1.5 else None if t < 2.5 else 200, seconds=4)
    result = extract(video, tracker)
    assert set(result.segment) == {-1, 0, 1}
    assert result.coverage == pytest.approx(0.75, abs=0.03)
    assert np.isnan(result.features[result.segment < 0]).all()


def test_unreadable_video(tmp_path, tracker):
    (tmp_path / "bad.mp4").write_bytes(b"not a video")
    with pytest.raises(ValueError):
        extract(tmp_path / "bad.mp4", tracker)


def test_crop_at_image_edge_is_square_and_not_stretched():
    image = np.zeros((100, 100, 3), np.uint8)
    image[0:40, 0:40] = 255
    crop = crop_face(image, np.array([0, 0, 40, 40]))
    assert crop.shape == (224, 224, 3)
    white = crop[..., 0] > 127  # border replication extends the face to the edge
    assert white[:180, :180].all() and not white[200:, 200:].any()


def test_pose_angles():
    from scipy.spatial.transform import Rotation

    matrix = np.eye(4)
    matrix[:3, :3] = Rotation.from_euler("YXZ", [20, -10, 5], degrees=True).as_matrix() * 1.7
    assert pose_angles(matrix) == pytest.approx([-10, 20, 5])


def test_windows_resample_and_respect_cuts():
    times = np.arange(300) / 30
    features = np.stack([times, times * 2], axis=1)
    segment = np.where(times < 5, 0, 1)
    windows, stamps = seq.make_windows(times, features, segment)
    assert windows.shape[1:] == (seq.WINDOW, 2)
    assert np.allclose(windows[..., 0], stamps, atol=1e-4)
    assert np.allclose(np.diff(stamps, axis=1), 1 / 25)
    assert all(s[-1] < 5 or s[0] >= 5 for s in stamps)


def test_short_gap_is_filled_and_long_gap_splits():
    times = np.arange(150) / 25
    features = np.stack([times], axis=1)
    short, long = np.zeros(150, int), np.zeros(150, int)
    short[70:73] = -1
    long[70:90] = -1
    features[70:73] = np.nan
    windows, _ = seq.make_windows(times, features, short)
    assert len(windows) and np.isfinite(windows).all()
    _, stamps = seq.make_windows(times, features, long)
    assert not any(s[0] < 2.8 and s[-1] > 3.6 for s in stamps)
    assert len(seq.make_windows(times[:40], features[:40], short[:40])[0]) == 0


def test_masks():
    assert (seq.scoring_masks().sum(0) == 1).all()
    masks = seq.random_masks(50, np.random.default_rng(0))
    assert (masks.sum(1) == seq.WINDOW // seq.PASSES).all()


def test_interpolation_baseline_is_exact_on_lines():
    line = np.linspace(0, 1, seq.WINDOW, dtype=np.float32)[None, :, None]
    rebuilt = seq.interpolation_baseline(line)
    assert np.allclose(rebuilt[:, 8:-8], line[:, 8:-8], atol=1e-5)


def test_scores():
    assert seq.video_score(np.r_[np.zeros(80), np.ones(20)]) == 1
    assert seq.percentile_of(5, np.arange(10)) == 50
    times = np.arange(10) / 10
    flags = [0, 1, 1, 1, 0, 0, 0, 0, 0, 1]
    assert seq.merge_times(times, flags, gap=0.15) == [(0.1, pytest.approx(0.3))]


def test_eer_and_auc():
    labels = np.array([0, 0, 1, 1])
    assert metrics.eer(labels, np.array([0.1, 0.2, 0.8, 0.9])) == 0
    assert metrics.eer(labels, np.array([0.9, 0.8, 0.2, 0.1])) == 1
    rng = np.random.default_rng(0)
    y = np.repeat([0, 1], 20000)
    assert metrics.eer(y, rng.normal(y * 2.0)) == pytest.approx(0.1587, abs=0.01)


def test_evaluate_per_method():
    frame = pd.DataFrame(
        {
            "label": [0, 0, 1, 1, 1, 1],
            "score": [0.1, 0.3, 0.9, 0.8, 0.2, 0.05],
            "group": list("abcdab"),
            "method": ["original"] * 2 + ["easy"] * 2 + ["hard"] * 2,
        }
    )
    result = metrics.evaluate(frame, 0.5)
    assert result["auc_by_method"] == {"easy": 1.0, "hard": 0.25}
    assert result["fakes_caught"] == 0.5 and result["reals_passed"] == 1


def test_platt_ignores_class_balance():
    rng = np.random.default_rng(0)
    y = np.r_[np.zeros(500), np.ones(5000)]
    slope, bias = metrics.fit_platt(y, rng.normal(np.where(y == 1, 1.0, -1.0)))
    assert metrics.apply_platt(np.array([0.0]), slope, bias)[0] == pytest.approx(0.5, abs=0.05)
