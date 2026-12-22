import subprocess

import numpy as np
import pytest
from scipy.io import wavfile
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from test_pipeline import ABR, Visual

from deepgenome import sync, voice
from deepgenome.audio import RATE, load_audio, loudness
from deepgenome.faces import N_FEATURES, Face
from deepgenome.pipeline import analyze, write_outputs


def rhythm(seconds, seed):
    """Speech-like opening and closing at 25 values per second, between 0 and 1."""
    rng = np.random.default_rng(seed)
    raw = np.convolve(rng.normal(size=int(seconds * 25) + 40), np.hanning(9), "same")[20:-20]
    return np.clip(0.5 + raw / (4 * raw.std()), 0, 1)


def sound_from(envelope):
    t = np.arange(int(len(envelope) / 25 * RATE)) / RATE
    level = np.interp(t, np.arange(len(envelope)) / 25, envelope)
    return (0.4 * level * np.sin(2 * np.pi * 180 * t)).astype(np.float32)


class Talker:
    """A visible face whose mouth follows a given rhythm."""

    def __init__(self, envelope):
        self.envelope = envelope

    def __call__(self, rgb, time_ms):
        i = min(int(time_ms / 40), len(self.envelope) - 1)
        box = np.array([100, 80, 180, 160], float)
        return [Face(box, np.zeros(N_FEATURES, np.float32), 0.2 * self.envelope[i])]


class Voice:
    def __init__(self, p):
        self.p = p

    def probability(self, samples):
        return self.p


@pytest.fixture
def clip(make_video, tmp_path):
    def build(envelope=None, seconds=12):
        silent = make_video(lambda t: 100, seconds=seconds, fps=25, name="silent.mp4")
        if envelope is None:
            return silent
        wavfile.write(tmp_path / "s.wav", RATE, (sound_from(envelope) * 32767).astype(np.int16))
        out = tmp_path / "talk.mp4"
        subprocess.run(
            ["ffmpeg", "-v", "error", "-y", "-i", str(silent), "-i", str(tmp_path / "s.wav"),
             "-c:v", "copy", "-c:a", "aac", str(out)], check=True,
        )  # fmt: skip
        return out

    return build


def test_loudness_and_loading(clip):
    envelope = rhythm(12, 1)
    samples = load_audio(clip(envelope))
    assert len(samples) == pytest.approx(12 * RATE, rel=0.02)
    level = loudness(samples)
    assert np.corrcoef(level[:290], envelope[:290])[0, 1] > 0.95
    assert loudness(np.full(RATE, 0.5, np.float32))[10] == pytest.approx(0.5)
    assert len(load_audio(clip(envelope), 3)) == pytest.approx(3 * RATE, rel=0.02)


def test_no_sound_track(clip):
    assert load_audio(clip()) is None


def test_matching_and_shifted_lips():
    times, envelope = np.arange(500) / 25, rhythm(20, 2)
    result = sync.compare(times, envelope * 0.2, envelope * 0.1)
    assert result["finding"] == "in step" and result["shift_seconds"] == 0
    late = np.r_[np.zeros(15), envelope[:-15]]  # sound 0.6 seconds after the lips
    result = sync.compare(times, envelope * 0.2, late * 0.1)
    assert result["finding"] == "shifted" and result["shift_seconds"] == pytest.approx(0.6)


def test_unrelated_sound_rarely_counts_as_a_match():
    times = np.arange(500) / 25
    matches = [
        sync.compare(times, rhythm(20, s) * 0.2, rhythm(20, 1000 + s) * 0.1, 60)["finding"]
        != "no clear match"
        for s in range(100)
    ]
    assert np.mean(matches) <= 0.12  # the 95th percentile should let about 5% through


def test_missed_faces_do_not_break_lip_sync():
    times, envelope = np.arange(500) / 25, rhythm(20, 3)
    mouth = envelope * 0.2
    mouth[[50, 51, 200]] = np.nan
    mouth[300:350] = np.nan
    result = sync.compare(times, mouth, envelope * 0.1)
    assert result["finding"] == "in step" and np.isfinite(result["correlation"])
    assert result["mouth"][320] is None and result["mouth"][50] is not None


def test_lip_sync_says_when_it_cannot_judge():
    times, envelope = np.arange(300) / 25, rhythm(12, 4)
    for mouth, level in (
        (np.full(300, 0.1), envelope),
        (envelope, np.zeros(300)),
        (np.full(300, np.nan), envelope),
    ):
        assert sync.compare(times, mouth, level)["status"] == "not_usable"
    assert sync.compare(times[:100], envelope[:100], envelope[:100])["status"] == "not_usable"


@pytest.fixture
def svm(tmp_path):
    import joblib

    def build(labels=(0, 1), probability=True, columns=34):
        rng = np.random.default_rng(0)
        x = np.r_[rng.normal(-1, 1, (40, columns)), rng.normal(1, 1, (40, columns))]
        model = make_pipeline(StandardScaler(), SVC(probability=probability))
        model.fit(x, np.repeat(labels, 40))
        joblib.dump(model, tmp_path / "svm.pkl")
        return tmp_path / "svm.pkl"

    return build


@pytest.mark.filterwarnings("ignore")
def test_voice_model_is_checked_before_use(svm, monkeypatch):
    import pandas as pd

    monkeypatch.setattr(
        voice, "features", lambda s: pd.DataFrame(np.full((1, 34), s[0]), columns=voice.COLUMNS)
    )
    detector = voice.VoiceDetector(svm())
    assert detector.probability(np.array([1.0])) > 0.9 > 0.1 > detector.probability(np.array([-1.0]))
    for bad in (dict(labels=(1, 2)), dict(probability=False), dict(columns=20)):
        with pytest.raises(ValueError):
            voice.VoiceDetector(svm(**bad))


def test_voice_features_match_the_training_columns():
    pytest.importorskip("librosa")
    table = voice.features(sound_from(rhythm(4, 5)))
    assert list(table.columns) == voice.COLUMNS and table.shape == (1, 34)
    assert np.isfinite(table.to_numpy()).all()
    assert table["rms_mean"][0] == pytest.approx(loudness(sound_from(rhythm(4, 5))).mean(), rel=0.1)


@pytest.mark.parametrize(
    "face, speech, matching, verdict, reason",
    [
        (5, 0.1, True, "likely manipulated", "face shows"),
        (-5, 0.9, True, "likely manipulated", "voice shows"),
        (5, 0.9, True, "likely manipulated", "face and the voice"),
        (-5, 0.1, True, "no strong signs of manipulation", "face and voice"),
        (-5, 0.5, True, "inconclusive", "voice evidence"),
        (-5, 0.1, False, "inconclusive", "lips"),
        (0, 0.1, True, "inconclusive", "neither direction"),
    ],
)
def test_combined_verdict(clip, tmp_path, face, speech, matching, verdict, reason):
    envelope = rhythm(12, 6)
    video = clip(envelope if matching else rhythm(12, 77))
    evidence, faces = analyze(video, Talker(envelope), Visual([face]), ABR(), Voice(speech))
    assert evidence["assessment"]["verdict"] == verdict
    assert reason in evidence["assessment"]["reason"]
    assert {m["status"] for m in evidence["modules"].values()} == {"completed"}
    _, report = write_outputs(evidence, faces, tmp_path / "out")
    assert "What each check found" in report.read_text()


def test_fake_voice_is_reported_even_without_a_usable_face(clip, tracker):
    evidence, _ = analyze(clip(rhythm(12, 6)), lambda rgb, t: [], Visual([5]), None, Voice(0.95))
    assert evidence["modules"]["visual"]["status"] == "not_usable"
    assert evidence["assessment"]["verdict"] == "likely manipulated"


def test_silent_video_still_gives_a_face_verdict(clip, tracker):
    evidence, _ = analyze(clip(), tracker, Visual([-5]), None, Voice(0.9))
    assert evidence["modules"]["voice"]["reason"] == "The video has no sound track."
    assert evidence["assessment"]["verdict"] == "no strong signs of manipulation"
    assert evidence["assessment"]["basis"].startswith("Based on: face.")
