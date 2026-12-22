import json

import numpy as np
import pytest

from deepgenome.pipeline import analyze, write_outputs
from deepgenome.report import timestamp


class Visual:
    def __init__(self, logits):
        self.values = logits

    def logits(self, crops):
        return np.resize(self.values, len(crops)).astype(float)

    def probability(self, logits):
        return 1 / (1 + np.exp(-np.asarray(logits)))


class ABR:
    def errors(self, windows):
        return np.where(np.arange(windows.shape[1]) > 40, 9.0, 1.0) * np.ones((len(windows), 1))

    def video_percentile(self, errors):
        return 97.0

    def frame_percentile(self, errors):
        return np.where(errors > 5, 99.5, 50.0)


class Broken(Visual):
    def logits(self, crops):
        raise RuntimeError("out of memory")


@pytest.mark.parametrize(
    "logit, verdict",
    [(4, "likely manipulated"), (-4, "no strong signs of manipulation"), (0, "inconclusive")],
)
def test_verdicts(make_video, tracker, logit, verdict):
    evidence, _ = analyze(make_video(lambda t: 100), tracker, Visual([logit]))
    assert evidence["assessment"]["verdict"] == verdict


def test_short_fake_section_is_not_called_clean(make_video, tracker):
    logits = np.r_[np.full(28, -5.0), np.full(4, 5.0)]
    evidence, _ = analyze(make_video(lambda t: 100), tracker, Visual(logits))
    assert evidence["modules"]["visual"]["fake_probability"] < 0.25
    assert evidence["assessment"]["verdict"] == "inconclusive"
    assert "part of it" in evidence["assessment"]["reason"]


def test_hidden_face_is_inconclusive(make_video, tracker):
    video = make_video(lambda t: 100 if t < 1 else None)
    evidence, _ = analyze(video, tracker, Visual([5]))
    assert evidence["assessment"]["verdict"] == "inconclusive"
    assert evidence["quality"]["face_visible"] == pytest.approx(0.25, abs=0.03)


def test_no_face_or_no_model_still_gives_a_report(make_video, tracker, tmp_path):
    empty = make_video(lambda t: None, name="empty.mp4")
    for video, model in ((empty, Visual([5])), (make_video(lambda t: 9), None)):
        evidence, faces = analyze(video, tracker, model)
        assert evidence["assessment"]["verdict"] == "inconclusive" and faces == []
        write_outputs(evidence, faces, tmp_path / "out")


def test_one_broken_module_does_not_stop_the_rest(make_video, tracker):
    evidence, _ = analyze(make_video(lambda t: 100), tracker, Broken([0]), ABR())
    assert evidence["modules"]["visual"]["status"] == "failed"
    assert "out of memory" in evidence["modules"]["visual"]["reason"]
    assert evidence["modules"]["abr"]["status"] == "completed"
    assert evidence["assessment"]["verdict"] == "inconclusive"


def test_invalid_model_output_is_a_failure(make_video, tracker):
    evidence, _ = analyze(make_video(lambda t: 100), tracker, Visual([5, float("nan")]))
    assert evidence["modules"]["visual"]["status"] == "failed"
    assert evidence["assessment"]["verdict"] == "inconclusive"


def test_abr_never_changes_the_verdict(make_video, tracker):
    video = make_video(lambda t: 100)
    alone, _ = analyze(video, tracker, Visual([-4]))
    both, _ = analyze(video, tracker, Visual([-4]), ABR())
    assert alone["assessment"] == both["assessment"]


def test_report_is_escaped_and_json_is_strict(make_video, tracker, tmp_path):
    video = make_video(lambda t: 100, name="<img src=x onerror=alert(1)>.mp4")
    evidence, faces = analyze(video, tracker, Visual([5, -5]), ABR())
    record, report = write_outputs(evidence, faces, tmp_path / "out")
    json.loads(record.read_text(), parse_constant=pytest.fail)
    assert "<img src=x" not in report.read_text()


def test_cropped_analysis_is_disclosed(make_video, tracker):
    evidence, _ = analyze(make_video(lambda t: 100), tracker, Visual([4]), max_seconds=2)
    assert evidence["limitations"][0].startswith("Only the first 2 of 4 seconds")


def test_timestamp_rounds_up_cleanly():
    assert timestamp(59.97) == "1:00.0" and timestamp(5) == "0:05.0"
