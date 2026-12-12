"""Audio event detection: label grouping, windowing, debouncing and privacy guarantees.

The classifier is faked, so these tests need neither the model nor any audio data.
"""

from __future__ import annotations

import numpy as np
import pytest

from silentsos_service.audio.detector import AudioEventDetector, DetectorConfig
from silentsos_service.audio.events import EVENT_GROUPS, group_scores

SR = 16_000
WIN = 15_600  # YAMNet input: 0.975 s at 16 kHz


def test_group_scores_take_max_over_member_labels_and_ignore_others():
    scores = {"Gunshot, gunfire": 0.4, "Machine gun": 0.7, "Speech": 0.99, "Shatter": 0.2}
    groups = group_scores(scores)
    assert groups["gunshot"] == pytest.approx(0.7)
    assert groups["glass"] == pytest.approx(0.2)
    assert groups["scream"] == 0.0
    assert "Speech" not in groups


def test_every_group_label_is_a_real_yamnet_label():
    from silentsos_service.audio.yamnet import DEFAULT_MODEL, YamnetClassifier

    if not DEFAULT_MODEL.exists():
        pytest.skip("yamnet.tflite not present")
    clf = YamnetClassifier(DEFAULT_MODEL)
    labels = set(clf(np.zeros(WIN, dtype=np.float32), SR))
    assert len(labels) == 521
    for group, members in EVENT_GROUPS.items():
        for label in members:
            assert label in labels, (group, label)


class FakeClassifier:
    """Returns scores from a schedule keyed by window index; records window sizes."""

    def __init__(self, schedule):
        self.schedule = schedule
        self.calls = 0
        self.sizes = []

    def __call__(self, window: np.ndarray, sample_rate: int):
        self.sizes.append((len(window), sample_rate))
        scores = self.schedule(self.calls)
        self.calls += 1
        return scores


def feed(det, seconds, start_ms=0.0, chunk=1600):
    """Feed silence in chunks; return all events. Timestamps advance with the samples."""
    events = []
    total = int(seconds * SR)
    sent = 0
    while sent < total:
        n = min(chunk, total - sent)
        t_ms = start_ms + sent * 1000 / SR
        events += det.push(np.zeros(n, dtype=np.float32), t_ms)
        sent += n
    return events


def test_windows_are_yamnet_sized_with_half_hop():
    clf = FakeClassifier(lambda i: {})
    det = AudioEventDetector(clf, DetectorConfig())
    feed(det, 3.0)
    assert clf.sizes and all(s == (WIN, SR) for s in clf.sizes)
    # 3 s of audio: first window at 0.975 s, then every 0.4875 s -> 5 windows
    assert clf.calls == 5


def test_single_window_spike_is_ignored_when_two_windows_required():
    clf = FakeClassifier(lambda i: {"Gunshot, gunfire": 0.9} if i == 2 else {})
    det = AudioEventDetector(clf, DetectorConfig(min_windows=2))
    assert feed(det, 4.0) == []


def test_sustained_score_emits_exactly_one_event_then_refractory():
    clf = FakeClassifier(lambda i: {"Screaming": 0.8} if 1 <= i <= 8 else {})
    det = AudioEventDetector(clf, DetectorConfig(min_windows=2, refractory_s=10.0))
    events = feed(det, 6.0)
    assert [e.group for e in events] == ["scream"]
    ev = events[0]
    assert ev.score == pytest.approx(0.8)
    assert ev.windows >= 2


def test_event_fires_again_after_refractory_and_release():
    hot = set(range(1, 4)) | set(range(30, 33))
    clf = FakeClassifier(lambda i: {"Shatter": 0.9} if i in hot else {})
    det = AudioEventDetector(clf, DetectorConfig(min_windows=2, refractory_s=5.0))
    events = feed(det, 20.0)
    assert [e.group for e in events] == ["glass", "glass"]
    assert events[1].t_ms - events[0].t_ms >= 5000


def test_per_group_thresholds():
    clf = FakeClassifier(lambda i: {"Thump, thud": 0.5, "Gunshot, gunfire": 0.5})
    cfg = DetectorConfig(min_windows=1, thresholds={"impact": 0.6, "gunshot": 0.4})
    det = AudioEventDetector(clf, cfg)
    events = feed(det, 2.0)
    assert {e.group for e in events} == {"gunshot"}


def test_time_gap_resets_buffer_and_streak():
    # A stale gap (e.g. a dropped microphone buffer) must not stitch audio across it.
    clf = FakeClassifier(lambda i: {"Gunshot, gunfire": 0.9})
    det = AudioEventDetector(clf, DetectorConfig(min_windows=2, max_gap_ms=200))
    det.push(np.zeros(int(0.9 * SR), dtype=np.float32), 0.0)
    calls_before = clf.calls
    det.push(np.zeros(int(0.2 * SR), dtype=np.float32), 5000.0)  # 4.1 s later than expected
    assert clf.calls == calls_before  # nothing stitched from before the gap
    assert det.stats.gaps == 1


def test_non_monotonic_timestamps_are_dropped():
    clf = FakeClassifier(lambda i: {})
    det = AudioEventDetector(clf, DetectorConfig())
    det.push(np.zeros(1600, dtype=np.float32), 1000.0)
    det.push(np.zeros(1600, dtype=np.float32), 900.0)
    assert det.stats.dropped_chunks == 1


def test_buffer_is_bounded_and_audio_is_not_kept():
    clf = FakeClassifier(lambda i: {})
    det = AudioEventDetector(clf, DetectorConfig())
    feed(det, 30.0)
    assert det.buffered_samples < WIN  # only the unfinished window stays in memory
    det.clear()
    assert det.buffered_samples == 0


def test_events_carry_no_audio():
    clf = FakeClassifier(lambda i: {"Screaming": 0.9})
    det = AudioEventDetector(clf, DetectorConfig(min_windows=1))
    (event, *_) = feed(det, 2.0)
    payload = event.to_dict()
    assert set(payload) == {"group", "score", "tMs", "windows", "label", "seq"}
    assert all(isinstance(v, (str, int, float)) for v in payload.values())


def test_native_rate_windows_are_passed_with_their_rate():
    # The classifier (MediaPipe) resamples; windows stay 0.975 s long at the input rate.
    clf = FakeClassifier(lambda i: {})
    det = AudioEventDetector(clf, DetectorConfig(), input_rate=48_000)
    det.push(np.zeros(48_000 * 2, dtype=np.float32), 0.0)
    assert clf.sizes and all(s == (46_800, 48_000) for s in clf.sizes)


def test_stereo_input_is_mixed_down():
    clf = FakeClassifier(lambda i: {})
    det = AudioEventDetector(clf, DetectorConfig())
    det.push(np.zeros((SR * 2, 2), dtype=np.float32), 0.0)
    assert clf.calls >= 2


def test_classifier_failure_never_raises_into_caller():
    def boom(window, sr):
        raise RuntimeError("model crashed")

    det = AudioEventDetector(boom, DetectorConfig())
    assert feed(det, 2.0) == []
    assert det.stats.errors >= 1


def test_score_snapshot_reports_latest_group_scores():
    clf = FakeClassifier(lambda i: {"Glass": 0.3})
    det = AudioEventDetector(clf, DetectorConfig())
    feed(det, 1.0)
    assert det.latest_scores["glass"] == pytest.approx(0.3)
    assert set(det.latest_scores) == set(EVENT_GROUPS)


def test_events_in_the_same_window_get_distinct_increasing_seq():
    clf = FakeClassifier(lambda i: {"Gunshot, gunfire": 0.9, "Screaming": 0.9})
    det = AudioEventDetector(clf, DetectorConfig(min_windows=1))
    events = feed(det, 1.0)
    assert {e.group for e in events} == {"gunshot", "scream"}
    assert events[0].t_ms == events[1].t_ms and events[0].seq < events[1].seq
