"""Audio monitor wiring: off by default, advisory only, cleared on stop."""

from __future__ import annotations

import time
import wave

import numpy as np
import pytest

from silentsos_service.audio.detector import DetectorConfig
from silentsos_service.audio.monitor import AudioMonitor
from silentsos_service.audio.source import ArrayAudioSource, MicrophoneUnavailable, WavFileAudioSource, open_microphone
from silentsos_service.engine import Engine
from silentsos_service.incidents import IncidentStore

from .test_distress_classifier import NO_HAND, ScriptedRecognizer, frames, hand

SR = 16_000


def scream_classifier(window, sr):
    return {"Screaming": 0.9}


def wait_for(predicate, timeout=3.0):
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        if predicate():
            return True
        time.sleep(0.01)
    return False


def test_monitor_reports_events_and_scores_without_audio():
    src = ArrayAudioSource(np.zeros(SR * 3, dtype=np.float32), SR, realtime=False)
    mon = AudioMonitor(lambda: src, scream_classifier, DetectorConfig(min_windows=2))
    mon.start()
    assert wait_for(lambda: mon.snapshot()["recentEvents"])
    snap = mon.snapshot()
    assert snap["enabled"] and snap["advisoryOnly"]
    assert snap["recentEvents"][0]["group"] == "scream"
    assert snap["latestScores"]["scream"] == pytest.approx(0.9)
    # Only labels, scores and times: no sample arrays anywhere in the snapshot.
    flat = repr(snap)
    assert "array" not in flat and "ndarray" not in flat
    mon.stop()


def test_stop_clears_events_scores_and_buffer():
    src = ArrayAudioSource(np.zeros(SR * 3, dtype=np.float32), SR, realtime=False)
    mon = AudioMonitor(lambda: src, scream_classifier, DetectorConfig(min_windows=1))
    mon.start()
    assert wait_for(lambda: mon.snapshot()["recentEvents"])
    mon.stop()
    snap = mon.snapshot()
    assert snap["recentEvents"] == [] and all(v == 0.0 for v in snap["latestScores"].values())
    assert mon.detector.buffered_samples == 0
    assert not snap["running"]


def test_recent_events_are_bounded():
    mon = AudioMonitor(lambda: None, scream_classifier, DetectorConfig(min_windows=1, refractory_s=0.0), max_events=3)
    for i in range(10):
        mon._record(type("E", (), {"to_dict": lambda self, i=i: {"group": "scream", "tMs": i}})())
    assert len(mon.snapshot()["recentEvents"]) == 3


def test_source_failure_is_reported_not_raised():
    def broken_factory():
        raise MicrophoneUnavailable("no microphone permission")

    mon = AudioMonitor(broken_factory, scream_classifier)
    mon.start()  # must not raise
    assert "microphone permission" in mon.snapshot()["error"]
    assert not mon.snapshot()["running"]


def test_wav_file_source_reads_pcm16(tmp_path):
    path = tmp_path / "tone.wav"
    with wave.open(str(path), "wb") as w:
        w.setnchannels(2)
        w.setsampwidth(2)
        w.setframerate(SR)
        w.writeframes((np.ones((SR, 2)) * 1000).astype("<i2").tobytes())
    src = WavFileAudioSource(path, realtime=False)
    src.start()
    chunks = []
    while True:
        item = src.read()
        if item is None:
            break
        chunks.append(item)
    src.stop()
    audio = np.concatenate([c for c, _ in chunks])
    assert audio.ndim == 1 and audio.size == SR
    assert audio[0] == pytest.approx(1000 / 32768, rel=1e-3)
    times = [t for _, t in chunks]
    assert times == sorted(times)


def test_microphone_needs_explicit_opt_in():
    with pytest.raises(MicrophoneUnavailable, match="--audio-mic"):
        open_microphone(enabled=False)


def test_engine_with_audio_keeps_incidents_identical_and_adds_state_field():
    script = lambda t: hand("open-palm", "Open_Palm", 0.9)  # noqa: E731
    src = ArrayAudioSource(np.zeros(SR * 2, dtype=np.float32), SR, realtime=False)
    audio = AudioMonitor(lambda: src, scream_classifier, DetectorConfig(min_windows=1))
    store = IncidentStore(":memory:")
    engine = Engine(ScriptedRecognizer(script), store, audio=audio)
    audio.start()
    assert wait_for(lambda: audio.snapshot()["recentEvents"])
    steps = [s for s in map(engine.step, frames(0, 6_000)) if s]
    baseline = IncidentStore(":memory:")
    rules = Engine(ScriptedRecognizer(script), baseline)
    base_steps = [s for s in map(rules.step, frames(0, 6_000)) if s]
    assert [s.incident_change for s in steps] == [s.incident_change for s in base_steps]
    assert [i.level for i in store.list()] == [i.level for i in baseline.list()]
    event = engine._state_event(steps[-1])
    assert event["audio"]["recentEvents"][0]["group"] == "scream"
    audio.stop()


def test_engine_without_audio_has_no_audio_field():
    engine = Engine(ScriptedRecognizer(lambda t: NO_HAND), IncidentStore(":memory:"))
    step = engine.step(next(frames(100, 100)))
    assert "audio" not in engine._state_event(step)


def test_broken_audio_snapshot_never_breaks_state_event():
    class Broken:
        def snapshot(self):
            raise RuntimeError("boom")

        def start(self):
            pass

        def stop(self):
            pass

    engine = Engine(ScriptedRecognizer(lambda t: NO_HAND), IncidentStore(":memory:"), audio=Broken())
    step = engine.step(next(frames(100, 100)))
    assert "audio" not in engine._state_event(step)


def test_thresholds_load_from_metrics_with_safe_fallback(tmp_path):
    from silentsos_service.audio.yamnet import load_thresholds

    assert set(load_thresholds(tmp_path / "missing.json").values()) == {0.5}
    f = tmp_path / "m.json"
    f.write_text('{"chosen_thresholds": {"glass": 0.3, "scream": 7, "bogus": 0.1}}')
    th = load_thresholds(f)
    assert th["glass"] == 0.3 and th["scream"] == 0.5 and "bogus" not in th


def test_cli_audio_is_off_by_default(monkeypatch):
    import sys

    import silentsos_service.__main__ as cli

    seen = {}

    class Stop(Exception):
        pass

    monkeypatch.setattr(sys, "argv", ["silentsos_service", "--skip-camera-check", "--video", "x.mp4"])
    import argparse

    original = argparse.ArgumentParser.parse_args

    def capture(self, *a, **k):
        ns = original(self, *a, **k)
        seen.update(vars(ns))
        raise Stop

    monkeypatch.setattr(argparse.ArgumentParser, "parse_args", capture)
    with pytest.raises(Stop):
        cli.main()
    assert seen["audio_mic"] is False and seen["audio_file"] is None


def _write_riff(path, tag, channels, rate, bits, payload, extensible=False):
    block = channels * bits // 8
    if extensible:
        fmt = (0xFFFE).to_bytes(2, "little") + channels.to_bytes(2, "little") + rate.to_bytes(4, "little")
        fmt += (rate * block).to_bytes(4, "little") + block.to_bytes(2, "little") + bits.to_bytes(2, "little")
        fmt += (22).to_bytes(2, "little") + bits.to_bytes(2, "little") + (0).to_bytes(4, "little")
        fmt += tag.to_bytes(2, "little") + b"\x00\x00\x00\x00\x10\x00\x80\x00\x00\xaa\x00\x38\x9b\x71"
    else:
        fmt = tag.to_bytes(2, "little") + channels.to_bytes(2, "little") + rate.to_bytes(4, "little")
        fmt += (rate * block).to_bytes(4, "little") + block.to_bytes(2, "little") + bits.to_bytes(2, "little")
    body = b"WAVE" + b"fmt " + len(fmt).to_bytes(4, "little") + fmt + b"data" + len(payload).to_bytes(4, "little") + payload
    path.write_bytes(b"RIFF" + len(body).to_bytes(4, "little") + body)


def test_read_wav_handles_extensible_and_float(tmp_path):
    from silentsos_service.audio.source import read_wav

    pcm = (np.full((100, 2), 16384)).astype("<i2").tobytes()
    _write_riff(tmp_path / "ext.wav", 1, 2, 44_100, 16, pcm, extensible=True)
    samples, rate = read_wav(tmp_path / "ext.wav")
    assert rate == 44_100 and samples.size == 100 and samples[0] == pytest.approx(0.5)
    flt = np.full(50, -0.25, dtype="<f4").tobytes()
    _write_riff(tmp_path / "f.wav", 3, 1, 16_000, 32, flt)
    samples, rate = read_wav(tmp_path / "f.wav")
    assert samples.size == 50 and samples[0] == pytest.approx(-0.25)
    pcm24 = (8_388_607 // 2).to_bytes(3, "little", signed=True) * 4
    _write_riff(tmp_path / "p24.wav", 1, 1, 8_000, 24, pcm24)
    samples, _ = read_wav(tmp_path / "p24.wav")
    assert samples[0] == pytest.approx(0.5, rel=1e-3)
    (tmp_path / "bad.wav").write_bytes(b"not audio")
    with pytest.raises(ValueError):
        read_wav(tmp_path / "bad.wav")


def test_stale_thread_cannot_refill_events_after_stop():
    mon = AudioMonitor(lambda: None, scream_classifier)
    event = type("E", (), {"to_dict": lambda self: {"group": "scream", "tMs": 1}})()
    old_generation = mon._generation
    mon.stop()
    mon._record(event, old_generation)
    assert mon.snapshot()["recentEvents"] == []


def test_listen_replays_a_wav_and_counts_events(tmp_path):
    import io

    from silentsos_service.audio.listen import run

    path = tmp_path / "x.wav"
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(SR)
        w.writeframes(np.zeros(SR * 3, dtype="<i2").tobytes())
    src = WavFileAudioSource(path, realtime=False)
    from silentsos_service.audio.detector import AudioEventDetector

    det = AudioEventDetector(scream_classifier, DetectorConfig(min_windows=1, refractory_s=60))
    src.start()
    out = io.StringIO()
    assert run(src, det, None, out=out, quiet=True) == 1
    assert "EVENT scream" in out.getvalue()


def test_check_microphone_reports_when_disabled_or_missing(monkeypatch):
    from silentsos_service.audio import source as source_mod

    def unavailable(enabled, device=None):
        raise source_mod.MicrophoneUnavailable("no device")

    monkeypatch.setattr(source_mod, "open_microphone", unavailable)
    assert source_mod.check_microphone() == "no device"
