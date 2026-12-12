"""Risk score wiring: advisory field in state events; incidents identical with and without it."""

from __future__ import annotations

import pytest

from silentsos_service.engine import Engine
from silentsos_service.incidents import IncidentStore
from silentsos_service.risk.score import RiskScorer

from .test_distress_classifier import NO_HAND, ScriptedRecognizer, critical_script, frames, hand


def palm_script(t):
    return hand("open-palm", "Open_Palm", 0.9)


def changes(engine, end=7_000):
    steps = [s for s in map(engine.step, frames(0, end)) if s]
    return steps, [s.incident_change for s in steps if s.incident_change]


def test_palm_reaches_alert_and_incidents_are_unchanged():
    store, base = IncidentStore(":memory:"), IncidentStore(":memory:")
    steps, with_risk = changes(Engine(ScriptedRecognizer(palm_script), store, risk=RiskScorer()))
    _, without = changes(Engine(ScriptedRecognizer(palm_script), base))
    assert with_risk == without == ["standard"]
    assert [i.level for i in store.list()] == [i.level for i in base.list()]
    levels = [s.risk["level"] for s in steps]
    assert max(levels) == 2 and steps[-1].risk["advisoryOnly"] is True


def test_critical_sequence_reaches_level_three():
    steps, _ = changes(Engine(ScriptedRecognizer(critical_script), IncidentStore(":memory:"), risk=RiskScorer()), 3_500)
    assert max(s.risk["level"] for s in steps) == 3


def test_audio_events_feed_the_score_once():
    class FakeAudio:
        def __init__(self):
            self.events = [{"group": "glass", "score": 0.6, "tMs": 123.0, "seq": 1},
                           {"group": "gunshot", "score": 0.9, "tMs": 123.0, "seq": 2}]

        def snapshot(self):
            return {"recentEvents": list(self.events)}

        def start(self):
            pass

        def stop(self):
            pass

    engine = Engine(ScriptedRecognizer(palm_script), IncidentStore(":memory:"), audio=FakeAudio(), risk=RiskScorer())
    first = engine.step(next(frames(100, 100)))
    assert first.risk["channels"]["audio"] == pytest.approx(0.9)  # both same-window events counted
    later = [s for s in map(engine.step, frames(30_000, 30_000, first_sequence=50)) if s][-1]
    assert later.risk["channels"]["audio"] < 0.05  # decayed; the same event was not re-added


def test_failing_risk_never_breaks_monitoring():
    class Broken:
        def update(self, obs):
            raise RuntimeError("boom")

        def reset(self):
            pass

    store = IncidentStore(":memory:")
    steps, ch = changes(Engine(ScriptedRecognizer(palm_script), store, risk=Broken()))
    assert ch == ["standard"] and all(s.risk is None for s in steps)


def test_no_risk_field_by_default():
    engine = Engine(ScriptedRecognizer(lambda t: NO_HAND), IncidentStore(":memory:"))
    step = engine.step(next(frames(100, 100)))
    assert step.risk is None and "risk" not in engine._state_event(step)
