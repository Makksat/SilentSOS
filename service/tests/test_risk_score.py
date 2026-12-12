"""Advisory risk score R(t): fusion, decay, hard rules, hysteresis, determinism."""

from __future__ import annotations

import pytest

from silentsos_service.risk.score import RiskConfig, RiskInput, RiskScorer


def tick(scorer, t, **kw):
    return scorer.update(RiskInput(t_ms=t, **kw))


def run(scorer, start, end, step=100, **kw):
    out = None
    for t in range(start, end + 1, step):
        out = tick(scorer, t, **kw)
    return out


def test_quiet_scene_stays_level_zero():
    s = RiskScorer()
    r = run(s, 0, 60_000, person_present=True)
    assert r.level == 0 and r.risk == pytest.approx(0.0)


def test_probabilistic_or_fusion():
    cfg = RiskConfig()
    s = RiskScorer(cfg)
    r = tick(s, 0, person_present=True, palm_progress=0.3, audio_events=[("glass", 0.8, 0.0)])
    g = cfg.weights["gesture"] * cfg.palm_progress_max * 0.3
    a = cfg.weights["audio"] * cfg.audio_group_weights["glass"] * 0.8
    assert r.channels["gesture"] == pytest.approx(cfg.palm_progress_max * 0.3)
    assert r.risk == pytest.approx(1 - (1 - g) * (1 - a), abs=1e-6)  # below corroboration: no bonus


def test_audio_decays_exponentially():
    cfg = RiskConfig()
    s = RiskScorer(cfg)
    tick(s, 0, person_present=True, audio_events=[("gunshot", 1.0, 0.0)])
    r = tick(s, int(cfg.tau_audio_ms), person_present=True)
    assert r.channels["audio"] == pytest.approx(cfg.audio_group_weights["gunshot"] * 0.3679, rel=1e-3)


def test_audio_alone_is_capped_at_watch_level():
    s = RiskScorer()
    levels = []
    for t in range(0, 10_000, 100):
        events = [("gunshot", 1.0, t), ("scream", 1.0, t)] if t % 1000 == 0 else []
        levels.append(tick(s, t, person_present=True, audio_events=events).level)
    assert max(levels) == 1


def test_palm_confirmed_forces_at_least_alert_level():
    s = RiskScorer()
    r = tick(s, 0, person_present=True, palm_confirmed=True)
    assert r.level >= 2 and "palm-confirmed" in r.reasons


def test_critical_confirmed_forces_level_three():
    s = RiskScorer()
    r = tick(s, 0, person_present=True, critical_confirmed=True)
    assert r.level == 3 and "critical-confirmed" in r.reasons


def test_gesture_plus_audio_corroboration_reaches_alert_without_confirmation():
    cfg = RiskConfig()
    s = RiskScorer(cfg)
    levels = []
    for t in range(0, 5_000, 100):
        events = [("scream", 0.9, t)] if t == 500 else []
        levels.append(tick(s, t, person_present=True, palm_progress=min(1.0, t / 5000),
                           critical_stage="open-palm", audio_events=events).level)
    assert max(levels) >= 2


def test_alert_needs_dwell_time():
    cfg = RiskConfig(alert_dwell_ms=1500)
    s = RiskScorer(cfg)
    # force a high fused score without hard rules: two channels high
    levels = [tick(s, t, person_present=True, palm_progress=0.95, critical_stage="thumb-folded",
                   audio_events=[("gunshot", 1.0, t)] if t == 0 else []).level for t in range(0, 1400, 100)]
    assert 2 not in levels  # not yet 1.5 s above T2
    r = run(s, 1400, 2000, person_present=True, palm_progress=0.95, critical_stage="thumb-folded")
    assert r.level >= 2


def test_hysteresis_holds_level_until_release():
    cfg = RiskConfig(release_ms=2000)
    s = RiskScorer(cfg)
    tick(s, 0, person_present=True, palm_confirmed=True)
    r = tick(s, 500, person_present=True)
    assert r.level >= 2  # held: release time not elapsed
    r = run(s, 600, 20_000, person_present=True)
    assert r.level == 0


def test_no_person_halves_audio_weight():
    a = RiskScorer().update(RiskInput(t_ms=0, person_present=True, audio_events=[("glass", 1.0, 0.0)]))
    b = RiskScorer().update(RiskInput(t_ms=0, person_present=False, audio_events=[("glass", 1.0, 0.0)]))
    assert b.risk == pytest.approx(a.risk * RiskConfig().audio_weight_without_person, rel=0.05)


def test_shadow_classifier_counts_less_than_rules():
    s1, s2 = RiskScorer(), RiskScorer()
    r_rules = tick(s1, 0, person_present=True, critical_stage="thumb-folded")
    r_shadow = tick(s2, 0, person_present=True, shadow_stage="thumb-folded")
    assert 0 < r_shadow.risk < r_rules.risk


def test_stale_or_backwards_time_is_ignored():
    s = RiskScorer()
    tick(s, 1000, person_present=True, palm_progress=0.5)
    r = tick(s, 900, person_present=True, palm_progress=1.0)
    assert r.ignored and s.last_t_ms == 1000


def test_deterministic_for_same_inputs():
    def trace():
        s = RiskScorer()
        return [tick(s, t, person_present=t % 700 < 400, palm_progress=(t % 5000) / 5000,
                     audio_events=[("impact", 0.7, t)] if t % 3000 == 0 else []).risk for t in range(0, 30_000, 100)]

    assert trace() == trace()


def test_config_round_trip_and_validation(tmp_path):
    cfg = RiskConfig(t_watch=0.25)
    path = tmp_path / "risk.json"
    cfg.save(path)
    assert RiskConfig.load(path).t_watch == 0.25
    path.write_text('{"t_watch": 0.9, "t_alert": 0.5}')
    with pytest.raises(ValueError):
        RiskConfig.load(path)


def test_wire_format_is_metadata_only():
    s = RiskScorer()
    r = tick(s, 0, person_present=True, audio_events=[("glass", 0.9, 0.0)])
    wire = r.to_wire()
    assert set(wire) == {"risk", "level", "levelName", "channels", "reasons", "advisoryOnly"}
    assert wire["advisoryOnly"] is True


def test_palm_confirmation_never_lowers_an_active_critical_floor():
    s = RiskScorer()
    tick(s, 0, person_present=True, critical_confirmed=True)
    r = tick(s, 100, person_present=True, palm_confirmed=True)
    assert r.level == 3


def test_unconfirmed_gesture_alone_stays_at_watch():
    s = RiskScorer()
    levels = [tick(s, t, person_present=True, palm_progress=min(0.99, t / 5000), critical_stage="thumb-folded").level
              for t in range(0, 20_000, 100)]
    assert max(levels) == 1


def test_score_alone_never_reaches_critical_without_the_critical_sequence():
    s = RiskScorer()
    levels = [tick(s, 0, person_present=True, palm_confirmed=True).level]
    for t in range(100, 20_000, 100):
        events = [("gunshot", 1.0, t)] if t % 5000 == 0 else []
        levels.append(tick(s, t, person_present=True, audio_events=events).level)
    assert max(levels) == 2


def test_audio_alone_cannot_hold_alert_after_gesture_fades():
    s = RiskScorer()
    tick(s, 0, person_present=True, palm_confirmed=True)
    level = 0
    for t in range(100, 25_000, 100):
        events = [("gunshot", 1.0, t), ("scream", 1.0, t)] if t % 2000 == 0 else []
        out = tick(s, t, person_present=True, audio_events=events)
        if out.channels["gesture"] < RiskConfig().gesture_min_for_alert and t > 4_000:
            level = max(level, out.level)
    assert level <= 1


def test_corroboration_window_links_audio_then_later_gesture():
    cfg = RiskConfig()
    near, far = RiskScorer(cfg), RiskScorer(cfg)
    tick(near, 0, person_present=True, audio_events=[("scream", 0.9, 0.0)])
    tick(far, 0, person_present=True, audio_events=[("scream", 0.9, 0.0)])
    r_near = tick(near, 4_000, person_present=True, critical_stage="thumb-folded")
    r_far = tick(far, 15_000, person_present=True, critical_stage="thumb-folded")
    assert "gesture+audio" in r_near.reasons and "gesture+audio" not in r_far.reasons
