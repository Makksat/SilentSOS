"""Scenario simulator: seeded, and the default config meets its own targets on short runs."""

from __future__ import annotations

from silentsos_service.risk.score import RiskConfig
from silentsos_service.risk.simulate import (FALLBACK_FA_PER_HOUR, INCIDENTS, benign_script, run_benign,
                                             run_incident)


def test_simulation_is_deterministic_for_a_seed():
    a = run_benign(RiskConfig(), benign_script(FALLBACK_FA_PER_HOUR, 5.0, 0.8, 20), 0.5, seed=3)
    b = run_benign(RiskConfig(), benign_script(FALLBACK_FA_PER_HOUR, 5.0, 0.8, 20), 0.5, seed=3)
    assert a == b


def test_benign_noise_does_not_alert():
    r = run_benign(RiskConfig(), benign_script(FALLBACK_FA_PER_HOUR, 20.0, 0.9, 20), 1.0, seed=7)
    assert r["alert_entries_per_hour"] == 0 and r["critical_entries_per_hour"] == 0


def test_incident_levels_and_latencies():
    cfg = RiskConfig()
    palm = run_incident(cfg, INCIDENTS["palm_5s"], seed=1)
    assert palm["peak_level"] == 2 and palm["latency_to_alert_s"] <= 5.1
    crit = run_incident(cfg, INCIDENTS["critical_sequence"], seed=1)
    assert crit["peak_level"] == 3 and crit["latency_to_critical_s"] <= 2.1
    assert run_incident(cfg, INCIDENTS["gunshot_only"], seed=1)["peak_level"] == 1  # audio alone: watch only
    assert run_incident(cfg, INCIDENTS["shadow_classifier_sequence_only"], seed=1)["peak_level"] <= 1
