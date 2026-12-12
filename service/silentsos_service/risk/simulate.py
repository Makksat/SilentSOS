"""Seeded scenario simulator for the advisory risk score.

    python -m silentsos_service.risk.simulate [--hours 8] [--seed 1] [--out models/risk_sim_metrics.json]

No camera, no microphone: inputs are synthetic 10 Hz streams. Benign scenarios measure
false alerts per hour; incident scenarios measure latency from onset to each level.
Audio false events are drawn as a Poisson process with the per-group false-alarm rates
measured on public datasets (models/audio_metrics.json, test split), optionally scaled
up to stress a noisy small warehouse. Every audio event arrives with the detector's
minimum delay (first window + one hop) after its onset.
"""

from __future__ import annotations

import argparse
import json
import random
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Dict, Iterator, List, Optional, Tuple

from .score import RiskConfig, RiskInput, RiskScorer

SERVICE_DIR = Path(__file__).resolve().parents[2]
AUDIO_METRICS = SERVICE_DIR / "models" / "audio_metrics.json"
DEFAULT_OUT = SERVICE_DIR / "models" / "risk_sim_metrics.json"
STEP_MS = 100
AUDIO_DELAY_MS = 975  # one 0.975 s window (impulsive groups need a single window)
FALLBACK_FA_PER_HOUR = {"gunshot": 0.5, "glass": 0.5, "impact": 1.0, "scream": 1.0, "crying": 1.0}


def audio_false_alarm_rates(path: Path = AUDIO_METRICS) -> Tuple[Dict[str, float], str]:
    try:
        groups = json.loads(path.read_text())["test_at_chosen"]["groups"]
        rates = {g: float(r["false_alarms_per_hour_on_negatives"] or 0.0) for g, r in groups.items()}
        return rates, f"{path.name} test_at_chosen"
    except (OSError, ValueError, KeyError, TypeError):
        return dict(FALLBACK_FA_PER_HOUR), "fallback constants (audio_metrics.json missing)"


@dataclass
class Scene:
    """Mutable per-tick state a scenario script writes into."""

    person_present: bool = False
    palm_progress: float = 0.0
    palm_confirmed: bool = False
    critical_stage: str = "idle"
    critical_confirmed: bool = False
    shadow_stage: str = "idle"
    audio_events: List[Tuple[str, float, float]] = field(default_factory=list)


Script = Callable[[int, Scene, random.Random], None]


def stream(script: Script, duration_ms: int, rng: random.Random) -> Iterator[RiskInput]:
    pending: List[Tuple[float, str, float]] = []  # (deliver_at, group, score)
    for t in range(0, duration_ms + 1, STEP_MS):
        scene = Scene()
        script(t, scene, rng)
        for group, score, onset in scene.audio_events:
            pending.append((onset + AUDIO_DELAY_MS, group, score))
        due = [(g, s, at) for at, g, s in pending if at <= t]
        pending = [p for p in pending if p[0] > t]
        yield RiskInput(t_ms=t, person_present=scene.person_present, palm_progress=scene.palm_progress,
                        palm_confirmed=scene.palm_confirmed, critical_stage=scene.critical_stage,
                        critical_confirmed=scene.critical_confirmed, shadow_stage=scene.shadow_stage,
                        audio_events=due)


# --- benign scripts -----------------------------------------------------------------------

def benign_script(audio_rates: Dict[str, float], audio_scale: float, person_share: float,
                  palm_raises_per_hour: float) -> Script:
    """People come and go; short partial palm raises (waving, stretching) that never confirm;
    false audio events at the measured rates x audio_scale."""
    state = {"present_until": -1, "absent_until": -1, "raise": None}

    def script(t: int, scene: Scene, rng: random.Random) -> None:
        # presence: alternating visits (mean 5 min) and absences sized to hit person_share
        if t >= state["present_until"] and t >= state["absent_until"]:
            if rng.random() < person_share:
                state["present_until"] = t + int(rng.expovariate(1 / 300_000))
            else:
                state["absent_until"] = t + int(rng.expovariate(1 / 300_000))
        scene.person_present = t < state["present_until"]
        # partial palm raises: 0.5-4 s of evidence, below the 5 s confirmation
        if scene.person_present and state["raise"] is None:
            if rng.random() < palm_raises_per_hour * STEP_MS / 3_600_000 / max(person_share, 1e-6):
                state["raise"] = (t, rng.uniform(500, 4_000))
        if state["raise"] is not None:
            start, length = state["raise"]
            if t - start <= length:
                scene.palm_progress = (t - start) / 5_000
                scene.critical_stage = "open-palm"
            else:
                state["raise"] = None
        for group, rate in audio_rates.items():
            if rng.random() < rate * audio_scale * STEP_MS / 3_600_000:
                scene.audio_events.append((group, rng.uniform(0.5, 1.0), t))

    return script


# --- incident scripts (onset at 10 s) -----------------------------------------------------

ONSET = 10_000


def palm_five_seconds(t: int, scene: Scene, rng: random.Random) -> None:
    scene.person_present = True
    if ONSET <= t < ONSET + 5_000:
        scene.palm_progress, scene.critical_stage = (t - ONSET) / 5_000, "open-palm"
    elif t == ONSET + 5_000:
        scene.palm_progress, scene.palm_confirmed = 1.0, True


def critical_sequence(t: int, scene: Scene, rng: random.Random) -> None:
    scene.person_present = True
    if ONSET <= t < ONSET + 1_000:
        scene.critical_stage, scene.palm_progress = "open-palm", (t - ONSET) / 5_000
    elif ONSET + 1_000 <= t < ONSET + 2_000:
        scene.critical_stage = "thumb-folded"
    elif t == ONSET + 2_000:
        scene.critical_stage, scene.critical_confirmed = "completed", True


def gunshot_only(t: int, scene: Scene, rng: random.Random) -> None:
    scene.person_present = True
    if t == ONSET:
        scene.audio_events.append(("gunshot", 0.9, t))


def scream_and_partial_palm(t: int, scene: Scene, rng: random.Random) -> None:
    scene.person_present = True
    if t == ONSET:
        scene.audio_events.append(("scream", 0.8, t))
    if ONSET <= t < ONSET + 3_000:
        scene.palm_progress, scene.critical_stage = (t - ONSET) / 5_000, "open-palm"


def glass_then_thumb_tuck(t: int, scene: Scene, rng: random.Random) -> None:
    scene.person_present = True
    if t == ONSET:
        scene.audio_events.append(("glass", 0.9, t))
    if ONSET + 500 <= t < ONSET + 1_500:
        scene.critical_stage = "open-palm"
    elif ONSET + 1_500 <= t < ONSET + 4_000:
        scene.critical_stage = "thumb-folded"  # held, never completed by the rules


def shadow_only_sequence(t: int, scene: Scene, rng: random.Random) -> None:
    scene.person_present = True
    if ONSET <= t < ONSET + 1_000:
        scene.shadow_stage = "open-palm"
    elif ONSET + 1_000 <= t < ONSET + 3_000:
        scene.shadow_stage = "thumb-folded"
    elif ONSET + 3_000 <= t < ONSET + 3_500:
        scene.shadow_stage = "completed"


INCIDENTS: Dict[str, Script] = {
    "palm_5s": palm_five_seconds,
    "critical_sequence": critical_sequence,
    "gunshot_only": gunshot_only,
    "scream_plus_3s_palm": scream_and_partial_palm,
    "glass_plus_held_thumb_tuck": glass_then_thumb_tuck,
    "shadow_classifier_sequence_only": shadow_only_sequence,
}


def run_benign(config: RiskConfig, script: Script, hours: float, seed: int) -> dict:
    rng = random.Random(seed)
    scorer = RiskScorer(config)
    entries = {1: 0, 2: 0, 3: 0}
    time_at = {0: 0, 1: 0, 2: 0, 3: 0}
    level = 0
    for obs in stream(script, int(hours * 3_600_000), rng):
        new = scorer.update(obs).level
        if new > level:
            for lvl in range(level + 1, new + 1):
                entries[lvl] += 1
        level = new
        time_at[level] += STEP_MS
    return {
        "hours": hours,
        "watch_entries_per_hour": round(entries[1] / hours, 3),
        "alert_entries_per_hour": round(entries[2] / hours, 3),
        "critical_entries_per_hour": round(entries[3] / hours, 3),
        "share_of_time_at_watch_or_above": round(sum(time_at[l] for l in (1, 2, 3)) / sum(time_at.values()), 5),
    }


def run_incident(config: RiskConfig, script: Script, seed: int, duration_ms: int = 40_000) -> dict:
    scorer = RiskScorer(config)
    first: Dict[int, Optional[float]] = {1: None, 2: None, 3: None}
    peak = 0
    peak_risk = 0.0
    for obs in stream(script, duration_ms, random.Random(seed)):
        out = scorer.update(obs)
        peak = max(peak, out.level)
        peak_risk = max(peak_risk, out.risk)
        for lvl in (1, 2, 3):
            if out.level >= lvl and first[lvl] is None:
                first[lvl] = obs.t_ms
    return {
        "peak_level": peak,
        "peak_risk": round(peak_risk, 4),
        **{f"latency_to_{name}_s": (None if first[l] is None else round((first[l] - ONSET) / 1000, 2))
           for l, name in ((1, "watch"), (2, "alert"), (3, "critical"))},
    }


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--hours", type=float, default=8.0, help="simulated hours per benign scenario")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--config", type=Path, help="risk config JSON (default: built-in)")
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT)
    args = ap.parse_args(argv)
    config = RiskConfig.load(args.config) if args.config else RiskConfig()
    rates, rates_source = audio_false_alarm_rates()
    benign = {
        "office_measured_audio_rates": benign_script(rates, 1.0, 0.6, 6),
        "busy_room_audio_x5_palm_raises_20ph": benign_script(rates, 5.0, 0.9, 20),
        "noisy_warehouse_audio_x20": benign_script(rates, 20.0, 0.7, 6),
        "empty_room_audio_x5": benign_script(rates, 5.0, 0.0, 0),
    }
    report = {
        "config": config.__dict__,
        "audio_false_alarm_rates_per_hour": rates,
        "audio_rates_source": rates_source,
        "audio_event_delay_s": AUDIO_DELAY_MS / 1000,
        "benign": {name: run_benign(config, s, args.hours, args.seed + i) for i, (name, s) in enumerate(benign.items())},
        "incidents": {name: run_incident(config, s, args.seed) for name, s in INCIDENTS.items()},
        "note": "synthetic streams; benign scenarios are assumptions about a small room, not recordings",
    }
    args.out.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({"benign": report["benign"], "incidents": report["incidents"]}, indent=1))


if __name__ == "__main__":
    main()
