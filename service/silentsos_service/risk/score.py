"""Risk score R(t) (review §5): calibratable fusion of gesture, audio and presence.

Stdlib only (portable to the camera, like core/). Advisory: it reads what the deterministic
pipeline and the optional detectors already decided and never feeds back into them.

Channels in [0, 1]:
  gesture  max(palm validation progress x palm_progress_max, critical-sequence stage value,
           shadow stage value x shadow_factor); a confirmed palm or critical sequence latches
           1.0 and decays with tau_gesture_ms. Unconfirmed gestures alone stay below t_alert:
           the deterministic rules, not the score, confirm a gesture.
  audio    max over recent audio events of group_weight x score x exp(-age / tau_audio_ms);
           multiplied by audio_weight_without_person when no person was seen recently.
  presence 1 if a person (hand) was seen within presence_hold_ms, else 0 (context only).

R = 1 - (1 - w_g*gesture) * (1 - w_a*audio); if both channels passed their corroboration
minimum within corroboration_window_ms (one of them still above it now),
R += corroboration_bonus * (1 - R).

Levels 0 quiet, 1 watch, 2 alert, 3 critical, from thresholds t_watch < t_alert < t_critical:
  * entering level >= 2 from the score needs dwell (alert_dwell_ms above the threshold);
  * leaving a level needs R below (threshold - hysteresis) for release_ms;
  * hard rules: critical sequence confirmed -> 3; palm confirmed -> at least 2 (both held
    for hard_hold_ms); without gesture evidence (gesture < gesture_min_for_alert) the level
    is capped at 1, also while holding a level, so audio alone can only reach "watch";
  * the score alone reaches 3 only while the rules see the critical sequence in progress
    (thumb-folded or completed); otherwise it is capped at 2.
"""

from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass, field, fields
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

LEVEL_NAMES = ("quiet", "watch", "alert", "critical")
STAGE_VALUE = {"idle": 0.0, "open-palm": 0.2, "thumb-folded": 0.6, "completed": 1.0}

AudioEventTuple = Tuple[str, float, float]  # (group, score, t_ms)


@dataclass
class RiskConfig:
    weights: Dict[str, float] = field(default_factory=lambda: {"gesture": 0.9, "audio": 0.6})
    audio_group_weights: Dict[str, float] = field(default_factory=lambda: {
        "gunshot": 1.0, "scream": 0.8, "glass": 0.7, "impact": 0.5, "crying": 0.4})
    shadow_factor: float = 0.6
    palm_progress_max: float = 0.6  # an unconfirmed palm alone stays below t_alert
    tau_audio_ms: float = 8_000.0
    tau_gesture_ms: float = 10_000.0
    presence_hold_ms: float = 3_000.0
    audio_weight_without_person: float = 0.5
    corroboration_gesture_min: float = 0.3
    corroboration_audio_min: float = 0.3
    corroboration_window_ms: float = 10_000.0
    corroboration_bonus: float = 0.5
    gesture_min_for_alert: float = 0.3
    t_watch: float = 0.3
    t_alert: float = 0.6
    t_critical: float = 0.85
    hysteresis: float = 0.1
    alert_dwell_ms: float = 1_500.0
    release_ms: float = 2_000.0
    hard_hold_ms: float = 3_000.0

    def __post_init__(self) -> None:
        if not 0 < self.t_watch < self.t_alert < self.t_critical <= 1:
            raise ValueError("thresholds must satisfy 0 < t_watch < t_alert < t_critical <= 1")
        if not 0 <= self.hysteresis < self.t_watch:
            raise ValueError("hysteresis must be in [0, t_watch)")
        for name, value in {**self.weights, **self.audio_group_weights}.items():
            if not 0 <= value <= 1:
                raise ValueError(f"weight {name} must be in [0, 1]")

    def thresholds(self) -> Tuple[float, float, float]:
        return self.t_watch, self.t_alert, self.t_critical

    def save(self, path: Path) -> None:
        Path(path).write_text(json.dumps(asdict(self), indent=2) + "\n")

    @classmethod
    def load(cls, path: Path) -> "RiskConfig":
        raw = json.loads(Path(path).read_text())
        known = {f.name for f in fields(cls)}
        unknown = set(raw) - known
        if unknown:
            raise ValueError(f"unknown risk config keys: {sorted(unknown)}")
        return cls(**raw)


@dataclass(frozen=True)
class RiskInput:
    t_ms: float
    person_present: bool = False
    palm_progress: float = 0.0
    palm_confirmed: bool = False
    critical_stage: str = "idle"
    critical_confirmed: bool = False
    shadow_stage: str = "idle"
    audio_events: Sequence[AudioEventTuple] = ()


@dataclass
class RiskOutput:
    risk: float
    level: int
    channels: Dict[str, float]
    reasons: List[str]
    ignored: bool = False

    def to_wire(self) -> dict:
        return {"risk": round(self.risk, 4), "level": self.level, "levelName": LEVEL_NAMES[self.level],
                "channels": {k: round(v, 4) for k, v in self.channels.items()},
                "reasons": list(self.reasons), "advisoryOnly": True}


class RiskScorer:
    def __init__(self, config: Optional[RiskConfig] = None) -> None:
        self.config = config or RiskConfig()
        self.reset()

    def reset(self) -> None:
        self.last_t_ms: Optional[float] = None
        self._audio: List[Tuple[float, float]] = []  # (weighted score, t_ms)
        self._gesture_latch: Optional[Tuple[float, float]] = None  # (value, t_ms)
        self._last_person_ms: Optional[float] = None
        self._floor: Tuple[int, float] = (0, -math.inf)  # (level, until_ms)
        self._level = 0
        self._above_since: Dict[int, Optional[float]] = {2: None, 3: None}
        self._below_since: Optional[float] = None
        self._last_gesture_hi: Optional[float] = None
        self._last_audio_hi: Optional[float] = None
        self._last: Optional[RiskOutput] = None

    def update(self, obs: RiskInput) -> RiskOutput:
        cfg = self.config
        t = float(obs.t_ms)
        if self.last_t_ms is not None and t < self.last_t_ms:
            out = self._last or RiskOutput(0.0, 0, {"gesture": 0.0, "audio": 0.0, "presence": 0.0}, [])
            return RiskOutput(out.risk, out.level, dict(out.channels), list(out.reasons), ignored=True)
        self.last_t_ms = t
        reasons: List[str] = []

        # presence
        if obs.person_present:
            self._last_person_ms = t
        present = self._last_person_ms is not None and t - self._last_person_ms <= cfg.presence_hold_ms

        # gesture channel
        if obs.critical_confirmed or obs.palm_confirmed:
            self._gesture_latch = (1.0, t)
        latched = 0.0
        if self._gesture_latch is not None:
            value, since = self._gesture_latch
            latched = value * math.exp(-(t - since) / cfg.tau_gesture_ms)
        gesture = max(
            cfg.palm_progress_max * min(1.0, max(0.0, obs.palm_progress)),
            STAGE_VALUE.get(obs.critical_stage, 0.0),
            cfg.shadow_factor * STAGE_VALUE.get(obs.shadow_stage, 0.0),
            latched,
        )

        # audio channel
        for group, score, t_event in obs.audio_events:
            w = cfg.audio_group_weights.get(group, 0.0)
            if w > 0 and score > 0:
                self._audio.append((w * min(1.0, float(score)), min(float(t_event), t)))
        audio = 0.0
        kept = []
        for value, t_event in self._audio:
            v = value * math.exp(-(t - t_event) / cfg.tau_audio_ms)
            if v >= 1e-3:
                kept.append((value, t_event))
                audio = max(audio, v)
        self._audio = kept
        if not present:
            audio *= cfg.audio_weight_without_person

        # fusion
        risk = 1 - (1 - cfg.weights["gesture"] * gesture) * (1 - cfg.weights["audio"] * audio)
        if gesture >= cfg.corroboration_gesture_min:
            self._last_gesture_hi = t
        if audio >= cfg.corroboration_audio_min:
            self._last_audio_hi = t
        # Both channels were high within the window (not necessarily at the same tick), and at
        # least one of them is high now: e.g. a scream, then a palm raised a few seconds later.
        if (self._last_gesture_hi is not None and self._last_audio_hi is not None
                and t - self._last_gesture_hi <= cfg.corroboration_window_ms
                and t - self._last_audio_hi <= cfg.corroboration_window_ms
                and (gesture >= cfg.corroboration_gesture_min or audio >= cfg.corroboration_audio_min)):
            risk += cfg.corroboration_bonus * (1 - risk)
            reasons.append("gesture+audio")
        risk = min(1.0, max(0.0, risk))

        # hard rules
        if obs.critical_confirmed:
            self._floor = (3, t + cfg.hard_hold_ms)
            reasons.append("critical-confirmed")
        elif obs.palm_confirmed:
            active = self._floor[0] if t <= self._floor[1] else 0
            if active < 3:  # never lowers an active critical floor
                self._floor = (2, t + cfg.hard_hold_ms)
            reasons.append("palm-confirmed")
        floor = self._floor[0] if t <= self._floor[1] else 0

        critical_in_progress = obs.critical_stage in ("thumb-folded", "completed")
        level = self._next_level(risk, gesture, t, floor, reasons, critical_in_progress)
        out = RiskOutput(risk, level, {"gesture": gesture, "audio": audio, "presence": 1.0 if present else 0.0}, reasons)
        self._last = out
        return out

    def _score_level(self, risk: float) -> int:
        level = 0
        for i, threshold in enumerate(self.config.thresholds(), start=1):
            if risk >= threshold:
                level = i
        return level

    def _next_level(self, risk: float, gesture: float, t: float, floor: int, reasons: List[str],
                    critical_in_progress: bool = False) -> int:
        cfg = self.config
        target = self._score_level(risk)
        # dwell for levels >= 2 reached by the score alone
        for lvl in (2, 3):
            threshold = cfg.thresholds()[lvl - 1]
            if risk >= threshold:
                if self._above_since[lvl] is None:
                    self._above_since[lvl] = t
            else:
                self._above_since[lvl] = None
        while target >= 2:
            since = self._above_since[target]
            if since is not None and t - since >= cfg.alert_dwell_ms:
                break
            target -= 1
        if target == 3 and not critical_in_progress:
            target = 2
            reasons.append("no-critical-sequence-cap")
        if target >= 2 and gesture < cfg.gesture_min_for_alert:
            target = 1
            reasons.append("no-gesture-cap")
        target = max(target, floor)
        # The caps also apply while a level is being held by hysteresis.
        cap = 3 if (critical_in_progress or floor >= 3) else 2
        if gesture < cfg.gesture_min_for_alert and floor < 2:
            cap = 1
        if self._level > max(cap, target):
            self._level = max(cap, target)
            self._below_since = None

        if target >= self._level:
            self._level = target
            self._below_since = None
            return self._level
        # going down: hysteresis + release time, one level at a time
        threshold = cfg.thresholds()[self._level - 1]
        if floor < self._level and risk < threshold - cfg.hysteresis:
            if self._below_since is None:
                self._below_since = t
            if t - self._below_since >= cfg.release_ms:
                self._level -= 1
                self._below_since = t if self._level > target else None
        else:
            self._below_since = None
        return self._level
