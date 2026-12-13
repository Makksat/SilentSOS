"""Five-second open-palm evidence accumulator. Port of src/gestureStateMachine.ts."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Literal, Optional

ValidationPhase = Literal["idle", "validating", "awaiting-release"]
ResetReason = Literal[
    "none",
    "manual-reset",
    "stale-frame",
    "hand-changed",
    "gesture-interrupted",
    "conflicting-gesture",
    "gesture-released",
    "out-of-order-frame",
]


@dataclass(frozen=True)
class GestureObservation:
    timestamp_ms: float
    gesture_name: Optional[str]
    confidence: float
    hand_id: Optional[str]


@dataclass(frozen=True)
class ValidationConfig:
    entry_confidence_threshold: float = 0.7
    continuation_confidence_threshold: float = 0.62
    conflicting_gesture_threshold: float = 0.7
    confidence_smoothing_alpha: float = 0.35
    confirmation_ms: float = 5_000
    interruption_tolerance_ms: float = 500
    stale_frame_ms: float = 500


DEFAULT_VALIDATION_CONFIG = ValidationConfig()


@dataclass(frozen=True)
class ValidationSnapshot:
    phase: ValidationPhase
    elapsed_ms: float
    progress: float
    confirmed_now: bool
    smoothed_confidence: float
    last_reset_reason: ResetReason


class GestureValidationMachine:
    def __init__(self, config: ValidationConfig = DEFAULT_VALIDATION_CONFIG) -> None:
        self._config = config
        self._phase: ValidationPhase = "idle"
        self._accumulated_evidence_ms: float = 0
        self._tracked_hand_id: Optional[str] = None
        self._interruption_started_at: Optional[float] = None
        self._release_started_at: Optional[float] = None
        self._last_frame_at: Optional[float] = None
        self._previous_frame_was_evidence = False
        self._smoothing_hand_id: Optional[str] = None
        self._smoothed_confidence: float = 0
        self._has_smoothed_sample = False
        self._last_reset_reason: ResetReason = "none"

    def process(self, observation: GestureObservation) -> ValidationSnapshot:
        config = self._config
        now = observation.timestamp_ms
        if not _is_finite(now):
            return self._snapshot(False)

        if self._last_frame_at is not None and now <= self._last_frame_at:
            self._last_reset_reason = "out-of-order-frame"
            return self._snapshot(False)

        previous_frame_at = self._last_frame_at
        frame_gap_ms = 0 if previous_frame_at is None else now - previous_frame_at
        has_stale_gap = previous_frame_at is not None and frame_gap_ms > config.stale_frame_ms

        if has_stale_gap:
            if self._phase == "validating":
                self._clear_validation("stale-frame")
            if self._phase == "awaiting-release":
                self._release_started_at = None
            self._reset_smoothing()
        self._last_frame_at = now

        hand_changed = (
            self._phase == "validating"
            and self._tracked_hand_id is not None
            and observation.hand_id is not None
            and observation.hand_id != self._tracked_hand_id
        )
        if hand_changed:
            self._clear_validation("hand-changed")
            self._reset_smoothing()

        self._update_smoothed_confidence(observation)
        is_open_palm = observation.gesture_name == "Open_Palm" and observation.hand_id is not None

        if self._phase == "awaiting-release":
            if is_open_palm:
                self._release_started_at = None
            elif self._release_started_at is None:
                self._release_started_at = now
            elif now - self._release_started_at >= config.interruption_tolerance_ms:
                self._phase = "idle"
                self._release_started_at = None
                self._accumulated_evidence_ms = 0
                self._last_reset_reason = "gesture-released"
            return self._snapshot(False)

        is_conflicting_gesture = (
            observation.gesture_name is not None
            and observation.gesture_name != "Open_Palm"
            and observation.confidence >= config.conflicting_gesture_threshold
        )
        if self._phase == "validating" and is_conflicting_gesture:
            self._clear_validation("conflicting-gesture")
            return self._snapshot(False)

        if self._phase == "idle":
            can_enter = is_open_palm and self._smoothed_confidence >= config.entry_confidence_threshold
            if can_enter:
                self._phase = "validating"
                self._tracked_hand_id = observation.hand_id
                self._interruption_started_at = None
                self._previous_frame_was_evidence = True
            return self._snapshot(False)

        is_continuation_evidence = (
            is_open_palm
            and observation.hand_id == self._tracked_hand_id
            and self._smoothed_confidence >= config.continuation_confidence_threshold
        )

        if is_continuation_evidence:
            if self._previous_frame_was_evidence and not has_stale_gap:
                self._accumulated_evidence_ms += frame_gap_ms
            self._previous_frame_was_evidence = True
            self._interruption_started_at = None

            if self._accumulated_evidence_ms >= config.confirmation_ms:
                self._accumulated_evidence_ms = config.confirmation_ms
                self._phase = "awaiting-release"
                self._tracked_hand_id = None
                self._previous_frame_was_evidence = False
                return self._snapshot(True)
        else:
            self._previous_frame_was_evidence = False
            if self._interruption_started_at is None:
                self._interruption_started_at = now
            if now - self._interruption_started_at >= config.interruption_tolerance_ms:
                self._clear_validation("gesture-interrupted")

        return self._snapshot(False)

    def reset(self) -> ValidationSnapshot:
        self._phase = "idle"
        self._accumulated_evidence_ms = 0
        self._tracked_hand_id = None
        self._interruption_started_at = None
        self._release_started_at = None
        self._last_frame_at = None
        self._previous_frame_was_evidence = False
        self._reset_smoothing()
        self._last_reset_reason = "manual-reset"
        return self._snapshot(False)

    def _clear_validation(self, reason: ResetReason) -> None:
        self._phase = "idle"
        self._accumulated_evidence_ms = 0
        self._tracked_hand_id = None
        self._interruption_started_at = None
        self._previous_frame_was_evidence = False
        self._last_reset_reason = reason

    def _update_smoothed_confidence(self, observation: GestureObservation) -> None:
        if observation.gesture_name != "Open_Palm" or observation.hand_id is None:
            self._reset_smoothing()
            return
        if observation.hand_id != self._smoothing_hand_id or not self._has_smoothed_sample:
            self._smoothed_confidence = observation.confidence
            self._smoothing_hand_id = observation.hand_id
            self._has_smoothed_sample = True
            return
        alpha = self._config.confidence_smoothing_alpha
        self._smoothed_confidence = alpha * observation.confidence + (1 - alpha) * self._smoothed_confidence

    def _reset_smoothing(self) -> None:
        self._smoothed_confidence = 0
        self._smoothing_hand_id = None
        self._has_smoothed_sample = False

    def _snapshot(self, confirmed_now: bool) -> ValidationSnapshot:
        confirmation_ms = self._config.confirmation_ms
        elapsed_ms = confirmation_ms if self._phase == "awaiting-release" else self._accumulated_evidence_ms
        return ValidationSnapshot(
            phase=self._phase,
            elapsed_ms=elapsed_ms,
            progress=min(1, elapsed_ms / confirmation_ms),
            confirmed_now=confirmed_now,
            smoothed_confidence=self._smoothed_confidence,
            last_reset_reason=self._last_reset_reason,
        )


def _is_finite(value: float) -> bool:
    return isinstance(value, (int, float)) and math.isfinite(value)
