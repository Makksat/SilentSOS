"""Open palm -> thumb folded -> closed fist sequence. Port of src/criticalSequence.ts.

Experimental until physically accepted with both hands. Never proof of danger.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Literal, Optional

from .hand_geometry import GeometricHandPose

CriticalSequenceStage = Literal["idle", "open-palm", "thumb-folded", "completed"]


@dataclass(frozen=True)
class CriticalSequenceObservation:
    timestamp_ms: float
    hand_id: Optional[str]
    pose: GeometricHandPose


@dataclass(frozen=True)
class CriticalSequenceSnapshot:
    stage: CriticalSequenceStage
    previous_stage: CriticalSequenceStage
    confirmed_now: bool
    overrides_standard: bool
    reset_reason: str
    candidate_pose: Optional[GeometricHandPose]
    stage_stability_ms: float
    sequence_elapsed_ms: float
    sequence_remaining_ms: float


class CriticalSequenceMachine:
    def __init__(
        self,
        stable_stage_ms: float = 250,
        sequence_window_ms: float = 10_000,
        interruption_tolerance_ms: float = 700,
    ) -> None:
        self._stable_stage_ms = stable_stage_ms
        self._sequence_window_ms = sequence_window_ms
        self._interruption_tolerance_ms = interruption_tolerance_ms
        self._stage: CriticalSequenceStage = "idle"
        self._previous_stage: CriticalSequenceStage = "idle"
        self._hand_id: Optional[str] = None
        self._sequence_started_at: Optional[float] = None
        self._candidate_pose: Optional[GeometricHandPose] = None
        self._candidate_started_at: Optional[float] = None
        self._interruption_started_at: Optional[float] = None
        self._last_frame_at: Optional[float] = None
        self._reset_reason = "none"

    def process(self, observation: CriticalSequenceObservation) -> CriticalSequenceSnapshot:
        now = observation.timestamp_ms
        if not math.isfinite(now) or (self._last_frame_at is not None and now <= self._last_frame_at):
            return self._snapshot(False)
        if self._last_frame_at is not None and now - self._last_frame_at > self._interruption_tolerance_ms:
            self.reset("stale-frame")
        self._last_frame_at = now

        if self._stage == "completed":
            if observation.pose == "closed-fist" and observation.hand_id is not None:
                self._interruption_started_at = None
            elif self._interruption_started_at is None:
                self._interruption_started_at = now
            elif now - self._interruption_started_at >= self._interruption_tolerance_ms:
                self.reset("released")
            return self._snapshot(False)

        if self._hand_id is not None and observation.hand_id is not None and observation.hand_id != self._hand_id:
            self.reset("hand-changed")
        if self._sequence_started_at is not None and now - self._sequence_started_at > self._sequence_window_ms:
            self.reset("sequence-timeout")

        if self._stage == "idle":
            if observation.pose == "open-palm" and observation.hand_id is not None:
                if self._stable_candidate("open-palm", now):
                    self._previous_stage = self._stage
                    self._stage = "open-palm"
                    self._hand_id = observation.hand_id
                    self._sequence_started_at = self._candidate_started_at
                    self._clear_candidate()
            else:
                self._clear_candidate()
            return self._snapshot(False)

        if observation.hand_id != self._hand_id:
            return self._handle_interruption(now, "hand-lost")

        if self._stage == "open-palm":
            if observation.pose == "thumb-folded":
                self._interruption_started_at = None
                if self._stable_candidate("thumb-folded", now):
                    self._previous_stage = self._stage
                    self._stage = "thumb-folded"
                    self._clear_candidate()
            elif observation.pose == "open-palm":
                self._interruption_started_at = None
                self._clear_candidate()
            elif observation.pose == "closed-fist":
                return self._handle_interruption(now, "thumb-stage-not-observed")
            else:
                return self._handle_interruption(now, "uncertain-pose")
            return self._snapshot(False)

        if observation.pose == "closed-fist":
            self._interruption_started_at = None
            if self._stable_candidate("closed-fist", now):
                self._previous_stage = self._stage
                self._stage = "completed"
                self._clear_candidate()
                return self._snapshot(True)
        elif observation.pose == "thumb-folded":
            self._interruption_started_at = None
            self._clear_candidate()
        elif observation.pose == "open-palm":
            return self._handle_interruption(now, "sequence-reversed")
        else:
            return self._handle_interruption(now, "uncertain-pose")
        return self._snapshot(False)

    def reset(self, reason: str = "manual-reset") -> None:
        if self._stage != "idle":
            self._previous_stage = self._stage
        self._stage = "idle"
        self._hand_id = None
        self._sequence_started_at = None
        self._clear_candidate()
        self._interruption_started_at = None
        self._reset_reason = reason

    def _stable_candidate(self, pose: GeometricHandPose, now: float) -> bool:
        if self._candidate_pose != pose:
            self._candidate_pose = pose
            self._candidate_started_at = now
            return False
        return self._candidate_started_at is not None and now - self._candidate_started_at >= self._stable_stage_ms

    def _handle_interruption(self, now: float, reason: str) -> CriticalSequenceSnapshot:
        self._clear_candidate()
        if self._interruption_started_at is None:
            self._interruption_started_at = now
        if now - self._interruption_started_at >= self._interruption_tolerance_ms:
            self.reset(reason)
        return self._snapshot(False)

    def _clear_candidate(self) -> None:
        self._candidate_pose = None
        self._candidate_started_at = None

    def _snapshot(self, confirmed_now: bool) -> CriticalSequenceSnapshot:
        now = 0 if self._last_frame_at is None else self._last_frame_at
        sequence_elapsed_ms = 0 if self._sequence_started_at is None else max(0, now - self._sequence_started_at)
        return CriticalSequenceSnapshot(
            stage=self._stage,
            previous_stage=self._previous_stage,
            confirmed_now=confirmed_now,
            # Only a completed sequence replaces the standard signal (D-20261212-1).
            overrides_standard=self._stage == "completed",
            reset_reason=self._reset_reason,
            candidate_pose=self._candidate_pose,
            stage_stability_ms=0 if self._candidate_started_at is None else max(0, now - self._candidate_started_at),
            sequence_elapsed_ms=sequence_elapsed_ms,
            sequence_remaining_ms=(
                self._sequence_window_ms
                if self._sequence_started_at is None
                else max(0, self._sequence_window_ms - sequence_elapsed_ms)
            ),
        )
