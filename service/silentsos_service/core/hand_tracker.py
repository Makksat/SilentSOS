"""Single-hand identity by wrist continuity. Port of src/handTracker.ts."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Literal, Optional

HandContinuity = Literal["new", "continued", "changed", "missing", "lost"]


@dataclass(frozen=True)
class WristPoint:
    x: float
    y: float


@dataclass(frozen=True)
class HandIdentity:
    id: str
    continuity: HandContinuity


@dataclass
class _TrackedHand:
    id: str
    handedness: str
    wrist: WristPoint
    last_seen_at: float


class SingleHandTracker:
    def __init__(self, missing_tolerance_ms: float = 500, maximum_wrist_distance: float = 0.45) -> None:
        self._missing_tolerance_ms = missing_tolerance_ms
        self._maximum_wrist_distance = maximum_wrist_distance
        self._current: Optional[_TrackedHand] = None
        self._next_id = 1

    def identify(self, timestamp_ms: float, handedness: str, wrist: WristPoint) -> HandIdentity:
        current = self._current
        had_tracked_hand = current is not None
        wrist_distance = (
            math.hypot(wrist.x - current.wrist.x, wrist.y - current.wrist.y)
            if current is not None
            else math.inf
        )
        is_same_hand = (
            current is not None
            and timestamp_ms - current.last_seen_at <= self._missing_tolerance_ms
            and wrist_distance <= self._maximum_wrist_distance
        )

        if not is_same_hand or current is None:
            updated = _TrackedHand(f"hand-{self._next_id}", handedness, wrist, timestamp_ms)
            self._next_id += 1
        else:
            updated = _TrackedHand(current.id, handedness, wrist, timestamp_ms)

        self._current = updated
        continuity: HandContinuity = "continued" if is_same_hand else ("changed" if had_tracked_hand else "new")
        return HandIdentity(updated.id, continuity)

    def mark_missing(self, timestamp_ms: float) -> HandContinuity:
        if self._current is not None and timestamp_ms - self._current.last_seen_at > self._missing_tolerance_ms:
            self._current = None
            return "lost"
        return "missing"

    def reset(self) -> None:
        self._current = None
