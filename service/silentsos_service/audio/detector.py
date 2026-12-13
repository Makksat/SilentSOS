"""Sliding-window audio event detector over any classifier callable.

classifier(window: float32 mono array, sample_rate) -> {label: score}. The detector keeps
only the unfinished window in memory, uses caller-supplied monotonic timestamps, resets on
stale gaps, debounces with consecutive windows and a per-group refractory period, and
needs the score to drop below threshold (release) before the same group fires again.
"""

from __future__ import annotations

import itertools
import logging
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Mapping, Optional, Union

import numpy as np

from .events import EVENT_GROUPS, group_scores, top_label

log = logging.getLogger(__name__)

Classifier = Callable[[np.ndarray, int], Mapping[str, float]]

WINDOW_S = 0.975  # YAMNet's input length
_EVENT_SEQ = itertools.count(1)  # process-wide, so consumers can de-duplicate events
DEFAULT_THRESHOLDS: Dict[str, float] = {group: 0.5 for group in EVENT_GROUPS}
# Impulsive sounds (shot, glass, impact) and short screams often fill one window only;
# crying is sustained, so it needs two consecutive windows.
DEFAULT_MIN_WINDOWS: Dict[str, int] = {group: 1 for group in EVENT_GROUPS} | {"crying": 2}


@dataclass
class DetectorConfig:
    thresholds: Dict[str, float] = field(default_factory=lambda: dict(DEFAULT_THRESHOLDS))
    hop_s: float = WINDOW_S / 2
    min_windows: Union[int, Dict[str, int]] = field(default_factory=lambda: dict(DEFAULT_MIN_WINDOWS))
    refractory_s: float = 10.0
    max_gap_ms: float = 250.0
    overlap_tolerance_ms: float = 20.0  # clock jitter allowed before a chunk counts as going back in time

    def threshold(self, group: str) -> float:
        return self.thresholds.get(group, DEFAULT_THRESHOLDS[group])

    def windows_needed(self, group: str) -> int:
        if isinstance(self.min_windows, int):
            return max(1, self.min_windows)
        return max(1, int(self.min_windows.get(group, DEFAULT_MIN_WINDOWS[group])))


@dataclass(frozen=True)
class AudioEvent:
    group: str
    score: float  # max group score over the windows that formed the event
    t_ms: float  # monotonic time of the end of the window that confirmed it
    windows: int
    label: str  # strongest member label, e.g. "Shatter"
    seq: int = 0  # unique, increasing; several groups can fire in the same window (same t_ms)

    def to_dict(self) -> dict:
        return {"group": self.group, "score": round(self.score, 4), "tMs": self.t_ms,
                "windows": self.windows, "label": self.label, "seq": self.seq}


@dataclass
class DetectorStats:
    windows: int = 0
    events: int = 0
    gaps: int = 0
    dropped_chunks: int = 0
    errors: int = 0


class AudioEventDetector:
    def __init__(self, classifier: Classifier, config: Optional[DetectorConfig] = None, input_rate: int = 16_000):
        self._classifier = classifier
        self.config = config or DetectorConfig()
        self.rate = int(input_rate)
        self._win = int(round(WINDOW_S * self.rate))
        self._hop = max(1, int(round(self.config.hop_s * self.rate)))
        self._buf = np.zeros(0, dtype=np.float32)
        self._buf_end_ms: Optional[float] = None  # monotonic time at the end of the buffer
        self._streak: Dict[str, int] = {g: 0 for g in EVENT_GROUPS}
        self._streak_max: Dict[str, float] = {g: 0.0 for g in EVENT_GROUPS}
        self._armed: Dict[str, bool] = {g: True for g in EVENT_GROUPS}
        self._last_event_ms: Dict[str, float] = {}
        self.latest_scores: Dict[str, float] = {g: 0.0 for g in EVENT_GROUPS}
        self.stats = DetectorStats()

    @property
    def buffered_samples(self) -> int:
        return int(self._buf.size)

    def clear(self) -> None:
        """Drop all buffered audio and debounce state (stop, withdraw, reload)."""
        self._buf = np.zeros(0, dtype=np.float32)
        self._buf_end_ms = None
        for g in EVENT_GROUPS:
            self._streak[g] = 0
            self._streak_max[g] = 0.0
            self._armed[g] = True

    def push(self, samples: np.ndarray, t_start_ms: float) -> List[AudioEvent]:
        """Add a chunk whose first sample was captured at monotonic t_start_ms."""
        chunk = np.asarray(samples, dtype=np.float32)
        if chunk.ndim == 2:
            chunk = chunk.mean(axis=1)
        if chunk.size == 0:
            return []
        if self._buf_end_ms is not None:
            gap = t_start_ms - self._buf_end_ms
            if gap < -self.config.overlap_tolerance_ms:
                self.stats.dropped_chunks += 1
                return []
            if gap > self.config.max_gap_ms:
                self.stats.gaps += 1
                self.clear()
        self._buf = np.concatenate([self._buf, chunk])
        self._buf_end_ms = t_start_ms + chunk.size * 1000.0 / self.rate
        events: List[AudioEvent] = []
        while self._buf.size >= self._win:
            window = self._buf[: self._win]
            # time at the end of this window
            t_end = self._buf_end_ms - (self._buf.size - self._win) * 1000.0 / self.rate
            events += self._classify(window, t_end)
            self._buf = self._buf[self._hop:]
        if self._buf.size > self._win:  # defensive bound
            self._buf = self._buf[-self._win:]
        return events

    def _classify(self, window: np.ndarray, t_ms: float) -> List[AudioEvent]:
        self.stats.windows += 1
        try:
            label_scores = self._classifier(np.ascontiguousarray(window), self.rate)
        except Exception:  # noqa: BLE001 - advisory signal; never break the caller
            self.stats.errors += 1
            log.exception("audio classifier failed")
            return []
        scores = group_scores(label_scores)
        self.latest_scores = scores
        out: List[AudioEvent] = []
        for group, score in scores.items():
            if score >= self.config.threshold(group):
                self._streak[group] += 1
                self._streak_max[group] = max(self._streak_max[group], score)
            else:
                self._streak[group] = 0
                self._streak_max[group] = 0.0
                self._armed[group] = True
                continue
            if not self._armed[group] or self._streak[group] < self.config.windows_needed(group):
                continue
            last = self._last_event_ms.get(group)
            if last is not None and t_ms - last < self.config.refractory_s * 1000.0:
                continue
            self._armed[group] = False
            self._last_event_ms[group] = t_ms
            self.stats.events += 1
            out.append(AudioEvent(group, self._streak_max[group], t_ms, self._streak[group],
                                  top_label(label_scores, group), next(_EVENT_SEQ)))
        return out
