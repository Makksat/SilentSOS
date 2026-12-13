"""Run an audio source through the event detector on a background thread.

Advisory only: the engine adds snapshot() to its state events; nothing here can create,
upgrade or block an incident. stop() drops buffered audio, scores and recent events.
"""

from __future__ import annotations

import logging
import threading
from collections import deque
from typing import Callable, Deque, Optional

from .detector import AudioEventDetector, Classifier, DetectorConfig
from .events import EVENT_GROUPS

log = logging.getLogger(__name__)


class AudioMonitor:
    def __init__(self, source_factory: Callable[[], object], classifier: Classifier,
                 config: Optional[DetectorConfig] = None, max_events: int = 20, label: str = "file"):
        self._source_factory = source_factory
        self._classifier = classifier
        self._config = config or DetectorConfig()
        self.detector = AudioEventDetector(classifier, self._config)
        self._events: Deque[dict] = deque(maxlen=max_events)
        self._lock = threading.Lock()
        self._thread: Optional[threading.Thread] = None
        self._source = None
        self._running = False
        self._generation = 0
        self.error: Optional[str] = None
        self.label = label

    def start(self) -> None:
        with self._lock:
            if self._running:
                return
            self.error = None
            try:
                source = self._source_factory()
                source.start()
            except Exception as exc:  # noqa: BLE001 - audio must never stop video monitoring
                self.error = str(exc)
                log.error("AUDIO OFF: %s", exc)
                return
            self._source = source
            self.detector = AudioEventDetector(self._classifier, self._config, input_rate=source.rate)
            self._generation += 1
            self._running = True
            self._thread = threading.Thread(target=self._loop, args=(self._generation, source, self.detector),
                                            name="audio", daemon=True)
            self._thread.start()

    def stop(self) -> None:
        with self._lock:
            self._running = False
            self._generation += 1
            thread, self._thread = self._thread, None
            source, self._source = self._source, None
        if thread is not None and thread is not threading.current_thread():
            thread.join(timeout=2)
        if source is not None:
            try:
                source.stop()
            except Exception:  # noqa: BLE001
                log.exception("audio source stop failed")
        with self._lock:
            self.detector.clear()
            self.detector.latest_scores = {g: 0.0 for g in EVENT_GROUPS}
            self._events.clear()

    def _loop(self, generation: int, source, detector: AudioEventDetector) -> None:
        while self._running and self._generation == generation:
            try:
                item = source.read()
            except Exception as exc:  # noqa: BLE001
                self.error = f"audio source failed: {exc}"
                log.exception("audio source failed")
                break
            if item is None:  # file ended
                break
            chunk, t_ms = item
            if chunk.size == 0:
                continue
            for event in detector.push(chunk, t_ms):
                log.info("audio event (advisory): %s %.2f", event.group, event.score)
                self._record(event, generation)
        with self._lock:
            if self._generation == generation:
                self._running = False

    def _record(self, event, generation: Optional[int] = None) -> None:
        with self._lock:
            if generation is not None and generation != self._generation:
                return  # a thread that outlived stop() must not refill cleared state
            self._events.append(event.to_dict())

    def snapshot(self) -> dict:
        with self._lock:
            return {
                "enabled": True,
                "advisoryOnly": True,
                "source": self.label,
                "running": self._running,
                "error": self.error,
                "latestScores": {g: round(s, 4) for g, s in self.detector.latest_scores.items()},
                "recentEvents": list(self._events),
            }
