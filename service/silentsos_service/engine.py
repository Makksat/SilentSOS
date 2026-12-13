"""Monitoring loop: frame -> MediaPipe -> ported pipeline -> incident log -> events.

Runs at the browser's cadence (one inference per 100 ms at most). Alerts come
only from the deterministic pipeline; no optional model is on this path.
"""

from __future__ import annotations

import logging
import threading
import time
from collections import deque
from dataclasses import dataclass, field
from typing import Any, Callable, Optional, Protocol

import cv2
import numpy as np

from .capture import Frame, FrameSource
from .core.recognition_pipeline import GestureRecognitionPipeline, ProcessedRecognition
from .incidents import IncidentStore

log = logging.getLogger("silentsos.engine")

INFERENCE_INTERVAL_MS = 100


class Recognizer(Protocol):
    def recognize(self, frame_rgb: np.ndarray, timestamp_ms: int) -> dict[str, Any]: ...


@dataclass
class Metrics:
    """Rolling performance numbers over the last ~3 s of inferences."""

    window_s: float = 3.0
    _done: deque = field(default_factory=lambda: deque(maxlen=200))  # (monotonic_s, latency_ms, total_ms)
    frames_processed: int = 0
    frames_skipped_duplicate: int = 0

    def record(self, latency_ms: float, total_ms: float) -> None:
        self.frames_processed += 1
        self._done.append((time.monotonic(), latency_ms, total_ms))

    def snapshot(self) -> dict[str, Optional[float]]:
        now = time.monotonic()
        recent = [entry for entry in self._done if now - entry[0] <= self.window_s]
        if len(recent) < 2:
            return {"fps": None, "latencyMs": recent[-1][1] if recent else None, "totalMs": None}
        span = recent[-1][0] - recent[0][0]
        return {
            "fps": (len(recent) - 1) / span if span > 0 else None,
            "latencyMs": sum(e[1] for e in recent) / len(recent),
            "totalMs": sum(e[2] for e in recent) / len(recent),
        }


@dataclass(frozen=True)
class StepResult:
    processed: ProcessedRecognition
    result: dict[str, Any]
    frame: Frame
    latency_ms: float
    total_ms: float
    incident_change: Optional[str]  # "standard" | "critical" | None
    shadow: Optional[dict[str, Any]] = None
    risk: Optional[dict[str, Any]] = None


class Engine:
    def __init__(
        self,
        recognizer: Recognizer,
        incidents: IncidentStore,
        emit: Callable[[dict[str, Any]], None] = lambda _event: None,
        interval_ms: int = INFERENCE_INTERVAL_MS,
        shadow: Optional[Any] = None,
        audio: Optional[Any] = None,
        risk: Optional[Any] = None,
        recorder: Optional[Any] = None,
    ) -> None:
        self._recognizer = recognizer
        self._incidents = incidents
        self._emit = emit
        self._interval_s = interval_ms / 1000
        self._pipeline = GestureRecognitionPipeline()
        # Optional experimental classifier (ShadowDistress). Reports only; never alerts.
        self._shadow = shadow
        # Optional advisory audio monitor (AudioMonitor). Reported in state events only.
        self._audio = audio
        # Optional advisory risk score (RiskScorer). Reads decisions, never feeds back.
        self._risk = risk
        # Optional opt-in session recorder (SessionRecorder). Writes after every decision.
        self._recorder = recorder
        self._audio_seen_ms = float("-inf")
        self.metrics = Metrics()
        self._source: Optional[FrameSource] = None
        self._thread: Optional[threading.Thread] = None
        self._running = False
        self._last_sequence = -1
        self._last_timestamp_ms = -1
        self._lock = threading.RLock()
        self._generation = 0
        self.latest_frame: Optional[Frame] = None
        self.error: Optional[str] = None

    # Synchronous core (used by the loop, the benchmark and tests) -------------
    def step(self, frame: Frame) -> Optional[StepResult]:
        if frame.sequence == self._last_sequence or frame.timestamp_ms <= self._last_timestamp_ms:
            self.metrics.frames_skipped_duplicate += 1
            return None
        self._last_sequence = frame.sequence
        self._last_timestamp_ms = frame.timestamp_ms
        started = time.perf_counter()
        rgb = cv2.cvtColor(frame.bgr, cv2.COLOR_BGR2RGB)
        result = self._recognizer.recognize(rgb, frame.timestamp_ms)
        latency_ms = (time.perf_counter() - started) * 1000
        aspect = frame.width / frame.height if frame.height > 0 else 1
        processed = self._pipeline.process_result(result, frame.timestamp_ms, aspect)

        change: Optional[str] = None
        if processed.critical_confirmed_now:
            self._incidents.confirm_critical("gesture")
            change = "critical"
        elif processed.confirmed_now:
            self._incidents.create("standard", "gesture")
            change = "standard"
        shadow = None
        if self._shadow is not None:
            # After the incident decision on purpose: the shadow result cannot influence it.
            try:
                landmarks = result["landmarks"][0] if result.get("landmarks") else None
                shadow = self._shadow.observe(landmarks, frame.timestamp_ms, aspect, processed.hand_id)
            except Exception:  # noqa: BLE001 - experimental; must never break monitoring
                log.exception("shadow distress classifier failed")
        risk = self._update_risk(processed, frame.timestamp_ms, shadow) if self._risk is not None else None
        if self._recorder is not None:
            try:
                landmarks = result["landmarks"][0] if result.get("landmarks") else None
                self._recorder.record(frame.timestamp_ms, aspect, processed.to_wire(), landmarks, shadow, change)
            except Exception:  # noqa: BLE001 - recording is optional; must never break monitoring
                log.exception("session recording failed")
        total_ms = (time.perf_counter() - started) * 1000
        self.metrics.record(latency_ms, total_ms)
        self.latest_frame = frame
        return StepResult(processed, result, frame, latency_ms, total_ms, change, shadow, risk)

    def _update_risk(self, processed: Any, timestamp_ms: float, shadow: Optional[dict[str, Any]]) -> Optional[dict]:
        # After the incident decision on purpose: the score is advisory and cannot change it.
        try:
            from .risk.score import RiskInput

            events = []
            snapshot = self._audio_snapshot()
            if snapshot:
                for event in snapshot.get("recentEvents", []):
                    # seq is unique per event; several groups can share one window's tMs
                    key = float(event.get("seq", event["tMs"]))
                    if key > self._audio_seen_ms:
                        self._audio_seen_ms = key
                        events.append((event["group"], float(event["score"]), float(timestamp_ms)))
            out = self._risk.update(RiskInput(
                t_ms=float(timestamp_ms),
                person_present=processed.hand_id is not None,
                palm_progress=float(processed.progress) if processed.phase == "validating" else 0.0,
                palm_confirmed=bool(processed.confirmed_now),
                critical_stage=str(processed.critical_stage),
                critical_confirmed=bool(processed.critical_confirmed_now),
                shadow_stage=str(shadow.get("stage", "idle")) if shadow else "idle",
                audio_events=events,
            ))
            return out.to_wire()
        except Exception:  # noqa: BLE001 - advisory; must never break monitoring
            log.exception("risk score failed")
            return None

    # Background loop ------------------------------------------------------------
    @property
    def running(self) -> bool:
        return self._running

    def start(self, source: FrameSource) -> None:
        with self._lock:
            if self._running:
                return
            self.error = None
            source.start()  # raises CameraError (e.g. permission) before we flag running
            reset_recognizer = getattr(self._recognizer, "reset", None)
            if callable(reset_recognizer):
                reset_recognizer()  # fresh MediaPipe tracking state and timestamp floor per run
            self._source = source
            self._pipeline.reset()
            if self._risk is not None:
                self._risk.reset()
                self._audio_seen_ms = float("-inf")
            self.metrics = Metrics()
            self._last_sequence = -1
            self._last_timestamp_ms = -1
            self._generation += 1
            self._running = True
            self._thread = threading.Thread(target=self._loop, args=(self._generation,), name="engine", daemon=True)
            self._thread.start()
            if self._recorder is not None:
                try:
                    self._recorder.open()
                except Exception:  # noqa: BLE001 - recording is optional
                    log.exception("could not open session recording")
            if self._audio is not None:
                # Inside the lock so a concurrent stop() cannot run before it and leave the mic open.
                self._audio.start()  # never raises; failures show up in its snapshot
        self._emit({"type": "status", **self.status()})

    def stop(self, reason: str = "Monitoring stopped", generation: Optional[int] = None) -> None:
        # The whole teardown holds the lifecycle lock, so a concurrent start()
        # can never have its new source stopped by an older stop().
        with self._lock:
            if generation is not None and generation != self._generation:
                return  # a newer run already replaced the one that asked to stop
            was_running = self._running
            self._running = False
            self._generation += 1
            thread, self._thread = self._thread, None
            if thread is not None and thread is not threading.current_thread():
                thread.join(timeout=5)
            if self._source is not None:
                self._source.stop()
                self._source = None
            self.latest_frame = None
            self._pipeline.reset()
            if self._audio is not None:
                self._audio.stop()  # drops buffered audio, scores and recent events
            if self._recorder is not None:
                try:
                    self._recorder.close()
                except Exception:  # noqa: BLE001 - recording is optional
                    log.exception("could not close session recording")
        if was_running:
            self._emit({"type": "status", **self.status(), "reason": reason})

    def status(self) -> dict[str, Any]:
        return {"running": self._running, "error": self.error}

    def _loop(self, generation: int) -> None:
        next_at = time.monotonic()
        source = self._source
        while self._running and self._generation == generation and source is not None:
            if source.finished:
                # Camera stopped delivering frames, or the video file ended.
                self.error = getattr(source, "error", None) or "Frame source finished."
                break
            frame = source.latest()
            if frame is not None:
                try:
                    step = self.step(frame)
                except Exception as error:  # noqa: BLE001 - surface any inference failure to the UI
                    log.exception("inference failed")
                    self.error = f"Inference stopped: {error}"
                    break
                if step is not None and self._generation == generation:
                    self._emit(self._state_event(step))
                    if step.incident_change:
                        self._emit({"type": "incidents", "incidents": [i.to_wire() for i in self._incidents.list()]})
            next_at += self._interval_s
            delay = next_at - time.monotonic()
            if delay > 0:
                time.sleep(delay)
            else:
                next_at = time.monotonic()
        if self._running and self._generation == generation:
            # Ended by an error or the end of a file: release resources off-thread.
            threading.Thread(
                target=self.stop, args=(self.error or "Stopped", generation), daemon=True
            ).start()

    def _audio_snapshot(self) -> Optional[dict[str, Any]]:
        if self._audio is None:
            return None
        try:
            return self._audio.snapshot()
        except Exception:  # noqa: BLE001 - advisory; must never break the state stream
            log.exception("audio snapshot failed")
            return None

    def _state_event(self, step: StepResult) -> dict[str, Any]:
        landmarks = step.result["landmarks"][0] if step.result["landmarks"] else None
        audio = self._audio_snapshot()
        return {
            "type": "state",
            "timestampMs": step.frame.timestamp_ms,
            "processed": step.processed.to_wire(),
            # Image landmarks for the display-only skeleton; never persisted.
            "landmarks": [{"x": p["x"], "y": p["y"]} for p in landmarks] if landmarks else None,
            "frame": {"width": step.frame.width, "height": step.frame.height},
            "metrics": {**self.metrics.snapshot(), "latencyMs": step.latency_ms},
            **({"shadowDistress": step.shadow} if step.shadow is not None else {}),
            **({"audio": audio} if audio is not None else {}),
            **({"risk": step.risk} if step.risk is not None else {}),
        }
