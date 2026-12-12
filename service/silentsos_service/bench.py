"""Benchmark / session recorder: FPS, latency, CPU, RAM for the real pipeline.

    python -m silentsos_service.bench --camera 0 --seconds 60
    python -m silentsos_service.bench --video clip.mp4 --fast
    python -m silentsos_service.bench --blank --seconds 20      # no camera: detector-only floor

Writes one JSON file (default service/bench/results/<time>-<source>.json) with a
summary and an optional per-frame numeric trace (--trace): timings, classifier
name/score, phase and critical stage. No images, no landmarks, no audio.
Incidents go to an in-memory store, never to the real incident log.
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import statistics
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

import numpy as np
import psutil

from . import __version__
from .capture import CameraError, CameraSource, Frame, VideoFileSource, check_camera_access
from .engine import Engine
from .incidents import IncidentStore
from .recognizer import DEFAULT_MODEL_PATH, GestureRecognizer

RESULTS_DIR = Path(__file__).resolve().parents[1] / "bench" / "results"


class BlankSource:
    """Black 640x480 frames: measures the no-hand floor without a camera."""

    def __init__(self, width: int = 640, height: int = 480) -> None:
        self._frame = np.zeros((height, width, 3), np.uint8)
        self._sequence = 0

    def start(self) -> None:
        self._started = time.monotonic()

    def latest(self) -> Optional[Frame]:
        self._sequence += 1
        return Frame(self._frame, int(time.monotonic() * 1000) + self._sequence, self._sequence)

    def stop(self) -> None:
        pass

    @property
    def finished(self) -> bool:
        return False


def percentile(values: list[float], q: float) -> Optional[float]:
    if not values:
        return None
    ordered = sorted(values)
    index = min(len(ordered) - 1, max(0, round(q / 100 * (len(ordered) - 1))))
    return ordered[index]


def describe(values: list[float]) -> dict[str, Optional[float]]:
    return {
        "mean": statistics.fmean(values) if values else None,
        "p50": percentile(values, 50),
        "p95": percentile(values, 95),
        "max": max(values) if values else None,
    }


def run(args: argparse.Namespace) -> dict[str, Any]:
    if args.video:
        source = VideoFileSource(args.video, realtime=not args.fast)
        source_label = f"video:{Path(args.video).name}"
    elif args.blank:
        source = BlankSource()
        source_label = "blank"
    else:
        # Main thread on purpose: only here can macOS show the camera permission prompt.
        problem = check_camera_access(args.camera)
        if problem:
            raise CameraError(problem)
        source = CameraSource(args.camera)
        source_label = f"camera:{args.camera}"

    process = psutil.Process(os.getpid())
    rss_before_model = process.memory_info().rss / 2**20
    load_started = time.perf_counter()
    recognizer = GestureRecognizer(args.model)
    model_load_ms = (time.perf_counter() - load_started) * 1000
    engine = Engine(recognizer, IncidentStore(":memory:"))

    trace: list[dict[str, Any]] = []
    latencies: list[float] = []
    hand_latencies: list[float] = []
    totals: list[float] = []
    cpu_samples: list[float] = []
    rss_samples: list[float] = []
    hand_frames = 0
    brightness: list[float] = []
    standard_incidents = critical_incidents = 0
    first_validating_ms: Optional[int] = None
    confirm_delays_ms: list[int] = []

    interval_s = 0 if args.fast else args.interval_ms / 1000
    source.start()
    for remaining in range(args.countdown, 0, -1):
        print(f"Raise an open palm into view and keep a hand visible... measuring in {remaining} s", flush=True)
        time.sleep(1)
    process.cpu_percent(None)
    started = time.monotonic()
    last_sample = started
    next_at = started
    try:
        while time.monotonic() - started < args.seconds:
            frame = source.latest()
            if frame is None:
                if source.finished:
                    break
                time.sleep(0.005)
                continue
            step = engine.step(frame)
            if step is not None:
                p = step.processed
                latencies.append(step.latency_ms)
                totals.append(step.total_ms)
                if len(latencies) % 10 == 1:
                    brightness.append(float(frame.bgr.mean()))
                if step.result["landmarks"]:
                    hand_frames += 1
                    hand_latencies.append(step.latency_ms)
                if p.phase == "validating" and first_validating_ms is None:
                    first_validating_ms = frame.timestamp_ms
                if p.phase == "idle":
                    first_validating_ms = None
                if step.incident_change == "standard":
                    standard_incidents += 1
                    if first_validating_ms is not None:
                        confirm_delays_ms.append(frame.timestamp_ms - first_validating_ms)
                elif step.incident_change == "critical":
                    critical_incidents += 1
                if args.trace:
                    trace.append(
                        {
                            "t": frame.timestamp_ms,
                            "latencyMs": round(step.latency_ms, 2),
                            "totalMs": round(step.total_ms, 2),
                            "gesture": p.raw_gesture_name,
                            "score": round(p.raw_confidence, 3),
                            "handedness": p.raw_handedness,
                            "geometry": p.geometry.pose,
                            "agreement": p.classifier_agreement,
                            "phase": p.phase,
                            "elapsedMs": p.elapsed_ms,
                            "critical": p.critical_stage,
                            "incident": step.incident_change,
                        }
                    )
            now = time.monotonic()
            if now - last_sample >= 1.0:
                cpu_samples.append(process.cpu_percent(None))
                rss_samples.append(process.memory_info().rss / 2**20)
                last_sample = now
            if interval_s:
                next_at += interval_s
                delay = next_at - time.monotonic()
                if delay > 0:
                    time.sleep(delay)
                else:
                    next_at = time.monotonic()
    finally:
        source.stop()
        recognizer.close()
    duration_s = time.monotonic() - started
    processed = len(latencies)

    return {
        "schema": "silentsos-bench/1",
        "createdAt": datetime.now(tz=timezone.utc).isoformat(timespec="seconds"),
        "serviceVersion": __version__,
        "machine": {
            "platform": platform.platform(),
            "processor": platform.processor() or platform.machine(),
            "cpuCount": psutil.cpu_count(logical=True),
            "python": platform.python_version(),
        },
        "config": {
            "source": source_label,
            "seconds": args.seconds,
            "intervalMs": None if args.fast else args.interval_ms,
            "model": Path(args.model).name,
        },
        "summary": {
            "durationS": round(duration_s, 2),
            "framesProcessed": processed,
            "fps": round(processed / duration_s, 2) if duration_s > 0 else None,
            "handFrames": hand_frames,
            "meanBrightness": round(statistics.fmean(brightness), 1) if brightness else None,
            "handFrameShare": round(hand_frames / processed, 3) if processed else None,
            "recognizerLatencyMs": describe(latencies),
            "recognizerLatencyMsHandFrames": describe(hand_latencies),
            "frameTotalMs": describe(totals),
            "cpuPercentProcess": describe(cpu_samples),
            "cpuPercentOfMachine": (
                round(statistics.fmean(cpu_samples) / psutil.cpu_count(logical=True), 1) if cpu_samples else None
            ),
            "rssMb": {"beforeModel": round(rss_before_model, 1), **describe(rss_samples)},
            "modelLoadMs": round(model_load_ms, 1),
            "incidents": {"standard": standard_incidents, "critical": critical_incidents},
            "validatingToConfirmMs": confirm_delays_ms,
        },
        "trace": trace if args.trace else None,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--camera", type=int, default=0)
    source.add_argument("--video")
    source.add_argument("--blank", action="store_true")
    parser.add_argument("--seconds", type=float, default=30)
    parser.add_argument("--interval-ms", type=int, default=100, help="inference cadence (service default 100)")
    parser.add_argument("--fast", action="store_true", help="no pacing: measure the maximum rate")
    parser.add_argument("--trace", action="store_true", help="include the per-frame numeric trace")
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL_PATH)
    parser.add_argument("--out", type=Path)
    parser.add_argument(
        "--countdown", type=int, default=0,
        help="seconds to wait before measuring, so you can raise your hand into view",
    )
    parser.add_argument(
        "--require-hand-share", type=float, default=None, metavar="SHARE",
        help="exit with an error when a hand was visible in fewer than this share (0-1) of frames",
    )
    args = parser.parse_args()

    try:
        report = run(args)
    except CameraError as error:
        print(f"CAMERA NOT AVAILABLE: {error}")
        raise SystemExit(1)
    out = args.out or RESULTS_DIR / (
        datetime.now().strftime("%Y%m%d-%H%M%S") + "-" + report["config"]["source"].replace(":", "-") + ".json"
    )
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2) + "\n")
    s = report["summary"]
    print(
        f"{report['config']['source']}: {s['framesProcessed']} frames in {s['durationS']} s = {s['fps']} FPS; "
        f"recognizer p50 {s['recognizerLatencyMs']['p50']:.1f} ms p95 {s['recognizerLatencyMs']['p95']:.1f} ms; "
        f"CPU {s['cpuPercentProcess']['mean'] or 0:.0f} % of one core; RSS max {s['rssMb']['max'] or 0:.0f} MB; "
        f"hand frames {s['handFrames']}; incidents {s['incidents']}\n-> {out}"
    )
    share = s["handFrameShare"] or 0.0
    hand = s["recognizerLatencyMsHandFrames"]
    hand_text = f"p50 {hand['p50']:.1f} ms p95 {hand['p95']:.1f} ms" if hand.get("p50") is not None else "n/a"
    print(f"HAND VISIBLE IN {share:.0%} OF FRAMES ({s['handFrames']}/{s['framesProcessed']}); "
          f"recognizer on hand frames only: {hand_text}")
    if s["meanBrightness"] is not None and s["meanBrightness"] < 15:
        print(f"WARNING: frames are almost black (mean brightness {s['meanBrightness']}/255): the camera is "
              "covered, busy in another app, or --camera points at the wrong device (try --camera 1).")
    if args.require_hand_share is not None and share < args.require_hand_share:
        print(f"FAIL: needed a hand in at least {args.require_hand_share:.0%} of frames. "
              "Run again and keep an open palm in view for the whole run.")
        raise SystemExit(2)
    if share < 0.5:
        print("NOTE: mostly no-hand frames, so the overall numbers are the no-hand floor. "
              "For the with-hand cost use --countdown 5 --require-hand-share 0.8 and keep a hand in view.")

if __name__ == "__main__":
    main()
