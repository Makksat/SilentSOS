"""Opt-in session recording for measuring gesture miss rates (``--record-session``).

OFF by default. Maksat approved recording on 2026-12-13 to track per-hand miss
rates. When on, each monitoring run (Start..Stop) writes one JSONL file under
``service/data/sessions/`` (git-ignored, never sent anywhere) with, per
inference: wall and monotonic time, the rule pipeline state, the shadow
classifier output, and the 21 hand landmarks. Never images, never audio.

Files stay until deleted: ``python -m silentsos_service.session_report --delete-all``.
Each file is capped (MAX_LINES) so a forgotten flag cannot fill the disk.
"""

from __future__ import annotations

import json
import logging
import threading
import time
from pathlib import Path
from typing import Any, Optional, Sequence

log = logging.getLogger("silentsos.session_log")

DEFAULT_DIR = Path(__file__).resolve().parents[1] / "data" / "sessions"
MAX_LINES = 120_000  # ~3.3 h at 10 inferences/s, roughly 100 MB


def _round_points(points: Optional[Sequence[Any]], digits: int = 4) -> Optional[list[list[float]]]:
    if not points:
        return None
    out = []
    for p in points:
        if isinstance(p, dict):
            out.append([round(float(p["x"]), digits), round(float(p["y"]), digits), round(float(p.get("z", 0.0)), digits)])
        else:
            out.append([round(float(v), digits) for v in p])
    return out


class SessionRecorder:
    def __init__(self, directory: Path = DEFAULT_DIR, max_lines: int = MAX_LINES) -> None:
        self.directory = Path(directory)
        self.max_lines = max_lines
        self._file = None
        self._lines = 0
        self._lock = threading.Lock()
        self.path: Optional[Path] = None

    def open(self) -> None:
        with self._lock:
            self._close_locked()
            self.directory.mkdir(parents=True, exist_ok=True)
            stamp = time.strftime("%Y%m%d-%H%M%S")
            self.path = self.directory / f"session-{stamp}.jsonl"
            n = 1
            while self.path.exists():
                n += 1
                self.path = self.directory / f"session-{stamp}-{n}.jsonl"
            self._file = open(self.path, "w", encoding="utf-8")
            self._lines = 0
            self._write_locked({"type": "start", "wall": time.time(), "mono": time.monotonic()})
        log.warning("RECORDING session to %s (landmarks + pipeline state, no images)", self.path)

    def record(
        self,
        timestamp_ms: float,
        aspect: float,
        processed: dict[str, Any],
        landmarks: Optional[Sequence[Any]],
        shadow: Optional[dict[str, Any]],
        incident_change: Optional[str],
    ) -> None:
        with self._lock:
            if self._file is None:
                return
            if self._lines >= self.max_lines:
                log.warning("session recording reached %d lines; stopped writing %s", self.max_lines, self.path)
                self._close_locked()
                return
            self._write_locked({
                "type": "frame",
                "wall": round(time.time(), 3),
                "tMs": timestamp_ms,
                "aspect": round(aspect, 4),
                "processed": processed,
                "landmarks": _round_points(landmarks),
                "shadow": shadow,
                "incident": incident_change,
            })

    def close(self) -> None:
        with self._lock:
            self._close_locked()

    def _write_locked(self, record: dict[str, Any]) -> None:
        assert self._file is not None
        self._file.write(json.dumps(record, separators=(",", ":")) + "\n")
        self._lines += 1
        if self._lines % 50 == 0:
            self._file.flush()

    def _close_locked(self) -> None:
        if self._file is not None:
            self._file.write(json.dumps({"type": "stop", "wall": time.time(), "mono": time.monotonic()}) + "\n")
            self._file.close()
            log.info("session recording closed: %s (%d lines)", self.path, self._lines)
        self._file = None
