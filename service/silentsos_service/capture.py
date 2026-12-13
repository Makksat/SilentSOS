"""Frame sources: a live camera (latest-frame thread) or a video file.

Frames live only in memory. The camera is opened only while monitoring runs
and released on stop.
"""

from __future__ import annotations

import platform
import threading
import time
from dataclasses import dataclass
from typing import Optional, Protocol

import cv2
import numpy as np


@dataclass(frozen=True)
class Frame:
    bgr: np.ndarray
    # Monotonic capture time in ms (camera) or media time in ms (file).
    timestamp_ms: int
    sequence: int

    @property
    def width(self) -> int:
        return int(self.bgr.shape[1])

    @property
    def height(self) -> int:
        return int(self.bgr.shape[0])


class FrameSource(Protocol):
    def start(self) -> None: ...
    def latest(self) -> Optional[Frame]: ...
    def stop(self) -> None: ...
    @property
    def finished(self) -> bool: ...


class CameraError(RuntimeError):
    pass


class CameraSource:
    """Reads the camera in a background thread and keeps only the newest frame."""

    def __init__(self, index: int = 0, width: int = 640, height: int = 480, fps: int = 30) -> None:
        self._index, self._width, self._height, self._fps = index, width, height, fps
        self._capture: Optional[cv2.VideoCapture] = None
        self._thread: Optional[threading.Thread] = None
        self._lock = threading.Lock()
        self._latest: Optional[Frame] = None
        self._running = False
        self._sequence = 0
        self.error: Optional[str] = None

    def start(self) -> None:
        backend = cv2.CAP_AVFOUNDATION if platform.system() == "Darwin" else cv2.CAP_ANY
        capture = cv2.VideoCapture(self._index, backend)
        if not capture.isOpened():
            raise CameraError(
                f"Camera {self._index} could not be opened (no permission or wrong index). {MACOS_CAMERA_HELP}"
            )
        # Do not set CAP_PROP_FRAME_WIDTH/HEIGHT/FPS: on macOS some built-in
        # cameras (FaceTime HD on a 2018 MacBook Pro) open but never deliver a
        # frame after those calls on a worker thread. Frames are scaled down in
        # software instead (see _fit), which keeps the native aspect ratio.
        self._capture = capture
        self._running = True
        self._thread = threading.Thread(target=self._loop, name="camera", daemon=True)
        self._thread.start()
        # Wait briefly for a first frame so permission failures surface on start.
        deadline = time.monotonic() + 5
        while self._latest is None and time.monotonic() < deadline and self._running:
            time.sleep(0.02)
        if self._latest is None:
            self.stop()
            raise CameraError(
                f"Camera opened but delivered no frames (no permission or camera busy). {MACOS_CAMERA_HELP}"
            )

    def _loop(self) -> None:
        assert self._capture is not None
        failures = 0
        while self._running:
            ok, frame = self._capture.read()
            if not ok or frame is None:
                failures += 1
                if failures > 50:
                    self.error = "Camera stopped delivering frames."
                    self._running = False
                    break
                time.sleep(0.01)
                continue
            failures = 0
            self._sequence += 1
            stamped = Frame(self._fit(frame), int(time.monotonic() * 1000), self._sequence)
            with self._lock:
                self._latest = stamped

    def _fit(self, frame: np.ndarray) -> np.ndarray:
        """Scale a frame down to fit width x height, keeping its aspect ratio."""
        return fit_frame(frame, self._width, self._height)

    def latest(self) -> Optional[Frame]:
        with self._lock:
            return self._latest

    @property
    def finished(self) -> bool:
        return not self._running

    def stop(self) -> None:
        self._running = False
        if self._thread is not None and self._thread is not threading.current_thread():
            self._thread.join(timeout=2)
        if self._capture is not None:
            self._capture.release()
        self._capture = None
        self._thread = None
        with self._lock:
            self._latest = None


class VideoFileSource:
    """Plays a recorded video. `realtime=False` serves every frame as fast as it is read.

    Timestamps are media time (frame index / fps), so replays are deterministic.
    """

    def __init__(self, path: str, realtime: bool = True) -> None:
        self._path, self._realtime = path, realtime
        self._capture: Optional[cv2.VideoCapture] = None
        self._fps = 30.0
        self._started_at = 0.0
        self._index = -1
        self._current: Optional[Frame] = None
        self._finished = False

    def start(self) -> None:
        capture = cv2.VideoCapture(self._path)
        if not capture.isOpened():
            raise CameraError(f"Video file could not be opened: {self._path}")
        self._capture = capture
        self._fps = capture.get(cv2.CAP_PROP_FPS) or 30.0
        self._started_at = time.monotonic()
        self._finished = False

    def latest(self) -> Optional[Frame]:
        if self._capture is None or self._finished:
            return self._current
        target = int((time.monotonic() - self._started_at) * self._fps) if self._realtime else self._index + 1
        while self._index < target:
            ok, frame = self._capture.read()
            if not ok:
                self._finished = True
                break
            self._index += 1
            self._current = Frame(frame, int(round(self._index * 1000 / self._fps)), self._index + 1)
        return self._current

    @property
    def finished(self) -> bool:
        return self._finished

    @property
    def fps(self) -> float:
        return self._fps

    def stop(self) -> None:
        if self._capture is not None:
            self._capture.release()
        self._capture = None
        self._current = None


def fit_frame(frame: np.ndarray, max_width: int, max_height: int) -> np.ndarray:
    """Downscale (never upscale) so the frame fits max_width x max_height."""
    height, width = frame.shape[:2]
    scale = min(max_width / width, max_height / height, 1.0)
    if scale >= 1.0:
        return frame
    size = (max(1, round(width * scale)), max(1, round(height * scale)))
    return cv2.resize(frame, size, interpolation=cv2.INTER_AREA)


MACOS_CAMERA_HELP = (
    "On macOS: System Settings > Privacy & Security > Camera, turn on the app that runs the service "
    "(Terminal, iTerm or Claude), then quit and reopen that app and start the service again."
)


def check_camera_access(index: int = 0, timeout_s: float = 5.0) -> Optional[str]:
    """Open the camera once and read one frame. Returns None if it works, else a message.

    Must run on the main thread: on macOS, OpenCV can show the camera permission
    prompt only from the main thread ("can not spin main run loop from other
    thread"). Camera starts requested later over the API run on a worker thread
    and rely on the permission granted here. The frame is discarded.
    """
    backend = cv2.CAP_AVFOUNDATION if platform.system() == "Darwin" else cv2.CAP_ANY
    capture = cv2.VideoCapture(index, backend)
    try:
        if not capture.isOpened():
            return f"Camera {index} could not be opened (no permission or wrong index). {MACOS_CAMERA_HELP}"
        deadline = time.monotonic() + timeout_s
        while time.monotonic() < deadline:
            ok, frame = capture.read()
            if ok and frame is not None:
                return None
            time.sleep(0.05)
        return f"Camera {index} opened but delivered no frames (permission or camera busy). {MACOS_CAMERA_HELP}"
    finally:
        capture.release()
