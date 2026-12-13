"""MediaPipe Gesture Recognizer wrapper (same .task model and options as the browser).

Returns a plain-dict result with the browser's GestureRecognizerResult field
names, so the ported pipeline and the UI see identical shapes. Landmarks stay
in this process's memory and are never persisted.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_MODEL_PATH = REPO_ROOT / "public" / "models" / "gesture_recognizer.task"


class GestureRecognizer:
    def __init__(self, model_path: Path = DEFAULT_MODEL_PATH, num_hands: int = 1) -> None:
        # Imported lazily so the pure-logic tests run without MediaPipe.
        from mediapipe.tasks import python as mp_tasks
        from mediapipe.tasks.python import vision

        import mediapipe as mp

        self._mp = mp
        options = vision.GestureRecognizerOptions(
            base_options=mp_tasks.BaseOptions(
                model_asset_path=str(model_path),
                delegate=mp_tasks.BaseOptions.Delegate.CPU,
            ),
            running_mode=vision.RunningMode.VIDEO,
            num_hands=num_hands,
            min_hand_detection_confidence=0.5,
            min_hand_presence_confidence=0.5,
            min_tracking_confidence=0.5,
        )
        self._vision = vision
        self._options = options
        self._recognizer = vision.GestureRecognizer.create_from_options(options)
        self._last_timestamp_ms = -1

    def reset(self) -> None:
        """New recognizer instance: clears VIDEO-mode tracking state and the timestamp floor."""
        self._recognizer.close()
        self._recognizer = self._vision.GestureRecognizer.create_from_options(self._options)
        self._last_timestamp_ms = -1

    def recognize(self, frame_rgb: np.ndarray, timestamp_ms: int) -> dict[str, Any]:
        """Run on one RGB uint8 frame. timestamp_ms must be monotonic and increasing."""
        if timestamp_ms <= self._last_timestamp_ms:
            raise ValueError("MediaPipe VIDEO mode needs strictly increasing timestamps")
        self._last_timestamp_ms = timestamp_ms
        image = self._mp.Image(image_format=self._mp.ImageFormat.SRGB, data=np.ascontiguousarray(frame_rgb))
        result = self._recognizer.recognize_for_video(image, timestamp_ms)
        return {
            "gestures": [
                [{"categoryName": c.category_name, "score": float(c.score)} for c in hand] for hand in result.gestures
            ],
            "landmarks": [
                [{"x": float(p.x), "y": float(p.y), "z": float(p.z)} for p in hand] for hand in result.hand_landmarks
            ],
            "worldLandmarks": [
                [{"x": float(p.x), "y": float(p.y), "z": float(p.z)} for p in hand]
                for hand in result.hand_world_landmarks
            ],
            "handedness": [[{"categoryName": c.category_name} for c in hand] for hand in result.handedness],
        }

    def close(self) -> None:
        self._recognizer.close()
