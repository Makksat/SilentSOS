"""YAMNet through the MediaPipe Audio Classifier (already a service dependency).

yamnet.tflite: Apache-2.0, 4.1 MB, from storage.googleapis.com/mediapipe-models
(sha256 4d8b4a53...4c584faf). Runs on CPU, offline. MediaPipe resamples to 16 kHz.
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict

import numpy as np

DEFAULT_MODEL = Path(__file__).resolve().parents[2] / "models" / "yamnet.tflite"


class YamnetClassifier:
    """Callable: (mono float32 window of ~0.975 s, sample_rate) -> {label: score} for all 521 labels."""

    def __init__(self, model_path: Path = DEFAULT_MODEL):
        from mediapipe.tasks.python import audio
        from mediapipe.tasks.python.components.containers import audio_data
        from mediapipe.tasks.python.core.base_options import BaseOptions

        self._audio_data = audio_data
        options = audio.AudioClassifierOptions(
            base_options=BaseOptions(model_asset_path=str(model_path)),
            max_results=-1,
            running_mode=audio.RunningMode.AUDIO_CLIPS,
        )
        self._classifier = audio.AudioClassifier.create_from_options(options)

    def __call__(self, window: np.ndarray, sample_rate: int) -> Dict[str, float]:
        data = self._audio_data.AudioData.create_from_array(np.asarray(window, dtype=np.float32), sample_rate)
        results = self._classifier.classify(data)
        if not results:
            return {}
        # One window in -> normally one result; take the max per label if MediaPipe split it.
        out: Dict[str, float] = {}
        for result in results:
            for category in result.classifications[0].categories:
                if category.score > out.get(category.category_name, -1.0):
                    out[category.category_name] = float(category.score)
        return out

    def close(self) -> None:
        self._classifier.close()


METRICS_FILE = DEFAULT_MODEL.parent / "audio_metrics.json"


def load_thresholds(path: Path = METRICS_FILE) -> Dict[str, float]:
    """Per-group thresholds chosen by the evaluation (dev split), else 0.5 for every group."""
    import json

    from .events import EVENT_GROUPS

    thresholds = {group: 0.5 for group in EVENT_GROUPS}
    try:
        chosen = json.loads(Path(path).read_text()).get("chosen_thresholds", {})
    except (OSError, ValueError):
        return thresholds
    for group, value in chosen.items():
        if group in thresholds and isinstance(value, (int, float)) and 0 < value <= 1:
            thresholds[group] = float(value)
    return thresholds
