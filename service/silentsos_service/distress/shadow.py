"""Shadow critical sequence driven by the learned pose classifier.

Runs next to the deterministic pipeline and only reports what it would have done.
It never creates, upgrades or blocks an incident (see AGENTS.md: alerts come from the
deterministic rules; any extra model stays optional).
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Mapping, Optional, Sequence, Union

import numpy as np

from ..core.critical_sequence import CriticalSequenceMachine, CriticalSequenceObservation
from .features import landmarks_to_array, normalize
from .model import PoseModel

log = logging.getLogger("silentsos.distress")
DEFAULT_MODEL = Path(__file__).resolve().parents[2] / "models" / "distress_pose_mlp.json"
_POSE_FOR_SEQUENCE = {"open-palm": "open-palm", "thumb-folded": "thumb-folded", "closed-fist": "closed-fist"}


# Per-pose probability needed to count a pose. thumb-folded is lower because the
# live right-hand thumb tuck scored 0.60-0.76 (left 0.95+) on 2026-12-13, while on
# HaGRID test hands lowering it from 0.8 to 0.6 moves 'other' -> thumb-folded only
# from 0.07% to 0.13% (recall 0.995 -> 0.997). See PROJECT_STATE.md step 3.
DEFAULT_POSE_THRESHOLDS = {"open-palm": 0.8, "thumb-folded": 0.6, "closed-fist": 0.8}


class ShadowDistress:
    def __init__(self, model: PoseModel, threshold: Union[float, Mapping[str, float], None] = None) -> None:
        self.model = model
        if threshold is None:
            threshold = DEFAULT_POSE_THRESHOLDS
        if isinstance(threshold, (int, float)):
            threshold = {pose: float(threshold) for pose in _POSE_FOR_SEQUENCE}
        self.thresholds = {**DEFAULT_POSE_THRESHOLDS, **dict(threshold)}
        self.machine = CriticalSequenceMachine()
        self.would_confirm = 0
        self._last_stage = "idle"

    @classmethod
    def from_file(cls, path: Path = DEFAULT_MODEL, threshold: Union[float, Mapping[str, float], None] = None) -> "ShadowDistress":
        return cls(PoseModel.load(path), threshold)

    def observe(
        self, landmarks: Optional[Sequence[Any]], timestamp_ms: float, aspect_ratio: float, hand_id: Optional[str]
    ) -> dict[str, Any]:
        pose, probability = "none", None
        if landmarks:
            features = normalize(landmarks_to_array(
                [(p["x"], p["y"]) if isinstance(p, dict) else p for p in landmarks], aspect_ratio))
            if features is not None:
                proba = self.model.predict_proba(features)[0]
                best = int(np.argmax(proba))
                probability = float(proba[best])
                label = self.model.classes[best]
                pose = label if label in _POSE_FOR_SEQUENCE and probability >= self.thresholds[label] else "other"
        snapshot = self.machine.process(CriticalSequenceObservation(
            timestamp_ms=timestamp_ms, hand_id=hand_id if landmarks else None,
            pose=_POSE_FOR_SEQUENCE.get(pose, "uncertain"),
        ))
        if snapshot.stage != self._last_stage:
            log.info("shadow distress stage %s -> %s (pose %s, p=%s)", self._last_stage, snapshot.stage, pose,
                     None if probability is None else round(probability, 2))
            self._last_stage = snapshot.stage
        if snapshot.confirmed_now:
            self.would_confirm += 1
            log.info("shadow classifier would confirm a critical sequence (no incident created by it)")
        return {
            "pose": pose,
            "probability": None if probability is None else round(probability, 3),
            "stage": snapshot.stage,
            "wouldConfirmNow": snapshot.confirmed_now,
            "wouldConfirmTotal": self.would_confirm,
            "resetReason": snapshot.reset_reason,
        }
