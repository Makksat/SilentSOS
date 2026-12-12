"""Classifier + geometry + state machines. Port of src/recognitionPipeline.ts.

Input is a MediaPipe-shaped result as plain dicts (same field names as the
browser's GestureRecognizerResult). `ProcessedRecognition.to_wire()` returns
the exact camelCase shape of the TypeScript `ProcessedRecognition`, so the
browser UI can render service output unchanged.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Literal, Mapping, Optional, Sequence

from .critical_sequence import CriticalSequenceMachine, CriticalSequenceObservation, CriticalSequenceStage
from .gesture_state_machine import GestureObservation, GestureValidationMachine, ValidationSnapshot
from .hand_geometry import GeometricHandPose, HandGeometryResult, HandLandmark, classify_hand_geometry
from .hand_tracker import HandContinuity, SingleHandTracker, WristPoint

ClassifierAgreement = Literal["unavailable", "agree", "geometry-support", "contradictory", "classifier-only"]

# {"gestures": [[{"categoryName", "score"}]], "landmarks": [[{"x","y","z"}]],
#  "worldLandmarks": [[...]] (optional), "handedness": [[{"categoryName"}]]}
RecognitionResultLike = Mapping[str, Any]


@dataclass(frozen=True)
class ProcessedRecognition:
    validation: ValidationSnapshot
    raw_gesture_name: Optional[str]
    raw_confidence: float
    raw_handedness: Optional[str]
    hand_id: Optional[str]
    hand_continuity: HandContinuity
    geometry: HandGeometryResult
    classifier_agreement: ClassifierAgreement
    critical_stage: CriticalSequenceStage
    critical_previous_stage: CriticalSequenceStage
    critical_confirmed_now: bool
    critical_stage_stability_ms: float
    critical_sequence_remaining_ms: float
    critical_reset_reason: str

    # Convenience accessors mirroring the TS spread of ValidationSnapshot.
    @property
    def phase(self) -> str:
        return self.validation.phase

    @property
    def elapsed_ms(self) -> float:
        return self.validation.elapsed_ms

    @property
    def progress(self) -> float:
        return self.validation.progress

    @property
    def confirmed_now(self) -> bool:
        return self.validation.confirmed_now

    @property
    def smoothed_confidence(self) -> float:
        return self.validation.smoothed_confidence

    @property
    def last_reset_reason(self) -> str:
        return self.validation.last_reset_reason

    def to_wire(self) -> dict[str, Any]:
        g = self.geometry
        return {
            "phase": self.phase,
            "elapsedMs": self.elapsed_ms,
            "progress": self.progress,
            "confirmedNow": self.confirmed_now,
            "smoothedConfidence": self.smoothed_confidence,
            "lastResetReason": self.last_reset_reason,
            "rawGestureName": self.raw_gesture_name,
            "rawConfidence": self.raw_confidence,
            "rawHandedness": self.raw_handedness,
            "handId": self.hand_id,
            "handContinuity": self.hand_continuity,
            "geometry": {
                "pose": g.pose,
                "confidence": g.confidence,
                "fingers": g.fingers.as_dict(),
                "available": g.available,
                "thumbToPalmCenter": g.thumb_to_palm_center,
                "palmScale": g.palm_scale,
                "geometryQuality": g.geometry_quality,
                "source": g.source,
            },
            "classifierAgreement": self.classifier_agreement,
            "criticalStage": self.critical_stage,
            "criticalPreviousStage": self.critical_previous_stage,
            "criticalConfirmedNow": self.critical_confirmed_now,
            "criticalStageStabilityMs": self.critical_stage_stability_ms,
            "criticalSequenceRemainingMs": self.critical_sequence_remaining_ms,
            "criticalResetReason": self.critical_reset_reason,
        }


def _first(items: Optional[Sequence[Any]]) -> Any:
    return items[0] if items else None


def _to_landmarks(points: Optional[Sequence[Mapping[str, Any]]]) -> list[HandLandmark]:
    if not points:
        return []
    return [HandLandmark(float(p["x"]), float(p["y"]), None if p.get("z") is None else float(p["z"])) for p in points]


class GestureRecognitionPipeline:
    def __init__(self) -> None:
        self._validation_machine = GestureValidationMachine()
        self._hand_tracker = SingleHandTracker()
        self._critical_sequence_machine = CriticalSequenceMachine()

    def process_result(
        self,
        result: RecognitionResultLike,
        timestamp_ms: float,
        image_aspect_ratio: float = 1,
    ) -> ProcessedRecognition:
        top_gesture = _first(_first(result.get("gestures")))
        first_landmarks = _first(result.get("landmarks"))
        wrist = _first(first_landmarks)
        handedness_entry = _first(_first(result.get("handedness")))
        raw_handedness: Optional[str] = handedness_entry.get("categoryName") if handedness_entry else None
        raw_gesture_name: Optional[str] = top_gesture.get("categoryName") if top_gesture else None
        raw_confidence: float = (top_gesture.get("score") if top_gesture else None) or 0
        world_landmarks = _first(result.get("worldLandmarks"))
        if world_landmarks is not None and len(world_landmarks) == 21:
            geometry = classify_hand_geometry(_to_landmarks(world_landmarks), source="world")
        else:
            geometry = classify_hand_geometry(
                _to_landmarks(first_landmarks), image_aspect_ratio=image_aspect_ratio, source="image"
            )

        hand_id: Optional[str] = None
        hand_continuity: HandContinuity
        if wrist:
            identity = self._hand_tracker.identify(
                timestamp_ms,
                raw_handedness if raw_handedness is not None else "Unknown",
                WristPoint(float(wrist["x"]), float(wrist["y"])),
            )
            hand_id = identity.id
            hand_continuity = identity.continuity
        else:
            hand_continuity = self._hand_tracker.mark_missing(timestamp_ms)

        classifier_is_conflicting = (
            raw_gesture_name is not None
            and raw_gesture_name != "None"
            and raw_gesture_name != "Open_Palm"
            and raw_confidence >= 0.7
        )
        critical_pose: GeometricHandPose = geometry.pose
        if (geometry.pose == "open-palm" and classifier_is_conflicting) or (
            geometry.pose == "closed-fist" and not (raw_gesture_name == "Closed_Fist" and raw_confidence >= 0.5)
        ):
            critical_pose = "uncertain"
        critical = self._critical_sequence_machine.process(
            CriticalSequenceObservation(timestamp_ms=timestamp_ms, hand_id=hand_id, pose=critical_pose)
        )

        classifier_agreement: ClassifierAgreement = "classifier-only" if geometry.available else "unavailable"
        effective_gesture_name = raw_gesture_name
        effective_confidence = raw_confidence

        # The standard request accepts any raised open palm: four extended fingers,
        # whether the thumb is spread or held flat against them (D-20261212-2).
        palm_geometry = geometry.pose in ("open-palm", "thumb-folded")
        if palm_geometry:
            if classifier_is_conflicting:
                classifier_agreement = "contradictory"
            elif raw_gesture_name == "Open_Palm":
                classifier_agreement = "agree" if raw_confidence >= 0.7 else "geometry-support"
                if geometry.geometry_quality >= 0.7:
                    effective_confidence = max(raw_confidence, 0.72)
            elif geometry.geometry_quality >= 0.7:
                classifier_agreement = "geometry-support"
                effective_gesture_name = "Open_Palm"
                effective_confidence = 0.72
        elif geometry.available and raw_gesture_name == "Open_Palm":
            classifier_agreement = "contradictory"

        if critical.overrides_standard:
            effective_gesture_name = "Critical_Sequence"
            effective_confidence = 1

        snapshot = self._validation_machine.process(
            GestureObservation(
                timestamp_ms=timestamp_ms,
                gesture_name=effective_gesture_name,
                confidence=effective_confidence,
                hand_id=hand_id,
            )
        )

        return ProcessedRecognition(
            validation=snapshot,
            raw_gesture_name=raw_gesture_name,
            raw_confidence=raw_confidence,
            raw_handedness=raw_handedness,
            hand_id=hand_id,
            hand_continuity=hand_continuity,
            geometry=geometry,
            classifier_agreement=classifier_agreement,
            critical_stage=critical.stage,
            critical_previous_stage=critical.previous_stage,
            critical_confirmed_now=critical.confirmed_now,
            critical_stage_stability_ms=critical.stage_stability_ms,
            critical_sequence_remaining_ms=critical.sequence_remaining_ms,
            critical_reset_reason=critical.reset_reason,
        )

    def reset(self) -> None:
        self._validation_machine.reset()
        self._hand_tracker.reset()
        self._critical_sequence_machine.reset()
