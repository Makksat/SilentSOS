"""Landmark geometry classifier. Port of src/handGeometry.ts.

Geometry is supporting evidence only; it never proves danger or a trapped thumb.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Literal, Optional, Sequence

FingerState = Literal["extended", "folded", "uncertain"]
GeometricHandPose = Literal["open-palm", "thumb-folded", "closed-fist", "uncertain"]
GeometrySource = Literal["image", "world", "unavailable"]


@dataclass(frozen=True)
class HandLandmark:
    x: float
    y: float
    z: Optional[float] = None


@dataclass(frozen=True)
class FingerStates:
    thumb: FingerState
    index: FingerState
    middle: FingerState
    ring: FingerState
    pinky: FingerState

    def as_dict(self) -> dict[str, str]:
        return {
            "thumb": self.thumb,
            "index": self.index,
            "middle": self.middle,
            "ring": self.ring,
            "pinky": self.pinky,
        }


@dataclass(frozen=True)
class HandGeometryResult:
    pose: GeometricHandPose
    confidence: float
    fingers: FingerStates
    available: bool
    thumb_to_palm_center: Optional[float]
    palm_scale: Optional[float]
    geometry_quality: float
    source: GeometrySource


_FINGER_LANDMARKS = ((5, 6, 7, 8), (9, 10, 11, 12), (13, 14, 15, 16), (17, 18, 19, 20))

Vector = tuple[float, float, float]


def classify_hand_geometry(
    landmarks: Sequence[HandLandmark],
    image_aspect_ratio: Optional[float] = None,
    source: Optional[Literal["image", "world"]] = None,
) -> HandGeometryResult:
    if len(landmarks) < 21 or any(not _is_finite_point(point) for point in landmarks):
        return _unavailable_result()

    aspect_ratio = 1.0 if source == "world" else max(0.5, min(2.5, 1.0 if image_aspect_ratio is None else image_aspect_ratio))
    normalized = [HandLandmark(point.x * aspect_ratio, point.y, point.z) for point in landmarks]

    wrist = normalized[0]
    middle_mcp = normalized[9]
    index_mcp = normalized[5]
    pinky_mcp = normalized[17]

    palm_scale = max(_distance(wrist, middle_mcp), _distance(index_mcp, pinky_mcp), 0.0001)
    states = [_classify_finger(normalized, mcp, pip, dip, tip, palm_scale) for mcp, pip, dip, tip in _FINGER_LANDMARKS]
    index, middle, ring, pinky = states

    palm_center = _average_point([index_mcp, middle_mcp, normalized[13], pinky_mcp])
    thumb_tip = normalized[4]
    thumb_tip_to_center = _distance(thumb_tip, palm_center) / palm_scale
    # Position of the thumb tip along the index-to-pinky knuckle axis: 0 at the
    # index knuckle, 1 at the pinky knuckle, negative outside the index side.
    thumb_lateral = _lateral_position(thumb_tip, index_mcp, pinky_mcp)
    thumb: FingerState
    if thumb_tip_to_center >= 1.05 or thumb_lateral <= -0.4:
        thumb = "extended"
    elif thumb_tip_to_center <= 0.95 and thumb_lateral >= -0.3:
        thumb = "folded"
    else:
        thumb = "uncertain"

    extended_count = sum(1 for state in states if state == "extended")
    folded_count = sum(1 for state in states if state == "folded")
    uncertain_count = sum(1 for state in states if state == "uncertain")
    pose: GeometricHandPose = "uncertain"
    confidence = max(extended_count, folded_count) / 4
    if extended_count >= 3 and folded_count == 0 and thumb == "folded":
        pose = "thumb-folded"
        confidence = (extended_count + (0.5 if uncertain_count > 0 else 1)) / 5
    elif extended_count >= 3 and folded_count == 0 and thumb != "folded":
        pose = "open-palm"
        confidence = (extended_count + (1 if thumb == "extended" else 0.5)) / 5
    elif folded_count >= 3 and extended_count == 0:
        pose = "closed-fist"
        confidence = (folded_count + (1 if thumb == "folded" else 0.5)) / 5

    return HandGeometryResult(
        pose=pose,
        confidence=confidence,
        fingers=FingerStates(thumb, index, middle, ring, pinky),
        available=True,
        thumb_to_palm_center=thumb_tip_to_center,
        palm_scale=palm_scale,
        geometry_quality=confidence,
        source=source or "image",
    )


def _classify_finger(
    landmarks: Sequence[HandLandmark], mcp_i: int, pip_i: int, dip_i: int, tip_i: int, palm_scale: float
) -> FingerState:
    mcp, pip, dip, tip, wrist = landmarks[mcp_i], landmarks[pip_i], landmarks[dip_i], landmarks[tip_i], landmarks[0]
    pip_angle = _joint_angle(mcp, pip, dip)
    dip_angle = _joint_angle(pip, dip, tip)
    tip_distance = _distance(wrist, tip)
    pip_distance = _distance(wrist, pip)
    if pip_angle >= 150 and dip_angle >= 145 and tip_distance >= pip_distance + 0.3 * palm_scale:
        return "extended"
    if (pip_angle <= 145 or dip_angle <= 140) and tip_distance <= pip_distance + 0.35 * palm_scale:
        return "folded"
    return "uncertain"


def _lateral_position(point: HandLandmark, start: HandLandmark, end: HandLandmark) -> float:
    axis = _vector(start, end)
    length_squared = _dot(axis, axis)
    if length_squared <= _EPSILON:
        return 0.0
    return _dot(_vector(start, point), axis) / length_squared


def _joint_angle(first: HandLandmark, vertex: HandLandmark, third: HandLandmark) -> float:
    vector_a = _vector(vertex, first)
    vector_b = _vector(vertex, third)
    denominator = _magnitude(vector_a) * _magnitude(vector_b)
    if denominator <= _EPSILON:
        return 0.0
    cosine = max(-1.0, min(1.0, _dot(vector_a, vector_b) / denominator))
    return math.acos(cosine) * 180 / math.pi


# JavaScript Number.EPSILON
_EPSILON = 2.220446049250313e-16


def _z(point: HandLandmark) -> float:
    return 0.0 if point.z is None else point.z


def _vector(origin: HandLandmark, target: HandLandmark) -> Vector:
    return (target.x - origin.x, target.y - origin.y, _z(target) - _z(origin))


def _dot(a: Vector, b: Vector) -> float:
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]


def _magnitude(value: Vector) -> float:
    return math.hypot(value[0], value[1], value[2])


def _distance(a: HandLandmark, b: HandLandmark) -> float:
    return math.hypot(a.x - b.x, a.y - b.y, _z(a) - _z(b))


def _average_point(points: Sequence[HandLandmark]) -> HandLandmark:
    count = len(points)
    return HandLandmark(
        sum(p.x for p in points) / count,
        sum(p.y for p in points) / count,
        sum(_z(p) for p in points) / count,
    )


def _is_finite_point(point: HandLandmark) -> bool:
    return math.isfinite(point.x) and math.isfinite(point.y) and (point.z is None or math.isfinite(point.z))


def _unavailable_result() -> HandGeometryResult:
    return HandGeometryResult(
        pose="uncertain",
        confidence=0,
        fingers=FingerStates("uncertain", "uncertain", "uncertain", "uncertain", "uncertain"),
        available=False,
        thumb_to_palm_center=None,
        palm_scale=None,
        geometry_quality=0,
        source="unavailable",
    )
