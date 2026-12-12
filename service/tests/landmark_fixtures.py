"""Port of src/handLandmarkFixtures.ts (synthetic hands, no real biometric data)."""

from __future__ import annotations

from silentsos_service.core.hand_geometry import HandLandmark


def make_hand_landmarks(pose: str, mirrored: bool = False, scale: float = 1) -> list[HandLandmark]:
    points: list[dict[str, float]] = [{"x": 0, "y": 0, "z": 0} for _ in range(21)]
    points[0] = {"x": 0, "y": 0.8, "z": 0}
    finger_x = [-0.3, -0.1, 0.1, 0.3]
    for finger_index, start in enumerate([5, 9, 13, 17]):
        x = finger_x[finger_index]
        extended = pose in ("open-palm", "thumb-folded") or (pose == "victory" and finger_index < 2)
        points[start] = {"x": x, "y": 0.4, "z": 0}
        if extended:
            points[start + 1] = {"x": x, "y": 0.15, "z": 0}
            points[start + 2] = {"x": x, "y": -0.05, "z": 0}
            points[start + 3] = {"x": x, "y": -0.25, "z": 0}
        else:
            direction = 1 if x <= 0 else -1
            points[start + 1] = {"x": x, "y": 0.2, "z": 0}
            points[start + 2] = {"x": x + direction * 0.15, "y": 0.3, "z": 0}
            points[start + 3] = {"x": x + direction * 0.2, "y": 0.42, "z": 0}

    points[1] = {"x": -0.35, "y": 0.58, "z": 0}
    points[2] = {"x": -0.42, "y": 0.48, "z": 0}
    if pose in ("thumb-folded", "closed-fist"):
        points[3] = {"x": -0.16, "y": 0.42, "z": 0}
        points[4] = {"x": 0, "y": 0.4, "z": 0}
    else:
        points[3] = {"x": -0.58, "y": 0.32, "z": 0}
        points[4] = {"x": -0.75, "y": 0.2, "z": 0}

    return [
        HandLandmark((-p["x"] if mirrored else p["x"]) * scale, p["y"] * scale, p["z"] * scale) for p in points
    ]


def make_spread_thumb_palm_landmarks(mirrored: bool = False) -> list[HandLandmark]:
    points = make_hand_landmarks("open-palm")
    points[0] = HandLandmark(0, 1.2, 0)
    points[1] = HandLandmark(-0.3, 0.85, 0)
    points[2] = HandLandmark(-0.45, 0.65, 0)
    points[3] = HandLandmark(-0.55, 0.5, 0)
    points[4] = HandLandmark(-0.6, 0.4, 0)
    return [HandLandmark(-p.x if mirrored else p.x, p.y, 0 if p.z is None else p.z) for p in points]


def as_dicts(points: list[HandLandmark]) -> list[dict[str, float]]:
    return [{"x": p.x, "y": p.y, "z": 0 if p.z is None else p.z} for p in points]
