"""Landmark features: translation, rotation and scale invariant; no handedness input.

Both hands are handled by mirror augmentation at training time, so the model sees
left and right hands as equals and never receives the MediaPipe handedness label.
"""

from __future__ import annotations

from typing import Sequence

import numpy as np

N_LANDMARKS = 21
N_FEATURES = N_LANDMARKS * 2
_WRIST, _INDEX_MCP, _MIDDLE_MCP, _PINKY_MCP = 0, 5, 9, 17


def landmarks_to_array(points: Sequence, aspect_ratio: float = 1.0) -> np.ndarray:
    """(21, 2) array in square pixel units from normalized (x, y) points or objects with .x/.y."""
    rows = [(p.x, p.y) if hasattr(p, "x") else (p[0], p[1]) for p in points]
    arr = np.asarray(rows, dtype=np.float64)
    if arr.shape != (N_LANDMARKS, 2):
        raise ValueError(f"expected 21 (x, y) landmarks, got {arr.shape}")
    arr[:, 0] *= aspect_ratio
    return arr


def mirror(points: np.ndarray) -> np.ndarray:
    out = points.copy()
    out[..., 0] = -out[..., 0]
    return out


def normalize(points: np.ndarray) -> np.ndarray | None:
    """(21, 2) -> (42,) features, or None when the hand is degenerate.

    Origin at the wrist, wrist->middle knuckle rotated to +y, scaled by palm size.
    A proper rotation keeps chirality, so mirror(points) gives mirrored features.
    """
    if not np.all(np.isfinite(points)):
        return None
    p = points - points[_WRIST]
    up = p[_MIDDLE_MCP]
    length = float(np.hypot(*up))
    palm = max(length, float(np.hypot(*(p[_INDEX_MCP] - p[_PINKY_MCP]))))
    if length < 1e-6 or palm < 1e-6:
        return None
    u = up / length
    w = np.array([u[1], -u[0]])  # u rotated by -90 degrees: right-handed (w, u) frame
    local = np.stack([p @ w, p @ u], axis=1) / palm
    return local.reshape(-1)
