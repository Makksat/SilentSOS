"""Read HaGRIDv2 annotations (MediaPipe landmarks per hand) into a compact local cache.

Only the annotation JSON is used: no images are downloaded or stored. HaGRID is
licensed under a CC BY-SA 4.0 style public license (hukenovs/hagrid, license/en_us.pdf);
attribution is kept in service/models/NOTICE.md.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

# Our four pose classes. HaGRID "four" = four fingers up with the thumb folded in,
# the middle stage of the Signal for Help / critical sequence.
POSE_OF_GESTURE = {
    "palm": 0, "stop": 0, "stop_inverted": 0,  # open-palm
    "four": 1,  # thumb-folded
    "fist": 2,  # closed-fist
}
OTHER = 3
SPLITS = ("train", "val", "test")


def build_cache(annotations_dir: Path, split: str, out: Path) -> dict:
    """Write one .npz per split with every hand that has 21 landmarks."""
    pts, gesture, user, race, gender = [], [], [], [], []
    gestures: list[str] = []
    users: dict[str, int] = {}
    for path in sorted((Path(annotations_dir) / split).glob("*.json")):
        data = json.loads(path.read_text(encoding="utf-8"))
        for record in data.values():
            uid = users.setdefault(record.get("user_id") or "", len(users))
            meta = record.get("meta") or {}
            for i, (label, landmarks) in enumerate(zip(record["labels"], record["hand_landmarks"])):
                if not landmarks or len(landmarks) != 21:
                    continue
                if label not in gestures:
                    gestures.append(label)
                pts.append(landmarks)
                gesture.append(gestures.index(label))
                user.append(uid)
                race.append(_meta_value(meta, "race", i))
                gender.append(_meta_value(meta, "gender", i))
    races = sorted(set(race))
    genders = sorted(set(gender))
    np.savez_compressed(
        out,
        pts=np.asarray(pts, dtype=np.float32),
        gesture=np.asarray(gesture, dtype=np.int16),
        user=np.asarray(user, dtype=np.int32),
        race=np.asarray([races.index(r) for r in race], dtype=np.int8),
        gender=np.asarray([genders.index(g) for g in gender], dtype=np.int8),
        gestures=np.asarray(gestures),
        races=np.asarray(races),
        genders=np.asarray(genders),
        user_ids=np.asarray(list(users)),
    )
    return {"split": split, "hands": len(pts), "users": len(users), "gestures": len(gestures)}


def _meta_value(meta: dict, key: str, index: int) -> str:
    values = meta.get(key) or []
    if not values:
        return "unknown"
    return str(values[index] if index < len(values) else values[0])


def load_cache(path: Path) -> dict:
    with np.load(path, allow_pickle=False) as z:
        data = {k: z[k] for k in z.files}
    names = [str(g) for g in data["gestures"]]
    data["gesture_names"] = names
    data["cls"] = np.array([POSE_OF_GESTURE.get(names[g], OTHER) for g in data["gesture"]], dtype=np.int8)
    return data


def chirality(pts: np.ndarray) -> np.ndarray:
    """+1 / -1 from the knuckle-triangle orientation in the image.

    HaGRIDv2 has no left/right label. This sign equals handedness only up to which
    side of the hand faces the camera; it splits the data into the two mirror
    images, which is what matters for left/right parity.
    """
    a = pts[:, 5] - pts[:, 0]
    b = pts[:, 17] - pts[:, 0]
    return np.sign(a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0]).astype(np.int8)
