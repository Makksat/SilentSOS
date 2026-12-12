"""Distress-pose classifier: invariant features, numpy MLP, JSON round trip (synthetic hands only)."""

import math

import numpy as np
import pytest

from silentsos_service.distress.features import landmarks_to_array, mirror, normalize
from silentsos_service.distress.model import CLASSES, PoseModel, train
from tests.landmark_fixtures import make_hand_landmarks

POSES = ("open-palm", "thumb-folded", "closed-fist", "victory")


def rotate(points, degrees):
    a = math.radians(degrees)
    r = np.array([[math.cos(a), -math.sin(a)], [math.sin(a), math.cos(a)]])
    return points @ r.T


def test_features_ignore_translation_scale_and_rotation():
    base = landmarks_to_array(make_hand_landmarks("thumb-folded"))
    moved = rotate(base * 0.37, 33) + np.array([0.4, -0.2])
    assert np.allclose(normalize(base), normalize(moved), atol=1e-9)


def test_mirror_flips_only_the_lateral_axis():
    base = landmarks_to_array(make_hand_landmarks("open-palm"))
    f, fm = normalize(base).reshape(21, 2), normalize(mirror(base)).reshape(21, 2)
    assert np.allclose(fm[:, 0], -f[:, 0]) and np.allclose(fm[:, 1], f[:, 1])
    assert np.allclose(normalize(landmarks_to_array(make_hand_landmarks("open-palm", mirrored=True))), fm.reshape(-1))


def test_degenerate_or_bad_input():
    assert normalize(np.zeros((21, 2))) is None
    bad = landmarks_to_array(make_hand_landmarks("open-palm"))
    bad[3, 0] = float("nan")
    assert normalize(bad) is None
    with pytest.raises(ValueError):
        landmarks_to_array([(0, 0)] * 20)


def test_aspect_ratio_scales_x_only():
    arr = landmarks_to_array([(0.5, 0.5)] * 21, aspect_ratio=16 / 9)
    assert arr[0, 0] == pytest.approx(0.5 * 16 / 9) and arr[0, 1] == 0.5


def synthetic(n_per_pose=200, seed=0):
    rng = np.random.default_rng(seed)
    label = {"open-palm": 0, "thumb-folded": 1, "closed-fist": 2, "victory": 3}
    xs, ys = [], []
    for pose in POSES:
        base = landmarks_to_array(make_hand_landmarks(pose))
        for i in range(n_per_pose):
            pts = rotate(base + rng.normal(0, 0.02, base.shape), rng.uniform(-40, 40))
            if i % 2:
                pts = mirror(pts)
            xs.append(normalize(pts))
            ys.append(label[pose])
    return np.array(xs), np.array(ys)


@pytest.mark.parametrize("hidden", [0, 16])
def test_learns_synthetic_poses_for_both_hands(hidden):
    x, y = synthetic()
    model = train(x, y, hidden=hidden, epochs=40, seed=1)
    xt, yt = synthetic(50, seed=7)
    assert (model.predict(xt) == yt).mean() > 0.97
    probs = model.predict_proba(xt)
    assert probs.shape == (len(xt), len(CLASSES)) and np.allclose(probs.sum(axis=1), 1)


def test_json_round_trip_gives_same_probabilities(tmp_path):
    x, y = synthetic(60)
    model = train(x, y, hidden=8, epochs=5)
    path = tmp_path / "pose.json"
    model.save(path)
    loaded = PoseModel.load(path)
    assert loaded.classes == CLASSES
    assert np.allclose(loaded.predict_proba(x[:20]), model.predict_proba(x[:20]), atol=1e-4)
    assert loaded.n_params() == 42 * 8 + 8 + 8 * 4 + 4


def test_load_rejects_unknown_format(tmp_path):
    path = tmp_path / "bad.json"
    path.write_text('{"format": "other"}')
    with pytest.raises(ValueError):
        PoseModel.load(path)
