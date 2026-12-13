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


def synthetic(n_per_pose=200, seed=0, aspect_jitter=False):
    rng = np.random.default_rng(seed)
    label = {"open-palm": 0, "thumb-folded": 1, "closed-fist": 2, "victory": 3}
    xs, ys = [], []
    for pose in POSES:
        base = landmarks_to_array(make_hand_landmarks(pose))
        for i in range(n_per_pose):
            pts = rotate(base + rng.normal(0, 0.02, base.shape), rng.uniform(-40, 40))
            if i % 2:
                pts = mirror(pts)
            if aspect_jitter:  # like training: the camera's pixel aspect is not known exactly
                pts = pts * np.array([np.exp(rng.uniform(np.log(0.75), np.log(1.4))), 1.0])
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


# ---- shadow wiring: reports only, never alerts ----------------------------------

from silentsos_service.distress.shadow import ShadowDistress  # noqa: E402
from silentsos_service.engine import Engine  # noqa: E402
from silentsos_service.incidents import IncidentStore  # noqa: E402
from tests.test_engine_and_server import ScriptedRecognizer, frames, hand  # noqa: E402

NO_HAND = {"gestures": [], "landmarks": [], "worldLandmarks": [], "handedness": []}


def fixture_model():
    x, y = synthetic(400, aspect_jitter=True)
    return train(x, y, hidden=16, epochs=60, seed=3)


def critical_script(t):
    if t <= 1_000:
        return hand("open-palm", "Open_Palm", 0.9)
    if t <= 2_000:
        return hand("thumb-folded", "Open_Palm", 0.6)
    return hand("closed-fist", "Closed_Fist", 0.9)


def test_shadow_follows_the_sequence_but_never_creates_incidents():
    store = IncidentStore(":memory:")
    shadow = ShadowDistress(fixture_model(), threshold=0.6)
    engine = Engine(ScriptedRecognizer(critical_script), store, shadow=shadow)
    steps = [s for s in map(engine.step, frames(0, 3_500)) if s]
    assert shadow.would_confirm == 1
    assert [s.shadow["pose"] for s in steps][:3] == ["open-palm"] * 3
    assert any(s.shadow["wouldConfirmNow"] for s in steps)
    # Same incidents as the rules alone produce for this script.
    baseline = IncidentStore(":memory:")
    engine_rules = Engine(ScriptedRecognizer(critical_script), baseline)
    rule_changes = [s.incident_change for s in map(engine_rules.step, frames(0, 3_500)) if s and s.incident_change]
    assert [s.incident_change for s in steps if s.incident_change] == rule_changes
    assert [i.level for i in store.list()] == [i.level for i in baseline.list()]


def test_shadow_reports_no_hand_and_appears_in_state_event():
    shadow = ShadowDistress(fixture_model())
    engine = Engine(ScriptedRecognizer(lambda t: NO_HAND), IncidentStore(":memory:"), shadow=shadow)
    step = engine.step(next(frames(100, 100)))
    assert step.shadow["pose"] == "none" and step.shadow["stage"] == "idle"
    assert engine._state_event(step)["shadowDistress"] == step.shadow


def test_failing_shadow_never_breaks_the_standard_alarm():
    class Broken:
        def observe(self, *args):
            raise RuntimeError("boom")

    store = IncidentStore(":memory:")
    engine = Engine(ScriptedRecognizer(lambda t: hand("open-palm", "Open_Palm", 0.9)), store, shadow=Broken())
    changes = [s.incident_change for s in map(engine.step, frames(0, 6_000)) if s and s.incident_change]
    assert changes == ["standard"]
    assert "shadowDistress" not in engine._state_event(engine.step(next(frames(6_100, 6_100, first_sequence=999))))


def test_engine_without_shadow_has_no_shadow_field():
    engine = Engine(ScriptedRecognizer(lambda t: NO_HAND), IncidentStore(":memory:"))
    step = engine.step(next(frames(100, 100)))
    assert step.shadow is None and "shadowDistress" not in engine._state_event(step)


def test_hagrid_cache_maps_gestures_to_pose_classes(tmp_path):
    import json as _json

    from silentsos_service.distress.hagrid import build_cache, chirality, load_cache

    hand_pts = [[p.x, p.y] for p in make_hand_landmarks("open-palm")]
    ann = tmp_path / "ann" / "test"
    ann.mkdir(parents=True)
    records = {
        "palm": {"a": {"labels": ["palm", "no_gesture"], "hand_landmarks": [hand_pts, []], "user_id": "u1",
                       "meta": {"race": ["White"], "gender": ["female"]}}},
        "four": {"b": {"labels": ["four"], "hand_landmarks": [hand_pts], "user_id": "u2", "meta": {}}},
        "call": {"c": {"labels": ["call", "no_gesture"], "hand_landmarks": [hand_pts, hand_pts], "user_id": "u2"}},
    }
    for name, data in records.items():
        (ann / f"{name}.json").write_text(_json.dumps(data))
    summary = build_cache(tmp_path / "ann", "test", tmp_path / "c.npz")
    assert summary["hands"] == 4 and summary["users"] == 2  # empty landmark list skipped
    data = load_cache(tmp_path / "c.npz")
    by_name = sorted(zip([data["gesture_names"][g] for g in data["gesture"]], data["cls"].tolist()))
    assert by_name == [("call", 3), ("four", 1), ("no_gesture", 3), ("palm", 0)]
    pts = data["pts"].astype(float)
    assert set(chirality(np.concatenate([pts, pts * np.array([-1.0, 1.0])])).tolist()) == {1, -1}
