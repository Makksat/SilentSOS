"""Port of src/recognitionPipeline.test.ts."""

import pytest

from silentsos_service.core.recognition_pipeline import GestureRecognitionPipeline
from tests.landmark_fixtures import as_dicts, make_hand_landmarks, make_spread_thumb_palm_landmarks


def result(gesture_name, confidence, wrist_x=0.5, handedness="Left"):
    if not gesture_name:
        return {"gestures": [], "landmarks": [], "handedness": []}
    return {
        "gestures": [[{"categoryName": gesture_name, "score": confidence}]],
        "landmarks": [[{"x": wrist_x, "y": 0.5}]],
        "handedness": [[{"categoryName": handedness}]],
    }


def landmark_result(pose, gesture_name, confidence, mirrored=False, handedness="Left"):
    return {
        "gestures": [[{"categoryName": gesture_name, "score": confidence}]],
        "landmarks": [as_dicts(make_hand_landmarks(pose, mirrored))],
        "handedness": [[{"categoryName": handedness}]],
    }


def test_maps_mediapipe_shaped_output_into_visible_progress_and_one_incident_trigger():
    pipeline = GestureRecognitionPipeline()
    pattern = [0.72, 0.69, 0.73, 0.66, 0.71, 0.68]
    confirmations = 0
    last_progress = 0
    for frame in range(66):
        processed = pipeline.process_result(result("Open_Palm", pattern[frame % len(pattern)]), frame * 100)
        last_progress = processed.progress
        confirmations += processed.confirmed_now
    assert confirmations == 1
    assert last_progress == 1


def test_exposes_raw_mapping_smoothing_and_hand_continuity_diagnostics():
    pipeline = GestureRecognitionPipeline()
    first = pipeline.process_result(result("Open_Palm", 0.72), 0)
    second = pipeline.process_result(result("Open_Palm", 0.68, 0.52), 100)
    assert first.raw_gesture_name == "Open_Palm"
    assert first.raw_confidence == 0.72
    assert first.raw_handedness == "Left"
    assert first.hand_continuity == "new"
    assert second.hand_continuity == "continued"
    assert second.smoothed_confidence == pytest.approx(0.706, abs=5e-4)
    assert second.elapsed_ms == 100


def test_tolerates_a_handedness_label_flicker_when_wrist_continuity_is_strong():
    pipeline = GestureRecognitionPipeline()
    pipeline.process_result(result("Open_Palm", 0.8, 0.5, "Left"), 0)
    flicker = pipeline.process_result(result("Open_Palm", 0.8, 0.52, "Right"), 100)
    assert flicker.hand_continuity == "continued"
    assert flicker.elapsed_ms == 100


def test_does_not_use_a_handedness_label_flip_as_hand_identity_during_normal_movement():
    pipeline = GestureRecognitionPipeline()
    pipeline.process_result(result("Open_Palm", 0.8, 0.2, "Left"), 0)
    moved = pipeline.process_result(result("Open_Palm", 0.8, 0.5, "Right"), 100)
    assert moved.hand_continuity == "continued"
    assert moved.elapsed_ms == 100


def test_prefers_hand_relative_world_landmarks_when_mediapipe_provides_them():
    pipeline = GestureRecognitionPipeline()
    data = landmark_result("open-palm", "Open_Palm", 0.5)
    data["worldLandmarks"] = [as_dicts(make_hand_landmarks("open-palm"))]
    state = pipeline.process_result(data, 0, 4 / 3)
    assert state.geometry.pose == "open-palm"
    assert state.geometry.source == "world"
    assert state.classifier_agreement == "geometry-support"


def test_confirms_mirrored_left_and_right_observations_symmetrically():
    left_pipeline, right_pipeline = GestureRecognitionPipeline(), GestureRecognitionPipeline()
    left_confirmations = right_confirmations = 0
    for frame in range(51):
        t = frame * 100
        left = left_pipeline.process_result(result("Open_Palm", 0.76, 0.25, "Left"), t)
        right = right_pipeline.process_result(result("Open_Palm", 0.76, 0.75, "Right"), t)
        left_confirmations += left.confirmed_now
        right_confirmations += right.confirmed_now
        assert left.elapsed_ms == right.elapsed_ms
    assert left_confirmations == 1
    assert right_confirmations == 1


def test_resets_when_a_spatially_distinct_opposite_hand_replaces_the_tracked_hand():
    pipeline = GestureRecognitionPipeline()
    for frame in range(21):
        pipeline.process_result(result("Open_Palm", 0.8, 0.2, "Left"), frame * 100)
    switched = pipeline.process_result(result("Open_Palm", 0.8, 0.8, "Right"), 2_100)
    assert switched.hand_continuity == "changed"
    assert switched.last_reset_reason == "hand-changed"
    assert switched.elapsed_ms == 0


def test_resets_integration_progress_for_a_confidently_recognized_closed_fist():
    pipeline = GestureRecognitionPipeline()
    for frame in range(21):
        pipeline.process_result(result("Open_Palm", 0.8), frame * 100)
    fist = pipeline.process_result(result("Closed_Fist", 0.92), 2_100)
    assert fist.phase == "idle"
    assert fist.elapsed_ms == 0
    assert fist.last_reset_reason == "conflicting-gesture"


def test_uses_strong_mirrored_geometry_to_supplement_weak_open_palm_classification():
    left, right = GestureRecognitionPipeline(), GestureRecognitionPipeline()
    left_confirmed = right_confirmed = False
    for frame in range(51):
        t = frame * 100
        left_state = left.process_result(landmark_result("open-palm", "Open_Palm", 0.5, False, "Left"), t)
        right_state = right.process_result(landmark_result("open-palm", "Open_Palm", 0.5, True, "Right"), t)
        left_confirmed = left_confirmed or left_state.confirmed_now
        right_confirmed = right_confirmed or right_state.confirmed_now
        assert left_state.classifier_agreement == "geometry-support"
        assert left_state.elapsed_ms == right_state.elapsed_ms
    assert left_confirmed and right_confirmed


def test_does_not_let_negative_geometry_supplement_an_unrelated_gesture():
    state = GestureRecognitionPipeline().process_result(landmark_result("victory", "Victory", 0.9), 0)
    assert state.geometry.pose == "uncertain"
    assert state.phase == "idle"
    assert state.classifier_agreement == "classifier-only"


@pytest.mark.parametrize("mirrored,handedness", [(False, "Left"), (True, "Right")])
def test_keeps_the_open_palm_countdown_when_the_thumb_jitters_near_the_fold_threshold(mirrored, handedness):
    pipeline = GestureRecognitionPipeline()
    confirmations = 0
    max_progress = 0
    for t in range(0, 15_001, 100):
        pose = "open-palm" if (t // 400) % 2 == 0 else "thumb-folded"
        state = pipeline.process_result(landmark_result(pose, "Open_Palm", 0.85, mirrored, handedness), t)
        max_progress = max(max_progress, state.progress)
        confirmations += state.confirmed_now
        assert state.critical_confirmed_now is False
    assert max_progress == 1
    assert confirmations == 1


@pytest.mark.parametrize("mirrored", [False, True])
def test_confirms_a_weakly_classified_relaxed_palm_with_a_spread_thumb(mirrored):
    pipeline = GestureRecognitionPipeline()
    confirmations = 0
    for t in range(0, 6_001, 100):
        state = pipeline.process_result(
            {
                "gestures": [[{"categoryName": "Open_Palm", "score": 0.67}]],
                "landmarks": [as_dicts(make_spread_thumb_palm_landmarks(mirrored))],
                "handedness": [[{"categoryName": "Right" if mirrored else "Left"}]],
            },
            t,
        )
        confirmations += state.confirmed_now
    assert confirmations == 1


@pytest.mark.parametrize("mirrored", [False, True])
def test_starts_the_critical_sequence_from_a_relaxed_spread_thumb_palm(mirrored):
    pipeline = GestureRecognitionPipeline()

    def frame(landmarks, name, score):
        return {
            "gestures": [[{"categoryName": name, "score": score}]],
            "landmarks": [as_dicts(landmarks)],
            "handedness": [[{"categoryName": "Left"}]],
        }

    t = 0
    while t <= 500:
        pipeline.process_result(frame(make_spread_thumb_palm_landmarks(mirrored), "Open_Palm", 0.67), t)
        t += 100
    while t <= 1_000:
        pipeline.process_result(frame(make_hand_landmarks("thumb-folded", mirrored), "Open_Palm", 0.6), t)
        t += 100
    confirmed = False
    while t <= 1_500:
        state = pipeline.process_result(frame(make_hand_landmarks("closed-fist", mirrored), "Closed_Fist", 0.91), t)
        confirmed = confirmed or state.critical_confirmed_now
        t += 100
    assert confirmed


@pytest.mark.parametrize(
    "label,score,mirrored", [("Open_Palm", 0.56, False), ("Open_Palm", 0.56, True), ("None", 0.62, False)]
)
def test_confirms_a_flat_palm_with_the_thumb_against_the_fingers_held_for_five_seconds(label, score, mirrored):
    pipeline = GestureRecognitionPipeline()
    confirmations = 0
    for t in range(0, 6_001, 100):
        state = pipeline.process_result(landmark_result("thumb-folded", label, score, mirrored), t)
        confirmations += state.confirmed_now
        assert state.critical_confirmed_now is False
    assert confirmations == 1


def test_does_not_confirm_a_flat_palm_raised_briefly_near_the_face():
    pipeline = GestureRecognitionPipeline()
    confirmations = 0
    t = 0
    for _ in range(3):
        raised_until = t + 3_000
        while t <= raised_until:
            confirmations += pipeline.process_result(landmark_result("thumb-folded", "Open_Palm", 0.56), t).confirmed_now
            t += 100
        lowered_until = t + 1_000
        while t <= lowered_until:
            confirmations += pipeline.process_result(result(None, 0), t).confirmed_now
            t += 100
    assert confirmations == 0


def test_does_not_let_flat_palm_geometry_override_a_confident_different_gesture():
    pipeline = GestureRecognitionPipeline()
    max_progress = 0
    for t in range(0, 6_001, 100):
        state = pipeline.process_result(landmark_result("thumb-folded", "Thumb_Up", 0.8), t)
        max_progress = max(max_progress, state.progress)
    assert max_progress == 0


def test_confirms_the_full_critical_sequence_but_not_a_standalone_closed_fist():
    pipeline = GestureRecognitionPipeline()
    t = 0
    while t <= 400:
        pipeline.process_result(landmark_result("open-palm", "Open_Palm", 0.85), t)
        t += 100
    while t <= 900:
        pipeline.process_result(landmark_result("thumb-folded", "Closed_Fist", 0.85), t)
        t += 100
    critical_confirmed = False
    while t <= 1_400:
        state = pipeline.process_result(landmark_result("closed-fist", "Closed_Fist", 0.9), t)
        critical_confirmed = critical_confirmed or state.critical_confirmed_now
        assert state.confirmed_now is False
        t += 100
    assert critical_confirmed

    fist_only = GestureRecognitionPipeline()
    false_critical = False
    for frame in range(21):
        false_critical = (
            false_critical
            or fist_only.process_result(landmark_result("closed-fist", "Closed_Fist", 0.95), frame * 100).critical_confirmed_now
        )
    assert false_critical is False
