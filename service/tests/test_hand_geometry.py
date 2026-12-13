"""Port of src/handGeometry.test.ts."""

import pytest

from silentsos_service.core.hand_geometry import HandLandmark, classify_hand_geometry
from tests.landmark_fixtures import make_hand_landmarks, make_spread_thumb_palm_landmarks


def test_recognizes_an_open_palm_symmetrically_when_mirrored_and_scaled():
    original = classify_hand_geometry(make_hand_landmarks("open-palm"))
    mirrored = classify_hand_geometry(make_hand_landmarks("open-palm", True, 1.8))
    assert original.pose == "open-palm"
    assert mirrored.pose == "open-palm"
    assert original.fingers == mirrored.fingers


def test_corrects_normalized_image_coordinates_for_camera_aspect_ratio():
    aspect = 4 / 3
    normalized = [HandLandmark(p.x / aspect, p.y, p.z) for p in make_hand_landmarks("open-palm")]
    result = classify_hand_geometry(normalized, image_aspect_ratio=aspect)
    assert result.pose == "open-palm"
    assert result.source == "image"


def test_recognizes_thumb_folded_and_closed_fist_geometry():
    assert classify_hand_geometry(make_hand_landmarks("thumb-folded")).pose == "thumb-folded"
    assert classify_hand_geometry(make_hand_landmarks("closed-fist")).pose == "closed-fist"


def test_accepts_natural_across_palm_thumb_placement():
    landmarks = make_hand_landmarks("thumb-folded")
    landmarks[4] = HandLandmark(0.45, 0.4, 0)
    result = classify_hand_geometry(landmarks)
    assert result.thumb_to_palm_center > 0.7
    assert result.pose == "thumb-folded"


@pytest.mark.parametrize("mirrored", [False, True])
def test_treats_a_thumb_spread_beside_the_index_finger_as_extended(mirrored):
    result = classify_hand_geometry(make_spread_thumb_palm_landmarks(mirrored))
    assert result.thumb_to_palm_center < 0.95
    assert result.fingers.thumb == "extended"
    assert result.pose == "open-palm"


def test_keeps_a_flat_thumb_laid_along_the_index_finger_as_folded():
    landmarks = make_hand_landmarks("open-palm")
    landmarks[4] = HandLandmark(-0.32, 0.15, 0)
    assert classify_hand_geometry(landmarks).pose == "thumb-folded"


def test_does_not_misclassify_a_two_finger_gesture_as_an_open_palm():
    result = classify_hand_geometry(make_hand_landmarks("victory"))
    assert result.pose == "uncertain"
    assert result.fingers.index == "extended"
    assert result.fingers.ring == "folded"


def test_stays_uncertain_when_the_full_landmark_set_is_unavailable():
    result = classify_hand_geometry([HandLandmark(0, 0)])
    assert result.available is False
    assert result.pose == "uncertain"
