import numpy as np

from silentsos_service.capture import fit_frame


def test_fit_frame_downscales_keeping_aspect():
    out = fit_frame(np.zeros((1080, 1920, 3), np.uint8), 640, 480)
    assert out.shape == (360, 640, 3)
    out = fit_frame(np.zeros((720, 1280, 3), np.uint8), 640, 480)
    assert out.shape == (360, 640, 3)


def test_fit_frame_keeps_small_frames():
    frame = np.zeros((480, 640, 3), np.uint8)
    assert fit_frame(frame, 640, 480) is frame
    frame = np.zeros((240, 320, 3), np.uint8)
    assert fit_frame(frame, 640, 480) is frame
