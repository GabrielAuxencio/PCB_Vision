import numpy as np

from pcbvision.geometry import ios_matrix, iou_matrix, nms, xyxy_to_yolo, yolo_to_xyxy
from pcbvision.tiling import boxes_to_window, make_windows, pyramid_scales, window_to_image


def test_iou_ios_basic():
    a = np.array([[0, 0, 10, 10]])
    b = np.array([[0, 0, 10, 10], [5, 0, 15, 10], [20, 20, 30, 30], [2, 2, 4, 4]])
    iou = iou_matrix(a, b)[0]
    assert np.allclose(iou, [1.0, 50 / 150, 0.0, 4 / 100])
    assert np.isclose(ios_matrix(a, b)[0][3], 1.0)  # caixa pequena contida


def test_nms_keeps_best_and_suppresses_fragments():
    boxes = np.array([[0, 0, 10, 10], [1, 1, 11, 11], [50, 50, 60, 60], [0, 0, 4, 10]])
    scores = np.array([0.9, 0.8, 0.7, 0.6])
    assert list(nms(boxes, scores, 0.5)) == [0, 2, 3]
    assert list(nms(boxes, scores, 0.5, ios_thr=0.85)) == [0, 2]


def test_yolo_roundtrip():
    b = np.array([[10, 20, 50, 80], [0, 0, 100, 50]], float)
    y = xyxy_to_yolo(b, 100, 200)
    assert ((y >= 0) & (y <= 1)).all()
    assert np.allclose(yolo_to_xyxy(y, 100, 200), b)


def test_pyramid_and_windows_cover_image():
    assert pyramid_scales(800, 600, 1024) == [1.0]
    sc = pyramid_scales(4112, 3008, 1024)
    assert sc[0] == 1.0 and np.isclose(sc[-1], 1024 / 4112)
    wins = make_windows(4112, 3008, 1024, 0.25, sc)
    native = [w for w in wins if w.scale == 1.0]
    cov = np.zeros((3008, 4112), bool)
    for w in native:
        cov[w.y0:w.y0 + w.h, w.x0:w.x0 + w.w] = True
    assert cov.all()
    assert all(w.w <= 1024 and w.h <= 1024 for w in wins)


def test_window_projection_roundtrip():
    wins = make_windows(3000, 2000, 1024, 0.25)
    box = np.array([[1200.0, 900.0, 1260.0, 930.0]])
    for w in wins:
        cb, vis = boxes_to_window(box, w)
        if vis[0] == 1.0:
            assert np.allclose(window_to_image(cb, w), box)
