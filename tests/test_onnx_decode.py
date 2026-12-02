import numpy as np

from pcbvision.detectors.yolo_onnx import decode_yolo_output, letterbox


def test_decode_end2end():
    out = np.zeros((1, 300, 6), np.float32)
    out[0, 0] = [10, 20, 50, 60, 0.9, 3]
    out[0, 1] = [0, 0, 5, 5, 0.01, 1]
    xyxy, sc, cl = decode_yolo_output(out, nc=8, conf_thr=0.25, iou_thr=0.6)
    assert len(sc) == 1 and cl[0] == 3 and np.allclose(xyxy[0], [10, 20, 50, 60])


def test_decode_raw_with_nms():
    nc = 8
    out = np.zeros((1, 4 + nc, 3), np.float32)
    out[0, :4, 0] = [30, 30, 20, 20]; out[0, 4 + 2, 0] = 0.8
    out[0, :4, 1] = [31, 30, 20, 20]; out[0, 4 + 2, 1] = 0.7    # duplicata
    out[0, :4, 2] = [100, 100, 10, 10]; out[0, 4 + 5, 2] = 0.6
    xyxy, sc, cl = decode_yolo_output(out, nc, 0.25, 0.6)
    assert sorted(cl.tolist()) == [2, 5]
    assert np.allclose(xyxy[cl == 2][0], [20, 20, 40, 40])


def test_letterbox_inverse():
    img = np.zeros((300, 600, 3), np.uint8)
    lb, r, (dx, dy) = letterbox(img, (1024, 1024))
    assert lb.shape == (1024, 1024, 3) and np.isclose(r, 1024 / 600)
    p_net = np.array([100 * r + dx, 50 * r + dy])
    assert np.allclose((p_net - [dx, dy]) / r, [100, 50])
