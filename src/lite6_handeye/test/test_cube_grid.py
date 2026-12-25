"""Cuadrícula del barrido: el punto rojo debe caer en el centro real de la cara superior."""
import cv2
import numpy as np

from lite6_handeye import piece_detector as det

K = np.array([[1060.0, 0, 960], [0, 1060.0, 540], [0, 0, 1]])
D = np.zeros(5)
SIZE = 0.03


def scene(pose, height=0.45):
    T = np.eye(4)
    T[:3, :3] = np.diag([1.0, -1.0, -1.0])
    T[:3, 3] = [0.25, 0.0, height]
    img = np.full((1080, 1920, 3), 200, np.uint8)
    sil = det.cube_silhouette(pose, SIZE, T, K, D)
    cv2.fillConvexPoly(img, np.round(sil).astype(np.int32), (30, 30, 200))
    return img, T


def detect(pose):
    img, T = scene(pose)
    f = det.detect_cubes_diff(img, None, T, K, D, [0.25, 0.0], [0.5, 0.4], SIZE, min_sat=120, hue=0)
    assert len(f) == 1
    return img, T, f[0]


def test_center_mark_on_true_center():
    pose = (0.29, 0.07, 0.3)
    img, T, f = detect(pose)
    true_uv = det.project([[*pose[:2], SIZE]], T, K, D)[0]
    before = img.copy()
    det.draw_cube_grid(img, f, SIZE, T, K, D)
    u, v = np.round(true_uv).astype(int)
    assert tuple(img[v, u]) == (0, 0, 255)
    changed = np.argwhere((img != before).any(axis=2))
    assert np.abs(changed - [v, u]).max() < 80              # no dibuja lejos del cubo


def test_closeup_center_and_scale():
    pose = (0.20, -0.05, -0.4)
    img, T, f = detect(pose)
    big = det.cube_closeup(img, f, SIZE, T, K, D)
    assert big.shape == (360, 360, 3)
    # el punto: mayor zona de rojo puro tras quitar las líneas finas de los ejes
    m = cv2.morphologyEx(cv2.inRange(big, (0, 0, 250), (5, 5, 255)), cv2.MORPH_OPEN, np.ones((4, 4), np.uint8))
    got = np.argwhere(m)[:, ::-1].mean(axis=0)
    sil = det.cube_silhouette((f['x'], f['y'], f['yaw']), SIZE, T, K, D, 0.0, f['height'])
    lo, hi = sil.min(axis=0), sil.max(axis=0)
    side = int(np.ceil(1.4 * (hi - lo).max()))
    org = np.floor((lo + hi - side) / 2)
    want = (det.project([[*pose[:2], SIZE]], T, K, D)[0] - org + 0.5) * 360 / side - 0.5
    assert np.linalg.norm(got - want) < 4                   # < 1 px de la foto


def test_closeup_at_border_and_outside():
    img, T, f = detect((0.25, 0.0, 0.0))
    f = {**f, 'contour': None}
    edge = det.pixel_to_plane([(5, 5)], T, K, D, SIZE)[0]
    assert det.cube_closeup(img, {**f, 'x': edge[0], 'y': edge[1]}, SIZE, T, K, D).shape == (360, 360, 3)
    assert det.cube_closeup(img, {**f, 'x': 3.0}, SIZE, T, K, D) is None
