"""Detección por la forma 3D: el resultado no puede depender del color del cubo."""
import os

import cv2
import numpy as np
import pytest

from lite6_handeye import cube_depth as cd
from lite6_handeye import cube_survey as cs
from lite6_handeye import piece_detector as det

K = np.array([[1060.1, 0, 959.5], [0, 1060.1, 539.5], [0, 0, 1]])
D = np.zeros(5)
SIZE, H = 0.03, 0.385
RGB = {'rojo': (204, 26, 26), 'naranja': (230, 107, 20), 'amarillo': (230, 191, 20), 'verde': (38, 166, 51),
       'celeste': (26, 140, 204), 'blanco': (242, 242, 242), 'gris': (90, 90, 90), 'negro': (14, 14, 14)}
T = np.eye(4)
T[:3, :3] = np.diag([1.0, -1.0, -1.0])
T[:3, 3] = [0.25, 0.0, H]


def scene(cubes, table=165, seed=0):
    """cubes: [(x, y, yaw, color, alto)] -> foto con ruido y profundidad con los defectos de un par estéreo."""
    img = np.full((1080, 1920, 3), table, np.uint8)
    dep = np.full((1080, 1920), H, np.float32)
    v, u = np.mgrid[0:1080, 0:1920].astype(np.float32)
    rays = np.dstack([(u - K[0, 2]) / K[0, 0], (v - K[1, 2]) / K[1, 1], np.ones_like(u)]) @ T[:3, :3].T
    for x, y, yaw, color, h in cubes:
        c = det.cube_corners((x, y, yaw), SIZE, 0.0, h)
        faces = [([i, (i + 1) % 4, (i + 1) % 4 + 4, i + 4], 0.75 - 0.1 * (i % 2)) for i in range(4)] + [([4, 5, 6, 7], 1.0)]
        faces = [(c[k], s) for k, s in faces]
        # solo las caras que miran a la cámara
        for P, s in faces:
            n = np.cross(P[1] - P[0], P[2] - P[0])
            n = n if n @ (P.mean(0) - [x, y, h / 2]) > 0 else -n
            if n @ (T[:3, 3] - P[0]) <= 0:
                continue
            m = np.zeros(img.shape[:2], np.uint8)
            cv2.fillConvexPoly(m, np.round(det.project(P, T, K, D) * 16).astype(np.int32), 1, shift=4)
            img[m > 0] = np.array(RGB[color][::-1]) * s
            dep[m > 0] = (n @ (P[0] - T[:3, 3]) / (rays[m > 0] @ n)).astype(np.float32)
    rng = np.random.default_rng(seed)
    noisy = np.clip(cv2.GaussianBlur(img, (3, 3), 0) + rng.normal(0, 2.0, img.shape), 0, 255).astype(np.uint8)
    return noisy, cd.stereo_like(dep, K, rng)


def run(cubes, **kw):
    img, dep = scene(cubes, **kw)
    area = det.zone_mask(img.shape, T, K, D, (0.25, 0.0), (0.4, 0.3))
    return cd.detect(img, dep, T, K, D, SIZE, 0.0, area)


@pytest.mark.parametrize('color', list(RGB))
def test_any_color_same_accuracy(color):
    truth = (0.29, 0.04, 0.35)
    f, labels, bad = run([(*truth, color, SIZE)])
    assert len(f) == 1 and not bad
    assert 1000 * np.hypot(f[0]['x'] - truth[0], f[0]['y'] - truth[1]) < 0.8     # blanco: 0.6, un costado en sombra se confunde con la mesa
    assert abs(np.degrees(f[0]['yaw'] - truth[2])) < 1.5
    assert abs(f[0]['height_m'] - SIZE) < 0.003
    assert cs.hue_to_color(labels[0])[0] == color


def test_stack_neighbours_and_other_objects():
    f, labels, bad = run([(0.30, 0.05, 0.1, 'verde', 2 * SIZE), (0.24, -0.05, 0.0, 'gris', SIZE),
                          (0.271, -0.05, 0.0, 'gris', SIZE), (0.20, 0.06, 0.4, 'rojo', 1.5 * SIZE)])
    assert len(bad) == 1                                    # alto de 1,5 aristas: no es un cubo
    got = sorted((round(d['x'], 2), d['layers']) for d in f)
    assert got == [(0.24, 1), (0.27, 1), (0.30, 2)]


def test_spool_is_not_split_into_cubes():
    # profundidad real (2026-12-30): carrete de filamento junto a la mesa, tan alto como 3 cubos; daba 3 cubos falsos
    z = np.load(os.path.join(os.path.dirname(__file__), 'carrete_zed.npz'))
    area = np.zeros(z['prof_mm'].shape, np.uint8)
    v0, v1, u0, u1 = z['area']
    area[v0:v1, u0:u1] = 255
    dep = np.where(z['prof_mm'] > 0, z['prof_mm'] / 1000, np.nan).astype(np.float32)
    seeds, bad = cd.find_seeds(dep, z['T'], z['K'], z['D'], SIZE, float(z['mesa_z']), area, step=1)
    assert seeds == [] and bad


def test_empty_table_and_no_depth():
    assert run([])[0] == []
    img, dep = scene([(0.29, 0.04, 0.3, 'rojo', SIZE)])
    area = np.full(img.shape[:2], 255, np.uint8)
    f, _, bad = cd.detect(img, np.full_like(dep, np.nan), T, K, D, SIZE, 0.0, area)
    assert f == [] and bad


def test_refine_without_depth_and_missing_cube():
    img, _ = scene([(0.27, 0.02, 0.3, 'negro', SIZE)])
    f = cd.refine(img, {'x': 0.273, 'y': 0.017, 'yaw': 0.25, 'height': 0.031}, [], SIZE, T, K, D)
    assert 1000 * np.hypot(f['x'] - 0.27, f['y'] - 0.02) < 0.5
    empty = cd.refine(img, {'x': 0.20, 'y': -0.05, 'yaw': 0.0, 'height': 0.03}, [], SIZE, T, K, D)
    assert empty is None or empty['contrast'] < cd.MIN_CONTRAST


def test_blind_strip_has_no_depth():
    _, dep = scene([])
    n = int(cd.blind_px(K[0, 0], H))
    assert np.isnan(dep[:, :n - 5]).all() and np.isfinite(dep[:, n + 5:]).mean() > 0.99


def test_seen_rgb_is_the_cube_color():
    img, _ = scene([(0.27, 0.02, 0.3, 'naranja', SIZE)])
    rgb = cd.top_rgb(img, {'x': 0.27, 'y': 0.02, 'yaw': 0.3, 'height': SIZE}, SIZE, T, K, D)
    assert np.allclose(np.array(rgb) * 255, RGB['naranja'], atol=3)
