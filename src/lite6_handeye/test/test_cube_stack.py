"""Cubos debajo de una pila, con fotos y profundidad simuladas desde dos vistas."""
import cv2
import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from lite6_handeye import cube_depth as cd
from lite6_handeye import cube_stack as st
from lite6_handeye import piece_detector as det

K = np.array([[1060.1, 0, 959.5], [0, 1060.1, 539.5], [0, 0, 1]])
D = np.zeros(5)
S = 0.03
RGB = {'rojo': (204, 26, 26), 'amarillo': (230, 191, 20), 'verde': (38, 166, 51), 'celeste': (26, 140, 204)}


def photo(cubes, dx, dy, turn, seed):
    T = np.eye(4)
    T[:3, :3] = Rotation.from_euler('z', turn).as_matrix() @ np.diag([1.0, -1.0, -1.0])
    T[:3, 3] = [0.25 + dx, dy, 0.385]
    img = np.full((1080, 1920, 3), 110, np.uint8)
    v, u = np.mgrid[0:1080, 0:1920].astype(np.float32)
    rays = np.dstack([(u - K[0, 2]) / K[0, 0], (v - K[1, 2]) / K[1, 1], np.ones_like(u)]) @ T[:3, :3].T
    dep = (-T[2, 3] / rays[..., 2]).astype(np.float32)
    for x, y, yaw, color, level in cubes:
        P = np.array(det.cube_corners((x, y, yaw), S, (level - 1) * S, S))
        for i, f in enumerate([[j, (j + 1) % 4, (j + 1) % 4 + 4, j + 4] for j in range(4)] + [[4, 5, 6, 7]]):
            q = P[f]
            n = np.cross(q[1] - q[0], q[2] - q[0])
            n = n if n @ (q.mean(0) - P.mean(0)) > 0 else -n
            if n @ (T[:3, 3] - q[0]) <= 0:
                continue
            m = np.zeros(img.shape[:2], np.uint8)
            cv2.fillConvexPoly(m, np.round(det.project(q, T, K, D) * 16).astype(np.int32), 1, shift=4)
            z = (n @ (q[0] - T[:3, 3]) / (rays @ n)).astype(np.float32)
            k = (m > 0) & (z < dep + 1e-4)
            img[k] = np.array(RGB[color][::-1]) * (1.0 if i == 4 else 0.7 - 0.1 * (i % 2))
            dep[k] = z[k]
    rng = np.random.default_rng(seed)
    img = np.clip(cv2.GaussianBlur(img, (3, 3), 0) + rng.normal(0, 3, img.shape), 0, 255).astype(np.uint8)
    return img, cd.stereo_like(dep, K, rng), T, K, D


def look(cubes):
    photos = [photo(cubes, -0.06, 0.03, 0.4, 1), photo(cubes, 0.07, -0.04, 2.0, 2)]
    x, y, yaw, _, level = cubes[-1]
    top = {'x': x, 'y': y, 'yaw': yaw, 'height': level * S}
    return photos, top, st.below(photos, top, S)


@pytest.mark.parametrize('cubes', [
    [(0.235, 0.0, 0.0, 'verde', 1), (0.2655, 0.0, 0.0, 'rojo', 1), (0.25, 0.0, 0.0, 'amarillo', 2)],      # puente
    [(0.25, 0.0, 0.3, 'verde', 1), (0.264, 0.004, 0.3, 'rojo', 2), (0.278, 0.008, 0.3, 'celeste', 3)],    # escalera
])
def test_finds_colour_level_and_position(cubes):
    _, _, got = look(cubes)
    assert sorted((c['color'], c['layers']) for c in got) == sorted((c[3], c[4]) for c in cubes[:-1])
    for x, y, _, color, _ in cubes[:-1]:
        c = next(c for c in got if c['color'] == color)
        assert 1000 * np.hypot(c['x'] - x, c['y'] - y) < 2.0


def test_neighbour_on_the_table_is_not_underneath():
    photos, top, got = look([(0.25, 0.0, 0.0, 'verde', 1), (0.29, 0.0, 0.0, 'rojo', 1), (0.25, 0.0, 0.0, 'amarillo', 2)])
    assert 'rojo' not in [c['color'] for c in got]
    assert st.picture(photos, top, got, S).shape == (360, 360, 3)


def test_nothing_visible_is_reported_as_hidden():
    photos, top, _ = look([(0.25, 0.0, 0.0, 'verde', 1), (0.25, 0.0, 0.0, 'amarillo', 2)])
    same = [(np.full_like(p[0], 110), *p[1:]) for p in photos]          # sin color que ver
    assert [c for c in st.below(same, top, S) if c['color'] in RGB] == []
    assert 'nivel 1: oculto' in st.describe('amarillo', [], 2)
