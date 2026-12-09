"""Tests del alto de cubos con profundidad (depth_measure), con una escena sintética."""
import numpy as np

from lite6_handeye import depth_measure as dm

S = 0.030


def _render(cam_h, cubes, K, w=640, h=480, noise=0.0, rng=None):
    """Profundidad (mm, uint16) de una cámara cenital a cam_h sobre una mesa en z=0 con cubos
    (x, y, alto) alineados a los ejes. Cámara óptica: x img = +x base, y img = -y base, z = abajo."""
    v, u = np.mgrid[0:h, 0:w]
    rx, ry = (u - K[0, 2]) / K[0, 0], (v - K[1, 2]) / K[1, 1]
    z = np.full((h, w), cam_h)
    for cx, cy, ch in cubes:
        zt = cam_h - ch
        bx, by = rx * zt, -ry * zt
        inside = (np.abs(bx - cx) <= S / 2) & (np.abs(by - cy) <= S / 2)
        z = np.where(inside, np.minimum(z, zt), z)
    if noise:
        z = z + rng.normal(0, noise, z.shape)
    return (z * 1000).astype(np.uint16)


def _T_base_opt(cam_h):
    T = np.eye(4)
    T[:3, :3] = np.diag([1.0, -1.0, -1.0])
    T[2, 3] = cam_h
    return T


def test_cube_height_single_and_stack():
    K = np.array([[570.0, 0, 320], [0, 570.0, 240], [0, 0, 1]])
    rng = np.random.default_rng(0)
    cam_h = 0.65
    depth = _render(cam_h, [(0.0, 0.0, 0.030), (0.08, 0.0, 0.060)], K, noise=0.002, rng=rng)
    assert dm.valid_fraction(depth) > 0.99
    pts = dm.transform(_T_base_opt(cam_h), dm.depth_to_points(depth, K, step=1))
    r1 = dm.cube_height(pts, 0.0, 0.0, 0.0, S)
    r2 = dm.cube_height(pts, 0.08, 0.0, 0.0, S)
    assert abs(r1['height'] - 0.030) < 0.002
    assert abs(r2['height'] - 0.060) < 0.002
    assert abs(r1['table_z']) < 0.002


def test_height_is_relative_to_local_table():
    """Un error de z de la calibración (mesa medida a +7 mm) no cambia el alto."""
    K = np.array([[570.0, 0, 320], [0, 570.0, 240], [0, 0, 1]])
    cam_h = 0.62
    depth = _render(cam_h, [(0.0, 0.0, 0.030)], K)
    T = _T_base_opt(cam_h)
    T[2, 3] += 0.007
    pts = dm.transform(T, dm.depth_to_points(depth, K, step=1))
    r = dm.cube_height(pts, 0.0, 0.0, 0.0, S)
    assert abs(r['height'] - 0.030) < 0.002 and abs(r['table_z'] - 0.007) < 0.002


def test_no_depth_returns_none():
    K = np.array([[570.0, 0, 320], [0, 570.0, 240], [0, 0, 1]])
    depth = np.zeros((480, 640), np.uint16)          # bajo el mínimo de la Astra: todo inválido
    assert dm.valid_fraction(depth) == 0.0
    assert dm.depth_to_points(depth, K).shape == (0, 3)
    assert dm.cube_height(np.zeros((0, 3)), 0, 0, 0, S) is None
