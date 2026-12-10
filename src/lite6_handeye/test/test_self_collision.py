import numpy as np

from lite6_handeye import cube_survey as cs
from lite6_handeye import self_collision as scm


def test_box_signed_distance():
    half = np.array([0.1, 0.05, 0.02])
    p = np.array([[0.0, 0.0, 0.0], [0.15, 0.0, 0.0], [0.0, 0.0, 0.025], [0.09, 0.0, 0.0]])
    d = scm.box_signed_distance(p, half)
    assert np.allclose(d, [-0.02, 0.05, 0.005, -0.01])


def test_sample_surface_density():
    tri = np.array([[[0, 0, 0], [0.1, 0, 0], [0, 0.1, 0]]], float)
    P = scm.sample_surface(tri, 0.01)
    assert len(P) >= 60 and np.all(P[:, 0] + P[:, 1] <= 0.1 + 1e-9)


def test_order_sweep_no_side_jump():
    pts = [np.array(p) for p in [(0.06, 0.27), (0.27, -0.01), (0.2, 0.2), (0.06, -0.29), (0.06, -0.22)]]
    order = cs.order_sweep(pts, [0.28, 0.0])
    ang = [np.arctan2(pts[i][1], pts[i][0]) for i in order]
    assert ang == sorted(ang) or ang == sorted(ang, reverse=True)
