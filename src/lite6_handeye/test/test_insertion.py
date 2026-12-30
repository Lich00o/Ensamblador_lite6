import cv2
import numpy as np
import pytest

from lite6_handeye import insertion as ins
from lite6_handeye import part_vision as pv
from lite6_handeye import piece_detector as det


def prism(poly, z0, z1):
    """Prisma recto de un polígono convexo."""
    p, n = np.array(poly, float), len(poly)
    lo, hi = np.c_[p, np.full(n, z0)], np.c_[p, np.full(n, z1)]
    t = [[f[0], f[i], f[i + 1]] for f in (lo, hi) for i in range(1, n - 1)]
    return t + [[lo[i], lo[(i + 1) % n], hi[(i + 1) % n]] for i in range(n)] + [[lo[i], hi[(i + 1) % n], hi[i]] for i in range(n)]


def box(x0, y0, x1, y1, z0, z1):
    return prism([(x0, y0), (x1, y0), (x1, y1), (x0, y1)], z0, z1)


def base():
    posts = [box(x, y, x + .015, y + .015, .005, .030) for x in (0, .035) for y in (0, .035)]
    return np.array(box(0, 0, .05, .05, 0, .005) + sum(posts, []))


def cross(gap=.0002, z=.005):
    a, b = .015 + gap, .035 - gap
    return np.array(box(a, .0002, b, .0498, z, z + .058) + box(.0002, a, .0498, b, z, z + .058))


def test_analyse():
    i = ins.analyse('cruz', cross(), 'base', base())
    assert i.base.name == 'base' and i.part.name == 'cruz'
    assert i.z_in == pytest.approx(.005) and i.z_on == pytest.approx(.030) and i.symmetry == pytest.approx(np.pi / 2)
    assert i.clearance == pytest.approx(.0002, abs=1.01e-4)
    assert ins.analyse('cruz', cross(.0006), 'base', base()).clearance > i.clearance + .0002
    tip = np.array(box(.0172, .0022, .0328, .0478, .005, .007) + box(.0022, .0172, .0478, .0328, .005, .007))   # punta 2 mm más angosta
    j = ins.analyse('cruz', np.concatenate([tip, cross(z=.007)]), 'base', base())
    assert j.capture > .0018 and j.clearance < .0004 and i.capture < .0004


def test_not_an_insertion():
    assert ins.analyse('a', box(0, 0, .03, .03, 0, .03), 'b', box(0, 0, .03, .03, .03, .06)) is None      # solo apoyado
    assert ins.analyse('a', box(0, 0, .03, .03, 0, .03), 'b', box(.0315, 0, .0615, .03, 0, .03)) is None  # al lado
    with pytest.raises(ValueError):
        ins.analyse('cruz', cross(-.001), 'base', base())                                                 # más ancha que el canal


def test_measure_height_and_pose():
    K, D = np.array([[1060., 0, 960], [0, 1060, 540], [0, 0, 1]]), np.zeros(5)
    T = np.eye(4)
    T[:3, :3] = np.diag([1, -1, -1])
    T[:3, 3] = [.26, .19, .30]
    part, _ = ins.shape('cruz', cross())
    true = (.2503, .2011, .20)
    for z in (.005, .030):
        img = np.full((1080, 1920, 3), 120, np.uint8)
        img[pv.silhouette(part, true, z, T, K, D, np.zeros(2), img.shape[:2]) > 0] = 30
        img = cv2.GaussianBlur(img, (3, 3), 0)
        r = pv.which_height(img, part, (.2525, .1995, .15), (.005, .030), T, K, D)
        f = r[0][1]
        assert f['z0'] == z and r[0][0] < .5 * r[1][0]
        assert np.hypot(f['x'] - true[0], f['y'] - true[1]) < 3e-4 and abs(f['yaw'] - true[2]) < np.radians(.4)
    assert det.project([[.26, .19, 0]], T, K, D)[0] == pytest.approx([960, 540], abs=1)
