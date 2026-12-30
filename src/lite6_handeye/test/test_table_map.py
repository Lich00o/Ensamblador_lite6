import numpy as np

from lite6_handeye import table_map as tm

K = np.array([[1060.0, 0, 960], [0, 1060.0, 540], [0, 0, 1]])
T = np.eye(4)
T[:3, :3] = np.diag([1.0, -1.0, -1.0])
T[:3, 3] = [0.28, 0.0, 0.40]


def photo(things=(), hole=None):
    """things: [(x, y, medio lado, alto)] vistos desde arriba. hole: igual, sin dato de profundidad."""
    d = np.full((1080, 1920), 0.40, np.float32)
    v, u = np.mgrid[0:1080, 0:1920]
    for x, y, half, h in [*things, *([(*hole, np.nan)] if hole else [])]:
        z = 0.40 - (0 if np.isnan(h) else h)
        px, py = T[0, 3] + (u - 960) / 1060 * z, -(v - 540) / 1060 * z
        d[(abs(px - x) < half) & (abs(py - y) < half)] = np.nan if np.isnan(h) else z
    return None, d, T, K, np.zeros(5)


def spots(p, avoid=(), box=None):
    return tm.spots(tm.free_map([p]), avoid, (0.28, 0.05), [0.15, 0.42], [-90, 90], box)


def at(free, x, y):
    return free[int((y + tm.HALF) / tm.CELL), int((x + tm.HALF) / tm.CELL)]


def test_objects_and_unseen_table_are_not_free():
    free = tm.free_map([photo([(0.30, 0.05, 0.02, 0.045)], hole=(0.20, -0.08, 0.03))])
    assert at(free, 0.28, -0.03)
    assert not at(free, 0.30, 0.05)                 # un objeto cualquiera, aunque no sea un cubo
    assert not at(free, 0.20, -0.08)                # sin medida
    assert not at(free, -0.30, 0.0)                 # fuera de la foto


def test_spots_keep_their_distance():
    box = (0.32, -0.12, 0.38, -0.06)
    got = spots(photo([(0.30, 0.05, 0.02, 0.045)]), avoid=[(0.24, 0.0)], box=box)
    assert got
    for x, y in got:
        assert np.hypot(max(abs(x - 0.30) - 0.02, 0), max(abs(y - 0.05) - 0.02, 0)) > 0.038      # al borde del objeto
        assert np.hypot(x - 0.24, y) >= 0.06
        assert not (box[0] - 0.045 < x < box[2] + 0.045 and box[1] - 0.045 < y < box[3] + 0.045)
        assert 0.18 <= np.hypot(x, y) <= 0.39
    d = [np.hypot(x - 0.28, y - 0.05) for x, y in got]
    assert d == sorted(d)


def test_full_table_has_no_spot():
    assert spots(photo([(x, y, 0.015, 0.03) for x in np.arange(0.1, 0.5, 0.06) for y in np.arange(-0.24, 0.25, 0.06)])) == []
