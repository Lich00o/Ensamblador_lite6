import numpy as np

from lite6_handeye import cube_watch as cw

FP = [(0.15, 0.15), (0.35, 0.15), (0.35, 0.35), (0.15, 0.35)]


def test_merge_updates_moves_removes_and_keeps_outside():
    world = [{'x': 0.20, 'y': 0.20, 'color': 'rojo', 't': 0.0},      # se vuelve a ver un poco corrido
             {'x': 0.30, 'y': 0.30, 'color': 'verde', 't': 0.0},     # dentro de la vista y ya no está
             {'x': 0.50, 'y': 0.00, 'color': 'azul', 't': 0.0}]      # fuera de la vista: se conserva
    seen = [{'x': 0.205, 'y': 0.201, 'color': 'rojo'}, {'x': 0.25, 'y': 0.28, 'color': 'celeste'}]
    out = cw.merge(world, seen, FP, now=5.0)
    by = {c['color']: c for c in out}
    assert set(by) == {'rojo', 'celeste', 'azul'}
    assert by['rojo']['x'] == 0.205 and by['rojo']['t'] == 5.0
    assert by['celeste']['t'] == 5.0 and by['azul']['t'] == 0.0


def test_merge_keeps_cube_at_image_edge():
    world = [{'x': 0.345, 'y': 0.25, 'color': 'rojo', 't': 0.0}]     # en el borde (cortado): no se borra
    assert len(cw.merge(world, [], FP, now=1.0)) == 1


def test_still_and_looks_down():
    q = np.zeros(6)
    hist = [(t, q) for t in np.arange(0, 0.5, 0.05)]
    assert cw.is_still(hist, 0.5)
    hist2 = hist + [(0.5, q + 0.01)]
    assert not cw.is_still(hist2, 0.5)
    T = np.eye(4)
    T[:3, :3] = np.diag([1.0, -1.0, -1.0])
    assert cw.camera_looks_down(T)
    assert not cw.camera_looks_down(np.eye(4))


def test_seed_from_scan_keeps_cubes_outside_view():
    w = cw.CubeWatcher(np.eye(4))
    w.seed([{'x': 0.30, 'y': 0.20, 'color': 'rojo', 'reachable': True},
            {'x': 0.10, 'y': -0.30, 'color': None, 'color_guess': 'verde', 'reachable': True}], now=0.0)
    view = [(0.25, 0.15), (0.35, 0.15), (0.35, 0.25), (0.25, 0.25)]    # solo ve el rojo
    w.world = cw.merge(w.world, [], view, now=1.0)                       # y ya no está
    assert [(c['x'], c['y'], c['color']) for c in w.world] == [(0.10, -0.30, 'verde')]
