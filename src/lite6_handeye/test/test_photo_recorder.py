import glob
import json

import numpy as np
import pytest

from lite6_handeye import photo_recorder as pr


def args():
    rng = np.random.default_rng(0)
    return rng.integers(0, 255, (54, 96, 3), dtype=np.uint8), np.arange(6) / 10, np.eye(4), np.eye(3), np.zeros(5)


def test_round_trip(tmp_path):
    bgr, q, T, K, D = args()
    depth = np.full((54, 96), 0.38512, np.float32)
    depth[0, 0], depth[0, 1], depth[0, 2] = np.nan, np.inf, 9.0            # 9 m no cabe: sin dato
    r = pr.PhotoRecorder(str(tmp_path / 'datos'), min_free=0)
    r.save('mesa', bgr, q, T, K, D, depth, [{'x': np.float32(0.1), 'closeup': bgr}], tonos=['rojo'], destino=np.array([1.0, 2.0]))
    r.save('cerca', bgr, q, T, K, D)
    before = bgr.copy()
    bgr[:] = 0                                                             # quien llama puede dibujar después
    r.q.join()
    a, b = sorted(glob.glob(str(tmp_path / 'datos/*.json')))
    img, d, m = pr.load(a)
    assert (img == before).all() and np.isnan(d[0, :3]).all() and np.nanmax(abs(d - 0.38512)) < 1e-4
    assert m['tipo'] == 'mesa' and m['cubos'] == [{'x': pytest.approx(0.1)}] and m['destino'] == [1, 2] and len(m['q_rad']) == 6
    assert pr.load(b)[1] is None and (r.saved, r.lost) == (2, 0)


def test_failures_never_reach_the_caller(tmp_path):
    said = []
    (tmp_path / 'archivo').write_text('')
    r = pr.PhotoRecorder(str(tmp_path / 'archivo/datos'), log=said.append, min_free=0)
    for _ in range(3):
        r.save('mesa', *args())
    r.save('mesa', None, *args()[1:])
    r.q.join()
    assert r.saved == 0 and r.lost == 4 and len(said) == 1                 # avisa una sola vez
    full = pr.PhotoRecorder(str(tmp_path / 'lleno'), log=said.append, min_free=1e30)
    full.save('mesa', *args())
    full.q.join()
    assert full.lost == 1 and not glob.glob(str(tmp_path / 'lleno/*.json'))


def test_metadata_is_plain_json(tmp_path):
    r = pr.PhotoRecorder(str(tmp_path), min_free=0)
    r.save('cerca', *args(), cubes=[{'yaw': np.float64(0.2), 'ok': np.bool_(True), 'silueta': np.ones((2, 2))}])
    r.q.join()
    m = json.load(open(glob.glob(str(tmp_path / '*.json'))[0]))
    assert m['cubos'][0] == {'yaw': 0.2, 'ok': True, 'silueta': [[1, 1], [1, 1]]}
