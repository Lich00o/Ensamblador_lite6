"""Partes del backend de Genesis que no necesitan Genesis, GPU ni ROS."""
import os
import xml.etree.ElementTree as ET

import numpy as np
import pytest

from lite6_handeye import genesis_scene as gs
from lite6_handeye import sim_camera
from lite6_handeye.joint_trajectory import JointTrajectoryTracker

WORLDS = os.path.join(os.path.dirname(__file__), '..', 'sim', 'worlds')


def _numeric_rate(tr, t, h=1e-5):
    return (tr.sample(t + h)[0] - tr.sample(t - h)[0]) / (2 * h)


@pytest.mark.parametrize('order', [1, 3, 5])
def test_trajectory_passes_through_points(order):
    rng = np.random.default_rng(order)
    t, q = np.array([0.5, 1.2, 2.0]), rng.normal(size=(3, 6))
    v = rng.normal(size=(3, 6)) if order >= 3 else None
    a = rng.normal(size=(3, 6)) if order == 5 else None
    tr = JointTrajectoryTracker(t, q, v, a, q0=np.zeros(6))
    assert np.allclose(tr.sample(0.0)[0], 0.0)
    for i in range(3):
        assert np.allclose(tr.sample(t[i] - 1e-9)[0], q[i], atol=1e-6)
    if order >= 3:
        assert np.allclose(tr.sample(t[1])[1], v[1]) and np.allclose(tr.sample(t[1] - 1e-9)[1], v[1], atol=1e-5)
    for s in (0.2, 0.9, 1.7):
        assert np.allclose(tr.sample(s)[1], _numeric_rate(tr, s), atol=1e-4)
    q_end, v_end = tr.sample(5.0)
    assert np.allclose(q_end, q[-1]) and np.allclose(v_end, 0.0)


def test_trajectory_stops_despite_rounding():
    tr = JointTrajectoryTracker([2.0], np.ones((1, 6)), q0=np.zeros(6))
    q, qd = tr.sample(2.0 - 1e-13)
    assert np.array_equal(q, np.ones(6)) and np.array_equal(qd, np.zeros(6))


@pytest.mark.parametrize('times', [[], [1.0, 1.0], [2.0, 1.0], [-1.0, 1.0]])
def test_trajectory_rejects_bad_times(times):
    with pytest.raises(ValueError):
        JointTrajectoryTracker(times, np.zeros((len(times), 6)), q0=np.zeros(6))


def test_pick_place_world_matches_sdf():
    w = gs.load_world(os.path.join(WORLDS, 'pick_place.sdf'))
    assert not w.skipped
    table = next(s for s in w.shapes if s.size == (0.8, 0.8, 0.05))
    assert table.collision and table.visual and table.mu == 0.6
    assert np.isclose(table.T[2, 3] + 0.025, 0.0)
    board = next(s for s in w.shapes if s.kind == 'board')
    assert np.allclose(board.T[:3, 3], (0.296, -0.004, 0.0005)) and os.path.exists(board.texture)
    assert np.isclose(np.arctan2(board.T[1, 0], board.T[0, 0]), 0.0122)
    w = gs.load_world(os.path.join(WORLDS, 'pick_place.sdf'), omit=())
    tapes = [s for s in w.shapes if s.kind == 'box' and not s.collision]
    assert len(tapes) == 8
    assert np.allclose(np.mean([s.T[:2, 3] for s in tapes[:4]], axis=0), (0.27, 0.2375))
    assert np.allclose(np.mean([s.T[:2, 3] for s in tapes[4:]], axis=0), (0.265, -0.23))
    cube = w.pieces['cube_1']
    assert cube.size == (0.03,) * 3 and cube.mass == 0.025 and cube.mu == 0.6


def test_handeye_world_skips_person():
    w = gs.load_world(os.path.join(WORLDS, 'handeye_table.sdf'))
    assert w.skipped == ['person_target'] and any(s.kind == 'board' for s in w.shapes) and not w.pieces


def test_select_pieces():
    w = gs.load_world(os.path.join(WORLDS, 'pick_place.sdf'))
    p = gs.select_pieces(w, ['cube_1', 'cube_2', 'otro'], {'cube_1': 'azul'},
                         gs.parse_piece_poses('otro:0.2,-0.2; cube_2:0.1,0.2,0.5'))
    assert p['cube_1'].color == gs.COLORS['azul'] and np.allclose(p['cube_1'].T, w.pieces['cube_1'].T)
    assert np.allclose(p['cube_2'].T[:3, 3], (0.1, 0.2, 0.015)) and np.allclose(p['otro'].T[:3, 3], (0.2, -0.2, 0.015))
    assert w.pieces['cube_1'].color != gs.COLORS['azul']
    with pytest.raises(ValueError):
        gs.select_pieces(w, ['desconocida'])
    with pytest.raises(ValueError):
        gs.select_pieces(w, ['cube_1'], poses={'cube_2': (0, 0, 0)})
    with pytest.raises(ValueError):
        gs.parse_piece_poses('cube_2')


def test_camera_model():
    a = sim_camera.ASTRA_PRO_PLUS
    K = gs.camera_K(a['width'], a['height'], a['hfov'])
    assert K[0, 0] == K[1, 1] and np.isclose(2 * np.degrees(np.arctan(640 / K[0, 0])), 66.1)
    f_v = a['height'] / 2 / np.tan(np.radians(gs.vertical_fov_deg(a['width'], a['height'], a['hfov']) / 2))
    assert np.isclose(f_v, K[0, 0])


def test_cloud_is_in_camera_link_convention():
    K = gs.camera_K(5, 3, np.pi / 2)
    depth = np.full((3, 5), 1.0, np.float32)
    depth[0, 0], depth[2, 4] = 0.3, 9.0                 # fuera de rango
    c = gs.depth_to_cloud(depth, K, 0.6, 3.0)
    assert np.all(np.isinf(c[0, 0])) and np.all(np.isinf(c[2, 4]))
    assert np.allclose(c[1, 2], (1.0, 0.0, 0.0))
    # lo mismo que pasar del óptico al link con el TF estático de la cámara
    optical = np.array([(3 - K[0, 2]) / K[0, 0], (0 - K[1, 2]) / K[1, 1], 1.0, 1.0])
    assert np.allclose(c[0, 3], (sim_camera.T_LINK_OPTICAL @ optical)[:3], atol=1e-6)


def test_urdf_for_genesis():
    desc = ('<robot name="r"><link name="a"><visual><geometry><mesh filename="package://pkg/m/a.stl"/></geometry>'
            '</visual><collision><geometry><mesh filename="file:///x/b.stl"/></geometry></collision></link>'
            '<gazebo/><ros2_control/><transmission/></robot>')
    root = ET.fromstring(gs.urdf_for_genesis(desc, lambda pkg: f'/share/{pkg}'))
    assert [m.get('filename') for m in root.iter('mesh')] == ['/share/pkg/m/a.stl', '/x/b.stl']
    assert [e.tag for e in root] == ['link']


def test_los_marcos_de_zona_no_se_cargan():
    path = os.path.join(WORLDS, 'pick_place.sdf')
    con, sin = gs.load_world(path, omit=()), gs.load_world(path)
    assert len(con.shapes) - len(sin.shapes) == 8              # dos marcos de 4 tiras
    assert not any(s.color[1] > 1.5 * s.color[0] for s in sin.shapes)     # nada verde fuera de los cubos
    assert set(con.pieces) == set(sin.pieces)
