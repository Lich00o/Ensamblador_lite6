from types import SimpleNamespace

import numpy as np
import pytest

from lite6_handeye import link_clearance as lc

NAMES = ['link_base', 'link1', 'link2', 'link3', 'link4', 'link5', 'link6']


def arm(tool='<collision><geometry><box size="0.02 0.02 0.02"/></geometry></collision>'):
    """Cadena de cajas de 20 mm cada 0.1 m, que gira en z."""
    box = '<collision><geometry><box size="0.02 0.02 0.02"/></geometry></collision>'
    x = ''.join(f'<link name="{n}">{box}</link>' for n in NAMES) + f'<link name="camara">{tool}</link>'
    x += ''.join(f'<joint name="joint{i}" type="revolute"><parent link="{a}"/><child link="{b}"/><origin xyz="0.1 0 0"/>'
                 '<axis xyz="0 0 1"/></joint>' for i, (a, b) in enumerate(zip(NAMES, NAMES[1:]), 1))
    return f'<robot>{x}<joint name="fijo" type="fixed"><parent link="link6"/><child link="camara"/><origin xyz="0.1 0 0"/></joint></robot>'


def test_distances_straight_and_folded():
    L = lc.Links(arm())
    d = L.distances(np.zeros(6))
    assert d[('link_base', 'link2')] == pytest.approx(0.18, abs=1e-3)
    assert d[('link5', lc.TOOL)] == pytest.approx(0.18, abs=1e-3)
    assert L.margin(np.zeros(6))[0] > 0
    q = np.radians([0, 90, 90, 90, 0, 0])                     # el brazo vuelve sobre sí mismo
    m, pair = L.margin(q)
    full = L.distances(q)
    assert m < 0 and m == pytest.approx(min(full[p] - n for p, n in L.need.items() if n is not None))
    assert full[pair] - L.need[pair] == pytest.approx(m)
    assert L.path_margin(np.zeros(6), q)[0] <= m


def test_urdf_without_tool_is_rejected():
    with pytest.raises(ValueError):
        lc.Links(arm(tool=''))


def test_moves_away():
    assert lc.moves_away([-0.03, -0.02, 0.01, 0.005])
    assert lc.moves_away([-0.03, -0.032, -0.01, 0.0])
    assert not lc.moves_away([-0.01 - 0.002 * i for i in range(5)] + [0.01])     # pérdida lenta, 2 mm por punto
    assert not lc.moves_away([0.01, 0.0, -0.002, -0.004, 0.01])


def test_executor_margin_uses_every_leg():
    from lite6_handeye.assembly_executor_node import link_margin
    assert link_margin(SimpleNamespace(), 1, 2)[0] == np.inf                    # sin el modelo no cambia nada
    links = SimpleNamespace(path_margin=lambda a, b: (-0.01 if b == 3 else 0.02, ('a', 'b')))
    assert link_margin(SimpleNamespace(links=links), 1, 2)[0] == 0.02
    assert link_margin(SimpleNamespace(links=links), 1, 2, 3, 4)[0] == -0.01


def test_near_view_found_from_the_far_side():
    """2026-12-29: tras el barrido del otro lado, la IK no convergía en los giros sin choque y el armado abortaba."""
    from lite6_handeye import assembly_executor_node as ae
    from lite6_handeye import pick_place as pp
    from lite6_handeye import transforms as tr
    X = tr.make_T(np.diag([-1.0, -1.0, 1.0]), [0.0598, -0.0687, 0.0385])
    rest, scan = np.radians([16, -6, 53, 0, 59, 106]), np.array([-1.5927, 0.3488, 1.7793, 0.0, 1.4305, 1.7673])
    for off in (-90.0, 180.0):
        par = {'view_yaw_offsets_deg': [off]}
        node = SimpleNamespace(P=par.get, X=X, table_z=0.0, q_view=rest, sc=None)
        q, ok = ae.AssemblyExecutorNode.view_q_from(node, np.array([0.071, 0.305]), 0.18, scan)
        assert ok and pp.within_limits(q)
