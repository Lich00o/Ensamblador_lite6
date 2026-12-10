"""Tests del inventario de cubos desde la vista aérea (cube_survey)."""
import pytest

from lite6_handeye import cube_survey as cs

S = 0.030
ZONE = (0.276, 0.276)


def _f(x, y, res=2.0, h=S):
    return {'x': x, 'y': y, 'yaw': 0.0, 'residual_px': res, 'height': h}


def test_hue_to_color_and_red_wraparound():
    assert cs.hue_to_color(2.0)[0] == 'rojo'
    assert cs.hue_to_color(178.0)[0] == 'rojo'
    assert cs.hue_to_color(116.0)[0] == 'azul'
    # medidos en el lab: verde H~79, celeste H~103-106
    assert cs.hue_to_color(79.0)[0] == 'verde'
    assert cs.hue_to_color(105.0)[0] == 'celeste'
    assert cs.hue_to_color(67.0)[0] == 'verde'      # cinta verde: mismo color, se descarta por forma/saturación
    assert cs.hue_to_color(None) == (None, float('inf'))
    assert cs.rgb_to_color((1.0, 0.0, 0.0)) == 'rojo'
    assert cs.rgb_to_color((0.0, 0.2, 1.0)) == 'azul'
    assert cs.rgb_to_color((0.8, 0.8, 0.8)) is None


def test_parse_piece_colors():
    assert cs.parse_piece_colors('cubo_izq:rojo, cubo_der:azul') == {'cubo_izq': 'rojo', 'cubo_der': 'azul'}
    assert cs.parse_piece_colors('') == {}
    assert cs.parse_piece_colors('cubo_sup:cian') == {'cubo_sup': 'celeste'}
    with pytest.raises(ValueError):
        cs.parse_piece_colors('cubo_izq=rojo')
    with pytest.raises(ValueError):
        cs.parse_piece_colors('cubo_izq:fucsia_neon')
    # el parámetro manda sobre el color del USD
    assert cs.want_color('cubo_izq', (0.0, 0.0, 1.0), {'cubo_izq': 'rojo'}) == 'rojo'
    assert cs.want_color('cubo_der', (0.0, 0.0, 1.0), {}) == 'azul'
    assert cs.want_color('cubo_sup', None, {}) is None


def test_inventory_confidence_exclusion_and_reach():
    found = [_f(0.25, 0.25), _f(0.30, 0.30, res=9.0), _f(0.32, 0.20), _f(0.30, -0.10), _f(0.40, 0.30)]
    hues = [1.0, 112.0, 40.0, 60.0, 60.0]   # rojo claro; azul con mala silueta; tono ambiguo; ...
    inv = cs.build_inventory(found, hues, S, reach_m=0.42, exclude_xy=[(0.30, -0.10)])
    assert len(inv) == 4                     # el que está sobre un destino del ensamble se excluye
    by = {(round(c['x'], 2), round(c['y'], 2)): c for c in inv}
    assert by[(0.25, 0.25)]['confident'] and by[(0.25, 0.25)]['color'] == 'rojo'
    assert not by[(0.30, 0.30)]['confident'] and by[(0.30, 0.30)]['color_guess'] == 'azul'
    assert not by[(0.32, 0.20)]['confident']                  # tono a 13 de amarillo y de verde
    assert not by[(0.40, 0.30)]['reachable']                  # 0.5 m del origen
    assert 'fuera de alcance' in cs.summary(inv)


def test_pick_candidate_prefers_identified_then_doubtful():
    inv = cs.build_inventory([_f(0.25, 0.25), _f(0.27, 0.27, res=9.0), _f(0.20, 0.33)],
                             [1.0, 112.0, 112.0], S, reach_m=0.42)
    assert cs.pick_candidate(inv, 'rojo', ZONE)['x'] == pytest.approx(0.25)
    assert cs.pick_candidate(inv, 'azul', ZONE)['x'] == pytest.approx(0.20)       # identificado azul
    # verde: ninguno identificado -> se visita el de color dudoso
    assert cs.pick_candidate(inv, 'verde', ZONE)['x'] == pytest.approx(0.27)
    # cualquiera: entre los identificados gana el aislado; el de (0.25, 0.25) tiene un vecino pegado
    assert cs.pick_candidate(inv, None, ZONE)['x'] == pytest.approx(0.20)


def test_confirm_size_and_color():
    assert cs.confirm('rojo', 3.0, 0.0305, S)[0]
    ok, why, seen = cs.confirm('rojo', 112.0, 0.030, S)
    assert not ok and seen == 'azul' and 'azul' in why
    assert not cs.confirm(None, 3.0, 0.045, S)[0]             # 1.5 aristas: no es un cubo de 30 mm
    assert cs.confirm(None, 3.0, 0.061, S)[0]                 # pila de 2
    assert not cs.confirm('rojo', None, 0.030, S)[0]


def test_acquire_flow_with_rejections():
    """Recorre el mismo flujo que el nodo: dudoso -> confirmación falla -> queda identificado y sirve luego."""
    inv = cs.build_inventory([_f(0.27, 0.27, res=9.0), _f(0.22, 0.30, res=9.0)], [112.0, 60.0], S, 0.42)
    truth = {0.27: 112.0, 0.22: 60.0}            # tono real visto de cerca
    c = cs.pick_candidate(inv, 'verde', ZONE)
    assert c['x'] == pytest.approx(0.27)         # el dudoso más cercano a recogida
    ok, _, seen = cs.confirm('verde', truth[round(c['x'], 2)], S, S)
    assert not ok
    cs.mark_rejected(c, seen)
    c2 = cs.pick_candidate(inv, 'verde', ZONE)
    assert c2['x'] == pytest.approx(0.22)
    assert cs.confirm('verde', truth[0.22], S, S)[0]
    inv.remove(c2)
    # el rechazado quedó identificado como azul y se elige directo para una pieza azul
    c3 = cs.pick_candidate(inv, 'azul', ZONE)
    assert c3 is c and c3['confident']
    # sin color visible de cerca -> se descarta
    cs.mark_rejected(c3, None)
    assert cs.pick_candidate(inv, None, ZONE) is None


def test_dedupe_keeps_best_residual():
    found = [_f(0.25, 0.25, res=4.0), _f(0.252, 0.251, res=2.0), _f(0.30, 0.30, res=3.0)]
    out = cs.dedupe(found, S)
    assert len(out) == 2
    assert min(o['residual_px'] for o in out if o['x'] < 0.27) == 2.0


def test_size_failure_does_not_loop():
    """Regresión 2026-12-09: falla por tamaño con el color pedido -> se reelegía para siempre."""
    inv = cs.build_inventory([_f(0.15, 0.25)], [79.0], S, 0.42)
    c = cs.pick_candidate(inv, 'verde', ZONE)
    ok, _, seen = cs.confirm('verde', 79.0, 0.0153, S)
    assert not ok and seen == 'verde'
    cs.mark_rejected(c, seen, 'verde')
    assert cs.pick_candidate(inv, 'verde', ZONE) is None


def test_confirm_without_size_check():
    ok, why, seen = cs.confirm('verde', 79.0, 0.0153, S, check_size=False)
    assert ok and seen == 'verde' and 'no se usa' in why


def test_max_visits():
    inv = cs.build_inventory([_f(0.15, 0.25, res=9.0)], [112.0], S, 0.42)
    c = inv[0]
    cs.mark_rejected(c, 'azul', 'rojo')
    assert not c['bad']
    cs.mark_rejected(c, 'azul', 'rojo')
    assert c['bad']


def _fe(x, y, edge, res=2.0):
    d = _f(x, y, res=res)
    d['edge_m'] = edge
    return d


def test_same_color_prefers_nominal_size():
    """Dos cubos verdes: gana el de arista más cercana a 30 mm aunque esté más lejos de recogida."""
    inv = cs.build_inventory([_fe(0.27, 0.27, 0.026), _fe(0.20, 0.33, 0.0305)], [79.0, 79.0], S, 0.42)
    c = cs.pick_candidate(inv, 'verde', ZONE, S)
    assert c['x'] == pytest.approx(0.20)
    assert 'mejor de 2' in c['why']


def test_same_color_tiebreak_residual_crowding_distance():
    # misma arista: gana el de menor residuo
    inv = cs.build_inventory([_fe(0.27, 0.27, 0.030, res=5.5), _fe(0.20, 0.33, 0.030, res=1.0)],
                             [79.0, 79.0], S, 0.42)
    assert cs.pick_candidate(inv, 'verde', ZONE, S)['x'] == pytest.approx(0.20)
    # todo igual salvo un vecino pegado (otro color a 5 mm de luz): gana el aislado
    inv = cs.build_inventory([_fe(0.27, 0.27, 0.030), _fe(0.29, 0.20, 0.030), _fe(0.305, 0.27, 0.030)],
                             [79.0, 79.0, 179.0], S, 0.42)
    assert cs.pick_candidate(inv, 'verde', ZONE, S)['x'] == pytest.approx(0.29)
    # un único candidato: sin detalle de comparación
    inv = cs.build_inventory([_fe(0.27, 0.27, 0.030)], [79.0], S, 0.42)
    assert cs.pick_candidate(inv, 'verde', ZONE, S)['why'] == ''


def test_confirm_edge_tolerance():
    assert cs.confirm('verde', 79.0, S, S, check_size=False, edge_near=0.0315)[0]
    ok, why, seen = cs.confirm('verde', 79.0, S, S, check_size=False, edge_near=0.026)
    assert not ok and 'arista' in why and seen == 'verde'


def test_edge_estimate_synthetic():
    """La arista estimada de un cubo de 26 mm visto con el modelo de 30 mm sale ~26 mm."""
    import numpy as np
    pytest.importorskip('cv2')
    from lite6_handeye import piece_detector as det
    K = np.array([[900.0, 0, 640], [0, 900.0, 360], [0, 0, 1]])
    D = np.zeros(5)
    T = np.eye(4)
    T[:3, :3] = np.diag([1.0, -1.0, -1.0])
    T[:3, 3] = [0.25, 0.20, 0.20]                 # cámara 20 cm sobre la mesa, algo corrida
    for edge in (0.026, 0.030, 0.034):
        pose = (0.27, 0.21, 0.3)
        sil = det.cube_silhouette(pose, edge, T, K, D, 0.0)
        est = det.edge_estimate(sil, pose, S, T, K, D, 0.0, S)
        assert abs(est - edge) < 0.0015, (edge, est)


def test_pick_area_greedy_cover_and_tour():
    r, a = [0.15, 0.42], [-90.0, 90.0]
    assert cs.in_pick_area(0.30, 0.0, r, a)
    assert not cs.in_pick_area(0.10, 0.0, r, a)     # demasiado cerca de la base
    assert not cs.in_pick_area(-0.30, 0.0, r, a)    # detrás del robot
    sq = lambda cx, cy, h: [(cx - h, cy - h), (cx + h, cy - h), (cx + h, cy + h), (cx - h, cy + h)]  # noqa: E731
    assert list(cs.points_in_poly([[0, 0], [0.2, 0]], sq(0, 0, 0.1))) == [True, False]
    S = cs.area_samples(r, a, 0.02)
    assert len(S) > 100 and all(cs.in_pick_area(x, y, r, a) for x, y in S)
    cands = cs.scan_candidates(r, a)
    polys = [sq(c[0], c[1], 0.12) for c in cands]   # huella de 24 cm
    chosen, cov = cs.greedy_cover(S, polys)
    assert cov.all() and len(chosen) <= 20       # con la huella real (≈0.5 x 0.3 m) salen 7
    order = cs.order_tour([cands[i] for i in chosen], [0.28, 0.0])
    assert sorted(order) == list(range(len(chosen)))


def test_inventory_excludes_assembly_box():
    found = [{'x': 0.30, 'y': -0.10, 'yaw': 0.0, 'residual_px': 2.0, 'height': 0.03},
             {'x': 0.20, 'y': 0.25, 'yaw': 0.0, 'residual_px': 2.0, 'height': 0.03}]
    inv = cs.build_inventory(found, [0.0, 0.0], 0.03, 0.42, exclude_box=(0.25, -0.15, 0.35, -0.05))
    assert [(c['x'], c['y']) for c in inv] == [(0.20, 0.25)]


def test_dedupe_custom_key():
    a = {'x': 0.2, 'y': 0.2, 'residual_px': 1.0, 'rank': 9.0}
    b = {'x': 0.201, 'y': 0.2, 'residual_px': 3.0, 'rank': 4.0}
    assert cs.dedupe([a, b], 0.03, key='rank') == [b]
    assert cs.dedupe([a, b], 0.03) == [a]
