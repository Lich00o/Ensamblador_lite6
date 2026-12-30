from lite6_handeye.robot_health import problem


def test_problem():
    assert problem(2, 1, 0) is None and problem(1, 1, 0) is None      # quieto y en movimiento
    assert 'C11' in problem(5, 0, 11) and 'J1' in problem(5, 0, 11) and 'parada de emergencia' in problem(5, 0, 11)
    assert 'C99' in problem(4, 1, 99)
    assert 'detenido' in problem(4, 1, 0)
    assert 'modo 0' in problem(2, 0, 0)                                # tras moverlo desde UFactory Studio
