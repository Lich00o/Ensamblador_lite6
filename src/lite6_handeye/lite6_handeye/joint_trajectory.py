"""Interpolación de trayectorias articulares como el joint_trajectory_controller de ros2_control (sin ROS).

Entre puntos: lineal si solo hay posiciones, cúbica si hay velocidades y quíntica si además hay
aceleraciones. El primer tramo parte del estado comandado al recibir la trayectoria.
"""

from __future__ import annotations

import numpy as np


def _segment(T, s, a, b):
    """Estado (q, qd) a `s` segundos del inicio de un tramo de duración T entre los estados a y b.
    a, b: (q, qd | None, qdd | None)."""
    (q0, v0, a0), (q1, v1, a1) = a, b
    if v0 is None or v1 is None:
        v = (q1 - q0) / T
        return q0 + v * s, v
    if a0 is None or a1 is None:
        d = q1 - q0
        c2 = (3 * d - (2 * v0 + v1) * T) / T ** 2
        c3 = (-2 * d + (v0 + v1) * T) / T ** 3
        return q0 + v0 * s + c2 * s ** 2 + c3 * s ** 3, v0 + 2 * c2 * s + 3 * c3 * s ** 2
    d = q1 - q0
    c3 = (20 * d - (8 * v1 + 12 * v0) * T - (3 * a0 - a1) * T ** 2) / (2 * T ** 3)
    c4 = (-30 * d + (14 * v1 + 16 * v0) * T + (3 * a0 - 2 * a1) * T ** 2) / (2 * T ** 4)
    c5 = (12 * d - 6 * (v1 + v0) * T + (a1 - a0) * T ** 2) / (2 * T ** 5)
    q = q0 + v0 * s + a0 / 2 * s ** 2 + c3 * s ** 3 + c4 * s ** 4 + c5 * s ** 5
    qd = v0 + a0 * s + 3 * c3 * s ** 2 + 4 * c4 * s ** 3 + 5 * c5 * s ** 4
    return q, qd


class JointTrajectoryTracker:
    """times: segundos desde el inicio (crecientes). positions (n, dof); velocities/accelerations: igual o None.
    q0, qd0: estado comandado en t = 0."""

    def __init__(self, times, positions, velocities=None, accelerations=None, *, q0, qd0=None):
        self.times = np.asarray(times, float)
        q = np.asarray(positions, float)
        if self.times.ndim != 1 or len(self.times) == 0 or len(q) != len(self.times):
            raise ValueError('trayectoria sin puntos o con distinta cantidad de tiempos y posiciones')
        if self.times[0] < 0 or np.any(np.diff(self.times) <= 0):
            raise ValueError('time_from_start debe ser creciente')
        if not np.all(np.isfinite(q)):
            raise ValueError('posiciones no finitas')
        dof = q.shape[1]
        v = None if velocities is None else np.asarray(velocities, float).reshape(-1, dof)
        a = None if v is None or accelerations is None else np.asarray(accelerations, float).reshape(-1, dof)
        zero = np.zeros(dof)
        self.start = (np.asarray(q0, float), None if v is None else (zero if qd0 is None else np.asarray(qd0, float)),
                      None if a is None else zero)
        self.states = [(q[i], None if v is None else v[i], None if a is None else a[i]) for i in range(len(q))]

    @property
    def duration(self):
        return float(self.times[-1])

    @property
    def goal(self):
        return self.states[-1][0]

    def sample(self, t):
        """(q, qd) en el instante t; después del último punto lo mantiene con velocidad 0."""
        if t >= self.duration - 1e-9:            # tiempos sumados paso a paso: tolera el redondeo
            return self.goal.copy(), np.zeros_like(self.goal)
        t = max(float(t), 0.0)
        i = int(np.searchsorted(self.times, t, side='right'))
        t0, a = (0.0, self.start) if i == 0 else (self.times[i - 1], self.states[i - 1])
        return _segment(self.times[i] - t0, t - t0, a, self.states[i])
