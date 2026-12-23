"""Planificación de pick & place con ventosa vertical (sin ROS, para poder testear).

Convenciones: todo en link_base (= marco de la mesa por ahora). La ventosa trabaja vertical (eje z
de la herramienta hacia abajo); `yaw` es el giro de la herramienta alrededor de la vertical.
La punta de la ventosa (TCP) está a `tcp_offset` de link_eef sobre su eje z.
"""

from __future__ import annotations

import numpy as np

from lite6_handeye.person_tracker import lite6_fk, lite6_ik_6dof

# Límites articulares del Lite 6 (xarm_description/urdf/lite6/lite6.ros2_control.xacro), rad
JOINT_LIMITS = np.array([[-2 * np.pi, 2 * np.pi], [-2.61799, 2.61799], [-0.061087, 5.235988],
                         [-2 * np.pi, 2 * np.pi], [-2.1642, 2.1642], [-2 * np.pi, 2 * np.pi]])


class PlanError(RuntimeError):
    pass


def topdown_tcp(xyz, yaw):
    """Pose de la punta con la herramienta vertical hacia abajo y girada `yaw` (rad)."""
    c, s = np.cos(yaw), np.sin(yaw)
    T = np.eye(4)
    T[:3, :3] = np.array([[c, s, 0.0], [s, -c, 0.0], [0.0, 0.0, -1.0]])
    T[:3, 3] = xyz
    return T


def tcp_to_eef(T_tcp, tcp_offset):
    T_eef_tcp = np.eye(4)
    T_eef_tcp[2, 3] = tcp_offset
    return T_tcp @ np.linalg.inv(T_eef_tcp)


def tcp_xyz(q, tcp_offset):
    return (lite6_fk(q) @ np.array([0.0, 0.0, tcp_offset, 1.0]))[:3]


def within_limits(q, margin=0.02):
    return bool(np.all(q >= JOINT_LIMITS[:, 0] + margin) and np.all(q <= JOINT_LIMITS[:, 1] - margin))


# Rango práctico de las articulaciones que giran sin tope mecánico cercano (J1, J4, J6): con la cámara y la
# manguera de la ventosa en la muñeca, J6 a ~±360° enrolla los cables y el robot corta con C31 (visto
# 2026-12-10: la IK pidió J6 ~350° desde 93° y se trabó a 217°). La IK puede devolver cualquier
# equivalente ±360°: se elige el más cercano a la semilla dentro de este rango.
UNWIND_LIMITS = {0: np.radians(178.0), 3: np.radians(178.0), 5: np.radians(200.0)}


def unwind(q, seed):
    """Equivalente ±360° de J1/J4/J6 más cercano a la semilla dentro de UNWIND_LIMITS."""
    q = np.array(q, float)
    seed = np.asarray(seed, float)
    for j, lim in UNWIND_LIMITS.items():
        cands = [q[j] + k * 2 * np.pi for k in (-2, -1, 0, 1, 2)]
        ok = [c for c in cands if abs(c) <= lim]
        if ok:
            q[j] = min(ok, key=lambda c: abs(c - seed[j]))
    return q


def solve(xyz, yaw, seed, tcp_offset):
    """IK de la punta vertical en xyz; PlanError si no converge o viola límites."""
    q, ok = lite6_ik_6dof(tcp_to_eef(topdown_tcp(xyz, yaw), tcp_offset), np.asarray(seed, float))
    if not ok:
        raise PlanError(f'IK sin solución en {np.round(xyz, 4)} yaw {np.degrees(yaw):.0f}°')
    q = unwind(q, seed)
    if not within_limits(q):
        raise PlanError(f'IK fuera de límites articulares en {np.round(xyz, 4)}: {np.round(np.degrees(q), 1)}°')
    return q


def line(a, b, yaw, seed, tcp_offset, step=0.005, max_jump=np.radians(10.0)):
    """Recta de la punta a -> b con IK cada `step` m. Rechaza saltos articulares > max_jump entre
    puntos (cambio de rama de la muñeca: la recta dejaría de ser recta)."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    n = max(1, int(np.ceil(np.linalg.norm(b - a) / step)))
    qs, q = [], np.asarray(seed, float)
    for s in np.linspace(0.0, 1.0, n + 1)[1:]:
        qn = solve(a + s * (b - a), yaw, q, tcp_offset)
        if np.max(np.abs(qn - q)) > max_jump:
            raise PlanError(f'salto articular de {np.degrees(np.max(np.abs(qn - q))):.0f}° en la recta '
                            f'{np.round(a, 3)} -> {np.round(b, 3)}')
        qs.append(qn)
        q = qn
    return qs


def min_tcp_height(q0, q1, tcp_offset, samples=25):
    """Altura mínima de la punta a lo largo de la interpolación articular q0 -> q1."""
    return min(tcp_xyz(q0 + s * (q1 - q0), tcp_offset)[2] for s in np.linspace(0.0, 1.0, samples))


def yaw_from_quat(x, y, z, w):
    return float(np.arctan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z)))


def wrap(a):
    return float((a + np.pi) % (2 * np.pi) - np.pi)


def place_yaw(piece_yaw, tool_yaw_pick, target_piece_yaw, ref_yaw, symmetry=np.pi / 2):
    """Yaw de la herramienta al soltar para que la pieza quede en target_piece_yaw (módulo su simetría:
    90° para un cubo), eligiendo de las equivalentes la más cercana a ref_yaw (muñeca natural)."""
    rel = piece_yaw - tool_yaw_pick                    # la pieza gira solidaria con la herramienta
    base = target_piece_yaw - rel
    k = np.round((ref_yaw - base) / symmetry)
    return wrap(base + k * symmetry)


def yaw_error(a, b, symmetry=np.pi / 2):
    """|a - b| módulo la simetría de la pieza, en rad."""
    d = (a - b) % symmetry
    return float(min(d, symmetry - d))


def stack_slot(center_xy, level, size, table_z=0.0):
    """Centro de la pieza `level` (0 = sobre la mesa) de una torre en center_xy."""
    return np.array([center_xy[0], center_xy[1], table_z + size * (level + 0.5)])


def row_slots(center_xy, n, size, table_z=0.0, gap=0.010, axis=1):
    """n posiciones en fila (por defecto a lo largo de Y) centradas en center_xy, separadas gap."""
    pitch = size + gap
    offs = (np.arange(n) - (n - 1) / 2.0) * pitch
    out = []
    for o in offs:
        c = [center_xy[0], center_xy[1]]
        c[axis] += o
        out.append(np.array([c[0], c[1], table_z + size / 2.0]))
    return out


# caja de la cámara en link_eef (centro, tamaño); None = la de la Orbbec (sim_camera.CAMERA_BOX_*).
# El ejecutor la fija con la de la ZED (camera_box_center / camera_box_size).
CAMERA_BOX = None


def tool_points(tcp_offset):
    """Puntos de la herramienta en link_eef (homogéneos): vértices de la caja de la cámara (CAD del
    soporte), el borde del cuerpo de la ventosa y su punta."""
    from lite6_handeye.sim_camera import CAMERA_BOX_CENTER, CAMERA_BOX_SIZE
    from lite6_handeye.sim_vacuum import COLLISION_LEN_M, DISC_M, GRIPPER_RADIUS_M
    bc, bs = CAMERA_BOX if CAMERA_BOX is not None else (CAMERA_BOX_CENTER, CAMERA_BOX_SIZE)
    c, s = np.array(bc), np.array(bs) / 2.0
    pts = [c + s * np.array([sx, sy, sz]) for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)]
    zb = DISC_M + COLLISION_LEN_M
    pts += [[GRIPPER_RADIUS_M * np.cos(a), GRIPPER_RADIUS_M * np.sin(a), zb]
            for a in np.linspace(0, 2 * np.pi, 8, endpoint=False)]
    pts.append([0.0, 0.0, tcp_offset])
    return np.c_[np.array(pts), np.ones(len(pts))]


def lowest_tool_point(q, tcp_offset):
    """(z mínima, índice del punto): 0-7 cámara, 8-15 borde de la ventosa, 16 punta."""
    z = (lite6_fk(q) @ tool_points(tcp_offset).T)[2]
    i = int(np.argmin(z))
    return float(z[i]), i


def min_tool_height(q0, q1, tcp_offset, samples=25):
    """Altura mínima de cualquier punto de la herramienta en la interpolación articular q0 -> q1."""
    return min(lowest_tool_point(q0 + s * (q1 - q0), tcp_offset)[0] for s in np.linspace(0.0, 1.0, samples))
