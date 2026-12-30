"""Simulador cinemático del ensamble en el Lite 6 (sin ROS ni Gazebo).

Construye la trayectoria articular completa (pick en zona de recogida -> transporte -> place en zona de
ensamble) usando la FK/IK real de `lite6_handeye.person_tracker` y `pick_place`, generando cuadros con:
- posiciones 3D de todos los eslabones del brazo Lite 6 + punta de ventosa (TCP);
- estado del vacío (ON/OFF);
- objeto actualmente en trabajo, fase legible y poses en tiempo real de todas las piezas.
"""
from __future__ import annotations

import numpy as np
from scipy.spatial.transform import Rotation

from lite6_handeye import assembly_exec as aex
from lite6_handeye import pick_place as pp
from lite6_handeye.person_tracker import LITE6_JOINTS

PALETTE = [
    (0.86, 0.24, 0.22),  # rojo
    (0.18, 0.68, 0.90),  # celeste
    (0.18, 0.72, 0.34),  # verde
    (0.95, 0.62, 0.14),  # naranja
    (0.62, 0.36, 0.88),  # violeta
    (0.90, 0.80, 0.18),  # amarillo
]


def lite6_link_points(q, tcp_offset: float = 0.071) -> list[list[float]]:
    """Posiciones 3D (m) de la base, cada articulación J1..J6 y la punta de la ventosa (TCP)."""
    q = np.asarray(q, dtype=float).ravel()
    T = np.eye(4)
    pts = [[0.0, 0.0, 0.0]]
    for (xyz, rpy), qi in zip(LITE6_JOINTS, q):
        R0 = Rotation.from_euler('xyz', rpy).as_matrix()
        Rz = Rotation.from_rotvec([0.0, 0.0, float(qi)]).as_matrix()
        Ti = np.eye(4)
        Ti[:3, :3] = R0 @ Rz
        Ti[:3, 3] = xyz
        T = T @ Ti
        pts.append([round(float(v), 5) for v in T[:3, 3]])
    tcp = (T @ np.array([0.0, 0.0, tcp_offset, 1.0]))[:3]
    pts.append([round(float(v), 5) for v in tcp])
    return pts


def _interp_q(q0: np.ndarray, q1: np.ndarray, n: int) -> list[np.ndarray]:
    if n <= 1:
        return [q1.copy()]
    return [q0 + s * (q1 - q0) for s in np.linspace(0.0, 1.0, n + 1)[1:]]


def simulate_assembly(
    usd_path: str,
    origin_xy: tuple[float, float] = (0.30, -0.10),
    origin_yaw_deg: float = 0.0,
    pickup_xy: tuple[float, float] = (0.24, 0.22),
    table_z: float = 0.0,
    tcp_offset: float = 0.071,
    clearance_m: float = 0.06,
) -> dict:
    """Simula el ensamble completo y devuelve un diccionario serializable a JSON para la interfaz web."""
    steps, warns = aex.build_steps(
        usd_path,
        origin_xy=origin_xy,
        table_z=table_z,
        origin_yaw=np.radians(origin_yaw_deg),
        clearance_m=clearance_m,
    )
    aex.verify_kinematics(steps, tcp_offset=tcp_offset)

    # Ubicar las piezas inicialmente en una fila ordenada dentro de la zona de recogida
    n_parts = len(steps)
    pickup_slots = pp.row_slots(pickup_xy, n_parts, size=0.030, table_z=table_z, gap=0.014, axis=0)
    parts_meta = []
    part_state = []
    for i, st in enumerate(steps):
        col = st.color if st.color is not None else PALETTE[i % len(PALETTE)]
        slot = pickup_slots[i]
        # Centro inicial del cubo en recogida (z = table_z + dz/2)
        dz = float(st.size_xyz[2])
        init_center = [float(slot[0]), float(slot[1]), float(table_z + dz / 2.0)]
        target_center = [float(st.target_xy[0]), float(st.target_xy[1]), float(st.target_top_z - dz / 2.0)]
        parts_meta.append({
            'index': i,
            'name': st.name,
            'color': [round(float(c), 3) for c in col],
            'size': [round(float(v), 4) for v in st.size_xyz],
            'init_center': [round(v, 5) for v in init_center],
            'target_center': [round(v, 5) for v in target_center],
            'target_top_z': round(float(st.target_top_z), 5),
            'piece_yaw_deg': round(float(np.degrees(st.piece_yaw)), 1),
        })
        part_state.append({
            'center': np.array(init_center, dtype=float),
            'status': 'pendiente',   # pendiente | en_curso | colocado
        })

    for ps, pm, st in zip(part_state, parts_meta, steps):    # las piezas fijas ya están en su lugar
        if st.fixed:
            pm['init_center'] = pm['target_center']
            ps.update(center=np.array(pm['target_center'], dtype=float), status='colocado')

    q_home = np.array([0.0, 0.25, 1.05, 0.0, 0.80, 0.0], dtype=float)
    q_cur = q_home.copy()
    frames = []

    def push_frame(q, vacuum_on: bool, active_idx: int | None, phase: str, carried_idx: int | None = None):
        pts = lite6_link_points(q, tcp_offset=tcp_offset)
        tcp = np.array(pts[-1], dtype=float)
        if carried_idx is not None:
            dz_c = float(steps[carried_idx].size_xyz[2])
            part_state[carried_idx]['center'] = np.array([tcp[0], tcp[1], tcp[2] - dz_c / 2.0], dtype=float)
        frames.append({
            'q_deg': [round(float(np.degrees(a)), 1) for a in q],
            'links': pts,
            'tcp': pts[-1],
            'vacuum': vacuum_on,
            'active_idx': active_idx,
            'active_name': steps[active_idx].name if active_idx is not None else None,
            'phase': phase,
            'parts': [
                {
                    'center': [round(float(v), 5) for v in ps['center']],
                    'status': ps['status'],
                }
                for ps in part_state
            ],
        })

    push_frame(q_cur, False, None, 'Listo en pose inicial')
    max_placed_z = max([table_z] + [st.target_top_z for st in steps if st.fixed])

    for idx, st in enumerate(steps):
        if st.fixed:
            continue
        part_state[idx]['status'] = 'en_curso'
        dz = float(st.size_xyz[2])
        p_center = part_state[idx]['center'].copy()
        p_top = float(table_z + dz)
        pick_yaw = float(np.arctan2(p_center[1], p_center[0]))
        p_app = np.array([p_center[0], p_center[1], max(p_top, max_placed_z) + clearance_m])
        p_grasp = np.array([p_center[0], p_center[1], p_top])
        p_lift = np.array([p_center[0], p_center[1], max(p_top, max_placed_z) + clearance_m + 0.02])

        # 1. Aproximar a recogida
        q_pick_app = pp.solve(p_app, pick_yaw, q_cur, tcp_offset)
        for q in _interp_q(q_cur, q_pick_app, 14):
            push_frame(q, False, idx, 'Aproximando a zona de recogida')
        q_cur = q_pick_app

        # 2. Bajar a agarrar
        qs_pick_down = pp.line(p_app, p_grasp, pick_yaw, q_cur, tcp_offset, step=0.008)
        for q in qs_pick_down:
            push_frame(q, False, idx, 'Bajando sobre la pieza')
        q_cur = qs_pick_down[-1]

        # 3. Encender vacío (pausa breve)
        for _ in range(4):
            push_frame(q_cur, True, idx, 'Activando ventosa (vacío ON)', carried_idx=idx)

        # 4. Levantar pieza
        qs_lift = pp.line(p_grasp, p_lift, pick_yaw, q_cur, tcp_offset, step=0.008)
        for q in qs_lift:
            push_frame(q, True, idx, 'Levantando pieza', carried_idx=idx)
        q_cur = qs_lift[-1]

        # 5. Trasladar a aproximación sobre zona de ensamble
        place_yaw = float(np.arctan2(st.target_xy[1], st.target_xy[0]))
        q_place_app = pp.solve(st.approach_xyz, place_yaw, q_cur, tcp_offset)
        for q in _interp_q(q_cur, q_place_app, 18):
            push_frame(q, True, idx, 'Trasladando a zona de ensamble', carried_idx=idx)
        q_cur = q_place_app

        # 6. Bajar a pose destino
        qs_place_down = pp.line(st.approach_xyz, st.place_xyz, place_yaw, q_cur, tcp_offset, step=0.006)
        for q in qs_place_down:
            push_frame(q, True, idx, 'Colocando pieza en su posición', carried_idx=idx)
        q_cur = qs_place_down[-1]

        # 7. Soltar pieza (vacío OFF)
        part_state[idx]['center'] = np.array([st.target_xy[0], st.target_xy[1], st.target_top_z - dz / 2.0])
        part_state[idx]['status'] = 'colocado'
        for _ in range(4):
            push_frame(q_cur, False, idx, 'Soltando pieza (vacío OFF)')

        # 8. Retiro vertical
        qs_retreat = pp.line(st.place_xyz, st.retreat_xyz, place_yaw, q_cur, tcp_offset, step=0.008)
        for q in qs_retreat:
            push_frame(q, False, idx, 'Retirando ventosa en vertical')
        q_cur = qs_retreat[-1]
        max_placed_z = max(max_placed_z, st.target_top_z)

    # Volver a pose inicial
    for q in _interp_q(q_cur, q_home, 14):
        push_frame(q, False, None, 'Ensamble completado — volviendo a inicio')
    push_frame(q_home, False, None, f'Ensamble completado ({n_parts}/{n_parts} piezas)')

    return {
        'usd_path': usd_path,
        'origin_xy': [float(origin_xy[0]), float(origin_xy[1])],
        'origin_yaw_deg': float(origin_yaw_deg),
        'pickup_xy': [float(pickup_xy[0]), float(pickup_xy[1])],
        'table_z': float(table_z),
        'reach_m': 0.42,
        'warns': warns,
        'parts': parts_meta,
        'frames': frames,
    }
