#!/usr/bin/env python3
"""Desarma una torre de cubos ya medida (medir_torre_rgb.py) y deja cada cubo sobre un marcador del ChArUco (ROS).

    python3 desarmar_torre.py [--go]
Sin --go revisa IK y colisión (MoveIt) de todos los puntos y no se mueve. Toma de arriba hacia abajo en los
centros medidos de cada piso; baja en recta (pasos articulares cortos por MoveIt, velocidad baja al final),
vacío por /ufactory/set_vacuum_gripper con wait=false (consultar el módulo de la herramienta provoca C19).
La brida no sube de 0.43 m (cable de la ventosa).
"""
import argparse
import time

import numpy as np
import rclpy
from geometry_msgs.msg import Pose
from moveit_msgs.action import MoveGroup
from moveit_msgs.msg import Constraints, JointConstraint, PositionConstraint
from moveit_msgs.srv import GetStateValidity
from rclpy.action import ActionClient
from sensor_msgs.msg import JointState
from shape_msgs.msg import SolidPrimitive
from xarm_msgs.srv import VacuumGripperCtrl

from lite6_handeye import pick_place as pp

TCP, SAFE = 0.071, 0.15
J = [f'joint{i}' for i in range(1, 7)]
# piso: (color, centro medido (mm), cara superior estimada (m)); de arriba hacia abajo
TORRE = [('azul', (297.5, -102.5), 0.0905), ('rojo', (298.7, -99.3), 0.0605), ('amarillo', (299.3, -104.1), 0.0305)]
# destino de cada cubo: centro de un marcador del ChArUco (mm)
DEJAR = {'azul': (246.4, 28.6), 'rojo': (306.4, 28.1), 'amarillo': (276.6, 58.3)}   # id 5, id 6, id 3
PRESS, GAP = 0.0015, 0.001

ap = argparse.ArgumentParser()
ap.add_argument('--go', action='store_true')
a = ap.parse_args()

rclpy.init()
n = rclpy.create_node('desarmar_torre')
st = {}
n.create_subscription(JointState, '/ufactory/joint_states', lambda m: st.update(js=m), 10)
val = n.create_client(GetStateValidity, '/check_state_validity')
vac = n.create_client(VacuumGripperCtrl, '/ufactory/set_vacuum_gripper')
mv = ActionClient(n, MoveGroup, '/move_action')


def spin(t):
    t0 = time.time()
    while time.time() - t0 < t:
        rclpy.spin_once(n, timeout_sec=0.05)


def q_now():
    while 'js' not in st:
        spin(0.1)
    m = st['js']
    return np.array([m.position[list(m.name).index(j)] for j in J])


def call(cli, req):
    cli.wait_for_service(5)
    f = cli.call_async(req)
    rclpy.spin_until_future_complete(n, f, timeout_sec=10)
    return f.result()


def valid(q):
    r = GetStateValidity.Request()
    r.group_name = 'lite6'
    r.robot_state.joint_state = JointState(name=J, position=[float(v) for v in q])
    return call(val, r).valid


def vacuum(on):
    r = VacuumGripperCtrl.Request()
    r.on, r.wait = bool(on), False
    res = call(vac, r)
    print(f'  vacío {"ON" if on else "OFF"} (ret={res.ret})', flush=True)
    time.sleep(1.0 if on else 0.8)


def move(q, vel):
    g = MoveGroup.Goal()
    r = g.request
    r.group_name, r.num_planning_attempts, r.allowed_planning_time = 'lite6', 5, 10.0
    r.max_velocity_scaling_factor = r.max_acceleration_scaling_factor = vel
    r.goal_constraints = [Constraints(joint_constraints=[
        JointConstraint(joint_name=j, position=float(v), tolerance_above=0.001, tolerance_below=0.001, weight=1.0)
        for j, v in zip(J, q)])]
    pc = PositionConstraint()
    pc.header.frame_id, pc.link_name, pc.weight = 'link_base', 'link_eef', 1.0
    pc.constraint_region.primitives.append(SolidPrimitive(type=SolidPrimitive.BOX, dimensions=[2.0, 2.0, 0.35]))
    pose = Pose()
    pose.position.z, pose.orientation.w = 0.08 + 0.35 / 2, 1.0
    pc.constraint_region.primitive_poses.append(pose)
    r.path_constraints = Constraints(position_constraints=[pc])
    mv.wait_for_server(10)
    f = mv.send_goal_async(g)
    rclpy.spin_until_future_complete(n, f)
    rf = f.result().get_result_async()
    rclpy.spin_until_future_complete(n, rf, timeout_sec=120)
    code = rf.result().result.error_code.val
    if code != 1:
        raise SystemExit(f'movimiento falló: error_code={code}')
    spin(0.5)


def chain(xy, zs, yaw, seed):
    """IK de la punta vertical en xy a cada altura de zs (encadenadas); None si alguna falla o no es válida."""
    qs, q = [], seed
    for z in zs:
        try:
            q = pp.solve([xy[0], xy[1], z], yaw, q, TCP)
        except Exception:  # noqa: BLE001
            return None
        if not valid(q):
            return None
        qs.append(q)
    return qs


def plan_yaw(xy, zs, seed, yaws):
    for yaw in yaws:
        qs = chain(xy, zs, pp.wrap(yaw), seed)
        if qs is not None:
            return pp.wrap(yaw), qs
    return None, None


q0 = q_now()
steps, seed = [], q0
for col, c, top in TORRE:
    xy = np.array(c) / 1000
    z_pick = [SAFE, top + 0.02, top - PRESS, SAFE]
    a0 = float(np.arctan2(xy[1], xy[0]))
    yaw_p, qp = plan_yaw(xy, z_pick, seed, [a0 + np.radians(o) for o in (0, -90, 90, 180, -45, 45)])
    if qp is None:
        raise SystemExit(f'{col}: sin IK válida para tomarlo')
    dxy = np.array(DEJAR[col]) / 1000
    z_place = [SAFE, 0.03 + 0.02, 0.03 + GAP, SAFE]
    # el cubo gira con la herramienta: mismo giro (o +-90°) para que quede alineado con el tablero
    yaw_d, qd = plan_yaw(dxy, z_place, qp[-1], [yaw_p + k * np.pi / 2 for k in (0, -1, 1, 2)])
    if qd is None:
        raise SystemExit(f'{col}: sin IK válida para dejarlo')
    print(f'{col}: tomar en ({c[0]:.1f}, {c[1]:.1f}) cara {1000 * top:.1f} mm giro {np.degrees(yaw_p):.0f}° | dejar en '
          f'({DEJAR[col][0]:.1f}, {DEJAR[col][1]:.1f}) giro {np.degrees(yaw_d):.0f}°', flush=True)
    steps.append((col, qp, qd))
    seed = qd[-1]
if not a.go:
    raise SystemExit(0)

for col, qp, qd in steps:
    print(f'{col}: voy a tomarlo', flush=True)
    move(qp[0], 0.15)
    move(qp[1], 0.08)
    move(qp[2], 0.02)
    vacuum(True)
    move(qp[3], 0.05)
    print(f'{col}: lo llevo al marcador', flush=True)
    move(qd[0], 0.15)
    move(qd[1], 0.08)
    move(qd[2], 0.02)
    vacuum(False)
    move(qd[3], 0.05)
move(q0, 0.15)
print('torre desarmada', flush=True)
