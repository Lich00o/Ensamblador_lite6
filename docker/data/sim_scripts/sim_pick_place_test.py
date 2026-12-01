#!/usr/bin/env python3
"""Prueba de pick & place en sim (mundo pick_place, ROS_DOMAIN_ID de la sim): lleva una pieza de la
zona de recogida al centro de armado (0, 0.28) con bajadas/subidas rectas y la ventosa por
/ufactory/set_vacuum_gripper, y mide el error de colocación. Uso: sim_pick_place_test.py [cube_2]"""
import sys, time
import numpy as np
import rclpy
from rclpy.action import ActionClient
from builtin_interfaces.msg import Duration
from control_msgs.action import FollowJointTrajectory
from sensor_msgs.msg import JointState
from geometry_msgs.msg import PoseStamped
from trajectory_msgs.msg import JointTrajectoryPoint
from xarm_msgs.srv import GetInt16, VacuumGripperCtrl
from lite6_handeye.person_tracker import lite6_ik_6dof, lite6_fk
from lite6_handeye.sim_vacuum import TCP_OFFSET_M

PIECE = sys.argv[1] if len(sys.argv) > 1 else 'cube_2'
PLACE = (0.0, 0.28)
SIZE = 0.03
J = [f'joint{i}' for i in range(1, 7)]
T_eef_tcp = np.eye(4); T_eef_tcp[2, 3] = TCP_OFFSET_M

rclpy.init(); n = rclpy.create_node('pp_test')
st = {'q': None, 'poses': {}}
n.create_subscription(JointState, '/joint_states',
                      lambda m: st.__setitem__('q', np.array([dict(zip(m.name, m.position))[j] for j in J])), 10)
n.create_subscription(PoseStamped, f'/model/{PIECE}/pose', lambda m: st['poses'].__setitem__(
    PIECE, np.array([m.pose.position.x, m.pose.position.y, m.pose.position.z])), 10)
ac = ActionClient(n, FollowJointTrajectory, '/lite6_traj_controller/follow_joint_trajectory')
vset = n.create_client(VacuumGripperCtrl, '/ufactory/set_vacuum_gripper')
vget = n.create_client(GetInt16, '/ufactory/get_vacuum_gripper')
ac.wait_for_server(10); vset.wait_for_service(10)
t0 = time.time()
while (st['q'] is None or PIECE not in st['poses']) and time.time() - t0 < 10:
    rclpy.spin_once(n, timeout_sec=0.1)


def call(cli, req):
    f = cli.call_async(req); rclpy.spin_until_future_complete(n, f); return f.result()


def T_tcp(xyz, yaw):
    T = np.eye(4)
    T[:3, :3] = np.array([[np.cos(yaw), np.sin(yaw), 0], [np.sin(yaw), -np.cos(yaw), 0], [0, 0, -1]])
    T[:3, 3] = xyz
    return T @ np.linalg.inv(T_eef_tcp)


def ik(xyz, yaw, seed):
    q, ok = lite6_ik_6dof(T_tcp(xyz, yaw), seed)
    assert ok, f'IK falló en {xyz}'
    return q


def run(qs, dt):
    g = FollowJointTrajectory.Goal(); g.trajectory.joint_names = J
    for i, q in enumerate(qs, 1):
        t = i * dt
        g.trajectory.points.append(JointTrajectoryPoint(
            positions=[float(v) for v in q], time_from_start=Duration(sec=int(t), nanosec=int((t % 1) * 1e9))))
    f = ac.send_goal_async(g); rclpy.spin_until_future_complete(n, f)
    r = f.result().get_result_async(); rclpy.spin_until_future_complete(n, r)
    assert r.result().result.error_code == 0, r.result().result.error_string


def line(a, b, yaw, seed, speed=0.05):
    """Recta de la punta a -> b (IK cada 5 mm), a speed m/s."""
    steps = max(2, int(np.linalg.norm(np.subtract(b, a)) / 0.005))
    qs, q = [], seed
    for s in np.linspace(0, 1, steps + 1)[1:]:
        q = ik(np.add(a, s * np.subtract(b, a)), yaw, q); qs.append(q)
    run(qs, np.linalg.norm(np.subtract(b, a)) / speed / steps)
    return q


def settle(s=0.5):
    t = time.time()
    while time.time() - t < s:
        rclpy.spin_once(n, timeout_sec=0.05)


p0 = st['poses'][PIECE].copy()
top = p0[2] + SIZE / 2
yaw_p = np.arctan2(p0[1], p0[0]); yaw_d = np.arctan2(PLACE[1], PLACE[0])
seed = np.radians([0, 10, 60, 0, 50, 0]); seed[0] = yaw_p
above = [p0[0], p0[1], top + 0.06]
q = ik(above, yaw_p, seed); run([q], 3.0)                                  # sobre la pieza
q = line(above, [p0[0], p0[1], top], yaw_p, q)                             # baja a contacto
r = call(vset, VacuumGripperCtrl.Request(on=True)); print('vacío ON:', r.message)
held = call(vget, GetInt16.Request()).data; print('get_vacuum_gripper.data =', held)
q = line([p0[0], p0[1], top], [p0[0], p0[1], top + 0.10], yaw_p, q)       # levanta
settle(); print(f'{PIECE} levantado a z = {st["poses"][PIECE][2]:.4f} (antes {p0[2]:.4f})')
dst_above = [PLACE[0], PLACE[1], SIZE + 0.10]
seed = q.copy(); seed[0] = yaw_d
q = ik(dst_above, yaw_d, seed); run([q], 3.0)                              # traslado
q = line(dst_above, [PLACE[0], PLACE[1], SIZE + 0.001], yaw_d, q)          # apoya (1 mm de margen)
r = call(vset, VacuumGripperCtrl.Request(on=False)); print('vacío OFF:', r.message)
q = line([PLACE[0], PLACE[1], SIZE + 0.001], [PLACE[0], PLACE[1], SIZE + 0.06], yaw_d, q)
settle(1.0)
pf = st['poses'][PIECE]
tcp = (lite6_fk(st['q']) @ T_eef_tcp)[:3, 3]
print(f'{PIECE} final: ({pf[0]:.4f}, {pf[1]:.4f}, {pf[2]:.4f})  objetivo ({PLACE[0]}, {PLACE[1]}, 0.0150)')
print(f'error XY = {1000 * np.hypot(pf[0] - PLACE[0], pf[1] - PLACE[1]):.2f} mm, error Z = {1000 * (pf[2] - 0.015):.2f} mm')
print('suelto' if call(vget, GetInt16.Request()).data == 0 else 'SIGUE AGARRADO')
