#!/usr/bin/env python3
"""Lleva la cámara (vertical) sobre un punto de la mesa, por MoveIt, con la brida bajo 0.43 m.

    python3 ir_vista.py X_MM Y_MM [--alto 0.385] [--obstaculo x,y,alto_mm] [--go]
Sin --go solo revisa IK y colisión. --obstaculo agrega una caja de 50 x 50 mm (p. ej. una torre) a la escena
de MoveIt mientras se mueve, y la quita al terminar.
"""
import argparse
import time

import numpy as np
import rclpy
from geometry_msgs.msg import Pose
from moveit_msgs.action import MoveGroup
from moveit_msgs.msg import CollisionObject, Constraints, JointConstraint, PlanningScene, PositionConstraint
from moveit_msgs.srv import ApplyPlanningScene, GetStateValidity
from rclpy.action import ActionClient
from sensor_msgs.msg import JointState
from shape_msgs.msg import SolidPrimitive

from lite6_handeye import calib_io
from lite6_handeye import pick_place as pp
from lite6_handeye import piece_detector as det

D = '/home/ubuntu/.ros/lite6_handeye/'
J = [f'joint{i}' for i in range(1, 7)]
ap = argparse.ArgumentParser()
ap.add_argument('x', type=float)
ap.add_argument('y', type=float)
ap.add_argument('--alto', type=float, default=0.385)
ap.add_argument('--obstaculo', default='')
ap.add_argument('--go', action='store_true')
a = ap.parse_args()
X = calib_io.tf_dict_to_T(calib_io.load_result(D + 'zed2i_calib.yaml')['eef_to_optical'])

rclpy.init()
n = rclpy.create_node('ir_vista')
st = {}
n.create_subscription(JointState, '/ufactory/joint_states', lambda m: st.update(js=m), 10)
val = n.create_client(GetStateValidity, '/check_state_validity')
aps = n.create_client(ApplyPlanningScene, '/apply_planning_scene')
mv = ActionClient(n, MoveGroup, '/move_action')


def call(c, r):
    c.wait_for_service(5)
    f = c.call_async(r)
    rclpy.spin_until_future_complete(n, f, timeout_sec=10)
    return f.result()


def q_now():
    while 'js' not in st:
        rclpy.spin_once(n, timeout_sec=0.1)
    m = st['js']
    return np.array([m.position[list(m.name).index(j)] for j in J])


def obstacle(add):
    if not a.obstaculo:
        return
    ox, oy, oh = [float(v) / 1000 for v in a.obstaculo.split(',')]
    o = CollisionObject()
    o.id, o.header.frame_id = 'obstaculo_vista', 'link_base'
    o.operation = CollisionObject.ADD if add else CollisionObject.REMOVE
    if add:
        o.primitives.append(SolidPrimitive(type=SolidPrimitive.BOX, dimensions=[0.05, 0.05, oh + 0.02]))
        p = Pose()
        p.position.x, p.position.y, p.position.z, p.orientation.w = ox, oy, (oh + 0.02) / 2, 1.0
        o.primitive_poses.append(p)
    r = ApplyPlanningScene.Request()
    r.scene = PlanningScene(is_diff=True)
    r.scene.world.collision_objects.append(o)
    call(aps, r)


def valid(q):
    r = GetStateValidity.Request()
    r.group_name = 'lite6'
    r.robot_state.joint_state = JointState(name=J, position=[float(v) for v in q])
    return call(val, r).valid


obstacle(True)
q0 = q_now()
xy = np.array([a.x, a.y]) / 1000
base = float(np.arctan2(xy[1], xy[0]))
best = None
for off in (0, -90, 90, 180):
    q, ok = pp.lite6_ik_6dof(det.observe_eef_pose(xy, a.alto, X, 0.0, base + np.radians(off)), q0)
    if not ok:
        continue
    q = pp.unwind(q, q0)
    lim = all(abs(q[k]) <= l for k, l in pp.UNWIND_LIMITS.items()) and abs(q[5]) < np.radians(178)
    if pp.within_limits(q) and lim and valid(q):
        cost = float(np.sum(np.abs(q - q0)))
        if best is None or cost < best[0]:
            best = (cost, q, off)
if best is None:
    obstacle(False)
    raise SystemExit('sin vista válida')
q = best[1]
print(f'vista sobre ({a.x:.1f}, {a.y:.1f}) mm a {a.alto:.3f} m, giro {best[2]:+d}°: q {np.round(np.degrees(q), 1).tolist()}')
if a.go:
    g = MoveGroup.Goal()
    r = g.request
    r.group_name, r.num_planning_attempts, r.allowed_planning_time = 'lite6', 5, 10.0
    r.max_velocity_scaling_factor = r.max_acceleration_scaling_factor = 0.15
    r.goal_constraints = [Constraints(joint_constraints=[
        JointConstraint(joint_name=j, position=float(v), tolerance_above=0.001, tolerance_below=0.001, weight=1.0)
        for j, v in zip(J, q)])]
    pc = PositionConstraint()
    pc.header.frame_id, pc.link_name, pc.weight = 'link_base', 'link_eef', 1.0
    pc.constraint_region.primitives.append(SolidPrimitive(type=SolidPrimitive.BOX, dimensions=[2.0, 2.0, 0.35]))
    pz = Pose()
    pz.position.z, pz.orientation.w = 0.08 + 0.35 / 2, 1.0
    pc.constraint_region.primitive_poses.append(pz)
    r.path_constraints = Constraints(position_constraints=[pc])
    mv.wait_for_server(10)
    f = mv.send_goal_async(g)
    rclpy.spin_until_future_complete(n, f)
    rf = f.result().get_result_async()
    rclpy.spin_until_future_complete(n, rf, timeout_sec=120)
    code = rf.result().result.error_code.val
    time.sleep(0.5)
    print('llegué' if code == 1 else f'movimiento falló: error_code={code}')
obstacle(False)
