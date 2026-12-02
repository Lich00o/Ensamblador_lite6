#!/usr/bin/env python3
"""Agarra el cubo de arriba de una pila midiendo su altura con la cámara (sin conocerla de antemano).

Desde la pose actual (cámara sobre la pila, p. ej. tras height_test.py --cerca 0.18): mide el alto por la
silueta (lado conocido), lo redondea a n cubos, baja sobre el de arriba, lo agarra, lo levanta 10 cm, lo
sostiene, lo vuelve a apoyar sobre la pila, lo suelta y vuelve a medir.
  stack_pick_test.py [--lado 0.029]
"""
import sys
import time

import cv2
import numpy as np
import rclpy
from builtin_interfaces.msg import Duration
from control_msgs.action import FollowJointTrajectory
from rclpy.action import ActionClient
from sensor_msgs.msg import CameraInfo, Image, JointState
from trajectory_msgs.msg import JointTrajectoryPoint
from xarm_msgs.srv import VacuumGripperCtrl

from lite6_handeye import calib_io
from lite6_handeye import piece_detector as det
from lite6_handeye import pick_place as pp
from lite6_handeye.image_conv import image_to_numpy, to_bgr

D = '/home/ubuntu/.ros/lite6_handeye/'
SIZE = float(sys.argv[sys.argv.index('--lado') + 1]) if '--lado' in sys.argv else 0.029
TCP, PRESS, LIFT, APPROACH, LIN, JV = 0.071, 0.002, 0.10, 0.05, 0.02, 0.3
J = [f'joint{i}' for i in range(1, 7)]
X = calib_io.tf_dict_to_T(calib_io.load_result(D + 'lite6_zed_calib.yaml')['eef_to_optical'])
rclpy.init()
n = rclpy.create_node('stack_pick_test')
st = {}
n.create_subscription(JointState, '/ufactory/joint_states',
                      lambda m: st.__setitem__('q', np.array([dict(zip(m.name, m.position))[j] for j in J])), 10)
n.create_subscription(Image, '/camera/color/image_raw', lambda m: st.__setitem__('img', m), 1)
n.create_subscription(CameraInfo, '/camera/color/camera_info', lambda m: st.__setitem__('info', m), 1)
while not all(k in st for k in ('q', 'info')):
    rclpy.spin_once(n, timeout_sec=0.05)
ac = ActionClient(n, FollowJointTrajectory, '/lite6_traj_controller/follow_joint_trajectory')
vac = n.create_client(VacuumGripperCtrl, '/ufactory/set_vacuum_gripper')
K, Dd = np.array(st['info'].k).reshape(3, 3), np.array(st['info'].d)


def spin(s):
    t = time.time()
    while time.time() - t < s:
        rclpy.spin_once(n, timeout_sec=0.05)


def vacuum(on):
    vac.wait_for_service(5)
    f = vac.call_async(VacuumGripperCtrl.Request(on=on, wait=False, sync=False))
    rclpy.spin_until_future_complete(n, f)
    print(f'vacío {"ON" if on else "OFF"}: ret={f.result().ret}', flush=True)


def run(qs, times):
    ac.wait_for_server(10)
    g = FollowJointTrajectory.Goal()
    g.trajectory.joint_names = J
    for q, t in zip(qs, times):
        g.trajectory.points.append(JointTrajectoryPoint(
            positions=[float(v) for v in q], time_from_start=Duration(sec=int(t), nanosec=int((t % 1) * 1e9))))
    f = ac.send_goal_async(g)
    rclpy.spin_until_future_complete(n, f)
    r = f.result().get_result_async()
    rclpy.spin_until_future_complete(n, r)
    spin(0.3)
    if r.result().result.error_code != 0:
        sys.exit(f'movimiento falló: {r.result().result.error_string}')


def move_joint(q, floor):
    low = pp.min_tool_height(st['q'], q, TCP, samples=60)
    if low < floor:
        sys.exit(f'el traslado bajaría la herramienta a {1000 * low:.0f} mm (mín. {1000 * floor:.0f}); no muevo')
    run([q], [max(2.0, float(np.max(np.abs(q - st['q']))) / JV)])


def line(a, b, yaw):
    qs = pp.line(a, b, yaw, st['q'], TCP)
    dt = np.linalg.norm(np.subtract(b, a)) / LIN / len(qs)
    run(qs, [dt * (i + 1) for i in range(len(qs))])


def measure(tag, xy=None):
    spin(1.0)
    st.pop('img', None)
    while 'img' not in st:
        rclpy.spin_once(n, timeout_sec=0.05)
    raw, enc = image_to_numpy(st['img'])
    bgr = to_bgr(raw, enc)
    T = pp.lite6_fk(st['q']) @ X
    c = xy if xy is not None else T[:2, 3]
    found = det.detect_cubes_diff(bgr, None, T, K, Dd, c, [0.12, 0.12], SIZE, 0.0, max_residual_px=8.0,
                                  min_sat=120, fit_height=True)
    if not found:
        sys.exit(f'[{tag}] no veo la pila')
    f = min(found, key=lambda f: np.hypot(f['x'] - c[0], f['y'] - c[1]))
    k = max(1, int(round(f['height'] / SIZE)))
    print(f'[{tag}] pila en x={1000 * f["x"]:.1f} y={1000 * f["y"]:.1f} mm: alto {1000 * f["height"]:.1f} mm '
          f'-> {k} cubo(s) (residuo {f["residual_px"]:.1f} px)', flush=True)
    vis = bgr.copy()
    sil = det.cube_silhouette((f['x'], f['y'], f['yaw']), SIZE, T, K, Dd, height=f['height'])
    cv2.polylines(vis, [np.round(sil).astype(np.int32)], True, (255, 0, 255), 2)
    cv2.imwrite(D + f'stack_{tag}.png', vis)
    return f, k


q_view = st['q'].copy()
f, k = measure('antes')
if k < 2:
    sys.exit('no es una pila (1 cubo): no sigo')
x, y, top = f['x'], f['y'], k * SIZE                       # altura de agarre: n cubos x lado
yaw = pp.wrap(np.arctan2(y, x))
seed = st['q'].copy()
seed[0] = yaw
print(f'agarro el cubo de arriba: cara superior a {1000 * top:.0f} mm', flush=True)
move_joint(pp.solve([x, y, top + APPROACH], yaw, seed, TCP), top + 0.02)
line([x, y, top + APPROACH], [x, y, top - PRESS], yaw)
vacuum(True)
spin(0.8)
line([x, y, top - PRESS], [x, y, top + LIFT], yaw)
print('levantado: mirá si el cubo de arriba está en la ventosa y el de abajo quedó en la mesa', flush=True)
spin(2.0)
line([x, y, top + LIFT], [x, y, top + 0.001], yaw)       # lo vuelve a apoyar sobre la pila
vacuum(False)
spin(0.8)
line([x, y, top + 0.001], [x, y, top + APPROACH], yaw)
move_joint(q_view, top + 0.02)
f2, k2 = measure('despues', [x, y])
print(f'la pila se movió {1000 * np.hypot(f2["x"] - x, f2["y"] - y):.1f} mm; ahora {k2} cubo(s)')
