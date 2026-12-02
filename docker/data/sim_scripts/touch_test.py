#!/usr/bin/env python3
"""Prueba de exactitud en el robot real: lleva la punta de la ventosa sobre esquinas del ChArUco.

La cámara (con la calibración hand-eye actual) ubica las esquinas internas del tablero en link_base.
La punta se detiene SUSPENDIDA a HOVER_MM sobre la superficie real (z de la placa = 0, no la z
detectada: un error de calibración en z la haría presionar), y una persona mide cuánto se corre el
centro de la copa respecto de la esquina. Ese desvío es el error real de posicionamiento cámara->robot.

Uso (en lite6_gpu, dominio del robot real, con el tablero a la vista desde la pose actual):
  touch_test.py plan        # detecta el tablero y guarda 5 esquinas objetivo (no mueve)
  touch_test.py go <i> [dx dy]  # va por arriba hasta la esquina i (1..5), con corrección opcional (mm), y baja
  touch_test.py up          # sube recto 60 mm
"""
import json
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

from lite6_handeye import calib_io
from lite6_handeye import pick_place as pp
from lite6_handeye.charuco import BoardConfig, CharucoPoseEstimator
from lite6_handeye.image_conv import image_to_numpy, to_bgr

D = '/home/ubuntu/.ros/lite6_handeye/'
TARGETS = D + 'touch_targets.json'
TCP, TABLE_Z, HOVER_MM, ABOVE, LIN, JV = 0.071, 0.0, 5.0, 0.06, 0.01, 0.3
J = [f'joint{i}' for i in range(1, 7)]

rclpy.init()
n = rclpy.create_node('touch_test')
st = {}
n.create_subscription(JointState, '/ufactory/joint_states',
                      lambda m: st.__setitem__('q', np.array([dict(zip(m.name, m.position))[j] for j in J])), 10)
n.create_subscription(Image, '/camera/color/image_raw', lambda m: st.__setitem__('img', m), 1)
n.create_subscription(CameraInfo, '/camera/color/camera_info', lambda m: st.__setitem__('info', m), 1)
t0 = time.time()
while not all(k in st for k in ('q', 'info')) and time.time() - t0 < 8:
    rclpy.spin_once(n, timeout_sec=0.05)
ac = ActionClient(n, FollowJointTrajectory, '/lite6_traj_controller/follow_joint_trajectory')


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
    for _ in range(20):
        rclpy.spin_once(n, timeout_sec=0.05)
    if r.result().result.error_code != 0:
        sys.exit(f'movimiento falló: {r.result().result.error_string}')


def line(a, b, yaw):
    qs = pp.line(a, b, yaw, st['q'], TCP)
    dt = np.linalg.norm(np.subtract(b, a)) / LIN / len(qs)
    run(qs, [dt * (i + 1) for i in range(len(qs))])


cmd = sys.argv[1] if len(sys.argv) > 1 else 'plan'
if cmd == 'plan':
    X = calib_io.tf_dict_to_T(calib_io.load_result(D + 'lite6_zed_calib.yaml')['eef_to_optical'])
    st.pop('img', None)
    while 'img' not in st:
        rclpy.spin_once(n, timeout_sec=0.05)
    raw, enc = image_to_numpy(st['img'])
    gray = cv2.cvtColor(to_bgr(raw, enc), cv2.COLOR_BGR2GRAY)
    K, Dd = np.array(st['info'].k).reshape(3, 3), np.array(st['info'].d)
    est = CharucoPoseEstimator(BoardConfig())
    det = est.estimate(gray, K, Dd)
    if det is None:
        sys.exit('no se ve el ChArUco desde esta pose')
    T = pp.lite6_fk(st['q']) @ X @ det.T_cam_board
    obj = est.obj_corners                                   # esquinas internas, marco del tablero
    xs, ys = np.unique(np.round(obj[:, 0], 4)), np.unique(np.round(obj[:, 1], 4))
    pick = [(xs[0], ys[0]), (xs[-1], ys[0]), (xs[-1], ys[-1]), (xs[0], ys[-1]),
            (xs[len(xs) // 2], ys[len(ys) // 2])]
    out = []
    for i, (bx, by) in enumerate(pick, 1):
        p = (T @ np.array([bx, by, 0.0, 1.0]))[:3]
        out.append({'i': i, 'board_mm': [round(1000 * bx), round(1000 * by)], 'base_mm': [float(1000 * p[0]), float(1000 * p[1])],
                    'z_detectada_mm': float(1000 * p[2])})
        print(f'esquina {i}: tablero ({1000 * bx:.0f}, {1000 * by:.0f}) mm -> base x={1000 * p[0]:.1f} y={1000 * p[1]:.1f} '
              f'(z detectada {1000 * p[2]:+.1f} mm)')
    json.dump({'targets': out, 'q_view': st['q'].tolist()}, open(TARGETS, 'w'), indent=1)
    print(f'{det.n_corners} esquinas detectadas, reproyección {det.reproj_rmse_px:.2f} px; objetivos en {TARGETS}')
elif cmd == 'go':
    tg = json.load(open(TARGETS))['targets'][int(sys.argv[2]) - 1]
    # corrección opcional en mm (go <i> <dx> <dy>): para probar un offset medido a mano
    dx, dy = (float(sys.argv[3]), float(sys.argv[4])) if len(sys.argv) > 4 else (0.0, 0.0)
    x, y = (tg['base_mm'][0] + dx) / 1000, (tg['base_mm'][1] + dy) / 1000
    yaw = float(np.arctan2(y, x))
    z_above, z_hover = TABLE_Z + ABOVE, TABLE_Z + HOVER_MM / 1000
    seed = st['q'].copy()
    seed[0] = yaw
    q_above = pp.solve([x, y, z_above], yaw, seed, TCP)
    low = pp.min_tool_height(st['q'], q_above, TCP, samples=60)
    if low < z_above - 0.02:
        sys.exit(f'el traslado bajaría la herramienta a {1000 * low:.0f} mm; no muevo')
    run([q_above], [max(2.0, float(np.max(np.abs(q_above - st['q']))) / JV)])
    line([x, y, z_above], [x, y, z_hover], yaw)
    tip = pp.tcp_xyz(st['q'], TCP)
    print(f'esquina {tg["i"]} (tablero {tg["board_mm"]} mm): punta en x={1000 * tip[0]:.1f} y={1000 * tip[1]:.1f} '
          f'z={1000 * tip[2]:.1f} mm, objetivo x={1000 * x:.1f} y={1000 * y:.1f}')
elif cmd == 'up':
    tip = pp.tcp_xyz(st['q'], TCP)
    R = pp.lite6_fk(st['q'])[:3, :3]
    line(tip, [tip[0], tip[1], TABLE_Z + ABOVE], float(np.arctan2(R[1, 0], R[0, 0])))
    print('arriba')
