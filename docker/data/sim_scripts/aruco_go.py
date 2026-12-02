#!/usr/bin/env python3
"""Valida la exactitud del robot real llevando la ventosa al centro de un ArUco suelto sobre la mesa.

Busca el marcador (DICT_4X4_50, id 20 por defecto: boards/aruco_4x4_50_id20_40mm.pdf) mirando el
frente de la mesa, calcula su centro intersecando los rayos de sus 4 esquinas con el plano de la mesa
(como piece_detector con las piezas) y deja la punta suspendida a 5 mm sobre ese centro. Con --corr
aplica la corrección XY de docker/data/xy_correction.yaml. Una persona verifica que la copa quede
centrada en las marcas del marcador.

Uso (en lite6_gpu, dominio del robot real):
  aruco_go.py find [id|auto]          # busca y reporta el centro (mueve la cámara a mirar)
  aruco_go.py go [id|auto] [--corr]   # busca y baja a 5 mm sobre el centro
  (auto, por defecto: el marcador de ~40 mm de cualquier diccionario ArUco/AprilTag común)
  aruco_go.py up                 # sube recto 60 mm
"""
import sys
import time

import cv2
import numpy as np
import rclpy
import yaml
from builtin_interfaces.msg import Duration
from control_msgs.action import FollowJointTrajectory
from rclpy.action import ActionClient
from sensor_msgs.msg import CameraInfo, Image, JointState
from trajectory_msgs.msg import JointTrajectoryPoint

from lite6_handeye import calib_io
from lite6_handeye import piece_detector as det
from lite6_handeye import pick_place as pp
from lite6_handeye.image_conv import image_to_numpy, to_bgr

D = '/home/ubuntu/.ros/lite6_handeye/'
TCP, TABLE_Z, HOVER, ABOVE, LIN, JV, CAM_H = 0.071, 0.0, 0.005, 0.06, 0.01, 0.3, 0.35
VIEWS = [(0.28, 0.0), (0.27, 0.2375), (0.265, -0.23)]      # frente, zona de recogida, zona de armado
J = [f'joint{i}' for i in range(1, 7)]
args = [a for a in sys.argv[1:] if not a.startswith('--')]
cmd = args[0] if args else 'find'
MID = args[1] if len(args) > 1 else 'auto'   # 'auto': el marcador de ~40 mm de cualquier diccionario común
DICTS = ['DICT_4X4_50', 'DICT_4X4_250', 'DICT_5X5_250', 'DICT_6X6_250', 'DICT_7X7_250', 'DICT_ARUCO_ORIGINAL',
         'DICT_APRILTAG_36h11', 'DICT_APRILTAG_25h9']
SIDE_RANGE = (0.034, 0.046)                 # m: descarta los marcadores de 22 mm del ChArUco
CORR = '--corr' in sys.argv

rclpy.init()
n = rclpy.create_node('aruco_go')
st = {}
n.create_subscription(JointState, '/ufactory/joint_states',
                      lambda m: st.__setitem__('q', np.array([dict(zip(m.name, m.position))[j] for j in J])), 10)
n.create_subscription(Image, '/camera/color/image_raw', lambda m: st.__setitem__('img', m), 1)
n.create_subscription(CameraInfo, '/camera/color/camera_info', lambda m: st.__setitem__('info', m), 1)
t0 = time.time()
while not all(k in st for k in ('q', 'info')) and time.time() - t0 < 8:
    rclpy.spin_once(n, timeout_sec=0.05)
ac = ActionClient(n, FollowJointTrajectory, '/lite6_traj_controller/follow_joint_trajectory')
X = calib_io.tf_dict_to_T(calib_io.load_result(D + 'lite6_zed_calib.yaml')['eef_to_optical'])
K, Dd = np.array(st['info'].k).reshape(3, 3), np.array(st['info'].d)


def spin(s):
    t = time.time()
    while time.time() - t < s:
        rclpy.spin_once(n, timeout_sec=0.05)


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
    spin(0.5)
    if r.result().result.error_code != 0:
        sys.exit(f'movimiento falló: {r.result().result.error_string}')


def line(a, b, yaw):
    qs = pp.line(a, b, yaw, st['q'], TCP)
    dt = np.linalg.norm(np.subtract(b, a)) / LIN / len(qs)
    run(qs, [dt * (i + 1) for i in range(len(qs))])


def go_up():
    tip = pp.tcp_xyz(st['q'], TCP)
    R = pp.lite6_fk(st['q'])[:3, :3]
    if R[2, 2] < -0.99 and tip[2] < TABLE_Z + ABOVE:      # solo si la ventosa está vertical y abajo
        line(tip, [tip[0], tip[1], TABLE_Z + ABOVE], float(np.arctan2(R[1, 0], R[0, 0])))


def move_joint(q):
    low = pp.min_tool_height(st['q'], q, TCP, samples=60)
    if low < TABLE_Z + ABOVE - 0.02:
        sys.exit(f'el traslado bajaría la herramienta a {1000 * low:.0f} mm; no muevo')
    run([q], [max(2.0, float(np.max(np.abs(q - st['q']))) / JV)])


def look(center):
    T = det.observe_eef_pose(center, CAM_H, X, TABLE_Z)
    seed = st['q'].copy()
    seed[0] = np.arctan2(T[1, 3], T[0, 3])
    q, ok = pp.lite6_ik_6dof(T, seed)
    if not ok or not pp.within_limits(q):
        sys.exit(f'sin IK para mirar {center}')
    go_up()
    move_joint(q)
    spin(1.0)
    st.pop('img', None)
    while 'img' not in st:
        rclpy.spin_once(n, timeout_sec=0.05)
    raw, enc = image_to_numpy(st['img'])
    gray = cv2.cvtColor(to_bgr(raw, enc), cv2.COLOR_BGR2GRAY)
    T_base_opt = pp.lite6_fk(st['q']) @ X
    crit = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.01)
    for dname in (DICTS if MID == 'auto' else ['DICT_4X4_50']):
        dic = cv2.aruco.getPredefinedDictionary(getattr(cv2.aruco, dname))
        if hasattr(cv2.aruco, 'ArucoDetector'):
            corners, ids, _ = cv2.aruco.ArucoDetector(dic, cv2.aruco.DetectorParameters()).detectMarkers(gray)
        else:
            corners, ids, _ = cv2.aruco.detectMarkers(gray, dic)
        if ids is None:
            continue
        for cc, mid in zip(corners, ids.ravel()):
            if MID != 'auto' and int(mid) != int(MID):
                continue
            c = cv2.cornerSubPix(gray, cc.astype(np.float32).reshape(-1, 1, 2), (5, 5), (-1, -1), crit).reshape(4, 2)
            P = det.pixel_to_plane(c, T_base_opt, K, Dd, TABLE_Z)          # esquinas sobre la mesa
            side = np.mean([np.linalg.norm(P[i] - P[(i + 1) % 4]) for i in range(4)])
            if MID == 'auto' and not SIDE_RANGE[0] <= side <= SIDE_RANGE[1]:
                continue
            return P.mean(0), side, f'{dname} id {int(mid)}'
    return None


if cmd == 'up':
    go_up()
    print('arriba')
    sys.exit(0)
found = None
for v in VIEWS:
    found = look(v)
    if found is not None:
        break
if found is None:
    sys.exit(f'no encontré el ArUco ({MID}) en el frente de la mesa')
c, side, label = found
print(f'ArUco {label}: centro x={1000 * c[0]:.1f} y={1000 * c[1]:.1f} mm, lado medido {1000 * side:.1f} mm '
      f'(radio {1000 * np.hypot(c[0], c[1]):.0f} mm)')
if cmd == 'go':
    x, y = c[0], c[1]
    if CORR:
        cy = yaml.safe_load(open(D + 'xy_correction.yaml'))
        e = np.array(cy['b_mm']) + np.array(cy['M']) @ (1000 * np.array([x, y]) - np.array(cy['p0_mm']))
        x, y = x - e[0] / 1000, y - e[1] / 1000
        print(f'corrección aplicada: dx={-e[0]:+.2f} dy={-e[1]:+.2f} mm')
    yaw = float(np.arctan2(y, x))
    seed = st['q'].copy()
    seed[0] = yaw
    q = pp.solve([x, y, TABLE_Z + ABOVE], yaw, seed, TCP)
    move_joint(q)
    line([x, y, TABLE_Z + ABOVE], [x, y, TABLE_Z + HOVER], yaw)
    tip = pp.tcp_xyz(st['q'], TCP)
    print(f'punta en x={1000 * tip[0]:.1f} y={1000 * tip[1]:.1f} z={1000 * tip[2]:.1f} mm')
