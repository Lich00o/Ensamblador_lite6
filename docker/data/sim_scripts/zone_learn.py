#!/usr/bin/env python3
"""Aprende una zona de trabajo a partir de un ArUco fijo en la mesa (robot real).

1. Mira la zona (centro aproximado) y busca el marcador (DICT_4X4_50 id 5 por defecto, 40 mm): su centro
   sobre la mesa pasa a ser el centro de la zona, guardado en docker/data/zonas.yaml.
2. Va a la pose de observación sobre ese centro (cámara a --altura) y guarda una foto de referencia de la
   zona VACÍA (zona_<nombre>_ref.png) con la pose articular exacta: después, una pieza se detecta como lo
   que cambió respecto de esa foto, aunque el fondo sea el propio marcador, y la zona se conoce aunque el
   marcador quede tapado o se retire.

Uso (en lite6_gpu, dominio del robot real; la zona tiene que estar vacía):
  zone_learn.py <nombre> <x_aprox_mm> <y_aprox_mm> [--id 5] [--dict DICT_4X4_50] [--lado 0.040] [--altura 0.20]
"""
import argparse
import datetime
import os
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
TCP, TABLE_Z, JV = 0.071, 0.0, 0.3
J = [f'joint{i}' for i in range(1, 7)]
ap = argparse.ArgumentParser()
ap.add_argument('nombre')
ap.add_argument('x_mm', type=float)
ap.add_argument('y_mm', type=float)
ap.add_argument('--id', type=int, default=5)
ap.add_argument('--dict', default='DICT_4X4_50')
ap.add_argument('--lado', type=float, default=0.040)
ap.add_argument('--altura', type=float, default=0.20)
a = ap.parse_args()

rclpy.init()
n = rclpy.create_node('zone_learn')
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


def move_to_view(center, height):
    T = det.observe_eef_pose(center, height, X, TABLE_Z)
    seed = st['q'].copy()
    seed[0] = np.arctan2(T[1, 3], T[0, 3])
    q, ok = pp.lite6_ik_6dof(T, seed)
    if not ok or not pp.within_limits(q):
        return False
    low = pp.min_tool_height(st['q'], q, TCP, samples=60)
    if low < 0.04:
        sys.exit(f'el traslado bajaría la herramienta a {1000 * low:.0f} mm; no muevo')
    ac.wait_for_server(10)
    dur = max(2.0, float(np.max(np.abs(q - st['q']))) / JV)
    g = FollowJointTrajectory.Goal()
    g.trajectory.joint_names = J
    g.trajectory.points = [JointTrajectoryPoint(positions=[float(v) for v in q],
                                                time_from_start=Duration(sec=int(dur), nanosec=int((dur % 1) * 1e9)))]
    f = ac.send_goal_async(g)
    rclpy.spin_until_future_complete(n, f)
    r = f.result().get_result_async()
    rclpy.spin_until_future_complete(n, r)
    if r.result().result.error_code != 0:
        sys.exit(f'movimiento falló: {r.result().result.error_string}')
    spin(1.5)
    return True


def grab():
    st.pop('img', None)
    while 'img' not in st:
        rclpy.spin_once(n, timeout_sec=0.05)
    spin(0.3)
    raw, enc = image_to_numpy(st['img'])
    return to_bgr(raw, enc)


def find_marker(bgr):
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    dic = cv2.aruco.getPredefinedDictionary(getattr(cv2.aruco, a.dict))
    if hasattr(cv2.aruco, 'ArucoDetector'):          # OpenCV >= 4.7
        corners, ids, _ = cv2.aruco.ArucoDetector(dic, cv2.aruco.DetectorParameters()).detectMarkers(gray)
    else:                                            # OpenCV 4.6 (contenedor)
        corners, ids, _ = cv2.aruco.detectMarkers(gray, dic)
    if ids is None:
        return None
    crit = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.01)
    for cc, mid in zip(corners, ids.ravel()):
        if int(mid) != a.id:
            continue
        c = cv2.cornerSubPix(gray, cc.astype(np.float32).reshape(-1, 1, 2), (5, 5), (-1, -1), crit).reshape(4, 2)
        P = det.pixel_to_plane(c, pp.lite6_fk(st['q']) @ X, K, Dd, TABLE_Z)
        side = np.mean([np.linalg.norm(P[i] - P[(i + 1) % 4]) for i in range(4)])
        if abs(side - a.lado) < 0.25 * a.lado:          # descarta marcadores del mismo id de otro tamaño
            yaw = np.arctan2(P[1, 1] - P[0, 1], P[1, 0] - P[0, 0])
            return P.mean(0), side, float(yaw)
    return None


# 1) ubicar el marcador mirando desde arriba (35 cm) la posición aproximada
approx = np.array([a.x_mm, a.y_mm]) / 1000
if not move_to_view(approx, 0.35):
    sys.exit('sin IK para mirar la zona')
m = find_marker(grab())
if m is None:
    sys.exit(f'no veo el {a.dict} id {a.id} de {1000 * a.lado:.0f} mm cerca de {approx}')
center, side, yaw = m
print(f'marcador: centro x={1000 * center[0]:.1f} y={1000 * center[1]:.1f} mm, lado {1000 * side:.1f} mm, '
      f'giro {np.degrees(yaw):.1f}°')
# 2) foto de referencia de la zona vacía desde la pose de observación del pick & place
for h in (a.altura, a.altura + 0.05, a.altura + 0.10):
    if move_to_view(center[:2], h):
        break
else:
    sys.exit('sin IK para la pose de observación')
bgr = grab()
m2 = find_marker(bgr)
ref = f'zona_{a.nombre}_ref.png'
cv2.imwrite(D + ref, bgr)
path = D + 'zonas.yaml'
zonas = yaml.safe_load(open(path)) if os.path.exists(path) else {}
zonas[a.nombre] = {
    'centro_mm': [round(1000 * float(center[0]), 1), round(1000 * float(center[1]), 1)],
    'marcador': {'dict': a.dict, 'id': a.id, 'lado_m': a.lado, 'lado_medido_mm': round(1000 * float(side), 1),
                 'giro_deg': round(float(np.degrees(yaw)), 1)},
    'observacion': {'altura_m': h, 'q_rad': [round(float(v), 6) for v in st['q']], 'imagen_ref': ref},
    'medido': datetime.datetime.now().isoformat(timespec='seconds'),
}
yaml.safe_dump(zonas, open(path, 'w'), sort_keys=False, allow_unicode=True)
if m2 is not None:
    print(f'desde la pose de observación ({100 * h:.0f} cm): centro x={1000 * m2[0][0]:.1f} y={1000 * m2[0][1]:.1f} mm')
print(f'zona "{a.nombre}" guardada en {path}; referencia {ref}')
