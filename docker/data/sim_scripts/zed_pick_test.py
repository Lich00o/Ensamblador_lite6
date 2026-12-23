#!/usr/bin/env python3
"""Primer agarre con la ZED 2i sin hand-eye calibrada: corrige con el ArUco id 5, medido en link_base.

    python3 zed_pick_test.py --color rojo [--go]     # sin --go solo detecta y planifica
Parte de una vista vertical que vea el marcador y el cubo. Agarra, levanta, vuelve a la vista con el cubo y comprueba que ya no está en la mesa; luego lo devuelve.
El cubo debe tener su cara LISA arriba: en una cara rugosa la ventosa no hace vacío.
Usa el SDK de UFACTORY directo (modo 0): no correrlo con el bringup de ROS activo.
"""
import argparse
import os
import sys
import time

import cv2
import numpy as np
import rclpy
import yaml
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import CameraInfo, Image
from xarm.wrapper import XArmAPI

from lite6_handeye import cube_survey as cs
from lite6_handeye import pick_place as pp
from lite6_handeye import piece_detector as det
from lite6_handeye.image_conv import image_to_numpy, to_bgr
from lite6_handeye.self_collision import SelfCollision

D = '/home/ubuntu/.ros/lite6_handeye/'
OUT = D + 'diag/zed_pick/'
TCP, PRESS, LIFT, APPROACH = 0.071, 0.002, 0.10, 0.05
LENS_Z = 0.0343                      # z de la lente en link_eef, de la distancia a la mesa medida con la ZED

ap = argparse.ArgumentParser()
ap.add_argument('--color', default='rojo')
ap.add_argument('--size', type=float, default=0.030)
ap.add_argument('--go', action='store_true')
a = ap.parse_args()
os.makedirs(OUT, exist_ok=True)

rclpy.init()
n = rclpy.create_node('zed_pick_test')
st = {}
n.create_subscription(Image, '/zed/zed_node/rgb/color/rect/image', lambda m: st.update(img=m), qos_profile_sensor_data)
n.create_subscription(CameraInfo, '/zed/zed_node/rgb/color/rect/camera_info', lambda m: st.update(info=m),
                      qos_profile_sensor_data)
arm = XArmAPI('192.168.1.153', is_radian=False)
time.sleep(2)
X = np.eye(4)
X[:3, :3] = np.diag([-1.0, -1.0, 1.0])
X[:3, 3] = [0.060, -0.070, LENS_Z]
marker = np.array(yaml.safe_load(open(D + 'zonas.yaml'))['recogida']['centro_mm']) / 1000
MARKER_YAW = -0.1


def q_now():
    c, q = arm.get_servo_angle()
    if c:
        sys.exit(f'no leo las articulaciones: {c}')
    return np.radians(q[:6])


def photo(name):
    """Foto nueva (posterior a la llamada) en BGR."""
    t0 = time.time()
    while time.time() - t0 < 0.6:
        rclpy.spin_once(n, timeout_sec=0.05)
    st.pop('img', None)
    while not ('img' in st and 'info' in st):
        rclpy.spin_once(n, timeout_sec=0.05)
        if time.time() - t0 > 8:
            return None
    bgr = to_bgr(*image_to_numpy(st['img']))
    cv2.imwrite(OUT + name + '.jpg', bgr)
    return bgr


def detect(name):
    st['count'] = None
    bgr = photo(name)
    if bgr is None:
        return None
    K, Dd = np.array(st['info'].k).reshape(3, 3), np.array(st['info'].d)
    T = pp.lite6_fk(q_now()) @ X
    g = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    dic = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
    c, ids, _ = (cv2.aruco.ArucoDetector(dic).detectMarkers(g) if hasattr(cv2.aruco, 'ArucoDetector')
                 else cv2.aruco.detectMarkers(g, dic))
    ids = [] if ids is None else list(ids.ravel())
    if 5 not in ids:
        print('no veo el marcador 5')
        return None
    m = det.pixel_to_plane(c[ids.index(5)][0], T, K, Dd, 0.0)[:, :2]
    e = m[1] - m[0]
    rot = np.radians(MARKER_YAW) - np.arctan2(e[1], e[0])
    off = marker - m.mean(0)
    R = np.array([[np.cos(rot), -np.sin(rot)], [np.sin(rot), np.cos(rot)]])
    hue = cs.HUE_CENTERS[a.color]
    f = det.detect_cubes_diff(bgr, None, T, K, Dd, marker, [0.3, 0.3], a.size, 0.0, max_residual_px=3.0,
                              min_sat=120, fit_height=False, hue=hue)
    print(f'{name}: marcador corrige ({1000 * off[0]:+.1f}, {1000 * off[1]:+.1f}) mm {np.degrees(rot):+.2f}°, '
          f'{len(f)} cubo(s) {a.color}')
    st['count'] = len(f)                               # solo válido si se vio el marcador
    if np.linalg.norm(off) > 0.008 or abs(np.degrees(rot)) > 4 or len(f) != 1:
        return None
    p = marker + R @ (np.array([f[0]['x'], f[0]['y']]) - m.mean(0))
    print(f'  centro ({1000 * p[0]:.1f}, {1000 * p[1]:.1f}) mm giro {np.degrees(f[0]["yaw"] + rot):.1f}° '
          f'arista {1000 * f[0]["edge_m"]:.1f} residuo {f[0]["residual_px"]:.2f} px')
    return p


def fail(msg):
    print('ALTO:', msg, '| err', arm.error_code, flush=True)
    arm.disconnect()
    sys.exit(1)


def joints(q, speed):
    r = arm.set_servo_angle(angle=[float(v) for v in np.degrees(q)], speed=speed, mvacc=50, wait=True, timeout=60)
    if r or arm.error_code:
        fail(f'movimiento articular ret={r}')


def z_to(tip_z, speed=20):
    p = arm.get_position()[1]
    r = arm.set_position(p[0], p[1], 1000 * (tip_z + TCP), p[3], p[4], p[5], speed=speed, mvacc=100, wait=True, timeout=40)
    if r or arm.error_code:
        fail(f'movimiento vertical ret={r}')


if arm.error_code:
    fail('robot en error')
q0 = q_now()
p = detect('antes')
if p is None:
    fail('detección dudosa: no me muevo')
sc = SelfCollision.from_urdf(open(D + 'twin_robot_description.urdf').read(), spacing=0.006,
                             box_center=(0, -0.070, -0.001), box_size=(0.183, 0.038, 0.088))
best = None
for off in np.radians([0, -90, 90, 180, -45, 45]):
    yaw = pp.wrap(np.arctan2(p[1], p[0]) + off)
    seed = q0.copy()
    seed[0] = np.arctan2(p[1], p[0])
    qs = []
    try:
        for tz in (a.size + LIFT, a.size + APPROACH, a.size - PRESS):
            qs.append(pp.solve([p[0], p[1], tz], yaw, qs[-1] if qs else seed, TCP))
    except Exception:                                  # sin IK con este giro
        continue
    clear = min([sc.path_clearance(q0, qs[0])[0]] + [sc.path_clearance(u, v)[0] for u, v in zip(qs, qs[1:])])
    if best is None or clear > best[0]:
        best = (clear, np.degrees(yaw), qs)
if best is None:
    fail('sin IK')
clear, yaw, qs = best
low = pp.min_tool_height(q0, qs[0], TCP, samples=60)
print(f'plan: giro {yaw:.0f}°, holgura cámara-brazo {1000 * clear:.0f} mm, herramienta mín. en traslado '
      f'{1000 * low:.0f} mm, J arriba {np.round(np.degrees(qs[0]), 1)}', flush=True)
if clear < 0.015 or low < a.size + 0.05:
    fail('plan sin holgura')
if not a.go:
    arm.disconnect()
    sys.exit(0)

arm.motion_enable(True)
arm.set_mode(0)
arm.set_state(0)
time.sleep(1)
joints(qs[0], 12)
z_to(a.size + 0.02, 40)
z_to(a.size - PRESS, 15)
print('vacío ON ret', arm.set_vacuum_gripper(True, wait=False, sync=False), flush=True)
time.sleep(1.2)
z_to(a.size + LIFT)
joints(q0, 12)
detect('levantado')
taken = {0: True, None: None}.get(st['count'], False)
print('AGARRE:', {True: 'OK, el cubo ya no está en la mesa', False: 'FALLÓ, el cubo sigue en la mesa',
                  None: 'sin verificar (no veo el marcador)'}[taken], flush=True)
if taken is False:
    print('vacío OFF ret', arm.set_vacuum_gripper(False, wait=False, sync=False))
    arm.disconnect()
    sys.exit(2)
joints(qs[0], 12)
z_to(a.size + 0.001)
print('vacío OFF ret', arm.set_vacuum_gripper(False, wait=False, sync=False), flush=True)
time.sleep(1.2)
z_to(a.size + LIFT, 40)
joints(q0, 12)
p2 = detect('despues')
if p2 is not None:
    print(f'cubo desplazado {1000 * np.linalg.norm(p2 - p):.1f} mm entre antes y después')
print('final err', arm.error_code, 'temps', arm.temperatures[:6])
arm.disconnect()
