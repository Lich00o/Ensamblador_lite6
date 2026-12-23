#!/usr/bin/env python3
"""Torre de cubos con la ZED 2i y el SDK, sin hand-eye calibrada: corrige con el ArUco id 5 (zonas.yaml).

    python3 zed_torre.py --base amarillo --orden rojo,azul [--go]   # sin --go solo detecta y planifica
Parte de la vista vertical del barrido, que ve el marcador y los cubos. Cada cubo se apila sobre el anterior,
con la misma orientación que la base. Publica el avance en /assembly_executor/twin para el gemelo web
(assembly_sim_web --live, ensamble torre_zed.usda). Necesita zed_twin_js.py corriendo para las articulaciones.
No correrlo con el bringup de ROS activo: mueve el robot en modo 0.
"""
import argparse
import json
import sys
import time

import cv2
import numpy as np
import rclpy
import yaml
from rclpy.qos import DurabilityPolicy, QoSProfile, qos_profile_sensor_data
from sensor_msgs.msg import CameraInfo, Image
from std_msgs.msg import String
from xarm.wrapper import XArmAPI

from lite6_handeye import cube_survey as cs
from lite6_handeye import pick_place as pp
from lite6_handeye import piece_detector as det
from lite6_handeye.image_conv import image_to_numpy, to_bgr
from lite6_handeye.self_collision import SelfCollision

D = '/home/ubuntu/.ros/lite6_handeye/'
OUT = D + 'diag/zed_torre/'
USD = D + 'ensambles/torre_zed.usda'
TCP, PRESS, GAP, SIZE = 0.071, 0.002, 0.001, 0.030
SAFE = 0.17                 # altura de la punta en los traslados: el cubo colgando queda sobre la torre
LENS_Z = 0.0343
ALIAS = {'azul': ('azul', 'celeste')}   # el cubo azul impreso da tono de celeste

ap = argparse.ArgumentParser()
ap.add_argument('--base', default='amarillo')
ap.add_argument('--orden', default='rojo,azul')
ap.add_argument('--go', action='store_true')
a = ap.parse_args()
orden = a.orden.split(',')
import os
os.makedirs(OUT, exist_ok=True)

rclpy.init()
n = rclpy.create_node('zed_torre')
st = {}
n.create_subscription(Image, '/zed/zed_node/rgb/color/rect/image', lambda m: st.update(img=m), qos_profile_sensor_data)
n.create_subscription(CameraInfo, '/zed/zed_node/rgb/color/rect/camera_info', lambda m: st.update(info=m),
                      qos_profile_sensor_data)
pub = n.create_publisher(String, '/assembly_executor/twin', QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL))
arm = XArmAPI('192.168.1.153', is_radian=False)
time.sleep(2)
X = np.eye(4)
X[:3, :3] = np.diag([-1.0, -1.0, 1.0])
X[:3, 3] = [0.060, -0.070, LENS_Z]
marker = np.array(yaml.safe_load(open(D + 'zonas.yaml'))['recogida']['centro_mm']) / 1000
MARKER_YAW = -0.1
sc = SelfCollision.from_urdf(open(D + 'twin_robot_description.urdf').read(), spacing=0.006,
                             box_center=(0, -0.070, -0.001), box_size=(0.183, 0.038, 0.088))
names = ['n1_' + a.base] + [f'n{i + 2}_{c}' for i, c in enumerate(orden)]
twin = {'running': True, 'phase': 'detectando', 'step': 0, 'n_steps': len(orden), 'active': None, 'vacuum': False,
        'carried': None, 'usd': USD, 'origin_xy': [0.3, -0.1], 'origin_yaw_deg': 0.0, 'release_gap_mm': 1000 * GAP,
        'pick_area': {'r_m': [0.15, 0.42], 'deg': [-90, 90]}, 'inventory': [], 'parts': {}, 'target': None,
        'errors': [], 'log': []}


def tw(msg=None, **kw):
    twin.update(kw)
    if msg:
        twin['phase'] = msg
        twin['log'] = (twin['log'] + [f'{time.strftime("%H:%M:%S")} {msg}'])[-40:]
        print(msg, flush=True)
    pub.publish(String(data=json.dumps(twin, default=float)))
    rclpy.spin_once(n, timeout_sec=0.01)


def q_now():
    c, q = arm.get_servo_angle()
    if c:
        fail(f'no leo las articulaciones: {c}')
    return np.radians(q[:6])


def fail(msg):
    arm.set_vacuum_gripper(False, wait=False, sync=False)
    tw(f'ALTO: {msg} (err {arm.error_code})', running=False, errors=twin['errors'] + [msg])
    arm.disconnect()
    sys.exit(1)


def photo(name):
    t0 = time.time()
    while time.time() - t0 < 0.6:
        rclpy.spin_once(n, timeout_sec=0.05)
    st.pop('img', None)
    while not ('img' in st and 'info' in st):
        rclpy.spin_once(n, timeout_sec=0.05)
        if time.time() - t0 > 8:
            fail('sin imagen de la ZED')
    bgr = to_bgr(*image_to_numpy(st['img']))
    cv2.imwrite(OUT + name + '.jpg', bgr)
    return bgr


def detect(name, heights=None):
    """{color: (xy corregido, giro corregido, alto)} de los cubos vistos; alto ajustado si heights."""
    bgr = photo(name)
    K, Dd = np.array(st['info'].k).reshape(3, 3), np.array(st['info'].d)
    T = pp.lite6_fk(q_now()) @ X
    g = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    dic = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
    c, ids, _ = (cv2.aruco.ArucoDetector(dic).detectMarkers(g) if hasattr(cv2.aruco, 'ArucoDetector')
                 else cv2.aruco.detectMarkers(g, dic))
    ids = [] if ids is None else list(ids.ravel())
    if 5 not in ids:
        fail('no veo el marcador 5')
    m = det.pixel_to_plane(c[ids.index(5)][0], T, K, Dd, 0.0)[:, :2]
    e = m[1] - m[0]
    rot = np.radians(MARKER_YAW) - np.arctan2(e[1], e[0])
    off = marker - m.mean(0)
    if np.linalg.norm(off) > 0.008 or abs(np.degrees(rot)) > 4:
        fail(f'corrección del marcador demasiado grande ({1000 * off} mm, {np.degrees(rot):.1f}°)')
    R = np.array([[np.cos(rot), -np.sin(rot)], [np.sin(rot), np.cos(rot)]])
    out = {}
    for col in [a.base] + orden:
        f = []
        for h in ALIAS.get(col, (col,)):
            f += det.detect_cubes_diff(bgr, None, T, K, Dd, marker, [0.3, 0.3], SIZE, 0.0, max_residual_px=4.0,
                                       min_sat=120, fit_height=bool(heights), hue=cs.HUE_CENTERS[h])
        f = cs.dedupe(f, SIZE)
        if len(f) == 1:
            p = marker + R @ (np.array([f[0]['x'], f[0]['y']]) - m.mean(0))
            out[col] = (p, f[0]['yaw'] + rot, f[0]['height'])
            print(f'  {name} {col}: ({1000 * p[0]:.1f}, {1000 * p[1]:.1f}) mm giro {np.degrees(f[0]["yaw"] + rot):.1f}° '
                  f'alto {1000 * f[0]["height"]:.1f} residuo {f[0]["residual_px"]:.2f} px', flush=True)
        elif f:
            print(f'  {name} {col}: {len(f)} candidatos, no uso ninguno', flush=True)
    print(f'  marcador corrige ({1000 * off[0]:+.1f}, {1000 * off[1]:+.1f}) mm {np.degrees(rot):+.2f}°', flush=True)
    return out


def plan(xy, yaws, tops, seed):
    """Mejor giro de herramienta entre `yaws`: IK a SAFE y en cada altura de `tops`; (holgura, yaw, [q])."""
    best = None
    for yaw in yaws:
        yaw = pp.wrap(yaw)
        try:
            qs = [pp.solve([xy[0], xy[1], SAFE], yaw, seed, TCP)]
            qs += [pp.solve([xy[0], xy[1], z], yaw, qs[0], TCP) for z in tops]
        except Exception:                                   # noqa: BLE001  sin IK con este giro
            continue
        clear = min(sc.clearance(q)[0] for q in qs)
        if best is None or clear > best[0]:
            best = (clear, yaw, qs)
    return best


def joints(q, speed=12, floor=0.10):
    q0 = q_now()
    low = pp.min_tool_height(q0, q, TCP, samples=80)
    clear = sc.path_clearance(q0, q)[0]
    if low < floor or clear < 0.012:
        fail(f'traslado sin margen: punta mín {1000 * low:.0f} mm, holgura {1000 * clear:.0f} mm')
    r = arm.set_servo_angle(angle=[float(v) for v in np.degrees(q)], speed=speed, mvacc=50, wait=True, timeout=90)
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
tw('detectando los cubos')
cubes = detect('antes')
for col in [a.base] + orden:
    if col not in cubes:
        fail(f'no encuentro un solo cubo {col}')
bxy, byaw, _ = cubes[a.base]
twin.update(origin_xy=[float(bxy[0]), float(bxy[1])], origin_yaw_deg=float(np.degrees(byaw)))
twin['parts'] = {names[0]: {'status': 'colocado', 'color': a.base}}
for nm, col in zip(names[1:], orden):
    twin['parts'][nm] = {'status': 'pendiente', 'color': col, 'pick_xy': [float(v) for v in cubes[col][0]]}
twin['inventory'] = [{'x': float(p[0]), 'y': float(p[1]), 'yaw': float(y), 'color': c, 'confident': True, 'bad': False,
                      'reachable': True, 'edge_mm': 30.0} for c, (p, y, _) in cubes.items()]

# plan completo antes de moverse
steps, seed = [], q0
for i, col in enumerate(orden):
    pxy, pyaw, _ = cubes[col]
    top = SIZE * (i + 2)                                   # cara de arriba de la torre al soltar este cubo
    base_ang = np.arctan2(pxy[1], pxy[0])
    pick = plan(pxy, [base_ang + np.radians(o) for o in (0, -90, 90, 180, -45, 45)], [SIZE + 0.02, SIZE - PRESS], seed)
    if pick is None:
        fail(f'sin IK para tomar el {col}')
    dyaw = (byaw - pyaw + np.pi / 4) % (np.pi / 2) - np.pi / 4    # giro que deja el cubo alineado con la base
    place = plan(bxy, [pick[1] + dyaw + k * np.pi / 2 for k in range(4)], [top + 0.02, top + GAP], pick[2][0])
    if place is None:
        fail(f'sin IK para dejar el {col}')
    print(f'plan {col}: tomar con giro {np.degrees(pick[1]):.0f}° (holgura {1000 * pick[0]:.0f} mm), dejar con giro '
          f'{np.degrees(place[1]):.0f}° sobre z {1000 * top:.0f} mm (holgura {1000 * place[0]:.0f} mm)', flush=True)
    if min(pick[0], place[0]) < 0.015:
        fail('plan sin holgura cámara-brazo')
    steps.append((col, pick, place, top))
    seed = place[2][0]
if not a.go:
    tw('plan listo (sin --go: no me muevo)', running=False)
    arm.disconnect()
    sys.exit(0)

arm.motion_enable(True)
arm.set_mode(0)
arm.set_state(0)
time.sleep(1)
for i, ((col, pick, place, top), nm) in enumerate(zip(steps, names[1:])):
    tw(f'{i + 1}/{len(steps)}: tomando el {col}', step=i + 1, active=nm, target=twin['parts'][nm]['pick_xy'])
    twin['parts'][nm]['status'] = 'recogiendo'
    joints(pick[2][0])
    z_to(SIZE + 0.02, 40)
    z_to(SIZE - PRESS, 15)
    arm.set_vacuum_gripper(True, wait=False, sync=False)
    time.sleep(1.2)
    tw(vacuum=True, carried=nm)
    z_to(SAFE)
    twin['parts'][nm]['status'] = 'trasladando'
    tw(f'{i + 1}/{len(steps)}: llevando el {col} a la torre', target=twin['origin_xy'])
    joints(place[2][0], floor=top + SIZE + 0.02)
    z_to(top + 0.02, 30)
    z_to(top + GAP, 8)
    arm.set_vacuum_gripper(False, wait=False, sync=False)
    time.sleep(1.2)
    twin['parts'][nm]['status'] = 'colocado'
    tw(f'{i + 1}/{len(steps)}: {col} colocado', vacuum=False, carried=None)
    z_to(SAFE, 30)
tw('volviendo a mirar la torre', active=None, target=None)
joints(q0)
after = detect('despues', heights=True)
for i, col in enumerate(orden):
    if col in after:
        p, y, h = after[col]
        e = 1000 * np.linalg.norm(p - bxy)
        dy = np.degrees((y - byaw + np.pi / 4) % (np.pi / 2) - np.pi / 4)
        print(f'{col}: a {e:.1f} mm del centro de la base, giro {dy:+.1f}°, alto {1000 * h:.0f} mm '
              f'(esperado {1000 * SIZE * (i + 2):.0f})', flush=True)
tw('torre terminada', running=False)
print('final err', arm.error_code, 'temps', arm.temperatures[:6])
arm.disconnect()
