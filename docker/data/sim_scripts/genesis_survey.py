#!/usr/bin/env python3
"""Barrido de la mesa pedido desde la app web sobre sim_genesis.launch.py: compara el centro interpretado de cada
cubo (el de la cuadrícula) con el verdadero. Uso (lo llama genesis_test.sh survey): genesis_survey.py archivo.usda salida
CUBES=cube_1:cian,cube_2:naranja: qué cubos poner. APP_ONLY=1: solo levanta la app, sin pedir el barrido (docker/start_app_genesis.sh). KEEP=1: al terminar deja la app abierta (puerto 8085 del contenedor) hasta Ctrl+C. TOL_MM: error máximo."""
import json
import os
import shutil
import signal
import subprocess
import sys
import time
import urllib.request

import numpy as np
import rclpy
from geometry_msgs.msg import PoseStamped
from rclpy.qos import DurabilityPolicy, QoSProfile
from std_msgs.msg import String

from lite6_handeye import sim_camera
from lite6_handeye.cube_survey import parse_piece_colors

usd, out = sys.argv[1], sys.argv[2]
tol = float(os.environ.get('TOL_MM', '5'))
URL = 'http://127.0.0.1:8085'
COLORS = parse_piece_colors(os.environ.get('CUBES', 'cube_1:verde,cube_2:rojo,cube_3:amarillo'))
PIECES = list(COLORS)
if os.environ.get('CAMERA', 'zed2i') == 'zed2i':        # caja de la cámara para el chequeo de autocolisión
    BOX = ['-p', f'camera_box_center:={list(sim_camera.ZED_BOX_CENTER)}', '-p', f'camera_box_size:={list(sim_camera.ZED_BOX_SIZE)}']
    if os.environ.get('COLOR_ONLY') != '1':
        BOX += ['-p', 'depth_topic:=/sim_camera/depth_image']
else:
    BOX = []
rclpy.init()
n = rclpy.create_node('genesis_survey')
got = {}
subs = [n.create_subscription(PoseStamped, f'/model/{p}/pose',
                              lambda m, p=p: got.update({p: (m.pose.position.x, m.pose.position.y)}), 5) for p in PIECES]
subs.append(n.create_subscription(String, '/robot_description', lambda m: got.update(urdf=m.data),
                                  QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL)))


def spin(seconds, until):
    t = time.time()
    while time.time() - t < seconds and not until():
        rclpy.spin_once(n, timeout_sec=0.1)
    return until()


def http(path, body=None):
    r = urllib.request.Request(URL + path, None if body is None else json.dumps(body).encode(),
                               {'Content-Type': 'application/json'})
    with urllib.request.urlopen(r, timeout=30) as f:
        return f.read()


def text(name):
    with open(os.path.join(out, name)) as f:
        return f.read()


if not spin(30, lambda: {'urdf', *PIECES} <= set(got)):
    sys.exit(f'faltan datos de la simulación: solo hay {sorted(got)}')
with open(os.path.join(out, 'twin_robot_description.urdf'), 'w') as f:
    f.write(got['urdf'])
procs = []


def start(name, *cmd):
    procs.append(subprocess.Popen(cmd, stdout=open(os.path.join(out, name), 'w'), stderr=subprocess.STDOUT,
                                  start_new_session=True))


code = 1
try:
    start('executor.log', 'ros2', 'run', 'lite6_handeye', 'assembly_executor', '--ros-args', '-p', f'data_dir:={out}/',
          '-p', 'calib_file:=sim_ground_truth.yaml', '-p', f'usd_path:={usd}', '-p', 'assembly_origin_xy:=[0.30, -0.10]',
          '-p', 'image_topic:=/sim_camera/image', '-p', 'camera_info_topic:=/sim_camera/camera_info',
          '-p', 'joint_vel:=0.6', '-p', 'lin_speed:=0.04', *BOX)
    start('web.log', 'python3', '-u', '-m', 'lite6_handeye.assembly_sim_web', '--live', '--sim', '--host', '0.0.0.0',
          '--usd', usd, '--data-dir', out)
    if not spin(90, lambda: 'barrido del área:' in text('executor.log')):
        sys.exit('el ejecutor no planificó el barrido:\n' + text('executor.log')[-3000:])
    if not spin(30, lambda: 'listo en' in text('web.log')):
        sys.exit('la web no arrancó:\n' + text('web.log')[-3000:])
    if os.environ.get('APP_ONLY') == '1':
        print('app lista; Ctrl+C para cerrar', flush=True)
        spin(1e9, lambda: False)
    print('app:', http('/api/survey', {'usd': usd}).decode(), flush=True)
    end = ('barrido del área: ', 'ABORTADO', 'error inesperado')
    n0 = text('executor.log').count(end[0])
    spin(300, lambda: text('executor.log').count(end[0]) > n0 or any(e in text('executor.log') for e in end[1:]))
    spin(2, lambda: False)
    print('\n'.join(ln.split(']: ', 1)[-1] for ln in text('executor.log').splitlines() if ']: ' in ln))
    scan = json.loads(http('/api/live'))['twin'].get('scan') or {}
    cubes = scan.get('cubes', [])
    ok = len(cubes) == len(PIECES)
    print(f'\n{len(cubes)} cubo(s) con cuadrícula en la app, {len(PIECES)} en la mesa')
    for p in PIECES:
        if not cubes:
            break
        c = min(cubes, key=lambda c: np.hypot(c['x'] - got[p][0], c['y'] - got[p][1]))
        e = 1000 * np.hypot(c['x'] - got[p][0], c['y'] - got[p][1])
        jpg = http('/api/scan/' + c['img'])
        good = e < tol and c['color'] == COLORS[p] and jpg[:2] == b'\xff\xd8'
        ok = ok and good
        print(f'  {"OK   " if good else "FALLA"} {p} {COLORS[p]} (visto como {c["color"]}): centro interpretado a {e:.2f} mm del verdadero, '
              f'ajuste {c["residual_px"]:.1f} px, alto {1000 * c["height"]:.0f} mm')
    shutil.copytree('/tmp/assembly_scan', os.path.join(out, 'barrido'), dirs_exist_ok=True)
    code = 0 if ok else 1
    print('OK' if ok else 'FALLA', flush=True)
    if os.environ.get('KEEP') == '1':
        print('app abierta; Ctrl+C para cerrar', flush=True)
        spin(1e9, lambda: False)
except KeyboardInterrupt:
    pass
finally:
    for p in procs:
        os.killpg(p.pid, signal.SIGINT)
    for p in procs:
        try:
            p.wait(5)
        except subprocess.TimeoutExpired:
            os.killpg(p.pid, signal.SIGKILL)
sys.exit(code)
