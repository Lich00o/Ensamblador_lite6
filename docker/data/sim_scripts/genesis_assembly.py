#!/usr/bin/env python3
"""Arma un USD con assembly_executor sobre sim_genesis.launch.py y mide dónde quedó cada cubo.
Uso (lo llama genesis_test.sh assembly): genesis_assembly.py archivo.usda directorio_salida
Variables: ORIGIN='[0.30, -0.10]', JOINT_VEL (rad/s), LIN_SPEED (m/s): los valores por defecto del ejecutor son
0.3 y 0.02; aquí se usa el doble para acortar la prueba. TOL_MM: error máximo por pieza. PIECE_COLORS: como el
parámetro piece_colors del ejecutor."""
import json
import os
import signal
import subprocess
import sys
import time

import numpy as np
import rclpy
from geometry_msgs.msg import PoseStamped
from rclpy.qos import DurabilityPolicy, QoSProfile
from std_msgs.msg import String
from std_srvs.srv import Trigger

from lite6_handeye import assembly_exec as aex, sim_camera
from lite6_handeye.transforms import T_from_ros_pose

usd, out = sys.argv[1], sys.argv[2]
origin = os.environ.get('ORIGIN', '[0.30, -0.10]')
tol = float(os.environ.get('TOL_MM', '5'))
PIECES = ['cube_1', 'cube_2', 'cube_3']
if os.environ.get('CAMERA', 'zed2i') == 'zed2i':        # caja de la cámara para el chequeo de autocolisión
    BOX = ['-p', f'camera_box_center:={list(sim_camera.ZED_BOX_CENTER)}', '-p', f'camera_box_size:={list(sim_camera.ZED_BOX_SIZE)}']
    if os.environ.get('COLOR_ONLY') != '1':
        BOX += ['-p', 'depth_topic:=/sim_camera/depth_image']
else:
    BOX = []
rclpy.init()
n = rclpy.create_node('genesis_assembly')
got = {}
n.create_subscription(String, '/robot_description', lambda m: got.update(urdf=m.data),
                      QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL))
subs = [n.create_subscription(PoseStamped, f'/model/{p}/pose', lambda m, p=p: got.update({p: T_from_ros_pose(m.pose)}), 5)
        for p in PIECES]


def spin(seconds, until=lambda: False):
    t = time.time()
    while time.time() - t < seconds and not until():
        rclpy.spin_once(n, timeout_sec=0.1)
    return until()


if not spin(30, lambda: {'urdf', *PIECES} <= set(got)):
    sys.exit(f'faltan datos de la simulación: solo hay {sorted(got)}')
with open(os.path.join(out, 'twin_robot_description.urdf'), 'w') as f:     # chequeo de autocolisión del ejecutor
    f.write(got['urdf'])
log_path = os.path.join(out, 'executor.log')
log = open(log_path, 'w')
ex = subprocess.Popen(
    ['ros2', 'run', 'lite6_handeye', 'assembly_executor', '--ros-args', '-p', f'data_dir:={out}/',
     '-p', 'calib_file:=sim_ground_truth.yaml', '-p', f'usd_path:={usd}', '-p', f'assembly_origin_xy:={origin}',
     '-p', 'image_topic:=/sim_camera/image', '-p', 'camera_info_topic:=/sim_camera/camera_info',
     '-p', f'piece_colors:={os.environ.get("PIECE_COLORS", "cubo_izq:rojo,cubo_der:verde,cubo_sup:amarillo")}',
     '-p', f'joint_vel:={os.environ.get("JOINT_VEL", "0.6")}', '-p', f'lin_speed:={os.environ.get("LIN_SPEED", "0.04")}', *BOX],
    stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
code = 1
try:
    cli = n.create_client(Trigger, '/assembly_executor/assemble')
    if not cli.wait_for_service(60):
        sys.exit(f'assembly_executor no arrancó:\n{open(log_path).read()[-3000:]}')
    # el ejecutor planifica el barrido (~10 s) cuando le llega camera_info: antes de eso, abortaría
    if not spin(90, lambda: 'barrido del área:' in open(log_path).read()):
        sys.exit(f'el ejecutor no recibió camera_info:\n{open(log_path).read()[-3000:]}')
    f = cli.call_async(Trigger.Request())
    rclpy.spin_until_future_complete(n, f)
    print(f.result().message, flush=True)
    t0 = time.time()
    end = ('ensamble completado', 'ABORTADO', 'error inesperado')
    spin(900, lambda: any(e in open(log_path).read() for e in end) or ex.poll() is not None)
    text = open(log_path).read()
    print('\n'.join(ln.split(']: ', 1)[-1] for ln in text.splitlines() if ']: ' in ln))
    done = 'ensamble completado' in text
    spin(3.0)
    A = {p: got[p].copy() for p in PIECES}
    spin(2.0)
    steps, _ = aex.build_steps(usd, origin_xy=tuple(json.loads(origin)), table_z=0.0)
    print(f'\nresultado tras {time.time() - t0:.0f} s (poses verdaderas de la simulación):')
    ok, left = done, set(PIECES)
    for s in steps:
        target = np.array([*s.target_xy, s.target_top_z - 0.015])
        p = min(left, key=lambda k: np.linalg.norm(got[k][:3, 3] - target))
        left.remove(p)
        e = 1000 * (got[p][:3, 3] - target)
        tilt = np.degrees(np.arccos(np.clip(np.abs(got[p][:3, :3]).max(axis=1)[2], -1, 1)))
        moved = 1000 * np.linalg.norm(got[p][:3, 3] - A[p][:3, 3])
        good = np.hypot(e[0], e[1]) < tol and abs(e[2]) < 1.5 and tilt < 1 and moved < 0.1
        ok = ok and good
        print(f'  {"OK   " if good else "FALLA"} {s.name}: {p}, error xy {np.hypot(e[0], e[1]):.2f} mm, z {e[2]:+.2f} mm, '
              f'inclinación {tilt:.2f}°, movimiento en 2 s {moved:.3f} mm')
    print('OK: pirámide armada y estable' if ok else 'FALLA')
    code = 0 if ok else 1
finally:
    os.killpg(ex.pid, signal.SIGINT)
    try:
        ex.wait(5)
    except subprocess.TimeoutExpired:
        os.killpg(ex.pid, signal.SIGKILL)
sys.exit(code)
