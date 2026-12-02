#!/usr/bin/env python3
"""Experimento de estrategias de pick & place en simulación (para correr de noche).

Recorre una grilla de configuraciones del nodo /pick_place (altura de observación, segunda mirada
sobre cada pieza, velocidades) con y sin un error de calibración como el del robot real. En cada
pasada hace una prueba por configuración (piezas al azar en la zona de recogida + una ronda), así
todas acumulan muestras parejas aunque se corte antes. Guarda cada transferencia en un CSV; el
ranking lo hace analyze_pick_experiments.py.

Requiere la sim (pick_place.sdf) y ROS_DOMAIN_ID de la sim. Uso (en lite6_gpu):
  [GRID=acotada] pick_experiments.py @<epoch fin>   |   pick_experiments.py <pasadas>
Si el nodo pick_place no corre, lo lanza (y lo relanza si se cae).
"""

import csv
import itertools
import json
import os
import subprocess
import sys
import time

import numpy as np
import rclpy
from rcl_interfaces.msg import Parameter, ParameterType, ParameterValue
from rcl_interfaces.srv import SetParameters
from std_msgs.msg import String
from std_srvs.srv import Trigger

CFG = '/ws/src/lite6_handeye/config'
OUT_DIR = os.path.expanduser('~/.ros/lite6_handeye/experiments')
# error de calibración parecido al hand-eye real (1.93 mm / 0.29° RMS): [x y z (m) roll pitch yaw (°)]
CALIB = {'perfecta': [0.0] * 6, 'real': [0.0012, -0.0012, 0.0009, 0.20, -0.15, 0.15]}
GRIDS = {
    'completa': {'observe_height_m': [0.20, 0.25, 0.30], 'refine_observe': [False, True],
                 'linear_speed': [0.05, 0.10], 'joint_speed': [0.8, 1.5], 'calib': list(CALIB)},
    # 2026-12-02: 1.5 rad/s descartado (aborta el controlador); con calibración perfecta todo da ~0.1 mm
    'acotada': {'observe_height_m': [0.20, 0.25, 0.30], 'refine_observe': [False, True],
                'linear_speed': [0.05, 0.10], 'joint_speed': [0.8], 'calib': ['real']},
}
GRID = GRIDS[os.environ.get('GRID', 'completa')]


def configs():
    keys = list(GRID)
    for vals in itertools.product(*(GRID[k] for k in keys)):
        yield dict(zip(keys, vals))


def cfg_id(c):
    return (f"h{int(c['observe_height_m'] * 100)}_{'ref' if c['refine_observe'] else 'una'}_"
            f"lv{int(c['linear_speed'] * 100)}_jv{c['joint_speed']}_{c['calib']}")


def randomize(n=int(os.environ.get('N_PIECES', '1'))):
    """Cubos al azar dentro del interior del marco de recogida (centro (0.270, 0.2375), 84 x 109 mm)."""
    rng = np.random.default_rng()
    while True:
        xy = rng.uniform([-0.025, -0.037], [0.025, 0.037], (n, 2))
        if n < 2 or min(np.linalg.norm(xy[i] - xy[j]) for i in range(n) for j in range(i + 1, n)) >= 0.045:
            break
    for i, ((x, y), a) in enumerate(zip(xy, rng.uniform(-np.pi, np.pi, n))):
        req = (f'name: "cube_{i + 1}", position: {{x: {0.270 + x:.4f}, y: {0.2375 + y:.4f}, z: 0.0155}}, '
               f'orientation: {{z: {np.sin(a / 2):.5f}, w: {np.cos(a / 2):.5f}}}')
        subprocess.run(['gz', 'service', '-s', '/world/pick_place/set_pose', '--reqtype', 'gz.msgs.Pose',
                        '--reptype', 'gz.msgs.Boolean', '--timeout', '2000', '--req', req],
                       capture_output=True, timeout=10)


def ensure_node():
    if subprocess.run(['pgrep', '-f', 'pick_place --ros-args'], capture_output=True).returncode == 0:
        return
    if os.path.exists('/tmp/pp.log'):
        os.rename('/tmp/pp.log', time.strftime('/tmp/pp.log.%H%M%S'))
    print(time.strftime('%T'), 'lanzando pick_place', flush=True)
    subprocess.Popen(['ros2', 'run', 'lite6_handeye', 'pick_place', '--ros-args',
                      '--params-file', f'{CFG}/lite6_handeye.yaml', '--params-file', f'{CFG}/pick_place_sim.yaml',
                      '-p', 'rounds:=1'], stdout=open('/tmp/pp.log', 'w'), stderr=subprocess.STDOUT,
                     stdin=subprocess.DEVNULL, start_new_session=True)
    time.sleep(8)


def param(name, v):
    pv = ParameterValue()
    if isinstance(v, bool):
        pv.type, pv.bool_value = ParameterType.PARAMETER_BOOL, v
    elif isinstance(v, float):
        pv.type, pv.double_value = ParameterType.PARAMETER_DOUBLE, v
    else:
        pv.type, pv.double_array_value = ParameterType.PARAMETER_DOUBLE_ARRAY, [float(x) for x in v]
    return Parameter(name=name, value=pv)


def main():
    arg = sys.argv[1] if len(sys.argv) > 1 else '1'
    end = float(arg[1:]) if arg.startswith('@') else None
    passes = 10 ** 6 if end else int(arg)
    os.makedirs(OUT_DIR, exist_ok=True)
    path = os.path.join(OUT_DIR, time.strftime('pick_%Y%m%d_%H%M.csv'))
    rclpy.init()
    n = rclpy.create_node('pick_experiments')
    results = []
    n.create_subscription(String, '/pick_place/results', lambda m: results.append(json.loads(m.data)), 50)
    setp = n.create_client(SetParameters, '/pick_place/set_parameters')
    run = n.create_client(Trigger, '/pick_place/run')
    fields = ['t', 'pass', 'cfg', 'observe_height_m', 'refine_observe', 'linear_speed', 'joint_speed', 'calib',
              'run_ok', 'run_msg', 'phase', 'piece', 'xy_mm', 'z_mm', 'yaw_deg', 'time_s', 'grasp_err_mm']
    with open(path, 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for p in range(passes):
            for c in configs():
                if end and time.time() >= end:
                    print('hora de fin', flush=True)
                    return
                ensure_node()
                if not (setp.wait_for_service(timeout_sec=20) and run.wait_for_service(timeout_sec=20)):
                    print(time.strftime('%T'), 'pick_place no responde; sigo', flush=True)
                    subprocess.run(['pkill', '-f', 'pick_place --ros-args'])
                    continue
                params = [param(k, float(v) if not isinstance(v, bool) else v)
                          for k, v in c.items() if k != 'calib'] + [param('calib_perturb', CALIB[c['calib']])]
                f1 = setp.call_async(SetParameters.Request(parameters=params))
                rclpy.spin_until_future_complete(n, f1, timeout_sec=10)
                randomize()
                time.sleep(2)
                results.clear()
                f2 = run.call_async(Trigger.Request())
                rclpy.spin_until_future_complete(n, f2, timeout_sec=900)
                t_end = time.time() + 1.0
                while time.time() < t_end:
                    rclpy.spin_once(n, timeout_sec=0.1)
                r = f2.result()
                ok, msg = (r.success, r.message) if r else (False, 'sin respuesta (timeout)')
                base = {'t': time.strftime('%T'), 'pass': p + 1, 'cfg': cfg_id(c), 'run_ok': ok, 'run_msg': msg, **c}
                for x in results or [{}]:
                    w.writerow({**base, **{k: x.get(k) for k in ('phase', 'piece', 'xy_mm', 'z_mm', 'yaw_deg',
                                                                  'time_s', 'grasp_err_mm')}})
                f.flush()
                print(f"{base['t']} pasada {p + 1} {cfg_id(c)}: {'OK' if ok else 'FALLA'} {msg[:110]}", flush=True)
    rclpy.shutdown()


if __name__ == '__main__':
    main()
