#!/usr/bin/env python3
"""Primera prueba de pick con la ventosa en el robot real, en la zona de recogida aprendida.

La pieza se detecta por diferencia con la foto de la zona vacía (zone_learn.py) desde la misma pose.
  real_pick_test.py detect          # mira la zona y detecta (solo se mueve a la pose de observación)
  real_pick_test.py pick [--corr] [--lado 0.029] [--max-res 8]   # detecta, agarra, levanta 10 cm, sostiene, vuelve a apoyar y suelta;
                                    # al final vuelve a detectar y mide cuánto se movió la pieza
Imagen anotada: docker/data/real_detect.png. --corr aplica xy_correction.yaml (extrapolado en esta zona).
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
from xarm_msgs.srv import VacuumGripperCtrl

from lite6_handeye import calib_io
from lite6_handeye import piece_detector as det
from lite6_handeye import pick_place as pp
from lite6_handeye.image_conv import image_to_numpy, to_bgr

D = '/home/ubuntu/.ros/lite6_handeye/'
def _opt(name, default):
    return float(sys.argv[sys.argv.index(name) + 1]) if name in sys.argv else default


TCP, TABLE_Z = 0.071, 0.0
SIZE = _opt('--lado', 0.029)            # cubo verde real: el ajuste da ~29 mm (30 nominal, bordes redondeados)
MAX_RES = _opt('--max-res', 8.0)        # px; el real no calza tan perfecto como la sim (3 px)
PRESS, LIFT, APPROACH, LIN, JV = 0.002, 0.10, 0.05, 0.02, 0.3
ZONE_SIZE = [0.08, 0.08]
J = [f'joint{i}' for i in range(1, 7)]
cmd = sys.argv[1] if len(sys.argv) > 1 else 'detect'
CORR = '--corr' in sys.argv

z = yaml.safe_load(open(D + 'zonas.yaml'))['recogida']
center = np.array(z['centro_mm']) / 1000
q_obs = np.array(z['observacion']['q_rad'])
ref = cv2.imread(D + z['observacion']['imagen_ref'])
X = calib_io.tf_dict_to_T(calib_io.load_result(D + 'lite6_zed_calib.yaml')['eef_to_optical'])

rclpy.init()
n = rclpy.create_node('real_pick_test')
st = {}
n.create_subscription(JointState, '/ufactory/joint_states',
                      lambda m: st.__setitem__('q', np.array([dict(zip(m.name, m.position))[j] for j in J])), 10)
n.create_subscription(Image, '/camera/color/image_raw', lambda m: st.__setitem__('img', m), 1)
n.create_subscription(CameraInfo, '/camera/color/camera_info', lambda m: st.__setitem__('info', m), 1)
t0 = time.time()
while not all(k in st for k in ('q', 'info')) and time.time() - t0 < 8:
    rclpy.spin_once(n, timeout_sec=0.05)
ac = ActionClient(n, FollowJointTrajectory, '/lite6_traj_controller/follow_joint_trajectory')
vac = n.create_client(VacuumGripperCtrl, '/ufactory/set_vacuum_gripper')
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
    spin(0.3)
    if r.result().result.error_code != 0:
        vacuum(False)
        sys.exit(f'movimiento falló: {r.result().result.error_string}')


def move_joint(q, floor):
    low = pp.min_tool_height(st['q'], q, TCP, samples=60)
    if low < floor:
        sys.exit(f'el traslado bajaría la herramienta a {1000 * low:.0f} mm; no muevo')
    run([q], [max(2.0, float(np.max(np.abs(q - st['q']))) / JV)])


def line(a, b, yaw, speed=LIN):
    qs = pp.line(a, b, yaw, st['q'], TCP)
    dt = np.linalg.norm(np.subtract(b, a)) / speed / len(qs)
    run(qs, [dt * (i + 1) for i in range(len(qs))])


def vacuum(on):
    vac.wait_for_service(5)
    f = vac.call_async(VacuumGripperCtrl.Request(on=on, wait=False, sync=False))
    rclpy.spin_until_future_complete(n, f)
    print(f'vacío {"ON" if on else "OFF"}: ret={f.result().ret}')


def up_from_here():
    tip = pp.tcp_xyz(st['q'], TCP)
    R = pp.lite6_fk(st['q'])[:3, :3]
    if R[2, 2] < -0.99 and tip[2] < TABLE_Z + SIZE + LIFT:
        line(tip, [tip[0], tip[1], TABLE_Z + SIZE + LIFT], float(np.arctan2(R[1, 0], R[0, 0])))


def detect(tag):
    up_from_here()
    move_joint(q_obs, TABLE_Z + SIZE + 0.03)
    spin(1.0)
    st.pop('img', None)
    while 'img' not in st:
        rclpy.spin_once(n, timeout_sec=0.05)
    spin(0.3)
    raw, enc = image_to_numpy(st['img'])
    bgr = to_bgr(raw, enc)
    T = pp.lite6_fk(st['q']) @ X
    roi = det.zone_mask(bgr.shape, T, K, Dd, center, ZONE_SIZE, TABLE_Z, margin=0.02)
    cnts, mask = det.segment_diff(bgr, ref, roi)
    found = det.detect_cubes_diff(bgr, ref, T, K, Dd, center, ZONE_SIZE, SIZE, TABLE_Z, max_residual_px=MAX_RES)
    vis = bgr.copy()
    vis[mask > 0] = (0.5 * vis[mask > 0] + [0, 0, 127]).astype(np.uint8)       # cambio = rojizo
    for c in cnts:
        cv2.polylines(vis, [c.astype(np.int32)], True, (0, 0, 255), 1)
    for d in found:
        sil = det.cube_silhouette((d['x'], d['y'], d['yaw']), SIZE, T, K, Dd)
        cv2.polylines(vis, [np.round(sil).astype(np.int32)], True, (255, 0, 255), 2)
        u, v = det.project([[d['x'], d['y'], TABLE_Z + SIZE]], T, K, Dd)[0]
        cv2.drawMarker(vis, (int(u), int(v)), (255, 0, 255), cv2.MARKER_CROSS, 30, 2)
    cv2.imwrite(D + f'real_detect_{tag}.png', vis)
    print(f'[{tag}] {len(cnts)} cambio(s), {len(found)} cubo(s): ' + '; '.join(
        f'x={1000 * d["x"]:.1f} y={1000 * d["y"]:.1f} mm giro {np.degrees(d["yaw"]):.1f}° '
        f'(residuo {d["residual_px"]:.2f} px)' for d in found))
    return found


found = detect('antes')
if cmd == 'detect' or not found:
    sys.exit(0 if found else 'no hay cubo detectado en la zona de recogida')
d = found[0]
x, y = d['x'], d['y']
if CORR:
    cy = yaml.safe_load(open(D + 'xy_correction.yaml'))
    e = np.array(cy['b_mm']) + np.array(cy['M']) @ (1000 * np.array([x, y]) - np.array(cy['p0_mm']))
    x, y = x - e[0] / 1000, y - e[1] / 1000
    print(f'corrección aplicada: dx={-e[0]:+.2f} dy={-e[1]:+.2f} mm')
top = TABLE_Z + SIZE
yaw = pp.wrap(np.arctan2(y, x))
seed = st['q'].copy()
seed[0] = yaw
q_above = pp.solve([x, y, top + APPROACH], yaw, seed, TCP)
move_joint(q_above, top + 0.02)
line([x, y, top + APPROACH], [x, y, top - PRESS], yaw)              # baja hasta comprimir 2 mm la copa
vacuum(True)
spin(0.8)
line([x, y, top - PRESS], [x, y, top + LIFT], yaw)                  # levanta 10 cm
print('levantado: mirá si el cubo está en la ventosa')
spin(2.0)
line([x, y, top + LIFT], [x, y, top + 0.001], yaw)                  # vuelve a apoyarlo
vacuum(False)
spin(0.8)
line([x, y, top + 0.001], [x, y, top + APPROACH], yaw)
after = detect('despues')
if after:
    a = after[0]
    print(f'el cubo se movió {1000 * np.hypot(a["x"] - d["x"], a["y"] - d["y"]):.1f} mm y '
          f'{np.degrees(pp.yaw_error(a["yaw"], d["yaw"])):.1f}° entre antes y después')
