#!/usr/bin/env python3
"""Verifica sim_genesis.launch.py en marcha (mundo pick_place.sdf, cube_1..cube_3): control articular y TF,
ventosa y cámara. Termina con código 0 si todo cumple. Lo lanza genesis_test.sh; a mano:
  python3 genesis_check.py [control] [ventosa] [camara]      (sin argumentos: las tres)"""
import os
import sys
import threading
import time

import cv2
import numpy as np
import rclpy
from builtin_interfaces.msg import Duration
from control_msgs.action import FollowJointTrajectory
from geometry_msgs.msg import PoseStamped
from rclpy.action import ActionClient
from rclpy.executors import SingleThreadedExecutor
from rclpy.parameter import Parameter
from rclpy.time import Time
from rosgraph_msgs.msg import Clock
from sensor_msgs.msg import CameraInfo, Image, JointState, PointCloud2
from tf2_ros import Buffer, TransformListener
from trajectory_msgs.msg import JointTrajectoryPoint
from xarm_msgs.srv import GetInt16, VacuumGripperCtrl

from lite6_handeye import calib_io, cube_survey as cs, pick_place as pp, piece_detector as det
from lite6_handeye.charuco import BoardConfig, CharucoPoseEstimator
from lite6_handeye.image_conv import image_to_numpy, to_bgr
from lite6_handeye.person_tracker import lite6_fk, lite6_ik_6dof
from lite6_handeye.sim_vacuum import TCP_OFFSET_M
from lite6_handeye.transforms import (T_from_ros_pose, T_from_ros_transform, T_from_xyz_rpy, inv_T,
                                      rotation_angle)

GT = os.environ.get('SIM_GT', os.path.expanduser('~/.ros/lite6_handeye/sim_ground_truth.yaml'))
J = [f'joint{i}' for i in range(1, 7)]
READY = np.array([0.0, 0.2, 1.0, 0.0, 0.8, 0.0])
PIECES = {'cube_1': 'verde', 'cube_2': 'rojo', 'cube_3': 'amarillo'}
SIZE = 0.03

rclpy.init()
n = rclpy.create_node('genesis_check', parameter_overrides=[Parameter('use_sim_time', value=True)])
last, count, fails = {}, {}, []


def sub(msg, topic, key, depth=10):
    def cb(m):
        last[key] = m
        count[key] = count.get(key, 0) + 1
    return n.create_subscription(msg, topic, cb, depth)


subs = [sub(Clock, '/clock', 'clock', 100), sub(JointState, '/joint_states', 'js', 100),
        sub(JointState, '/ufactory/joint_states', 'js_uf', 100), sub(CameraInfo, '/sim_camera/camera_info', 'info')]
subs += [sub(PoseStamped, f'/model/{p}/pose', p) for p in PIECES]
tf = Buffer()
listener = TransformListener(tf, n)
ac = ActionClient(n, FollowJointTrajectory, '/lite6_traj_controller/follow_joint_trajectory')
vset = n.create_client(VacuumGripperCtrl, '/ufactory/set_vacuum_gripper')
vget = n.create_client(GetInt16, '/ufactory/get_vacuum_gripper')
ex = SingleThreadedExecutor()
ex.add_node(n)
threading.Thread(target=ex.spin, daemon=True).start()


def check(ok, text):
    print(('  OK    ' if ok else '  FALLA ') + text, flush=True)
    if not ok:
        fails.append(text)


def wait(fut, timeout=40.0):
    t = time.time()
    while not fut.done():
        if time.time() - t > timeout:
            raise TimeoutError
        time.sleep(0.005)
    return fut.result()


def q():
    return np.array([dict(zip(last['js'].name, last['js'].position))[j] for j in J])


def send(qs, times):
    g = FollowJointTrajectory.Goal()
    g.trajectory.joint_names = J
    for p, t in zip(qs, times):
        g.trajectory.points.append(JointTrajectoryPoint(positions=[float(v) for v in p], time_from_start=Duration(
            sec=int(t), nanosec=int((t % 1) * 1e9))))
    return wait(ac.send_goal_async(g))


def move(qs, times):
    r = wait(send(qs, times).get_result_async())
    if r.result.error_code:
        raise RuntimeError(r.result.error_string)
    return r


def joint_move(dst, vel=0.8):
    move([dst], [max(1.0, float(np.abs(dst - q()).max()) / vel)])


def line(a, b, yaw, speed=0.05):
    qs = pp.line(a, b, yaw, q(), TCP_OFFSET_M)
    dt = float(np.linalg.norm(np.subtract(b, a))) / speed / len(qs)
    move(qs, [dt * (i + 1) for i in range(len(qs))])


def piece(name):
    time.sleep(0.15)
    return T_from_ros_pose(last[name].pose)


def control():
    print('Control articular, reloj y TF')
    c0, s0, t0 = dict(count), last['clock'].clock, time.time()
    time.sleep(3.0)
    dt = time.time() - t0
    s1 = last['clock'].clock
    sim = (s1.sec - s0.sec) + 1e-9 * (s1.nanosec - s0.nanosec)
    hz = {k: (count[k] - c0[k]) / sim for k in ('js', 'js_uf', 'cube_1')}
    check(sim / dt > 0.8, f'tiempo real x{sim / dt:.2f}')
    check(95 <= hz['js'] <= 205 and 95 <= hz['js_uf'] <= 205, f'/joint_states a {hz["js"]:.0f} Hz (simulados)')
    check(25 <= hz['cube_1'] <= 35, f'/model/cube_1/pose a {hz["cube_1"]:.0f} Hz')
    goal = np.array([0.5, 0.4, 1.3, 0.3, 0.9, -0.6])
    r = move([READY + 0.5 * (goal - READY), goal], [1.0, 2.0])
    e0 = float(np.degrees(np.abs(q() - goal).max()))
    time.sleep(1.0)
    err = float(np.degrees(np.abs(q() - goal).max()))
    check(r.status == 4 and err < 0.05,
          f'trayectoria SUCCEEDED (estado {r.status}), error máx. {err:.4f}° (al terminar {e0:.3f}°)')
    chain = ['world', 'link_base', *[f'link{i}' for i in range(1, 7)], 'link_eef', 'suction_tcp', 'sim_camera_gt']
    missing = [f for f in chain if not tf.can_transform('world', f, Time())]
    check(not missing, 'TF world -> link_base -> ... -> link_eef' + (f', faltan {missing}' if missing else ''))
    T = T_from_ros_transform(tf.lookup_transform('world', 'link_eef', Time()).transform)
    e = 1000 * float(np.linalg.norm(T[:3, 3] - lite6_fk(q())[:3, 3]))
    check(e < 0.5, f'link_eef en TF vs cinemática directa: {e:.3f} mm')
    far = np.array([*READY[:5], np.radians(195.0)])       # el ejecutor usa J6 hasta 200°
    joint_move(far, 2.0)
    check(np.degrees(np.abs(q() - far).max()) < 0.5, 'J6 llega a 195°')
    joint_move(goal, 2.0)
    gh = send([READY], [4.0])
    time.sleep(1.0)
    wait(gh.cancel_goal_async())
    st = wait(gh.get_result_async()).status
    time.sleep(0.2)
    a = q()
    time.sleep(0.5)
    check(st == 5 and np.abs(q() - a).max() < 1e-3 and np.abs(a - READY).max() > 0.05,
          f'cancelación: estado {st}, queda quieto a mitad de camino')
    bad = FollowJointTrajectory.Goal()
    bad.trajectory.joint_names = J[:3]
    check(not wait(ac.send_goal_async(bad)).accepted, 'rechaza una trayectoria con articulaciones faltantes')
    joint_move(READY)


def ventosa():
    print('Ventosa: cube_1 a la zona de armado')
    T0 = piece('cube_1')
    x, y, z = T0[:3, 3]
    top, yaw = z + SIZE / 2, float(np.arctan2(y, x))
    r = wait(vset.call_async(VacuumGripperCtrl.Request(on=True)))
    held = wait(vget.call_async(GetInt16.Request())).data
    check(r.ret == 0 and held == 0, 'encendida en el aire no agarra nada')
    wait(vset.call_async(VacuumGripperCtrl.Request(on=False)))
    seed = np.radians([0, 10, 60, 0, 50, 0])
    seed[0] = yaw
    joint_move(pp.solve([x, y, top + 0.06], yaw, seed, TCP_OFFSET_M))
    line([x, y, top + 0.06], [x, y, top], yaw)
    wait(vset.call_async(VacuumGripperCtrl.Request(on=True)))
    line([x, y, top], [x, y, top + 0.10], yaw)
    time.sleep(0.3)
    T1 = piece('cube_1')
    tcp = (lite6_fk(q()) @ [0, 0, TCP_OFFSET_M, 1])[:3]
    held = wait(vget.call_async(GetInt16.Request())).data
    up, gap = 1000 * (T1[2, 3] - z), 1000 * np.linalg.norm(T1[:3, 3] - tcp + [0, 0, SIZE / 2])
    check(held == 1, f'get_vacuum_gripper.data = {held}')
    check(abs(up - 100) < 2 and gap < 2, f'subió {up:.1f} mm con el TCP (separación {gap:.2f} mm)')
    dst = np.array([0.265, -0.23])
    yaw2 = float(np.arctan2(dst[1], dst[0]))
    seed = q()
    seed[0] = yaw2
    joint_move(pp.solve([*dst, SIZE + 0.10], yaw2, seed, TCP_OFFSET_M))
    line([*dst, SIZE + 0.10], [*dst, SIZE + 0.005], yaw2)
    wait(vset.call_async(VacuumGripperCtrl.Request(on=False)))
    line([*dst, SIZE + 0.005], [*dst, SIZE + 0.08], yaw2)
    time.sleep(0.5)
    A = piece('cube_1')
    time.sleep(1.0)
    B = piece('cube_1')
    exy = 1000 * float(np.hypot(*(B[:2, 3] - dst)))
    check(wait(vget.call_async(GetInt16.Request())).data == 0, 'soltó la pieza')
    check(abs(B[2, 3] - SIZE / 2) < 5e-4 and np.linalg.norm(B[:3, 3] - A[:3, 3]) < 1e-4 and exy < 3,
          f'cayó y quedó quieta en la zona de armado (error {exy:.2f} mm, z {1000 * B[2, 3]:.2f} mm)')
    joint_move(READY)


def look(X, xy, h, off):
    """Cámara a h sobre xy. Devuelve (imagen BGR, T_base_óptico con la pose de TF en el instante de la imagen)."""
    yaw = float(np.arctan2(xy[1], xy[0]))
    seed = np.array([yaw, 0.6, 1.36, 0.0, 0.76, yaw + off])
    qd, ok = lite6_ik_6dof(det.observe_eef_pose(xy, h, X, 0.0, yaw + off), seed)
    if not ok or not pp.within_limits(qd):
        return None
    joint_move(pp.unwind(qd, q()))
    time.sleep(0.3)
    c = count.get('img', 0)
    while count.get('img', 0) < c + 2:
        time.sleep(0.01)
    m = last['img']
    time.sleep(0.1)
    T = T_from_ros_transform(tf.lookup_transform('link_base', 'link_eef', Time.from_msg(m.header.stamp)).transform)
    return to_bgr(*image_to_numpy(m)), T @ X


def camara():
    print('Cámara de la muñeca')
    subs.extend([sub(Image, '/sim_camera/image', 'img', 5), sub(PoseStamped, '/charuco_detector/board_pose', 'board'),
                 sub(PointCloud2, '/sim_depth/points', 'cloud', 2), sub(Image, '/sim_camera/depth_image', 'dimg', 2)])
    X = calib_io.tf_dict_to_T(calib_io.load_result(GT)['eef_to_optical'])
    K, D = np.array(last['info'].k).reshape(3, 3), np.array(last['info'].d)
    joint_move(READY)
    board = np.array([0.296, -0.004])
    img, T = look(X, board, 0.30, 0.0)
    r = CharucoPoseEstimator(BoardConfig()).estimate(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), K, D, 8)
    check(r is not None and r.reproj_rmse_px < 1.0,
          f'ChArUco: reproyección {r.reproj_rmse_px:.3f} px' if r else 'ChArUco no detectado')
    c = count.get('board', 0)
    time.sleep(1.0)
    check(count.get('board', 0) > c, f'charuco_detector publica board_pose ({count.get("board", 0) - c} en 1 s)')
    W = T_from_xyz_rpy([0.296, -0.004, 0.0005], [0, 0, 0.0122]) @ T_from_xyz_rpy([-0.075, 0.105, 0], [np.pi, 0, 0])
    E = inv_T(W) @ T @ T_from_ros_pose(last['board'].pose)
    check(np.linalg.norm(E[:3, 3]) < 0.001 and np.degrees(rotation_angle(E[:3, :3])) < 0.3,
          f'pose del tablero vs mundo: {1000 * np.linalg.norm(E[:3, 3]):.2f} mm, '
          f'{np.degrees(rotation_angle(E[:3, :3])):.3f}°')
    d = last['dimg']
    dep = np.frombuffer(d.data, np.float32).reshape(d.height, d.width)
    u, v = det.project([[*board, 0.0]], T, K, D)[0]
    z = (inv_T(T) @ [*board, 0.0, 1.0])[2]
    check(abs(dep[int(round(v)), int(round(u))] - z) < 0.002, f'profundidad registrada en el tablero: {1000 * z:.0f} mm')
    # la nube no mide a menos de cloud_min_range: se compara con la mesa y el suelo que quedan más lejos
    joint_move(np.array([0.0, -0.3, 0.6, 0.0, 0.35, 0.0]))
    time.sleep(0.6)
    m = last['cloud']
    raw = np.frombuffer(m.data, np.float32).reshape(-1, 4)[:, :3]
    pts = raw[np.isfinite(raw).all(1)]
    Tc = T_from_ros_transform(tf.lookup_transform('world', 'sim_camera_gt', Time.from_msg(m.header.stamp)).transform)
    zw = (Tc @ np.c_[pts, np.ones(len(pts))].T)[2]
    on = np.minimum(np.abs(zw), np.abs(zw + 0.75)) < 0.003
    check(len(pts) > 1000 and pts[:, 0].min() >= 0.6 and on.mean() > 0.9,
          f'nube: {len(pts)} puntos, mínimo {pts[:, 0].min():.2f} m, {100 * on.mean():.0f} % sobre la mesa o el suelo')
    # inventario como assembly_executor: una vista aérea por cubo, segmentando color por color
    for name, color in PIECES.items():
        Tp = piece(name)
        xy = Tp[:2, 3]
        view = next((s for s in (look(X, xy + [0.01, 0.01], h, o) for h in (0.385, 0.34, 0.30)
                                 for o in (-np.pi / 2, 0.0, np.pi / 2)) if s is not None), None)
        if view is None:
            check(False, f'{name}: sin IK para la vista aérea')
            continue
        img, T = view
        found = []
        for hue in cs.HUE_CENTERS.values():
            found += det.detect_cubes_diff(img, None, T, K, D, xy, [0.12, 0.12], SIZE, 0.0, max_residual_px=16.0,
                                           min_sat=120, fit_height=True, hue=hue)
        found = cs.dedupe(found, SIZE)
        hues = [det.dominant_hue(img, det.project([[f['x'], f['y'], f['height']]], T, K, D)[0], r=6) for f in found]
        inv = [c for c in cs.build_inventory(found, hues, SIZE, 0.42) if np.hypot(c['x'] - xy[0], c['y'] - xy[1]) < SIZE]
        if len(inv) != 1:
            check(False, f'{name}: {len(inv)} detecciones')
            continue
        c = inv[0]
        e = 1000 * float(np.hypot(c['x'] - xy[0], c['y'] - xy[1]))
        ey = np.degrees(pp.yaw_error(c['yaw'], np.arctan2(Tp[1, 0], Tp[0, 0])))
        check(c['color'] == color and e < 3 and abs(ey) < 5 and c['layers'] == 1,
              f'{name}: color {c["color"]} (tono {c["hue"]:.0f}), error {e:.2f} mm, giro {ey:+.1f}°, '
              f'alto {1000 * c["height"]:.1f} mm, residuo {c["residual_px"]:.1f} px')
    joint_move(READY)


t0 = time.time()
while not {'clock', 'js', 'js_uf', 'info', *PIECES} <= set(last) or not ac.server_is_ready() or not vset.service_is_ready():
    if time.time() - t0 > 60:
        sys.exit(f'la simulación no está lista: solo llegó {sorted(last)}')
    time.sleep(0.2)
tests = {'control': control, 'ventosa': ventosa, 'camara': camara}
for name in sys.argv[1:] or tests:
    try:
        tests[name]()
    except Exception as e:  # noqa: BLE001
        check(False, f'{name}: {e!r}')
print('TODO OK' if not fails else f'{len(fails)} FALLA(S)', flush=True)
os._exit(1 if fails else 0)
