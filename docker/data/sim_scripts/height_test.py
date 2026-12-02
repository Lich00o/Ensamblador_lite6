#!/usr/bin/env python3
"""Estima el alto de cada pieza (1 cubo o pila) desde la pose de observación de la zona de recogida.
Sin --altura no mueve el robot (debe estar ya en esa pose). Con --altura sube la cámara a esa altura sobre el
ArUco (más campo de vista) y detecta solo por saturación (no hay foto de referencia desde ahí).
Imagen anotada: docker/data/height_test.png.
  height_test.py [--lado 0.029] [--altura 0.30]
"""
import sys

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
SIZE = float(sys.argv[sys.argv.index('--lado') + 1]) if '--lado' in sys.argv else 0.029
ALT = float(sys.argv[sys.argv.index('--altura') + 1]) if '--altura' in sys.argv else None
J = [f'joint{i}' for i in range(1, 7)]
z = yaml.safe_load(open(D + 'zonas.yaml'))['recogida']
c, q_obs = np.array(z['centro_mm']) / 1000, np.array(z['observacion']['q_rad'])
ref = cv2.imread(D + z['observacion']['imagen_ref'])
X = calib_io.tf_dict_to_T(calib_io.load_result(D + 'lite6_zed_calib.yaml')['eef_to_optical'])
rclpy.init()
n = rclpy.create_node('height_test')
st = {}
n.create_subscription(JointState, '/ufactory/joint_states',
                      lambda m: st.__setitem__('q', np.array([dict(zip(m.name, m.position))[j] for j in J])), 10)
n.create_subscription(Image, '/camera/color/image_raw', lambda m: st.__setitem__('img', m), 1)
n.create_subscription(CameraInfo, '/camera/color/camera_info', lambda m: st.__setitem__('info', m), 1)
while not all(k in st for k in ('q', 'info', 'img')):
    rclpy.spin_once(n, timeout_sec=0.05)
if ALT is None:
    if np.degrees(np.max(np.abs(st['q'] - q_obs))) > 0.5:
        sys.exit('el robot no está en la pose de observación de la zona de recogida')
else:
    T_eef = pp.lite6_fk(q_obs)                     # misma orientación, subida en z
    T_eef[2, 3] += ALT - float(z['observacion']['altura_m'])
    q_t, ok = pp.lite6_ik_6dof(T_eef, q_obs)
    if not ok or not pp.within_limits(q_t):
        sys.exit(f'sin IK para mirar desde {ALT:.2f} m')
    low = pp.min_tool_height(st['q'], q_t, 0.071, samples=60)
    if low < 0.08:
        sys.exit(f'el traslado bajaría la herramienta a {1000 * low:.0f} mm')
    ac = ActionClient(n, FollowJointTrajectory, '/lite6_traj_controller/follow_joint_trajectory')
    ac.wait_for_server(10)
    t = max(2.0, float(np.max(np.abs(q_t - st['q']))) / 0.3)
    g = FollowJointTrajectory.Goal()
    g.trajectory.joint_names = J
    g.trajectory.points = [JointTrajectoryPoint(positions=[float(v) for v in q_t],
                                                time_from_start=Duration(sec=int(t), nanosec=int((t % 1) * 1e9)))]
    f = ac.send_goal_async(g)
    rclpy.spin_until_future_complete(n, f)
    r = f.result().get_result_async()
    rclpy.spin_until_future_complete(n, r)
    if r.result().result.error_code != 0:
        sys.exit('movimiento falló: ' + r.result().result.error_string)
    t0 = n.get_clock().now()
    while (n.get_clock().now() - t0).nanoseconds < 1.5e9:
        rclpy.spin_once(n, timeout_sec=0.05)
    st.pop('img')
    while 'img' not in st:
        rclpy.spin_once(n, timeout_sec=0.05)
    print(f'cámara a {ALT:.2f} m sobre el ArUco')
K, Dd = np.array(st['info'].k).reshape(3, 3), np.array(st['info'].d)
raw, enc = image_to_numpy(st['img'])
bgr = to_bgr(raw, enc)
T = pp.lite6_fk(st['q']) @ X
found = det.detect_cubes_diff(bgr, ref if ALT is None else None, T, K, Dd, c, [0.40, 0.40], SIZE, 0.0,
                              max_residual_px=8.0, min_sat=70 if ALT is None else 120, fit_height=True)
vis = bgr.copy()
for f in found:
    sil = det.cube_silhouette((f['x'], f['y'], f['yaw']), SIZE, T, K, Dd, height=f['height'])
    cv2.polylines(vis, [np.round(sil).astype(np.int32)], True, (255, 0, 255), 2)
    u, v = det.project([[f['x'], f['y'], f['height']]], T, K, Dd)[0]
    cv2.putText(vis, f'{1000 * f["height"]:.0f} mm', (int(u) - 40, int(v)), cv2.FONT_HERSHEY_SIMPLEX, 0.8,
                (255, 0, 255), 2)
    print(f'pieza en x={1000 * f["x"]:.1f} y={1000 * f["y"]:.1f} mm: alto {1000 * f["height"]:.1f} mm '
          f'= {f["height"] / SIZE:.2f} cubos (residuo {f["residual_px"]:.1f} px)')
if not found:
    print('no detecté piezas')
cv2.imwrite(D + 'height_test.png', vis)
