#!/usr/bin/env python3
"""Estima el alto de cada pieza (1 cubo o pila) desde la pose de observación de la zona de recogida.
No mueve el robot: debe estar ya en esa pose. Imagen anotada: docker/data/height_test.png.
  height_test.py [--lado 0.029]
"""
import sys

import cv2
import numpy as np
import rclpy
import yaml
from sensor_msgs.msg import CameraInfo, Image, JointState

from lite6_handeye import calib_io
from lite6_handeye import piece_detector as det
from lite6_handeye import pick_place as pp
from lite6_handeye.image_conv import image_to_numpy, to_bgr

D = '/home/ubuntu/.ros/lite6_handeye/'
SIZE = float(sys.argv[sys.argv.index('--lado') + 1]) if '--lado' in sys.argv else 0.029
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
if np.degrees(np.max(np.abs(st['q'] - q_obs))) > 0.5:
    sys.exit('el robot no está en la pose de observación de la zona de recogida')
K, Dd = np.array(st['info'].k).reshape(3, 3), np.array(st['info'].d)
raw, enc = image_to_numpy(st['img'])
bgr = to_bgr(raw, enc)
T = pp.lite6_fk(st['q']) @ X
found = det.detect_cubes_diff(bgr, ref, T, K, Dd, c, [0.30, 0.30], SIZE, 0.0, max_residual_px=8.0,
                              min_sat=70, fit_height=True)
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
