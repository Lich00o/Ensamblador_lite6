#!/usr/bin/env python3
"""Mide el ángulo eje óptico -> objetivo que usa la zona muerta del person_tracker, en vivo.

Uso (en lite6_gpu, con el tracker corriendo):
  measure_deadband.py <segundos> [--select-nearest]

Graba el mismo ángulo que compara la zona muerta (objetivo del Kalman vs eje óptico de la cámara
según /ufactory/joint_states interpolado al stamp del objetivo) y si el brazo se está moviendo.
- Con el seguimiento en pausa (robot quieto) el ángulo es ruido de detección + balanceo de la
  persona: simula cuántos arranques daría cada par (entrada, salida) de zona muerta.
- Con el seguimiento activo mide el error de apuntado y los arranques reales del brazo.
"""
import json
import sys
import time

import numpy as np
import rclpy
from geometry_msgs.msg import PointStamped
from sensor_msgs.msg import JointState
from std_msgs.msg import Int32, String

from lite6_handeye import calib_io
from lite6_handeye.person_tracker import lite6_fk

DUR = float(sys.argv[1])
X = calib_io.tf_dict_to_T(calib_io.load_result(
    '/home/ubuntu/.ros/lite6_handeye/lite6_zed_calib.yaml')['eef_to_optical'])
J = [f'joint{i}' for i in range(1, 7)]
CANDIDATES = [(5.0, 2.0), (4.0, 1.5), (3.0, 1.0), (2.5, 1.0), (2.0, 0.5), (1.5, 0.5)]

rclpy.init()
n = rclpy.create_node('measure_deadband')
stamp = lambda h: h.stamp.sec + h.stamp.nanosec * 1e-9  # noqa: E731
js_t, js_q, tgt, ids = [], [], [], []


def on_js(m):
    d = dict(zip(m.name, m.position))
    js_t.append(stamp(m.header))
    js_q.append([d[j] for j in J])


n.create_subscription(JointState, '/ufactory/joint_states', on_js, 500)
n.create_subscription(PointStamped, '/person_tracker/target_point',
                      lambda m: tgt.append((stamp(m.header), m.point.x, m.point.y, m.point.z)), 100)
n.create_subscription(String, '/person_tracker/tracks',
                      lambda m: ids.append(json.loads(m.data).get('target')), 50)
pub_sel = n.create_publisher(Int32, '/person_tracker/select_target', 10)

t0 = time.time()
while time.time() - t0 < 3.0:                      # discovery + historial de articulaciones
    rclpy.spin_once(n, timeout_sec=0.05)
if '--select-nearest' in sys.argv:
    pub_sel.publish(Int32(data=-1))                # -1 = la persona más cercana
    t1 = time.time()
    while time.time() - t1 < 1.5:
        rclpy.spin_once(n, timeout_sec=0.05)
tgt.clear(); ids.clear()
t0 = time.time()
while time.time() - t0 < DUR:
    rclpy.spin_once(n, timeout_sec=0.05)
n.destroy_node()
rclpy.try_shutdown()

if len(tgt) < 10:
    sys.exit(f'solo {len(tgt)} muestras del objetivo: ¿hay objetivo elegido y visible?')
tj, qj = np.array(js_t), np.array(js_q)
order = np.argsort(tj); tj, qj = tj[order], qj[order]
T = np.array([x[0] for x in tgt])
P = np.array([x[1:] for x in tgt])
keep = (T >= tj[0]) & (T <= tj[-1])
T, P = T[keep], P[keep]
q = np.stack([np.interp(T, tj, qj[:, k]) for k in range(6)], 1)
ang = []
for qq, p in zip(q, P):
    Tc = lite6_fk(qq) @ X
    v = p - Tc[:3, 3]
    ang.append(np.degrees(np.arccos(np.clip(Tc[:3, 2] @ v / max(np.linalg.norm(v), 1e-6), -1, 1))))
ang = np.array(ang)
dur = T[-1] - T[0]
# brazo en movimiento: velocidad articular máx > 1 °/s, derivando sobre 0.1 s (a 150 Hz la derivada
# cuadro a cuadro es ruido de cuantización del encoder); arranques = tramos quietos de >= 0.2 s
# seguidos de movimiento
tu = np.arange(tj[0], tj[-1], 0.02)
qu = np.stack([np.interp(tu, tj, qj[:, k]) for k in range(6)], 1)
vel = np.degrees(np.abs(qu[5:] - qu[:-5]) / 0.1).max(1)
moving = vel > 1.0
starts, still = 0, 0
for m in moving:
    if m and still >= 10:
        starts += 1
    still = 0 if m else still + 1
frac_moving = float(moving.mean())
switches = sum(1 for a, b in zip(ids, ids[1:]) if a != b)

print(f'muestras {len(ang)} en {dur:.1f} s ({len(ang)/dur:.1f} Hz) | objetivo IDs {sorted(set(i for i in ids if i is not None))}, '
      f'cambios de ID {switches}')
print(f'ángulo eje->objetivo: media {ang.mean():.2f}°  mediana {np.median(ang):.2f}°  p95 {np.percentile(ang, 95):.2f}°  '
      f'máx {ang.max():.2f}°')
d = np.diff(ang)
print(f'ruido cuadro a cuadro (std de Δángulo / √2): {d.std() / np.sqrt(2):.2f}°   '
      f'std del ángulo: {ang.std():.2f}°')
print(f'brazo moviéndose {100 * frac_moving:.0f} % del tiempo, {starts} arranques ({60 * starts / dur:.1f}/min)')
mov_at_tgt = np.interp(T, tu[5:], moving.astype(float)) > 0.5
if mov_at_tgt.any() and not mov_at_tgt.all():
    print(f'ángulo con el brazo moviéndose: media {ang[mov_at_tgt].mean():.2f}° | '
          f'quieto: media {ang[~mov_at_tgt].mean():.2f}°')
print('simulación de zona muerta sobre esta serie (arranques/min si el brazo no corrigiera):')
for e, x in CANDIDATES:
    c, k = False, 0
    for a in ang:
        if c and a < x:
            c = False
        elif not c and a > e:
            c = True
            k += 1
    print(f'  entrada {e:.1f}° / salida {x:.1f}°: {60 * k / dur:5.1f} arranques/min, fuera de zona '
          f'{100 * np.mean(ang > e):.0f} % de los cuadros')
