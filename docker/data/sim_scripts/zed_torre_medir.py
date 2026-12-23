#!/usr/bin/env python3
"""Mide con la profundidad estéreo de la ZED cómo quedó una torre de cubos (captura de zed_probe.py).

    python3 zed_torre_medir.py --npz .../torre.npz --q <grados> --base x,y,giro [--pisos 3]
Se pasa a link_base con FK + X nominal; la altura sale del plano de la mesa medido y el xy se corrige con el
ArUco id 5, igual que la detección por color. Informa la cara de arriba de la torre (centro, giro, alto,
inclinación) contra la base y las caras de cada piso que se ven por los costados.
"""
import argparse
import os

import cv2
import numpy as np
import yaml

from lite6_handeye import pick_place as pp
from lite6_handeye import piece_detector as det
from zed_probe import fit_plane

D = '/home/ubuntu/.ros/lite6_handeye/'
ap = argparse.ArgumentParser()
ap.add_argument('--npz', required=True)
ap.add_argument('--q', required=True)
ap.add_argument('--base', required=True, help='x,y (mm), giro (°) de la base medidos antes del armado')
ap.add_argument('--pisos', type=int, default=3)
ap.add_argument('--size', type=float, default=0.030)
a = ap.parse_args()
z = np.load(os.path.expanduser(a.npz))
bgr, depth, K, Dd = z['bgr'], z['depth'].astype(float), z['K'], z['D']
X = np.eye(4)
X[:3, :3] = np.diag([-1.0, -1.0, 1.0])
X[:3, 3] = [0.060, -0.070, 0.040]
T = pp.lite6_fk(np.radians([float(v) for v in a.q.split(',')])) @ X
bx, by, byaw = [float(v) for v in a.base.split(',')]

# nube en la cámara, plano de la mesa (lo más lejano y dominante)
v, u = np.mgrid[0:depth.shape[0], 0:depth.shape[1]]
P = np.dstack([(u - K[0, 2]) * depth / K[0, 0], (v - K[1, 2]) * depth / K[1, 1], depth])
s = P[::8, ::8].reshape(-1, 3)
s = s[np.isfinite(s[:, 2]) & (s[:, 2] > 0.33) & (s[:, 2] < 0.6)]
n, d, _ = fit_plane(s)
if n[2] > 0:
    n, d = -n, -d
h = P @ n + d                                         # altura sobre la mesa medida, por píxel
T = T.copy()
T[:3, 3] += T[:3, :3] @ np.zeros(3)
T[2, 3] = abs(d)
pb = P @ T[:3, :3].T + T[:3, 3]

# corrección del ArUco (igual que zed_torre.py)
marker = np.array(yaml.safe_load(open(D + 'zonas.yaml'))['recogida']['centro_mm']) / 1000
g = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
dic = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
c, ids, _ = (cv2.aruco.ArucoDetector(dic).detectMarkers(g) if hasattr(cv2.aruco, 'ArucoDetector')
             else cv2.aruco.detectMarkers(g, dic))
ids = list(ids.ravel())
m = det.pixel_to_plane(c[ids.index(5)][0], T, K, Dd, 0.0)[:, :2]
e = m[1] - m[0]
rot = np.radians(-0.1) - np.arctan2(e[1], e[0])
R = np.array([[np.cos(rot), -np.sin(rot)], [np.sin(rot), np.cos(rot)]])
fix = lambda xy: marker + (np.asarray(xy) - m.mean(0)) @ R.T   # noqa: E731
print(f'mesa a {1000 * abs(d):.1f} mm de la lente; marcador corrige {1000 * (marker - m.mean(0))} mm {np.degrees(rot):+.2f}°')

near = np.isfinite(h) & (np.hypot(pb[..., 0] - bx / 1000, pb[..., 1] - by / 1000) < 0.06)
vis = bgr.copy()
for k in range(a.pisos, 0, -1):
    zt = k * a.size
    face = near & (np.abs(h - zt) < 0.004)
    face = cv2.morphologyEx(np.uint8(face), cv2.MORPH_OPEN, np.ones((5, 5), np.uint8)) > 0
    npx = int(face.sum())
    if npx < 200:
        print(f'piso {k} (cara a {1000 * zt:.0f} mm): no se ve ({npx} px)')
        continue
    pts = pb[face]
    xy = fix(pts[:, :2])
    (cx, cy), (l1, l2), ang = cv2.minAreaRect(np.float32(xy * 1000))
    yaw = (ang + 45) % 90 - 45
    # plano de la cara: inclinación respecto de la mesa
    Q = np.c_[xy, h[face]]
    nf, df, _ = fit_plane(Q)
    rms = float(np.sqrt(np.mean((Q @ nf + df) ** 2)))
    tilt = np.degrees(np.arccos(min(1.0, abs(nf[2]))))
    dyaw = (yaw - byaw + 45) % 90 - 45
    full = k == a.pisos
    print(f'piso {k} (cara a {1000 * zt:.0f} mm): alto medido {1000 * np.median(h[face]):.1f} mm, {npx} px, '
          f'inclinada {tilt:.1f}° (ruido {1000 * rms:.2f} mm)' + (
              f'\n  centro ({cx:.1f}, {cy:.1f}) mm = base {cx - bx:+.1f}, {cy - by:+.1f} mm '
              f'(total {np.hypot(cx - bx, cy - by):.1f} mm), giro {yaw:.1f}° = base {dyaw:+.1f}°, '
              f'lados {l1:.1f} x {l2:.1f} mm' if full else '  (solo se ve un borde: no da el centro)'))
    cnt, _ = cv2.findContours(np.uint8(face), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    cv2.drawContours(vis, cnt, -1, [(0, 255, 255), (0, 0, 255), (255, 0, 0)][k - 1], 3)
out = os.path.expanduser(a.npz).replace('.npz', '_medida.jpg')
cv2.imwrite(out, vis)
hm = cv2.applyColorMap(np.uint8(255 * np.clip(np.nan_to_num(h) / 0.10, 0, 1)), cv2.COLORMAP_TURBO)
hm[~np.isfinite(h)] = 0
cv2.imwrite(out.replace('_medida', '_alturas'), hm)
print(out)
