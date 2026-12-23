#!/usr/bin/env python3
"""Mide una torre de cubos ajustando la silueta de cada cubo en imágenes RGB inclinadas (registradas por ChArUco).

    python3 medir_torre_rgb.py [--centro 300,-100] [--colores amarillo,rojo,celeste]
Usa las capturas que deja medir_torre_3d.py (diag/torre_3d/nube_*.npz: imagen BGR de cada vista). No mueve el
robot. Por vista: pose de la cámara respecto del ChArUco (PnP) y tablero -> base con las esquinas de la prueba
de la ventosa (cal A + zed2i_xy_correction). Cada cubo es una caja de 30 mm entre z = 30·(piso-1) y 30·piso; su
(x, y, giro) se ajusta maximizando el IoU entre la proyección de la caja (menos lo que tapa el cubo de arriba) y
la máscara de su color, en todas las vistas a la vez, de arriba hacia abajo. Guarda las vistas con las siluetas.
"""
import argparse
import glob
import json

import cv2
import numpy as np
import rclpy
import yaml
from scipy.optimize import minimize
from sensor_msgs.msg import CameraInfo

D = '/home/ubuntu/.ros/lite6_handeye/'
OUT = D + 'diag/torre_3d/'
ap = argparse.ArgumentParser()
ap.add_argument('--centro', default='300,-100')
ap.add_argument('--colores', default='amarillo,rojo,celeste')
ap.add_argument('--size', type=float, default=0.030)
a = ap.parse_args()
C = np.array([float(v) for v in a.centro.split(',')]) / 1000
cols = a.colores.split(',')
S = a.size
SC = 0.5                                              # escala de las máscaras (velocidad)

# K de la imagen rectificada
rclpy.init()
n = rclpy.create_node('medir_torre_rgb')
st = {}
n.create_subscription(CameraInfo, '/zed/zed_node/rgb/color/rect/camera_info', lambda m: st.update(i=m), 2)
while 'i' not in st:
    rclpy.spin_once(n, timeout_sec=0.1)
K = np.array(st['i'].k).reshape(3, 3)

# tablero -> base (igual que medir_torre_3d.py)
corr = yaml.safe_load(open(D + 'zed2i_xy_correction.yaml'))
DIC = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
BD = cv2.aruco.CharucoBoard_create(5, 7, 0.030, 0.022, DIC)
OBJ = np.asarray(BD.chessboardCorners, float)
EB = np.array(json.load(open(D + 'diag/verif_ventosa/esquinas.json'))['cals']['A']['esquinas'])
e = np.array(corr['b_mm']) + (np.array(corr['M']) @ (1000 * EB[:, :2] - np.array(corr['p0_mm'])).T).T
EB[:, :2] -= e / 1000
EB[:, 2] = 0.0
c0, c1 = OBJ.mean(0), EB.mean(0)
U, _, Vt = np.linalg.svd((OBJ - c0).T @ (EB - c1))
if np.linalg.det((U @ Vt).T) < 0:
    Vt[-1] *= -1
Rb = (U @ Vt).T
T_BB = np.eye(4)
T_BB[:3, :3], T_BB[:3, 3] = Rb, c1 - Rb @ c0

HSV = {'amarillo': [((18, 90, 80), (38, 255, 255))],
       'rojo': [((0, 110, 60), (8, 255, 255)), ((170, 110, 60), (180, 255, 255))],
       'celeste': [((92, 90, 60), (115, 255, 255))],
       'verde': [((62, 90, 60), (90, 255, 255))]}

views = []
for f in sorted(glob.glob(OUT + 'nube_*.npz')):
    bgr = np.load(f)['bgr']
    g = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    c, i, _ = cv2.aruco.detectMarkers(g, DIC)
    nn, cc, ci = cv2.aruco.interpolateCornersCharuco(c, i, g, BD)
    ok, rv, tv = cv2.aruco.estimatePoseCharucoBoard(cc, ci, BD, K, np.zeros(5), None, None)
    if not ok:
        print(f.split('/')[-1], 'sin ChArUco')
        continue
    Tcb = np.eye(4)
    Tcb[:3, :3], Tcb[:3, 3] = cv2.Rodrigues(rv)[0], tv.ravel()
    T_cam_base = Tcb @ np.linalg.inv(T_BB)
    reproj = cv2.projectPoints(OBJ[ci.ravel()], rv, tv, K, None)[0].reshape(-1, 2) - cc.reshape(-1, 2)
    if np.abs(reproj).mean() > 1.0:
        print(f'{f.split("/")[-1]}: PnP del ChArUco malo (reproyección {np.abs(reproj).mean():.1f} px), descarto la vista')
        continue
    small = cv2.resize(bgr, None, fx=SC, fy=SC, interpolation=cv2.INTER_AREA)
    hsv = cv2.cvtColor(small, cv2.COLOR_BGR2HSV)
    masks = {}
    for col in cols:
        m = np.zeros(hsv.shape[:2], np.uint8)
        for lo, hi in HSV[col]:
            m |= cv2.inRange(hsv, np.array(lo), np.array(hi))
        m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
        masks[col] = m > 0
    # región de la torre: cilindro de 45 mm de radio y 100 mm de alto alrededor del destino
    ang = np.linspace(0, 2 * np.pi, 24, endpoint=False)
    cyl = np.array([[C[0] + 0.045 * np.cos(t), C[1] + 0.045 * np.sin(t), z] for t in ang for z in (0.0, 0.1)])
    uv = SC * cv2.projectPoints(cyl, cv2.Rodrigues(T_cam_base[:3, :3])[0], T_cam_base[:3, 3], K, None)[0].reshape(-1, 2)
    x0, y0 = np.maximum(uv.min(0).astype(int), 0)
    x1, y1 = np.minimum(uv.max(0).astype(int), [hsv.shape[1] - 1, hsv.shape[0] - 1])
    roi = np.zeros(hsv.shape[:2], bool)
    roi[y0:y1, x0:x1] = True
    for col in cols:
        masks[col] &= roi
    views.append(dict(name=f.split('/')[-1][5:-4], bgr=bgr, T=T_cam_base, masks=masks, roi=(x0, y0, x1, y1),
                      rv=cv2.Rodrigues(T_cam_base[:3, :3])[0], tv=T_cam_base[:3, 3]))
    print(f'vista {views[-1]["name"]}: ChArUco {nn} esquinas, reproyección {np.abs(reproj).mean():.2f} px; '
          + ', '.join(f'{c_}: {masks[c_].sum()} px' for c_ in cols))


def box_mask(v, x, y, yaw, z0, z1):
    cy, sy = np.cos(yaw), np.sin(yaw)
    pts = np.array([[x + cy * u - sy * w, y + sy * u + cy * w, z] for u in (-S / 2, S / 2) for w in (-S / 2, S / 2)
                    for z in (z0, z1)])
    uv = SC * cv2.projectPoints(pts, v['rv'], v['tv'], K, None)[0].reshape(-1, 2)
    m = np.zeros(v['masks'][cols[0]].shape, np.uint8)
    cv2.fillConvexPoly(m, cv2.convexHull(uv.astype(np.float32)).astype(np.int32), 1)
    return m > 0


res = {}
above = None                                          # (x, y, yaw, z0, z1) del cubo de arriba ya ajustado
for i in reversed(range(len(cols))):
    col, z0, z1 = cols[i], i * S, (i + 1) * S

    def loss(p, col=col, z0=z0, z1=z1):
        x, y, yaw = C[0] + p[0] / 1000, C[1] + p[1] / 1000, np.radians(p[2])
        tot = 0.0
        for v in views:
            pred = box_mask(v, x, y, yaw, z0, z1)
            if above is not None:
                pred &= ~box_mask(v, *above)
            obs = v['masks'][col]
            u = (pred | obs).sum()
            tot += 1.0 - ((pred & obs).sum() / u if u else 0.0)
        return tot / len(views)

    best = None
    for y0_ in (0.0, 30.0, -30.0):                    # el giro tiene simetría de 90°: tres arranques
        r = minimize(loss, [0.0, 0.0, y0_], method='Nelder-Mead',
                     options=dict(initial_simplex=[[0, 0, y0_], [4, 0, y0_], [0, 4, y0_], [0, 0, y0_ + 8]],
                                  xatol=0.05, fatol=1e-4, maxiter=400))
        if best is None or r.fun < best.fun:
            best = r
    dx, dy, g = best.x
    res[col] = (dx, dy, ((g + 45) % 90) - 45, 1 - best.fun)
    above = (C[0] + dx / 1000, C[1] + dy / 1000, np.radians(g), z0, z1)
    print(f'piso {i + 1} {col:9s}: centro ({1000 * C[0] + dx:.1f}, {1000 * C[1] + dy:.1f}) mm | vs destino '
          f'({dx:+.1f}, {dy:+.1f}) = {np.hypot(dx, dy):.1f} mm | giro {res[col][2]:+.1f}° | IoU {res[col][3]:.3f}',
          flush=True)

b = res[cols[0]]
for col in cols[1:]:
    r_ = res[col]
    print(f'{col} respecto de {cols[0]}: ({r_[0] - b[0]:+.1f}, {r_[1] - b[1]:+.1f}) = '
          f'{np.hypot(r_[0] - b[0], r_[1] - b[1]):.1f} mm, giro {r_[2] - b[2]:+.1f}°')

# vistas anotadas: siluetas ajustadas sobre la imagen (recortadas a la torre)
for v in views:
    im = v['bgr'].copy()
    for i, col in enumerate(cols):
        dx, dy, g, _ = res[col]
        x, y, yaw = C[0] + dx / 1000, C[1] + dy / 1000, np.radians(g)
        cy, sy = np.cos(yaw), np.sin(yaw)
        for z in (i * S, (i + 1) * S):
            sq = np.array([[x + cy * u - sy * w, y + sy * u + cy * w, z] for u, w in
                           ((-S / 2, -S / 2), (S / 2, -S / 2), (S / 2, S / 2), (-S / 2, S / 2))])
            uv = cv2.projectPoints(sq, v['rv'], v['tv'], K, None)[0].reshape(-1, 2).astype(np.int32)
            cv2.polylines(im, [uv], True, (255, 0, 255), 2)
    tgt = np.array([[C[0], C[1], 0.0], [C[0], C[1], 0.09]])
    uv = cv2.projectPoints(tgt, v['rv'], v['tv'], K, None)[0].reshape(-1, 2).astype(np.int32)
    cv2.line(im, tuple(uv[0]), tuple(uv[1]), (0, 255, 0), 2)
    x0, y0, x1, y1 = (np.array(v['roi']) / SC).astype(int)
    cv2.imwrite(OUT + f'ajuste_{v["name"]}.jpg', im[max(0, y0 - 40):y1 + 40, max(0, x0 - 40):x1 + 40])
print('imágenes:', OUT + 'ajuste_*.jpg  (magenta: cubos ajustados; verde: eje del destino)')
