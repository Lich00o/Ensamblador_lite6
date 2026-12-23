#!/usr/bin/env python3
"""Compara, sobre una captura de zed_probe.py, dos detecciones de cubos (sin robot ni ROS):
  RGB   color + silueta: el mismo detector que usa el robot con la Orbbec (piece_detector)
  3D    profundidad: lo que sobresale de la mesa, sin usar color
    python3 zed_compare.py --q 55.6,27.225,112.014,0,84.789,100.6 [--npz .../zed_probe.npz]
"""
import argparse
import os

import cv2
import numpy as np

from lite6_handeye import cube_survey as cs
from lite6_handeye import pick_place as pp
from lite6_handeye import piece_detector as det
from zed_probe import fit_plane


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--npz', default='~/.ros/lite6_handeye/diag/zed_probe.npz')
    ap.add_argument('--q', required=True, help='articulaciones en grados de la captura')
    ap.add_argument('--x', default='0.060,-0.070,0.040', help='link_eef -> óptico (m), cámara girada 180° en z')
    ap.add_argument('--size', type=float, default=0.030)
    ap.add_argument('--roi', default='0.276,0.276,0.30', help='centro x, y y lado de la búsqueda (m)')
    a = ap.parse_args()
    path = os.path.expanduser(a.npz)
    z = np.load(path)
    bgr, depth, K, D = z['bgr'], z['depth'].astype(float), z['K'], z['D']
    X = np.eye(4)
    X[:3, :3] = np.diag([-1.0, -1.0, 1.0])
    X[:3, 3] = [float(v) for v in a.x.split(',')]
    T = pp.lite6_fk(np.radians([float(v) for v in a.q.split(',')])) @ X
    cx, cy, side = [float(v) for v in a.roi.split(',')]
    dbg = bgr.copy()

    # plano de la mesa medido (cm lejos de la cámara: < 0.6 m) -> altura de cada píxel sobre la mesa
    v, u = np.mgrid[0:depth.shape[0], 0:depth.shape[1]]
    P = np.dstack([(u - K[0, 2]) * depth / K[0, 0], (v - K[1, 2]) * depth / K[1, 1], depth])
    s = P[::8, ::8].reshape(-1, 3)
    s = s[np.isfinite(s[:, 2]) & (s[:, 2] < 0.6)]
    n, d, _ = fit_plane(s)
    if n[2] > 0:
        n, d = -n, -d                              # normal hacia la cámara
    h = P @ n + d
    table_z = T[2, 3] - abs(d)
    print(f'mesa medida: {abs(d) * 1000:.1f} mm bajo la lente; con X nominal quedaría en z = {1000 * table_z:+.1f} mm')
    T = T.copy()
    T[2, 3] = abs(d)                               # la mesa es z = 0: corrige solo la altura
    pb = P @ T[:3, :3].T + T[:3, 3]
    roi = (np.abs(pb[..., 0] - cx) < side / 2) & (np.abs(pb[..., 1] - cy) < side / 2)

    print('\nRGB (color + silueta)')
    rgb = []
    for hue in cs.HUE_CENTERS.values():
        rgb += det.detect_cubes_diff(bgr, None, T, K, D, (cx, cy), [side, side], a.size, 0.0,
                                     max_residual_px=20.0, min_sat=120, fit_height=True, hue=hue)
    rgb = cs.dedupe(rgb, a.size)
    for f in rgb:
        uv = det.project([[f['x'], f['y'], f['height']]], T, K, D)[0]
        f['color'] = cs.hue_to_color(det.dominant_hue(bgr, uv, r=6))[0]
        print(f"  {str(f['color']):9s} x {1000 * f['x']:6.1f} y {1000 * f['y']:6.1f} giro {np.degrees(f['yaw']):6.1f}° "
              f"alto {1000 * f['height']:5.1f} arista {1000 * f['edge_m']:5.1f} mm residuo {f['residual_px']:.1f} px")
        cv2.polylines(dbg, [det.cube_silhouette([f['x'], f['y'], f['yaw']], a.size, T, K, D, 0.0, f['height'])
                            .astype(np.int32)], True, (255, 255, 255), 2)

    print('3D (profundidad)')
    m = np.uint8(roi & np.isfinite(h) & (h > 0.6 * a.size) & (h < 0.2)) * 255
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    k, lab, st, _ = cv2.connectedComponentsWithStats(m)
    d3 = []
    for i in range(1, k):
        if st[i, cv2.CC_STAT_AREA] < 300:
            continue
        w = lab == i
        top = np.median(h[w])
        t = w & (np.abs(h - top) < 0.004)
        q = np.float32(pb[t][:, :2] * 1000)
        (x, y), (l1, l2), ang = cv2.minAreaRect(q)
        yaw = (ang + 45) % 90 - 45
        uv = det.project([[x / 1000, y / 1000, top]], T, K, D)[0]
        col = cs.hue_to_color(det.dominant_hue(bgr, uv, r=6))[0]
        d3.append((x, y))
        print(f'  {str(col):9s} x {x:6.1f} y {y:6.1f} giro {yaw:6.1f}° alto {1000 * top:5.1f} '
              f'aristas {l1:4.1f} x {l2:4.1f} mm ruido cara {1000 * np.std(h[t]):.2f} mm')
        c, _ = cv2.findContours(np.uint8(t), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        cv2.drawContours(dbg, c, -1, (255, 0, 255), 2)
    print('diferencia 3D - RGB por cubo (mm):')
    for f in rgb:
        if d3:
            e = min(((x - 1000 * f['x'], y - 1000 * f['y']) for x, y in d3), key=lambda e: np.hypot(*e))
            print(f"  {f['color']}: dx {e[0]:+.1f} dy {e[1]:+.1f}")
    cv2.imwrite(path.replace('.npz', '_compare.png'), dbg)
    rel = np.uint8(255 * np.clip(np.nan_to_num(h, nan=0) / 0.04, 0, 1))
    hm = cv2.applyColorMap(rel, cv2.COLORMAP_TURBO)
    hm[~np.isfinite(h)] = 0
    cv2.imwrite(path.replace('.npz', '_alturas.png'), hm)


if __name__ == '__main__':
    main()
