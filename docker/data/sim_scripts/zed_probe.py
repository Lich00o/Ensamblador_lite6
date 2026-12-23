#!/usr/bin/env python3
"""Mide la ZED 2i con el robot quieto (no mueve nada): RGB, profundidad, ruido y planitud de la mesa.

Dentro de lite6_gpu, con docker/zed2i/start_zed2i.sh corriendo:
    python3 zed_probe.py [--frames 20] [--out ~/.ros/lite6_handeye/diag/zed_probe]
Guarda <out>.npz (rgb, mediana de profundidad, K, joints), <out>_rgb.png y <out>_depth.png.
"""
import argparse
import os
import time

import cv2
import numpy as np
import rclpy
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import CameraInfo, Image, JointState

from lite6_handeye.image_conv import image_to_numpy, to_bgr


def fit_plane(p, iters=300, tol=0.004, seed=0):
    """RANSAC + mínimos cuadrados: normal, d, máscara de inliers."""
    rng = np.random.default_rng(seed)
    best = None
    for _ in range(iters):
        a, b, c = p[rng.choice(len(p), 3, replace=False)]
        n = np.cross(b - a, c - a)
        if np.linalg.norm(n) < 1e-9:
            continue
        n /= np.linalg.norm(n)
        ok = np.abs((p - a) @ n) < tol
        if best is None or ok.sum() > best.sum():
            best = ok
    q = p[best]
    c = q.mean(0)
    n = np.linalg.svd(q - c, full_matrices=False)[2][2]
    return n, -n @ c, np.abs((p - c) @ n) < tol


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--frames', type=int, default=20)
    ap.add_argument('--out', default='~/.ros/lite6_handeye/diag/zed_probe')
    a = ap.parse_args()
    out = os.path.expanduser(a.out)
    os.makedirs(os.path.dirname(out), exist_ok=True)
    rclpy.init()
    n = rclpy.create_node('zed_probe')
    r = {'d': [], 't_rgb': [], 't_d': []}

    def on_rgb(m):
        r['rgb'] = m
        r['t_rgb'].append(time.time())

    def on_depth(m):
        r['d'].append(np.frombuffer(m.data, np.float32).reshape(m.height, m.width))
        r['t_d'].append(time.time())
        r['frame'] = m.header.frame_id

    Z = '/zed/zed_node/'
    n.create_subscription(Image, Z + 'rgb/color/rect/image', on_rgb, qos_profile_sensor_data)
    n.create_subscription(Image, Z + 'depth/depth_registered', on_depth, qos_profile_sensor_data)
    n.create_subscription(CameraInfo, Z + 'rgb/color/rect/camera_info', lambda m: r.update(info=m),
                          qos_profile_sensor_data)
    n.create_subscription(JointState, '/ufactory/joint_states', lambda m: r.update(js=m), 10)
    t0 = time.time()
    while time.time() - t0 < 30 and not (len(r['d']) >= a.frames and 'rgb' in r and 'info' in r):
        rclpy.spin_once(n, timeout_sec=0.1)
    if not r['d'] or 'rgb' not in r or 'info' not in r:
        raise SystemExit(f"faltan datos: profundidad={len(r['d'])} rgb={'rgb' in r} info={'info' in r}")
    hz = {k: (len(r[k]) - 1) / (r[k][-1] - r[k][0]) if len(r[k]) > 1 else float('nan') for k in ('t_rgb', 't_d')}

    bgr = to_bgr(*image_to_numpy(r['rgb']))
    K = np.array(r['info'].k).reshape(3, 3)
    d = np.stack(r['d'])
    d = np.where(np.isfinite(d) & (d > 0), d, np.nan)
    valid = np.isfinite(d).mean(0)
    with np.errstate(all='ignore'):
        import warnings
        warnings.simplefilter('ignore')
        med, std = np.nanmedian(d, 0), np.nanstd(d, 0)
    js = r.get('js')
    np.savez_compressed(out + '.npz', bgr=bgr, depth=med.astype(np.float32), K=K, D=np.array(r['info'].d),
                        q=np.array(js.position) if js else np.array([]), names=np.array(js.name if js else []))
    cv2.imwrite(out + '_rgb.png', bgr)
    lo, hi = np.nanpercentile(med, [2, 98])
    vis = np.uint8(255 * np.clip((np.nan_to_num(med, nan=lo) - lo) / max(hi - lo, 1e-6), 0, 1))
    vis = cv2.applyColorMap(vis, cv2.COLORMAP_TURBO)
    vis[~np.isfinite(med)] = 0
    cv2.imwrite(out + '_depth.png', vis)

    print(f"RGB {bgr.shape[1]}x{bgr.shape[0]} {r['rgb'].encoding} {hz['t_rgb']:.1f} Hz | profundidad "
          f"{d.shape[2]}x{d.shape[1]} {hz['t_d']:.1f} Hz marco {r['frame']} | fx {K[0, 0]:.1f}")
    print(f"válidos {100 * valid.mean():.1f} % | rango p2-p98 {lo:.3f}-{hi:.3f} m | "
          f"ruido temporal mediano {1000 * np.nanmedian(std):.2f} mm")
    v, u = np.mgrid[0:med.shape[0]:6, 0:med.shape[1]:6]
    z = med[::6, ::6]
    ok = np.isfinite(z) & (z < 1.0)
    if ok.sum() > 500:
        p = np.c_[(u[ok] - K[0, 2]) * z[ok] / K[0, 0], (v[ok] - K[1, 2]) * z[ok] / K[1, 1], z[ok]]
        nrm, off, inl = fit_plane(p)
        res = p[inl] @ nrm + off
        print(f"plano dominante (<1 m): {100 * inl.mean():.0f} % de los puntos, distancia {abs(off):.4f} m, "
              f"inclinación {np.degrees(np.arccos(abs(nrm[2]))):.1f}°, residuo RMS {1000 * res.std():.2f} mm")
    print('joints:', dict(zip(js.name, np.round(np.degrees(js.position), 1))) if js else 'sin joint_states')
    rclpy.shutdown()


if __name__ == '__main__':
    main()
