#!/usr/bin/env python3
"""Mide qué entrega la profundidad de la Astra Pro Plus desde la pose actual (no mueve el robot).

    python3 depth_probe.py [--topic /astra_depth/depth/image_raw] [--frames 10]

Imprime: fracción de píxeles válidos, percentiles de distancia y validez por franjas de distancia.
Sirve para medir el mínimo real (datasheet: 0.6 m) poniendo la cámara a distintas alturas.
"""
import argparse
import time

import numpy as np
import rclpy
from sensor_msgs.msg import Image


def to_array(m: Image) -> np.ndarray:
    if m.encoding in ('16UC1', 'mono16'):
        a = np.frombuffer(m.data, np.uint16).reshape(m.height, m.width).astype(np.float64) / 1000.0
    elif m.encoding == '32FC1':
        a = np.frombuffer(m.data, np.float32).reshape(m.height, m.width).astype(np.float64)
    else:
        raise ValueError(f'encoding no soportado: {m.encoding}')
    return a


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--topic', default='/astra_depth/depth/image_raw')
    ap.add_argument('--frames', type=int, default=10)
    ap.add_argument('--timeout', type=float, default=15.0)
    a = ap.parse_args()
    rclpy.init()
    n = rclpy.create_node('depth_probe')
    frames = []
    n.create_subscription(Image, a.topic, lambda m: frames.append(to_array(m)), 5)
    t0 = time.time()
    while len(frames) < a.frames and time.time() - t0 < a.timeout:
        rclpy.spin_once(n, timeout_sec=0.2)
    if not frames:
        print(f'sin cuadros en {a.topic}')
        return
    d = np.stack(frames)
    valid = np.isfinite(d) & (d > 0)
    print(f'{len(frames)} cuadros {d.shape[2]}x{d.shape[1]}  válidos: {100 * valid.mean():.1f} %')
    v = d[valid]
    if v.size:
        p = np.percentile(v, [1, 5, 50, 95, 99])
        print('distancia (m) p1/p5/p50/p95/p99: ' + ' / '.join(f'{x:.3f}' for x in p))
        h, w = d.shape[1:]
        c = d[:, h // 2 - 20:h // 2 + 20, w // 2 - 20:w // 2 + 20]
        cv = c[np.isfinite(c) & (c > 0)]
        print(f'centro 40x40: válidos {100 * cv.size / c.size:.1f} %, mediana {np.median(cv) if cv.size else float("nan"):.3f} m, '
              f'std temporal {np.nanstd(np.where(c > 0, c, np.nan), axis=0).mean() * 1000:.1f} mm')
    n.destroy_node()
    rclpy.shutdown()


if __name__ == '__main__':
    main()
