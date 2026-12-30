"""Cubos por su forma 3D: el color no interviene en encontrarlos ni en medirlos, solo los etiqueta (sin ROS).

  1. `find_seeds`: con la profundidad, lo que sobresale de la mesa como un cubo (o una pila). Da posición
     aproximada, giro y alto.
  2. `refine`: con la imagen, separa ese objeto de lo que lo rodea (GrabCut, partiendo de la huella 3D) y ajusta
     la silueta de un cubo de tamaño y alto conocidos. Da el centro fino. Sirve también sin profundidad si ya
     se sabe dónde está el cubo (vista de cerca, a menos del mínimo de la ZED).
  3. `label`: color de la cara superior. Un cubo de color desconocido queda igual medido.

Por qué no se usa la x, y de la profundidad como resultado: un 1 % de error de distancia a 0.3 m del eje son 3 mm,
y junto a cada objeto hay una franja que solo ve un lente (~10 mm), donde el borde de la profundidad no es fiable.
Los píxeles se llevan a la mesa con la cinemática y el alto, no con la distancia medida.
"""
from __future__ import annotations

import cv2
import numpy as np

from lite6_handeye import piece_detector as det

ZED_BASELINE_M = 0.12
ZED_MIN_M = 0.30             # hoja de datos de la ZED 2i (2.1 mm)
MIN_CONTRAST = 6.0           # Lab: diferencia mínima cubo-entorno para creer la silueta


def blind_px(fx, dist_m, baseline=ZED_BASELINE_M):
    """Columnas de la izquierda de la imagen que el lente derecho no ve a esa distancia: sin profundidad."""
    return fx * baseline / dist_m


def height_map(depth, T, K, table_z, area=None, step=2):
    """(x, y, h) por píxel (cada `step`): posición en la base y altura sobre el plano de la mesa medido en la misma
    foto (así se cancela el sesgo de la profundidad y el error de altura de la calibración)."""
    d = np.asarray(depth, np.float32)[::step, ::step]
    v, u = np.mgrid[0:depth.shape[0]:step, 0:depth.shape[1]:step].astype(np.float32)
    d = np.where(np.isfinite(d) & (d > 0.05) & (d < 3.0), d, np.nan)
    P = np.dstack([(u - K[0, 2]) / K[0, 0] * d, (v - K[1, 2]) / K[1, 1] * d, d]) @ T[:3, :3].T.astype(np.float32) \
        + T[:3, 3].astype(np.float32)
    x, y, z = P[..., 0], P[..., 1], P[..., 2]
    m = np.abs(z - table_z) < 0.015
    if area is not None:
        m &= area[::step, ::step] > 0
    if np.count_nonzero(m) < 500:
        return x, y, None
    A = np.c_[x[m], y[m], np.ones(np.count_nonzero(m))][::7].astype(float)
    b = z[m][::7].astype(float)
    c = np.array([0.0, 0.0, np.median(b)])
    for tol in (0.008, 0.004, 0.004):
        k = np.abs(b - A @ c) < tol
        if np.count_nonzero(k) < 50:
            return x, y, None
        c = np.linalg.lstsq(A[k], b[k], rcond=None)[0]
    return x, y, z - (c[0] * x + c[1] * y + c[2]).astype(np.float32)


def _rect(p, z):
    (x, y), (a, b), ang = cv2.minAreaRect(np.float32(1000 * p))
    return x / 1000, y / 1000, a / 1000, b / 1000, float((np.radians(ang) + np.pi / 4) % (np.pi / 2) - np.pi / 4)


def find_seeds(depth, T, K, D, size, table_z, area, step=2):
    """(semillas, descartes). Semilla: {x, y, yaw, height (medido), layers}. area: máscara uint8 de la foto que cuenta."""
    _, _, h = height_map(depth, T, K, table_z, area, step)
    if h is None:
        return [], ['no se ve la mesa con la profundidad']
    m = (np.nan_to_num(h, nan=0.0) > 0.5 * size) & (np.nan_to_num(h, nan=0.0) < 5.5 * size) & (area[::step, ::step] > 0)
    m = cv2.morphologyEx(m.astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    n, lab, st, _ = cv2.connectedComponentsWithStats(m)
    px = size * K[0, 0] / T[2, 3] / step                  # lado de un cubo en píxeles, aprox.
    out, bad = [], []
    for i in range(1, n):
        if st[i, cv2.CC_STAT_AREA] < 0.25 * px * px:
            continue
        w = lab == i
        top = float(np.percentile(h[w], 60))
        face = w & (np.abs(h - top) < 0.2 * size)
        if np.count_nonzero(face) < 0.2 * px * px:
            continue
        height = float(np.median(h[face]))
        v, u = np.nonzero(face)
        p = det.pixel_to_plane(np.c_[u, v] * step, T, K, D, table_z + height)[:, :2]
        x, y, a, b, yaw = _rect(p, height)
        where = f'({1000 * x:.0f}, {1000 * y:.0f}) mm, {1000 * max(a, b):.0f} x {1000 * min(a, b):.0f} x {1000 * height:.0f} mm'
        k = height / size
        if min(a, b) < 0.55 * size or abs(k - round(k)) > 0.3:
            bad.append(where)
            continue
        cell = (T[2, 3] - table_z - height) / K[0, 0] * step
        count = max(1, int(round(len(p) * cell * cell / size ** 2)))   # cubos pegados: una sola mancha
        if count == 1 and max(a, b) > 1.7 * size:
            bad.append(where)
            continue
        groups = [p]
        if count > 1:
            crit = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 50, 1e-5)
            cv2.setRNGSeed(0)
            g = cv2.kmeans(np.float32(p), count, None, crit, 5, cv2.KMEANS_PP_CENTERS)[1].ravel()
            groups = [p[g == j] for j in range(count)]
        for q in groups:
            x, y, a, b, yq = _rect(q, height)
            if count > 1 and (max(a, b) > 1.7 * size or min(a, b) < 0.55 * size):   # mancha que no se parte en cuadrados
                bad.append(f'({1000 * x:.0f}, {1000 * y:.0f}) mm, trozo de {1000 * max(a, b):.0f} x {1000 * min(a, b):.0f} '
                           f'x {1000 * height:.0f} mm')
                continue
            out.append({'x': x, 'y': y, 'yaw': yaw if count > 1 else yq, 'height': height, 'layers': int(round(k))})
    return out, bad


def _mask(shape, f, size, T, K, D, table_z, off, grow=0.0):
    """Silueta del cubo f, agrandada `grow` m por lado."""
    sil = det.cube_silhouette((f['x'], f['y'], f['yaw']), size + 2 * grow, T, K, D, table_z, f['height'] + max(grow, 0.0))
    m = np.zeros(shape[:2], np.uint8)
    cv2.fillConvexPoly(m, np.round(sil - off).astype(np.int32), 1)
    return m


def refine(bgr, seed, others, size, T, K, D, table_z=0.0, passes=(0.006, 0.0035)):
    """Centro fino de un cubo cuya posición aproximada se conoce (error <= ~6 mm). None si queda fuera de la foto.
    `others`: los demás cubos, que cuentan como fondo. Devuelve el mismo dict que piece_detector.detect_cubes_diff,
    más 'contrast' (Lab, cubo contra su entorno)."""
    f = {**seed, 'height': float(seed['height'])}
    f['height'] = size * max(1, round(f['height'] / size))         # el alto medido confirma; el nominal es más exacto
    ih, iw = bgr.shape[:2]
    lab = None
    for grow in passes:
        sil = det.cube_silhouette((f['x'], f['y'], f['yaw']), size + 4 * grow, T, K, D, table_z, f['height'])
        if not np.all(np.isfinite(sil)):
            return None
        x0, y0 = np.floor(sil.min(axis=0)).astype(int) - 12
        x1, y1 = np.ceil(sil.max(axis=0)).astype(int) + 12
        if x0 < 0 or y0 < 0 or x1 > iw or y1 > ih:
            x0, y0, x1, y1 = max(x0, 0), max(y0, 0), min(x1, iw), min(y1, ih)
            if x1 - x0 < 30 or y1 - y0 < 30:
                return None
        off = np.array([x0, y0], float)
        crop = cv2.GaussianBlur(bgr[y0:y1, x0:x1], (3, 3), 0)
        near = _mask(crop.shape, f, size, T, K, D, table_z, off, grow)
        core = _mask(crop.shape, f, size, T, K, D, table_z, off, -grow)
        g = np.where(core > 0, cv2.GC_FGD, np.where(near > 0, cv2.GC_PR_BGD, cv2.GC_BGD)).astype(np.uint8)
        g[(near > 0) & (core == 0) & (_mask(crop.shape, f, size, T, K, D, table_z, off) > 0)] = cv2.GC_PR_FGD
        for o in others:
            if np.hypot(o['x'] - f['x'], o['y'] - f['y']) > 0.5 * size:
                g[(_mask(crop.shape, o, size, T, K, D, table_z, off, -0.002) > 0) & (core == 0)] = cv2.GC_BGD
        if not (g == cv2.GC_BGD).any() or not (g == cv2.GC_FGD).any():
            return None
        cv2.setRNGSeed(0)
        cv2.grabCut(crop, g, None, np.zeros((1, 65)), np.zeros((1, 65)), 4, cv2.GC_INIT_WITH_MASK)
        m = np.uint8((g == cv2.GC_FGD) | (g == cv2.GC_PR_FGD))
        m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
        cnts, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        if not cnts:
            return None
        c = (max(cnts, key=cv2.contourArea).reshape(-1, 2) + off).astype(np.float32)
        if len(c) < 20:
            return None
        pose, res = det.fit_cube(c, size, T, K, D, table_z, height=f['height'])
        lab = cv2.cvtColor(crop, cv2.COLOR_BGR2LAB).astype(np.float32)
        ring = (near > 0) & (cv2.dilate(m, np.ones((5, 5), np.uint8)) == 0)
        inner = cv2.erode(m, np.ones((5, 5), np.uint8)) > 0
        contrast = float(np.linalg.norm(np.median(lab[inner], axis=0) - np.median(lab[ring], axis=0))) \
            if ring.any() and inner.any() else 0.0
        f.update(x=float(pose[0]), y=float(pose[1]), yaw=float(pose[2]), residual_px=float(res), contour=c,
                 contrast=contrast)
    f['edge_m'] = det.edge_estimate(f['contour'], (f['x'], f['y'], f['yaw']), size, T, K, D, table_z, f['height'])
    return f


def top_rgb(bgr, f, size, T, K, D, table_z=0.0):
    """Color (r, g, b en 0-1) de la cara superior tal como lo ve la cámara. None si no se ve."""
    h = size * 0.3
    c, s = np.cos(f['yaw']), np.sin(f['yaw'])
    q = [[f['x'] + c * a - s * b, f['y'] + s * a + c * b, table_z + f['height']] for a, b in ((h, h), (-h, h), (-h, -h), (h, -h))]
    m = np.zeros(bgr.shape[:2], np.uint8)
    uv = det.project(q, T, K, D)
    if not np.all(np.isfinite(uv)) or np.abs(uv).max() > 1e5:
        return None
    cv2.fillConvexPoly(m, np.round(uv).astype(np.int32), 1)
    if np.count_nonzero(m) < 30:
        return None
    b, g, r = np.median(bgr[m > 0].astype(float), axis=0)       # la mediana quita el ruido, que satura lo oscuro
    return [float(r) / 255, float(g) / 255, float(b) / 255]


def label(bgr, f, size, T, K, D, table_z=0.0):
    """Etiqueta de color de la cara superior: tono HSV (0-179), o 'blanco' | 'gris' | 'negro'. None si no se ve."""
    rgb = top_rgb(bgr, f, size, T, K, D, table_z)
    if rgb is None:
        return None
    r, g, b = (255 * c for c in rgb)
    v, sat = max(b, g, r), 255 * (max(b, g, r) - min(b, g, r)) / max(b, g, r, 1.0)
    if sat < 60 or v < 45:
        return 'negro' if v < 75 else 'blanco' if v > 200 else 'gris'
    return float(cv2.cvtColor(np.uint8([[[b, g, r]]]), cv2.COLOR_BGR2HSV)[0, 0, 0])


def detect(bgr, depth, T, K, D, size, table_z, area):
    """Cubos de una foto: (lista de dicts, etiquetas, descartes). Primero la forma, al final el color."""
    seeds, bad = find_seeds(depth, T, K, D, size, table_z, area)
    out, labels = [], []
    for s in seeds:
        f = refine(bgr, s, [o for o in seeds if o is not s], size, T, K, D, table_z)
        if f is None:
            continue
        far = np.hypot(f['x'] - s['x'], f['y'] - s['y'])
        if far > 0.3 * size or f['contrast'] < MIN_CONTRAST:       # la imagen no lo distingue: manda la profundidad
            f.update(x=s['x'], y=s['y'], yaw=s['yaw'], residual_px=99.0)
        f['height_m'] = s['height']
        out.append(f)
        labels.append(label(bgr, f, size, T, K, D, table_z))
    return out, labels, bad


def stereo_like(depth, K, rng, baseline=ZED_BASELINE_M, z_min=ZED_MIN_M, sigma_px=0.4, white_px=0.15, scale=1.007):
    """Profundidad perfecta -> parecida a la de la ZED (para la simulación; valores supuestos, sin medir en la real):
    sin dato bajo el mínimo ni donde el lente derecho no ve, contornos engordados en la franja ocluida, ruido de
    disparidad con manchas (sigma_px) y por píxel (white_px), y un error de escala fijo."""
    z = np.asarray(depth, np.float32)
    h, w = z.shape
    fb = float(K[0, 0]) * baseline
    disp = fb / np.where(z > 0.01, z, np.inf).astype(np.float32)
    u = np.arange(w, dtype=np.float32)
    xr = u - disp
    right = np.minimum.accumulate(xr[:, ::-1], axis=1)[:, ::-1]      # algo a la derecha, más cerca, lo tapa
    hidden = np.zeros_like(z, bool)
    hidden[:, :-1] = xr[:, :-1] > right[:, 1:] + 0.5
    front = np.where(hidden, 0, disp)
    fat = cv2.dilate(front, np.ones((1, 29), np.uint8), anchor=(0, 0))   # la mitad de la franja toma lo de delante
    out = np.where(hidden, fat, disp)
    out = cv2.blur(out, (7, 7))
    coarse = rng.normal(0, sigma_px, (h // 24 + 2, w // 24 + 2)).astype(np.float32)
    out = out + cv2.resize(coarse, (w, h), interpolation=cv2.INTER_CUBIC) + rng.normal(0, white_px, (h, w)).astype(np.float32)
    r = scale * fb / np.maximum(out, 1e-3)
    r[(xr < 0) | (r < z_min) | (z <= 0.01)] = np.nan
    return r.astype(np.float32)
