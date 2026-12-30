"""Encontrar y medir en la foto una pieza de forma conocida (triángulos), apoyada a una altura conocida (sin ROS).

Igual que `cube_depth` para los cubos: la profundidad dice dónde hay algo del tamaño y alto de la pieza, y la
silueta en la imagen (GrabCut + ajuste del contorno proyectado) da el centro y el giro finos. El color no interviene.
"""
from __future__ import annotations

import cv2
import numpy as np
from scipy.optimize import minimize

from lite6_handeye import cube_depth as cd
from lite6_handeye import piece_detector as det
from lite6_handeye.insertion import relief


def objects(depth, T, K, D, table_z, area=None, min_h=0.012, step=2, join=0.0):
    """Lo que sobresale de la mesa: [{x, y, yaw, height, a, b, face}] (a >= b: lados del rectángulo de su cara alta).
    join: une trozos separados menos que esto (m): los postes de una base de fondo bajo salen sueltos."""
    _, _, h = cd.height_map(depth, T, K, table_z, area, step)
    if h is None:
        return []
    h = np.nan_to_num(h, nan=0.0)
    m = (h > min_h) & (h < 0.2)
    if area is not None:
        m &= area[::step, ::step] > 0
    m = cv2.morphologyEx(m.astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    whole = m
    if join > 0:
        k = int(np.ceil(join * K[0, 0] / max(T[2, 3] - table_z, 0.1) / step)) | 1
        whole = cv2.morphologyEx(m, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)))
    n, lab, st, _ = cv2.connectedComponentsWithStats(whole)
    out = []
    for i in range(1, n):
        if st[i, cv2.CC_STAT_AREA] < 150:
            continue
        w = (lab == i) & (m > 0)
        if np.count_nonzero(w) < 100:
            continue
        top = float(np.median(h[w & (h > np.percentile(h[w], 70))]))
        v, u = np.nonzero(w & (h > top - 0.008))
        if len(u) < 60:
            continue
        p = det.pixel_to_plane(np.c_[u, v] * step, T, K, D, table_z + top)[:, :2]
        x, y, a, b, yaw = cd._rect(p, top)
        out.append({'face': p, 'x': x, 'y': y, 'yaw': yaw, 'height': top, 'a': max(a, b), 'b': min(a, b)})
    return out


def matches(o, shape):
    """¿El objeto tiene el alto y los lados de la pieza? La profundidad engorda los bordes y falla en 1-2 %."""
    a, b = max(shape.size[:2]), min(shape.size[:2])
    return abs(o['height'] - shape.height) < max(0.007, 0.15 * shape.height) \
        and -0.18 * a < o['a'] - a < 0.35 * a and -0.18 * b < o['b'] - b < 0.35 * b


def orient(o, shape, symmetry=np.pi / 2):
    """(x, y, giro) que mejor hace coincidir la cara alta de la pieza con la que vio la profundidad. El rectángulo
    mínimo no alcanza: el de una cruz queda a 45°."""
    cell, r = 0.001, 0.5 * float(np.hypot(*shape.size[:2])) + 0.012
    n = int(2 * r / cell) + 1
    top = np.nan_to_num(relief(shape.tris, r, True), nan=-1.0) > shape.height - 0.008
    top = cv2.resize(top.astype(np.uint8), (n, n), interpolation=cv2.INTER_NEAREST)
    c0 = np.array([o['x'], o['y']])

    def score(dx, dy, yaw):
        c, s = np.cos(yaw), np.sin(yaw)
        ij = np.round(((o['face'] - c0 - [dx, dy]) @ np.array([[c, -s], [s, c]]) + r) / cell).astype(int)
        ij = ij[np.all((ij >= 0) & (ij < n), axis=1)]
        m = np.zeros((n, n), np.uint8)
        m[ij[:, 1], ij[:, 0]] = 1
        m = cv2.dilate(m, np.ones((3, 3), np.uint8))
        return np.count_nonzero(m & top) / max(np.count_nonzero(m | top), 1)

    best = max(((score(0, 0, y), 0.0, 0.0, y) for y in np.arange(0, symmetry, np.radians(5))))
    for d, a in ((0.002, 4), (0.001, 2)):
        _, x, y, w = best
        best = max((score(x + i * d, y + j * d, w + np.radians(k * a)), x + i * d, y + j * d, w + np.radians(k * a))
                   for i in range(-2, 3) for j in range(-2, 3) for k in (-1, 0, 1))
    return float(c0[0] + best[1]), float(c0[1] + best[2]), float(best[3])


def silhouette(shape, pose, z0, T, K, D, off, hw):
    """Máscara (hw) de la pieza en pose (x, y, giro) apoyada en z0, con la esquina de la imagen en `off`."""
    c, s = np.cos(pose[2]), np.sin(pose[2])
    P = shape.tris.reshape(-1, 3) @ np.array([[c, s, 0], [-s, c, 0], [0, 0, 1.0]]) + [pose[0], pose[1], z0]
    uv = (det.project(P, T, K, D) - off).reshape(-1, 3, 2)
    m = np.zeros(hw, np.uint8)
    if np.all(np.isfinite(uv)) and np.abs(uv).max() < 1e4:
        for t in np.round(uv * 16).astype(np.int32):
            cv2.fillConvexPoly(m, t, 1, shift=4)
    return m


def _edge(m):
    cnts, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    return max(cnts, key=cv2.contourArea).reshape(-1, 2) if cnts else np.zeros((0, 2), int)


def _dist(pts, hw):
    m = np.ones(hw, np.uint8)
    m[pts[:, 1], pts[:, 0]] = 0
    return cv2.distanceTransform(m, cv2.DIST_L2, 5)


def measure(bgr, shape, seed, z0, T, K, D, symmetry=np.pi / 2, passes=(0.006, 0.0035)):
    """{x, y, yaw, residual_px, contrast, contour} de la pieza que está cerca (<= ~6 mm) de seed (x, y, giro) apoyada en
    z0. None si queda cortada por el borde de la foto o no se distingue nada."""
    ih, iw = bgr.shape[:2]
    pose, out = np.array(seed[:3], float), None
    for grow in passes:
        full = silhouette(shape, pose, z0, T, K, D, np.zeros(2), (ih, iw))
        if not full.any():
            return None
        x, y, w, h = cv2.boundingRect(full)
        if x < 2 or y < 2 or x + w > iw - 2 or y + h > ih - 2:
            return None
        px = max(2, int(round(grow * K[0, 0] / max(T[2, 3] - z0 - shape.height / 2, 0.05))))
        x0, y0, x1, y1 = max(x - 3 * px, 0), max(y - 3 * px, 0), min(x + w + 3 * px, iw), min(y + h + 3 * px, ih)
        off, crop = np.array([x0, y0], float), cv2.GaussianBlur(bgr[y0:y1, x0:x1], (3, 3), 0)
        sil, ker = full[y0:y1, x0:x1], cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * px + 1, 2 * px + 1))
        near, core = cv2.dilate(sil, ker), cv2.erode(sil, ker)
        g = np.where(core > 0, cv2.GC_FGD, np.where(sil > 0, cv2.GC_PR_FGD, np.where(near > 0, cv2.GC_PR_BGD, cv2.GC_BGD))).astype(np.uint8)
        if not core.any() or not (g == cv2.GC_BGD).any():
            return None
        cv2.setRNGSeed(0)
        cv2.grabCut(crop, g, None, np.zeros((1, 65)), np.zeros((1, 65)), 4, cv2.GC_INIT_WITH_MASK)
        m = cv2.morphologyEx(np.uint8((g == cv2.GC_FGD) | (g == cv2.GC_PR_FGD)), cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
        obs = _edge(m)
        if len(obs) < 40:
            return None
        hw, D_obs = m.shape, _dist(obs, m.shape)

        def cost(p):
            e = _edge(silhouette(shape, p, z0, T, K, D, off, hw))
            if len(e) < 20:
                return 1e3
            a, b = D_obs[e[:, 1], e[:, 0]], _dist(e, hw)[obs[:, 1], obs[:, 0]]
            return float(np.mean(np.minimum(a, 3 * px)) + np.mean(np.minimum(b, 3 * px))) / 2

        best = None
        for dy in (0.0, 0.06, -0.06):
            p0 = pose + [0, 0, dy]
            r = minimize(cost, p0, method='Nelder-Mead', options={
                'xatol': 1e-5, 'fatol': 1e-3, 'maxiter': 150,
                'initial_simplex': [p0, p0 + [0.002, 0, 0], p0 + [0, 0.002, 0], p0 + [0, 0, 0.05]]})
            best = r if best is None or r.fun < best.fun else best
        pose = best.x.copy()
        lab = cv2.cvtColor(crop, cv2.COLOR_BGR2LAB).astype(np.float32)
        ring, inner = (near > 0) & (cv2.dilate(m, np.ones((5, 5), np.uint8)) == 0), cv2.erode(m, np.ones((5, 5), np.uint8)) > 0
        contrast = float(np.linalg.norm(np.median(lab[inner], 0) - np.median(lab[ring], 0))) if ring.any() and inner.any() else 0.0
        out = {'residual_px': float(best.fun), 'contrast': contrast, 'contour': (obs + off).astype(np.float32)}
    yaw = (pose[2] - seed[2] + symmetry / 2) % symmetry - symmetry / 2 + seed[2]
    return {'x': float(pose[0]), 'y': float(pose[1]), 'yaw': float(yaw), 'z0': float(z0), 'height': shape.height, **out}


def which_height(bgr, shape, seed, heights, T, K, D, symmetry=np.pi / 2):
    """Mide la pieza suponiendo cada altura de apoyo: [(residuo, medida)] de mejor a peor. La cámara cercana cambia la
    escala de la silueta lo bastante para distinguir alturas separadas más de ~1 cm sin usar la profundidad."""
    out = [measure(bgr, shape, seed, z, T, K, D, symmetry) for z in heights]
    return sorted([(f['residual_px'], f) for f in out if f], key=lambda v: v[0])


def stereo(depth, shape, seed, heights, T, K, D, table_z, symmetry=np.pi / 2):
    """Pieza medida solo con los puntos 3D de la cámara estéreo: {x, y, yaw, top} (top: altura de su cara de arriba
    sobre el plano de la mesa visto en la misma foto). `heights`: alturas de apoyo posibles. None si faltan puntos."""
    X, Y, h = cd.height_map(depth, T, K, table_z)
    if h is None:
        return None
    r = 0.5 * float(np.hypot(*shape.size[:2])) + 0.006
    lo, hi = min(heights) + shape.height - 0.010, max(heights) + shape.height + 0.010
    with np.errstate(invalid='ignore'):
        m = (np.hypot(X - seed[0], Y - seed[1]) < r) & (h > lo) & (h < hi)
    if np.count_nonzero(m) < 150:
        return None
    top = float(np.median(h[m]))
    m &= np.abs(h - top) < 0.006
    p = np.c_[X[m], Y[m]].astype(float)
    x, y, yaw = orient({'x': seed[0], 'y': seed[1], 'face': p}, shape, symmetry)
    # la cuadrícula de orient es de 1 mm: el centro fino es el punto medio entre los bordes opuestos vistos
    c, s = np.cos(yaw), np.sin(yaw)
    q = (p - [x, y]) @ np.array([[c, -s], [s, c]])
    mid = (np.percentile(q, 1, axis=0) + np.percentile(q, 99, axis=0)) / 2
    x, y = x + c * mid[0] - s * mid[1], y + s * mid[0] + c * mid[1]
    return {'x': x, 'y': y, 'yaw': yaw, 'top': top, 'points': int(len(p))}


def draw(bgr, shape, f, T, K, D, text=''):
    """Foto recortada con el borde visto (celeste), el calculado (blanco) y el centro."""
    img, z = bgr.copy(), f['z0']
    e = _edge(silhouette(shape, (f['x'], f['y'], f['yaw']), z, T, K, D, np.zeros(2), bgr.shape[:2]))
    cv2.polylines(img, [f['contour'].astype(np.int32)], True, (255, 200, 0), 2)
    if len(e):
        cv2.polylines(img, [e.astype(np.int32)], True, (255, 255, 255), 1)
    u, v = det.project([[f['x'], f['y'], z + shape.height]], T, K, D)[0]
    cv2.circle(img, (int(u), int(v)), 5, (0, 0, 255), -1)
    x, y, w, h = cv2.boundingRect(f['contour'].astype(np.int32))
    m = 40
    img = img[max(0, y - m):y + h + m, max(0, x - m):x + w + m].copy()
    if text:
        cv2.putText(img, text, (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)
    return img
