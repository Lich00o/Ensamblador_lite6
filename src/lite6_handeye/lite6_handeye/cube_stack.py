"""Qué cubos hay debajo de un cubo apilado, a partir de lo que asoma en las fotos del barrido.

Por nivel, de arriba hacia abajo: los píxeles de un mismo color cerca de la pila se comparan con la parte de un cubo de
tamaño conocido que dejarían ver los cubos de encima; se busca la pose que mejor coincide en todas las vistas a la vez.
La profundidad solo confirma la altura de los niveles que no tocan la mesa. Lo que no asoma en ninguna foto no se puede saber:
se informa como oculto. Es una estimación para mostrar: el agarre no la usa.
"""
from __future__ import annotations

import cv2
import numpy as np
from scipy.optimize import minimize

from lite6_handeye import cube_depth as cd
from lite6_handeye import cube_survey as cs
from lite6_handeye import piece_detector as det

MIN_IOU = 0.6             # coincidencia mínima entre lo visible y lo previsto
MIN_VISIBLE = 0.12        # parte mínima de una cara que debe asomar
SCALE = 0.5               # las máscaras se comparan a media resolución
CATS = [*cs.HUE_CENTERS, *cs.ACHROMATIC]


def categories(bgr):
    """Índice en CATS por píxel, con los mismos límites que cube_depth.label."""
    hsv = cv2.cvtColor(cv2.GaussianBlur(bgr, (5, 5), 0), cv2.COLOR_BGR2HSV).astype(np.int16)
    h, s, v = hsv[..., 0], hsv[..., 1], hsv[..., 2]
    d = np.stack([np.minimum(abs(h - c), 180 - abs(h - c)) for c in cs.HUE_CENTERS.values()])
    out = d.argmin(axis=0)
    n = len(cs.HUE_CENTERS)
    grey = np.where(v < 75, n + 2, np.where(v > 200, n, n + 1))
    return np.where((s < 60) | (v < 45), grey, out)


class _View:
    """Recorte de una foto alrededor de la pila."""

    def __init__(self, view, top, size, table_z):
        bgr, depth, T, K, D = view
        self.ok = False
        r = 2.2 * size
        c = [[top['x'] + a * r, top['y'] + b * r, table_z + z] for a in (-1, 1) for b in (-1, 1) for z in (0, top['height'])]
        uv = det.project(c, T, K, D)
        lo, hi = np.floor(uv.min(axis=0)).astype(int), np.ceil(uv.max(axis=0)).astype(int)
        ih, iw = bgr.shape[:2]
        x0, y0, x1, y1 = max(lo[0], 0), max(lo[1], 0), min(hi[0], iw), min(hi[1], ih)
        sil = det.cube_silhouette((top['x'], top['y'], top['yaw']), size, T, K, D, table_z, top['height'])
        if sil.min() < 0 or sil[:, 0].max() >= iw or sil[:, 1].max() >= ih or x1 - x0 < 60 or y1 - y0 < 60:
            return                                    # el de arriba no se ve entero
        self.T, self.K, self.D, self.off, self.table_z, self.size = T, K, D, np.array([x0, y0], float), table_z, size
        w, h = int((x1 - x0) * SCALE), int((y1 - y0) * SCALE)
        self.shape = (h, w)
        self.cat = cv2.resize(categories(bgr[y0:y1, x0:x1]).astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST)
        hm = cd.height_map(depth, T, K, table_z, None, 2)[2]
        if hm is None:
            return
        hm = hm[y0 // 2:(y1 + 1) // 2, x0 // 2:(x1 + 1) // 2]
        self.h = cv2.resize(np.nan_to_num(hm, nan=-1.0), (w, h), interpolation=cv2.INTER_NEAREST)
        self.ok = True

    def mask(self, c, base, height, grow=0.0):
        """Silueta del cubo c ocupando de `base` a `height` sobre la mesa."""
        sil = det.cube_silhouette((c['x'], c['y'], c['yaw']), self.size + 2 * grow, self.T, self.K, self.D,
                                  self.table_z + base, height - base)
        m = np.zeros(self.shape, np.uint8)
        cv2.fillConvexPoly(m, np.round((sil - self.off) * SCALE * 16).astype(np.int32), 1, shift=4)
        return m > 0

    def to_plane(self, uv, z):
        return det.pixel_to_plane(np.asarray(uv, float) / SCALE + self.off, self.T, self.K, self.D, self.table_z + z)[:, :2]


def _overlap(a, b, size):
    """Parte de la cara de `a` que queda bajo `b`."""
    ra, rb = (((1000 * c['x'], 1000 * c['y']), (1000 * size, 1000 * size), float(np.degrees(c['yaw']))) for c in (a, b))
    kind, pts = cv2.rotatedRectangleIntersection(ra, rb)
    return 0.0 if kind == 0 or pts is None else float(cv2.contourArea(cv2.convexHull(pts))) / (1e6 * size * size)


def _fit(views, evid, free, base, height, start, size):
    """Pose que maximiza la coincidencia (IoU) de la parte visible con la evidencia en todas las vistas."""
    def iou(p):
        c = {'x': p[0], 'y': p[1], 'yaw': p[2] * 10}          # el giro, en unidades parecidas a las de posición
        inter = union = 0
        for v, e, f in zip(views, evid, free):
            m = v.mask(c, base, height) & f
            inter += np.count_nonzero(m & e)
            union += np.count_nonzero(m | e)
        return inter / max(union, 1)

    x, y, yaw = start
    grid = [(x + a, y + b, yaw / 10) for a in np.arange(-0.6, 0.61, 0.2) * size for b in np.arange(-0.6, 0.61, 0.2) * size]
    best = max(grid, key=iou)
    simplex = np.array([best] + [np.add(best, d) for d in ((0.003, 0, 0), (0, 0.003, 0), (0, 0, 0.012))])
    r = minimize(lambda p: -iou(p), best, method='Nelder-Mead',
                 options={'initial_simplex': simplex, 'xatol': 5e-5, 'fatol': 1e-4, 'maxiter': 120})
    return r.x[0], r.x[1], (r.x[2] * 10 + np.pi / 4) % (np.pi / 2) - np.pi / 4, float(-r.fun)


def below(photos, top, size, table_z=0.0):
    """photos: [(bgr, profundidad, T_base_optico, K, D)]. top: cubo de arriba (x, y, yaw, height), en pila de 2 o más.
    Devuelve los cubos vistos debajo: [{x, y, yaw, height, layers, color, coincidencia, vistas, encima: [índices]}].
    En `encima`, -1 es `top` y los demás son posiciones en la misma lista. Lista vacía: lo de abajo está oculto."""
    n = int(round(top['height'] / size))
    top = {**top, 'height': n * size}
    views = [v for v in (_View(p, top, size, table_z) for p in photos) if v.ok]
    out = []
    if not views:
        return out
    placed = [(-1, top)]
    for level in range(n - 1, 0, -1):
        height, base = level * size, (level - 1) * size
        free = []
        for v in views:                                # lo que dejan ver los cubos de los niveles de encima
            hid = np.zeros(v.shape, bool)
            for _, c in placed:
                hid |= v.mask(c, c['height'] - size, c['height'], 0.001)
            free.append(~hid)
        upper = [(i, c) for i, c in placed if abs(c['height'] - height - size) < 0.5 * size]
        new = []
        for k, color in enumerate(CATS):
            evid = []
            for v, f in zip(views, free):
                flat = np.abs(v.h - height) < 0.25 * size
                m = (v.cat == k) & f
                if color in cs.ACHROMATIC:             # la mesa también es gris: solo vale lo que tiene la altura
                    m &= flat
                m = cv2.morphologyEx(m.astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
                cnt, lab, st, _ = cv2.connectedComponentsWithStats(m)
                face = (size * v.K[0, 0] / (v.T[2, 3] - table_z - height) * SCALE) ** 2
                keep = [i for i in range(1, cnt) if st[i, cv2.CC_STAT_AREA] > 0.5 * MIN_VISIBLE * face
                        # junto a la pila la profundidad se pierde; sobre la mesa no hace falta: no hay nivel más bajo
                        and (level == 1 or np.count_nonzero(flat & (lab == i)) > 0.15 * st[i, cv2.CC_STAT_AREA])]
                evid.append(np.isin(lab, keep))
            for _ in range(4):                         # varios cubos del mismo color
                comps = []
                for j, (v, e) in enumerate(zip(views, evid)):
                    cnt, lab, st, _ = cv2.connectedComponentsWithStats(e.astype(np.uint8))
                    face = (size * v.K[0, 0] / (v.T[2, 3] - table_z - height) * SCALE) ** 2
                    comps += [(st[i, cv2.CC_STAT_AREA] / face, j, lab == i) for i in range(1, cnt)]
                if not comps or max(c[0] for c in comps) < MIN_VISIBLE:
                    break
                _, j, m = max(comps, key=lambda c: c[0])
                pts = views[j].to_plane(np.argwhere(m)[:, ::-1], height)
                mid = pts.mean(axis=0)
                near = [e & (v.mask({'x': mid[0], 'y': mid[1], 'yaw': top['yaw']}, base, height, 0.6 * size)) for v, e in zip(views, evid)]
                x, y, yaw, iou = _fit(views, near, free, base, height, (*mid, top['yaw']), size)
                c = {'x': float(x), 'y': float(y), 'yaw': float(yaw), 'height': height, 'layers': level, 'color': color,
                     'coincidencia': iou, 'vistas': sum(bool(e.any()) for e in near)}
                over = [i for i, u in upper if _overlap(c, u, size) > 0.05]
                if iou >= MIN_IOU and over and all(_overlap(c, o, size) < 0.3 for o in new):
                    new.append({**c, 'encima': over})
                evid = [e & ~m2 & ~v.mask(c, base, height, 0.004) for v, e, m2 in
                        zip(views, evid, (m if q == j else np.zeros(v.shape, bool) for q, v in enumerate(views)))]
        for c in new:
            placed.append((len(out), c))
            out.append(c)
    return out


def describe(top_color, cubes, n):
    """Texto corto: qué hay debajo, nivel por nivel."""
    parts = []
    for level in range(n - 1, 0, -1):
        seen = [f'{c["color"]} ({1000 * c["x"]:.0f}, {1000 * c["y"]:.0f})' for c in cubes if c['layers'] == level]
        parts.append(f'nivel {level}: ' + (', '.join(seen) if seen else 'oculto'))
    return f'{top_color or "?"} en el nivel {n}; ' + '; '.join(parts)


def picture(photos, top, cubes, size, table_z=0.0, out_px=360):
    """Recorte para la web: cubo de arriba en blanco y los de abajo con su color. De la foto que lo ve más centrado."""
    def off_centre(p):
        uv = det.project([[top['x'], top['y'], table_z + top['height']]], *p[2:])[0]
        return np.hypot(uv[0] - p[0].shape[1] / 2, uv[1] - p[0].shape[0] / 2)

    bgr, _, T, K, D = min(photos, key=off_centre)
    img = bgr.copy()
    for c in [*cubes, {**top, 'color': None}]:
        sil = det.cube_silhouette((c['x'], c['y'], c['yaw']), size, T, K, D, table_z + c['height'] - size, size)
        hue = cs.HUE_CENTERS.get(c['color'])
        ink = (255, 255, 255) if hue is None else \
            tuple(int(v) for v in cv2.cvtColor(np.uint8([[[hue, 160, 255]]]), cv2.COLOR_HSV2BGR)[0, 0])
        cv2.polylines(img, [np.round(sil * 16).astype(np.int32).reshape(-1, 1, 2)], True, ink, 2, cv2.LINE_AA, 4)
    uv = det.project([[c['x'], c['y'], table_z + z] for c in [*cubes, top] for z in (0, c['height'])], T, K, D)
    mid, half = uv.mean(axis=0), 1.2 * size * K[0, 0] / (T[2, 3] - table_z - top['height']) + np.ptp(uv, axis=0).max() / 2
    M = np.float32([[1, 0, half - mid[0]], [0, 1, half - mid[1]]]) * (out_px / (2 * half))
    return cv2.warpAffine(img, M, (out_px, out_px), flags=cv2.INTER_AREA)
