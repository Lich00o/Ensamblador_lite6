"""Mapa en vivo de los cubos sobre la mesa, alimentado por la cámara de la muñeca (gemelo digital).

Cada vez que el robot está quieto y la cámara mira la mesa desde arriba, se detectan los cubos visibles
y se actualiza el mapa solo dentro de lo que la cámara ve ahora (su huella en la mesa): los cubos vistos
se agregan o mueven, y los que estaban en esa huella y ya no aparecen se borran (los tomaron o movieron).
Lo que queda fuera de la vista se conserva con su antigüedad.

La parte pura (huella, fusión) no depende de ROS ni de OpenCV y tiene tests.
"""
from __future__ import annotations

import numpy as np


def point_in_poly(p, poly) -> bool:
    """Punto dentro de un polígono convexo u ordinario (ray casting). poly: [(x, y), ...]."""
    x, y = p
    inside = False
    n = len(poly)
    for i in range(n):
        x1, y1 = poly[i]
        x2, y2 = poly[(i + 1) % n]
        if (y1 > y) != (y2 > y):
            xc = x1 + (y - y1) * (x2 - x1) / (y2 - y1)
            if xc > x:
                inside = not inside
    return inside


def shrink_poly(poly, margin: float):
    """Achica un polígono hacia su centroide `margin` metros (aprox.): evita borrar cubos que la cámara
    ve cortados en el borde de la imagen."""
    P = np.asarray(poly, float)
    c = P.mean(axis=0)
    out = []
    for p in P:
        d = p - c
        n = np.linalg.norm(d)
        out.append(c + d * max(0.0, (n - margin)) / n if n > 1e-9 else c)
    return [tuple(map(float, p)) for p in out]


def merge(world: list[dict], seen: list[dict], footprint, now: float, size: float = 0.030,
          edge_margin: float = 0.03) -> list[dict]:
    """Fusiona las detecciones `seen` (cubos con x, y, ...) en el mapa `world`.

    - cada detección actualiza el cubo del mapa a menos de 0.7*size (mismo cubo) o crea uno nuevo;
    - un cubo del mapa dentro de la huella (achicada `edge_margin`) que no se volvió a ver se borra;
    - el resto del mapa se conserva tal cual (fuera de la vista no se sabe nada nuevo).
    Cada cubo lleva 't' (última vez visto)."""
    inner = shrink_poly(footprint, edge_margin) if footprint is not None else None
    out = []
    used = set()
    for w in world:
        j = None
        best = 0.7 * size
        for k, s in enumerate(seen):
            if k in used:
                continue
            d = float(np.hypot(w['x'] - s['x'], w['y'] - s['y']))
            if d < best:
                best, j = d, k
        if j is not None:
            used.add(j)
            out.append({**w, **seen[j], 't': now})
        elif inner is not None and point_in_poly((w['x'], w['y']), inner):
            continue                                         # debía verse y no está: ya no existe ahí
        else:
            out.append(w)
    for k, s in enumerate(seen):
        if k not in used:
            out.append({**s, 't': now})
    return out


def camera_looks_down(T_base_opt, min_cos: float = 0.85) -> bool:
    """El eje óptico (z de la cámara) apunta hacia la mesa (−z de la base) lo bastante vertical."""
    return float(-T_base_opt[2, 2]) >= min_cos


def is_still(q_hist: list[tuple[float, np.ndarray]], now: float, window: float = 0.4, tol: float = 0.002) -> bool:
    """El brazo no se movió más de `tol` rad en ninguna articulación durante los últimos `window` s."""
    recent = [q for t, q in q_hist if now - t <= window]
    if len(recent) < 2 or (now - min(t for t, _ in q_hist if now - t <= window)) < window * 0.6:
        return False
    Q = np.asarray(recent)
    return bool(np.max(Q.max(axis=0) - Q.min(axis=0)) <= tol)


class CubeWatcher:
    """Detector en segundo plano para el gemelo: imagen + camera_info + estados articulares -> mapa.

    Se le entregan los mensajes desde los callbacks de ROS (on_image, on_info, on_q) y `step()` se llama
    periódicamente desde un hilo propio."""

    def __init__(self, X_eef_opt, size: float = 0.030, table_z: float = 0.0, reach_m: float = 0.42,
                 min_sat: int = 120, max_residual_px: float = 16.0, exclude_xy=None):
        self.X = np.asarray(X_eef_opt, float)
        self.size, self.table_z, self.reach = size, table_z, reach_m
        self.min_sat, self.max_res = min_sat, max_residual_px
        self.exclude_xy = list(exclude_xy or [])
        self.img = None
        self.info = None
        self.q_hist: list[tuple[float, np.ndarray]] = []
        self.world: list[dict] = []
        self.footprint = None
        self.t_update = None
        self.status = 'esperando cámara'

    def on_q(self, t: float, q):
        self.q_hist = [(tt, qq) for tt, qq in self.q_hist if t - tt <= 1.0] + [(t, np.asarray(q, float))]

    def step(self, now: float, carrying_xy=None):
        """Una pasada de detección si el robot está quieto mirando la mesa. Devuelve True si actualizó."""
        import cv2  # noqa: F401  (piece_detector lo usa)

        from lite6_handeye import cube_survey as cs
        from lite6_handeye import pick_place as pp
        from lite6_handeye import piece_detector as det
        from lite6_handeye.image_conv import image_to_numpy, to_bgr

        if self.img is None or self.info is None or not self.q_hist:
            falta = [n for n, v in (('imagen', self.img), ('camera_info', self.info), ('joints', self.q_hist))
                     if v is None or (n == 'joints' and not v)]
            self.status = 'esperando ' + ', '.join(falta)
            return False
        if not is_still(self.q_hist, now):
            self.status = 'robot en movimiento'
            return False
        q = self.q_hist[-1][1]
        T = pp.lite6_fk(q) @ self.X
        if not camera_looks_down(T):
            self.status = 'cámara no mira la mesa'
            return False
        cam_h = float(T[2, 3] - self.table_z)
        if not 0.10 <= cam_h <= 0.70:
            self.status = f'cámara a {1000 * cam_h:.0f} mm de la mesa (fuera de rango)'
            return False
        K = np.array(self.info.k).reshape(3, 3)
        Dd = np.array(self.info.d)
        raw, enc = image_to_numpy(self.img)
        bgr = to_bgr(raw, enc)
        h, w = bgr.shape[:2]
        m = 10
        corners = [(m, m), (w - m, m), (w - m, h - m), (m, h - m)]
        fp = det.pixel_to_plane(corners, T, K, Dd, self.table_z + self.size)[:, :2]
        lo, hi = fp.min(axis=0), fp.max(axis=0)
        found = []
        for hue_c in cs.HUE_CENTERS.values():
            found += det.detect_cubes_diff(bgr, None, T, K, Dd, list((lo + hi) / 2), list(hi - lo), self.size,
                                           self.table_z, max_residual_px=self.max_res, min_sat=self.min_sat,
                                           fit_height=False, hue=hue_c)
        found = cs.dedupe(found, self.size)
        seen = []
        for f in found:
            if np.hypot(f['x'], f['y']) > self.reach + 0.10:
                continue
            if carrying_xy is not None and np.hypot(f['x'] - carrying_xy[0], f['y'] - carrying_xy[1]) < self.size:
                continue                                       # el cubo pegado a la ventosa
            uv = det.project([[f['x'], f['y'], self.table_z + self.size]], T, K, Dd)[0]
            hue = det.dominant_hue(bgr, uv, min_sat=self.min_sat, r=6)
            name, dist = cs.hue_to_color(hue)
            seen.append({'x': f['x'], 'y': f['y'], 'yaw': f['yaw'], 'color': name, 'hue': hue,
                         'residual_px': f['residual_px'], 'edge_mm': 1000 * f.get('edge_m', self.size),
                         'reachable': bool(np.hypot(f['x'], f['y']) <= self.reach),
                         'in_assembly': any(np.hypot(f['x'] - e[0], f['y'] - e[1]) < self.size
                                            for e in self.exclude_xy)})
        self.footprint = [tuple(map(float, p)) for p in fp]
        self.world = merge(self.world, seen, self.footprint, now, self.size)
        self.t_update = now
        self.status = f'{len(seen)} cubo(s) a la vista, cámara a {1000 * cam_h:.0f} mm'
        return True

    def seed(self, inventory: list[dict], now: float):
        """Carga el mapa con el inventario del barrido del ejecutor (toda el área de trabajo). Después la
        cámara en vivo solo corrige lo que cae dentro de su vista: lo que ya no ve sigue en el mapa."""
        self.world = [{'x': float(c['x']), 'y': float(c['y']), 'yaw': float(c.get('yaw', 0.0)),
                       'color': c.get('color') or c.get('color_guess'), 'hue': c.get('hue'),
                       'residual_px': float(c.get('residual_px', 0.0)),
                       'edge_mm': 1000 * float(c.get('edge_m', self.size)),
                       'reachable': bool(c.get('reachable', True)), 'in_assembly': False,
                       'from_scan': True, 't': now}
                      for c in inventory]
        self.t_update = now

    def snapshot(self, now: float) -> dict:
        return {'cubes': [{**c, 'age_s': round(now - c['t'], 1)} for c in self.world],
                'footprint': self.footprint, 'status': self.status,
                'age_s': None if self.t_update is None else round(now - self.t_update, 1)}
