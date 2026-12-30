"""Dónde hay mesa libre, según la profundidad de las fotos del barrido: para dejar un cubo que estorba.

Solo cuenta como libre lo que se vio a la altura de la mesa. Lo que sobresale, sea cubo o no, y lo que ninguna foto
midió quedan descartados.
"""
from __future__ import annotations

import cv2
import numpy as np

from lite6_handeye import cube_depth as cd

CELL, HALF = 0.005, 0.45          # m: celda y medio lado de la grilla, centrada en la base


def free_map(photos, table_z=0.0):
    """Máscara bool [iy, ix] de celdas con mesa libre. photos: [(bgr, profundidad, T_base_optico, K, D)]."""
    n = int(round(2 * HALF / CELL))
    flat, high = np.zeros((n, n)), np.zeros((n, n))
    for _, depth, T, K, _ in photos:
        x, y, h = cd.height_map(depth, T, K, table_z, None, 4)
        if h is None:
            continue
        ok = np.isfinite(h) & (np.abs(x) < HALF - CELL) & (np.abs(y) < HALF - CELL)
        ix, iy = ((x[ok] + HALF) / CELL).astype(int), ((y[ok] + HALF) / CELL).astype(int)
        np.add.at(flat, (iy, ix), np.abs(h[ok]) < 0.008)
        np.add.at(high, (iy, ix), h[ok] >= 0.012)
    busy = (high >= 2) & (high > 0.3 * flat)
    seen = cv2.morphologyEx((flat >= 2).astype(np.uint8), cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8)) > 0
    return seen & ~busy


def spots(free, avoid, near, r_lim, deg_lim, box=None, room=0.045, gap=0.060):
    """Lugares (x, y) para dejar un cubo, del más cercano a `near` al más lejano.
    room: radio que debe estar libre. gap: distancia mínima entre centros a los cubos de `avoid`."""
    dist = cv2.distanceTransform(np.pad(free, 1).astype(np.uint8), cv2.DIST_L2, 5)[1:-1, 1:-1] * CELL
    iy, ix = np.nonzero(dist >= room)
    p = np.c_[ix, iy] * CELL - HALF + CELL / 2
    r, a = np.hypot(p[:, 0], p[:, 1]), np.degrees(np.arctan2(p[:, 1], p[:, 0]))
    ok = (r >= r_lim[0] + 0.03) & (r <= r_lim[1] - 0.03) & (a >= deg_lim[0] + 5) & (a <= deg_lim[1] - 5)
    if box is not None:
        ok &= ~((p[:, 0] > box[0] - room) & (p[:, 0] < box[2] + room) & (p[:, 1] > box[1] - room) & (p[:, 1] < box[3] + room))
    for q in avoid:
        ok &= np.hypot(p[:, 0] - q[0], p[:, 1] - q[1]) >= gap
    p = p[ok]
    p = p[np.argsort(np.hypot(p[:, 0] - near[0], p[:, 1] - near[1]), kind='stable')]
    out = []
    for q in p:                                    # separados: si uno no sirve, el de al lado tampoco
        if all(np.hypot(*(q - o)) >= 0.03 for o in out):
            out.append(q)
    return [(float(x), float(y)) for x, y in out]
