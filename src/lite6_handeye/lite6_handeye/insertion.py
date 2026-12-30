"""Encaje vertical de una pieza en otra que está fija en la mesa (sin ROS ni USD: trabaja con triángulos).

`analyse` compara la cara de abajo de la pieza con la de arriba de la base, celda por celda, y dice si puede bajar en
recta, cuánto entra y con qué juego. Las cajas envolventes de `assembly_plan` no sirven para esto: se solapan.
"""
from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

CELL = 1e-4               # m por celda del mapa de alturas


@dataclass
class Shape:
    """Pieza con su eje vertical en el origen (centro de la caja) y apoyada en z = 0."""
    name: str
    tris: np.ndarray      # (n, 3, 3) m
    size: np.ndarray      # (3,) m

    @property
    def height(self):
        return float(self.size[2])


@dataclass
class Insertion:
    base: Shape
    part: Shape
    offset: np.ndarray    # (3,) origen de la pieza ya encajada respecto del origen de la base
    depth: float          # cuánto baja desde que toca la boca hasta el fondo
    clearance: float      # corrimiento lateral máx. sin tocar, con la pieza en el fondo
    capture: float        # ídem con la punta de la pieza apenas asomada en la boca (los chaflanes lo agrandan)
    symmetry: float       # giro que deja iguales a las dos piezas (rad)

    @property
    def z_in(self):
        return float(self.offset[2])

    @property
    def z_on(self):
        """Altura de la cara de abajo si quedó apoyada en la boca, sin entrar."""
        return self.z_in + self.depth


def shape(name, tris):
    tris = np.asarray(tris, float)
    lo, hi = tris.reshape(-1, 3).min(0), tris.reshape(-1, 3).max(0)
    org = np.array([(lo[0] + hi[0]) / 2, (lo[1] + hi[1]) / 2, lo[2]])
    return Shape(name, tris - org, hi - lo), org


def relief(tris, half, up):
    """Mapa de alturas: lo más alto (up) o lo más bajo de la pieza en cada celda; nan donde no hay material."""
    n = 2 * int(round(half / CELL)) + 1
    sign, out = (1.0 if up else -1.0), np.full((n, n), -np.inf, np.float32)
    for t in tris:
        nrm = np.cross(t[1] - t[0], t[2] - t[0])
        if abs(nrm[2]) < 1e-3 * np.linalg.norm(nrm) or np.linalg.norm(nrm) < 1e-14:
            continue                                                # pared vertical: no tiene área vista de arriba
        uv = (t[:, :2] + half) / CELL
        m = np.zeros((n, n), np.uint8)
        cv2.fillConvexPoly(m, np.round(uv * 16).astype(np.int32), 1, shift=4)
        v, u = np.nonzero(m)
        z = t[0, 2] - (nrm[0] * (u * CELL - half - t[0, 0]) + nrm[1] * (v * CELL - half - t[0, 1])) / nrm[2]
        z = np.clip(z, t[:, 2].min(), t[:, 2].max())
        out[v, u] = np.maximum(out[v, u], sign * z)
    return np.where(np.isfinite(out), sign * out, np.nan)


def _free(base, part, tol=1.5e-4):
    with np.errstate(invalid='ignore'):
        return np.count_nonzero(part < base - tol) <= 40            # celdas sueltas: redondeo de los bordes


def _slack(base, part, limit=0.006):
    """Corrimiento máximo (en la peor de 8 direcciones) sin que la pieza se meta en la base."""
    worst = limit
    for dx, dy in ((1, 0), (0, 1), (-1, 0), (0, -1), (1, 1), (1, -1), (-1, 1), (-1, -1)):
        s = 0.0
        for k in range(1, int(limit / CELL) + 1):
            d = k / np.hypot(dx, dy)
            if not _free(base, np.roll(part, (int(round(dy * d)), int(round(dx * d))), axis=(0, 1))):
                break
            s = k * CELL
        worst = min(worst, s + CELL)                                # cada borde dibujado se pasa media celda
    return min(worst, limit)


def _symmetry(*maps):
    for k, ang in ((1, np.pi / 2), (2, np.pi)):
        if all(np.nanmax(np.abs(np.nan_to_num(m, nan=-1.0) - np.nan_to_num(np.rot90(m, k), nan=-1.0))[::7, ::7]) < 1e-3
               or np.mean(np.abs(np.nan_to_num(m, nan=-1.0) - np.nan_to_num(np.rot90(m, k), nan=-1.0)) > 1e-3) < 0.02
               for m in maps):
            return ang
    return 2 * np.pi


def analyse(name_a, tris_a, name_b, tris_b):
    """Insertion si una pieza encaja en la otra desde arriba (la base es la que toca más abajo); None si solo se
    apoyan. ValueError si se cruzan."""
    a, b = (name_a, np.asarray(tris_a, float)), (name_b, np.asarray(tris_b, float))
    if a[1][..., 2].min() > b[1][..., 2].min():
        a, b = b, a
    base, org = shape(*a)
    part, org_p = shape(*b)
    off = org_p - org
    if off[2] >= base.height - 5e-4 or np.any(np.abs(off[:2]) >= (base.size[:2] + part.size[:2]) / 2 - 5e-4):
        return None
    half = float(max(base.size[:2].max(), part.size[:2].max()) / 2 + np.abs(off[:2]).max() + 0.008)
    B, P = relief(base.tris, half, True), relief(part.tris + off, half, False)
    if not _free(B, P):
        raise ValueError(f'{part.name} no puede bajar en recta: choca con {base.name}')
    over = ~np.isnan(B) & cv2.dilate((~np.isnan(P)).astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool)
    if not over.any():
        return None
    depth = float(base.height - off[2])
    mouth = P + np.float32(depth - 0.0003)
    return Insertion(base, part, off, depth, _slack(B, P), _slack(B, mouth),
                     _symmetry(B, relief(part.tris, half, False)))
