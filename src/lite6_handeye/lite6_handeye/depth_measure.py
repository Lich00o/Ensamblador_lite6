"""Alto de un cubo con la profundidad de la Astra Pro Plus (sin ROS, testeable).

La RGB da posición, giro y color (piece_detector). La profundidad da el alto real: los puntos de la
nube que caen dentro de la huella del cubo (x, y, giro, arista) están sobre su cara superior; los de un
anillo alrededor están sobre la mesa. alto = mediana(z cara superior) - mediana(z mesa local).
Usar la mesa medida en el mismo cuadro, y no `table_z`, cancela el error de z de la calibración y el
sesgo de la profundidad (los dos afectan igual a la cara y a la mesa).

Marcos: profundidad -> (T_color_depth, extrínseca del driver) -> óptico RGB -> (T_base_opt) -> link_base.
"""
from __future__ import annotations

import numpy as np


def depth_to_points(depth, K, scale: float = 0.001, step: int = 2, z_min: float = 0.05,
                    z_max: float = 3.0) -> np.ndarray:
    """Imagen de profundidad (uint16 mm o float m) -> puntos Nx3 en el marco óptico de la profundidad."""
    d = np.asarray(depth)[::step, ::step].astype(np.float64)
    if np.issubdtype(np.asarray(depth).dtype, np.integer):
        d = d * scale
    v, u = np.mgrid[0:np.asarray(depth).shape[0]:step, 0:np.asarray(depth).shape[1]:step]
    ok = np.isfinite(d) & (d > z_min) & (d < z_max)
    z = d[ok]
    x = (u[ok] - K[0, 2]) * z / K[0, 0]
    y = (v[ok] - K[1, 2]) * z / K[1, 1]
    return np.c_[x, y, z]


def transform(T: np.ndarray, pts: np.ndarray) -> np.ndarray:
    return pts @ T[:3, :3].T + T[:3, 3]


def _local(pts_base, x, y, yaw):
    c, s = np.cos(yaw), np.sin(yaw)
    dx, dy = pts_base[:, 0] - x, pts_base[:, 1] - y
    return c * dx + s * dy, -s * dx + c * dy


def cube_height(pts_base: np.ndarray, x: float, y: float, yaw: float, size: float,
                inner_margin: float = 0.005, ring: tuple[float, float] = (0.012, 0.030),
                min_pts: int = 15) -> dict | None:
    """Alto de lo que hay en la huella (x, y, yaw, arista) respecto de la mesa alrededor.

    Cara: cuadrado de la huella achicado `inner_margin` (los bordes tienen ruido y "pixeles voladores").
    Mesa: anillo cuadrado entre size/2 + ring[0] y size/2 + ring[1] (fuera de la sombra del borde).
    Devuelve {height, top_z, table_z, n_top, n_table, top_std} o None si faltan puntos."""
    lu, lv = _local(pts_base, x, y, yaw)
    a = np.maximum(np.abs(lu), np.abs(lv))
    top = pts_base[a <= size / 2 - inner_margin, 2]
    tab = pts_base[(a >= size / 2 + ring[0]) & (a <= size / 2 + ring[1]), 2]
    if len(top) < min_pts or len(tab) < min_pts:
        return None
    t_z, m_z = float(np.median(top)), float(np.median(tab))
    return {'height': t_z - m_z, 'top_z': t_z, 'table_z': m_z, 'n_top': int(len(top)),
            'n_table': int(len(tab)), 'top_std': float(np.std(top))}


def valid_fraction(depth) -> float:
    """Fracción de píxeles con profundidad válida (>0): bajo el mínimo de la Astra queda casi en 0."""
    d = np.asarray(depth)
    return float(np.count_nonzero(np.isfinite(d) & (d > 0))) / d.size
