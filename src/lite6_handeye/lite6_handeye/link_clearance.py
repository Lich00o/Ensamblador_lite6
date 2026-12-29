"""Distancias entre todas las piezas del Lite 6 con lo que lleva montado en link6 (soporte, cámara y ventosa).

SelfCollision solo mide la caja de la cámara contra el brazo; el 2026-12-28 el robot cortó con C22 (autocolisión) en una
pose que ese control daba por buena. Aquí se mide cada par de piezas no vecinas, por puntos sobre sus superficies.

    L = Links(urdf_xml)
    L.margin(q)            -> (m de sobra sobre el mínimo del par, par); negativo = demasiado cerca
    L.path_margin(a, b)    -> lo mismo, lo peor de la recta en articulaciones a -> b
"""
from __future__ import annotations

import xml.etree.ElementTree as ET

import numpy as np
from scipy.spatial import cKDTree

from lite6_handeye.self_collision import _axis_angle, _origin, load_stl, resolve_mesh, sample_surface

ARM = ['link_base', 'link1', 'link2', 'link3', 'link4', 'link5']
TOOL = 'herramienta'             # lo que lleva fijo link6: soporte, cámara y ventosa

FAR = 0.040                      # m, mínimo entre piezas no vecinas. En la parada C22 link1-link4 estaba a 3 mm
# pares que por construcción siempre están cerca; None = lo revisa SelfCollision (cámara) o no puede chocar
NEED = {('link_base', 'link2'): None, ('link2', 'link4'): 0.028, ('link4', 'link6'): None,
        ('link5', TOOL): None, ('link4', TOOL): 0.015,
        # la manguera de la ventosa y el cable de la cámara no están en el modelo: más espacio alrededor de la herramienta
        ('link_base', TOOL): 0.060, ('link1', TOOL): 0.060, ('link2', TOOL): 0.060, ('link3', TOOL): 0.060}


def _thin(P, spacing):
    """Un punto por celda de lado spacing."""
    return P[np.unique(np.round(P / spacing).astype(int), axis=0, return_index=True)[1]]


def _surface(g, spacing, resolve):
    """Puntos de la superficie de un <mesh>, <box>, <cylinder> o <sphere> del URDF."""
    if g.tag == 'mesh':
        return sample_surface(load_stl(resolve(g.get('filename'))) * [float(v) for v in g.get('scale', '1 1 1').split()], spacing)
    if g.tag == 'box':
        h = np.array([float(v) for v in g.get('size').split()]) / 2
        axes = [np.linspace(-v, v, max(2, int(np.ceil(2 * v / spacing)) + 1)) for v in h]
        P = np.stack(np.meshgrid(*axes, indexing='ij'), -1).reshape(-1, 3)
        return P[(np.abs(P) >= h - 1e-9).any(1)]
    r = float(g.get('radius'))
    a = np.linspace(0, 2 * np.pi, int(np.ceil(2 * np.pi * r / spacing)) + 1)
    if g.tag == 'sphere':
        b = np.linspace(0, np.pi, int(np.ceil(np.pi * r / spacing)) + 1)
        A, B = (v.ravel() for v in np.meshgrid(a, b))
        return r * np.c_[np.sin(B) * np.cos(A), np.sin(B) * np.sin(A), np.cos(B)]
    if g.tag != 'cylinder':
        raise ValueError(f'geometría de colisión desconocida: {g.tag}')
    z = float(g.get('length')) / 2
    ring = [(r, v) for v in np.linspace(-z, z, max(2, int(np.ceil(2 * z / spacing)) + 1))]
    ring += [(v, s * z) for v in np.linspace(0, r, int(np.ceil(r / spacing)) + 1) for s in (-1, 1)]
    return np.vstack([np.c_[v * np.cos(a), v * np.sin(a), np.full(len(a), h)] for v, h in ring])


class Links:
    def __init__(self, urdf, spacing=0.005, resolve=resolve_mesh):
        root = ET.fromstring(urdf)
        self.up = {j.find('child').get('link'): j for j in root.findall('joint')}
        parts = {}
        for el in root.findall('link'):
            name = el.get('name')
            group = self.group(name)
            if group is None:
                continue
            T0 = self.fixed_to_link6(name) if group == TOOL else np.eye(4)
            for c in el.findall('collision'):
                T = T0 @ _origin(c)
                parts.setdefault(group, []).append(_surface(c.find('geometry')[0], spacing, resolve) @ T[:3, :3].T + T[:3, 3])
        missing = [g for g in ARM + ['link6', TOOL] if g not in parts]
        if missing:
            raise ValueError(f'el URDF no trae la forma de {missing}')
        self.pts = {k: _thin(np.vstack(v), spacing) for k, v in parts.items()}
        self.tree = {k: cKDTree(v) for k, v in self.pts.items()}
        self.mid = {k: (v.min(0) + v.max(0)) / 2 for k, v in self.pts.items()}
        self.rad = {k: float(np.linalg.norm(v - self.mid[k], axis=1).max()) for k, v in self.pts.items()}
        order = ARM + ['link6', TOOL]
        self.pairs = [(a, b) for i, a in enumerate(order) for b in order[i + 2:]]
        self.need = {p: NEED.get(p, FAR) for p in self.pairs}

    def chain(self, link):
        out = []
        while link in self.up:
            out.append(self.up[link])
            link = out[-1].find('parent').get('link')
        return out[::-1]

    def group(self, link):
        if link in ARM + ['link6']:
            return link
        return TOOL if 'link6' in [j.find('parent').get('link') for j in self.chain(link)] else None

    def fixed_to_link6(self, link):
        T = np.eye(4)
        for j in self.chain(link)[::-1]:
            if j.find('child').get('link') == 'link6':
                break
            T = _origin(j) @ T
        return T

    def frames(self, q):
        F, T = {}, np.eye(4)
        for j in self.chain('link6'):
            F.setdefault(j.find('parent').get('link'), T)
            T = T @ _origin(j)
            if j.get('type') in ('revolute', 'continuous'):
                T = T @ _axis_angle(np.array([float(v) for v in j.find('axis').get('xyz').split()]),
                                    float(q[int(j.get('name')[-1]) - 1]))
        F['link6'] = F[TOOL] = T
        return F

    def _dist(self, F, a, b, limit):
        """Distancia mínima entre dos piezas; inf si pasa de limit."""
        Ta, Tb = F[a], F[b]
        ca, cb = Ta[:3, :3] @ self.mid[a] + Ta[:3, 3], Tb[:3, :3] @ self.mid[b] + Tb[:3, 3]
        if np.linalg.norm(ca - cb) - self.rad[a] - self.rad[b] > limit:
            return np.inf
        R, t = Ta[:3, :3].T @ Tb[:3, :3], Ta[:3, :3].T @ (Tb[:3, 3] - Ta[:3, 3])
        P = self.pts[b] @ R.T + t                                          # b en el marco de a
        P = P[np.linalg.norm(P - self.mid[a], axis=1) <= self.rad[a] + limit]
        return float(self.tree[a].query(P, distance_upper_bound=limit)[0].min()) if len(P) else np.inf

    def distances(self, q, limit=0.4):
        """{(pieza, pieza): distancia m} de los pares no vecinos."""
        F = self.frames(q)
        return {p: self._dist(F, *p, limit) for p in self.pairs}

    def margin(self, q):
        F, best = self.frames(q), (np.inf, None)
        for p, need in self.need.items():
            if need is not None:
                d = self._dist(F, *p, min(0.4, best[0] + need)) - need
                if d < best[0]:
                    best = (d, p)
        return best

    def path(self, a, b, step=np.radians(5)):
        """margin de cada punto de la recta en articulaciones a -> b."""
        a, b = np.asarray(a, float), np.asarray(b, float)
        n = max(2, int(np.ceil(np.abs(b - a).max() / step)) + 1)
        return [self.margin(a + s * (b - a)) for s in np.linspace(0, 1, n)]

    def path_margin(self, a, b, step=np.radians(5)):
        return min(self.path(a, b, step), key=lambda m: m[0])


def moves_away(margins, slack=0.003):
    """Para salir de una pose demasiado cercana: el margen nunca cae más de slack por debajo del mejor ya alcanzado
    (contado hasta 0), así una pérdida lenta también se rechaza."""
    best = -np.inf
    for m in margins:
        best = max(best, min(m, 0.0))
        if m < best - slack:
            return False
    return True
