#!/usr/bin/env python3
"""Distancias entre todas las piezas del Lite 6 con la ZED 2i, el soporte y la ventosa, y choques en Genesis.

SelfCollision (lite6_handeye) solo mide la caja de la cámara contra el brazo; el 2026-12-28 el robot cortó con C22
(autocolisión) en una pose que ese control daba por buena. Aquí se mide cada par de piezas no vecinas.
"""
import os
import xml.etree.ElementTree as ET

import numpy as np
import trimesh
from scipy.spatial import cKDTree

from lite6_handeye.self_collision import _axis_angle, _origin, resolve_mesh

ARM = ['link_base', 'link1', 'link2', 'link3', 'link4', 'link5']
TOOL = 'herramienta'             # lo que lleva fijo link6: soporte, cámara y ventosa


FAR = 0.040                      # m, mínimo entre piezas no vecinas. En la parada C22 link1-link4 estaba a 3 mm
# pares que por construcción siempre están cerca; None = lo revisa SelfCollision (cámara) o no puede chocar
NEED = {('link_base', 'link2'): None, ('link2', 'link4'): 0.028, ('link4', 'link6'): None,
        ('link5', TOOL): None, ('link4', TOOL): 0.015,
        # la manguera de la ventosa y el cable de la cámara no están en el modelo: más espacio alrededor de la herramienta
        ('link_base', TOOL): 0.060, ('link1', TOOL): 0.060, ('link2', TOOL): 0.060, ('link3', TOOL): 0.060}


def mesh_path(uri):
    """La malla instalada o, si la imagen es más vieja que el código, la de /codigo."""
    p = resolve_mesh(uri)
    return p if os.path.exists(p) else p.replace(p.split('/sim/')[0], '/codigo')


class Links:
    def __init__(self, urdf, n=2500):
        root = ET.fromstring(urdf)
        self.up = {j.find('child').get('link'): j for j in root.findall('joint')}
        self.geo = {}
        for el in root.findall('link'):
            pts = []
            for c in el.findall('collision'):
                g = c.find('geometry')[0]
                f = lambda k, g=g: float(g.get(k))                                     # noqa: E731
                if g.tag == 'mesh':
                    m = trimesh.load(mesh_path(g.get('filename')), force='mesh')
                    m.apply_scale([float(v) for v in g.get('scale', '1 1 1').split()])
                elif g.tag == 'box':
                    m = trimesh.creation.box([float(v) for v in g.get('size').split()])
                elif g.tag == 'cylinder':
                    m = trimesh.creation.cylinder(f('radius'), f('length'))
                else:
                    m = trimesh.creation.icosphere(radius=f('radius'))
                p = np.vstack([trimesh.sample.sample_surface_even(m, n, seed=0)[0], m.vertices[:4000]])
                T = _origin(c)
                pts.append(p @ T[:3, :3].T + T[:3, 3])
            if pts and self.group(el.get('name')):
                self.geo[el.get('name')] = np.vstack(pts)

    def chain(self, link):
        out = []
        while link in self.up:
            out.append(self.up[link])
            link = out[-1].find('parent').get('link')
        return out[::-1]

    def group(self, link):
        names = [j.find('parent').get('link') for j in self.chain(link)]
        if link in ARM + ['link6']:
            return link
        return TOOL if 'link6' in names else None

    def fk(self, link, q):
        T = np.eye(4)
        for j in self.chain(link):
            T = T @ _origin(j)
            if j.get('type') in ('revolute', 'continuous'):
                T = T @ _axis_angle(np.array([float(v) for v in j.find('axis').get('xyz').split()]), float(q[int(j.get('name')[-1]) - 1]))
        return T

    def distances(self, q, skip_near=True):
        """{(pieza, pieza): distancia m} de los pares no vecinos."""
        P = {}
        for name, p in self.geo.items():
            T = self.fk(name, q)
            P.setdefault(self.group(name), []).append(p @ T[:3, :3].T + T[:3, 3])
        P = {k: np.vstack(v) for k, v in P.items()}
        tree = {k: cKDTree(v) for k, v in P.items()}
        order = ARM + ['link6', TOOL]
        return {(a, b): float(tree[a].query(P[b], distance_upper_bound=0.4)[0].min())
                for i, a in enumerate(order) for b in order[i + 2:] if a in P and b in P}

    def margin(self, q):
        """(m de sobra respecto del mínimo de cada par, par): negativo = demasiado cerca."""
        d = self.distances(q)
        return min((v - NEED.get(k, FAR), k) for k, v in d.items() if NEED.get(k, FAR) is not None)

    def path_margin(self, a, b, step=np.radians(5)):
        a, b = np.asarray(a, float), np.asarray(b, float)
        n = max(2, int(np.ceil(np.abs(b - a).max() / step)) + 1)
        return min(self.margin(a + s * (b - a)) for s in np.linspace(0, 1, n))
