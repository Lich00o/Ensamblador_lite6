"""Autocolisión cámara-brazo del Lite 6 (sin MoveIt ni librerías de colisión).

La cámara con su soporte se modela como la caja de `sim_camera` (CAMERA_BOX_CENTER/SIZE, marco link6 =
link_eef). Los eslabones usan las mallas de colisión del URDF (robot_description), muestreadas en su
superficie cada ~`spacing` m. La holgura es la menor distancia con signo de esos puntos a la caja
(negativa = se meten en la caja). Con superficie densa basta: si la caja entra en un eslabón, la superficie
del eslabón cruza la caja.

    sc = SelfCollision.from_urdf(urdf_xml)
    sc.clearance(q)          -> (holgura_m, eslabón más cercano)
    sc.path_clearance(q0, q1) -> peor holgura del tramo en articulaciones
"""
from __future__ import annotations

import os
import struct
import xml.etree.ElementTree as ET

import numpy as np

from lite6_handeye import sim_camera

CHECK_LINKS = ('link_base', 'link1', 'link2', 'link3', 'link4')   # link5 es vecino del flange: se omite


def _rpy(r, p, y):
    cr, sr, cp, sp, cy, sy = np.cos(r), np.sin(r), np.cos(p), np.sin(p), np.cos(y), np.sin(y)
    return np.array([[cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
                     [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr],
                     [-sp, cp * sr, cp * cr]])


def _T(xyz, rpy):
    T = np.eye(4)
    T[:3, :3] = _rpy(*rpy)
    T[:3, 3] = xyz
    return T


def _origin(el):
    o = el.find('origin') if el is not None else None
    if o is None:
        return np.eye(4)
    xyz = [float(v) for v in o.get('xyz', '0 0 0').split()]
    rpy = [float(v) for v in o.get('rpy', '0 0 0').split()]
    return _T(xyz, rpy)


def load_stl(path: str) -> np.ndarray:
    """Triángulos (N x 3 x 3) de un STL binario o ASCII."""
    with open(path, 'rb') as f:
        data = f.read()
    if data[:5] == b'solid' and b'facet' in data[:512]:
        v = [list(map(float, ln.split()[1:4])) for ln in data.decode('ascii', 'ignore').splitlines()
             if ln.strip().startswith('vertex')]
        return np.array(v, float).reshape(-1, 3, 3)
    n = struct.unpack('<I', data[80:84])[0]
    rec = np.frombuffer(data[84:84 + 50 * n], dtype=np.dtype([('n', '<f4', 3), ('v', '<f4', (3, 3)),
                                                               ('a', '<u2')]))
    return rec['v'].astype(float)


def sample_surface(tris: np.ndarray, spacing: float) -> np.ndarray:
    """Puntos sobre los triángulos a ~spacing m (vértices + grilla baricéntrica)."""
    pts = [tris.reshape(-1, 3)]
    for a, b, c in tris:
        n = int(np.ceil(max(np.linalg.norm(b - a), np.linalg.norm(c - a), np.linalg.norm(c - b)) / spacing))
        if n < 2:
            continue
        i, j = np.meshgrid(np.arange(n + 1), np.arange(n + 1))
        m = (i + j) <= n
        u, v = i[m] / n, j[m] / n
        pts.append(a + np.outer(u, b - a) + np.outer(v, c - a))
    return np.unique(np.round(np.vstack(pts), 4), axis=0)


def box_signed_distance(p: np.ndarray, half: np.ndarray) -> np.ndarray:
    """Distancia con signo de puntos (en el marco de la caja, centro 0) a una caja de semilados half."""
    d = np.abs(p) - half
    outside = np.linalg.norm(np.maximum(d, 0.0), axis=1)
    inside = np.minimum(np.max(d, axis=1), 0.0)
    return outside + inside


def resolve_mesh(uri: str) -> str:
    if uri.startswith('package://'):
        pkg, rel = uri[len('package://'):].split('/', 1)
        from ament_index_python.packages import get_package_share_directory
        return os.path.join(get_package_share_directory(pkg), rel)
    return uri[len('file://'):] if uri.startswith('file://') else uri


class SelfCollision:
    def __init__(self, joints, link_points, box_center=sim_camera.CAMERA_BOX_CENTER,
                 box_size=sim_camera.CAMERA_BOX_SIZE, tool_link='link6'):
        self.joints = joints                  # cadena link_base -> tool_link: [(T_origen, eje o None)]
        self.chain_links = [j['child'] for j in joints]
        self.pts = link_points                # eslabón -> puntos (M x 3) en su marco
        self.box_c = np.asarray(box_center, float)
        self.half = np.asarray(box_size, float) / 2
        self.tool_link = tool_link

    @classmethod
    def from_urdf(cls, xml: str, spacing: float = 0.004, links=CHECK_LINKS, tool_link='link6', **kw):
        root = ET.fromstring(xml)
        by_child = {j.find('child').get('link'): j for j in root.findall('joint')}
        chain, link = [], tool_link
        while link in by_child and link != 'link_base':
            j = by_child[link]
            ax = j.find('axis')
            chain.append({'child': link, 'T': _origin(j), 'type': j.get('type'),
                          'axis': np.array([float(v) for v in ax.get('xyz').split()]) if ax is not None else None})
            link = j.find('parent').get('link')
        chain.reverse()
        pts = {}
        for el in root.findall('link'):
            name = el.get('name')
            col = el.find('collision')
            if name not in links or col is None or col.find('geometry/mesh') is None:
                continue
            tris = load_stl(resolve_mesh(col.find('geometry/mesh').get('filename')))
            P = sample_surface(tris, spacing)
            To = _origin(col)
            pts[name] = P @ To[:3, :3].T + To[:3, 3]
        return cls(chain, pts, tool_link=tool_link, **kw)

    def link_frames(self, q) -> dict:
        T = np.eye(4)
        out = {'link_base': T.copy()}
        k = 0
        for j in self.joints:
            T = T @ j['T']
            if j['type'] in ('revolute', 'continuous'):
                R = _axis_angle(j['axis'], float(q[k]))
                k += 1
                T = T @ R
            out[j['child']] = T.copy()
        return out

    def clearance(self, q) -> tuple[float, str]:
        F = self.link_frames(q)
        T_box = F[self.tool_link].copy()
        T_box[:3, 3] = T_box[:3, :3] @ self.box_c + T_box[:3, 3]
        Rb, tb = T_box[:3, :3], T_box[:3, 3]
        best, who = np.inf, ''
        for name, P in self.pts.items():
            T = F[name]
            pw = P @ T[:3, :3].T + T[:3, 3]
            pb = (pw - tb) @ Rb                       # al marco de la caja
            d = float(np.min(box_signed_distance(pb, self.half)))
            if d < best:
                best, who = d, name
        return best, who

    def path_clearance(self, q0, q1, step_rad: float = 0.03) -> tuple[float, str, float]:
        """Peor holgura en la interpolación lineal en articulaciones q0 -> q1: (holgura, eslabón, s)."""
        q0, q1 = np.asarray(q0, float), np.asarray(q1, float)
        n = max(2, int(np.ceil(np.max(np.abs(q1 - q0)) / step_rad)) + 1)
        worst = (np.inf, '', 0.0)
        for s in np.linspace(0.0, 1.0, n):
            d, who = self.clearance(q0 + s * (q1 - q0))
            if d < worst[0]:
                worst = (d, who, float(s))
        return worst


def _axis_angle(axis, a):
    axis = axis / np.linalg.norm(axis)
    K = np.array([[0, -axis[2], axis[1]], [axis[2], 0, -axis[0]], [-axis[1], axis[0], 0]])
    T = np.eye(4)
    T[:3, :3] = np.eye(3) + np.sin(a) * K + (1 - np.cos(a)) * K @ K
    return T
