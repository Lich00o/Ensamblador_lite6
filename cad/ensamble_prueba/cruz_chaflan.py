#!/usr/bin/env python3
"""Copia de "ensamble de prueba.usd" con chaflán en las aristas de abajo de la cruz (Body2). El original no se toca.

    python3 cruz_chaflan.py original.usd carpeta_salida [chaflan_mm]
      ensamble_de_prueba_chaflan.usd  ensamble completo
      cruz_chaflan.stl                solo la cruz, en mm, para imprimir
"""
import struct
import sys

import numpy as np
from pxr import Usd, UsdGeom, Vt

src, out, ch = sys.argv[1], sys.argv[2], float(sys.argv[3] if len(sys.argv) > 3 else 2.0) / 1000
st = Usd.Stage.Open(src)
mesh = next(p for p in st.Traverse() if p.IsA(UsdGeom.Mesh) and '/Body2' in str(p.GetPath()))
P = np.array(UsdGeom.Mesh(mesh).GetPointsAttr().Get(), float)
lo, hi = P.min(0), P.max(0)
c = (lo + hi) / 2
xs = np.unique(np.round(P[:, 0], 6))
assert len(xs) == 4, 'Body2 no es la cruz esperada'
L, a = (hi[0] - lo[0]) / 2, (xs[2] - xs[1]) / 2          # medio largo y medio ancho de los brazos


def ring(d, z):
    l, w = L - d, a - d
    q = [(l, -w), (l, w), (w, w), (w, l), (-w, l), (-w, w), (-l, w), (-l, -w), (-w, -w), (-w, -l), (w, -l), (w, -w)]
    return [(c[0] + x, c[1] + y, z) for x, y in q]


V = np.array(ring(ch, lo[2]) + ring(0, lo[2] + ch) + ring(0, hi[2]))
F = []
for r in (0, 12):
    for i in range(12):
        j = (i + 1) % 12
        F += [(r + i, r + j, r + 12 + j), (r + i, r + 12 + j, r + 12 + i)]
cap = [(2, 5, 8), (2, 8, 11), (0, 1, 2), (0, 2, 11), (3, 4, 5), (3, 5, 2), (6, 7, 8), (6, 8, 5), (9, 10, 11), (9, 11, 8)]
F += [(24 + i, 24 + j, 24 + k) for i, j, k in cap] + [(i, k, j) for i, j, k in cap]
F = np.array(F)
T = V[F]
vol = np.einsum('ij,ij->i', T[:, 0], np.cross(T[:, 1], T[:, 2])).sum() / 6
edges = {}
for f in F:
    for e in ((f[0], f[1]), (f[1], f[2]), (f[2], f[0])):
        edges[e] = edges.get(e, 0) + 1
assert vol > 0 and all(n == 1 and edges.get(e[::-1]) == 1 for e, n in edges.items()), 'malla abierta o invertida'
N = np.cross(T[:, 1] - T[:, 0], T[:, 2] - T[:, 0])
N /= np.linalg.norm(N, axis=1)[:, None]
with open(f'{out}/cruz_chaflan.stl', 'wb') as f:
    f.write(b'cruz con chaflan (mm)'.ljust(80) + struct.pack('<I', len(F)))
    for n, t in zip(N, 1000 * (T - [c[0], c[1], lo[2]])):
        f.write(struct.pack('<12fH', *n, *t.ravel(), 0))
body = mesh.GetParent().GetPath()
for p in [p.GetPath() for p in mesh.GetParent().GetChildren() if p.GetTypeName() == 'BrepArray']:
    st.RemovePrim(p)                                     # la geometría exacta es la de la cruz sin chaflán
m = UsdGeom.Mesh(st.GetPrimAtPath(f'{body}/Mesh'))
m.GetPointsAttr().Set(Vt.Vec3fArray.FromNumpy(V.astype(np.float32)))
m.GetFaceVertexCountsAttr().Set([3] * len(F))
m.GetFaceVertexIndicesAttr().Set(F.ravel().tolist())
m.GetNormalsAttr().Set(Vt.Vec3fArray.FromNumpy(np.repeat(N, 3, 0).astype(np.float32)))
m.SetNormalsInterpolation('faceVarying')
m.GetExtentAttr().Set(Vt.Vec3fArray.FromNumpy(np.array([V.min(0), V.max(0)], np.float32)))
st.GetRootLayer().Export(f'{out}/ensamble_de_prueba_chaflan.usd')
print(f'cruz {2000 * L:.1f} mm, brazos {2000 * a:.1f} mm, alto {1000 * (hi[2] - lo[2]):.1f} mm, chaflán {1000 * ch:.1f} mm, {1e6 * vol:.1f} cm3')
