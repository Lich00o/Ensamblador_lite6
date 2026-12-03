#!/usr/bin/env python3
"""Ensambles de ejemplo con los cubos reales (29 mm): torre y puente. Uniones fijas (se apoyan de arriba).
    python3 crear_ejemplos.py [carpeta]   -> torre_3_cubos.usda, puente_3_cubos.usda
"""
import os
import sys

from pxr import Gf, Usd, UsdGeom, UsdPhysics

L = 0.029
COLOR = {'rojo': (0.85, 0.1, 0.1), 'celeste': (0.3, 0.75, 0.95), 'verde': (0.1, 0.7, 0.2)}


def ensamble(path, cubos, uniones):
    if os.path.exists(path):
        os.remove(path)
    st = Usd.Stage.CreateNew(path)
    UsdGeom.SetStageUpAxis(st, UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(st, 1.0)
    st.SetDefaultPrim(UsdGeom.Xform.Define(st, '/ensamble').GetPrim())
    P = {}
    for nombre, (x, y, z) in cubos.items():
        xf = UsdGeom.Xform.Define(st, f'/ensamble/{nombre}')
        xf.AddTranslateOp().Set(Gf.Vec3d(x, y, z))
        c = UsdGeom.Cube.Define(st, f'/ensamble/{nombre}/geom')
        c.CreateSizeAttr(L)
        c.CreateDisplayColorAttr([Gf.Vec3f(*COLOR[nombre])])
        UsdPhysics.RigidBodyAPI.Apply(xf.GetPrim())
        UsdPhysics.MassAPI.Apply(xf.GetPrim()).CreateMassAttr(0.02)
        P[nombre] = (x, y, z)
    for a, b in uniones:                      # anclaje: punto medio del contacto, visto desde cada cubo
        m = [(P[a][i] + P[b][i]) / 2 for i in range(3)]
        j = UsdPhysics.FixedJoint.Define(st, f'/ensamble/{a}_{b}')
        j.CreateBody0Rel().SetTargets([f'/ensamble/{a}'])
        j.CreateBody1Rel().SetTargets([f'/ensamble/{b}'])
        j.CreateLocalPos0Attr(Gf.Vec3f(*[m[i] - P[a][i] for i in range(3)]))
        j.CreateLocalPos1Attr(Gf.Vec3f(*[m[i] - P[b][i] for i in range(3)]))
    st.GetRootLayer().Save()
    return path


d = sys.argv[1] if len(sys.argv) > 1 else '.'
h = L / 2
# torre: rojo abajo, celeste, verde arriba
print(ensamble(f'{d}/torre_3_cubos.usda', {'rojo': (0, 0, h), 'celeste': (0, 0, h + L), 'verde': (0, 0, h + 2 * L)},
               [('rojo', 'celeste'), ('celeste', 'verde')]))
# puente: rojo y celeste pegados de costado, verde encima apoyado en los dos (sobre la junta)
print(ensamble(f'{d}/puente_3_cubos.usda', {'rojo': (-h, 0, h), 'celeste': (h, 0, h), 'verde': (0, 0, h + L)},
               [('rojo', 'verde'), ('celeste', 'verde')]))
