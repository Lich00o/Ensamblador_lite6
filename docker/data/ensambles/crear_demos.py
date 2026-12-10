#!/usr/bin/env python3
"""Tres ensambles de demostración con los cubos reales impresos (30 mm, holgura 1.5 mm entre caras).

Los colores van en el displayColor de cada cubo, así el ejecutor sabe qué cubo buscar sin piece_colors.
Cubos disponibles: verde x3, rojo, celeste, amarillo.

    python3 crear_demos.py [carpeta]
      demo1_piramide.usda  verde + rojo en el suelo, celeste encima sobre la junta (puente)
      demo2_torre.usda     rojo / verde / amarillo apilados (3 niveles)
      demo3_esquina.usda   L en el suelo: verde en la esquina, celeste a un lado, amarillo al otro
      demo4_piramide_impresa.usda  verde + rojo en el suelo, amarillo encima (cubos impresos 3D)
"""
import os
import sys

from pxr import Gf, Usd, UsdGeom, UsdPhysics

L = 0.030
GAP = 0.0015
P = L + GAP                       # paso entre centros de cubos vecinos en el suelo
H = L / 2
COLOR = {'rojo': (0.85, 0.10, 0.10), 'celeste': (0.30, 0.75, 0.95), 'verde': (0.10, 0.70, 0.20),
         'amarillo': (0.95, 0.80, 0.10)}


def ensamble(path, cubos, uniones):
    """cubos: {nombre: (color, (x, y, z_centro))}; uniones: [(abajo, arriba)] (apoyos)."""
    if os.path.exists(path):
        os.remove(path)
    st = Usd.Stage.CreateNew(path)
    UsdGeom.SetStageUpAxis(st, UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(st, 1.0)
    st.SetDefaultPrim(UsdGeom.Xform.Define(st, '/ensamble').GetPrim())
    pos = {}
    for nombre, (color, (x, y, z)) in cubos.items():
        xf = UsdGeom.Xform.Define(st, f'/ensamble/{nombre}')
        xf.AddTranslateOp().Set(Gf.Vec3d(x, y, z))
        c = UsdGeom.Cube.Define(st, f'/ensamble/{nombre}/geom')
        c.CreateSizeAttr(L)
        c.CreateDisplayColorAttr([Gf.Vec3f(*COLOR[color])])
        UsdPhysics.RigidBodyAPI.Apply(xf.GetPrim())
        UsdPhysics.MassAPI.Apply(xf.GetPrim()).CreateMassAttr(0.02)
        pos[nombre] = (x, y, z)
    for a, b in uniones:
        m = [(pos[a][i] + pos[b][i]) / 2 for i in range(3)]
        j = UsdPhysics.FixedJoint.Define(st, f'/ensamble/{a}_{b}')
        j.CreateBody0Rel().SetTargets([f'/ensamble/{a}'])
        j.CreateBody1Rel().SetTargets([f'/ensamble/{b}'])
        j.CreateLocalPos0Attr(Gf.Vec3f(*[m[i] - pos[a][i] for i in range(3)]))
        j.CreateLocalPos1Attr(Gf.Vec3f(*[m[i] - pos[b][i] for i in range(3)]))
    st.GetRootLayer().Save()
    return path


d = sys.argv[1] if len(sys.argv) > 1 else os.path.dirname(os.path.abspath(__file__))
print(ensamble(f'{d}/demo1_piramide.usda', {
    'base_verde': ('verde', (-P / 2, 0, H)),
    'base_rojo': ('rojo', (P / 2, 0, H)),
    'cima_celeste': ('celeste', (0, 0, H + L)),
}, [('base_verde', 'cima_celeste'), ('base_rojo', 'cima_celeste')]))
print(ensamble(f'{d}/demo2_torre.usda', {
    'n1_rojo': ('rojo', (0, 0, H)),
    'n2_verde': ('verde', (0, 0, H + L)),
    'n3_amarillo': ('amarillo', (0, 0, H + 2 * L)),
}, [('n1_rojo', 'n2_verde'), ('n2_verde', 'n3_amarillo')]))
print(ensamble(f'{d}/demo3_esquina.usda', {
    'esquina_verde': ('verde', (0, 0, H)),
    'brazo_x_celeste': ('celeste', (P, 0, H)),
    'brazo_y_amarillo': ('amarillo', (0, P, H)),
}, [('esquina_verde', 'brazo_x_celeste'), ('esquina_verde', 'brazo_y_amarillo')]))   # uniones de costado
print(ensamble(f'{d}/demo4_piramide_impresa.usda', {     # cubos impresos 3D de 30 mm (sin deformación)
    'base_verde': ('verde', (-P / 2, 0, H)),
    'base_rojo': ('rojo', (P / 2, 0, H)),
    'cima_amarillo': ('amarillo', (0, 0, H + L)),
}, [('base_verde', 'cima_amarillo'), ('base_rojo', 'cima_amarillo')]))
