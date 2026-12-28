#!/usr/bin/env python3
"""Choques del robot en Genesis (mallas reales, cámara, ventosa y mesa) a lo largo del plan de calib_estereo.py.

  python3 choque_genesis.py /salida/estereo_plan.json /salida/retroceso.json     termina con 1 si algo choca
Primero comprueba que detecta el choque conocido del 2026-12-28 (hombro contra antebrazo).
"""
import json
import os
import sys

import genesis as gs
import numpy as np

import autochoque
from lite6_handeye import genesis_scene as G, sim_camera, zed_camera
from lite6_handeye.transforms import inv_T

N = 256
STOPPED = np.radians([48.46, -47.0, 7.38, -34.45, 57.11, 93.54])      # donde el robot cortó con C22
BAD = np.radians([49.3, -49.6, 4.9, -35.6, 57.0, 92.0])               # a donde iba
GOOD = [np.radians(v) for v in ([0, 46, 64, 0, 18, 180], [15.8, -5.9, 53.4, 0, 59.2, 105.8], [32.2, 4.1, 56.4, -11.3, 59.5, 123.6])]

cam = zed_camera.load(os.environ.get('ZED_YAML', zed_camera.PATH))
desc = G.robot_description(cam.X @ inv_T(sim_camera.T_LINK_OPTICAL), zed=True)
root = G.ET.fromstring(desc)
for m in root.iter('mesh'):
    if m.get('filename').startswith('file://'):
        m.set('filename', autochoque.mesh_path(m.get('filename')))
with open('/tmp/lite6.urdf', 'w') as f:
    f.write(G.urdf_for_genesis(G.ET.tostring(root, encoding='unicode')))
gs.init(backend=gs.gpu, logging_level='warning')
scene = gs.Scene(rigid_options=gs.options.RigidOptions(enable_self_collision=True, enable_neutral_collision=True), show_viewer=False)
table = scene.add_entity(gs.morphs.Plane())
robot = scene.add_entity(gs.morphs.URDF(file='/tmp/lite6.urdf', fixed=True))
scene.build(n_envs=N)
dofs = [robot.get_joint(f'joint{i}').dofs_idx_local[0] for i in range(1, 7)]
name = {g.idx: link.name for e in (robot, table) for link in e.links for g in link.geoms}
name.update({g.idx: 'mesa' for link in table.links for g in link.geoms})


def pairs(Q):
    """Pares en contacto de cada configuración."""
    out = []
    for i in range(0, len(Q), N):
        q = np.asarray(Q[i:i + N])
        full = np.vstack([q, np.tile(q[-1], (N - len(q), 1))])
        robot.set_dofs_position(full, dofs)
        c = robot.detect_collision().cpu().numpy()
        out += [{tuple(sorted((name[int(a)], name[int(b)]))) for a, b in c[k] if a >= 0} for k in range(len(q))]
    return out


base = set.union(*pairs(GOOD))                            # vecinos que se tocan por construcción
print('contactos normales:', sorted(base))
deeper = [STOPPED + s * (BAD - STOPPED) for s in (0, 0.5, 1, 1.5, 2, 3)]
hit = [sorted(p - base) for p in pairs(deeper)]
print('choque conocido (parada, medio, destino, más allá...):', hit)
if not any(hit):
    raise SystemExit('ALTO: Genesis no detecta el choque conocido')
with open(sys.argv[1]) as f:
    d = json.load(f)
route = [np.array(d['inicio'])] + [np.array(p) for p in d['poses']]
Q, tag = [], []
for k, (a, b) in enumerate(zip(route, route[1:])):
    n = int(np.ceil(np.abs(b - a).max() / np.radians(0.5))) + 1
    Q += [a + s * (b - a) for s in np.linspace(0, 1, n)]
    tag += [f'tramo {k + 1}'] * n
bad = {}
for t, p in zip(tag, pairs(Q)):
    if p - base:
        bad.setdefault(t, set()).update(p - base)
if len(sys.argv) > 2:
    with open(sys.argv[2]) as f:
        g = np.array(json.load(f)['pose'])
    back = [sorted(p - base) for p in pairs([STOPPED + s * (g - STOPPED) for s in np.linspace(0, 1, 100)])]
    print('retroceso: contactos en', sum(map(bool, back)), 'de 100 puntos', [b for b in back if b][:1])
print(f'plan: {len(route) - 1} tramos, {len(Q)} puntos cada 0.5°;', f'CHOCA {bad}' if bad else 'SIN CHOQUES')
sys.exit(bool(bad))
