#!/usr/bin/env python3
"""Lo común de los scripts que mueven el robot: modelo de choque entre piezas y registro de la última pose buena.

El modelo está en lite6_handeye/link_clearance.py (lo usa también la app de armado).
"""
import json
import os
import time

from lite6_handeye import link_clearance
from lite6_handeye.self_collision import resolve_mesh

RETRO = '/salida/retroceso.json'


def mesh_path(uri):
    """La malla instalada o, si la imagen es más vieja que el código, la de /codigo."""
    p = resolve_mesh(uri)
    return p if os.path.exists(p) else p.replace(p.split('/sim/')[0], '/codigo')


def links(cam):
    from lite6_handeye import genesis_scene as G, sim_camera
    from lite6_handeye.transforms import inv_T
    return link_clearance.Links(G.robot_description(cam.X @ inv_T(sim_camera.T_LINK_OPTICAL), zed=True), resolve=mesh_path)


def anotar(q):
    """Guarda la pose desde la que sale un movimiento ya revisado: ahí vuelve `estereo retroceder` tras un C22."""
    with open(RETRO + '.tmp', 'w') as f:
        json.dump({'pose': [float(v) for v in q], 'hora': time.strftime('%Y-%m-%d %H:%M:%S')}, f)
    os.replace(RETRO + '.tmp', RETRO)
