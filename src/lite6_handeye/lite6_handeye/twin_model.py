"""Modelo 3D del robot para la web (gemelo digital y simulador): el mismo URDF del Lite 6 real con el
soporte de cámara, la Orbbec Astra Pro Plus y la ventosa, con las mismas mallas que usa Gazebo.

Las rutas package:// se reescriben a /pkg/<paquete>/<ruta> para que el servidor web las entregue.
"""
from __future__ import annotations

import os
import re

from lite6_handeye import sim_camera, sim_vacuum

SOPORTE = 'package://lite6_handeye/sim/meshes/soporte_camara.stl'
CAMARA = 'package://lite6_handeye/sim/meshes/orbbec_astra_pro_plus.stl'
VENTOSA = 'package://xarm_description/meshes/vacuum_gripper/lite/visual/vacuum_gripper_lite.dae'
# TWIN_CAMERA=zed2i: soporte y cuerpo de la ZED 2i en vez de los de la Orbbec
ZED = os.environ.get('TWIN_CAMERA', '') == 'zed2i'
if ZED:
    SOPORTE = 'package://lite6_handeye/sim/meshes/soporte_zed2i.stl'


def build_urdf(desc: str) -> str:
    """robot_description del Lite 6 (xarm_description) -> URDF visual completo del montaje real."""
    # other_geometry_link es el soporte de cámara (en el robot real va como caja): se dibuja con su CAD
    m = re.search(r'(<link name="other_geometry_link">.*?)<visual>.*?</visual>', desc, re.S)
    if m:
        desc = (desc[:m.start()] + m.group(1)
                + f'<visual><geometry><mesh filename="{SOPORTE}"/></geometry>'
                  '<material name="soporte_pla"><color rgba="0.92 0.92 0.90 1"/></material></visual>'
                + desc[m.end():])
    elif 'soporte_camara' not in desc:
        desc = sim_camera.inject(desc, (
            '<link name="soporte_camara"><visual><geometry>'
            f'<mesh filename="{SOPORTE}"/></geometry>'
            '<material name="soporte_pla"><color rgba="0.92 0.92 0.90 1"/></material></visual></link>'
            '<joint name="soporte_camara_fix" type="fixed"><parent link="link_eef"/>'
            '<child link="soporte_camara"/><origin xyz="0 0 0"/></joint>'))
    if 'camera_body' not in desc:
        desc = sim_camera.inject(desc, sim_camera.zed_body_snippet() if ZED else sim_camera.body_snippet(CAMARA))
    if 'vacuum_gripper_link' not in desc:
        desc = sim_camera.inject(desc, sim_vacuum.urdf_snippet(VENTOSA, []))
    # sin <gazebo> (no aporta a la vista y algunos visores se quejan)
    desc = re.sub(r'<gazebo\b.*?</gazebo>', '', desc, flags=re.S)
    return re.sub(r'package://([A-Za-z0-9_]+)/', r'/pkg/\1/', desc)


def resolve_pkg_path(url_path: str) -> str:
    """'/pkg/<paquete>/<ruta>' -> ruta absoluta dentro del share del paquete (sin salir de él)."""
    from ament_index_python.packages import get_package_share_directory
    parts = url_path.split('/', 3)              # ['', 'pkg', paquete, ruta]
    if len(parts) < 4 or parts[1] != 'pkg':
        raise ValueError('ruta inválida')
    # normpath (no realpath): con --symlink-install las mallas son enlaces a src/, fuera del share
    root = os.path.normpath(get_package_share_directory(parts[2]))
    full = os.path.normpath(os.path.join(root, parts[3]))
    if '..' in parts[3].split('/') or not full.startswith(root + os.sep):
        raise ValueError('ruta fuera del paquete')
    return full


CONTENT_TYPES = {'.stl': 'model/stl', '.dae': 'model/vnd.collada+xml', '.obj': 'text/plain',
                 '.png': 'image/png', '.jpg': 'image/jpeg'}
