"""Ventosa Vacuum Gripper Lite simulada en Gazebo (pick & place).

- `urdf_snippet`: geometría de la ventosa sobre el disco de 10 mm del soporte de cámara, el frame
  `suction_tcp` en la punta y un DetachableJoint por pieza (link6 <-> pieza) para "pegarla".
- `piece_in_contact`: decide qué pieza queda sujeta al encender el vacío: la punta tiene que estar
  apoyada sobre la cara superior (como la copa real, que no levanta nada a distancia).
"""

from __future__ import annotations

import numpy as np

DISC_M = 0.010        # disco sándwich del soporte de cámara: la ventosa apoya en z = 10 mm de link_eef
GRIPPER_LEN_M = 0.061  # acople -> punta de la copa (link_tcp de xarm_description, lite_vacuum_gripper)
TCP_OFFSET_M = DISC_M + GRIPPER_LEN_M
GRIPPER_RADIUS_M = 0.0388
# la colisión termina antes de la punta: la copa real es de goma y cede; si la colisión llegara a la
# punta, al apoyarse empujaría la pieza contra la mesa (control de posición, sin compliancia)
COLLISION_LEN_M = 0.045


def topics(piece):
    """Tópicos de Gazebo (y de ROS, por el puente) del DetachableJoint de una pieza."""
    return f'/suction/{piece}/attach', f'/suction/{piece}/detach', f'/suction/{piece}/state'


def pose_topic(piece):
    """Pose de la pieza en el mundo (PosePublisher del modelo, ver pick_place.sdf)."""
    return f'/model/{piece}/pose'


def urdf_snippet(mesh_uri, pieces, parent_link='link6'):
    """Ventosa + suction_tcp + un DetachableJoint por pieza (el plugin arranca con la pieza pegada:
    sim_vacuum_node las suelta al iniciar). link_eef y la ventosa son fijos: Gazebo los funde en
    link6, por eso el padre del joint es link6."""
    s = (f'<link name="vacuum_gripper_link">'
         f'<inertial><origin xyz="0 0 0.030"/><mass value="0.14"/>'
         f'<inertia ixx="8e-5" iyy="8e-5" izz="1e-4" ixy="0" ixz="0" iyz="0"/></inertial>'
         f'<visual><geometry><mesh filename="{mesh_uri}"/></geometry>'
         f'<material name="vacuum_gripper"><color rgba="0.85 0.85 0.85 1"/></material></visual>'
         f'<collision><origin xyz="0 0 {COLLISION_LEN_M / 2}"/>'
         f'<geometry><cylinder radius="{GRIPPER_RADIUS_M}" length="{COLLISION_LEN_M}"/></geometry></collision>'
         f'</link>'
         f'<joint name="vacuum_gripper_fix" type="fixed"><parent link="link_eef"/>'
         f'<child link="vacuum_gripper_link"/><origin xyz="0 0 {DISC_M}"/></joint>'
         f'<link name="suction_tcp"/>'
         f'<joint name="suction_tcp_joint" type="fixed"><parent link="vacuum_gripper_link"/>'
         f'<child link="suction_tcp"/><origin xyz="0 0 {GRIPPER_LEN_M}"/></joint>'
         f'<gazebo reference="vacuum_gripper_link"><gravity>false</gravity></gazebo>')
    for p in pieces:
        att, det, state = topics(p)
        s += (f'<gazebo><plugin filename="gz-sim-detachable-joint-system" '
              f'name="gz::sim::systems::DetachableJoint">'
              f'<parent_link>{parent_link}</parent_link><child_model>{p}</child_model>'
              f'<child_link>link</child_link><attach_topic>{att}</attach_topic>'
              f'<detach_topic>{det}</detach_topic><output_topic>{state}</output_topic>'
              f'</plugin></gazebo>')
    return s


def srdf_snippet():
    return ''.join(f'  <disable_collisions link1="vacuum_gripper_link" link2="{o}" reason="Adjacent"/>\n'
                   for o in ('link6', 'other_geometry_link', 'camera_body'))


def piece_in_contact(tcp_xyz, pieces, piece_size, xy_tol=0.010, z_tol=0.006):
    """Pieza cuya cara superior toca la punta de la ventosa, o None.

    tcp_xyz: punta de la ventosa en el mundo. pieces: {nombre: (x, y, z_centro)}. Se elige la más
    cercana en XY entre las que cumplen |XY| <= xy_tol y |z_punta - z_cara| <= z_tol."""
    best, best_d = None, None
    for name, (x, y, z) in pieces.items():
        dxy = float(np.hypot(tcp_xyz[0] - x, tcp_xyz[1] - y))
        dz = float(tcp_xyz[2] - (z + piece_size / 2.0))
        if dxy <= xy_tol and abs(dz) <= z_tol and (best_d is None or dxy < best_d):
            best, best_d = name, dxy
    return best
