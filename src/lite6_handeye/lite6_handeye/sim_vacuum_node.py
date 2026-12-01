"""Nodo ROS 2: ventosa simulada con la misma interfaz que el driver xArm del robot real.

Servicios (mismos nombres y tipos que xarm_api, para que el pick & place no distinga sim de real):
  - /ufactory/set_vacuum_gripper (xarm_msgs/srv/VacuumGripperCtrl): on=true pega la pieza cuya cara
    superior toca la punta (sim_vacuum.piece_in_contact); on=false la suelta.
  - /ufactory/get_vacuum_gripper (xarm_msgs/srv/GetInt16): data = 1 si sostiene una pieza.
    En la sim equivale a "pieza agarrada"; en el robot real depende del sensor de la ventosa.

Entradas: /joint_states (punta = FK + TCP_OFFSET_M) y las poses de las piezas que publica Gazebo
(/world/<mundo>/dynamic_pose/info, por ros_gz_bridge). Salidas: /suction/<pieza>/attach|detach
(std_msgs/Empty) hacia los DetachableJoint. El plugin arranca con todas las piezas pegadas: al
iniciar se sueltan.
"""

from __future__ import annotations

import numpy as np
import rclpy
from rclpy.node import Node
from sensor_msgs.msg import JointState
from std_msgs.msg import Empty
from tf2_msgs.msg import TFMessage
from xarm_msgs.srv import GetInt16, VacuumGripperCtrl

from lite6_handeye import sim_vacuum
from lite6_handeye.person_tracker import lite6_fk

JOINTS = [f'joint{i}' for i in range(1, 7)]


class SimVacuumNode(Node):
    def __init__(self):
        super().__init__('sim_vacuum')
        d = self.declare_parameter
        d('pieces', ['cube_1', 'cube_2', 'cube_3'])
        d('piece_size', 0.030)
        d('pose_topic', '/world/pick_place/dynamic_pose/info')
        d('joint_states_topic', '/joint_states')
        d('xy_tol', 0.010)            # m: centro de la copa sobre la cara superior
        d('z_tol', 0.006)             # m: punta apoyada (la copa real cede unos mm)
        P = lambda n: self.get_parameter(n).value  # noqa: E731
        self.pieces = list(P('pieces'))
        self.size = float(P('piece_size'))
        self.xy_tol, self.z_tol = float(P('xy_tol')), float(P('z_tol'))
        self.T_eef_tcp = np.eye(4)
        self.T_eef_tcp[2, 3] = sim_vacuum.TCP_OFFSET_M

        self.q = None
        self.poses = {}
        self.held = None
        self.pub = {p: tuple(self.create_publisher(Empty, t, 10) for t in sim_vacuum.topics(p)[:2])
                    for p in self.pieces}
        self.create_subscription(JointState, P('joint_states_topic'), self._on_js, 10)
        self.create_subscription(TFMessage, P('pose_topic'), self._on_poses, 10)
        self.create_service(VacuumGripperCtrl, '/ufactory/set_vacuum_gripper', self._on_set)
        self.create_service(GetInt16, '/ufactory/get_vacuum_gripper', self._on_get)
        # soltar todo al iniciar (el DetachableJoint arranca pegado); se repite hasta que el puente
        # tenga suscriptor en Gazebo
        self._release_left = 20
        self.create_timer(0.5, self._release_all)
        self.get_logger().info(f'ventosa simulada: piezas {self.pieces}, TCP {sim_vacuum.TCP_OFFSET_M} m')

    def _release_all(self):
        if self._release_left <= 0:
            return
        self._release_left -= 1
        if self.held is None:
            for _, det in self.pub.values():
                det.publish(Empty())

    def _on_js(self, m):
        pos = dict(zip(m.name, m.position))
        if all(j in pos for j in JOINTS):
            self.q = np.array([pos[j] for j in JOINTS])

    def _on_poses(self, m):
        for t in m.transforms:
            if t.child_frame_id in self.pub:
                v = t.transform.translation
                self.poses[t.child_frame_id] = (v.x, v.y, v.z)

    def tcp(self):
        return (lite6_fk(self.q) @ self.T_eef_tcp)[:3, 3]

    def _on_set(self, req, res):
        if not req.on:
            if self.held is not None:
                self.pub[self.held][1].publish(Empty())
                res.message = f'soltada {self.held}'
                self.held = None
            else:
                res.message = 'vacío apagado (sin pieza)'
            res.ret = 0
            self.get_logger().info(res.message)
            return res
        if self.held is not None:
            res.ret, res.message = 0, f'ya sostiene {self.held}'
            return res
        if self.q is None or not self.poses:
            res.ret, res.message = 1, 'sin /joint_states o sin poses de piezas'
            self.get_logger().warn(res.message)
            return res
        tcp = self.tcp()
        p = sim_vacuum.piece_in_contact(tcp, self.poses, self.size, self.xy_tol, self.z_tol)
        if p is None:
            # como el robot real: el vacío se enciende igual, solo que no agarra nada
            res.ret, res.message = 0, f'vacío encendido sin pieza en contacto (punta {np.round(tcp, 4)})'
        else:
            self.pub[p][0].publish(Empty())
            self.held = p
            res.ret, res.message = 0, f'agarrada {p}'
        self.get_logger().info(res.message)
        return res

    def _on_get(self, req, res):
        res.ret, res.data = 0, int(self.held is not None)
        res.message = self.held or ''
        return res


def main(args=None):
    rclpy.init(args=args)
    node = SimVacuumNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == '__main__':
    main()
