"""Nodo ROS 2 de pick & place con la ventosa (Etapa 1).

Cada ronda: (A) apila las piezas de la zona de recogida en una torre en la zona de armado, alineadas
con la mesa; (B) desarma la torre de arriba hacia abajo y deja las piezas en fila en la zona de
recogida. Así se puede repetir sin reacomodar a mano (criterio de la etapa: 20/20 transferencias con
error <= 3 mm).

Por transferencia: punta sobre la pieza -> baja recta a contacto -> vacío -> sube recta y verifica el
agarre (reintenta una vez) -> traslado articular por arriba de todo -> baja recta -> suelta -> sube.

Interfaz (igual en sim y en el robot real):
  - /lite6_traj_controller/follow_joint_trajectory (FollowJointTrajectory)
  - /ufactory/set_vacuum_gripper, /ufactory/get_vacuum_gripper (xarm_msgs)
  - si existe /person_tracker/set_tracking, pausa el seguimiento antes de mover.
Poses de las piezas: piece_source = 'sim' -> /model/<pieza>/pose (Gazebo). Visión: pendiente.
Servicio ~/run (std_srvs/Trigger): corre `rounds` rondas y responde con el resumen.
"""

from __future__ import annotations

import json
import threading
import time

import numpy as np
import rclpy
from builtin_interfaces.msg import Duration
from control_msgs.action import FollowJointTrajectory
from geometry_msgs.msg import PoseStamped
from rclpy.action import ActionClient
from rclpy.callback_groups import ReentrantCallbackGroup
from rclpy.executors import MultiThreadedExecutor
from rclpy.node import Node
from sensor_msgs.msg import JointState
from std_msgs.msg import String
from std_srvs.srv import SetBool, Trigger
from trajectory_msgs.msg import JointTrajectoryPoint
from xarm_msgs.srv import GetInt16, VacuumGripperCtrl

from lite6_handeye import pick_place as pp
from lite6_handeye import sim_vacuum

JOINTS = [f'joint{i}' for i in range(1, 7)]


class PickPlaceNode(Node):
    def __init__(self):
        super().__init__('pick_place')
        d = self.declare_parameter
        d('table.size', [0.80, 0.80])
        d('table.z', 0.0)
        d('tcp_offset_m', sim_vacuum.TCP_OFFSET_M)
        d('zone.pick.center', [0.28, 0.0])
        d('zone.pick.size', [0.12, 0.12])
        d('zone.assembly.center', [0.0, 0.28])
        d('zone.assembly.size', [0.12, 0.12])
        d('zone.discard.center', [0.0, -0.28])
        d('zone.discard.size', [0.10, 0.10])
        d('piece.size', 0.030)
        d('pieces', ['cube_1', 'cube_2', 'cube_3'])
        d('piece_source', 'sim')          # sim: /model/<pieza>/pose de Gazebo
        d('approach_m', 0.05)             # altura de aproximación sobre la cara superior
        d('clearance_m', 0.04)            # margen del traslado por arriba de la pieza más alta
        d('linear_speed', 0.05)           # m/s en las rectas de bajada/subida
        d('joint_speed', 0.8)             # rad/s del traslado articular (eje más exigido)
        d('place_gap_m', 0.001)           # suelta la pieza a 1 mm de apoyar (no empuja la torre)
        d('vacuum_settle_s', 0.3)         # espera tras encender/apagar el vacío
        d('rounds', 1)
        d('run_on_start', False)
        P = lambda n: self.get_parameter(n).value  # noqa: E731
        self.P = P

        cb = ReentrantCallbackGroup()
        self.q = None
        self.poses = {}                   # pieza -> (xyz, yaw)
        self.create_subscription(JointState, '/joint_states', self._on_js, 10, callback_group=cb)
        if P('piece_source') == 'sim':
            for p in P('pieces'):
                self.create_subscription(PoseStamped, sim_vacuum.pose_topic(p),
                                         lambda m, p=p: self._on_pose(p, m), 10, callback_group=cb)
        self.traj = ActionClient(self, FollowJointTrajectory,
                                 '/lite6_traj_controller/follow_joint_trajectory', callback_group=cb)
        self.vset = self.create_client(VacuumGripperCtrl, '/ufactory/set_vacuum_gripper', callback_group=cb)
        self.vget = self.create_client(GetInt16, '/ufactory/get_vacuum_gripper', callback_group=cb)
        self.tracking = self.create_client(SetBool, '/person_tracker/set_tracking', callback_group=cb)
        self.pub_result = self.create_publisher(String, '~/results', 10)
        self.create_service(Trigger, '~/run', self._on_run, callback_group=cb)
        self.busy = threading.Lock()
        if P('run_on_start'):
            threading.Thread(target=self._run_on_start, daemon=True).start()
        self.get_logger().info('pick_place listo: ~/run para empezar')

    # ------------------------------------------------------------------ entradas
    def _on_js(self, m):
        pos = dict(zip(m.name, m.position))
        if all(j in pos for j in JOINTS):
            self.q = np.array([pos[j] for j in JOINTS])

    def _on_pose(self, piece, m):
        p, o = m.pose.position, m.pose.orientation
        self.poses[piece] = (np.array([p.x, p.y, p.z]), pp.yaw_from_quat(o.x, o.y, o.z, o.w))

    # ------------------------------------------------------------------ utilidades
    def _wait(self, fut, timeout=60.0):
        t0 = time.monotonic()
        while not fut.done():
            if time.monotonic() - t0 > timeout:
                raise pp.PlanError('timeout esperando respuesta')
            time.sleep(0.005)
        return fut.result()

    def _settle(self, s):
        time.sleep(s)

    def _run_traj(self, qs, times):
        g = FollowJointTrajectory.Goal()
        g.trajectory.joint_names = JOINTS
        for q, t in zip(qs, times):
            g.trajectory.points.append(JointTrajectoryPoint(
                positions=[float(v) for v in q],
                time_from_start=Duration(sec=int(t), nanosec=int((t % 1.0) * 1e9))))
        h = self._wait(self.traj.send_goal_async(g))
        if not h.accepted:
            raise pp.PlanError('trayectoria rechazada por el controlador')
        r = self._wait(h.get_result_async(), timeout=times[-1] + 10.0).result
        if r.error_code != 0:
            raise pp.PlanError(f'trayectoria falló: {r.error_code} {r.error_string}')

    def move_joint(self, q_goal):
        dq = np.max(np.abs(q_goal - self.q))
        self._run_traj([q_goal], [max(1.0, dq / float(self.P('joint_speed')))])

    def move_line(self, a, b, yaw):
        qs = pp.line(a, b, yaw, self.q, self.tcp)
        dt = np.linalg.norm(np.subtract(b, a)) / float(self.P('linear_speed')) / len(qs)
        self._run_traj(qs, [dt * (i + 1) for i in range(len(qs))])
        return qs[-1]

    def vacuum(self, on):
        r = self._wait(self.vset.call_async(VacuumGripperCtrl.Request(on=on)))
        self._settle(float(self.P('vacuum_settle_s')))
        if r.ret != 0:
            raise pp.PlanError(f'set_vacuum_gripper({on}) ret={r.ret} {r.message}')

    def holding(self):
        return self._wait(self.vget.call_async(GetInt16.Request())).data == 1

    def tcp_now(self):
        return pp.tcp_xyz(self.q, self.tcp)

    def travel_z(self):
        """Altura de la punta para trasladar: por arriba de la pieza más alta + la pieza en la ventosa."""
        tops = [xyz[2] + self.size / 2.0 for xyz, _ in self.poses.values()] or [self.table_z]
        return max(tops) + self.size + float(self.P('clearance_m'))

    # ------------------------------------------------------------------ transferencia
    def transfer(self, piece, dst_xyz, dst_yaw):
        """Lleva la pieza a dst_xyz (centro) con yaw dst_yaw. Devuelve el error medido."""
        src, src_yaw = self.poses[piece]
        top = src[2] + self.size / 2.0
        ap = float(self.P('approach_m'))
        yaw_p = pp.wrap(np.arctan2(src[1], src[0]))           # herramienta mirando "hacia afuera"
        z_tr = self.travel_z()

        # 1) sobre la pieza, por arriba de todo (si la ventosa ya está vertical, primero sube recto;
        # si no, p. ej. desde la pose de inicio, va directo con un movimiento articular)
        up = self.tcp_now()
        if self._tool_vertical() and up[2] < z_tr:
            self.move_line(up, [up[0], up[1], z_tr], self._yaw_now())
        seed = self.q.copy()
        seed[0] = np.arctan2(src[1], src[0])
        q_above = pp.solve([src[0], src[1], z_tr], yaw_p, seed, self.tcp)
        self._check_travel(self.q, q_above, z_tr)
        self.move_joint(q_above)
        # 2) baja a contacto, vacío, sube y verifica (un reintento)
        for attempt in (1, 2):
            self.move_line([src[0], src[1], z_tr], [src[0], src[1], top + ap], yaw_p)
            self.move_line([src[0], src[1], top + ap], [src[0], src[1], top], yaw_p)
            self.vacuum(True)
            self.move_line([src[0], src[1], top], [src[0], src[1], z_tr], yaw_p)
            if self._grasp_ok(piece, src):
                break
            self.get_logger().warn(f'{piece}: agarre fallido (intento {attempt})')
            self.vacuum(False)
            if attempt == 2:
                raise pp.PlanError(f'{piece}: no se pudo agarrar')
            src, src_yaw = self.poses[piece]
            top = src[2] + self.size / 2.0
        # 3) traslado por arriba y bajada al destino
        dst_top = dst_xyz[2] + self.size / 2.0
        yaw_ref = pp.wrap(np.arctan2(dst_xyz[1], dst_xyz[0]))
        yaw_d = pp.place_yaw(src_yaw, yaw_p, dst_yaw, yaw_ref)
        z_tr = max(z_tr, dst_top + float(self.P('place_gap_m')) + ap)
        seed = self.q.copy()
        seed[0] = np.arctan2(dst_xyz[1], dst_xyz[0])
        q_dst = pp.solve([dst_xyz[0], dst_xyz[1], z_tr], yaw_d, seed, self.tcp)
        self._check_travel(self.q, q_dst, z_tr)
        self.move_joint(q_dst)
        place = dst_top + float(self.P('place_gap_m'))
        self.move_line([dst_xyz[0], dst_xyz[1], z_tr], [dst_xyz[0], dst_xyz[1], place + ap], yaw_d)
        self.move_line([dst_xyz[0], dst_xyz[1], place + ap], [dst_xyz[0], dst_xyz[1], place], yaw_d)
        self.vacuum(False)
        self.move_line([dst_xyz[0], dst_xyz[1], place], [dst_xyz[0], dst_xyz[1], place + ap], yaw_d)
        self._settle(0.5)
        got, got_yaw = self.poses[piece]
        return {'piece': piece, 'xy_mm': 1000 * float(np.hypot(*(got[:2] - dst_xyz[:2]))),
                'z_mm': 1000 * float(got[2] - dst_xyz[2]),
                'yaw_deg': float(np.degrees(pp.yaw_error(got_yaw, dst_yaw)))}

    def _tool_vertical(self, tol_deg=5.0):
        return pp.lite6_fk(self.q)[2, 2] < -np.cos(np.radians(tol_deg))

    def _yaw_now(self):
        R = pp.lite6_fk(self.q)[:3, :3]
        return float(np.arctan2(R[1, 0], R[0, 0]))

    def _check_travel(self, q0, q1, z_tr):
        """El traslado articular no debe bajar la punta (con la pieza colgando) a la altura de las piezas."""
        low = pp.min_tcp_height(q0, q1, self.tcp)
        floor = z_tr - float(self.P('clearance_m')) * 0.5
        if low < floor:
            raise pp.PlanError(f'el traslado baja la punta a {low:.3f} m (mínimo {floor:.3f})')

    def _grasp_ok(self, piece, src):
        if not self.holding():
            return False
        if self.P('piece_source') == 'sim':        # en sim se puede comprobar que la pieza subió
            self._settle(0.2)
            return self.poses[piece][0][2] > src[2] + 0.02
        return True

    # ------------------------------------------------------------------ rondas
    def run(self, rounds):
        self.tcp = float(self.P('tcp_offset_m'))
        self.size = float(self.P('piece.size'))
        self.table_z = float(self.P('table.z'))
        pieces = list(self.P('pieces'))
        t0 = time.monotonic()
        while (self.q is None or any(p not in self.poses for p in pieces)) and time.monotonic() - t0 < 10:
            time.sleep(0.1)
        if self.q is None:
            raise pp.PlanError('sin /joint_states')
        missing = [p for p in pieces if p not in self.poses]
        if missing:
            raise pp.PlanError(f'sin pose de {missing}')
        if self.tracking.wait_for_service(timeout_sec=0.5):
            self._wait(self.tracking.call_async(SetBool.Request(data=False)))
            self.get_logger().info('seguimiento de personas en pausa')
        asm = self.P('zone.assembly.center')
        pick_c = self.P('zone.pick.center')
        results = []
        for r in range(rounds):
            # A) recogida -> torre en armado (más cercana a la base primero: deja libre el resto)
            order = sorted(pieces, key=lambda p: np.hypot(*self.poses[p][0][:2]))
            for lvl, p in enumerate(order):
                res = self.transfer(p, pp.stack_slot(asm, lvl, self.size, self.table_z), 0.0)
                self._report(r, 'apilar', res, results)
            # B) torre -> fila en recogida (de arriba hacia abajo)
            slots = pp.row_slots(pick_c, len(pieces), self.size, self.table_z)
            for p, slot in zip(reversed(order), slots):
                res = self.transfer(p, slot, 0.0)
                self._report(r, 'devolver', res, results)
        xy = np.array([x['xy_mm'] for x in results])
        ok = int(np.sum(xy <= 3.0))
        return (f'{ok}/{len(results)} transferencias con error XY <= 3 mm | XY medio {xy.mean():.2f} mm, '
                f'máx {xy.max():.2f} mm | Z máx {max(abs(x["z_mm"]) for x in results):.2f} mm | '
                f'yaw máx {max(x["yaw_deg"] for x in results):.2f}°')

    def _report(self, rnd, phase, res, results):
        res.update({'round': rnd + 1, 'phase': phase})
        results.append(res)
        self.pub_result.publish(String(data=json.dumps(res)))
        self.get_logger().info(f'[ronda {rnd + 1} {phase}] {res["piece"]}: XY {res["xy_mm"]:.2f} mm, '
                               f'Z {res["z_mm"]:+.2f} mm, yaw {res["yaw_deg"]:.2f}°')

    def _on_run(self, req, resp):
        if not self.busy.acquire(blocking=False):
            resp.success, resp.message = False, 'ya hay una corrida en curso'
            return resp
        try:
            resp.message = self.run(int(self.P('rounds')))
            resp.success = True
        except pp.PlanError as e:
            resp.success, resp.message = False, f'abortado: {e}'
            try:
                self.vacuum(False)
            except Exception:  # noqa: BLE001
                pass
        finally:
            self.busy.release()
        (self.get_logger().info if resp.success else self.get_logger().error)(resp.message)
        return resp

    def _run_on_start(self):
        time.sleep(3.0)
        resp = self._on_run(None, Trigger.Response())
        print(resp.message, flush=True)


def main(args=None):
    rclpy.init(args=args)
    node = PickPlaceNode()
    ex = MultiThreadedExecutor(num_threads=4)
    ex.add_node(node)
    try:
        ex.spin()
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == '__main__':
    main()
