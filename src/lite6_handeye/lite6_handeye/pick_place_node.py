"""Nodo ROS 2 de pick & place con la ventosa (Etapa 1).

Cada ronda: (A) toma las piezas de la zona de recogida y las apila en una torre en la zona de armado,
alineadas con la mesa; (B) desarma la torre de arriba hacia abajo y deja las piezas en fila en la zona
de recogida. Así se puede repetir sin reacomodar a mano (criterio de la etapa: 20/20 transferencias
con error <= 3 mm).

Por transferencia: punta sobre la pieza -> baja recta a contacto -> vacío -> sube recta y verifica el
agarre (reintenta una vez) -> traslado articular por arriba de todo -> baja recta -> suelta -> sube.

De dónde salen las poses de la fase A (piece_source):
  - 'vision': la cámara de la muñeca mira la zona de recogida desde arriba y piece_detector ajusta
    cada cubo (solo RGB + mesa conocida). La fase B usa las posiciones que el nodo comandó.
  - 'sim': poses exactas de Gazebo (/model/<pieza>/pose), para probar el movimiento solo.
Con sim_truth=true (simulación) se leen además las poses de Gazebo para medir errores: de detección y
de colocación.

Interfaz (igual en sim y en el robot real):
  - /lite6_traj_controller/follow_joint_trajectory (FollowJointTrajectory)
  - /ufactory/set_vacuum_gripper, /ufactory/get_vacuum_gripper (xarm_msgs)
  - si existe /person_tracker/set_tracking, pausa el seguimiento antes de mover.
Servicio ~/run (std_srvs/Trigger): corre `rounds` rondas y responde con el resumen.
"""

from __future__ import annotations

import json
import os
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
from sensor_msgs.msg import CameraInfo, Image, JointState
from std_msgs.msg import String
from std_srvs.srv import SetBool, Trigger
from trajectory_msgs.msg import JointTrajectoryPoint
from xarm_msgs.srv import GetInt16, VacuumGripperCtrl

from lite6_handeye import calib_io, piece_detector, sim_vacuum
from lite6_handeye import pick_place as pp
from lite6_handeye.image_conv import image_to_numpy, to_bgr
from lite6_handeye.transforms import T_from_xyz_rpy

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
        d('piece_source', 'vision')       # vision | sim
        d('sim_truth', False)             # leer /model/<pieza>/pose de Gazebo para medir errores
        d('calibration_file', '~/.ros/lite6_handeye/lite6_zed_calib.yaml')   # eef -> óptico
        d('image_topic', '/camera/color/image_raw')
        d('camera_info_topic', '/camera/color/camera_info')
        d('observe_height_m', 0.25)       # centro óptico sobre la mesa al mirar una zona
        d('refine_observe', False)        # antes de agarrar, mirar de nuevo con la cámara sobre la pieza
        d('refine_height_m', 0.15)        # altura de esa segunda mirada (más cerca: menos efecto del error angular)
        d('calib_perturb', [0.0, 0.0, 0.0, 0.0, 0.0, 0.0])  # solo experimentos: error agregado a la
        #                                   calibración [x y z (m) roll pitch yaw (°)], como el del robot real
        d('detect_thr', 30.0)             # distancia Lab mínima al fondo para segmentar
        d('approach_m', 0.05)             # altura de aproximación sobre la cara superior
        d('clearance_m', 0.04)            # margen del traslado por arriba de la pieza más alta
        d('linear_speed', 0.05)           # m/s en las rectas de bajada/subida
        d('joint_speed', 0.8)             # rad/s del traslado articular (eje más exigido)
        d('place_gap_m', 0.001)           # suelta la pieza a 1 mm de apoyar (no empuja la torre)
        d('vacuum_settle_s', 0.3)         # espera tras encender/apagar el vacío
        d('verify_grasp', 'none')         # vacuum: get_vacuum_gripper (sim) | none. En el Lite 6 real
        #                                   get_vacuum_gripper devuelve ret=10 y disparó el error C19
        d('rounds', 1)
        d('run_on_start', False)
        P = lambda n: self.get_parameter(n).value  # noqa: E731
        self.P = P
        self.vision = P('piece_source') == 'vision'

        cb = ReentrantCallbackGroup()
        self.q = None
        self.truth = {}                   # pieza -> (xyz, yaw) de Gazebo (solo sim)
        self.n_late = 0                   # trayectorias que llegaron después de goal_time (aceptadas)
        self.motion = ""                  # último movimiento pedido (para diagnosticar fallas)
        self.img, self.info = None, None
        self.create_subscription(JointState, '/joint_states', self._on_js, 10, callback_group=cb)
        if P('piece_source') == 'sim' or P('sim_truth'):
            for p in P('pieces'):
                self.create_subscription(PoseStamped, sim_vacuum.pose_topic(p),
                                         lambda m, p=p: self._on_truth(p, m), 10, callback_group=cb)
        if self.vision:
            self.X_file = calib_io.tf_dict_to_T(
                calib_io.load_result(os.path.expanduser(P('calibration_file')))['eef_to_optical'])
            self.create_subscription(Image, P('image_topic'), lambda m: setattr(self, 'img', m), 1,
                                     callback_group=cb)
            self.create_subscription(CameraInfo, P('camera_info_topic'), lambda m: setattr(self, 'info', m), 1,
                                     callback_group=cb)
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
        self.get_logger().info(f'pick_place listo ({P("piece_source")}): ~/run para empezar')

    # ------------------------------------------------------------------ entradas
    def _on_js(self, m):
        pos = dict(zip(m.name, m.position))
        if all(j in pos for j in JOINTS):
            self.q = np.array([pos[j] for j in JOINTS])

    def _on_truth(self, piece, m):
        p, o = m.pose.position, m.pose.orientation
        self.truth[piece] = (np.array([p.x, p.y, p.z]), pp.yaw_from_quat(o.x, o.y, o.z, o.w))

    # ------------------------------------------------------------------ utilidades
    def _wait(self, fut, timeout=60.0):
        t0 = time.monotonic()
        while not fut.done():
            if time.monotonic() - t0 > timeout:
                raise pp.PlanError('timeout esperando respuesta')
            time.sleep(0.005)
        return fut.result()

    def _run_traj(self, qs, times):
        q0 = self.q.copy()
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
        if r.error_code == FollowJointTrajectory.Result.GOAL_TOLERANCE_VIOLATED:
            # el controlador da 0.5 s (goal_time) para quedar a < 0.01 rad; en Gazebo el seguimiento
            # por velocidad a veces tarda más en asentarse. Si llega poco después, la trayectoria
            # sirvió; si no, es un error real.
            target = np.asarray(qs[-1], float)
            t0 = time.monotonic()
            while time.monotonic() - t0 < 1.5:
                if np.max(np.abs(self.q - target)) < 0.01:
                    self.n_late += 1
                    return
                time.sleep(0.02)
            err = np.degrees(self.q - target)
            path = [q0] + [np.asarray(q, float) for q in qs]
            low = min(pp.min_tool_height(a, b, self.tcp) for a, b in zip(path[:-1], path[1:]))
            j = int(np.argmax(np.abs(err)))
            names = ['cámara'] * 8 + ['ventosa'] * 8 + ['punta']
            zq, iq = pp.lowest_tool_point(self.q, self.tcp)
            raise pp.PlanError(
                f'trayectoria falló: {r.error_code} {r.error_string} (error final '
                f'{np.max(np.abs(err)):.2f}°; {self.motion}; J{j + 1} corta {err[j]:+.2f}°; '
                f'errores {np.round(err, 1).tolist()}; herramienta más baja en el trayecto {1000 * low:.0f} mm; '
                f'ahora {names[iq]} a {1000 * zq:.0f} mm)')
        if r.error_code != 0:
            raise pp.PlanError(f'trayectoria falló: {r.error_code} {r.error_string}')

    def move_joint(self, q_goal):
        self.motion = (f'articular de TCP {np.round(1000 * self.tcp_now()).astype(int).tolist()} mm a '
                       f'{np.round(1000 * pp.tcp_xyz(q_goal, self.tcp)).astype(int).tolist()} mm')
        dq = np.max(np.abs(q_goal - self.q))
        self._run_traj([q_goal], [max(1.0, dq / float(self.P('joint_speed')))])

    def move_line(self, a, b, yaw):
        self.motion = (f'recta de {np.round(1000 * np.asarray(a)).astype(int).tolist()} mm a '
                       f'{np.round(1000 * np.asarray(b)).astype(int).tolist()} mm')
        qs = pp.line(a, b, yaw, self.q, self.tcp)
        dt = np.linalg.norm(np.subtract(b, a)) / float(self.P('linear_speed')) / len(qs)
        self._run_traj(qs, [dt * (i + 1) for i in range(len(qs))])

    def vacuum(self, on):
        # sync=False: si no, la orden entra en la cola de movimientos del xArm y con el robot quieto
        # no se ejecuta (verificado en el Lite 6 real: ret=0 pero la bomba no arrancaba)
        r = self._wait(self.vset.call_async(VacuumGripperCtrl.Request(on=on, wait=False, sync=False)))
        time.sleep(float(self.P('vacuum_settle_s')))
        if r.ret != 0:
            raise pp.PlanError(f'set_vacuum_gripper({on}) ret={r.ret} {r.message}')

    def holding(self):
        return self._wait(self.vget.call_async(GetInt16.Request())).data == 1

    def tcp_now(self):
        return pp.tcp_xyz(self.q, self.tcp)

    def _tool_vertical(self, tol_deg=5.0):
        return pp.lite6_fk(self.q)[2, 2] < -np.cos(np.radians(tol_deg))

    def _yaw_now(self):
        R = pp.lite6_fk(self.q)[:3, :3]
        return float(np.arctan2(R[1, 0], R[0, 0]))

    def travel_z(self):
        """Altura de la punta para trasladar: por arriba de lo más alto de la mesa (piezas sueltas y la
        torre) + la pieza colgando de la ventosa + margen."""
        top = self.table_z + self.size * max(1, len(self.tower))
        if self.truth:
            top = max(top, max(xyz[2] + self.size / 2.0 for xyz, _ in self.truth.values()))
        return top + self.size + float(self.P('clearance_m'))

    def _check_travel(self, q0, q1, z_tr):
        """El traslado articular no debe bajar la punta (con la pieza colgando) a la altura de las piezas."""
        low = pp.min_tcp_height(q0, q1, self.tcp)
        floor = z_tr - float(self.P('clearance_m')) * 0.5
        if low < floor:
            raise pp.PlanError(f'el traslado baja la punta a {low:.3f} m (mínimo {floor:.3f})')

    def go_above(self, xy, yaw, z_tr):
        """Sube recto (si la ventosa está vertical) y va por arriba hasta xy a la altura z_tr."""
        up = self.tcp_now()
        if self._tool_vertical() and up[2] < z_tr:
            self.move_line(up, [up[0], up[1], z_tr], self._yaw_now())
        seed = self.q.copy()
        seed[0] = np.arctan2(xy[1], xy[0])
        q = pp.solve([xy[0], xy[1], z_tr], yaw, seed, self.tcp)
        self._check_travel(self.q, q, z_tr)
        self.move_joint(q)

    # ------------------------------------------------------------------ visión
    def observe(self, center, size, height=None):
        """Mira la zona desde arriba y devuelve los cubos detectados [(xyz, yaw)]."""
        height = float(self.P('observe_height_m')) if height is None else height
        T_eef = piece_detector.observe_eef_pose(center, height, self.X, self.table_z)
        up = self.tcp_now()
        z_tr = self.travel_z()
        if self._tool_vertical() and up[2] < z_tr:
            self.move_line(up, [up[0], up[1], z_tr], self._yaw_now())
        seed = self.q.copy()
        seed[0] = np.arctan2(T_eef[1, 3], T_eef[0, 3])
        q, ok = pp.lite6_ik_6dof(T_eef, seed)
        if not ok or not pp.within_limits(q):
            raise pp.PlanError('sin IK para la pose de observación')
        self._check_travel(self.q, q, z_tr)
        self.move_joint(q)
        time.sleep(0.5)                               # que se asiente antes de la foto
        self.img = None
        t0 = time.monotonic()
        while (self.img is None or self.info is None) and time.monotonic() - t0 < 5.0:
            time.sleep(0.02)
        if self.img is None or self.info is None:
            raise pp.PlanError('sin imagen o camera_info')
        K = np.array(self.info.k).reshape(3, 3)
        D = np.array(self.info.d) if len(self.info.d) else np.zeros(5)
        raw, enc = image_to_numpy(self.img)
        dets = piece_detector.detect_cubes(to_bgr(raw, enc), pp.lite6_fk(self.q) @ self.X, K, D, center,
                                           size, self.size, self.table_z, float(self.P('detect_thr')))
        z = self.table_z + self.size / 2.0
        return [(np.array([d['x'], d['y'], z]), d['yaw']) for d in dets]

    def refine(self, src, src_yaw):
        """Segunda mirada con la cámara sobre la pieza, más cerca; devuelve la pose refinada (o la
        original si no la encuentra)."""
        dets = self.observe(src[:2], [0.06, 0.06], float(self.P('refine_height_m')))
        if not dets:
            self.get_logger().warn(f'refinado: pieza no encontrada en {np.round(src[:2], 4)}')
            return src, src_yaw
        return min(dets, key=lambda d: np.hypot(*(d[0][:2] - src[:2])))

    def match_truth(self, xyz):
        """Pieza de Gazebo más cercana a xyz (solo para medir en sim)."""
        if not self.truth:
            return None
        return min(self.truth, key=lambda p: np.linalg.norm(self.truth[p][0][:2] - xyz[:2]))

    # ------------------------------------------------------------------ transferencia
    def transfer(self, src, src_yaw, dst_xyz, dst_yaw, name=None, refine=False):
        """Lleva la pieza con centro src (yaw src_yaw) a dst_xyz con yaw dst_yaw. name: pieza de Gazebo
        para medir el error (sim). Devuelve el error medido (si hay verdad) y la pose comandada."""
        t_start = time.monotonic()
        if self.vision and refine:
            src, src_yaw = self.refine(src, src_yaw)
        top = src[2] + self.size / 2.0
        ap = float(self.P('approach_m'))
        yaw_p = pp.wrap(np.arctan2(src[1], src[0]))           # herramienta mirando "hacia afuera"
        z_tr = self.travel_z()
        self.go_above(src, yaw_p, z_tr)
        for attempt in (1, 2):
            self.move_line([src[0], src[1], z_tr], [src[0], src[1], top + ap], yaw_p)
            self.move_line([src[0], src[1], top + ap], [src[0], src[1], top], yaw_p)
            if name in self.truth:
                self.grasp_truth = self.truth[name][0].copy()   # dónde estaba de verdad al agarrarla
            self.vacuum(True)
            self.move_line([src[0], src[1], top], [src[0], src[1], z_tr], yaw_p)
            if self._grasp_ok(name, src):
                break
            self.get_logger().warn(f'agarre fallido en {np.round(src[:2], 4)} (intento {attempt})')
            self.vacuum(False)
            if attempt == 2:
                raise pp.PlanError(f'no se pudo agarrar la pieza en {np.round(src[:2], 4)}')
        dst_top = dst_xyz[2] + self.size / 2.0
        yaw_d = pp.place_yaw(src_yaw, yaw_p, dst_yaw, pp.wrap(np.arctan2(dst_xyz[1], dst_xyz[0])))
        z_tr = max(z_tr, dst_top + float(self.P('place_gap_m')) + ap)
        self.go_above(dst_xyz, yaw_d, z_tr)
        place = dst_top + float(self.P('place_gap_m'))
        self.move_line([dst_xyz[0], dst_xyz[1], z_tr], [dst_xyz[0], dst_xyz[1], place + ap], yaw_d)
        self.move_line([dst_xyz[0], dst_xyz[1], place + ap], [dst_xyz[0], dst_xyz[1], place], yaw_d)
        self.vacuum(False)
        self.move_line([dst_xyz[0], dst_xyz[1], place], [dst_xyz[0], dst_xyz[1], place + ap], yaw_d)
        res = {'piece': name or '?', 'time_s': time.monotonic() - t_start}
        if name in self.truth:
            res['grasp_err_mm'] = 1000 * float(np.hypot(*(self.grasp_truth[:2] - src[:2])))
            time.sleep(0.5)
            got, got_yaw = self.truth[name]
            res.update({'xy_mm': 1000 * float(np.hypot(*(got[:2] - dst_xyz[:2]))),
                        'z_mm': 1000 * float(got[2] - dst_xyz[2]),
                        'yaw_deg': float(np.degrees(pp.yaw_error(got_yaw, dst_yaw)))})
        return res

    def _grasp_ok(self, name, src):
        if self.P('verify_grasp') == 'vacuum' and not self.holding():
            return False
        if name in self.truth:                       # en sim se puede comprobar que la pieza subió
            time.sleep(0.2)
            return self.truth[name][0][2] > src[2] + 0.02
        return True

    # ------------------------------------------------------------------ rondas
    def run(self, rounds):
        self.tcp = float(self.P('tcp_offset_m'))
        self.size = float(self.P('piece.size'))
        self.table_z = float(self.P('table.z'))
        self.tower = []
        self.n_late = 0
        if self.vision:
            e = [float(v) for v in self.P('calib_perturb')]
            self.X = self.X_file @ T_from_xyz_rpy(e[:3], np.radians(e[3:]))
        pieces = list(self.P('pieces'))
        t0 = time.monotonic()
        while self.q is None and time.monotonic() - t0 < 10:
            time.sleep(0.1)
        if self.q is None:
            raise pp.PlanError('sin /joint_states')
        if self.P('piece_source') == 'sim':
            while any(p not in self.truth for p in pieces) and time.monotonic() - t0 < 10:
                time.sleep(0.1)
            if any(p not in self.truth for p in pieces):
                raise pp.PlanError(f'sin pose de Gazebo de {[p for p in pieces if p not in self.truth]}')
        if self.tracking.wait_for_service(timeout_sec=0.5):
            self._wait(self.tracking.call_async(SetBool.Request(data=False)))
            self.get_logger().info('seguimiento de personas en pausa')
        asm = self.P('zone.assembly.center')
        pick_c, pick_s = self.P('zone.pick.center'), self.P('zone.pick.size')
        results = []
        for r in range(rounds):
            # A) recogida -> torre en armado (la más cercana a la base primero)
            if self.vision:
                srcs = self.observe(pick_c, pick_s)
                for xyz, yaw in srcs:
                    n = self.match_truth(xyz)
                    if n:
                        e = 1000 * float(np.hypot(*(self.truth[n][0][:2] - xyz[:2])))
                        self.get_logger().info(f'[ronda {r + 1}] detectado {n}: error de detección {e:.2f} mm')
                srcs = [(xyz, yaw, self.match_truth(xyz)) for xyz, yaw in srcs]
                if not srcs:
                    raise pp.PlanError('no se detectó ninguna pieza en la zona de recogida')
            else:
                srcs = [(self.truth[p][0], self.truth[p][1], p) for p in pieces]
            srcs.sort(key=lambda s: np.hypot(*s[0][:2]))
            for xyz, yaw, name in srcs:
                slot = pp.stack_slot(asm, len(self.tower), self.size, self.table_z)
                res = self.transfer(xyz, yaw, slot, 0.0, name, refine=bool(self.P('refine_observe')))
                self.tower.append((slot, name))
                self._report(r, 'apilar', res, results)
            # B) torre -> fila en recogida (de arriba hacia abajo), desde las posiciones comandadas
            slots = pp.row_slots(pick_c, len(self.tower), self.size, self.table_z)
            for slot in slots:
                xyz, name = self.tower.pop()
                res = self.transfer(xyz, 0.0, slot, 0.0, name)
                self._report(r, 'devolver', res, results)
        measured = [x for x in results if 'xy_mm' in x]
        if not measured:
            return f'{len(results)} transferencias (sin medición de error: no es simulación)'
        xy = np.array([x['xy_mm'] for x in measured])
        ok = int(np.sum(xy <= 3.0))
        return (f'{ok}/{len(measured)} transferencias con error XY <= 3 mm | XY medio {xy.mean():.2f} mm, '
                f'máx {xy.max():.2f} mm | Z máx {max(abs(x["z_mm"]) for x in measured):.2f} mm | '
                f'yaw máx {max(x["yaw_deg"] for x in measured):.2f}° | llegadas tardías {self.n_late}')

    def _report(self, rnd, phase, res, results):
        res.update({'round': rnd + 1, 'phase': phase})
        results.append(res)
        self.pub_result.publish(String(data=json.dumps(res)))
        if 'xy_mm' in res:
            self.get_logger().info(f'[ronda {rnd + 1} {phase}] {res["piece"]}: XY {res["xy_mm"]:.2f} mm, '
                                   f'Z {res["z_mm"]:+.2f} mm, yaw {res["yaw_deg"]:.2f}°')
        else:
            self.get_logger().info(f'[ronda {rnd + 1} {phase}] pieza colocada')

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
        # una llamada por severidad: rclpy no permite cambiar la severidad en el mismo punto de llamada
        if resp.success:
            self.get_logger().info(resp.message)
        else:
            self.get_logger().error(resp.message)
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
