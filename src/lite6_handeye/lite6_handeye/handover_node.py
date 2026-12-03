"""Entrega de una pieza a la persona más cercana, usando el person_tracker tal cual.

Secuencia (servicio ~/deliver, std_srvs/Trigger):
  1. Pausa el seguimiento del tracker (/person_tracker/set_tracking false) y agarra el cubo de la zona de
     recogida aprendida con el ArUco (zonas.yaml + foto de la zona vacía, detección por diferencia).
  2. Con el cubo en la ventosa va a la pose de vigilancia del tracker, activa `auto_select_target` (la
     persona más cercana) y reanuda el seguimiento: desde ahí el tracker mueve el brazo como siempre.
  3. Cuando el tracker lleva quiet_s sin mandar comandos mide la base de pares J1-J3 y de posición (cambian
     con la pose). La persona acerca la mano y aprieta el cubo contra la ventosa (no sujeta lo bastante para
     tirar). Al empujar, el brazo cede: sin comandos del tracker, cualquier desplazamiento lo causa la persona.
       - desvío de par > umbral/2 o desplazamiento > push_deg/2: pausa el seguimiento;
       - desvío de par > umbral o desplazamiento > push_deg durante contact_s: apaga el vacío.
     Si el desvío se disipa sin entrega, reanuda el seguimiento.
  4. Pausa el seguimiento, retira la ventosa 8 cm hacia atrás y vuelve a la pose de observación de la zona
     de recogida. Sin entrega en wait_s devuelve el cubo a la zona.

El tracker se lanza con move_to_watch_on_start:=false y tracking_enabled:=false para que no mueva el brazo
mientras este nodo agarra la pieza (handover_real.sh). Estado legible en ~/state (std_msgs/String).
"""
from __future__ import annotations

import threading
import time
from collections import deque

import cv2
import numpy as np
import rclpy
import yaml
from builtin_interfaces.msg import Duration
from control_msgs.action import FollowJointTrajectory
from control_msgs.msg import JointTrajectoryControllerState
from action_msgs.msg import GoalStatus, GoalStatusArray
from rcl_interfaces.msg import Parameter, ParameterType, ParameterValue
from rcl_interfaces.srv import SetParameters
from rclpy.action import ActionClient
from rclpy.callback_groups import ReentrantCallbackGroup
from rclpy.executors import MultiThreadedExecutor
from rclpy.node import Node
from sensor_msgs.msg import CameraInfo, Image, JointState
from std_msgs.msg import String
from trajectory_msgs.msg import JointTrajectory
from std_srvs.srv import SetBool, Trigger
from trajectory_msgs.msg import JointTrajectoryPoint

from lite6_handeye import calib_io
from lite6_handeye import piece_detector as det
from lite6_handeye import pick_place as pp
from lite6_handeye.image_conv import image_to_numpy, to_bgr

J = [f'joint{i}' for i in range(1, 7)]


class Abort(Exception):
    pass


class HandoverNode(Node):
    def __init__(self):
        super().__init__('handover')
        d = self.declare_parameter
        d('data_dir', '/home/ubuntu/.ros/lite6_handeye/')
        d('tracker', '/person_tracker')
        d('watch_joints_deg', [-5.0, -36.0, 25.0, -11.0, -29.0, -80.0])   # la misma del tracker
        d('camera_roll_180', False)   # igual que en el person_tracker: J6 + 180° en la pose de vigilancia
        d('tcp_offset_m', 0.071)
        d('table_z', 0.0)
        d('piece_size_m', 0.029)
        d('max_residual_px', 8.0)
        d('near_view_m', 0.18)          # altura de la cámara justo encima de la pieza para medir su alto
        d('min_saturation', 70)          # con foto de referencia: S HSV > esto (mesa/cinta/ArUco <= 30)
        d('wide_view_m', 0.30)           # altura de la cámara en la vista general (0.20 = la aprendida, con foto de
        #                                  referencia; más alto = más campo, ~42 x 24 cm a 0.30, solo saturación)
        d('wide_min_saturation', 120)    # sin foto de referencia: cinta verde S ~99, cubos >= 147
        d('search_size_m', [0.50, 0.50])   # área de búsqueda alrededor del ArUco (la recorta la imagen)
        d('contact_nm', 1.5)          # desvío de par en J1-J3 (N·m) que cuenta como contacto
        d('contact_s', 0.3)           # contacto sostenido (s) para soltar, ya con el seguimiento en pausa
        d('settle_s', 0.4)            # tras pausar, espera a que se vaya el pico de par de la frenada
        d('wait_s', 60.0)
        d('push_deg', 0.2)            # error de seguimiento del controlador (°) que cuenta como empuje: en reposo
        #                               ~0.016°; con el brazo quieto lo causa solo una fuerza externa. Antes: desplazamiento
        #                               sube ~0.1°/s hasta que salta la protección del robot (~0.5°); el par
        #                               casi no cambia antes de eso
        d('quiet_s', 0.8)             # s sin comandos del tracker antes de medir la base
        d('tracker_cmd_topic', '/lite6_traj_controller/joint_trajectory')
        d('retract_m', 0.08)
        d('joint_vel', 0.3)           # rad/s de los movimientos propios (pick, retirada)
        d('lin_speed', 0.02)          # m/s de las rectas
        P = lambda n: self.get_parameter(n).value  # noqa: E731
        self.P = P
        self.tcp, self.table_z, self.size = P('tcp_offset_m'), P('table_z'), P('piece_size_m')
        self.top = self.table_z + self.size
        self.watch = np.radians(P('watch_joints_deg'))
        if P('camera_roll_180'):
            self.watch[5] += np.pi if self.watch[5] < 0 else -np.pi

        D = P('data_dir')
        z = yaml.safe_load(open(D + 'zonas.yaml'))['recogida']
        self.zone_c = np.array(z['centro_mm']) / 1000
        self.q_obs = np.array(z['observacion']['q_rad'])
        self.ref = cv2.imread(D + z['observacion']['imagen_ref'])
        # vista general: la pose aprendida subida en z (misma orientación) para ver más mesa
        dz = P('wide_view_m') - float(z['observacion']['altura_m'])
        self.use_ref = abs(dz) < 1e-3
        T_view = pp.lite6_fk(self.q_obs)
        T_view[2, 3] += dz
        q_view, ok = pp.lite6_ik_6dof(T_view, self.q_obs)
        if not ok or not pp.within_limits(q_view):
            raise RuntimeError(f'sin IK para la vista general a {P("wide_view_m"):.2f} m')
        self.q_view = self.q_obs if self.use_ref else q_view
        self.X = calib_io.tf_dict_to_T(calib_io.load_result(D + 'lite6_zed_calib.yaml')['eef_to_optical'])

        cb = ReentrantCallbackGroup()
        self.lock = threading.Lock()
        self.hist = deque(maxlen=600)          # (t, q, effort) ~4 s a 149 Hz
        self.img = None
        self.info = None
        self.create_subscription(JointState, '/ufactory/joint_states', self._on_js, 50, callback_group=cb)
        self.create_subscription(Image, '/camera/color/image_raw', self._on_img, 1, callback_group=cb)
        self.create_subscription(CameraInfo, '/camera/color/camera_info',
                                 lambda m: setattr(self, 'info', m), 1, callback_group=cb)
        self.ac = ActionClient(self, FollowJointTrajectory, '/lite6_traj_controller/follow_joint_trajectory',
                               callback_group=cb)
        from xarm_msgs.srv import VacuumGripperCtrl
        self.VacReq = VacuumGripperCtrl.Request
        self.vac = self.create_client(VacuumGripperCtrl, '/ufactory/set_vacuum_gripper', callback_group=cb)
        t = P('tracker')
        self.set_tracking_cli = self.create_client(SetBool, t + '/set_tracking', callback_group=cb)
        self.tparams = self.create_client(SetParameters, t + '/set_parameters', callback_group=cb)
        # el tracker mueve el brazo por el topic (seguimiento) y por la acción (volver a vigilancia al perder a
        # la persona): las dos cuentan como comando; si no, ese movimiento parece un empuje
        self.last_cmd = 0.0
        self.goal_active = False
        self.create_subscription(JointTrajectory, P('tracker_cmd_topic'),
                                 lambda m: setattr(self, 'last_cmd', time.monotonic()), 10, callback_group=cb)
        # error de seguimiento (referencia - posición real): un empujón lo hace crecer, un movimiento propio no
        self.ctrl_err = 0.0
        self.create_subscription(JointTrajectoryControllerState, '/lite6_traj_controller/controller_state',
                                 self._on_ctrl_state, 50, callback_group=cb)
        self.create_subscription(GoalStatusArray, '/lite6_traj_controller/follow_joint_trajectory/_action/status',
                                 self._on_goal_status, 10, callback_group=cb)
        self.pub_state = self.create_publisher(String, '~/state', 10)
        self.busy = False
        self.create_service(Trigger, '~/deliver', self._on_deliver, callback_group=cb)
        self.log('listo: llamar ~/deliver')

    # ------------------------------------------------------------------ estado y utilidades
    def log(self, s):
        self.get_logger().info(s)
        self.pub_state.publish(String(data=s))

    def _on_js(self, m):
        pos, eff = dict(zip(m.name, m.position)), dict(zip(m.name, m.effort)) if m.effort else {}
        if not all(j in pos for j in J):
            return
        q = np.array([pos[j] for j in J])
        e = np.array([eff[j] for j in J]) if eff else np.full(6, np.nan)
        with self.lock:
            self.hist.append((time.monotonic(), q, e))

    def _on_ctrl_state(self, m):
        if len(m.error.positions):
            self.ctrl_err = float(np.max(np.abs(m.error.positions)))

    def _on_goal_status(self, m):
        # solo se publica al cambiar de estado: se guarda si hay una meta en curso
        self.goal_active = any(g.status in (GoalStatus.STATUS_ACCEPTED, GoalStatus.STATUS_EXECUTING)
                               for g in m.status_list)
        self.last_cmd = time.monotonic()

    def _on_img(self, m):
        self.img = m

    def q(self):
        with self.lock:
            return self.hist[-1][1].copy()

    def window(self, s):
        now = time.monotonic()
        with self.lock:
            return [(t, q, e) for t, q, e in self.hist if now - t <= s]

    def wait(self, fut, timeout=30.0):
        t = time.monotonic()
        while not fut.done():
            if time.monotonic() - t > timeout:
                raise Abort('sin respuesta de un servicio/acción')
            time.sleep(0.01)
        return fut.result()

    def set_tracking(self, on):
        if not self.set_tracking_cli.wait_for_service(timeout_sec=3.0):
            raise Abort('person_tracker no está corriendo (/person_tracker/set_tracking)')
        self.wait(self.set_tracking_cli.call_async(SetBool.Request(data=on)))

    def tracker_param(self, name, value: bool):
        if not self.tparams.wait_for_service(timeout_sec=3.0):
            raise Abort('person_tracker sin set_parameters')
        r = SetParameters.Request(parameters=[Parameter(name=name, value=ParameterValue(
            type=ParameterType.PARAMETER_BOOL, bool_value=value))])
        self.wait(self.tparams.call_async(r))

    def vacuum(self, on):
        if not self.vac.wait_for_service(timeout_sec=5.0):
            raise Abort('sin servicio set_vacuum_gripper')
        r = self.wait(self.vac.call_async(self.VacReq(on=on, wait=False, sync=False)))
        self.log(f'vacío {"ON" if on else "OFF"} (ret={r.ret})')

    def run(self, qs, times):
        if not self.ac.wait_for_server(timeout_sec=10.0):
            raise Abort('sin acción del controlador')
        g = FollowJointTrajectory.Goal()
        g.trajectory.joint_names = J
        for q, t in zip(qs, times):
            g.trajectory.points.append(JointTrajectoryPoint(
                positions=[float(v) for v in q], time_from_start=Duration(sec=int(t), nanosec=int((t % 1) * 1e9))))
        gh = self.wait(self.ac.send_goal_async(g))
        if not gh.accepted:
            raise Abort('trayectoria rechazada')
        r = self.wait(gh.get_result_async(), timeout=times[-1] + 15.0)
        time.sleep(0.3)
        if r.result.error_code != 0:
            raise Abort(f'movimiento falló: {r.result.error_string}')

    def move_joint(self, q, floor):
        q0 = self.q()
        low = pp.min_tool_height(q0, q, self.tcp, samples=60)
        if low < floor:
            raise Abort(f'el traslado bajaría la herramienta a {1000 * low:.0f} mm (mín. {1000 * floor:.0f})')
        self.run([q], [max(2.0, float(np.max(np.abs(q - q0))) / self.P('joint_vel'))])

    def line_td(self, a, b, yaw):
        qs = pp.line(a, b, yaw, self.q(), self.tcp)
        dt = np.linalg.norm(np.subtract(b, a)) / self.P('lin_speed') / len(qs)
        self.run(qs, [dt * (i + 1) for i in range(len(qs))])

    def retract(self, dist):
        """Recta hacia atrás a lo largo del eje de la herramienta, orientación fija."""
        q = self.q()
        T0 = pp.lite6_fk(q)
        k = max(1, int(np.ceil(dist / 0.005)))
        qs = []
        for s in np.linspace(0, 1, k + 1)[1:]:
            T = T0.copy()
            T[:3, 3] = T0[:3, 3] - s * dist * T0[:3, 2]
            qn, ok = pp.lite6_ik_6dof(T, q)
            if not ok or not pp.within_limits(qn) or np.max(np.abs(qn - q)) > np.radians(10):
                raise Abort('retirada sin IK continua')
            qs.append(qn)
            q = qn
        dt = dist / self.P('lin_speed') / k
        self.run(qs, [dt * (i + 1) for i in range(k)])

    def measure_height(self, x, y, K, Dd):
        T_eef = pp.lite6_fk(self.q()).copy()
        T_eef[:3, 3] += np.array([x, y, self.table_z + self.P('near_view_m')]) - (T_eef @ self.X)[:3, 3]
        q_t, ok = pp.lite6_ik_6dof(T_eef, self.q())
        if not ok or not pp.within_limits(q_t):
            raise Abort('sin IK para mirar la pieza de cerca')
        self.move_joint(q_t, self.table_z + 0.10)
        time.sleep(1.0)
        bgr = self.grab_bgr()
        T = pp.lite6_fk(self.q()) @ self.X
        # solo el color del cubo de arriba (el que se ve en el centro, justo debajo de la cámara): si la pila
        # es de colores y está algo corrida, el borde del cubo de abajo no se suma a la silueta
        c_uv = det.project([[x, y, self.table_z + self.size]], T, K, Dd)[0]
        hue = det.dominant_hue(bgr, c_uv)
        found = det.detect_cubes_diff(bgr, None, T, K, Dd, [x, y], [0.10, 0.10], self.size, self.table_z,
                                      max_residual_px=self.P('max_residual_px'), min_sat=120, fit_height=True,
                                      hue=hue)
        if not found:
            raise Abort('de cerca no veo la pieza')
        f = min(found, key=lambda f: np.hypot(f['x'] - x, f['y'] - y))
        k = max(1, int(round(f['height'] / self.size)))
        self.log(f'alto medido {1000 * f["height"]:.1f} mm -> {k} cubo(s); agarro a {1000 * k * self.size:.0f} mm')
        return f['x'], f['y'], self.table_z + k * self.size

    def grab_bgr(self):
        self.img = None
        t = time.monotonic()
        while self.img is None:
            if time.monotonic() - t > 5.0:
                raise Abort('sin imagen de la cámara')
            time.sleep(0.02)
        raw, enc = image_to_numpy(self.img)
        return to_bgr(raw, enc)

    # ------------------------------------------------------------------ secuencia
    def _on_deliver(self, req, res):
        if self.busy:
            res.success, res.message = False, 'ya hay una entrega en curso'
            return res
        self.busy = True
        threading.Thread(target=self._deliver, daemon=True).start()
        res.success, res.message = True, 'entrega iniciada (ver ~/state)'
        return res

    def _deliver(self):
        try:
            self._sequence()
        except Abort as e:
            self.log(f'ABORTADO: {e}')
            try:
                self.set_tracking(False)
            except Abort:
                pass
        except Exception as e:  # noqa: BLE001
            self.get_logger().error(f'error inesperado: {e!r}')
            try:
                self.set_tracking(False)
            except Abort:
                pass
        finally:
            self.busy = False

    def _sequence(self):
        if self.info is None or not self.hist:
            raise Abort('sin cámara o sin joint_states')
        K, Dd = np.array(self.info.k).reshape(3, 3), np.array(self.info.d)
        top = self.top
        self.set_tracking(False)

        # 1) detectar y agarrar
        self.log('mirando la zona de recogida')
        self.move_joint(self.q_view, top + 0.03)
        time.sleep(1.0)
        bgr = self.grab_bgr()
        T_obs = pp.lite6_fk(self.q()) @ self.X
        # solo ubica las piezas (la vista de cerca las valida): una pila de colores algo corrida calza peor
        found = det.detect_cubes_diff(bgr, self.ref if self.use_ref else None, T_obs, K, Dd, self.zone_c,
                                      list(self.P('search_size_m')),
                                      self.size, self.table_z, max_residual_px=2 * self.P('max_residual_px'),
                                      min_sat=self.P('min_saturation' if self.use_ref else 'wide_min_saturation'),
                                      fit_height=True)
        if not found:
            raise Abort('no veo ninguna pieza desde la pose de observación')
        # el ArUco es solo la referencia: la pieza puede estar desplazada; se toma la alcanzable más cercana
        reach = [f for f in found if np.hypot(f['x'], f['y']) <= 0.42]
        self.log(f'{len(found)} pieza(s), {len(reach)} al alcance (radio 420 mm)')
        if not reach:
            raise Abort('ninguna pieza al alcance (radio 420 mm)')
        best = min(reach, key=lambda f: np.hypot(f['x'] - self.zone_c[0], f['y'] - self.zone_c[1]))
        x, y = best['x'], best['y']
        self.log(f'pieza en x={1000 * x:.1f} y={1000 * y:.1f} mm')
        # alto de la pieza (1 cubo o una pila): cámara justo encima, lado conocido -> alto por la silueta,
        # redondeado a n cubos (la medida da ~6 % menos: error de calibración en z)
        x, y, top = self.measure_height(x, y, K, Dd)
        yaw = pp.wrap(np.arctan2(y, x))
        seed = self.q()
        seed[0] = yaw
        self.move_joint(pp.solve([x, y, top + 0.05], yaw, seed, self.tcp), top + 0.02)
        self.line_td([x, y, top + 0.05], [x, y, top - 0.002], yaw)
        self.vacuum(True)
        time.sleep(0.8)
        self.line_td([x, y, top - 0.002], [x, y, top + 0.10], yaw)

        # 2) el tracker sigue a la persona más cercana
        self.move_joint(self.watch, top + 0.07)
        self.tracker_param('auto_select_target', True)
        self.set_tracking(True)
        self.log('siguiendo a la persona más cercana: acercá la mano y apretá la pieza contra la ventosa')

        # 3) esperar el contacto. Señales con el tracker sin comandos (topic ni acción): desvío de par J1-J3
        # respecto de la base y error de seguimiento del controlador. Un primer indicio solo pausa el seguimiento;
        # se suelta si el contacto sigue tras asentarse la frenada (settle_s) durante contact_s: el pico de par
        # de un arranque o una frenada del tracker dura menos (soltó sin contacto con el criterio anterior)
        thr, push = self.P('contact_nm'), np.radians(self.P('push_deg'))
        t_end = time.monotonic() + self.P('wait_s')
        base, t_over, t_calm, t_pause, tracking, released = None, None, None, None, True, False
        trace = []
        while time.monotonic() < t_end:
            time.sleep(0.02)
            quiet = not self.goal_active and time.monotonic() - self.last_cmd > self.P('quiet_s')
            if tracking and not quiet:
                base, t_over = None, None             # el tracker mueve el brazo: la base ya no vale
                continue
            w = self.window(0.4)
            if len(w) < 10:
                continue
            qs, effs = np.array([q for _, q, _ in w]), np.array([e for _, _, e in w])
            if base is None:
                if np.degrees(float(np.max(qs.max(0) - qs.min(0)))) > 0.05:
                    continue                          # todavía se asienta: la base solo con el brazo quieto
                base = (np.median(qs, axis=0), np.median(effs, axis=0))
                continue
            de = float(np.max(np.abs(effs[-5:, :3].mean(0) - base[1][:3])))
            dq = float(np.max(np.abs(qs[-5:].mean(0) - base[0])))
            err = self.ctrl_err
            trace.append((time.monotonic(), de, np.degrees(dq), tracking, np.degrees(err)))
            sig = f'par {de:.2f} N·m, error {np.degrees(err):.2f}°, desplazamiento {np.degrees(dq):.1f}°'
            if tracking:
                if de > thr / 2 or err > push / 2:
                    self.set_tracking(False)          # posible mano en la pieza: el brazo no se mueve más
                    tracking, t_pause, t_over, t_calm = False, time.monotonic(), None, None
                    self.log(f'contacto incipiente ({sig}): seguimiento en pausa')
                continue
            if time.monotonic() - t_pause < self.P('settle_s'):
                continue
            if de > thr or err > push:
                t_over = t_over or time.monotonic()
                t_calm = None
                if time.monotonic() - t_over >= self.P('contact_s'):
                    self.log(f'contacto ({sig}): suelto la pieza')
                    self.vacuum(False)
                    released = True
                    break
                continue
            t_over = None
            if de < thr / 2 and err < push / 4:      # (si el tracker alcanzó a mover el brazo, la base
                t_calm = t_calm or time.monotonic()     # de par cambia un poco: no exigir < umbral/4)
                if time.monotonic() - t_calm > 3.0:
                    self.set_tracking(True)           # nadie tomó la pieza (o fue el propio movimiento)
                    tracking, base, t_calm = True, None, None
                    self.log('sin contacto: sigo a la persona')
            else:
                t_calm = None
        if trace:
            np.save(self.P('data_dir') + 'handover_trace.npy', np.array(trace, dtype=float))

        # 4) retirarse y volver
        self.set_tracking(False)
        time.sleep(0.5)
        if released:
            time.sleep(1.0)
            try:
                self.retract(self.P('retract_m'))
            except Abort as e:
                self.log(f'{e}: vuelvo por la pose de vigilancia')
            self.move_joint(self.watch, top + 0.03)
            self.move_joint(self.q_view, top + 0.03)
            self.log('entregado: de vuelta en la zona de recogida')
            return
        self.log(f'sin entrega en {self.P("wait_s"):.0f} s: devuelvo la pieza')
        seed = self.q()
        seed[0] = yaw
        self.move_joint(pp.solve([x, y, top + 0.10], yaw, seed, self.tcp), top + 0.05)
        self.line_td([x, y, top + 0.10], [x, y, top + 0.001], yaw)
        self.vacuum(False)
        time.sleep(0.8)
        self.line_td([x, y, top + 0.001], [x, y, top + 0.05], yaw)
        self.move_joint(self.q_view, top + 0.03)
        self.log('pieza devuelta a la zona de recogida')


def main():
    rclpy.init()
    n = HandoverNode()
    ex = MultiThreadedExecutor(num_threads=4)
    ex.add_node(n)
    try:
        ex.spin()
    except KeyboardInterrupt:
        pass
    finally:
        n.destroy_node()
        rclpy.try_shutdown()


if __name__ == '__main__':
    main()
