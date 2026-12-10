"""Ejecutor ROS 2 de ensambles desde USD para el Lite 6 con ventosa.

Flujo (servicio ~/assemble, std_srvs/Trigger):
  1. Lee el archivo USD (`usd_path`), valida coherencia, factibilidad con ventosa y la cinemática
     inversa continua (IK) de TODAS las colocaciones ANTES de mover el brazo.
  2. Barrido aéreo del área de trabajo (`pick_area_r_m`, `pick_area_deg`): varias vistas a
     `survey_view_m` (o más bajo si no hay IK), elegidas para cubrir el área con la huella real de la foto. Inventario de los cubos con
     posición, color y alto (`cube_survey`). Los cubos pueden estar en cualquier parte del área: no hay
     zona de recogida marcada. La zona de ensamble es fija y lo que está en ella no se recoge.
  3. Por cada pieza del plan (`assembly_exec.build_steps`):
     - Elige un cubo del inventario: el del color pedido (`piece_colors` o displayColor del USD) si
       desde arriba se identificó con poco error; si no, visita los de color dudoso.
     - De cerca (`near_view_m`) confirma color y tamaño y mide su altura (soporta pilas). Si no
       coincide, prueba el siguiente; sin candidatos, repite la vista aérea una vez.
     - Baja verticalmente, presiona `press_m`, enciende el vacío y levanta a altura segura.
     - Traslada a la aproximación de la pieza en la zona de ensamble (`assembly_origin_xy`),
       ajusta el giro (`place_yaw`), baja en recta, apaga el vacío y sube en vertical.
  4. Al finalizar todas las piezas vuelve a `q_view`. Si `dry_run:=true`, solo valida y registra
     los pasos sin mover el robot.

    ros2 run lite6_handeye assembly_executor --ros-args \\
        -p usd_path:=/home/ubuntu/.ros/lite6_handeye/ensambles/piramide_3_cubos_h1.5mm.usda \\
        -p assembly_origin_xy:="[0.30, -0.10]" \\
        -p piece_colors:="cubo_izq:rojo,cubo_der:azul,cubo_sup:amarillo"   # opcional
"""
from __future__ import annotations

import json
import os
import threading
import time

import cv2
import numpy as np
import rclpy
import yaml
from builtin_interfaces.msg import Duration
from control_msgs.action import FollowJointTrajectory
from rclpy.action import ActionClient
from rclpy.callback_groups import ReentrantCallbackGroup
from rclpy.executors import MultiThreadedExecutor
from rclpy.node import Node
from sensor_msgs.msg import CameraInfo, Image, JointState
from std_msgs.msg import String
from std_srvs.srv import Trigger
from trajectory_msgs.msg import JointTrajectoryPoint

from lite6_handeye import assembly_exec as aex
from lite6_handeye import calib_io
from lite6_handeye import cube_survey as cs
from lite6_handeye import cube_watch as cw
from lite6_handeye import pick_place as pp
from lite6_handeye import piece_detector as det
from lite6_handeye.image_conv import image_to_numpy, to_bgr

J = [f'joint{i}' for i in range(1, 7)]
SCAN_DIR = '/tmp/assembly_scan'      # fotos anotadas del último barrido (las sirve la web del gemelo)


class Abort(Exception):
    pass


class AssemblyExecutorNode(Node):
    def __init__(self):
        super().__init__('assembly_executor')
        d = self.declare_parameter
        d('data_dir', '/home/ubuntu/.ros/lite6_handeye/')
        d('usd_path', '')
        d('assembly_origin_xy', [0.30, -0.10])
        d('assembly_origin_yaw_deg', 0.0)
        d('table_z', 0.0)
        d('tcp_offset_m', 0.071)
        d('piece_size_m', 0.030)
        d('clearance_m', 0.06)
        d('press_m', 0.002)
        d('release_gap_m', 0.001)             # punta de la ventosa sobre la cara de apoyo al soltar (- = presiona)
        d('reach_m', 0.42)
        d('near_view_m', 0.18)
        d('wide_view_m', 0.30)
        d('wide_min_saturation', 120)
        d('max_residual_px', 8.0)
        d('near_max_residual_px', 12.0)       # de cerca, con alto fijo: cubos de 27-29 mm dan ~8-10 px
        d('joint_vel', 0.3)
        d('lin_speed', 0.02)
        d('dry_run', False)
        d('edge_tol_mm', 3.0)                 # de cerca: arista estimada a ≤ esto de la nominal (0 = no se revisa)
        d('verify_place', True)               # tras cada colocación mira desde arriba y mide el error
        d('verify_view_m', 0.25)              # altura de la cámara sobre la mesa para esa verificación
        d('start_step', 1)                    # retomar desde esta pieza (1 = todas); las anteriores ya están
        d('survey_only', False)                # solo vista aérea + inventario, sin agarrar nada
        # Vista aérea inicial (inventario de cubos de la mesa)
        d('survey_view_m', 0.435)             # altura máx. de la cámara sobre la mesa (pose segura medida); si no hay IK baja de a 2.5 cm. A 0.475-0.525 la cámara choca con el brazo
        d('pick_area_r_m', [0.15, 0.42])      # área de trabajo: radio mín./máx. desde la base (m)
        d('pick_area_deg', [-90.0, 90.0])     # área de trabajo: ángulo mín./máx. atan2(y, x) (grados)
        d('scan_edge_m', 0.03)                # borde de cada foto que no cuenta como visto (cubos cortados)
        d('assembly_keepout_m', 0.04)         # margen alrededor de los destinos: ahí no se recoge
        d('home_xy', [0.28, 0.0])             # vista de reposo (cámara a wide_view_m sobre este punto)
        d('view_yaw_offsets_deg', [0.0, -90.0, 180.0, 90.0])  # giros de cámara a probar en cada vista
        d('camera_clearance_m', 0.015)        # holgura mín. cámara-brazo en las vistas (caja conservadora)
        d('path_clearance_m', 0.008)          # holgura mín. en un traslado; si no, pasa por la vista de reposo
        d('piece_colors', '')                 # 'cubo_izq:rojo,cubo_der:azul' (vacío: color del USD o cualquiera)
        d('conf_residual_px', 6.0)            # ajuste de silueta máx. para identificar color desde arriba
        d('hue_tol', 10.0)                    # distancia de tono máx. (0-179) para identificar desde arriba
        d('confirm_height', False)            # exigir alto = múltiplo de la arista (solo con un alto confiable)
        d('xy_correction', False)             # aplicar xy_correction.yaml (touch_test; fuera de su zona extrapola)

        P = lambda n: self.get_parameter(n).value  # noqa: E731
        self.P = P
        self.tcp = float(P('tcp_offset_m'))
        self.table_z = float(P('table_z'))
        self.size = float(P('piece_size_m'))

        D = P('data_dir')
        self.X = calib_io.tf_dict_to_T(calib_io.load_result(D + 'lite6_zed_calib.yaml')['eef_to_optical'])
        self.r_lim = [float(v) for v in P('pick_area_r_m')]
        self.deg_lim = [float(v) for v in P('pick_area_deg')]
        # Autocolisión cámara-brazo: mallas de colisión del URDF (cache de la web del gemelo o /robot_description)
        self.sc = None
        try:
            from lite6_handeye.self_collision import SelfCollision
            self.sc = SelfCollision.from_urdf(open(D + 'twin_robot_description.urdf').read(), spacing=0.006)
        except Exception as e:  # noqa: BLE001
            self.get_logger().warn(f'sin chequeo de autocolisión cámara-brazo: {e!r}')
        home = np.array(P('home_xy'), dtype=float)
        self.Q_HOME_XY = home
        self.q_view, _ = self.view_q(home, [float(P('wide_view_m'))])
        if self.q_view is None:
            raise RuntimeError(f'sin IK para la vista de reposo sobre {home} a {P("wide_view_m"):.2f} m')
        self.piece_colors = cs.parse_piece_colors(str(P('piece_colors')))
        self.xy_corr = yaml.safe_load(open(D + 'xy_correction.yaml')) if P('xy_correction') else None
        self.scan_views, self.scan_key = None, None      # se planifica con camera_info (plan_scan)
        self.scan_lock = threading.Lock()

        cb = ReentrantCallbackGroup()
        self.lock = threading.Lock()
        self.q_cur = None
        self.img = None
        self.info = None
        self.create_subscription(JointState, '/ufactory/joint_states', self._on_js, 50, callback_group=cb)
        self.create_subscription(Image, '/camera/color/image_raw', lambda m: setattr(self, 'img', m), 1,
                                 callback_group=cb)
        self.create_subscription(CameraInfo, '/camera/color/camera_info', lambda m: setattr(self, 'info', m), 1,
                                 callback_group=cb)
        self.ac = ActionClient(self, FollowJointTrajectory, '/lite6_traj_controller/follow_joint_trajectory',
                               callback_group=cb)
        from xarm_msgs.srv import VacuumGripperCtrl
        self.VacReq = VacuumGripperCtrl.Request
        self.vac = self.create_client(VacuumGripperCtrl, '/ufactory/set_vacuum_gripper', callback_group=cb)
        self.pub_state = self.create_publisher(String, '~/state', 10)
        # Gemelo digital: estado completo en JSON (latched) para la web de monitoreo
        from rclpy.qos import DurabilityPolicy, QoSProfile
        self.pub_twin = self.create_publisher(
            String, '~/twin', QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL))
        self.twin = {'running': False, 'phase': '', 'step': 0, 'n_steps': 0, 'active': None, 'vacuum': False,
                     'carried': None, 'usd': str(self.P('usd_path')),
                     'origin_xy': [float(v) for v in self.P('assembly_origin_xy')],
                     'origin_yaw_deg': float(self.P('assembly_origin_yaw_deg')),
                     'release_gap_mm': 1000 * float(self.P('release_gap_m')),
                     'pick_area': {'r_m': self.r_lim, 'deg': self.deg_lim}, 'inventory': [], 'parts': {}, 'target': None,
                     'errors': [], 'log': []}
        self.busy = False
        self.create_service(Trigger, '~/assemble', self._on_assemble, callback_group=cb)
        self.stop_req = False
        self.goal_handle = None
        self.create_service(Trigger, '~/stop', self._on_stop, callback_group=cb)
        self.survey_mode = False
        self.create_service(Trigger, '~/survey', self._on_survey, callback_group=cb)
        threading.Thread(target=self._plan_scan_bg, daemon=True).start()
        self.log('listo: llamar ~/assemble')

    # Semilla de IK para vistas con herramienta vertical (antigua vista de recogida); joint1 y joint6
    # se giran hacia el punto.
    Q_SEED = np.array([0.658642, 0.598964, 1.357439, -0.000383, 0.760918, 0.65827])

    def view_q(self, xy, heights):
        """Articulaciones de la vista con la cámara sobre xy: la primera altura con IK y, en ella, el primer
        giro de cámara (`view_yaw_offsets_deg`) sin chocar con el brazo. (q, h) o (None, None)."""
        yaw = float(np.arctan2(xy[1], xy[0]))
        min_clear = float(self.P('camera_clearance_m'))
        for h in heights:
            for off in np.radians([float(v) for v in self.P('view_yaw_offsets_deg')]):
                seed = self.Q_SEED.copy()
                seed[0] = yaw
                seed[5] = self.Q_SEED[5] + yaw - self.Q_SEED[0] + off
                T_eef = det.observe_eef_pose(xy, float(h), self.X, self.table_z, yaw + off)
                q, ok = pp.lite6_ik_6dof(T_eef, seed)
                if ok:
                    # joint6 a ±180°: misma pose, sin dar una vuelta completa entre vistas (barre la cámara)
                    q = pp.unwind(q, np.zeros(6))
                if not ok or not pp.within_limits(q):
                    continue
                if self.sc is not None and self.sc.clearance(q)[0] < min_clear:
                    continue
                return q, float(h)
        return None, None

    def _plan_scan_bg(self):
        """Planifica el barrido apenas llega camera_info (tarda ~10 s por las IK), sin bloquear un armado."""
        while rclpy.ok() and self.info is None:
            time.sleep(0.5)
        if self.info is not None:
            self.plan_scan(np.array(self.info.k).reshape(3, 3), np.array(self.info.d))

    def plan_scan(self, K, Dd):
        """Vistas del barrido: candidatas en grilla, cada una a la mayor altura con IK; se eligen pocas que
        cubran el área de trabajo (huella real de la foto en la mesa) y se ordenan por recorrido.
        Se calcula una vez por cámara (camera_info) y se reutiliza."""
        with self.scan_lock:
            key = K.tobytes()
            if self.scan_key == key:
                return
            self._plan_scan(K, Dd)
            self.scan_key = key

    def _plan_scan(self, K, Dd):
        w, h_img = int(self.info.width), int(self.info.height)
        corners = [(0, 0), (w, 0), (w, h_img), (0, h_img)]
        hs = np.arange(float(self.P('survey_view_m')), float(self.P('wide_view_m')) - 1e-6, -0.025)
        cands, polys = [], []
        for c in cs.scan_candidates(self.r_lim, self.deg_lim):
            q_s, h = self.view_q(c, hs)
            if q_s is None:
                continue
            T = pp.lite6_fk(q_s) @ self.X
            fp = det.pixel_to_plane(corners, T, K, Dd, self.table_z + self.size)[:, :2]
            cands.append((c, q_s, h))
            polys.append(cw.shrink_poly([tuple(p) for p in fp], float(self.P('scan_edge_m'))))
        samples = cs.area_samples(self.r_lim, self.deg_lim, 0.02)
        chosen, covered = cs.greedy_cover(samples, polys)
        order = cs.order_sweep([cands[i][0] for i in chosen], self.Q_HOME_XY)
        self.scan_views = [(cands[chosen[k]][0], cands[chosen[k]][1], cands[chosen[k]][2],
                            np.array(polys[chosen[k]])) for k in order]
        miss = samples[~covered]
        self.log(f'barrido del área: {len(self.scan_views)} vistas cubren {100 * covered.mean():.0f}% del área '
                 f'(r {self.r_lim} m, ángulo {self.deg_lim}°), alturas {[round(1000 * v[2]) for v in self.scan_views]} mm'
                 + (f'; sin cubrir (fuera de IK) cerca de ' + ', '.join(
                     f'({1000 * p[0]:.0f}, {1000 * p[1]:.0f})' for p in miss[::max(1, len(miss) // 4)][:4])
                    if len(miss) else ''))

    def assembly_box(self, steps):
        """Rectángulo de la zona de ensamble (destinos ± media arista + margen)."""
        txy = np.array([s.target_xy for s in steps])
        m = self.size / 2 + float(self.P('assembly_keepout_m'))
        return (*(txy.min(axis=0) - m), *(txy.max(axis=0) + m))

    def log(self, s: str):
        self.get_logger().info(s)
        self.pub_state.publish(String(data=s))
        if hasattr(self, 'twin'):
            self.twin['log'] = (self.twin['log'] + [f'{time.strftime("%H:%M:%S")} {s}'])[-40:]
            if '\n' not in s:
                self.twin['phase'] = s.strip()
            self.twin_pub()

    def twin_pub(self, **kw):
        self.twin.update(kw)
        try:
            self.pub_twin.publish(String(data=json.dumps(self.twin, default=float)))
        except Exception as e:  # noqa: BLE001
            self.get_logger().warn(f'twin: {e!r}')

    def twin_part(self, name: str, **kw):
        self.twin['parts'].setdefault(name, {'status': 'pendiente'}).update(kw)
        self.twin_pub()

    def twin_inventory(self, inv):
        self.twin_pub(inventory=[{'x': c['x'], 'y': c['y'], 'yaw': c['yaw'], 'color': c['color'] or c['color_guess'],
                                  'confident': c['confident'], 'bad': c['bad'], 'reachable': c['reachable'],
                                  'edge_mm': 1000 * c.get('edge_m', self.size)} for c in inv])

    def _on_js(self, m: JointState):
        pos = dict(zip(m.name, m.position))
        if all(j in pos for j in J):
            with self.lock:
                self.q_cur = np.array([pos[j] for j in J], dtype=float)

    def q(self) -> np.ndarray:
        with self.lock:
            if self.q_cur is None:
                raise Abort('sin /ufactory/joint_states')
            return self.q_cur.copy()

    def wait(self, fut, timeout=15.0):
        t = time.monotonic()
        while not fut.done():
            if time.monotonic() - t > timeout:
                raise Abort('timeout esperando servicio/acción')
            time.sleep(0.02)
        return fut.result()

    def vacuum(self, on: bool):
        if on:
            self.check_stop()
        if not self.vac.wait_for_service(timeout_sec=3.0):
            raise Abort('sin servicio /ufactory/set_vacuum_gripper')
        # wait=False como real_pick_test: con wait=True el driver consulta el módulo por el bus de la
        # herramienta hasta confirmar la succión, y en el Lite 6 real eso dio C19 (End Module
        # Communication Error) + ret=41 las dos veces (2026-12-09). La pausa posterior la da quien llama.
        r = self.wait(self.vac.call_async(self.VacReq(on=on, wait=False, timeout=3.0, sync=False)), timeout=8.0)
        self.twin['vacuum'] = bool(on)
        self.log(f'vacío {"ON" if on else "OFF"} (ret={r.ret})')
        if r.ret != 0:
            raise Abort(f'vacío falló (ret={r.ret})')

    def run_traj(self, qs, times):
        self.check_stop()
        if not self.ac.wait_for_server(timeout_sec=5.0):
            raise Abort('sin acción del controlador de trayectoria')
        g = FollowJointTrajectory.Goal()
        g.trajectory.joint_names = J
        for q, t in zip(qs, times):
            pt = JointTrajectoryPoint(positions=[float(x) for x in q])
            pt.time_from_start = Duration(sec=int(t), nanosec=int((t % 1) * 1e9))
            g.trajectory.points.append(pt)
        gh = self.wait(self.ac.send_goal_async(g), timeout=10.0)
        if not gh.accepted:
            raise Abort('trayectoria rechazada por el controlador')
        self.goal_handle = gh
        try:
            r = self.wait(gh.get_result_async(), timeout=times[-1] + 15.0)
        finally:
            self.goal_handle = None
        time.sleep(0.3)
        self.check_stop()
        if r.result.error_code != 0:
            raise Abort(f'movimiento falló: {r.result.error_string}')

    def move_joint(self, q_dst: np.ndarray, floor: float):
        q0 = self.q()
        bad = [f'J{j + 1}={np.degrees(q_dst[j]):.0f}°' for j, lim in pp.UNWIND_LIMITS.items() if abs(q_dst[j]) > lim + 1e-6]
        if bad:
            raise Abort('destino fuera del rango seguro para los cables de la muñeca: ' + ', '.join(bad))
        low = pp.min_tool_height(q0, q_dst, self.tcp, samples=60)
        if low < floor:
            raise Abort(f'el traslado bajaría la herramienta a {1000 * low:.0f} mm (mín. {1000 * floor:.0f})')
        if self.sc is not None:
            need = float(self.P('path_clearance_m'))
            d, who, s_ = self.sc.path_clearance(q0, q_dst, step_rad=0.05)
            if d < need:
                # desvío por la vista de reposo (cámara lejos del antebrazo) si así ambos tramos quedan holgados
                d1 = self.sc.path_clearance(q0, self.q_view, step_rad=0.05)[0]
                d2 = self.sc.path_clearance(self.q_view, q_dst, step_rad=0.05)[0]
                if min(d1, d2) >= need and pp.min_tool_height(q0, self.q_view, self.tcp, samples=60) >= floor \
                        and pp.min_tool_height(self.q_view, q_dst, self.tcp, samples=60) >= floor:
                    self.log(f'  traslado directo con la cámara a {1000 * d:.0f} mm de {who}: paso por reposo')
                    self.run_traj([self.q_view], [max(2.0, float(np.max(np.abs(self.q_view - q0)))
                                                      / float(self.P('joint_vel')))])
                    q0 = self.q_view
                elif d < 0.0:
                    raise Abort(f'la cámara chocaría con {who} ({1000 * d:.0f} mm, a {100 * s_:.0f}% del '
                                'traslado): no se mueve')
        self.run_traj([q_dst], [max(2.0, float(np.max(np.abs(q_dst - q0))) / float(self.P('joint_vel')))])

    def line_td(self, a, b, yaw: float):
        qs = pp.line(a, b, yaw, self.q(), self.tcp)
        dt = float(np.linalg.norm(np.subtract(b, a))) / float(self.P('lin_speed')) / len(qs)
        self.run_traj(qs, [dt * (i + 1) for i in range(len(qs))])

    def grab_bgr(self):
        self.img = None
        t = time.monotonic()
        while self.img is None:
            if time.monotonic() - t > 5.0:
                raise Abort('sin imagen de la cámara')
            time.sleep(0.02)
        raw, enc = image_to_numpy(self.img)
        return to_bgr(raw, enc)

    def measure_height(self, x: float, y: float, K, Dd, floor: float):
        T_eef = pp.lite6_fk(self.q()).copy()
        T_eef[:3, 3] += np.array([x, y, self.table_z + float(self.P('near_view_m'))]) - (T_eef @ self.X)[:3, 3]
        q_t, ok = pp.lite6_ik_6dof(T_eef, self.q())
        q_t = pp.unwind(q_t, self.q())
        if not ok or not pp.within_limits(q_t):
            raise Abort('sin IK para mirar la pieza de cerca')
        self.move_joint(q_t, floor)
        time.sleep(0.8)
        bgr = self.grab_bgr()
        T = pp.lite6_fk(self.q()) @ self.X
        c_uv = det.project([[x, y, self.table_z + self.size]], T, K, Dd)[0]
        hue = det.dominant_hue(bgr, c_uv)
        # Alto libre solo si se va a exigir (confirm_height). Con solo RGB el alto ajustado sale mal
        # (~15 mm en cubos de 30) y, como la cámara no está sobre el cubo, ese error corre el centro
        # varios mm. Con el alto fijo en la arista se repite lo que funcionaba en real_pick_test.
        fit_h = bool(self.P('confirm_height'))
        max_res = float(self.P('near_max_residual_px'))
        allf = det.detect_cubes_diff(
            bgr, None, T, K, Dd, [x, y], [0.10, 0.10], self.size, self.table_z,
            max_residual_px=1e9, min_sat=120, fit_height=fit_h, hue=hue,
        )
        # depuración: imagen anotada y qué vio (también lo que se descarta y por qué)
        dbg = bgr.copy()
        cv2.drawMarker(dbg, (int(c_uv[0]), int(c_uv[1])), (0, 255, 255), cv2.MARKER_CROSS, 30, 2)
        for d in allf:
            sil = det.cube_silhouette([d['x'], d['y'], d['yaw']], self.size, T, K, Dd, self.table_z, d['height'])
            cv2.polylines(dbg, [sil.astype(np.int32)], True, (255, 0, 255) if d['residual_px'] <= max_res else (0, 0, 255), 2)
        cv2.imwrite('/tmp/assembly_near.jpg', dbg)
        seen = ', '.join(f'({1000 * d["x"]:.0f}, {1000 * d["y"]:.0f}) mm a {1000 * np.hypot(d["x"] - x, d["y"] - y):.0f} mm '
                         f'res {d["residual_px"]:.1f} px' for d in allf) or 'ninguna mancha'
        self.log(f'  de cerca (tono {"-" if hue is None else round(hue)}): {seen}')
        found = [d for d in allf if d['residual_px'] <= max_res]
        if not found:
            return None
        f = min(found, key=lambda d: np.hypot(d['x'] - x, d['y'] - y))
        if np.hypot(f['x'] - x, f['y'] - y) > self.size:
            return None
        f['hue'] = hue
        if self.xy_corr is not None:
            c = self.xy_corr
            e = np.array(c['b_mm']) + np.array(c['M']) @ (1000 * np.array([f['x'], f['y']]) - np.array(c['p0_mm']))
            f['x'], f['y'] = f['x'] - e[0] / 1000.0, f['y'] - e[1] / 1000.0
            self.log(f'  corrección xy: dx={-e[0]:+.2f} dy={-e[1]:+.2f} mm')
        return f

    def look(self, q_look, floor, K, Dd, ref, center, search, min_sat, residual, dbg_path=None, dbg_poly=None):
        """Va a q_look, toma foto y devuelve (detecciones, tonos)."""
        self.move_joint(q_look, floor)
        time.sleep(0.8)
        bgr = self.grab_bgr()
        T = pp.lite6_fk(self.q()) @ self.X
        # Segmenta por cada color por separado: así un cubo que toca otra cosa saturada de otro tono
        # (p. ej. el rojo junto a la cinta verde) no se funde en una sola mancha.
        found = []
        for hue_c in cs.HUE_CENTERS.values():
            found += det.detect_cubes_diff(
                bgr, ref, T, K, Dd, center, list(search), self.size, self.table_z,
                max_residual_px=residual, min_sat=min_sat, fit_height=True, hue=hue_c,
            )
        found = cs.dedupe(found, self.size)
        hues = []
        dbg = bgr.copy()
        for f in found:
            uv = det.project([[f['x'], f['y'], self.table_z + f['height']]], T, K, Dd)[0]
            hues.append(det.dominant_hue(bgr, uv, r=6))
            sil = det.cube_silhouette([f['x'], f['y'], f['yaw']], self.size, T, K, Dd, self.table_z, f['height'])
            cv2.polylines(dbg, [sil.astype(np.int32)], True, (255, 255, 255), 2)
            name, _ = cs.hue_to_color(hues[-1])
            cv2.putText(dbg, f'{name} H={hues[-1] if hues[-1] is None else round(hues[-1])} r={f["residual_px"]:.1f}',
                        (int(uv[0]) - 60, int(uv[1]) - 25), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
        if dbg_poly is not None:                      # parte de la foto que cuenta en el barrido
            uv = det.project([[x, y, self.table_z + self.size] for x, y in dbg_poly], T, K, Dd)
            cv2.polylines(dbg, [uv.astype(np.int32)], True, (0, 200, 255), 2)
        cv2.imwrite('/tmp/assembly_look.jpg', dbg)   # última vista analizada (depuración)
        if dbg_path:
            cv2.imwrite(dbg_path, cv2.resize(dbg, (dbg.shape[1] // 2, dbg.shape[0] // 2)))
        return found, hues

    def check_assembly_zone_free(self, steps, K, Dd, floor):
        """Antes de empezar: mira la zona de ensamble y aborta si ya hay cubos (p. ej. el ensamble anterior)."""
        txy = np.array([s.target_xy for s in steps])
        c = txy.mean(axis=0)
        span = float(np.max(np.ptp(txy, axis=0))) + self.size + 0.06
        yaw = float(np.arctan2(c[1], c[0]))
        T_eef = det.observe_eef_pose(c, float(self.P('verify_view_m')), self.X, self.table_z, yaw)
        q_v, ok = pp.lite6_ik_6dof(T_eef, self.q())
        q_v = pp.unwind(q_v, self.q())
        if not ok or not pp.within_limits(q_v):
            self.log('zona de ensamble: sin IK para mirarla, no se revisa')
            return
        found, _ = self.look(q_v, floor, K, Dd, None, c, [span, span],
                             int(self.P('wide_min_saturation')), float(self.P('max_residual_px')) * 2.0)
        box = self.assembly_box(steps)            # misma zona que se excluye del inventario
        found = [f for f in found if cs.in_box(f['x'], f['y'], box)]
        if found:
            raise Abort(f'zona de ensamble ocupada: {len(found)} cubo(s) en ' + ', '.join(
                f'({1000 * f["x"]:.0f}, {1000 * f["y"]:.0f}) mm' for f in found) + ' -> despejarla y reintentar')
        self.log(f'zona de ensamble libre ({1000 * span:.0f} mm alrededor de ({1000 * c[0]:.0f}, {1000 * c[1]:.0f}) mm)')

    def verify_piece(self, st, want, K, Dd, floor):
        """Mira la pieza recién colocada desde arriba y mide su error respecto del destino del USD."""
        h = float(self.P('verify_view_m'))
        yaw = float(np.arctan2(st.target_xy[1], st.target_xy[0]))
        T_eef = det.observe_eef_pose(st.target_xy, h, self.X, self.table_z, yaw)
        q_v, ok = pp.lite6_ik_6dof(T_eef, self.q())
        q_v = pp.unwind(q_v, self.q())
        if not ok or not pp.within_limits(q_v):
            self.log(f'  verificación {st.name}: sin IK para mirar el destino')
            return None
        self.move_joint(q_v, floor)
        time.sleep(0.8)
        bgr = self.grab_bgr()
        T = pp.lite6_fk(self.q()) @ self.X
        base_z = st.target_top_z - self.size          # sobre qué se apoya (mesa o cubos de abajo)
        hue = cs.HUE_CENTERS.get(want) if want else None
        found = det.detect_cubes_diff(
            bgr, None, T, K, Dd, st.target_xy, [0.07, 0.07], self.size, base_z,
            max_residual_px=float(self.P('max_residual_px')) * 2.0,
            min_sat=int(self.P('wide_min_saturation')), fit_height=False, hue=hue,
        )
        if not found:
            self.log(f'  verificación {st.name}: no veo la pieza en su destino')
            return None
        f = min(found, key=lambda d: np.hypot(d['x'] - st.target_xy[0], d['y'] - st.target_xy[1]))
        dx, dy = 1000 * (f['x'] - st.target_xy[0]), 1000 * (f['y'] - st.target_xy[1])
        dyaw = np.degrees((f['yaw'] - st.piece_yaw + np.pi / 4) % (np.pi / 2) - np.pi / 4)
        err = {'pieza': st.name, 'dx_mm': dx, 'dy_mm': dy, 'err_mm': float(np.hypot(dx, dy)),
               'giro_deg': float(dyaw), 'residuo_px': f['residual_px']}
        self.log(f'  verificación {st.name}: error {err["err_mm"]:.1f} mm (dx {dx:+.1f}, dy {dy:+.1f}), '
                 f'giro {dyaw:+.1f}°, residuo {f["residual_px"]:.1f} px')
        return err

    def survey(self, K, Dd, steps, floor):
        """Inventario de cubos: barre el área de trabajo con las vistas aéreas y une lo visto."""
        reach = float(self.P('reach_m'))
        excl = [s.target_xy for s in steps]
        box = self.assembly_box(steps)
        res = float(self.P('max_residual_px')) * 2.0
        self.plan_scan(K, Dd)
        if not self.scan_views:
            raise Abort('barrido del área: ninguna vista con IK')
        kw = dict(conf_residual_px=float(self.P('conf_residual_px')), hue_tol=float(self.P('hue_tol')))
        seen = []
        inv = []
        os.makedirs(SCAN_DIR, exist_ok=True)
        for old in os.listdir(SCAN_DIR):
            os.remove(os.path.join(SCAN_DIR, old))
        stamp = time.strftime('%H:%M:%S')
        for i, (c, q_s, h, fp) in enumerate(self.scan_views):
            self.check_stop()
            lo, hi = fp.min(axis=0), fp.max(axis=0)
            found, hues = self.look(q_s, floor, K, Dd, None, (lo + hi) / 2, list(hi - lo),
                                    int(self.P('wide_min_saturation')), res,
                                    dbg_path=f'{SCAN_DIR}/vista_{i + 1}.jpg', dbg_poly=fp)
            for f, hue in zip(found, hues):
                if not cs.points_in_poly([[f['x'], f['y']]], fp)[0]:
                    continue                           # en el borde de la foto: lo ve mejor otra vista
                f['hue_meas'] = hue
                # Si dos vistas ven el mismo cubo gana la más centrada (menos distorsión en el borde)
                f['rank'] = f['residual_px'] + 10.0 * np.hypot(f['x'] - c[0], f['y'] - c[1]) / 0.15
                seen.append(f)
            seen = cs.dedupe(seen, self.size, key='rank')
            inv = cs.build_inventory(seen, [f['hue_meas'] for f in seen], self.size, reach, excl,
                                     exclude_box=box, **kw)
            for it in inv:
                it['reachable'] = it['reachable'] and cs.in_pick_area(it['x'], it['y'], self.r_lim, self.deg_lim)
            self.twin_inventory(inv)
            self.twin_pub(scan={'n': i + 1, 'total': len(self.scan_views), 'stamp': stamp})
            self.log(f'barrido {i + 1}/{len(self.scan_views)} ({1000 * c[0]:.0f}, {1000 * c[1]:.0f}) mm '
                     f'a {1000 * h:.0f} mm: {len(found)} detección(es)')
        self.log(f'barrido del área: {cs.summary(inv)}')
        return inv

    def acquire(self, st, inv, K, Dd, steps, floor):
        """Elige y confirma de cerca un cubo para la pieza st. Devuelve (x, y, yaw, z_tope, inv)."""
        want = cs.want_color(st.name, st.color, self.piece_colors)
        for attempt in range(2):
            if inv is None or attempt == 1:
                inv = self.survey(K, Dd, steps, floor)
            while True:
                c = cs.pick_candidate(inv, want, np.mean([s.target_xy for s in steps], axis=0), self.size)
                if c is None:
                    break
                how = 'identificado desde arriba' if c['confident'] else 'color dudoso, confirmo de cerca'
                self.log(f'{st.name} ({want or "cualquier color"}): voy a ({1000 * c["x"]:.0f}, '
                         f'{1000 * c["y"]:.0f}) mm, {how}' + (f'; {c["why"]}' if c.get('why') else ''))
                f = self.measure_height(c['x'], c['y'], K, Dd, floor)
                if f is None:
                    c['bad'] = True
                    self.log('  de cerca no lo veo: descartado')
                    continue
                check = bool(self.P('confirm_height'))
                etol = float(self.P('edge_tol_mm')) / 1000.0
                ok, why, seen = cs.confirm(want, f['hue'], f['height'], self.size, check_size=check,
                                           edge_near=f.get('edge_m') if etol > 0 else None,
                                           edge_tol=etol if etol > 0 else 0.003)
                self.log(f'  confirmación: {why}')
                if not ok:
                    cs.mark_rejected(c, seen, want)
                    continue
                inv.remove(c)
                k = max(1, int(round(f['height'] / self.size))) if check else 1
                self.log(f'  agarro a {1000 * k * self.size:.0f} mm')
                return f['x'], f['y'], f['yaw'], self.table_z + k * self.size, inv
            if attempt == 0:
                self.log(f'sin candidatos para {st.name}: repito la vista aérea')
        raise Abort(f'no hay cubo {want or ""} disponible al alcance para {st.name}'.replace('  ', ' '))

    def _on_assemble(self, req, res):
        if self.busy:
            res.success, res.message = False, 'ya hay un ensamble en curso'
            return res
        self.busy = True
        threading.Thread(target=self._run_assembly, daemon=True).start()
        res.success, res.message = True, 'ensamble iniciado (ver ~/state)'
        return res

    def _on_survey(self, req, res):
        """Solo detección de la mesa: barrido + inventario, sin agarrar nada (como survey_only)."""
        self.log('pedido: detección de la mesa' + (' (rechazado: ocupado)' if self.busy else ''))
        if self.busy:
            res.success, res.message = False, 'ya hay un ensamble en curso'
            return res
        self.busy = True
        threading.Thread(target=self._run_assembly, args=(True,), daemon=True).start()
        res.success, res.message = True, 'detección de la mesa iniciada'
        return res

    def _on_stop(self, req, res):
        """Detiene el ensamble: cancela el movimiento en curso y aborta antes del siguiente paso.
        La ventosa queda como está (si lleva un cubo, no lo suelta en el aire)."""
        if not self.busy:
            res.success, res.message = False, 'no hay ensamble en curso'
            return res
        self.stop_req = True
        gh = self.goal_handle
        if gh is not None:
            gh.cancel_goal_async()
        res.success, res.message = True, 'deteniendo'
        self.log('DETENER pedido: cancelo el movimiento')
        return res

    def check_stop(self):
        if self.stop_req:
            raise Abort('detenido por el usuario')

    def _run_assembly(self, survey: bool = False):
        self.stop_req = False
        self.survey_mode = survey
        self.twin.update(running=True, active=None, carried=None, vacuum=False, parts={}, errors=[], target=None,
                         usd=str(self.P('usd_path')),
                         origin_xy=[float(v) for v in self.P('assembly_origin_xy')],
                         origin_yaw_deg=float(self.P('assembly_origin_yaw_deg')),
                         release_gap_mm=1000 * float(self.P('release_gap_m')))
        try:
            self._sequence()
        except (Abort, pp.PlanError) as e:
            self.log(f'ABORTADO: {e}')
        except Exception as e:  # noqa: BLE001
            import traceback
            self.get_logger().error(f'error inesperado: {e!r}\n{traceback.format_exc()}')
        finally:
            self.busy = False
            self.twin_pub(running=False, active=None, target=None)

    def _sequence(self):
        usd_path = str(self.P('usd_path')).strip()
        if not usd_path:
            raise Abort('parámetro usd_path vacío')
        origin_xy = tuple(float(v) for v in self.P('assembly_origin_xy'))
        origin_yaw = np.radians(float(self.P('assembly_origin_yaw_deg')))
        steps, warns = aex.build_steps(
            usd_path,
            origin_xy=origin_xy,
            table_z=self.table_z,
            origin_yaw=origin_yaw,
            clearance_m=float(self.P('clearance_m')),
            release_gap_m=float(self.P('release_gap_m')),
            reach_m=float(self.P('reach_m')),
        )
        self.twin.update(usd=usd_path, origin_xy=list(origin_xy), n_steps=len(steps),
                         origin_yaw_deg=float(self.P('assembly_origin_yaw_deg')),
                         parts={s.name: {'status': 'pendiente',
                                         'color': cs.want_color(s.name, s.color, self.piece_colors)}
                                for s in steps})
        checked = aex.verify_kinematics(steps, tcp_offset=self.tcp, seed_q=self.q_view)
        self.log(aex.format_plan(steps, warns, checked))
        for st in steps:
            self.log(f'  color pedido {st.name}: {cs.want_color(st.name, st.color, self.piece_colors) or "cualquiera"}')
        if self.info is not None:
            self.plan_scan(np.array(self.info.k).reshape(3, 3), np.array(self.info.d))
        else:
            self.log('barrido del área: sin camera_info, no se planifica')
        if self.P('verify_place'):
            for st in steps:
                yaw = float(np.arctan2(st.target_xy[1], st.target_xy[0]))
                T_v = det.observe_eef_pose(st.target_xy, float(self.P('verify_view_m')), self.X, self.table_z, yaw)
                q_v, ok = pp.lite6_ik_6dof(T_v, self.q_view)
                q_v = pp.unwind(q_v, self.q_view)
                self.log(f'  verificación {st.name}: ' + ('IK OK' if ok and pp.within_limits(q_v) else 'SIN IK (se omitirá)'))
        if self.P('dry_run'):
            self.log('dry_run activo: plan e IK verificados sin mover el robot')
            return

        if self.info is None:
            raise Abort('sin camera_info')
        K, Dd = np.array(self.info.k).reshape(3, 3), np.array(self.info.d)
        press = float(self.P('press_m'))
        clear = float(self.P('clearance_m'))
        max_placed_z = self.table_z
        inv = None
        errors = []

        if self.P('survey_only') or self.survey_mode:
            floor = self.table_z + self.size + 0.03
            inv = self.survey(K, Dd, steps, floor)
            for st in steps:
                want = cs.want_color(st.name, st.color, self.piece_colors)
                c = cs.pick_candidate(inv, want, np.mean([s.target_xy for s in steps], axis=0), self.size)
                self.log(f'  {st.name} ({want or "cualquiera"}) -> '
                         + (f'({1000 * c["x"]:.0f}, {1000 * c["y"]:.0f}) mm '
                            f'{"identificado" if c["confident"] else "dudoso, se confirmaría de cerca"}'
                            if c else 'SIN CANDIDATO'))
            self.move_joint(self.q_view, floor)
            self.log('detección de la mesa lista: no se agarró nada')
            return

        start = int(self.P('start_step'))
        if start == 1:
            self.check_assembly_zone_free(steps, K, Dd, self.table_z + self.size + 0.03)
        if start > 1:
            done = steps[:start - 1]
            max_placed_z = max([max_placed_z] + [s.target_top_z for s in done])
            for s_ in done:
                self.twin_part(s_.name, status='colocado')
            self.log(f'retomo desde la pieza {start}: ya colocadas {", ".join(s.name for s in done)}')
        for idx, st in enumerate(steps, 1):
            if idx < start:
                continue
            self.twin.update(step=idx, active=st.name, target=None)
            self.twin_part(st.name, status='en_curso')
            self.log(f'[{idx}/{len(steps)}] buscando pieza para {st.name}')
            floor = max(max_placed_z, self.table_z + self.size) + 0.03
            px, py, p_yaw, p_top, inv = self.acquire(st, inv, K, Dd, steps, floor)

            # Pick
            self.twin_part(st.name, pick_xy=[px, py], pick_yaw=p_yaw)
            self.twin_pub(target=[px, py])
            pick_tool_yaw = float(np.arctan2(py, px))
            p_app = np.array([px, py, p_top + clear])
            p_grasp = np.array([px, py, p_top - press])
            p_lift = np.array([px, py, max(p_top, max_placed_z) + clear + 0.02])
            self.move_joint(pp.solve(p_app, pick_tool_yaw, self.q(), self.tcp), p_top + 0.02)
            self.line_td(p_app, p_grasp, pick_tool_yaw)
            self.twin['carried'] = st.name
            self.vacuum(True)
            time.sleep(0.4)
            self.line_td(p_grasp, p_lift, pick_tool_yaw)

            # Place
            ref_place_yaw = float(np.arctan2(st.target_xy[1], st.target_xy[0]))
            place_tool_yaw = pp.place_yaw(p_yaw, pick_tool_yaw, st.piece_yaw, ref_place_yaw)
            q_place_app = pp.solve(st.approach_xyz, place_tool_yaw, self.q(), self.tcp)
            self.twin_pub(target=[float(st.target_xy[0]), float(st.target_xy[1])])
            self.log(
                f'[{idx}/{len(steps)}] colocando {st.name} en '
                f'({1000 * st.target_xy[0]:.1f}, {1000 * st.target_xy[1]:.1f}, {1000 * st.target_top_z:.1f}) mm'
            )
            self.move_joint(q_place_app, max(max_placed_z, st.target_top_z) + 0.03)
            self.line_td(st.approach_xyz, st.place_xyz, place_tool_yaw)
            # Altura real de la punta al soltar (FK de las articulaciones medidas) respecto de donde debe
            # quedar la cara superior del cubo: es lo que cae el cubo + lo que cedió la copa al agarrarlo.
            tip_z = float((pp.lite6_fk(self.q()) @ np.array([0.0, 0.0, self.tcp, 1.0]))[2])
            rel = {'ordenado_mm': 1000 * float(self.P('release_gap_m')), 'medido_mm': 1000 * (tip_z - st.target_top_z)}
            self.log(f'  suelto: punta a {rel["medido_mm"]:+.1f} mm de la cara superior final '
                     f'(ordenado {rel["ordenado_mm"]:+.1f} mm)')
            self.twin_part(st.name, release=rel)
            self.twin['carried'] = None
            self.twin['parts'][st.name]['status'] = 'colocado'
            self.vacuum(False)
            time.sleep(0.3)
            self.line_td(st.place_xyz, st.retreat_xyz, place_tool_yaw)
            max_placed_z = max(max_placed_z, st.target_top_z)
            if self.P('verify_place'):
                e = self.verify_piece(st, cs.want_color(st.name, st.color, self.piece_colors), K, Dd,
                                      max_placed_z + 0.03)
                if e:
                    e['suelta_mm'] = rel['medido_mm']
                    errors.append(e)
                    self.twin['errors'] = errors
                    self.twin_part(st.name, error=e)

        self.move_joint(self.q_view, max_placed_z + 0.03)
        self.twin['active'] = None
        self.log(f'ensamble completado ({len(steps)}/{len(steps)} piezas)')
        if errors:
            worst = max(e['err_mm'] for e in errors)
            mean = float(np.mean([e['err_mm'] for e in errors]))
            self.log(f'error de colocación: medio {mean:.1f} mm, máximo {worst:.1f} mm '
                     f'({"cumple" if worst <= 3.0 else "NO cumple"} la meta de 3 mm) | '
                     + '; '.join(f'{e["pieza"]} {e["err_mm"]:.1f} mm {e["giro_deg"]:+.1f}° suelta {e["suelta_mm"]:+.1f} mm'
                                 for e in errors))


def main():
    rclpy.init()
    node = AssemblyExecutorNode()
    ex = MultiThreadedExecutor(num_threads=4)
    ex.add_node(node)
    try:
        ex.spin()
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
