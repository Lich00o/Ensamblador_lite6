"""Ejecutor ROS 2 de ensambles desde USD para el Lite 6 con ventosa.

Flujo (servicio ~/assemble, std_srvs/Trigger):
  1. Lee el archivo USD (`usd_path`), valida coherencia, factibilidad con ventosa y la cinemática
     inversa continua (IK) de TODAS las colocaciones ANTES de mover el brazo.
  2. Vista aérea inicial (`survey_view_m`, más alta que la vista de la zona): inventario de los cubos
     de la mesa con posición, color y alto (`cube_survey`), aunque estén fuera del campo visual de la
     vista de la zona `recogida`. Si desde arriba no se ve ninguno, usa la vista de la zona.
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
from lite6_handeye import pick_place as pp
from lite6_handeye import piece_detector as det
from lite6_handeye.image_conv import image_to_numpy, to_bgr

J = [f'joint{i}' for i in range(1, 7)]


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
        d('release_gap_m', 0.001)
        d('reach_m', 0.42)
        d('near_view_m', 0.18)
        d('wide_view_m', 0.30)
        d('min_saturation', 70)
        d('wide_min_saturation', 120)
        d('max_residual_px', 8.0)
        d('near_max_residual_px', 12.0)       # de cerca, con alto fijo: cubos de 27-29 mm dan ~8-10 px
        d('search_size_m', [0.50, 0.50])
        d('joint_vel', 0.3)
        d('lin_speed', 0.02)
        d('dry_run', False)
        d('edge_tol_mm', 3.0)                 # de cerca: arista estimada a ≤ esto de la nominal (0 = no se revisa)
        d('verify_place', True)               # tras cada colocación mira desde arriba y mide el error
        d('verify_view_m', 0.25)              # altura de la cámara sobre la mesa para esa verificación
        d('start_step', 1)                    # retomar desde esta pieza (1 = todas); las anteriores ya están
        d('survey_only', False)                # solo vista aérea + inventario, sin agarrar nada
        # Vista aérea inicial (inventario de cubos de la mesa)
        d('survey_view_m', 0.45)              # altura de la cámara sobre la mesa; si no hay IK baja de a 2.5 cm
        d('survey_offset_xy', [0.0, 0.0])     # desplazamiento del centro de la vista respecto de recogida (m)
        d('survey_search_m', [0.45, 0.45])    # área de mesa analizada en la vista aérea (m)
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
        z = yaml.safe_load(open(D + 'zonas.yaml'))['recogida']
        self.zone_c = np.array(z['centro_mm'], dtype=float) / 1000.0
        self.q_obs = np.array(z['observacion']['q_rad'], dtype=float)
        self.ref = cv2.imread(D + z['observacion']['imagen_ref'])
        dz = float(P('wide_view_m')) - float(z['observacion']['altura_m'])
        self.use_ref = abs(dz) < 1e-3
        T_view = pp.lite6_fk(self.q_obs)
        T_view[2, 3] += dz
        q_view, ok = pp.lite6_ik_6dof(T_view, self.q_obs)
        if not ok or not pp.within_limits(q_view):
            raise RuntimeError(f'sin IK para la vista general a {P("wide_view_m"):.2f} m')
        self.q_view = self.q_obs if self.use_ref else q_view
        self.piece_colors = cs.parse_piece_colors(str(P('piece_colors')))
        self.xy_corr = yaml.safe_load(open(D + 'xy_correction.yaml')) if P('xy_correction') else None
        self.survey_c = self.zone_c + np.array(P('survey_offset_xy'), dtype=float)
        self.q_survey, self.survey_h = None, None
        h = float(P('survey_view_m'))
        while h > float(P('wide_view_m')) + 1e-6:
            T_s = pp.lite6_fk(self.q_obs)
            T_s[:3, 3] += np.r_[self.survey_c - self.zone_c, h - float(z['observacion']['altura_m'])]
            q_s, ok = pp.lite6_ik_6dof(T_s, self.q_obs)
            if ok and pp.within_limits(q_s):
                self.q_survey, self.survey_h = q_s, h
                break
            h -= 0.025
        if self.q_survey is None:
            self.get_logger().warn('sin IK para la vista aérea: se usa solo la vista de la zona')
        self.X = calib_io.tf_dict_to_T(calib_io.load_result(D + 'lite6_zed_calib.yaml')['eef_to_optical'])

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
                     'pickup_xy': [float(v) for v in self.zone_c], 'inventory': [], 'parts': {}, 'target': None,
                     'errors': [], 'log': []}
        self.busy = False
        self.create_service(Trigger, '~/assemble', self._on_assemble, callback_group=cb)
        self.stop_req = False
        self.goal_handle = None
        self.create_service(Trigger, '~/stop', self._on_stop, callback_group=cb)
        self.log('listo: llamar ~/assemble')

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
        low = pp.min_tool_height(q0, q_dst, self.tcp, samples=60)
        if low < floor:
            raise Abort(f'el traslado bajaría la herramienta a {1000 * low:.0f} mm (mín. {1000 * floor:.0f})')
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

    def look(self, q_look, floor, K, Dd, ref, center, search, min_sat, residual):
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
            hues.append(det.dominant_hue(bgr, uv, min_sat=int(self.P('wide_min_saturation')), r=6))
            sil = det.cube_silhouette([f['x'], f['y'], f['yaw']], self.size, T, K, Dd, self.table_z, f['height'])
            cv2.polylines(dbg, [sil.astype(np.int32)], True, (255, 255, 255), 2)
            name, _ = cs.hue_to_color(hues[-1])
            cv2.putText(dbg, f'{name} H={hues[-1] if hues[-1] is None else round(hues[-1])} r={f["residual_px"]:.1f}',
                        (int(uv[0]) - 60, int(uv[1]) - 25), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
        cv2.imwrite('/tmp/assembly_look.jpg', dbg)   # última vista analizada (depuración)
        return found, hues

    def check_assembly_zone_free(self, steps, K, Dd, floor):
        """Antes de empezar: mira la zona de ensamble y aborta si ya hay cubos (p. ej. el ensamble anterior)."""
        txy = np.array([s.target_xy for s in steps])
        c = txy.mean(axis=0)
        span = float(np.max(np.ptp(txy, axis=0))) + self.size + 0.06
        yaw = float(np.arctan2(c[1], c[0]))
        T_eef = det.observe_eef_pose(c, float(self.P('verify_view_m')), self.X, self.table_z, yaw)
        q_v, ok = pp.lite6_ik_6dof(T_eef, self.q())
        if not ok or not pp.within_limits(q_v):
            self.log('zona de ensamble: sin IK para mirarla, no se revisa')
            return
        found, _ = self.look(q_v, floor, K, Dd, None, c, [span, span],
                             int(self.P('wide_min_saturation')), float(self.P('max_residual_px')) * 2.0)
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
        """Inventario de cubos: vista aérea; si no ve ninguno, la vista de la zona recogida."""
        reach = float(self.P('reach_m'))
        excl = [s.target_xy for s in steps]
        res = float(self.P('max_residual_px')) * 2.0
        kw = dict(conf_residual_px=float(self.P('conf_residual_px')), hue_tol=float(self.P('hue_tol')))
        if self.q_survey is not None:
            found, hues = self.look(self.q_survey, floor, K, Dd, None, self.survey_c, self.P('survey_search_m'),
                                    int(self.P('wide_min_saturation')), res)
            inv = cs.build_inventory(found, hues, self.size, reach, excl, **kw)
            self.twin_inventory(inv)
            self.log(f'vista aérea ({1000 * self.survey_h:.0f} mm): {cs.summary(inv)}')
            if inv:
                return inv
        found, hues = self.look(self.q_view, floor, K, Dd, self.ref if self.use_ref else None, self.zone_c,
                                self.P('search_size_m'),
                                int(self.P('min_saturation') if self.use_ref else self.P('wide_min_saturation')), res)
        inv = cs.build_inventory(found, hues, self.size, reach, excl, **kw)
        self.twin_inventory(inv)
        self.log(f'vista de la zona recogida: {cs.summary(inv)}')
        return inv

    def acquire(self, st, inv, K, Dd, steps, floor):
        """Elige y confirma de cerca un cubo para la pieza st. Devuelve (x, y, yaw, z_tope, inv)."""
        want = cs.want_color(st.name, st.color, self.piece_colors)
        for attempt in range(2):
            if inv is None or attempt == 1:
                inv = self.survey(K, Dd, steps, floor)
            while True:
                c = cs.pick_candidate(inv, want, self.zone_c, self.size)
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

    def _run_assembly(self):
        self.stop_req = False
        self.twin.update(running=True, active=None, carried=None, vacuum=False, parts={}, errors=[], target=None)
        try:
            self._sequence()
        except (Abort, pp.PlanError) as e:
            self.log(f'ABORTADO: {e}')
        except Exception as e:  # noqa: BLE001
            self.get_logger().error(f'error inesperado: {e!r}')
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
        if self.q_survey is not None:
            self.log(f'vista aérea: cámara a {1000 * self.survey_h:.0f} mm sobre ({1000 * self.survey_c[0]:.0f}, '
                     f'{1000 * self.survey_c[1]:.0f}) mm, área {self.P("survey_search_m")} m (IK OK)')
        if self.P('verify_place'):
            for st in steps:
                yaw = float(np.arctan2(st.target_xy[1], st.target_xy[0]))
                T_v = det.observe_eef_pose(st.target_xy, float(self.P('verify_view_m')), self.X, self.table_z, yaw)
                q_v, ok = pp.lite6_ik_6dof(T_v, self.q_view)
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

        if self.P('survey_only'):
            floor = self.table_z + self.size + 0.03
            inv = self.survey(K, Dd, steps, floor)
            for st in steps:
                want = cs.want_color(st.name, st.color, self.piece_colors)
                c = cs.pick_candidate(inv, want, self.zone_c)
                self.log(f'  {st.name} ({want or "cualquiera"}) -> '
                         + (f'({1000 * c["x"]:.0f}, {1000 * c["y"]:.0f}) mm '
                            f'{"identificado" if c["confident"] else "dudoso, se confirmaría de cerca"}'
                            if c else 'SIN CANDIDATO'))
            self.move_joint(self.q_view, floor)
            self.log('survey_only: listo, no se agarró nada')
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
                     + '; '.join(f'{e["pieza"]} {e["err_mm"]:.1f} mm {e["giro_deg"]:+.1f}°' for e in errors))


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
