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
import warnings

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
from lite6_handeye import cube_depth as cd
from lite6_handeye import cube_stack as stack
from lite6_handeye import cube_survey as cs
from lite6_handeye import cube_watch as cw
from lite6_handeye import depth_measure as dm
from lite6_handeye import pick_place as pp
from lite6_handeye import piece_detector as det
from lite6_handeye import part_vision as pv
from lite6_handeye import table_map
from lite6_handeye.image_conv import image_to_numpy, to_bgr
from lite6_handeye.link_clearance import Links
from lite6_handeye.photo_recorder import PhotoRecorder
from lite6_handeye.robot_health import problem

J = [f'joint{i}' for i in range(1, 7)]
SCAN_DIR = '/tmp/assembly_scan'      # fotos anotadas del último barrido (las sirve la web del gemelo)


class Abort(Exception):
    pass


def link_margin(node, *qs):
    """(m, par) de sobra sobre la distancia mínima entre piezas en la ruta articular qs; (inf, None) sin el modelo."""
    links = getattr(node, 'links', None)
    if links is None:
        return np.inf, None
    return min((links.path_margin(a, b) for a, b in zip(qs, qs[1:])), key=lambda m: m[0])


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
        d('survey_view_m', 0.385)             # altura máx. de la cámara sobre la mesa; si no hay IK baja de a 2.5 cm. 0.435 = máx. seguro medido (Orbbec). A 0.475-0.525 la cámara choca con el brazo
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
        d('xy_correction', False)             # aplicar xy_correction_file (touch_test; fuera de su zona extrapola)
        # cámara: por defecto la Orbbec. ZED 2i: zed2i_calib.yaml, zed2i_xy_correction.yaml,
        # /zed/zed_node/rgb/color/rect/{image,camera_info} y la caja de sim_camera.ZED_BOX_*
        d('calib_file', 'lite6_zed_calib.yaml')
        d('xy_correction_file', 'xy_correction.yaml')
        d('image_topic', '/camera/color/image_raw')
        d('camera_info_topic', '/camera/color/camera_info')
        d('camera_box_center', [0.0])         # caja de la cámara en link_eef para la autocolisión ([0.0] = Orbbec)
        d('camera_box_size', [0.0])
        d('check_links', False)               # exige la distancia mínima entre todas las piezas (link_clearance) en cada movimiento
        d('unstack', True)                    # si el cubo pedido está debajo de otro, apartar el de encima a un lugar libre
        d('insert_tries', 8)                  # veces que vuelve a tomar y encajar una pieza que no entró
        d('record_dir', '')                   # carpeta donde guardar cada foto analizada sin dibujos (photo_recorder); vacío: no guarda
        d('obstacle_clearance_m', 0.012)      # holgura mín. cámara/ventosa - piezas ya colocadas al tomar/dejar
        # profundidad registrada a la imagen (ZED: /zed/zed_node/depth/depth_registered, 32FC1 en m). Si se da,
        # la vista de cerca mide el alto con la profundidad y toma el xy del centroide 3D de la cara superior.
        # La ZED no mide a menos de ~0.3 m: near_view_m debe dejar la cara del cubo a más de eso.
        d('depth_topic', '')
        d('stereo_baseline_m', cd.ZED_BASELINE_M)   # separación de los lentes
        d('depth_xy', True)                   # usar el centroide 3D de la cara superior como posición
        d('depth_xy_max_shift_m', 0.008)      # si difiere más que esto de la silueta RGB, se usa la RGB

        P = lambda n: self.get_parameter(n).value  # noqa: E731
        self.P = P
        self.tcp = float(P('tcp_offset_m'))
        self.table_z = float(P('table_z'))
        self.size = float(P('piece_size_m'))

        D = P('data_dir')
        self.X = calib_io.tf_dict_to_T(calib_io.load_result(D + P('calib_file'))['eef_to_optical'])
        self.rec = PhotoRecorder(P('record_dir'), log=self.get_logger().warn) if P('record_dir') else None
        self.r_lim = [float(v) for v in P('pick_area_r_m')]
        self.deg_lim = [float(v) for v in P('pick_area_deg')]
        # Autocolisión cámara-brazo: mallas de colisión del URDF (cache de la web del gemelo o /robot_description)
        self.sc = None
        try:
            from lite6_handeye.self_collision import SelfCollision
            box = {}
            if len(P('camera_box_center')) == 3 and len(P('camera_box_size')) == 3:
                box = dict(box_center=[float(v) for v in P('camera_box_center')],
                           box_size=[float(v) for v in P('camera_box_size')])
                pp.CAMERA_BOX = (box['box_center'], box['box_size'])   # también para el chequeo de altura
            self.sc = SelfCollision.from_urdf(open(D + 'twin_robot_description.urdf').read(), spacing=0.006, **box)
        except Exception as e:  # noqa: BLE001
            if P('check_links'):
                raise
            self.get_logger().warn(f'sin chequeo de autocolisión cámara-brazo: {e!r}')
        self.free, self.tall_near, self.uncover = None, [], None     # mesa libre, pilas cerca del agarre, pila recién destapada
        self.links = None
        if P('check_links'):                  # si falta el modelo, no arranca
            with open(D + 'twin_robot_description.urdf') as f:
                self.links = Links(f.read())
            self.get_logger().info('chequeo de distancia entre piezas activo')
        home = np.array(P('home_xy'), dtype=float)
        self.Q_HOME_XY = home
        self.q_view, _ = self.view_q(home, [float(P('wide_view_m'))])
        if self.q_view is None:
            raise RuntimeError(f'sin IK para la vista de reposo sobre {home} a {P("wide_view_m"):.2f} m')
        self.piece_colors = cs.parse_piece_colors(str(P('piece_colors')))
        self.xy_corr = yaml.safe_load(open(D + P('xy_correction_file'))) if P('xy_correction') else None
        self.scan_views, self.scan_key = None, None      # se planifica con camera_info (plan_scan)
        self.scan_lock = threading.Lock()

        cb = ReentrantCallbackGroup()
        self.lock = threading.Lock()
        self.q_cur = None
        self.img = None
        self.info = None
        self.create_subscription(JointState, '/ufactory/joint_states', self._on_js, 50, callback_group=cb)
        self.create_subscription(Image, P('image_topic'), lambda m: setattr(self, 'img', m), 1,
                                 callback_group=cb)
        self.depth = None
        if P('depth_topic'):
            self.create_subscription(Image, P('depth_topic'), lambda m: setattr(self, 'depth', m), 1,
                                     callback_group=cb)
        self.create_subscription(CameraInfo, P('camera_info_topic'), lambda m: setattr(self, 'info', m), 1,
                                 callback_group=cb)
        self.ac = ActionClient(self, FollowJointTrajectory, '/lite6_traj_controller/follow_joint_trajectory',
                               callback_group=cb)
        from xarm_msgs.srv import VacuumGripperCtrl
        self.VacReq = VacuumGripperCtrl.Request
        self.vac = self.create_client(VacuumGripperCtrl, '/ufactory/set_vacuum_gripper', callback_group=cb)
        from xarm_msgs.msg import RobotMsg
        self.robot = None                     # último (estado, modo, error) del robot; None: el driver no lo publica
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
                     'errors': [], 'log': [], 'robot': None}
        self.busy = False
        self.create_subscription(RobotMsg, '/ufactory/robot_states', self._on_robot, 10, callback_group=cb)
        self.create_service(Trigger, '~/recover', self._on_recover, callback_group=cb)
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

    def view_q_from(self, xy, h, q_from):
        """Vista con la cámara a h sobre xy, probando los giros de `view_yaw_offsets_deg`: la primera sin
        chocar en la pose y con el traslado articular desde q_from holgado (o, si no, por la vista de reposo).
        Si ninguna, la primera con IK (move_joint decide). (q, ok)."""
        yaw = float(np.arctan2(xy[1], xy[0]))
        first = None
        offs = np.radians([float(v) for v in self.P('view_yaw_offsets_deg')])
        # La IK es local: con el brazo lejos (p. ej. tras el barrido del otro lado) no converge en giros que sí
        # sirven, así que cada giro se prueba también con semilla en la vista de reposo.
        for off, seed in ((o, s_) for o in offs for s_ in (q_from, self.q_view)):
            T_eef = det.observe_eef_pose(xy, float(h), self.X, self.table_z, yaw + off)
            q_v, ok = pp.lite6_ik_6dof(T_eef, seed)
            if not ok:
                continue
            q_v = pp.unwind(q_v, q_from)
            if not pp.within_limits(q_v):
                continue
            if self.sc is None:
                return q_v, True
            first = q_v if first is None else first
            if self.sc.clearance(q_v)[0] < float(self.P('camera_clearance_m')):
                continue
            need = float(self.P('path_clearance_m'))
            if (self.sc.path_clearance(q_from, q_v, step_rad=0.05)[0] >= need and link_margin(self, q_from, q_v)[0] >= 0) or \
                    (min(self.sc.path_clearance(q_from, self.q_view, step_rad=0.05)[0],
                         self.sc.path_clearance(self.q_view, q_v, step_rad=0.05)[0]) >= need
                     and link_margin(self, q_from, self.q_view, q_v)[0] >= 0):
                return q_v, True
        return (first, True) if first is not None else (None, False)

    def obstacle_clearance(self, q):
        """Distancia mín. (aprox., m) de la herramienta (caja de la cámara muestreada + ventosa) a las piezas
        ya colocadas y a las pilas sueltas más altas que el destino (cajas desde la mesa); +inf si no hay."""
        pieces = [*(getattr(self, 'placed', None) or []), *(getattr(self, 'tall_near', None) or [])]
        if not pieces:
            return np.inf
        if not hasattr(self, '_tool_pts'):
            bc, bs = pp.CAMERA_BOX if pp.CAMERA_BOX is not None else (None, None)
            pts = [p_[:3] for p_ in pp.tool_points(self.tcp)[8:]]      # ventosa y punta
            if bc is not None:
                g = [np.linspace(-0.5, 0.5, k) for k in (7, 3, 4)]
                pts += [np.array(bc) + np.array(bs) * np.array([a_, b_, c_]) for a_ in g[0] for b_ in g[1] for c_ in g[2]]
            else:
                pts += [p_[:3] for p_ in pp.tool_points(self.tcp)[:8]]
            self._tool_pts = np.c_[np.array(pts), np.ones(len(pts))]
        P_ = (pp.lite6_fk(q) @ self._tool_pts.T).T[:, :3]
        best = np.inf
        for (cx, cy, yaw, top) in pieces:
            c, s_ = np.cos(yaw), np.sin(yaw)
            dx, dy = P_[:, 0] - cx, P_[:, 1] - cy
            u, v = np.abs(c * dx + s_ * dy), np.abs(-s_ * dx + c * dy)
            h = self.size / 2
            d = np.maximum.reduce([u - h, v - h, P_[:, 2] - top])       # <0: dentro de la pieza
            best = min(best, float(d.min()))
        return best

    def best_tool_yaw(self, yaws, points, seed, ignore_last=False):
        """Giro de herramienta (de `yaws`) con mayor holgura cámara-brazo en las IK de todos los `points`
        (punta, herramienta vertical). Sin chequeo de autocolisión: el primero con IK."""
        best = None
        for yaw in yaws:
            yaw = float(pp.wrap(yaw))
            try:
                q, qs = seed, []
                for p_ in points:
                    q = pp.solve(p_, yaw, q, self.tcp)
                    qs.append(q)
            except Exception:  # noqa: BLE001  sin IK con este giro
                continue
            obst = min(self.obstacle_clearance(q_) for q_ in (qs[:-1] if ignore_last else qs))
            if obst < float(self.P('obstacle_clearance_m')):
                self.log(f'    giro {np.degrees(yaw):.0f}°: la herramienta quedaría a {1000 * obst:.0f} mm de otra pieza')
                continue
            if self.sc is None:
                return yaw
            m = link_margin(self, *qs)
            if m[0] >= 0:                       # hasta el primer punto: directo o por la vista de reposo
                m = max(link_margin(self, seed, qs[0]), link_margin(self, seed, self.q_view, qs[0]), key=lambda k: k[0])
            if m[0] < 0:
                self.log(f'    giro {np.degrees(yaw):.0f}°: {m[1][0]} y {m[1][1]} quedarían {-1000 * m[0]:.0f} mm bajo el mínimo')
                continue
            c = min(self.sc.clearance(q_)[0] for q_ in qs)
            # el traslado articular hasta el primer punto también debe quedar holgado (directo o por la vista
            # de reposo, como hace move_joint); los tramos en recta entre puntos van con la misma orientación
            need = float(self.P('path_clearance_m'))
            path = self.sc.path_clearance(seed, qs[0], step_rad=0.05)[0]
            if path < need:
                path = max(path, min(self.sc.path_clearance(seed, self.q_view, step_rad=0.05)[0],
                                     self.sc.path_clearance(self.q_view, qs[0], step_rad=0.05)[0]))
            key = (path >= need, min(c, path))
            if best is None or key > best[0]:
                best = (key, yaw, c, path)
        if best is None:
            raise Abort('ningún giro de herramienta tiene IK y distancia suficiente')
        self.log(f'  giro de herramienta {np.degrees(best[1]):.0f}° (holgura cámara-brazo {1000 * best[2]:.0f} mm, '
                 f'traslado {1000 * best[3]:.0f} mm)')
        return best[1]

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
            if self.P('depth_topic'):                 # la franja izquierda la ve un solo lente: sin profundidad
                u0 = min(w / 2, cd.blind_px(K[0, 0], h - self.size, float(self.P('stereo_baseline_m'))))
                corners = [(u0, 0), (w, 0), (w, h_img), (u0, h_img)]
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
                                  'rgb': c.get('rgb'),
                                  'confident': c['confident'], 'bad': c['bad'], 'reachable': c['reachable'],
                                  'edge_mm': 1000 * c.get('edge_m', self.size)} for c in inv])

    def _on_js(self, m: JointState):
        pos = dict(zip(m.name, m.position))
        if all(j in pos for j in J):
            with self.lock:
                self.q_cur = np.array([pos[j] for j in J], dtype=float)

    def _on_robot(self, m):
        self.robot = (m.state, m.mode, m.err)
        p = problem(*self.robot)
        if p != self.twin['robot']:
            self.twin_pub(robot=p)

    def check_robot(self, otherwise: str | None = None):
        p = problem(*self.robot) if self.robot else None
        if p or otherwise:
            raise Abort(f'{p}. Pulsa «Recuperar robot»' if p else otherwise)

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
        m = link_margin(self, self.q(), *qs)
        if m[0] < 0:
            raise Abort(f'{m[1][0]} y {m[1][1]} quedarían {-1000 * m[0]:.0f} mm por debajo de su distancia mínima: no se mueve')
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
            self.check_robot('el controlador de trayectorias está apagado. Pulsa «Recuperar robot»')
        self.goal_handle = gh
        try:
            r = self.wait(gh.get_result_async(), timeout=times[-1] + 15.0)
        finally:
            self.goal_handle = None
        time.sleep(0.3)
        self.check_stop()
        if r.result.error_code != 0:
            self.check_robot(f'movimiento falló: {r.result.error_string}')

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
            if d < need or link_margin(self, q0, q_dst)[0] < 0:
                # desvío por la vista de reposo (cámara lejos del antebrazo) si así ambos tramos quedan holgados
                d1 = self.sc.path_clearance(q0, self.q_view, step_rad=0.05)[0]
                d2 = self.sc.path_clearance(self.q_view, q_dst, step_rad=0.05)[0]
                if min(d1, d2) >= need and link_margin(self, q0, self.q_view, q_dst)[0] >= 0 \
                        and pp.min_tool_height(q0, self.q_view, self.tcp, samples=60) >= floor \
                        and pp.min_tool_height(self.q_view, q_dst, self.tcp, samples=60) >= floor:
                    self.log(f'  traslado directo sin margen (cámara a {1000 * d:.0f} mm de {who}): paso por reposo')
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

    def record(self, kind, bgr, T, K, Dd, depth=None, cubes=(), **extra):
        if self.rec is not None:
            self.rec.save(kind, bgr, self.q(), T, K, Dd, depth, cubes, arista_m=self.size, mesa_z=self.table_z,
                          pieza=self.twin.get('active'), usd=self.twin.get('usd'), **extra)

    def grab_bgr(self):
        self.img = None
        t = time.monotonic()
        while self.img is None:
            if time.monotonic() - t > 5.0:
                raise Abort('sin imagen de la cámara')
            time.sleep(0.02)
        raw, enc = image_to_numpy(self.img)
        return to_bgr(raw, enc)

    def grab_depth(self):
        """Imagen de profundidad (m, float) recibida después de llamar; None si no hay en 3 s."""
        self.depth = None
        t = time.monotonic()
        while self.depth is None:
            if time.monotonic() - t > 3.0:
                return None
            time.sleep(0.02)
        m = self.depth
        d = np.frombuffer(m.data, dtype=np.float32 if m.encoding == '32FC1' else np.uint16).reshape(m.height, m.width)
        return d.astype(np.float32) / (1000.0 if m.encoding != '32FC1' else 1.0)

    def grab_depth_median(self, n=3):
        """Mediana de n imágenes de profundidad (robot quieto): baja el ruido y tapa huecos sueltos."""
        ds = [self.grab_depth() for _ in range(n)]
        if any(d is None for d in ds):
            raise Abort(f'sin imagen de profundidad en {self.P("depth_topic")}')
        ds = np.where(np.asarray(ds) > 0, ds, np.nan)
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')               # píxeles sin dato en ninguna
            return np.nanmedian(ds, axis=0)

    def depth_refine(self, f, T, K):
        """Alto y centroide de la cara superior con la profundidad estéreo (modifica f). Registra todo."""
        dep = self.grab_depth()
        if dep is None:
            self.log('  3D: sin imagen de profundidad')
            return
        pts = dm.transform(T, dm.depth_to_points(dep, K, step=3, z_min=0.2, z_max=1.2))
        r = dm.cube_height(pts, f['x'], f['y'], f['yaw'], self.size)
        if r is None:
            self.log(f'  3D: pocos puntos en la huella ({100 * dm.valid_fraction(dep):.0f} % válidos)')
            return
        f['height'] = r['height']
        f['depth'] = r
        msg = (f'  3D: alto {1000 * r["height"]:.1f} mm (cara {1000 * r["top_z"]:.1f}, mesa {1000 * r["table_z"]:.1f} mm, '
               f'σ {1000 * r["top_std"]:.1f} mm, {r["n_top"]} pts)')
        near = (np.hypot(pts[:, 0] - f['x'], pts[:, 1] - f['y']) < 0.8 * self.size) & \
               (np.abs(pts[:, 2] - r['top_z']) < 0.004)
        if bool(self.P('depth_xy')) and near.sum() >= 100:
            c = np.median(pts[near, :2], axis=0)
            sh = float(np.hypot(c[0] - f['x'], c[1] - f['y']))
            msg += f' | centro 3D ({1000 * c[0]:.1f}, {1000 * c[1]:.1f}) mm, {1000 * sh:.1f} mm de la silueta RGB'
            if sh <= float(self.P('depth_xy_max_shift_m')):
                f['x_rgb'], f['y_rgb'] = f['x'], f['y']
                f['x'], f['y'] = float(c[0]), float(c[1])
            else:
                msg += ' (muy lejos: uso la RGB)'
        self.log(msg)

    def measure_near_3d(self, c, inv, K, Dd, floor):
        """Vista de cerca de un cubo hallado con la profundidad: la ZED ya no mide tan cerca, pero se sabe dónde
        está y cuánto mide de alto, así que basta la silueta. El color solo se informa."""
        q_t, ok = self.view_q_from(np.array([c['x'], c['y']]), float(self.P('near_view_m')), self.q())
        if not ok:
            raise Abort('sin IK para mirar la pieza de cerca')
        self.move_joint(q_t, floor)
        time.sleep(0.8)
        bgr = self.grab_bgr()
        T = pp.lite6_fk(self.q()) @ self.X
        f = cd.refine(bgr, c, [o for o in inv if o is not c], self.size, T, K, Dd, self.table_z)
        self.record('cerca', bgr, T, K, Dd, cubes=[f] if f else [], buscado=[c['x'], c['y'], c['yaw']])
        if f is None or f['contrast'] < cd.MIN_CONTRAST:
            self.log('  de cerca: no distingo el borde del cubo')
            return None
        f['hue'] = cd.label(bgr, f, self.size, T, K, Dd, self.table_z)
        f['depth'] = None
        dbg = det.draw_cube_grid(bgr.copy(), f, self.size, T, K, Dd, self.table_z)
        cv2.imwrite('/tmp/assembly_near.jpg', dbg)
        sh = 1000 * np.hypot(f['x'] - c['x'], f['y'] - c['y'])
        self.log(f'  de cerca: ({1000 * f["x"]:.1f}, {1000 * f["y"]:.1f}) mm, a {sh:.1f} mm de lo visto en el barrido, '
                 f'silueta {f["residual_px"]:.1f} px, color {cs.hue_to_color(f["hue"])[0]}')
        if f['residual_px'] > float(self.P('near_max_residual_px')) or sh > 1000 * 0.4 * self.size:
            return None
        return self.apply_xy_corr(f)

    def apply_xy_corr(self, f):
        if self.xy_corr is not None:
            c = self.xy_corr
            e = np.array(c['b_mm']) + np.array(c['M']) @ (1000 * np.array([f['x'], f['y']]) - np.array(c['p0_mm']))
            f['x'], f['y'] = f['x'] - e[0] / 1000.0, f['y'] - e[1] / 1000.0
            self.log(f'  corrección xy: dx={-e[0]:+.2f} dy={-e[1]:+.2f} mm')
        return f

    def measure_height(self, x: float, y: float, K, Dd, floor: float):
        q_t, ok = self.view_q_from(np.array([x, y]), float(self.P('near_view_m')), self.q())
        if not ok:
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
        fit_h = bool(self.P('confirm_height')) and not self.P('depth_topic')   # con profundidad, el alto lo da ella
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
        if self.P('depth_topic'):
            self.depth_refine(f, T, K)
        return self.apply_xy_corr(f)

    def look(self, q_look, floor, K, Dd, ref, center, search, min_sat, residual, dbg_path=None, dbg_poly=None, r_max=None, photos=None):
        """Va a q_look, toma foto y devuelve (detecciones, tonos)."""
        self.move_joint(q_look, floor)
        time.sleep(0.8)
        bgr = self.grab_bgr()
        T = pp.lite6_fk(self.q()) @ self.X
        # Segmenta por cada color por separado: así un cubo que toca otra cosa saturada de otro tono
        # (p. ej. el rojo junto a la cinta verde) no se funde en una sola mancha.
        found, labels, dep = [], None, None
        if self.P('depth_topic'):                     # por la forma 3D; el color solo etiqueta
            dep = self.grab_depth_median()
            if photos is not None:
                photos.append((bgr, dep, T, K, Dd))
            area = det.zone_mask(bgr.shape, T, K, Dd, center, list(search), self.table_z, margin=0.02)
            found, labels, bad = cd.detect(bgr, dep, T, K, Dd, self.size, self.table_z, area)
            for b in bad:
                self.log(f'  3D: algo que no parece un cubo en {b}')
            far = [np.hypot(f['x'], f['y']) > (r_max or np.inf) for f in found]
            if any(far):                              # fuera de la mesa de trabajo no se puede tomar nada
                self.log(f'  3D: {sum(far)} objeto(s) a más de {1000 * r_max:.0f} mm de la base: no cuentan')
                found, labels = ([v for v, no in zip(vs, far) if not no] for vs in (found, labels))
        for hue_c in cs.HUE_CENTERS.values() if labels is None else ():
            found += det.detect_cubes_diff(
                bgr, ref, T, K, Dd, center, list(search), self.size, self.table_z,
                max_residual_px=residual, min_sat=min_sat, fit_height=True, hue=hue_c,
            )
        if labels is None:
            found = cs.dedupe(found, self.size)
        self.record('mesa', bgr, T, K, Dd, dep, found, tonos=labels)
        hues = []
        dbg = bgr.copy()
        for i, f in enumerate(found):
            uv = det.project([[f['x'], f['y'], self.table_z + f['height']]], T, K, Dd)[0]
            hues.append(det.dominant_hue(bgr, uv, r=6) if labels is None else labels[i])
            det.draw_cube_grid(dbg, f, self.size, T, K, Dd, self.table_z)
            f['rgb'] = cd.top_rgb(bgr, f, self.size, T, K, Dd, self.table_z)
            f['closeup'] = det.cube_closeup(bgr, f, self.size, T, K, Dd, self.table_z)
            name, _ = cs.hue_to_color(hues[-1])
            cv2.putText(dbg, f'{name} H={round(hues[-1]) if isinstance(hues[-1], float) else "-"} r={f["residual_px"]:.1f}',
                        (int(uv[0]) - 60, int(uv[1]) - 25), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
        if dbg_poly is not None:                      # parte de la foto que cuenta en el barrido
            uv = det.project([[x, y, self.table_z + self.size] for x, y in dbg_poly], T, K, Dd)
            cv2.polylines(dbg, [uv.astype(np.int32)], True, (0, 200, 255), 2)
        cv2.imwrite('/tmp/assembly_look.jpg', dbg)   # última vista analizada (depuración)
        if dbg_path:
            cv2.imwrite(dbg_path, dbg)         # a tamaño completo: la cuadrícula de 5 mm se ve al ampliar
        return found, hues

    def find_parts(self, shapes, K, Dd, floor):
        """Barre el área y busca cada pieza por su forma: ({nombre: mejor objeto}, los demás objetos)."""
        self.plan_scan(K, Dd)
        if not self.scan_views:
            raise Abort('barrido del área: ninguna vista con IK')
        os.makedirs(SCAN_DIR, exist_ok=True)
        for old in os.listdir(SCAN_DIR):
            os.remove(os.path.join(SCAN_DIR, old))
        stamp, seen, joined = time.strftime('%H:%M:%S'), [], []
        for i, (c, q_s, h, fp) in enumerate(self.scan_views):
            self.check_stop()
            self.move_joint(q_s, floor)
            time.sleep(0.8)
            bgr, dep, T = self.grab_bgr(), self.grab_depth_median(), pp.lite6_fk(self.q()) @ self.X
            self.record('mesa', bgr, T, K, Dd, dep)
            n = 0
            both = [(seen, o) for o in pv.objects(dep, T, K, Dd, self.table_z)]
            both += [(joined, o) for gap in (0.026, 0.036) for o in pv.objects(dep, T, K, Dd, self.table_z, join=gap)
                     if any(pv.matches(o, s) for s in shapes)]
            for into, o in both:
                if not cs.points_in_poly([[o['x'], o['y']]], fp)[0] or np.hypot(o['x'], o['y']) > self.r_lim[1] + 0.03:
                    continue
                n += into is seen
                o['rank'] = float(np.hypot(o['x'] - c[0], o['y'] - c[1]))
                same = next((s for s in into if np.hypot(s['x'] - o['x'], s['y'] - o['y']) < (0.012 if into is seen else 0.025)), None)
                if same is None:
                    into.append(o)
                elif o['rank'] < same['rank']:
                    same.update(o)
            cv2.imwrite(f'{SCAN_DIR}/vista_{i + 1}.jpg', bgr)
            self.twin_pub(scan={'n': i + 1, 'total': len(self.scan_views), 'stamp': stamp, 'cubes': []})
            self.log(f'barrido {i + 1}/{len(self.scan_views)}: {n} objeto(s)')
        found = {}
        for s in shapes:
            ok = [o for o in joined if pv.matches(o, s)]
            if len(ok) > 1:
                raise Abort(f'hay {len(ok)} objetos con la forma de {s.name}: deja uno solo')
            if ok:
                found[s.name] = ok[0]
        rest = [o for o in seen if not any(np.hypot(o['x'] - f['x'], o['y'] - f['y']) < 0.6 * f['a'] for f in found.values())]
        for o in rest:
            self.log(f'  otro objeto en ({1000 * o["x"]:.0f}, {1000 * o["y"]:.0f}) mm: '
                     f'{1000 * o["a"]:.0f} x {1000 * o["b"]:.0f} x {1000 * o["height"]:.0f} mm')
        return found, rest

    def measure_part(self, shape, seed, heights, sym, K, Dd, floor, tag):
        """Mide una pieza con la cámara estéreo: la altura a la que está y su posición salen de los puntos 3D; la
        silueta afina el centro y el giro, y tiene que coincidir. `heights`: alturas de apoyo posibles según el USD.
        None si no hay una medida confiable."""
        name = shape.name.rsplit('/', 1)[-1]
        # la ZED no mide a menos de ~0.3 m: la cámara queda a esa distancia de la cara de arriba
        h = min(max(heights) + shape.height + 0.31, float(self.P('survey_view_m')))
        q_v, ok = self.view_q_from(seed[:2], h, self.q())
        if not ok:
            raise Abort(f'sin IK para mirar {name}')
        self.move_joint(q_v, floor)
        time.sleep(0.8)
        bgr, dep, T = self.grab_bgr(), self.grab_depth_median(), pp.lite6_fk(self.q()) @ self.X
        s = pv.stereo(dep, shape, seed, heights, T, K, Dd, self.table_z, sym)
        self.record('pieza', bgr, T, K, Dd, dep, nombre=shape.name, estereo=s)
        if s is None:
            self.log(f'  {name}: la estéreo no ve su cara de arriba')
            return None
        z0 = min(heights, key=lambda v: abs(v + shape.height - s['top']))
        off = s['top'] - shape.height - z0
        self.log(f'  {name}, estéreo: ({1000 * s["x"]:.1f}, {1000 * s["y"]:.1f}) mm, cara de arriba a {1000 * s["top"]:.1f} mm '
                 f'(USD {1000 * (z0 + shape.height):.0f} mm), {s["points"]} puntos')
        if abs(off) > 0.006:
            self.log(f'  {name}: está {1000 * off:+.0f} mm fuera de la altura del USD')
            return None
        f = pv.measure(bgr, shape, (s['x'], s['y'], s['yaw']), self.table_z + z0, T, K, Dd, sym)
        if f is None or f['contrast'] < cd.MIN_CONTRAST or f['residual_px'] > 6.0:
            self.log(f'  {name}: no distingo bien su borde'
                     + (f' (silueta {f["residual_px"]:.1f} px, contraste {f["contrast"]:.0f})' if f else ''))
            return None
        gap = np.hypot(f['x'] - s['x'], f['y'] - s['y'])
        turn = abs((f['yaw'] - s['yaw'] + sym / 2) % sym - sym / 2)
        if gap > 0.003 or turn > np.radians(12):
            self.log(f'  {name}: la estéreo y la silueta difieren {1000 * gap:.1f} mm y {np.degrees(turn):.0f}°')
            return None
        f['z0'] -= self.table_z
        self.log(f'  {name}, afinada: ({1000 * f["x"]:.1f}, {1000 * f["y"]:.1f}) mm, giro {np.degrees(f["yaw"]):.1f}°, '
                 f'apoyada a {1000 * f["z0"]:.0f} mm, silueta {f["residual_px"]:.1f} px')
        os.makedirs(SCAN_DIR, exist_ok=True)
        img = f'cubo_{tag}.jpg'
        cv2.imwrite(f'{SCAN_DIR}/{img}', pv.draw(bgr, shape, {**f, 'z0': f['z0'] + self.table_z}, T, K, Dd))
        sc = self.twin.get('scan') or {'n': 0, 'total': 0, 'cubes': []}
        self.twin_pub(scan={**sc, 'stamp': time.strftime('%H:%M:%S'), 'cubes': sc['cubes'] + [
            {'img': img, 'color': name, 'x': f['x'], 'y': f['y'], 'yaw': f['yaw'], 'ok': f['residual_px'] < 3,
             'residual_px': f['residual_px'], 'height': f['z0'] + shape.height}]})
        return f

    def insert(self, steps, K, Dd):
        """Encaja una pieza en otra fija. No hay sensor de fuerza, así que no empuja: apoya la pieza en la boca, la
        suelta para que caiga por su peso y mira si entró. Si quedó arriba, la vuelve a tomar y corrige lo medido."""
        sb, sp = steps
        fit = sp.insertion
        press, H = float(self.P('press_m')), fit.part.height
        floor = self.table_z + H + 0.03
        found, rest = self.find_parts([fit.base, fit.part], K, Dd, floor)
        miss = [s.name for s, shp in ((sb, fit.base), (sp, fit.part)) if shp.name not in found]
        if miss:
            raise Abort(f'no encuentro {" ni ".join(miss)} en la mesa')
        seeds = {shp.name: pv.orient(found[shp.name], shp, fit.symmetry) for shp in (fit.base, fit.part)}
        b = self.measure_part(fit.base, seeds[fit.base.name], [0.0], fit.symmetry, K, Dd, floor, 'base')
        p = self.measure_part(fit.part, seeds[fit.part.name], [0.0], fit.symmetry, K, Dd, floor, 'pieza')
        if b is None or p is None:
            raise Abort('sin una medida confiable no intento encajar')
        c, s = np.cos(b['yaw']), np.sin(b['yaw'])
        goal = np.array([b['x'] + c * fit.offset[0] - s * fit.offset[1], b['y'] + s * fit.offset[0] + c * fit.offset[1]])
        self.log(f'  distancias: {sp.name} debe moverse ({1000 * (goal[0] - p["x"]):+.1f}, {1000 * (goal[1] - p["y"]):+.1f}) mm; '
                 f'según el USD toca la boca a {1000 * fit.z_on:.0f} mm de la mesa y baja {1000 * fit.depth:.0f} mm hasta quedar a {1000 * fit.z_in:.0f} mm')
        self.twin_part(sb.name, status='colocado')
        self.twin_pub(origin_xy=[b['x'], b['y']], origin_yaw_deg=float(np.degrees(b['yaw'])))
        if self.P('survey_only') or self.survey_mode:
            self.move_joint(self.q_view, floor)
            self.log('detección de la mesa lista: no se agarró nada')
            return
        # con la pieza colgando, su cara de abajo pasa a 2 cm de lo más alto que haya en la mesa
        z_go = self.table_z + max([fit.base.height] + [o['height'] for o in rest]) + 0.02 + H
        tall = [(o['x'], o['y'], o['yaw'], self.table_z + o['height']) for o in rest]
        self.twin.update(step=2, active=sp.name)
        fix, fix_yaw, tries = np.zeros(2), 0.0, int(self.P('insert_tries'))
        for k in range(tries):
            self.check_stop()
            top = self.table_z + p['z0'] + H
            self.twin_part(sp.name, status='en_curso', pick_xy=[p['x'], p['y']], pick_yaw=p['yaw'])
            tool = self.grab(p['x'], p['y'], top, max(z_go, top + 0.02), tall, sp.name)
            to = goal + fix
            mouth = np.array([*to, self.table_z + fit.z_on + H - press])
            up = np.array([*to, max(z_go, mouth[2] + 0.03)])
            y0 = pp.place_yaw(p['yaw'], tool, b['yaw'] + fix_yaw, float(np.arctan2(to[1], to[0])), fit.symmetry)
            self.tall_near = tall
            tool = self.best_tool_yaw([y0 + j * fit.symmetry for j in range(int(round(2 * np.pi / fit.symmetry)))],
                                      [up, mouth], self.q())
            self.log(f'intento {k + 1}/{tries}: apoyo {sp.name} en la boca y la suelto'
                     + (f' (corrección {1000 * fix[0]:+.1f}, {1000 * fix[1]:+.1f} mm, {np.degrees(fix_yaw):+.1f}°)' if k else ''))
            self.move_joint(pp.solve(up, tool, self.q(), self.tcp), up[2] - 0.02)
            self.line_td(up, mouth, tool)
            self.twin['carried'] = None
            self.vacuum(False)
            time.sleep(0.8)
            self.line_td(mouth, up, tool)
            self.tall_near = []
            p = self.measure_part(fit.part, (*goal, b['yaw']), [fit.z_in, fit.z_on], fit.symmetry, K, Dd,
                                  self.table_z + fit.z_on + H + 0.02, f'intento_{k + 1}')
            if p is None:
                raise Abort(f'no sé cómo quedó {sp.name}: revísala antes de seguir')
            d = goal - [p['x'], p['y']]
            dyaw = pp.wrap(4 * (b['yaw'] - p['yaw'])) / 4 if fit.symmetry < 2 else pp.wrap(b['yaw'] - p['yaw'])
            if p['z0'] < (fit.z_in + fit.z_on) / 2:
                self.twin_part(sp.name, status='colocado')
                self.twin['active'] = None
                self.move_joint(self.q_view, self.table_z + fit.z_on + H + 0.02)
                self.log(f'ensamble completado: {sp.name} entró en el intento {k + 1}')
                return
            self.log(f'  no entró: quedó encima, a ({-1000 * d[0]:+.1f}, {-1000 * d[1]:+.1f}) mm y {-np.degrees(dyaw):+.1f}° del centro')
            if np.hypot(*d) > 0.006 or abs(dyaw) > np.radians(8):
                raise Abort(f'{sp.name} quedó demasiado corrida para volver a tomarla: acomódala a mano')
            # se corrige con la mitad del error (el resto es ruido); si ya está centrada, se prueba alrededor
            fix, fix_yaw = np.clip(fix + 0.5 * d, -0.003, 0.003), float(np.clip(fix_yaw + 0.5 * dyaw, -0.05, 0.05))
            if np.hypot(*d) < 0.0004:
                a = 2.4 * k
                fix = np.clip(fix + 0.0003 * np.array([np.cos(a), np.sin(a)]), -0.003, 0.003)
        self.move_joint(self.q_view, self.table_z + fit.z_on + H + 0.02)
        raise Abort(f'{sp.name} no entró en {tries} intentos: quedó apoyada sobre {sb.name}')

    def check_assembly_zone_free(self, steps, K, Dd, floor):
        """Antes de empezar: mira la zona de ensamble y aborta si ya hay cubos (p. ej. el ensamble anterior)."""
        txy = np.array([s.target_xy for s in steps])
        c = txy.mean(axis=0)
        span = float(np.max(np.ptp(txy, axis=0))) + self.size + 0.06
        # con profundidad hay que mirar desde más lejos que el mínimo de la cámara
        view = float(self.P('survey_view_m' if self.P('depth_topic') else 'verify_view_m'))
        q_v, ok = self.view_q_from(c, view, self.q())
        if not ok:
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
        q_v, ok = self.view_q_from(st.target_xy, h, self.q())
        if not ok:
            self.log(f'  verificación {st.name}: sin IK para mirar el destino')
            return None
        self.move_joint(q_v, floor)
        time.sleep(0.8)
        bgr = self.grab_bgr()
        T = pp.lite6_fk(self.q()) @ self.X
        base_z = st.target_top_z - self.size          # sobre qué se apoya (mesa o cubos de abajo)
        hue = cs.HUE_CENTERS.get(want) if want else None
        if self.P('depth_topic'):
            seed = {'x': st.target_xy[0], 'y': st.target_xy[1], 'yaw': st.piece_yaw, 'height': self.size}
            side = [{'x': p[0], 'y': p[1], 'yaw': p[2], 'height': self.size} for p in self.placed
                    if abs(p[3] - st.target_top_z) < 0.5 * self.size]
            f = cd.refine(bgr, seed, side, self.size, T, K, Dd, base_z)
            found = [f] if f and f['contrast'] >= cd.MIN_CONTRAST \
                and f['residual_px'] <= float(self.P('max_residual_px')) * 2.0 else []
        else:
            found = det.detect_cubes_diff(
                bgr, None, T, K, Dd, st.target_xy, [0.07, 0.07], self.size, base_z,
                max_residual_px=float(self.P('max_residual_px')) * 2.0,
                min_sat=int(self.P('wide_min_saturation')), fit_height=False, hue=hue,
            )
        self.record('verificacion', bgr, T, K, Dd, cubes=found, destino=[*st.target_xy, st.piece_yaw, st.target_top_z])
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

    def save_closeups(self, seen, tag):
        """Un recorte por cubo del barrido (cuadrícula de 5 mm y centro interpretado) para la web."""
        out = []
        for f in seen:
            if f.get('closeup') is None:
                continue
            if 'img' not in f:
                f['img'] = f'cubo_{tag}_{len(out) + 1}.jpg'
                cv2.imwrite(f'{SCAN_DIR}/{f["img"]}', f['closeup'])
            out.append({'img': f['img'], 'rgb': f.get('rgb'), 'color': cs.hue_to_color(f['hue_meas'])[0], 'x': f['x'], 'y': f['y'],
                        'yaw': f['yaw'], 'height': f.get('height_m', f['height']), 'residual_px': f['residual_px'],
                        'debajo': f.get('debajo'), 'nivel': max(1, int(round(f['height'] / self.size))),
                        'ok': f['residual_px'] <= float(self.P('conf_residual_px'))})
        return out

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
        photos = []
        os.makedirs(SCAN_DIR, exist_ok=True)
        for old in os.listdir(SCAN_DIR):
            os.remove(os.path.join(SCAN_DIR, old))
        stamp = time.strftime('%H:%M:%S')
        for i, (c, q_s, h, fp) in enumerate(self.scan_views):
            self.check_stop()
            lo, hi = fp.min(axis=0), fp.max(axis=0)
            found, hues = self.look(q_s, floor, K, Dd, None, (lo + hi) / 2, list(hi - lo),
                                    int(self.P('wide_min_saturation')), res,
                                    dbg_path=f'{SCAN_DIR}/vista_{i + 1}.jpg', dbg_poly=fp,
                                    r_max=max(reach, self.r_lim[1]) + self.size, photos=photos)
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
            self.twin_pub(scan={'n': i + 1, 'total': len(self.scan_views), 'stamp': stamp,
                                'cubes': self.save_closeups(seen, f'v{i + 1}')})
            self.log(f'barrido {i + 1}/{len(self.scan_views)} ({1000 * c[0]:.0f}, {1000 * c[1]:.0f}) mm '
                     f'a {1000 * h:.0f} mm: {len(found)} detección(es)')
        self.log(f'barrido del área: {cs.summary(inv)}')
        if photos:
            self.free = table_map.free_map(photos, self.table_z)
        if photos and self.show_stacks(seen, photos):
            self.link_stacks(inv, seen)
            n = len(self.scan_views)
            self.twin_pub(scan={'n': n, 'total': n, 'stamp': stamp, 'pilas': True, 'cubes': self.save_closeups(seen, 'pila')})
        return inv

    def show_stacks(self, seen, photos):
        """Qué hay debajo de cada cubo apilado. Lo de abajo no se agarra con esta medida: solo dice qué apartar."""
        any_ = False
        for i, f in enumerate(seen):
            n = int(round(f['height'] / self.size))
            if n < 2:
                continue
            try:
                f['debajo'] = stack.below(photos, f, self.size, self.table_z)
                self.log('  pila: ' + stack.describe(cs.hue_to_color(f['hue_meas'])[0], f['debajo'], n))
                f['closeup'] = stack.picture(photos, f, f['debajo'], self.size, self.table_z)
                f['img'] = f'cubo_pila_{i + 1}.jpg'
                cv2.imwrite(f'{SCAN_DIR}/{f["img"]}', f['closeup'])
                any_ = True
            except Exception as e:  # noqa: BLE001
                self.log(f'  pila: no se pudo analizar ({e!r})')
        return any_

    @staticmethod
    def link_stacks(inv, seen):
        """Copia a cada cubo del inventario lo que se vio debajo."""
        for it in inv:
            for f in seen:
                if f.get('debajo') is not None and np.hypot(f['x'] - it['x'], f['y'] - it['y']) < 0.005:
                    it['debajo'] = f['debajo']

    def loose_top(self, inv):
        """Alto (m sobre la mesa) de la pila suelta más alta; 0 si solo hay cubos sueltos de un nivel."""
        hs = [c['layers'] * self.size for c in inv or []] + ([self.uncover[2]] if self.uncover else [])
        top = max(hs, default=0.0)
        return top if top > 1.5 * self.size else 0.0

    def covering(self, inv, want):
        """Cubo de encima de una pila que tapa uno del color pedido (el que esté menos enterrado). None si no hay."""
        best = None
        for c in inv:
            if not c['reachable'] or c['bad'] or want is None:
                continue
            for d in c.get('debajo') or []:
                if d['color'] == want and (best is None or c['layers'] - d['layers'] < best[0]):
                    best = (c['layers'] - d['layers'], c)
        return best and best[1]

    def relook(self, inv, K, Dd, steps):
        """Mira solo donde se acaba de quitar un cubo de una pila y actualiza ahí el inventario. None: hay que barrer."""
        x, y, h_left = self.uncover
        floor = self.table_z + max([h_left, self.size, self.loose_top(inv)]
                                   + [p[3] - self.table_z for p in self.placed]) + 0.03
        top, low = float(self.P('survey_view_m')), float(self.P('wide_view_m'))
        q, _ = self.view_q((x, y), np.arange(top, low - 1e-6, -0.025))
        self.uncover = None
        if q is None:
            self.log('  pila destapada: sin vista para mirarla sola, repito el barrido')
            return None
        photos, near = [], 0.07
        found, hues = self.look(pp.unwind(q, self.q()), floor, K, Dd, None, (x, y), [2 * near, 2 * near],
                                int(self.P('wide_min_saturation')), float(self.P('max_residual_px')) * 2.0, photos=photos)
        for f, hue in zip(found, hues):
            f['hue_meas'] = hue
        keep = [c for c in inv if np.hypot(c['x'] - x, c['y'] - y) > near]
        found = [f for f in found if np.hypot(f['x'] - x, f['y'] - y) <= near
                 and all(np.hypot(f['x'] - c['x'], f['y'] - c['y']) > self.size / 2 for c in keep)]
        new = cs.build_inventory(found, [f['hue_meas'] for f in found], self.size, float(self.P('reach_m')),
                                 [s.target_xy for s in steps], exclude_box=self.assembly_box(steps),
                                 conf_residual_px=float(self.P('conf_residual_px')), hue_tol=float(self.P('hue_tol')))
        for it in new:
            it['reachable'] = it['reachable'] and cs.in_pick_area(it['x'], it['y'], self.r_lim, self.deg_lim)
        if photos and self.show_stacks(found, photos):
            self.link_stacks(new, found)
        self.log(f'  pila destapada, medida de nuevo: {cs.summary(new)}')
        inv = keep + new
        self.twin_inventory(inv)
        return inv

    def set_aside(self, c, inv, K, Dd, steps, floor):
        """Pasa el cubo de encima de una pila a un lugar libre de la mesa. Devuelve si se movió; actualiza inv."""
        name = c['color'] or c['color_guess'] or 'cubo'
        f = self.measure_near_3d(c, inv, K, Dd, floor)
        if f is not None:
            ok, why, _ = cs.confirm(None, f['hue'], f['height'], self.size)
            self.log(f'  confirmación: {why}')
            f = f if ok else None
        if f is None:
            c['bad'] = True
            self.log('  de cerca no lo distingo: no lo aparto')
            return False
        n = max(2, int(round(f['height'] / self.size)))
        others = [o for o in inv if o is not c]
        avoid = [(o['x'], o['y']) for o in others] + [(d['x'], d['y']) for o in inv for d in o.get('debajo') or []] \
            + [(f['x'], f['y'])] + [p[:2] for p in self.placed]
        z_top = self.table_z + self.size
        placed_z = max([self.table_z] + [p[3] for p in self.placed])
        loose = max(self.loose_top(inv), n * self.size)
        z_go = max(placed_z, self.table_z + loose) + self.size + 0.03          # el cubo colgado pasa sobre todo
        target = None
        for xy in table_map.spots(self.free, avoid, (f['x'], f['y']), self.r_lim, self.deg_lim, self.assembly_box(steps))[:6] \
                if self.free is not None else []:
            tool = float(np.arctan2(xy[1], xy[0]))
            up, down = np.array([*xy, z_go]), np.array([*xy, z_top + float(self.P('release_gap_m'))])
            try:
                self.tall_near = self.taller(others, self.size)
                yaw = self.best_tool_yaw([tool + k * np.pi / 2 for k in (0, -1, 1, 2)], [up, down, up], self.q())
            except Abort:
                continue
            if self.view_q_from(np.array(xy), float(self.P('near_view_m')), self.q())[1]:
                target = (xy, up, down, yaw)
                break
        if target is None:
            c['bad'] = True
            self.log(f'  no hay lugar libre y alcanzable para apartar el {name}')
            return False
        xy, up, down, yaw = target
        self.log(f'  aparto el {name} a ({1000 * xy[0]:.0f}, {1000 * xy[1]:.0f}) mm')
        pick_yaw = self.grab(f['x'], f['y'], self.table_z + n * self.size, z_go, self.taller(others, n * self.size), f'{name} (apartar)')
        inv.remove(c)
        self.uncover = (f['x'], f['y'], (n - 1) * self.size)
        self.tall_near = self.taller(others, self.size)
        self.twin_pub(target=list(xy))
        self.move_joint(pp.solve(up, yaw, self.q(), self.tcp), z_go - 0.02)
        self.line_td(up, down, yaw)
        self.twin['carried'] = None
        self.vacuum(False)
        time.sleep(0.3)
        self.line_td(down, up, yaw)
        self.tall_near = []
        # el cubo gira lo mismo que la herramienta
        inv.append({**c, 'x': xy[0], 'y': xy[1], 'yaw': float(pp.wrap(f['yaw'] + yaw - pick_yaw)), 'height': self.size,
                    'layers': 1, 'debajo': None, 'visits': 0})
        self.twin_inventory(inv)
        return True

    def taller(self, items, height):
        """Pilas de `items` más altas que `height`, como obstáculos para la herramienta."""
        return [(o['x'], o['y'], o['yaw'], self.table_z + o['layers'] * self.size) for o in items
                if o['layers'] * self.size > height + 0.5 * self.size]

    def grab(self, px, py, p_top, z_lift, tall, carried):
        """Baja con la ventosa, toma el cubo y sube a z_lift. Devuelve el giro de la herramienta."""
        clear = float(self.P('clearance_m'))
        p_app = np.array([px, py, p_top + clear])
        p_grasp = np.array([px, py, p_top - float(self.P('press_m'))])
        p_lift = np.array([px, py, z_lift])
        a0 = float(np.arctan2(py, px))         # la ventosa es redonda: cualquier giro sirve para tomar
        self.tall_near = tall
        yaw = self.best_tool_yaw([a0 + np.radians(o) for o in (0, -90, 90, 180, -45, 45)],
                                 [p_app, p_grasp, p_lift], self.q())
        self.move_joint(pp.solve(p_app, yaw, self.q(), self.tcp), p_top + 0.02)
        self.line_td(p_app, p_grasp, yaw)
        self.twin['carried'] = carried
        self.vacuum(True)
        time.sleep(0.4)
        self.line_td(p_grasp, p_lift, yaw)
        self.tall_near = []
        return yaw

    def acquire(self, st, inv, K, Dd, steps, floor):
        """Elige y confirma de cerca un cubo para la pieza st. Devuelve (x, y, yaw, z_tope, inv)."""
        want = cs.want_color(st.name, st.color, self.piece_colors)
        moved = 0
        for attempt in range(2):
            if inv is None or attempt == 1:
                self.uncover = None
                inv = self.survey(K, Dd, steps, floor)
            while True:
                if self.uncover:
                    inv = self.relook(inv, K, Dd, steps)
                    if inv is None:
                        inv = self.survey(K, Dd, steps, floor)
                floor = max(floor, self.table_z + self.loose_top(inv) + 0.03)
                c = cs.pick_candidate(inv, want, np.mean([s.target_xy for s in steps], axis=0), self.size)
                if c is None:
                    top = self.covering(inv, want) if self.P('unstack') and moved < 4 else None
                    how = 'está debajo del'
                    if top is None and attempt == 1 and want and self.P('unstack') and moved < 4:
                        # dos barridos sin verlo: puede estar oculto; se destapa la pila más baja que haya a mano
                        piles = [c_ for c_ in inv if c_['layers'] > 1 and c_['reachable'] and not c_['bad']]
                        top, how = min(piles, key=lambda c_: c_['layers'], default=None), 'no se ve; busco debajo del'
                    if top is None:
                        break
                    self.log(f'{st.name} ({want}): {how} {top["color"] or top["color_guess"]} de '
                             f'({1000 * top["x"]:.0f}, {1000 * top["y"]:.0f}) mm')
                    moved += self.set_aside(top, inv, K, Dd, steps, floor)
                    continue
                how = 'identificado desde arriba' if c['confident'] else 'color dudoso, confirmo de cerca'
                self.log(f'{st.name} ({want or "cualquier color"}): voy a ({1000 * c["x"]:.0f}, '
                         f'{1000 * c["y"]:.0f}) mm, {how}' + (f'; {c["why"]}' if c.get('why') else ''))
                near3d = bool(self.P('depth_topic')) and float(self.P('near_view_m')) - self.size < cd.ZED_MIN_M
                f = self.measure_near_3d(c, inv, K, Dd, floor) if near3d else \
                    self.measure_height(c['x'], c['y'], K, Dd, floor)
                if f is None:
                    c['bad'] = True
                    self.log('  de cerca no lo veo: descartado')
                    continue
                check = bool(self.P('confirm_height')) or near3d
                etol = float(self.P('edge_tol_mm')) / 1000.0
                ok, why, seen = cs.confirm(want, f['hue'], f['height'], self.size, check_size=check,
                                           edge_near=f.get('edge_m') if etol > 0 else None,
                                           edge_tol=etol if etol > 0 else 0.003)
                self.log(f'  confirmación: {why}')
                if not ok:
                    cs.mark_rejected(c, seen, want)
                    continue
                inv.remove(c)
                self.twin_part(st.name, seen=seen, rgb=c.get('rgb'))      # con qué cubo se arma de verdad
                k = max(1, int(round(f['height'] / self.size))) if check else 1
                self.log(f'  agarro a {1000 * k * self.size:.0f} mm')
                if k > 1:
                    self.uncover = (f['x'], f['y'], (k - 1) * self.size)      # antes del siguiente agarre se vuelve a mirar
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

    def _on_recover(self, req, res):
        """Borra el error, habilita los motores y enciende el controlador. No ordena ningún movimiento."""
        if self.busy:
            res.success, res.message = False, 'el robot está en uso'
            return res
        self.busy = True
        threading.Thread(target=self._recover, daemon=True).start()
        res.success, res.message = True, 'recuperando el robot (ver el registro)'
        return res

    def ask(self, srv, name, **kw):
        cli = self.create_client(srv, name)
        try:
            if not cli.wait_for_service(timeout_sec=3.0):
                raise Abort(f'sin servicio {name}')
            return self.wait(cli.call_async(srv.Request(**kw)), timeout=8.0)
        finally:
            self.destroy_client(cli)

    def _recover(self):
        from controller_manager_msgs.srv import ListControllers, SwitchController
        from xarm_msgs.srv import Call, SetInt16, SetInt16ById
        jtc, cm = 'lite6_traj_controller', '/controller_manager/'
        self.stop_req = False
        self.twin_pub(running=True)
        try:
            self.log('recuperar robot: borro el error')
            self.ask(Call, '/ufactory/clean_error')
            time.sleep(1.5)
            if self.robot is None:
                raise Abort('el driver no publica el estado del robot')
            if self.robot[2]:                 # la causa sigue: no habilitar los motores
                raise Abort(f'{problem(*self.robot)}. El error vuelve al borrarlo: no habilito los motores')
            for srv, name, kw in ((SetInt16ById, 'motion_enable', dict(id=8, data=1)), (SetInt16, 'set_mode', dict(data=1)),
                                  (SetInt16, 'set_state', dict(data=0))):
                self.check_stop()
                r = self.ask(srv, '/ufactory/' + name, **kw)
                if r.ret != 0:
                    raise Abort(f'{name} falló (ret={r.ret})')
            for _ in range(4):                # el driver apaga y enciende el controlador solo; a veces queda apagado
                time.sleep(2.0)
                self.check_stop()
                self.check_robot()
                if any(c.name == jtc and c.state == 'active' for c in self.ask(ListControllers, cm + 'list_controllers').controller):
                    self.log('robot recuperado: sin error y controlador encendido')
                    return
                self.ask(SwitchController, cm + 'switch_controller', activate_controllers=[jtc], strictness=2)
            raise Abort('el controlador de trayectorias no enciende: reinicia la app')
        except Abort as e:
            self.log(f'NO RECUPERADO: {e}')
        except Exception as e:  # noqa: BLE001
            self.log(f'NO RECUPERADO: {e!r}')
        finally:
            self.busy = False
            self.twin_pub(running=False)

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
        self.piece_colors = cs.parse_piece_colors(str(self.P('piece_colors')))   # puede cambiar entre armados
        try:
            if not self.P('dry_run'):
                self.check_robot()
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
        clear = float(self.P('clearance_m'))
        self.tall_near, self.uncover = [], None
        if steps[-1].insertion is not None:
            self.placed = []
            self.insert(steps, K, Dd)
            return
        max_placed_z = self.table_z
        self.placed = []                  # (x, y, giro, cara superior) de las piezas ya colocadas: obstáculos
        inv = None
        errors = []

        if self.P('survey_only') or self.survey_mode:
            floor = self.table_z + self.size + 0.03
            inv = self.survey(K, Dd, steps, floor)
            for st in steps:
                want = cs.want_color(st.name, st.color, self.piece_colors)
                c = cs.pick_candidate(inv, want, np.mean([s.target_xy for s in steps], axis=0), self.size)
                top = self.covering(inv, want) if c is None and self.P('unstack') else None
                self.log(f'  {st.name} ({want or "cualquiera"}) -> '
                         + (f'({1000 * c["x"]:.0f}, {1000 * c["y"]:.0f}) mm '
                            f'{"identificado" if c["confident"] else "dudoso, se confirmaría de cerca"}'
                            if c else f'debajo del {top["color"] or top["color_guess"]}: habría que apartarlo' if top else 'SIN CANDIDATO'))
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
                self.placed.append((float(s_.target_xy[0]), float(s_.target_xy[1]), float(s_.piece_yaw),
                                    float(s_.target_top_z)))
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
            loose = self.loose_top(inv)       # pilas sueltas: el cubo colgado debe pasar por encima
            tall = self.taller(inv, p_top - self.table_z)
            z_go = self.table_z + loose + self.size + 0.03 if loose else 0.0
            pick_tool_yaw = self.grab(px, py, p_top, max(max(p_top, max_placed_z) + clear + 0.02, z_go), tall, st.name)

            # Place
            ref_place_yaw = float(np.arctan2(st.target_xy[1], st.target_xy[0]))
            place_tool_yaw = pp.place_yaw(p_yaw, pick_tool_yaw, st.piece_yaw, ref_place_yaw)
            p_up, p_out = (np.array([*p[:2], max(p[2], z_go)]) for p in (st.approach_xyz, st.retreat_xyz))
            self.tall_near = self.taller(inv, st.target_top_z - self.table_z)
            # equivalentes cada 90° (simetría del cubo): el de más holgura cámara-brazo
            place_tool_yaw = self.best_tool_yaw([place_tool_yaw + k * np.pi / 2 for k in (0, -1, 1, 2)],
                                                [p_up, st.place_xyz, p_out], self.q())
            q_place_app = pp.solve(p_up, place_tool_yaw, self.q(), self.tcp)
            self.twin_pub(target=[float(st.target_xy[0]), float(st.target_xy[1])])
            self.log(
                f'[{idx}/{len(steps)}] colocando {st.name} en '
                f'({1000 * st.target_xy[0]:.1f}, {1000 * st.target_xy[1]:.1f}, {1000 * st.target_top_z:.1f}) mm'
            )
            self.move_joint(q_place_app, max(max(max_placed_z, st.target_top_z) + 0.03, z_go - 0.02))
            self.line_td(p_up, st.place_xyz, place_tool_yaw)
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
            self.line_td(st.place_xyz, p_out, place_tool_yaw)
            self.tall_near = []
            max_placed_z = max(max_placed_z, st.target_top_z)
            self.placed.append((float(st.target_xy[0]), float(st.target_xy[1]), float(st.piece_yaw),
                                float(st.target_top_z)))
            if self.P('verify_place'):
                e = self.verify_piece(st, cs.want_color(st.name, st.color, self.piece_colors), K, Dd,
                                      max(max_placed_z, self.table_z + loose) + 0.03)
                if e:
                    e['suelta_mm'] = rel['medido_mm']
                    errors.append(e)
                    self.twin['errors'] = errors
                    self.twin_part(st.name, error=e)

        self.move_joint(self.q_view, max(max_placed_z, self.table_z + self.loose_top(inv)) + 0.03)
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
