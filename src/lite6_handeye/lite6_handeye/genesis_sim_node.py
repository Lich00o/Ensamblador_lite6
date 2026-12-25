"""Nodo ROS 2 del simulador Genesis: mismas interfaces que Gazebo + gz_ros2_control + sim_vacuum.

Publica:
  /clock, /joint_states (cada paso de simulación) y su copia en /ufactory/joint_states (la que usa el
  driver real y lee assembly_executor), /model/<pieza>/pose, /lite6_traj_controller/controller_state,
  /sim_camera/image, /sim_camera/camera_info, /sim_camera/depth_image (32FC1 registrada a la imagen) y
  /sim_depth/points (coordenadas en la convención de sim_camera_link, igual que gz; ver presets.py).
Acción:    /lite6_traj_controller/follow_joint_trajectory (control_msgs/FollowJointTrajectory)
Suscribe:  /lite6_traj_controller/joint_trajectory (trajectory_msgs/JointTrajectory, sin resultado)
Servicios: /ufactory/set_vacuum_gripper, /ufactory/get_vacuum_gripper (como xarm_api)

Hilos: la simulación y el render corren en el hilo principal (contexto OpenGL); rclpy, en otro. Los
callbacks no tocan Genesis: dejan un pedido en `self.jobs` y esperan a que lo atienda el lazo principal.
"""

from __future__ import annotations

import array
import os
import queue
import sys
import threading
import time
import traceback

import numpy as np
import rclpy
from builtin_interfaces.msg import Time as TimeMsg
from control_msgs.action import FollowJointTrajectory
from control_msgs.msg import JointTrajectoryControllerState
from geometry_msgs.msg import PoseStamped
from rclpy.action import ActionServer, CancelResponse, GoalResponse
from rclpy.callback_groups import ReentrantCallbackGroup
from rclpy.executors import ExternalShutdownException, MultiThreadedExecutor
from rclpy.node import Node
from rosgraph_msgs.msg import Clock
from sensor_msgs.msg import CameraInfo, Image, JointState, PointCloud2, PointField
from trajectory_msgs.msg import JointTrajectory
from xarm_msgs.srv import GetInt16, VacuumGripperCtrl

from . import calib_io, cube_depth, genesis_scene, sim_camera, sim_vacuum
from .cube_survey import parse_piece_colors
from .genesis_scene import JOINTS, READY
from .joint_trajectory import JointTrajectoryTracker
from .presets import CAMERAS
from .transforms import fill_ros_pose

CONTROLLER = '/lite6_traj_controller'
# Tolerancias de xarm_controller/config/lite6_controllers.yaml
GOAL_TOL = 0.01          # rad
PATH_TOL = 1.0           # rad
GOAL_TIME = 0.5          # s
FJT = FollowJointTrajectory.Result


def _sec(d):
    return d.sec + 1e-9 * d.nanosec


class ActiveTrajectory:
    """Trayectoria en curso. Si viene de la acción, `done` avisa al hilo que espera el resultado."""

    def __init__(self, tracker, t0, goal_tol, path_tol, goal_time):
        self.tracker, self.t0 = tracker, t0
        self.goal_tol, self.path_tol, self.goal_time = goal_tol, path_tol, goal_time
        self.done = threading.Event()
        self.code, self.text = FJT.SUCCESSFUL, ''
        self.cancelled = False
        self.feedback = None

    def finish(self, code, text='', cancelled=False):
        if not self.done.is_set():
            self.code, self.text, self.cancelled = code, text, cancelled
            self.done.set()


class GenesisSimNode(Node):
    def __init__(self):
        super().__init__('genesis_sim')
        d = self.declare_parameter
        d('robot_description', '')
        d('world_file', '')
        d('pieces', [''])                     # [''] = ninguna (ROS no deduce el tipo de una lista vacía)
        d('piece_colors', '')                 # 'cube_2:rojo,cube_3:azul'
        d('piece_poses', '')                  # 'cube_2:0.15,0.22,0.1;cube_3:0.14,-0.22'
        d('vacuum', True)
        d('gui', True)
        d('backend', 'gpu')                   # gpu | cuda | cpu
        d('dt', 0.01)
        d('substeps', 5)
        d('real_time_factor', 1.0)            # 0 = tan rápido como se pueda
        d('ready', READY)
        d('camera_model', 'astra_pro_plus')
        d('ground_truth_file', '~/.ros/lite6_handeye/sim_ground_truth.yaml')   # eef_to_optical = X verdadero
        d('camera_rate', 15.0)
        d('depth_rate', 5.0)
        d('image_noise', 0.005)
        d('lamp', '5 0 3')                    # lámpara lateral con sombras: 'x y z' (m); 'no' = sin ella
        d('lamp_level', 1.0)
        d('cloud_min_range', 0.6)             # m; más cerca el sensor real no mide
        d('cloud_max_range', 3.0)
        d('stereo_depth', True)               # con zed2i, profundidad con los defectos de un par estéreo
        d('xy_tol', 0.010)
        d('z_tol', 0.006)
        P = lambda n: self.get_parameter(n).value  # noqa: E731
        self.P = P

        self.jobs = queue.Queue()
        self.active = None
        self.q_cmd, self.qd_cmd = np.array(P('ready'), float), np.zeros(6)
        self.X = calib_io.tf_dict_to_T(calib_io.load_result(P('ground_truth_file'))['eef_to_optical'])
        self.sim = self._build()

        cb = ReentrantCallbackGroup()
        self.pub_clock = self.create_publisher(Clock, '/clock', 10)
        self.pub_js = [self.create_publisher(JointState, t, 10) for t in ('/joint_states', '/ufactory/joint_states')]
        self.pub_state = self.create_publisher(JointTrajectoryControllerState, f'{CONTROLLER}/controller_state', 10)
        self.pub_pose = {n: self.create_publisher(PoseStamped, sim_vacuum.pose_topic(n), 10) for n in self.sim.pieces}
        cam = CAMERAS['sim']
        self.optical_frame = cam['optical_frame']
        self.pub_img = self.create_publisher(Image, cam['image_topic'], 5)
        self.pub_dimg = self.create_publisher(Image, '/sim_camera/depth_image', 5)
        self.pub_info = self.create_publisher(CameraInfo, cam['camera_info_topic'], 5)
        self.pub_cloud = self.create_publisher(PointCloud2, cam['cloud_topic'], 2)
        self.create_subscription(JointTrajectory, f'{CONTROLLER}/joint_trajectory', self._on_topic, 10,
                                 callback_group=cb)
        self.server = ActionServer(self, FollowJointTrajectory, f'{CONTROLLER}/follow_joint_trajectory',
                                   execute_callback=self._execute, goal_callback=self._on_goal,
                                   cancel_callback=lambda _g: CancelResponse.ACCEPT, callback_group=cb)
        if P('vacuum'):
            self.create_service(VacuumGripperCtrl, '/ufactory/set_vacuum_gripper', self._on_set_vacuum,
                                callback_group=cb)
            self.create_service(GetInt16, '/ufactory/get_vacuum_gripper', self._on_get_vacuum, callback_group=cb)

    def _build(self):
        P = self.P
        names = [n for n in P('pieces') if n]
        world = genesis_scene.load_world(P('world_file'))
        if world.skipped:
            self.get_logger().warn(f'modelos del mundo que no se simulan en Genesis: {", ".join(world.skipped)}')
        pieces = genesis_scene.select_pieces(world, names, parse_piece_colors(P('piece_colors')),
                                             genesis_scene.parse_piece_poses(P('piece_poses')))
        c = dict({'astra_pro_plus': sim_camera.ASTRA_PRO_PLUS, 'zed2i': sim_camera.ZED_2I}.get(
            P('camera_model'), dict(width=1280, height=720, hfov=1.5, depth_width=640, depth_height=360)))
        rgb = (c['width'], c['height'], c['hfov'])
        depth = (c['depth_width'], c['depth_height'], c.get('depth_hfov', c['hfov']))
        self.K, self.K_depth, self.res = genesis_scene.camera_K(*rgb), genesis_scene.camera_K(*depth), rgb[:2]
        s = float(P('image_noise')) * 255.0
        # ruido precalculado y desplazado al azar en cada cuadro: generarlo cuesta más que renderizar
        self.rng = np.random.default_rng(0)
        self.noise = (np.rint(self.rng.normal(0.0, s, (rgb[1] + 64, rgb[0] + 64, 3))).astype(np.int16)
                      if s > 0 else None)
        self.get_logger().info('compilando la escena de Genesis (la primera vez tarda más de un minuto)...')
        return genesis_scene.GenesisSim(
            genesis_scene.urdf_for_genesis(P('robot_description')), world, pieces, q0=P('ready'), dt=P('dt'),
            substeps=P('substeps'), backend=P('backend'), viewer=P('gui'), cameras={'rgb': rgb, 'depth': depth},
            lamp=None if P('lamp') in ('', 'no') else [float(v) for v in P('lamp').split()], lamp_level=P('lamp_level'))

    # ------------------------------------------------------------ callbacks (hilo de rclpy)
    def _call(self, fn, timeout=5.0):
        """Ejecuta fn en el hilo de la simulación y devuelve su resultado."""
        done, out = threading.Event(), []

        def job():
            try:
                out.append((fn(), None))
            except Exception as e:  # noqa: BLE001  se relanza en el hilo que lo pidió
                out.append((None, e))
            done.set()
        self.jobs.put(job)
        if not done.wait(timeout):
            raise TimeoutError('la simulación no responde')
        if out[0][1] is not None:
            raise out[0][1]
        return out[0][0]

    @staticmethod
    def _arrays(traj):
        """(tiempos, q, qd | None, qdd | None) en el orden JOINTS. ValueError si la trayectoria no es válida."""
        if sorted(traj.joint_names) != sorted(JOINTS):
            raise ValueError(f'articulaciones {list(traj.joint_names)}, se esperaban {JOINTS}')
        if not traj.points:
            raise ValueError('trayectoria sin puntos')
        idx = [list(traj.joint_names).index(j) for j in JOINTS]

        def col(name):
            rows = [getattr(p, name) for p in traj.points]
            return np.array(rows, float)[:, idx] if all(len(r) == 6 for r in rows) else None
        q = col('positions')
        if q is None:
            raise ValueError('cada punto necesita 6 posiciones')
        times = [_sec(p.time_from_start) for p in traj.points]
        JointTrajectoryTracker(times, q, q0=q[0])          # valida tiempos y valores
        return times, q, col('velocities'), col('accelerations')

    def _start(self, traj, goal_tol, path_tol, goal_time):
        """(hilo de la simulación) Reemplaza la trayectoria en curso, como el controlador real."""
        times, q, qd, qdd = self._arrays(traj)
        t0 = _sec(traj.header.stamp) or self.sim.time
        # con fecha pasada se retoma en el punto que corresponda; con fecha futura se mantiene la posición
        tr = ActiveTrajectory(JointTrajectoryTracker(times, q, qd, qdd, q0=self.q_cmd, qd0=self.qd_cmd),
                              t0, goal_tol, path_tol, goal_time)
        if self.active is not None:
            self.active.finish(FJT.INVALID_GOAL, 'reemplazada por otra trayectoria')
        self.active = tr
        return tr

    def _on_topic(self, msg):
        try:
            if not msg.points:                             # mensaje vacío = detenerse
                self._call(self._hold)
                return
            self._call(lambda: self._start(msg, np.full(6, np.inf), np.full(6, np.inf), np.inf))
        except (ValueError, TimeoutError) as e:
            self.get_logger().error(f'joint_trajectory: {e}')

    def _on_goal(self, goal):
        try:
            self._arrays(goal.trajectory)
        except ValueError as e:
            self.get_logger().error(f'trayectoria rechazada: {e}')
            return GoalResponse.REJECT
        return GoalResponse.ACCEPT

    @staticmethod
    def _tolerances(items, default):
        """Tolerancias de posición del goal: 0 = la del controlador, negativa = sin límite."""
        out = np.full(6, default)
        for t in items:
            if t.name in JOINTS and t.position != 0.0:
                out[JOINTS.index(t.name)] = t.position if t.position > 0 else np.inf
        return out

    def _execute(self, gh):
        g = gh.request
        gt = _sec(g.goal_time_tolerance)
        res = FJT()
        try:
            tr = self._call(lambda: self._start(
                g.trajectory, self._tolerances(g.goal_tolerance, GOAL_TOL),
                self._tolerances(g.path_tolerance, PATH_TOL), gt if gt > 0 else (np.inf if gt < 0 else GOAL_TIME)))
        except TimeoutError as e:
            res.error_code, res.error_string = FJT.INVALID_GOAL, str(e)
            gh.abort()
            return res
        while not tr.done.wait(0.1):
            if not rclpy.ok():
                break
            if gh.is_cancel_requested:
                self._call(lambda: self._hold(tr))
            elif tr.feedback is not None:
                gh.publish_feedback(self._feedback(*tr.feedback))
        res.error_code, res.error_string = tr.code, tr.text
        if tr.cancelled:
            gh.canceled()
        elif tr.code == FJT.SUCCESSFUL:
            gh.succeed()
        else:
            self.get_logger().warn(f'trayectoria abortada: {tr.text}')
            gh.abort()
        return res

    def _feedback(self, stamp, qr, q, qd):
        f = FollowJointTrajectory.Feedback()
        f.header.stamp = stamp
        f.joint_names = JOINTS
        f.desired.positions, f.actual.positions = qr.tolist(), q.tolist()
        f.actual.velocities, f.error.positions = qd.tolist(), (qr - q).tolist()
        return f

    def _hold(self, tr=None):
        """(hilo de la simulación) Cancela la trayectoria (tr, o la que haya) y mantiene la posición."""
        if self.active is not None and (tr is None or tr is self.active):
            self.active.finish(FJT.SUCCESSFUL, 'cancelada', cancelled=True)
            self.active, self.qd_cmd = None, np.zeros(6)

    def _on_set_vacuum(self, req, res):
        def job():
            if not req.on:
                name = self.sim.suction_off()
                return f'soltada {name}' if name else 'vacío apagado (sin pieza)'
            if self.sim.held:
                return f'ya sostiene {self.sim.held}'
            name = self.sim.suction_on(float(self.P('xy_tol')), float(self.P('z_tol')))
            # como el robot real: el vacío se enciende igual, solo que no agarra nada
            return (f'agarrada {name}' if name else
                    f'vacío encendido sin pieza en contacto (punta {np.round(self.sim.tcp(), 4)})')
        try:
            res.ret, res.message = 0, self._call(job)
        except Exception as e:  # noqa: BLE001
            res.ret, res.message = 1, repr(e)
        self.get_logger().info(res.message)
        return res

    def _on_get_vacuum(self, _req, res):
        held = self.sim.held
        res.ret, res.data, res.message = 0, int(held is not None), held or ''
        return res

    # ------------------------------------------------------------ lazo de simulación (hilo principal)
    def stamp(self):
        ns = int(round(self.sim.time * 1e9))
        return TimeMsg(sec=ns // 10 ** 9, nanosec=ns % 10 ** 9)

    def _advance(self):
        """Referencia para el paso siguiente. Va un paso adelante con su velocidad: el PD la alcanza sin atraso."""
        tr = self.active
        if tr is not None:
            t = self.sim.time + self.sim.dt - tr.t0
            if t >= 0:
                self.q_cmd, self.qd_cmd = tr.tracker.sample(t)
        self.sim.command(self.q_cmd, self.qd_cmd)
        self.sim.step()

    def _check(self, q, qd, stamp):
        """Tolerancias y fin de la trayectoria, con las mismas reglas que joint_trajectory_controller."""
        tr = self.active
        if tr is None:
            return
        t = self.sim.time - tr.t0
        err = np.abs(self.q_cmd - q)
        tr.feedback = (stamp, self.q_cmd.copy(), q, qd)
        if t < tr.tracker.duration - 1e-9:
            if t >= 0 and np.any(err > tr.path_tol):
                j = int(np.argmax(err - tr.path_tol))
                self._abort(tr, q, FJT.PATH_TOLERANCE_VIOLATED, f'{JOINTS[j]} a {err[j]:.3f} rad de la trayectoria')
        elif np.all(err <= tr.goal_tol):
            # por redondeo, la última referencia puede ser de un instante antes del final y tener velocidad
            self.active, self.q_cmd, self.qd_cmd = None, tr.tracker.goal.copy(), np.zeros(6)
            tr.finish(FJT.SUCCESSFUL, 'Goal successfully reached!')
        elif t > tr.tracker.duration + tr.goal_time:
            j = int(np.argmax(err - tr.goal_tol))
            self._abort(tr, q, FJT.GOAL_TOLERANCE_VIOLATED,
                        f'{JOINTS[j]} a {err[j]:.3f} rad del objetivo tras {tr.goal_time:.1f} s')

    def _abort(self, tr, q, code, text):
        self.active, self.q_cmd, self.qd_cmd = None, q.copy(), np.zeros(6)
        tr.finish(code, text)

    def _publish_joints(self, q, qd, eff, stamp):
        m = JointState(name=JOINTS, position=q.tolist(), velocity=qd.tolist(), effort=eff.tolist())
        m.header.stamp = stamp
        for p in self.pub_js:
            p.publish(m)
        if self.pub_state.get_subscription_count():
            s = JointTrajectoryControllerState(joint_names=JOINTS)
            s.header.stamp = stamp
            s.reference.positions, s.reference.velocities = self.q_cmd.tolist(), self.qd_cmd.tolist()
            s.feedback.positions, s.feedback.velocities = q.tolist(), qd.tolist()
            s.error.positions, s.error.velocities = (self.q_cmd - q).tolist(), (self.qd_cmd - qd).tolist()
            s.output.positions = self.q_cmd.tolist()
            self.pub_state.publish(s)

    def _publish_poses(self, stamp):
        for n, pub in self.pub_pose.items():
            m = PoseStamped()
            m.header.stamp, m.header.frame_id = stamp, 'world'
            fill_ros_pose(m.pose, self.sim.piece_T(n))
            pub.publish(m)

    def _image(self, img, encoding, stamp):
        m = Image(height=img.shape[0], width=img.shape[1], encoding=encoding, step=img.strides[0])
        m.header.stamp, m.header.frame_id = stamp, self.optical_frame
        # array.array: con bytes, rclpy valida elemento por elemento (~100 ms por imagen)
        m.data = array.array('B', img.tobytes())
        return m

    def _publish_camera(self, stamp):
        info = CameraInfo(width=self.res[0], height=self.res[1], distortion_model='plumb_bob', d=[0.0] * 5)
        info.header.stamp, info.header.frame_id = stamp, self.optical_frame
        K = self.K
        info.k, info.r = K.ravel().tolist(), np.eye(3).ravel().tolist()
        info.p = np.c_[K, np.zeros(3)].ravel().tolist()
        self.pub_info.publish(info)
        depth = self.pub_dimg.get_subscription_count() > 0
        stereo = self.P('camera_model') == 'zed2i' and self.P('stereo_depth')
        if depth and stereo:                               # cuesta ~0.2 s por imagen: 2 por segundo bastan
            depth = self.sim.time - getattr(self, 't_depth', -1.0) >= 0.5
        if not depth and not self.pub_img.get_subscription_count():
            return
        rgb, dep = self.sim.render('rgb', self.sim.T_eef() @ self.X, rgb=True, depth=depth)
        if self.noise is not None:
            i, j = self.rng.integers(0, 64, 2)
            rgb = np.clip(rgb.astype(np.int16) + self.noise[i:i + rgb.shape[0], j:j + rgb.shape[1]],
                          0, 255).astype(np.uint8)
        self.pub_img.publish(self._image(np.ascontiguousarray(rgb), 'rgb8', stamp))
        if depth:
            self.t_depth = self.sim.time
            if stereo:
                dep = cube_depth.stereo_like(dep, self.K, self.rng)
            self.pub_dimg.publish(self._image(np.ascontiguousarray(dep, np.float32), '32FC1', stamp))

    def _publish_cloud(self, stamp):
        if not self.pub_cloud.get_subscription_count():
            return
        rgb, dep = self.sim.render('depth', self.sim.T_eef() @ self.X, rgb=True, depth=True)
        xyz = genesis_scene.depth_to_cloud(dep, self.K_depth, float(self.P('cloud_min_range')),
                                           float(self.P('cloud_max_range')))
        c = rgb.astype(np.uint32)
        packed = ((c[..., 0] << 16) | (c[..., 1] << 8) | c[..., 2]).view(np.float32)
        data = np.dstack([xyz, packed]).astype(np.float32)
        m = PointCloud2(height=dep.shape[0], width=dep.shape[1], point_step=16, row_step=16 * dep.shape[1],
                        is_dense=False)
        m.header.stamp, m.header.frame_id = stamp, self.optical_frame
        m.fields = [PointField(name=n, offset=4 * i, datatype=PointField.FLOAT32, count=1)
                    for i, n in enumerate(('x', 'y', 'z', 'rgb'))]
        m.data = array.array('B', data.tobytes())
        self.pub_cloud.publish(m)

    def run(self):
        P = self.P
        rtf = float(P('real_time_factor'))
        due = {f: 0.0 for f in (self._publish_poses, self._publish_camera, self._publish_cloud)}
        period = dict(zip(due, (1 / 30.0, 1.0 / float(P('camera_rate')), 1.0 / float(P('depth_rate')))))
        self._advance()                                    # compila los kernels antes de anunciar que está lista
        self.get_logger().info(f'simulación Genesis lista: piezas {list(self.sim.pieces)}')
        wall = report = time.perf_counter()
        report_sim = self.sim.time
        while rclpy.ok():
            while True:
                try:
                    self.jobs.get_nowait()()
                except queue.Empty:
                    break
            self._advance()
            stamp, t = self.stamp(), self.sim.time
            self.pub_clock.publish(Clock(clock=stamp))
            q, qd, eff = self.sim.joints()
            self._publish_joints(q, qd, eff, stamp)
            self._check(q, qd, stamp)
            for f in due:
                if t + 1e-9 >= due[f]:
                    due[f] = max(due[f] + period[f], t)
                    f(stamp)
            now = time.perf_counter()
            if rtf > 0:
                wall += self.sim.dt / rtf
                if wall > now:
                    time.sleep(wall - now)
                elif now - wall > 0.2:
                    wall = now                             # no intenta recuperar atrasos largos
            if now - report > 10.0:
                ratio = (t - report_sim) / (now - report)
                if rtf > 0 and ratio < 0.8 * rtf:
                    self.get_logger().warn(f'la simulación va a {ratio:.2f}x tiempo real')
                report, report_sim = now, t


def main(args=None):
    rclpy.init(args=args)
    node = GenesisSimNode()
    ex = MultiThreadedExecutor(num_threads=6)
    ex.add_node(node)

    def spin():
        try:
            ex.spin()
        except ExternalShutdownException:
            pass
    threading.Thread(target=spin, daemon=True).start()
    code = 0
    try:
        node.run()
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    except Exception as e:  # noqa: BLE001
        if 'Viewer closed' in str(e):
            node.get_logger().info('visor cerrado: termina la simulación')
        elif rclpy.ok():                                   # si no, es un publish durante el cierre
            traceback.print_exc()
            code = 1
    rclpy.try_shutdown()
    sys.stdout.flush()
    sys.stderr.flush()
    # sin destructores: Genesis (GPU/OpenGL) y el hilo de rclpy pueden bloquearse entre sí al cerrar
    os._exit(code)


if __name__ == '__main__':
    main()
