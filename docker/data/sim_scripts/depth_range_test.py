#!/usr/bin/env python3
"""Mide el rango mínimo real de la profundidad de la Astra Pro Plus moviendo el Lite 6 (robot real).

Dentro de lite6_gpu (dominio 42, driver de profundidad corriendo en lite6_depth):
    python3 depth_range_test.py [--dists 0.45,0.55,0.65] [--joint-vel 0.2]

Poses probadas, todas mirando el centro de la zona `recogida`:
  1. Cenital a la mayor altura alcanzable (subiendo desde la vista de recogida de a 2.5 cm).
  2. Oblicuas (`pose_sampler.observation_viewpoints`) a las distancias pedidas.
Cada pose se valida antes de moverse: IK, límites articulares, colisión (MoveIt /check_state_validity)
en 20 puntos del trayecto articular y altura mínima de la herramienta. Al final vuelve a la pose inicial.
"""
import argparse
import time

import numpy as np
import rclpy
import yaml
from builtin_interfaces.msg import Duration
from control_msgs.action import FollowJointTrajectory
from moveit_msgs.srv import GetStateValidity
from rclpy.action import ActionClient
from sensor_msgs.msg import Image, JointState
from trajectory_msgs.msg import JointTrajectoryPoint

from lite6_handeye import calib_io
from lite6_handeye import pick_place as pp
from lite6_handeye import pose_sampler as ps

J = [f'joint{i}' for i in range(1, 7)]
D = '/home/ubuntu/.ros/lite6_handeye/'
TCP = 0.071


class Probe:
    def __init__(self, depth_topic):
        self.n = rclpy.create_node('depth_range_test')
        self.q = None
        self.depth = []
        self.n.create_subscription(JointState, '/ufactory/joint_states', self._js, 10)
        self.n.create_subscription(Image, depth_topic, self._d, 5)
        self.ac = ActionClient(self.n, FollowJointTrajectory, '/lite6_traj_controller/follow_joint_trajectory')
        self.valid = self.n.create_client(GetStateValidity, '/check_state_validity')

    def _js(self, m):
        p = dict(zip(m.name, m.position))
        if all(j in p for j in J):
            self.q = np.array([p[j] for j in J])

    def _d(self, m):
        a = np.frombuffer(m.data, np.uint16).reshape(m.height, m.width).astype(float) / 1000.0
        self.depth.append(a)

    def spin(self, t):
        end = time.time() + t
        while time.time() < end:
            rclpy.spin_once(self.n, timeout_sec=0.05)

    def wait(self, fut, t=20.0):
        end = time.time() + t
        while not fut.done() and time.time() < end:
            rclpy.spin_once(self.n, timeout_sec=0.05)
        if not fut.done():
            raise RuntimeError('timeout')
        return fut.result()

    def collision_free(self, q):
        r = GetStateValidity.Request()
        r.group_name = 'lite6'
        r.robot_state.joint_state.name = J
        r.robot_state.joint_state.position = [float(x) for x in q]
        return self.wait(self.valid.call_async(r), 5.0).valid

    def path_ok(self, q0, q1, floor):
        if pp.min_tool_height(q0, q1, TCP, samples=60) < floor:
            return False, 'herramienta bajo el mínimo'
        for s in np.linspace(0, 1, 20):
            if not self.collision_free(q0 + s * (q1 - q0)):
                return False, f'colisión en s={s:.2f}'
        return True, ''

    def move(self, q1, vel):
        q0 = self.q.copy()
        t = max(2.5, float(np.max(np.abs(q1 - q0))) / vel)
        g = FollowJointTrajectory.Goal()
        g.trajectory.joint_names = J
        pt = JointTrajectoryPoint(positions=[float(x) for x in q1])
        pt.time_from_start = Duration(sec=int(t), nanosec=int((t % 1) * 1e9))
        g.trajectory.points.append(pt)
        gh = self.wait(self.ac.send_goal_async(g), 10.0)
        if not gh.accepted:
            raise RuntimeError('trayectoria rechazada')
        r = self.wait(gh.get_result_async(), t + 15.0)
        if r.result.error_code != 0:
            raise RuntimeError(f'movimiento falló: {r.result.error_string}')

    def measure(self, target_dist):
        self.spin(1.5)
        self.depth = []
        self.spin(1.5)
        if not self.depth:
            return 'sin cuadros de profundidad'
        d = np.stack(self.depth[-8:])
        ok = d > 0
        h, w = d.shape[1:]
        c = d[:, h // 2 - 30:h // 2 + 30, w // 2 - 30:w // 2 + 30]
        cv = c[c > 0]
        med = f'{np.median(cv):.3f} m' if cv.size else '-'
        std = np.nanstd(np.where(c > 0, c, np.nan), axis=0)
        return (f'válidos {100 * ok.mean():5.1f} % | centro {100 * cv.size / c.size:5.1f} % mediana {med} '
                f'(esperado ~{target_dist:.2f}) | ruido temporal {1000 * np.nanmean(std) if cv.size else float("nan"):.1f} mm')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--dists', default='0.50,0.58,0.65')
    ap.add_argument('--joint-vel', type=float, default=0.2)
    ap.add_argument('--depth-topic', default='/astra_depth/depth/image_raw')
    ap.add_argument('--plan-only', action='store_true', help='solo calcula y valida el plan, no mueve')
    a = ap.parse_args()
    rclpy.init()
    p = Probe(a.depth_topic)
    t0 = time.time()
    while p.q is None and time.time() - t0 < 5:
        p.spin(0.1)
    if p.q is None:
        raise SystemExit('sin /ufactory/joint_states')
    if not p.ac.wait_for_server(timeout_sec=5) or not p.valid.wait_for_service(timeout_sec=5):
        raise SystemExit('sin controlador de trayectoria o sin /check_state_validity')

    z = yaml.safe_load(open(D + 'zonas.yaml'))['recogida']
    zc = np.array(z['centro_mm']) / 1000.0
    q_obs = np.array(z['observacion']['q_rad'])
    h_obs = float(z['observacion']['altura_m'])
    X = calib_io.tf_dict_to_T(calib_io.load_result(D + 'lite6_zed_calib.yaml')['eef_to_optical'])
    q_home = p.q.copy()
    floor = 0.10
    plan = []

    def reachable(q):
        return pp.within_limits(q) and p.collision_free(q) and p.path_ok(q_home, q, floor)[0]

    # 1. Cenital lo más alto posible (trayecto libre desde la pose inicial)
    best = None
    for h in np.arange(h_obs, 0.70, 0.025):
        T = pp.lite6_fk(q_obs)
        T[2, 3] += h - h_obs
        q, ok = pp.lite6_ik_6dof(T, q_obs)
        if ok and reachable(q):
            best = (h, q)
    if best:
        plan.append((f'cenital a {best[0]:.3f} m', best[0], best[1]))

    # 2. Oblicuas: la primera vista (más cenital) con IK y trayecto libre desde la pose inicial
    target = np.array([zc[0], zc[1], 0.015])
    for dist in [float(x) for x in a.dists.split(',')]:
        found = None
        for i, (T_eef, T_cam) in enumerate(ps.observation_viewpoints(target, X, dist_range=(dist, dist), n_dist=1,
                                                                     elev_range_deg=(40.0, 85.0))):
            if i > 400:
                break
            q, ok = pp.lite6_ik_6dof(T_eef, q_home)
            if ok and reachable(q):
                elev = np.degrees(np.arcsin((T_cam[2, 3] - target[2]) / dist))
                found = (f'oblicua a {dist:.2f} m, elevación {elev:.0f}°', dist, q)
                break
        plan.append(found or (f'oblicua a {dist:.2f} m: sin pose con trayecto libre', dist, None))

    print('Plan:')
    for name, _, q in plan:
        print(f'  - {name}' + ('' if q is not None else ' (se omite)'))
    if a.plan_only:
        rclpy.shutdown()
        return
    try:
        for name, dist, q in plan:
            if q is None:
                continue
            ok, why = p.path_ok(p.q, q, floor)
            if not ok:
                print(f'{name}: trayecto rechazado ({why})')
                continue
            p.move(q, a.joint_vel)
            print(f'{name}: {p.measure(dist)}', flush=True)
            p.move(q_home, a.joint_vel)          # siempre vuelve antes de la siguiente vista
    finally:
        ok, why = p.path_ok(p.q, q_home, floor)
        if ok:
            p.move(q_home, a.joint_vel)
            print('vuelta a la pose inicial')
        else:
            print(f'NO vuelvo a la pose inicial automáticamente: {why}')
    rclpy.shutdown()


if __name__ == '__main__':
    main()
