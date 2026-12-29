#!/usr/bin/env python3
"""Calibración mano-ojo de la ZED 2i con las dos lentes y las medidas de contacto (contacto_charuco.py).

  estereo plan           elige las poses y las rutas desde donde está el brazo (no mueve) -> estereo_plan.json
  estereo tomar --vueltas 10 --go    recorre el plan ida y vuelta y guarda las esquinas de cada lente (MUEVE) -> estereo.npz
                         para cortar entre dos poses: crear el archivo PARAR en la carpeta de salida
                         --seg 20: promedia 20 s por pose; J4 se mece sola en ciclos de ~19 s (2026-12-28) y una foto suelta engaña
  estereo retroceder --go            tras un C22: vuelve despacio a la pose de la que salió el último movimiento (retroceso.json) (MUEVE)
  estereo resolver       calcula el montaje; no cambia ningún archivo de calibración -> estereo_calib.json
El ajuste minimiza el error en píxeles de todas las esquinas en las dos lentes, con los intrínsecos de fábrica rectificados.
Lo lanza docker/start_politica_sombra.sh estereo ...
"""
import argparse
import json
import os
import time

import cv2
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

from autochoque import RETRO, anotar, links
from lite6_handeye import link_clearance, pick_place as pp, zed_camera
from lite6_handeye.charuco import BoardConfig, CharucoPoseEstimator
from lite6_handeye.pose_sampler import generate_viewpoints
from lite6_handeye.transforms import inv_T, make_T

IP, TCP, Z = '192.168.1.153', 0.071, '/zed/zed_node/'
STOP = '/salida/PARAR'
PLAN, DATA, TOUCH = '/salida/estereo_plan.json', '/salida/estereo.npz', '/salida/contacto.json'
BASE = 0.12                      # m entre lentes, solo para planificar; el cálculo usa la del camera_info
# articulaciones permitidas (grados): alrededor de las vistas de barrido (J2 -17..20, J3 64..102, J4 0, J5 79..82, J6 101..109),
# que se recorren sin tirar de la manguera ni del cable de la cámara
J_LO, J_HI = np.radians([-60, -30, 30, -30, 25, 60]), np.radians([75, 50, 125, 30, 110, 150])
CLEAR, LOW = 0.012, 0.045        # holgura cámara-brazo y altura mínima de la herramienta (m)
OBJ = CharucoPoseEstimator(BoardConfig()).obj_corners


def read_q(arm):
    c, q = arm.get_servo_angle(is_radian=True)
    if c or arm.error_code:
        raise SystemExit(f'ALTO: robot código {c}, error {arm.error_code}')
    return np.array(q[:6])


def connect():
    from xarm.wrapper import XArmAPI
    arm = XArmAPI(IP, is_radian=True)
    time.sleep(0.5)
    return arm


def board_pose():
    with open(TOUCH) as f:
        d = json.load(f)
    a, b = (np.array([*v, 0.0]) for v in d['ejes'])
    b = b - (b @ a) * a
    b /= np.linalg.norm(b)
    R = np.column_stack([a, b, np.cross(a, b)])
    c = OBJ[:, :2]
    xs, ys = np.unique(c[:, 0].round(4)), np.unique(c[:, 1].round(4))
    o = np.array([xs[len(xs) // 2], ys[len(ys) // 2], 0.0])
    return make_T(R, np.array([*d['esquinas_m'][4], 0.0]) - R @ o), d


def touch_corners():
    c = OBJ[:, :2]
    xs, ys = np.unique(c[:, 0].round(4)), np.unique(c[:, 1].round(4))
    return np.array([(xs[0], ys[0]), (xs[-1], ys[0]), (xs[-1], ys[-1]), (xs[0], ys[-1]), (xs[len(xs) // 2], ys[len(ys) // 2])])


def retroceder(go):
    if not os.path.exists(RETRO):
        raise SystemExit('ALTO: no hay ninguna pose guardada (retroceso.json): mover a mano')
    with open(RETRO) as f:
        d = json.load(f)
    g = np.array(d['pose'])
    L, arm = links(zed_camera.load()), connect()
    try:
        c, q = arm.get_servo_angle(is_radian=True)
        if c not in (0, 1):                             # 1 = lectura buena con un error del robot sin borrar (el C22)
            raise SystemExit(f'ALTO: no se pudieron leer las articulaciones (código {c})')
        q = np.array(q[:6])
        m = [v[0] for v in L.path(q, g, np.radians(1))]
        print(f'pose guardada: {d.get("hora", "sin hora")}, a {np.degrees(np.abs(g - q).max()):.1f}° de aquí')
        print(f'de {np.degrees(q).round(1).tolist()} a {np.degrees(g).round(1).tolist()}; error {arm.error_code}')
        print('margen (mm) en el camino:', [round(1000 * v) for v in m])
        if m[-1] < 0 or not link_clearance.moves_away(m):
            raise SystemExit('ALTO: el camino de vuelta se acerca a un choque')
        if not go:
            print('solo plan: no se movió')
            return
        if arm.error_code not in (0, 22):
            raise SystemExit('ALTO: el robot tiene otro error')
        arm.clean_error()
        arm.motion_enable(True)
        arm.set_mode(0)
        arm.set_state(0)
        time.sleep(1)
        r = arm.set_servo_angle(angle=[float(v) for v in g], speed=np.radians(5), mvacc=np.radians(20), is_radian=True, wait=True, timeout=60)
        if r or arm.error_code:
            raise SystemExit(f'ALTO: movimiento código {r}, error {arm.error_code}')
        print('llegó a', np.degrees(read_q(arm)).round(1).tolist())
    finally:
        arm.disconnect()


def plan(n_max, from_retro):
    import ir_barrido as ib
    ib.Ex._plan_scan = lambda *_: None
    cam = zed_camera.load()
    e = ib.planner(cam)
    L = e.links
    if from_retro:
        with open(RETRO) as f:
            q0 = np.array(json.load(f)['pose'])
    else:
        arm = connect()
        q0 = read_q(arm)
        arm.disconnect()
    W, _ = board_pose()
    if pp.min_tool_height(q0, q0, TCP) < LOW:
        raise SystemExit('ALTO: la herramienta está baja: primero contacto subir --go')
    normal = np.array([0.0, 0.0, 1.0])
    cand = []
    for tilt, dist, n, s in (((0, 8), (0.30, 0.42), 60, 1), ((12, 40), (0.20, 0.30), 300, 2), ((10, 35), (0.28, 0.42), 300, 3)):
        cand += generate_viewpoints(W, BoardConfig().center, normal, cam.X, n, dist, tilt, 180.0, seed=s)
    ph = np.c_[OBJ, np.ones(len(OBJ))].T
    good, near = [], 0
    for T_eef, T_cam in cand:
        seen = []
        for off in (0.0, BASE):
            P = (inv_T(T_cam) @ W @ ph)[:3]
            u, v = cam.K[0, 0] * (P[0] - off) / P[2] + cam.K[0, 2], cam.K[1, 1] * P[1] / P[2] + cam.K[1, 2]
            seen.append(int(((u > 40) & (u < zed_camera.W - 40) & (v > 40) & (v < zed_camera.H - 40)).sum()))
        if seen[0] < 20 or seen[1] < 12:
            continue
        for s6 in (np.radians(105),):
            seed = q0.copy()
            seed[5] = s6
            q, ok = pp.lite6_ik_6dof(T_eef, seed)
            if not ok:
                continue
            q = pp.unwind(q, seed)
            if not pp.within_limits(q) or (q < J_LO).any() or (q > J_HI).any():
                continue
            if pp.min_tool_height(q, q, TCP, samples=1) < LOW or e.sc.clearance(q)[0] < CLEAR + 0.003:
                continue
            if L.margin(q)[0] < 0:
                near += 1
                continue
            good.append((q, T_cam))
            break
    print(f'{len(cand)} vistas propuestas, {len(good)} posibles, {near} descartadas por piezas cercanas', flush=True)
    route, q, left, t0 = [], q0, list(good), time.time()
    axes = []
    while left and len(route) < n_max and time.time() - t0 < 150:
        # la más cercana, premiando orientaciones de cámara que aún no están
        def cost(g):
            new = min([np.linalg.norm(g[1][:3, :3] - R) for R in axes], default=1.0)
            return np.abs(g[0] - q).max() - 1.2 * min(new, 1.0)
        left.sort(key=cost)
        for i, (g, T_cam) in enumerate(left[:12]):
            if pp.min_tool_height(q, g, TCP, samples=60) >= LOW and e.sc.path_clearance(q, g)[0] >= CLEAR \
                    and L.path_margin(q, g)[0] >= 0:
                route.append(g)
                axes.append(T_cam[:3, :3])
                q = g
                left.pop(i)
                break
        else:
            break
    if len(route) < 10:
        raise SystemExit(f'ALTO: solo {len(route)} poses con ruta libre')
    legs = list(zip([q0] + route, route))
    ang = np.degrees([np.abs(b - a).max() for a, b in legs])
    Q = np.degrees(np.array([q0] + route))
    w = min((L.path_margin(a, b, np.radians(2)) for a, b in legs), key=lambda k: k[0])
    print(f'piezas no vecinas: el peor par es {w[1][0]} - {w[1][1]}, con {1000 * w[0]:.0f} mm de sobra sobre el mínimo')
    if w[0] < -0.002:
        raise SystemExit('ALTO: revisada cada 2°, una ruta queda corta')
    tz = np.degrees([np.arccos(np.clip(-(pp.lite6_fk(v) @ cam.X)[2, 2], -1, 1)) for v in route])
    print(f'{len(route)} poses. Holgura cámara-brazo mínima {1000 * min(e.sc.path_clearance(a, b)[0] for a, b in legs):.0f} mm, '
          f'herramienta a no menos de {1000 * min(pp.min_tool_height(a, b, TCP, samples=60) for a, b in legs):.0f} mm de la mesa')
    print(f'articulaciones de {Q.min(0).round().tolist()} a {Q.max(0).round().tolist()}°, inclinación de cámara {tz.min():.0f} a {tz.max():.0f}°, '
          f'giro mayor entre poses {ang.max():.0f}°, unos {np.sum(ang / 15 + 4) / 60:.1f} min')
    with open(PLAN, 'w') as f:
        json.dump({'inicio': q0.tolist(), 'poses': [r.tolist() for r in route]}, f)


class Stereo:
    def __init__(self):
        import rclpy
        from rclpy.qos import qos_profile_sensor_data as qos
        from sensor_msgs.msg import CameraInfo, Image
        self.rclpy = rclpy
        rclpy.init()
        self.node = rclpy.create_node('calib_estereo')
        self.im, self.info = {'left': {}, 'right': {}}, {}
        for s in ('left', 'right'):
            self.node.create_subscription(Image, f'{Z}{s}/color/rect/image', lambda m, s=s: self.im[s].update({self.t(m): m}), qos)
            self.node.create_subscription(CameraInfo, f'{Z}{s}/color/rect/camera_info', lambda m, s=s: self.info.update({s: m}), qos)

    @staticmethod
    def t(m):
        return m.header.stamp.sec + m.header.stamp.nanosec * 1e-9

    def grab(self, n, timeout=15.0):
        """n pares de fotos tomadas después de llamar."""
        from lite6_handeye.image_conv import image_to_numpy, to_bgr
        since, t0 = time.time(), time.time()
        for d in self.im.values():
            d.clear()
        while time.time() - t0 < timeout:
            self.rclpy.spin_once(self.node, timeout_sec=0.1)
            ks = [k for k in sorted(self.im['left'].keys() & self.im['right'].keys()) if k > since + 0.05]
            if len(ks) >= n and len(self.info) == 2:
                return [tuple(to_bgr(*image_to_numpy(self.im[s][k])) for s in ('left', 'right')) for k in ks[:n]]
        raise SystemExit(f'sin pares de fotos (izq {len(self.im["left"])}, der {len(self.im["right"])}, info {list(self.info)}): '
                         '¿el driver publica las dos lentes?')

    def average(self, est, seconds):
        """Media de las esquinas durante un tiempo, la serie (tiempo, lente, xy) de su centro y el último par."""
        S, t, t0, last = [], [], time.time(), None
        while time.time() - t0 < seconds:
            last = self.grab(1)
            S.append(corners(est, last))
            t.append(time.time() - t0)
        S = np.array(S)
        seen = np.isfinite(S[..., 0]).mean(0) > 0.9
        c = np.full(S.shape[1:], np.nan)
        c[seen] = np.nanmean(S[:, seen], 0)
        d = S - c
        return c, np.c_[t, np.array([[np.nanmedian(v[l][seen[l]], 0) if seen[l].any() else [np.nan] * 2 for l in range(2)] for v in d]).reshape(len(t), 4)], last

    def close(self):
        self.node.destroy_node()
        self.rclpy.shutdown()


def corners(est, imgs):
    """(24,2) por lente: mediana de las fotos, NaN donde no se ve."""
    out = np.full((2, len(OBJ), 2), np.nan)
    for s in range(2):
        acc = np.full((len(imgs), len(OBJ), 2), np.nan)
        for i, pair in enumerate(imgs):
            c, ids = est.detect_corners(cv2.cvtColor(pair[s], cv2.COLOR_BGR2GRAY))
            if c is not None:
                acc[i, ids] = c
        seen = np.isfinite(acc[..., 0]).sum(0) >= (len(imgs) + 1) // 2
        if seen.any():
            out[s, seen] = np.nanmedian(acc[:, seen], 0)
    return out


def tomar(go, laps, seconds=0.0):
    with open(PLAN) as f:
        d = json.load(f)
    route = np.array(d['poses'])
    est, cams, arm = CharucoPoseEstimator(BoardConfig()), Stereo(), connect()
    os.makedirs('/salida/estereo', exist_ok=True)
    Q, C, N, serie = [], [], [], {}
    n_poses = len(route)
    order = [(v, k) for v in range(laps) for k in (range(n_poses) if v % 2 == 0 else reversed(range(n_poses)))]
    if os.path.exists(STOP):
        os.remove(STOP)

    def guardar():
        P = [np.array(cams.info[s].p).reshape(3, 4) for s in ('left', 'right')]
        D = [np.array(cams.info[s].d) for s in ('left', 'right')]
        np.savez(DATA, q=np.array(Q), c=np.array(C), k=np.array(N), Pl=P[0], Pr=P[1], Dl=D[0], Dr=D[1], **serie)
    try:
        q = read_q(arm)
        if min(np.abs(q - d['inicio']).max(), np.abs(q - route[0]).max()) > np.radians(1.0):
            raise SystemExit('ALTO: el brazo no está donde empezó el plan: repetir estereo plan')
        print('prueba de fotos:', [int(np.isfinite(c[:, 0]).sum()) for c in corners(est, cams.grab(3))], 'esquinas (izq, der)', flush=True)
        if not go:
            print('no se movió')
            return
        arm.motion_enable(True)
        arm.set_mode(0)
        arm.set_state(0)
        time.sleep(1)
        t0 = time.time()
        for j, (v, k) in enumerate(order):
            if os.path.exists(STOP):
                print('PARAR: corte pedido', flush=True)
                break
            i, g = k + 1, route[k]
            anotar(q)
            r = arm.set_servo_angle(angle=[float(v) for v in g], speed=np.radians(15), mvacc=np.radians(60), is_radian=True,
                                    wait=True, timeout=60)
            if r or arm.error_code:
                raise SystemExit(f'ALTO: movimiento código {r}, error {arm.error_code}')
            time.sleep(1.0)
            q = read_q(arm)
            if np.abs(q - g).max() > np.radians(0.5):
                raise SystemExit('ALTO: el brazo no llegó a la pose')
            if seconds:
                c, sway, last = cams.average(est, seconds)
                serie[f's{v}_{k}'], imgs = sway, last
                print(f'   {len(sway)} fotos, vaivén {np.nanstd(sway[:, 1]):.2f} y {np.nanstd(sway[:, 2]):.2f} px', flush=True)
            else:
                imgs = cams.grab(5)
                c = corners(est, imgs)
            if np.abs(read_q(arm) - q).max() > np.radians(0.02):
                print(f'pose {i}: el brazo se movió durante la foto, descartada', flush=True)
                continue
            n = np.isfinite(c[..., 0]).sum(1)
            print(f'vuelta {v + 1}/{laps} pose {i}: {n[0]} y {n[1]} esquinas, {(time.time() - t0) / 60:.1f} min', flush=True)
            if j == 0 and n.max() < 8:
                raise SystemExit('ALTO: en la primera pose no se ve el tablero')
            if v == 0:
                cv2.imwrite(f'/salida/estereo/{i:02d}.jpg', cv2.resize(np.hstack(imgs[-1]), None, fx=0.4, fy=0.4))
            if n.max() >= 8:
                Q.append(q)
                C.append(c)
                N.append(k)
            if ((j + 1) % n_poses == 0 or seconds) and Q:
                guardar()
    finally:
        arm.disconnect()
        if Q:
            guardar()
            print(f'{len(Q)} paradas guardadas de {len(order)}', flush=True)
        cams.close()


def pack(T):
    return np.r_[Rotation.from_matrix(T[:3, :3]).as_rotvec(), T[:3, 3]]


def unpack(p):
    return make_T(Rotation.from_rotvec(p[:3]).as_matrix(), p[3:6])


def touches():
    """[(q, esquina del tablero, xy real de la esquina respecto de la punta ordenada)] de las medidas a mano."""
    W, d = board_pose()
    E, tc, out = np.array(d['ejes']).T, touch_corners(), []
    seed = np.array([0.0, 0.8, 1.1, 0.0, 0.3, 1.6])
    for r in d['errores']:
        x, y = d['esquinas_m'][r['n'] - 1]
        q = pp.solve([x, y, 0.005], d['yaw'][f'{r["n"]}/{r["giro"]:.0f}'], seed, TCP)
        out.append((q, tc[r['n'] - 1], E @ [r['a'], r['b']] / 1000, r))
    return out


class Problem:
    """x = montaje(6), tablero(6), ceros J2-J5 (4), ventosa xy (2)."""
    PX, ZERO, CUP, TOUCH, PLANE = 0.3, np.radians(0.15), 0.0007, 0.0007, 0.0015      # sigmas

    def __init__(self, d, lenses, zeros, use_touch):
        self.d, self.lenses, self.zeros, self.T = d, lenses, zeros, touches() if use_touch else []
        self.P = [d['Pl'], d['Pr']]
        self.ph = np.c_[OBJ, np.ones(len(OBJ))].T

    def dq(self, x):
        return np.r_[0, x[12:16], 0] if self.zeros else np.zeros(6)

    def pixels(self, x, i):
        """Error en píxeles (lente, esquina, 2)."""
        T = inv_T(pp.lite6_fk(self.d['q'][i] + self.dq(x)) @ unpack(x[:6])) @ unpack(x[6:12])
        pc = np.vstack([(T @ self.ph)[:3], np.ones(len(OBJ))])
        out = []
        for P in self.P:
            h = P @ pc
            out.append((h[:2] / h[2]).T)
        return np.array(out) - self.d['c'][i]

    def tip(self, x, t):
        """Punta menos esquina, en xy de la base (m): lo que se mide a mano."""
        q, bc, _, _ = t
        return (pp.lite6_fk(q + self.dq(x)) @ [x[16], x[17], TCP, 1])[:2] - (unpack(x[6:12]) @ [*bc, 0, 1])[:2]

    def res(self, x, use):
        r = [np.nan_to_num(self.pixels(x, i)[self.lenses]).ravel() / self.PX for i in use]
        r += [x[12:16] / self.ZERO, x[16:18] / self.CUP]
        r += [(self.tip(x, t) - t[2]) / self.TOUCH for t in self.T]
        if self.T:
            r.append((unpack(x[6:12]) @ np.c_[touch_corners(), np.zeros(5), np.ones(5)].T)[2] / self.PLANE)
        return np.concatenate(r)

    def solve(self, X0, W0, use=None):
        use = range(len(self.d['q'])) if use is None else use
        x0 = np.r_[pack(X0), pack(W0), np.zeros(6)]
        return least_squares(self.res, x0, args=(use,), loss='soft_l1', f_scale=3.0, x_scale='jac').x


def resolver():
    d = dict(np.load(DATA))
    if np.abs(np.r_[d['Dl'], d['Dr']]).max() > 1e-9:
        raise SystemExit('las fotos no están rectificadas')
    if 'k' in d:                                       # las vueltas se promedian por pose; la dispersión es la repetibilidad
        ks, q, c, k = np.unique(d['k']), d['q'], d['c'], d['k']
        many = [m for m in ks if (k == m).sum() > 1]
        if many:
            dp = np.concatenate([(c[k == m] - np.nanmedian(c[k == m], 0)).reshape(-1, 2) for m in many])
            dp = np.linalg.norm(dp[np.isfinite(dp[:, 0])], axis=1)
            dj = np.degrees(np.max([np.ptp(q[k == m], axis=0) for m in many], 0))
            print(f'{len(k)} paradas; entre vueltas las esquinas varían {np.sqrt(np.mean(dp ** 2)):.2f} px (p99 {np.percentile(dp, 99):.2f}) '
                  f'y las articulaciones hasta {dj.max():.3f}°')
        d['q'] = np.array([q[k == m].mean(0) for m in ks])
        d['c'] = np.array([np.nanmedian(c[k == m], 0) for m in ks])
    cam = zed_camera.load()
    base = -d['Pr'][0, 3] / d['Pr'][0, 0]
    base = base / 1000 if abs(base) > 1 else base
    print(f'{len(d["q"])} poses | izquierda fx {d["Pl"][0, 0]:.2f} cx {d["Pl"][0, 2]:.2f} cy {d["Pl"][1, 2]:.2f} | derecha fx {d["Pr"][0, 0]:.2f}, '
          f'separación {1000 * base:.2f} mm | intrínsecos en uso fx {cam.K[0, 0]:.2f} cx {cam.K[0, 2]:.2f} cy {cam.K[1, 2]:.2f}')
    if not 0.10 < base < 0.14:
        raise SystemExit('ALTO: separación entre lentes sin sentido')
    W0, _ = board_pose()
    T_all = touches()
    out = {}
    for name, lenses, zeros, tch in (('una lente', [0], False, False), ('dos lentes', [0, 1], False, False),
                                     ('dos lentes + ceros', [0, 1], True, False), ('todo + contacto', [0, 1], True, True)):
        p = Problem(d, lenses, zeros, tch)
        x = p.solve(cam.X, W0)
        e = np.concatenate([p.pixels(x, i)[lenses].reshape(-1, 2) for i in range(len(d['q']))])
        e = np.linalg.norm(e[np.isfinite(e[:, 0])], axis=1)
        # validación: cada grupo de poses se predice sin haberlo usado
        k, cv = 5, []
        for f in range(k):
            xf = p.solve(unpack(x[:6]), unpack(x[6:12]), [i for i in range(len(d['q'])) if i % k != f])
            for i in range(f, len(d['q']), k):
                v = p.pixels(xf, i)[lenses].reshape(-1, 2)
                cv.append(np.linalg.norm(v[np.isfinite(v[:, 0])], axis=1))
        X = unpack(x[:6])
        dt = 1000 * (X[:3, 3] - cam.X[:3, 3])
        da = np.degrees(Rotation.from_matrix(cam.X[:3, :3].T @ X[:3, :3]).as_rotvec())
        print(f'== {name}: {np.sqrt(np.mean(e ** 2)):.2f} px, sin usar {np.sqrt(np.mean(np.concatenate(cv) ** 2)):.2f} px | cambio del montaje '
              f'{dt.round(2).tolist()} mm, {da.round(2).tolist()}°' + (f' | ceros J2-J5 {np.degrees(x[12:16]).round(2).tolist()}°' if zeros else ''))
        z = 1000 * (unpack(x[6:12]) @ np.c_[touch_corners(), np.zeros(5), np.ones(5)].T)[2]
        print(f'   z del tablero {z.round(1).tolist()} mm; ventosa ({1000 * x[16]:+.2f}, {1000 * x[17]:+.2f}) mm')
        for t in T_all:
            m = 1000 * p.tip(x, t)
            print(f'   esquina {t[3]["n"]} giro {t[3]["giro"]:.0f}: la calibración predice que la punta se pasa ({m[0]:+.1f}, {m[1]:+.1f}); mediste ({1000 * t[2][0]:+.1f}, {1000 * t[2][1]:+.1f})')
        out[name] = {'x': x.tolist(), 'eef_to_optical': X.tolist()}
    with open('/salida/estereo_calib.json', 'w') as f:
        json.dump(out, f, indent=1)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter,
                                 allow_abbrev=False)     # el .sh busca --go tal cual
    ap.add_argument('cmd', choices=['plan', 'tomar', 'retroceder', 'resolver'])
    ap.add_argument('--poses', type=int, default=24)
    ap.add_argument('--vueltas', type=int, default=1)
    ap.add_argument('--seg', type=float, default=0.0)
    ap.add_argument('--desde-retroceso', action='store_true')
    ap.add_argument('--go', action='store_true')
    a = ap.parse_args()
    {'plan': lambda: plan(a.poses, a.desde_retroceso), 'tomar': lambda: tomar(a.go, a.vueltas, a.seg), 'retroceder': lambda: retroceder(a.go), 'resolver': resolver}[a.cmd]()


if __name__ == '__main__':
    main()
