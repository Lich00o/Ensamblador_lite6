#!/usr/bin/env python3
"""A dónde llega de verdad la ventosa: la cámara ubica esquinas del ChArUco y la punta se detiene encima, sin tocar.

  contacto medir                     ubica el tablero desde donde está el brazo (no mueve) -> contacto.png, esquinas 1-5
  contacto ir N [--giro 90] --go    lleva la punta sobre la esquina N, a --alto mm de la mesa (MUEVE). Sin --go, el plan
  contacto corregir N DX DY --go     corre la punta DX, DY mm en la base desde donde está, a la misma altura (MUEVE)
  contacto subir --go                sube recto hasta 60 mm (MUEVE)
  contacto error N A B [--giro 90]  anota cuánto se pasó la punta, en mm, por el eje A (rojo) y el B (azul)
  contacto ajuste                    con lo anotado: error en la base
Con giro 0 y 90 se separa el error de la cámara (no cambia) del de la ventosa descentrada (gira con la herramienta).
No se usa 180: para llegar ahí la ZED tendría que pasar por dentro del brazo.
Lo lanza docker/start_politica_sombra.sh contacto ...
"""
import argparse
import json
import os
import time

import cv2
import numpy as np
from xarm.wrapper import XArmAPI

import autochoque
import ir_barrido as ib
from lite6_handeye import link_clearance, pick_place as pp, piece_detector as det, zed_camera
from lite6_handeye.charuco import BoardConfig, CharucoPoseEstimator
from politica_sombra import capture

IP, TCP, ABOVE, OUT = '192.168.1.153', 0.071, 0.06, '/salida/contacto.json'


def load():
    if not os.path.exists(OUT):
        raise SystemExit('primero: contacto medir')
    with open(OUT) as f:
        return json.load(f)


def save(d):
    with open(OUT, 'w') as f:
        json.dump(d, f, indent=1)


def medir():
    cam = zed_camera.load()
    frames, K, q = capture(IP, 10)
    T_cam = pp.lite6_fk(q) @ cam.X
    vis = frames[-1][0]
    cv2.imwrite('/salida/contacto.png', vis)
    est = CharucoPoseEstimator(BoardConfig())
    obj = est.obj_corners
    xs, ys = np.unique(np.round(obj[:, 0], 4)), np.unique(np.round(obj[:, 1], 4))
    pick = [(xs[0], ys[0]), (xs[-1], ys[0]), (xs[-1], ys[-1]), (xs[0], ys[-1]), (xs[len(xs) // 2], ys[len(ys) // 2])]
    P, N, R = [], [], []
    for bgr, _ in frames:
        m = est.estimate(cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY), K, np.zeros(5))
        if m is not None:
            T = T_cam @ m.T_cam_board
            P.append([(T @ [x, y, 0, 1])[:3] for x, y in pick] + [T[:3, 0], T[:3, 1]])
            N.append(m.n_corners)
            R.append(m.reproj_rmse_px)
    if len(P) < 5:
        raise SystemExit(f'el ChArUco se ve en {len(P)} de {len(frames)} fotos: ponerlo dentro de la imagen, plano y sin brillos')
    M, sd = np.median(P, 0), np.std(P, 0)
    print(f'{min(N)} esquinas, reproyección {np.median(R):.2f} px, z del tablero {1000 * M[:5, 2].min():+.1f} a '
          f'{1000 * M[:5, 2].max():+.1f} mm, ruido {1000 * sd[:5].max():.2f} mm')
    ax = [(v[:2] / np.linalg.norm(v[:2])).tolist() for v in M[5:]]

    def px(p):
        return tuple(int(t) for t in det.project([p], T_cam, K, np.zeros(5))[0])
    for i, p in enumerate(M[:5], 1):
        print(f'  esquina {i}: base x={1000 * p[0]:.1f} y={1000 * p[1]:.1f} mm')
        cv2.circle(vis, px(p), 12, (0, 200, 0), 4, cv2.LINE_AA)
        cv2.putText(vis, str(i), (px(p)[0] + 16, px(p)[1] - 16), 0, 1.6, (0, 0, 255), 5, cv2.LINE_AA)
    for v, c, n in ((ax[0], (0, 0, 255), 'A'), (ax[1], (255, 0, 0), 'B')):
        e = M[4] + 0.045 * np.array([*v, 0])
        cv2.arrowedLine(vis, px(M[4]), px(e), c, 6, cv2.LINE_AA)
        cv2.putText(vis, n, px(e), 0, 2, c, 6, cv2.LINE_AA)
    cv2.imwrite('/salida/contacto.png', vis)
    save({'esquinas_m': M[:5, :2].tolist(), 'ejes': ax, 'errores': []})


def mover(a):
    d = load()
    ib.Ex._plan_scan = lambda *_: None                 # aquí solo hace falta el modelo de choque, no el barrido
    e = ib.planner(zed_camera.load())
    arm = XArmAPI(IP, is_radian=True)
    time.sleep(0.5)

    def q_now():
        c, q = arm.get_servo_angle(is_radian=True)
        if c or arm.error_code:
            raise SystemExit(f'ALTO: robot código {c}, error {arm.error_code}')
        return np.array(q[:6])

    def piezas(*route):
        m = min((e.links.path_margin(u, v, np.radians(2)) for u, v in zip(route, route[1:])), key=lambda k: k[0])
        if m[0] < 0:
            raise SystemExit(f'ALTO: {m[1][0]} y {m[1][1]} quedarían {-1000 * m[0]:.0f} mm por debajo del mínimo')

    def vertical(z, speed):
        q, p = q_now(), arm.get_position(is_radian=True)[1]
        if np.abs(np.array(p[:3]) - 1000 * pp.lite6_fk(q)[:3, 3]).max() > 2:
            raise SystemExit('ALTO: la posición del controlador no es la de la brida')
        autochoque.anotar(q)
        r = arm.set_position(p[0], p[1], 1000 * (z + TCP), p[3], p[4], p[5], speed=speed, mvacc=100, is_radian=True,
                             wait=True, timeout=60)
        if r or arm.error_code:
            raise SystemExit(f'ALTO: movimiento código {r}, error {arm.error_code}')

    def start():
        arm.motion_enable(True)
        arm.set_mode(0)
        arm.set_state(0)
        time.sleep(1)
    try:
        q0 = q_now()
        T0 = pp.lite6_fk(q0)
        if a.cmd == 'corregir':
            if not 1 <= a.n <= 5 or a.b is None or np.hypot(a.a, a.b) > 5:
                raise SystemExit('uso: contacto corregir N DX DY --go, hasta 5 mm')
            c = 1000 * np.array(d['esquinas_m'][a.n - 1])
            t = 1000 * (T0 @ [0, 0, TCP, 1])[:3]
            if T0[2, 2] > -0.999 or np.hypot(*(t[:2] - c)) > 10 or not 3 <= t[2] <= 30:
                raise SystemExit(f'ALTO: la punta no está sobre la esquina {a.n}: {t.round(1).tolist()}')
            print(f'punta en ({t[0]:.1f}, {t[1]:.1f}, {t[2]:.1f}) mm; correr ({a.a:+.1f}, {a.b:+.1f}) mm')
            Tc = T0.copy()
            Tc[:2, 3] += np.array([a.a, a.b]) / 1000
            qc, ok = pp.lite6_ik_6dof(Tc, q0)
            if not ok:
                raise SystemExit('ALTO: sin IK para la corrección')
            piezas(q0, qc)
            if not a.go:
                return
            p = arm.get_position(is_radian=True)[1]
            if np.abs(np.array(p[:3]) - 1000 * T0[:3, 3]).max() > 2:
                raise SystemExit('ALTO: la posición del controlador no es la de la brida')
            start()
            autochoque.anotar(q0)
            r = arm.set_position(p[0] + a.a, p[1] + a.b, p[2], p[3], p[4], p[5], speed=5, mvacc=50, is_radian=True, wait=True, timeout=20)
            if r or arm.error_code:
                raise SystemExit(f'ALTO: movimiento código {r}, error {arm.error_code}')
            time.sleep(0.5)
            u = 1000 * (pp.lite6_fk(q_now()) @ [0, 0, TCP, 1])[:3]
            print(f'punta en ({u[0]:.1f}, {u[1]:.1f}, {u[2]:.1f}) mm: se corrió ({u[0] - t[0]:+.2f}, {u[1] - t[1]:+.2f}); '
                  f'respecto de la esquina según la cámara ({u[0] - c[0]:+.1f}, {u[1] - c[1]:+.1f})')
            return
        tip_z = float((T0 @ [0, 0, TCP, 1])[2])
        low_now = tip_z < ABOVE - 0.002
        if low_now:                                     # está abajo: primero recto hacia arriba
            if T0[2, 2] > -0.999:
                raise SystemExit('ALTO: punta baja y ventosa inclinada: subir a mano')
            Tu = T0.copy()
            Tu[2, 3] += ABOVE - tip_z
            up0, ok = pp.lite6_ik_6dof(Tu, q0)
            if not ok:
                raise SystemExit('ALTO: sin IK para subir')
        else:
            up0 = q0
        if a.cmd == 'subir':
            if not link_clearance.moves_away([m[0] for m in e.links.path(q0, up0, np.radians(1))]):
                raise SystemExit('ALTO: al subir se acercarían dos piezas del brazo: subir a mano')
            print(f'punta a {1000 * tip_z:.0f} mm' + ('' if low_now else ': ya está arriba'))
            if a.go and low_now:
                start()
                vertical(ABOVE, 25)
            return
        if not 1 <= a.n <= 5 or not 3 <= a.alto <= 30:
            raise SystemExit('esquina de 1 a 5 y alto de 3 a 30 mm')
        x, y = d['esquinas_m'][a.n - 1]
        # giro 0 = J6 cerca de 180 y giro 90 = J6 cerca de 90: las dos posturas con la cámara lejos del brazo
        yaw = float(pp.wrap(np.arctan2(y, x) + np.pi + np.radians(a.giro)))
        try:
            pre = pp.solve([x, y, ABOVE], yaw, up0, TCP)
            low = pp.solve([x, y, a.alto / 1000], yaw, pre, TCP)
        except pp.PlanError as ex:
            raise SystemExit(f'ALTO: {ex}')
        best = (min(e.sc.path_clearance(up0, pre)[0], e.sc.path_clearance(pre, low)[0]), yaw, pre)
        if best[0] < ib.P['path_clearance_m']:
            raise SystemExit(f'ALTO: holgura cámara-brazo de {1000 * best[0]:.0f} mm')
        piezas(q0, up0, pre, low)
        z = pp.min_tool_height(up0, best[2], TCP, samples=80)
        print(f'esquina {a.n}: ({1000 * x:.1f}, {1000 * y:.1f}) mm, giro {a.giro:.0f} (J6 {np.degrees(best[2][5]):.0f}°), holgura cámara-brazo '
              f'{1000 * best[0]:.0f} mm, traslado a {1000 * z:.0f} mm de la mesa, baja a {a.alto:.0f} mm')
        if z < ABOVE - 0.015:
            raise SystemExit('ALTO: el traslado pasaría bajo')
        if not a.go:
            print('solo plan: no se movió')
            return
        start()
        if low_now:
            vertical(ABOVE, 25)
        autochoque.anotar(q_now())
        r = arm.set_servo_angle(angle=[float(v) for v in best[2]], speed=np.radians(12), mvacc=np.radians(50), is_radian=True,
                                wait=True, timeout=60)
        if r or arm.error_code:
            raise SystemExit(f'ALTO: movimiento código {r}, error {arm.error_code}')
        vertical(0.015, 25)
        vertical(a.alto / 1000, 5)
        d.setdefault('yaw', {})[f'{a.n}/{a.giro:.0f}'] = best[1]
        save(d)
        t = 1000 * (pp.lite6_fk(q_now()) @ [0, 0, TCP, 1])[:3]
        print(f'punta en ({t[0]:.1f}, {t[1]:.1f}, {t[2]:.1f}) mm; ordenado ({1000 * x:.1f}, {1000 * y:.1f})')
    finally:
        arm.disconnect()


def ajuste(d):
    if not d['errores']:
        raise SystemExit('no hay errores anotados')
    E = np.array(d['ejes']).T                          # columnas A y B en la base
    rows = [(r, E @ np.array([r['a'], r['b']])) for r in d['errores']]
    for r, b in rows:
        x, y = d['esquinas_m'][r['n'] - 1]
        print(f'esquina {r["n"]} giro {r["giro"]:3.0f}: en ({1000 * x:.0f}, {1000 * y:.0f}) la punta se pasa ({b[0]:+.1f}, {b[1]:+.1f}) mm en la base')
    if len({r['giro'] for r, _ in rows}) == 2:
        # error = cámara + R(yaw) * ventosa, con el yaw que tuvo la herramienta en cada punto
        A, Y = [], []
        for r, b in rows:
            t = d['yaw'][f'{r["n"]}/{r["giro"]:.0f}']
            c, k = np.cos(t), np.sin(t)
            A += [[1, 0, c, -k], [0, 1, k, c]]
            Y += b.tolist()
        A, Y = np.array(A), np.array(Y)
        v = np.linalg.lstsq(A, Y, rcond=None)[0]
        print(f'de la cámara: ({v[0]:+.2f}, {v[1]:+.2f}) mm en la base | de la ventosa descentrada: {np.hypot(v[2], v[3]):.2f} mm, '
              f'({v[2]:+.2f}, {v[3]:+.2f}) en ejes de la herramienta | sobra {np.sqrt(np.mean((A @ v - Y) ** 2)):.2f} mm')
    else:
        m = np.mean([b for _, b in rows], 0)
        print(f'media: ({m[0]:+.2f}, {m[1]:+.2f}) mm. Con un solo giro no se separa cámara de ventosa')


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter,
                                 allow_abbrev=False)     # el .sh busca --go tal cual
    ap.add_argument('cmd', choices=['medir', 'ir', 'corregir', 'subir', 'error', 'ajuste'])
    ap.add_argument('n', type=int, nargs='?', default=0)
    ap.add_argument('a', type=float, nargs='?')
    ap.add_argument('b', type=float, nargs='?')
    ap.add_argument('--giro', type=float, choices=[0.0, 90.0], default=0.0)
    ap.add_argument('--alto', type=float, default=5.0, help='mm sobre la mesa')
    ap.add_argument('--go', action='store_true')
    a = ap.parse_args()
    if a.cmd == 'medir':
        medir()
    elif a.cmd in ('ir', 'corregir', 'subir'):
        mover(a)
    elif a.cmd == 'ajuste':
        ajuste(load())
    else:
        d = load()
        if not 1 <= a.n <= 5 or a.b is None:
            raise SystemExit('uso: contacto error N A B [--giro 90]')
        if f'{a.n}/{a.giro:.0f}' not in d.get('yaw', {}):
            raise SystemExit('la punta todavía no fue a esa esquina con ese giro')
        d['errores'] = [r for r in d['errores'] if (r['n'], r['giro']) != (a.n, a.giro)] + [{'n': a.n, 'giro': a.giro, 'a': a.a, 'b': a.b}]
        save(d)
        ajuste(d)


if __name__ == '__main__':
    main()
