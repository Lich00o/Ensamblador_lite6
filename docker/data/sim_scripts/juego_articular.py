#!/usr/bin/env python3
"""Juego de cada articulación visto por la ZED 2i sobre el ChArUco (calib_estereo.py da las rutas y las fotos).

  juego plan             desde donde está el brazo (no mueve) -> juego_plan.json; validarlo con choque_genesis.py
  juego tomar --go       por articulación, 3 veces: -5°, vuelve y foto, +5°, vuelve y foto (MUEVE) -> juego.npz
                         para cortar entre dos movimientos: crear el archivo PARAR en la carpeta de salida
  juego empuje --seg 180 graba la imagen con el brazo quieto mientras se empuja a mano (no mueve) -> empuje.npz
  juego resolver         diferencia de la imagen según el lado de llegada, en píxeles y grados
Lo lanza docker/start_politica_sombra.sh juego ...
"""
import argparse
import json
import os
import time

import numpy as np

import autochoque
import calib_estereo as ce
from lite6_handeye import pick_place as pp, zed_camera
from lite6_handeye.charuco import BoardConfig, CharucoPoseEstimator
from lite6_handeye.transforms import inv_T

PLAN, DATA = '/salida/juego_plan.json', '/salida/juego.npz'
STEP, REPS = np.radians(5), 3


def plan():
    import ir_barrido as ib
    ib.Ex._plan_scan = lambda *_: None
    cam = zed_camera.load()
    e, arm = ib.planner(cam), ce.connect()
    L = e.links
    q0 = ce.read_q(arm)
    arm.disconnect()
    poses, tag = [], []                      # tag: articulación, lado de llegada (0 si no hay foto), repetición
    for j in range(6):
        d = STEP * np.eye(6)[j]
        for r in range(REPS):
            for s in (-1, 1):
                poses += [q0 + s * d, q0]
                tag += [(j, 0, r), (j, s, r)]
    ends = [q0 + s * STEP * np.eye(6)[j] for j in range(6) for s in (-1, 1)]
    bad = [np.degrees(g).round(1).tolist() for g in ends if (g < ce.J_LO).any() or (g > ce.J_HI).any() or not pp.within_limits(g)]
    h = min(pp.min_tool_height(q0, g, ce.TCP, samples=60) for g in ends)
    c = min(e.sc.path_clearance(q0, g)[0] for g in ends)
    m = min((L.path_margin(q0, g, np.radians(0.5)) for g in ends), key=lambda v: v[0])
    print(f'centro {np.degrees(q0).round(1).tolist()}°; herramienta a no menos de {1000 * h:.0f} mm, cámara-brazo {1000 * c:.0f} mm, '
          f'piezas no vecinas {1000 * m[0]:.0f} mm sobre el mínimo ({m[1]})')
    if bad or h < ce.LOW or c < ce.CLEAR or m[0] < 0:
        raise SystemExit(f'ALTO: plan descartado (fuera de rango: {bad})')
    with open(PLAN, 'w') as f:
        json.dump({'inicio': q0.tolist(), 'poses': [p.tolist() for p in poses], 'tag': tag}, f)
    print(f'{len(poses)} movimientos, {sum(t[1] != 0 for t in tag)} fotos')


def tomar(go):
    with open(PLAN) as f:
        d = json.load(f)
    est, cams, arm = CharucoPoseEstimator(BoardConfig()), ce.Stereo(), ce.connect()
    if os.path.exists(ce.STOP):
        os.remove(ce.STOP)
    C, K, Q = [], [], []
    try:
        if np.abs(ce.read_q(arm) - d['inicio']).max() > np.radians(0.1):
            raise SystemExit('ALTO: el brazo no está donde empezó el plan: repetir juego plan')
        still = [ce.corners(est, cams.grab(5)) for _ in range(4)]      # ruido con el brazo quieto
        print('esquinas (izq, der):', np.isfinite(still[0][..., 0]).sum(1).tolist(), flush=True)
        if np.isfinite(still[0][..., 0]).sum(1).min() < 12:
            raise SystemExit('ALTO: el tablero se ve poco')
        if not go:
            print('no se movió')
            return
        arm.motion_enable(True)
        arm.set_mode(0)
        arm.set_state(0)
        time.sleep(1)
        t0 = time.time()
        for g, (j, s, r) in zip(d['poses'], d['tag']):
            if os.path.exists(ce.STOP):
                print('PARAR: corte pedido', flush=True)
                break
            autochoque.anotar(ce.read_q(arm))
            c = arm.set_servo_angle(angle=g, speed=np.radians(15), mvacc=np.radians(60), is_radian=True, wait=True, timeout=30)
            if c or arm.error_code:
                raise SystemExit(f'ALTO: movimiento código {c}, error {arm.error_code}')
            if s:
                time.sleep(1.0)
                q = ce.read_q(arm)
                if np.abs(q - g).max() > np.radians(0.1):
                    raise SystemExit('ALTO: el brazo no llegó')
                C.append(ce.corners(est, cams.grab(5)))
                K.append((j, s, r))
                Q.append(q)
                if s > 0 and r == REPS - 1:
                    print(f'J{j + 1} lista, {time.time() - t0:.0f} s', flush=True)
    finally:
        arm.disconnect()
        if C:
            P = [np.array(cams.info[s].p).reshape(3, 4) for s in ('left', 'right')]
            np.savez(DATA, c=np.array(C), k=np.array(K), q=np.array(Q), still=np.array(still), Pl=P[0], Pr=P[1])
            print(f'{len(C)} fotos guardadas')
        cams.close()


def empuje(seg):
    import cv2
    from lite6_handeye.image_conv import image_to_numpy, to_bgr
    est, cams, arm = CharucoPoseEstimator(BoardConfig()), ce.Stereo(), ce.connect()
    T, C, Q = [], [], []
    print('GRABANDO', time.strftime('%H:%M:%S'), flush=True)
    t0 = time.time()
    try:
        while time.time() - t0 < seg:
            for d in cams.im.values():
                d.clear()
            while not cams.im['left'] and time.time() - t0 < seg:
                cams.rclpy.spin_once(cams.node, timeout_sec=0.1)
            if not cams.im['left']:
                break
            k = max(cams.im['left'])
            c, ids = est.detect_corners(cv2.cvtColor(to_bgr(*image_to_numpy(cams.im['left'][k])), cv2.COLOR_BGR2GRAY))
            v = np.full((len(ce.OBJ), 2), np.nan)
            if c is not None:
                v[ids] = c
            T.append(k - t0)
            C.append(v)
            Q.append([*arm.get_servo_angle(is_radian=True)[1][:6], arm.error_code])
    finally:
        arm.disconnect()
        np.savez('/salida/empuje.npz', t=np.array(T), c=np.array(C), q=np.array(Q))
        cams.close()
    print(f'{len(T)} fotos en {seg:.0f} s, error del robot {int(max(q[6] for q in Q))}', flush=True)


def resolver():
    d = np.load(DATA)
    C, K, q0 = d['c'], d['k'], d['q'].mean(0)
    X, W = zed_camera.load().X, ce.board_pose()[0]
    ph = np.c_[ce.OBJ, np.ones(len(ce.OBJ))].T

    def proj(q):
        pc = np.vstack([(inv_T(pp.lite6_fk(q) @ X) @ W @ ph)[:3], np.ones(len(ce.OBJ))])
        return np.array([((P @ pc)[:2] / (P @ pc)[2]).T for P in (d['Pl'], d['Pr'])])
    h = np.radians(0.05)
    J = np.stack([(proj(q0 + h * v) - proj(q0 - h * v)) / 0.1 for v in np.eye(6)], -1)      # px por grado
    rms = lambda v: np.sqrt(np.nanmean((v ** 2).sum(-1)))
    st = d['still']
    print(f'ruido con el brazo quieto {rms(st - np.nanmean(st, 0)):.2f} px; modelo contra foto {rms(proj(q0) - np.nanmean(C, 0)):.1f} px')
    print('art. | diferencia px (cada repetición) | misma dirección px | mm en la ventosa | grados si fuera esa art. (cada rep.) | explicado | ajuste J1..J6 (°)')
    for j in range(6):
        get = lambda s: C[(K[:, 0] == j) & (K[:, 1] == s)]
        a, b = get(-1), get(1)
        if len(a) != REPS or len(b) != REPS:
            print(f'J{j + 1}: incompleta')
            continue
        D = b - a
        m = D.mean(0)
        ok = np.isfinite(m) & np.isfinite(J[..., 0])
        x = J[..., j][ok]
        g = [float(x @ v[ok] / (x @ x)) for v in D]
        t = float(x @ m[ok] / (x @ x))
        ex = 1 - ((m[ok] - t * x) ** 2).sum() / (m[ok] ** 2).sum()
        full = np.linalg.lstsq(J[ok], m[ok], rcond=None)[0]
        tip = lambda q: (pp.lite6_fk(q) @ [0, 0, ce.TCP, 1])[:3]
        mm = 1000 * np.linalg.norm(tip(q0 + np.radians(t) * np.eye(6)[j]) - tip(q0))
        same = rms(np.concatenate([a - a.mean(0), b - b.mean(0)]))
        print(f'J{j + 1} | {rms(m):.2f} {[round(float(rms(v)), 2) for v in D]} | {same:.2f} | {mm:.2f} | {t:+.4f} {np.round(g, 4).tolist()} | {100 * ex:.0f}% | {full.round(3).tolist()}')
    c = np.array([np.nanmean(v[0], 0) for v in C])
    print('deriva del centro de imagen, primera a última foto (px):', (c[-2:].mean(0) - c[:2].mean(0)).round(2).tolist())


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter,
                                 allow_abbrev=False)     # el .sh busca --go tal cual
    ap.add_argument('cmd', choices=['plan', 'tomar', 'empuje', 'resolver'])
    ap.add_argument('--seg', type=float, default=180)
    ap.add_argument('--go', action='store_true')
    a = ap.parse_args()
    {'plan': plan, 'tomar': lambda: tomar(a.go), 'empuje': lambda: empuje(a.seg), 'resolver': resolver}[a.cmd]()


if __name__ == '__main__':
    main()
