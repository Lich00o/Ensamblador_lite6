#!/usr/bin/env python3
"""Lleva el brazo a una vista del barrido del ejecutor (la 1.ª por defecto) con la ZED 2i. Sin --go solo planifica.

Usa el planificador de assembly_executor (mismas vistas y holguras) y el SDK en modo 0: no correrlo con el bringup de ROS
activo. Traslado articular lento, revisado antes: holgura cámara-brazo, distancia entre todas las piezas (autochoque.py) y
altura de la herramienta sobre la mesa.
Lo lanza docker/start_politica_sombra.sh ir [--vista N] [--go]
"""
import argparse
import threading
import time
from types import SimpleNamespace

import numpy as np
from xarm.wrapper import XArmAPI

import autochoque
from lite6_handeye import genesis_scene as G, pick_place as pp, sim_camera, zed_camera
from lite6_handeye.assembly_executor_node import AssemblyExecutorNode as Ex
from lite6_handeye.self_collision import SelfCollision
from lite6_handeye.transforms import inv_T

P = dict(survey_view_m=0.385, wide_view_m=0.30, scan_edge_m=0.03, depth_topic='zed', stereo_baseline_m=0.12,
         view_yaw_offsets_deg=[0.0, -90.0, 180.0, 90.0], camera_clearance_m=0.015, path_clearance_m=0.008)
MIN_TOOL_Z = 0.08                                   # más alto que dos cubos apilados


def planner(cam):
    box = dict(box_center=list(sim_camera.ZED_BOX_CENTER), box_size=list(sim_camera.ZED_BOX_SIZE))
    pp.CAMERA_BOX = (box['box_center'], box['box_size'])
    urdf = G.robot_description(cam.X @ inv_T(sim_camera.T_LINK_OPTICAL), zed=True)
    e = SimpleNamespace(P=P.get, X=cam.X, table_z=0.0, size=0.030, r_lim=[0.15, 0.42], deg_lim=[-90.0, 90.0],
                        Q_SEED=Ex.Q_SEED, Q_HOME_XY=np.array([0.28, 0.0]), log=lambda s: print(s, flush=True),
                        info=SimpleNamespace(width=zed_camera.W, height=zed_camera.H), scan_lock=threading.Lock(),
                        sc=SelfCollision.from_urdf(urdf, spacing=0.006, **box), links=autochoque.links(cam))
    e.view_q = lambda xy, hs: Ex.view_q(e, xy, hs)
    e.q_view, _ = e.view_q(e.Q_HOME_XY, [P['wide_view_m']])
    Ex._plan_scan(e, cam.K, cam.D)
    return e


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter,
                                 allow_abbrev=False)     # el .sh busca --go tal cual
    ap.add_argument('--vista', type=int, default=1)
    ap.add_argument('--vel', type=float, default=10.0, help='grados/s (máx. 20)')
    ap.add_argument('--ip', default='192.168.1.153')
    ap.add_argument('--go', action='store_true')
    a = ap.parse_args()
    e = planner(zed_camera.load())
    for i, (c, q, h, poly) in enumerate(e.scan_views, 1):
        print(f'vista {i}: sobre ({1000 * c[0]:.0f}, {1000 * c[1]:.0f}) mm a {1000 * h:.0f} mm, q {np.round(np.degrees(q), 1).tolist()}, '
              f'holgura {1000 * e.sc.clearance(q)[0]:.0f} mm, ve {np.round(1000 * poly).astype(int).tolist()}')
    if not 1 <= a.vista <= len(e.scan_views):
        raise SystemExit('esa vista no existe')
    goal = e.scan_views[a.vista - 1][1]
    arm = XArmAPI(a.ip, is_radian=True)
    try:
        time.sleep(0.5)
        code, q = arm.get_servo_angle(is_radian=True)
        print(f'robot: modo {arm.mode}, estado {arm.state}, error {arm.error_code}, aviso {arm.warn_code}')
        if code or arm.error_code:
            raise SystemExit('ALTO: robot con error o sin lectura')
        q0 = np.array(q[:6])

        def margin(route):
            legs = list(zip(route, route[1:]))
            return (min(e.sc.path_clearance(u, v)[0] for u, v in legs),
                    min(pp.min_tool_height(u, v, 0.071, samples=80) for u, v in legs),
                    min((e.links.path_margin(u, v, np.radians(2)) for u, v in legs), key=lambda k: k[0]))
        ok = lambda m: m[0] >= P['path_clearance_m'] and m[1] >= MIN_TOOL_Z and m[2][0] >= 0        # noqa: E731
        routes = [[q0, goal]] + ([[q0, e.q_view, goal]] if e.q_view is not None else [])
        found = next(((r, m) for r in routes for m in [margin(r)] if ok(m)), None)
        for r in routes:
            m = margin(r)
            print(f'ruta de {len(r) - 1} tramo(s): holgura cámara-brazo {1000 * m[0]:.0f} mm, herramienta a {1000 * m[1]:.0f} mm de la mesa, '
                  f'piezas {1000 * m[2][0]:.0f} mm sobre el mínimo {m[2][1]}')
        if found is None:
            raise SystemExit('ALTO: ninguna ruta tiene margen')
        route = found[0]
        print('ruta elegida:', [np.round(np.degrees(v), 1).tolist() for v in route])
        if not a.go:
            print('solo plan: no se movió')
            return
        arm.motion_enable(True)
        arm.set_mode(0)
        arm.set_state(0)
        time.sleep(1)
        for u, v in zip(route, route[1:]):
            autochoque.anotar(u)
            r = arm.set_servo_angle(angle=[float(t) for t in v], speed=np.radians(min(a.vel, 20.0)), mvacc=np.radians(50),
                                    is_radian=True, wait=True, timeout=90)
            if r or arm.error_code:
                raise SystemExit(f'ALTO: el movimiento devolvió {r}, error {arm.error_code}')
        q = np.array(arm.get_servo_angle(is_radian=True)[1][:6])
        print(f'llegó: {np.round(np.degrees(q), 1).tolist()}, error máx {np.degrees(np.abs(q - goal).max()):.2f}°')
    finally:
        arm.disconnect()


if __name__ == '__main__':
    main()
