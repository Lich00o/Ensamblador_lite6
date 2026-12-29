#!/usr/bin/env python3
"""Agarre de prueba con el robot real: cube_depth encuentra el cubo, se mide otra vez centrado, se toma, se levanta, se
comprueba que ya no está en la mesa y se devuelve a su sitio. Sin --go solo detecta y planifica desde donde está.

Usa el SDK (modo 0): no correrlo con el bringup de ROS activo. La cara LISA del cubo va arriba: en la rugosa no hay vacío.
Se detiene si ve algo que no sea los cubos esperados en la zona (p. ej. una mano), pero solo mira antes de cada bajada.
Lo lanza docker/start_politica_sombra.sh agarre --color rojo [--giro 180] [--go]
Con --giro lo deja girado sobre el mismo punto: si la ventosa no tomó por el centro, el cubo queda corrido, y del
corrimiento sale el descentrado (con 180 grados, el doble). Se descuenta lo que "se movieron" los cubos no tocados.
"""
import argparse
import time

import cv2
import numpy as np
from xarm.wrapper import XArmAPI

import autochoque
import ir_barrido as ib
from lite6_handeye import cube_depth as cd, cube_survey as cs, pick_place as pp, piece_detector as det, zed_camera
from politica_sombra import capture

SIZE, TCP, PRESS, HOVER, LIFT = 0.030, 0.071, 0.002, 0.05, 0.10
IP = '192.168.1.153'


class Alto(Exception):
    pass


def look(cam, tag, n=8):
    """[(cubo, color)] de la zona de trabajo. Alto si hay algo que no parece un cubo."""
    frames, K, q = capture(IP, n)
    T = pp.lite6_fk(q) @ cam.X
    bgr = frames[len(frames) // 2][0]
    d = np.stack([f[1] for f in frames])
    d = np.where(np.isfinite(d) & (d > 0), d, np.nan)
    ok = np.isfinite(d).any(0)
    dep = np.full(ok.shape, np.nan, np.float32)
    dep[ok] = np.nanmedian(d[:, ok], axis=0)
    area = det.zone_mask(bgr.shape, T, K, np.zeros(5), (0.25, 0.0), (0.34, 0.62), 0.0)
    area[:, :int(cd.blind_px(K[0, 0], T[2, 3] - SIZE))] = 0
    found, hues, bad = cd.detect(bgr, dep, T, K, np.zeros(5), SIZE, 0.0, area)
    out = [(f, cs.hue_to_color(h)[0]) for f, h in zip(found, hues)]
    for f, _ in out:
        det.draw_cube_grid(bgr, f, SIZE, T, K, np.zeros(5), 0.0)
    cv2.imwrite(f'/salida/agarre_{tag}.jpg', bgr)
    print(f'{tag}: ' + ('; '.join(f'{c} ({1000 * f["x"]:.1f}, {1000 * f["y"]:.1f}) silueta {f["residual_px"]:.1f} px' for f, c in out)
                        or 'sin cubos') + (f' | no son cubos: {bad}' if bad else ''), flush=True)
    if bad:
        raise Alto('hay algo que no es un cubo en la zona')
    return out


def pick_one(seen, color):
    c = [f for f, name in seen if name == color]
    if len(c) != 1:
        raise Alto(f'se ven {len(c)} cubos de color {color}')
    if c[0]['residual_px'] > 4 or c[0]['layers' if 'layers' in c[0] else 'height'] > (1 if 'layers' in c[0] else 1.3 * SIZE):
        raise Alto('cubo mal medido o apilado')
    return c[0]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter,
                                 allow_abbrev=False)     # el .sh busca --go tal cual
    ap.add_argument('--color', default='rojo')
    ap.add_argument('--giro', type=float, default=0.0, choices=[0.0, 90.0, 180.0])
    ap.add_argument('--go', action='store_true')
    a = ap.parse_args()
    cam = zed_camera.load()
    e = ib.planner(cam)
    arm = XArmAPI(IP, is_radian=True)
    time.sleep(0.5)
    vac = False

    def q_now():
        code, q = arm.get_servo_angle(is_radian=True)
        if code or arm.error_code:
            raise Alto(f'robot: código {code}, error {arm.error_code}')
        return np.array(q[:6])

    def check(q0, q1, what, low=ib.MIN_TOOL_Z):
        c, z = e.sc.path_clearance(q0, q1)[0], pp.min_tool_height(q0, q1, TCP, samples=80)
        m = e.links.path_margin(q0, q1, np.radians(2))
        print(f'  {what}: holgura cámara-brazo {1000 * c:.0f} mm, herramienta a {1000 * z:.0f} mm, '
              f'piezas {1000 * m[0]:.0f} mm sobre el mínimo {m[1]}', flush=True)
        if c < ib.P['path_clearance_m'] or z < low or m[0] < 0:
            raise Alto(f'{what}: sin margen')

    def go(q1, what, low=ib.MIN_TOOL_Z):
        q = q_now()
        check(q, q1, what, low)
        autochoque.anotar(q)
        r = arm.set_servo_angle(angle=[float(v) for v in q1], speed=np.radians(12), mvacc=np.radians(50), is_radian=True,
                                wait=True, timeout=60)
        if r or arm.error_code:
            raise Alto(f'{what}: código {r}, error {arm.error_code}')

    def z_to(tip, speed):
        q, p = q_now(), arm.get_position(is_radian=True)[1]
        if np.abs(np.array(p[:3]) - 1000 * pp.lite6_fk(q)[:3, 3]).max() > 2:
            raise Alto(f'la posición del controlador {np.round(p[:3], 1).tolist()} no es la de la brida (¿TCP configurado?)')
        T = pp.lite6_fk(q)
        T[2, 3] = tip + TCP
        dst, ok = pp.lite6_ik_6dof(T, q)
        m = e.links.path_margin(q, dst)[0] if ok else -np.inf
        if m < 0:
            raise Alto(f'vertical a {1000 * tip:.0f} mm: ' + (f'piezas {-1000 * m:.0f} mm por debajo del mínimo' if ok else 'sin IK'))
        autochoque.anotar(q)
        r = arm.set_position(p[0], p[1], 1000 * (tip + TCP), p[3], p[4], p[5], speed=speed, mvacc=100, is_radian=True,
                             wait=True, timeout=40)
        if r or arm.error_code:
            raise Alto(f'vertical a {1000 * tip:.0f} mm: código {r}, error {arm.error_code}')

    def plan(f, q0):
        """Articulaciones sobre el cubo (LIFT) con el giro de mayor holgura; revisa también abajo."""
        best = None
        for k in range(4):
            yaw = float(pp.wrap(f['yaw'] + k * np.pi / 2))
            try:
                up = pp.unwind(pp.solve([f['x'], f['y'], SIZE + LIFT], yaw, q0, TCP), q0)
                dn = pp.solve([f['x'], f['y'], SIZE - PRESS], yaw, up, TCP)
            except Exception:  # noqa: BLE001  sin IK con este giro
                continue
            if not pp.within_limits(up) or np.abs(dn - up).max() > 1.0:
                continue
            c = min(e.sc.path_clearance(q0, up)[0], e.sc.path_clearance(up, dn)[0])
            if c < ib.P['path_clearance_m'] or min(e.links.path_margin(u, v)[0] for u, v in ((q0, up), (up, dn))) < 0:
                continue
            for g in ([a.giro, -a.giro] if a.giro else [0.0]):
                try:
                    pl = pp.solve([f['x'], f['y'], SIZE + LIFT], float(pp.wrap(yaw + np.radians(g))), up, TCP) if g else up
                    pd = pp.solve([f['x'], f['y'], SIZE - PRESS], float(pp.wrap(yaw + np.radians(g))), pl, TCP) if g else dn
                except Exception:  # noqa: BLE001
                    continue
                if not pp.within_limits(pl) or np.abs(pd - pl).max() > 1.0:
                    continue
                cg = min(c, e.sc.path_clearance(up, pl)[0], e.sc.path_clearance(pl, pd)[0], e.sc.path_clearance(pl, q0)[0])
                if g and min(e.links.path_margin(u, v)[0] for u, v in ((up, pl), (pl, pd), (pl, q0))) < 0:
                    continue
                if best is None or cg > best[0]:
                    best = (cg, yaw, up, pl, g)
        if best is None or best[0] < ib.P['path_clearance_m']:
            raise Alto('ningún giro de la herramienta tiene margen')
        print(f'  agarre en ({1000 * f["x"]:.1f}, {1000 * f["y"]:.1f}) mm, giro {np.degrees(best[1]):.0f}°, holgura '
              f'{1000 * best[0]:.0f} mm, q {np.round(np.degrees(best[2]), 1).tolist()}, dejar girado {best[4]:.0f}°', flush=True)
        return best[2], best[3], best[4]

    try:
        q0 = q_now()
        f = pick_one(look(cam, '1_vista'), a.color)
        q_c, ok = None, False
        for h in (0.385, 0.36):
            q_c, ok = ib.Ex.view_q_from(e, np.array([f['x'], f['y']]), h, q0)
            if ok and e.sc.clearance(q_c)[0] >= ib.P['camera_clearance_m']:
                break
        if not ok:
            raise Alto('sin vista centrada')
        check(q0, q_c, 'ir a la vista centrada')
        q_up, q_pl, _ = plan(f, q_c)
        check(q_c, q_up, 'ir sobre el cubo')
        check(q_up, q_pl, 'girar el cubo')
        if not a.go:
            print('solo plan: no se movió')
            return
        arm.motion_enable(True)
        arm.set_mode(0)
        arm.set_state(0)
        time.sleep(1)
        go(q_c, 'vista centrada')
        time.sleep(0.8)
        antes = look(cam, '2_centrada')
        f2 = pick_one(antes, a.color)
        sh = float(np.hypot(f2['x'] - f['x'], f2['y'] - f['y']))
        print(f'  entre vistas cambió {1000 * sh:.1f} mm', flush=True)
        if sh > 0.010:
            raise Alto('las dos vistas no coinciden')
        q_up, q_pl, giro = plan(f2, q_c)
        go(q_up, 'sobre el cubo')
        z_to(SIZE + 0.02, 40)
        z_to(SIZE - PRESS, 15)
        vac = True
        print('  vacío: código', arm.set_vacuum_gripper(True, wait=False), flush=True)
        time.sleep(1.2)
        z_to(SIZE + LIFT, 25)
        go(q_c, 'vista centrada con el cubo')
        time.sleep(0.8)
        left = [n for _, n in look(cam, '3_levantado')].count(a.color)
        print('AGARRE: ' + ('OK, el cubo ya no está en la mesa' if left == 0 else 'FALLÓ, el cubo sigue en la mesa'), flush=True)
        if left:
            arm.set_vacuum_gripper(False, wait=False)
            vac = False
            return
        go(q_up, 'volver sobre el sitio')
        if giro:
            go(q_pl, 'girar el cubo')
        z_to(SIZE + 0.02, 40)
        z_to(SIZE + 0.005, 15)
        z_to(SIZE - PRESS, 5)                       # misma altura que al tomar: el cubo ya apoya, no cae
        time.sleep(0.5)
        print('  soltar: código', arm.set_vacuum_gripper(False, wait=False), flush=True)
        vac = False
        time.sleep(1.5)                             # que entre aire antes de despegar la ventosa
        z_to(SIZE + 0.005, 5)
        z_to(SIZE + LIFT, 40)
        go(q_c, 'vista final')
        time.sleep(0.8)
        despues = look(cam, '4_devuelto')
        f3 = pick_one(despues, a.color)
        mov = {n: 1000 * np.array([h['x'] - g['x'], h['y'] - g['y']]) for g, n in antes for h, m in despues if m == n}
        quietos = [v for n, v in mov.items() if n != a.color]
        d = mov[a.color] - (np.mean(quietos, 0) if quietos else 0)
        print(f'corrimiento del cubo, descontando {len(quietos)} cubo(s) no tocado(s): ({d[0]:+.2f}, {d[1]:+.2f}) mm', flush=True)
        if giro:
            c, s = np.cos(np.radians(giro)), np.sin(np.radians(giro))
            o = np.linalg.solve(np.array([[c - 1, -s], [s, c - 1]]), d)
            print(f'DESCENTRADO al tomar (centro del cubo - ventosa): ({o[0]:+.2f}, {o[1]:+.2f}) mm, {np.hypot(*o):.2f} mm')
        print(f'devuelto a {1000 * np.hypot(f3["x"] - f2["x"], f3["y"] - f2["y"]):.1f} mm de donde estaba')
    except Alto as x:
        print(f'ALTO: {x}', flush=True)
        raise SystemExit(1)
    finally:                                        # también si falla la cámara (SystemExit) o con Ctrl+C
        if vac:
            print('ATENCIÓN: el vacío sigue ENCENDIDO, con el cubo quizá tomado', flush=True)
        arm.disconnect()


if __name__ == '__main__':
    main()
