#!/usr/bin/env python3
"""Red de la ZED 2i (genesis_train_zed.py) en modo sombra: mira con la cámara real y dice qué haría. NO mueve el robot.

No publica en ROS ni manda órdenes: se suscribe a la imagen y la profundidad, y lee las articulaciones por el SDK
(solo get_servo_angle). Para cada color compara con lo que mide cube_depth:
  vista    posición del cubo que saca solo de la imagen (no depende de la pose del brazo)
  destino  posición a la que cree que tiene que ir, ya con las articulaciones
  rumbo    hacia dónde movería la ventosa en el primer paso
Con el brazo quieto se valida la visión, no el recorrido. La red entrenó con J6 cerca de 0, donde la caja de la ZED se
mete ~16 mm en link4: NO llevar el brazo real ahí. Con J6 cerca de 90 grados solo es comparable `vista`.

Lo lanza docker/start_politica_sombra.sh. Con --npz usa una captura guardada (bgr, depth, K, q) en vez del equipo real.
Deja en --out: sombra.png (lo que se ve y las dos respuestas), sombra_red.png (lo que recibe la red) y sombra.json.
"""
import argparse
import json
import os
import sys
import time

import cv2
import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from genesis_train_zed import A_SCALE, COLORS, H, VIEW_Z, W, Policy  # noqa: E402
from lite6_handeye import cube_depth as cd, cube_survey as cs, piece_detector as det, zed_camera  # noqa: E402
from lite6_handeye.person_tracker import lite6_fk  # noqa: E402
from lite6_handeye.sim_vacuum import TCP_OFFSET_M  # noqa: E402

SIZE, N_PROP = 0.030, 27
BGR = {'verde': (60, 200, 60), 'rojo': (60, 60, 255), 'amarillo': (0, 220, 255)}


def read_joints(ip):
    from xarm.wrapper import XArmAPI
    arm = XArmAPI(ip, is_radian=True)
    try:
        code, q = arm.get_servo_angle(is_radian=True)
        if code != 0:
            raise SystemExit(f'no se pudieron leer las articulaciones (código {code})')
        return np.array(q[:6], float)
    finally:
        arm.disconnect()


def capture(ip, n, timeout=20.0):
    """n pares imagen-profundidad con el brazo quieto."""
    import rclpy
    from rclpy.qos import qos_profile_sensor_data
    from sensor_msgs.msg import CameraInfo, Image
    from lite6_handeye.image_conv import image_to_numpy, to_bgr
    q0 = read_joints(ip)
    rclpy.init()
    node = rclpy.create_node('politica_sombra')
    rgb, dep, info = {}, {}, {}
    key = lambda m: (m.header.stamp.sec, m.header.stamp.nanosec)   # noqa: E731
    Z = '/zed/zed_node/'
    subs = [node.create_subscription(Image, Z + 'rgb/color/rect/image', lambda m: rgb.update({key(m): m}), qos_profile_sensor_data),
            node.create_subscription(Image, Z + 'depth/depth_registered', lambda m: dep.update({key(m): m}), qos_profile_sensor_data),
            node.create_subscription(CameraInfo, Z + 'rgb/color/rect/camera_info', lambda m: info.update(m=m), qos_profile_sensor_data)]
    t0 = time.time()
    while time.time() - t0 < timeout and not (len(rgb.keys() & dep.keys()) >= n and info):
        rclpy.spin_once(node, timeout_sec=0.1)
    ks = sorted(rgb.keys() & dep.keys())[:n]
    del subs
    node.destroy_node()
    rclpy.shutdown()
    if not ks or not info:
        raise SystemExit(f'sin imágenes de la ZED (rgb {len(rgb)}, profundidad {len(dep)}): ¿está lite6_zed2i en marcha?')
    q1 = read_joints(ip)
    if np.abs(q1 - q0).max() > np.radians(0.1):
        raise SystemExit('el brazo se movió durante la captura: repetir con el brazo quieto')
    frames = [(to_bgr(*image_to_numpy(rgb[k])),
               np.frombuffer(dep[k].data, np.float32).reshape(dep[k].height, dep[k].width).copy()) for k in ks]
    return frames, np.array(info['m'].k).reshape(3, 3), q1


def net_image(bgr, depth, K):
    """La misma entrada que en el entrenamiento: RGB-D de 160x90 con óptica ideal, profundidad 0-0.6 m, 0 = sin dato."""
    rgb = zed_camera.to_ideal(bgr, K, size=(W, H))[..., ::-1].astype(np.float32) / 255
    d = zed_camera.to_ideal(np.nan_to_num(depth, nan=0.0, posinf=0.0, neginf=0.0), K, size=(W, H), nearest=True) / 0.6
    d = np.where((d > 1) | (d < 0.2 / 0.6), 0.0, d)
    return (np.dstack([rgb, d]).clip(0, 1) * 255).astype(np.uint8)


def proprio(q, goal):
    """Estado al empezar un episodio: referencia = articulaciones, sin acción previa."""
    T = lite6_fk(q)
    z = T[:3, 2]
    return np.concatenate([q, np.zeros(6), 5 * (T[:3, 3] + z * TCP_OFFSET_M), z, np.zeros(6), np.eye(3)[goal]])


def load_policy(path):
    net = Policy(N_PROP).eval()
    with torch.no_grad():
        net(torch.zeros(1, 1, 4, H, W), torch.zeros(1, 1, N_PROP), torch.zeros(1, 1, 3, 4))
    ck = torch.load(path, map_location='cpu', weights_only=True)
    net.load_state_dict(ck['net'])
    return net, ck['st'].get('it')


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--net', default='/red/best.pt')
    ap.add_argument('--out', default='/salida')
    ap.add_argument('--ip', default='192.168.1.153')
    ap.add_argument('--frames', type=int, default=15)
    ap.add_argument('--npz', help='captura guardada en vez de la cámara y el robot')
    a = ap.parse_args()
    torch.set_num_threads(4)
    net, it = load_policy(a.net)
    cam = zed_camera.load()
    if a.npz:
        z = np.load(a.npz)
        frames, K, q = [(z['bgr'], z['depth'])], z['K'], z['q']
        if len(q) != 6:
            raise SystemExit('la captura no trae las articulaciones')
    else:
        frames, K, q = capture(a.ip, a.frames)
    print(f'red: iteración {it} | {len(frames)} imagen(es) | {cam.describe()}')
    if np.abs(K - cam.K).max() > 0.5:
        print(f'AVISO: los intrínsecos de la imagen no son los de zed2i_camera.yaml: {K.tolist()}')

    # ¿la pose se parece a las del entrenamiento?
    Te = lite6_fk(q)
    T, tcp = Te @ cam.X, Te[:3, 3] + Te[:3, 2] * TCP_OFFSET_M
    tilt = float(np.degrees(np.arccos(np.clip(-Te[2, 2], -1, 1))))
    warn = []
    if tilt > 2:
        warn.append(f'ventosa inclinada {tilt:.1f}° (entrenó vertical)')
    if not VIEW_Z[0] - 0.01 <= T[2, 3] <= VIEW_Z[1] + 0.01:
        warn.append(f'cámara a {1000 * T[2, 3]:.0f} mm (empieza entre {1000 * VIEW_Z[0]:.0f} y {1000 * VIEW_Z[1]:.0f})')
    if abs(np.degrees(q[5])) > 20:
        warn.append(f'J6 a {np.degrees(q[5]):.0f}° (entrenó entre -20 y 20): destino y rumbo no son comparables, solo vista')
    print(f'articulaciones {np.round(np.degrees(q), 1).tolist()}° | punta {np.round(1000 * tcp, 1).tolist()} mm')

    # referencia independiente: los cubos por su forma 3D
    bgr = frames[len(frames) // 2][0]
    ds = np.stack([f[1] for f in frames])
    ds = np.where(np.isfinite(ds) & (ds > 0), ds, np.nan)
    ok = np.isfinite(ds).any(0)
    depth = np.full(ok.shape, np.nan, np.float32)
    depth[ok] = np.nanmedian(ds[:, ok], axis=0)
    area = np.zeros(bgr.shape[:2], np.uint8)
    if T[2, 2] < -0.5:                               # la zona de cubos del entrenamiento, con margen
        area = det.zone_mask(bgr.shape, T, K, np.zeros(5), (0.25, 0.0), (0.34, 0.62), 0.0)
    cubes, labels, bad = cd.detect(bgr, depth, T, K, np.zeros(5), SIZE, 0.0, area)
    names = [cs.hue_to_color(h)[0] for h in labels]
    print('medidos: ' + ('; '.join(f'{n} ({1000 * c["x"]:.1f}, {1000 * c["y"]:.1f})' for n, c in zip(names, cubes)) or 'ninguno')
          + (f' | descartado: {bad}' if bad else ''))
    for c in COLORS:
        if names.count(c) != 1:
            warn.append(f'se miden {names.count(c)} cubos de color {c} (entrenó con uno de cada color a la vista)')
    for w in warn:
        print('AVISO, fuera de lo entrenado: ' + w)

    imgs = np.stack([net_image(b, d, K) for b, d in frames])
    x = torch.from_numpy(imgs).permute(0, 3, 1, 2).float() / 255
    pose = torch.tensor(T[:3], dtype=torch.float32)
    vis = bgr.copy()
    res = []
    for g, color in enumerate(COLORS):
        prop = torch.tensor(proprio(q, g), dtype=torch.float32)
        n = len(x)
        with torch.no_grad():                        # cada imagen como si fuera la primera del episodio
            act, aux, see, _ = net(x[None], prop.expand(1, n, -1), pose.expand(1, n, 3, 4))
        p = aux[0].numpy() / 5
        s = see[0, :, g].numpy()
        eye = (T[:3, :3] @ (s[:, :3] / 5).T).T + T[:3, 3]
        act = act[0].clamp(-1, 1).numpy()
        step = np.array([lite6_fk(q + A_SCALE * k) @ [0, 0, TCP_OFFSET_M, 1] for k in act])[:, :3] - tcp
        m, sd, v = np.median(p, 0), p.std(0), np.median(step, 0)
        r = {'color': color, 'red_mm': (1000 * m).round(1).tolist(), 'dispersion_mm': (1000 * sd).round(1).tolist(),
             'ojo_mm': (1000 * np.median(eye, 0)).round(1).tolist(),
             'visible': round(float(np.median(1 / (1 + np.exp(-s[:, 3])))), 2),
             'accion': np.median(act, 0).round(3).tolist(), 'paso_mm': (1000 * v).round(2).tolist()}
        msg = f'{color:9s} vista ({r["ojo_mm"][0]:.1f}, {r["ojo_mm"][1]:.1f}) destino ({r["red_mm"][0]:.1f}, {r["red_mm"][1]:.1f}) mm, visible {r["visible"]:.2f}'
        real = [c for c, nm in zip(cubes, names) if nm == color]
        if len(real) == 1:
            e = np.array([real[0]['x'], real[0]['y'], SIZE])
            to = e[:2] - tcp[:2]
            r['medido_mm'] = (1000 * e[:2]).round(1).tolist()
            r['error_mm'] = round(1000 * float(np.hypot(*(m[:2] - e[:2]))), 1)
            r['error_vista_mm'] = round(1000 * float(np.hypot(*(np.median(eye, 0)[:2] - e[:2]))), 1)
            r['desvio_rumbo_deg'] = round(float(np.degrees(np.arccos(np.clip(
                v[:2] @ to / max(np.linalg.norm(v[:2]) * np.linalg.norm(to), 1e-12), -1, 1)))), 1)
            msg += (f' | medido ({r["medido_mm"][0]:.1f}, {r["medido_mm"][1]:.1f}) | ERROR vista {r["error_vista_mm"]:.1f}, destino {r["error_mm"]:.1f} mm | '
                    f'rumbo del primer paso a {r["desvio_rumbo_deg"]:.0f}° del cubo')
            uv = det.project([e], T, K, np.zeros(5))[0]
            if np.isfinite(uv).all() and np.abs(uv).max() < 1e4:
                cv2.circle(vis, tuple(int(t) for t in uv), 16, BGR[color], 3, cv2.LINE_AA)
        else:
            msg += ' | sin referencia'
        o = np.median(eye, 0)
        uv = det.project([[o[0], o[1], SIZE]], T, K, np.zeros(5))[0]
        if np.isfinite(uv).all() and np.abs(uv).max() < 1e4:
            uv = tuple(int(t) for t in uv)
            cv2.drawMarker(vis, uv, (255, 255, 255), cv2.MARKER_CROSS, 44, 7)
            cv2.drawMarker(vis, uv, BGR[color], cv2.MARKER_CROSS, 40, 3)
        print(msg)
        res.append(r)
    cv2.putText(vis, 'circulo = medido, cruz = red (vista)', (30, 50), 0, 1.2, (255, 255, 255), 3, cv2.LINE_AA)
    os.makedirs(a.out, exist_ok=True)
    mid = imgs[len(imgs) // 2]
    both = np.hstack([mid[..., 2::-1], np.repeat(mid[..., 3:], 3, 2)])
    done = [cv2.imwrite(f'{a.out}/sombra.png', vis),
            cv2.imwrite(f'{a.out}/sombra_red.png', cv2.resize(both, None, fx=5, fy=5, interpolation=cv2.INTER_NEAREST))]
    with open(f'{a.out}/sombra.json', 'w') as f:
        json.dump({'q_rad': q.tolist(), 'avisos': warn, 'resultados': res}, f, indent=1, ensure_ascii=False)
    print(f'guardado: {all(done)}')


if __name__ == '__main__':
    main()
