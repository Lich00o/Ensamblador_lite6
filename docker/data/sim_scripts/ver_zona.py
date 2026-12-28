#!/usr/bin/env python3
"""Cámara ZED 2i en el navegador para acomodar los cubos dentro de la foto. Solo lee: no mueve el robot.

Verde: zona útil (la cámara y la profundidad ven el cubo entero). Marca los cubos que mide cube_depth.
Lo lanza docker/start_politica_sombra.sh ver   ->   http://127.0.0.1:8091 (en lab4-0)
"""
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import cv2
import numpy as np
import rclpy
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import Image
from xarm.wrapper import XArmAPI

from lite6_handeye import cube_depth as cd, cube_survey as cs, piece_detector as det, zed_camera
from lite6_handeye.image_conv import image_to_numpy, to_bgr
from lite6_handeye.person_tracker import lite6_fk

PORT, SIZE, Z = 8091, 0.030, '/zed/zed_node/'
cam, st = zed_camera.load(), {'jpg': None, 'cubes': []}
PAGE = b"""<!doctype html><meta charset=utf-8><title>ZED 2i</title><body style="margin:0;background:#111">
<img src=/v style="width:100vw;height:100vh;object-fit:contain">"""


def pose(arm):
    code, q = arm.get_servo_angle(is_radian=True)
    return None if code else lite6_fk(np.array(q[:6])) @ cam.X


def measure(arm):
    while True:
        time.sleep(0.7)
        T, m, d = pose(arm), st.get('rgb'), st.get('dep')
        st['T'] = T
        if T is None or m is None or d is None or T[2, 2] > -0.9:
            st['cubes'] = []
            continue
        try:
            bgr = to_bgr(*image_to_numpy(m))
            dep = np.frombuffer(d.data, np.float32).reshape(d.height, d.width)
            u0 = int(cd.blind_px(cam.K[0, 0], T[2, 3] - SIZE))
            area = np.zeros(bgr.shape[:2], np.uint8)
            area[:, u0:] = 255
            found, hues, _ = cd.detect(bgr, dep, T, cam.K, cam.D, SIZE, 0.0, area)
            st['cubes'] = [(f, cs.hue_to_color(h)[0]) for f, h in zip(found, hues)]
        except Exception as e:  # noqa: BLE001
            print(f'medición: {e!r}', flush=True)


def draw():
    last = None
    while True:
        time.sleep(0.05)
        m, T = st.get('rgb'), st.get('T')
        if m is None or m is last:
            continue
        last = m
        img = to_bgr(*image_to_numpy(m)).copy()
        h, w = img.shape[:2]
        if T is not None:
            u0 = int(cd.blind_px(cam.K[0, 0], T[2, 3] - SIZE))
            e = int(0.03 * cam.K[0, 0] / (T[2, 3] - SIZE))
            cv2.rectangle(img, (u0 + e, e), (w - e, h - e), (80, 220, 80), 4)
            seen = []
            for f, name in st['cubes']:
                uv = det.project([[f['x'], f['y'], f['height']]], T, cam.K, cam.D)[0]
                inside = u0 + e < uv[0] < w - e and e < uv[1] < h - e
                seen += [name] if inside else []
                p = (int(uv[0]), int(uv[1]))
                cv2.circle(img, p, 14, (80, 220, 80) if inside else (0, 0, 255), 4, cv2.LINE_AA)
                cv2.putText(img, f'{name} {1000 * f["x"]:.0f},{1000 * f["y"]:.0f}' + ('' if inside else ' FUERA'),
                            (p[0] - 120, p[1] - 60), 0, 1.0, (255, 255, 255), 3, cv2.LINE_AA)
            txt = '   '.join(f'{c}: {"OK" if seen.count(c) == 1 else "falta" if not seen.count(c) else "repetido"}'
                             for c in ('verde', 'rojo', 'amarillo'))
            cv2.putText(img, txt, (u0 + e + 10, h - e - 20), 0, 1.4, (0, 0, 0), 8, cv2.LINE_AA)
            cv2.putText(img, txt, (u0 + e + 10, h - e - 20), 0, 1.4, (255, 255, 255), 3, cv2.LINE_AA)
        st['jpg'] = cv2.imencode('.jpg', cv2.resize(img, (1280, 720)), [cv2.IMWRITE_JPEG_QUALITY, 75])[1].tobytes()


class Web(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def do_GET(self):
        if self.path == '/foto':
            self.send_response(200 if st['jpg'] else 503)
            self.send_header('Content-Type', 'image/jpeg')
            self.end_headers()
            self.wfile.write(st['jpg'] or b'')
        elif self.path == '/v':
            self.send_response(200)
            self.send_header('Content-Type', 'multipart/x-mixed-replace; boundary=f')
            self.end_headers()
            try:
                while True:
                    j = st['jpg']
                    if j:
                        self.wfile.write(b'--f\r\nContent-Type: image/jpeg\r\n\r\n' + j + b'\r\n')
                    time.sleep(0.12)
            except OSError:
                pass
        else:
            self.send_response(200)
            self.send_header('Content-Type', 'text/html')
            self.end_headers()
            self.wfile.write(PAGE)


rclpy.init()
node = rclpy.create_node('ver_zona')
node.create_subscription(Image, Z + 'rgb/color/rect/image', lambda m: st.update(rgb=m), qos_profile_sensor_data)
node.create_subscription(Image, Z + 'depth/depth_registered', lambda m: st.update(dep=m), qos_profile_sensor_data)
arm = XArmAPI('192.168.1.153', is_radian=True)
for f, args in ((measure, (arm,)), (draw, ()), (ThreadingHTTPServer(('127.0.0.1', PORT), Web).serve_forever, ())):
    threading.Thread(target=f, args=args, daemon=True).start()
print(f'listo: http://127.0.0.1:{PORT}', flush=True)
rclpy.spin(node)
