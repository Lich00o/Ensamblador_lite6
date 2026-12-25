"""Parámetros de la ZED 2i en un solo lugar: intrínsecos y montaje en la muñeca.

Mientras no esté la cámara real se suponen perfectos: focal de fábrica, centro óptico en el centro de la imagen, sin
distorsión, y montaje igual al CAD del soporte. Cada parte dice si es supuesta (`supuesto: true`) o medida.
El archivo es ~/.ros/lite6_handeye/zed2i_camera.yaml (docker/data/ en el host); si falta, valen los ideales.

  python3 -m lite6_handeye.zed_camera                                     # muestra qué se está usando
  python3 -m lite6_handeye.zed_camera --camera-info zed_camera_info.yaml  # intrínsecos reales (camera_info)
  python3 -m lite6_handeye.zed_camera --calib lite6_zed2i_calib.yaml      # montaje real (calibración mano-ojo)
  python3 -m lite6_handeye.zed_camera --ideal                             # vuelve a los supuestos
"""

from __future__ import annotations

import argparse
import datetime
import os
import sys
from dataclasses import dataclass, field

import numpy as np
import yaml

from . import calib_io, sim_camera
from .transforms import T_from_xyz_rpy, rotation_angle

PATH = '~/.ros/lite6_handeye/zed2i_camera.yaml'
W, H = sim_camera.ZED_2I['width'], sim_camera.ZED_2I['height']


def ideal_K():
    f = W / (2.0 * np.tan(sim_camera.ZED_2I['hfov'] / 2.0))
    return np.array([[f, 0.0, (W - 1) / 2.0], [0.0, f, (H - 1) / 2.0], [0.0, 0.0, 1.0]])


def ideal_X():
    p = sim_camera.ZED_X_PRIOR
    return T_from_xyz_rpy(p[:3], p[3:])


@dataclass
class ZedCamera:
    K: np.ndarray = field(default_factory=ideal_K)            # imagen izquierda rectificada, 1920x1080
    D: np.ndarray = field(default_factory=lambda: np.zeros(5))
    X: np.ndarray = field(default_factory=ideal_X)            # link_eef -> óptico izquierdo
    K_assumed: bool = True
    X_assumed: bool = True
    K_source: str = 'ideal'
    X_source: str = 'CAD del soporte'

    def describe(self):
        d = 1000 * (self.X[:3, 3] - ideal_X()[:3, 3])
        ang = np.degrees(rotation_angle(ideal_X()[:3, :3].T @ self.X[:3, :3]))
        tag = {True: 'SUPUESTO', False: 'medido'}
        return (f'intrínsecos ({tag[self.K_assumed]}, {self.K_source}): fx {self.K[0, 0]:.1f} fy {self.K[1, 1]:.1f} '
                f'cx {self.K[0, 2]:.1f} cy {self.K[1, 2]:.1f}\n'
                f'montaje ({tag[self.X_assumed]}, {self.X_source}): a {np.linalg.norm(d):.2f} mm y {ang:.2f}° del CAD')


def load(path=PATH):
    path = calib_io.expand(path)
    cam = ZedCamera()
    if not os.path.exists(path):
        return cam
    with open(path) as f:
        data = yaml.safe_load(f)
    i, m = data['intrinsecos'], data['montaje']
    if not i['supuesto']:
        cam.K = np.array([[i['fx'], 0, i['cx']], [0, i['fy'], i['cy']], [0, 0, 1]], float)
        cam.D = np.array(i['d'], float)
        cam.K_assumed, cam.K_source = False, i['origen']
    if not m['supuesto']:
        cam.X = calib_io.tf_dict_to_T(m['eef_to_optical'])
        cam.X_assumed, cam.X_source = False, m['origen']
    return cam


def save(cam, path=PATH):
    path = calib_io.expand(path)
    d = [float(v) for v in cam.D]
    data = {
        'intrinsecos': {'supuesto': cam.K_assumed, 'origen': cam.K_source, 'width': W, 'height': H,
                        **{k: round(float(cam.K[a, b]), 4) for k, a, b in
                           (('fx', 0, 0), ('fy', 1, 1), ('cx', 0, 2), ('cy', 1, 2))}, 'd': d},
        'montaje': {'supuesto': cam.X_assumed, 'origen': cam.X_source, 'eef_to_optical': calib_io._tf_dict(cam.X)}}
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path + '.tmp', 'w') as f:
        f.write(f'# ZED 2i ({datetime.datetime.now():%F %T}). No editar a mano: python3 -m lite6_handeye.zed_camera\n'
                '# supuesto: true = valor ideal que se ignora al leer; hay que reemplazarlo con la cámara real\n')
        yaml.safe_dump(data, f, sort_keys=False, allow_unicode=True)
    os.replace(path + '.tmp', path)


def set_camera_info(cam, path):
    """Intrínsecos desde un sensor_msgs/CameraInfo en YAML (ros2 topic echo --once .../rect/camera_info)."""
    with open(path) as f:
        info = next((d for d in yaml.safe_load_all(f) if d), None)
    if not isinstance(info, dict) or 'k' not in info:
        raise ValueError('el archivo no es un camera_info')
    if (info['width'], info['height']) != (W, H):
        raise ValueError(f"camera_info de {info['width']}x{info['height']}: hace falta {W}x{H} (HD1080)")
    K = np.array(info['k'], float).reshape(3, 3)
    f0 = ideal_K()[0, 0]
    if not (0.9 < K[0, 0] / f0 < 1.1 and 0.9 < K[1, 1] / f0 < 1.1) or abs(K[0, 2] - W / 2) > 150 \
            or abs(K[1, 2] - H / 2) > 150:
        raise ValueError(f'valores raros para la lente de 2.1 mm (se espera fx cerca de {f0:.0f}): {K.tolist()}')
    D = np.array(info.get('d') or [0.0] * 5, float)
    if np.any(np.abs(D) > 1e-9):
        raise ValueError('tiene distorsión: usar el camera_info de la imagen rectificada (.../rect/camera_info)')
    cam.K, cam.D, cam.K_assumed, cam.K_source = K, np.zeros(5), False, os.path.basename(path)


def set_calib(cam, path):
    """Montaje desde el resultado de la calibración mano-ojo (eef_to_optical)."""
    X = calib_io.tf_dict_to_T(calib_io.load_result(path)['eef_to_optical'])
    d = np.linalg.norm(X[:3, 3] - ideal_X()[:3, 3])
    ang = np.degrees(rotation_angle(ideal_X()[:3, :3].T @ X[:3, :3]))
    if d > 0.02 or ang > 5:
        raise ValueError(f'a {1000 * d:.0f} mm y {ang:.1f}° del CAD del soporte de la ZED: ¿es la calibración de otra '
                         'cámara? (lite6_zed_calib.yaml es la de la Orbbec)')
    cam.X, cam.X_assumed, cam.X_source = X, False, os.path.basename(path)


def to_ideal(image, K, D=None, size=None, nearest=False):
    """Lleva una imagen de la cámara real a la óptica ideal, que es con la que se entrena la red: así cambiar los
    intrínsecos no obliga a reentrenar. size=(ancho, alto) reduce después (160x90 para la red)."""
    import cv2
    m1, m2 = cv2.initUndistortRectifyMap(K, D, None, ideal_K(), (W, H), cv2.CV_32FC1)
    out = cv2.remap(image, m1, m2, cv2.INTER_NEAREST if nearest else cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    if size is not None:
        out = cv2.resize(out, size, interpolation=cv2.INTER_NEAREST if nearest else cv2.INTER_AREA)
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--file', default=PATH)
    ap.add_argument('--camera-info')
    ap.add_argument('--calib')
    ap.add_argument('--ideal', action='store_true')
    a = ap.parse_args(argv)
    try:
        cam = ZedCamera() if a.ideal else load(a.file)
        if a.camera_info:
            set_camera_info(cam, a.camera_info)
        if a.calib:
            set_calib(cam, a.calib)
    except (ValueError, OSError, KeyError) as e:
        print(f'no se cambió nada: {e}')
        return 1
    if a.ideal or a.camera_info or a.calib:
        save(cam, a.file)
    print(cam.describe())
    return 0


if __name__ == '__main__':
    sys.exit(main())
