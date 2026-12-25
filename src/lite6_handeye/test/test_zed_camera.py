"""Parámetros de la ZED 2i: supuestos ideales, reemplazo por los reales y paso a la óptica de entrenamiento."""
import cv2
import numpy as np
import pytest
import yaml

from lite6_handeye import calib_io, zed_camera as Z
from lite6_handeye.transforms import T_from_xyz_rpy


def info(tmp_path, k, w=1920, h=1080, d=(0.0,) * 5):
    p = tmp_path / 'info.yaml'
    p.write_text(yaml.safe_dump({'width': w, 'height': h, 'd': list(d), 'k': list(k)}) + '---\n')
    return str(p)


K_REAL = [1062.0, 0.0, 975.0, 0.0, 1062.0, 531.0, 0.0, 0.0, 1.0]


def test_sin_archivo_vale_el_ideal(tmp_path):
    cam = Z.load(str(tmp_path / 'nada.yaml'))
    assert cam.K_assumed and cam.X_assumed
    assert cam.K[0, 0] == pytest.approx(1060.1) and cam.K[0, 2] == 959.5 and cam.K[1, 2] == 539.5


def test_reemplaza_por_partes(tmp_path):
    f = str(tmp_path / 'cam.yaml')
    assert Z.main(['--file', f, '--ideal']) == 0
    assert Z.main(['--file', f, '--camera-info', info(tmp_path, K_REAL)]) == 0
    cam = Z.load(f)
    assert not cam.K_assumed and cam.X_assumed
    assert np.allclose(cam.K.ravel(), K_REAL)
    X = Z.ideal_X() @ T_from_xyz_rpy([0.002, -0.001, 0.001], [0.01, 0.0, -0.01])
    c = tmp_path / 'calib.yaml'
    c.write_text(yaml.safe_dump({'eef_to_optical': calib_io._tf_dict(X)}))
    assert Z.main(['--file', f, '--calib', str(c)]) == 0
    cam = Z.load(f)
    assert not cam.X_assumed and np.allclose(cam.X, X) and np.allclose(cam.K.ravel(), K_REAL)
    Z.main(['--file', f, '--ideal'])
    assert Z.load(f).K_assumed and Z.load(f).X_assumed


@pytest.mark.parametrize('kw', [dict(k=K_REAL, w=1280, h=720), dict(k=[534.0] + K_REAL[1:]),
                                dict(k=K_REAL, d=(0.1, 0, 0, 0, 0))])
def test_rechaza_datos_que_no_corresponden(tmp_path, kw):
    f = str(tmp_path / 'cam.yaml')
    assert Z.main(['--file', f, '--camera-info', info(tmp_path, **kw)]) == 1
    assert Z.load(f).K_assumed


def test_rechaza_la_calibracion_de_otra_camara(tmp_path):
    X = T_from_xyz_rpy([0.013, -0.0726, 0.041], [0, 0, np.pi])          # la de la Orbbec
    c = tmp_path / 'calib.yaml'
    c.write_text(yaml.safe_dump({'eef_to_optical': calib_io._tf_dict(X)}))
    with pytest.raises(ValueError):
        Z.set_calib(Z.ZedCamera(), str(c))


def test_to_ideal_deja_cada_punto_donde_lo_espera_la_red():
    K = np.array(K_REAL).reshape(3, 3)
    P = np.array([[0.05, -0.03, 0.30], [-0.08, 0.05, 0.40]])
    img = np.zeros((1080, 1920), np.uint8)
    for p in P:
        u = K @ p / p[2]
        cv2.circle(img, (round(u[0] * 16), round(u[1] * 16)), 12 * 16, 255, -1, cv2.LINE_AA, 4)
    out = Z.to_ideal(img, K)
    for p in P:
        u = (Z.ideal_K() @ p / p[2])[:2]
        x, y = np.round(u).astype(int)
        m = cv2.moments(out[y - 20:y + 21, x - 20:x + 21])
        assert np.allclose([m['m10'] / m['m00'] + x - 20, m['m01'] / m['m00'] + y - 20], u, atol=0.1)
    assert Z.to_ideal(img, K, size=(160, 90)).shape == (90, 160)
