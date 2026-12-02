#!/usr/bin/env python3
"""Entrega del cubo a la persona más cercana (robot real).

1. Detecta el cubo en la zona de recogida (diferencia con la foto vacía, zone_learn.py) y lo agarra.
2. Con el cubo en la ventosa va a la pose de vigilancia (mirando al frente) y busca personas con el
   detector YOLO pose (CPU si no hay GPU). Elige la más cercana y su dirección desde la base.
3. Gira hacia ella a la pose de entrega: ventosa horizontal apuntando a la persona, punta a R_HO de la
   base y H_HO sobre la mesa, cámara arriba. Se queda QUIETA.
4. Mientras espera, SIGUE a la persona: si se corre más de FOLLOW_DEG, re-apunta despacio y vuelve a medir
   la base de los pares. Con el brazo quieto espera la PRESIÓN del cubo contra la ventosa (la ventosa no
   sujeta lo suficiente para tirar): si J1-J3 se apartan más de CONTACT_NM durante CONTACT_S, apaga el
   vacío. Con medio umbral deja de seguir (una mano se acerca). Sin contacto en WAIT_S devuelve el cubo.
5. Se retira hacia la base y vuelve a la pose de observación de la zona de recogida.

Uso (en lite6_gpu, dominio del robot real): handover_test.py [--lado 0.029] [--umbral 1.5] [--espera 45]
"""
import sys
import time

import cv2
import numpy as np
import rclpy
import yaml
from builtin_interfaces.msg import Duration
from control_msgs.action import FollowJointTrajectory
from rclpy.action import ActionClient
from sensor_msgs.msg import CameraInfo, Image, JointState
from trajectory_msgs.msg import JointTrajectoryPoint
from xarm_msgs.srv import VacuumGripperCtrl

from lite6_handeye import calib_io
from lite6_handeye import person_tracker as ptk
from lite6_handeye import piece_detector as det
from lite6_handeye import pick_place as pp
from lite6_handeye.image_conv import image_to_numpy, to_bgr


def _opt(name, default):
    return float(sys.argv[sys.argv.index(name) + 1]) if name in sys.argv else default


D = '/home/ubuntu/.ros/lite6_handeye/'
TCP, TABLE_Z = 0.071, 0.0
SIZE = _opt('--lado', 0.029)
CONTACT_NM = _opt('--umbral', 1.5)     # N·m de desvío en J1-J3: la persona aprieta el cubo contra la ventosa
CONTACT_S = 0.2                        # s sostenidos
WAIT_S = _opt('--espera', 45.0)        # s esperando el contacto antes de devolver el cubo
FOLLOW_DEG = 10.0                      # re-apunta si la persona se corre más que esto
FOLLOW_EVERY = 0.3                     # s entre detecciones de persona mientras espera
PRESS, LIFT, APPROACH, LIN, JV = 0.002, 0.10, 0.05, 0.02, 0.3
R_HO, H_HO, RETRACT = 0.33, 0.22, 0.08
SECTOR = np.radians([-60.0, 80.0])     # direcciones de entrega verificadas (IK y alturas)
WATCH = np.radians([-5.0, -36.0, 25.0, -11.0, -29.0, -80.0])
ZONE_SIZE = [0.08, 0.08]
J = [f'joint{i}' for i in range(1, 7)]

z = yaml.safe_load(open(D + 'zonas.yaml'))['recogida']
zone_c = np.array(z['centro_mm']) / 1000
q_obs = np.array(z['observacion']['q_rad'])
ref = cv2.imread(D + z['observacion']['imagen_ref'])
X = calib_io.tf_dict_to_T(calib_io.load_result(D + 'lite6_zed_calib.yaml')['eef_to_optical'])

rclpy.init()
n = rclpy.create_node('handover_test')
st = {'eff': []}


def on_js(m):
    d, e = dict(zip(m.name, m.position)), dict(zip(m.name, m.effort)) if m.effort else {}
    st['q'] = np.array([d[j] for j in J])
    if e:
        st['eff'].append((time.time(), np.array([e[j] for j in J])))
        del st['eff'][:-600]


n.create_subscription(JointState, '/ufactory/joint_states', on_js, 50)
n.create_subscription(Image, '/camera/color/image_raw', lambda m: st.__setitem__('img', m), 1)
n.create_subscription(CameraInfo, '/camera/color/camera_info', lambda m: st.__setitem__('info', m), 1)
t0 = time.time()
while not all(k in st for k in ('q', 'info')) and time.time() - t0 < 8:
    rclpy.spin_once(n, timeout_sec=0.05)
ac = ActionClient(n, FollowJointTrajectory, '/lite6_traj_controller/follow_joint_trajectory')
vac = n.create_client(VacuumGripperCtrl, '/ufactory/set_vacuum_gripper')
K, Dd = np.array(st['info'].k).reshape(3, 3), np.array(st['info'].d)
person_det = ptk.PersonDetector(onnx_model=D + 'models/yolo26n-pose.onnx')
print(f'detector de personas: {person_det.net_provider}')


def spin(s):
    t = time.time()
    while time.time() - t < s:
        rclpy.spin_once(n, timeout_sec=0.01)


def vacuum(on):
    vac.wait_for_service(5)
    f = vac.call_async(VacuumGripperCtrl.Request(on=on, wait=False, sync=False))
    rclpy.spin_until_future_complete(n, f)
    print(f'vacío {"ON" if on else "OFF"} (ret={f.result().ret})', flush=True)


def run(qs, times):
    ac.wait_for_server(10)
    g = FollowJointTrajectory.Goal()
    g.trajectory.joint_names = J
    for q, t in zip(qs, times):
        g.trajectory.points.append(JointTrajectoryPoint(
            positions=[float(v) for v in q], time_from_start=Duration(sec=int(t), nanosec=int((t % 1) * 1e9))))
    f = ac.send_goal_async(g)
    rclpy.spin_until_future_complete(n, f)
    r = f.result().get_result_async()
    rclpy.spin_until_future_complete(n, r)
    spin(0.3)
    if r.result().result.error_code != 0:
        sys.exit(f'movimiento falló: {r.result().result.error_string} (el vacío queda como está)')


def move_joint(q, floor):
    low = pp.min_tool_height(st['q'], q, TCP, samples=60)
    if low < floor:
        sys.exit(f'el traslado bajaría la herramienta a {1000 * low:.0f} mm (mínimo {1000 * floor:.0f}); no muevo')
    run([q], [max(2.0, float(np.max(np.abs(q - st['q']))) / JV)])


def line_td(a, b, yaw, speed=LIN):
    """Recta con la ventosa vertical (top-down)."""
    qs = pp.line(a, b, yaw, st['q'], TCP)
    dt = np.linalg.norm(np.subtract(b, a)) / speed / len(qs)
    run(qs, [dt * (i + 1) for i in range(len(qs))])


def T_tcp_to_eef(T_tcp):
    Te = np.eye(4)
    Te[2, 3] = TCP
    return T_tcp @ np.linalg.inv(Te)


def line_fixed(R, a, b, speed=LIN, step=0.005):
    """Recta de la punta con orientación fija R (para la pose de entrega)."""
    k = max(1, int(np.ceil(np.linalg.norm(np.subtract(b, a)) / step)))
    qs, q = [], st['q'].copy()
    for s in np.linspace(0, 1, k + 1)[1:]:
        T = np.eye(4)
        T[:3, :3] = R
        T[:3, 3] = np.add(a, s * np.subtract(b, a))
        qn, ok = pp.lite6_ik_6dof(T_tcp_to_eef(T), q)
        if not ok or not pp.within_limits(qn) or np.max(np.abs(qn - q)) > np.radians(10):
            sys.exit('recta de retirada sin IK continua')
        qs.append(qn)
        q = qn
    dt = np.linalg.norm(np.subtract(b, a)) / speed / k
    run(qs, [dt * (i + 1) for i in range(k)])


def grab_img():
    st.pop('img', None)
    while 'img' not in st:
        rclpy.spin_once(n, timeout_sec=0.05)
    raw, enc = image_to_numpy(st['img'])
    return to_bgr(raw, enc)


def handover_T(phi):
    c, s = np.cos(phi), np.sin(phi)
    T = np.eye(4)
    T[:3, :3] = np.array([[s, 0, c], [-c, 0, s], [0, -1, 0]])   # z herramienta -> persona, cámara arriba
    T[:3, 3] = [R_HO * c, R_HO * s, TABLE_Z + H_HO]
    return T


top = TABLE_Z + SIZE
# ---------------------------------------------------------------- 1) detectar y agarrar
move_joint(q_obs, top + 0.03)
spin(1.0)
bgr = grab_img()
T_obs = pp.lite6_fk(st['q']) @ X
found = det.detect_cubes_diff(bgr, ref, T_obs, K, Dd, zone_c, ZONE_SIZE, SIZE, TABLE_Z, max_residual_px=8.0)
if not found:
    sys.exit('no hay cubo en la zona de recogida')
cube = found[0]
x, y = cube['x'], cube['y']
print(f'cubo en x={1000 * x:.1f} y={1000 * y:.1f} mm, giro {np.degrees(cube["yaw"]):.1f}°', flush=True)
yaw = pp.wrap(np.arctan2(y, x))
seed = st['q'].copy()
seed[0] = yaw
move_joint(pp.solve([x, y, top + APPROACH], yaw, seed, TCP), top + 0.02)
line_td([x, y, top + APPROACH], [x, y, top - PRESS], yaw)
vacuum(True)
spin(0.8)
line_td([x, y, top - PRESS], [x, y, top + LIFT], yaw)

# ---------------------------------------------------------------- 2) buscar a la persona más cercana
def nearest_person():
    """(dirección desde la base, distancia, n personas) de la persona más cercana, o None."""
    bgr = grab_img()
    dets = person_det.detect_all(bgr, K, 0.4)
    if not dets:
        return None
    p = min(dets, key=lambda d: d.est_distance)
    T_bo = pp.lite6_fk(st['q']) @ X
    u = cv2.undistortPoints(np.array([[p.track_uv]], np.float64), K, Dd).reshape(2)
    ray = T_bo[:3, :3] @ np.array([u[0], u[1], 1.0])
    P = T_bo[:3, 3] + ray / np.linalg.norm(ray) * p.est_distance
    return float(np.arctan2(P[1], P[0])), p.est_distance, len(dets)


def go_handover(phi):
    seed = st['q'].copy()
    seed[0] = phi
    q_ho, ok = pp.lite6_ik_6dof(T_tcp_to_eef(handover_T(phi)), seed)
    if not ok or not pp.within_limits(q_ho):
        sys.exit(f'sin IK para la pose de entrega hacia {np.degrees(phi):.0f}°')
    move_joint(q_ho, top + LIFT - 0.03)


def baseline():
    """Base de los pares con el brazo quieto (cambia con la pose: se mide de nuevo tras cada movimiento)."""
    spin(0.5)
    st['eff'].clear()
    spin(0.8)
    return np.median(np.array([e for _, e in st['eff']]), axis=0)


move_joint(WATCH, top + LIFT - 0.03)             # el cubo cuelga de la punta: que no baje
spin(1.0)
person = None
for _ in range(20):                              # ~10 s buscando
    person = nearest_person()
    if person:
        break
    spin(0.3)
if person is None:
    print('no veo a nadie: devuelvo el cubo')
    phi = None
else:
    phi = float(np.clip(person[0], *SECTOR))
    print(f'{person[2]} persona(s); la más cercana a {person[1]:.1f} m, dirección {np.degrees(person[0]):.0f}° '
          f'-> entrego hacia {np.degrees(phi):.0f}°', flush=True)

released = False
if phi is not None:
    # ------------------------------------------------------------ 3) pose de entrega
    go_handover(phi)
    base = baseline()
    print('EN POSE DE ENTREGA: tomá el cubo y apretalo contra la ventosa', flush=True)
    # ------------------------------------------------------------ 4) seguir a la persona y esperar contacto
    follow, t_start, t_over, t_det = True, time.time(), None, 0.0
    while time.time() - t_start < WAIT_S:
        spin(0.02)
        if not st['eff']:
            continue
        dev = np.max(np.abs(st['eff'][-1][1][:3] - base[:3]))
        if dev > CONTACT_NM:
            t_over = t_over or time.time()
            if time.time() - t_over >= CONTACT_S:
                print(f'contacto detectado ({dev:.2f} N·m): suelto', flush=True)
                vacuum(False)
                released = True
                break
        else:
            t_over = None
        if follow and dev > CONTACT_NM / 2:
            follow = False                                    # una mano se acerca: no girar más
            print('contacto incipiente: dejo de seguir', flush=True)
        if follow and time.time() - t_det > FOLLOW_EVERY:
            t_det = time.time()
            r = nearest_person()
            if r is not None:
                phi_new = float(np.clip(r[0], *SECTOR))
                if abs(np.degrees(phi_new - phi)) > FOLLOW_DEG:
                    print(f'la persona se movió a {np.degrees(r[0]):.0f}°: re-apunto', flush=True)
                    go_handover(phi_new)
                    phi = phi_new
                    base = baseline()
                    t_over = None
    if released:
        spin(1.0)
        Tho = handover_T(phi)
        a = Tho[:3, 3]
        line_fixed(Tho[:3, :3], a, a - RETRACT * Tho[:3, 2])           # se retira hacia la base
    else:
        print(f'sin contacto en {WAIT_S:.0f} s: devuelvo el cubo')

if not released:
    # ------------------------------------------------------------ devolver el cubo a la zona de recogida
    yaw = pp.wrap(np.arctan2(y, x))
    seed = st['q'].copy()
    seed[0] = yaw
    move_joint(pp.solve([x, y, top + LIFT], yaw, seed, TCP), top + 0.05)
    line_td([x, y, top + LIFT], [x, y, top + 0.001], yaw)
    vacuum(False)
    spin(0.8)
    line_td([x, y, top + 0.001], [x, y, top + APPROACH], yaw)
move_joint(q_obs, top + 0.03)
print('listo:', 'entregado' if released else 'cubo devuelto a la zona de recogida')
