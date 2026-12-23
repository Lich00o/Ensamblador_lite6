#!/usr/bin/env python3
"""Mide una torre de cubos con la profundidad estéreo de la ZED 2i, mirándola desde 4 lados (ROS + MoveIt).

    python3 medir_torre_3d.py [--centro 300,-100] [--pisos 3] [--colores amarillo,rojo,celeste] [--go]
Sin --go solo revisa las vistas (IK y colisión en MoveIt) y no mueve. Con --go va a cada vista (cámara vertical
a 0.385 m, corrida 10 cm del centro hacia +X, -X, +Y, -Y para ver las caras laterales), junta la nube de
puntos en link_base (calibración zed2i_calib.yaml + zed2i_xy_correction.yaml), separa cada cubo por color (en la
imagen) y piso (por la altura sobre la mesa medida alrededor) y le ajusta un cuadrado (cv2.minAreaRect): centro,
giro y tamaño. Informa cada cubo contra la base y contra el destino, y guarda una vista de planta anotada.
Al final vuelve a la pose en que empezó. Necesita el bringup de ROS con la ZED (bringup_zed.sh).
"""
import argparse
import os
import time

import cv2
import numpy as np
import rclpy
import yaml
from moveit_msgs.action import MoveGroup
from geometry_msgs.msg import Pose
from moveit_msgs.msg import Constraints, JointConstraint, PositionConstraint
from shape_msgs.msg import SolidPrimitive
from moveit_msgs.msg import CollisionObject, PlanningScene
from moveit_msgs.srv import ApplyPlanningScene, GetStateValidity
from rclpy.action import ActionClient
from sensor_msgs.msg import CameraInfo, Image, JointState

from lite6_handeye import calib_io
from lite6_handeye import cube_survey as cs
from lite6_handeye import depth_measure as dm
from lite6_handeye import pick_place as pp
from lite6_handeye import piece_detector as det
from lite6_handeye.image_conv import image_to_numpy, to_bgr

D = '/home/ubuntu/.ros/lite6_handeye/'
OUT = D + 'diag/torre_3d/'
J = [f'joint{i}' for i in range(1, 7)]
CAM_H, OFFSET, AIM_Z = 0.32, 0.22, 0.045   # cámara inclinada: a OFFSET del centro, apuntando a z = AIM_Z

ap = argparse.ArgumentParser()
ap.add_argument('--centro', default='300,-100', help='destino de la torre (mm)')
ap.add_argument('--pisos', type=int, default=3)
ap.add_argument('--colores', default='amarillo,rojo,celeste', help='color de cada piso, de abajo hacia arriba')
ap.add_argument('--size', type=float, default=0.030)
ap.add_argument('--go', action='store_true')
a = ap.parse_args()
C = np.array([float(v) for v in a.centro.split(',')]) / 1000
colores = a.colores.split(',')
os.makedirs(OUT, exist_ok=True)

X = calib_io.tf_dict_to_T(calib_io.load_result(D + 'zed2i_calib.yaml')['eef_to_optical'])
corr = yaml.safe_load(open(D + 'zed2i_xy_correction.yaml'))


def correct(p):
    """Visión -> posición real (igual que el ejecutor con xy_correction)."""
    e = np.array(corr['b_mm']) + (np.array(corr['M']) @ (1000 * p[:, :2] - np.array(corr['p0_mm'])).T).T
    q = p.copy()
    q[:, :2] -= e / 1000
    return q


# ChArUco: registra cada vista por PnP (no depende del hand-eye); tablero -> base con las esquinas de la prueba
# de la ventosa (verif_ventosa medir, cal A) corregidas con zed2i_xy_correction (validadas en el robot)
DIC = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
BD = cv2.aruco.CharucoBoard_create(5, 7, 0.030, 0.022, DIC)
OBJ = np.asarray(BD.chessboardCorners, float)
EB = correct(np.array(__import__('json').load(open(D + 'diag/verif_ventosa/esquinas.json'))['cals']['A']['esquinas']))
EB[:, 2] = 0.0                                        # el tablero está sobre la mesa
_c0, _c1 = OBJ.mean(0), EB.mean(0)
_U, _S, _Vt = np.linalg.svd((OBJ - _c0).T @ (EB - _c1))
_R = (_U @ _Vt).T
if np.linalg.det(_R) < 0:
    _Vt[-1] *= -1
    _R = (_U @ _Vt).T
T_BASE_BOARD = np.eye(4)
T_BASE_BOARD[:3, :3], T_BASE_BOARD[:3, 3] = _R, _c1 - _R @ _c0
print('tablero -> base: residuo de las esquinas %.2f mm' % (1000 * np.abs(dm.transform(T_BASE_BOARD, OBJ) - EB).max()))


def board_pose(bgr, K):
    g = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    c, i, _ = cv2.aruco.detectMarkers(g, DIC)
    if i is None:
        return None, 0
    nn, cc, ci = cv2.aruco.interpolateCornersCharuco(c, i, g, BD)
    if cc is None or nn < 8:
        return None, int(nn or 0)
    ok, rv, tv = cv2.aruco.estimatePoseCharucoBoard(cc, ci, BD, K, np.zeros(5), None, None)
    if not ok:
        return None, int(nn)
    T = np.eye(4)
    T[:3, :3], T[:3, 3] = cv2.Rodrigues(rv)[0], tv.ravel()
    return T, int(nn)


rclpy.init()
n = rclpy.create_node('medir_torre_3d')
st = {'depths': []}
n.create_subscription(JointState, '/ufactory/joint_states', lambda m: st.update(js=m), 10)
n.create_subscription(Image, '/zed/zed_node/rgb/color/rect/image', lambda m: st.update(img=m), 2)
n.create_subscription(Image, '/zed/zed_node/depth/depth_registered', lambda m: st['depths'].append(m), 5)
n.create_subscription(CameraInfo, '/zed/zed_node/rgb/color/rect/camera_info', lambda m: st.update(info=m), 2)
val = n.create_client(GetStateValidity, '/check_state_validity')
aps = n.create_client(ApplyPlanningScene, '/apply_planning_scene')


def tower_obstacle(add=True):
    """La torre como caja en la escena de MoveIt (50 x 50 x 110 mm) para que las vistas no la toquen."""
    o = CollisionObject()
    o.id, o.header.frame_id = 'torre_medida', 'link_base'
    o.operation = CollisionObject.ADD if add else CollisionObject.REMOVE
    if add:
        o.primitives.append(SolidPrimitive(type=SolidPrimitive.BOX, dimensions=[0.05, 0.05, 0.11]))
        pz = Pose()
        pz.position.x, pz.position.y, pz.position.z, pz.orientation.w = float(C[0]), float(C[1]), 0.055, 1.0
        o.primitive_poses.append(pz)
    rq = ApplyPlanningScene.Request()
    rq.scene = PlanningScene(is_diff=True)
    rq.scene.world.collision_objects.append(o)
    aps.wait_for_service(5)
    f = aps.call_async(rq)
    rclpy.spin_until_future_complete(n, f, timeout_sec=10)


tower_obstacle(True)
mv = ActionClient(n, MoveGroup, '/move_action')


def spin(t):
    t0 = time.time()
    while time.time() - t0 < t:
        rclpy.spin_once(n, timeout_sec=0.05)


def q_now():
    while 'js' not in st:
        spin(0.1)
    m = st['js']
    return np.array([m.position[list(m.name).index(j)] for j in J])


def valid(q):
    r = GetStateValidity.Request()
    r.group_name = 'lite6'
    r.robot_state.joint_state = JointState(name=J, position=[float(v) for v in q])
    val.wait_for_service(5)
    f = val.call_async(r)
    rclpy.spin_until_future_complete(n, f, timeout_sec=10)
    return f.result().valid


def move(q, vel=0.1):
    g = MoveGroup.Goal()
    r = g.request
    r.group_name, r.num_planning_attempts, r.allowed_planning_time = 'lite6', 5, 10.0
    r.max_velocity_scaling_factor = r.max_acceleration_scaling_factor = vel
    r.goal_constraints = [Constraints(joint_constraints=[
        JointConstraint(joint_name=j, position=float(v), tolerance_above=0.001, tolerance_below=0.001, weight=1.0)
        for j, v in zip(J, q)])]
    # brida bajo 0.43 m en todo el trayecto: más arriba el cable de la ventosa choca con el brazo
    pc = PositionConstraint()
    pc.header.frame_id, pc.link_name, pc.weight = 'link_base', 'link_eef', 1.0
    pc.constraint_region.primitives.append(SolidPrimitive(type=SolidPrimitive.BOX, dimensions=[2.0, 2.0, 0.35]))
    pose = Pose()
    pose.position.z, pose.orientation.w = 0.08 + 0.35 / 2, 1.0
    pc.constraint_region.primitive_poses.append(pose)
    r.path_constraints = Constraints(position_constraints=[pc])
    mv.wait_for_server(10)
    f = mv.send_goal_async(g)
    rclpy.spin_until_future_complete(n, f)
    rf = f.result().get_result_async()
    rclpy.spin_until_future_complete(n, rf, timeout_sec=120)
    code = rf.result().result.error_code.val
    if code != 1:
        raise SystemExit(f'movimiento falló: error_code={code}')
    spin(1.0)


def view(dirxy, seed):
    """Cámara en C + off·dir a altura h apuntando al centro de la torre (z = AIM_Z). Prueba el giro sobre el eje
    óptico cada 30° y, si no hay, una vista más cercana. Entre las válidas en MoveIt, la más cercana a seed en
    articulaciones con J1 a menos de 60° de la dirección de la cámara (brazo hacia delante)."""
    for off_m, h in ((OFFSET, CAM_H), (0.19, 0.31), (0.16, 0.30)):
        p = np.r_[C + off_m * np.array(dirxy), h]
        zc = np.r_[C, AIM_Z] - p
        zc /= np.linalg.norm(zc)
        x0 = np.cross(zc, [0.0, 0.0, 1.0])
        x0 /= np.linalg.norm(x0)
        j1 = float(np.arctan2(p[1], p[0]))
        best = None
        for roll in range(0, 360, 30):
            a_ = np.radians(roll)
            xc = np.cos(a_) * x0 + np.sin(a_) * np.cross(zc, x0)
            T_opt = np.eye(4)
            T_opt[:3, :3] = np.c_[xc, np.cross(zc, xc), zc]
            T_opt[:3, 3] = p
            for s0 in (seed, np.r_[j1, seed[1:]]):
                q, ok = pp.lite6_ik_6dof(T_opt @ np.linalg.inv(X), s0)
                if not ok:
                    continue
                q = pp.unwind(q, seed)
                lim = [abs(q[k]) <= l for k, l in pp.UNWIND_LIMITS.items()]
                if not (pp.within_limits(q) and all(lim) and abs(q[5]) < np.radians(178)
                        and abs(pp.wrap(q[0] - j1)) < np.radians(60)):
                    continue
                cost = float(np.sum(np.abs(q - seed)))
                if (best is None or cost < best[0]) and valid(q):
                    best = (cost, q, roll)
        if best is not None:
            return best[1], f'giro {best[2]}°, a {100 * off_m:.0f} cm y {100 * h:.0f} cm de alto'
    return None, None


def capture(name):
    """BGR + mediana de 6 profundidades + T_base_opt."""
    spin(1.5)
    st['depths'] = []
    while len(st['depths']) < 6:
        spin(0.05)
    deps = []
    for m in st['depths'][:6]:
        deps.append(np.frombuffer(m.data, np.float32).reshape(m.height, m.width))
    dep = np.nanmedian(np.stack(deps), axis=0)
    bgr = to_bgr(*image_to_numpy(st['img']))
    cv2.imwrite(OUT + name + '.jpg', bgr)
    T = pp.lite6_fk(q_now()) @ X
    return bgr, dep, T


q0 = q_now()
dirs = {'+x': (1, 0), '-x': (-1, 0), '+y': (0, 1), '-y': (0, -1)}
plan, seed = {}, q0
for k, dxy in dirs.items():
    q, off = view(dxy, seed)
    print(f'vista {k}: ' + (f'IK OK ({off}) q {np.round(np.degrees(q), 1).tolist()}' if q is not None else 'SIN VISTA'))
    if q is not None:
        plan[k] = q
if not a.go:
    raise SystemExit(0)

while 'info' not in st:
    spin(0.1)
K = np.array(st['info'].k).reshape(3, 3)
P, H = [], []                                          # puntos (base, corregidos) y tono de cada punto
for k, q in plan.items():
    move(q)
    bgr, dep, T = capture('vista_' + k.replace('+', 'p').replace('-', 'm'))
    v, u = np.mgrid[0:dep.shape[0]:2, 0:dep.shape[1]:2]
    d = dep[::2, ::2]
    ok = np.isfinite(d) & (d > 0.2) & (d < 1.0)
    z = d[ok]
    pc = np.c_[(u[ok] - K[0, 2]) * z / K[0, 0], (v[ok] - K[1, 2]) * z / K[1, 1], z]
    Tcb, nc = board_pose(bgr, K)
    if Tcb is None:
        print(f'vista {k}: no veo el ChArUco ({nc} esquinas), uso el hand-eye')
        pb = correct(dm.transform(T, pc))
    else:
        T_reg = T_BASE_BOARD @ np.linalg.inv(Tcb)       # cámara -> base por el tablero
        hb = correct(dm.transform(T, np.zeros((1, 3))))[0]
        print(f'vista {k}: ChArUco {nc} esquinas; cámara por tablero vs por hand-eye: '
              f'{1000 * np.linalg.norm(T_reg[:3, 3] - hb):.1f} mm')
        pb = dm.transform(T_reg, pc)
    np.savez_compressed(OUT + 'nube_' + k.replace('+', 'p').replace('-', 'm') + '.npz', pts=pb, bgr=bgr)
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)[::2, ::2][ok]
    near = np.hypot(pb[:, 0] - C[0], pb[:, 1] - C[1]) < 0.09
    P.append(pb[near])
    H.append(hsv[near])
    print(f'vista {k}: {near.sum()} puntos cerca de la torre ({100 * np.isfinite(dep).mean():.0f} % válidos)', flush=True)
move(q0)
tower_obstacle(False)
P, H = np.vstack(P), np.vstack(H)

# mesa: anillo 50-85 mm alrededor del centro
r = np.hypot(P[:, 0] - C[0], P[:, 1] - C[1])
mesa = float(np.median(P[(r > 0.05) & (r < 0.085), 2]))
hz = P[:, 2] - mesa
s = a.size
res = []
img = np.full((700, 700, 3), 245, np.uint8)
S, O = 4000.0, np.array([350, 350])                   # px/m, origen = C
to_px = lambda xy: (O + np.array([(xy[0] - C[0]), -(xy[1] - C[1])]) * S).astype(int)  # noqa: E731
for i, col in enumerate(colores[:a.pisos]):
    hue = cs.HUE_CENTERS[col]
    dh = np.abs(((H[:, 0].astype(float) - hue) + 90) % 180 - 90)
    m = (dh < 12) & (H[:, 1] > 90) & (hz > i * s + 0.003) & (hz < (i + 1) * s + 0.004)
    pts = P[m]
    if len(pts) < 80:
        print(f'piso {i + 1} ({col}): pocos puntos ({len(pts)})')
        continue
    # descarta puntos sueltos: los más lejanos de la mediana
    med = np.median(pts[:, :2], axis=0)
    pts = pts[np.hypot(pts[:, 0] - med[0], pts[:, 1] - med[1]) < 0.75 * s]
    (cx, cy), (w, h), ang = cv2.minAreaRect((pts[:, :2] * 1e5).astype(np.float32))
    cx, cy, w, h = cx / 1e5, cy / 1e5, w / 1e5, h / 1e5
    top = float(np.percentile(hz[m], 95))
    res.append(dict(piso=i + 1, color=col, x=cx, y=cy, giro=((ang + 45) % 90) - 45, ancho=w, largo=h, top=top,
                    n=len(pts)))
    box = cv2.boxPoints(((cx, cy), (w, h), ang))
    cv2.polylines(img, [np.array([to_px(p) for p in box])], True,
                  {'amarillo': (0, 200, 230), 'rojo': (30, 30, 220), 'celeste': (220, 140, 30)}.get(col, (0, 0, 0)), 2)
    for p in pts[::5]:
        cv2.circle(img, tuple(to_px(p)), 1, (150, 150, 150), -1)

cv2.drawMarker(img, tuple(to_px(C)), (0, 0, 0), cv2.MARKER_CROSS, 30, 2)
cv2.putText(img, f'destino ({1000 * C[0]:.0f}, {1000 * C[1]:.0f}) mm  |  1 cuadro = 5 mm', (10, 25),
            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 1)
for g in range(-60, 61, 5):
    c_ = (200, 200, 200) if g % 30 else (160, 160, 160)
    cv2.line(img, (int(O[0] + g / 1000 * S), 40), (int(O[0] + g / 1000 * S), 690), c_, 1)
    cv2.line(img, (10, int(O[1] + g / 1000 * S)), (690, int(O[1] + g / 1000 * S)), c_, 1)
cv2.imwrite(OUT + 'planta.png', img)

print(f'\nmesa medida a z = {1000 * mesa:+.1f} mm (alturas relativas a ella)')
b = res[0] if res and res[0]['piso'] == 1 else None
for c in res:
    dx, dy = 1000 * (c['x'] - C[0]), 1000 * (c['y'] - C[1])
    line = (f'piso {c["piso"]} {c["color"]:9s}: centro ({1000 * c["x"]:.1f}, {1000 * c["y"]:.1f}) mm | vs destino '
            f'({dx:+.1f}, {dy:+.1f}) = {np.hypot(dx, dy):.1f} mm | giro {c["giro"]:+.1f}° | huella '
            f'{1000 * c["ancho"]:.1f} x {1000 * c["largo"]:.1f} mm | cara a {1000 * c["top"]:.1f} mm '
            f'(esperado {30 * c["piso"]}) | {c["n"]} pts')
    if b is not None and c is not b:
        bx, by = 1000 * (c['x'] - b['x']), 1000 * (c['y'] - b['y'])
        line += f' | vs base ({bx:+.1f}, {by:+.1f}) = {np.hypot(bx, by):.1f} mm'
    print(line)
print('planta:', OUT + 'planta.png')
