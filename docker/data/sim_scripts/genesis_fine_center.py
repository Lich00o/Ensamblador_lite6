#!/usr/bin/env python3
"""Centrado fino de la ventosa sobre el cubo, solo con color. Mide el error contra la pose exacta de Genesis.

1. La red (genesis_train_zed.py) lleva el brazo hacia el cubo pedido y estima dónde está.
2. El robot se detiene con la punta sobre esa estimación, saca una foto de 1920x1080, gira la muñeca 180° y saca
   otra. En cada una `piece_detector` ajusta la silueta del cubo. Al girar, el error de montaje de la cámara
   desplaza la medida en sentido contrario, así que el promedio lo cancela.
3. Baja al centro medido.

    genesis_fine_center.py --out /data --episodes 25 --mount 0,0 --robot 0
La cámara sale de zed2i_camera.yaml (lite6_handeye.zed_camera); --intrinsics usa otro camera_info. Las
fotos se simulan con esa óptica y el detector la usa. Con --ignore-center las fotos llevan el centro óptico real pero
el detector supone el centro de la imagen: muestra cuánto cuesta no usar los intrínsecos.
--mount: error de montaje/calibración de la cámara (± mm, ± grados). --robot: error del brazo en cada parada (mm,
radio máximo), que ni la red ni el detector conocen.
"""
import argparse
import csv
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import genesis_train_zed as T  # noqa: E402

HUES = {'verde': 60, 'rojo': 0, 'amarillo': 26}       # tono HSV de OpenCV
CAM_Z = 0.24                                          # altura de la cámara sobre la mesa en las fotos


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--out', default='/data')
    ap.add_argument('--envs', type=int, default=4)
    ap.add_argument('--episodes', type=int, default=25)
    ap.add_argument('--mount', default='0,0')
    ap.add_argument('--robot', type=float, default=0.0)
    ap.add_argument('--intrinsics', default='')
    ap.add_argument('--ignore-center', action='store_true')
    ap.add_argument('--tag', default='')
    ap.add_argument('--seed', type=int, default=7)
    a = ap.parse_args()
    import cv2
    from lite6_handeye import genesis_scene as G, piece_detector as det, pick_place as pp, zed_camera
    from lite6_handeye.person_tracker import lite6_fk, lite6_ik_6dof
    # los umbrales de verde de piece_detector son para los cubos impresos (verde claro); el del simulador es más
    # oscuro y satura más que el marco verde de la mesa (S ~190 contra ~166). Solo cambia en esta prueba
    det.GREEN_MIN_VAL, det.GREEN_MIN_SAT = 60, 178
    zed = zed_camera.ZedCamera()                      # ideal mientras no se cargue la cámara real
    if a.intrinsics:
        zed_camera.set_camera_info(zed, a.intrinsics)
    else:
        zed = zed_camera.load()
    print('MEDIDA ' + zed.describe().replace('\n', '; '), flush=True)
    if abs(zed.K[1, 1] / zed.K[0, 0] - 1) > 0.002:
        raise SystemExit('fx y fy distintos: el simulador usa píxeles cuadrados')
    hfov = 2 * np.arctan(zed_camera.W / (2 * zed.K[0, 0]))
    center = zed.K[:2, 2] - zed_camera.ideal_K()[:2, 2]
    mm, deg = (float(v) for v in a.mount.split(','))
    T.Env.mount, T.Env.hd = (mm / 1000, np.radians(deg)), (1920, 1080, float(hfov))
    env = T.Env(a.envs, viewer=True, window=False)
    torch.manual_seed(a.seed)
    np.random.seed(a.seed)
    n, sim, cam, tcp_off = a.envs, env.sim, env.sim.cameras['hd'], float(env.tcp_local[2])
    env.reset()
    n_prop = env.state().shape[1]
    net = T.Policy(n_prop).to(env.dev).eval()
    st = T.load(net, T.pick_weights(a.out), env, n_prop)
    K, D = G.camera_K(1920, 1080, hfov), np.zeros(5)
    if not a.ignore_center:
        K[:2, 2] += center
    size = G.PIECE_SIZE
    slip = np.zeros((n, 3))                           # error del brazo en la parada actual

    def new_slip():
        v = np.random.normal(size=(n, 3))
        v *= (np.random.uniform(0, 1, n) ** (1 / 3) / np.linalg.norm(v, axis=1))[:, None]
        slip[:] = a.robot / 1000 * v

    def solve(xyz, yaw, seed):
        q, ok = lite6_ik_6dof(pp.tcp_to_eef(pp.topdown_tcp(xyz, yaw), tcp_off), seed, max_iter=200,
                              tol_pos=1e-5, tol_rot=1e-5)
        return q, ok

    def move(goal, steps):
        """Interpola en articulaciones hasta `goal` (n, 6) y espera a que se asiente."""
        start = env.q_cmd.cpu().numpy().astype(float)
        for k in range(steps + 8):
            s = min(1.0, (k + 1) / steps)
            s = s * s * (3 - 2 * s)
            env.q_cmd = torch.as_tensor(start + s * (goal - start), device=env.dev, dtype=torch.float32)
            for _ in range(T.DECIMATION):
                sim.robot.control_dofs_position_velocity(env.q_cmd, torch.zeros_like(env.q_cmd), sim.dofs)
                sim.step()

    def go(xyz, yaw, steps):
        """Lleva la punta a xyz (lo que el robot cree); la punta real queda corrida `slip`. -> (n,) alcanzable."""
        new_slip()
        q0 = env.q_cmd.cpu().numpy().astype(float)
        q, good = q0.copy(), np.zeros(n, bool)
        for i in range(n):
            s, ok = solve(xyz[i] + slip[i], yaw[i], q0[i])
            if ok:
                q[i], good[i] = s, True
        move(q, steps)
        return good

    def photo():
        M = env.to_T(sim.eef.get_pos().cpu().numpy().astype(float), sim.eef.get_quat().cpu().numpy().astype(float))
        cam.set_pose(transform=M @ env.offset)
        rgb = np.asarray(cam.render(rgb=True)[0])[..., :3].reshape(n, 1080, 1920, 3).astype(np.float32)
        if center.any():                              # la foto como la entrega una cámara con ese centro óptico
            M2 = np.array([[1, 0, center[0]], [0, 1, center[1]]], np.float32)
            rgb = np.stack([cv2.warpAffine(v, M2, (1920, 1080), borderMode=cv2.BORDER_REPLICATE) for v in rgb])
        gain = np.random.uniform(0.9, 1.1, (n, 1, 1, 1)) * np.random.uniform(0.97, 1.03, (n, 1, 1, 3))
        rgb = np.clip(rgb * gain + np.random.normal(0, 3, rgb.shape), 0, 255).astype(np.uint8)
        return rgb[..., ::-1]

    def measure(bgr, xyz, yaw, guess, goal):
        """Centro (x, y) del cubo pedido según lo que el robot sabe: su pose comandada y la calibración nominal."""
        X = pp.tcp_to_eef(pp.topdown_tcp(xyz, yaw), tcp_off) @ env.X
        img = cv2.GaussianBlur(bgr, (5, 5), 0)
        found = det.detect_cubes_diff(img, None, X, K, D, list(guess), [0.06, 0.06], size, 0.0, min_sat=120 if T.COLORS[goal] != 'verde' else 255,
                                      hue=HUES[T.COLORS[goal]], max_residual_px=4.0)
        found.sort(key=lambda f: np.hypot(f['x'] - guess[0], f['y'] - guess[1]))
        return np.array([found[0]['x'], found[0]['y']]) if found else None

    rows = []
    for ep in range(a.episodes):
        env.reset()
        h, guess = None, None
        with torch.no_grad():
            for t in range(T.T_EP):                   # 1. acercamiento con la red
                prop, im = env.state(), env.image()
                y, aux, _, h = net(im[None].float() / 255, prop[None], env.cam_nom[None], h)
                guess = (aux[0] / 5).cpu().numpy().astype(float)
                z = env.tcp[:, 2].cpu().numpy()
                act = y[0].float()
                act[torch.as_tensor(z < 0.17, device=env.dev)] = 0      # ya está cerca: se queda esperando
                env.act(act)
                if (z < 0.17).all():
                    break
        truth = env.target.cpu().numpy().astype(float)
        goal = env.goal.tolist()
        q = env.q_cmd.cpu().numpy().astype(float)
        yaw = np.array([np.arctan2(*(lite6_fk(v)[[1, 0], 0])) for v in q])
        up = CAM_Z + float(env.X[2, 3]) - tcp_off     # punta cuando la cámara está a CAM_Z (mira hacia abajo)
        above = np.c_[guess[:, :2], np.full(n, up)]
        turn = np.where(np.abs(q[:, 5] + np.pi) < np.abs(q[:, 5] - np.pi), -1.0, 1.0) * np.pi
        meas = []
        for k, w in enumerate((yaw, yaw + turn)):     # 2. dos fotos, muñeca a 0 y 180°
            ok = go(above, w, 25 if k == 0 else 40)
            pics = photo()
            meas.append([measure(pics[i], above[i], w[i], guess[i, :2], goal[i]) if ok[i] else None for i in range(n)])
            if ep == 0:
                cv2.imwrite(os.path.join(a.out, f'fino_foto{k + 1}.jpg'), pics[0])
        both = [m1 is not None and m2 is not None for m1, m2 in zip(*meas)]
        final = np.array([(meas[0][i] + meas[1][i]) / 2 if both[i] else guess[i, :2] for i in range(n)])
        # sin medida no se baja: el robot se queda arriba y ese intento cuenta como "sin medir", no como agarre
        for i in range(n):
            if not both[i]:
                cv2.imwrite(os.path.join(a.out, f'sin_medir{a.tag}_{ep}_{i}.jpg'), pics[i])
        w = yaw + turn
        low = np.where(both, size, size + 0.03)
        go(np.c_[final, np.full(n, size + 0.03)], w, 25)    # 3. sobre el cubo y a bajar en recta
        go(np.c_[final, low], w, 15)
        env.state()
        tip = env.tcp.cpu().numpy().astype(float)
        for i in range(n):
            e = 1000 * (tip[i] - truth[i])
            one = 1000 * np.hypot(*(meas[0][i] - truth[i, :2])) if meas[0][i] is not None else np.nan
            avg = 1000 * np.hypot(*(final[i] - truth[i, :2])) if both[i] else np.nan
            rows.append([T.COLORS[goal[i]], 1000 * np.hypot(*(guess[i, :2] - truth[i, :2])), one, avg, *e,
                         np.hypot(e[0], e[1]), int(both[i])])
    f = os.path.join(a.out, f'centrado_fino{a.tag}.csv')
    with open(f, 'w', newline='') as fh:
        c = csv.writer(fh)
        c.writerow(['color', 'red_mm', 'una_foto_mm', 'dos_fotos_mm', 'x_mm', 'y_mm', 'z_mm', 'final_mm', 'medido'])
        c.writerows([[r[0]] + [f'{v:.3f}' for v in r[1:8]] + [r[8]] for r in rows])
    R = np.array([r[1:] for r in rows], float)
    seen = R[:, 7] > 0

    def show(name, v):
        v = v[np.isfinite(v)]
        print(f'MEDIDA {name}: n={len(v)}, mediana {np.median(v):.2f}, p90 {np.quantile(v, .9):.2f}, '
              f'p99 {np.quantile(v, .99):.2f}, máx {v.max():.2f} mm; <= 0.5 mm: {100 * (v <= .5).mean():.1f} %', flush=True)
    print(f"MEDIDA red it {st['it']}, montaje ±{mm} mm ±{deg}°, brazo {a.robot} mm, fx {K[0, 0]:.1f} cx {K[0, 2]:.1f} cy {K[1, 2]:.1f}; "
          f'cubo medido en las dos fotos: {100 * seen.mean():.1f} %')
    show('estimación de la red', R[:, 0])
    show('una foto', R[:, 1])
    show('dos fotos', R[:, 2])
    show('ventosa al apoyar (medidos)', R[seen, 6])
    return 0


if __name__ == '__main__':
    sys.exit(main())
