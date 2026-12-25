#!/usr/bin/env python3
"""¿Toma la red entrenada cubos de otros colores? Ciclo completo: la red lleva la ventosa, se enciende el vacío
(misma regla que el simulador: punta a <= 10 mm del centro y <= 6 mm de la cara) y el brazo levanta el cubo 8 cm.
--recolor convierte en la imagen cada color nuevo en el que la red conoce (no cambia la red).
Mide también la holgura cámara-antebrazo del recorrido, que la escena no choca por sí sola.
Uso: docker/start_train_zed_sim.sh pick --piece-colors verde:cian,rojo:naranja [--recolor] [--view]"""
import argparse
import os
import sys
import time

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import genesis_train_zed as T  # noqa: E402


def hsv(rgb):
    v, mn = rgb.amax(1), rgb.amin(1)
    d = (v - mn).clamp_min(1e-6)
    r, g, b = rgb.unbind(1)
    h = torch.where(v == r, ((g - b) / d) % 6, torch.where(v == g, (b - r) / d + 2, (r - g) / d + 4))
    return h * 30, d / v.clamp_min(1e-6), v           # tono 0-180, como OpenCV


def recolor(im, pairs, tol=7.0):
    """im uint8 (n, 4, H, W). pairs: [(rgb del color nuevo, rgb del color conocido)]."""
    x = im[:, :3].float() / 255
    h, s, v = hsv(x)
    out = x.clone()
    for src, dst in pairs:
        a, b = (torch.tensor([c], device=im.device).view(1, 3, 1, 1) for c in (src, dst))
        (h0, s0, v0), (h1, s1, v1) = hsv(a), hsv(b)
        dh = ((h - h0 + 90) % 180 - 90).abs()
        m = (dh <= tol) & (s > 0.35)
        s2, v2, h2 = (s * s1 / s0).clamp(0, 1), (v * v1 / v0).clamp(0, 1), (h1 / 30).expand_as(h)
        k = (torch.tensor([5.0, 3.0, 1.0], device=im.device).view(1, 3, 1, 1) + h2[:, None]) % 6
        new = v2[:, None] * (1 - s2[:, None] * torch.minimum(k, 4 - k).clamp(0, 1))
        out = torch.where(m[:, None], new, out)
    return torch.cat([(out * 255).to(torch.uint8), im[:, 3:]], 1)


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--out', default='/data')
    ap.add_argument('--piece-colors', default='', metavar='verde:cian,rojo:naranja')
    ap.add_argument('--recolor', action='store_true')
    ap.add_argument('--envs', type=int, default=8)
    ap.add_argument('--episodes', type=int, default=8)
    ap.add_argument('--view', action='store_true', help='un robot en una ventana, sin fin')
    a = ap.parse_args()
    from lite6_handeye import genesis_scene as G, sim_camera as C
    from lite6_handeye.cube_survey import parse_piece_colors
    from lite6_handeye.self_collision import SelfCollision
    from lite6_handeye.transforms import inv_T
    new = parse_piece_colors(a.piece_colors)
    T.Env.colors = {T.NAMES[T.COLORS.index(k)]: v for k, v in new.items()}
    pairs = [(G.COLORS[v], G.COLORS[k]) for k, v in new.items()] if a.recolor else []
    n = 1 if a.view else a.envs
    env = T.Env(n, viewer=True, window=a.view)
    urdf = G.robot_description(env.X @ inv_T(C.T_LINK_OPTICAL), zed=True)
    body = [SelfCollision.from_urdf(urdf, spacing=0.008, box_center=list(C.ZED_BOX_CENTER), box_size=b)
            for b in ([0.175, 0.030, 0.043], list(C.ZED_BOX_SIZE))]
    env.reset()
    n_prop = env.state().shape[1]
    net = T.Policy(n_prop).to(env.dev).eval()
    T.load(net, T.pick_weights(a.out), env, n_prop)
    if not a.view:
        torch.manual_seed(777)
        np.random.seed(777)
    solver, eef = env.sim.scene.rigid_solver, env.sim.eef.idx
    rows, qs, ep = [], [], 0
    while (env.sim.scene.viewer.is_alive() if a.view else ep < a.episodes):
        env.reset()
        if a.view:
            T.draw_grid(env)
        h, t0 = None, time.time()
        for t in range(T.T_EP):
            prop, im = env.state(), env.image()
            im = recolor(im, pairs) if pairs else im
            y, _, _, h = net(im[None].float() / 255, prop[None], env.cam_nom[None], h)
            env.act(y[0].float())
            if t % 16 == 0:
                qs.append(env.q_cmd.cpu().numpy())
            if a.view:
                time.sleep(max(0.0, t0 + (t + 1) * T.DECIMATION * env.sim.dt - time.time()))
        env.state()
        top = env.cubes + torch.tensor([0, 0, G.PIECE_SIZE / 2], device=env.dev)
        d = env.tcp[:, None] - top
        r = d[..., :2].norm(dim=-1)
        near = torch.where(d[..., 2].abs() <= 0.006, r, 9.0)
        hit, which = near.min(1)
        z0, held = env.cubes[..., 2].clone(), []
        for i in range(n):
            if hit[i] <= 0.010:
                held.append((i, env.pieces[which[i]].base_link.idx))
                solver.add_weld_constraint(eef, held[-1][1], envs_idx=[i])
        goal_z = env.tcp[:, 2] + 0.08
        for _ in range(35):                           # sube recto
            env.state()
            e = torch.zeros(n, 6, device=env.dev)
            e[:, 2] = (goal_z - env.tcp[:, 2]).clamp(-0.004, 0.004)
            e[:, 3:] = 0.3 * env.level()
            env.act(env.ik(e) / T.A_SCALE)
        env.state()
        up = env.cubes[..., 2] - z0
        for i, k in held:
            solver.delete_weld_constraint(eef, k, envs_idx=[i])
        for i in range(n):
            g = int(env.goal[i])
            ok = bool(up[i, g] > 0.05)
            other = any(up[i, j] > 0.05 for j in range(3) if j != g)
            rows.append((g, 1000 * float(r[i, g]), ok, other))
            if a.view:
                print(f'{T.shown(g)}: a {rows[-1][1]:.1f} mm del centro -> '
                      + ('TOMADO' if ok else 'tomó OTRO cubo' if other else 'no lo tomó'), flush=True)
        if a.view:
            time.sleep(1.5)
        ep += 1
    if a.view:
        return
    print(f'MEDIDA {"con" if pairs else "sin"} conversión de color, {len(rows)} intentos')
    for g in range(3):
        k = [x for x in rows if x[0] == g]
        e = np.array([x[1] for x in k])
        print(f'MEDIDA   {T.shown(g)}: tomado {sum(x[2] for x in k)}/{len(k)}, tomó otro cubo {sum(x[3] for x in k)}, '
              f'distancia al centro mediana {np.median(e):.1f}, máx {e.max():.1f} mm, a < 2 mm {100 * (e < 2).mean():.0f} %')
    Q = np.concatenate(qs)
    Q = Q[np.random.default_rng(0).permutation(len(Q))[:200]]
    for name, sc in zip(('cuerpo de la ZED', 'con margen de seguridad'), body):
        c = np.array([1000 * sc.clearance(q)[0] for q in Q])
        print(f'MEDIDA holgura cámara-brazo ({name}): mín {c.min():.0f}, mediana {np.median(c):.0f} mm; J6 entre '
              f'{np.degrees(Q[:, 5].min()):.0f}° y {np.degrees(Q[:, 5].max()):.0f}°')


if __name__ == '__main__':
    main()
