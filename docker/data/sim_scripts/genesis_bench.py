#!/usr/bin/env python3
"""Cuántos Lite 6 en paralelo aguanta la GPU para entrenar, sin y con la ZED 2i. Sin ROS ni robot.

    python3 genesis_bench.py                        # barrido completo (dentro del contenedor sim-genesis)
    python3 genesis_bench.py --quick                # pocas configuraciones
    python3 genesis_bench.py --one 256 160 90       # una sola: entornos ancho alto (0 0 = sin cámara)

Cada paso de control son 5 pasos de física de 10 ms (20 Hz) y una imagen RGB-D por robot, con la óptica y el
montaje de la ZED 2i. Los brazos se mueven al azar cerca de READY y los cubos parten de un lugar distinto en cada
copia. "entrenar" agrega lo que cuesta aprender: guarda 24 pasos en la GPU y hace 5 épocas x 4 lotes sobre una red
(CNN pequeña + MLP). Mide costo, no aprendizaje: no hay tarea ni recompensa.
Cada configuración corre en otro proceso, así una que se queda sin memoria no afecta al resto.
"""
import argparse
import json
import os
import subprocess
import sys
import time

DECIMATION, HORIZON, EPOCHS, MINIBATCHES = 5, 24, 5, 4


def smi(q):
    out = subprocess.run(['nvidia-smi', f'--query-gpu={q}', '--format=csv,noheader,nounits'],
                         capture_output=True, text=True).stdout.strip().splitlines()
    return out[0] if out else ''


def used_mb():
    return float(smi('memory.used'))


def run_one(n, w, h, image=''):
    base = used_mb()
    import numpy as np
    import torch
    from ament_index_python import get_package_share_directory
    from lite6_handeye import genesis_scene as G, sim_camera
    share = get_package_share_directory('lite6_handeye')
    X, T_eef_link = sim_camera.true_transforms(list(sim_camera.ZED_X_PRIOR), [0.0] * 6)
    world = G.load_world(os.path.join(share, 'sim', 'worlds', 'pick_place.sdf'))
    pieces = G.select_pieces(world, ['cube_1', 'cube_2', 'cube_3'])
    cam = w > 0
    t0 = time.perf_counter()
    sim = G.GenesisSim(G.urdf_for_genesis(G.robot_description(T_eef_link, zed=True)), world, pieces,
                       backend='cuda', n_envs=n, batch_render=cam,
                       cameras={'zed': (w, h, sim_camera.ZED_2I['hfov'])} if cam else {})
    dev = sim.gs.device
    torch.manual_seed(0)
    ready = torch.tensor(G.READY, device=dev, dtype=torch.float32)
    for i, p in enumerate(sim.pieces.values()):       # delante de la cámara, sin tocarse entre sí
        pos = torch.rand(n, 3, device=dev) * 0.05
        pos[:, 0] += 0.24
        pos[:, 1] += -0.13 + 0.10 * i
        pos[:, 2] = G.PIECE_SIZE / 2
        p.set_pos(pos)
    if cam:
        zed = sim.cameras['zed']
        zed.attach(sim.eef, X @ G.T_OPTICAL_GL)

    def observe():
        q = torch.cat([sim.robot.get_dofs_position(sim.dofs), sim.robot.get_dofs_velocity(sim.dofs)]
                      + [p.get_pos() for p in sim.pieces.values()], dim=-1).float()
        if not cam:
            return q, None
        zed.move_to_attach()
        rgb, depth, _, _ = zed.render(rgb=True, depth=True)
        rgb, depth = torch.as_tensor(rgb, device=dev)[..., :3], torch.as_tensor(depth, device=dev)
        d8 = (depth.reshape(n, h, w, 1).clamp(0, 2) * 127.5).to(torch.uint8)
        return q, torch.cat([rgb.reshape(n, h, w, 3).to(torch.uint8), d8], dim=-1)

    zero = torch.zeros(n, 6, device=dev)

    def control(a):
        target = ready + 0.25 * torch.tanh(a)
        for _ in range(DECIMATION):
            sim.robot.control_dofs_position_velocity(target, zero, sim.dofs)
            sim.step()

    def sync():
        torch.cuda.synchronize()
        return time.perf_counter()

    for _ in range(3):                                # compila los kernels
        control(torch.randn(n, 6, device=dev))
        q, img = observe()
    build = sync() - t0
    out = dict(n=n, w=w, h=h, arranque_s=round(build, 1))
    if cam:
        f = img.float()
        # si no hay contraste o todas las copias ven lo mismo, el render no sirve
        out['contraste'] = round(float(f[..., :3].std()), 1)
        out['entre_copias'] = round(float((f[0] - f[-1]).abs().mean()), 2) if n > 1 else None
        if image:
            import cv2
            k = min(n, 6)
            rows = [np.hstack(list(img[:k, ..., :3].cpu().numpy()[..., ::-1])),
                    np.hstack(list(np.repeat(img[:k, ..., 3:].cpu().numpy(), 3, axis=-1)))]
            cv2.imwrite(image, np.vstack(rows))
    a = torch.randn(n, 6, device=dev)

    def timed(fn, seconds=6.0):
        k, t = 0, sync()
        while True:
            fn(k)
            k += 1
            if (k >= 5 or n >= 4096) and sync() - t > seconds:
                return n * k / (sync() - t)

    def rollout(k):
        control(a.roll(k, 0) if n > 1 else a)
        observe()

    out['simular'] = round(timed(rollout))            # pasos de control / s, sumando todas las copias
    peak = used_mb()
    out['vram_sim_mb'] = round(peak - base)

    nn = torch.nn
    if cam:
        cnn = nn.Sequential(nn.Conv2d(4, 32, 8, 4), nn.ELU(), nn.Conv2d(32, 64, 4, 2), nn.ELU(),
                            nn.Conv2d(64, 64, 3, 1), nn.ELU(), nn.AdaptiveAvgPool2d((4, 4)), nn.Flatten()).to(dev)
    mlp = nn.Sequential(nn.Linear(q.shape[1] + (1024 if cam else 0), 256), nn.ELU(), nn.Linear(256, 128), nn.ELU(),
                        nn.Linear(128, 7)).to(dev)
    params = list(mlp.parameters()) + (list(cnn.parameters()) if cam else [])
    opt = torch.optim.Adam(params, 3e-4)

    def net(q, img):
        if img is not None:
            q = torch.cat([q, cnn(img.permute(0, 3, 1, 2).float() / 255.0)], dim=-1)
        return mlp(q)

    qs = torch.zeros(HORIZON, n, q.shape[1], device=dev)
    ims = torch.zeros(HORIZON, n, h, w, 4, dtype=torch.uint8, device=dev) if cam else None

    def iteration():
        with torch.no_grad():
            for t in range(HORIZON):
                qs[t], im = observe()
                if cam:
                    ims[t] = im
                y = net(qs[t], im)
                control(y[:, :6] + torch.randn_like(y[:, :6]))
        fq, fi = qs.flatten(0, 1), ims.flatten(0, 1) if cam else None
        for _ in range(EPOCHS):
            for idx in torch.randperm(HORIZON * n, device=dev).chunk(MINIBATCHES):
                loss = net(fq[idx], fi[idx] if cam else None).square().mean()
                opt.zero_grad(set_to_none=True)
                loss.backward()
                opt.step()

    iteration()
    t, k = sync(), 0
    while k < 2 or sync() - t < 8.0:
        iteration()
        k += 1
    out['entrenar'] = round(HORIZON * n * k / (sync() - t))
    out['vram_mb'] = round(max(peak, used_mb()) - base)
    out['vram_libre_mb'] = round(float(smi('memory.total')) - used_mb())
    out['temp_c'] = float(smi('temperature.gpu'))
    out['finito'] = bool(torch.isfinite(sim.robot.get_dofs_position(sim.dofs)).all())
    print('RESULT ' + json.dumps(out), flush=True)


FULL = [(n, 0, 0) for n in (64, 256, 1024, 2048, 4096, 8192)] + \
       [(n, w, h) for w, h in ((128, 72), (160, 90), (320, 180)) for n in (16, 64, 128, 256, 512, 1024)]
QUICK = [(256, 0, 0), (2048, 0, 0), (64, 160, 90), (256, 160, 90)]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--one', nargs=3, type=int, metavar=('N', 'ANCHO', 'ALTO'))
    ap.add_argument('--quick', action='store_true')
    ap.add_argument('--image', default='', help='con --one: guarda lo que ven las primeras copias (RGB y profundidad)')
    ap.add_argument('--out', default='/tmp/genesis_bench', help='carpeta de resultados')
    ap.add_argument('--timeout', type=float, default=420)
    a = ap.parse_args()
    if a.one:
        return run_one(*a.one, a.image)
    os.makedirs(a.out, exist_ok=True)
    gpu = smi('name,memory.total,driver_version')
    print(f'GPU: {gpu}; ya ocupados {used_mb():.0f} MB por otros programas')
    print(f"{'entornos':>8} {'cámara':>8} {'simular/s':>10} {'entrenar/s':>10} {'VRAM MB':>8} {'libre MB':>8} {'°C':>4}")
    rows, failed = [], set()
    for n, w, h in QUICK if a.quick else FULL:
        if (w, h) in failed:                          # con menos copias ya no alcanzó
            continue
        log = os.path.join(a.out, f'{n}_{w}x{h}.log')
        cmd = [sys.executable, os.path.abspath(__file__), '--one', str(n), str(w), str(h)]
        if w:
            cmd += ['--image', os.path.join(a.out, f'{n}_{w}x{h}.png')]
        with open(log, 'w') as f:
            try:
                rc = subprocess.run(cmd, stdout=f, stderr=subprocess.STDOUT, timeout=a.timeout).returncode
            except subprocess.TimeoutExpired:
                rc = 'tiempo agotado'
        text = open(log).read()
        res = next((json.loads(s[7:]) for s in text.splitlines() if s.startswith('RESULT ')), None)
        cam = f'{w}x{h}' if w else 'no'
        if res is None:
            failed.add((w, h))
            why = 'sin memoria' if 'out of memory' in text.lower() else f'falló ({rc})'
            rows.append(dict(n=n, w=w, h=h, error=why))
            print(f'{n:>8} {cam:>8}   {why}, ver {log}', flush=True)
            if not smi('name'):
                print('La GPU dejó de responder: se detiene la prueba.')
                break
            continue
        rows.append(res)
        print(f"{n:>8} {cam:>8} {res['simular']:>10} {res['entrenar']:>10} {res['vram_mb']:>8} "
              f"{res['vram_libre_mb']:>8} {res['temp_c']:>4.0f}", flush=True)
        time.sleep(2)
    with open(os.path.join(a.out, 'resultados.json'), 'w') as f:
        json.dump(dict(gpu=gpu, filas=rows), f, indent=1)


if __name__ == '__main__':
    sys.exit(main())
