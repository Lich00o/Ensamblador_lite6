#!/usr/bin/env python3
"""Entrena en Genesis una política que lleva la ventosa al cubo del color pedido mirando con la ZED 2i.

Lo lanza docker/start_train_zed_sim.sh (sin ROS ni red: no puede mover el robot real).

- Recorrido: empieza con la cámara a la altura del barrido (30-43.5 cm sobre la mesa) y baja hasta el cubo.
- Profundidad: solo desde donde la ZED 2i mide (el mínimo varía entre 20 y 32 cm); en 1 de cada 3 episodios no hay
  ninguna. De cerca la red termina con el color y lo que recuerda del principio.
- Entrada: imagen RGB-D 160x90 de la ZED (montada en la muñeca), articulaciones, posición del TCP y color pedido.
- Salida: incremento de las 6 articulaciones, a 20 Hz. Cabeza auxiliar: posición del cubo pedido en la base.
- Método: DAgger. Un experto que conoce la pose exacta de los cubos etiqueta cada estado; la red maneja el brazo
  y aprende a imitarlo solo con lo que ve. Es recurrente (GRU) porque al bajar el cubo sale de la imagen.
- Variación por episodio: posición y giro de los cubos, pose inicial, montaje de la cámara (1.5 mm, 0.3°),
  dirección de la luz (cada cara del cubo se aclara u oscurece distinto), brillo, contraste, balance de color,
  desenfoque, ruido y huecos de profundidad.
- Centrado: al terminar el episodio (4 s), la punta está a < 2 mm del centro de la cara superior del cubo pedido
  y a < 2 mm en altura. Se mide en copias que maneja la red sola, con escenas nuevas cada vez. No se simula el agarre
  (la ventosa simulada agarra con hasta 10 mm de desvío).

En --out quedan last.pt (se reanuda solo), best.pt, progreso.csv, resumen.md, vista.png y vista.mp4.
"""
import argparse
import copy
import csv
import json
import os
import signal
import subprocess
import sys
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

W, H, T_EP, DECIMATION = 160, 90, 80, 5
VIEW_Z = (0.30, 0.435)                            # altura inicial de la cámara (m); survey_view_m = 0.435
A_SCALE = 0.06                                    # rad por paso de control (1.2 rad/s)
XY_TOL, Z_TOL = 0.002, 0.002
NAMES, COLORS = ['cube_1', 'cube_2', 'cube_3'], ['verde', 'rojo', 'amarillo']


class Policy(nn.Module):
    def __init__(self, n_prop, hidden=384):
        super().__init__()
        self.cnn = nn.Sequential(nn.Conv2d(6, 32, 5, 2, 2), nn.ELU(), nn.Conv2d(32, 64, 3, 2, 1), nn.ELU(),
                                 nn.Conv2d(64, 64, 3, 1, 1), nn.ELU(), nn.Conv2d(64, 64, 3, 2, 1), nn.ELU())
        self.keys = nn.Conv2d(64, 32, 1)
        self.flat = nn.Sequential(nn.Conv2d(64, 16, 1), nn.ELU(), nn.Flatten(), nn.LazyLinear(192), nn.ELU())
        # en cada imagen: posición de los 3 cubos en el marco de la cámara y si se ven
        self.see = nn.Sequential(nn.Linear(192 + 64, 192), nn.ELU(), nn.Linear(192, 12))
        self.inp = nn.Sequential(nn.Linear(192 + 64 + n_prop + 7, 384), nn.LayerNorm(384), nn.ELU())
        self.gru = nn.GRU(384, hidden)
        self.act = nn.Sequential(nn.Linear(hidden + n_prop + 3, 256), nn.ELU(), nn.Linear(256, 6))
        self.aux = nn.Sequential(nn.Linear(hidden, 128), nn.ELU(), nn.Linear(128, 3))
        v, u = torch.meshgrid(torch.linspace(-1, 1, H), torch.linspace(-1, 1, W), indexing='ij')
        self.register_buffer('uv', torch.stack([u, v])[None], persistent=False)

    def forward(self, img, prop, cam, h=None):
        """img: (T, N, 4, H, W) en [0, 1]; prop: (T, N, n_prop); cam: (T, N, 3, 4) pose nominal
        de la cámara en la base. -> acción, cubo pedido en la base (x5), cubos por imagen, estado."""
        t, n = img.shape[:2]
        x = img.flatten(0, 1) * 2 - 1
        f = self.cnn(torch.cat([x, self.uv.expand(t * n, -1, -1, -1)], 1))
        with torch.autocast('cuda', enabled=False):
            p = self.keys(f.float())                  # softmax espacial: dónde está cada rasgo, subpíxel
            s = p.flatten(2).softmax(-1).view_as(p)
            gx = torch.linspace(-1, 1, p.shape[3], device=p.device)
            gy = torch.linspace(-1, 1, p.shape[2], device=p.device)
            k = torch.cat([(s.sum(2) * gx).sum(-1), (s.sum(3) * gy).sum(-1)], -1)
        feat = torch.cat([self.flat(f).float(), k], -1)
        see = self.see(feat).view(t, n, 3, 4).float()
        with torch.autocast('cuda', enabled=False):   # el cubo pedido, llevado a la base con la cinemática
            goal = prop[..., -3:]
            sel = (see.detach() * goal[..., None]).sum(2)
            tcp = prop[..., 12:15]
            est = 5 * ((cam[..., :3] @ (sel[..., :3, None] / 5))[..., 0] + cam[..., 3])
            vis = torch.sigmoid(sel[..., 3:])
            extra = torch.cat([est * vis, (est - tcp) * vis, vis], -1)
        z = self.inp(torch.cat([feat, prop.flatten(0, 1), extra.flatten(0, 1)], -1)).view(t, n, -1)
        z, h = self.gru(z, h)
        aux = self.aux(z).float()
        return self.act(torch.cat([z, prop, 4 * (aux.detach() - tcp)], -1)), aux, see, h


class Env:
    mount = (0.0015, np.radians(0.3))             # error de montaje de la cámara por episodio (m, rad)
    colors = {}                                   # {pieza: color}: otro color que el entrenado, para probar
    hd = None                                     # cámara extra (ancho, alto, hfov), para el ajuste fino

    def __init__(self, n, viewer=False, window=True):
        """viewer: imágenes con el rasterizador del visor (otra iluminación que al entrenar), y su ventana."""
        from ament_index_python import get_package_share_directory
        from genesis.utils.geom import trans_quat_to_T
        from lite6_handeye import genesis_scene as G, sim_camera, sim_vacuum, zed_camera
        from lite6_handeye.transforms import inv_T
        self.G, self.n, self.to_T = G, n, trans_quat_to_T
        share = get_package_share_directory('lite6_handeye')
        self.X = zed_camera.load().X                  # ideal (CAD) mientras no haya calibración real
        T_eef_link = self.X @ inv_T(sim_camera.T_LINK_OPTICAL)
        world = G.load_world(os.path.join(share, 'sim', 'worlds', 'pick_place.sdf'))
        hfov = sim_camera.ZED_2I['hfov']
        self.sim = s = G.GenesisSim(
            G.urdf_for_genesis(G.robot_description(T_eef_link, zed=True)), world, G.select_pieces(world, NAMES, self.colors),
            backend='cuda', n_envs=n, batch_render=not viewer, viewer=viewer and window, env_spacing=1.3 if viewer else 0.0,
            cameras={'zed': (W, H, hfov), **({'hd': self.hd} if self.hd else {})})
        self.dev = s.gs.device
        self.tcp_local = torch.tensor([0.0, 0.0, sim_vacuum.TCP_OFFSET_M], device=self.dev)
        self.ready = torch.tensor(G.READY, device=self.dev, dtype=torch.float32)
        self.pieces = [s.pieces[k] for k in NAMES]
        x, y = np.meshgrid(np.arange(0.16, 0.36, 0.004), np.arange(-0.25, 0.25, 0.004))
        rad = np.hypot(x, y)
        P = np.stack([x, y], -1)[(rad > 0.17) & (rad < 0.36)]
        self.spots = torch.tensor(P, device=self.dev, dtype=torch.float32)
        self.f = float(G.camera_K(W, H, hfov)[0, 0])
        self.find_starts()

    def find_starts(self, want=400):
        """Poses iniciales: ventosa vertical y cámara a VIEW_Z, resueltas con la misma cinemática del experto."""
        n, dev, robot, dofs = self.n, self.dev, self.sim.robot, self.sim.dofs
        qs, cams = [], []
        self.goal = torch.zeros(n, dtype=torch.long, device=dev)
        self.last = torch.zeros(n, 6, device=dev)
        for _ in range(max(2, -(-2 * want // n)) if n >= 64 else 16):
            u = torch.rand(n, 3, device=dev)
            goal = torch.stack([0.14 + 0.12 * u[:, 0], 0.10 * (u[:, 1] - 0.5),
                                VIEW_Z[0] + (VIEW_Z[1] - VIEW_Z[0]) * u[:, 2] - float(self.X[2, 3])], -1)
            q = self.ready + (torch.rand(n, 6, device=dev) - 0.5) * 0.1
            for _ in range(60):
                robot.set_dofs_position(q, dofs)
                self.q_cmd = q
                self.state()
                e = torch.cat([goal + self.zaxis * self.tcp_local[2] - self.tcp, self.level()], -1)
                q = q + self.ik(e.clamp(-0.05, 0.05))
            robot.set_dofs_position(q, dofs)
            self.q_cmd = q
            self.state()
            ok = ((goal + self.zaxis * self.tcp_local[2] - self.tcp).norm(dim=-1) < 0.002) & (self.zaxis[:, 2] < -0.9999)
            ok &= (q.abs() < torch.tensor([3.0, 2.5, 5.0, 3.0, 2.1, 3.0], device=dev)).all(-1) & (q[:, 2] > 0.05)
            T = self.to_T(self.sim.eef.get_pos().cpu().numpy().astype(float),
                          self.sim.eef.get_quat().cpu().numpy().astype(float)) @ self.X
            qs.append(q[ok])
            cams.append(torch.as_tensor(T, device=dev, dtype=torch.float32)[ok])
        self.starts, self.start_cam = torch.cat(qs), torch.cat(cams)
        if len(self.starts) < 8:
            raise RuntimeError(f'muy pocas poses de barrido alcanzables ({len(self.starts)})')

    def level(self):
        """Giro que falta para dejar la ventosa vertical."""
        down = torch.zeros_like(self.zaxis)
        down[:, 2] = -1
        return torch.linalg.cross(self.zaxis, down)

    def ik(self, twist):
        """Incremento articular (mínimos cuadrados amortiguados) para mover la punta (n, 6)."""
        J = self.sim.robot.get_jacobian(self.sim.eef, self.tcp_local).float()[:, :, self.sim.dofs]
        JT = J.transpose(1, 2)
        return (JT @ torch.linalg.solve(J @ JT + 1e-4 * torch.eye(6, device=self.dev), twist[..., None]))[..., 0]

    def reset(self):
        n, dev = self.n, self.dev
        k = torch.randint(len(self.starts), (n,), device=dev)
        cam = self.start_cam[k]
        xy = self.spots[torch.randint(len(self.spots), (n, 3), device=dev)]
        for _ in range(500):                          # separados: ni se tocan ni tapan a la ventosa
            d = torch.stack([(xy[:, i] - xy[:, j]).norm(dim=-1) for i, j in ((0, 1), (0, 2), (1, 2))], -1)
            c = torch.cat([xy, torch.full((n, 3, 1), self.G.PIECE_SIZE, device=dev)], -1) - cam[:, None, :3, 3]
            c = torch.einsum('nji,nkj->nki', cam[:, :3, :3], c)
            seen = ((self.f * c[..., 0] / c[..., 2]).abs() < W / 2 - 9) \
                & ((self.f * c[..., 1] / c[..., 2]).abs() < H / 2 - 9) & (c[..., 2] > 0.1)
            bad = (d < 0.055).any(-1) | ~seen.all(-1)  # desde la pose inicial se ven los tres
            if not bad.any():
                break
            xy[bad] = self.spots[torch.randint(len(self.spots), (int(bad.sum()), 3), device=dev)]
        for i, p in enumerate(self.pieces):
            yaw = torch.rand(n, device=dev) * torch.pi
            z = torch.zeros_like(yaw)
            p.set_pos(torch.cat([xy[:, i], torch.full((n, 1), self.G.PIECE_SIZE / 2, device=dev)], -1))
            p.set_quat(torch.stack([(yaw / 2).cos(), z, z, (yaw / 2).sin()], -1))
        self.q_cmd = self.starts[k] + (torch.rand(n, 6, device=dev) - 0.5) * 0.03
        self.sim.robot.set_dofs_position(self.q_cmd, self.sim.dofs)
        self.goal = torch.randint(3, (n,), device=dev)
        self.last = torch.zeros(n, 6, device=dev)
        ang = np.random.uniform(-1, 1, (n, 3)) * self.mount[1]
        from scipy.spatial.transform import Rotation
        E = np.tile(np.eye(4), (n, 1, 1))
        E[:, :3, :3] = Rotation.from_rotvec(ang).as_matrix()
        E[:, :3, 3] = np.random.uniform(-1, 1, (n, 3)) * self.mount[0]
        self.offset = self.X @ E @ self.G.T_OPTICAL_GL
        u = lambda a, *s: (torch.rand(n, *s, 1, 1, device=dev) * 2 - 1) * a     # noqa: E731
        self.aug = dict(gain=(1 + u(0.35, 1)) * (1 + u(0.12, 3)), bias=u(0.12, 1), gamma=torch.exp(u(0.3, 1)),
                        noise=0.03 * torch.rand(n, 1, 1, 1, device=dev), dscale=1 + u(0.01, 1),
                        ambient=0.3 + 0.7 * torch.rand(n, 1, 1, 1, device=dev), blur=torch.rand(n, 1, 1, 1, device=dev))
        self.no_depth = torch.rand(n, device=dev) < 0.35
        dmin = 0.20 + 0.12 * torch.rand(n, 1, 1, 1, device=dev)
        self.aug['dmin'] = torch.where(self.no_depth[:, None, None, None], 9.0, dmin)
        self.aug['doff'] = u(0.003, 1)
        lt = torch.randn(n, 3, device=dev)            # desde arriba, con cualquier inclinación hasta ~70°
        lt[:, :2] *= 1.5 * torch.rand(n, 1, device=dev)
        lt[:, 2] = lt[:, 2].abs() + 0.5
        self.aug['light'] = lt / lt.norm(dim=-1, keepdim=True)

    def state(self):
        s = self.sim
        q = s.robot.get_dofs_position(s.dofs).float()
        w, x, y, z = s.eef.get_quat().float().unbind(-1)
        self.zaxis = torch.stack([2 * (x * z + w * y), 2 * (y * z - w * x), 1 - 2 * (x * x + y * y)], -1)
        self.tcp = s.eef.get_pos().float() + self.zaxis * self.tcp_local[2]
        pos = torch.stack([p.get_pos().float() for p in self.pieces], 1)
        self.cubes = pos
        self.target = pos[torch.arange(self.n, device=self.dev), self.goal] \
            + torch.tensor([0, 0, self.G.PIECE_SIZE / 2], device=self.dev)
        return torch.cat([q, (self.q_cmd - q) * 10, self.tcp * 5, self.zaxis, self.last,
                          F.one_hot(self.goal, 3).float()], -1)

    def image(self):
        """uint8 (n, 4, H, W): RGB con la iluminación del episodio y profundidad (0-0.6 m)."""
        s, cam = self.sim, self.sim.cameras['zed']
        T = self.to_T(s.eef.get_pos().cpu().numpy().astype(float), s.eef.get_quat().cpu().numpy().astype(float))
        cam.set_pose(transform=T @ self.offset)
        f = lambda M: torch.as_tensor(M, device=self.dev, dtype=torch.float32)       # noqa: E731
        self.cam_nom = f((T @ self.X)[:, :3])
        true = f(T @ self.offset @ self.G.T_OPTICAL_GL)
        c = torch.einsum('nji,nkj->nki', true[:, :3, :3], self.cubes - true[:, None, :3, 3])
        z = c[..., 2].clamp_min(1e-3)
        u, v = self.f * c[..., 0] / z, self.f * c[..., 1] / z
        seen = (c[..., 2] > 0.04) & (u.abs() < W / 2) & (v.abs() < H / 2)
        self.cube_cam = torch.cat([c * 5, seen[..., None].float()], -1)
        rgb, depth, _, normal = cam.render(rgb=True, depth=True, normal=self.sim.batch_render)
        if isinstance(rgb, np.ndarray):               # visor con un robot: imagen invertida (paso negativo)
            rgb, depth = np.ascontiguousarray(rgb), np.ascontiguousarray(depth)
        rgb = torch.as_tensor(rgb, device=self.dev)[..., :3].reshape(self.n, H, W, 3).permute(0, 3, 1, 2).float() / 255
        d = torch.as_tensor(depth, device=self.dev).reshape(self.n, 1, H, W).float() / 0.6
        a = self.aug
        if normal is not None:                        # luz del episodio: por cara, según su normal
            m = torch.as_tensor(normal, device=self.dev).reshape(self.n, H, W, 3).float() / 127.5 - 1
            lit = (m * a['light'][:, None, None]).sum(-1).clamp_min(0)[:, None]
            rgb = rgb * (a['ambient'] + (1 - a['ambient']) * lit)
            k = a['blur']                             # desenfoque 3x3 de fuerza variable
            rgb = rgb * (1 - k) + F.avg_pool2d(F.pad(rgb, (1, 1, 1, 1), mode='replicate'), 3, 1) * k
        rgb = (rgb.clamp(1e-3, 1) ** a['gamma'] * a['gain'] + a['bias'] + torch.randn_like(rgb) * a['noise'])
        far = d * 0.6 >= a['dmin']                    # la ZED no mide más cerca que esto
        d = d * a['dscale'] + (a['doff'] + torch.randn_like(d) * 0.0025) / 0.6
        hole = F.interpolate((torch.rand(self.n, 1, 9, 16, device=self.dev) < 0.08).float(), (H, W)) > 0
        d = torch.where((torch.rand_like(d) < 0.03) | hole | (d > 1) | ~far, 0.0, d)
        return (torch.cat([rgb, d], 1).clamp(0, 1) * 255).to(torch.uint8)

    def expert(self):
        """Acción normalizada: ir sobre el cubo, bajar centrado y quedarse apoyado, con la ventosa vertical."""
        e = self.target - self.tcp
        far = e[:, :2].norm(dim=-1)
        hover = ((far - 0.004) * 3).clamp(0, 0.05)     # embudo: más lejos, más alto
        e = torch.cat([e[:, :2], e[:, 2:] + hover[:, None]], -1)
        v = 0.35 * e
        v = v * (0.012 / v.norm(dim=-1, keepdim=True).clamp_min(1e-9)).clamp(max=1)
        dq = self.ik(torch.cat([v, 0.3 * self.level()], -1))
        # la referencia va adelantada respecto de la articulación: se descuenta para no acumular
        dq = dq - 0.3 * (self.q_cmd - self.sim.robot.get_dofs_position(self.sim.dofs).float())
        dq = dq / A_SCALE
        return dq / dq.abs().amax(-1, keepdim=True).clamp_min(1.0)

    def act(self, a):
        a = a.clamp(-1, 1)
        self.last = a
        q = self.sim.robot.get_dofs_position(self.sim.dofs).float()
        start, self.q_cmd = self.q_cmd, (self.q_cmd + a * A_SCALE).clamp(q - 0.15, q + 0.15)
        vel = (self.q_cmd - start) / (DECIMATION * self.sim.dt)
        for i in range(DECIMATION):
            self.sim.robot.control_dofs_position_velocity(
                start + (self.q_cmd - start) * (i + 1) / DECIMATION, vel, self.sim.dofs)
            self.sim.step()

    def error(self):
        e = (self.tcp - self.target).abs()
        return (self.tcp - self.target)[:, :2].norm(dim=-1), e[:, 2]


def gpu_temp():
    try:
        return float(subprocess.run(['nvidia-smi', '--query-gpu=temperature.gpu', '--format=csv,noheader,nounits'],
                                    capture_output=True, text=True, timeout=20).stdout.split()[0])
    except Exception:
        return float('nan')


def cube_frame(env):
    """Punto de apoyo respecto del centro de la cara superior, en los ejes del cubo (mm): (n, 3), y giro del cubo."""
    q = torch.stack([p.get_quat().float() for p in env.pieces], 1)[torch.arange(env.n, device=env.dev), env.goal]
    yaw = 2 * torch.atan2(q[:, 3], q[:, 0])
    e = 1000 * (env.tcp - env.target)
    c, s = yaw.cos(), yaw.sin()
    return torch.stack([c * e[:, 0] + s * e[:, 1], c * e[:, 1] - s * e[:, 0], e[:, 2]], -1), yaw


def shown(g):
    """Color del cubo g en la escena, y el que se le pide a la red si no es el mismo."""
    c = Env.colors.get(NAMES[g], COLORS[g])
    return c if c == COLORS[g] else f'{c} (pedido como {COLORS[g]})'


def draw_grid(env):
    """Cuadrícula de 5 mm sobre el cubo pedido, con la cruz del centro en rojo. Solo la ve el visor, no la ZED."""
    scene = env.sim.scene
    scene.clear_debug_objects()
    env.state()
    _, yaw = cube_frame(env)
    c, s, half = yaw.cos(), yaw.sin(), env.G.PIECE_SIZE / 2
    ex, ey = torch.stack([c, s, 0 * c], -1), torch.stack([-s, c, 0 * c], -1)
    top = env.target + torch.tensor([0, 0, 0.0002], device=env.dev)
    for i in range(-3, 4):
        d = i * 0.005
        for u, v in ((ex, ey), (ey, ex)):
            scene.draw_debug_line(top + d * u - half * v, top + d * u + half * v,
                                  radius=0.0005 if i == 0 else 0.0002,
                                  color=(1, 0, 0, 1) if i == 0 else (0, 0, 0, 1))


def load(net, path, env, n_prop):
    with torch.no_grad():
        net(torch.zeros(1, 1, 4, H, W, device=env.dev), torch.zeros(1, 1, n_prop, device=env.dev),
            torch.zeros(1, 1, 3, 4, device=env.dev))
    ck = torch.load(path, map_location=env.dev, weights_only=True)
    net.load_state_dict(ck['net'])
    return ck['st']


def pick_weights(out):
    return next((p for p in (os.path.join(out, f) for f in ('best.pt', 'last.pt', 'init.pt')) if os.path.exists(p)), None)


@torch.no_grad()
def view(out, n):
    """Visor de Genesis: n robots manejados por la mejor red guardada, en tiempo real."""
    env = Env(n, viewer=True)
    env.sim.scene.viewer.set_camera_pose(pos=(2.4, -2.4, 2.2) if n > 1 else (0.75, -0.45, 0.45),
                                         lookat=(0.2, 0.0, 0.0))
    env.reset()
    n_prop = env.state().shape[1]
    net, loaded = Policy(n_prop).to(env.dev).eval(), 0
    while env.sim.scene.viewer.is_alive():
        path = pick_weights(out)
        if path is None:
            print('todavía no hay ninguna red guardada', flush=True)
            time.sleep(10)
            continue
        if os.path.getmtime(path) > loaded:
            loaded = os.path.getmtime(path)
            print(f"{os.path.basename(path)}: iteración {load(net, path, env, n_prop)['it']}", flush=True)
        env.reset()
        draw_grid(env)
        h, t0 = None, time.time()
        for t in range(T_EP + 20):                    # 1 s más para ver dónde queda
            prop, im = env.state(), env.image()
            y, _, _, h = net(im[None].float() / 255, prop[None], env.cam_nom[None], h)
            env.act(y[0].float())
            time.sleep(max(0.0, t0 + (t + 1) * DECIMATION * env.sim.dt - time.time()))
        env.state()
        e, _ = cube_frame(env)
        print('; '.join(f'{shown(g)}: a {np.hypot(x, y):.1f} mm del centro (x {x:+.1f}, y {y:+.1f}), altura {z:+.1f}'
                        for g, (x, y, z) in zip(env.goal.tolist(), e.tolist())), flush=True)
    return 0


@torch.no_grad()
def measure(out, n, episodes, viewer_images):
    """Dónde apoya la ventosa sobre el cubo: centrado.csv y centrado.png (cuadrícula de 1 mm) en `out`."""
    import cv2
    env = Env(n, viewer=viewer_images, window=False)
    env.reset()
    n_prop = env.state().shape[1]
    net = Policy(n_prop).to(env.dev).eval()
    path = pick_weights(out)
    st = load(net, path, env, n_prop)
    torch.manual_seed(12345)
    np.random.seed(12345)
    E, base, goals, blind = [], [], [], []
    for _ in range(episodes):
        env.reset()
        h = None
        for _ in range(T_EP):
            prop, im = env.state(), env.image()
            y, _, _, h = net(im[None].float() / 255, prop[None], env.cam_nom[None], h)
            env.act(y[0].float())
        env.state()
        E.append(cube_frame(env)[0])
        base.append(1000 * (env.tcp - env.target))
        goals.append(env.goal.clone())
        blind.append(env.no_depth.clone())
    E, base, goals, blind = (torch.cat(v).cpu().numpy() for v in (E, base, goals, blind))
    r = np.hypot(E[:, 0], E[:, 1])
    tag = 'visor' if viewer_images else 'entrenamiento'
    line = (f"{os.path.basename(path)} (it {st['it']}), imágenes de {tag}, {len(r)} intentos: mediana {np.median(r):.2f} mm, "
            f'p90 {np.quantile(r, 0.9):.2f}, máx {r.max():.2f}, a > 10 mm: {(r > 10).sum()}; desvío medio x {base[:, 0].mean():+.2f}, '
            f'y {base[:, 1].mean():+.2f} mm (base); a < 2 mm: {100 * (r < 2).mean():.1f} %; '
            f'sin profundidad: mediana {np.median(r[blind]):.2f} mm, a < 2 mm {100 * (r[blind] < 2).mean():.1f} %')
    print('MEDIDA ' + line, flush=True)
    for g in range(3):
        k = r[goals == g]
        print(f'MEDIDA   {shown(g)}: {len(k)} intentos, mediana {np.median(k):.2f} mm, máx {k.max():.2f}, '
              f'a < 2 mm {100 * (k < 2).mean():.1f} %, a > 10 mm {(k > 10).sum()}', flush=True)
    np.savetxt(os.path.join(out, f'centrado_{tag}.csv'), np.c_[goals, E, base], delimiter=',', fmt='%.3f', comments='',
               header='color,x_cubo_mm,y_cubo_mm,z_mm,x_base_mm,y_base_mm,z_base_mm')
    k, m = 24, 40                                     # px por mm, margen
    size = 30 * k + 2 * m
    img = np.full((size + 30, size, 3), 255, np.uint8)
    at = lambda v: int(round(m + (v + 15) * k))       # noqa: E731
    for i in range(-15, 16):
        c, w = ((0, 0, 255), 2) if i == 0 else ((120, 120, 120), 2) if i % 5 == 0 else ((225, 225, 225), 1)
        cv2.line(img, (at(i), at(-15)), (at(i), at(15)), c, w)
        cv2.line(img, (at(-15), at(i)), (at(15), at(i)), c, w)
        if i % 5 == 0:
            cv2.putText(img, f'{i}', (at(i) - 10, m - 12), 0, 0.5, (0, 0, 0), 1, cv2.LINE_AA)
            cv2.putText(img, f'{-i}', (4, at(i) + 5), 0, 0.5, (0, 0, 0), 1, cv2.LINE_AA)
    for (x, y, _), g in zip(E, goals.astype(int)):
        cv2.circle(img, (at(np.clip(x, -15, 15)), at(-np.clip(y, -15, 15))), 3,
                   ((60, 160, 40), (30, 30, 200), (0, 170, 220))[g], -1, cv2.LINE_AA)
    cv2.putText(img, f'mm sobre la cara del cubo - mediana {np.median(r):.2f}, p90 {np.quantile(r, 0.9):.2f}, n={len(r)}',
                (m, size + 14), 0, 0.55, (0, 0, 0), 1, cv2.LINE_AA)
    cv2.imwrite(os.path.join(out, f'centrado_{tag}.png'), img)
    return 0


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--until', type=float, default=0, help='hora de término (epoch)')
    ap.add_argument('--view', type=int, default=0, metavar='N', help='no entrena: muestra N robots en el visor')
    ap.add_argument('--measure', choices=['visor', 'entrenamiento'], help='no entrena: mide el centrado sobre el cubo')
    ap.add_argument('--init', default='', help='red de partida (.pt) si no hay last.pt en --out')
    ap.add_argument('--out', default='/data')
    ap.add_argument('--envs', type=int, default=256)
    ap.add_argument('--lr', type=float, default=4e-4)
    ap.add_argument('--batch-envs', type=int, default=8)
    ap.add_argument('--expert-only', action='store_true', help='solo mide al experto en un episodio')
    ap.add_argument('--piece-colors', default='', metavar='verde:cian,rojo:naranja',
                    help='con --view o --measure: pinta de otro color el cubo que la red conoce como verde, rojo o amarillo')
    a = ap.parse_args()
    if a.piece_colors:
        from lite6_handeye.cube_survey import parse_piece_colors
        if not (a.view or a.measure):
            ap.error('--piece-colors es solo para --view y --measure')
        Env.colors = {NAMES[COLORS.index(k)]: v for k, v in parse_piece_colors(a.piece_colors).items()}
    if a.view:
        return view(a.out, a.view)
    if a.measure:
        return measure(a.out, *((8, 25, True) if a.measure == 'visor' else (256, 4, False)))
    if time.time() >= a.until:
        print('la hora de término ya pasó')
        return 0
    os.makedirs(a.out, exist_ok=True)
    path = lambda f: os.path.join(a.out, f)           # noqa: E731
    stop = []
    for s in (signal.SIGTERM, signal.SIGINT):
        signal.signal(s, lambda *_: stop.append(1))
    env = Env(a.envs)
    n, dev = a.envs, env.dev
    print(f'{n} copias, {len(env.spots)} posiciones de cubo, {len(env.starts)} poses de barrido', flush=True)
    env.reset()
    n_prop = env.state().shape[1]
    if a.expert_only:
        for _ in range(T_EP):
            env.state()
            env.act(env.expert())
        env.state()
        xy, z = env.error()
        ok = (xy < XY_TOL) & (z < Z_TOL)
        print(f'experto: éxito {100 * ok.float().mean():.1f} %, xy p90 {1000 * xy.quantile(0.9):.2f} mm, '
              f'z p90 {1000 * z.quantile(0.9):.2f} mm', flush=True)
        return 0
    net = Policy(n_prop).to(dev)
    with torch.no_grad():
        net(torch.zeros(1, 1, 4, H, W, device=dev), torch.zeros(1, 1, n_prop, device=dev),
            torch.zeros(1, 1, 3, 4, device=dev))
    opt = torch.optim.AdamW(net.parameters(), a.lr, weight_decay=1e-4)
    scaler = torch.amp.GradScaler('cuda')
    st = dict(it=0, frames=0, seconds=0.0, avg=0.0, best=-1.0)
    if os.path.exists(path('last.pt')):
        ck = torch.load(path('last.pt'), map_location=dev, weights_only=True)
        net.load_state_dict(ck.get('raw', ck['net']))
        opt.load_state_dict(ck['opt'])
        scaler.load_state_dict(ck['scaler'])
        st = ck['st']
        print(f"reanudo en la iteración {st['it']}", flush=True)
    elif a.init:
        net.load_state_dict(torch.load(a.init, map_location=dev, weights_only=True)['net'])
        st['it'] = 60                                 # ya sabe la tarea: sin episodios guiados por el experto
        print(f'parto de {a.init}', flush=True)
    ema = copy.deepcopy(net).eval()                   # promedio de la red: maneja los brazos y es lo que se guarda
    if os.path.exists(path('last.pt')):
        ema.load_state_dict(ck['net'])
    torch.manual_seed(st['it'] + 1)
    np.random.seed(st['it'] + 1)

    def save(name):
        torch.save(dict(net=ema.state_dict(), raw=net.state_dict(), opt=opt.state_dict(), scaler=scaler.state_dict(), st=st,
                        n_prop=n_prop), path(name + '.tmp'))
        os.replace(path(name + '.tmp'), path(name))

    imgs = torch.zeros(T_EP, n, 4, H, W, dtype=torch.uint8).pin_memory()   # en RAM: la GPU va justa
    props = torch.zeros(T_EP, n, n_prop, device=dev)
    acts, tgts = torch.zeros(T_EP, n, 6, device=dev), torch.zeros(T_EP, n, 3, device=dev)
    cams, sees = torch.zeros(T_EP, n, 3, 4, device=dev), torch.zeros(T_EP, n, 3, 4, device=dev)
    pure = n // 2                                     # las primeras copias las maneja siempre la red sola
    new = not os.path.exists(path('progreso.csv'))
    log = open(path('progreso.csv'), 'a', newline='')
    out = csv.writer(log)
    if new:
        out.writerow(['iteracion', 'cuadros', 'horas', 'centrado_pct', 'xy_mediana_mm', 'z_mediana_mm',
                      'error_cubo_mm', 'perdida', 'temp_c'] + [f'centrado_{c}_pct' for c in COLORS]
                     + ['centrado_sin_profundidad_pct', 'xy_max_mm', 'lejos_10mm'])
    t_save, t0, recent = time.time(), time.time(), []
    skipped = 0

    def summary(final):
        r = np.array([x[:4] for x in recent[-50:]])
        with open(path('resumen.md'), 'w') as f:
            f.write(f"# Entrenamiento con la ZED 2i en Genesis\n\n"
                    f"- Estado: {'terminado' if final else 'en curso'} ({time.strftime('%F %T')} UTC)\n"
                    f"- {st['it']} iteraciones, {st['frames'] / 1e6:.1f} M de imágenes, {st['seconds'] / 3600:.2f} h\n")
            if len(r):
                f.write(f"- Últimas {len(r)} iteraciones ({len(r) * pure} episodios nuevos, solo la red): "
                        f"centrado {r[:, 0].mean():.1f} %, error mediano xy {r[:, 1].mean():.1f} mm, "
                        f"z {r[:, 2].mean():.1f} mm, estimación del cubo {r[:, 3].mean():.1f} mm\n")
            f.write(f"- Mejor media móvil de centrado: {st['best']:.1f} % (`best.pt`)\n"
                    '- Centrado: punta a < 2 mm del centro de la cara superior del cubo pedido, y < 2 mm en altura.\n')

    while time.time() < a.until and not stop:
        ti = time.time()
        beta = max(0.0, 1 - st['it'] / 60)
        env.reset()
        h = None
        by_expert = torch.rand(n, device=dev) < beta
        by_expert[:pure] = False
        sigma = torch.zeros(n, 1, device=dev)
        sigma[pure:] = torch.rand(n - pure, 1, device=dev) * 0.25
        for t in range(T_EP):
            with torch.no_grad():
                props[t], im = env.state(), env.image()
                imgs[t].copy_(im, non_blocking=True)
                cams[t], sees[t] = env.cam_nom, env.cube_cam
                acts[t], tgts[t] = env.expert(), env.target
                with torch.autocast('cuda', dtype=torch.float16):
                    y, _, _, h = ema(im[None].float() / 255, props[t:t + 1], cams[t:t + 1], h)
                y = torch.where(by_expert[:, None], acts[t], y[0].float())
                env.act(y + sigma * torch.randn_like(y))
        torch.cuda.synchronize()                      # termina la copia de imágenes a RAM
        env.state()
        xy, z = env.error()
        if not torch.isfinite(xy).all():
            raise RuntimeError('la física dio valores no finitos')    # el contenedor reinicia desde last.pt
        ok = ((xy < XY_TOL) & (z < Z_TOL)).float()[:pure]
        net.train()
        losses, cube, seen_err = [], [], []
        for idx in torch.randperm(n, device=dev).split(a.batch_envs):
            with torch.autocast('cuda', dtype=torch.float16):
                y, c, see, _ = net(imgs[:, idx.cpu()].to(dev).float() / 255, props[:, idx], cams[:, idx])
            err = c.float() - tgts[:, idx] * 5
            gt = sees[:, idx]
            m = gt[..., 3]
            d = (see[..., :3] - gt[..., :3]) * m[..., None]
            loss = ((y.float() - acts[:, idx]).abs().mean() + 1.0 * err.abs().mean()
                    + 3 * d.abs().sum() / (3 * m.sum().clamp_min(1))
                    + 0.1 * F.binary_cross_entropy_with_logits(see[..., 3], m))
            seen_err.append(d.detach().norm(dim=-1)[m > 0].mean() / 5)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            scaler.step(opt)
            scaler.update()
            with torch.no_grad():
                torch._foreach_lerp_(list(ema.parameters()), list(net.parameters()), 0.002)
            losses.append(loss.detach())
            cube.append(err[-20:].detach().norm(dim=-1).median() / 5)
        loss = float(torch.stack(losses).mean())
        skipped = skipped + 1 if not np.isfinite(loss) else 0
        if skipped > 20:
            raise RuntimeError('la pérdida dejó de ser finita')
        frac = min(1.0, max(0.0, (time.time() - t0) / max(a.until - t0, 1)))
        for g in opt.param_groups:                    # coseno hasta el 5 % a la hora de término
            g['lr'] = float(a.lr * (0.05 + 0.475 * (1 + np.cos(np.pi * frac))))
        st['it'] += 1
        st['frames'] += n * T_EP
        st['seconds'] += time.time() - ti
        temp = gpu_temp()
        goal = env.goal[:pure]
        row = [100 * float(ok.mean()), 1000 * float(xy[:pure].median()), 1000 * float(z[:pure].median()),
               1000 * float(torch.stack(cube).mean())]
        recent.append(row)
        k = st['it']
        st['avg'] = row[0] if k == 1 else 0.95 * st['avg'] + 0.05 * row[0]
        out.writerow([k, st['frames'], f"{st['seconds'] / 3600:.3f}"] + [f'{x:.2f}' for x in row]
                     + [f'{loss:.4f}', temp]
                     + [f'{100 * float(ok[goal == i].mean()):.1f}' if (goal == i).any() else '' for i in range(3)]
                     + [f'{100 * float(ok[env.no_depth[:pure]].mean()):.1f}',
                        f'{1000 * float(xy[:pure].max()):.1f}', int((xy[:pure] > 0.010).sum())])
        log.flush()
        if k % 5 == 0 or k < 4:
            free = torch.cuda.mem_get_info()[0] / 2**20
            print(f'it {k}: centrado {row[0]:.0f} % (media {st["avg"]:.1f}; sin profundidad {100 * float(ok[env.no_depth[:pure]].mean()):.0f}), xy {row[1]:.1f} mm (máx {1000 * float(xy[:pure].max()):.0f}), z {row[2]:.1f} mm, '
                  f'cubo {row[3]:.1f} mm, '
                  f'cubos en imagen {1000 * float(torch.stack(seen_err).nanmean()):.1f} mm, pérdida {loss:.3f}, {time.time() - ti:.1f} s, {temp:.0f} °C, {free:.0f} MB libres', flush=True)
        if k % 50 == 1:
            import cv2
            v = imgs[::12, :6].permute(0, 3, 1, 4, 2).reshape(-1, 6 * W, 4)[..., [2, 1, 0]]
            cv2.imwrite(path('vista.png'), v.cpu().numpy())
            # el último episodio visto por 16 robots (los maneja la red sola), a la velocidad real
            vid = cv2.VideoWriter(path('vista.tmp.mp4'), cv2.VideoWriter_fourcc(*'mp4v'), 20, (4 * 2 * W, 4 * 2 * H))
            for g in imgs[:, :16, :3].reshape(T_EP, 4, 4, 3, H, W).permute(0, 1, 4, 2, 5, 3).reshape(
                    T_EP, 4 * H, 4 * W, 3).numpy():
                vid.write(cv2.resize(g[..., ::-1], None, fx=2, fy=2, interpolation=cv2.INTER_NEAREST))
            vid.release()
            os.replace(path('vista.tmp.mp4'), path('vista.mp4'))
        if time.time() - t_save > 300:
            t_save = time.time()
            save('last.pt')
            if k > 60 and st['avg'] > st['best']:
                st['best'] = st['avg']
                save('best.pt')
            summary(False)
        if temp > 84:
            print(f'pausa: GPU a {temp:.0f} °C', flush=True)
            while gpu_temp() > 72 and time.time() < a.until and not stop:
                time.sleep(10)
    if st['it'] > 60 and st['avg'] > st['best']:
        st['best'] = st['avg']
        save('best.pt')
    save('last.pt')
    summary(True)
    print('terminado: ' + json.dumps(st), flush=True)
    return 0


if __name__ == '__main__':
    sys.exit(main())
