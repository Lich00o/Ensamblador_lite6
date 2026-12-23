#!/usr/bin/env python3
"""Calibraciones hand-eye simuladas de la ZED 2i en bucle hasta una hora límite, cuidando la temperatura.

    python3 zed_calib_night.py --until <epoch> [--render cpu|gpu] [--max-runs N]
Correr en el contenedor aislado lite6_calib_sim (docker/start_zed_calib_sim.sh), nunca en lite6_gpu:
escribe en ~/.ros/lite6_handeye y ahí está la calibración del robot real.

Cada corrida: error de montaje y posición del tablero al azar -> Gazebo + MoveIt + auto_calibrator ->
error contra la verdad. Con las poses logradas se repite el cálculo muchas veces agregando errores del
mundo real (ceros de articulaciones, detección, focal), que la simulación perfecta no tiene.
Salida en ~/.ros/lite6_handeye: resultados.csv, resumen.md, estado.json, temperaturas.csv, corridas/NNN/.
"""
import argparse
import csv
import json
import os
import re
import signal
import subprocess
import threading
import time

import numpy as np
import yaml
from ament_index_python.packages import get_package_share_directory

from lite6_handeye import calib_io, handeye_solver, sim_camera
from lite6_handeye import pick_place as pp
from lite6_handeye.transforms import T_from_xyz_rpy, rotation_angle

BASE = os.path.expanduser('~/.ros/lite6_handeye/')
SHARE = get_package_share_directory('lite6_handeye')
GPU_PAUSE, GPU_RESUME, GPU_ABORT = 70, 58, 78
CPU_PAUSE, CPU_RESUME, CPU_ABORT = 88, 75, 95   # Intel: Tjmax 100 °C; promedio de 3 lecturas
# inicio con la ZED a 0.30 m sobre el tablero, sin choque cámara-link4 (13 mm; READY choca con la caja ZED)
READY_ZED = '0.1811 -0.0996 0.9403 0.0 1.0398 1.4901'
CONFIGS = {
    'base': dict(distance_min=0.22, distance_max=0.32, tilt_min_deg=20.0, tilt_max_deg=45.0),
    'cerca': dict(distance_min=0.18, distance_max=0.26, tilt_min_deg=20.0, tilt_max_deg=45.0),
    'lejos': dict(distance_min=0.28, distance_max=0.40, tilt_min_deg=20.0, tilt_max_deg=45.0),
    'poca_inclinacion': dict(distance_min=0.22, distance_max=0.32, tilt_min_deg=10.0, tilt_max_deg=30.0),
}
# errores supuestos del mundo real (1 sigma)
JOINT_ZERO_DEG, JOINT_NOISE_DEG = 0.10, 0.02
DET_XY_MM, DET_Z_MM, DET_ROT_DEG, FOCAL = 0.10, 0.30, 0.08, 0.002


def log(*a):
    print(time.strftime('%H:%M:%S'), *a, flush=True)


def gpu_status():
    """(temperatura, watts) o None si la GPU no responde. La lee el host (start_zed_calib_sim.sh)."""
    try:
        if time.time() - os.path.getmtime(BASE + 'gpu.txt') > 60:
            return None
        t, w = open(BASE + 'gpu.txt').read().strip().split(',')
        return float(t), float(w)
    except (OSError, ValueError):
        return None


def cpu_temp():
    for i in range(20):
        d = f'/sys/class/hwmon/hwmon{i}/'
        try:
            if open(d + 'name').read().strip() == 'coretemp':
                return max(int(open(d + f).read()) / 1000 for f in os.listdir(d) if re.fullmatch(r'temp\d+_input', f))
        except OSError:
            pass
    return None


class Guard(threading.Thread):
    """Vigila temperaturas cada 2 s: pausa Gazebo si suben, aborta la corrida si siguen subiendo."""

    def __init__(self, use_gpu):
        super().__init__(daemon=True)
        self.use_gpu = use_gpu                # con render en CPU, lo que le pase a la GPU no depende de esto
        self.paused, self.abort, self.gpu_lost = False, None, False
        self.pauses, self.max_gpu, self.max_cpu, self.fails, self.last = 0, 0.0, 0.0, 0, (None, None)

    @staticmethod
    def signal_gz(sig):
        subprocess.run(['pkill', f'-{sig}', '-f', 'gz sim'], check=False)

    def run(self):
        k = 0
        while True:
            g, c = (None if self.gpu_lost else gpu_status()), cpu_temp()
            self.fails = 0 if g else self.fails + 1
            if self.fails == 10 and not self.gpu_lost:
                self.gpu_lost = True
                if self.use_gpu:
                    self.abort = 'la GPU dejó de responder'
                log('ALERTA: la GPU dejó de responder; hay que reiniciar lab4-0 para recuperarla')
            hist = (getattr(self, 'hist', []) + [c or 0.0])[-3:]
            self.hist = hist
            tg, tc = (g[0] if g else 0.0), sum(hist) / len(hist)
            self.last = (tg, tc)
            self.max_gpu, self.max_cpu = max(self.max_gpu, tg), max(self.max_cpu, tc)
            hot = tg if self.use_gpu else 0.0
            if hot >= GPU_ABORT or tc >= CPU_ABORT:
                self.abort = f'temperatura GPU {tg:.0f} / CPU {tc:.0f} °C'
            if not self.paused and (hot >= GPU_PAUSE or tc >= CPU_PAUSE):
                self.paused, self.pauses = True, self.pauses + 1
                log(f'pausa por temperatura: GPU {tg:.0f} CPU {tc:.0f} °C')
                self.signal_gz('STOP')
            elif self.paused and hot <= GPU_RESUME and tc <= CPU_RESUME:
                self.paused = False
                log(f'sigo: GPU {tg:.0f} CPU {tc:.0f} °C')
                self.signal_gz('CONT')
            if k % 15 == 0:
                with open(BASE + 'temperaturas.csv', 'a') as f:
                    f.write(f'{time.strftime("%F %T")},{tg:.0f},{g[1] if g else ""},{tc:.0f},{int(self.paused)}\n')
            k += 1
            time.sleep(2)


def stop(procs):
    subprocess.run(['pkill', '-CONT', '-f', 'gz sim'], check=False)
    for sig, wait in ((signal.SIGINT, 12), (signal.SIGKILL, 3)):
        for p in procs:
            try:
                os.killpg(p.pid, sig)
            except ProcessLookupError:
                pass
        t0 = time.time()
        while time.time() - t0 < wait and any(p.poll() is None for p in procs):
            time.sleep(0.3)
    # contenedor propio: todo lo de ROS/Gazebo que quede aquí es de la corrida anterior
    subprocess.run(['pkill', '-9', '-f', 'gz sim|/opt/ros/jazzy/lib|/ws/install/.*/lib|ros2 (launch|action|service)'], check=False)
    time.sleep(1)


def monte_carlo(d, X_true, rng, draws=30):
    """Error esperado de X con errores realistas, según cuántas poses se usan: {n: (mm p50, mm p90, ° p50, rms mm)}."""
    data = yaml.safe_load(open(d + 'zed2i_sim_samples.yaml'))['samples']
    q = [np.array([s['joints'][f'joint{i}'] for i in range(1, 7)]) for s in data]
    C = [np.array(s['T_cam_board']).reshape(4, 4) for s in data]
    G = [np.array(s['T_base_eef']).reshape(4, 4) for s in data]
    out = {}
    for n in sorted({10, 15, 20, len(data)}):
        if n > len(data):
            continue
        res = []
        for _ in range(draws):
            idx = rng.choice(len(data), n, replace=False)
            zero, f = np.radians(rng.normal(0, JOINT_ZERO_DEG, 6)), 1 + rng.normal(0, FOCAL)
            Gn, Cn = [], []
            for i in idx:
                dq = zero + np.radians(rng.normal(0, JOINT_NOISE_DEG, 6))
                # el robot informa q, pero está en q + dq: la cámara ve lo real y G es lo informado
                real = pp.lite6_fk(q[i] + dq) @ np.linalg.inv(pp.lite6_fk(q[i])) @ G[i]
                board = G[i] @ X_true @ C[i]
                c = np.linalg.inv(real @ X_true) @ board
                c = c @ T_from_xyz_rpy([0, 0, 0], np.radians(rng.normal(0, DET_ROT_DEG, 3)))
                c[:3, 3] += np.array([rng.normal(0, DET_XY_MM), rng.normal(0, DET_XY_MM), rng.normal(0, DET_Z_MM)]) / 1000
                c[2, 3] *= f
                Gn.append(G[i])
                Cn.append(c)
            X, rep, _ = handeye_solver.solve(Gn, Cn)
            res.append((1000 * np.linalg.norm(X[:3, 3] - X_true[:3, 3]),
                        np.degrees(rotation_angle(X[:3, :3].T @ X_true[:3, :3])), rep.trans_rms_mm))
        r = np.array(res)
        out['todas' if n == len(data) else str(n)] = [float(np.median(r[:, 0])), float(np.percentile(r[:, 0], 90)),
                                                      float(np.median(r[:, 1])), float(np.median(r[:, 2]))]
    return out


def one(k, name, render, guard, deadline, rng):
    d = f'{BASE}corridas/{k:03d}/'
    os.makedirs(d, exist_ok=True)
    err = np.r_[rng.normal(0, 0.003, 3), np.radians(rng.normal(0, 1.2, 3))]
    bx, by, yaw = 0.30 + rng.uniform(-0.02, 0.02), rng.uniform(-0.03, 0.03), rng.uniform(-0.3, 0.3)
    noise = float(rng.choice([0.005, 0.015, 0.03]))
    p = yaml.safe_load(open(f'{SHARE}/config/lite6_handeye.yaml'))
    p['handeye_auto_calibrator']['ros__parameters'].update(
        CONFIGS[name], name='zed2i_sim', output_dir=d, seed=int(k), n_poses=25, velocity_scaling=0.3,
        acceleration_scaling=0.3, capture_timeout=8.0, x_prior_xyz_rpy=[float(v) for v in sim_camera.ZED_X_PRIOR])
    yaml.safe_dump(p, open(d + 'params.yaml', 'w'))
    w = open(f'{SHARE}/sim/worlds/handeye_table.sdf').read()
    w = re.sub(r'<include>\s*<uri>model://person_target.*?</include>', '', w, flags=re.S)
    w = w.replace('<pose>0.30 0 0.0015 0 0 0</pose>', f'<pose>{bx:.4f} {by:.4f} 0.0015 0 0 {yaw:.4f}</pose>')
    open(d + 'mundo.sdf', 'w').write(w)
    row = dict(corrida=k, hora=time.strftime('%F %T'), config=name, render=render, ruido=noise,
               montaje_mm=round(1000 * float(np.linalg.norm(err[:3])), 2), estado='')
    env = dict(os.environ, ROS_DOMAIN_ID='43', GZ_PARTITION='zed_calib', ROS_AUTOMATIC_DISCOVERY_RANGE='LOCALHOST')
    if render == 'cpu':
        env.update(LIBGL_ALWAYS_SOFTWARE='1', GALLIUM_DRIVER='llvmpipe', LP_NUM_THREADS='6',
                   __EGL_VENDOR_LIBRARY_FILENAMES='/usr/share/glvnd/egl_vendor.d/50_mesa.json',
                   __GLX_VENDOR_LIBRARY_NAME='mesa')
    procs, t0 = [], time.time()

    def launch(cmd, out):
        procs.append(subprocess.Popen(cmd, stdout=open(d + out, 'w'), stderr=subprocess.STDOUT, env=env,
                                      start_new_session=True, stdin=subprocess.DEVNULL))

    def wait_for(out, pat, limit):
        t = time.time()
        while time.time() - t < limit:
            if guard.abort:
                raise RuntimeError(guard.abort)
            if time.time() > deadline:
                raise TimeoutError('hora límite')
            if guard.paused:
                t += 1.0                                  # la pausa no cuenta como espera
            m = re.search(pat, open(d + out, errors='replace').read())
            if m:
                return m.group(0)
            if procs[0].poll() is not None:
                raise RuntimeError('la simulación se cerró: ver sim.log')
            time.sleep(1)
        raise RuntimeError(f'sin "{pat}" en {limit} s')

    try:
        launch(['ros2', 'launch', 'lite6_handeye', 'sim_gazebo.launch.py', 'gui:=false', 'rviz:=false',
                f'world:={d}mundo.sdf', 'camera_model:=zed2i', 'camera_rate:=5.0', 'depth_rate:=0.2',
                f'image_noise:={noise}', 'vacuum:=true', 'pieces:=,', f'ready:={READY_ZED}', 'person_usd:=none', f'params_file:={d}params.yaml',
                f'ground_truth_file:={d}verdad.yaml', 'cam_error:=' + ' '.join(f'{v:.6f}' for v in err)], 'sim.log')
        wait_for('sim.log', 'Goal finished with status: SUCCEEDED', 180)
        launch(['ros2', 'launch', 'lite6_handeye', 'auto_calibrate.launch.py', 'camera:=sim', 'n_poses:=25',
                f'params_file:={d}params.yaml'], 'calib.log')
        wait_for('calib.log', 'Listo', 60)
        time.sleep(3)
        launch(['ros2', 'service', 'call', '/handeye_auto_calibrator/start', 'std_srvs/srv/Trigger'], 'start.log')
        m = wait_for('calib.log', 'RESULTADO|sin resultado|calibración abortada|; abortando', 1500)
        if m != 'RESULTADO':
            raise RuntimeError('el calibrador terminó sin resultado')
        time.sleep(1)
        res, gt = calib_io.load_result(d + 'zed2i_sim.yaml'), calib_io.load_result(d + 'verdad.yaml')
        e = calib_io.compare(res, gt)['eef_to_optical']
        qs = np.degrees(np.array(calib_io.load_poses(d + 'zed2i_sim_poses.yaml')[1]))
        row.update(estado='ok', error_mm=round(e['trans_mm'], 3), error_deg=round(e['rot_deg'], 4),
                   muestras=res['n_samples_total'], rms_mm=round(res['metrics']['trans_rms_mm'], 3),
                   giro_j4=round(float(np.ptp(qs[:, 3]))), giro_j6=round(float(np.ptp(qs[:, 5]))))
        stop(procs)
        procs = []
        mc = monte_carlo(d, calib_io.tf_dict_to_T(gt['eef_to_optical']), rng)
        json.dump(mc, open(d + 'monte_carlo.json', 'w'), indent=1)
        for n, v in mc.items():
            row.update({f'real_{n}_mm': round(v[0], 2), f'real_{n}_p90': round(v[1], 2), f'real_{n}_deg': round(v[2], 3)})
        row['real_rms_mm'] = round(mc['todas'][3], 2)
    except Exception as ex:  # noqa: BLE001  una corrida mala no detiene la noche
        row['estado'] = f'falló: {ex}'
    finally:
        stop(procs)
    row['minutos'] = round((time.time() - t0) / 60, 1)
    return row


FIELDS = ['corrida', 'hora', 'config', 'render', 'ruido', 'montaje_mm', 'estado', 'minutos', 'muestras', 'error_mm',
          'error_deg', 'rms_mm', 'giro_j4', 'giro_j6'] + [f'real_{n}_{s}' for n in ('10', '15', '20', 'todas')
                                                         for s in ('mm', 'p90', 'deg')] + ['real_rms_mm']


def summary(rows, guard, note):
    ok = [r for r in rows if r['estado'] == 'ok']
    med = lambda rs, k: np.median([r[k] for r in rs if r.get(k) not in (None, '')] or [np.nan])  # noqa: E731
    s = [f'# Calibración simulada ZED 2i — {time.strftime("%F %T")}', '', note, '',
         f'- Corridas: {len(rows)}, correctas: {len(ok)}',
         f'- GPU máx {guard.max_gpu:.0f} °C, CPU máx {guard.max_cpu:.0f} °C, pausas por temperatura: {guard.pauses}, '
         f'GPU caída: {"SÍ" if guard.gpu_lost else "no"}', '',
         '"Simulado" es contra la verdad de Gazebo. "Realista" agrega errores supuestos: '
         f'cero de articulaciones {JOINT_ZERO_DEG}°, detección {DET_XY_MM}/{DET_Z_MM} mm, focal {100 * FOCAL:.1f} %.', '',
         '| Config | OK | Muestras | Simulado mm / ° | Realista mm (p90) | ° | con 15 poses mm | Giro J4 / J6 |',
         '|---|---|---|---|---|---|---|---|']
    for c in CONFIGS:
        a, b = [r for r in rows if r['config'] == c], [r for r in ok if r['config'] == c]
        if b:
            s.append(f'| {c} | {len(b)}/{len(a)} | {med(b, "muestras"):.0f} | {med(b, "error_mm"):.3f} / {med(b, "error_deg"):.3f} '
                     f'| {med(b, "real_todas_mm"):.2f} ({med(b, "real_todas_p90"):.2f}) | {med(b, "real_todas_deg"):.3f} '
                     f'| {med(b, "real_15_mm"):.2f} | {med(b, "giro_j4"):.0f} / {med(b, "giro_j6"):.0f} |')
        elif a:
            s.append(f'| {c} | 0/{len(a)} | | | | | | |')
    bad = [r for r in rows if r['estado'] != 'ok']
    s += [''] + [f'- Corrida {r["corrida"]} ({r["config"]}): {r["estado"]}' for r in bad[-15:]]
    open(BASE + 'resumen.md', 'w').write('\n'.join(s) + '\n')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--until', type=float, required=True, help='hora límite (epoch)')
    ap.add_argument('--render', choices=['cpu', 'gpu'], default='cpu')
    ap.add_argument('--max-runs', type=int, default=10**6)
    a = ap.parse_args()
    if os.path.exists(BASE + 'zonas.yaml') or os.path.exists(BASE + 'lite6_zed_calib.yaml'):
        raise SystemExit('esta carpeta tiene datos del robot real: usar el contenedor lite6_calib_sim')
    rows, guard, render, streak = [], Guard(a.render == 'gpu'), a.render, 0
    if os.path.exists(BASE + 'resultados.csv'):          # retoma tras un reinicio del contenedor
        for r in csv.DictReader(open(BASE + 'resultados.csv')):
            rows.append({k: (v if k in ('hora', 'config', 'render', 'estado') or v == '' else float(v)) for k, v in r.items()})
    guard.start()
    first = 1 + int(max([float(r['corrida']) for r in rows] or [0]))
    note, names = 'Terminó a la hora límite.', list(CONFIGS)
    for k in range(first, first + a.max_runs):
        last = [r['minutos'] for r in rows if r['estado'] == 'ok'][-5:]
        if time.time() + 60 * (max(last) if last else 5) > a.until:
            break
        while guard.paused and time.time() < a.until:      # enfriar antes de empezar otra
            time.sleep(5)
        if guard.gpu_lost and render == 'gpu':
            note = 'DETENIDO: la GPU dejó de responder.'
            break
        guard.abort = None
        name = names[(k - 1) % len(names)]
        json.dump(dict(corrida=k, config=name, render=render, desde=time.strftime('%F %T'), gpu_c=guard.last[0],
                       cpu_c=guard.last[1]), open(BASE + 'estado.json', 'w'))
        r = one(k, name, render, guard, a.until, np.random.default_rng(1000 + k))
        rows.append(r)
        with open(BASE + 'resultados.csv', 'w') as f:
            w = csv.DictWriter(f, FIELDS, extrasaction='ignore')
            w.writeheader()
            w.writerows(rows)
        log(f"corrida {k} {name}: {r['estado']} error {r.get('error_mm')} mm, realista {r.get('real_todas_mm')} mm, "
            f"{r['minutos']} min, GPU {guard.last[0]:.0f} CPU {guard.last[1]:.0f} °C")
        summary(rows, guard, f'En curso, última corrida: {k}.')
        streak = 0 if r['estado'] == 'ok' else streak + 1
        if streak >= 8:
            note = 'DETENIDO: 8 corridas seguidas fallaron.'
            break
        if streak:
            time.sleep(30)
    else:
        note = 'Terminó la cantidad de corridas pedida.'
    summary(rows, guard, note)
    log(note)


if __name__ == '__main__':
    main()
