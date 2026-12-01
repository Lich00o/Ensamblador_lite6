#!/usr/bin/env python3
"""Ranking de las estrategias de pick_experiments.py. Uso: analyze_pick_experiments.py [archivo.csv]
(sin argumento toma el CSV más reciente de ~/.ros/lite6_handeye/experiments)."""

import csv
import glob
import os
import sys
from collections import defaultdict

import numpy as np

path = sys.argv[1] if len(sys.argv) > 1 else max(
    glob.glob(os.path.expanduser('~/.ros/lite6_handeye/experiments/pick_*.csv')), key=os.path.getmtime)
rows = list(csv.DictReader(open(path)))
print(f'{path}: {len(rows)} filas, {rows[0]["t"] if rows else "-"} a {rows[-1]["t"] if rows else "-"}\n')

by = defaultdict(list)
for r in rows:
    by[r['cfg']].append(r)


def f(v):
    return float(v) if v not in ('', None, 'None') else np.nan


stats = []
for cfg, rs in by.items():
    runs = {(r['pass']) for r in rs}
    ok_runs = {r['pass'] for r in rs if r['run_ok'] == 'True'}
    pick = [r for r in rs if r['phase'] == 'apilar']
    xy = np.array([f(r['xy_mm']) for r in pick])
    xy = xy[~np.isnan(xy)]
    ge = np.array([f(r['grasp_err_mm']) for r in pick])
    ge = ge[~np.isnan(ge)]
    tt = np.array([f(r['time_s']) for r in pick])
    tt = tt[~np.isnan(tt)]
    within = float(np.mean(xy <= 3.0)) if len(xy) else 0.0
    stats.append({
        'cfg': cfg, 'calib': rs[0]['calib'], 'rondas': len(runs), 'rondas_ok': len(ok_runs),
        'exito': len(ok_runs) / max(1, len(runs)) * within,
        'xy_med': np.mean(xy) if len(xy) else np.nan, 'xy_p95': np.percentile(xy, 95) if len(xy) else np.nan,
        'agarre_med': np.mean(ge) if len(ge) else np.nan, 't_pieza': np.mean(tt) if len(tt) else np.nan,
        'fallas': sorted({r['run_msg'][:80] for r in rs if r['run_ok'] != 'True'})})

for calib in ('real', 'perfecta'):
    sel = sorted([s for s in stats if s['calib'] == calib],
                 key=lambda s: (-s['exito'], s['xy_p95'], s['t_pieza']))
    print(f'=== calibración {calib} (ordenado por éxito, error p95, tiempo) ===')
    print(f"{'configuración':42s} {'rondas':>7s} {'éxito':>6s} {'XY med':>7s} {'XY p95':>7s} "
          f"{'agarre':>7s} {'s/pieza':>8s}")
    for s in sel:
        print(f"{s['cfg']:42s} {s['rondas_ok']:3d}/{s['rondas']:<3d} {100 * s['exito']:5.0f}% "
              f"{s['xy_med']:6.2f}  {s['xy_p95']:6.2f}  {s['agarre_med']:6.2f}  {s['t_pieza']:7.1f}")
        for m in s['fallas']:
            print(f'      falla: {m}')
    print()
print('XY: error de colocación (mm). agarre: distancia entre donde se agarró y el centro real de la pieza (mm).')
