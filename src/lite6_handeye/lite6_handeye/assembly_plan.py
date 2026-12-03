"""Factibilidad de un ensamble USD para el Lite 6 con ventosa, y orden de colocación.

La ventosa solo toma una pieza por su cara superior y la apoya bajando en vertical. Por eso:
- solo uniones fijas (apoyo o encastre de arriba hacia abajo); rotación o prismática no se arman así;
- la cara superior de cada pieza debe ser más grande que la ventosa;
- orden: de abajo hacia arriba; cada pieza se apoya en la mesa o en piezas ya colocadas (apoyo);
- al bajarla, nada ya colocado puede estar en su columna vertical (encima de su huella);
- piezas que quedan tocándose de costado necesitan precisión: aviso si la holgura es < lateral_gap_m.

    python3 -m lite6_handeye.assembly_plan ensamble.usd
"""
from __future__ import annotations

import sys

import numpy as np

from lite6_handeye import assembly_usd as au


def _overlap(a_lo, a_hi, b_lo, b_hi, eps):
    """Solape en xy (m², con margen eps para ignorar caras que solo se tocan)."""
    dx = min(a_hi[0], b_hi[0]) - max(a_lo[0], b_lo[0]) - eps
    dy = min(a_hi[1], b_hi[1]) - max(a_lo[1], b_lo[1]) - eps
    return max(dx, 0.0) * max(dy, 0.0)


def plan(asm: au.Assembly, cup_d_m=0.02, reach_m=0.42, origin_xy=(0.0, 0.0), table_z=None,
         lateral_gap_m=0.001, tol_m=0.5e-3):
    """Devuelve (orden de paths, problemas, avisos). origin_xy: dónde quedará el ensamble respecto de la base del
    robot (por defecto en su origen: el alcance se revisa contra el tamaño)."""
    issues, warns = [], []
    for j in asm.joints:
        if j.kind != 'fixed':
            issues.append(f'{j.path.rsplit("/", 1)[-1]}: unión {j.kind}: la ventosa solo apoya de arriba (fija)')
    B = {k: au.world_bounds(asm, p) for k, p in asm.parts.items()}
    name = {k: p.name for k, p in asm.parts.items()}
    z0 = min(lo[2] for lo, _ in B.values()) if table_z is None else table_z
    for k, (lo, hi) in B.items():
        top = hi[:2] - lo[:2]
        if min(top) < cup_d_m:
            issues.append(f'{name[k]}: cara superior {np.round(1000 * top, 1)} mm < ventosa {1000 * cup_d_m:.0f} mm')
        r = float(np.linalg.norm(((lo[:2] + hi[:2]) / 2) + np.array(origin_xy)))
        if r > reach_m:
            issues.append(f'{name[k]}: a {1000 * r:.0f} mm de la base del robot (alcance {1000 * reach_m:.0f} mm)')
    order = sorted(B, key=lambda k: (B[k][0][2], B[k][0][0], B[k][0][1]))   # de abajo hacia arriba
    placed = []
    for k in order:
        lo, hi = B[k]
        sup = [] if abs(lo[2] - z0) <= tol_m else \
            [m for m in placed if abs(B[m][1][2] - lo[2]) <= tol_m and _overlap(lo, hi, *B[m], tol_m) > 0]
        if abs(lo[2] - z0) > tol_m and not sup:
            issues.append(f'{name[k]}: queda en el aire (base a {1000 * (lo[2] - z0):.1f} mm, sin pieza debajo)')
        for m in placed:
            if B[m][1][2] > lo[2] + tol_m and _overlap(lo, hi, *B[m], tol_m) > 0:
                issues.append(f'{name[k]}: al bajarla choca con {name[m]}, ya colocada encima de su lugar')
            gx = max(B[m][0][0] - hi[0], lo[0] - B[m][1][0])
            gy = max(B[m][0][1] - hi[1], lo[1] - B[m][1][1])
            zov = min(hi[2], B[m][1][2]) - max(lo[2], B[m][0][2]) > tol_m
            gap = max(gx, gy)
            if zov and -tol_m <= gap < lateral_gap_m:
                warns.append(f'{name[k]}: queda a {1000 * max(gap, 0):.1f} mm de {name[m]} de costado: '
                             'requiere precisión de colocación (bajar con holgura y empujar, o tolerancia)')
        if sup and len(sup) > 1:
            warns.append(f'{name[k]}: se apoya sobre {", ".join(name[m] for m in sup)} (puente): '
                         'sus alturas deben coincidir')
        placed.append(k)
    return order, issues, warns


def main():
    asm = au.load(sys.argv[1])
    order, issues, warns = plan(asm)
    print('orden de colocación: ' + ' -> '.join(asm.parts[k].name for k in order))
    for w in warns:
        print('  aviso: ' + w)
    print('FACTIBLE con ventosa' if not issues else 'NO FACTIBLE:\n  - ' + '\n  - '.join(issues))
    sys.exit(1 if issues else 0)


if __name__ == '__main__':
    main()
