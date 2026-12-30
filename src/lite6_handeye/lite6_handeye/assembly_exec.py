"""Traducción de un ensamble USD a pasos de colocación y verificación IK para el Lite 6 (sin ROS).

Toma un archivo .usda/.usd validado, aplica la pose de la zona de ensamble en el marco `link_base`
del robot y genera la secuencia ordenada de poses de aproximación, soltado y retiro vertical para
la ventosa, verificando además la cinemática inversa continua (IK) de cada tramo antes de mover.

    python3 -m lite6_handeye.assembly_exec cad/piramide_3_cubos/piramide_3_cubos_h1.5mm.usda \\
        --origin 0.30 -0.10 --yaw-deg 0 --table-z 0.0
"""
from __future__ import annotations

import argparse
import os
import sys
from dataclasses import dataclass

import numpy as np

from lite6_handeye import pick_place as pp


def _ensure_pxr():
    """En Arch Linux, si pxr falla por static TLS en modo CLI, re-ejecuta con LD_PRELOAD=libjemalloc."""
    try:
        from pxr import Usd  # noqa: F401
    except ImportError as e:
        jemalloc = '/usr/lib/libjemalloc.so.2'
        if 'static TLS' in str(e) and os.path.exists(jemalloc) and jemalloc not in os.environ.get('LD_PRELOAD', ''):
            env = os.environ.copy()
            env['LD_PRELOAD'] = (jemalloc + ':' + env.get('LD_PRELOAD', '')).rstrip(':')
            os.execvpe(sys.executable, [sys.executable] + sys.argv, env)
        raise


@dataclass
class PlaceStep:
    name: str
    path: str
    color: tuple[float, float, float] | None
    target_xy: np.ndarray         # (2,) centro de la cara superior en link_base (m)
    target_top_z: float           # z de la cara superior ya colocada en link_base (m)
    piece_yaw: float              # yaw objetivo de la pieza en link_base (rad)
    approach_xyz: np.ndarray      # (3,) punto de aproximación superior (m)
    place_xyz: np.ndarray         # (3,) punto exacto de soltado de la ventosa (m)
    retreat_xyz: np.ndarray       # (3,) punto de retiro vertical tras soltar (m)
    size_xyz: np.ndarray          # (3,) dimensiones (dx, dy, dz) en m
    fixed: bool = False           # ya está fija en la mesa: el robot la busca, no la mueve
    insertion: object = None      # insertion.Insertion si esta pieza se encaja en la anterior


def _rot_z(yaw: float) -> np.ndarray:
    c, s = np.cos(yaw), np.sin(yaw)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]], dtype=float)


def _insertion_steps(asm, au, origin_xy, table_z, origin_yaw, clearance_m, reach_m, cup_d_m):
    """Pasos de un ensamble de dos piezas que encajan en vertical (la de abajo, fija en la mesa); None si no es así."""
    from lite6_handeye import insertion as ins
    if len(asm.parts) != 2:
        return None
    (ka, a), (kb, b) = asm.parts.items()
    try:
        fit = ins.analyse(ka, au.part_triangles(asm, a), kb, au.part_triangles(asm, b))
    except ValueError as e:
        raise pp.PlanError(f'Ensamble no factible: {e}') from e
    if fit is None:
        return None
    if min(fit.part.size[:2]) < cup_d_m:
        raise pp.PlanError(f'{fit.part.name}: más angosta que la ventosa')
    steps = []
    for s, off, extra in ((fit.base, np.zeros(3), {'fixed': True}), (fit.part, fit.offset, {'insertion': fit})):
        p = _rot_z(origin_yaw) @ off + [origin_xy[0], origin_xy[1], table_z]
        if np.hypot(p[0], p[1]) > reach_m:
            raise pp.PlanError(f'{s.name}: destino a {1000 * np.hypot(p[0], p[1]):.0f} mm de la base (alcance {1000 * reach_m:.0f} mm)')
        top = float(p[2] + s.height)
        up = top + (fit.depth if off.any() else 0.0) + 0.02
        P = asm.parts[s.name]
        steps.append(PlaceStep(name=P.name, path=P.path, color=P.color, target_xy=p[:2].copy(), target_top_z=top,
                               piece_yaw=pp.wrap(origin_yaw), approach_xyz=np.array([p[0], p[1], up]),
                               place_xyz=np.array([p[0], p[1], top]), retreat_xyz=np.array([p[0], p[1], up]),
                               size_xyz=s.size.copy(), **extra))
    warns = [f'{steps[0].name}: debe estar fija en la mesa; el robot solo encaja {steps[1].name} '
             f'(entra {1000 * fit.depth:.0f} mm, juego {1000 * fit.clearance:.1f} mm por lado, {1000 * fit.capture:.1f} mm en la boca)']
    if fit.capture < 0.001:
        warns.append(f'{steps[1].name}: menos de 1 mm de juego en la boca; el robot erra 0.3-1.2 mm y puede no entrar')
    return steps, warns


def build_steps(
    usd_path: str,
    origin_xy: tuple[float, float] = (0.30, -0.10),
    table_z: float = 0.0,
    origin_yaw: float = 0.0,
    clearance_m: float = 0.06,
    release_gap_m: float = 0.001,
    reach_m: float = 0.42,
    cup_d_m: float = 0.02,
) -> tuple[list[PlaceStep], list[str]]:
    """Valida el USD y devuelve (pasos de colocación ordenados, avisos).

    Lanza `pick_place.PlanError` si el USD no es coherente o no es factible para el Lite 6.
    """
    _ensure_pxr()
    from lite6_handeye import assembly_plan as ap_mod
    from lite6_handeye import assembly_usd as au

    asm = au.load(usd_path)
    fitted = _insertion_steps(asm, au, origin_xy, table_z, origin_yaw, clearance_m, reach_m, cup_d_m)
    if fitted is not None:
        return fitted
    val_issues = au.validate(asm)
    if val_issues:
        raise pp.PlanError('USD inválido:\n  - ' + '\n  - '.join(val_issues))

    order, plan_issues, warns = ap_mod.plan(
        asm, cup_d_m=cup_d_m, reach_m=reach_m, origin_xy=origin_xy,
    )
    if plan_issues:
        raise pp.PlanError('Ensamble no factible:\n  - ' + '\n  - '.join(plan_issues))

    bounds = {k: au.world_bounds(asm, p) for k, p in asm.parts.items()}
    z0 = min(lo[2] for lo, _ in bounds.values())
    Rz = _rot_z(origin_yaw)
    ox, oy = float(origin_xy[0]), float(origin_xy[1])

    steps: list[PlaceStep] = []
    max_top_z = table_z
    for k in order:
        part = asm.parts[k]
        lo, hi = bounds[k]
        size_xyz = hi - lo
        # Centro de la cara superior en el marco del ensamble (con base apoyada en z0)
        top_local = np.array([(lo[0] + hi[0]) * 0.5, (lo[1] + hi[1]) * 0.5, hi[2] - z0], dtype=float)
        top_world = Rz @ top_local + np.array([ox, oy, table_z], dtype=float)
        r = float(np.hypot(top_world[0], top_world[1]))
        if r > reach_m:
            raise pp.PlanError(
                f'{part.name}: destino ({1000 * top_world[0]:.1f}, {1000 * top_world[1]:.1f}) mm '
                f'a {1000 * r:.0f} mm de la base (alcance {1000 * reach_m:.0f} mm)'
            )
        part_yaw = float(np.arctan2(part.T[1, 0], part.T[0, 0]))
        target_yaw = pp.wrap(part_yaw + origin_yaw)
        target_top_z = float(top_world[2])
        safe_z = max(max_top_z, target_top_z) + clearance_m
        place_xyz = np.array([top_world[0], top_world[1], target_top_z + release_gap_m], dtype=float)
        approach_xyz = np.array([top_world[0], top_world[1], safe_z], dtype=float)
        retreat_xyz = np.array([top_world[0], top_world[1], target_top_z + clearance_m], dtype=float)
        steps.append(PlaceStep(
            name=part.name,
            path=part.path,
            color=part.color,
            target_xy=top_world[:2].copy(),
            target_top_z=target_top_z,
            piece_yaw=target_yaw,
            approach_xyz=approach_xyz,
            place_xyz=place_xyz,
            retreat_xyz=retreat_xyz,
            size_xyz=size_xyz,
        ))
        max_top_z = max(max_top_z, target_top_z)
    return steps, warns


def verify_kinematics(
    steps: list[PlaceStep],
    tcp_offset: float = 0.071,
    seed_q: np.ndarray | None = None,
    tool_yaw: float | None = None,
) -> list[dict]:
    """Verifica IK continua (approach -> place -> retreat) para todos los pasos en el Lite 6.

    Devuelve una lista de diccionarios con `q_approach`, `qs_down`, `qs_up` por paso.
    Lanza `pick_place.PlanError` si algún tramo no tiene IK válida o cambia de rama.
    """
    q_seed = np.array([0.0, 0.3, 1.0, 0.0, 0.7, 0.0], dtype=float) if seed_q is None else np.asarray(seed_q, float)
    checked = []
    for st in steps:
        yaw = float(np.arctan2(st.target_xy[1], st.target_xy[0])) if tool_yaw is None else float(tool_yaw)
        q_app = pp.solve(st.approach_xyz, yaw, q_seed, tcp_offset)
        qs_down = pp.line(st.approach_xyz, st.place_xyz, yaw, q_app, tcp_offset)
        qs_up = pp.line(st.place_xyz, st.retreat_xyz, yaw, qs_down[-1], tcp_offset)
        checked.append({
            'name': st.name,
            'yaw': yaw,
            'q_approach': q_app,
            'qs_down': qs_down,
            'qs_up': qs_up,
        })
        q_seed = qs_up[-1]
    return checked


def format_plan(steps: list[PlaceStep], warns: list[str], checked: list[dict] | None = None) -> str:
    lines = [f'Secuencia de ensamble ({len(steps)} pieza(s)):']
    for i, st in enumerate(steps, 1):
        ik_tag = ''
        if checked is not None:
            ik_tag = f'  IK OK ({len(checked[i - 1]["qs_down"])}↓/{len(checked[i - 1]["qs_up"])}↑)'
        lines.append(
            f'  {i}. {st.name:14s} destino=({1000 * st.target_xy[0]:6.1f}, {1000 * st.target_xy[1]:6.1f}) mm  '
            f'tope_z={1000 * st.target_top_z:5.1f} mm  aprox_z={1000 * st.approach_xyz[2]:5.1f} mm  '
            f'yaw={np.degrees(st.piece_yaw):5.1f}°{ik_tag}'
        )
    for w in warns:
        lines.append(f'  aviso: {w}')
    return '\n'.join(lines)


def main():
    _ensure_pxr()
    ap = argparse.ArgumentParser(description='Traduce un ensamble USD a poses de colocación y verifica IK del Lite 6.')
    ap.add_argument('usd', help='Archivo .usda / .usd del ensamble')
    ap.add_argument('--origin', nargs=2, type=float, default=[0.30, -0.10], metavar=('X', 'Y'),
                    help='Origen (x, y) de la zona de ensamble en link_base en metros (defecto: 0.30 -0.10)')
    ap.add_argument('--yaw-deg', type=float, default=0.0, help='Giro de la zona de ensamble en grados (defecto: 0)')
    ap.add_argument('--table-z', type=float, default=0.0, help='Altura Z de la mesa en metros (defecto: 0.0)')
    ap.add_argument('--clearance', type=float, default=0.06, help='Holgura vertical de aproximación en m (defecto: 0.06)')
    ap.add_argument('--tcp-offset', type=float, default=0.071, help='Offset TCP de la ventosa en m (defecto: 0.071)')
    args = ap.parse_args()

    try:
        steps, warns = build_steps(
            args.usd,
            origin_xy=(args.origin[0], args.origin[1]),
            table_z=args.table_z,
            origin_yaw=np.radians(args.yaw_deg),
            clearance_m=args.clearance,
        )
        checked = verify_kinematics(steps, tcp_offset=args.tcp_offset)
    except pp.PlanError as e:
        print(f'ERROR: {e}', file=sys.stderr)
        sys.exit(1)

    print(format_plan(steps, warns, checked))
    print('OK: plan y cinemática inversa (IK) verificados para el Lite 6')


if __name__ == '__main__':
    main()
