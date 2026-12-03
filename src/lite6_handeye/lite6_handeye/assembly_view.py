"""Vista explosionada + mapa de uniones de un ensamble USD, para validar a ojo que es 1 a 1 con el CAD.

    python3 -m lite6_handeye.assembly_view ensamble.usd [salida.png]

Paneles: ensamble armado | vista explosionada (cada pieza se separa de aquella a la que está unida, siguiendo el
árbol de uniones, con su nombre y una línea de trazos a su lugar de montaje; uniones con su tipo y eje) | mapa de
uniones (árbol de ensamble y resultado de la validación interna).
"""
from __future__ import annotations

import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from mpl_toolkits.mplot3d.art3d import Poly3DCollection  # noqa: E402

from lite6_handeye import assembly_plan as ap  # noqa: E402
from lite6_handeye import assembly_usd as au  # noqa: E402

KIND_ES = {'fixed': 'fija', 'revolute': 'rotación', 'prismatic': 'prismática', 'spherical': 'esférica',
           'distance': 'distancia', 'generic': 'genérica'}


def explode_offsets(asm, parts_tris, gap=1.0):
    """Desplazamiento de cada pieza: la del padre + un paso en la dirección padre -> hijo (si coinciden, el eje
    de la unión o +Z). El paso escala con el tamaño de la pieza."""
    root, parent, order = au.tree(asm)
    centers = {k: parts_tris[k].reshape(-1, 3).mean(0) for k in asm.parts}
    span = max(float(np.ptp(np.vstack([t.reshape(-1, 3) for t in parts_tris.values()]), axis=0).max()), 1e-3)
    off = {}
    for k in order:
        par, j = parent[k]
        if par is None:
            off[k] = np.zeros(3)
            continue
        d = centers[k] - centers[par]
        if np.linalg.norm(d) < 1e-6:
            d = j.axis_world if (j is not None and j.axis_world is not None) else np.array([0, 0, 1.0])
        d = d / np.linalg.norm(d)
        size = float(np.linalg.norm(asm.parts[k].size)) or 0.1 * span
        off[k] = off[par] + d * gap * (0.35 * span + size)
    return off, root, parent, order


def _draw(ax, asm, tris, off, names=True, joints=True, colors=None, parent=None):
    allp = []
    for i, (k, t) in enumerate(tris.items()):
        tt = t + off.get(k, 0)
        allp.append(tt.reshape(-1, 3))
        ax.add_collection3d(Poly3DCollection(tt, facecolor=colors[k], edgecolor=(0, 0, 0, 0.15),
                                             linewidths=0.3, alpha=0.85))
        if names:
            c = tt.reshape(-1, 3)
            top = c[np.argmax(c[:, 2])]
            ax.text(*(top + [0, 0, 0.004]), asm.parts[k].name, fontsize=8, weight='bold', ha='center')
        if np.linalg.norm(off.get(k, 0)) > 0:               # trazos desde su lugar de montaje
            c0 = t.reshape(-1, 3).mean(0)
            ax.plot(*np.c_[c0, c0 + off[k]], ls='--', lw=0.8, color=colors[k])
    if joints:
        for j in asm.joints:
            if j.anchor1 is None and j.anchor0 is None:
                continue
            b = j.body1 if j.body1 in off else j.body0
            a = (j.anchor1 if j.anchor1 is not None else j.anchor0) + off.get(b, 0)
            ax.scatter(*a, s=25, color='red', depthshade=False)
            lab = KIND_ES.get(j.kind, j.kind) + (f' {j.axis}' if j.axis else '')
            ax.text(*(a + [0.003, 0.003, 0]), lab, fontsize=7, color='red')
            if j.axis_world is not None:
                L = 0.25 * max(float(np.linalg.norm(asm.parts[b].size)), 0.01) if b in asm.parts else 0.01
                ax.quiver(*a, *(j.axis_world * L), color='red', lw=1.2, arrow_length_ratio=0.3)
    P = np.vstack(allp)
    lo, hi = P.min(0), P.max(0)
    c, r = (lo + hi) / 2, max(float((hi - lo).max()) / 2, 1e-3) * 1.1
    ax.set_xlim(c[0] - r, c[0] + r)
    ax.set_ylim(c[1] - r, c[1] + r)
    ax.set_zlim(c[2] - r, c[2] + r)
    ax.set_box_aspect((1, 1, 1))
    ax.set_xlabel('x (m)', fontsize=7)
    ax.set_ylabel('y (m)', fontsize=7)
    ax.set_zlabel('z (m)', fontsize=7)
    ax.tick_params(labelsize=6)
    ax.view_init(elev=22, azim=-55)


def render(path, out=None):
    asm = au.load(path)
    issues = au.validate(asm)
    tris = {k: au.part_triangles(asm, p) for k, p in asm.parts.items()}
    cmap = plt.get_cmap('tab10')
    colors = {k: (p.color + (1.0,)) if p.color else cmap(i % 10) for i, (k, p) in enumerate(asm.parts.items())}
    seq, p_issues, p_warns = ap.plan(asm)
    off, root, parent, order = explode_offsets(asm, tris)

    fig = plt.figure(figsize=(18, 7))
    ax1 = fig.add_subplot(1, 3, 1, projection='3d')
    _draw(ax1, asm, tris, {}, names=True, joints=False, colors=colors)
    ax1.set_title('Ensamble armado (poses del archivo)', fontsize=10)
    ax2 = fig.add_subplot(1, 3, 2, projection='3d')
    _draw(ax2, asm, tris, off, colors=colors, parent=parent)
    ax2.set_title('Vista explosionada (por uniones)', fontsize=10)

    ax3 = fig.add_subplot(1, 3, 3)
    ax3.axis('off')
    lines = [f'{path.rsplit("/", 1)[-1]}', f'{len(asm.parts)} pieza(s), {len(asm.joints)} unión(es), '
             f'metersPerUnit={asm.meters_per_unit}, eje {asm.up_axis}', '', 'Árbol de ensamble (base primero):']
    depth = {}
    for k in order:
        par, j = parent[k]
        depth[k] = 0 if par is None else depth[par] + 1
        p = asm.parts[k]
        pos = np.round(1000 * p.T[:3, 3], 1)
        if par is None:
            lines.append(f'{p.name}  [base]  pos {pos} mm')
        else:
            jl = KIND_ES.get(j.kind, j.kind) + (f', eje {j.axis}' if j.axis else '') + \
                (f', {j.limits[0]:g}..{j.limits[1]:g}' if j.limits and None not in j.limits else '')
            lines.append('    ' * depth[k] + f'└─ {p.name}  ({jl})  pos {pos} mm')
    lines += ['', 'Factibilidad con ventosa (Lite 6):',
              '  orden: ' + ' -> '.join(asm.parts[k].name for k in seq)]
    lines += [f'  aviso: {w}' for w in p_warns]
    lines += ['  FACTIBLE'] if not p_issues else [f'  ✗ {s}' for s in p_issues]
    lines += ['', 'Validación interna:'] + (['  OK: ensamble coherente'] if not issues else
                                             [f'  ✗ {s}' for s in issues])
    issues = issues + p_issues
    ax3.text(0.0, 1.0, '\n'.join(lines), va='top', ha='left', family='monospace', fontsize=9,
             color='black' if not issues else 'darkred', transform=ax3.transAxes)
    for k in asm.parts:                                    # leyenda de colores
        ax3.plot([], [], 's', color=colors[k], label=asm.parts[k].name)
    ax3.legend(loc='lower left', fontsize=8, frameon=False, ncol=2)
    ax3.set_title('Mapa de uniones', fontsize=10)
    fig.tight_layout()
    out = out or path.rsplit('.', 1)[0] + '_explosionado.png'
    fig.savefig(out, dpi=110)
    plt.close(fig)
    return out, issues


def main():
    out, issues = render(sys.argv[1], sys.argv[2] if len(sys.argv) > 2 else None)
    print(f'imagen: {out}')
    print('OK: ensamble coherente' if not issues else 'PROBLEMAS:\n  - ' + '\n  - '.join(issues))


if __name__ == '__main__':
    main()
