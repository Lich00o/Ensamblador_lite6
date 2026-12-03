"""Lectura y validación de ensambles en USD (entrada del ensamblador).

El ensamble llega como USD (exportado desde Fusion, Inventor, SolidWorks, SolidCraft o FreeCAD, directamente o
por un conversor). Las piezas son prims con UsdPhysics.RigidBodyAPI (o, si no hay ninguno, los hijos directos
del prim por defecto) y las uniones son UsdPhysics.Joint (fija, de rotación, prismática, ...). Las poses del
archivo son las del ensamble ARMADO: son el destino de cada pieza.

validate() revisa la coherencia interna (nivel 1). La correspondencia 1 a 1 con el CAD (nivel 2) se compara
contra un STEP del mismo ensamble en otro paso.

    python3 -m lite6_handeye.assembly_usd ensamble.usd
"""
from __future__ import annotations

import sys
from dataclasses import dataclass, field

import numpy as np
from pxr import Gf, Usd, UsdGeom, UsdPhysics


@dataclass
class Part:
    path: str
    name: str
    T: np.ndarray                 # pose en el mundo del ensamble armado (4x4, metros)
    size: np.ndarray              # caja envolvente alineada a la pieza (m)
    color: tuple | None = None    # displayColor de su geometría (rgb 0-1), si tiene


@dataclass
class Joint:
    path: str
    kind: str                     # fixed | revolute | prismatic | spherical | distance | generic
    body0: str | None
    body1: str | None
    anchor0: np.ndarray | None    # punto de la unión en el mundo, visto desde body0
    anchor1: np.ndarray | None    # ... y desde body1 (deben coincidir con el ensamble armado)
    axis: str | None = None
    limits: tuple | None = None
    axis_world: np.ndarray | None = None   # eje de la unión en el mundo (rotación/prismática)


@dataclass
class Assembly:
    path: str
    meters_per_unit: float
    up_axis: str
    parts: dict = field(default_factory=dict)       # path -> Part
    joints: list = field(default_factory=list)
    parts_from_rigid_bodies: bool = True


KINDS = [(UsdPhysics.FixedJoint, 'fixed'), (UsdPhysics.RevoluteJoint, 'revolute'),
         (UsdPhysics.PrismaticJoint, 'prismatic'), (UsdPhysics.SphericalJoint, 'spherical'),
         (UsdPhysics.DistanceJoint, 'distance')]


def _world(prim, mpu):
    m = UsdGeom.Xformable(prim).ComputeLocalToWorldTransform(Usd.TimeCode.Default())
    T = np.array(m, dtype=float).T                  # Gf es de filas (v * M): transponer a columnas
    T[:3, 3] *= mpu
    return T


def _local_bbox_size(prim, mpu):
    cache = UsdGeom.BBoxCache(Usd.TimeCode.Default(), [UsdGeom.Tokens.default_, UsdGeom.Tokens.render])
    r = cache.ComputeUntransformedBound(prim).ComputeAlignedRange()
    return np.zeros(3) if r.IsEmpty() else np.array(r.GetSize(), dtype=float) * mpu


def _anchor(joint, idx, T_body, mpu):
    if T_body is None:
        return None
    pos = (joint.GetLocalPos0Attr() if idx == 0 else joint.GetLocalPos1Attr()).Get()
    p = np.zeros(3) if pos is None else np.array(pos, dtype=float) * mpu
    # localPos está en el marco del cuerpo SIN escala del mundo: se aplica rotación y traslación del cuerpo
    R = T_body[:3, :3] / np.linalg.norm(T_body[:3, :3], axis=0)
    return R @ p + T_body[:3, 3]


def _display_color(prim):
    for q in Usd.PrimRange(prim):
        if q.IsA(UsdGeom.Gprim):
            c = UsdGeom.Gprim(q).GetDisplayColorAttr().Get()
            if c:
                return tuple(float(v) for v in c[0])
    return None


def world_bounds(asm: Assembly, part: Part):
    """Caja alineada al mundo (lo, hi) de la pieza en el ensamble armado (m)."""
    pts = part_triangles(asm, part).reshape(-1, 3)
    return pts.min(0), pts.max(0)


def load(path: str) -> Assembly:
    st = Usd.Stage.Open(path)
    if st is None:
        raise ValueError(f'no se pudo abrir {path}')
    mpu = float(UsdGeom.GetStageMetersPerUnit(st))
    asm = Assembly(path, mpu, str(UsdGeom.GetStageUpAxis(st)))
    prims = [p for p in st.Traverse() if p.HasAPI(UsdPhysics.RigidBodyAPI)]
    if not prims:                                   # sin física: hijos directos del prim por defecto
        asm.parts_from_rigid_bodies = False
        root = st.GetDefaultPrim() or st.GetPseudoRoot()
        prims = [c for c in root.GetChildren() if c.IsA(UsdGeom.Xformable) and not c.IsA(UsdPhysics.Joint)]
    for p in prims:
        asm.parts[str(p.GetPath())] = Part(str(p.GetPath()), p.GetName(), _world(p, mpu), _local_bbox_size(p, mpu),
                                           _display_color(p))
    for p in st.Traverse():
        if not p.IsA(UsdPhysics.Joint):
            continue
        j = UsdPhysics.Joint(p)
        kind = next((k for cls, k in KINDS if p.IsA(cls)), 'generic')
        b = [j.GetBody0Rel().GetTargets(), j.GetBody1Rel().GetTargets()]
        b0, b1 = (str(t[0]) if t else None for t in b)
        T0 = asm.parts[b0].T if b0 in asm.parts else (_world(st.GetPrimAtPath(b0), mpu) if b0 and st.GetPrimAtPath(b0) else None)
        T1 = asm.parts[b1].T if b1 in asm.parts else (_world(st.GetPrimAtPath(b1), mpu) if b1 and st.GetPrimAtPath(b1) else None)
        jt = Joint(str(p.GetPath()), kind, b0, b1, _anchor(j, 0, T0, mpu), _anchor(j, 1, T1, mpu))
        if kind in ('revolute', 'prismatic'):
            cls = UsdPhysics.RevoluteJoint if kind == 'revolute' else UsdPhysics.PrismaticJoint
            jj = cls(p)
            jt.axis = str(jj.GetAxisAttr().Get())
            jt.limits = (jj.GetLowerLimitAttr().Get(), jj.GetUpperLimitAttr().Get())
            e = {'X': [1.0, 0, 0], 'Y': [0, 1.0, 0], 'Z': [0, 0, 1.0]}.get(jt.axis, [0, 0, 1.0])
            q = j.GetLocalRot0Attr().Get()
            Rj = np.eye(3) if q is None else np.array(Gf.Matrix3d(Gf.Rotation(q)), dtype=float).T
            Rb = np.eye(3) if T0 is None else T0[:3, :3] / np.linalg.norm(T0[:3, :3], axis=0)
            jt.axis_world = Rb @ Rj @ np.array(e)
        asm.joints.append(jt)
    return asm


def part_triangles(asm: Assembly, part: Part) -> np.ndarray:
    """Triángulos (n, 3, 3) de la geometría de la pieza en el mundo (m): mallas, cubos y, si no hay, su caja."""
    st = Usd.Stage.Open(asm.path) if not hasattr(asm, '_stage') else asm._stage
    asm._stage = st
    tris = []
    for prim in Usd.PrimRange(st.GetPrimAtPath(part.path)):
        T = _world(prim, asm.meters_per_unit)
        if prim.IsA(UsdGeom.Mesh):
            m = UsdGeom.Mesh(prim)
            pts, cnt, idx = m.GetPointsAttr().Get(), m.GetFaceVertexCountsAttr().Get(), m.GetFaceVertexIndicesAttr().Get()
            if not pts or not cnt:
                continue
            P = np.array(pts, dtype=float) * asm.meters_per_unit
            P = P @ (T[:3, :3] / asm.meters_per_unit * asm.meters_per_unit).T + T[:3, 3]
            k = 0
            for c in cnt:
                f = idx[k:k + c]
                for i in range(1, c - 1):                 # abanico: polígonos -> triángulos
                    tris.append(P[[f[0], f[i], f[i + 1]]])
                k += c
        elif prim.IsA(UsdGeom.Cube):
            h = float(UsdGeom.Cube(prim).GetSizeAttr().Get() or 2.0) / 2 * asm.meters_per_unit
            tris.extend(_box_tris(np.array([-h, -h, -h]), np.array([h, h, h]), T))
    if not tris:                                      # sin geometría reconocida: su caja envolvente
        h = part.size / 2
        tris.extend(_box_tris(-h, h, part.T))
    return np.array(tris)


def _box_tris(lo, hi, T):
    c = np.array([[x, y, z] for x in (lo[0], hi[0]) for y in (lo[1], hi[1]) for z in (lo[2], hi[2])])
    c = c @ T[:3, :3].T + T[:3, 3]
    faces = [(0, 1, 3, 2), (4, 6, 7, 5), (0, 4, 5, 1), (2, 3, 7, 6), (0, 2, 6, 4), (1, 5, 7, 3)]
    return [c[[a, b, d]] for a, b, cc, d in faces] + [c[[b, cc, d]] for a, b, cc, d in faces]


def tree(asm: Assembly):
    """Árbol de ensamble: (raíz, {pieza: (padre, unión)}) recorriendo las uniones desde la base (la unida al
    mundo o, si no hay, la de más uniones). Las piezas sueltas quedan como raíces extra."""
    adj = {k: [] for k in asm.parts}
    root = None
    for j in asm.joints:
        if j.body0 in adj and j.body1 in adj:
            adj[j.body0].append((j.body1, j))
            adj[j.body1].append((j.body0, j))
        elif (j.body0 is None) != (j.body1 is None):
            root = j.body1 or j.body0
    if root not in adj:                               # sin unión al mundo: la base es la pieza más baja
        root = min(adj, key=lambda k: world_bounds(asm, asm.parts[k])[0][2]) if adj else None
    parent, order = {}, []
    for start in [root] + [k for k in adj if k != root]:
        if start is None or start in parent or start in order:
            continue
        parent[start] = (None, None)
        queue = [start]
        while queue:
            v = queue.pop(0)
            order.append(v)
            for w, j in adj[v]:
                if w not in parent:
                    parent[w] = (v, j)
                    queue.append(w)
    return root, parent, order


def validate(asm: Assembly, anchor_tol_m: float = 1e-3) -> list[str]:
    """Problemas de coherencia interna (lista vacía = OK)."""
    issues = []
    if not asm.parts:
        issues.append('no hay piezas')
    if abs(asm.meters_per_unit - 1.0) > 1e-9:
        issues.append(f'unidades: metersPerUnit={asm.meters_per_unit} (se convierte a metros; revisar que sea lo exportado)')
    if asm.up_axis != 'Z':
        issues.append(f'eje vertical {asm.up_axis} (el robot usa Z)')
    for pt in asm.parts.values():
        if not np.all(pt.size > 0):
            issues.append(f'{pt.name}: sin geometría o de tamaño cero {np.round(1000 * pt.size, 1)} mm')
        s = np.linalg.norm(pt.T[:3, :3], axis=0)
        if np.any(np.abs(s - 1.0) > 1e-6):
            issues.append(f'{pt.name}: tiene escala {np.round(s, 4)} (la pieza real no se escala)')
    if not asm.joints:
        issues.append('sin uniones UsdPhysics: el orden de ensamble no se puede deducir')
    adj = {k: set() for k in asm.parts}
    for j in asm.joints:
        name = j.path.rsplit('/', 1)[-1]
        for b in (j.body0, j.body1):
            if b is None:
                continue                            # unión al mundo: válida (la base)
            if b not in asm.parts:
                issues.append(f'{name}: une {b}, que no es una pieza')
        if j.anchor0 is not None and j.anchor1 is not None:
            d = float(np.linalg.norm(j.anchor0 - j.anchor1))
            if d > anchor_tol_m:
                issues.append(f'{name}: los anclajes no coinciden en el ensamble armado ({1000 * d:.1f} mm)')
        if j.limits is not None and None not in j.limits and j.limits[0] > j.limits[1]:
            issues.append(f'{name}: límite inferior > superior {j.limits}')
        if j.body0 in adj and j.body1 in adj:
            adj[j.body0].add(j.body1)
            adj[j.body1].add(j.body0)
    if asm.joints and asm.parts:
        seen, comps = set(), 0
        for start in asm.parts:
            if start in seen:
                continue
            comps += 1
            stack = [start]
            while stack:
                v = stack.pop()
                if v not in seen:
                    seen.add(v)
                    stack.extend(adj[v] - seen)
        if comps > 1:
            issues.append(f'el ensamble tiene {comps} grupos sin unión entre sí (piezas sueltas)')
        n_edges = sum(len(a) for a in adj.values()) // 2
        if n_edges > len(asm.parts) - comps:
            issues.append('las uniones forman ciclos (lazo cerrado): el orden de ensamble es ambiguo')
    return issues


def summary(asm: Assembly) -> str:
    out = [f'{asm.path}: {len(asm.parts)} pieza(s), {len(asm.joints)} unión(es), metersPerUnit={asm.meters_per_unit}, '
           f'eje {asm.up_axis}' + ('' if asm.parts_from_rigid_bodies else ' (sin RigidBodyAPI: piezas = hijos de la raíz)')]
    for p in asm.parts.values():
        out.append(f'  pieza {p.name:16s} pos {np.round(1000 * p.T[:3, 3], 1)} mm  caja {np.round(1000 * p.size, 1)} mm')
    for j in asm.joints:
        nm = lambda b: b.rsplit('/', 1)[-1] if b else 'mundo'  # noqa: E731
        extra = f' eje {j.axis} límites {j.limits}' if j.axis else ''
        out.append(f'  unión {j.path.rsplit("/", 1)[-1]:16s} {j.kind:9s} {nm(j.body0)} -> {nm(j.body1)}{extra}')
    return '\n'.join(out)


def main():
    asm = load(sys.argv[1])
    print(summary(asm))
    issues = validate(asm)
    print('\nOK: ensamble coherente' if not issues else '\nPROBLEMAS:\n  - ' + '\n  - '.join(issues))
    sys.exit(1 if issues else 0)


if __name__ == '__main__':
    main()
