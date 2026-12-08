"""Exportador CAD (FreeCAD .FCStd y STEP .step/.stp) a USD con UsdPhysics.

Convierte un ensamble CAD en un archivo USD listo para assembly_usd / assembly_plan / assembly_view:
- unidades en metros (mm del CAD -> m), eje vertical Z;
- cada pieza como Xform (pose mundial sin escala) con UsdPhysics.RigidBodyAPI, MassAPI y malla local UsdGeom.Mesh;
- uniones UsdPhysics:
  - en .FCStd con el banco Assembly: exporta Fixed, Revolute, Slider (Prismatic), Ball (Spherical), Distance y
    GroundedJoint (fija al mundo) con sus anclajes, ejes y límites;
  - en .step/.stp (o .FCStd sin uniones): infiere uniones fijas de contacto entre piezas que se tocan, formando
    un árbol de abajo hacia arriba (sin ciclos redundantes);
- valida el USD resultante (coherencia interna + correspondencia 1 a 1 de poses/cajas contra el CAD + factibilidad).

    python3 -m lite6_handeye.cad_to_usd entrada.step salida.usda [--view vista.png]
"""
from __future__ import annotations

import argparse
import os
import re
import sys
from dataclasses import dataclass

import numpy as np


def _ensure_pxr():
    """Importa pxr; en Arch Linux re-ejecuta con LD_PRELOAD=libjemalloc.so.2 si falla por static TLS."""
    try:
        from pxr import Gf, Usd, UsdGeom, UsdPhysics
        return Gf, Usd, UsdGeom, UsdPhysics
    except ImportError as e:
        jemalloc = '/usr/lib/libjemalloc.so.2'
        if 'static TLS' in str(e) and os.path.exists(jemalloc) and jemalloc not in os.environ.get('LD_PRELOAD', ''):
            env = os.environ.copy()
            env['LD_PRELOAD'] = (jemalloc + ':' + env.get('LD_PRELOAD', '')).rstrip(':')
            os.execvpe(sys.executable, [sys.executable] + sys.argv, env)
        raise


def _ensure_freecad():
    """Importa pxr antes que FreeCAD y carga FreeCAD, Part, Import."""
    _ensure_pxr()
    os.environ.setdefault('FREECAD_USER_HOME', '/tmp')
    for p in ('/usr/lib/freecad/lib', '/usr/lib/freecad/Mod/Assembly'):
        if os.path.isdir(p) and p not in sys.path:
            sys.path.append(p)
    import FreeCAD  # type: ignore
    import Import   # type: ignore
    import Part     # type: ignore
    return FreeCAD, Part, Import


@dataclass
class CadPart:
    obj: object
    usd_name: str
    label: str
    T_world: np.ndarray           # 4x4 en metros (pose del Xform)
    verts_m: np.ndarray           # (N, 3) vértices en marco local de la pieza (m)
    tris: np.ndarray              # (M, 3) índices de triángulos
    world_shape: object           # Part.Shape en coordenadas mundiales (mm) para contactos y validación
    bbox_lo_m: np.ndarray         # (3,) caja envolvente mundial mínima (m)
    bbox_hi_m: np.ndarray         # (3,) caja envolvente mundial máxima (m)
    mass_kg: float
    color: tuple[float, float, float] | None = None


def _sanitize_name(name: str, used: set[str]) -> str:
    s = re.sub(r'[^A-Za-z0-9_]', '_', name.strip() or 'pieza')
    if s[0].isdigit():
        s = 'p_' + s
    base, k = s, 2
    while s in used:
        s = f'{base}_{k}'
        k += 1
    used.add(s)
    return s


def _placement_to_T_m(pl) -> np.ndarray:
    """FreeCAD Placement (mm) -> matriz 4x4 homogénea en metros."""
    m = pl.toMatrix()
    T = np.array([[m.A11, m.A12, m.A13, m.A14 * 1e-3],
                  [m.A21, m.A22, m.A23, m.A24 * 1e-3],
                  [m.A31, m.A32, m.A33, m.A34 * 1e-3],
                  [0.0, 0.0, 0.0, 1.0]], dtype=float)
    return T


def _rot_to_quatf(rot):
    """FreeCAD Rotation -> pxr.Gf.Quatf (w, x, y, z)."""
    from pxr import Gf
    qx, qy, qz, qw = rot.Q
    return Gf.Quatf(float(qw), float(qx), float(qy), float(qz))


def _T_to_pos_quat(T: np.ndarray):
    """Matriz 4x4 (sin escala) -> (Gf.Vec3d pos, Gf.Quatf rot)."""
    from pxr import Gf
    R = T[:3, :3]
    tr = float(np.trace(R))
    if tr > 0:
        s = 2.0 * np.sqrt(tr + 1.0)
        w, x, y, z = 0.25 * s, (R[2, 1] - R[1, 2]) / s, (R[0, 2] - R[2, 0]) / s, (R[1, 0] - R[0, 1]) / s
    elif R[0, 0] > R[1, 1] and R[0, 0] > R[2, 2]:
        s = 2.0 * np.sqrt(1.0 + R[0, 0] - R[1, 1] - R[2, 2])
        w, x, y, z = (R[2, 1] - R[1, 2]) / s, 0.25 * s, (R[0, 1] + R[1, 0]) / s, (R[0, 2] + R[2, 0]) / s
    elif R[1, 1] > R[2, 2]:
        s = 2.0 * np.sqrt(1.0 + R[1, 1] - R[0, 0] - R[2, 2])
        w, x, y, z = (R[0, 2] - R[2, 0]) / s, (R[0, 1] + R[1, 0]) / s, 0.25 * s, (R[1, 2] + R[2, 1]) / s
    else:
        s = 2.0 * np.sqrt(1.0 + R[2, 2] - R[0, 0] - R[1, 1])
        w, x, y, z = (R[1, 0] - R[0, 1]) / s, (R[0, 2] + R[2, 0]) / s, (R[1, 2] + R[2, 1]) / s, 0.25 * s
    return Gf.Vec3d(*[float(v) for v in T[:3, 3]]), Gf.Quatf(float(w), float(x), float(y), float(z))


def _obj_color(obj) -> tuple[float, float, float] | None:
    vo = getattr(obj, 'ViewObject', None)
    if vo is None:
        return None
    for attr in ('ShapeColor', 'DiffuseColor'):
        c = getattr(vo, attr, None)
        if c:
            rgb = c[0] if isinstance(c, (list, tuple)) and isinstance(c[0], (list, tuple)) else c
            if len(rgb) >= 3:
                return tuple(float(v) for v in rgb[:3])
    return None


def _is_assembly_joint(obj) -> bool:
    return hasattr(obj, 'JointType') and hasattr(obj, 'Reference1') and hasattr(obj, 'Reference2')


def _is_grounded_joint(obj) -> bool:
    return hasattr(obj, 'ObjectToGround')


def _collect_parts(doc, FreeCAD, deflection_mm: float, density_kg_m3: float,
                   recenter_identity: bool) -> list[CadPart]:
    """Recolecta piezas sólidas hoja del documento FreeCAD (soporta Assembly, App::Part, App::Link y Part::Feature)."""
    # Evitar duplicar hijos internos de un PartDesign::Body (Pad, Sketch, etc.) o de una operación booleana
    skip = set()
    for o in doc.Objects:
        if o.TypeId == 'PartDesign::Body':
            for ch in getattr(o, 'Group', []):
                skip.add(ch)
        elif o.isDerivedFrom('Part::Feature') and hasattr(o, 'OutList'):
            # Si una operación Part (Cut, Fuse, etc.) consume otros sólidos, saltar los insumos si están ocultos
            for ch in o.OutList:
                if ch.isDerivedFrom('Part::Feature') and getattr(ch, 'Visibility', True) is False:
                    skip.add(ch)

    raw_items = []  # (obj, world_pl, local_shape, label, color)
    visited = set()

    def walk(obj, parent_pl):
        if obj in skip or obj in visited:
            return
        if _is_assembly_joint(obj) or _is_grounded_joint(obj):
            return
        if obj.TypeId in ('Assembly::JointGroup', 'App::Origin', 'App::Plane', 'App::Line'):
            return
        pl = parent_pl.multiply(obj.Placement) if hasattr(obj, 'Placement') else parent_pl
        if obj.TypeId == 'App::Link':
            linked = getattr(obj, 'LinkedObject', None)
            if linked is not None and hasattr(linked, 'Shape') and not linked.Shape.isNull() and linked.Shape.Solids:
                local_sh = linked.Shape.copy()
                local_sh.Placement = FreeCAD.Placement()
                raw_items.append((obj, pl, local_sh, obj.Label, _obj_color(obj) or _obj_color(linked)))
            return
        if obj.TypeId in ('Assembly::AssemblyObject', 'App::Part', 'App::DocumentObjectGroup'):
            visited.add(obj)
            for ch in getattr(obj, 'Group', []):
                walk(ch, pl)
            return
        if hasattr(obj, 'Shape') and not obj.Shape.isNull() and obj.Shape.Solids:
            visited.add(obj)
            local_sh = obj.Shape.copy()
            local_sh.Placement = FreeCAD.Placement()
            raw_items.append((obj, pl, local_sh, obj.Label, _obj_color(obj)))

    # Empezar por raíces (objetos sin padre contenedor)
    roots = [o for o in doc.Objects if not o.InList]
    for r in roots:
        walk(r, FreeCAD.Placement())
    # Respaldo por si algún sólido quedó con InList solo de uniones
    for o in doc.Objects:
        if o not in visited and o not in skip and hasattr(o, 'Shape') and not o.Shape.isNull() and o.Shape.Solids:
            if not any(p.TypeId in ('PartDesign::Body', 'Assembly::AssemblyObject', 'App::Part') for p in o.InList):
                walk(o, FreeCAD.Placement())

    used_names: set[str] = set()
    parts: list[CadPart] = []
    for obj, world_pl, local_sh, label, color in raw_items:
        world_sh = local_sh.copy()
        world_sh.Placement = world_pl
        bb = world_sh.BoundBox
        verts_raw, tris_raw = local_sh.tessellate(deflection_mm)
        if not verts_raw or not tris_raw:
            continue
        verts_m = np.array([[v.x, v.y, v.z] for v in verts_raw], dtype=float) * 1e-3
        tris = np.array(tris_raw, dtype=int)
        T = _placement_to_T_m(world_pl)
        # En STEP sin uniones, las piezas suelen venir con Placement=Identidad y geometría desplazada:
        # recentrar el marco local al centro de la caja para que part.T[:3, 3] sea la posición real de la pieza.
        if recenter_identity and np.allclose(T, np.eye(4), atol=1e-9):
            c = 0.5 * (verts_m.min(0) + verts_m.max(0))
            if np.linalg.norm(c) > 1e-6:
                verts_m = verts_m - c
                T = np.eye(4)
                T[:3, 3] = c
        vol_m3 = max(float(local_sh.Volume) * 1e-9, 1e-7)
        mass_kg = max(vol_m3 * density_kg_m3, 0.005)
        parts.append(CadPart(
            obj=obj,
            usd_name=_sanitize_name(label, used_names),
            label=label,
            T_world=T,
            verts_m=verts_m,
            tris=tris,
            world_shape=world_sh,
            bbox_lo_m=np.array([bb.XMin, bb.YMin, bb.ZMin], dtype=float) * 1e-3,
            bbox_hi_m=np.array([bb.XMax, bb.YMax, bb.ZMax], dtype=float) * 1e-3,
            mass_kg=mass_kg,
            color=color,
        ))
    return parts


def _resolve_ref_part(ref, obj_to_part: dict) -> CadPart | None:
    """Resuelve Reference1/Reference2 de FreeCAD Assembly a la pieza CadPart correspondiente."""
    if not ref:
        return None
    root_obj = ref[0] if isinstance(ref, (tuple, list)) else ref
    if root_obj in obj_to_part:
        return obj_to_part[root_obj]
    # En Assembly, Reference suele ser (AssemblyObject, ['Parte.Cara1'])
    subs = ref[1] if isinstance(ref, (tuple, list)) and len(ref) > 1 else []
    for sub in subs:
        for tok in str(sub).split('.'):
            for o, cp in obj_to_part.items():
                if o.Name == tok or o.Label == tok:
                    return cp
    return None


def _extract_fc_joints(doc, parts: list[CadPart]):
    """Lee uniones explícitas del banco Assembly de FreeCAD."""
    obj_to_part = {p.obj: p for p in parts}
    joints = []
    used: set[str] = set()
    for o in doc.Objects:
        if getattr(o, 'Suppressed', False):
            continue
        if _is_grounded_joint(o):
            target = getattr(o, 'ObjectToGround', None)
            cp = obj_to_part.get(target)
            if cp is not None:
                joints.append({
                    'name': _sanitize_name(o.Label or 'grounded', used),
                    'kind': 'fixed',
                    'body0': None,
                    'body1': cp,
                    'pos0_m': cp.T_world[:3, 3].copy(),
                    'pos1_m': np.zeros(3),
                    'rot0': None,
                    'rot1': None,
                    'limits': None,
                })
        elif _is_assembly_joint(o):
            jtype = str(o.JointType)
            kind_map = {'Fixed': 'fixed', 'Revolute': 'revolute', 'Slider': 'prismatic',
                        'Ball': 'spherical', 'Distance': 'distance'}
            kind = kind_map.get(jtype, 'generic')
            p0 = _resolve_ref_part(o.Reference1, obj_to_part)
            p1 = _resolve_ref_part(o.Reference2, obj_to_part)
            if p0 is None or p1 is None or p0 is p1:
                continue
            pl1, pl2 = o.Placement1, o.Placement2
            pos0_m = np.array([pl1.Base.x, pl1.Base.y, pl1.Base.z], dtype=float) * 1e-3
            pos1_m = np.array([pl2.Base.x, pl2.Base.y, pl2.Base.z], dtype=float) * 1e-3
            limits = None
            if kind == 'revolute':
                lo = float(o.AngleMin) if getattr(o, 'EnableAngleMin', False) else None
                hi = float(o.AngleMax) if getattr(o, 'EnableAngleMax', False) else None
                if lo is not None or hi is not None:
                    limits = (lo, hi)
            elif kind == 'prismatic':
                lo = float(o.LengthMin) * 1e-3 if getattr(o, 'EnableLengthMin', False) else None
                hi = float(o.LengthMax) * 1e-3 if getattr(o, 'EnableLengthMax', False) else None
                if lo is not None or hi is not None:
                    limits = (lo, hi)
            joints.append({
                'name': _sanitize_name(o.Label or o.Name, used),
                'kind': kind,
                'body0': p0,
                'body1': p1,
                'pos0_m': pos0_m,
                'pos1_m': pos1_m,
                'rot0': pl1.Rotation,
                'rot1': pl2.Rotation,
                'limits': limits,
            })
    return joints


def _infer_contact_joints(parts: list[CadPart], contact_tol_mm: float = 0.5):
    """Infiere uniones fijas entre piezas en contacto (para STEP o FCStd sin uniones).

    Forma un árbol sin ciclos priorizando apoyos verticales (pieza inferior -> pieza superior) y luego
    contactos laterales, para que el grafo sea conexo y válido para assembly_usd.validate().
    """
    if len(parts) == 1:
        p0 = parts[0]
        return [{
            'name': _sanitize_name(f'base_{p0.usd_name}', set()),
            'kind': 'fixed',
            'body0': None,
            'body1': p0,
            'pos0_m': p0.T_world[:3, 3].copy(),
            'pos1_m': np.zeros(3),
            'rot0': None,
            'rot1': None,
            'limits': None,
        }]
    candidates = []  # (prioridad, dist, idx_a, idx_b, contact_world_m)
    n = len(parts)
    for i in range(n):
        for j in range(i + 1, n):
            a, b = parts[i], parts[j]
            # Filtro rápido por caja envolvente (m)
            tol_m = contact_tol_mm * 1e-3
            if np.any(a.bbox_lo_m - b.bbox_hi_m > tol_m) or np.any(b.bbox_lo_m - a.bbox_hi_m > tol_m):
                continue
            dist, pts, _ = a.world_shape.distToShape(b.world_shape)
            if dist > contact_tol_mm or not pts:
                continue
            # Punto medio de todos los pares de contacto más cercanos
            mids = np.array([[(p1.x + p2.x) * 0.5, (p1.y + p2.y) * 0.5, (p1.z + p2.z) * 0.5]
                             for p1, p2 in pts], dtype=float) * 1e-3
            contact_m = mids.mean(axis=0)
            # Ordenar de abajo hacia arriba: a es la pieza más baja
            if b.bbox_lo_m[2] < a.bbox_lo_m[2] - 1e-4:
                ia, ib, a, b = j, i, b, a
            else:
                ia, ib = i, j
            # Prioridad 0: apoyo vertical (b apoyada sobre a); prioridad 1: contacto lateral
            vertical = abs(a.bbox_hi_m[2] - b.bbox_lo_m[2]) <= tol_m * 2
            prio = 0 if vertical else 1
            candidates.append((prio, float(dist), ia, ib, contact_m))

    candidates.sort(key=lambda c: (c[0], c[1], parts[c[2]].bbox_lo_m[2], parts[c[3]].bbox_lo_m[2]))
    parent = list(range(n))

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    joints = []
    used: set[str] = set()
    for _, _, ia, ib, cm in candidates:
        ra, rb = find(ia), find(ib)
        if ra == rb:
            continue                              # evitar ciclos cerrados
        parent[rb] = ra
        pa, pb = parts[ia], parts[ib]
        inv_a = np.linalg.inv(pa.T_world)
        inv_b = np.linalg.inv(pb.T_world)
        cm_h = np.append(cm, 1.0)
        joints.append({
            'name': _sanitize_name(f'{pa.usd_name}_{pb.usd_name}', used),
            'kind': 'fixed',
            'body0': pa,
            'body1': pb,
            'pos0_m': (inv_a @ cm_h)[:3],
            'pos1_m': (inv_b @ cm_h)[:3],
            'rot0': None,
            'rot1': None,
            'limits': None,
        })
    return joints


def _write_usd(out_path: str, parts: list[CadPart], joints: list[dict], root_name: str = 'ensamble'):
    from pxr import Gf, Usd, UsdGeom, UsdPhysics

    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    if os.path.exists(out_path):
        os.remove(out_path)
    st = Usd.Stage.CreateNew(out_path)
    UsdGeom.SetStageUpAxis(st, UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(st, 1.0)
    root_path = f'/{root_name}'
    st.SetDefaultPrim(UsdGeom.Xform.Define(st, root_path).GetPrim())

    for p in parts:
        p_path = f'{root_path}/{p.usd_name}'
        xf = UsdGeom.Xform.Define(st, p_path)
        pos, quat = _T_to_pos_quat(p.T_world)
        xf.AddTranslateOp().Set(pos)
        if abs(quat.GetReal() - 1.0) > 1e-6 or quat.GetImaginary().GetLength() > 1e-6:
            xf.AddOrientOp().Set(quat)
        mesh = UsdGeom.Mesh.Define(st, f'{p_path}/mesh')
        mesh.CreatePointsAttr([Gf.Vec3f(*[float(v) for v in pt]) for pt in p.verts_m])
        mesh.CreateFaceVertexCountsAttr([3] * len(p.tris))
        mesh.CreateFaceVertexIndicesAttr([int(idx) for idx in p.tris.reshape(-1)])
        if p.color is not None:
            mesh.CreateDisplayColorAttr([Gf.Vec3f(*p.color)])
        UsdPhysics.RigidBodyAPI.Apply(xf.GetPrim())
        UsdPhysics.MassAPI.Apply(xf.GetPrim()).CreateMassAttr(float(p.mass_kg))

    cls_map = {
        'fixed': UsdPhysics.FixedJoint,
        'revolute': UsdPhysics.RevoluteJoint,
        'prismatic': UsdPhysics.PrismaticJoint,
        'spherical': UsdPhysics.SphericalJoint,
        'distance': UsdPhysics.DistanceJoint,
        'generic': UsdPhysics.Joint,
    }
    for j in joints:
        j_path = f'{root_path}/{j["name"]}'
        cls = cls_map.get(j['kind'], UsdPhysics.Joint)
        jj = cls.Define(st, j_path)
        if j['body0'] is not None:
            jj.CreateBody0Rel().SetTargets([f'{root_path}/{j["body0"].usd_name}'])
        if j['body1'] is not None:
            jj.CreateBody1Rel().SetTargets([f'{root_path}/{j["body1"].usd_name}'])
        jj.CreateLocalPos0Attr(Gf.Vec3f(*[float(v) for v in j['pos0_m']]))
        jj.CreateLocalPos1Attr(Gf.Vec3f(*[float(v) for v in j['pos1_m']]))
        if j['rot0'] is not None:
            jj.CreateLocalRot0Attr(_rot_to_quatf(j['rot0']))
        if j['rot1'] is not None:
            jj.CreateLocalRot1Attr(_rot_to_quatf(j['rot1']))
        if j['kind'] in ('revolute', 'prismatic'):
            jj.CreateAxisAttr('Z')
            if j['limits'] is not None:
                lo, hi = j['limits']
                if lo is not None:
                    jj.CreateLowerLimitAttr(float(lo))
                if hi is not None:
                    jj.CreateUpperLimitAttr(float(hi))
    st.GetRootLayer().Save()


def verify_against_cad(usd_path: str, cad_parts: list[CadPart], tol_m: float = 0.5e-3) -> list[str]:
    """Validación nivel 2: comprueba correspondencia 1 a 1 entre el USD exportado y el CAD original."""
    from lite6_handeye import assembly_usd as au

    asm = au.load(usd_path)
    issues = au.validate(asm)
    if len(asm.parts) != len(cad_parts):
        issues.append(f'cantidad de piezas difiere: USD={len(asm.parts)} vs CAD={len(cad_parts)}')
    by_name = {p.name: p for p in asm.parts.values()}
    for cp in cad_parts:
        up = by_name.get(cp.usd_name)
        if up is None:
            issues.append(f'pieza {cp.usd_name} falta en el USD')
            continue
        ulo, uhi = au.world_bounds(asm, up)
        err_lo = float(np.max(np.abs(ulo - cp.bbox_lo_m)))
        err_hi = float(np.max(np.abs(uhi - cp.bbox_hi_m)))
        err = max(err_lo, err_hi)
        if err > tol_m:
            issues.append(f'{cp.usd_name}: caja en USD difiere {1000 * err:.2f} mm respecto del CAD')
    return issues


def export_cad_to_usd(cad_path: str, out_path: str, deflection_mm: float = 0.2,
                      contact_tol_mm: float = 0.5, density_kg_m3: float = 1200.0) -> dict:
    """Convierte .FCStd o .step/.stp a USD y valida contra el CAD original."""
    FreeCAD, _, Import = _ensure_freecad()
    ext = os.path.splitext(cad_path)[1].lower()
    if ext not in ('.fcstd', '.step', '.stp'):
        raise ValueError(f'formato no soportado: {ext} (usar .FCStd, .step o .stp)')

    if ext == '.fcstd':
        doc = FreeCAD.openDocument(os.path.abspath(cad_path))
    else:
        doc = FreeCAD.newDocument('cad_import')
        Import.insert(os.path.abspath(cad_path), doc.Name)
        doc.recompute()

    try:
        has_explicit = any(_is_assembly_joint(o) or _is_grounded_joint(o) for o in doc.Objects)
        parts = _collect_parts(doc, FreeCAD, deflection_mm, density_kg_m3,
                               recenter_identity=not has_explicit)
        if not parts:
            raise ValueError(f'no se encontraron piezas sólidas en {cad_path}')
        joints = _extract_fc_joints(doc, parts) if has_explicit else _infer_contact_joints(parts, contact_tol_mm)
        joints_source = 'freecad_assembly' if has_explicit else 'contact_inferred'
        _write_usd(out_path, parts, joints)
        issues = verify_against_cad(out_path, parts)
        return {
            'out_path': out_path,
            'n_parts': len(parts),
            'n_joints': len(joints),
            'joints_source': joints_source,
            'issues': issues,
        }
    finally:
        FreeCAD.closeDocument(doc.Name)


def main():
    ap = argparse.ArgumentParser(description='Exporta un ensamble CAD (.FCStd / .step) a USD (UsdPhysics).')
    ap.add_argument('entrada', help='Archivo .FCStd, .step o .stp')
    ap.add_argument('salida', help='Archivo .usda o .usd de salida')
    ap.add_argument('--deflection', type=float, default=0.2, help='Deflexión lineal de teselado en mm (defecto 0.2)')
    ap.add_argument('--contact-tol', type=float, default=0.5, help='Tolerancia de contacto para STEP en mm (defecto 0.5)')
    ap.add_argument('--view', default=None, help='Opcional: guardar imagen explosionada + mapa de uniones (.png)')
    args = ap.parse_args()

    res = export_cad_to_usd(args.entrada, args.salida, deflection_mm=args.deflection,
                            contact_tol_mm=args.contact_tol)
    from lite6_handeye import assembly_plan as ap_mod, assembly_usd as au
    asm = au.load(args.salida)
    print(au.summary(asm))
    print(f'origen de uniones: {res["joints_source"]}')
    if res['issues']:
        print('\nVALIDACIÓN CAD↔USD CON PROBLEMAS:\n  - ' + '\n  - '.join(res['issues']))
    else:
        print('\nOK: USD coherente y 1 a 1 con el CAD')
    order, p_issues, warns = ap_mod.plan(asm)
    print('orden de colocación: ' + ' -> '.join(asm.parts[k].name for k in order))
    for w in warns:
        print('  aviso: ' + w)
    print('FACTIBLE con ventosa' if not p_issues else 'NO FACTIBLE con ventosa:\n  - ' + '\n  - '.join(p_issues))
    if args.view:
        from lite6_handeye import assembly_view
        assembly_view.render(args.salida, args.view)
        print(f'vista guardada en {args.view}')
    sys.exit(1 if res['issues'] else 0)


if __name__ == '__main__':
    main()
