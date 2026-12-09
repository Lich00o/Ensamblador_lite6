"""Tests del exportador CAD (.FCStd y .step) a USD (UsdPhysics)."""
import os
import sys

import pytest

pxr = pytest.importorskip('pxr')
from pxr import Gf, Usd, UsdGeom, UsdPhysics  # noqa: E402,F401


def _freecad():
    os.environ.setdefault('FREECAD_USER_HOME', '/tmp')
    for p in ('/usr/lib/freecad/lib', '/usr/lib/freecad/Mod/Assembly'):
        if p not in sys.path and os.path.isdir(p):
            sys.path.append(p)
    return pytest.importorskip('FreeCAD')


# Pirámide de referencia: en el repo (cad/) o, dentro del contenedor lite6_gpu, en la carpeta
# montada docker/data/ensambles (/home/ubuntu/.ros/lite6_handeye/ensambles).
_PIRAMIDE = 'piramide_3_cubos_h1.5mm.usda'
_PIRAMIDE_DIRS = (
    os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', '..', 'cad', 'piramide_3_cubos'),
    os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', '..', 'docker', 'data', 'ensambles'),
    '/home/ubuntu/.ros/lite6_handeye/ensambles',
)


def _piramide_usd():
    for d in _PIRAMIDE_DIRS:
        p = os.path.normpath(os.path.join(d, _PIRAMIDE))
        if os.path.isfile(p):
            return p
    pytest.skip(f'no se encontró {_PIRAMIDE} en {_PIRAMIDE_DIRS}')


def test_cad_to_usd_from_step_tower(tmp_path):
    """Exporta un STEP multi-pieza (torre de 3 cubos) a USD, infiere uniones y valida 1 a 1."""
    FreeCAD = _freecad()
    import Import
    from lite6_handeye import assembly_plan, assembly_usd, cad_to_usd

    step_path = str(tmp_path / 'torre.step')
    doc = FreeCAD.newDocument('torre_src')
    objs = []
    for idx, name in enumerate(('rojo', 'celeste', 'verde')):
        b = doc.addObject('Part::Box', name)
        b.Label = name
        b.Length = b.Width = b.Height = 29.0
        b.Placement.Base = FreeCAD.Vector(0.0, 0.0, 29.0 * idx)
        objs.append(b)
    doc.recompute()
    Import.export(objs, step_path)
    FreeCAD.closeDocument(doc.Name)

    usd_path = str(tmp_path / 'torre.usda')
    res = cad_to_usd.export_cad_to_usd(step_path, usd_path)
    assert res['issues'] == []
    assert res['n_parts'] == 3
    assert res['n_joints'] == 2
    assert res['joints_source'] == 'contact_inferred'
    asm = assembly_usd.load(usd_path)
    order, p_issues, _ = assembly_plan.plan(asm)
    assert p_issues == []
    assert [asm.parts[k].name for k in order] == ['rojo', 'celeste', 'verde']


def test_cad_to_usd_from_step_bridge(tmp_path):
    """Exporta un STEP de puente de 3 cubos a USD: sin ciclos y factible con aviso de puente."""
    FreeCAD = _freecad()
    import Import
    from lite6_handeye import assembly_plan, assembly_usd, cad_to_usd

    step_path = str(tmp_path / 'puente.step')
    doc = FreeCAD.newDocument('puente_src')
    specs = [('rojo', (-29.0, 0.0, 0.0)), ('celeste', (0.0, 0.0, 0.0)), ('verde', (-14.5, 0.0, 29.0))]
    objs = []
    for name, (x, y, z) in specs:
        b = doc.addObject('Part::Box', name)
        b.Label = name
        b.Length = b.Width = b.Height = 29.0
        b.Placement.Base = FreeCAD.Vector(x, y, z)
        objs.append(b)
    doc.recompute()
    Import.export(objs, step_path)
    FreeCAD.closeDocument(doc.Name)

    usd_path = str(tmp_path / 'puente.usda')
    res = cad_to_usd.export_cad_to_usd(step_path, usd_path)
    assert res['issues'] == []
    assert res['n_parts'] == 3
    assert res['n_joints'] == 2
    asm = assembly_usd.load(usd_path)
    order, p_issues, warns = assembly_plan.plan(asm)
    assert p_issues == []
    assert any('puente' in w for w in warns)
    assert asm.parts[order[-1]].name == 'verde'


def test_cad_to_usd_from_fcstd_assembly(tmp_path):
    """Exporta un .FCStd con uniones del banco Assembly (Grounded, Fixed y Revolute) a USD."""
    FreeCAD = _freecad()
    JointObject = pytest.importorskip('JointObject')
    from lite6_handeye import assembly_usd, cad_to_usd

    fc_path = str(tmp_path / 'ensamble.FCStd')
    doc = FreeCAD.newDocument('asm_src')
    asm_obj = doc.addObject('Assembly::AssemblyObject', 'Assembly')
    jg = asm_obj.newObject('Assembly::JointGroup', 'Joints')

    b1 = doc.addObject('Part::Box', 'Base'); b1.Label = 'Base'
    b1.Length = b1.Width = 40.0; b1.Height = 10.0
    b2 = doc.addObject('Part::Box', 'Columna'); b2.Label = 'Columna'
    b2.Length = b2.Width = 20.0; b2.Height = 30.0
    b2.Placement.Base = FreeCAD.Vector(10.0, 10.0, 10.0)
    b3 = doc.addObject('Part::Box', 'Brazo'); b3.Label = 'Brazo'
    b3.Length = 40.0; b3.Width = 10.0; b3.Height = 10.0
    b3.Placement.Base = FreeCAD.Vector(15.0, 15.0, 40.0)
    for b in (b1, b2, b3):
        asm_obj.addObject(b)

    gj = jg.newObject('App::FeaturePython', 'GroundBase')
    JointObject.GroundedJoint(gj, b1)

    j1 = jg.newObject('App::FeaturePython', 'FijaBaseCol')
    JointObject.Joint(j1, 0)                                     # Fixed
    j1.Reference1 = (b1, [''])
    j1.Reference2 = (b2, [''])
    j1.Placement1 = FreeCAD.Placement(FreeCAD.Vector(20.0, 20.0, 10.0), FreeCAD.Rotation())
    j1.Placement2 = FreeCAD.Placement(FreeCAD.Vector(10.0, 10.0, 0.0), FreeCAD.Rotation())

    j2 = jg.newObject('App::FeaturePython', 'GiroColBrazo')
    JointObject.Joint(j2, 1)                                     # Revolute
    j2.Reference1 = (b2, [''])
    j2.Reference2 = (b3, [''])
    j2.Placement1 = FreeCAD.Placement(FreeCAD.Vector(10.0, 10.0, 30.0), FreeCAD.Rotation())
    j2.Placement2 = FreeCAD.Placement(FreeCAD.Vector(5.0, 5.0, 0.0), FreeCAD.Rotation())
    j2.EnableAngleMin = True; j2.AngleMin = -90.0
    j2.EnableAngleMax = True; j2.AngleMax = 90.0

    doc.recompute()
    doc.saveAs(fc_path)
    FreeCAD.closeDocument(doc.Name)

    usd_path = str(tmp_path / 'ensamble.usda')
    res = cad_to_usd.export_cad_to_usd(fc_path, usd_path)
    assert res['issues'] == []
    assert res['joints_source'] == 'freecad_assembly'
    assert res['n_parts'] == 3
    assert res['n_joints'] == 3
    asm = assembly_usd.load(usd_path)
    kinds = sorted(j.kind for j in asm.joints)
    assert kinds == ['fixed', 'fixed', 'revolute']
    rev = next(j for j in asm.joints if j.kind == 'revolute')
    assert rev.axis == 'Z' and rev.limits == (-90.0, 90.0)


def test_assembly_exec_steps_and_ik():
    """Traduce la pirámide 3 cubos (h=1.5 mm) a poses en link_base y verifica IK continua del Lite 6."""
    import numpy as np
    from lite6_handeye import assembly_exec as aex
    from lite6_handeye import pick_place as pp

    usd = _piramide_usd()
    steps, warns = aex.build_steps(usd, origin_xy=(0.30, -0.10), table_z=0.0, origin_yaw=0.0)
    assert [s.name for s in steps] == ['cubo_izq', 'cubo_der', 'cubo_sup']
    assert any('puente' in w for w in warns)
    # Separación entre centros de cubo_izq y cubo_der = 30 + 1.5 = 31.5 mm
    dist_base = float(np.linalg.norm(steps[1].target_xy - steps[0].target_xy))
    assert abs(dist_base - 0.0315) < 1e-4
    # Alturas de cara superior: 30 mm los dos de abajo, 60 mm el de arriba
    assert abs(steps[0].target_top_z - 0.030) < 1e-4
    assert abs(steps[1].target_top_z - 0.030) < 1e-4
    assert abs(steps[2].target_top_z - 0.060) < 1e-4

    checked = aex.verify_kinematics(steps, tcp_offset=0.071)
    assert len(checked) == 3
    for c in checked:
        assert len(c['qs_down']) >= 1 and len(c['qs_up']) >= 1

    # Con rotación de la zona 90°, los dos cubos base se alinean sobre Y en lugar de X
    steps_rot, _ = aex.build_steps(usd, origin_xy=(0.30, -0.10), table_z=0.0, origin_yaw=np.pi / 2)
    dxy = steps_rot[1].target_xy - steps_rot[0].target_xy
    assert abs(dxy[0]) < 1e-4 and abs(abs(dxy[1]) - 0.0315) < 1e-4

    # Fuera de alcance -> debe fallar antes de mover nada
    with pytest.raises(pp.PlanError):
        aex.build_steps(usd, origin_xy=(0.60, 0.0))


def test_assembly_sim_generates_full_trajectory():
    """Simula la pirámide 3 cubos (h=1.5 mm) y verifica fases, vacío y poses finales."""
    import numpy as np
    from lite6_handeye import assembly_sim

    usd = _piramide_usd()
    sim = assembly_sim.simulate_assembly(usd, origin_xy=(0.30, -0.10), origin_yaw_deg=0.0)
    assert len(sim['parts']) == 3
    assert len(sim['frames']) > 100
    # Se trabaja en orden sobre los 3 cubos y el vacío se activa en cada uno
    seen_active = []
    for fr in sim['frames']:
        if fr['active_name'] and (not seen_active or seen_active[-1] != fr['active_name']):
            seen_active.append(fr['active_name'])
    assert seen_active == ['cubo_izq', 'cubo_der', 'cubo_sup']
    assert any(fr['vacuum'] for fr in sim['frames'])
    # En el último cuadro todas las piezas están colocadas en su destino exacto
    last = sim['frames'][-1]
    assert all(p['status'] == 'colocado' for p in last['parts'])
    for pm, ps in zip(sim['parts'], last['parts']):
        assert np.linalg.norm(np.array(ps['center']) - np.array(pm['target_center'])) < 1e-4
