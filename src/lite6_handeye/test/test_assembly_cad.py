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
