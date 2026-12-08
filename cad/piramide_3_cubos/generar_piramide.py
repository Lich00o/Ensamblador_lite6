#!/usr/bin/env python3
"""Genera ensambles STEP de 3 cubos de 30 x 30 x 30 mm (2 abajo con holgura lateral y 1 centrado encima).

    python3 cad/piramide_3_cubos/generar_piramide.py                  # holgura 0 mm -> piramide_3_cubos.step
    python3 cad/piramide_3_cubos/generar_piramide.py --holgura 1.5    # holgura 1.5 mm
"""
import argparse
import os
import sys

os.environ.setdefault('FREECAD_USER_HOME', '/tmp')
if '/usr/lib/freecad/lib' not in sys.path and os.path.isdir('/usr/lib/freecad/lib'):
    sys.path.append('/usr/lib/freecad/lib')

import FreeCAD  # type: ignore
import Import   # type: ignore

L = 30.0  # mm (3 x 3 x 3 cm)


def generar(out: str, holgura_mm: float = 0.0) -> str:
    g = float(holgura_mm)
    cubos = [
        ('cubo_izq', (-L - g / 2.0, -L / 2.0, 0.0)),
        ('cubo_der', (g / 2.0, -L / 2.0, 0.0)),
        ('cubo_sup', (-L / 2.0, -L / 2.0, L)),
    ]
    os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
    doc = FreeCAD.newDocument('piramide_3_cubos')
    objs = []
    for nombre, (x, y, z) in cubos:
        b = doc.addObject('Part::Box', nombre)
        b.Label = nombre
        b.Length = L
        b.Width = L
        b.Height = L
        b.Placement.Base = FreeCAD.Vector(x, y, z)
        objs.append(b)
    doc.recompute()
    Import.export(objs, out)
    FreeCAD.closeDocument(doc.Name)
    return out


def main():
    ap = argparse.ArgumentParser(description='Genera STEP de pirámide de 3 cubos (30 mm) con holgura lateral.')
    ap.add_argument('salida', nargs='?', default=None, help='Ruta del archivo .step')
    ap.add_argument('--holgura', type=float, default=0.0,
                    help='Separación horizontal en mm entre los 2 cubos inferiores (defecto 0.0)')
    args = ap.parse_args()
    base_dir = os.path.dirname(os.path.abspath(__file__))
    if args.salida:
        out = args.salida
    elif args.holgura > 0:
        out = os.path.join(base_dir, f'piramide_3_cubos_h{args.holgura:g}mm.step')
    else:
        out = os.path.join(base_dir, 'piramide_3_cubos.step')
    print(f'STEP generado (holgura {args.holgura:g} mm): {generar(out, args.holgura)}')


if __name__ == '__main__':
    main()
