# Soporte ZED 2i para la brida del Lite 6, compatible con la Vacuum Gripper Lite.
# Ejecutar: freecadcmd -c "exec(open('generar_soporte.py').read())"
# Marco: origen = centro de la brida (link_eef), Z+ sale del robot. La cámara mira a +Z y su "arriba" es +Y.
# Necesita en REF (no se versionan, son de terceros) zed2i.step y gripper_posicionado.step.
import os
import FreeCAD as App, Part
from FreeCAD import Vector as V

REF = os.environ.get("REF_CAD", os.path.expanduser("~/Work/adaptador_zed2i"))
OUT = os.environ.get("OUT_CAD", os.getcwd())

# --- Cámara (medida en zed2i.step: x = largo, y- = frente, z = arriba) ---
STEP_CENTER = V(-36.65, 4.50, 6.39)  # centro de los 4 M3 traseros, en el plano trasero
CAM_L, CAM_H, CAM_D = 175.53, 31.12, 37.8
CAM_Y = -70.0                        # centro de la cámara respecto del eje de la brida
M3_X, M3_Y = 76.7, 7.0               # 4 roscas M3 traseras (7.7 mm de profundidad)
USB_Y = -4.6                         # centro del conector USB-C respecto del centro de la cámara
BASELINE = 120.0

# --- Brida y ventosa (igual que adaptador_orbbec v3) ---
DISC_R, DISC_T = 38.75, 10.0
BASE_T = 6.0                         # piso trasero: hace de tope de los M3 x 12 (entran SCREW_L - BASE_T)
FLANGE_HOLE_D, FLANGE_HOLE_X = 6.4, 31.5
TOOL_CLEAR_R = 41.0
RIB_H = 15.0
RIB_TOP_R, RIB_FOOT_R = 4.0, 5.5     # redondeos de la nervadura, arriba y en la base

# --- Bandeja ---
CLR, WALL = 0.4, 3.0
CORNER_R = 10.0                      # esquinas del bolsillo: la cámara es menos redonda que un estadio
RIM_H = 10.0                         # borde que abraza la cámara: alinea y rigidiza
M3_CLR_D = 3.4
SCREW_L = 12.0                       # tornillos M3 Allen, sin arandela
CABLE_SLOT = (38.0, 18.0)            # paso del conector USB-C con tornillos de bloqueo
WINDOW = (38.0, 18.0)
WINDOW_X = 44.0


def stadium(L, H, h, z0=0.0, cx=0.0, cy=0.0):
    r = H / 2.0
    s = Part.makeBox(L - H, H, h, V(cx - (L - H) / 2, cy - r, z0))
    for sx in (-1, 1):
        s = s.fuse(Part.makeCylinder(r, h, V(cx + sx * (L - H) / 2, cy, z0)))
    return s.removeSplitter()


def rounded(L, H, r, h, z0, cy):
    s = Part.makeBox(L, H, h, V(-L / 2, cy - H / 2, z0))
    return s.makeFillet(r, [e for e in s.Edges if abs(e.tangentAt(e.FirstParameter).z) > 0.99])


in_L, in_H = CAM_L + 2 * CLR, CAM_H + 2 * CLR
out_L, out_H = in_L + 2 * WALL, in_H + 2 * WALL

b = Part.makeCylinder(DISC_R, DISC_T)
b = b.fuse(Part.makeBox(2 * DISC_R, abs(CAM_Y), BASE_T, V(-DISC_R, CAM_Y, 0)))
b = b.fuse(rounded(out_L, out_H, CORNER_R + WALL, BASE_T + RIM_H, 0, CAM_Y))
rib_y0 = CAM_Y + out_H / 2 - 1
b = b.fuse(Part.makeBox(2 * DISC_R, -TOOL_CLEAR_R - rib_y0, RIB_H, V(-DISC_R, rib_y0, 0)))
b = b.cut(rounded(in_L, in_H, CORNER_R, 60, BASE_T, CAM_Y))
b = b.cut(stadium(CABLE_SLOT[0], CABLE_SLOT[1], BASE_T + 2, -1, 0, CAM_Y + USB_Y))
for sx in (-1, 1):
    b = b.cut(stadium(WINDOW[0], WINDOW[1], BASE_T + 2, -1, sx * WINDOW_X, CAM_Y))
    b = b.cut(Part.makeCylinder(FLANGE_HOLE_D / 2, DISC_T + 2, V(sx * FLANGE_HOLE_X, 0, -1)))
    for sy in (-1, 1):
        b = b.cut(Part.makeCylinder(M3_CLR_D / 2, BASE_T + 2, V(sx * M3_X, CAM_Y + sy * M3_Y, -1)))
b = b.removeSplitter()


def corner(y, z, r, sy, sz):
    """Material entre la esquina (y, z) y el arco de radio r; sy, sz = hacia dónde está el centro."""
    c = Part.makeBox(2 * DISC_R, r, r, V(-DISC_R, min(y, y + sy * r), min(z, z + sz * r)))
    return c.cut(Part.makeCylinder(r, 2 * DISC_R, V(-DISC_R, y + sy * r, z + sz * r), V(1, 0, 0)))


# makeFillet falla en estas aristas, por eso se construyen los redondeos a mano
b = b.cut(corner(-TOOL_CLEAR_R, RIB_H, RIB_TOP_R, -1, -1))
b = b.fuse(corner(-TOOL_CLEAR_R, BASE_T, RIB_FOOT_R, 1, 1)).removeSplitter()

# --- Cámara y ventosa posicionadas ---
cam = Part.Shape()
cam.read(os.path.join(REF, "zed2i.step"))
cam.translate(STEP_CENTER * -1)
cam.rotate(V(0, 0, 0), V(1, 0, 0), -90)   # frente (-y) -> +Z, arriba (+z) -> +Y
cam.translate(V(0, CAM_Y, BASE_T))
grip = Part.Shape()
grip.read(os.path.join(REF, "gripper_posicionado.step"))

# --- Verificaciones ---
print("cámara bbox:", cam.BoundBox)
# +0.02 mm: la trasera apoya justo en el piso y las caras coplanares confunden a la booleana
print("interferencia soporte-cámara  mm3: %.2f" % b.common(cam.translated(V(0, 0, 0.02))).Volume)
ring = b.common(Part.makeBox(400, 60, RIM_H - 0.5, V(-200, CAM_Y - 30, BASE_T + 0.5)))
print("holgura borde-cámara mm: %.2f" % ring.distToShape(cam)[0])
print("interferencia soporte-ventosa mm3: %.2f" % b.common(grip).Volume)
print("distancia cámara-ventosa mm: %.1f" % cam.distToShape(grip)[0])
for sx in (-1, 1):
    for sy in (-1, 1):
        # La rosca sigue hueca en la cámara: un perno de Ø2.4 x 5 no debe tocar material
        pin = Part.makeCylinder(1.2, 5.0, V(sx * M3_X, CAM_Y + sy * M3_Y, BASE_T + 0.2))
        print("rosca M3 (%+.1f, %+.1f) choque mm3: %.2f" % (sx * M3_X, sy * M3_Y, pin.common(cam).Volume))
        # Tornillo completo (vástago al diámetro de broca) y cabeza Allen de Ø5.5 x 3
        for extra in (0.0, 1.0, 1.9, 2.5):
            tip = Part.makeCylinder(1.2, SCREW_L + extra, V(sx * M3_X, CAM_Y + sy * M3_Y, 0))
            print("  M3x%.0f, entra %.1f mm, +%.1f mm de margen: choque mm3 %.2f" % (
                SCREW_L, SCREW_L - BASE_T, extra, tip.common(cam).Volume))
        head = Part.makeCylinder(2.75, 0.2, V(sx * M3_X, CAM_Y + sy * M3_Y, 0)).cut(
            Part.makeCylinder(M3_CLR_D / 2, 0.2, V(sx * M3_X, CAM_Y + sy * M3_Y, 0)))
        print("  apoyo de la cabeza: %.0f %%" % (100 * head.common(b).Volume / head.Volume))
m = b.Volume / 1000 * 1.27
print("soporte válido:", b.isValid(), "sólidos:", len(b.Solids), "vol cm3: %.1f" % (b.Volume / 1000),
      "PETG macizo g: %.0f" % m, b.BoundBox)
cg = [(m, b.Solids[0].CenterOfMass), (230.0, cam.Solids[0].CenterOfMass), (250.0, grip.Solids[0].CenterOfMass)]
M = sum(x[0] for x in cg)
print("herramienta (macizo, sin cable ni tornillos) g: %.0f  cg: %s" % (
    M, [round(sum(x[0] * x[1][k] for x in cg) / M, 1) for k in range(3)]))

b.exportStep(os.path.join(OUT, "soporte_zed2i.step"))
b.exportStl(os.path.join(OUT, "soporte_zed2i.stl"))
cam.exportStep(os.path.join(REF, "camara_posicionada.step"))
print("OK")
