#!/usr/bin/env python3
"""Genera un marcador ArUco suelto para validar la exactitud del robot (aruco_go.py).

DICT_4X4_50 (el mismo diccionario del ChArUco) con un id que el tablero no usa (el 5x7 usa 0..16).
Lleva marcas en el margen blanco que señalan las líneas que pasan por el centro: así se ve a ojo si
la copa de la ventosa queda centrada. Imprimir al 100 % ("tamaño real") y medir el lado del marcador.

Uso: python3 make_aruco.py [id] [lado_mm]   -> aruco_4x4_50_id<id>_<lado>mm.png / .pdf (300 ppp)
"""
import sys

import cv2
import numpy as np

ID = int(sys.argv[1]) if len(sys.argv) > 1 else 20
SIDE_MM = float(sys.argv[2]) if len(sys.argv) > 2 else 40.0
DPI = 300
px_mm = DPI / 25.4
side = int(round(SIDE_MM * px_mm))
margin = int(round(15 * px_mm))
d = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
draw = cv2.aruco.generateImageMarker if hasattr(cv2.aruco, 'generateImageMarker') else cv2.aruco.drawMarker
m = draw(d, ID, side)
img = np.full((side + 2 * margin, side + 2 * margin), 255, np.uint8)
img[margin:margin + side, margin:margin + side] = m
c = margin + side // 2
t = max(2, int(round(0.4 * px_mm)))
for a, b in (((c, 0), (c, margin - int(3 * px_mm))), ((c, img.shape[0] - margin + int(3 * px_mm)), (c, img.shape[0])),
             ((0, c), (margin - int(3 * px_mm), c)), ((img.shape[1] - margin + int(3 * px_mm), c), (img.shape[1], c))):
    cv2.line(img, a, b, 0, t)
cv2.putText(img, f'DICT_4X4_50 id {ID}  {SIDE_MM:g} mm', (int(2 * px_mm), int(6 * px_mm)),
            cv2.FONT_HERSHEY_SIMPLEX, 0.9, 0, 2)
name = f'aruco_4x4_50_id{ID}_{SIDE_MM:g}mm'
cv2.imwrite(name + '.png', img)
try:
    from PIL import Image
    Image.fromarray(img).save(name + '.pdf', resolution=DPI)
    print(f'{name}.png y {name}.pdf ({img.shape[1] / px_mm:.0f} x {img.shape[0] / px_mm:.0f} mm a {DPI} ppp)')
except ImportError:
    print(f'{name}.png ({DPI} ppp; imprimir a tamaño real). PIL no está para el PDF')
