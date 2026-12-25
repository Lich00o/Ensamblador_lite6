"""Detección de cubos sobre la mesa con la cámara RGB de la muñeca (sin profundidad).

La cámara mira hacia abajo sobre una zona de la mesa. Se segmenta lo que no es fondo dentro de la
zona proyectada en la imagen y, para cada mancha, se ajusta la pose (x, y, yaw) del cubo apoyado en
la mesa cuya silueta proyectada (casco convexo de los 8 vértices) coincide con el contorno observado.
Tomar el centro de la mancha sesgaría unos mm: desde arriba también se ven los costados del cubo.

Todo en link_base. T_base_opt = FK(q) @ X (X = calibración eef -> óptico).
"""

from __future__ import annotations

import cv2
import numpy as np
from scipy.optimize import minimize

from lite6_handeye.pick_place import topdown_tcp


def observe_eef_pose(center_xy, cam_height, X_eef_opt, table_z=0.0, yaw=0.0):
    """Pose de link_eef (herramienta vertical, giro yaw) que deja el centro óptico sobre center_xy a
    cam_height de la mesa. El eje óptico queda vertical salvo el error de montaje de la cámara."""
    T_eef = topdown_tcp([0.0, 0.0, 0.0], yaw)          # misma orientación que la herramienta vertical
    p_opt = np.array([center_xy[0], center_xy[1], table_z + cam_height])
    T_eef[:3, 3] = p_opt - T_eef[:3, :3] @ X_eef_opt[:3, 3]
    return T_eef


def project(points_base, T_base_opt, K, D):
    T_opt_base = np.linalg.inv(T_base_opt)
    rvec, _ = cv2.Rodrigues(T_opt_base[:3, :3])
    uv, _ = cv2.projectPoints(np.asarray(points_base, np.float64).reshape(-1, 1, 3), rvec,
                              T_opt_base[:3, 3], K, D)
    return uv.reshape(-1, 2)


def pixel_to_plane(uv, T_base_opt, K, D, z):
    """Rayos de los píxeles intersecados con el plano horizontal z (link_base)."""
    und = cv2.undistortPoints(np.asarray(uv, np.float64).reshape(-1, 1, 2), K, D).reshape(-1, 2)
    rays = T_base_opt[:3, :3] @ np.c_[und, np.ones(len(und))].T          # 3 x N
    o = T_base_opt[:3, 3]
    s = (z - o[2]) / rays[2]
    return (o[:, None] + rays * s).T


def cube_corners(pose, size, table_z=0.0, height=None):
    """Vértices del prisma de base size x size apoyado en la mesa; height = alto (por defecto size: un cubo;
    2*size: dos cubos apilados)."""
    x, y, yaw = pose[:3]
    h = size / 2.0
    c, s = np.cos(yaw), np.sin(yaw)
    pts = []
    for dz in (0.0, size if height is None else height):
        for dx, dy in ((h, h), (-h, h), (-h, -h), (h, -h)):
            pts.append([x + c * dx - s * dy, y + s * dx + c * dy, table_z + dz])
    return np.array(pts)


def cube_silhouette(pose, size, T_base_opt, K, D, table_z=0.0, height=None):
    uv = project(cube_corners(pose, size, table_z, height), T_base_opt, K, D).astype(np.float32)
    return cv2.convexHull(uv).reshape(-1, 2)


def zone_mask(shape, T_base_opt, K, D, center, size, table_z=0.0, margin=0.02):
    hx, hy = size[0] / 2.0 + margin, size[1] / 2.0 + margin
    corners = [[center[0] + sx * hx, center[1] + sy * hy, table_z]
               for sx, sy in ((1, 1), (-1, 1), (-1, -1), (1, -1))]
    poly = project(corners, T_base_opt, K, D).astype(np.int32)
    m = np.zeros(shape[:2], np.uint8)
    cv2.fillConvexPoly(m, poly, 255)
    return m


def segment(bgr, roi, bg_regions, thr=30.0, min_area=200):
    """Contornos de lo que difiere de todos los fondos (en Lab) dentro de roi. bg_regions: máscaras
    de las que se toma el color mediano de cada fondo (p. ej. la zona y la mesa alrededor)."""
    lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB).astype(np.float32)
    dist = np.full(lab.shape[:2], np.inf, np.float32)
    for r in bg_regions:
        if np.count_nonzero(r):
            dist = np.minimum(dist, np.linalg.norm(lab - np.median(lab[r > 0], axis=0), axis=2))
    m = ((dist > thr) & (roi > 0)).astype(np.uint8) * 255
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    cnts, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    return [c.reshape(-1, 2).astype(np.float32) for c in cnts if cv2.contourArea(c) >= min_area]


def _poly_dist(poly, pts):
    """Distancia (px) de cada punto al borde del polígono."""
    poly = poly.reshape(-1, 1, 2).astype(np.float32)
    return np.array([abs(cv2.pointPolygonTest(poly, (float(u), float(v)), True)) for u, v in pts])


def _sample_boundary(poly, n=60):
    p = np.vstack([poly, poly[:1]])
    seg = np.linalg.norm(np.diff(p, axis=0), axis=1)
    t = np.linspace(0.0, seg.sum(), n, endpoint=False)
    out, acc, i = [], 0.0, 0
    for tt in t:
        while acc + seg[i] < tt:
            acc += seg[i]
            i += 1
        f = (tt - acc) / max(seg[i], 1e-9)
        out.append(p[i] + f * (p[i + 1] - p[i]))
    return np.array(out)


def fit_cube(contour, size, T_base_opt, K, D, table_z=0.0, fit_height=False, height=None):
    """Pose (x, y, yaw) del cubo cuya silueta mejor coincide con el contorno. Devuelve (pose, residuo_px).
    fit_height: también ajusta el alto del prisma apoyado en la mesa (pila de cubos): pose = (x, y, yaw, alto).
    El tamaño conocido de la base fija la escala, así que el alto se deduce de la proyección.
    height: alto conocido, si no es una arista (pila)."""
    obs = contour[::max(1, len(contour) // 120)]
    # inicio: centroide del contorno proyectado a media altura; yaw del rectángulo mínimo
    m = cv2.moments(contour)
    c_uv = [m['m10'] / m['m00'], m['m01'] / m['m00']]
    x0, y0, _ = pixel_to_plane([c_uv], T_base_opt, K, D, table_z + (height or size) / 2.0)[0]
    box = cv2.boxPoints(cv2.minAreaRect(contour))
    e = pixel_to_plane(box[:2], T_base_opt, K, D, table_z + (height or size))
    yaw0 = float(np.arctan2(e[1, 1] - e[0, 1], e[1, 0] - e[0, 0])) % (np.pi / 2)

    def cost(p):
        if fit_height and not (0.5 * size < p[3] < 6.0 * size):
            return 1e3
        sil = cube_silhouette(p, size, T_base_opt, K, D, table_z, p[3] if fit_height else height)
        a = _poly_dist(sil, obs)                                       # contorno -> modelo
        b = _poly_dist(contour, _sample_boundary(sil))                 # modelo -> contorno
        return float(np.mean(a) + np.mean(b)) / 2.0

    best = None
    starts = [(yaw, None) for yaw in (yaw0, yaw0 + np.pi / 4)]   # el rectángulo mínimo puede confundir la diagonal
    if fit_height:
        starts = [(yaw, k * size) for yaw in (yaw0, yaw0 + np.pi / 4) for k in (1, 2, 3)]
    for yaw, hgt in starts:
        p0 = [x0, y0, yaw] + ([hgt] if fit_height else [])
        simplex = [p0, [x0 + 0.003, y0, yaw] + p0[3:], [x0, y0 + 0.003, yaw] + p0[3:], [x0, y0, yaw + 0.1] + p0[3:]]
        if fit_height:
            simplex.append(p0[:3] + [hgt + 0.005])
        r = minimize(cost, p0, method='Nelder-Mead',
                     options={'xatol': 1e-5, 'fatol': 1e-4, 'maxiter': 2000, 'initial_simplex': simplex})
        if best is None or r.fun < best.fun:
            best = r
    out = best.x.copy()
    out[2] = (out[2] + np.pi / 4) % (np.pi / 2) - np.pi / 4
    return out, float(best.fun)


def detect_cubes(bgr, T_base_opt, K, D, zone_center, zone_size, size, table_z=0.0,
                 thr=30.0, max_residual_px=3.0):
    """Cubos dentro de la zona: lista de dicts {x, y, yaw, residual_px}, ordenados por x, y."""
    inner = zone_mask(bgr.shape, T_base_opt, K, D, zone_center, zone_size, table_z, margin=0.0)
    roi = zone_mask(bgr.shape, T_base_opt, K, D, zone_center, zone_size, table_z, margin=0.02)
    ring = cv2.bitwise_and(roi, cv2.bitwise_not(inner))      # mesa alrededor de la zona
    out = []
    for c in segment(bgr, roi, [inner, ring], thr):
        pose, res = fit_cube(c, size, T_base_opt, K, D, table_z)
        if res <= max_residual_px:
            out.append({'x': float(pose[0]), 'y': float(pose[1]), 'yaw': float(pose[2]), 'residual_px': res})
    return sorted(out, key=lambda d: (round(d['x'], 2), d['y']))


def segment_diff(bgr, ref_bgr, roi, thr=22.0, w_light=0.35, min_area=400, min_sat=None, hue=None, hue_tol=15):
    """Contornos de lo que cambió respecto de una foto de referencia de la zona vacía, tomada desde la
    MISMA pose (funciona sobre fondos con textura, como un ArUco). En Lab se le da menos peso a la
    luminosidad para no tomar sombras como pieza. min_sat (0-255, HSV): solo cuenta lo saturado; así los
    bordes de alto contraste del ArUco (desalineo de pocos px con la referencia) no se pegan a una pieza
    de color que lo toque. Mesa, cinta y ArUco: S <= 30; cinta verde S ~99; cubos de color: S >= 147.
    ref_bgr=None (desde una pose sin foto de referencia): solo saturación, usar min_sat ~120."""
    if ref_bgr is None:                   # sin foto de referencia (otra pose): solo color saturado
        if min_sat is None:
            raise ValueError('sin imagen de referencia hace falta min_sat')
        m = roi > 0
    else:
        a = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB).astype(np.float32)
        b = cv2.cvtColor(ref_bgr, cv2.COLOR_BGR2LAB).astype(np.float32)
        d = a - b
        d[..., 0] *= w_light
        dist = cv2.GaussianBlur(np.linalg.norm(d, axis=2), (5, 5), 0)
        m = (dist > thr) & (roi > 0)
    if min_sat is not None or hue is not None:
        hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
        if hue is not None and _hue_dist(hue, GREEN_HUE) <= GREEN_TOL:
            m &= (hsv[..., 1] > min(GREEN_MIN_SAT, min_sat if min_sat is not None else 255)) \
                & (hsv[..., 2] > GREEN_MIN_VAL)
        elif min_sat is not None:
            m &= hsv[..., 1] > min_sat
        if hue is not None:                 # solo un color (p. ej. el cubo de arriba de una pila de colores)
            dh = np.abs(hsv[..., 0].astype(np.int16) - int(hue))
            m &= np.minimum(dh, 180 - dh) <= hue_tol
    m = m.astype(np.uint8) * 255
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8))
    cnts, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    return [c.reshape(-1, 2).astype(np.float32) for c in cnts if cv2.contourArea(c) >= min_area], m


# Verde claro de los cubos impresos (H~65, S~116, V~164) contra la cinta verde de la mesa (H~68, S~136-148,
# V~114-120): mismo tono, el cubo satura MENOS que la cinta pero es más claro. Al segmentar verde se pide
# S > GREEN_MIN_SAT y V > GREEN_MIN_VAL en vez del min_sat general (medido en el barrido del 2026-12-10).
GREEN_HUE, GREEN_TOL, GREEN_MIN_SAT, GREEN_MIN_VAL = 68.0, 15.0, 85, 145
HUE_MIN_SAT = 85            # para medir el tono en el centro de un cubo ya detectado (mesa y aluminio: S <= 30)


def _hue_dist(a, b):
    d = abs(float(a) - float(b)) % 180.0
    return min(d, 180.0 - d)


def dominant_hue(bgr, center_uv, min_sat=HUE_MIN_SAT, r=15):
    """Tono (HSV, 0-179) de los píxeles saturados alrededor de center_uv: el color del cubo visto ahí."""
    if not np.all(np.isfinite(center_uv)):
        return None
    u, v = int(round(center_uv[0])), int(round(center_uv[1]))
    patch = bgr[max(0, v - r):max(0, v + r + 1), max(0, u - r):max(0, u + r + 1)]
    if patch.size == 0:                       # centro fuera de la imagen (cubo en el borde de la foto)
        return None
    hsv = cv2.cvtColor(patch, cv2.COLOR_BGR2HSV).reshape(-1, 3)
    h = hsv[hsv[:, 1] > min_sat, 0].astype(float)
    if len(h) < 20:
        return None
    ang = h * np.pi / 90.0                  # media circular (el rojo cruza 0/180)
    return float((np.degrees(np.arctan2(np.sin(ang).mean(), np.cos(ang).mean())) / 2.0) % 180.0)


def detect_cubes_diff(bgr, ref_bgr, T_base_opt, K, D, zone_center, zone_size, size, table_z=0.0,
                      thr=22.0, max_residual_px=3.0, min_sat=None, fit_height=False, hue=None):
    """Como detect_cubes, pero segmentando por diferencia con la foto de la zona vacía."""
    roi = zone_mask(bgr.shape, T_base_opt, K, D, zone_center, zone_size, table_z, margin=0.02)
    cnts, _ = segment_diff(bgr, ref_bgr, roi, thr, min_sat=min_sat, hue=hue)
    out = []
    for c in cnts:
        pose, res = fit_cube(c, size, T_base_opt, K, D, table_z, fit_height)
        if res <= max_residual_px:
            h = float(pose[3]) if fit_height else float(size)
            out.append({'x': float(pose[0]), 'y': float(pose[1]), 'yaw': float(pose[2]), 'residual_px': res,
                        'height': h, 'contour': c,
                        'edge_m': edge_estimate(c, pose[:3], size, T_base_opt, K, D, table_z, h)})
    return sorted(out, key=lambda d: (round(d['x'], 2), d['y']))


def edge_estimate(contour, pose, size, T_base_opt, K, D, table_z=0.0, height=None):
    """Arista aproximada del cubo observado: la silueta de un cubo escala con el cuadrado de su arista, así
    que arista ≈ size * sqrt(área observada / área del modelo de arista `size` en la misma pose). Sirve para
    elegir, entre cubos del mismo color, el más parecido a la medida nominal (no es una medición métrica
    fina: la perspectiva y los bordes redondeados la sesgan igual para todos)."""
    sil = cube_silhouette(pose, size, T_base_opt, K, D, table_z, height)
    a_model = float(cv2.contourArea(sil.astype(np.float32)))
    a_obs = float(cv2.contourArea(np.asarray(contour, np.float32)))
    if a_model <= 0:
        return float(size)
    return float(size * np.sqrt(a_obs / a_model))


def draw_cube_grid(img, f, size, T_base_opt, K, D, table_z=0.0, step=0.005, origin=(0.0, 0.0), scale=1.0):
    """Dibuja en img cómo se interpretó el cubo f (dict de detect_cubes_diff): cuadrícula de `step` m sobre su
    cara superior, ejes y centro en rojo (ahí apuntaría la ventosa), silueta ajustada en blanco y, si f trae
    'contour', el contorno realmente visto en celeste: si no coinciden, el centro no es confiable.
    origin y scale: recorte y ampliación de img respecto de la foto original."""
    def px(uv):                                    # 4 bits de fracción de píxel (shift=4)
        p = (np.asarray(uv, float) - origin) * scale + (scale - 1) / 2.0
        return np.round(np.clip(p, -1e5, 1e5) * 16).astype(np.int32)

    def poly(uv, color, thick):
        cv2.polylines(img, [px(uv).reshape(-1, 1, 2)], True, color, thick, cv2.LINE_AA, 4)

    h = f.get('height', size)
    c, s, half = np.cos(f['yaw']), np.sin(f['yaw']), size / 2.0
    n = int(np.floor(half / step + 1e-6))
    ends = [(a, b) for d in step * np.arange(-n, n + 1) for a, b in (((d, -half), (d, half)), ((-half, d), (half, d)))]
    ends.sort(key=lambda e: any(abs(e[0][k]) + abs(e[1][k]) < 1e-9 for k in (0, 1)))    # los ejes, encima
    pts = [[f['x'] + c * u - s * v, f['y'] + s * u + c * v, table_z + h] for e in ends for u, v in e]
    uv = px(project(pts + [[f['x'], f['y'], table_z + h]], T_base_opt, K, D))
    if f.get('contour') is not None:
        poly(f['contour'], (255, 255, 0), 1)
    poly(cube_silhouette((f['x'], f['y'], f['yaw']), size, T_base_opt, K, D, table_z, h), (255, 255, 255), 1)
    uv = [tuple(map(int, p)) for p in uv]
    for i in range(len(ends) - 2):
        cv2.line(img, uv[2 * i], uv[2 * i + 1], (0, 0, 0), 1, cv2.LINE_AA, 4)
    r = max(2.0, 1.2 * scale)
    for color, extra in (((255, 255, 255), 2), ((0, 0, 255), 0)):      # borde blanco: se ve también en un cubo rojo
        for i in (len(ends) - 2, len(ends) - 1):
            cv2.line(img, uv[2 * i], uv[2 * i + 1], color, 1 + extra, cv2.LINE_AA, 4)
        cv2.circle(img, uv[-1], int(16 * (r + extra)), color, -1, cv2.LINE_AA, 4)
    return img


def cube_closeup(bgr, f, size, T_base_opt, K, D, table_z=0.0, out_px=360):
    """Recorte ampliado (out_px x out_px) del cubo f con draw_cube_grid encima. None si queda fuera de la foto."""
    sil = cube_silhouette((f['x'], f['y'], f['yaw']), size, T_base_opt, K, D, table_z, f.get('height', size))
    if not np.all(np.isfinite(sil)):
        return None
    lo, hi = sil.min(axis=0), sil.max(axis=0)
    side = int(np.ceil(1.4 * (hi - lo).max()))
    x0, y0 = np.floor((lo + hi - side) / 2.0).astype(int)
    ih, iw = bgr.shape[:2]
    xa, ya, xb, yb = max(0, x0), max(0, y0), min(iw, x0 + side), min(ih, y0 + side)
    if xa >= xb or ya >= yb or side > 4 * max(iw, ih):
        return None
    crop = np.zeros((side, side, 3), np.uint8)
    crop[ya - y0:yb - y0, xa - x0:xb - x0] = bgr[ya:yb, xa:xb]
    out = cv2.resize(crop, (out_px, out_px), interpolation=cv2.INTER_CUBIC)
    return draw_cube_grid(out, f, size, T_base_opt, K, D, table_z, origin=(x0, y0), scale=out_px / side)
